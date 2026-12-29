#pragma once
// ============================================================================
// Blackwell SM120 (RTX 6000D) PTX & NVFP4 Primitives
//   - Exact IEEE ties-to-even E2M1 + UE4M3 block-16 quant/dequant (SPEC.md §2.2)
//   - Native SM120 cvt.rn.satfinite.e2m1x2.f32 & cvt.rn.f16x2.e2m1x2
//   - Pure-register BF16/FP16/FP8 packing (ZERO address-of-local -> 0 spills!)
//   - Blackwell hardware safety:
//       * NEVER attach .L2::cache_hint to cp.async (prevents odd-UR LDGSTS!)
//       * L2::evict_{first,last} used ONLY on regular ld.global.nc loads
//       * Zero LOCAL / zero STACK spills
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace hy41 {

// ----------------------------------------------------------------------------
// 1. Safe L2 Cache Hint Loads & Plain 0-Odd-UR cp.async
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t ptx_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t ptx_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t pol = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 ptx_ld_nc_u4_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ptx_ld_nc_u2_pol(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint2 r;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

// Plain 128-bit L1-bypass cp.async (NO .L2::cache_hint descriptor -> 0 odd-UR LDGSTS!)
__device__ __forceinline__ void ptx_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_sz) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

// ----------------------------------------------------------------------------
// 2. Pure-Register BF16x2 / FP16x2 / FP8x1 Helpers (Zero Local-Memory Spills)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float2 ptx_u32_to_bf16x2_f32(uint32_t u) {
    __nv_bfloat162_raw r;
    r.x = static_cast<unsigned short>(u & 0xFFFFu);
    r.y = static_cast<unsigned short>(u >> 16);
    return __bfloat1622float2(__nv_bfloat162(r));
}

__device__ __forceinline__ uint32_t ptx_f32x2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(a, b);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ __half2 ptx_u32_to_half2(uint32_t u) {
    __half2_raw r;
    r.x = static_cast<unsigned short>(u & 0xFFFFu);
    r.y = static_cast<unsigned short>(u >> 16);
    return __half2(r);
}

// ----------------------------------------------------------------------------
// 3. Exact IEEE Ties-to-Even NVFP4 E2M1 & FP8 E4M3FN Conversions (SPEC.md §2.2)
//    Low nibble = even k, High nibble = odd k.
//    E2M1 magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
//    Ties-to-even boundaries:
//      <= 0.25 -> 0 (0.0, even)
//      <  0.75 -> 1 (0.5, odd)
//      <= 1.25 -> 2 (1.0, even)
//      <  1.75 -> 3 (1.5, odd)
//      <= 2.50 -> 4 (2.0, even)
//      <  3.50 -> 5 (3.0, odd)
//      <= 5.00 -> 6 (4.0, even)
//      >  5.00 -> 7 (6.0, odd)
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint8_t sw_f32_to_e2m1_nib(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = (v < 0.0f) ? -v : v;
    uint8_t mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return static_cast<uint8_t>(sign | mag);
}

__host__ __device__ __forceinline__ float sw_e2m1_nib_to_f32(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Pack two FP32 values (a = even k -> low nibble, b = odd k -> high nibble) into 1 byte E2M1x2.
// Matches CUDA 12.8/13.0 cuda_fp4.hpp exact PTX operand order.
__device__ __forceinline__ uint8_t ptx_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    unsigned short storage = 0;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, 0}; }"
        : "=h"(storage)
        : "f"(a), "f"(b));
    return static_cast<uint8_t>(storage & 0xFFu);
#else
    return static_cast<uint8_t>(sw_f32_to_e2m1_nib(a) | (sw_f32_to_e2m1_nib(b) << 4));
#endif
}

// Unpack 1 byte E2M1x2 (low nibble -> .x, high nibble -> .y) into __half2 in 1 Blackwell instruction.
// Matches CUDA 12.8/13.0 cuda_fp4.hpp exact PTX sequence (no '_' sink).
__device__ __forceinline__ __half2 ptx_e2m1x2_to_f16x2(uint32_t byte_u32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    unsigned int out = 0u;
    const unsigned short tmp = static_cast<unsigned short>(byte_u32 & 0xFFu);
    asm("{ .reg .b8 b, z; mov.b16 {b, z}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(out)
        : "h"(tmp));
    return ptx_u32_to_half2(out);
#else
    const float lo = sw_e2m1_nib_to_f32(static_cast<uint8_t>(byte_u32 & 0x0Fu));
    const float hi = sw_e2m1_nib_to_f32(static_cast<uint8_t>((byte_u32 >> 4) & 0x0Fu));
    return __floats2half2_rn(lo, hi);
#endif
}

// Pure-register FP8 E4M3FN byte <-> FP32 conversion (zero UB, zero local stack)
__device__ __forceinline__ float ptx_e4m3_u8_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x = raw;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t ptx_f32_to_e4m3_u8(float val) {
    const float clamped = fminf(fmaxf(val, 0.0f), 448.0f);
    return __nv_fp8_e4m3(clamped).__x;
}

// Exact 128x4 VEC16_UE4M3 swizzled scale byte offset (SPEC.md §2.2.6):
//   linear[r, k] -> swizzled[r_tile, k_tile, r_lane, r_grp, k_in]
//   where r_tile = r/128, r_grp = (r%128)/32, r_lane = r%32, k_tile = k/4, k_in = k%4.
__host__ __device__ __forceinline__ size_t nvfp4_swz_scale_bytes(int rows, int k_blocks_16) {
    const size_t r_pad = static_cast<size_t>((rows + 127) & ~127);
    const size_t k_pad = static_cast<size_t>((k_blocks_16 + 3) & ~3);
    return r_pad * k_pad;
}

__host__ __device__ __forceinline__ size_t nvfp4_swz_scale_offset(int r, int k, int kb_pad_4) {
    const int rt     = r >> 7;
    const int r_in   = r & 127;
    const int r_grp  = r_in >> 5;
    const int r_lane = r_in & 31;
    const int kt     = k >> 2;
    const int k_in   = k & 3;
    return (static_cast<size_t>(rt) * static_cast<size_t>(kb_pad_4) + static_cast<size_t>(kt)) * 512ULL
         + static_cast<size_t>(r_lane) * 16ULL
         + static_cast<size_t>(r_grp) * 4ULL
         + static_cast<size_t>(k_in);
}

// Warp-level FP32 reductions (full 32-lane butterfly)
__device__ __forceinline__ float ptx_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ptx_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

} // namespace hy41
