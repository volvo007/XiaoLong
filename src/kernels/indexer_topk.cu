#include "hy41/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

namespace hy41 {
namespace {

constexpr float kInvSqrt128  = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kInvSqrt2048 = 0.02209708691207961f;  // 1 / sqrt(16 * 128)

// Exact FP32 inverse frequencies for Sparse/Indexer RoPE (theta = 10,000,000, d_rope = 64):
// inv_freq[j] = 10000000^(-2*j / 64) for j = 0..31.
__constant__ float kIdxRopeInvFreq[32] = {
    1.000000000e+00f, 6.042963902e-01f, 3.651741273e-01f, 2.206734069e-01f,
    1.333521432e-01f, 8.058421878e-02f, 4.869675252e-02f, 2.942727176e-02f,
    1.778279410e-02f, 1.074607828e-02f, 6.493816316e-03f, 3.924189758e-03f,
    2.371373706e-03f, 1.433012570e-03f, 8.659643234e-04f, 5.232991147e-04f,
    3.162277660e-04f, 1.910952975e-04f, 1.154781985e-04f, 6.978305849e-05f,
    4.216965034e-05f, 2.548296748e-05f, 1.539926526e-05f, 9.305720409e-06f,
    5.623413252e-06f, 3.398208329e-06f, 2.053525026e-06f, 1.240937761e-06f,
    7.498942093e-07f, 4.531583638e-07f, 2.738419634e-07f, 1.654817100e-07f
};

// Exact IEEE-754 power-of-two ceiling: 2^ceil(log2(x)) for normal positive x.
__device__ __forceinline__ float pow2_ceil_f32(float x) {
    x = fminf(fmaxf(x, 1e-30f), 1e30f);
    uint32_t bits = __float_as_uint(x);
    bits = (bits + 0x007FFFFFu) & 0xFF800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t quant_e4m3_sat(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// Register-resident 32-point unnormalized radix-2 Walsh-Hadamard transform (strides 1,2,4,8,16).
__device__ __forceinline__ float fwht32(float x, int lane) {
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float peer = __shfl_xor_sync(0xFFFFFFFFu, x, stride);
        x = (lane & stride) ? (peer - x) : (x + peer);
    }
    return x;
}

// 0-STACK exact sin/cos for arbitrary pos in [0..1,048,576]:
// FP64 two-part 2*pi range reduction -> degree-9/8 Cody-Waite polynomial (< 0.5 ULP, 0 CALL/STACK).
__device__ __forceinline__ void exact_sincos_f32_nostack(double phi_d, float& sn, float& cs) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPiHi  = 6.28318530717958623200;
    constexpr double kTwoPiLo  = 2.44929359829470641392e-16;
    const double kd = rint(phi_d * kInvTwoPi);
    const float ang = static_cast<float>(fma(-kd, kTwoPiLo, fma(-kd, kTwoPiHi, phi_d)));

    constexpr float kInvHalfPi = 0.63661977236758134308f;
    constexpr float kHalfPiHi  = 1.57079637050628662109f;
    constexpr float kHalfPiLo  = -4.37113900018624283e-8f;
    const float qf = rintf(ang * kInvHalfPi);
    const float r  = fmaf(-qf, kHalfPiLo, fmaf(-qf, kHalfPiHi, ang));
    const float r2 = r * r;
    const float s = fmaf(
        r * r2,
        fmaf(r2, fmaf(r2, fmaf(r2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f),
        r);
    const float c = fmaf(
        r2,
        fmaf(r2, fmaf(r2, fmaf(r2, 2.48015873e-5f, -1.38888889e-3f), 4.16666667e-2f), -0.5f),
        1.0f);
    const int q = __float2int_rn(qf) & 3;
    const float s0 = (q & 1) ? c : s;
    const float c0 = (q & 1) ? s : c;
    sn = (q & 2) ? -s0 : s0;
    cs = (((q + 1) & 2) != 0) ? -c0 : c0;
}

// Shared _rotate_fwht_quantize transform (SPEC.md §3.3 Step C) executed by 1 warp (32 lanes):
//   Input per lane j (0..31): a0 = u[j], a1 = u[32+j], even = u[64+2j], odd = u[65+2j]
//   Output: dst_fp8[0..127] (4 coalesced 32B stores) + returns pow2 FP32 scale.
__device__ __forceinline__ float warp_rotate_fwht_quantize(
    float a0, float a1, float even, float odd,
    int32_t pos, int lane, uint8_t* dst_fp8) {

    const double phi_d = static_cast<double>(pos) * static_cast<double>(kIdxRopeInvFreq[lane]);
    float s, c;
    exact_sincos_f32_nostack(phi_d, s, c);

    // Interleaved RoPE on last 64 dims with explicit BF16 rounding (SPEC.md §3.3 Step C.1).
    const float r0 = __bfloat162float(__float2bfloat16(even * c - odd * s));
    const float r1 = __bfloat162float(__float2bfloat16(odd * c + even * s));

    // Exact 128-point orthogonal FWHT (radix-2 butterfly, 1/sqrt(128)).
    const float A0 = fwht32(a0, lane);
    const float A1 = fwht32(a1, lane);
    const float R0 = fwht32(r0, lane);
    const float R1 = fwht32(r1, lane);

    const float c0 = A0 + A1;
    const float c1 = A0 - A1;
    const float d0 = R0 + R1;
    const float d1 = R0 - R1;

    const float y0 = (c0 + d0) * kInvSqrt128; // [0..31]
    const float y1 = (c1 + d1) * kInvSqrt128; // [32..63]
    const float y2 = (c0 - d0) * kInvSqrt128; // [64..95]
    const float y3 = (c1 - d1) * kInvSqrt128; // [96..127]

    // Power-of-two FP8 E4M3FN quantization (SPEC.md §3.3 Step C.3).
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float raw_scale = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const float scale     = pow2_ceil_f32(raw_scale);
    const float inv_scale = 1.0f / scale;

    dst_fp8[lane]      = quant_e4m3_sat(y0 * inv_scale);
    dst_fp8[32 + lane] = quant_e4m3_sat(y1 * inv_scale);
    dst_fp8[64 + lane] = quant_e4m3_sat(y2 * inv_scale);
    dst_fp8[96 + lane] = quant_e4m3_sat(y3 * inv_scale);
    return scale;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Plain cp.async.cg.shared.global (16B) — NEVER attach .L2::cache_hint (0 odd-UR LDGSTS gate!).
__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst = smem_u32(smem_dst);
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(gmem_src) : "memory");
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3,
                                            const void* ptr) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// SM120 Native FP8 Tensor Core MMA (unscaled via UE8M0 = 0x7F = 1.0f).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t sf_one = 0x7F7F7F7Fu;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sf_one), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sf_one), "h"((uint16_t)0), "h"((uint16_t)0));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

// Strict total order for top-K selection: higher score wins; ties broken by smaller group ID.
__device__ __forceinline__ bool idx_gt(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    if (va != vb) return va > vb;
    return ia < ib;
}

// 512-element bitonic sort descending by (score, -gid), collaborating across `nthreads` threads.
__device__ __forceinline__ void bitonic512_desc_cta(float* sm_v, int32_t* sm_i, int tid, int nthreads) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            for (int p = tid; p < 256; p += nthreads) {
                const int a = ((p >> sj) << (sj + 1)) + (p & (j - 1));
                const int b = a + j;
                const bool desc = ((a & k) == 0);
                float va = sm_v[a], vb = sm_v[b];
                int32_t ia = sm_i[a], ib = sm_i[b];
                bool gt = idx_gt(va, ia, vb, ib);
                if ((desc && !gt) || (!desc && gt)) {
                    sm_v[a] = vb; sm_i[a] = ib;
                    sm_v[b] = va; sm_i[b] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// 512-element bitonic sort ascending by group ID (used to output sorted ascending top-511).
__device__ __forceinline__ void bitonic512_asc_id_cta(int32_t* sm_i, int tid, int nthreads) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            for (int p = tid; p < 256; p += nthreads) {
                const int a = ((p >> sj) << (sj + 1)) + (p & (j - 1));
                const int b = a + j;
                const bool asc = ((a & k) == 0);
                int32_t ia = sm_i[a], ib = sm_i[b];
                if ((asc && ia > ib) || (!asc && ia < ib)) {
                    sm_i[a] = ib;
                    sm_i[b] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Shared device body for 4-token gated softmax pooling + FP32 key_norm -> BF16 ->
// RoPE(1e7) -> 128-pt FWHT -> pow2 FP8 into SM120 field-split IndexPoolCache page.
__device__ __forceinline__ void compress_4grp_from_smem_body(
    float (&sK_raw)[4][128],
    float (&sPooled)[128],
    const float*   __restrict__ w_key_val,
    const float*   __restrict__ w_key_gate,
    const float*   __restrict__ intra_group_ape,
    const float*   __restrict__ key_norm_w,
    int32_t grp_pos0,
    int32_t global_g,
    uint8_t*       __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    int wid,
    int lane) {

    // 1. Coalesced FP32 value & gate projections + channel-wise softmax-4 pooling.
    for (int c = wid; c < 128; c += 4) {
        const float* wv_row = w_key_val  + c * 128;
        const float* wg_row = w_key_gate + c * 128;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;

        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int j = blk * 32 + lane;
            const float wv = __ldg(wv_row + j);
            const float wg = __ldg(wg_row + j);
            const float k0 = sK_raw[0][j];
            const float k1 = sK_raw[1][j];
            const float k2 = sK_raw[2][j];
            const float k3 = sK_raw[3][j];
            v0 = fmaf(k0, wv, v0);
            v1 = fmaf(k1, wv, v1);
            v2 = fmaf(k2, wv, v2);
            v3 = fmaf(k3, wv, v3);
            g0 = fmaf(k0, wg, g0);
            g1 = fmaf(k1, wg, g1);
            g2 = fmaf(k2, wg, g2);
            g3 = fmaf(k3, wg, g3);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, offset);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, offset);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, offset);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, offset);
            g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, offset);
            g1 += __shfl_xor_sync(0xFFFFFFFFu, g1, offset);
            g2 += __shfl_xor_sync(0xFFFFFFFFu, g2, offset);
            g3 += __shfl_xor_sync(0xFFFFFFFFu, g3, offset);
        }

        if (lane == 0) {
            const float a0 = g0 + intra_group_ape[0 * 128 + c];
            const float a1 = g1 + intra_group_ape[1 * 128 + c];
            const float a2 = g2 + intra_group_ape[2 * 128 + c];
            const float a3 = g3 + intra_group_ape[3 * 128 + c];
            const float amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
            const float e0 = expf(a0 - amax);
            const float e1 = expf(a1 - amax);
            const float e2 = expf(a2 - amax);
            const float e3 = expf(a3 - amax);
            const float inv_sum = 1.0f / (e0 + e1 + e2 + e3);
            sPooled[c] = (e0 * v0 + e1 * v1 + e2 * v2 + e3 * v3) * inv_sum;
        }
    }
    __syncthreads();

    // 2. Warp 0 executes FP32 RMSNorm(eps=1e-5) -> BF16 round -> RoPE -> 128-pt FWHT -> Pow2 FP8.
    if (wid == 0) {
        const float p0 = sPooled[lane];
        const float p1 = sPooled[32 + lane];
        const float p2 = sPooled[64 + 2 * lane];
        const float p3 = sPooled[65 + 2 * lane];

        float ss = p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3;
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 16);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 8);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        const float rstd = rsqrtf(ss * (1.0f / 128.0f) + kRmsNormEps);

        // Explicit BF16 round after key_norm before RoPE (SPEC.md §3.3 Step B.3).
        const float a0   = __bfloat162float(__float2bfloat16(p0 * rstd * key_norm_w[lane]));
        const float a1   = __bfloat162float(__float2bfloat16(p1 * rstd * key_norm_w[32 + lane]));
        const float even = __bfloat162float(__float2bfloat16(p2 * rstd * key_norm_w[64 + 2 * lane]));
        const float odd  = __bfloat162float(__float2bfloat16(p3 * rstd * key_norm_w[65 + 2 * lane]));

        const int log_pg  = global_g >> 6;
        const int row     = global_g & 63;
        const int phys_pg = (idx_page_table != nullptr) ? idx_page_table[log_pg] : log_pg;
        if (phys_pg >= 0) {
            uint8_t* page_ptr = paged_idx_pool_8448b +
                                static_cast<size_t>(phys_pg) * static_cast<size_t>(kIdxPoolPageBytes);
            uint8_t* dst_fp8  = page_ptr + static_cast<size_t>(row) * 128ULL;
            float*   dst_sc   = reinterpret_cast<float*>(page_ptr + kIdxPoolPageFp8Bytes) + row;

            const float scale = warp_rotate_fwht_quantize(a0, a1, even, odd, grp_pos0, lane, dst_fp8);
            if (lane == 0) {
                *dst_sc = scale;
            }
        }
    }
}

// ============================================================================
// Kernel 1A: Eager Ratio-4 Gated Softmax Pooling + 128-pt FWHT + Pow2 FP8
// ============================================================================
__global__ __launch_bounds__(128, 2)
void indexer_compress_fwht_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_tok_4grp,
    const float*         __restrict__ w_key_val,
    const float*         __restrict__ w_key_gate,
    const float*         __restrict__ intra_group_ape,
    const float*         __restrict__ key_norm_w,
    const int32_t*       __restrict__ grp_start_pos,
    uint8_t*             __restrict__ paged_idx_pool_8448b,
    const int32_t*       __restrict__ idx_page_table,
    int first_group_id,
    int num_new_groups) {

    const int i = static_cast<int>(blockIdx.x);
    if (i >= num_new_groups) return;

    __shared__ float sK_raw[4][128];
    __shared__ float sPooled[128];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* src_g = k_tok_4grp + static_cast<size_t>(i) * 512ULL;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        sK_raw[r][tid] = __bfloat162float(src_g[r * 128 + tid]);
    }
    __syncthreads();

    compress_4grp_from_smem_body(
        sK_raw, sPooled, w_key_val, w_key_gate, intra_group_ape, key_norm_w,
        grp_start_pos[i], first_group_id + i, paged_idx_pool_8448b, idx_page_table, wid, lane);
}

// ============================================================================
// Kernel 1B: CUDA-Graph-Safe Ratio-4 Group Assembly + FWHT + Tail Ring Update
//   Matches engram.cu's [16, 131] tail-ring layout bit-for-bit!
// ============================================================================
__global__ __launch_bounds__(128, 2)
void indexer_compress_fwht_fp8_graph_kernel(
    const __nv_bfloat16* __restrict__ k_tok_bf16,
    const float*         __restrict__ tail_ring_16x131,
    const float*         __restrict__ w_key_val,
    const float*         __restrict__ w_key_gate,
    const float*         __restrict__ intra_group_ape,
    const float*         __restrict__ key_norm_w,
    const int32_t*       __restrict__ d_start_pos,
    uint8_t*             __restrict__ paged_idx_pool_8448b,
    const int32_t*       __restrict__ idx_page_table,
    int M) {

    const int32_t start_pos = *d_start_pos;
    if (start_pos < 0 || M <= 0) return;

    const int first_group_id = start_pos >> 2;
    const int end_group_id   = (start_pos + M) >> 2;
    const int num_new_groups = end_group_id - first_group_id;
    const int g = static_cast<int>(blockIdx.x);
    if (g >= num_new_groups) return;

    __shared__ float sK_raw[4][128];
    __shared__ float sPooled[128];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int global_g = first_group_id + g;
    const int grp_pos0 = global_g * kIdxCompressRatio;

    #pragma unroll
    for (int r = 0; r < kIdxCompressRatio; ++r) {
        const int pos = grp_pos0 + r;
        float val;
        if (pos < start_pos) {
            const int slot = pos & (kIdxTailRingCap - 1);
            // Match engram.cu's BF16 round when reading back from FP32 tail ring.
            val = __bfloat162float(__float2bfloat16_rn(
                tail_ring_16x131[slot * kIdxTailEntryFloats + tid]));
        } else {
            const int m = pos - start_pos;
            val = __bfloat162float(k_tok_bf16[static_cast<size_t>(m) * kIdxHeadDim + tid]);
        }
        sK_raw[r][tid] = val;
    }
    __syncthreads();

    compress_4grp_from_smem_body(
        sK_raw, sPooled, w_key_val, w_key_gate, intra_group_ape, key_norm_w,
        grp_pos0, global_g, paged_idx_pool_8448b, idx_page_table, wid, lane);
}

__global__ __launch_bounds__(256, 2)
void indexer_update_tail_ring_graph_kernel(
    const __nv_bfloat16* __restrict__ k_tok_bf16,
    float*               __restrict__ tail_ring_16x131,
    const int32_t*       __restrict__ d_start_pos,
    int M,
    int first_m_to_write) {

    const int idx_m = first_m_to_write + static_cast<int>(blockIdx.x);
    if (idx_m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= kIdxTailEntryFloats) return;

    const int32_t start_pos = *d_start_pos;
    if (start_pos < 0) return;

    const int pos  = start_pos + idx_m;
    const int slot = pos & (kIdxTailRingCap - 1);
    if (tid < kIdxHeadDim) {
        tail_ring_16x131[slot * kIdxTailEntryFloats + tid] =
            __bfloat162float(k_tok_bf16[static_cast<size_t>(idx_m) * kIdxHeadDim + tid]);
    } else {
        tail_ring_16x131[slot * kIdxTailEntryFloats + tid] = static_cast<float>(pos);
    }
}

// ============================================================================
// Kernel 2: IndexPool Query Transform
//   q_idx [M, 16, 128] BF16 + head_w [M, 16] BF16 ->
//   interleaved RoPE(1e7) + 128-pt FWHT + pow2 FP8 + w_eff = head_w * q_scale / sqrt(2048)
// ============================================================================
__global__ __launch_bounds__(512, 1)
void indexer_q_fwht_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ head_w,
    const int32_t*       __restrict__ positions,
    uint8_t*             __restrict__ out_q_fp8,
    float*               __restrict__ out_w_eff,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int h    = tid >> 5;  // 0..15 (1 warp per head)
    const int lane = tid & 31;  // 0..31

    const size_t q_off = (static_cast<size_t>(m) * 16ULL + static_cast<size_t>(h)) * 128ULL;
    const __nv_bfloat16* qp = q_idx + q_off;

    const float a0   = __bfloat162float(qp[lane]);
    const float a1   = __bfloat162float(qp[32 + lane]);
    const float even = __bfloat162float(qp[64 + 2 * lane]);
    const float odd  = __bfloat162float(qp[65 + 2 * lane]);

    const float q_scale = warp_rotate_fwht_quantize(
        a0, a1, even, odd, positions[m], lane, out_q_fp8 + q_off);

    if (lane == 0) {
        const float hw = __bfloat162float(head_w[static_cast<size_t>(m) * 16ULL + static_cast<size_t>(h)]);
        out_w_eff[static_cast<size_t>(m) * 16ULL + static_cast<size_t>(h)] = hw * q_scale * kInvSqrt2048;
    }
}

// ============================================================================
// Shared 128-Thread Single-Page SM120 FP8 Scorer & Top-511 Compaction Helpers
// ============================================================================
__device__ __forceinline__ void single_compact_buffer(
    float* smSortV, int32_t* smSortI, int32_t& smCnt, float& smTau, int tid) {
    const int cnt = smCnt;
    for (int idx = 512 + tid; idx < 1024; idx += 128) {
        if (idx >= cnt) {
            smSortV[idx] = -FLT_MAX;
            smSortI[idx] = -1;
        }
    }
    if (tid == 0) {
        smSortV[511] = -FLT_MAX;
        smSortI[511] = -1;
    }
    __syncthreads();
    bitonic512_desc_cta(smSortV + 512, smSortI + 512, tid, 128);
    for (int i = tid; i < 512; i += 128) {
        const int j = 511 - i;
        if (idx_gt(smSortV[512 + j], smSortI[512 + j], smSortV[i], smSortI[i])) {
            smSortV[i] = smSortV[512 + j];
            smSortI[i] = smSortI[512 + j];
        }
    }
    __syncthreads();
    bitonic512_desc_cta(smSortV, smSortI, tid, 128);
    if (tid == 0) {
        smSortV[511] = -FLT_MAX;
        smSortI[511] = -1;
        smTau = smSortV[kIdxGroupBudget - 1];
        smCnt = 512;
    }
    __syncthreads();
}

__device__ __forceinline__ void score_page_128t_mma(
    const uint8_t* __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    int ti,
    uint4 (&smK)[64][8],
    float (&smKSc)[64],
    const float (&smW)[16],
    float (&smTileV)[64],
    const uint32_t (&q_b0)[2][4],
    const uint32_t (&q_b1)[2][4],
    int tid, int wid, int lane, int g, int t) {

    const int32_t phys_pg = (idx_page_table != nullptr) ? idx_page_table[ti] : ti;
    if (phys_pg >= 0) {
        const uint8_t* page_ptr = paged_idx_pool_8448b +
                                  static_cast<size_t>(phys_pg) * static_cast<size_t>(kIdxPoolPageBytes);
        const uint4* page_k_u4 = reinterpret_cast<const uint4*>(page_ptr);
        const float* page_sc   = reinterpret_cast<const float*>(page_ptr + kIdxPoolPageFp8Bytes);

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx4 = s * 128 + tid;
            const int kr   = idx4 >> 3;
            const int kc16 = idx4 & 7;
            smK[kr][kc16 ^ (kr & 7)] = __ldg(page_k_u4 + idx4);
        }
        if (tid < 64) {
            smKSc[tid] = __ldg(page_sc + tid);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx4 = s * 128 + tid;
            const int kr   = idx4 >> 3;
            const int kc16 = idx4 & 7;
            smK[kr][kc16 ^ (kr & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64) smKSc[tid] = 0.0f;
    }
    __syncthreads();

    const int ldm_row = lane & 15;
    const int ldm_c16 = (lane >> 4) & 1;
    const int kr_ld   = wid * 16 + ldm_row;
    float sc_lo = 0.0f;
    float sc_hi = 0.0f;
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &smK[kr_ld][(ks * 2 + ldm_c16) ^ (kr_ld & 7)]);
            mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, q_b0[hb][ks], q_b1[hb][ks]);
        }
        const float wl = smW[hb * 8 + t * 2];
        const float wh = smW[hb * 8 + t * 2 + 1];
        sc_lo = fmaf(fmaxf(d0, 0.0f), wl, fmaf(fmaxf(d1, 0.0f), wh, sc_lo));
        sc_hi = fmaf(fmaxf(d2, 0.0f), wl, fmaf(fmaxf(d3, 0.0f), wh, sc_hi));
    }

    sc_lo += __shfl_xor_sync(0xFFFFFFFFu, sc_lo, 1);
    sc_lo += __shfl_xor_sync(0xFFFFFFFFu, sc_lo, 2);
    sc_hi += __shfl_xor_sync(0xFFFFFFFFu, sc_hi, 1);
    sc_hi += __shfl_xor_sync(0xFFFFFFFFu, sc_hi, 2);

    if (t == 0) {
        const int r0 = wid * 16 + g;
        const int r1 = r0 + 8;
        smTileV[r0] = sc_lo * smKSc[r0];
        smTileV[r1] = sc_hi * smKSc[r1];
    }
    __syncthreads();
}

// ============================================================================
// Kernel 3A: Zero-Scratch Single-Query Streaming Exact Top-511 (scratch==nullptr)
// ============================================================================
template <bool kGraphMode>
__global__ __launch_bounds__(128, 2)
void indexer_score_topk511_single_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_eff,
    const uint8_t* __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    const int32_t* __restrict__ pos_or_kv_len,
    int32_t*       __restrict__ out_top511,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int32_t pos = kGraphMode ? ((*pos_or_kv_len - M) + m) : pos_or_kv_len[m];
    const int upper   = (pos > 0) ? (pos >> 2) : 0;
    int32_t* dst_row  = out_top511 + static_cast<size_t>(m) * static_cast<size_t>(kIdxGroupBudget);

    if (upper <= kIdxGroupBudget) {
        for (int i = tid; i < kIdxGroupBudget; i += 128) {
            dst_row[i] = (i < upper) ? i : -1;
        }
        return;
    }

    __shared__ alignas(128) uint4   smK[64][8];
    __shared__ alignas(128) float   smKSc[64];
    __shared__ alignas(128) float   smW[16];
    __shared__ alignas(128) float   smTileV[64];
    __shared__ alignas(128) float   smSortV[1024];
    __shared__ alignas(128) int32_t smSortI[1024];
    __shared__ int32_t smCnt;
    __shared__ float   smTau;

    const uint8_t* qp = q_fp8 + static_cast<size_t>(m) * 16ULL * 128ULL;
    uint32_t q_b0[2][4], q_b1[2][4];
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        const uint32_t* qr = reinterpret_cast<const uint32_t*>(
            qp + static_cast<size_t>(hb * 8 + g) * 128ULL);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_b0[hb][ks] = __ldg(qr + ks * 8 + t);
            q_b1[hb][ks] = __ldg(qr + ks * 8 + 4 + t);
        }
    }

    if (tid < 16) smW[tid] = __ldg(w_eff + static_cast<size_t>(m) * 16ULL + tid);
    if (tid == 0) { smCnt = 0; smTau = -FLT_MAX; }
    __syncthreads();

    const int n_tiles = (upper + 63) >> 6;
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int k0 = ti * 64;
        score_page_128t_mma(paged_idx_pool_8448b, idx_page_table, ti,
                            smK, smKSc, smW, smTileV, q_b0, q_b1, tid, wid, lane, g, t);

        if (ti < 8) {
            if (tid < 64) {
                smSortV[k0 + tid] = smTileV[tid];
                smSortI[k0 + tid] = k0 + tid;
            }
            __syncthreads();
            if (ti == 7) {
                bitonic512_desc_cta(smSortV, smSortI, tid, 128);
                if (tid == 0) {
                    smSortV[511] = -FLT_MAX;
                    smSortI[511] = -1;
                    smTau = smSortV[kIdxGroupBudget - 1];
                    smCnt = 512;
                }
                __syncthreads();
            }
        } else {
            const float cur_tau = smTau;
            if (tid < 64) {
                const int kt = k0 + tid;
                const float val = smTileV[tid];
                if (kt < upper && val > cur_tau) {
                    const int dst_pos = atomicAdd(&smCnt, 1);
                    if (dst_pos < 1024) {
                        smSortV[dst_pos] = val;
                        smSortI[dst_pos] = kt;
                    }
                }
            }
            __syncthreads();
            if (smCnt > 960) {
                single_compact_buffer(smSortV, smSortI, smCnt, smTau, tid);
            }
        }
    }

    if (smCnt > 512) {
        single_compact_buffer(smSortV, smSortI, smCnt, smTau, tid);
    }

    if (tid == 0) smSortI[kIdxGroupBudget] = INT_MAX;
    __syncthreads();
    bitonic512_asc_id_cta(smSortI, tid, 128);

    for (int i = tid; i < kIdxGroupBudget; i += 128) {
        dst_row[i] = smSortI[i];
    }
}

// Order-preserving IEEE-754 float -> uint32 mapping (canonicalizing -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// ============================================================================
// Kernel 3B: Multi-CTA Flat-Score Split-K + Single-CTA Exact 3-Pass Radix Top-511
//   - Stage 1: Grid (num_splits, M), Block 128, ONLY 8.6 KiB SMEM (6+ CTAs/SM!)
//     Writes exact FP32 group scores [0..upper) into flat scratch (<= 8 MiB for M<=8 @ 1M).
//   - Stage 2: Grid M, Block 512, 10.2 KiB SMEM -> Exact 11+11+10 bit IEEE-754 radix
//     selection + exact smallest-ID tie-break + 1 ascending bitonic sort!
//   - 100% CUDA-Graph-capturable (static grid, handles upper<=511 & upper>511 dynamically!)
//   - 0 LOCAL/STACK spills, 0 odd-UR LDGSTS!
// ============================================================================
constexpr size_t kSplitKMaxGroups = 262144ULL; // Covers up to 1,048,576 token context!

template <bool kGraphMode>
__global__ __launch_bounds__(128, 4)
void indexer_score_topk511_splitk_stage1_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_eff,
    const uint8_t* __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    const int32_t* __restrict__ pos_or_kv_len,
    int32_t*       __restrict__ out_top511,
    float*         __restrict__ flat_scores, // [M, kSplitKMaxGroups]
    int M,
    int num_splits) {

    const int sp = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (sp >= num_splits || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int32_t pos = kGraphMode ? ((*pos_or_kv_len - M) + m) : pos_or_kv_len[m];
    int upper = (pos > 0) ? (pos >> 2) : 0;
    if (upper > static_cast<int>(kSplitKMaxGroups)) upper = static_cast<int>(kSplitKMaxGroups);

    // Fast short-context exit: split 0 fills exact [0..upper-1, -1..], Stage 2 skips!
    if (upper <= kIdxGroupBudget) {
        if (sp == 0) {
            int32_t* dst_row = out_top511 + static_cast<size_t>(m) * static_cast<size_t>(kIdxGroupBudget);
            for (int i = tid; i < kIdxGroupBudget; i += 128) {
                dst_row[i] = (i < upper) ? i : -1;
            }
        }
        return;
    }

    const int n_tiles    = (upper + 63) >> 6;
    const int tile_start = (n_tiles * sp) / num_splits;
    const int tile_end   = (n_tiles * (sp + 1)) / num_splits;
    if (tile_start >= tile_end) return;

    __shared__ alignas(128) uint4 smK[64][8]; // 8,192 B
    __shared__ alignas(128) float smKSc[64];  //   256 B
    __shared__ alignas(128) float smW[16];    //    64 B
    __shared__ alignas(128) float smTileV[64];//   256 B

    const uint8_t* qp = q_fp8 + static_cast<size_t>(m) * 16ULL * 128ULL;
    uint32_t q_b0[2][4], q_b1[2][4];
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
        const uint32_t* qr = reinterpret_cast<const uint32_t*>(
            qp + static_cast<size_t>(hb * 8 + g) * 128ULL);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_b0[hb][ks] = __ldg(qr + ks * 8 + t);
            q_b1[hb][ks] = __ldg(qr + ks * 8 + 4 + t);
        }
    }
    if (tid < 16) smW[tid] = __ldg(w_eff + static_cast<size_t>(m) * 16ULL + tid);
    __syncthreads();

    float* dst_scores = flat_scores + static_cast<size_t>(m) * kSplitKMaxGroups;
    for (int ti = tile_start; ti < tile_end; ++ti) {
        const int k0 = ti * 64;
        score_page_128t_mma(paged_idx_pool_8448b, idx_page_table, ti,
                            smK, smKSc, smW, smTileV, q_b0, q_b1, tid, wid, lane, g, t);
        if (tid < 64) {
            const int kt = k0 + tid;
            if (kt < upper) {
                dst_scores[kt] = smTileV[tid];
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void radix_find_bucket_desc_512t(
    const uint32_t* smHist,
    uint32_t* smWarpSum,
    uint32_t& smOutBucket,
    uint32_t& smOutGtCnt,
    int n_bins,
    uint32_t k_rem,
    int tid, int wid, int lane) {

    const int bpw = n_bins >> 4; // 128 for 2048 bins, 64 for 1024 bins
    const int base = wid * bpw;
    uint32_t wsum = 0u;
    for (int i = lane; i < bpw; i += 32) {
        wsum += smHist[base + i];
    }
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 16);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 8);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2);
    wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1);
    if (lane == 0) smWarpSum[wid] = wsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int target_w = 0;
        for (int w = 15; w >= 0; --w) {
            if (acc + smWarpSum[w] >= k_rem) {
                target_w = w;
                break;
            }
            acc += smWarpSum[w];
        }
        uint32_t found_b = static_cast<uint32_t>(target_w * bpw);
        for (int b = (target_w + 1) * bpw - 1; b >= target_w * bpw; --b) {
            const uint32_t c = smHist[b];
            if (acc + c >= k_rem) {
                found_b = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        smOutBucket = found_b;
        smOutGtCnt  = acc;
    }
    __syncthreads();
}

template <bool kGraphMode>
__global__ __launch_bounds__(512, 2)
void indexer_score_topk511_splitk_merge_kernel(
    const int32_t* __restrict__ pos_or_kv_len,
    const float*   __restrict__ flat_scores,
    int32_t*       __restrict__ out_top511,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int32_t pos = kGraphMode ? ((*pos_or_kv_len - M) + m) : pos_or_kv_len[m];
    int upper = (pos > 0) ? (pos >> 2) : 0;
    if (upper > static_cast<int>(kSplitKMaxGroups)) upper = static_cast<int>(kSplitKMaxGroups);
    if (upper <= kIdxGroupBudget) return; // Already written by Stage 1 split 0.

    __shared__ alignas(128) uint32_t smHist[2048];  // 8,192 B
    __shared__ alignas(128) int32_t  smOutI[512];   // 2,048 B
    __shared__ uint32_t smWarpSum[16];
    __shared__ uint32_t smBucket;
    __shared__ uint32_t smGtCnt;
    __shared__ int32_t  smOutCnt;
    __shared__ int32_t  smEqRem;
    __shared__ int32_t  smWarpEq[16];
    __shared__ int32_t  smBlkEqTot;

    const float* scores = flat_scores + static_cast<size_t>(m) * kSplitKMaxGroups;
    uint32_t prefix = 0u;
    uint32_t k_rem  = static_cast<uint32_t>(kIdxGroupBudget);

    // Pass 1: Top 11 bits [31:21] (2048 bins), warp-coalesced atomics via __match_any_sync.
    smHist[tid]        = 0u;
    smHist[tid + 512]  = 0u;
    smHist[tid + 1024] = 0u;
    smHist[tid + 1536] = 0u;
    __syncthreads();
    for (int base = 0; base < upper; base += 512) {
        const int g = base + tid;
        const bool valid = (g < upper);
        const uint32_t key = valid ? float_to_ordered_u32(__ldg(scores + g)) : 0u;
        const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const uint32_t bin = key >> 21;
            const uint32_t eq  = __match_any_sync(active_mask, bin);
            if ((__ffs(eq) - 1) == lane) {
                atomicAdd(&smHist[bin], static_cast<uint32_t>(__popc(eq)));
            }
        }
    }
    __syncthreads();
    radix_find_bucket_desc_512t(smHist, smWarpSum, smBucket, smGtCnt, 2048, k_rem, tid, wid, lane);
    prefix |= (smBucket << 21);
    k_rem  -= smGtCnt;

    // Pass 2: Middle 11 bits [20:10] (2048 bins)
    smHist[tid]        = 0u;
    smHist[tid + 512]  = 0u;
    smHist[tid + 1024] = 0u;
    smHist[tid + 1536] = 0u;
    __syncthreads();
    const uint32_t p1 = prefix >> 21;
    for (int base = 0; base < upper; base += 512) {
        const int g = base + tid;
        const bool valid = (g < upper);
        const uint32_t key = valid ? float_to_ordered_u32(__ldg(scores + g)) : 0u;
        const bool hit = valid && ((key >> 21) == p1);
        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) {
            const uint32_t bin = (key >> 10) & 0x7FFu;
            const uint32_t eq  = __match_any_sync(hit_mask, bin);
            if ((__ffs(eq) - 1) == lane) {
                atomicAdd(&smHist[bin], static_cast<uint32_t>(__popc(eq)));
            }
        }
    }
    __syncthreads();
    radix_find_bucket_desc_512t(smHist, smWarpSum, smBucket, smGtCnt, 2048, k_rem, tid, wid, lane);
    prefix |= (smBucket << 10);
    k_rem  -= smGtCnt;

    // Pass 3: Bottom 10 bits [9:0] (1024 bins)
    smHist[tid]       = 0u;
    smHist[tid + 512] = 0u;
    __syncthreads();
    const uint32_t p2 = prefix >> 10;
    for (int base = 0; base < upper; base += 512) {
        const int g = base + tid;
        const bool valid = (g < upper);
        const uint32_t key = valid ? float_to_ordered_u32(__ldg(scores + g)) : 0u;
        const bool hit = valid && ((key >> 10) == p2);
        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) {
            const uint32_t bin = key & 0x3FFu;
            const uint32_t eq  = __match_any_sync(hit_mask, bin);
            if ((__ffs(eq) - 1) == lane) {
                atomicAdd(&smHist[bin], static_cast<uint32_t>(__popc(eq)));
            }
        }
    }
    __syncthreads();
    radix_find_bucket_desc_512t(smHist, smWarpSum, smBucket, smGtCnt, 1024, k_rem, tid, wid, lane);
    prefix |= smBucket;
    k_rem  -= smGtCnt;

    // Pass 4: Gather all (key > pivot) + exact k_rem smallest-ID ties (key == pivot)
    if (tid == 0) {
        smOutCnt = 0;
        smEqRem  = static_cast<int32_t>(k_rem);
    }
    __syncthreads();

    for (int base = 0; base < upper; base += 512) {
        const int g = base + tid;
        const bool valid_g = (g < upper);
        const uint32_t key = valid_g ? float_to_ordered_u32(__ldg(scores + g)) : 0u;
        const bool is_gt = valid_g && (key > prefix);
        const bool is_eq = valid_g && (key == prefix) && (smEqRem > 0);

        if (is_gt) {
            const int p = atomicAdd(&smOutCnt, 1);
            if (p < kIdxGroupBudget) smOutI[p] = g;
        }
        if (__syncthreads_or(is_eq)) {
            const uint32_t wm = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) smWarpEq[wid] = __popc(wm);
            __syncthreads();
            if (wid == 0 && lane < 16) {
                int val = smWarpEq[lane];
                int inc = val;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int n = __shfl_up_sync(0x0000FFFFu, inc, d, 16);
                    if (lane >= d) inc += n;
                }
                smWarpEq[lane] = inc - val;
                if (lane == 15) smBlkEqTot = inc;
            }
            __syncthreads();

            const int rem = smEqRem;
            if (is_eq) {
                const int eq_rank = smWarpEq[wid] + __popc(wm & ((1u << lane) - 1u));
                if (eq_rank < rem) {
                    const int p = atomicAdd(&smOutCnt, 1);
                    if (p < kIdxGroupBudget) smOutI[p] = g;
                }
            }
            __syncthreads();
            if (tid == 0) {
                smEqRem = (rem > smBlkEqTot) ? (rem - smBlkEqTot) : 0;
            }
            __syncthreads();
        }
    }
    __syncthreads();

    // Final ascending sort of exact top-511 group IDs.
    if (tid == kIdxGroupBudget) {
        smOutI[kIdxGroupBudget] = INT_MAX;
    }
    __syncthreads();
    bitonic512_asc_id_cta(smOutI, tid, 512);

    if (tid < kIdxGroupBudget) {
        out_top511[static_cast<size_t>(m) * static_cast<size_t>(kIdxGroupBudget) + tid] = smOutI[tid];
    }
}

// ============================================================================
// Kernel 3C: WF-RegQ16 Multi-Query Zero-JIT Indexer (Prefill M > 8)
//   - 512 threads (16 warps = 16 queries/CTA -> 16x K-multicast in SMEM!)
//   - Plain 0-odd-UR cp.async.cg.shared.global, <= 16 MiB scratch, 0 spills!
// ============================================================================
struct alignas(128) WfRegQ16Smem {
    uint4   smK[2][64][8];   // 16,384 B
    float   smKSc[2][64];    //    512 B
    float   smW[16][16];     //  1,024 B
    float   smSortV[1024];   //  4,096 B
    int32_t smSortI[1024];   //  4,096 B
    int32_t smUpper[16];     //     64 B
    int32_t smCnt[16];       //     64 B
    float   smTau[16];       //     64 B
}; // Total = 26,304 B (~25.7 KiB <= 32 KiB, 0 spills)

__device__ __forceinline__ void regq16_load_k_stage(
    WfRegQ16Smem& S,
    const uint8_t* __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    int stg, int ti, int tid) {
    const int32_t phys_pg = (idx_page_table != nullptr) ? idx_page_table[ti] : ti;
    const bool pg_ok = (phys_pg >= 0);
    const uint8_t* page_ptr = paged_idx_pool_8448b +
                              static_cast<size_t>(pg_ok ? phys_pg : 0) *
                              static_cast<size_t>(kIdxPoolPageBytes);
    const int kr   = tid >> 3;
    const int kc16 = tid & 7;
    cp_async_16(&S.smK[stg][kr][kc16 ^ (kr & 7)],
                page_ptr + static_cast<size_t>(kr) * 128ULL + static_cast<size_t>(kc16) * 16ULL,
                pg_ok);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (tid < 64) {
        S.smKSc[stg][tid] = pg_ok ?
            reinterpret_cast<const float*>(page_ptr + kIdxPoolPageFp8Bytes)[tid] : 0.0f;
    }
}

__device__ __forceinline__ void regq16_init_sort512_query(
    WfRegQ16Smem& S, float* cand_v, int32_t* cand_i, int bid, int q, int tid) {
    const int slot_q = bid * 16 + q;
    float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
    int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;
    S.smSortV[tid] = cv[tid];
    S.smSortI[tid] = ci[tid];
    __syncthreads();
    bitonic512_desc_cta(S.smSortV, S.smSortI, tid, 512);
    if (tid == 511) {
        S.smSortV[511] = -FLT_MAX;
        S.smSortI[511] = -1;
    }
    __syncthreads();
    cv[tid] = S.smSortV[tid];
    ci[tid] = S.smSortI[tid];
    if (tid == 0) {
        S.smTau[q] = S.smSortV[kIdxGroupBudget - 1];
        S.smCnt[q] = 512;
    }
    __syncthreads();
}

__device__ __forceinline__ void regq16_compact_query(
    WfRegQ16Smem& S, float* cand_v, int32_t* cand_i, int32_t* out_top511,
    int bid, int m0, int M, int q, int tid, bool is_final) {
    const int mq = m0 + q;
    if (mq >= M || S.smUpper[q] <= kIdxGroupBudget) return;
    const int cnt    = S.smCnt[q];
    const int slot_q = bid * 16 + q;
    float*   cv = cand_v + static_cast<size_t>(slot_q) * 1024ULL;
    int32_t* ci = cand_i + static_cast<size_t>(slot_q) * 1024ULL;

    if (cnt > 512) {
        S.smSortV[tid] = cv[tid];
        S.smSortI[tid] = ci[tid];
        const int i2 = tid + 512;
        S.smSortV[i2] = (i2 < cnt) ? cv[i2] : -FLT_MAX;
        S.smSortI[i2] = (i2 < cnt) ? ci[i2] : -1;
        __syncthreads();
        bitonic512_desc_cta(S.smSortV + 512, S.smSortI + 512, tid, 512);
        const int j = 511 - tid;
        if (idx_gt(S.smSortV[512 + j], S.smSortI[512 + j], S.smSortV[tid], S.smSortI[tid])) {
            S.smSortV[tid] = S.smSortV[512 + j];
            S.smSortI[tid] = S.smSortI[512 + j];
        }
        __syncthreads();
        bitonic512_desc_cta(S.smSortV, S.smSortI, tid, 512);
        if (!is_final) {
            if (tid == 511) {
                S.smSortV[511] = -FLT_MAX;
                S.smSortI[511] = -1;
            }
            __syncthreads();
            cv[tid] = S.smSortV[tid];
            ci[tid] = S.smSortI[tid];
            if (tid == 0) {
                S.smTau[q] = S.smSortV[kIdxGroupBudget - 1];
                S.smCnt[q] = 512;
            }
            __syncthreads();
            return;
        }
    } else if (is_final) {
        S.smSortI[tid] = ci[tid];
        __syncthreads();
    } else {
        return;
    }

    if (tid == kIdxGroupBudget) {
        S.smSortI[kIdxGroupBudget] = INT_MAX;
    }
    __syncthreads();
    bitonic512_asc_id_cta(S.smSortI, tid, 512);
    if (tid < kIdxGroupBudget) {
        out_top511[static_cast<size_t>(mq) * static_cast<size_t>(kIdxGroupBudget) + tid] = S.smSortI[tid];
    }
    __syncthreads();
}

template <bool kGraphMode>
__global__ __launch_bounds__(512, 1)
void indexer_score_topk511_regq16_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float*   __restrict__ w_eff,
    const uint8_t* __restrict__ paged_idx_pool_8448b,
    const int32_t* __restrict__ idx_page_table,
    const int32_t* __restrict__ pos_or_kv_len,
    int32_t*       __restrict__ out_top511,
    float*         __restrict__ cand_v,
    int32_t*       __restrict__ cand_i,
    int M) {

    __shared__ WfRegQ16Smem S;

    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int n_grps  = (M + 15) >> 4;
    const int ldm_row = lane & 15;
    const int ldm_c16 = (lane >> 4) & 1;

    for (int grp = bid; grp < n_grps; grp += static_cast<int>(gridDim.x)) {
        const int m0 = grp * 16;
        if (tid < 16) {
            const int mq = m0 + tid;
            const int32_t p = (mq < M)
                ? (kGraphMode ? ((*pos_or_kv_len - M) + mq) : pos_or_kv_len[mq])
                : -1;
            S.smUpper[tid] = (p > 0) ? (p >> 2) : 0;
            S.smCnt[tid]   = 0;
            S.smTau[tid]   = -FLT_MAX;
        }
        __syncthreads();

        const int my_mq    = m0 + wid;
        const int my_upper = S.smUpper[wid];
        if (my_mq < M && my_upper <= kIdxGroupBudget) {
            int32_t* dst = out_top511 + static_cast<size_t>(my_mq) * static_cast<size_t>(kIdxGroupBudget);
            for (int i = lane; i < kIdxGroupBudget; i += 32) {
                dst[i] = (i < my_upper) ? i : -1;
            }
        }

        int max_upper = 0;
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            if (S.smUpper[q] > max_upper) max_upper = S.smUpper[q];
        }
        if (max_upper <= kIdxGroupBudget) {
            __syncthreads();
            continue;
        }

        const int n_tiles = (max_upper + 63) >> 6;
        regq16_load_k_stage(S, paged_idx_pool_8448b, idx_page_table, 0, 0, tid);

        const bool my_act = (my_mq < M && my_upper > kIdxGroupBudget);
        uint32_t q_b0[2][4], q_b1[2][4];
        if (my_act) {
            const uint8_t* qp = q_fp8 + static_cast<size_t>(my_mq) * 16ULL * 128ULL;
            if (lane < 16) {
                S.smW[wid][lane] = __ldg(w_eff + static_cast<size_t>(my_mq) * 16ULL + lane);
            }
            #pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                const uint32_t* qr = reinterpret_cast<const uint32_t*>(
                    qp + static_cast<size_t>(hb * 8 + g) * 128ULL);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    q_b0[hb][ks] = __ldg(qr + ks * 8 + t);
                    q_b1[hb][ks] = __ldg(qr + ks * 8 + 4 + t);
                }
            }
        } else {
            if (lane < 16) S.smW[wid][lane] = 0.0f;
            #pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    q_b0[hb][ks] = 0u;
                    q_b1[hb][ks] = 0u;
                }
            }
        }

        float*   my_cv = my_act ? (cand_v + static_cast<size_t>(bid * 16 + wid) * 1024ULL) : nullptr;
        int32_t* my_ci = my_act ? (cand_i + static_cast<size_t>(bid * 16 + wid) * 1024ULL) : nullptr;
        float    my_tau = -FLT_MAX;
        int      my_cnt = 0;

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        for (int ti = 0; ti < n_tiles; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            const int k0  = ti * 64;

            if (ti + 1 < n_tiles) {
                regq16_load_k_stage(S, paged_idx_pool_8448b, idx_page_table, nxt, ti + 1, tid);
            }

            if (my_act && k0 < my_upper) {
                float my_sc0 = 0.0f;
                float my_sc1 = 0.0f;
                #pragma unroll 1
                for (int kb = 0; kb < 4; ++kb) {
                    const int kr_ld = kb * 16 + ldm_row;
                    float sc_lo = 0.0f;
                    float sc_hi = 0.0f;
                    #pragma unroll
                    for (int hb = 0; hb < 2; ++hb) {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &S.smK[cur][kr_ld][(ks * 2 + ldm_c16) ^ (kr_ld & 7)]);
                            mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, q_b0[hb][ks], q_b1[hb][ks]);
                        }
                        const float wl = S.smW[wid][hb * 8 + t * 2];
                        const float wh = S.smW[wid][hb * 8 + t * 2 + 1];
                        sc_lo = fmaf(fmaxf(d0, 0.0f), wl, fmaf(fmaxf(d1, 0.0f), wh, sc_lo));
                        sc_hi = fmaf(fmaxf(d2, 0.0f), wl, fmaf(fmaxf(d3, 0.0f), wh, sc_hi));
                    }
                    sc_lo += __shfl_xor_sync(0xFFFFFFFFu, sc_lo, 1);
                    sc_lo += __shfl_xor_sync(0xFFFFFFFFu, sc_lo, 2);
                    sc_hi += __shfl_xor_sync(0xFFFFFFFFu, sc_hi, 1);
                    sc_hi += __shfl_xor_sync(0xFFFFFFFFu, sc_hi, 2);
                    if (t == kb) {
                        my_sc0 = sc_lo * S.smKSc[cur][kb * 16 + g];
                        my_sc1 = sc_hi * S.smKSc[cur][kb * 16 + g + 8];
                    }
                }

                const int kt0 = k0 + t * 16 + g;
                const int kt1 = kt0 + 8;
                if (ti < 8) {
                    my_cv[k0 + t * 16 + g]     = my_sc0;
                    my_ci[k0 + t * 16 + g]     = kt0;
                    my_cv[k0 + t * 16 + g + 8] = my_sc1;
                    my_ci[k0 + t * 16 + g + 8] = kt1;
                    my_cnt = k0 + 64;
                } else {
                    const bool keep0 = (kt0 < my_upper) && (my_sc0 > my_tau);
                    const uint32_t mask0 = __ballot_sync(0xFFFFFFFFu, keep0);
                    if (mask0 != 0u) {
                        if (keep0) {
                            const int pos = my_cnt + __popc(mask0 & ((1u << lane) - 1u));
                            if (pos < 1024) { my_cv[pos] = my_sc0; my_ci[pos] = kt0; }
                        }
                        my_cnt += __popc(mask0);
                    }
                    const bool keep1 = (kt1 < my_upper) && (my_sc1 > my_tau);
                    const uint32_t mask1 = __ballot_sync(0xFFFFFFFFu, keep1);
                    if (mask1 != 0u) {
                        if (keep1) {
                            const int pos = my_cnt + __popc(mask1 & ((1u << lane) - 1u));
                            if (pos < 1024) { my_cv[pos] = my_sc1; my_ci[pos] = kt1; }
                        }
                        my_cnt += __popc(mask1);
                    }
                }
            }

            if (ti + 1 < n_tiles) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }

            if (ti == 7) {
                if (lane == 0) S.smCnt[wid] = my_cnt;
                __syncthreads();
                for (int q = 0; q < 16; ++q) {
                    if (m0 + q < M && S.smUpper[q] > kIdxGroupBudget) {
                        regq16_init_sort512_query(S, cand_v, cand_i, bid, q, tid);
                    }
                }
                my_cnt = S.smCnt[wid];
                my_tau = S.smTau[wid];
            } else if (ti > 7) {
                if (lane == 0) S.smCnt[wid] = my_cnt;
                __syncthreads();
                bool any_compact = false;
                #pragma unroll
                for (int q = 0; q < 16; ++q) {
                    if (S.smCnt[q] > 960) any_compact = true;
                }
                if (any_compact) {
                    for (int q = 0; q < 16; ++q) {
                        if (S.smCnt[q] > 960) {
                            regq16_compact_query(S, cand_v, cand_i, out_top511, bid, m0, M, q, tid, false);
                        }
                    }
                    my_cnt = S.smCnt[wid];
                    my_tau = S.smTau[wid];
                }
            } else {
                __syncthreads();
            }
        }

        if (lane == 0) S.smCnt[wid] = my_cnt;
        __syncthreads();
        for (int q = 0; q < 16; ++q) {
            if (m0 + q < M && S.smUpper[q] > kIdxGroupBudget) {
                regq16_compact_query(S, cand_v, cand_i, out_top511, bid, m0, M, q, tid, true);
            }
        }
    }
}

template <bool kGraphMode>
int dispatch_indexer_score_topk511(const uint8_t* q_fp8,
                                   const float* w_eff_f32,
                                   const uint8_t* paged_idx_pool_8448b,
                                   const int32_t* idx_page_table,
                                   const int32_t* pos_or_kv_len,
                                   int32_t* out_top511_groups,
                                   void* scratch,
                                   int M,
                                   cudaStream_t s) {
    if (M <= 0) return 0;

    if (scratch != nullptr && M <= 8) {
        // Multi-CTA Flat-Score Split-K + Exact 3-Pass Radix Top-511 (<= 8 MiB scratch @ 1M ctx)!
        const int num_splits = (M == 1) ? 128 : ((M == 2) ? 64 : 32);
        float* flat_scores = static_cast<float*>(scratch);

        dim3 grid1(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(M));
        indexer_score_topk511_splitk_stage1_kernel<kGraphMode><<<grid1, 128, 0, s>>>(
            q_fp8, w_eff_f32, paged_idx_pool_8448b, idx_page_table,
            pos_or_kv_len, out_top511_groups, flat_scores, M, num_splits);
        CUDA_CHECK_RET(cudaGetLastError());

        indexer_score_topk511_splitk_merge_kernel<kGraphMode><<<static_cast<unsigned int>(M), 512, 0, s>>>(
            pos_or_kv_len, flat_scores, out_top511_groups, M);
        CUDA_CHECK_RET(cudaGetLastError());
        return 0;
    }

    if (scratch != nullptr && M > 8) {
        const int n_grps = (M + 15) / 16;
        // Cap persistent CTAs at 128 -> 128 * 16 * 1024 * 8 B = 16 MiB (fits 32 MiB d_idx_work).
        const int grid_x = (n_grps < 128) ? n_grps : 128;
        const size_t cand_elems = static_cast<size_t>(grid_x) * 16ULL * 1024ULL;
        float*   cand_v = static_cast<float*>(scratch);
        int32_t* cand_i = reinterpret_cast<int32_t*>(cand_v + cand_elems);
        indexer_score_topk511_regq16_kernel<kGraphMode><<<static_cast<unsigned int>(grid_x), 512, 0, s>>>(
            q_fp8, w_eff_f32, paged_idx_pool_8448b, idx_page_table,
            pos_or_kv_len, out_top511_groups, cand_v, cand_i, M);
        CUDA_CHECK_RET(cudaGetLastError());
        return 0;
    }

    indexer_score_topk511_single_kernel<kGraphMode><<<static_cast<unsigned int>(M), 128, 0, s>>>(
        q_fp8, w_eff_f32, paged_idx_pool_8448b, idx_page_table,
        pos_or_kv_len, out_top511_groups, M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

} // namespace

int indexer_compress_fwht_fp8(const void* k_tok_4grp_bf16,
                              const float* w_key_val_f32,
                              const float* w_key_gate_f32,
                              const float* intra_group_ape_f32,
                              const float* key_norm_w_f32,
                              const int32_t* grp_start_pos,
                              uint8_t* paged_idx_pool_8448b,
                              const int32_t* idx_page_table,
                              int first_group_id,
                              int num_new_groups,
                              cudaStream_t s) {
    if (num_new_groups <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(num_new_groups));
    dim3 block(128);
    indexer_compress_fwht_fp8_kernel<<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(k_tok_4grp_bf16),
        w_key_val_f32,
        w_key_gate_f32,
        intra_group_ape_f32,
        key_norm_w_f32,
        grp_start_pos,
        paged_idx_pool_8448b,
        idx_page_table,
        first_group_id,
        num_new_groups);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int indexer_compress_fwht_fp8_graph(const void* k_tok_bf16,
                                    float* d_tail_ring_16x131,
                                    const float* w_key_val_f32,
                                    const float* w_key_gate_f32,
                                    const float* intra_group_ape_f32,
                                    const float* key_norm_w_f32,
                                    const int32_t* d_start_pos,
                                    uint8_t* paged_idx_pool_8448b,
                                    const int32_t* idx_page_table,
                                    int M,
                                    cudaStream_t s) {
    if (M <= 0) return 0;
    const int max_new_groups = (M + kIdxCompressRatio - 1) / kIdxCompressRatio;
    indexer_compress_fwht_fp8_graph_kernel<<<static_cast<unsigned int>(max_new_groups), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(k_tok_bf16),
        d_tail_ring_16x131,
        w_key_val_f32,
        w_key_gate_f32,
        intra_group_ape_f32,
        key_norm_w_f32,
        d_start_pos,
        paged_idx_pool_8448b,
        idx_page_table,
        M);
    CUDA_CHECK_RET(cudaGetLastError());

    const int write_count = (M < kIdxTailRingCap) ? M : kIdxTailRingCap;
    const int first_m = M - write_count;
    indexer_update_tail_ring_graph_kernel<<<static_cast<unsigned int>(write_count), 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(k_tok_bf16),
        d_tail_ring_16x131,
        d_start_pos,
        M,
        first_m);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int indexer_q_fwht_fp8(const void* q_idx_bf16,
                       const void* head_w_bf16,
                       const int32_t* positions,
                       uint8_t* out_q_fp8,
                       float* out_w_eff_f32,
                       int M,
                       cudaStream_t s) {
    if (M <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(M));
    dim3 block(512);
    indexer_q_fwht_fp8_kernel<<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(q_idx_bf16),
        static_cast<const __nv_bfloat16*>(head_w_bf16),
        positions,
        out_q_fp8,
        out_w_eff_f32,
        M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int indexer_score_topk511(const uint8_t* q_fp8,
                          const float* w_eff_f32,
                          const uint8_t* paged_idx_pool_8448b,
                          const int32_t* idx_page_table,
                          const int32_t* positions,
                          int32_t* out_top511_groups,
                          void* scratch,
                          int M,
                          cudaStream_t s) {
    return dispatch_indexer_score_topk511<false>(
        q_fp8, w_eff_f32, paged_idx_pool_8448b, idx_page_table,
        positions, out_top511_groups, scratch, M, s);
}

int indexer_score_topk511_graph(const uint8_t* q_fp8,
                                const float* w_eff_f32,
                                const uint8_t* paged_idx_pool_8448b,
                                const int32_t* idx_page_table,
                                const int32_t* d_kv_len,
                                int32_t* out_top511_groups,
                                void* scratch,
                                int M,
                                cudaStream_t s) {
    return dispatch_indexer_score_topk511<true>(
        q_fp8, w_eff_f32, paged_idx_pool_8448b, idx_page_table,
        d_kv_len, out_top511_groups, scratch, M, s);
}

} // namespace hy41
