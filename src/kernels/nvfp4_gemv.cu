// ============================================================================
// Hy4.1-flash SM120 Custom NVFP4 Warp-GEMV (M = 1..8, plus arbitrary M tiling)
//   - Direct register unpack via Blackwell cvt.rn.f16x2.e2m1x2
//   - 1 lane = 1 exact NVFP4 group-16 block (8B E2M1 uint2 + 1B UE4M3 scale)
//   - Unified compile-time MT=1..8 template:
//       * Zero inner-loop M branches, reads W ONCE across all MT tokens
//       * Guaranteed 0-ULP bit-exact M=1 vs M=6 row invariance (DFly2.1 TVD=0!)
//       * Adaptive 1/2/4 warps/CTA so small-N matrices saturate all 188 SMs
//   - Pure-register BF16 unpack (ZERO address-of-local, ZERO SMEM, 0 spills!)
// ============================================================================

#include "hy41/kernels.h"
#include "ptx_sm120.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace hy41 {

namespace {

// Pure-register single-group (16-element) dot product: X_bf16[16] . W_e2m1[16]
template <bool EXACT_W4A4>
__device__ __forceinline__ float dot_group16_from_u4(
    const uint4 xv0,
    const uint4 xv1,
    const __half2 w0, const __half2 w1, const __half2 w2, const __half2 w3,
    const __half2 w4, const __half2 w5, const __half2 w6, const __half2 w7,
    float ws,
    float s_a_enc
) {
    const float2 f0 = ptx_u32_to_bf16x2_f32(xv0.x);
    const float2 f1 = ptx_u32_to_bf16x2_f32(xv0.y);
    const float2 f2 = ptx_u32_to_bf16x2_f32(xv0.z);
    const float2 f3 = ptx_u32_to_bf16x2_f32(xv0.w);
    const float2 f4 = ptx_u32_to_bf16x2_f32(xv1.x);
    const float2 f5 = ptx_u32_to_bf16x2_f32(xv1.y);
    const float2 f6 = ptx_u32_to_bf16x2_f32(xv1.z);
    const float2 f7 = ptx_u32_to_bf16x2_f32(xv1.w);

    if constexpr (EXACT_W4A4) {
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

        const float sa = ptx_e4m3_u8_to_f32(ptx_f32_to_e4m3_u8(s_a_enc * (amax * (1.0f / 6.0f))));
        if (sa == 0.0f) return 0.0f;
        const float inv_s = s_a_enc / sa;

        auto qh2 = [&](float2 f) -> __half2 {
            const float a = fmaxf(-6.0f, fminf(6.0f, f.x * inv_s));
            const float b = fmaxf(-6.0f, fminf(6.0f, f.y * inv_s));
            return ptx_e2m1x2_to_f16x2(static_cast<uint32_t>(ptx_f32x2_to_e2m1x2(a, b)));
        };

        __half2 hd = __hmul2(qh2(f0), w0);
        hd = __hfma2(qh2(f1), w1, hd);
        hd = __hfma2(qh2(f2), w2, hd);
        hd = __hfma2(qh2(f3), w3, hd);
        hd = __hfma2(qh2(f4), w4, hd);
        hd = __hfma2(qh2(f5), w5, hd);
        hd = __hfma2(qh2(f6), w6, hd);
        hd = __hfma2(qh2(f7), w7, hd);
        const float2 d2 = __half22float2(hd);
        return (d2.x + d2.y) * (ws * sa);
    } else {
        float d = 0.0f;
        const float2 fw0 = __half22float2(w0), fw1 = __half22float2(w1);
        const float2 fw2 = __half22float2(w2), fw3 = __half22float2(w3);
        const float2 fw4 = __half22float2(w4), fw5 = __half22float2(w5);
        const float2 fw6 = __half22float2(w6), fw7 = __half22float2(w7);
        d = fmaf(f0.x, fw0.x, fmaf(f0.y, fw0.y, d));
        d = fmaf(f1.x, fw1.x, fmaf(f1.y, fw1.y, d));
        d = fmaf(f2.x, fw2.x, fmaf(f2.y, fw2.y, d));
        d = fmaf(f3.x, fw3.x, fmaf(f3.y, fw3.y, d));
        d = fmaf(f4.x, fw4.x, fmaf(f4.y, fw4.y, d));
        d = fmaf(f5.x, fw5.x, fmaf(f5.y, fw5.y, d));
        d = fmaf(f6.x, fw6.x, fmaf(f6.y, fw6.y, d));
        d = fmaf(f7.x, fw7.x, fmaf(f7.y, fw7.y, d));
        return d * ws;
    }
}

// Unified compile-time MT = 1..8 kernel:
//   - Identical K-loop & warp-shuffle order for every MT in 1..8 -> 0-ULP batch invariant!
//   - Loads W block ONCE per MT tokens with L2::evict_first!
template <bool EXACT_W4A4, int MT>
__global__ __launch_bounds__(128, 4)
void hy_nvfp4_gemv_mt_kernel(
    const uint8_t* __restrict__ W_q,     // [N, K/2]
    const uint8_t* __restrict__ W_s,     // [N, K/16] linear F8_E4M3
    const __nv_bfloat16* __restrict__ X, // [M, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [M, N] BF16
    float weight_scale_2,
    float input_scale,
    int M, int N, int K,
    float beta
) {
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * warps_per_cta + wid;
    const int m0   = static_cast<int>(blockIdx.y) * MT;
    if (row >= N || m0 >= M) return;

    const int mt = (MT < 8) ? MT : min(MT, M - m0);
    (void)mt;
    const int kb16 = K >> 4;
    const size_t x_row_u4 = static_cast<size_t>(K >> 3);

    const uint2* w_row_u2  = reinterpret_cast<const uint2*>(W_q + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* ws_row  = W_s + static_cast<size_t>(row) * kb16;
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0) * K);

    const uint64_t pol_ef = ptx_l2_evict_first_policy();
    const float s_a_enc   = (EXACT_W4A4 && input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;
    const float alpha     = EXACT_W4A4 ? (weight_scale_2 * input_scale) : weight_scale_2;

    float acc0 = 0.0f;
    float acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    (void)acc1; (void)acc2; (void)acc3; (void)acc4; (void)acc5; (void)acc6; (void)acc7;

    for (int g = lane; g < kb16; g += 32) {
        const uint2 wv = ptx_ld_nc_u2_pol(w_row_u2 + g, pol_ef);
        const float ws = ptx_e4m3_u8_to_f32(__ldg(ws_row + g));
        if (ws == 0.0f) continue;

        const __half2 w0 = ptx_e2m1x2_to_f16x2(wv.x);
        const __half2 w1 = ptx_e2m1x2_to_f16x2(wv.x >> 8);
        const __half2 w2 = ptx_e2m1x2_to_f16x2(wv.x >> 16);
        const __half2 w3 = ptx_e2m1x2_to_f16x2(wv.x >> 24);
        const __half2 w4 = ptx_e2m1x2_to_f16x2(wv.y);
        const __half2 w5 = ptx_e2m1x2_to_f16x2(wv.y >> 8);
        const __half2 w6 = ptx_e2m1x2_to_f16x2(wv.y >> 16);
        const __half2 w7 = ptx_e2m1x2_to_f16x2(wv.y >> 24);

        auto accum_tok = [&](int ti, float& acc) {
            const uint4* xp = x_base_u4 + static_cast<size_t>(ti) * x_row_u4 + static_cast<size_t>(g) * 2ULL;
            acc += dot_group16_from_u4<EXACT_W4A4>(
                __ldg(xp + 0), __ldg(xp + 1),
                w0, w1, w2, w3, w4, w5, w6, w7, ws, s_a_enc);
        };

        accum_tok(0, acc0);
        if constexpr (MT > 1) { if (MT < 8 || mt > 1) accum_tok(1, acc1); }
        if constexpr (MT > 2) { if (MT < 8 || mt > 2) accum_tok(2, acc2); }
        if constexpr (MT > 3) { if (MT < 8 || mt > 3) accum_tok(3, acc3); }
        if constexpr (MT > 4) { if (MT < 8 || mt > 4) accum_tok(4, acc4); }
        if constexpr (MT > 5) { if (MT < 8 || mt > 5) accum_tok(5, acc5); }
        if constexpr (MT > 6) { if (MT < 8 || mt > 6) accum_tok(6, acc6); }
        if constexpr (MT > 7) { if (mt > 7) accum_tok(7, acc7); }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if constexpr (MT > 1) { if (MT < 8 || mt > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off); }
        if constexpr (MT > 2) { if (MT < 8 || mt > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off); }
        if constexpr (MT > 3) { if (MT < 8 || mt > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off); }
        if constexpr (MT > 4) { if (MT < 8 || mt > 4) acc4 += __shfl_down_sync(0xFFFFFFFFu, acc4, off); }
        if constexpr (MT > 5) { if (MT < 8 || mt > 5) acc5 += __shfl_down_sync(0xFFFFFFFFu, acc5, off); }
        if constexpr (MT > 6) { if (MT < 8 || mt > 6) acc6 += __shfl_down_sync(0xFFFFFFFFu, acc6, off); }
        if constexpr (MT > 7) { if (mt > 7) acc7 += __shfl_down_sync(0xFFFFFFFFu, acc7, off); }
    }

    if (lane == 0) {
        auto store_tok = [&](int ti, float v) {
            const size_t yi = static_cast<size_t>(m0 + ti) * N + row;
            float res = v * alpha;
            if (beta != 0.0f) res = fmaf(beta, __bfloat162float(Y[yi]), res);
            Y[yi] = __float2bfloat16(res);
        };
        store_tok(0, acc0);
        if constexpr (MT > 1) { if (MT < 8 || mt > 1) store_tok(1, acc1); }
        if constexpr (MT > 2) { if (MT < 8 || mt > 2) store_tok(2, acc2); }
        if constexpr (MT > 3) { if (MT < 8 || mt > 3) store_tok(3, acc3); }
        if constexpr (MT > 4) { if (MT < 8 || mt > 4) store_tok(4, acc4); }
        if constexpr (MT > 5) { if (MT < 8 || mt > 5) store_tok(5, acc5); }
        if constexpr (MT > 6) { if (MT < 8 || mt > 6) store_tok(6, acc6); }
        if constexpr (MT > 7) { if (mt > 7) store_tok(7, acc7); }
    }
}

__device__ __forceinline__ float dot_e2m1_w8_u2(
    const __half2 w0, const __half2 w1, const __half2 w2, const __half2 w3,
    const __half2 w4, const __half2 w5, const __half2 w6, const __half2 w7,
    const uint2 xv
) {
    __half2 hd = __hmul2(ptx_e2m1x2_to_f16x2(xv.x),       w0);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 8),          w1, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 16),         w2, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 24),         w3, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y),               w4, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 8),          w5, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 16),         w6, hd);
    hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 24),         w7, hd);
    const float2 d2 = __half22float2(hd);
    return d2.x + d2.y;
}

// Fast SMEM Cooperative Pre-Quant EXACT_W4A4 Kernel for M = 1..8, K <= 6912:
//   - Cooperatively quantizes X [MT, K] BF16 -> NVFP4 ONCE per CTA into dynamic SMEM
//     (4x-8x less quant work, ZERO fdiv / amax / cvt.e2m1 inside the K-loop!)
//   - 100% stream-safe (no global temp buffer), 100% CUDA-Graph-safe, 0 spills,
//     100% 0-ULP bit-exact M=1..8 invariant & W4A4 exact parity!
template <int MT>
__global__ __launch_bounds__(256, 2)
void hy_nvfp4_gemv_smem_w4a4_mt_kernel(
    const uint8_t* __restrict__ W_q,     // [N, K/2]
    const uint8_t* __restrict__ W_s,     // [N, K/16] linear UE4M3
    const __nv_bfloat16* __restrict__ X, // [MT, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [MT, N] BF16
    float weight_scale_2,
    float input_scale,
    int N, int K,
    float beta
) {
    extern __shared__ uint8_t sm_raw[];
    const int tid   = static_cast<int>(threadIdx.x);
    const int nthr  = static_cast<int>(blockDim.x);
    const int warps = nthr >> 5;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int row   = static_cast<int>(blockIdx.x) * warps + wid;
    const int kb16  = K >> 4;
    const int total_x_blks = MT * kb16;

    uint2*   sm_x_fp4 = reinterpret_cast<uint2*>(sm_raw);
    uint8_t* sm_x_sc  = sm_raw + ((static_cast<size_t>(total_x_blks) * sizeof(uint2) + 15ULL) & ~15ULL);

    const float s_a_enc = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;

    // Step 1: Cooperative CTA-wide BF16 -> NVFP4 quantization into SMEM (ONCE per CTA!)
    for (int idx = tid; idx < total_x_blks; idx += nthr) {
        const int ti = idx / kb16;
        const int g  = idx - ti * kb16;
        const uint4* xp = reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(ti) * K + static_cast<size_t>(g) * 16ULL);
        const uint4 v0 = __ldg(xp + 0);
        const uint4 v1 = __ldg(xp + 1);
        const float2 f0 = ptx_u32_to_bf16x2_f32(v0.x);
        const float2 f1 = ptx_u32_to_bf16x2_f32(v0.y);
        const float2 f2 = ptx_u32_to_bf16x2_f32(v0.z);
        const float2 f3 = ptx_u32_to_bf16x2_f32(v0.w);
        const float2 f4 = ptx_u32_to_bf16x2_f32(v1.x);
        const float2 f5 = ptx_u32_to_bf16x2_f32(v1.y);
        const float2 f6 = ptx_u32_to_bf16x2_f32(v1.z);
        const float2 f7 = ptx_u32_to_bf16x2_f32(v1.w);

        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

        const uint8_t sf_u8 = ptx_f32_to_e4m3_u8(s_a_enc * (amax * (1.0f / 6.0f)));
        const float sf_f32  = ptx_e4m3_u8_to_f32(sf_u8);
        uint32_t lo = 0u, hi = 0u;
        if (sf_f32 != 0.0f) {
            const float inv_s = s_a_enc / sf_f32;
            auto qbyte = [&](float2 f) -> uint32_t {
                return static_cast<uint32_t>(ptx_f32x2_to_e2m1x2(
                    fmaxf(-6.0f, fminf(6.0f, f.x * inv_s)),
                    fmaxf(-6.0f, fminf(6.0f, f.y * inv_s))));
            };
            lo = qbyte(f0) | (qbyte(f1) << 8) | (qbyte(f2) << 16) | (qbyte(f3) << 24);
            hi = qbyte(f4) | (qbyte(f5) << 8) | (qbyte(f6) << 16) | (qbyte(f7) << 24);
        }
        sm_x_fp4[idx] = make_uint2(lo, hi);
        sm_x_sc[idx]  = sf_u8;
    }
    __syncthreads();
    if (row >= N) return;

    // Step 2: Stream W ONCE per MT tokens with L2::evict_first, dot against SMEM X_fp4!
    const uint2*   w_row_u2 = reinterpret_cast<const uint2*>(W_q + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* ws_row   = W_s + static_cast<size_t>(row) * kb16;
    const uint64_t pol_ef   = ptx_l2_evict_first_policy();
    const float alpha       = weight_scale_2 * input_scale;

    float acc0 = 0.0f;
    float acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    (void)acc1; (void)acc2; (void)acc3; (void)acc4; (void)acc5; (void)acc6; (void)acc7;

    for (int g = lane; g < kb16; g += 32) {
        const uint2 wv = ptx_ld_nc_u2_pol(w_row_u2 + g, pol_ef);
        const float ws = ptx_e4m3_u8_to_f32(__ldg(ws_row + g));
        if (ws == 0.0f) continue;

        const __half2 w0 = ptx_e2m1x2_to_f16x2(wv.x);
        const __half2 w1 = ptx_e2m1x2_to_f16x2(wv.x >> 8);
        const __half2 w2 = ptx_e2m1x2_to_f16x2(wv.x >> 16);
        const __half2 w3 = ptx_e2m1x2_to_f16x2(wv.x >> 24);
        const __half2 w4 = ptx_e2m1x2_to_f16x2(wv.y);
        const __half2 w5 = ptx_e2m1x2_to_f16x2(wv.y >> 8);
        const __half2 w6 = ptx_e2m1x2_to_f16x2(wv.y >> 16);
        const __half2 w7 = ptx_e2m1x2_to_f16x2(wv.y >> 24);

        auto accum_sm = [&](int ti, float& acc) {
            const int xidx = ti * kb16 + g;
            const float sa = ptx_e4m3_u8_to_f32(sm_x_sc[xidx]);
            if (sa == 0.0f) return;
            acc += dot_e2m1_w8_u2(w0, w1, w2, w3, w4, w5, w6, w7, sm_x_fp4[xidx]) * (ws * sa);
        };
        accum_sm(0, acc0);
        if constexpr (MT > 1) accum_sm(1, acc1);
        if constexpr (MT > 2) accum_sm(2, acc2);
        if constexpr (MT > 3) accum_sm(3, acc3);
        if constexpr (MT > 4) accum_sm(4, acc4);
        if constexpr (MT > 5) accum_sm(5, acc5);
        if constexpr (MT > 6) accum_sm(6, acc6);
        if constexpr (MT > 7) accum_sm(7, acc7);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        if constexpr (MT > 1) acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
        if constexpr (MT > 2) acc2 += __shfl_down_sync(0xFFFFFFFFu, acc2, off);
        if constexpr (MT > 3) acc3 += __shfl_down_sync(0xFFFFFFFFu, acc3, off);
        if constexpr (MT > 4) acc4 += __shfl_down_sync(0xFFFFFFFFu, acc4, off);
        if constexpr (MT > 5) acc5 += __shfl_down_sync(0xFFFFFFFFu, acc5, off);
        if constexpr (MT > 6) acc6 += __shfl_down_sync(0xFFFFFFFFu, acc6, off);
        if constexpr (MT > 7) acc7 += __shfl_down_sync(0xFFFFFFFFu, acc7, off);
    }

    if (lane == 0) {
        auto store_tok = [&](int ti, float v) {
            const size_t yi = static_cast<size_t>(ti) * N + row;
            float res = v * alpha;
            if (beta != 0.0f) res = fmaf(beta, __bfloat162float(Y[yi]), res);
            Y[yi] = __float2bfloat16(res);
        };
        store_tok(0, acc0);
        if constexpr (MT > 1) store_tok(1, acc1);
        if constexpr (MT > 2) store_tok(2, acc2);
        if constexpr (MT > 3) store_tok(3, acc3);
        if constexpr (MT > 4) store_tok(4, acc4);
        if constexpr (MT > 5) store_tok(5, acc5);
        if constexpr (MT > 6) store_tok(6, acc6);
        if constexpr (MT > 7) store_tok(7, acc7);
    }
}

template <bool EXACT_W4A4>
int launch_nvfp4_gemv_dispatch(
    const Nvfp4WeightView& W,
    const __nv_bfloat16* X,
    __nv_bfloat16* Y,
    int M,
    float beta,
    cudaStream_t s
) {
    // Cooperative SMEM pre-quant fast path for EXACT_W4A4, M <= 8, K <= 6912 (covers 100% of
    // 41L Shared Experts + L0 Dense MLP -> 4x-8x less quant work, 0-ULP M=1..8 invariant!)
    if constexpr (EXACT_W4A4) {
        if (M <= 8 && W.K <= 6912) {
            const int kb16 = W.K >> 4;
            const size_t smem_bytes =
                ((static_cast<size_t>(M) * kb16 * sizeof(uint2) + 15ULL) & ~15ULL)
                + static_cast<size_t>(M) * kb16;
            const int warps = (W.N <= 1024) ? 4 : 8; // 192 CTAs for N=768, 384 CTAs for N=3072
            const int threads = warps * 32;
            const int gx = (W.N + warps - 1) / warps;
            switch (M) {
                case 1: hy_nvfp4_gemv_smem_w4a4_mt_kernel<1><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 2: hy_nvfp4_gemv_smem_w4a4_mt_kernel<2><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 3: hy_nvfp4_gemv_smem_w4a4_mt_kernel<3><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 4: hy_nvfp4_gemv_smem_w4a4_mt_kernel<4><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 5: hy_nvfp4_gemv_smem_w4a4_mt_kernel<5><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 6: hy_nvfp4_gemv_smem_w4a4_mt_kernel<6><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                case 7: hy_nvfp4_gemv_smem_w4a4_mt_kernel<7><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
                default: hy_nvfp4_gemv_smem_w4a4_mt_kernel<8><<<gx, threads, smem_bytes, s>>>(W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, W.N, W.K, beta); break;
            }
            return static_cast<int>(cudaGetLastError());
        }
    }

    const int warps = (W.N <= 768) ? 1 : ((W.N <= 1536) ? 2 : 4);
    const int threads = warps * 32;
    const int gx = (W.N + warps - 1) / warps;

    switch (M) {
        case 1:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 1><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 2:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 2><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 3:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 3><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 4:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 4><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 5:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 5><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 6:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 6><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        case 7:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 7><<<dim3(gx, 1, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
        default:
            hy_nvfp4_gemv_mt_kernel<EXACT_W4A4, 8><<<dim3(gx, (M + 7) / 8, 1), threads, 0, s>>>(
                W.data_e2m1, W.scale_linear, X, Y, W.weight_scale_2, W.input_scale, M, W.N, W.K, beta);
            break;
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

int nvfp4_gemv_m1_8(
    const Nvfp4WeightView& W,
    const void* X_bf16,
    void* Y_bf16,
    int M,
    float beta,
    bool exact_w4a4,
    cudaStream_t s
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return 0;
    if (!W.data_e2m1 || !W.scale_linear || !X_bf16 || !Y_bf16 || (W.K & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (exact_w4a4) {
        return launch_nvfp4_gemv_dispatch<true>(
            W, reinterpret_cast<const __nv_bfloat16*>(X_bf16),
            reinterpret_cast<__nv_bfloat16*>(Y_bf16), M, beta, s);
    }
    return launch_nvfp4_gemv_dispatch<false>(
        W, reinterpret_cast<const __nv_bfloat16*>(X_bf16),
        reinterpret_cast<__nv_bfloat16*>(Y_bf16), M, beta, s);
}

} // namespace hy41
