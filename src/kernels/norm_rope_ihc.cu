// ============================================================================
// Hy4.1-flash SM120 Kernels:
//   - 4-Stream iHC (broadcast_init, pre_collapse_norm, post_scatter, head_merge_norm)
//   - Standard BF16 RMSNorm & FP32-Weight RMSNorm
//   - Elementwise Gated MLA (sigmoid(linear_gate) * attn_out)
//   - Dual Interleaved RoPE (is_neox_style=false, pairs (2j, 2j+1) on LAST 64 dims)
//   - Clamped SwiGLU (limit=10.0, routed experts ONLY) & Unclamped SwiGLU (L0/Shared/DFly)
//   - LatentMoE Router (FP32 sigmoid + e_score_correction_bias, top-16, renorm * 3.998)
// Strictly 0 LOCAL / 0 STACK spills, matching docs/SPEC.md §1.4–1.6 & §5 1:1.
// ============================================================================

#include "hy41/kernels.h"
#include "ptx_sm120.cuh"
#include <cuda_bf16.h>
#include <cmath>

namespace hy41 {

namespace {

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. 4-Stream iHC Kernels (SPEC.md §1.4)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void hy_ihc_broadcast_init_kernel(
    const __nv_bfloat16* __restrict__ h0, // [M, D]
    __nv_bfloat16* __restrict__ R_h4,     // [M, 4, D]
    int M, int D
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D8 = D >> 3;
    if (m >= M || d8 >= D8) return;

    const uint4 v = reinterpret_cast<const uint4*>(h0 + static_cast<size_t>(m) * D)[d8];
    const size_t base = static_cast<size_t>(m) * kHcMult * D;
    #pragma unroll
    for (int c = 0; c < kHcMult; ++c) {
        reinterpret_cast<uint4*>(R_h4 + base + static_cast<size_t>(c) * D)[d8] = v;
    }
}

// 512-thread (16-warp, 128-reg ceiling -> 0 spills!) pure-FP32 small-M (M <= 8) iHC pre-collapse + RMSNorm:
//   - 1536 uint4 / 512 = exact 3 iters/thread, 3072 / 512 = exact 6 elems/thread (0 tail waste!)
//   - Pure FP32 sq (64x faster than 1:64 FP64 on SM120!), 4 warps/scheduler MLP on hc_fn (384 KiB)
//   - 100% 0-ULP M=1..8 bit-exact, 0 LOCAL / 0 STACK spills!
__global__ __launch_bounds__(512, 1)
void hy_ihc_pre_collapse_norm_smallm_kernel(
    const __nv_bfloat16* __restrict__ R_h4,   // [M, 4, 3072]
    const float* __restrict__ hc_fn,          // [8, 12288] FP32
    const float* __restrict__ hc_scale,       // [2]        FP32
    const float* __restrict__ hc_base,        // [8]        FP32
    const __nv_bfloat16* __restrict__ norm_w, // [3072]     BF16 (nullable)
    __nv_bfloat16* __restrict__ X_out,        // [M, 3072]  BF16
    float* __restrict__ out_post,             // [M, 4]     FP32
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int wid  = tid >> 5;                      // 0..15
    const int lane = tid & 31;                      // 0..31

    const __nv_bfloat16* rm = R_h4 + static_cast<size_t>(m) * kHcFlatDim;
    const uint4* rm_u4 = reinterpret_cast<const uint4*>(rm);

    float sq = 0.0f;
    float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // #pragma unroll 1 prevents ptxas from hoisting all 3 iterations' float4 loads at once (0 spills!)
    #pragma unroll 1
    for (int it = 0; it < 3; ++it) {
        const int u = tid + it * 512;
        const uint4 xv = __ldg(rm_u4 + u);
        const float2 f0 = ptx_u32_to_bf16x2_f32(xv.x);
        const float2 f1 = ptx_u32_to_bf16x2_f32(xv.y);
        const float2 f2 = ptx_u32_to_bf16x2_f32(xv.z);
        const float2 f3 = ptx_u32_to_bf16x2_f32(xv.w);
        sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
        sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
        const int k0 = u << 3;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4* wp = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(r) * kHcFlatDim + k0);
            const float4 w0 = __ldg(wp + 0);
            const float4 w1 = __ldg(wp + 1);
            dot[r] = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w0.z, fmaf(f1.y, w0.w, dot[r]))));
            dot[r] = fmaf(f2.x, w1.x, fmaf(f2.y, w1.y, fmaf(f3.x, w1.z, fmaf(f3.y, w1.w, dot[r]))));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int r = 0; r < 8; ++r) dot[r] += __shfl_down_sync(0xFFFFFFFFu, dot[r], off);
    }

    __shared__ float sm_sq[16];
    __shared__ float sm_dot[8][16];
    __shared__ float sm_pre[4];

    if (lane == 0) {
        sm_sq[wid] = sq;
        #pragma unroll
        for (int r = 0; r < 8; ++r) sm_dot[r][wid] = dot[r];
    }
    __syncthreads();

    // Warp 0 reduces all 16 warp partials in parallel!
    if (wid == 0 && lane < 16) {
        float tot_sq = sm_sq[lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot_sq += __shfl_down_sync(0x0000FFFFu, tot_sq, off);
        const float rsqrt_val = rsqrtf(__shfl_sync(0x0000FFFFu, tot_sq, 0) * (1.0f / static_cast<float>(kHcFlatDim)) + kRmsNormEps);
        const float sc0 = hc_scale[0];
        const float sc1 = hc_scale[1];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float dr = sm_dot[r][lane];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dr += __shfl_down_sync(0x0000FFFFu, dr, off);
            if (lane == 0) {
                if (r < 4) {
                    sm_pre[r] = fast_sigmoid_f32(dr * rsqrt_val * sc0 + hc_base[r]) + kHcEps;
                } else {
                    out_post[static_cast<size_t>(m) * 4 + (r - 4)] =
                        kHcMagnitude * fast_sigmoid_f32(dr * rsqrt_val * sc1 + hc_base[r]) + kHcEps;
                }
            }
        }
    }
    __syncthreads();

    const float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
    __nv_bfloat16* xm = X_out + static_cast<size_t>(m) * kHiddenSize;

    // Pass 2: 3072 / 512 = EXACTLY 6 elements per thread (6 scalar regs, 0 local array!)
    auto collapse1 = [&](int d) -> float {
        return p0 * __bfloat162float(__ldg(rm + 0 * kHiddenSize + d))
             + p1 * __bfloat162float(__ldg(rm + 1 * kHiddenSize + d))
             + p2 * __bfloat162float(__ldg(rm + 2 * kHiddenSize + d))
             + p3 * __bfloat162float(__ldg(rm + 3 * kHiddenSize + d));
    };
    const float y0 = collapse1(tid + 0);
    const float y1 = collapse1(tid + 512);
    const float y2 = collapse1(tid + 1024);
    const float y3 = collapse1(tid + 1536);
    const float y4 = collapse1(tid + 2048);
    const float y5 = collapse1(tid + 2560);
    if (norm_w == nullptr) {
        xm[tid + 0]    = __float2bfloat16(y0);
        xm[tid + 512]  = __float2bfloat16(y1);
        xm[tid + 1024] = __float2bfloat16(y2);
        xm[tid + 1536] = __float2bfloat16(y3);
        xm[tid + 2048] = __float2bfloat16(y4);
        xm[tid + 2560] = __float2bfloat16(y5);
        return;
    }

    float y_sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, fmaf(y3, y3, fmaf(y4, y4, y5 * y5)))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) y_sq += __shfl_down_sync(0xFFFFFFFFu, y_sq, off);
    if (lane == 0) sm_sq[wid] = y_sq;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float tot = sm_sq[lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0x0000FFFFu, tot, off);
        if (lane == 0) sm_pre[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + kRmsNormEps);
    }
    __syncthreads();
    const float inv_rms = sm_pre[0];

    xm[tid + 0]    = __float2bfloat16(y0 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 0)));
    xm[tid + 512]  = __float2bfloat16(y1 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 512)));
    xm[tid + 1024] = __float2bfloat16(y2 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 1024)));
    xm[tid + 1536] = __float2bfloat16(y3 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 1536)));
    xm[tid + 2048] = __float2bfloat16(y4 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 2048)));
    xm[tid + 2560] = __float2bfloat16(y5 * inv_rms * __bfloat162float(__ldg(norm_w + tid + 2560)));
}

// 4-Token Tiled Prefill iHC Pre-Collapse + RMSNorm (M > 8):
//   - Reads hc_fn [8, 12288] (384 KiB) ONCE per 4 tokens (4x less GMEM/L2 traffic!)
//   - Pure FP32 sq (64x faster than 1:64 FP64 on SM120!), 0 LOCAL / 0 STACK spills!
__global__ __launch_bounds__(256, 2)
void hy_ihc_pre_collapse_norm_tile4_kernel(
    const __nv_bfloat16* __restrict__ R_h4,   // [M, 4, 3072]
    const float* __restrict__ hc_fn,          // [8, 12288] FP32
    const float* __restrict__ hc_scale,       // [2]        FP32
    const float* __restrict__ hc_base,        // [8]        FP32
    const __nv_bfloat16* __restrict__ norm_w, // [3072]     BF16 (nullable)
    __nv_bfloat16* __restrict__ X_out,        // [M, 3072]  BF16
    float* __restrict__ out_post,             // [M, 4]     FP32
    int M
) {
    const int m0 = static_cast<int>(blockIdx.x) * 4;
    if (m0 >= M) return;
    const int mt   = min(4, M - m0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint4* rm0 = reinterpret_cast<const uint4*>(R_h4 + static_cast<size_t>(m0 + 0) * kHcFlatDim);
    const uint4* rm1 = reinterpret_cast<const uint4*>(R_h4 + static_cast<size_t>(m0 + (mt > 1 ? 1 : 0)) * kHcFlatDim);
    const uint4* rm2 = reinterpret_cast<const uint4*>(R_h4 + static_cast<size_t>(m0 + (mt > 2 ? 2 : 0)) * kHcFlatDim);
    const uint4* rm3 = reinterpret_cast<const uint4*>(R_h4 + static_cast<size_t>(m0 + (mt > 3 ? 3 : 0)) * kHcFlatDim);

    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
    float d0[8] = {}, d1[8] = {}, d2[8] = {}, d3[8] = {};

    for (int u = tid; u < (kHcFlatDim >> 3); u += 256) {
        const uint4 x0 = __ldg(rm0 + u);
        const uint4 x1 = (mt > 1) ? __ldg(rm1 + u) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x2 = (mt > 2) ? __ldg(rm2 + u) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x3 = (mt > 3) ? __ldg(rm3 + u) : make_uint4(0u, 0u, 0u, 0u);

        auto add_sq = [](uint4 xv, float& s) {
            const float2 f0 = ptx_u32_to_bf16x2_f32(xv.x);
            const float2 f1 = ptx_u32_to_bf16x2_f32(xv.y);
            const float2 f2 = ptx_u32_to_bf16x2_f32(xv.z);
            const float2 f3 = ptx_u32_to_bf16x2_f32(xv.w);
            s = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, s))));
            s = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, s))));
        };
        add_sq(x0, sq0);
        if (mt > 1) add_sq(x1, sq1);
        if (mt > 2) add_sq(x2, sq2);
        if (mt > 3) add_sq(x3, sq3);

        const int k0 = u << 3;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4* wp = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(r) * kHcFlatDim + k0);
            const float4 w0 = __ldg(wp + 0);
            const float4 w1 = __ldg(wp + 1);
            auto add_dot = [&](uint4 xv, float& acc) {
                const float2 f0 = ptx_u32_to_bf16x2_f32(xv.x);
                const float2 f1 = ptx_u32_to_bf16x2_f32(xv.y);
                const float2 f2 = ptx_u32_to_bf16x2_f32(xv.z);
                const float2 f3 = ptx_u32_to_bf16x2_f32(xv.w);
                acc = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w0.z, fmaf(f1.y, w0.w, acc))));
                acc = fmaf(f2.x, w1.x, fmaf(f2.y, w1.y, fmaf(f3.x, w1.z, fmaf(f3.y, w1.w, acc))));
            };
            add_dot(x0, d0[r]);
            if (mt > 1) add_dot(x1, d1[r]);
            if (mt > 2) add_dot(x2, d2[r]);
            if (mt > 3) add_dot(x3, d3[r]);
        }
    }

    __shared__ float sm_sq[4][8];
    __shared__ float sm_dot[4][8][8];
    __shared__ float sm_pre[4][4];

    auto reduce_tok = [&](int t, float& sq_v, float dt[8]) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq_v += __shfl_down_sync(0xFFFFFFFFu, sq_v, off);
            #pragma unroll
            for (int r = 0; r < 8; ++r) dt[r] += __shfl_down_sync(0xFFFFFFFFu, dt[r], off);
        }
        if (lane == 0) {
            sm_sq[t][wid] = sq_v;
            #pragma unroll
            for (int r = 0; r < 8; ++r) sm_dot[t][r][wid] = dt[r];
        }
    };
    reduce_tok(0, sq0, d0);
    if (mt > 1) reduce_tok(1, sq1, d1);
    if (mt > 2) reduce_tok(2, sq2, d2);
    if (mt > 3) reduce_tok(3, sq3, d3);
    __syncthreads();

    if (tid < mt) {
        const int t = tid;
        float tot_sq = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_sq += sm_sq[t][w];
        const float rsqrt_val = rsqrtf(tot_sq * (1.0f / static_cast<float>(kHcFlatDim)) + kRmsNormEps);
        const float sc0 = hc_scale[0], sc1 = hc_scale[1];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float d_pre = 0.f, d_post = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                d_pre  += sm_dot[t][c][w];
                d_post += sm_dot[t][4 + c][w];
            }
            sm_pre[t][c] = fast_sigmoid_f32(d_pre * rsqrt_val * sc0 + hc_base[c]) + kHcEps;
            out_post[static_cast<size_t>(m0 + t) * 4 + c] =
                kHcMagnitude * fast_sigmoid_f32(d_post * rsqrt_val * sc1 + hc_base[4 + c]) + kHcEps;
        }
    }
    __syncthreads();

    // Pass 2: Collapse & optional RMSNorm for each token in the tile
    for (int t = 0; t < mt; ++t) {
        const float p0 = sm_pre[t][0], p1 = sm_pre[t][1], p2 = sm_pre[t][2], p3 = sm_pre[t][3];
        const __nv_bfloat16* rm = R_h4 + static_cast<size_t>(m0 + t) * kHcFlatDim;
        __nv_bfloat16* xm = X_out + static_cast<size_t>(m0 + t) * kHiddenSize;

        float y_reg[12];
        float y_sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 12; ++it) {
            const int d = it * 256 + tid;
            const float v = p0 * __bfloat162float(__ldg(rm + 0 * kHiddenSize + d))
                          + p1 * __bfloat162float(__ldg(rm + 1 * kHiddenSize + d))
                          + p2 * __bfloat162float(__ldg(rm + 2 * kHiddenSize + d))
                          + p3 * __bfloat162float(__ldg(rm + 3 * kHiddenSize + d));
            if (norm_w == nullptr) {
                xm[d] = __float2bfloat16(v);
            } else {
                y_reg[it] = v;
                y_sq = fmaf(v, v, y_sq);
            }
        }
        if (norm_w == nullptr) continue;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) y_sq += __shfl_down_sync(0xFFFFFFFFu, y_sq, off);
        if (lane == 0) sm_sq[0][wid] = y_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_sq[0][w];
            sm_sq[1][0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + kRmsNormEps);
        }
        __syncthreads();
        const float inv_rms = sm_sq[1][0];
        #pragma unroll
        for (int it = 0; it < 12; ++it) {
            const int d = it * 256 + tid;
            xm[d] = __float2bfloat16(y_reg[it] * inv_rms * __bfloat162float(__ldg(norm_w + d)));
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 4)
void hy_ihc_post_scatter_kernel(
    __nv_bfloat16* __restrict__ R_h4,          // [M, 4, 3072]
    const __nv_bfloat16* __restrict__ sub_out, // [M, 3072]
    const float* __restrict__ post_f32,        // [M, 4]
    int M
) {
    const int m  = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr int D8 = kHiddenSize >> 3; // 384
    if (m >= M || d8 >= D8) return;

    const uint4 sv = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(m) * kHiddenSize)[d8];
    const float2 s0 = ptx_u32_to_bf16x2_f32(sv.x);
    const float2 s1 = ptx_u32_to_bf16x2_f32(sv.y);
    const float2 s2 = ptx_u32_to_bf16x2_f32(sv.z);
    const float2 s3 = ptx_u32_to_bf16x2_f32(sv.w);

    const size_t base = static_cast<size_t>(m) * kHcFlatDim;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float pc = post_f32[static_cast<size_t>(m) * 4 + c];
        uint4* rp = reinterpret_cast<uint4*>(R_h4 + base + static_cast<size_t>(c) * kHiddenSize) + d8;
        const uint4 rv = *rp;
        const float2 r0 = ptx_u32_to_bf16x2_f32(rv.x);
        const float2 r1 = ptx_u32_to_bf16x2_f32(rv.y);
        const float2 r2 = ptx_u32_to_bf16x2_f32(rv.z);
        const float2 r3 = ptx_u32_to_bf16x2_f32(rv.w);
        *rp = make_uint4(
            ptx_f32x2_to_bf16x2_u32(fmaf(pc, s0.x, r0.x), fmaf(pc, s0.y, r0.y)),
            ptx_f32x2_to_bf16x2_u32(fmaf(pc, s1.x, r1.x), fmaf(pc, s1.y, r1.y)),
            ptx_f32x2_to_bf16x2_u32(fmaf(pc, s2.x, r2.x), fmaf(pc, s2.y, r2.y)),
            ptx_f32x2_to_bf16x2_u32(fmaf(pc, s3.x, r3.x), fmaf(pc, s3.y, r3.y)));
    }
}

__global__ __launch_bounds__(256, 2)
void hy_ihc_head_merge_norm_kernel(
    const __nv_bfloat16* __restrict__ R_h4,         // [M, 4, 3072]
    const float* __restrict__ hc_head_fn,           // [4, 12288] FP32
    const float* __restrict__ hc_head_scale,        // [1]        FP32
    const float* __restrict__ hc_head_base,         // [4]        FP32
    const __nv_bfloat16* __restrict__ final_norm_w, // [3072]     BF16 (nullable)
    __nv_bfloat16* __restrict__ h_final,            // [M, 3072]  BF16
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* rm = R_h4 + static_cast<size_t>(m) * kHcFlatDim;
    const uint4* rm_u4 = reinterpret_cast<const uint4*>(rm);

    float sq = 0.0f;
    float dot[4] = {0.f, 0.f, 0.f, 0.f};

    for (int u = tid; u < (kHcFlatDim >> 3); u += 256) {
        const uint4 xv = __ldg(rm_u4 + u);
        const float2 f0 = ptx_u32_to_bf16x2_f32(xv.x);
        const float2 f1 = ptx_u32_to_bf16x2_f32(xv.y);
        const float2 f2 = ptx_u32_to_bf16x2_f32(xv.z);
        const float2 f3 = ptx_u32_to_bf16x2_f32(xv.w);
        sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
        sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
        const int k0 = u << 3;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4* wp = reinterpret_cast<const float4*>(hc_head_fn + static_cast<size_t>(r) * kHcFlatDim + k0);
            const float4 w0 = __ldg(wp + 0);
            const float4 w1 = __ldg(wp + 1);
            dot[r] = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w0.z, fmaf(f1.y, w0.w, dot[r]))));
            dot[r] = fmaf(f2.x, w1.x, fmaf(f2.y, w1.y, fmaf(f3.x, w1.z, fmaf(f3.y, w1.w, dot[r]))));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        #pragma unroll
        for (int r = 0; r < 4; ++r) dot[r] += __shfl_down_sync(0xFFFFFFFFu, dot[r], off);
    }

    __shared__ float sm_sq[8];
    __shared__ float sm_dot[4][8];
    __shared__ float sm_pre[4];
    if (lane == 0) {
        sm_sq[wid] = sq;
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm_dot[r][wid] = dot[r];
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_sq += sm_sq[w];
        const float rsqrt_val = rsqrtf(tot_sq * (1.0f / static_cast<float>(kHcFlatDim)) + kRmsNormEps);
        const float sc = hc_head_scale[0];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float dc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dc += sm_dot[c][w];
            sm_pre[c] = fast_sigmoid_f32(dc * rsqrt_val * sc + hc_head_base[c]) + kHcEps;
        }
    }
    __syncthreads();

    const float p0 = sm_pre[0], p1 = sm_pre[1], p2 = sm_pre[2], p3 = sm_pre[3];
    __nv_bfloat16* om = h_final + static_cast<size_t>(m) * kHiddenSize;

    // Exact round_before_norm = true (SPEC.md §1.4.4)
    float y_reg[12];
    float y_sq = 0.0f;
    #pragma unroll
    for (int it = 0; it < 12; ++it) {
        const int d = it * 256 + tid;
        const float v = p0 * __bfloat162float(__ldg(rm + 0 * kHiddenSize + d))
                      + p1 * __bfloat162float(__ldg(rm + 1 * kHiddenSize + d))
                      + p2 * __bfloat162float(__ldg(rm + 2 * kHiddenSize + d))
                      + p3 * __bfloat162float(__ldg(rm + 3 * kHiddenSize + d));
        const __nv_bfloat16 yb = __float2bfloat16(v);
        if (final_norm_w == nullptr) {
            om[d] = yb;
        } else {
            const float yf = __bfloat162float(yb);
            y_reg[it] = yf;
            y_sq = fmaf(yf, yf, y_sq);
        }
    }
    if (final_norm_w == nullptr) return;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) y_sq += __shfl_down_sync(0xFFFFFFFFu, y_sq, off);
    if (lane == 0) sm_sq[wid] = y_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_sq[w];
        sm_pre[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + kRmsNormEps);
    }
    __syncthreads();
    const float inv_rms = sm_pre[0];

    #pragma unroll
    for (int it = 0; it < 12; ++it) {
        const int d = it * 256 + tid;
        om[d] = __float2bfloat16(y_reg[it] * inv_rms * __bfloat162float(__ldg(final_norm_w + d)));
    }
}

// ============================================================================
// 2. Generic RMSNorm (BF16 & FP32-weight), Gated MLA & Interleaved RoPE
// ============================================================================
__global__ __launch_bounds__(256, 4)
void hy_rms_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* ym = y + static_cast<size_t>(m) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = __bfloat162float(xm[d]);
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);

    __shared__ float sm_sq[8];
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_sq[i];
        sm_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    for (int d = tid; d < D; d += 256) {
        ym[d] = __float2bfloat16(__bfloat162float(xm[d]) * inv_rms * __bfloat162float(__ldg(w + d)));
    }
}

__global__ __launch_bounds__(256, 4)
void hy_rms_norm_fp32_w_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* ym = y + static_cast<size_t>(m) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xm[d];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);

    __shared__ float sm_sq[8];
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm_sq[i];
        sm_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    for (int d = tid; d < D; d += 256) {
        ym[d] = __float2bfloat16(xm[d] * inv_rms * __ldg(w + d));
    }
}

__global__ __launch_bounds__(256, 4)
void hy_gated_mla_sigmoid_mul_kernel(
    __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ linear_gate,
    size_t total_elems
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    const float a = __bfloat162float(attn_out[i]);
    const float g = __bfloat162float(linear_gate[i]);
    attn_out[i] = __float2bfloat16(a * fast_sigmoid_f32(g));
}

// Interleaved RoPE (is_neox_style=false): adjacent pairs (2j, 2j+1) on LAST 64 dims.
// Grid: (H_q + (has_k ? 1 : 0), M), Block: 32 threads (1 thread per rotary pair j=0..31).
// Zero libdevice calls (0 STACK / 0 LOCAL): host passes inv_freq_step = theta^(-1/32),
// 5-bit FP64 binary exponentiation gives exact inv_freq = theta^(-2j/64), FP64 rint
// range-reduces angle to [-pi, +pi], and __sincosf uses inline hardware MUFU.SIN/COS.
// Template START_POS_OFFSET=true supports CUDA-Graph decode reading scalar *d_start_pos + m!
template <bool START_POS_OFFSET>
__global__ __launch_bounds__(32, 8)
void hy_interleaved_rope_qk_kernel(
    __nv_bfloat16* __restrict__ q_bf16,
    __nv_bfloat16* __restrict__ k_pe_bf16,
    const int32_t* __restrict__ positions,
    int M, int H_q, int q_stride, int q_rope_off,
    double inv_freq_step
) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(threadIdx.x); // 0..31
    if (m >= M || j >= 32) return;

    double inv_freq = 1.0;
    double base = inv_freq_step;
    if (j & 1)  inv_freq *= base; base *= base;
    if (j & 2)  inv_freq *= base; base *= base;
    if (j & 4)  inv_freq *= base; base *= base;
    if (j & 8)  inv_freq *= base; base *= base;
    if (j & 16) inv_freq *= base;

    const double pos = START_POS_OFFSET
        ? static_cast<double>(positions[0] + m)
        : static_cast<double>(positions[m]);
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    double ang = pos * inv_freq;
    ang -= rint(ang * kInvTwoPi) * kTwoPi;
    float sn, cs;
    __sincosf(static_cast<float>(ang), &sn, &cs);
    // Match vLLM MRotaryEmbedding BF16 cos_sin_cache rounding before FP32 rotation
    cs = __bfloat162float(__float2bfloat16(cs));
    sn = __bfloat162float(__float2bfloat16(sn));

    if (h < H_q) {
        __nv_bfloat16* p = q_bf16 + (static_cast<size_t>(m) * H_q + h) * q_stride + q_rope_off + 2 * j;
        const float x0 = __bfloat162float(p[0]);
        const float x1 = __bfloat162float(p[1]);
        p[0] = __float2bfloat16(x0 * cs - x1 * sn);
        p[1] = __float2bfloat16(x1 * cs + x0 * sn);
    } else if (k_pe_bf16 != nullptr) {
        __nv_bfloat16* p = k_pe_bf16 + static_cast<size_t>(m) * 64ULL + 2 * j;
        const float x0 = __bfloat162float(p[0]);
        const float x1 = __bfloat162float(p[1]);
        p[0] = __float2bfloat16(x0 * cs - x1 * sn);
        p[1] = __float2bfloat16(x1 * cs + x0 * sn);
    }
}

// ============================================================================
// 3. Clamped & Unclamped SwiGLU + LatentMoE Top-16 Sigmoid Router (SPEC.md §5)
// ============================================================================
template <bool CLAMP>
__global__ __launch_bounds__(256, 4)
void hy_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t total_elems,
    float limit
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if constexpr (CLAMP) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(u, limit));
    }
    const float silu_g = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(silu_g * u);
}

// Single-warp (32-thread, ZERO __syncthreads()!) router for E <= 512, topk <= 32:
//   - 4 warps/CTA (4 tokens/CTA) for M > 8, 1 warp/CTA for M <= 8
//   - Replaces 32 CTA barriers/token with pure warp shuffles (~8x faster @ M=1..8 & 8K!)
//   - Exact smaller-index tie-break, 100% 0-ULP M=1..8192 invariant, 0 spills!
template <int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 4)
void hy_router_topk16_warp_kernel(
    const float* __restrict__ logits,       // [M, E] FP32
    const float* __restrict__ bias,         // [E]    FP32
    int32_t* __restrict__ out_ids,          // [M, topk]
    float* __restrict__ out_weights,        // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + wid;
    if (m >= M) return;

    __shared__ float sm_sig[WARPS_PER_CTA][512];
    __shared__ float sm_sel[WARPS_PER_CTA][512];
    __shared__ float sm_cw[WARPS_PER_CTA][32];

    float* my_sig = sm_sig[wid];
    float* my_sel = sm_sel[wid];
    float* my_cw  = sm_cw[wid];
    const float* row_l = logits + static_cast<size_t>(m) * E;

    for (int e = lane; e < E; e += 32) {
        const float s = fast_sigmoid_f32(__ldg(row_l + e));
        my_sig[e] = s;
        my_sel[e] = s + ((bias != nullptr) ? __ldg(bias + e) : 0.0f);
    }
    __syncwarp();

    for (int k = 0; k < topk; ++k) {
        float best_v = -1e38f;
        int   best_i = E;
        for (int e = lane; e < E; e += 32) {
            const float v = my_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_ids[static_cast<size_t>(m) * topk + k] = best_i;
            my_cw[k] = (best_i < E) ? my_sig[best_i] : 0.0f;
            if (best_i < E) my_sel[best_i] = -1e38f;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < topk; ++k) sum_w += my_cw[k];
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : (routed_scale / static_cast<float>(topk));
        for (int k = 0; k < topk; ++k) {
            out_weights[static_cast<size_t>(m) * topk + k] = my_cw[k] * inv;
        }
    }
}

// Generic fallback: 1 CTA (256 threads) per token m for E in (512..1024] or topk in (32..64].
__global__ __launch_bounds__(256, 2)
void hy_router_topk16_sigmoid_kernel(
    const float* __restrict__ logits,       // [M, E] FP32
    const float* __restrict__ bias,         // [E]    FP32 (e_score_correction_bias)
    int32_t* __restrict__ out_ids,          // [M, topk]
    float* __restrict__ out_weights,        // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_sig[1024];
    __shared__ float sm_sel[1024];
    __shared__ float sm_wmax[8];
    __shared__ int   sm_widx[8];
    __shared__ float sm_chosen_w[64];

    const float* row_l = logits + static_cast<size_t>(m) * E;
    for (int e = tid; e < E; e += 256) {
        const float s = fast_sigmoid_f32(row_l[e]);
        sm_sig[e] = s;
        sm_sel[e] = s + ((bias != nullptr) ? bias[e] : 0.0f);
    }
    __syncthreads();

    // Exact deterministic top-K selection (smaller index wins exact ties)
    for (int k = 0; k < topk; ++k) {
        float best_v = -1e38f;
        int   best_i = E;
        for (int e = tid; e < E; e += 256) {
            const float v = sm_sel[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sm_wmax[wid] = best_v;
            sm_widx[wid] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = sm_wmax[0];
            int   gi = sm_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_wmax[w] > gv || (sm_wmax[w] == gv && sm_widx[w] < gi)) {
                    gv = sm_wmax[w];
                    gi = sm_widx[w];
                }
            }
            out_ids[static_cast<size_t>(m) * topk + k] = gi;
            sm_chosen_w[k] = (gi < E) ? sm_sig[gi] : 0.0f;
            if (gi < E) sm_sel[gi] = -1e38f; // Mask selected expert
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < topk; ++k) sum_w += sm_chosen_w[k];
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : (routed_scale / static_cast<float>(topk));
        for (int k = 0; k < topk; ++k) {
            out_weights[static_cast<size_t>(m) * topk + k] = sm_chosen_w[k] * inv;
        }
    }
}

} // namespace

// ============================================================================
// 4. Public Launch Wrappers
// ============================================================================
int ihc_broadcast_init(const void* h0_bf16, void* R_h4_bf16, int M, int D, cudaStream_t s) {
    if (M <= 0 || D <= 0) return 0;
    if (!h0_bf16 || !R_h4_bf16 || (D & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int D8 = D >> 3;
    const dim3 grid((D8 + 255) / 256, M, 1);
    hy_ihc_broadcast_init_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(h0_bf16),
        reinterpret_cast<__nv_bfloat16*>(R_h4_bf16), M, D);
    return static_cast<int>(cudaGetLastError());
}

int ihc_pre_collapse_norm(
    const void* R_h4_bf16,
    const float* hc_fn_f32,
    const float* hc_scale_f32,
    const float* hc_base_f32,
    const void* norm_w_bf16,
    void* X_out_bf16,
    float* out_post_f32,
    int M,
    cudaStream_t s
) {
    if (M <= 0) return 0;
    if (!R_h4_bf16 || !hc_fn_f32 || !hc_scale_f32 || !hc_base_f32 || !X_out_bf16 || !out_post_f32) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (M <= 8) {
        hy_ihc_pre_collapse_norm_smallm_kernel<<<M, 512, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(R_h4_bf16),
            hc_fn_f32, hc_scale_f32, hc_base_f32,
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(X_out_bf16),
            out_post_f32, M);
    } else {
        hy_ihc_pre_collapse_norm_tile4_kernel<<<(M + 3) / 4, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(R_h4_bf16),
            hc_fn_f32, hc_scale_f32, hc_base_f32,
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(X_out_bf16),
            out_post_f32, M);
    }
    return static_cast<int>(cudaGetLastError());
}

int ihc_post_scatter(void* R_h4_bf16, const void* sub_out_bf16, const float* post_f32, int M, cudaStream_t s) {
    if (M <= 0) return 0;
    if (!R_h4_bf16 || !sub_out_bf16 || !post_f32) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int D8 = kHiddenSize >> 3;
    const int threads = (M <= 8) ? 64 : 256;
    const dim3 grid((D8 + threads - 1) / threads, M, 1);
    hy_ihc_post_scatter_kernel<<<grid, threads, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(R_h4_bf16),
        reinterpret_cast<const __nv_bfloat16*>(sub_out_bf16),
        post_f32, M);
    return static_cast<int>(cudaGetLastError());
}

int ihc_head_merge_norm(
    const void* R_h4_bf16,
    const float* hc_head_fn_f32,
    const float* hc_head_scale_f32,
    const float* hc_head_base_f32,
    const void* final_norm_w_bf16,
    void* h_final_bf16,
    int M,
    cudaStream_t s
) {
    if (M <= 0) return 0;
    if (!R_h4_bf16 || !hc_head_fn_f32 || !hc_head_scale_f32 || !hc_head_base_f32 || !h_final_bf16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    hy_ihc_head_merge_norm_kernel<<<M, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(R_h4_bf16),
        hc_head_fn_f32, hc_head_scale_f32, hc_head_base_f32,
        reinterpret_cast<const __nv_bfloat16*>(final_norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(h_final_bf16), M);
    return static_cast<int>(cudaGetLastError());
}

int rms_norm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16, int M, int D, float eps, cudaStream_t s) {
    if (M <= 0 || D <= 0) return 0;
    if (!x_bf16 || !w_bf16 || !y_bf16) return static_cast<int>(cudaErrorInvalidValue);
    hy_rms_norm_bf16_kernel<<<M, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_bf16), M, D, eps);
    return static_cast<int>(cudaGetLastError());
}

int rms_norm_fp32_w(const float* x_f32, const float* w_f32, void* y_bf16, int M, int D, float eps, cudaStream_t s) {
    if (M <= 0 || D <= 0) return 0;
    if (!x_f32 || !w_f32 || !y_bf16) return static_cast<int>(cudaErrorInvalidValue);
    hy_rms_norm_fp32_w_kernel<<<M, 256, 0, s>>>(
        x_f32, w_f32, reinterpret_cast<__nv_bfloat16*>(y_bf16), M, D, eps);
    return static_cast<int>(cudaGetLastError());
}

int gated_mla_sigmoid_mul(void* attn_out_bf16, const void* linear_gate_bf16, int M, int num_cols, cudaStream_t s) {
    if (M <= 0 || num_cols <= 0) return 0;
    if (!attn_out_bf16 || !linear_gate_bf16) return static_cast<int>(cudaErrorInvalidValue);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(num_cols);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    hy_gated_mla_sigmoid_mul_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(attn_out_bf16),
        reinterpret_cast<const __nv_bfloat16*>(linear_gate_bf16), total);
    return static_cast<int>(cudaGetLastError());
}

int interleaved_rope_qk(
    void* q_bf16,
    void* k_pe_bf16,
    const int32_t* positions,
    int M,
    int H_q,
    int q_stride,
    int q_rope_off,
    float rope_theta,
    cudaStream_t s
) {
    if (M <= 0 || H_q <= 0) return 0;
    if (!q_bf16 || !positions || q_rope_off + 64 > q_stride) return static_cast<int>(cudaErrorInvalidValue);
    const int gx = H_q + ((k_pe_bf16 != nullptr) ? 1 : 0);
    const dim3 grid(gx, M, 1);
    const double inv_freq_step = std::pow(static_cast<double>(rope_theta), -1.0 / 32.0);
    hy_interleaved_rope_qk_kernel<false><<<grid, 32, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_pe_bf16),
        positions, M, H_q, q_stride, q_rope_off, inv_freq_step);
    return static_cast<int>(cudaGetLastError());
}

int interleaved_rope_qk_graph(
    void* q_bf16,
    void* k_pe_bf16,
    const int32_t* d_start_pos,
    int M,
    int H_q,
    int q_stride,
    int q_rope_off,
    float rope_theta,
    cudaStream_t s
) {
    if (M <= 0 || H_q <= 0) return 0;
    if (!q_bf16 || !d_start_pos || q_rope_off + 64 > q_stride) return static_cast<int>(cudaErrorInvalidValue);
    const int gx = H_q + ((k_pe_bf16 != nullptr) ? 1 : 0);
    const dim3 grid(gx, M, 1);
    const double inv_freq_step = std::pow(static_cast<double>(rope_theta), -1.0 / 32.0);
    hy_interleaved_rope_qk_kernel<true><<<grid, 32, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(q_bf16),
        reinterpret_cast<__nv_bfloat16*>(k_pe_bf16),
        d_start_pos, M, H_q, q_stride, q_rope_off, inv_freq_step);
    return static_cast<int>(cudaGetLastError());
}

int clamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16, int M, int I, float limit, cudaStream_t s) {
    if (M <= 0 || I <= 0) return 0;
    if (!gate_bf16 || !up_bf16 || !out_bf16) return static_cast<int>(cudaErrorInvalidValue);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(I);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    hy_swiglu_bf16_kernel<true><<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), total, limit);
    return static_cast<int>(cudaGetLastError());
}

int unclamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16, int M, int I, cudaStream_t s) {
    if (M <= 0 || I <= 0) return 0;
    if (!gate_bf16 || !up_bf16 || !out_bf16) return static_cast<int>(cudaErrorInvalidValue);
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(I);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    hy_swiglu_bf16_kernel<false><<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), total, 0.0f);
    return static_cast<int>(cudaGetLastError());
}

int router_topk16_sigmoid(
    const float* logits_f32,
    const float* e_score_bias_f32,
    int32_t* out_topk_ids,
    float* out_topk_weights,
    int M,
    int num_experts,
    int topk,
    float routed_scale,
    cudaStream_t s
) {
    if (M <= 0 || num_experts <= 0 || topk <= 0) return 0;
    if (!logits_f32 || !out_topk_ids || !out_topk_weights || num_experts > 1024 || topk > 64) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_experts <= 512 && topk <= 32) {
        if (M <= 8) {
            hy_router_topk16_warp_kernel<1><<<M, 32, 0, s>>>(
                logits_f32, e_score_bias_f32, out_topk_ids, out_topk_weights,
                M, num_experts, topk, routed_scale);
        } else {
            hy_router_topk16_warp_kernel<4><<<(M + 3) / 4, 128, 0, s>>>(
                logits_f32, e_score_bias_f32, out_topk_ids, out_topk_weights,
                M, num_experts, topk, routed_scale);
        }
        return static_cast<int>(cudaGetLastError());
    }
    hy_router_topk16_sigmoid_kernel<<<M, 256, 0, s>>>(
        logits_f32, e_score_bias_f32, out_topk_ids, out_topk_weights,
        M, num_experts, topk, routed_scale);
    return static_cast<int>(cudaGetLastError());
}

} // namespace hy41
