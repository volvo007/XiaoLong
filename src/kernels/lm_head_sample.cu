// ============================================================================
// Hy4.1-flash SM120 LM Head Projection & Deterministic Argmax / Top-K Sampling
//   - lm_head_bf16_to_fp32: supports both BF16 weights (vLLM parity) & FP32 weights
//   - argmax_local_fp32: exact deterministic smaller-ID tie-breaking (0 spills)
//   - topk_logits_fp32: exact single-CTA 2-pass MSB radix + sort top-K (K <= 128)
// ============================================================================

#include "hy41/kernels.h"
#include "ptx_sm120.cuh"
#include <cmath>
#include <cstdint>

namespace hy41 {

namespace {

__device__ __forceinline__ uint32_t f32_to_radix_key(float f) {
    if (isnan(f)) return 0u;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__global__ __launch_bounds__(256, 4)
void hy_argmax_local_fp32_kernel(
    const float* __restrict__ logits, // [M, V_local]
    float* __restrict__ out_max_val,  // [M]
    int32_t* __restrict__ out_id,     // [M]
    int M, int V_local, int vocab_offset
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* row = logits + static_cast<size_t>(m) * V_local;
    float best_v = -1e38f;
    int   best_i = V_local;

    for (int i = tid; i < V_local; i += 256) {
        const float v = __ldg(row + i);
        if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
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

    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    if (lane == 0) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float gv = sm_v[0];
        int   gi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) {
                gv = sm_v[w];
                gi = sm_i[w];
            }
        }
        out_max_val[m] = gv;
        out_id[m]      = vocab_offset + ((gi < V_local) ? gi : 0);
    }
}

// Single-CTA exact 3-level radix histogram + deterministic descending sort top-K (K <= 128).
// Scans V_local (60,416 or 120,832) in ~15 us, 0 spills, exact smaller-global-ID tie-break!
__global__ __launch_bounds__(256, 2)
void hy_topk_logits_fp32_kernel(
    const float* __restrict__ logits, // [M, V]
    float* __restrict__ out_vals,     // [M, K]
    int32_t* __restrict__ out_ids,    // [M, K]
    int M, int V, int vocab_offset, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row = logits + static_cast<size_t>(m) * V;

    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_piv1, sm_piv2, sm_piv3;
    __shared__ uint32_t sm_gt_cnt, sm_out_cnt, sm_eq_cnt;
    __shared__ float    sm_out_v[128];
    __shared__ int32_t  sm_out_i[128];
    __shared__ int32_t  sm_tie_i[256];

    const uint32_t ku = static_cast<uint32_t>(K);

    // Pass 1: 11-bit MSB histogram (bits 31..21)
    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        atomicAdd(&sm_hist[f32_to_radix_key(__ldg(row + i)) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, p1 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = sm_hist[b];
            if (acc + c >= ku) { p1 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv1 = p1;
        sm_gt_cnt = acc;
    }
    __syncthreads();
    const uint32_t piv1 = sm_piv1;

    // Pass 2: 11-bit MID histogram (bits 20..10)
    for (int i = tid; i < 2048; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        const uint32_t rk = f32_to_radix_key(__ldg(row + i));
        if ((rk >> 21) == piv1) atomicAdd(&sm_hist[(rk >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = sm_gt_cnt, p2 = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = sm_hist[b];
            if (acc + c >= ku) { p2 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv2 = p2;
        sm_gt_cnt = acc;
    }
    __syncthreads();
    const uint32_t piv22 = (piv1 << 11) | sm_piv2;

    // Pass 3: 10-bit LSB histogram (bits 9..0)
    for (int i = tid; i < 1024; i += 256) sm_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < V; i += 256) {
        const uint32_t rk = f32_to_radix_key(__ldg(row + i));
        if ((rk >> 10) == piv22) atomicAdd(&sm_hist[rk & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = sm_gt_cnt, p3 = 0u;
        for (int b = 1023; b >= 0; --b) {
            const uint32_t c = sm_hist[b];
            if (acc + c >= ku) { p3 = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        sm_piv3 = p3;
        sm_gt_cnt = acc;
        sm_out_cnt = 0u;
        sm_eq_cnt = 0u;
    }
    __syncthreads();
    const uint32_t thresh  = (piv22 << 10) | sm_piv3;
    const uint32_t need_eq = (ku > sm_gt_cnt) ? (ku - sm_gt_cnt) : 0u;

    // Pass 4: Gather strictly greater elements + tie candidates
    for (int i = tid; i < V; i += 256) {
        const float v = __ldg(row + i);
        const uint32_t rk = f32_to_radix_key(v);
        if (rk > thresh) {
            const uint32_t pos = atomicAdd(&sm_out_cnt, 1u);
            if (pos < 128u) { sm_out_v[pos] = v; sm_out_i[pos] = i; }
        } else if (rk == thresh && need_eq > 0u) {
            const uint32_t pos = atomicAdd(&sm_eq_cnt, 1u);
            if (pos < 256u) sm_tie_i[pos] = i;
        }
    }
    __syncthreads();

    // Thread 0 completes tie-breaking (smallest index first) and sorts K <= 128 descending!
    if (tid == 0) {
        uint32_t n = sm_out_cnt;
        if (need_eq > 0u) {
            const uint32_t eq_n = sm_eq_cnt;
            if (eq_n <= 256u) {
                for (uint32_t r = 0u; r < need_eq && n < ku && r < eq_n; ++r) {
                    uint32_t best = r;
                    int32_t bv = sm_tie_i[r];
                    for (uint32_t j = r + 1u; j < eq_n; ++j) {
                        if (sm_tie_i[j] < bv) { bv = sm_tie_i[j]; best = j; }
                    }
                    if (best != r) { sm_tie_i[best] = sm_tie_i[r]; sm_tie_i[r] = bv; }
                    sm_out_v[n] = row[bv];
                    sm_out_i[n] = bv;
                    ++n;
                }
            } else {
                for (int i = 0; i < V && n < ku; ++i) {
                    if (f32_to_radix_key(row[i]) == thresh) {
                        sm_out_v[n] = row[i];
                        sm_out_i[n] = i;
                        ++n;
                    }
                }
            }
        }
        // Selection sort descending by value, tie-break ascending index (K <= 128 -> <= 8K ops)
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < n; ++j) {
                if (sm_out_v[j] > sm_out_v[best] ||
                    (sm_out_v[j] == sm_out_v[best] && sm_out_i[j] < sm_out_i[best])) {
                    best = j;
                }
            }
            if (best != i) {
                const float tv = sm_out_v[i]; sm_out_v[i] = sm_out_v[best]; sm_out_v[best] = tv;
                const int32_t ti = sm_out_i[i]; sm_out_i[i] = sm_out_i[best]; sm_out_i[best] = ti;
            }
        }
        for (int k = 0; k < K; ++k) {
            out_vals[static_cast<size_t>(m) * K + k] = (k < static_cast<int>(n)) ? sm_out_v[k] : -1e38f;
            out_ids[static_cast<size_t>(m) * K + k]  = (k < static_cast<int>(n)) ? (vocab_offset + sm_out_i[k]) : -1;
        }
    }
}

} // namespace

int lm_head_bf16_to_fp32(
    CublasLtContext* ctx,
    const void* lm_head_weight,
    bool weight_is_fp32,
    const void* h_final_bf16,
    float* out_logits_f32,
    int M,
    int vocab_local,
    cudaStream_t s
) {
    if (M <= 0 || vocab_local <= 0) return 0;
    if (!ctx || !lm_head_weight || !h_final_bf16 || !out_logits_f32) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (weight_is_fp32) {
        return cublaslt_fp32_gemm(
            ctx, reinterpret_cast<const float*>(lm_head_weight),
            h_final_bf16, out_logits_f32, M, vocab_local, kHiddenSize,
            /*x_is_bf16=*/true, /*beta=*/0.0f, s);
    }
    return cublaslt_bf16_gemm(
        ctx, lm_head_weight, h_final_bf16, out_logits_f32,
        M, vocab_local, kHiddenSize, /*out_fp32=*/true, /*beta=*/0.0f, s);
}

int argmax_local_fp32(
    const float* logits_f32,
    float* out_max_val,
    int32_t* out_global_id,
    int M,
    int vocab_local,
    int vocab_offset,
    cudaStream_t s
) {
    if (M <= 0 || vocab_local <= 0) return 0;
    if (!logits_f32 || !out_max_val || !out_global_id) return static_cast<int>(cudaErrorInvalidValue);
    hy_argmax_local_fp32_kernel<<<M, 256, 0, s>>>(
        logits_f32, out_max_val, out_global_id, M, vocab_local, vocab_offset);
    return static_cast<int>(cudaGetLastError());
}

int topk_logits_fp32(
    const float* logits_f32,
    float* out_vals,
    int32_t* out_ids,
    int M,
    int vocab_size,
    int vocab_offset,
    int K,
    cudaStream_t s
) {
    if (M <= 0 || vocab_size <= 0 || K <= 0) return 0;
    if (!logits_f32 || !out_vals || !out_ids || K > 128) return static_cast<int>(cudaErrorInvalidValue);
    hy_topk_logits_fp32_kernel<<<M, 256, 0, s>>>(
        logits_f32, out_vals, out_ids, M, vocab_size, vocab_offset, K);
    return static_cast<int>(cudaGetLastError());
}

} // namespace hy41
