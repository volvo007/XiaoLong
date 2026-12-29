// ============================================================================
// Hy4.1-flash SM120 DFly2.1 & SP2 / CUDA-Graph Utility Kernels
//   Canonical math: docs/SPEC.md §6.2 & vllm/models/hy_v4/nvidia/dfly.py
//   Strict SM120 SASS hygiene:
//     - ZERO LOCAL / ZERO STACK register spills
//     - ZERO odd-UR LDGSTS (no cp.async .L2::cache_hint)
//     - 100% CUDA-Graph-capturable (zero host sync / zero dynamic cudaMalloc)
// ============================================================================

#include "hy41/kernels.h"
#include "hy41/config.h"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

namespace hy41 {

namespace {

__device__ __forceinline__ float dfly_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Fused dual RMSNorm + concat: out_6144 = [RMSNorm(a_3072, wa, eps) || RMSNorm(b_3072, wb, eps)]
// Grid: 2 CTAs (CTA 0 handles a -> [0:3072), CTA 1 handles b -> [3072:6144)), Block: 256 threads.
__global__ void dfly_norm_concat_6144_kernel(
    const __nv_bfloat16* __restrict__ a_3072,
    const __nv_bfloat16* __restrict__ wa_3072,
    const __nv_bfloat16* __restrict__ b_3072,
    const __nv_bfloat16* __restrict__ wb_3072,
    __nv_bfloat16* __restrict__ out_6144,
    float eps)
{
    const bool is_b = (blockIdx.x == 1);
    const __nv_bfloat16* x = is_b ? b_3072 : a_3072;
    const __nv_bfloat16* w = is_b ? wb_3072 : wa_3072;
    __nv_bfloat16* y = out_6144 + (is_b ? kHiddenSize : 0);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float sq = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        const float v = __bfloat162float(x[d]);
        sq += v * v;
    }
    sq = dfly_warp_sum(sq);

    __shared__ float sm_warp[8];
    __shared__ float sm_rstd;
    if (lane_id == 0) sm_warp[warp_id] = sq;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sm_warp[i];
        sm_rstd = rsqrtf(total * (1.0f / static_cast<float>(kHiddenSize)) + eps);
    }
    __syncthreads();

    const float rstd = sm_rstd;
    for (int d = tid; d < kHiddenSize; d += 256) {
        const float v = __bfloat162float(x[d]);
        const float g = __bfloat162float(w[d]);
        y[d] = __float2bfloat16_rn(v * rstd * g);
    }
}

// Applies fuse012 gates onto B_block [N, 3072]:
//   B[0] += gate0 * f; if (N > 1) B[1] += gate1 * f; if (N > 2) B[2] += gate2 * f;
__global__ void dfly_fuse012_gates_kernel(
    __nv_bfloat16* __restrict__ B_block,
    const __nv_bfloat16* __restrict__ f_3072,
    const __nv_bfloat16* __restrict__ g0_3072,
    const __nv_bfloat16* __restrict__ g1_3072,
    const __nv_bfloat16* __restrict__ g2_3072,
    int N)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= kHiddenSize) return;
    const float fv = __bfloat162float(f_3072[d]);
    if (N > 0 && g0_3072 != nullptr) {
        const float b0 = __bfloat162float(B_block[d]);
        const float gv = __bfloat162float(g0_3072[d]);
        B_block[d] = __float2bfloat16_rn(b0 + gv * fv);
    }
    if (N > 1 && g1_3072 != nullptr) {
        const float b1 = __bfloat162float(B_block[kHiddenSize + d]);
        const float gv = __bfloat162float(g1_3072[d]);
        B_block[kHiddenSize + d] = __float2bfloat16_rn(b1 + gv * fv);
    }
    if (N > 2 && g2_3072 != nullptr) {
        const float b2 = __bfloat162float(B_block[2 * kHiddenSize + d]);
        const float gv = __bfloat162float(g2_3072[d]);
        B_block[2 * kHiddenSize + d] = __float2bfloat16_rn(b2 + gv * fv);
    }
}

__device__ __forceinline__ float2 dfly_unpack_bf16x2(uint32_t bits) {
    __nv_bfloat162 v;
    v.x = __ushort_as_bfloat16(static_cast<unsigned short>(bits & 0xFFFFu));
    v.y = __ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t dfly_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    const uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(v.x));
    const uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(v.y));
    return lo | (hi << 16);
}

// out_logits_f32[v] = fp32(base_logits_bf16[v]) + slot_scale * out_logits_f32[v]
// 4-wide vectorized fast path (float4 + uint2 = 4 elems/thread) when 16B/8B aligned!
__global__ void dfly_add_scaled_delta_to_base_v4_kernel(
    float4* __restrict__ out_logits_f4,
    const uint2* __restrict__ base_logits_u2,
    float slot_scale,
    int vocab_v4)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_v4) return;
    float4 d = out_logits_f4[i];
    const uint2 b = base_logits_u2[i];
    const float2 f01 = dfly_unpack_bf16x2(b.x);
    const float2 f23 = dfly_unpack_bf16x2(b.y);
    d.x = fmaf(d.x, slot_scale, f01.x);
    d.y = fmaf(d.y, slot_scale, f01.y);
    d.z = fmaf(d.z, slot_scale, f23.x);
    d.w = fmaf(d.w, slot_scale, f23.y);
    out_logits_f4[i] = d;
}

__global__ void dfly_add_scaled_delta_to_base_kernel(
    float* __restrict__ out_logits_f32,
    const __nv_bfloat16* __restrict__ base_logits_bf16,
    float slot_scale,
    int vocab_local)
{
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < vocab_local) {
        const float base = __bfloat162float(base_logits_bf16[v]);
        out_logits_f32[v] = fmaf(out_logits_f32[v], slot_scale, base);
    }
}

// Confidence head: sigmoid(dot([h_draft[3072], low_bf16[128] * slot_scale], conf_w[3200]) + conf_b[0])
// Grid: 1 CTA, Block: 256 threads.
__global__ void dfly_confidence_head_kernel(
    const __nv_bfloat16* __restrict__ h_draft_3072,
    const __nv_bfloat16* __restrict__ low_128,
    float slot_scale,
    const __nv_bfloat16* __restrict__ conf_w_3200,
    const __nv_bfloat16* __restrict__ conf_b_1,
    float* __restrict__ out_conf_f32)
{
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    float acc = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        acc += __bfloat162float(h_draft_3072[d]) * __bfloat162float(conf_w_3200[d]);
    }
    if (tid < kDflyLogitCorrRank && low_128 != nullptr) {
        // Match dfly.py: low = low * slot_scale[slot].to(low.dtype)
        const float ls = __bfloat162float(__float2bfloat16_rn(__bfloat162float(low_128[tid]) * slot_scale));
        acc += ls * __bfloat162float(conf_w_3200[kHiddenSize + tid]);
    }

    acc = dfly_warp_sum(acc);
    __shared__ float sm_warp[8];
    if (lane_id == 0) sm_warp[warp_id] = acc;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) total += sm_warp[i];
        if (conf_b_1 != nullptr) {
            total += __bfloat162float(conf_b_1[0]);
        }
        out_conf_f32[0] = 1.0f / (1.0f + expf(-total));
    }
}

// Lossless greedy speculative verify (1 thread, zero host sync, zero spills):
// Accepts longest prefix where draft_ids[k] == target_ids[k] for k in [0..N-1],
// and always appends target_ids[k] as the guaranteed bonus token (num_accepted in [1..N+1]).
__global__ void dfly_verify_greedy_accept_kernel(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ target_ids,
    int32_t* __restrict__ out_accepted_ids,
    int32_t* __restrict__ out_num_accepted,
    int N)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int accepted = 0;
    for (int k = 0; k < N; ++k) {
        const int32_t tgt = target_ids[k];
        out_accepted_ids[k] = tgt;
        ++accepted;
        if (draft_ids[k] != tgt) {
            out_num_accepted[0] = accepted;
            return;
        }
    }
    out_accepted_ids[N] = target_ids[N];
    out_num_accepted[0] = N + 1;
}

// ============================================================================
// Internal DFly2.1 & SP2 Helpers
// ============================================================================

__device__ __forceinline__ uint32_t dfly_add_bf16x2(uint32_t a, uint32_t b) {
    const float2 fa = dfly_unpack_bf16x2(a);
    const float2 fb = dfly_unpack_bf16x2(b);
    return dfly_pack_bf16x2(fa.x + fb.x, fa.y + fb.y);
}

__global__ void bf16_add_inplace_v8_kernel(
    uint4* __restrict__ dst_v4,
    const uint4* __restrict__ add_v4,
    size_t n_v4)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_v4) return;
    uint4 d = dst_v4[idx];
    const uint4 a = add_v4[idx];
    d.x = dfly_add_bf16x2(d.x, a.x);
    d.y = dfly_add_bf16x2(d.y, a.y);
    d.z = dfly_add_bf16x2(d.z, a.z);
    d.w = dfly_add_bf16x2(d.w, a.w);
    dst_v4[idx] = d;
}

__global__ void bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ add,
    size_t n)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(add[idx]));
    }
}

__global__ void bf16_add_out_v8_kernel(
    const uint4* __restrict__ a_v4,
    const uint4* __restrict__ b_v4,
    uint4* __restrict__ out_v4,
    size_t n_v4)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_v4) return;
    const uint4 a = a_v4[idx];
    const uint4 b = b_v4[idx];
    uint4 o;
    o.x = dfly_add_bf16x2(a.x, b.x);
    o.y = dfly_add_bf16x2(a.y, b.y);
    o.z = dfly_add_bf16x2(a.z, b.z);
    o.w = dfly_add_bf16x2(a.w, b.w);
    out_v4[idx] = o;
}

__global__ void bf16_add_out_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

// Single-launch 6-CTA fused anchor selector for DFly2.1 speculative verify rollback:
//   - CTA 0: copies verify_h_all[k_row] (3072 BF16 = 384 uint4) -> anchor_h
//   - CTA 1..5 (d = blockIdx.x - 1): copies verify_topk_all[d, k_row, 0..510] -> topk_snap[d, 0..510]
// Replaces 6 tiny D2D cudaMemcpyAsync calls + 1 cudaStreamSynchronize per verify round!
__global__ void dfly_select_anchor_kernel(
    const uint4* __restrict__ verify_h_all_v4,     // [8, 384] uint4 (nullable)
    uint4* __restrict__ anchor_h_v4,               // [384]    uint4 (nullable)
    const int32_t* __restrict__ verify_topk_all,   // [5, 8, 511] I32 (nullable)
    int32_t* __restrict__ topk_snap,               // [5, 511]    I32 (nullable)
    int k_row)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0) {
        if (!verify_h_all_v4 || !anchor_h_v4) return;
        constexpr int kHiddenV4 = kHiddenSize / 8; // 384
        const uint4* src = verify_h_all_v4 + static_cast<size_t>(k_row) * kHiddenV4;
        for (int i = tid; i < kHiddenV4; i += 256) {
            anchor_h_v4[i] = src[i];
        }
    } else {
        if (!verify_topk_all || !topk_snap) return;
        const int d = static_cast<int>(blockIdx.x) - 1;
        if (d >= kDflyNumLayers) return;
        const int32_t* src = verify_topk_all
            + (static_cast<size_t>(d) * kDflyBlockSize + static_cast<size_t>(k_row)) * kIdxGroupBudget;
        int32_t* dst = topk_snap + static_cast<size_t>(d) * kIdxGroupBudget;
        for (int i = tid; i < kIdxGroupBudget; i += 256) {
            dst[i] = src[i];
        }
    }
}

__global__ void fp32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

__global__ void dfly_init_block_meta_kernel(
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_anchor,
    int32_t* __restrict__ out_kv_len,
    int32_t* __restrict__ out_prev_id,
    int32_t bonus_token,
    int32_t anchor_pos,
    int N)
{
    const int i = threadIdx.x;
    if (i < N) {
        out_ids[i] = (i == 0) ? bonus_token : kDflyMaskTokenId;
    }
    if (i == 0) {
        out_anchor[0] = anchor_pos;
        out_kv_len[0] = anchor_pos + N;
        out_prev_id[0] = bonus_token;
    }
}

// Copies a contiguous block of `count` 656-byte fp8_ds_mla rows between paged KV and linear staging
// (656 bytes = 41 x uint4 = 16-byte aligned!)
__global__ void sp2_scatter_paged_kv_656b_kernel(
    const uint4* __restrict__ linear_src_v4, // [M, 41] uint4
    uint4* __restrict__ paged_dst_v4,        // [num_pages * 64, 41] uint4
    const int32_t* __restrict__ slot_mapping,
    int M)
{
    constexpr int kRowV4 = kFp8DsMlaBytesPerTok / 16; // 41
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * kRowV4;
    if (idx < total) {
        const int v = static_cast<int>(idx % kRowV4);
        const int m = static_cast<int>(idx / kRowV4);
        const int32_t slot = slot_mapping[m];
        if (slot >= 0) {
            paged_dst_v4[static_cast<size_t>(slot) * kRowV4 + v] = linear_src_v4[idx];
        }
    }
}

__global__ void sp2_iota_kernel(int32_t* __restrict__ out, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) out[i] = i;
}

} // namespace

// ============================================================================
// Public DFly2.1 Kernels Declared in include/hy41/kernels.h
// ============================================================================

int dfly_fuse012_bf16(CublasLtContext* lt,
                      void* B_block_bf16,
                      const void* h_target_bf16,
                      const void* enorm_bf16,
                      const void* hnorm_bf16,
                      const void* eh_proj_bf16,
                      const void* gate0_bf16,
                      const void* gate1_bf16,
                      const void* gate2_bf16,
                      void* scratch_bf16,
                      int N,
                      cudaStream_t s)
{
    if (!lt || !B_block_bf16 || !h_target_bf16 || !eh_proj_bf16 || !scratch_bf16 || N <= 0) {
        return -1;
    }
    // scratch_bf16 layout (>= 9216 BF16): [0:6144) concat_in | [6144:9216) f_out
    uint16_t* d_concat = reinterpret_cast<uint16_t*>(scratch_bf16);
    uint16_t* d_f_out  = d_concat + 2 * kHiddenSize;

    dfly_norm_concat_6144_kernel<<<2u, 256u, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(B_block_bf16),
        reinterpret_cast<const __nv_bfloat16*>(enorm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(h_target_bf16),
        reinterpret_cast<const __nv_bfloat16*>(hnorm_bf16),
        reinterpret_cast<__nv_bfloat16*>(d_concat),
        kRmsNormEps);
    CUDA_CHECK_RET(cudaGetLastError());

    int rc = cublaslt_bf16_gemm(lt,
                                eh_proj_bf16,
                                d_concat,
                                d_f_out,
                                /*M=*/1,
                                /*N=*/kHiddenSize,
                                /*K=*/2 * kHiddenSize,
                                /*out_fp32=*/false,
                                /*beta=*/0.0f,
                                s);
    if (rc != 0) return rc;

    const unsigned int blocks = static_cast<unsigned int>((kHiddenSize + 255) / 256);
    dfly_fuse012_gates_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(B_block_bf16),
        reinterpret_cast<const __nv_bfloat16*>(d_f_out),
        reinterpret_cast<const __nv_bfloat16*>(gate0_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate1_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate2_bf16),
        N);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int dfly_logit_correction_fp32(CublasLtContext* lt,
                               const void* base_logits_bf16,
                               const void* low_bf16,
                               const void* lc_out_proj_bf16,
                               float slot_scale,
                               float* out_logits_f32,
                               int vocab_local,
                               cudaStream_t s,
                               const void* h_draft_bf16,
                               const void* conf_w_bf16,
                               const void* conf_b_bf16,
                               float* out_conf_f32)
{
    if (!lt || !base_logits_bf16 || !low_bf16 || !lc_out_proj_bf16 || !out_logits_f32 || vocab_local <= 0) {
        return -1;
    }

    // 1. delta_f32 = low_bf16 [1, 128] @ lc_out_proj [vocab_local, 128]^T -> out_logits_f32 [vocab_local]
    int rc = cublaslt_bf16_gemm(lt,
                                lc_out_proj_bf16,
                                low_bf16,
                                out_logits_f32,
                                /*M=*/1,
                                /*N=*/vocab_local,
                                /*K=*/kDflyLogitCorrRank,
                                /*out_fp32=*/true,
                                /*beta=*/0.0f,
                                s);
    if (rc != 0) return rc;

    // 2. out_logits_f32 = fp32(base_logits_bf16) + slot_scale * delta_f32
    const bool vec4_ok = ((vocab_local & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out_logits_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(base_logits_bf16) & 7u) == 0u);
    if (vec4_ok) {
        const int vocab_v4 = vocab_local >> 2;
        const unsigned int blocks = static_cast<unsigned int>((vocab_v4 + 255) / 256);
        dfly_add_scaled_delta_to_base_v4_kernel<<<blocks, 256u, 0, s>>>(
            reinterpret_cast<float4*>(out_logits_f32),
            reinterpret_cast<const uint2*>(base_logits_bf16),
            slot_scale,
            vocab_v4);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((vocab_local + 255) / 256);
        dfly_add_scaled_delta_to_base_kernel<<<blocks, 256u, 0, s>>>(
            out_logits_f32,
            reinterpret_cast<const __nv_bfloat16*>(base_logits_bf16),
            slot_scale,
            vocab_local);
    }
    CUDA_CHECK_RET(cudaGetLastError());

    // 3. Optional confidence head: sigmoid(dot([h_draft, low * slot_scale], conf_w) + conf_b)
    if (h_draft_bf16 != nullptr && conf_w_bf16 != nullptr && out_conf_f32 != nullptr) {
        dfly_confidence_head_kernel<<<1u, 256u, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_draft_bf16),
            reinterpret_cast<const __nv_bfloat16*>(low_bf16),
            slot_scale,
            reinterpret_cast<const __nv_bfloat16*>(conf_w_bf16),
            reinterpret_cast<const __nv_bfloat16*>(conf_b_bf16),
            out_conf_f32);
        CUDA_CHECK_RET(cudaGetLastError());
    }
    return 0;
}

int dfly_verify_greedy_accept(const int32_t* d_draft_ids,
                              const int32_t* d_target_ids,
                              int32_t* d_out_accepted_ids,
                              int32_t* d_out_num_accepted,
                              int N,
                              cudaStream_t s)
{
    if (!d_draft_ids || !d_target_ids || !d_out_accepted_ids || !d_out_num_accepted || N <= 0) {
        return -1;
    }
    dfly_verify_greedy_accept_kernel<<<1u, 1u, 0, s>>>(
        d_draft_ids, d_target_ids, d_out_accepted_ids, d_out_num_accepted, N);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Internal Helper Wrappers (namespace hy41::detail)
// ============================================================================
namespace detail {

int dfly_norm_concat_6144_bf16(const void* a_3072,
                               const void* wa_3072,
                               const void* b_3072,
                               const void* wb_3072,
                               void* out_6144,
                               float eps,
                               cudaStream_t s)
{
    dfly_norm_concat_6144_kernel<<<2u, 256u, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_3072),
        reinterpret_cast<const __nv_bfloat16*>(wa_3072),
        reinterpret_cast<const __nv_bfloat16*>(b_3072),
        reinterpret_cast<const __nv_bfloat16*>(wb_3072),
        reinterpret_cast<__nv_bfloat16*>(out_6144),
        eps);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int dfly_init_block_meta(int32_t* out_ids,
                         int32_t* out_anchor,
                         int32_t* out_kv_len,
                         int32_t* out_prev_id,
                         int32_t bonus_token,
                         int32_t anchor_pos,
                         int N,
                         cudaStream_t s)
{
    dfly_init_block_meta_kernel<<<1u, 32u, 0, s>>>(
        out_ids, out_anchor, out_kv_len, out_prev_id, bonus_token, anchor_pos, N);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int bf16_add_inplace(void* dst_bf16, const void* add_bf16, size_t n, cudaStream_t s) {
    if (n == 0) return 0;
    const bool v8_ok = ((n & 7ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(add_bf16) & 15u) == 0u);
    if (v8_ok) {
        const size_t n_v4 = n >> 3;
        const unsigned int blocks = static_cast<unsigned int>((n_v4 + 255ULL) / 256ULL);
        bf16_add_inplace_v8_kernel<<<blocks, 256u, 0, s>>>(
            reinterpret_cast<uint4*>(dst_bf16),
            reinterpret_cast<const uint4*>(add_bf16),
            n_v4);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        bf16_add_inplace_kernel<<<blocks, 256u, 0, s>>>(
            reinterpret_cast<__nv_bfloat16*>(dst_bf16),
            reinterpret_cast<const __nv_bfloat16*>(add_bf16),
            n);
    }
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int bf16_add_out(const void* a_bf16, const void* b_bf16, void* out_bf16, size_t n, cudaStream_t s) {
    if (n == 0) return 0;
    const bool v8_ok = ((n & 7ULL) == 0ULL) &&
                       ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(b_bf16) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (v8_ok) {
        const size_t n_v4 = n >> 3;
        const unsigned int blocks = static_cast<unsigned int>((n_v4 + 255ULL) / 256ULL);
        bf16_add_out_v8_kernel<<<blocks, 256u, 0, s>>>(
            reinterpret_cast<const uint4*>(a_bf16),
            reinterpret_cast<const uint4*>(b_bf16),
            reinterpret_cast<uint4*>(out_bf16),
            n_v4);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
        bf16_add_out_kernel<<<blocks, 256u, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(a_bf16),
            reinterpret_cast<const __nv_bfloat16*>(b_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n);
    }
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int dfly_select_anchor(const void* verify_h_all_bf16,
                       void* anchor_h_bf16,
                       const int32_t* verify_topk_all,
                       int32_t* topk_snap,
                       int k_row,
                       cudaStream_t s)
{
    if (k_row < 0 || k_row >= kDflyBlockSize) return -1;
    dfly_select_anchor_kernel<<<static_cast<unsigned int>(1 + kDflyNumLayers), 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(verify_h_all_bf16),
        reinterpret_cast<uint4*>(anchor_h_bf16),
        verify_topk_all,
        topk_snap,
        k_row);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int fp32_to_bf16(const float* src_f32, void* dst_bf16, size_t n, cudaStream_t s) {
    if (n == 0) return 0;
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fp32_to_bf16_kernel<<<blocks, 256u, 0, s>>>(
        src_f32, reinterpret_cast<__nv_bfloat16*>(dst_bf16), n);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int sp2_scatter_paged_kv_656b(const uint8_t* linear_src,
                              uint8_t* paged_dst,
                              const int32_t* slot_mapping,
                              int M,
                              cudaStream_t s)
{
    if (M <= 0) return 0;
    const size_t total = static_cast<size_t>(M) * (kFp8DsMlaBytesPerTok / 16);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    sp2_scatter_paged_kv_656b_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(linear_src),
        reinterpret_cast<uint4*>(paged_dst),
        slot_mapping,
        M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int sp2_iota_i32(int32_t* out, int M, cudaStream_t s) {
    if (M <= 0) return 0;
    const unsigned int blocks = static_cast<unsigned int>((M + 255) / 256);
    sp2_iota_kernel<<<blocks, 256u, 0, s>>>(out, M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

} // namespace detail
} // namespace hy41
