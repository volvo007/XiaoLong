// ============================================================================
// Hy4.1-flash SM120 FP8 Engram GPU Apply Kernels & Internal Model Glue Kernels
//   Canonical math: docs/SPEC.md §4.4–4.5 (vllm engram_ops.py bit-exact parity)
//   Strict SM120 SASS hygiene:
//     - ZERO LOCAL / ZERO STACK register spills
//     - ZERO cp.async .L2::cache_hint descriptors
//     - ALL Engram RMSNorms use eps = FLT_EPSILON = 2^-23 (1.1920929e-7f)!
//     - NO depthwise short conv
// ============================================================================

#include "hy41/kernels.h"
#include "hy41/config.h"

#include <cuda_bf16.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace hy41 {

namespace {

// Bit-exact IEEE FP8 E4M3FN -> FP32 decode (register-only, zero LUT, zero spills,
// identical semantics across CUDA 12.8 and CUDA 13.0).
__device__ __forceinline__ float e4m3fn_to_fp32(uint8_t b) {
    const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) {
            return __uint_as_float(s << 31);
        }
        const float val = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -val : val;
    }
    if (e == 15u && m == 7u) {
        return __uint_as_float(0x7FC00000u);
    }
    return __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float bf16_to_fp32(uint16_t raw) {
    __nv_bfloat16 h;
    *reinterpret_cast<uint16_t*>(&h) = raw;
    return __bfloat162float(h);
}

__device__ __forceinline__ float round_bf16(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// ----------------------------------------------------------------------------
// Kernel 1: engram_dequant_perhead_norm_kernel
//   Matches vllm/models/hy_v4_flash/common/engram_ops.py:_lookup_norm_kernel 1:1
//   - Multiplies fp32(fp8) * fp32(weight_scale_inv)
//   - 96-dim RMSNorm with eps = FLT_EPSILON = 2^-23
//   - Grid: (M, head_count), Block: 96 threads (3 warps, 1 dim per thread)
// ----------------------------------------------------------------------------
__global__ void engram_dequant_perhead_norm_kernel(
    const uint8_t* __restrict__ rx_fp8,
    const uint16_t* __restrict__ rx_inv_scale_bf16,
    const __nv_bfloat16* __restrict__ per_head_norms,
    __nv_bfloat16* __restrict__ out_e_bf16,
    int head_count)
{
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0 .. 95

    const size_t mh = static_cast<size_t>(m) * static_cast<size_t>(head_count)
                    + static_cast<size_t>(h);
    const float inv_scale = bf16_to_fp32(rx_inv_scale_bf16[mh]);
    const float x = e4m3fn_to_fp32(rx_fp8[mh * kEngramHeadDim + d]) * inv_scale;

    const float sq = warp_reduce_sum(x * x);
    __shared__ float sm_warp[3];
    const int warp_id = d >> 5;
    const int lane_id = d & 31;
    if (lane_id == 0) {
        sm_warp[warp_id] = sq;
    }
    __syncthreads();

    const float total_sq = sm_warp[0] + sm_warp[1] + sm_warp[2];
    const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(kEngramHeadDim)) + kEngramEps);
    const float gamma = __bfloat162float(per_head_norms[static_cast<size_t>(h) * kEngramHeadDim + d]);
    out_e_bf16[mh * kEngramHeadDim + d] = __float2bfloat16_rn(x * rstd * gamma);
}

// ----------------------------------------------------------------------------
// Kernel 2: engram_gated_ihc_update_kernel
//   Matches vllm/models/hy_v4_flash/common/engram_ops.py:_gated_update_kernel 1:1
//   - Exact BF16 rounding boundaries on key, normed_query, products, dot,
//     dot/sqrt(3072), mag, gate, and update
//   - ALL 3 RMSNorms (key, query, value) use eps = FLT_EPSILON = 2^-23
//   - Grid: M * 4 (one CTA per (token, iHC channel)), Block: 256 threads
// ----------------------------------------------------------------------------
__global__ void engram_gated_ihc_update_kernel(
    __nv_bfloat16* __restrict__ R_h4_bf16,
    const __nv_bfloat16* __restrict__ proj_15360_bf16,
    const uint8_t* __restrict__ valid_mask,
    const __nv_bfloat16* __restrict__ norm_key_4x3072,
    const __nv_bfloat16* __restrict__ norm_query_4x3072,
    const __nv_bfloat16* __restrict__ pre_gamma_3072,
    const __nv_bfloat16* __restrict__ hc_scales_4x3072)
{
    const int prog = blockIdx.x;
    const int m = prog / kHcMult;
    const int c = prog % kHcMult;
    if (valid_mask != nullptr && valid_mask[m] == 0u) {
        return;
    }

    const int tid = threadIdx.x; // 0 .. 255
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const size_t q_base = (static_cast<size_t>(m) * kHcMult + static_cast<size_t>(c)) * kHiddenSize;
    const size_t p_base = static_cast<size_t>(m) * kEngramProjOutDim;
    const size_t k_base = p_base + static_cast<size_t>(c) * kHiddenSize;
    const size_t v_base = p_base + static_cast<size_t>(kHcMult) * kHiddenSize;
    const size_t c_base = static_cast<size_t>(c) * kHiddenSize;

    // Pass 1: RMS sums for key, query, value (zero spills; 3072 BF16 = 6 KiB stays L1-hot)
    float local_k2 = 0.0f;
    float local_q2 = 0.0f;
    float local_v2 = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        const float kv = __bfloat162float(proj_15360_bf16[k_base + d]);
        const float qv = __bfloat162float(R_h4_bf16[q_base + d]);
        const float vv = __bfloat162float(proj_15360_bf16[v_base + d]);
        local_k2 += kv * kv;
        local_q2 += qv * qv;
        local_v2 += vv * vv;
    }

    local_k2 = warp_reduce_sum(local_k2);
    local_q2 = warp_reduce_sum(local_q2);
    local_v2 = warp_reduce_sum(local_v2);

    __shared__ float sm_k[8];
    __shared__ float sm_q[8];
    __shared__ float sm_v[8];
    __shared__ float sm_scalar[4]; // [0]=rstd_k, [1]=rstd_q, [2]=rstd_v, [3]=gate

    if (lane_id == 0) {
        sm_k[warp_id] = local_k2;
        sm_q[warp_id] = local_q2;
        sm_v[warp_id] = local_v2;
    }
    __syncthreads();

    if (tid == 0) {
        float sk = 0.0f, sq = 0.0f, sv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sk += sm_k[w];
            sq += sm_q[w];
            sv += sm_v[w];
        }
        const float inv_d = 1.0f / static_cast<float>(kHiddenSize);
        sm_scalar[0] = rsqrtf(sk * inv_d + kEngramEps);
        sm_scalar[1] = rsqrtf(sq * inv_d + kEngramEps);
        sm_scalar[2] = rsqrtf(sv * inv_d + kEngramEps);
    }
    __syncthreads();

    const float rstd_k = sm_scalar[0];
    const float rstd_q = sm_scalar[1];
    const float rstd_v = sm_scalar[2];

    // Pass 2: Normalized dot product with exact BF16 boundaries
    float local_dot = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        const float kv = __bfloat162float(proj_15360_bf16[k_base + d]);
        const float qv = __bfloat162float(R_h4_bf16[q_base + d]);
        const float nk = __bfloat162float(norm_key_4x3072[c_base + d]);
        const float nq = __bfloat162float(norm_query_4x3072[c_base + d]);

        const float k_hat = round_bf16(kv * rstd_k * nk);
        const float q_hat = round_bf16(qv * rstd_q * nq);
        const float prod = round_bf16(k_hat * q_hat);
        local_dot += prod;
    }

    local_dot = warp_reduce_sum(local_dot);
    if (lane_id == 0) {
        sm_k[warp_id] = local_dot;
    }
    __syncthreads();

    if (tid == 0) {
        float dot_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            dot_sum += sm_k[w];
        }
        float dot = round_bf16(dot_sum);
        dot = round_bf16(dot * (1.0f / sqrtf(static_cast<float>(kHiddenSize))));
        const float mag = round_bf16(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
        const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        const float gate = round_bf16(1.0f / (1.0f + expf(-(sgn * mag))));
        sm_scalar[3] = gate;
    }
    __syncthreads();

    const float gate = sm_scalar[3];

    // Pass 3: Value RMSNorm (stays FP32!) + per-stream scale + residual add
    for (int d = tid; d < kHiddenSize; d += 256) {
        const float qv = __bfloat162float(R_h4_bf16[q_base + d]);
        const float vv = __bfloat162float(proj_15360_bf16[v_base + d]);
        const float pg = __bfloat162float(pre_gamma_3072[d]);
        const float hs = __bfloat162float(hc_scales_4x3072[c_base + d]);

        const float signal = pg * vv * rstd_v;
        const float update = round_bf16((gate + hs) * signal);
        R_h4_bf16[q_base + d] = __float2bfloat16_rn(qv + update);
    }
}

// ----------------------------------------------------------------------------
// Internal Glue Kernels (Zero-Spill, Simple & Exact)
// ----------------------------------------------------------------------------
__global__ void add_bias_row_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (idx < total) {
        const int col = static_cast<int>(idx % static_cast<size_t>(N));
        const float sum = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
        y[idx] = __float2bfloat16_rn(sum);
    }
}

__global__ void embed_lookup_bf16_kernel(
    const uint4* __restrict__ table_v4,
    const int32_t* __restrict__ token_ids,
    uint4* __restrict__ out_v4,
    int M,
    int vec_cols,
    int vocab_size)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t id = token_ids[m];
    const bool valid = (id >= 0 && id < vocab_size);
    const size_t dst_row = static_cast<size_t>(m) * vec_cols;
    const size_t src_row = valid ? static_cast<size_t>(id) * vec_cols : 0;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        out_v4[dst_row + c] = valid ? table_v4[src_row + c] : zero4;
    }
}

__global__ void split_kv_a_and_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ kv_a_576,
    const __nv_bfloat16* __restrict__ kv_a_norm_512,
    __nv_bfloat16* __restrict__ out_c_kv_512,
    __nv_bfloat16* __restrict__ out_k_pe_64,
    float eps)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0 .. 255
    const size_t in_base = static_cast<size_t>(m) * kKvAbsorbedDim;

    const float v0 = __bfloat162float(kv_a_576[in_base + tid]);
    const float v1 = __bfloat162float(kv_a_576[in_base + tid + 256]);
    float sq = warp_reduce_sum(v0 * v0 + v1 * v1);

    __shared__ float sm_warp[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        sm_warp[warp_id] = sq;
    }
    __syncthreads();

    __shared__ float sm_rstd;
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sm_warp[w];
        sm_rstd = rsqrtf(total * (1.0f / static_cast<float>(kKvLoraRank)) + eps);
    }
    __syncthreads();

    const float rstd = sm_rstd;
    const size_t c_base = static_cast<size_t>(m) * kKvLoraRank;
    out_c_kv_512[c_base + tid]       = __float2bfloat16_rn(v0 * rstd * __bfloat162float(kv_a_norm_512[tid]));
    out_c_kv_512[c_base + tid + 256] = __float2bfloat16_rn(v1 * rstd * __bfloat162float(kv_a_norm_512[tid + 256]));

    if (tid < kQkRopeDim) {
        out_k_pe_64[static_cast<size_t>(m) * kQkRopeDim + tid] = kv_a_576[in_base + kKvLoraRank + tid];
    }
}

__global__ void mla_extract_q_nope_mhd_to_hmd_v4_kernel(
    const uint4* __restrict__ q_b_v4,
    uint4* __restrict__ q_nope_hmd_v4,
    int M,
    int H)
{
    // 192 BF16 = 24 uint4; 256 BF16 = 32 uint4
    constexpr int kNopeV4 = kQkNopeDim / 8;
    constexpr int kHeadV4 = kQkHeadDim / 8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * H * kNopeV4;
    if (idx < total) {
        const int d = static_cast<int>(idx % kNopeV4);
        const size_t rem = idx / kNopeV4;
        const int h = static_cast<int>(rem % H);
        const int m = static_cast<int>(rem / H);
        const size_t src = (static_cast<size_t>(m) * H + h) * kHeadV4 + d;
        const size_t dst = (static_cast<size_t>(h) * M + m) * kNopeV4 + d;
        q_nope_hmd_v4[dst] = q_b_v4[src];
    }
}

__global__ void mla_pack_q_abs_hmd_to_mhd_v4_kernel(
    const uint4* __restrict__ q_abs_nope_hmd_v4,
    const uint4* __restrict__ q_b_mhd_v4,
    uint4* __restrict__ q_abs_mhd_v4,
    int M,
    int H)
{
    // 512 BF16 = 64 uint4; 576 BF16 = 72 uint4; 192 BF16 = 24 uint4; 256 BF16 = 32 uint4
    constexpr int kKvV4   = kKvLoraRank / 8;
    constexpr int kAbsV4  = kKvAbsorbedDim / 8;
    constexpr int kNopeV4 = kQkNopeDim / 8;
    constexpr int kHeadV4 = kQkHeadDim / 8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * H * kAbsV4;
    if (idx < total) {
        const int d = static_cast<int>(idx % kAbsV4);
        const size_t rem = idx / kAbsV4;
        const int h = static_cast<int>(rem % H);
        const int m = static_cast<int>(rem / H);
        if (d < kKvV4) {
            const size_t src = (static_cast<size_t>(h) * M + m) * kKvV4 + d;
            q_abs_mhd_v4[idx] = q_abs_nope_hmd_v4[src];
        } else {
            const int r = d - kKvV4;
            const size_t src = (static_cast<size_t>(m) * H + h) * kHeadV4 + kNopeV4 + r;
            q_abs_mhd_v4[idx] = q_b_mhd_v4[src];
        }
    }
}

__global__ void mla_transpose_mhd_to_hmd_v4_kernel(
    const uint4* __restrict__ in_mhd_v4,
    uint4* __restrict__ out_hmd_v4,
    int M,
    int H,
    int D_v4)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * H * D_v4;
    if (idx < total) {
        const int d = static_cast<int>(idx % D_v4);
        const size_t rem = idx / D_v4;
        const int h = static_cast<int>(rem % H);
        const int m = static_cast<int>(rem / H);
        out_hmd_v4[(static_cast<size_t>(h) * M + m) * D_v4 + d] = in_mhd_v4[idx];
    }
}

__global__ void mla_transpose_hmd_to_mhd_v4_kernel(
    const uint4* __restrict__ in_hmd_v4,
    uint4* __restrict__ out_mhd_v4,
    int M,
    int H,
    int D_v4)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * H * D_v4;
    if (idx < total) {
        const int d = static_cast<int>(idx % D_v4);
        const size_t rem = idx / D_v4;
        const int m = static_cast<int>(rem % M);
        const int h = static_cast<int>(rem / M);
        out_mhd_v4[(static_cast<size_t>(m) * H + h) * D_v4 + d] = in_hmd_v4[idx];
    }
}

__global__ void compute_swa_slot_mapping_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_slots,
    int M,
    int swa_cap)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        int32_t p = positions[i];
        int32_t r = p % swa_cap;
        out_slots[i] = (r < 0) ? (r + swa_cap) : r;
    }
}

__global__ void compute_swa_prefix_slots_kernel(
    int32_t* __restrict__ out_slots,
    int prefix_start,
    int prefix_len,
    int swa_cap)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < prefix_len) {
        int32_t p = prefix_start + i;
        out_slots[i] = p % swa_cap;
    }
}

__global__ void unpack_swa_kv_b_with_kpe_v4_kernel(
    const uint4* __restrict__ kv_b_448_v4,
    const uint4* __restrict__ k_pe_64_v4,
    uint4* __restrict__ out_K_256_v4,
    uint4* __restrict__ out_V_256_v4,
    int kv_len,
    int H)
{
    // 256 BF16 = 32 uint4; 192 BF16 = 24 uint4; 64 BF16 = 8 uint4; 448 BF16 = 56 uint4
    constexpr int kHeadV4 = kQkHeadDim / 8;
    constexpr int kNopeV4 = kQkNopeDim / 8;
    constexpr int kRopeV4 = kQkRopeDim / 8;
    constexpr int kKvbV4  = (kQkNopeDim + kVHeadDim) / 8;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(kv_len) * H * kHeadV4;
    if (idx < total) {
        const int d = static_cast<int>(idx % kHeadV4);
        const size_t rem = idx / kHeadV4;
        const int h = static_cast<int>(rem % H);
        const int t = static_cast<int>(rem / H);
        const size_t kvb_base = (static_cast<size_t>(t) * H + h) * kKvbV4;
        if (d < kNopeV4) {
            out_K_256_v4[idx] = kv_b_448_v4[kvb_base + d];
        } else {
            out_K_256_v4[idx] = k_pe_64_v4[static_cast<size_t>(t) * kRopeV4 + (d - kNopeV4)];
        }
        out_V_256_v4[idx] = kv_b_448_v4[kvb_base + kNopeV4 + d];
    }
}

__global__ void indexer_assemble_groups_kernel(
    const __nv_bfloat16* __restrict__ k_tok_bf16,
    const float* __restrict__ tail_ring_16x131,
    __nv_bfloat16* __restrict__ out_k_4grp_bf16,
    int32_t* __restrict__ out_grp_start_pos,
    int start_pos,
    int first_group_id,
    int num_new_groups)
{
    const int g = blockIdx.x;
    if (g >= num_new_groups) return;
    const int tid = threadIdx.x; // 0 .. 127
    const int grp_id = first_group_id + g;
    const int grp_pos0 = grp_id * kIdxCompressRatio;
    if (tid == 0) {
        out_grp_start_pos[g] = grp_pos0;
    }

    #pragma unroll
    for (int r = 0; r < kIdxCompressRatio; ++r) {
        const int pos = grp_pos0 + r;
        __nv_bfloat16 val;
        if (pos < start_pos) {
            const int slot = pos % kIdxTailRingCap;
            val = __float2bfloat16_rn(tail_ring_16x131[slot * kIdxTailEntryFloats + tid]);
        } else {
            const int m = pos - start_pos;
            val = k_tok_bf16[static_cast<size_t>(m) * kIdxHeadDim + tid];
        }
        const size_t dst = (static_cast<size_t>(g) * kIdxCompressRatio + r) * kIdxHeadDim + tid;
        out_k_4grp_bf16[dst] = val;
    }
}

__global__ void indexer_update_tail_ring_kernel(
    const __nv_bfloat16* __restrict__ k_tok_bf16,
    float* __restrict__ tail_ring_16x131,
    int start_pos,
    int M,
    int first_m_to_write)
{
    const int idx_m = first_m_to_write + blockIdx.x;
    if (idx_m >= M) return;
    const int tid = threadIdx.x; // 0 .. 130
    const int pos = start_pos + idx_m;
    const int slot = pos % kIdxTailRingCap;
    if (tid < kIdxHeadDim) {
        tail_ring_16x131[slot * kIdxTailEntryFloats + tid] =
            __bfloat162float(k_tok_bf16[static_cast<size_t>(idx_m) * kIdxHeadDim + tid]);
    } else if (tid < kIdxTailEntryFloats) {
        tail_ring_16x131[slot * kIdxTailEntryFloats + tid] = static_cast<float>(pos);
    }
}

} // namespace

// ============================================================================
// Public Kernel Wrappers Declared in include/hy41/kernels.h
// ============================================================================

int engram_dequant_perhead_norm(const uint8_t* rx_fp8,
                                const uint16_t* rx_inv_scale_bf16,
                                const void* per_head_norms_bf16,
                                void* out_e_bf16,
                                int M,
                                int head_count,
                                cudaStream_t s)
{
    if (M <= 0 || head_count <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>(head_count));
    const dim3 block(static_cast<unsigned int>(kEngramHeadDim));
    engram_dequant_perhead_norm_kernel<<<grid, block, 0, s>>>(
        rx_fp8,
        rx_inv_scale_bf16,
        reinterpret_cast<const __nv_bfloat16*>(per_head_norms_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_e_bf16),
        head_count);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int engram_dequant_gate_ihc_add(void* R_h4_bf16,
                                const void* proj_15360_bf16,
                                const uint8_t* valid_mask,
                                const void* norm_key_4x3072,
                                const void* norm_query_4x3072,
                                const void* pre_gamma_3072,
                                const void* hc_scales_4x3072,
                                int M,
                                cudaStream_t s)
{
    if (M <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(M * kHcMult));
    const dim3 block(256u);
    engram_gated_ihc_update_kernel<<<grid, block, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(R_h4_bf16),
        reinterpret_cast<const __nv_bfloat16*>(proj_15360_bf16),
        valid_mask,
        reinterpret_cast<const __nv_bfloat16*>(norm_key_4x3072),
        reinterpret_cast<const __nv_bfloat16*>(norm_query_4x3072),
        reinterpret_cast<const __nv_bfloat16*>(pre_gamma_3072),
        reinterpret_cast<const __nv_bfloat16*>(hc_scales_4x3072));
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

// ============================================================================
// Internal Model/Engram Glue Wrappers (namespace hy41::detail)
// ============================================================================
namespace detail {

int engram_add_bias_bf16_inplace(void* y_bf16,
                                 const void* bias_bf16,
                                 int M,
                                 int N,
                                 cudaStream_t s)
{
    if (M <= 0 || N <= 0) return 0;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const unsigned int threads = 256u;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    add_bias_row_bf16_kernel<<<blocks, threads, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(y_bf16),
        reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
        M,
        N);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int embed_lookup_bf16(const void* embed_table_bf16,
                      const int32_t* token_ids,
                      void* out_bf16,
                      int M,
                      int D,
                      cudaStream_t s)
{
    if (M <= 0 || D <= 0) return 0;
    // D=3072 -> 3072*2 = 6144 bytes = 384 uint4 elements
    const int vec_cols = (D * 2) / 16;
    embed_lookup_bf16_kernel<<<static_cast<unsigned int>(M), 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(embed_table_bf16),
        token_ids,
        reinterpret_cast<uint4*>(out_bf16),
        M,
        vec_cols,
        kVocabSize);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int split_kv_a_and_norm_bf16(const void* kv_a_576_bf16,
                             const void* kv_a_norm_512_bf16,
                             void* out_c_kv_512_bf16,
                             void* out_k_pe_64_bf16,
                             int M,
                             float eps,
                             cudaStream_t s)
{
    if (M <= 0) return 0;
    split_kv_a_and_norm_bf16_kernel<<<static_cast<unsigned int>(M), 256u, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_a_576_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_a_norm_512_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_c_kv_512_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_k_pe_64_bf16),
        eps);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int mla_extract_q_nope_mhd_to_hmd(const void* q_b_m_h_256,
                                  void* q_nope_h_m_192,
                                  int M,
                                  int H,
                                  cudaStream_t s)
{
    if (M <= 0 || H <= 0) return 0;
    const size_t total = static_cast<size_t>(M) * H * (kQkNopeDim / 8);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    mla_extract_q_nope_mhd_to_hmd_v4_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(q_b_m_h_256),
        reinterpret_cast<uint4*>(q_nope_h_m_192),
        M,
        H);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int mla_pack_q_abs_hmd_to_mhd(const void* q_abs_nope_h_m_512,
                              const void* q_b_m_h_256,
                              void* q_abs_m_h_576,
                              int M,
                              int H,
                              cudaStream_t s)
{
    if (M <= 0 || H <= 0) return 0;
    const size_t total = static_cast<size_t>(M) * H * (kKvAbsorbedDim / 8);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    mla_pack_q_abs_hmd_to_mhd_v4_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(q_abs_nope_h_m_512),
        reinterpret_cast<const uint4*>(q_b_m_h_256),
        reinterpret_cast<uint4*>(q_abs_m_h_576),
        M,
        H);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int mla_transpose_mhd_to_hmd(const void* in_m_h_d,
                             void* out_h_m_d,
                             int M,
                             int H,
                             int D,
                             cudaStream_t s)
{
    if (M <= 0 || H <= 0 || D <= 0) return 0;
    const int D_v4 = D / 8;
    const size_t total = static_cast<size_t>(M) * H * D_v4;
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    mla_transpose_mhd_to_hmd_v4_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(in_m_h_d),
        reinterpret_cast<uint4*>(out_h_m_d),
        M,
        H,
        D_v4);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int mla_transpose_hmd_to_mhd(const void* in_h_m_d,
                             void* out_m_h_d,
                             int M,
                             int H,
                             int D,
                             cudaStream_t s)
{
    if (M <= 0 || H <= 0 || D <= 0) return 0;
    const int D_v4 = D / 8;
    const size_t total = static_cast<size_t>(M) * H * D_v4;
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    mla_transpose_hmd_to_mhd_v4_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(in_h_m_d),
        reinterpret_cast<uint4*>(out_m_h_d),
        M,
        H,
        D_v4);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int compute_swa_slot_mapping(const int32_t* positions,
                             int32_t* out_slots,
                             int M,
                             int swa_cap,
                             cudaStream_t s)
{
    if (M <= 0) return 0;
    const unsigned int blocks = static_cast<unsigned int>((M + 255) / 256);
    compute_swa_slot_mapping_kernel<<<blocks, 256u, 0, s>>>(positions, out_slots, M, swa_cap);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int compute_swa_prefix_slots(int32_t* out_slots,
                             int prefix_start,
                             int prefix_len,
                             int swa_cap,
                             cudaStream_t s)
{
    if (prefix_len <= 0) return 0;
    const unsigned int blocks = static_cast<unsigned int>((prefix_len + 255) / 256);
    compute_swa_prefix_slots_kernel<<<blocks, 256u, 0, s>>>(out_slots, prefix_start, prefix_len, swa_cap);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int unpack_swa_kv_b_with_kpe(const void* kv_b_448,
                             const void* k_pe_64,
                             void* out_K_256,
                             void* out_V_256,
                             int kv_len,
                             int H,
                             cudaStream_t s)
{
    if (kv_len <= 0 || H <= 0) return 0;
    const size_t total = static_cast<size_t>(kv_len) * H * (kQkHeadDim / 8);
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    unpack_swa_kv_b_with_kpe_v4_kernel<<<blocks, 256u, 0, s>>>(
        reinterpret_cast<const uint4*>(kv_b_448),
        reinterpret_cast<const uint4*>(k_pe_64),
        reinterpret_cast<uint4*>(out_K_256),
        reinterpret_cast<uint4*>(out_V_256),
        kv_len,
        H);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int indexer_assemble_groups_and_update_tail(const void* k_tok_bf16,
                                            float* tail_ring_16x131,
                                            void* out_k_4grp_bf16,
                                            int32_t* out_grp_start_pos,
                                            int start_pos,
                                            int M,
                                            int first_group_id,
                                            int num_new_groups,
                                            cudaStream_t s)
{
    if (num_new_groups > 0) {
        indexer_assemble_groups_kernel<<<static_cast<unsigned int>(num_new_groups),
                                         static_cast<unsigned int>(kIdxHeadDim),
                                         0,
                                         s>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_tok_bf16),
            tail_ring_16x131,
            reinterpret_cast<__nv_bfloat16*>(out_k_4grp_bf16),
            out_grp_start_pos,
            start_pos,
            first_group_id,
            num_new_groups);
        CUDA_CHECK_RET(cudaGetLastError());
    }
    if (M > 0) {
        const int write_count = (M < kIdxTailRingCap) ? M : kIdxTailRingCap;
        const int first_m = M - write_count;
        indexer_update_tail_ring_kernel<<<static_cast<unsigned int>(write_count),
                                          static_cast<unsigned int>(kIdxTailEntryFloats),
                                          0,
                                          s>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_tok_bf16),
            tail_ring_16x131,
            start_pos,
            M,
            first_m);
        CUDA_CHECK_RET(cudaGetLastError());
    }
    return 0;
}

} // namespace detail
} // namespace hy41
