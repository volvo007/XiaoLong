#include "hy41/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstdint>

namespace hy41 {
namespace {

constexpr float kLog2E = 1.4426950408889634074f;
// 2048 target sparse tokens + up to 8 DFly2.1 causal self-block tokens = 2056 max slots.
constexpr int kMaxSparseSlots = kIdxTopkTokens + kDflyBlockSize; // 2056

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

__device__ __forceinline__ void unpack_bf16x2(uint32_t bits, float& a, float& b) {
    __nv_bfloat162 v;
    v.x = __ushort_as_bfloat16(static_cast<unsigned short>(bits & 0xFFFFu));
    v.y = __ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16));
    float2 f = __bfloat1622float2(v);
    a = f.x;
    b = f.y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(v.x));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(v.y));
    return lo | (hi << 16);
}

__device__ __forceinline__ void unpack_fp8x4_f32(uint32_t p,
                                                 float& f0, float& f1,
                                                 float& f2, float& f3) {
    __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(p & 0xFFFFu), __NV_E4M3);
    __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(p >> 16), __NV_E4M3);
    float2 fl01 = __half22float2(static_cast<__half2>(h01));
    float2 fl23 = __half22float2(static_cast<__half2>(h23));
    f0 = fl01.x;
    f1 = fl01.y;
    f2 = fl23.x;
    f3 = fl23.y;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Exact pow2 exponent offset for bit-exact E4M3 -> FP16 -> BF16 dequant without FP32 round-trip:
// Every finite non-zero E4M3 value converts to a normal FP16 (e5 in [6..23], m10[6:0]==0).
// Shifting right by 3 aligns e5 to BF16 [11:7] and m7 to [6:4]; adding ((exp(sc) - 15) << 7)
// produces the exact IEEE-754 BF16 of (e4m3 * sc) for all exact power-of-2 scales!
__device__ __forceinline__ uint32_t dequant_fp8x2_pow2_to_bf16x2(uint32_t p16, uint32_t sc_off) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(p16), __NV_E4M3);
    const uint32_t h_lo = static_cast<uint32_t>(hr.x);
    const uint32_t h_hi = static_cast<uint32_t>(hr.y);
    const uint32_t m_lo = h_lo & 0x7FF8u;
    const uint32_t m_hi = h_hi & 0x7FF8u;
    const uint32_t b_lo = (h_lo & 0x8000u) | (m_lo ? ((m_lo >> 3) + sc_off) : 0u);
    const uint32_t b_hi = (h_hi & 0x8000u) | (m_hi ? ((m_hi >> 3) + sc_off) : 0u);
    return b_lo | (b_hi << 16);
}

__device__ __forceinline__ uint4 dequant_fp8x8_pow2_to_bf16_u4(uint32_t p0, uint32_t p1, uint32_t sc_off) {
    uint4 out;
    out.x = dequant_fp8x2_pow2_to_bf16x2(p0 & 0xFFFFu, sc_off);
    out.y = dequant_fp8x2_pow2_to_bf16x2(p0 >> 16, sc_off);
    out.z = dequant_fp8x2_pow2_to_bf16x2(p1 & 0xFFFFu, sc_off);
    out.w = dequant_fp8x2_pow2_to_bf16x2(p1 >> 16, sc_off);
    return out;
}

__device__ __forceinline__ void load_kv_tok_to_smem_warp(
    const uint8_t* __restrict__ paged_kv_656b,
    int32_t phys_slot,
    int tk,
    int lane,
    int tau,
    uint4 (&sK_nope)[16][64],
    uint4 (&sK_pe)[16][8]) {
    if (phys_slot >= 0) {
        const uint8_t* kv_ptr = paged_kv_656b +
                                static_cast<size_t>(phys_slot) * static_cast<size_t>(kFp8DsMlaBytesPerTok);
        // 32 lanes x 16 B = 512 B in 4 contiguous 128-byte coalesced transactions!
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(kv_ptr) + lane);
        const float sc = __ldg(reinterpret_cast<const float*>(kv_ptr + 512) + tau);
        const uint32_t sc_exp = __float_as_uint(sc) >> 23;
        uint32_t sc_off = 0u;
        if (sc_exp >= 16u) {
            sc_off = (sc_exp - 15u) << 7;
        } else {
            raw = make_uint4(0u, 0u, 0u, 0u);
        }
        sK_nope[tk][(lane * 2 + 0) ^ (tk & 7)] = dequant_fp8x8_pow2_to_bf16_u4(raw.x, raw.y, sc_off);
        sK_nope[tk][(lane * 2 + 1) ^ (tk & 7)] = dequant_fp8x8_pow2_to_bf16_u4(raw.z, raw.w, sc_off);
        if (lane < 8) {
            sK_pe[tk][lane ^ (tk & 7)] = __ldg(reinterpret_cast<const uint4*>(kv_ptr + 528) + lane);
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        sK_nope[tk][(lane * 2 + 0) ^ (tk & 7)] = z;
        sK_nope[tk][(lane * 2 + 1) ^ (tk & 7)] = z;
        if (lane < 8) {
            sK_pe[tk][lane ^ (tk & 7)] = z;
        }
    }
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1,
                                            const void* ptr) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1,
                                                  const void* ptr) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. Exact fp8_ds_mla KV Cache Pack & Dequant Kernels (656 B/token, SPEC.md §3.4)
//    Layout: [0:512) E4M3FN[512] | [512:528) pow2 FP32[4] | [528:656) BF16[64] k_pe
// ============================================================================
__device__ __forceinline__ void kv_write_fp8_ds_mla_slot_body(
    const __nv_bfloat16* __restrict__ c_kv,
    const __nv_bfloat16* __restrict__ k_pe,
    uint8_t*             __restrict__ paged_kv_656b,
    int m,
    int32_t slot,
    int tid) {

    if (slot < 0) return;

    const int tau  = tid >> 5;  // 0..3 -> 128-dim tile
    const int lane = tid & 31;  // 0..31 -> 4 elements per lane

    uint8_t* dst = paged_kv_656b +
                   static_cast<size_t>(slot) * static_cast<size_t>(kFp8DsMlaBytesPerTok);

    const uint2 raw_u2 = *reinterpret_cast<const uint2*>(
        c_kv + static_cast<size_t>(m) * 512ULL + static_cast<size_t>(tau) * 128ULL +
        static_cast<size_t>(lane) * 4ULL);
    float f0, f1, f2, f3;
    unpack_bf16x2(raw_u2.x, f0, f1);
    unpack_bf16x2(raw_u2.y, f2, f3);

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    // Exact SPEC.md §3.4 pow2 scale: 2^ceil(log2(max(amax / 448.0, 1e-4))).
    const float raw_scale = fmaxf(amax * (1.0f / 448.0f), 1e-4f);
    const float scale     = pow2_ceil_f32(raw_scale);
    const float inv_scale = 1.0f / scale;

    const uint32_t q0 = static_cast<uint32_t>(quant_e4m3_sat(f0 * inv_scale));
    const uint32_t q1 = static_cast<uint32_t>(quant_e4m3_sat(f1 * inv_scale));
    const uint32_t q2 = static_cast<uint32_t>(quant_e4m3_sat(f2 * inv_scale));
    const uint32_t q3 = static_cast<uint32_t>(quant_e4m3_sat(f3 * inv_scale));
    const uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);

    *reinterpret_cast<uint32_t*>(dst + tau * 128 + lane * 4) = packed;
    if (lane == 0) {
        reinterpret_cast<float*>(dst + kFp8DsMlaNopeBytes)[tau] = scale;
    }

    if (tau == 0) {
        const uint32_t pe_u32 = *reinterpret_cast<const uint32_t*>(
            k_pe + static_cast<size_t>(m) * 64ULL + static_cast<size_t>(lane) * 2ULL);
        *reinterpret_cast<uint32_t*>(dst + 528 + lane * 4) = pe_u32;
    }
}

__global__ __launch_bounds__(128, 4)
void kv_write_fp8_ds_mla_kernel(
    const __nv_bfloat16* __restrict__ c_kv,
    const __nv_bfloat16* __restrict__ k_pe,
    uint8_t*             __restrict__ paged_kv_656b,
    const int32_t*       __restrict__ slot_mapping,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    kv_write_fp8_ds_mla_slot_body(c_kv, k_pe, paged_kv_656b, m, slot_mapping[m], static_cast<int>(threadIdx.x));
}

__global__ __launch_bounds__(128, 4)
void kv_write_fp8_ds_mla_graph_kernel(
    const __nv_bfloat16* __restrict__ c_kv,
    const __nv_bfloat16* __restrict__ k_pe,
    uint8_t*             __restrict__ paged_kv_656b,
    const int32_t*       __restrict__ kv_page_table,
    const int32_t*       __restrict__ d_start_pos,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int32_t tok = *d_start_pos + m;
    int32_t slot = -1;
    if (tok >= 0) {
        const int log_pg = tok >> 6;
        const int off    = tok & 63;
        const int phys   = (kv_page_table != nullptr) ? kv_page_table[log_pg] : log_pg;
        if (phys >= 0) slot = phys * 64 + off;
    }
    kv_write_fp8_ds_mla_slot_body(c_kv, k_pe, paged_kv_656b, m, slot, static_cast<int>(threadIdx.x));
}

__global__ __launch_bounds__(128, 4)
void kv_write_swa_ring_graph_kernel(
    const __nv_bfloat16* __restrict__ c_kv,
    const __nv_bfloat16* __restrict__ k_pe,
    uint8_t*             __restrict__ swa_ring_kv_656b,
    const int32_t*       __restrict__ d_start_pos,
    int swa_circular_cap,
    int M) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int32_t tok = *d_start_pos + m;
    const int32_t slot = (tok >= 0 && swa_circular_cap > 0) ? (tok % swa_circular_cap) : -1;
    kv_write_fp8_ds_mla_slot_body(c_kv, k_pe, swa_ring_kv_656b, m, slot, static_cast<int>(threadIdx.x));
}

__global__ __launch_bounds__(128, 4)
void kv_dequant_fp8_ds_mla_kernel(
    const uint8_t* __restrict__ paged_kv_656b,
    const int32_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ out_c_kv,
    __nv_bfloat16* __restrict__ out_k_pe,
    int count) {

    const int i = static_cast<int>(blockIdx.x);
    if (i >= count) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int tau  = tid >> 5;
    const int lane = tid & 31;
    const int32_t slot = slot_mapping[i];

    if (slot < 0) {
        if (out_c_kv != nullptr) {
            *reinterpret_cast<uint2*>(
                out_c_kv + static_cast<size_t>(i) * 512ULL +
                static_cast<size_t>(tau) * 128ULL + static_cast<size_t>(lane) * 4ULL) =
                make_uint2(0u, 0u);
        }
        if (tau == 0 && out_k_pe != nullptr) {
            *reinterpret_cast<uint32_t*>(
                out_k_pe + static_cast<size_t>(i) * 64ULL + static_cast<size_t>(lane) * 2ULL) = 0u;
        }
        return;
    }

    const uint8_t* src = paged_kv_656b +
                         static_cast<size_t>(slot) * static_cast<size_t>(kFp8DsMlaBytesPerTok);

    if (out_c_kv != nullptr) {
        const float scale = reinterpret_cast<const float*>(src + kFp8DsMlaNopeBytes)[tau];
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(src + tau * 128 + lane * 4);
        float f0, f1, f2, f3;
        unpack_fp8x4_f32(packed, f0, f1, f2, f3);

        uint2 out_u2;
        out_u2.x = pack_bf16x2(f0 * scale, f1 * scale);
        out_u2.y = pack_bf16x2(f2 * scale, f3 * scale);
        *reinterpret_cast<uint2*>(
            out_c_kv + static_cast<size_t>(i) * 512ULL +
            static_cast<size_t>(tau) * 128ULL + static_cast<size_t>(lane) * 4ULL) = out_u2;
    }

    if (tau == 0 && out_k_pe != nullptr) {
        const uint32_t pe_u32 = *reinterpret_cast<const uint32_t*>(src + 528 + lane * 4);
        *reinterpret_cast<uint32_t*>(
            out_k_pe + static_cast<size_t>(i) * 64ULL + static_cast<size_t>(lane) * 2ULL) = pe_u32;
    }
}

// ============================================================================
// Helper: Expand top-511 groups + mandatory current partial group (1..4 tok)
//         into physical slot indices `sm_slots[0..num_kv-1]` in SMEM.
//         Supports both:
//           - Standard target mode (d_dfly_anchor == nullptr):
//               top511_groups[m, 0..510] + partial [4*(pos/4)..pos] (or dense 0..pos if pos<2048)
//           - DFly2.1 reuse mode (d_dfly_anchor != nullptr):
//               single [511] snapshot from anchor-1 (dense 0..anchor-1 if anchor<=2048,
//               else top511_groups[0..510] + anchor partial 4*((anchor-1)/4)..anchor-1)
//               + causal self-block anchor..anchor+m (<= 2056 slots!)
// ============================================================================
__device__ __forceinline__ int32_t tok_to_phys_slot(
    const int32_t* __restrict__ kv_page_table, int tok) {
    const int log_pg = tok >> 6;
    const int off    = tok & 63;
    const int phys   = (kv_page_table != nullptr) ? kv_page_table[log_pg] : log_pg;
    return (phys >= 0) ? (phys * 64 + off) : -1;
}

template <int kThreads>
__device__ __forceinline__ int expand_sparse_slots(
    const int32_t* __restrict__ kv_page_table,
    const int32_t* __restrict__ top511_groups,
    const int32_t* __restrict__ d_dfly_anchor,
    int m,
    int pos,
    int tid,
    int32_t* sm_slots,
    int32_t* sm_warp_cnt) {

    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (d_dfly_anchor != nullptr) {
        const int anchor = *d_dfly_anchor;
        const int self_len = m + 1; // causal self-block: anchor .. anchor + m
        if (anchor <= 0) {
            if (anchor == 0) {
                for (int idx = tid; idx < self_len; idx += kThreads) {
                    sm_slots[idx] = tok_to_phys_slot(kv_page_table, idx);
                }
                __syncthreads();
                return self_len;
            }
            return 0;
        }

        // Dense target prefix when anchor <= 2048 (target pos anchor-1 < 2048) or no snapshot.
        if (anchor <= kIdxTopkTokens || top511_groups == nullptr) {
            const int start_tok = (anchor > kIdxTopkTokens) ? (anchor - kIdxTopkTokens) : 0;
            const int end_tok   = anchor + m; // inclusive
            const int num_kv    = end_tok - start_tok + 1;
            for (int idx = tid; idx < num_kv; idx += kThreads) {
                sm_slots[idx] = tok_to_phys_slot(kv_page_table, start_tok + idx);
            }
            __syncthreads();
            return num_kv;
        }

        // Sparse DFly reuse: single [511] snapshot from anchor-1 + anchor partial + self-block.
        const int anchor_m1 = anchor - 1;
        const int upper_anc = anchor_m1 >> 2;
        int32_t g0 = -1, g1 = -1;
        if constexpr (kThreads == 512) {
            if (tid < kIdxGroupBudget) {
                const int32_t cand = top511_groups[tid];
                if (cand >= 0 && cand < upper_anc) g0 = cand;
            }
            const bool v0 = (g0 >= 0);
            const uint32_t wm0 = __ballot_sync(0xFFFFFFFFu, v0);
            if (lane == 0) sm_warp_cnt[wid] = __popc(wm0);
            __syncthreads();

            if (wid == 0 && lane < 16) {
                int val = sm_warp_cnt[lane];
                int inc = val;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int n = __shfl_up_sync(0x0000FFFFu, inc, d, 16);
                    if (lane >= d) inc += n;
                }
                sm_warp_cnt[lane] = inc - val;
                if (lane == 15) sm_warp_cnt[16] = inc;
            }
            __syncthreads();

            if (v0) {
                const int out_grp = sm_warp_cnt[wid] + __popc(wm0 & ((1u << lane) - 1u));
                const int base_tok = g0 * 4;
                const int slot0 = tok_to_phys_slot(kv_page_table, base_tok);
                sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
                sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
                sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
                sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
            }
        } else {
            // kThreads == 256: 2 passes of 256 threads cover 0..510.
            const int i0 = tid;
            const int i1 = tid + 256;
            if (i0 < kIdxGroupBudget) {
                const int32_t cand = top511_groups[i0];
                if (cand >= 0 && cand < upper_anc) g0 = cand;
            }
            if (i1 < kIdxGroupBudget) {
                const int32_t cand = top511_groups[i1];
                if (cand >= 0 && cand < upper_anc) g1 = cand;
            }
            const bool v0 = (g0 >= 0), v1 = (g1 >= 0);
            const uint32_t wm0 = __ballot_sync(0xFFFFFFFFu, v0);
            const uint32_t wm1 = __ballot_sync(0xFFFFFFFFu, v1);
            if (lane == 0) {
                sm_warp_cnt[wid]     = __popc(wm0);
                sm_warp_cnt[8 + wid] = __popc(wm1);
            }
            __syncthreads();

            if (wid == 0 && lane < 16) {
                int val = sm_warp_cnt[lane];
                int inc = val;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int n = __shfl_up_sync(0x0000FFFFu, inc, d, 16);
                    if (lane >= d) inc += n;
                }
                sm_warp_cnt[lane] = inc - val;
                if (lane == 15) sm_warp_cnt[16] = inc;
            }
            __syncthreads();

            if (v0) {
                const int out_grp = sm_warp_cnt[wid] + __popc(wm0 & ((1u << lane) - 1u));
                const int slot0 = tok_to_phys_slot(kv_page_table, g0 * 4);
                sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
                sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
                sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
                sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
            }
            if (v1) {
                const int out_grp = sm_warp_cnt[8 + wid] + __popc(wm1 & ((1u << lane) - 1u));
                const int slot0 = tok_to_phys_slot(kv_page_table, g1 * 4);
                sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
                sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
                sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
                sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
            }
        }

        const int total_valid_grps = sm_warp_cnt[16];
        const int tail_start = upper_anc * 4;
        const int tail_len   = anchor - tail_start; // [tail_start .. anchor - 1]
        const int base_tail  = total_valid_grps * 4;
        if (tid < tail_len) {
            sm_slots[base_tail + tid] = tok_to_phys_slot(kv_page_table, tail_start + tid);
        }
        const int base_self = base_tail + tail_len;
        if (tid < self_len) {
            sm_slots[base_self + tid] = tok_to_phys_slot(kv_page_table, anchor + tid);
        }
        __syncthreads();
        return base_self + self_len;
    }

    // Standard target Sparse MLA path.
    if (pos < 0) return 0;

    if (pos < kIdxTopkTokens || top511_groups == nullptr) {
        const int start_tok = (pos >= kIdxTopkTokens) ? (pos - kIdxTopkTokens + 1) : 0;
        const int num_kv    = pos - start_tok + 1;
        for (int idx = tid; idx < num_kv; idx += kThreads) {
            sm_slots[idx] = tok_to_phys_slot(kv_page_table, start_tok + idx);
        }
        __syncthreads();
        return num_kv;
    }

    const int32_t* grps = top511_groups + static_cast<size_t>(m) * static_cast<size_t>(kIdxGroupBudget);
    const int upper     = pos >> 2;

    if constexpr (kThreads == 512) {
        int32_t g = -1;
        if (tid < kIdxGroupBudget) {
            const int32_t cand = grps[tid];
            if (cand >= 0 && cand < upper) g = cand;
        }
        const bool valid = (g >= 0);
        const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, valid);
        if (lane == 0) sm_warp_cnt[wid] = __popc(wmask);
        __syncthreads();

        if (wid == 0 && lane < 16) {
            int val = sm_warp_cnt[lane];
            int inclusive = val;
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                int n = __shfl_up_sync(0x0000FFFFu, inclusive, d, 16);
                if (lane >= d) inclusive += n;
            }
            sm_warp_cnt[lane] = inclusive - val;
            if (lane == 15) sm_warp_cnt[16] = inclusive;
        }
        __syncthreads();

        if (valid) {
            const int out_grp = sm_warp_cnt[wid] + __popc(wmask & ((1u << lane) - 1u));
            const int slot0 = tok_to_phys_slot(kv_page_table, g * 4);
            sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
            sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
            sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
            sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
        }
    } else {
        // kThreads == 256: 2 passes cover 0..510.
        int32_t g0 = -1, g1 = -1;
        const int i0 = tid;
        const int i1 = tid + 256;
        if (i0 < kIdxGroupBudget) {
            const int32_t cand = grps[i0];
            if (cand >= 0 && cand < upper) g0 = cand;
        }
        if (i1 < kIdxGroupBudget) {
            const int32_t cand = grps[i1];
            if (cand >= 0 && cand < upper) g1 = cand;
        }
        const bool v0 = (g0 >= 0), v1 = (g1 >= 0);
        const uint32_t wm0 = __ballot_sync(0xFFFFFFFFu, v0);
        const uint32_t wm1 = __ballot_sync(0xFFFFFFFFu, v1);
        if (lane == 0) {
            sm_warp_cnt[wid]     = __popc(wm0);
            sm_warp_cnt[8 + wid] = __popc(wm1);
        }
        __syncthreads();

        if (wid == 0 && lane < 16) {
            int val = sm_warp_cnt[lane];
            int inclusive = val;
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                int n = __shfl_up_sync(0x0000FFFFu, inclusive, d, 16);
                if (lane >= d) inclusive += n;
            }
            sm_warp_cnt[lane] = inclusive - val;
            if (lane == 15) sm_warp_cnt[16] = inclusive;
        }
        __syncthreads();

        if (v0) {
            const int out_grp = sm_warp_cnt[wid] + __popc(wm0 & ((1u << lane) - 1u));
            const int slot0 = tok_to_phys_slot(kv_page_table, g0 * 4);
            sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
            sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
            sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
            sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
        }
        if (v1) {
            const int out_grp = sm_warp_cnt[8 + wid] + __popc(wm1 & ((1u << lane) - 1u));
            const int slot0 = tok_to_phys_slot(kv_page_table, g1 * 4);
            sm_slots[out_grp * 4 + 0] = (slot0 >= 0) ? (slot0 + 0) : -1;
            sm_slots[out_grp * 4 + 1] = (slot0 >= 0) ? (slot0 + 1) : -1;
            sm_slots[out_grp * 4 + 2] = (slot0 >= 0) ? (slot0 + 2) : -1;
            sm_slots[out_grp * 4 + 3] = (slot0 >= 0) ? (slot0 + 3) : -1;
        }
    }

    const int total_valid_grps = sm_warp_cnt[16];
    const int tail_start = upper * 4;
    const int tail_len   = pos - tail_start + 1;
    const int num_kv     = total_valid_grps * 4 + tail_len;
    if (tid < tail_len) {
        sm_slots[total_valid_grps * 4 + tid] = tok_to_phys_slot(kv_page_table, tail_start + tid);
    }
    __syncthreads();
    return num_kv;
}

// ============================================================================
// 2. Phase 3.5 Turbo — SM120 Tensor Core Sparse MLA Prefill (+sink)
//    - 256 threads (8 warps, 2 CTAs/SM -> 16 warps/SM with full cross-CTA overlap!)
//    - 100% 128B-coalesced 1-warp-per-token KV load + bit-exact integer E4M3*pow2->BF16
//    - Half-warp partitioned softmax (1 thread per (h,k) entry: 8x less SMEM traffic,
//      single MUFU.EX2 `ex2.approx.ftz.f32`, single `ldmatrix_x4` for P fragment!)
//    - 35.5 KiB static SMEM (2 CTAs = 71 KiB <= 100 KiB), ~90 regs <= 128, 0 spills!
// ============================================================================
template <bool kGraphMode>
__global__ __launch_bounds__(256, 2)
void sparse_mla_prefill_tc_sink_kernel(
    const __nv_bfloat16* __restrict__ Q_abs,
    const uint8_t*       __restrict__ paged_kv_656b,
    const int32_t*       __restrict__ kv_page_table,
    const int32_t*       __restrict__ top511_groups,
    const int32_t*       __restrict__ pos_or_kv_len,
    const int32_t*       __restrict__ d_dfly_anchor,
    const float*         __restrict__ sink_f32,
    __nv_bfloat16*       __restrict__ O_lat,
    int M,
    int H_local,
    float scale) {

    constexpr int kBK = 16;

    __shared__ int32_t sm_slots[kMaxSparseSlots];           //  8,224 B
    __shared__ int32_t sm_warp_cnt[17];                     //     68 B
    __shared__ alignas(128) uint4    sK_nope[kBK][64];      // 16,384 B (16 x 512 BF16, XOR c16^(r&7))
    __shared__ alignas(128) uint4    sK_pe[kBK][8];         //  2,048 B (16 x  64 BF16, XOR c16^(r&7))
    __shared__ alignas(128) float    sS_part[8][16][kBK + 1]; // 8,704 B (+1 pad -> 0 4-way bank conflicts!)
    __shared__ alignas(128) uint16_t sP_bf16[16][24];       //    768 B (16B-aligned rows for ldmatrix_x4!)
    __shared__ float                 sm_m[16];              //     64 B
    __shared__ float                 sm_l[16];              //     64 B
    __shared__ float                 sm_alpha[16];          //     64 B

    const int h0 = static_cast<int>(blockIdx.x) * 16;
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || h0 >= H_local) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;  // 0..7 -> 64 dims each
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    // 1. Load Q_abs[m, h0..h0+15, 0..575] permanently into warp registers!
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int idx4 = s * 256 + tid;
        const int hr   = idx4 >> 6;
        const int c16  = idx4 & 63;
        const int gh   = h0 + hr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gh < H_local) {
            const size_t q_off = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                                  static_cast<size_t>(gh)) * 576ULL +
                                 static_cast<size_t>(c16) * 8ULL;
            v = __ldg(reinterpret_cast<const uint4*>(Q_abs + q_off));
        }
        sK_nope[hr][c16 ^ (hr & 7)] = v;
    }
    if (tid < 128) {
        const int hr  = tid >> 3;
        const int c16 = tid & 7;
        const int gh  = h0 + hr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gh < H_local) {
            const size_t q_off = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                                  static_cast<size_t>(gh)) * 576ULL +
                                 512ULL + static_cast<size_t>(c16) * 8ULL;
            v = __ldg(reinterpret_cast<const uint4*>(Q_abs + q_off));
        }
        sK_pe[hr][c16 ^ (hr & 7)] = v;
    }
    // Initialize exact online softmax + learnable_sink state in SMEM (zero extra barrier!).
    if (tid < 16) {
        const int gh = h0 + tid;
        const bool has_sink = (sink_f32 != nullptr) && (gh < H_local);
        sm_m[tid] = has_sink ? (sink_f32[gh] * kLog2E) : -1e30f;
        sm_l[tid] = has_sink ? 1.0f : 0.0f;
    }
    __syncthreads();

    uint32_t q_frag[4][4];
    const int ldm_r   = lane & 15;
    const int ldm_c16 = (lane >> 4) & 1;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_x4(q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    &sK_nope[ldm_r][(wid * 8 + kt * 2 + ldm_c16) ^ (ldm_r & 7)]);
    }
    uint32_t qp0 = 0u, qp1 = 0u, qp2 = 0u, qp3 = 0u;
    if (wid < 4) {
        ldmatrix_x4(qp0, qp1, qp2, qp3,
                    &sK_pe[ldm_r][(wid * 2 + ldm_c16) ^ (ldm_r & 7)]);
    }
    __syncthreads();

    // 2. Expand physical KV slot indices into sm_slots[0..num_kv-1].
    const int pos = kGraphMode
        ? ((d_dfly_anchor != nullptr) ? (*d_dfly_anchor + m) : ((*pos_or_kv_len - M) + m))
        : pos_or_kv_len[m];
    const int num_kv = expand_sparse_slots<256>(
        kv_page_table, top511_groups, d_dfly_anchor, m, pos, tid, sm_slots, sm_warp_cnt);

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const float scale_log2e = scale * kLog2E;
    const int tau_lane = lane >> 3; // 0..3
    const int k_ldm_n  = lane & 7;
    const int k_ldm_c  = (lane >> 3) & 1;
    const int sh       = tid >> 4;  // 0..15 (half-warp head index for Step 4c)
    const int sk       = tid & 15;  // 0..15 (half-warp key index for Step 4c)
    const int tk0      = wid * 2;
    const int tk1      = tk0 + 1;

    // 3. Main Tensor Core KV tile loop (16 tokens/tile).
    for (int kv0 = 0; kv0 < num_kv; kv0 += kBK) {
        const int tile_n = (kv0 + kBK <= num_kv) ? kBK : (num_kv - kv0);

        // 3a. 100% 128B-coalesced 1-warp-per-token FP8 load + bit-exact integer E4M3*pow2->BF16.
        const int32_t s0 = (tk0 < tile_n) ? sm_slots[kv0 + tk0] : -1;
        const int32_t s1 = (tk1 < tile_n) ? sm_slots[kv0 + tk1] : -1;
        load_kv_tok_to_smem_warp(paged_kv_656b, s0, tk0, lane, tau_lane, sK_nope, sK_pe);
        load_kv_tok_to_smem_warp(paged_kv_656b, s1, tk1, lane, tau_lane, sK_nope, sK_pe);
        __syncthreads();

        // 3b. Tensor Core Q @ K^T (16 heads x 16 keys), partitioned across 8 warps along K=576.
        float s_acc[2][4];
        s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
        s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid * 8 + kt * 2 + k_ldm_c;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int r = nt * 8 + k_ldm_n;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sK_nope[r][kc ^ (r & 7)]);
                mma_m16n8k16_bf16_f32(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                                      b0, b1);
            }
        }
        if (wid < 4) {
            const int pc = wid * 2 + k_ldm_c;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int r = nt * 8 + k_ldm_n;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sK_pe[r][pc ^ (r & 7)]);
                mma_m16n8k16_bf16_f32(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      qp0, qp1, qp2, qp3, b0, b1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            sS_part[wid][g][c0]     = s_acc[nt][0];
            sS_part[wid][g][c1]     = s_acc[nt][1];
            sS_part[wid][g + 8][c0] = s_acc[nt][2];
            sS_part[wid][g + 8][c1] = s_acc[nt][3];
        }
        __syncthreads();

        // 3c. Half-warp partitioned softmax (1 thread per (head, key) entry -> 8x less SMEM & SFU!).
        const bool valid_k = (sk < tile_n);
        const float s01 = sS_part[0][sh][sk] + sS_part[1][sh][sk];
        const float s23 = sS_part[2][sh][sk] + sS_part[3][sh][sk];
        const float s45 = sS_part[4][sh][sk] + sS_part[5][sh][sk];
        const float s67 = sS_part[6][sh][sk] + sS_part[7][sh][sk];
        const float score = valid_k ? (((s01 + s23) + (s45 + s67)) * scale_log2e) : -1e30f;

        float rm = score;
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 8));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 4));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 2));
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFu, rm, 1));

        const float m_old = sm_m[sh];
        const bool  has_t = (rm > -1e29f);
        const float m_new = has_t ? fmaxf(m_old, rm) : m_old;
        const float alpha = has_t ? ((m_old > -1e29f) ? ex2_approx_ftz(m_old - m_new) : 0.0f) : 1.0f;
        const float m_sub = has_t ? m_new : 0.0f;
        const float p     = ex2_approx_ftz(score - m_sub);

        float psum = p;
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 8);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1);

        if (sk == 0) {
            sm_m[sh]     = m_new;
            sm_l[sh]     = sm_l[sh] * alpha + psum;
            sm_alpha[sh] = alpha;
        }
        sP_bf16[sh][sk] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
        __syncthreads();

        // 3d. Rescale acc + load P via single ldmatrix_x4 + Tensor Core O_acc += P @ V!
        const float alpha0 = sm_alpha[g];
        const float alpha1 = sm_alpha[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= alpha0;
            acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1;
            acc[nt][3] *= alpha1;
        }

        uint32_t pf0, pf1, pf2, pf3;
        ldmatrix_x4(pf0, pf1, pf2, pf3, &sP_bf16[ldm_r][ldm_c16 * 8]);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int vc16 = wid * 8 + nt;
            uint32_t vb0, vb1;
            ldmatrix_x2_trans(vb0, vb1, &sK_nope[ldm_r][vc16 ^ (ldm_r & 7)]);
            mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                  pf0, pf1, pf2, pf3, vb0, vb1);
        }
        __syncthreads();
    }

    // 4. Epilogue: normalize by 1/l_i and store BF16 O_lat[m, h, 0..511].
    const float l0 = sm_l[g];
    const float l1 = sm_l[g + 8];
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int d_base = wid * 64;
    const int h_lo   = h0 + g;
    const int h_hi   = h0 + g + 8;

    if (h_lo < H_local) {
        const size_t base0 = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                              static_cast<size_t>(h_lo)) * 512ULL;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = d_base + nt * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(O_lat + base0 + d0) =
                pack_bf16x2(acc[nt][0] * inv_l0, acc[nt][1] * inv_l0);
        }
    }
    if (h_hi < H_local) {
        const size_t base1 = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                              static_cast<size_t>(h_hi)) * 512ULL;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = d_base + nt * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(O_lat + base1 + d0) =
                pack_bf16x2(acc[nt][2] * inv_l1, acc[nt][3] * inv_l1);
        }
    }
}

// ============================================================================
// 3. Sparse MLA Decode / M<=8 Split-K Kernel + Deterministic Combine (+sink)
//    - Supports both eager and CUDA-Graph device-pointer mode + DFly2.1 reuse!
// ============================================================================
template <bool kGraphMode>
__global__ __launch_bounds__(512, 1)
void sparse_mla_decode_splitk_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q_abs,
    const uint8_t*       __restrict__ paged_kv_656b,
    const int32_t*       __restrict__ kv_page_table,
    const int32_t*       __restrict__ top511_groups,
    const int32_t*       __restrict__ pos_or_kv_len,
    const int32_t*       __restrict__ d_dfly_anchor,
    float*               __restrict__ part_o, // [M, H_local, num_splits, 512]
    float*               __restrict__ part_m, // [M, H_local, num_splits]
    float*               __restrict__ part_l, // [M, H_local, num_splits]
    int M,
    int H_local,
    int num_splits,
    float scale) {

    constexpr int kTileK = 32;
    constexpr int kU4PerTok = kFp8DsMlaBytesPerTok / 16; // 41

    __shared__ int32_t sm_slots[kMaxSparseSlots];
    __shared__ int32_t sm_warp_cnt[17];
    __shared__ alignas(128) uint8_t sm_kv[kTileK][kFp8DsMlaBytesPerTok];

    const int sp   = static_cast<int>(blockIdx.x);
    const int h0   = static_cast<int>(blockIdx.y) * 16;
    const int m    = static_cast<int>(blockIdx.z);
    if (m >= M || h0 >= H_local || sp >= num_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = h0 + wid;
    const bool active_head = (h < H_local);

    const int pos = kGraphMode
        ? ((d_dfly_anchor != nullptr) ? (*d_dfly_anchor + m) : ((*pos_or_kv_len - M) + m))
        : pos_or_kv_len[m];
    const int num_kv = expand_sparse_slots<512>(
        kv_page_table, top511_groups, d_dfly_anchor, m, pos, tid, sm_slots, sm_warp_cnt);

    const int chunk       = (num_kv + num_splits - 1) / num_splits;
    const int split_start = sp * chunk;
    const int split_end   = (split_start + chunk < num_kv) ? (split_start + chunk) : num_kv;

    const size_t ml_idx = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                           static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
                          static_cast<size_t>(sp);

    if (split_start >= split_end) {
        if (active_head && lane == 0) {
            part_m[ml_idx] = -1e30f;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    float q_f[16];
    float q_pe0 = 0.0f, q_pe1 = 0.0f;
    if (active_head) {
        const size_t q_base = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                               static_cast<size_t>(h)) * 576ULL;
        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q_abs + q_base);
        #pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
            const int idx_u32 = tau * 64 + lane * 2;
            unpack_bf16x2(__ldg(q_u32 + idx_u32 + 0), q_f[tau * 4 + 0], q_f[tau * 4 + 1]);
            unpack_bf16x2(__ldg(q_u32 + idx_u32 + 1), q_f[tau * 4 + 2], q_f[tau * 4 + 3]);
        }
        unpack_bf16x2(__ldg(q_u32 + 256 + lane), q_pe0, q_pe1);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_f[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    const float scale_log2e = scale * kLog2E;

    for (int kv0 = split_start; kv0 < split_end; kv0 += kTileK) {
        const int tile_n = (kv0 + kTileK <= split_end) ? kTileK : (split_end - kv0);
        const int total_u4 = tile_n * kU4PerTok;

        for (int u = tid; u < total_u4; u += 512) {
            const int tk  = u / kU4PerTok;
            const int off = u - tk * kU4PerTok;
            const int32_t phys_slot = sm_slots[kv0 + tk];
            if (phys_slot >= 0) {
                const uint4* g_src = reinterpret_cast<const uint4*>(
                    paged_kv_656b + static_cast<size_t>(phys_slot) * static_cast<size_t>(kFp8DsMlaBytesPerTok));
                reinterpret_cast<uint4*>(sm_kv[tk])[off] = __ldg(g_src + off);
            } else {
                reinterpret_cast<uint4*>(sm_kv[tk])[off] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (active_head) {
            for (int tk = 0; tk < tile_n; ++tk) {
                const uint8_t* kv_ptr = sm_kv[tk];
                const float4 sc4 = *reinterpret_cast<const float4*>(kv_ptr + 512);
                const float sc_arr[4] = {sc4.x, sc4.y, sc4.z, sc4.w};

                float k_pe0, k_pe1;
                unpack_bf16x2(*reinterpret_cast<const uint32_t*>(kv_ptr + 528 + lane * 4), k_pe0, k_pe1);
                float dot = fmaf(q_pe0, k_pe0, q_pe1 * k_pe1);

                float kv_vals[16];
                #pragma unroll
                for (int tau = 0; tau < 4; ++tau) {
                    const uint32_t fp8_4 = *reinterpret_cast<const uint32_t*>(kv_ptr + tau * 128 + lane * 4);
                    float f0, f1, f2, f3;
                    unpack_fp8x4_f32(fp8_4, f0, f1, f2, f3);
                    const float sc = sc_arr[tau];
                    f0 *= sc; f1 *= sc; f2 *= sc; f3 *= sc;
                    kv_vals[tau * 4 + 0] = f0;
                    kv_vals[tau * 4 + 1] = f1;
                    kv_vals[tau * 4 + 2] = f2;
                    kv_vals[tau * 4 + 3] = f3;

                    dot = fmaf(q_f[tau * 4 + 0], f0,
                          fmaf(q_f[tau * 4 + 1], f1,
                          fmaf(q_f[tau * 4 + 2], f2,
                          fmaf(q_f[tau * 4 + 3], f3, dot))));
                }

                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

                const float score_log2 = dot * scale_log2e;
                float m_new, alpha, p;
                if (l_i == 0.0f) {
                    m_new = score_log2;
                    alpha = 0.0f;
                    p     = 1.0f;
                } else {
                    m_new = fmaxf(m_i, score_log2);
                    alpha = exp2f(m_i - m_new);
                    p     = exp2f(score_log2 - m_new);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;

                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o_acc[i] = fmaf(o_acc[i], alpha, p * kv_vals[i]);
                }
            }
        }
        __syncthreads();
    }

    if (active_head) {
        if (lane == 0) {
            part_m[ml_idx] = m_i;
            part_l[ml_idx] = l_i;
        }
        float* o_dst = part_o + ml_idx * 512ULL;
        #pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
            float4 v4 = make_float4(o_acc[tau * 4 + 0], o_acc[tau * 4 + 1],
                                    o_acc[tau * 4 + 2], o_acc[tau * 4 + 3]);
            *reinterpret_cast<float4*>(o_dst + tau * 128 + lane * 4) = v4;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void sparse_mla_decode_splitk_combine_kernel(
    const float*   __restrict__ part_o, // [M, H_local, num_splits, 512]
    const float*   __restrict__ part_m, // [M, H_local, num_splits]
    const float*   __restrict__ part_l, // [M, H_local, num_splits]
    const float*   __restrict__ sink_f32,
    __nv_bfloat16* __restrict__ O_lat,  // [M, H_local, 512]
    int M,
    int H_local,
    int num_splits) {

    const int h   = static_cast<int>(blockIdx.x);
    const int m   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= H_local || m >= M) return;

    __shared__ float sm_w[32];
    __shared__ float sm_inv_l;

    const size_t base_ml = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                            static_cast<size_t>(h)) * static_cast<size_t>(num_splits);

    if (tid == 0) {
        const bool has_sink = (sink_f32 != nullptr);
        const float sink_l2 = has_sink ? (sink_f32[h] * kLog2E) : -1e30f;
        float m_global = sink_l2;
        for (int sp = 0; sp < num_splits; ++sp) {
            if (part_l[base_ml + sp] > 0.0f) {
                m_global = fmaxf(m_global, part_m[base_ml + sp]);
            }
        }
        float l_global = has_sink ? exp2f(sink_l2 - m_global) : 0.0f;
        for (int sp = 0; sp < num_splits; ++sp) {
            const float lp = part_l[base_ml + sp];
            if (lp > 0.0f) {
                const float w = exp2f(part_m[base_ml + sp] - m_global);
                sm_w[sp] = w;
                l_global += lp * w;
            } else {
                sm_w[sp] = 0.0f;
            }
        }
        sm_inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    }
    __syncthreads();

    const float inv_l = sm_inv_l;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float w = sm_w[sp];
        if (w != 0.0f) {
            const float* src = part_o + (base_ml + static_cast<size_t>(sp)) * 512ULL;
            sum0 = fmaf(src[tid],       w, sum0);
            sum1 = fmaf(src[tid + 256], w, sum1);
        }
    }

    const size_t o_base = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                           static_cast<size_t>(h)) * 512ULL;
    O_lat[o_base + tid]       = __float2bfloat16(sum0 * inv_l);
    O_lat[o_base + tid + 256] = __float2bfloat16(sum1 * inv_l);
}

template <bool kGraphMode>
int dispatch_sparse_mla_decode(const void* Q_abs_bf16,
                               const uint8_t* paged_kv_656b,
                               const int32_t* kv_page_table,
                               const int32_t* top511_groups,
                               const int32_t* pos_or_kv_len,
                               const int32_t* d_dfly_anchor,
                               const float* sink_f32,
                               void* O_lat_bf16,
                               void* split_scratch,
                               int M,
                               int H_local,
                               float scale,
                               cudaStream_t s) {
    if (M <= 0 || H_local <= 0) return 0;

    // Deterministic Split-K when M <= 8 and split_scratch is available (fits <= 8.03 MiB).
    // Strictly M-invariant num_splits so M=1 decode and M=6 DFly verify match bit-for-bit!
    if (split_scratch != nullptr && M <= 8 && H_local <= 32) {
        const int num_splits = (H_local <= 16) ? 32 : 16;
        const size_t ml_count = static_cast<size_t>(M) *
                                static_cast<size_t>(H_local) *
                                static_cast<size_t>(num_splits);
        float* part_o = static_cast<float*>(split_scratch);
        float* part_m = part_o + ml_count * 512ULL;
        float* part_l = part_m + ml_count;

        dim3 grid1(static_cast<unsigned int>(num_splits),
                   static_cast<unsigned int>((H_local + 15) / 16),
                   static_cast<unsigned int>(M));
        sparse_mla_decode_splitk_stage1_kernel<kGraphMode><<<grid1, 512, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_abs_bf16),
            paged_kv_656b,
            kv_page_table,
            top511_groups,
            pos_or_kv_len,
            d_dfly_anchor,
            part_o, part_m, part_l,
            M, H_local, num_splits, scale);
        CUDA_CHECK_RET(cudaGetLastError());

        dim3 grid2(static_cast<unsigned int>(H_local),
                   static_cast<unsigned int>(M));
        sparse_mla_decode_splitk_combine_kernel<<<grid2, 256, 0, s>>>(
            part_o, part_m, part_l,
            sink_f32,
            static_cast<__nv_bfloat16*>(O_lat_bf16),
            M, H_local, num_splits);
        CUDA_CHECK_RET(cudaGetLastError());
        return 0;
    }

    // Fallback (M > 8 or split_scratch == nullptr): Tensor Core 16-head-per-CTA (2 CTAs/SM).
    dim3 grid(static_cast<unsigned int>((H_local + 15) / 16),
              static_cast<unsigned int>(M));
    sparse_mla_prefill_tc_sink_kernel<kGraphMode><<<grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(Q_abs_bf16),
        paged_kv_656b,
        kv_page_table,
        top511_groups,
        pos_or_kv_len,
        d_dfly_anchor,
        sink_f32,
        static_cast<__nv_bfloat16*>(O_lat_bf16),
        M, H_local, scale);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

} // namespace

int kv_write_fp8_ds_mla(const void* c_kv_bf16,
                        const void* k_pe_bf16,
                        uint8_t* paged_kv_656b,
                        const int32_t* slot_mapping,
                        int M,
                        cudaStream_t s) {
    if (M <= 0) return 0;
    kv_write_fp8_ds_mla_kernel<<<static_cast<unsigned int>(M), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(c_kv_bf16),
        static_cast<const __nv_bfloat16*>(k_pe_bf16),
        paged_kv_656b,
        slot_mapping,
        M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int kv_write_fp8_ds_mla_graph(const void* c_kv_bf16,
                              const void* k_pe_bf16,
                              uint8_t* paged_kv_656b,
                              const int32_t* kv_page_table,
                              const int32_t* d_start_pos,
                              int M,
                              cudaStream_t s) {
    if (M <= 0) return 0;
    kv_write_fp8_ds_mla_graph_kernel<<<static_cast<unsigned int>(M), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(c_kv_bf16),
        static_cast<const __nv_bfloat16*>(k_pe_bf16),
        paged_kv_656b,
        kv_page_table,
        d_start_pos,
        M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int kv_write_swa_ring_graph(const void* c_kv_bf16,
                            const void* k_pe_bf16,
                            uint8_t* swa_ring_kv_656b,
                            const int32_t* d_start_pos,
                            int swa_circular_cap,
                            int M,
                            cudaStream_t s) {
    if (M <= 0) return 0;
    kv_write_swa_ring_graph_kernel<<<static_cast<unsigned int>(M), 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(c_kv_bf16),
        static_cast<const __nv_bfloat16*>(k_pe_bf16),
        swa_ring_kv_656b,
        d_start_pos,
        swa_circular_cap,
        M);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int kv_dequant_fp8_ds_mla(const uint8_t* paged_kv_656b,
                          const int32_t* slot_mapping,
                          void* out_c_kv_bf16,
                          void* out_k_pe_bf16,
                          int count,
                          cudaStream_t s) {
    if (count <= 0) return 0;
    kv_dequant_fp8_ds_mla_kernel<<<static_cast<unsigned int>(count), 128, 0, s>>>(
        paged_kv_656b,
        slot_mapping,
        static_cast<__nv_bfloat16*>(out_c_kv_bf16),
        static_cast<__nv_bfloat16*>(out_k_pe_bf16),
        count);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int sparse_mla_prefill_sink(const void* Q_abs_bf16,
                            const uint8_t* paged_kv_656b,
                            const int32_t* kv_page_table,
                            const int32_t* top511_groups,
                            const int32_t* positions,
                            const float* sink_f32,
                            void* O_lat_bf16,
                            int M,
                            int H_local,
                            float scale,
                            cudaStream_t s) {
    if (M <= 0 || H_local <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((H_local + 15) / 16),
              static_cast<unsigned int>(M));
    sparse_mla_prefill_tc_sink_kernel<false><<<grid, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(Q_abs_bf16),
        paged_kv_656b,
        kv_page_table,
        top511_groups,
        positions,
        nullptr,
        sink_f32,
        static_cast<__nv_bfloat16*>(O_lat_bf16),
        M, H_local, scale);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int sparse_mla_decode_fp8_sink(const void* Q_abs_bf16,
                               const uint8_t* paged_kv_656b,
                               const int32_t* kv_page_table,
                               const int32_t* top511_groups,
                               const int32_t* positions,
                               const float* sink_f32,
                               void* O_lat_bf16,
                               void* split_scratch,
                               int M,
                               int H_local,
                               float scale,
                               cudaStream_t s) {
    return dispatch_sparse_mla_decode<false>(
        Q_abs_bf16, paged_kv_656b, kv_page_table, top511_groups,
        positions, nullptr, sink_f32, O_lat_bf16, split_scratch,
        M, H_local, scale, s);
}

int sparse_mla_decode_fp8_sink_graph(const void* Q_abs_bf16,
                                     const uint8_t* paged_kv_656b,
                                     const int32_t* kv_page_table,
                                     const int32_t* top511_groups,
                                     const int32_t* d_kv_len,
                                     const float* sink_f32,
                                     void* O_lat_bf16,
                                     void* split_scratch,
                                     int M,
                                     int H_local,
                                     float scale,
                                     cudaStream_t s,
                                     const int32_t* d_dfly_anchor) {
    return dispatch_sparse_mla_decode<true>(
        Q_abs_bf16, paged_kv_656b, kv_page_table, top511_groups,
        d_kv_len, d_dfly_anchor, sink_f32, O_lat_bf16, split_scratch,
        M, H_local, scale, s);
}

} // namespace hy41
