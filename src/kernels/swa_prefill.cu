#include "hy41/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstdint>

namespace hy41 {
namespace {

constexpr float kLog2E = 1.4426950408889634074f;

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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(v.x));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(v.y));
    return lo | (hi << 16);
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t bits, float& a, float& b) {
    __nv_bfloat162 v;
    v.x = __ushort_as_bfloat16(static_cast<unsigned short>(bits & 0xFFFFu));
    v.y = __ushort_as_bfloat16(static_cast<unsigned short>(bits >> 16));
    float2 f = __bfloat1622float2(v);
    a = f.x;
    b = f.y;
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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + ex2_approx_ftz(-x * kLog2E));
}

// ============================================================================
// Breakthrough 1: SM120 Tiled Multi-Query FlashSWA-2 Prefill Kernel
//   - Q [M, H_local, 256], K [kv_len, H_local, 256], V [kv_len, H_local, 256] BF16
//   - Exact causal + sliding window [q_pos - (swa_window - 1) .. q_pos]
//   - Exact per-head learnable_sink: m_i = sink_h * log2e, l_i = 1.0f, acc = 0
//   - Optional fused elementwise gated_mla: O *= sigmoid(linear_gate)
//   - 256 threads (2 Q-warps x 4 D-warps), BQ=32, BK=32, D=256, 32.5 KiB SMEM, 0 spills
// ============================================================================
__global__ __launch_bounds__(256, 2)
void swa_prefill_bf16_sink_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float*         __restrict__ sink_f32,
    const __nv_bfloat16* __restrict__ linear_gate,
    __nv_bfloat16*       __restrict__ O,
    int M,
    int H_local,
    int kv_prefix_len,
    int swa_window,
    float scale) {

    constexpr int kBQ = 32;
    constexpr int kBK = 32;
    constexpr int kD  = 256;
    constexpr int kPadStride = 264; // 528 B/row (16B aligned, avoids SMEM bank conflicts)

    __shared__ alignas(128) uint16_t sKV[kBK][kPadStride];        // 16,896 B
    __shared__ alignas(128) float    sS_part[2][4][16][kBK + 1];  // 16,896 B (+1 pad eliminates 8-way conflicts!)

    const int cta_q0 = static_cast<int>(blockIdx.x) * kBQ;
    const int h      = static_cast<int>(blockIdx.y);
    if (cta_q0 >= M || h >= H_local) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int q_warp = wid >> 2;  // 0..1 (16 queries/warp)
    const int d_warp = wid & 3;   // 0..3 (64 head dims/warp)
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3

    const int kv_len      = kv_prefix_len + M;
    const int q_row_base  = q_warp * 16;
    const int d_col_base  = d_warp * 64;
    const float scale_log2e = scale * kLog2E;

    // 1. Load Q [cta_q0 .. cta_q0+31, h, 0..255] into sKV, then into warp registers q_frag[4][4].
    const int r_base = tid >> 5; // 0..7
    const int c_vec  = tid & 31; // 0..31 (each uint4 = 8 BF16)
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r  = r_base + ri * 8;
        const int gm = cta_q0 + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M) {
            const size_t q_off = (static_cast<size_t>(gm) * static_cast<size_t>(H_local) +
                                  static_cast<size_t>(h)) * kD +
                                 static_cast<size_t>(c_vec) * 8ULL;
            val = __ldg(reinterpret_cast<const uint4*>(Q + q_off));
        }
        *reinterpret_cast<uint4*>(&sKV[r][c_vec * 8]) = val;
    }
    __syncthreads();

    uint32_t q_frag[4][4];
    const int ldm_r = lane & 15;
    const int ldm_c = (lane >> 4) * 8;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_x4(q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    &sKV[q_row_base + ldm_r][d_col_base + kt * 16 + ldm_c]);
    }
    __syncthreads();

    // 2. Initialize exact online-softmax + learnable_sink state.
    const bool has_sink = (sink_f32 != nullptr);
    const float init_m  = has_sink ? (sink_f32[h] * kLog2E) : -1e30f;
    const float init_l  = has_sink ? 1.0f : 0.0f;

    float m0 = init_m;
    float m1 = init_m;
    float l0 = init_l;
    float l1 = init_l;

    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // 3. O(1) sliding-window KV tile range for this CTA's query block.
    const int cta_q_end = (cta_q0 + kBQ - 1 < M) ? (cta_q0 + kBQ - 1) : (M - 1);
    int kv_start = 0;
    if (swa_window > 0) {
        kv_start = kv_prefix_len + cta_q0 - (swa_window - 1);
        if (kv_start < 0) kv_start = 0;
    }
    int kv_end = kv_prefix_len + cta_q_end;
    if (kv_end >= kv_len) kv_end = kv_len - 1;

    const int gm0   = cta_q0 + q_row_base + g;
    const int gm1   = gm0 + 8;
    const int qpos0 = kv_prefix_len + gm0;
    const int qpos1 = kv_prefix_len + gm1;
    const int wlo0  = (swa_window > 0) ? (qpos0 - (swa_window - 1)) : 0;
    const int wlo1  = (swa_window > 0) ? (qpos1 - (swa_window - 1)) : 0;

    // 4. Main KV tile loop.
    for (int kv0 = kv_start; kv0 <= kv_end; kv0 += kBK) {
        // 4a. Cooperatively load K tile [kv0 .. kv0+31, h, 0..255] into sKV.
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = r_base + ri * 8;
            const int gk = kv0 + r;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (gk < kv_len) {
                const size_t k_off = (static_cast<size_t>(gk) * static_cast<size_t>(H_local) +
                                      static_cast<size_t>(h)) * kD +
                                     static_cast<size_t>(c_vec) * 8ULL;
                val = __ldg(reinterpret_cast<const uint4*>(K + k_off));
            }
            *reinterpret_cast<uint4*>(&sKV[r][c_vec * 8]) = val;
        }
        __syncthreads();

        // 4b. Compute partial S_part = Q_slice @ K_slice^T (16 x 32).
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }

        const int k_ldm_n = lane & 7;
        const int k_ldm_c = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int k_col = d_col_base + kt * 16 + k_ldm_c;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &sKV[nt * 8 + k_ldm_n][k_col]);
                mma_m16n8k16_bf16_f32(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                                      b0, b1);
            }
        }

        // Write partial scores for this d_warp into SMEM.
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            sS_part[q_warp][d_warp][g][c0]     = s_acc[nt][0];
            sS_part[q_warp][d_warp][g][c1]     = s_acc[nt][1];
            sS_part[q_warp][d_warp][g + 8][c0] = s_acc[nt][2];
            sS_part[q_warp][d_warp][g + 8][c1] = s_acc[nt][3];
        }
        __syncthreads();

        // 4c. Async-load V tile into sKV via plain cp.async so HBM/L2 load overlaps Step 4d softmax!
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r  = r_base + ri * 8;
            const int gv = kv0 + r;
            const bool valid_v = (gv < kv_len);
            const size_t v_off = valid_v
                ? ((static_cast<size_t>(gv) * static_cast<size_t>(H_local) +
                    static_cast<size_t>(h)) * kD + static_cast<size_t>(c_vec) * 8ULL)
                : 0ULL;
            cp_async_16(&sKV[r][c_vec * 8], V + v_off, valid_v);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // 4d. Reduce S across the 4 D-warps, apply causal + SWA mask, and update online softmax.
        float rm0 = -1e30f;
        float rm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int k0 = kv0 + c0;
            const int k1 = kv0 + c1;

            const float sum00 = (sS_part[q_warp][0][g][c0] + sS_part[q_warp][1][g][c0]) +
                                (sS_part[q_warp][2][g][c0] + sS_part[q_warp][3][g][c0]);
            const float sum01 = (sS_part[q_warp][0][g][c1] + sS_part[q_warp][1][g][c1]) +
                                (sS_part[q_warp][2][g][c1] + sS_part[q_warp][3][g][c1]);
            const float sum10 = (sS_part[q_warp][0][g + 8][c0] + sS_part[q_warp][1][g + 8][c0]) +
                                (sS_part[q_warp][2][g + 8][c0] + sS_part[q_warp][3][g + 8][c0]);
            const float sum11 = (sS_part[q_warp][0][g + 8][c1] + sS_part[q_warp][1][g + 8][c1]) +
                                (sS_part[q_warp][2][g + 8][c1] + sS_part[q_warp][3][g + 8][c1]);

            const bool v00 = (gm0 < M) && (k0 < kv_len) && (k0 <= qpos0) && (k0 >= wlo0);
            const bool v01 = (gm0 < M) && (k1 < kv_len) && (k1 <= qpos0) && (k1 >= wlo0);
            const bool v10 = (gm1 < M) && (k0 < kv_len) && (k0 <= qpos1) && (k0 >= wlo1);
            const bool v11 = (gm1 < M) && (k1 < kv_len) && (k1 <= qpos1) && (k1 >= wlo1);

            s_acc[nt][0] = v00 ? (sum00 * scale_log2e) : -1e30f;
            s_acc[nt][1] = v01 ? (sum01 * scale_log2e) : -1e30f;
            s_acc[nt][2] = v10 ? (sum10 * scale_log2e) : -1e30f;
            s_acc[nt][3] = v11 ? (sum11 * scale_log2e) : -1e30f;

            if (v00) rm0 = fmaxf(rm0, s_acc[nt][0]);
            if (v01) rm0 = fmaxf(rm0, s_acc[nt][1]);
            if (v10) rm1 = fmaxf(rm1, s_acc[nt][2]);
            if (v11) rm1 = fmaxf(rm1, s_acc[nt][3]);
        }

        // Row-max across the 4 threads sharing each row (t = 0..3).
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const bool has_t0 = (rm0 > -1e29f);
        const bool has_t1 = (rm1 > -1e29f);
        const float m0_new = has_t0 ? fmaxf(m0, rm0) : m0;
        const float m1_new = has_t1 ? fmaxf(m1, rm1) : m1;

        const float alpha0 = has_t0 ? ((m0 > -1e29f) ? ex2_approx_ftz(m0 - m0_new) : 0.0f) : 1.0f;
        const float alpha1 = has_t1 ? ((m1 > -1e29f) ? ex2_approx_ftz(m1 - m1_new) : 0.0f) : 1.0f;

        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= alpha0;
            acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1;
            acc[nt][3] *= alpha1;
        }

        const float m0_sub = has_t0 ? m0_new : 0.0f;
        const float m1_sub = has_t1 ? m1_new : 0.0f;
        float psum0 = 0.0f;
        float psum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p00 = ex2_approx_ftz(s_acc[nt][0] - m0_sub);
            const float p01 = ex2_approx_ftz(s_acc[nt][1] - m0_sub);
            const float p10 = ex2_approx_ftz(s_acc[nt][2] - m1_sub);
            const float p11 = ex2_approx_ftz(s_acc[nt][3] - m1_sub);
            s_acc[nt][0] = p00;
            s_acc[nt][1] = p01;
            s_acc[nt][2] = p10;
            s_acc[nt][3] = p11;
            psum0 += p00 + p01;
            psum1 += p10 + p11;
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);

        l0 += psum0;
        l1 += psum1;
        m0 = m0_new;
        m1 = m1_new;

        uint32_t p_frag[2][4];
        p_frag[0][0] = pack_bf16x2(s_acc[0][0], s_acc[0][1]);
        p_frag[0][1] = pack_bf16x2(s_acc[0][2], s_acc[0][3]);
        p_frag[0][2] = pack_bf16x2(s_acc[1][0], s_acc[1][1]);
        p_frag[0][3] = pack_bf16x2(s_acc[1][2], s_acc[1][3]);
        p_frag[1][0] = pack_bf16x2(s_acc[2][0], s_acc[2][1]);
        p_frag[1][1] = pack_bf16x2(s_acc[2][2], s_acc[2][3]);
        p_frag[1][2] = pack_bf16x2(s_acc[3][0], s_acc[3][1]);
        p_frag[1][3] = pack_bf16x2(s_acc[3][2], s_acc[3][3]);

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 4e. Compute O_acc += P @ V_slice (16 x 32 @ 32 x 64).
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int v_row = ks * 16 + (lane & 15);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &sKV[v_row][d_col_base + nt * 8]);
                mma_m16n8k16_bf16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                      p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                      vb0, vb1);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by 1/l_i, optional fused gated_mla sigmoid multiply, store BF16.
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    const size_t base0 = (static_cast<size_t>(gm0) * static_cast<size_t>(H_local) +
                          static_cast<size_t>(h)) * kD;
    const size_t base1 = (static_cast<size_t>(gm1) * static_cast<size_t>(H_local) +
                          static_cast<size_t>(h)) * kD;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d0 = d_col_base + nt * 8 + 2 * t;
        const int d1 = d0 + 1;
        if (gm0 < M) {
            float o0 = acc[nt][0] * inv_l0;
            float o1 = acc[nt][1] * inv_l0;
            if (linear_gate != nullptr) {
                o0 *= sigmoid_f32(__bfloat162float(linear_gate[base0 + d0]));
                o1 *= sigmoid_f32(__bfloat162float(linear_gate[base0 + d1]));
            }
            O[base0 + d0] = __float2bfloat16(o0);
            O[base0 + d1] = __float2bfloat16(o1);
        }
        if (gm1 < M) {
            float o2 = acc[nt][2] * inv_l1;
            float o3 = acc[nt][3] * inv_l1;
            if (linear_gate != nullptr) {
                o2 *= sigmoid_f32(__bfloat162float(linear_gate[base1 + d0]));
                o3 *= sigmoid_f32(__bfloat162float(linear_gate[base1 + d1]));
            }
            O[base1 + d0] = __float2bfloat16(o2);
            O[base1 + d1] = __float2bfloat16(o3);
        }
    }
}

// ============================================================================
// SWA Decode / Small-M Absorbed MQA Directly Over Circular fp8_ds_mla Ring
//   - Q_abs [M, H_local, 576] BF16 -> O_lat [M, H_local, 512] BF16
//   - 512 threads (16 independent warps/CTA -> 32 tok/warp @ win=512, 0 loop barriers!)
//   - Strictly M-invariant across M=1..8 (0-ULP batch invariance for DFly parity!)
//   - Exact FP32 dot & value accumulation, pre-unpacked Q, exact +sink_h, 32.1 KiB SMEM, 0 spills
// ============================================================================
template <bool kGraphMode>
__global__ __launch_bounds__(512, 1)
void swa_decode_fp8_sink_kernel(
    const __nv_bfloat16* __restrict__ Q_abs,
    const uint8_t*       __restrict__ swa_ring_kv_656b,
    const int32_t*       __restrict__ positions_or_kv_len,
    const float*         __restrict__ sink_f32,
    __nv_bfloat16*       __restrict__ O_lat,
    int M,
    int H_local,
    int swa_circular_cap,
    int swa_window,
    float scale) {

    constexpr int kWarps = 16;
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_o[kWarps][512]; // 32,768 B (2 CTAs/SM = 64.2 KiB <= 100 KiB!)

    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (h >= H_local || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int pos = kGraphMode ? ((*positions_or_kv_len - M) + m) : positions_or_kv_len[m];
    const size_t o_base = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                           static_cast<size_t>(h)) * 512ULL;

    if (pos < 0 || swa_circular_cap <= 0) {
        O_lat[o_base + tid] = __float2bfloat16(0.0f);
        return;
    }

    int j_start = 0;
    if (swa_window > 0) {
        j_start = pos - (swa_window - 1);
        if (j_start < 0) j_start = 0;
    }
    const int j_end = pos;

    // Load & pre-unpack Q_abs[m, h, 0..575] ONCE into FP32 warp registers!
    const size_t q_base = (static_cast<size_t>(m) * static_cast<size_t>(H_local) +
                           static_cast<size_t>(h)) * 576ULL;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q_abs + q_base);

    float q_f[16];
    #pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
        const int idx_u32 = tau * 64 + lane * 2;
        unpack_bf16x2(__ldg(q_u32 + idx_u32 + 0), q_f[tau * 4 + 0], q_f[tau * 4 + 1]);
        unpack_bf16x2(__ldg(q_u32 + idx_u32 + 1), q_f[tau * 4 + 2], q_f[tau * 4 + 3]);
    }
    const uint32_t q_pe_u32 = __ldg(q_u32 + 256 + lane); // 512 BF16 = 256 u32
    float q_pe0, q_pe1;
    unpack_bf16x2(q_pe_u32, q_pe0, q_pe1);

    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;
    const float scale_log2e = scale * kLog2E;

    // Each of 16 warps strides independently over the sliding window (<= 32 tokens/warp @ win=512).
    for (int j = j_start + wid; j <= j_end; j += kWarps) {
        const int ring_slot = j % swa_circular_cap;
        const uint8_t* kv_ptr = swa_ring_kv_656b +
                                static_cast<size_t>(ring_slot) * static_cast<size_t>(kFp8DsMlaBytesPerTok);

        const float4 sc4 = __ldg(reinterpret_cast<const float4*>(kv_ptr + 512));
        const float sc_arr[4] = {sc4.x, sc4.y, sc4.z, sc4.w};

        // Load k_pe (64 BF16 = 32 uint32) and start dot product.
        const uint32_t k_pe_u32 = __ldg(reinterpret_cast<const uint32_t*>(kv_ptr + 528) + lane);
        float k_pe0, k_pe1;
        unpack_bf16x2(k_pe_u32, k_pe0, k_pe1);
        float dot = fmaf(q_pe0, k_pe0, q_pe1 * k_pe1);

        // Load 4 FP8 tiles (4 bytes/tile/lane = exact 128B coalesced warp transaction per tile).
        float kv_vals[16];
        #pragma unroll
        for (int tau = 0; tau < 4; ++tau) {
            const uint32_t fp8_4 = __ldg(reinterpret_cast<const uint32_t*>(kv_ptr + tau * 128) + lane);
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

        // Full 32-lane warp reduction for exact 576-dim dot product.
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

        const float score_log2 = dot * scale_log2e;
        float m_new, alpha, p;
        if (l_w == 0.0f) {
            m_new = score_log2;
            alpha = 0.0f;
            p     = 1.0f;
        } else {
            m_new = fmaxf(m_w, score_log2);
            alpha = exp2f(m_w - m_new);
            p     = exp2f(score_log2 - m_new);
        }
        l_w = l_w * alpha + p;
        m_w = m_new;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i] = fmaf(o_acc[i], alpha, p * kv_vals[i]);
        }
    }

    // Store per-warp partial states into SMEM.
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int tau = 0; tau < 4; ++tau) {
        const int base_d = tau * 128 + lane * 4;
        sm_o[wid][base_d + 0] = o_acc[tau * 4 + 0];
        sm_o[wid][base_d + 1] = o_acc[tau * 4 + 1];
        sm_o[wid][base_d + 2] = o_acc[tau * 4 + 2];
        sm_o[wid][base_d + 3] = o_acc[tau * 4 + 3];
    }
    __syncthreads();

    // Exact merge across all 16 warps + learnable_sink (512 threads = 1 output dim each!).
    const bool has_sink  = (sink_f32 != nullptr);
    const float sink_l2  = has_sink ? (sink_f32[h] * kLog2E) : -1e30f;
    float m_global = sink_l2;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (sm_l[w] > 0.0f) {
            m_global = fmaxf(m_global, sm_m[w]);
        }
    }

    float l_global = has_sink ? exp2f(sink_l2 - m_global) : 0.0f;
    float w_scale[kWarps];
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (sm_l[w] > 0.0f) {
            w_scale[w] = exp2f(sm_m[w] - m_global);
            l_global += sm_l[w] * w_scale[w];
        } else {
            w_scale[w] = 0.0f;
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    float sum0 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        sum0 = fmaf(sm_o[w][tid], w_scale[w], sum0);
    }
    O_lat[o_base + tid] = __float2bfloat16(sum0 * inv_l);
}

} // namespace

int swa_prefill_bf16_sink(const void* Q_bf16,
                          const void* K_bf16,
                          const void* V_bf16,
                          const float* sink_f32,
                          const void* linear_gate_bf16,
                          void* O_bf16,
                          int M,
                          int H_local,
                          int kv_prefix_len,
                          int swa_window,
                          float scale,
                          cudaStream_t s) {
    if (M <= 0 || H_local <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((M + 31) / 32),
              static_cast<unsigned int>(H_local));
    dim3 block(256);
    swa_prefill_bf16_sink_kernel<<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(Q_bf16),
        static_cast<const __nv_bfloat16*>(K_bf16),
        static_cast<const __nv_bfloat16*>(V_bf16),
        sink_f32,
        static_cast<const __nv_bfloat16*>(linear_gate_bf16),
        static_cast<__nv_bfloat16*>(O_bf16),
        M, H_local, kv_prefix_len, swa_window, scale);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int swa_decode_fp8_sink(const void* Q_abs_bf16,
                        const uint8_t* swa_ring_kv_656b,
                        const int32_t* positions,
                        const float* sink_f32,
                        void* O_lat_bf16,
                        int M,
                        int H_local,
                        int swa_circular_cap,
                        int swa_window,
                        float scale,
                        cudaStream_t s) {
    if (M <= 0 || H_local <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(H_local),
              static_cast<unsigned int>(M));
    dim3 block(512);
    swa_decode_fp8_sink_kernel<false><<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(Q_abs_bf16),
        swa_ring_kv_656b,
        positions,
        sink_f32,
        static_cast<__nv_bfloat16*>(O_lat_bf16),
        M, H_local, swa_circular_cap, swa_window, scale);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

int swa_decode_fp8_sink_graph(const void* Q_abs_bf16,
                              const uint8_t* swa_ring_kv_656b,
                              const int32_t* d_kv_len,
                              const float* sink_f32,
                              void* O_lat_bf16,
                              int M,
                              int H_local,
                              int swa_circular_cap,
                              int swa_window,
                              float scale,
                              cudaStream_t s) {
    if (M <= 0 || H_local <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(H_local),
              static_cast<unsigned int>(M));
    dim3 block(512);
    swa_decode_fp8_sink_kernel<true><<<grid, block, 0, s>>>(
        static_cast<const __nv_bfloat16*>(Q_abs_bf16),
        swa_ring_kv_656b,
        d_kv_len,
        sink_f32,
        static_cast<__nv_bfloat16*>(O_lat_bf16),
        M, H_local, swa_circular_cap, swa_window, scale);
    CUDA_CHECK_RET(cudaGetLastError());
    return 0;
}

} // namespace hy41
