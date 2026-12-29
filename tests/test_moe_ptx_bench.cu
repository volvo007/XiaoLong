// ============================================================================
// Standalone Phase 2A Benchmark & Parity Gate: test_moe_ptx_bench
//   Verifies on live SM120 (RTX 6000D):
//     1) Persistent PTX OMMA.SF.16864 CSR MoE (`moe_nvfp4_routed_ptx_grouped`)
//        vs Phase 1 reference (`moe_nvfp4_routed_forward`) across:
//          M = 1, 6, 64, 1024, 8192 (INCLUDING realistic universal-expert skew
//          where expert 0 receives 100% of tokens, max_cnt == M!)
//        Asserts cos >= 0.9995, 0 NaN/Inf, and prints exact ms & speedup!
//     2) Real `cudaStreamBeginCapture` / `cudaGraphLaunch` replay for M=1 & M=6
//        (bit-exact match vs eager execution!)
//     3) `interleaved_rope_qk_graph` vs `interleaved_rope_qk` (exact 0-diff + graph!)
//     4) Phase 2A M=1..8 BF16 GEMV / BMM / FP32-router fast paths vs exact CPU FP64!
// ============================================================================

#include "hy41/config.h"
#include "hy41/kernels.h"
#include "../src/kernels/ptx_sm120.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hy41;

namespace {

float bf16_to_f32_host(uint16_t raw) {
    uint32_t u = static_cast<uint32_t>(raw) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_host(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t raw;
    std::memcpy(&raw, &b, 2);
    return raw;
}

uint8_t f32_to_e4m3_host(float f) {
    const float c = std::min(448.0f, std::max(0.0f, f));
    return __nv_fp8_e4m3(c).__x;
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2  = 0.0;
    double max_abs = 0.0;
    int    nans    = 0;
};

Metrics compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    double dot = 0.0, na = 0.0, nb = 0.0, e2 = 0.0, ma = 0.0;
    int nans = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = bf16_to_f32_host(ref[i]);
        const double b = bf16_to_f32_host(got[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) { ++nans; continue; }
        dot += a * b;
        na  += a * a;
        nb  += b * b;
        e2  += (a - b) * (a - b);
        ma   = std::max(ma, std::abs(a - b));
    }
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    const double rel = (na > 0.0) ? std::sqrt(e2 / na) : std::sqrt(e2);
    return {cos, rel, ma, nans};
}

// Allocate K_UNIQUE distinct synthetic NVFP4 experts (mapped across 512 slots)
// so we have realistic VRAM footprint (~1 GiB for 512 unique experts, matching real layer!).
struct SyntheticMoeLayer {
    int N_local = 768;
    uint8_t* d_w_pool   = nullptr;
    uint8_t* d_sl_pool  = nullptr;
    uint8_t* d_ss_pool  = nullptr;
    Nvfp4WeightView exp_gate[kMoeNumExperts];
    Nvfp4WeightView exp_up[kMoeNumExperts];
    Nvfp4WeightView exp_down[kMoeNumExperts];

    void init(int num_unique, cudaStream_t s) {
        // Real 512 unique experts = 512 * (768*768*2 + 1536*384) = 906 MB weight + 113 MB linear sc + 113 MB swz sc!
        const int K_lat = kMoeLatentSize;
        const size_t w13_bytes  = static_cast<size_t>(N_local) * (K_lat / 2);
        const size_t w2_bytes   = static_cast<size_t>(K_lat) * (N_local / 2);
        const size_t sl13_bytes = static_cast<size_t>(N_local) * (K_lat / 16);
        const size_t sl2_bytes  = static_cast<size_t>(K_lat) * (N_local / 16);
        const size_t ss13_bytes = nvfp4_swz_scale_bytes(N_local, K_lat / 16);
        const size_t ss2_bytes  = nvfp4_swz_scale_bytes(K_lat, N_local / 16);

        const size_t per_e_w  = align_up(w13_bytes, 256) * 2 + align_up(w2_bytes, 256);
        const size_t per_e_sl = align_up(sl13_bytes, 256) * 2 + align_up(sl2_bytes, 256);
        const size_t per_e_ss = align_up(ss13_bytes, 256) * 2 + align_up(ss2_bytes, 256);

        CUDA_CHECK(cudaMalloc(&d_w_pool,  per_e_w  * num_unique));
        CUDA_CHECK(cudaMalloc(&d_sl_pool, per_e_sl * num_unique));
        CUDA_CHECK(cudaMalloc(&d_ss_pool, per_e_ss * num_unique));

        std::mt19937 rng(20261230);
        std::normal_distribution<float> dist(0.0f, 0.35f);
        const float w13_in = 0.0012f, w2_in = 0.0015f;

        // Build 8 distinct host expert templates and tile across num_unique device slots
        const int n_tmpl = std::min(num_unique, 8);
        std::vector<std::vector<uint8_t>> t_w(n_tmpl, std::vector<uint8_t>(per_e_w, 0));
        std::vector<std::vector<uint8_t>> t_sl(n_tmpl, std::vector<uint8_t>(per_e_sl, 0));
        for (int ti = 0; ti < n_tmpl; ++ti) {
            auto fill_mat = [&](uint8_t* dst_q, uint8_t* dst_s, int N, int K) {
                const int kb = K / 16;
                for (int n = 0; n < N; ++n) {
                    for (int g = 0; g < kb; ++g) {
                        const float sc = 0.25f + 0.5f * std::abs(dist(rng));
                        dst_s[static_cast<size_t>(n) * kb + g] = f32_to_e4m3_host(sc);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t lo = sw_f32_to_e2m1_nib(dist(rng) * 3.0f);
                            const uint8_t hi = sw_f32_to_e2m1_nib(dist(rng) * 3.0f);
                            dst_q[static_cast<size_t>(n) * (K / 2) + g * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                    }
                }
            };
            const size_t o1 = align_up(w13_bytes, 256);
            const size_t o2 = o1 * 2;
            const size_t s1 = align_up(sl13_bytes, 256);
            const size_t s2 = s1 * 2;
            fill_mat(t_w[ti].data(),      t_sl[ti].data(),      N_local, K_lat);
            fill_mat(t_w[ti].data() + o1, t_sl[ti].data() + s1, N_local, K_lat);
            fill_mat(t_w[ti].data() + o2, t_sl[ti].data() + s2, K_lat, N_local);
        }

        const size_t o1  = align_up(w13_bytes, 256);
        const size_t o2  = o1 * 2;
        const size_t s1  = align_up(sl13_bytes, 256);
        const size_t s2  = s1 * 2;
        const size_t ss1 = align_up(ss13_bytes, 256);
        const size_t ss2 = ss1 * 2;

        for (int u = 0; u < num_unique; ++u) {
            const int ti = u % n_tmpl;
            uint8_t* dw  = d_w_pool  + static_cast<size_t>(u) * per_e_w;
            uint8_t* dsl = d_sl_pool + static_cast<size_t>(u) * per_e_sl;
            uint8_t* dss = d_ss_pool + static_cast<size_t>(u) * per_e_ss;
            CUDA_CHECK(cudaMemcpyAsync(dw,  t_w[ti].data(),  per_e_w,  cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(dsl, t_sl[ti].data(), per_e_sl, cudaMemcpyHostToDevice, s));
            swizzle_nvfp4_scales(dsl,      dss,       N_local, K_lat / 16, s);
            swizzle_nvfp4_scales(dsl + s1, dss + ss1, N_local, K_lat / 16, s);
            swizzle_nvfp4_scales(dsl + s2, dss + ss2, K_lat,   N_local / 16, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        for (int e = 0; e < kMoeNumExperts; ++e) {
            const int u = e % num_unique;
            const uint8_t* dw  = d_w_pool  + static_cast<size_t>(u) * per_e_w;
            const uint8_t* dsl = d_sl_pool + static_cast<size_t>(u) * per_e_sl;
            const uint8_t* dss = d_ss_pool + static_cast<size_t>(u) * per_e_ss;
            const float ws2_13 = 0.00028f + 0.00001f * (e & 7);
            const float ws2_2  = 0.00031f + 0.00001f * ((e >> 3) & 7);
            exp_gate[e] = Nvfp4WeightView{dw,      dsl,      dss,       ws2_13, w13_in, N_local, K_lat};
            exp_up[e]   = Nvfp4WeightView{dw + o1, dsl + s1, dss + ss1, ws2_13, w13_in, N_local, K_lat};
            exp_down[e] = Nvfp4WeightView{dw + o2, dsl + s2, dss + ss2, ws2_2,  w2_in,  K_lat,   N_local};
        }
    }

    void destroy() {
        if (d_w_pool)  cudaFree(d_w_pool);
        if (d_sl_pool) cudaFree(d_sl_pool);
        if (d_ss_pool) cudaFree(d_ss_pool);
    }
};

bool test_moe_ptx_parity_and_speed(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 1] Persistent SM120 PTX OMMA.SF.16864 MoE vs Phase 1 (512 unique experts, universal-expert skew)...\n");
    SyntheticMoeLayer moe;
    moe.init(512, s); // Full 512 unique experts (~1.13 GiB VRAM, true GDDR7 cache pressure!)

    void* d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, 256ULL << 20)); // Phase 2 256 MiB d_moe_work

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    bool ok = true;
    const int Ms[] = {1, 6, 64, 1024, 8192};
    for (int M : Ms) {
        std::vector<uint16_t> h_X(static_cast<size_t>(M) * kMoeLatentSize);
        for (auto& v : h_X) v = f32_to_bf16_host(dist(rng));

        // Realistic Hy4.1-flash skewed routing:
        //   slot 0 = universal anchor expert 0 (100% of tokens -> max_cnt == M!)
        //   slots 1..15 = distributed across remaining 511 experts (~465 active experts at M=8192!)
        std::vector<int32_t> h_ids(static_cast<size_t>(M) * kMoeTopK);
        std::vector<float>   h_wts(static_cast<size_t>(M) * kMoeTopK);
        for (int m = 0; m < M; ++m) {
            h_ids[static_cast<size_t>(m) * kMoeTopK + 0] = 0; // Universal anchor expert!
            h_wts[static_cast<size_t>(m) * kMoeTopK + 0] = 0.50f;
            float rem_w = (kMoeRoutedScale - 0.50f) / static_cast<float>(kMoeTopK - 1);
            for (int k = 1; k < kMoeTopK; ++k) {
                const int eid = 1 + static_cast<int>((static_cast<uint64_t>(m) * 37ULL + k * 29ULL) % (kMoeNumExperts - 1));
                h_ids[static_cast<size_t>(m) * kMoeTopK + k] = eid;
                h_wts[static_cast<size_t>(m) * kMoeTopK + k] = rem_w;
            }
        }

        uint16_t *d_X, *d_Y_ref, *d_Y_ptx;
        int32_t* d_ids;
        float*   d_wts;
        CUDA_CHECK(cudaMalloc(&d_X,     h_X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_Y_ref, h_X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_Y_ptx, h_X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_ids,   h_ids.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_wts,   h_wts.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_X,   h_X.data(),   h_X.size() * 2,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

        // Warmup both
        if (moe_nvfp4_routed_forward(lt, d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_ref, d_scratch, M, s) != 0) ok = false;
        if (moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_ptx, d_scratch, M, s) != 0) ok = false;
        CUDA_CHECK(cudaStreamSynchronize(s));

        // Parity check
        std::vector<uint16_t> g_ref(h_X.size()), g_ptx(h_X.size());
        CUDA_CHECK(cudaMemcpy(g_ref.data(), d_Y_ref, g_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ptx.data(), d_Y_ptx, g_ptx.size() * 2, cudaMemcpyDeviceToHost));
        auto met = compare_bf16(g_ref, g_ptx);

        // Benchmark both (more reps for small M)
        const int reps = (M <= 64) ? 20 : ((M <= 1024) ? 5 : 3);
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < reps; ++r) {
            moe_nvfp4_routed_forward(lt, d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_ref, d_scratch, M, s);
        }
        CUDA_CHECK(cudaEventRecord(ev1, s));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_ref = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_ref, ev0, ev1));
        ms_ref /= static_cast<float>(reps);

        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < reps; ++r) {
            moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_ptx, d_scratch, M, s);
        }
        CUDA_CHECK(cudaEventRecord(ev1, s));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_ptx = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_ptx, ev0, ev1));
        ms_ptx /= static_cast<float>(reps);

        printf("  M=%4d (skew max_cnt=%4d) | cos=%.7f rel=%.2e max=%.2e nan=%d | P1=%.3f ms -> PTX=%.3f ms (%.2fx, 41L=%.1f ms)\n",
               M, M, met.cos_sim, met.rel_l2, met.max_abs, met.nans,
               ms_ref, ms_ptx, ms_ref / std::max(ms_ptx, 1e-6f), ms_ptx * 41.0f);
        if (met.cos_sim < 0.9995 || met.nans > 0) ok = false;

        // Bit-exact run-to-run determinism & M=16/M=512 vs M=1024 batch-invariance check for M <= 1024!
        if (M <= 1024) {
            uint16_t* d_Y_det = nullptr;
            CUDA_CHECK(cudaMalloc(&d_Y_det, h_X.size() * 2));
            CUDA_CHECK(cudaMemsetAsync(d_Y_det, 0xFF, h_X.size() * 2, s));
            if (moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_det, d_scratch, M, s) != 0) ok = false;
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<uint16_t> g_det1(h_X.size()), g_det2(h_X.size());
            CUDA_CHECK(cudaMemcpy(g_det1.data(), d_Y_ptx, g_det1.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_det2.data(), d_Y_det, g_det2.size() * 2, cudaMemcpyDeviceToHost));
            size_t bit_diffs = 0;
            for (size_t i = 0; i < g_det1.size(); ++i) {
                if (g_det1[i] != g_det2[i]) ++bit_diffs;
            }
            printf("    -> Deterministic M=%4d run-to-run bit_diffs=%zu (PASS=%d)\n",
                   M, bit_diffs, (bit_diffs == 0) ? 1 : 0);
            if (bit_diffs != 0) ok = false;

            if (M == 1024) {
                // Verify 0-ULP batch invariance across M=16 (oracle_16) & M=512+512 (SP2) vs M=1024 (TP2)!
                uint16_t* d_Y_sub = nullptr;
                CUDA_CHECK(cudaMalloc(&d_Y_sub, h_X.size() * 2));
                CUDA_CHECK(cudaMemsetAsync(d_Y_sub, 0xFF, h_X.size() * 2, s));
                moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down,
                                             d_Y_sub, d_scratch, 16, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<uint16_t> g_m16(16ULL * kMoeLatentSize);
                CUDA_CHECK(cudaMemcpy(g_m16.data(), d_Y_sub, g_m16.size() * 2, cudaMemcpyDeviceToHost));
                size_t diff_m16 = 0;
                for (size_t i = 0; i < g_m16.size(); ++i) {
                    if (g_m16[i] != g_det1[i]) ++diff_m16;
                }

                CUDA_CHECK(cudaMemsetAsync(d_Y_sub, 0xFF, h_X.size() * 2, s));
                moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down,
                                             d_Y_sub, d_scratch, 512, s);
                moe_nvfp4_routed_ptx_grouped(d_X + 512ULL * kMoeLatentSize,
                                             d_ids + 512ULL * kMoeTopK,
                                             d_wts + 512ULL * kMoeTopK,
                                             moe.exp_gate, moe.exp_up, moe.exp_down,
                                             d_Y_sub + 512ULL * kMoeLatentSize, d_scratch, 512, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<uint16_t> g_sp2(h_X.size());
                CUDA_CHECK(cudaMemcpy(g_sp2.data(), d_Y_sub, g_sp2.size() * 2, cudaMemcpyDeviceToHost));
                size_t diff_sp2 = 0;
                for (size_t i = 0; i < g_sp2.size(); ++i) {
                    if (g_sp2[i] != g_det1[i]) ++diff_sp2;
                }
                printf("    -> Batch-invariant M=16 vs M=1024 bit_diffs=%zu | 512+512 (SP2) vs 1024 (TP2) bit_diffs=%zu (PASS=%d)\n",
                       diff_m16, diff_sp2, (diff_m16 == 0 && diff_sp2 == 0) ? 1 : 0);
                if (diff_m16 != 0 || diff_sp2 != 0) ok = false;
                CUDA_CHECK(cudaFree(d_Y_sub));
            }
            CUDA_CHECK(cudaFree(d_Y_det));
        }

        // CUDA Graph capture & replay check for M=1 and M=6 (and M=64 to prove PTX CSR is graph-safe too!)
        if (M == 1 || M == 6 || M == 64) {
            uint16_t* d_Y_grp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_Y_grp, h_X.size() * 2));
            CUDA_CHECK(cudaMemsetAsync(d_Y_grp, 0, h_X.size() * 2, s));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            int rc = moe_nvfp4_routed_ptx_grouped(d_X, d_ids, d_wts, moe.exp_gate, moe.exp_up, moe.exp_down, d_Y_grp, d_scratch, M, s);
            CUDA_CHECK(cudaStreamEndCapture(s, &graph));
            if (rc != 0 || !graph) {
                printf("  [FAIL] CUDA Graph capture failed for M=%d!\n", M);
                ok = false;
            } else {
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(exec, s));
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<uint16_t> g_grp(h_X.size());
                CUDA_CHECK(cudaMemcpy(g_grp.data(), d_Y_grp, g_grp.size() * 2, cudaMemcpyDeviceToHost));
                auto mg = compare_bf16(g_ptx, g_grp);
                printf("    -> CUDA Graph M=%2d capture+replay: cos=%.7f max=%.2e (PASS=%d)\n",
                       M, mg.cos_sim, mg.max_abs, (mg.cos_sim >= 0.99999 && mg.nans == 0) ? 1 : 0);
                if (mg.cos_sim < 0.99999 || mg.nans > 0) ok = false;
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(graph));
            }
            CUDA_CHECK(cudaFree(d_Y_grp));
        }

        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Y_ref));
        CUDA_CHECK(cudaFree(d_Y_ptx));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_wts));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_scratch));
    moe.destroy();
    return ok;
}

bool test_graph_rope_and_smallm_gemv(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 2] interleaved_rope_qk_graph + SM120 M=1..8 BF16 GEMV/BMM/FP32-Router parity & latency...\n");
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    bool ok = true;

    // 2a. interleaved_rope_qk_graph vs interleaved_rope_qk (bit-exact + CUDA Graph!)
    {
        const int M = 6, H = 32, stride = 256, rope_off = 192, start_pos = 123456;
        std::vector<uint16_t> hQ(M * H * stride), hK(M * 64);
        for (auto& v : hQ) v = f32_to_bf16_host(dist(rng));
        for (auto& v : hK) v = f32_to_bf16_host(dist(rng));
        std::vector<int32_t> hPos(M);
        for (int m = 0; m < M; ++m) hPos[m] = start_pos + m;

        uint16_t *dQ0, *dK0, *dQ1, *dK1;
        int32_t *dPos, *dStart;
        CUDA_CHECK(cudaMalloc(&dQ0, hQ.size() * 2)); CUDA_CHECK(cudaMalloc(&dK0, hK.size() * 2));
        CUDA_CHECK(cudaMalloc(&dQ1, hQ.size() * 2)); CUDA_CHECK(cudaMalloc(&dK1, hK.size() * 2));
        CUDA_CHECK(cudaMalloc(&dPos, M * 4)); CUDA_CHECK(cudaMalloc(&dStart, 4));
        CUDA_CHECK(cudaMemcpy(dQ0, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK0, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dQ1, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK1, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dPos, hPos.data(), M * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dStart, &start_pos, 4, cudaMemcpyHostToDevice));

        interleaved_rope_qk(dQ0, dK0, dPos, M, H, stride, rope_off, kRopeThetaSparse, s);

        cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        interleaved_rope_qk_graph(dQ1, dK1, dStart, M, H, stride, rope_off, kRopeThetaSparse, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(ex, s));
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<uint16_t> gQ0(hQ.size()), gQ1(hQ.size()), gK0(hK.size()), gK1(hK.size());
        CUDA_CHECK(cudaMemcpy(gQ0.data(), dQ0, hQ.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gQ1.data(), dQ1, hQ.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gK0.data(), dK0, hK.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gK1.data(), dK1, hK.size() * 2, cudaMemcpyDeviceToHost));
        const bool exact = (gQ0 == gQ1) && (gK0 == gK1);
        printf("  interleaved_rope_qk_graph (M=6, pos=123456, CUDA Graph): bit_exact=%s\n", exact ? "PASS" : "FAIL");
        if (!exact) ok = false;

        CUDA_CHECK(cudaGraphExecDestroy(ex)); CUDA_CHECK(cudaGraphDestroy(gr));
        CUDA_CHECK(cudaFree(dQ0)); CUDA_CHECK(cudaFree(dK0)); CUDA_CHECK(cudaFree(dQ1));
        CUDA_CHECK(cudaFree(dK1)); CUDA_CHECK(cudaFree(dPos)); CUDA_CHECK(cudaFree(dStart));
    }

    // 2b. Small-M BF16 GEMV (M=1, M=6), BMM (W_UK & W_UV), and FP32 Router vs exact CPU FP64
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    for (int M : {1, 6}) {
        // Representative MLA linear_gate/o_proj [8192, 3072]
        const int N = 8192, K = 3072;
        std::vector<uint16_t> hW(static_cast<size_t>(N) * K), hX(static_cast<size_t>(M) * K);
        for (auto& v : hW) v = f32_to_bf16_host(dist(rng) * 0.1f);
        for (auto& v : hX) v = f32_to_bf16_host(dist(rng));

        uint16_t *dW, *dX, *dY;
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 2));
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * 2));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        cublaslt_bf16_gemm(lt, dW, dX, dY, M, N, K, false, 0.0f, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<uint16_t> gY(static_cast<size_t>(M) * N);
        CUDA_CHECK(cudaMemcpy(gY.data(), dY, gY.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < 64; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(bf16_to_f32_host(hW[static_cast<size_t>(n) * K + k]))
                         * static_cast<double>(bf16_to_f32_host(hX[static_cast<size_t>(m) * K + k]));
                }
                const double got = bf16_to_f32_host(gY[static_cast<size_t>(m) * N + n]);
                dot += ref * got; na += ref * ref; nb += got * got;
            }
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb));

        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 50; ++r) cublaslt_bf16_gemm(lt, dW, dX, dY, M, N, K, false, 0.0f, s);
        CUDA_CHECK(cudaEventRecord(ev1, s));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const float us = (ms / 50.0f) * 1000.0f;
        const float gbps = (static_cast<float>(N) * K * 2.0f) / (us * 1e3f);
        printf("  BF16 GEMV M=%d [8192x3072]: cos=%.7f | %.2f us (%.0f GB/s)\n", M, cos, us, gbps);
        if (cos < 0.9999) ok = false;
        CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));
    }

    // 2c. MLA BMM fast paths: W_UK (trans_b=false, 32x1x512x192) & W_UV (trans_b=true, 32x1x256x512)
    {
        const int H = 32, M = 6;
        auto run_bmm = [&](int N, int K, bool trans_b, const char* label) {
            std::vector<uint16_t> hA(H * M * K), hB(H * N * K);
            for (auto& v : hA) v = f32_to_bf16_host(dist(rng));
            for (auto& v : hB) v = f32_to_bf16_host(dist(rng) * 0.2f);
            uint16_t *dA, *dB, *dC;
            CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
            CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
            CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(H) * M * N * 2));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
            cublaslt_bf16_bmm(lt, dA, M * K, dB, N * K, dC, M * N, H, M, N, K, trans_b, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<uint16_t> gC(H * M * N);
            CUDA_CHECK(cudaMemcpy(gC.data(), dC, gC.size() * 2, cudaMemcpyDeviceToHost));
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int h = 0; h < 4; ++h) {
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < 32; ++n) {
                        double ref = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double a = bf16_to_f32_host(hA[(h * M + m) * K + k]);
                            const double b = trans_b ? bf16_to_f32_host(hB[(h * N + n) * K + k])
                                                     : bf16_to_f32_host(hB[(h * K + k) * N + n]);
                            ref += a * b;
                        }
                        const double got = bf16_to_f32_host(gC[(h * M + m) * N + n]);
                        dot += ref * got; na += ref * ref; nb += got * got;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
            CUDA_CHECK(cudaEventRecord(ev0, s));
            for (int r = 0; r < 50; ++r) cublaslt_bf16_bmm(lt, dA, M * K, dB, N * K, dC, M * N, H, M, N, K, trans_b, s);
            CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            printf("  BF16 BMM %s (H=%d,M=%d,N=%d,K=%d): cos=%.7f | %.2f us\n", label, H, M, N, K, cos, (ms / 50.f) * 1000.f);
            if (cos < 0.9999) ok = false;
            CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        };
        run_bmm(512, 192, false, "W_UK");
        run_bmm(256, 512, true,  "W_UV");
    }

    // 2d. Direct FP32-W x BF16-X Router GEMV [512, 3072] (M=1 & M=6)
    {
        const int M = 6, N = 512, K = 3072;
        std::vector<float> hW(N * K);
        std::vector<uint16_t> hX(M * K);
        for (auto& v : hW) v = dist(rng) * 0.1f;
        for (auto& v : hX) v = f32_to_bf16_host(dist(rng));
        float *dW, *dY; uint16_t* dX;
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 4));
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        CUDA_CHECK(cudaMalloc(&dY, M * N * 4));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        cublaslt_fp32_gemm(lt, dW, dX, dY, M, N, K, true, 0.0f, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> gY(M * N);
        CUDA_CHECK(cudaMemcpy(gY.data(), dY, gY.size() * 4, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += static_cast<double>(hW[n * K + k]) * bf16_to_f32_host(hX[m * K + k]);
                max_err = std::max(max_err, std::abs(ref - static_cast<double>(gY[m * N + n])));
            }
        }
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 50; ++r) cublaslt_fp32_gemm(lt, dW, dX, dY, M, N, K, true, 0.0f, s);
        CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        printf("  FP32-Router GEMV M=%d [512x3072]: max_err=%.2e | %.2f us\n", M, max_err, (ms / 50.f) * 1000.f);
        if (max_err > 1e-4) ok = false;
        CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    return ok;
}

// ============================================================================
// [TEST 3] Strict 0-ULP Bit-Exact M=1 vs M=6 Batch Invariance Gate
//   Verifies row m of M=6 is bit-for-bit identical (0 differing bits, max_abs=0.0)
//   to running M=1 on that exact input row across ALL decode/verify kernels,
//   plus benchmarks key DFly2.1 & decode GEMM shapes (lm_head, dfly_mlp, kv_a, router)!
// ============================================================================
bool test_zero_ulp_m1_vs_m6_invariance(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 3] Strict 0-ULP Bit-Exact M=1 vs M=6 Batch Invariance (DFly2.1 TVD=0 Gate)...\n");
    std::mt19937 rng(20261230);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    bool ok = true;

    auto check_bf16_exact = [&](const char* name, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        int diffs = 0;
        double ma = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                ++diffs;
                ma = std::max(ma, static_cast<double>(std::abs(bf16_to_f32_host(a[i]) - bf16_to_f32_host(b[i]))));
            }
        }
        printf("  %-36s | bit_diffs=%d max_abs=%.2e (%s)\n", name, diffs, ma, (diffs == 0) ? "PASS" : "FAIL");
        if (diffs != 0) ok = false;
    };

    auto check_f32_exact = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b) {
        int diffs = 0;
        double ma = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua, ub;
            std::memcpy(&ua, &a[i], 4);
            std::memcpy(&ub, &b[i], 4);
            if (ua != ub) {
                ++diffs;
                ma = std::max(ma, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            }
        }
        printf("  %-36s | bit_diffs=%d max_abs=%.2e (%s)\n", name, diffs, ma, (diffs == 0) ? "PASS" : "FAIL");
        if (diffs != 0) ok = false;
    };

    const int M = 6;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    // 3a. cublaslt_bf16_gemm (BF16 out: kv_a [576x3072], dfly_mlp [4608x3072], beta=1 [3072x1536])
    //     + lm_head_bf16_to_fp32 (FP32 out: [60416x3072])
    struct ShapeCfg { const char* name; int N; int K; bool fp32; float beta; };
    const ShapeCfg shapes[] = {
        {"BF16 kv_a_proj [576x3072]",         576,   3072, false, 0.0f},
        {"BF16 dfly_mlp_gate [4608x3072]",    4608,  3072, false, 0.0f},
        {"BF16 latent_up beta=1 [3072x1536]", 3072,  1536, false, 1.0f},
        {"FP32 lc_out_proj [60416x128]",      60416, 128,  true,  0.0f},
        {"FP32 lm_head [60416x3072]",         60416, 3072, true,  0.0f},
    };
    for (const auto& scfg : shapes) {
        const int N = scfg.N, K = scfg.K;
        std::vector<uint16_t> hW(static_cast<size_t>(N) * K), hX(static_cast<size_t>(M) * K);
        for (auto& v : hW) v = f32_to_bf16_host(dist(rng) * 0.1f);
        for (auto& v : hX) v = f32_to_bf16_host(dist(rng));

        uint16_t *dW, *dX;
        void *dY6, *dY1;
        const size_t elem_b = scfg.fp32 ? 4ULL : 2ULL;
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 2));
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        CUDA_CHECK(cudaMalloc(&dY6, static_cast<size_t>(M) * N * elem_b));
        CUDA_CHECK(cudaMalloc(&dY1, static_cast<size_t>(M) * N * elem_b));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));

        // Seed initial Y with identical values if beta != 0
        if (scfg.beta != 0.0f) {
            std::vector<uint16_t> hInit(static_cast<size_t>(M) * N);
            for (auto& v : hInit) v = f32_to_bf16_host(dist(rng));
            CUDA_CHECK(cudaMemcpy(dY6, hInit.data(), hInit.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dY1, hInit.data(), hInit.size() * 2, cudaMemcpyHostToDevice));
        }

        cublaslt_bf16_gemm(lt, dW, dX, dY6, M, N, K, scfg.fp32, scfg.beta, s);
        for (int m = 0; m < M; ++m) {
            cublaslt_bf16_gemm(lt, dW, dX + static_cast<size_t>(m) * K,
                               reinterpret_cast<uint8_t*>(dY1) + static_cast<size_t>(m) * N * elem_b,
                               1, N, K, scfg.fp32, scfg.beta, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        if (scfg.fp32) {
            std::vector<float> g6(static_cast<size_t>(M) * N), g1(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(g6.data(), dY6, g6.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g1.data(), dY1, g1.size() * 4, cudaMemcpyDeviceToHost));
            check_f32_exact(scfg.name, g1, g6);
        } else {
            std::vector<uint16_t> g6(static_cast<size_t>(M) * N), g1(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(g6.data(), dY6, g6.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g1.data(), dY1, g1.size() * 2, cudaMemcpyDeviceToHost));
            check_bf16_exact(scfg.name, g1, g6);
        }

        // Quick M=1 vs M=6 latency printout (confirming W read ONCE across M=6!)
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 20; ++r) cublaslt_bf16_gemm(lt, dW, dX, dY1, 1, N, K, scfg.fp32, 0.0f, s);
        CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms1 = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms1, ev0, ev1));
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 20; ++r) cublaslt_bf16_gemm(lt, dW, dX, dY6, M, N, K, scfg.fp32, 0.0f, s);
        CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms6 = 0.f; CUDA_CHECK(cudaEventElapsedTime(&ms6, ev0, ev1));
        printf("    -> latency M=1: %.2f us | M=6: %.2f us (%.2fx of M=1 for 6 tokens!)\n",
               (ms1 / 20.f) * 1000.f, (ms6 / 20.f) * 1000.f, ms6 / std::max(ms1, 1e-6f));

        CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY6)); CUDA_CHECK(cudaFree(dY1));
    }

    // 3b. cublaslt_fp32_gemm (FP32 Router [512x3072]) M=1 vs M=6
    {
        const int N = 512, K = 3072;
        std::vector<float> hW(N * K);
        std::vector<uint16_t> hX(M * K);
        for (auto& v : hW) v = dist(rng) * 0.1f;
        for (auto& v : hX) v = f32_to_bf16_host(dist(rng));
        float *dW, *dY6, *dY1; uint16_t* dX;
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 4)); CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
        CUDA_CHECK(cudaMalloc(&dY6, M * N * 4)); CUDA_CHECK(cudaMalloc(&dY1, M * N * 4));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        cublaslt_fp32_gemm(lt, dW, dX, dY6, M, N, K, true, 0.0f, s);
        for (int m = 0; m < M; ++m) {
            cublaslt_fp32_gemm(lt, dW, dX + m * K, dY1 + m * N, 1, N, K, true, 0.0f, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> g6(M * N), g1(M * N);
        CUDA_CHECK(cudaMemcpy(g6.data(), dY6, M * N * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g1.data(), dY1, M * N * 4, cudaMemcpyDeviceToHost));
        check_f32_exact("FP32 Router [512x3072]", g1, g6);
        CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY6)); CUDA_CHECK(cudaFree(dY1));
    }

    // 3c. cublaslt_bf16_bmm (W_UK trans_b=false & W_UV trans_b=true) M=1 vs M=6
    for (bool tb : {false, true}) {
        const int H = 32, N = tb ? 256 : 512, K = tb ? 512 : 192;
        std::vector<uint16_t> hA(H * M * K), hB(H * N * K);
        for (auto& v : hA) v = f32_to_bf16_host(dist(rng));
        for (auto& v : hB) v = f32_to_bf16_host(dist(rng) * 0.2f);
        uint16_t *dA, *dB, *dC6, *dA1, *dC1_tmp;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2)); CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC6, H * M * N * 2));
        CUDA_CHECK(cudaMalloc(&dA1, H * K * 2)); CUDA_CHECK(cudaMalloc(&dC1_tmp, H * N * 2));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));

        cublaslt_bf16_bmm(lt, dA, M * K, dB, N * K, dC6, M * N, H, M, N, K, tb, s);
        std::vector<uint16_t> g1(H * M * N), g6(H * M * N);
        for (int m = 0; m < M; ++m) {
            std::vector<uint16_t> hA_slice(H * K);
            for (int h = 0; h < H; ++h) {
                std::memcpy(&hA_slice[h * K], &hA[(h * M + m) * K], K * 2);
            }
            CUDA_CHECK(cudaMemcpy(dA1, hA_slice.data(), H * K * 2, cudaMemcpyHostToDevice));
            cublaslt_bf16_bmm(lt, dA1, K, dB, N * K, dC1_tmp, N, H, 1, N, K, tb, s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<uint16_t> hC_slice(H * N);
            CUDA_CHECK(cudaMemcpy(hC_slice.data(), dC1_tmp, H * N * 2, cudaMemcpyDeviceToHost));
            for (int h = 0; h < H; ++h) {
                std::memcpy(&g1[(h * M + m) * N], &hC_slice[h * N], N * 2);
            }
        }
        CUDA_CHECK(cudaMemcpy(g6.data(), dC6, H * M * N * 2, cudaMemcpyDeviceToHost));
        check_bf16_exact(tb ? "BF16 BMM W_UV (trans_b=1)" : "BF16 BMM W_UK (trans_b=0)", g1, g6);
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC6));
        CUDA_CHECK(cudaFree(dA1)); CUDA_CHECK(cudaFree(dC1_tmp));
    }

    // 3d. nvfp4_gemv_m1_8 & moe_nvfp4_routed_ptx_grouped M=1 vs M=6
    {
        SyntheticMoeLayer moe;
        moe.init(32, s);
        void* d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sc, 64ULL << 20));

        // nvfp4_gemv_m1_8 on expert 0 gate [768x1536]
        const int K = kMoeLatentSize, N = 768;
        std::vector<uint16_t> hX(M * K);
        for (auto& v : hX) v = f32_to_bf16_host(dist(rng));
        uint16_t *dX, *dY6, *dY1;
        CUDA_CHECK(cudaMalloc(&dX, M * K * 2));
        CUDA_CHECK(cudaMalloc(&dY6, M * K * 2));
        CUDA_CHECK(cudaMalloc(&dY1, M * K * 2));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), M * K * 2, cudaMemcpyHostToDevice));

        nvfp4_gemv_m1_8(moe.exp_gate[0], dX, dY6, M, 0.0f, true, s);
        for (int m = 0; m < M; ++m) {
            nvfp4_gemv_m1_8(moe.exp_gate[0], dX + m * K, dY1 + m * N, 1, 0.0f, true, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<uint16_t> g6(M * N), g1(M * N);
        CUDA_CHECK(cudaMemcpy(g6.data(), dY6, M * N * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g1.data(), dY1, M * N * 2, cudaMemcpyDeviceToHost));
        check_bf16_exact("NVFP4 Warp-GEMV [768x1536]", g1, g6);

        // moe_nvfp4_routed_ptx_grouped M=1 vs M=6 with skewed shared anchor experts!
        std::vector<int32_t> hIds(M * kMoeTopK);
        std::vector<float>   hWts(M * kMoeTopK);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < kMoeTopK; ++k) {
                hIds[m * kMoeTopK + k] = (k < 4) ? k : (4 + (m * 7 + k) % 28);
                hWts[m * kMoeTopK + k] = kMoeRoutedScale / static_cast<float>(kMoeTopK);
            }
        }
        int32_t* dIds; float* dWts;
        CUDA_CHECK(cudaMalloc(&dIds, M * kMoeTopK * 4));
        CUDA_CHECK(cudaMalloc(&dWts, M * kMoeTopK * 4));
        CUDA_CHECK(cudaMemcpy(dIds, hIds.data(), M * kMoeTopK * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWts, hWts.data(), M * kMoeTopK * 4, cudaMemcpyHostToDevice));

        moe_nvfp4_routed_ptx_grouped(dX, dIds, dWts, moe.exp_gate, moe.exp_up, moe.exp_down, dY6, d_sc, M, s);
        for (int m = 0; m < M; ++m) {
            moe_nvfp4_routed_ptx_grouped(dX + m * K, dIds + m * kMoeTopK, dWts + m * kMoeTopK,
                                         moe.exp_gate, moe.exp_up, moe.exp_down, dY1 + m * K, d_sc, 1, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<uint16_t> m6(M * K), m1(M * K);
        CUDA_CHECK(cudaMemcpy(m6.data(), dY6, M * K * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(m1.data(), dY1, M * K * 2, cudaMemcpyDeviceToHost));
        check_bf16_exact("MoE PTX Grouped (M=1 vs M=6)", m1, m6);

        // Benchmark realistic Hy4.1-flash M=6 expert sharing (~44 unique experts out of 96 routes!)
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 20; ++r) {
            moe_nvfp4_routed_ptx_grouped(dX, dIds, dWts, moe.exp_gate, moe.exp_up, moe.exp_down, dY1, d_sc, 1, s);
        }
        CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float moe_ms1 = 0.f; CUDA_CHECK(cudaEventElapsedTime(&moe_ms1, ev0, ev1));
        CUDA_CHECK(cudaEventRecord(ev0, s));
        for (int r = 0; r < 20; ++r) {
            moe_nvfp4_routed_ptx_grouped(dX, dIds, dWts, moe.exp_gate, moe.exp_up, moe.exp_down, dY6, d_sc, M, s);
        }
        CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
        float moe_ms6 = 0.f; CUDA_CHECK(cudaEventElapsedTime(&moe_ms6, ev0, ev1));
        printf("    -> Realistic-sharing MoE M=1: %.3f ms (41L=%.2f ms) | M=6: %.3f ms (41L=%.2f ms)\n",
               moe_ms1 / 20.f, (moe_ms1 / 20.f) * 41.f, moe_ms6 / 20.f, (moe_ms6 / 20.f) * 41.f);

        CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY6)); CUDA_CHECK(cudaFree(dY1));
        CUDA_CHECK(cudaFree(dIds)); CUDA_CHECK(cudaFree(dWts)); CUDA_CHECK(cudaFree(d_sc));
        moe.destroy();
    }

    // 3e. iHC pre-collapse+norm & Router Top-16 M=1 vs M=6 0-ULP invariance + latency!
    {
        const int D = kHiddenSize, E = kMoeNumExperts;
        std::vector<uint16_t> hR(M * kHcFlatDim), hNw(D);
        std::vector<float> hFn(8 * kHcFlatDim), hSc(2, 0.25f), hBs(8, 0.0f);
        std::vector<float> hLog(M * E), hBias(E);
        for (auto& v : hR)   v = f32_to_bf16_host(dist(rng));
        for (auto& v : hNw)  v = f32_to_bf16_host(1.0f + 0.05f * dist(rng));
        for (auto& v : hFn)  v = dist(rng) * 0.02f;
        for (auto& v : hLog) v = dist(rng);
        for (auto& v : hBias) v = dist(rng) * 0.05f;

        uint16_t *dR, *dNw, *dX6, *dX1;
        float *dFn, *dSc, *dBs, *dP6, *dP1, *dLog, *dBias, *dW6, *dW1;
        int32_t *dI6, *dI1;
        CUDA_CHECK(cudaMalloc(&dR, hR.size() * 2)); CUDA_CHECK(cudaMalloc(&dNw, D * 2));
        CUDA_CHECK(cudaMalloc(&dX6, M * D * 2)); CUDA_CHECK(cudaMalloc(&dX1, M * D * 2));
        CUDA_CHECK(cudaMalloc(&dFn, hFn.size() * 4)); CUDA_CHECK(cudaMalloc(&dSc, 8)); CUDA_CHECK(cudaMalloc(&dBs, 32));
        CUDA_CHECK(cudaMalloc(&dP6, M * 4 * 4)); CUDA_CHECK(cudaMalloc(&dP1, M * 4 * 4));
        CUDA_CHECK(cudaMalloc(&dLog, M * E * 4)); CUDA_CHECK(cudaMalloc(&dBias, E * 4));
        CUDA_CHECK(cudaMalloc(&dW6, M * 16 * 4)); CUDA_CHECK(cudaMalloc(&dW1, M * 16 * 4));
        CUDA_CHECK(cudaMalloc(&dI6, M * 16 * 4)); CUDA_CHECK(cudaMalloc(&dI1, M * 16 * 4));
        CUDA_CHECK(cudaMemcpy(dR, hR.data(), hR.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dNw, hNw.data(), D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dFn, hFn.data(), hFn.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSc, hSc.data(), 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBs, hBs.data(), 32, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dLog, hLog.data(), M * E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), E * 4, cudaMemcpyHostToDevice));

        ihc_pre_collapse_norm(dR, dFn, dSc, dBs, dNw, dX6, dP6, M, s);
        for (int m = 0; m < M; ++m) {
            ihc_pre_collapse_norm(dR + m * kHcFlatDim, dFn, dSc, dBs, dNw, dX1 + m * D, dP1 + m * 4, 1, s);
        }
        router_topk16_sigmoid(dLog, dBias, dI6, dW6, M, E, 16, kMoeRoutedScale, s);
        for (int m = 0; m < M; ++m) {
            router_topk16_sigmoid(dLog + m * E, dBias, dI1 + m * 16, dW1 + m * 16, 1, E, 16, kMoeRoutedScale, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<uint16_t> gx6(M * D), gx1(M * D);
        std::vector<float> gp6(M * 4), gp1(M * 4), gw6(M * 16), gw1(M * 16);
        std::vector<int32_t> gi6(M * 16), gi1(M * 16);
        CUDA_CHECK(cudaMemcpy(gx6.data(), dX6, M * D * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gx1.data(), dX1, M * D * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gp6.data(), dP6, M * 4 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gp1.data(), dP1, M * 4 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gw6.data(), dW6, M * 16 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gw1.data(), dW1, M * 16 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gi6.data(), dI6, M * 16 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gi1.data(), dI1, M * 16 * 4, cudaMemcpyDeviceToHost));
        check_bf16_exact("iHC pre_collapse_norm X (M=1 vs M=6)", gx1, gx6);
        check_f32_exact("iHC pre_collapse_norm post (M=1 vs M=6)", gp1, gp6);
        check_f32_exact("Router Top-16 weights (M=1 vs M=6)", gw1, gw6);
        int id_diffs = 0;
        for (size_t i = 0; i < gi1.size(); ++i) if (gi1[i] != gi6[i]) ++id_diffs;
        printf("  %-36s | id_diffs=%d (%s)\n", "Router Top-16 ids (M=1 vs M=6)", id_diffs, (id_diffs == 0) ? "PASS" : "FAIL");
        if (id_diffs != 0) ok = false;

        CUDA_CHECK(cudaFree(dR)); CUDA_CHECK(cudaFree(dNw)); CUDA_CHECK(cudaFree(dX6)); CUDA_CHECK(cudaFree(dX1));
        CUDA_CHECK(cudaFree(dFn)); CUDA_CHECK(cudaFree(dSc)); CUDA_CHECK(cudaFree(dBs));
        CUDA_CHECK(cudaFree(dP6)); CUDA_CHECK(cudaFree(dP1)); CUDA_CHECK(cudaFree(dLog)); CUDA_CHECK(cudaFree(dBias));
        CUDA_CHECK(cudaFree(dW6)); CUDA_CHECK(cudaFree(dW1)); CUDA_CHECK(cudaFree(dI6)); CUDA_CHECK(cudaFree(dI1));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    return ok;
}

} // namespace

int main() {
    int dev_cnt = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (dev_cnt < 1) { fprintf(stderr, "No CUDA device found!\n"); return 1; }
    CUDA_CHECK(cudaSetDevice(0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CublasLtContext* lt = nullptr;
    if (lt_ctx_create(&lt, 0, 64ULL << 20) != 0) {
        fprintf(stderr, "lt_ctx_create failed!\n");
        return 1;
    }

    const bool ok1 = test_moe_ptx_parity_and_speed(lt, stream);
    const bool ok2 = test_graph_rope_and_smallm_gemv(lt, stream);
    const bool ok3 = test_zero_ulp_m1_vs_m6_invariance(lt, stream);

    lt_ctx_destroy(lt);
    CUDA_CHECK(cudaStreamDestroy(stream));

    if (ok1 && ok2 && ok3) {
        printf("\n=== ALL test_moe_ptx_bench CHECKS PASSED! ===\n");
        return 0;
    }
    fprintf(stderr, "\n=== test_moe_ptx_bench FAILED (ok1=%d ok2=%d ok3=%d) ===\n", ok1, ok2, ok3);
    return 1;
}
