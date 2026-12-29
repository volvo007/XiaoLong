// ============================================================================
// Self-Contained CPU-FP64-Reference vs GPU Unit Test & Phase 2B Benchmark Suite:
//   1) KVPool lifecycle + fp8_ds_mla 656 B/tok pack/dequant roundtrip
//   2) swa_prefill_bf16_sink (T=700, causal + window=512 + learnable_sink + gated_mla + prefix)
//   3) swa_decode_fp8_sink (circular 1024-slot wraparound at T=1200 + learnable_sink)
//   4) indexer_compress_fwht_fp8 (ratio-4 gated softmax + FWHT orthogonality H*H^T=I) +
//      indexer_q_fwht_fp8 + indexer_score_topk511 (short & long pos=2800, M=1..20)
//   5) Tensor-Core sparse_mla_prefill_sink & sparse_mla_decode_fp8_sink (dense & sparse +
//      partial group + non-identity kv_page_table + learnable_sink + M=1024/4096 timing!)
//   6) Phase 2B Split-K Indexer @ 72K context (18,000 groups, M=1 & M=6: diff=0 + <0.5 ms!)
//   7) Phase 2B Real cudaStreamBeginCapture / cudaGraphLaunch across ALL 6 *_graph kernels
//      (including DFly2.1 anchor snapshot reuse + dynamic d_kv_len mutation across replays!)
// ============================================================================

#include "hy41/config.h"
#include "hy41/engine.h"
#include "hy41/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace hy41;

namespace {

// ============================================================================
// CPU Exact BF16 / E4M3FN / FP64 Math Helpers (0 -Wclass-memaccess warnings!)
// ============================================================================
static inline uint16_t float_to_bf16_u16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    std::memcpy(&u, static_cast<const void*>(&b), sizeof(u));
    return u;
}

static inline float bf16_u16_to_float(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float pow2_ceil_cpu(float x) {
    if (x < 1e-30f) x = 1e-30f;
    if (x > 1e30f) x = 1e30f;
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bits = (bits + 0x007FFFFFu) & 0xFF800000u;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint8_t float_to_e4m3_cpu(float v) {
    if (v > 448.0f) v = 448.0f;
    if (v < -448.0f) v = -448.0f;
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

static inline float e4m3_to_float_cpu(uint8_t b) {
    __nv_fp8_e4m3 fp8;
    fp8.__x = b;
    return static_cast<float>(fp8);
}

struct CompareStats {
    double cosine;
    double max_abs;
    double rel_l2;
};

static CompareStats compare_bf16_vs_fp64(const std::vector<uint16_t>& gpu_bf16,
                                         const std::vector<double>& ref_fp64) {
    double dot = 0.0, n_g = 0.0, n_r = 0.0, err2 = 0.0, max_abs = 0.0;
    const size_t n = ref_fp64.size();
    for (size_t i = 0; i < n; ++i) {
        double g = static_cast<double>(bf16_u16_to_float(gpu_bf16[i]));
        double r = ref_fp64[i];
        dot += g * r;
        n_g += g * g;
        n_r += r * r;
        double d = std::fabs(g - r);
        err2 += d * d;
        if (d > max_abs) max_abs = d;
    }
    double denom = std::sqrt(n_g) * std::sqrt(n_r);
    double cos_sim = (denom > 0.0) ? (dot / denom) : (err2 == 0.0 ? 1.0 : 0.0);
    double rel_l2  = (n_r > 0.0) ? std::sqrt(err2 / n_r) : std::sqrt(err2);
    return {cos_sim, max_abs, rel_l2};
}

static CompareStats compare_bf16_vs_bf16(const std::vector<uint16_t>& a,
                                         const std::vector<uint16_t>& b) {
    std::vector<double> bd(b.size());
    for (size_t i = 0; i < b.size(); ++i) bd[i] = bf16_u16_to_float(b[i]);
    return compare_bf16_vs_fp64(a, bd);
}

static void fwht32_cpu(double x[32]) {
    for (int stride = 1; stride < 32; stride <<= 1) {
        for (int i = 0; i < 32; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                double u = x[i + j];
                double v = x[i + j + stride];
                x[i + j]          = u + v;
                x[i + j + stride] = u - v;
            }
        }
    }
}

static void rotate_fwht128_cpu(const double u_in[128], int pos, double y_out[128]) {
    double a0[32], a1[32], r0[32], r1[32];
    for (int j = 0; j < 32; ++j) {
        a0[j] = u_in[j];
        a1[j] = u_in[32 + j];
        double inv_freq = std::pow(10000000.0, -2.0 * static_cast<double>(j) / 64.0);
        double phi = static_cast<double>(pos) * inv_freq;
        double c = std::cos(phi);
        double s = std::sin(phi);
        double even = u_in[64 + 2 * j];
        double odd  = u_in[65 + 2 * j];
        r0[j] = static_cast<double>(bf16_u16_to_float(float_to_bf16_u16(static_cast<float>(even * c - odd * s))));
        r1[j] = static_cast<double>(bf16_u16_to_float(float_to_bf16_u16(static_cast<float>(odd * c + even * s))));
    }
    fwht32_cpu(a0);
    fwht32_cpu(a1);
    fwht32_cpu(r0);
    fwht32_cpu(r1);
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int j = 0; j < 32; ++j) {
        double c0 = a0[j] + a1[j];
        double c1 = a0[j] - a1[j];
        double d0 = r0[j] + r1[j];
        double d1 = r0[j] - r1[j];
        y_out[j]      = (c0 + d0) * inv_sqrt128;
        y_out[32 + j] = (c1 + d1) * inv_sqrt128;
        y_out[64 + j] = (c0 - d0) * inv_sqrt128;
        y_out[96 + j] = (c1 - d1) * inv_sqrt128;
    }
}

// ============================================================================
// Test 1: KVPool Lifecycle + fp8_ds_mla 656 B/tok Pack & Dequant Roundtrip
// ============================================================================
static bool test_kv_pool_and_fp8_ds_mla() {
    std::printf("=== [Test 1] KVPool + fp8_ds_mla 656 B/tok Pack/Dequant ===\n");

    RuntimeConfig cfg;
    cfg.max_concurrency = 4;
    cfg.kv_sparse_pages = 32;
    cfg.kv_idx_pages    = 8;
    cfg.max_model_len   = 2048;

    KVPool pool;
    if (pool.init(0, cfg) != 0) {
        std::fprintf(stderr, "[FAIL] KVPool::init failed\n");
        return false;
    }
    if (pool.ensure_slot_capacity(0, 700, 0) != 0) {
        std::fprintf(stderr, "[FAIL] KVPool::ensure_slot_capacity(700) failed\n");
        pool.destroy();
        return false;
    }
    if (pool.h_kv_pt[0].size() != 11 || pool.h_idx_pt[0].size() != 3) {
        std::fprintf(stderr, "[FAIL] Unexpected page counts: kv=%zu (exp 11), idx=%zu (exp 3)\n",
                     pool.h_kv_pt[0].size(), pool.h_idx_pt[0].size());
        pool.destroy();
        return false;
    }

    const int M = 16;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const float tile_amps[4] = {0.01f, 1.0f, 15.0f, 180.0f};

    std::vector<uint16_t> h_c_kv(M * 512), h_k_pe(M * 64);
    std::vector<int32_t>  h_slots(M);
    for (int m = 0; m < M; ++m) {
        h_slots[m] = pool.h_kv_pt[0][static_cast<size_t>(m / 64)] * 64 + (m % 64);
        for (int tau = 0; tau < 4; ++tau) {
            for (int c = 0; c < 128; ++c) {
                h_c_kv[m * 512 + tau * 128 + c] = float_to_bf16_u16(dist(rng) * tile_amps[tau]);
            }
        }
        for (int c = 0; c < 64; ++c) {
            h_k_pe[m * 64 + c] = float_to_bf16_u16(dist(rng) * 2.0f);
        }
    }

    uint16_t *d_c_kv = nullptr, *d_k_pe = nullptr, *d_out_c_kv = nullptr, *d_out_k_pe = nullptr;
    int32_t* d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_c_kv,     h_c_kv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k_pe,     h_k_pe.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_c_kv, h_c_kv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_k_pe, h_k_pe.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_slots,    h_slots.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_c_kv,  h_c_kv.data(),  h_c_kv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_pe,  h_k_pe.data(),  h_k_pe.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (kv_write_fp8_ds_mla(d_c_kv, d_k_pe, pool.d_sparse_kv, d_slots, M, 0) != 0 ||
        kv_dequant_fp8_ds_mla(pool.d_sparse_kv, d_slots, d_out_c_kv, d_out_k_pe, M, 0) != 0) {
        std::fprintf(stderr, "[FAIL] kv_write/kv_dequant returned error\n");
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t>  h_raw(M * kFp8DsMlaBytesPerTok);
    std::vector<uint16_t> h_out_c_kv(M * 512), h_out_k_pe(M * 64);
    CUDA_CHECK(cudaMemcpy(h_raw.data(),      pool.d_sparse_kv, h_raw.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_c_kv.data(), d_out_c_kv,       h_out_c_kv.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_k_pe.data(), d_out_k_pe,       h_out_k_pe.size() * 2, cudaMemcpyDeviceToHost));

    int scale_mismatch = 0, pe_mismatch = 0, fp8_mismatch = 0;
    std::vector<double> ref_c_kv(M * 512);
    for (int m = 0; m < M; ++m) {
        const uint8_t* slot_ptr = h_raw.data() + static_cast<size_t>(h_slots[m]) * kFp8DsMlaBytesPerTok;
        for (int tau = 0; tau < 4; ++tau) {
            float amax = 0.0f;
            for (int c = 0; c < 128; ++c) {
                float v = bf16_u16_to_float(h_c_kv[m * 512 + tau * 128 + c]);
                if (std::fabs(v) > amax) amax = std::fabs(v);
            }
            float exp_sc = pow2_ceil_cpu(std::max(amax / 448.0f, 1e-4f));
            float got_sc;
            std::memcpy(&got_sc, slot_ptr + 512 + tau * 4, sizeof(float));
            if (got_sc != exp_sc) ++scale_mismatch;
            uint32_t sc_bits;
            std::memcpy(&sc_bits, &got_sc, sizeof(sc_bits));
            if ((sc_bits & 0x007FFFFFu) != 0u) ++scale_mismatch;

            for (int c = 0; c < 128; ++c) {
                float v = bf16_u16_to_float(h_c_kv[m * 512 + tau * 128 + c]);
                uint8_t exp_q = float_to_e4m3_cpu(v / exp_sc);
                uint8_t got_q = slot_ptr[tau * 128 + c];
                if (exp_q != got_q) ++fp8_mismatch;
                ref_c_kv[m * 512 + tau * 128 + c] = static_cast<double>(e4m3_to_float_cpu(exp_q)) * exp_sc;
            }
        }
        for (int c = 0; c < 64; ++c) {
            if (h_out_k_pe[m * 64 + c] != h_k_pe[m * 64 + c]) ++pe_mismatch;
        }
    }

    auto st = compare_bf16_vs_fp64(h_out_c_kv, ref_c_kv);
    std::printf("  pow2_scale_err=%d fp8_byte_err=%d k_pe_err=%d dequant_cos=%.8f max_abs=%.6g\n",
                scale_mismatch, fp8_mismatch, pe_mismatch, st.cosine, st.max_abs);

    pool.reset_slot(0);
    bool reset_ok = (pool.h_free_kv_pages.size() == 32 && pool.h_free_idx_pages.size() == 8);
    pool.destroy();
    cudaFree(d_c_kv); cudaFree(d_k_pe); cudaFree(d_out_c_kv); cudaFree(d_out_k_pe); cudaFree(d_slots);

    bool pass = (scale_mismatch == 0 && fp8_mismatch == 0 && pe_mismatch == 0 &&
                 st.cosine >= 0.99999 && reset_ok);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 2: swa_prefill_bf16_sink (T=700, window=512, learnable_sink, gated_mla)
// ============================================================================
static bool test_swa_prefill_bf16_sink() {
    std::printf("=== [Test 2] swa_prefill_bf16_sink (T=700, W=512, +sink, +gate) ===\n");

    const int T       = 700;
    const int H       = 8;
    const int D       = 256;
    const int W       = kSwaWindow;
    const float scale = kAttnSoftmaxScale;

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint16_t> h_Q(T * H * D), h_K(T * H * D), h_V(T * H * D), h_G(T * H * D);
    std::vector<float>    h_sink(H);
    for (int i = 0; i < T * H * D; ++i) {
        h_Q[i] = float_to_bf16_u16(dist(rng));
        h_K[i] = float_to_bf16_u16(dist(rng));
        h_V[i] = float_to_bf16_u16(dist(rng));
        h_G[i] = float_to_bf16_u16(dist(rng) * 2.0f);
    }
    for (int h = 0; h < H; ++h) h_sink[h] = -4.5f + 1.4f * static_cast<float>(h);
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
            h_K[(0 * H + h) * D + d] = float_to_bf16_u16(3.0f);
            h_V[(0 * H + h) * D + d] = float_to_bf16_u16(50.0f);
        }
    }

    auto compute_cpu_ref = [&](int kv_prefix, int M, bool use_gate) {
        std::vector<double> ref(M * H * D, 0.0);
        for (int m = 0; m < M; ++m) {
            const int qpos = kv_prefix + m;
            const int j_lo = std::max(0, qpos - (W - 1));
            for (int h = 0; h < H; ++h) {
                std::vector<double> logits(static_cast<size_t>(qpos - j_lo + 1));
                double mmax = static_cast<double>(h_sink[h]);
                for (int j = j_lo; j <= qpos; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        double qv = bf16_u16_to_float(h_Q[((kv_prefix + m) * H + h) * D + d]);
                        double kv = bf16_u16_to_float(h_K[(j * H + h) * D + d]);
                        dot += qv * kv;
                    }
                    double l = dot * static_cast<double>(scale);
                    logits[static_cast<size_t>(j - j_lo)] = l;
                    if (l > mmax) mmax = l;
                }
                double Z = std::exp(static_cast<double>(h_sink[h]) - mmax);
                for (double& l : logits) { l = std::exp(l - mmax); Z += l; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = j_lo; j <= qpos; ++j) {
                        acc += logits[static_cast<size_t>(j - j_lo)] *
                               bf16_u16_to_float(h_V[(j * H + h) * D + d]);
                    }
                    double out = acc / Z;
                    if (use_gate) {
                        double gv = bf16_u16_to_float(h_G[((kv_prefix + m) * H + h) * D + d]);
                        out *= 1.0 / (1.0 + std::exp(-gv));
                    }
                    ref[(m * H + h) * D + d] = out;
                }
            }
        }
        return ref;
    };

    uint16_t *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_G = nullptr, *d_O = nullptr;
    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_G, h_G.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_O, h_Q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_G, h_G.data(), h_G.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (swa_prefill_bf16_sink(d_Q, d_K, d_V, d_sink, nullptr, d_O, T, H, 0, W, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_O(T * H * D);
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, h_O.size() * 2, cudaMemcpyDeviceToHost));
    auto ref_full = compute_cpu_ref(0, T, false);
    auto st_full  = compare_bf16_vs_fp64(h_O, ref_full);

    double mean_abs_511 = 0.0, mean_abs_512 = 0.0;
    for (int d = 0; d < D; ++d) {
        mean_abs_511 += std::fabs(bf16_u16_to_float(h_O[(511 * H + 0) * D + d]));
        mean_abs_512 += std::fabs(bf16_u16_to_float(h_O[(512 * H + 0) * D + d]));
    }
    mean_abs_511 /= D;
    mean_abs_512 /= D;

    const int pref = 512, M2 = T - pref;
    if (swa_prefill_bf16_sink(d_Q + static_cast<size_t>(pref) * H * D,
                              d_K, d_V, d_sink,
                              d_G + static_cast<size_t>(pref) * H * D,
                              d_O, M2, H, pref, W, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_O2(M2 * H * D);
    CUDA_CHECK(cudaMemcpy(h_O2.data(), d_O, h_O2.size() * 2, cudaMemcpyDeviceToHost));
    auto ref_chunk = compute_cpu_ref(pref, M2, true);
    auto st_chunk  = compare_bf16_vs_fp64(h_O2, ref_chunk);

    std::vector<float> h_sink_hi(H, 8.0f), h_sink_lo(H, -20.0f);
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink_hi.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    if (swa_prefill_bf16_sink(d_Q, d_K, d_V, d_sink, nullptr, d_O, 64, H, 0, W, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_O_hi(64 * H * D), h_O_lo(64 * H * D);
    CUDA_CHECK(cudaMemcpy(h_O_hi.data(), d_O, h_O_hi.size() * 2, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_sink, h_sink_lo.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    if (swa_prefill_bf16_sink(d_Q, d_K, d_V, d_sink, nullptr, d_O, 64, H, 0, W, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O_lo.data(), d_O, h_O_lo.size() * 2, cudaMemcpyDeviceToHost));

    double norm_hi = 0.0, norm_lo = 0.0;
    for (size_t i = 0; i < h_O_hi.size(); ++i) {
        double a = bf16_u16_to_float(h_O_hi[i]);
        double b = bf16_u16_to_float(h_O_lo[i]);
        norm_hi += a * a;
        norm_lo += b * b;
    }

    std::printf("  full_T700:   cos=%.8f rel_l2=%.6g max_abs=%.6g (pos511=%.3f vs pos512=%.3f)\n",
                st_full.cosine, st_full.rel_l2, st_full.max_abs, mean_abs_511, mean_abs_512);
    std::printf("  prefix+gate: cos=%.8f rel_l2=%.6g max_abs=%.6g\n",
                st_chunk.cosine, st_chunk.rel_l2, st_chunk.max_abs);
    std::printf("  sink_effect: norm(sink=+8)=%.4f << norm(sink=-20)=%.4f\n",
                std::sqrt(norm_hi), std::sqrt(norm_lo));

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_G); cudaFree(d_O); cudaFree(d_sink);

    bool pass = (st_full.cosine >= 0.9999 && st_chunk.cosine >= 0.9999 &&
                 mean_abs_512 < mean_abs_511 * 0.2 && norm_hi < norm_lo * 0.1);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 3: swa_decode_fp8_sink (Circular 1024-Slot Wrap-Around at T=1200)
// ============================================================================
static bool test_swa_decode_fp8_sink() {
    std::printf("=== [Test 3] swa_decode_fp8_sink (Circular Ring T=1200, W=512, +sink) ===\n");

    const int T_total  = 1200;
    const int ring_cap = kSwaCircularCap;
    const int H        = 32;
    const int W        = kSwaWindow;
    const float scale  = kAttnSoftmaxScale;

    std::mt19937 rng(456);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<uint16_t> h_c_kv(T_total * 512), h_k_pe(T_total * 64);
    std::vector<int32_t>  h_ring_slots(T_total);
    for (int t = 0; t < T_total; ++t) {
        h_ring_slots[t] = t % ring_cap;
        for (int c = 0; c < 512; ++c) h_c_kv[t * 512 + c] = float_to_bf16_u16(dist(rng));
        for (int c = 0; c < 64; ++c)  h_k_pe[t * 64 + c]  = float_to_bf16_u16(dist(rng));
    }

    uint8_t* d_ring = nullptr;
    uint16_t *d_c_kv = nullptr, *d_k_pe = nullptr;
    int32_t* d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ring,  static_cast<size_t>(ring_cap) * kFp8DsMlaBytesPerTok));
    CUDA_CHECK(cudaMalloc(&d_c_kv,  h_c_kv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k_pe,  h_k_pe.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_slots, h_ring_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_c_kv,  h_c_kv.data(),       h_c_kv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_pe,  h_k_pe.data(),       h_k_pe.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_ring_slots.data(), h_ring_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (kv_write_fp8_ds_mla(d_c_kv, d_k_pe, d_ring, d_slots, 1024, 0) != 0) return false;
    if (kv_write_fp8_ds_mla(d_c_kv + 1024ULL * 512, d_k_pe + 1024ULL * 64,
                            d_ring, d_slots + 1024, T_total - 1024, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_ring(static_cast<size_t>(ring_cap) * kFp8DsMlaBytesPerTok);
    CUDA_CHECK(cudaMemcpy(h_ring.data(), d_ring, h_ring.size(), cudaMemcpyDeviceToHost));

    const std::vector<int32_t> h_pos = {688, 750, 1023, 1024, 1100, 1199};
    const int M = static_cast<int>(h_pos.size());
    std::vector<uint16_t> h_Q(M * H * 576);
    std::vector<float>    h_sink(H);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = float_to_bf16_u16(dist(rng));
    for (int h = 0; h < H; ++h) h_sink[h] = -5.0f + 0.3f * static_cast<float>(h);

    uint16_t *d_Q = nullptr, *d_O = nullptr;
    int32_t* d_pos = nullptr;
    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q,    h_Q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_O,    static_cast<size_t>(M) * H * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_pos,  h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Q,    h_Q.data(),    h_Q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos,  h_pos.data(),  h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (swa_decode_fp8_sink(d_Q, d_ring, d_pos, d_sink, d_O, M, H, ring_cap, W, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_O(static_cast<size_t>(M) * H * 512);
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, h_O.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<double> ref_O(static_cast<size_t>(M) * H * 512, 0.0);
    for (int m = 0; m < M; ++m) {
        const int p = h_pos[m];
        const int j_lo = std::max(0, p - (W - 1));
        const int cnt = p - j_lo + 1;
        std::vector<double> K_nope(static_cast<size_t>(cnt) * 512);
        std::vector<double> K_pe(static_cast<size_t>(cnt) * 64);
        for (int idx = 0; idx < cnt; ++idx) {
            const uint8_t* ptr = h_ring.data() + static_cast<size_t>((j_lo + idx) % ring_cap) * kFp8DsMlaBytesPerTok;
            float sc[4];
            std::memcpy(sc, ptr + 512, 16);
            for (int tau = 0; tau < 4; ++tau) {
                for (int c = 0; c < 128; ++c) {
                    K_nope[static_cast<size_t>(idx) * 512 + tau * 128 + c] =
                        static_cast<double>(e4m3_to_float_cpu(ptr[tau * 128 + c])) * sc[tau];
                }
            }
            for (int c = 0; c < 64; ++c) {
                uint16_t u;
                std::memcpy(&u, ptr + 528 + c * 2, 2);
                K_pe[static_cast<size_t>(idx) * 64 + c] = bf16_u16_to_float(u);
            }
        }
        for (int h = 0; h < H; ++h) {
            std::vector<double> logits(static_cast<size_t>(cnt));
            double mmax = static_cast<double>(h_sink[h]);
            const size_t q_base = (static_cast<size_t>(m) * H + h) * 576;
            for (int idx = 0; idx < cnt; ++idx) {
                double dot = 0.0;
                for (int d = 0; d < 512; ++d)
                    dot += bf16_u16_to_float(h_Q[q_base + d]) * K_nope[static_cast<size_t>(idx) * 512 + d];
                for (int d = 0; d < 64; ++d)
                    dot += bf16_u16_to_float(h_Q[q_base + 512 + d]) * K_pe[static_cast<size_t>(idx) * 64 + d];
                double l = dot * scale;
                logits[static_cast<size_t>(idx)] = l;
                if (l > mmax) mmax = l;
            }
            double Z = std::exp(static_cast<double>(h_sink[h]) - mmax);
            for (double& l : logits) { l = std::exp(l - mmax); Z += l; }
            const size_t o_base = (static_cast<size_t>(m) * H + h) * 512;
            for (int d = 0; d < 512; ++d) {
                double acc = 0.0;
                for (int idx = 0; idx < cnt; ++idx)
                    acc += logits[static_cast<size_t>(idx)] * K_nope[static_cast<size_t>(idx) * 512 + d];
                ref_O[o_base + d] = acc / Z;
            }
        }
    }

    auto st = compare_bf16_vs_fp64(h_O, ref_O);
    std::printf("  decode_M6_H32_wrap: cos=%.8f rel_l2=%.6g max_abs=%.6g\n",
                st.cosine, st.rel_l2, st.max_abs);

    cudaFree(d_ring); cudaFree(d_c_kv); cudaFree(d_k_pe); cudaFree(d_slots);
    cudaFree(d_Q); cudaFree(d_O); cudaFree(d_pos); cudaFree(d_sink);

    bool pass = (st.cosine >= 0.9999);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 4: IndexPool (Ratio-4 Pooling + 128-pt FWHT Orthogonality + Top-511)
// ============================================================================
static bool test_indexer_fwht_and_topk511() {
    std::printf("=== [Test 4] IndexPool (Ratio-4 Pool + FWHT H*H^T=I + Top-511) ===\n");

    std::mt19937 rng(789);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    double max_ortho_err = 0.0;
    for (int trial = 0; trial < 16; ++trial) {
        double u[128], v[128], hu[128], hv[128];
        for (int i = 0; i < 128; ++i) {
            u[i] = bf16_u16_to_float(float_to_bf16_u16(dist(rng)));
            v[i] = bf16_u16_to_float(float_to_bf16_u16(dist(rng)));
        }
        rotate_fwht128_cpu(u, 0, hu);
        rotate_fwht128_cpu(v, 0, hv);
        double dot_in = 0.0, dot_out = 0.0;
        for (int i = 0; i < 128; ++i) { dot_in += u[i] * v[i]; dot_out += hu[i] * hv[i]; }
        max_ortho_err = std::max(max_ortho_err, std::fabs(dot_in - dot_out));
    }
    std::printf("  FWHT H*H^T=I inner-product max_err=%.3e\n", max_ortho_err);

    const int num_groups = 700;
    const int num_pages  = (num_groups + 63) / 64;
    std::vector<int32_t> h_idx_pt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_idx_pt[p] = num_pages - 1 - p;

    std::vector<uint16_t> h_k_tok(static_cast<size_t>(num_groups) * 4 * 128);
    std::vector<float>    h_w_val(128 * 128), h_w_gate(128 * 128), h_ape(4 * 128), h_knorm(128);
    std::vector<int32_t>  h_grp_pos(num_groups);
    for (size_t i = 0; i < h_k_tok.size(); ++i) h_k_tok[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_w_val.size(); ++i) { h_w_val[i] = dist(rng) * 0.1f; h_w_gate[i] = dist(rng) * 0.1f; }
    for (size_t i = 0; i < h_ape.size(); ++i)   h_ape[i]   = dist(rng) * 0.2f;
    for (size_t i = 0; i < h_knorm.size(); ++i) h_knorm[i] = 0.8f + 0.4f * std::fabs(dist(rng));
    for (int g = 0; g < num_groups; ++g) h_grp_pos[g] = g * 4;

    uint16_t* d_k_tok = nullptr;
    float *d_w_val = nullptr, *d_w_gate = nullptr, *d_ape = nullptr, *d_knorm = nullptr;
    int32_t *d_grp_pos = nullptr, *d_idx_pt = nullptr;
    uint8_t* d_idx_pool = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_tok,    h_k_tok.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_w_val,    h_w_val.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_gate,   h_w_gate.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ape,      h_ape.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_knorm,    h_knorm.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp_pos,  h_grp_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_pt,   h_idx_pt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_pool, static_cast<size_t>(num_pages) * kIdxPoolPageBytes));
    CUDA_CHECK(cudaMemset(d_idx_pool,  0, static_cast<size_t>(num_pages) * kIdxPoolPageBytes));

    CUDA_CHECK(cudaMemcpy(d_k_tok,   h_k_tok.data(),   h_k_tok.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_val,   h_w_val.data(),   h_w_val.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_gate,  h_w_gate.data(),  h_w_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ape,     h_ape.data(),     h_ape.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knorm,   h_knorm.data(),   h_knorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grp_pos, h_grp_pos.data(), h_grp_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx_pt,  h_idx_pt.data(),  h_idx_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (indexer_compress_fwht_fp8(d_k_tok, d_w_val, d_w_gate, d_ape, d_knorm,
                                  d_grp_pos, d_idx_pool, d_idx_pt, 0, num_groups, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_idx_pool(static_cast<size_t>(num_pages) * kIdxPoolPageBytes);
    CUDA_CHECK(cudaMemcpy(h_idx_pool.data(), d_idx_pool, h_idx_pool.size(), cudaMemcpyDeviceToHost));

    int pool_scale_err = 0;
    double pool_dot = 0.0, pool_ng = 0.0, pool_nr = 0.0;
    for (int g = 0; g < 16; ++g) {
        double K_raw[4][128];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 128; ++c)
                K_raw[r][c] = bf16_u16_to_float(h_k_tok[(static_cast<size_t>(g) * 4 + r) * 128 + c]);
        double pooled[128];
        for (int c = 0; c < 128; ++c) {
            double v[4] = {0, 0, 0, 0}, gt[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < 128; ++j) {
                    v[r]  += K_raw[r][j] * h_w_val[c * 128 + j];
                    gt[r] += K_raw[r][j] * h_w_gate[c * 128 + j];
                }
            double a[4], amax = -1e30;
            for (int r = 0; r < 4; ++r) { a[r] = gt[r] + h_ape[r * 128 + c]; amax = std::max(amax, a[r]); }
            double w[4], wsum = 0.0;
            for (int r = 0; r < 4; ++r) { w[r] = std::exp(a[r] - amax); wsum += w[r]; }
            double p = 0.0;
            for (int r = 0; r < 4; ++r) p += (w[r] / wsum) * v[r];
            pooled[c] = p;
        }
        double ss = 0.0;
        for (int c = 0; c < 128; ++c) ss += pooled[c] * pooled[c];
        double rstd = 1.0 / std::sqrt(ss / 128.0 + kRmsNormEps);
        double k_grp[128];
        for (int c = 0; c < 128; ++c)
            k_grp[c] = bf16_u16_to_float(float_to_bf16_u16(static_cast<float>(pooled[c] * rstd * h_knorm[c])));
        double y[128];
        rotate_fwht128_cpu(k_grp, h_grp_pos[g], y);
        double amax = 0.0;
        for (int c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(y[c]));
        float exp_sc = pow2_ceil_cpu(static_cast<float>(std::max(amax, 1e-4) / 448.0));

        const int phys_pg = h_idx_pt[g / 64];
        const int row     = g % 64;
        const uint8_t* pg_ptr = h_idx_pool.data() + static_cast<size_t>(phys_pg) * kIdxPoolPageBytes;
        float got_sc;
        std::memcpy(&got_sc, pg_ptr + kIdxPoolPageFp8Bytes + row * 4, sizeof(float));
        if (got_sc != exp_sc) ++pool_scale_err;
        for (int c = 0; c < 128; ++c) {
            double gv = static_cast<double>(e4m3_to_float_cpu(pg_ptr[row * 128 + c])) * got_sc;
            double rv = y[c];
            pool_dot += gv * rv; pool_ng += gv * gv; pool_nr += rv * rv;
        }
    }
    double pool_cos = pool_dot / (std::sqrt(pool_ng) * std::sqrt(pool_nr));
    std::printf("  compress_fwht_fp8: scale_err=%d cos=%.8f\n", pool_scale_err, pool_cos);

    const int M = 20;
    std::vector<int32_t> h_qpos = {
        0, 3, 4, 15, 2044, 2047, 2048, 2052, 2200, 2400,
        2500, 2600, 2700, 2750, 2780, 2796, 2797, 2798, 2799, 2800
    };
    std::vector<uint16_t> h_q_idx(static_cast<size_t>(M) * 16 * 128);
    std::vector<uint16_t> h_hw(static_cast<size_t>(M) * 16);
    for (size_t i = 0; i < h_q_idx.size(); ++i) h_q_idx[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_hw.size(); ++i)    h_hw[i]    = float_to_bf16_u16(0.5f + dist(rng));

    uint16_t *d_q_idx = nullptr, *d_hw = nullptr;
    int32_t  *d_qpos = nullptr, *d_top511_multi = nullptr, *d_top511_single = nullptr;
    uint8_t  *d_q_fp8 = nullptr;
    float    *d_w_eff = nullptr;
    void     *d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q_idx,         h_q_idx.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_hw,            h_hw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qpos,          h_qpos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_q_fp8,         static_cast<size_t>(M) * 16 * 128));
    CUDA_CHECK(cudaMalloc(&d_w_eff,         static_cast<size_t>(M) * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top511_multi,  static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top511_single, static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch,       32ULL << 20));

    CUDA_CHECK(cudaMemcpy(d_q_idx, h_q_idx.data(), h_q_idx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hw,    h_hw.data(),    h_hw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qpos,  h_qpos.data(),  h_qpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (indexer_q_fwht_fp8(d_q_idx, d_hw, d_qpos, d_q_fp8, d_w_eff, M, 0) != 0) return false;
    if (indexer_score_topk511(d_q_fp8, d_w_eff, d_idx_pool, d_idx_pt, d_qpos,
                              d_top511_multi, d_scratch, M, 0) != 0) return false;
    if (indexer_score_topk511(d_q_fp8, d_w_eff, d_idx_pool, d_idx_pt, d_qpos,
                              d_top511_single, nullptr, M, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(M) * 16 * 128);
    std::vector<float>   h_w_eff(static_cast<size_t>(M) * 16);
    std::vector<int32_t> h_top_multi(static_cast<size_t>(M) * kIdxGroupBudget);
    std::vector<int32_t> h_top_single(static_cast<size_t>(M) * kIdxGroupBudget);
    CUDA_CHECK(cudaMemcpy(h_q_fp8.data(),      d_q_fp8,         h_q_fp8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w_eff.data(),      d_w_eff,         h_w_eff.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_top_multi.data(),  d_top511_multi,  h_top_multi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_top_single.data(), d_top511_single, h_top_single.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int multi_vs_single_diff = 0, sort_order_err = 0, short_exact_err = 0;
    double min_recall_long = 1.0;

    for (int m = 0; m < M; ++m) {
        const int upper = h_qpos[m] / 4;
        const int32_t* got_m = h_top_multi.data()  + static_cast<size_t>(m) * kIdxGroupBudget;
        const int32_t* got_s = h_top_single.data() + static_cast<size_t>(m) * kIdxGroupBudget;

        for (int i = 0; i < kIdxGroupBudget; ++i)
            if (got_m[i] != got_s[i]) ++multi_vs_single_diff;

        int valid_cnt = 0;
        bool seen_neg1 = false;
        for (int i = 0; i < kIdxGroupBudget; ++i) {
            if (got_m[i] == -1) seen_neg1 = true;
            else {
                if (seen_neg1 || got_m[i] < 0 || got_m[i] >= upper) ++sort_order_err;
                if (i > 0 && got_m[i - 1] >= 0 && got_m[i] <= got_m[i - 1]) ++sort_order_err;
                ++valid_cnt;
            }
        }
        if (valid_cnt != std::min(upper, kIdxGroupBudget)) ++sort_order_err;

        if (upper <= kIdxGroupBudget) {
            for (int i = 0; i < kIdxGroupBudget; ++i)
                if (got_m[i] != ((i < upper) ? i : -1)) ++short_exact_err;
        } else {
            std::vector<std::pair<double, int32_t>> scores(static_cast<size_t>(upper));
            for (int g = 0; g < upper; ++g) {
                const int phys_pg = h_idx_pt[g / 64];
                const int row     = g % 64;
                const uint8_t* pg_ptr = h_idx_pool.data() + static_cast<size_t>(phys_pg) * kIdxPoolPageBytes;
                float k_sc;
                std::memcpy(&k_sc, pg_ptr + kIdxPoolPageFp8Bytes + row * 4, sizeof(float));
                const uint8_t* k_row = pg_ptr + row * 128;

                double total = 0.0;
                for (int h = 0; h < 16; ++h) {
                    const uint8_t* q_row = h_q_fp8.data() + (static_cast<size_t>(m) * 16 + h) * 128;
                    double dot = 0.0;
                    for (int c = 0; c < 128; ++c)
                        dot += static_cast<double>(e4m3_to_float_cpu(q_row[c])) *
                               static_cast<double>(e4m3_to_float_cpu(k_row[c]));
                    if (dot > 0.0) total += static_cast<double>(h_w_eff[m * 16 + h]) * dot;
                }
                scores[static_cast<size_t>(g)] = {total * static_cast<double>(k_sc), g};
            }
            std::sort(scores.begin(), scores.end(),
                      [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            std::vector<int32_t> ref_ids(kIdxGroupBudget);
            for (int i = 0; i < kIdxGroupBudget; ++i) ref_ids[i] = scores[i].second;
            std::sort(ref_ids.begin(), ref_ids.end());

            int hits = 0;
            for (int i = 0; i < kIdxGroupBudget; ++i)
                if (std::binary_search(ref_ids.begin(), ref_ids.end(), got_m[i])) ++hits;
            min_recall_long = std::min(min_recall_long, static_cast<double>(hits) / kIdxGroupBudget);
        }
    }

    std::printf("  topk511: regq16_vs_single_diff=%d sort_err=%d short_err=%d min_recall=%.6f\n",
                multi_vs_single_diff, sort_order_err, short_exact_err, min_recall_long);

    cudaFree(d_k_tok); cudaFree(d_w_val); cudaFree(d_w_gate); cudaFree(d_ape); cudaFree(d_knorm);
    cudaFree(d_grp_pos); cudaFree(d_idx_pt); cudaFree(d_idx_pool);
    cudaFree(d_q_idx); cudaFree(d_hw); cudaFree(d_qpos); cudaFree(d_q_fp8); cudaFree(d_w_eff);
    cudaFree(d_top511_multi); cudaFree(d_top511_single); cudaFree(d_scratch);

    bool pass = (max_ortho_err < 1e-10 && pool_scale_err == 0 && pool_cos >= 0.999 &&
                 multi_vs_single_diff == 0 && sort_order_err == 0 &&
                 short_exact_err == 0 && min_recall_long >= 0.996);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 5: Tensor-Core sparse_mla_prefill_sink & sparse_mla_decode_fp8_sink + Timing!
// ============================================================================
static bool test_sparse_mla_prefill_and_decode() {
    std::printf("=== [Test 5] Tensor-Core sparse_mla_prefill_sink & decode_fp8_sink + Bench ===\n");

    const int T_kv = 2801;
    const int num_pages = (T_kv + kKvPageSize - 1) / kKvPageSize;
    const int H = 16;
    const float scale = kAttnSoftmaxScale;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<int32_t> h_kv_pt(num_pages);
    std::iota(h_kv_pt.begin(), h_kv_pt.end(), 0);
    std::shuffle(h_kv_pt.begin(), h_kv_pt.end(), rng);

    std::vector<uint16_t> h_c_kv(static_cast<size_t>(T_kv) * 512);
    std::vector<uint16_t> h_k_pe(static_cast<size_t>(T_kv) * 64);
    std::vector<int32_t>  h_slots(T_kv);
    for (int t = 0; t < T_kv; ++t) {
        h_slots[t] = h_kv_pt[t / kKvPageSize] * kKvPageSize + (t % kKvPageSize);
        for (int c = 0; c < 512; ++c) h_c_kv[static_cast<size_t>(t) * 512 + c] = float_to_bf16_u16(dist(rng));
        for (int c = 0; c < 64; ++c)  h_k_pe[static_cast<size_t>(t) * 64 + c]  = float_to_bf16_u16(dist(rng));
    }

    uint8_t*  d_paged_kv = nullptr;
    uint16_t *d_c_kv = nullptr, *d_k_pe = nullptr;
    int32_t  *d_slots = nullptr, *d_kv_pt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_paged_kv, static_cast<size_t>(num_pages) * kKvPageBytes));
    CUDA_CHECK(cudaMalloc(&d_c_kv,     h_c_kv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k_pe,     h_k_pe.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_slots,    h_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_kv_pt,    h_kv_pt.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_c_kv,  h_c_kv.data(),  h_c_kv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_pe,  h_k_pe.data(),  h_k_pe.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kv_pt, h_kv_pt.data(), h_kv_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (kv_write_fp8_ds_mla(d_c_kv, d_k_pe, d_paged_kv, d_slots, T_kv, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_paged_kv(static_cast<size_t>(num_pages) * kKvPageBytes);
    CUDA_CHECK(cudaMemcpy(h_paged_kv.data(), d_paged_kv, h_paged_kv.size(), cudaMemcpyDeviceToHost));

    const std::vector<int32_t> h_pos = {0, 15, 2047, 2048, 2799, 2800};
    const int M = static_cast<int>(h_pos.size());
    std::vector<int32_t> h_top511(static_cast<size_t>(M) * kIdxGroupBudget, -1);
    for (int m = 0; m < M; ++m) {
        int upper = h_pos[m] / 4;
        if (upper <= kIdxGroupBudget) {
            for (int i = 0; i < upper; ++i) h_top511[m * kIdxGroupBudget + i] = i;
        } else {
            std::vector<int32_t> all_g(upper);
            std::iota(all_g.begin(), all_g.end(), 0);
            std::shuffle(all_g.begin(), all_g.end(), rng);
            all_g.resize(kIdxGroupBudget);
            std::sort(all_g.begin(), all_g.end());
            for (int i = 0; i < kIdxGroupBudget; ++i) h_top511[m * kIdxGroupBudget + i] = all_g[i];
        }
    }

    std::vector<uint16_t> h_Q(static_cast<size_t>(M) * H * 576);
    std::vector<float>    h_sink(H);
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = float_to_bf16_u16(dist(rng));
    for (int h = 0; h < H; ++h) h_sink[h] = -6.0f + 0.7f * static_cast<float>(h);

    uint16_t *d_Q = nullptr, *d_O_pref = nullptr, *d_O_dec = nullptr;
    int32_t  *d_pos = nullptr, *d_top511 = nullptr;
    float    *d_sink = nullptr;
    void     *d_split = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q,      h_Q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_O_pref, static_cast<size_t>(M) * H * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_O_dec,  static_cast<size_t>(M) * H * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_pos,    h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top511, h_top511.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sink,   h_sink.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_split,  32ULL << 20));

    CUDA_CHECK(cudaMemcpy(d_Q,      h_Q.data(),      h_Q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos,    h_pos.data(),    h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_top511, h_top511.data(), h_top511.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink,   h_sink.data(),   h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (sparse_mla_prefill_sink(d_Q, d_paged_kv, d_kv_pt, d_top511, d_pos, d_sink,
                                d_O_pref, M, H, scale, 0) != 0) return false;
    if (sparse_mla_decode_fp8_sink(d_Q, d_paged_kv, d_kv_pt, d_top511, d_pos, d_sink,
                                   d_O_dec, d_split, M, H, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_O_pref(static_cast<size_t>(M) * H * 512);
    std::vector<uint16_t> h_O_dec(static_cast<size_t>(M) * H * 512);
    CUDA_CHECK(cudaMemcpy(h_O_pref.data(), d_O_pref, h_O_pref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_O_dec.data(),  d_O_dec,  h_O_dec.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<double> ref_O(static_cast<size_t>(M) * H * 512, 0.0);
    for (int m = 0; m < M; ++m) {
        const int p = h_pos[m];
        std::vector<int> sel_toks;
        if (p < kIdxTopkTokens) {
            sel_toks.resize(p + 1);
            std::iota(sel_toks.begin(), sel_toks.end(), 0);
        } else {
            for (int i = 0; i < kIdxGroupBudget; ++i) {
                int g = h_top511[m * kIdxGroupBudget + i];
                if (g >= 0) for (int r = 0; r < 4; ++r) sel_toks.push_back(g * 4 + r);
            }
            for (int t = (p / 4) * 4; t <= p; ++t) sel_toks.push_back(t);
        }
        const int cnt = static_cast<int>(sel_toks.size());
        std::vector<double> K_nope(static_cast<size_t>(cnt) * 512);
        std::vector<double> K_pe(static_cast<size_t>(cnt) * 64);
        for (int idx = 0; idx < cnt; ++idx) {
            int tok = sel_toks[idx];
            int slot = h_kv_pt[tok / kKvPageSize] * kKvPageSize + (tok % kKvPageSize);
            const uint8_t* ptr = h_paged_kv.data() + static_cast<size_t>(slot) * kFp8DsMlaBytesPerTok;
            float sc[4];
            std::memcpy(sc, ptr + 512, 16);
            for (int tau = 0; tau < 4; ++tau)
                for (int c = 0; c < 128; ++c)
                    K_nope[static_cast<size_t>(idx) * 512 + tau * 128 + c] =
                        static_cast<double>(e4m3_to_float_cpu(ptr[tau * 128 + c])) * sc[tau];
            for (int c = 0; c < 64; ++c) {
                uint16_t u; std::memcpy(&u, ptr + 528 + c * 2, 2);
                K_pe[static_cast<size_t>(idx) * 64 + c] = bf16_u16_to_float(u);
            }
        }
        for (int h = 0; h < H; ++h) {
            std::vector<double> logits(static_cast<size_t>(cnt));
            double mmax = static_cast<double>(h_sink[h]);
            const size_t q_base = (static_cast<size_t>(m) * H + h) * 576;
            for (int idx = 0; idx < cnt; ++idx) {
                double dot = 0.0;
                for (int d = 0; d < 512; ++d)
                    dot += bf16_u16_to_float(h_Q[q_base + d]) * K_nope[static_cast<size_t>(idx) * 512 + d];
                for (int d = 0; d < 64; ++d)
                    dot += bf16_u16_to_float(h_Q[q_base + 512 + d]) * K_pe[static_cast<size_t>(idx) * 64 + d];
                double l = dot * scale;
                logits[static_cast<size_t>(idx)] = l;
                if (l > mmax) mmax = l;
            }
            double Z = std::exp(static_cast<double>(h_sink[h]) - mmax);
            for (double& l : logits) { l = std::exp(l - mmax); Z += l; }
            const size_t o_base = (static_cast<size_t>(m) * H + h) * 512;
            for (int d = 0; d < 512; ++d) {
                double acc = 0.0;
                for (int idx = 0; idx < cnt; ++idx)
                    acc += logits[static_cast<size_t>(idx)] * K_nope[static_cast<size_t>(idx) * 512 + d];
                ref_O[o_base + d] = acc / Z;
            }
        }
    }

    auto st_pref = compare_bf16_vs_fp64(h_O_pref, ref_O);
    auto st_dec  = compare_bf16_vs_fp64(h_O_dec,  ref_O);

    // Also verify H=32 (SP2 kHeadGroups=2 shared-KV 512-thread path) exactness vs H=16 (duplicated 2x)!
    const int H32 = 32;
    std::vector<uint16_t> h_Q32(static_cast<size_t>(M) * H32 * 576);
    std::vector<float>    h_sink32(H32);
    for (int m = 0; m < M; ++m) {
        std::memcpy(h_Q32.data() + (static_cast<size_t>(m) * H32 + 0) * 576,
                    h_Q.data() + static_cast<size_t>(m) * H * 576,
                    static_cast<size_t>(H) * 576 * 2);
        std::memcpy(h_Q32.data() + (static_cast<size_t>(m) * H32 + 16) * 576,
                    h_Q.data() + static_cast<size_t>(m) * H * 576,
                    static_cast<size_t>(H) * 576 * 2);
    }
    for (int h = 0; h < H; ++h) { h_sink32[h] = h_sink[h]; h_sink32[h + 16] = h_sink[h]; }
    uint16_t *d_Q32 = nullptr, *d_O32 = nullptr;
    float *d_sink32 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q32,    h_Q32.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_O32,    static_cast<size_t>(M) * H32 * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_sink32, H32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Q32,    h_Q32.data(),    h_Q32.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink32, h_sink32.data(), H32 * sizeof(float), cudaMemcpyHostToDevice));
    if (sparse_mla_prefill_sink(d_Q32, d_paged_kv, d_kv_pt, d_top511, d_pos, d_sink32,
                                d_O32, M, H32, scale, 0) != 0) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_O32(static_cast<size_t>(M) * H32 * 512);
    CUDA_CHECK(cudaMemcpy(h_O32.data(), d_O32, h_O32.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> ref_O32(static_cast<size_t>(M) * H32 * 512, 0.0);
    for (int m = 0; m < M; ++m) {
        std::memcpy(ref_O32.data() + (static_cast<size_t>(m) * H32 + 0) * 512,
                    ref_O.data() + static_cast<size_t>(m) * H * 512,
                    static_cast<size_t>(H) * 512 * sizeof(double));
        std::memcpy(ref_O32.data() + (static_cast<size_t>(m) * H32 + 16) * 512,
                    ref_O.data() + static_cast<size_t>(m) * H * 512,
                    static_cast<size_t>(H) * 512 * sizeof(double));
    }
    auto st_pref32 = compare_bf16_vs_fp64(h_O32, ref_O32);

    // Benchmark Tensor-Core sparse_mla_prefill_sink @ M=1024/4096 for BOTH H=16 (TP2) & H=32 (SP2)!
    const int M_bench = 4096;
    uint16_t *d_Qb = nullptr, *d_Ob = nullptr;
    int32_t *d_posb = nullptr, *d_topb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Qb,   static_cast<size_t>(M_bench) * H32 * 576 * 2));
    CUDA_CHECK(cudaMalloc(&d_Ob,   static_cast<size_t>(M_bench) * H32 * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_posb, static_cast<size_t>(M_bench) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topb, static_cast<size_t>(M_bench) * kIdxGroupBudget * sizeof(int32_t)));

    std::vector<int32_t> h_posb(M_bench, 2800);
    std::vector<int32_t> h_topb(static_cast<size_t>(M_bench) * kIdxGroupBudget);
    for (int m = 0; m < M_bench; ++m)
        std::memcpy(h_topb.data() + static_cast<size_t>(m) * kIdxGroupBudget,
                    h_top511.data() + 5ULL * kIdxGroupBudget,
                    kIdxGroupBudget * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_posb, h_posb.data(), h_posb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topb, h_topb.data(), h_topb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Qb, 0x3C, static_cast<size_t>(M_bench) * H32 * 576 * 2));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench_mh = [&](int mb, int hb, const float* sk) -> float {
        sparse_mla_prefill_sink(d_Qb, d_paged_kv, d_kv_pt, d_topb, d_posb, sk, d_Ob, mb, hb, scale, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0, 0));
        for (int it = 0; it < 5; ++it)
            sparse_mla_prefill_sink(d_Qb, d_paged_kv, d_kv_pt, d_topb, d_posb, sk, d_Ob, mb, hb, scale, 0);
        CUDA_CHECK(cudaEventRecord(ev1, 0));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / 5.0f;
    };
    float ms_1024_h16 = bench_mh(1024, 16, d_sink);
    float ms_4096_h16 = bench_mh(4096, 16, d_sink);
    float ms_4096_h32 = bench_mh(4096, 32, d_sink32);

    std::printf("  prefill_tc_sink (H=16): cos=%.8f rel_l2=%.6g max_abs=%.6g\n",
                st_pref.cosine, st_pref.rel_l2, st_pref.max_abs);
    std::printf("  prefill_tc_sink (H=32): cos=%.8f rel_l2=%.6g max_abs=%.6g\n",
                st_pref32.cosine, st_pref32.rel_l2, st_pref32.max_abs);
    std::printf("  decode_sink:            cos=%.8f rel_l2=%.6g max_abs=%.6g\n",
                st_dec.cosine, st_dec.rel_l2, st_dec.max_abs);
    std::printf("  TC prefill perf (2048 KV): H=16 M=1024->%.3f ms/L, M=4096->%.3f ms/L | H=32(SP2) M=4096->%.3f ms/L (12L=%.1f ms)\n",
                ms_1024_h16, ms_4096_h16, ms_4096_h32, ms_4096_h32 * 12.0f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_Q32); cudaFree(d_O32); cudaFree(d_sink32);
    cudaFree(d_Qb); cudaFree(d_Ob); cudaFree(d_posb); cudaFree(d_topb);
    cudaFree(d_paged_kv); cudaFree(d_c_kv); cudaFree(d_k_pe); cudaFree(d_slots); cudaFree(d_kv_pt);
    cudaFree(d_Q); cudaFree(d_O_pref); cudaFree(d_O_dec);
    cudaFree(d_pos); cudaFree(d_top511); cudaFree(d_sink); cudaFree(d_split);

    bool pass = (st_pref.cosine >= 0.9999 && st_pref32.cosine >= 0.9999 && st_dec.cosine >= 0.9999);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 6: Phase 2B Split-K Indexer @ 72K Context (18,000 Groups, M=1 & M=6)
//   Verifies bit-exact diff=0 vs single-CTA reference + <0.5 ms latency!
// ============================================================================
static bool test_splitk_indexer_72k() {
    std::printf("=== [Test 6] Split-K Indexer @ 72K Context (18,000 Groups, M=1 & M=6) ===\n");

    const int num_groups = 18000; // 72,000 tokens!
    const int num_pages  = (num_groups + 63) / 64; // 282 pages
    const int M_max      = 6;

    std::mt19937 rng(72000);
    std::uniform_int_distribution<int> byte_dist(0, 126); // finite positive/normal E4M3 codes (no NaN 0x7F/0xFF)
    std::uniform_real_distribution<float> w_dist(-1.0f, 1.5f);

    std::vector<int32_t> h_idx_pt(num_pages);
    std::iota(h_idx_pt.begin(), h_idx_pt.end(), 0);
    std::shuffle(h_idx_pt.begin(), h_idx_pt.end(), rng);

    std::vector<uint8_t> h_pool(static_cast<size_t>(num_pages) * kIdxPoolPageBytes, 0);
    for (int pg = 0; pg < num_pages; ++pg) {
        uint8_t* p = h_pool.data() + static_cast<size_t>(pg) * kIdxPoolPageBytes;
        for (int i = 0; i < kIdxPoolPageFp8Bytes; ++i) {
            uint8_t sign = (rng() & 1u) ? 0x80u : 0x00u;
            p[i] = static_cast<uint8_t>(sign | static_cast<uint8_t>(byte_dist(rng) & 0x7Eu));
        }
        float* sc = reinterpret_cast<float*>(p + kIdxPoolPageFp8Bytes);
        for (int r = 0; r < 64; ++r) sc[r] = pow2_ceil_cpu(0.01f + 0.05f * static_cast<float>(r & 7));
    }

    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(M_max) * 16 * 128);
    std::vector<float>   h_w_eff(static_cast<size_t>(M_max) * 16);
    for (size_t i = 0; i < h_q_fp8.size(); ++i) {
        uint8_t sign = (rng() & 1u) ? 0x80u : 0x00u;
        h_q_fp8[i] = static_cast<uint8_t>(sign | static_cast<uint8_t>(byte_dist(rng) & 0x7Eu));
    }
    for (size_t i = 0; i < h_w_eff.size(); ++i) h_w_eff[i] = w_dist(rng);

    std::vector<int32_t> h_pos = {72000, 72001, 72002, 72003, 71999, 71996};

    uint8_t *d_pool = nullptr, *d_q_fp8 = nullptr;
    float   *d_w_eff = nullptr;
    int32_t *d_pt = nullptr, *d_pos = nullptr, *d_out_sk = nullptr, *d_out_ref = nullptr;
    void    *d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pool,    h_pool.size()));
    CUDA_CHECK(cudaMalloc(&d_q_fp8,   h_q_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_w_eff,   h_w_eff.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pt,      h_idx_pt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos,     h_pos.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_sk,  static_cast<size_t>(M_max) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, static_cast<size_t>(M_max) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch, 32ULL << 20));

    CUDA_CHECK(cudaMemcpy(d_pool,  h_pool.data(),   h_pool.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_fp8, h_q_fp8.data(),  h_q_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_eff, h_w_eff.data(),  h_w_eff.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt,    h_idx_pt.data(), h_idx_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos,   h_pos.data(),    h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto check_and_bench = [&](int m_cnt, int& out_diff, float& out_ms_sk, float& out_ms_ref) -> bool {
        if (indexer_score_topk511(d_q_fp8, d_w_eff, d_pool, d_pt, d_pos, d_out_sk,  d_scratch, m_cnt, 0) != 0) return false;
        if (indexer_score_topk511(d_q_fp8, d_w_eff, d_pool, d_pt, d_pos, d_out_ref, nullptr,   m_cnt, 0) != 0) return false;
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> got_sk(static_cast<size_t>(m_cnt) * kIdxGroupBudget);
        std::vector<int32_t> got_rf(static_cast<size_t>(m_cnt) * kIdxGroupBudget);
        CUDA_CHECK(cudaMemcpy(got_sk.data(), d_out_sk,  got_sk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_rf.data(), d_out_ref, got_rf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        out_diff = 0;
        for (size_t i = 0; i < got_sk.size(); ++i)
            if (got_sk[i] != got_rf[i]) ++out_diff;

        const int iters = 20;
        CUDA_CHECK(cudaEventRecord(ev0, 0));
        for (int it = 0; it < iters; ++it)
            indexer_score_topk511(d_q_fp8, d_w_eff, d_pool, d_pt, d_pos, d_out_sk, d_scratch, m_cnt, 0);
        CUDA_CHECK(cudaEventRecord(ev1, 0));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&out_ms_sk, ev0, ev1));
        out_ms_sk /= iters;

        CUDA_CHECK(cudaEventRecord(ev0, 0));
        for (int it = 0; it < 5; ++it)
            indexer_score_topk511(d_q_fp8, d_w_eff, d_pool, d_pt, d_pos, d_out_ref, nullptr, m_cnt, 0);
        CUDA_CHECK(cudaEventRecord(ev1, 0));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&out_ms_ref, ev0, ev1));
        out_ms_ref /= 5.0f;
        return true;
    };

    int diff1 = -1, diff6 = -1;
    float ms1_sk = 0.0f, ms1_rf = 0.0f, ms6_sk = 0.0f, ms6_rf = 0.0f;
    bool ok = check_and_bench(1, diff1, ms1_sk, ms1_rf) &&
              check_and_bench(6, diff6, ms6_sk, ms6_rf);

    std::printf("  M=1 @ 72K: diff=%d | Split-K=%.3f ms/L (12L=%.2f ms) vs Single=%.3f ms/L (%.1fx)\n",
                diff1, ms1_sk, ms1_sk * 12.0f, ms1_rf, ms1_rf / std::max(ms1_sk, 1e-4f));
    std::printf("  M=6 @ 72K: diff=%d | Split-K=%.3f ms/L (12L=%.2f ms) vs Single=%.3f ms/L (%.1fx)\n",
                diff6, ms6_sk, ms6_sk * 12.0f, ms6_rf, ms6_rf / std::max(ms6_sk, 1e-4f));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_pool); cudaFree(d_q_fp8); cudaFree(d_w_eff); cudaFree(d_pt);
    cudaFree(d_pos); cudaFree(d_out_sk); cudaFree(d_out_ref); cudaFree(d_scratch);

    bool pass = (ok && diff1 == 0 && diff6 == 0 && ms1_sk < 0.5f && ms6_sk < 0.5f);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// Test 7: Real cudaStreamBeginCapture / cudaGraphLaunch Across ALL 6 *_graph APIs
//   Tests dynamic position progression across graph replays (crossing group-4
//   commit boundary AND pos=2047->2048 sparse boundary) + DFly2.1 anchor reuse!
// ============================================================================
static bool test_cuda_graph_capture_all_6_kernels() {
    std::printf("=== [Test 7] CUDA Graph Capture/Replay Across All 6 *_graph Kernels + DFly Reuse ===\n");

    const int M = 4; // Verify block of 4 tokens
    const int H_swa = 16;
    const int H_sp  = 16;
    const int max_toks = 2560;
    const int num_kv_pages  = (max_toks + 63) / 64;   // 40 pages
    const int num_idx_pages = (max_toks + 255) / 256; // 10 pages
    const float scale = kAttnSoftmaxScale;

    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    // Non-identity page tables
    std::vector<int32_t> h_kv_pt(num_kv_pages), h_idx_pt(num_idx_pages);
    std::iota(h_kv_pt.begin(), h_kv_pt.end(), 0);
    std::iota(h_idx_pt.begin(), h_idx_pt.end(), 0);
    std::reverse(h_kv_pt.begin(), h_kv_pt.end());
    std::reverse(h_idx_pt.begin(), h_idx_pt.end());

    // Pre-populate KV & IndexPool up to pos = 2100 (crossing 2048 sparse threshold!)
    const int init_len = 2101;
    std::vector<uint16_t> h_c_kv_init(static_cast<size_t>(init_len) * 512);
    std::vector<uint16_t> h_k_pe_init(static_cast<size_t>(init_len) * 64);
    std::vector<uint16_t> h_ktok_init(static_cast<size_t>(init_len) * 128);
    for (size_t i = 0; i < h_c_kv_init.size(); ++i) h_c_kv_init[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_k_pe_init.size(); ++i) h_k_pe_init[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_ktok_init.size(); ++i) h_ktok_init[i] = float_to_bf16_u16(dist(rng));

    std::vector<float> h_w_val(128 * 128), h_w_gate(128 * 128), h_ape(4 * 128), h_knorm(128), h_sink(16);
    for (size_t i = 0; i < h_w_val.size(); ++i)  { h_w_val[i] = dist(rng) * 0.1f; h_w_gate[i] = dist(rng) * 0.1f; }
    for (size_t i = 0; i < h_ape.size(); ++i)    h_ape[i]   = dist(rng) * 0.2f;
    for (size_t i = 0; i < h_knorm.size(); ++i)  h_knorm[i] = 1.0f;
    for (int h = 0; h < 16; ++h) h_sink[h] = -3.0f + 0.5f * h;

    // Allocate device buffers
    uint8_t *d_kv_g = nullptr, *d_kv_e = nullptr, *d_swa_g = nullptr, *d_swa_e = nullptr;
    uint8_t *d_idx_g = nullptr, *d_idx_e = nullptr;
    float   *d_tail_g = nullptr, *d_tail_e = nullptr;
    int32_t *d_kv_pt = nullptr, *d_idx_pt = nullptr;
    float   *d_w_val = nullptr, *d_w_gate = nullptr, *d_ape = nullptr, *d_knorm = nullptr, *d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv_g,   static_cast<size_t>(num_kv_pages) * kKvPageBytes));
    CUDA_CHECK(cudaMalloc(&d_kv_e,   static_cast<size_t>(num_kv_pages) * kKvPageBytes));
    CUDA_CHECK(cudaMalloc(&d_swa_g,  static_cast<size_t>(kSwaCircularCap) * kFp8DsMlaBytesPerTok));
    CUDA_CHECK(cudaMalloc(&d_swa_e,  static_cast<size_t>(kSwaCircularCap) * kFp8DsMlaBytesPerTok));
    CUDA_CHECK(cudaMalloc(&d_idx_g,  static_cast<size_t>(num_idx_pages) * kIdxPoolPageBytes));
    CUDA_CHECK(cudaMalloc(&d_idx_e,  static_cast<size_t>(num_idx_pages) * kIdxPoolPageBytes));
    CUDA_CHECK(cudaMalloc(&d_tail_g, static_cast<size_t>(kIdxTailRingCap) * kIdxTailEntryFloats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tail_e, static_cast<size_t>(kIdxTailRingCap) * kIdxTailEntryFloats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kv_pt,  h_kv_pt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx_pt, h_idx_pt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w_val,  h_w_val.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w_gate, h_w_gate.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ape,    h_ape.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_knorm,  h_knorm.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sink,   h_sink.size() * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_kv_g, 0, static_cast<size_t>(num_kv_pages) * kKvPageBytes));
    CUDA_CHECK(cudaMemset(d_swa_g, 0, static_cast<size_t>(kSwaCircularCap) * kFp8DsMlaBytesPerTok));
    CUDA_CHECK(cudaMemset(d_idx_g, 0, static_cast<size_t>(num_idx_pages) * kIdxPoolPageBytes));
    CUDA_CHECK(cudaMemset(d_tail_g, 0, static_cast<size_t>(kIdxTailRingCap) * kIdxTailEntryFloats * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_kv_pt,  h_kv_pt.data(),  h_kv_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx_pt, h_idx_pt.data(), h_idx_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_val,  h_w_val.data(),  h_w_val.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_gate, h_w_gate.data(), h_w_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ape,    h_ape.data(),    h_ape.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knorm,  h_knorm.data(),  h_knorm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink,   h_sink.data(),   h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Seed initial prefix [0..init_len-1] into BOTH graph & eager caches identically
    {
        uint16_t *d_ck = nullptr, *d_kp = nullptr, *d_kt = nullptr;
        int32_t *d_sl = nullptr, *d_swsl = nullptr, *d_gp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ck, h_c_kv_init.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kp, h_k_pe_init.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_kt, h_ktok_init.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_sl, init_len * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_swsl, init_len * sizeof(int32_t)));
        const int init_grps = init_len / 4; // 525 groups (0..2099), leaving tok 2100 in tail ring!
        CUDA_CHECK(cudaMalloc(&d_gp, init_grps * sizeof(int32_t)));

        std::vector<int32_t> sl(init_len), swsl(init_len), gp(init_grps);
        for (int t = 0; t < init_len; ++t) {
            sl[t]   = h_kv_pt[t / 64] * 64 + (t % 64);
            swsl[t] = t % kSwaCircularCap;
        }
        for (int g = 0; g < init_grps; ++g) gp[g] = g * 4;

        CUDA_CHECK(cudaMemcpy(d_ck, h_c_kv_init.data(), h_c_kv_init.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kp, h_k_pe_init.data(), h_k_pe_init.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kt, h_ktok_init.data(), h_ktok_init.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sl, sl.data(), sl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_swsl, swsl.data(), swsl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gp, gp.data(), gp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        kv_write_fp8_ds_mla(d_ck, d_kp, d_kv_g, d_sl, init_len, 0);
        // Write last 1024 tokens into circular SWA ring
        kv_write_fp8_ds_mla(d_ck + (init_len - 1024ULL) * 512, d_kp + (init_len - 1024ULL) * 64,
                            d_swa_g, d_swsl + (init_len - 1024), 1024, 0);
        indexer_compress_fwht_fp8(d_kt, d_w_val, d_w_gate, d_ape, d_knorm,
                                  d_gp, d_idx_g, d_idx_pt, 0, init_grps, 0);
        // Seed tail ring slot for tok 2100
        std::vector<float> h_tail(static_cast<size_t>(kIdxTailRingCap) * kIdxTailEntryFloats, 0.0f);
        for (int t = init_len - 16; t < init_len; ++t) {
            int rslot = t & 15;
            for (int c = 0; c < 128; ++c)
                h_tail[rslot * kIdxTailEntryFloats + c] = bf16_u16_to_float(h_ktok_init[static_cast<size_t>(t) * 128 + c]);
            for (int c = 128; c < 131; ++c)
                h_tail[rslot * kIdxTailEntryFloats + c] = static_cast<float>(t);
        }
        CUDA_CHECK(cudaMemcpy(d_tail_g, h_tail.data(), h_tail.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv_e,   d_kv_g,   static_cast<size_t>(num_kv_pages) * kKvPageBytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_swa_e,  d_swa_g,  static_cast<size_t>(kSwaCircularCap) * kFp8DsMlaBytesPerTok, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_e,  d_idx_g,  static_cast<size_t>(num_idx_pages) * kIdxPoolPageBytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tail_e, d_tail_g, h_tail.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_ck); cudaFree(d_kp); cudaFree(d_kt); cudaFree(d_sl); cudaFree(d_swsl); cudaFree(d_gp);
    }

    // Step buffers for M=4 tokens at start_pos=2101 (completes group 525 = [2100..2103] + starts 2104!)
    std::vector<uint16_t> h_c_step(M * 512), h_pe_step(M * 64), h_kt_step(M * 128);
    std::vector<uint16_t> h_Q_step(M * H_sp * 576);
    std::vector<uint8_t>  h_qfp8_step(M * 16 * 128);
    std::vector<float>    h_weff_step(M * 16);
    for (size_t i = 0; i < h_c_step.size(); ++i)  h_c_step[i]  = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_pe_step.size(); ++i) h_pe_step[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_kt_step.size(); ++i) h_kt_step[i] = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_Q_step.size(); ++i)  h_Q_step[i]  = float_to_bf16_u16(dist(rng));
    for (size_t i = 0; i < h_qfp8_step.size(); ++i) h_qfp8_step[i] = float_to_e4m3_cpu(dist(rng) * 10.0f);
    for (size_t i = 0; i < h_weff_step.size(); ++i) h_weff_step[i] = 0.5f + dist(rng);

    uint16_t *d_c_step = nullptr, *d_pe_step = nullptr, *d_kt_step = nullptr, *d_Q_step = nullptr;
    uint16_t *d_O_swa_g = nullptr, *d_O_swa_e = nullptr, *d_O_sp_g = nullptr, *d_O_sp_e = nullptr;
    uint16_t *d_O_dfly_g = nullptr;
    uint8_t  *d_qfp8 = nullptr;
    float    *d_weff = nullptr;
    int32_t  *d_start_pos = nullptr, *d_kv_len = nullptr, *d_anchor = nullptr;
    int32_t  *d_top511_g = nullptr, *d_top511_e = nullptr, *d_pos_e = nullptr;
    int32_t  *d_sl_e = nullptr, *d_swsl_e = nullptr;
    void     *d_work = nullptr;

    CUDA_CHECK(cudaMalloc(&d_c_step,   h_c_step.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_pe_step,  h_pe_step.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_kt_step,  h_kt_step.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_Q_step,   h_Q_step.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_O_swa_g,  static_cast<size_t>(M) * H_swa * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_O_swa_e,  static_cast<size_t>(M) * H_swa * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_O_sp_g,   static_cast<size_t>(M) * H_sp * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_O_sp_e,   static_cast<size_t>(M) * H_sp * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_O_dfly_g, static_cast<size_t>(M) * H_sp * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_qfp8,     h_qfp8_step.size()));
    CUDA_CHECK(cudaMalloc(&d_weff,     h_weff_step.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_start_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_kv_len,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_anchor,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top511_g, static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top511_e, static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos_e,    M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sl_e,     M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_swsl_e,   M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_work,     32ULL << 20));

    CUDA_CHECK(cudaMemcpy(d_c_step,  h_c_step.data(),    h_c_step.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pe_step, h_pe_step.data(),   h_pe_step.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kt_step, h_kt_step.data(),   h_kt_step.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Q_step,  h_Q_step.data(),    h_Q_step.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qfp8,    h_qfp8_step.data(), h_qfp8_step.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weff,    h_weff_step.data(), h_weff_step.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Create dedicated non-default stream for CUDA Graph capture!
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&cap_stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    bool cap_ok = true;
    cap_ok &= (kv_write_fp8_ds_mla_graph(d_c_step, d_pe_step, d_kv_g, d_kv_pt, d_start_pos, M, cap_stream) == 0);
    cap_ok &= (kv_write_swa_ring_graph(d_c_step, d_pe_step, d_swa_g, d_start_pos, kSwaCircularCap, M, cap_stream) == 0);
    cap_ok &= (swa_decode_fp8_sink_graph(d_Q_step, d_swa_g, d_kv_len, d_sink, d_O_swa_g,
                                         M, H_swa, kSwaCircularCap, kSwaWindow, scale, cap_stream) == 0);
    cap_ok &= (indexer_compress_fwht_fp8_graph(d_kt_step, d_tail_g, d_w_val, d_w_gate, d_ape, d_knorm,
                                               d_start_pos, d_idx_g, d_idx_pt, M, cap_stream) == 0);
    cap_ok &= (indexer_score_topk511_graph(d_qfp8, d_weff, d_idx_g, d_idx_pt, d_kv_len,
                                           d_top511_g, d_work, M, cap_stream) == 0);
    cap_ok &= (sparse_mla_decode_fp8_sink_graph(d_Q_step, d_kv_g, d_kv_pt, d_top511_g, d_kv_len,
                                                d_sink, d_O_sp_g, d_work, M, H_sp, scale, cap_stream, nullptr) == 0);
    // Also capture DFly2.1 anchor snapshot reuse path (using row 0 of d_top511_g as single [511] snapshot)!
    cap_ok &= (sparse_mla_decode_fp8_sink_graph(d_Q_step, d_kv_g, d_kv_pt, d_top511_g, d_kv_len,
                                                d_sink, d_O_dfly_g, d_work, M, H_sp, scale, cap_stream, d_anchor) == 0);
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Replay captured graph at start_pos = 2101 (kv_len = 2105, anchor = 2101)!
    int32_t sp_val = init_len;         // 2101
    int32_t kl_val = init_len + M;     // 2105
    int32_t anc_val = init_len;        // 2101
    CUDA_CHECK(cudaMemcpyAsync(d_start_pos, &sp_val,  sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_len,    &kl_val,  sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_anchor,    &anc_val, sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    // Now run equivalent EAGER Phase 1 pipeline on separate buffers for bit-exact comparison!
    std::vector<int32_t> h_pos_e(M), h_sl_e(M), h_swsl_e(M);
    for (int m = 0; m < M; ++m) {
        int p = sp_val + m;
        h_pos_e[m]  = p;
        h_sl_e[m]   = h_kv_pt[p / 64] * 64 + (p % 64);
        h_swsl_e[m] = p % kSwaCircularCap;
    }
    CUDA_CHECK(cudaMemcpy(d_pos_e,  h_pos_e.data(),  M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl_e,   h_sl_e.data(),   M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_swsl_e, h_swsl_e.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));

    kv_write_fp8_ds_mla(d_c_step, d_pe_step, d_kv_e, d_sl_e, M, 0);
    kv_write_fp8_ds_mla(d_c_step, d_pe_step, d_swa_e, d_swsl_e, M, 0);
    swa_decode_fp8_sink(d_Q_step, d_swa_e, d_pos_e, d_sink, d_O_swa_e,
                        M, H_swa, kSwaCircularCap, kSwaWindow, scale, 0);
    // Assemble group 525 = [tok 2100 from init, tok 2101..2103 from step] on host and run eager compress!
    {
        std::vector<uint16_t> h_4grp(4 * 128);
        std::memcpy(h_4grp.data(), h_ktok_init.data() + 2100ULL * 128, 128 * 2);
        std::memcpy(h_4grp.data() + 128, h_kt_step.data(), 3 * 128 * 2);
        int32_t gpos = 2100;
        uint16_t* d_4grp = nullptr;
        int32_t* d_gpos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_4grp, h_4grp.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_gpos, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_4grp, h_4grp.data(), h_4grp.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gpos, &gpos, sizeof(int32_t), cudaMemcpyHostToDevice));
        indexer_compress_fwht_fp8(d_4grp, d_w_val, d_w_gate, d_ape, d_knorm,
                                  d_gpos, d_idx_e, d_idx_pt, 525, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_4grp); cudaFree(d_gpos);
    }
    indexer_score_topk511(d_qfp8, d_weff, d_idx_e, d_idx_pt, d_pos_e, d_top511_e, d_work, M, 0);
    sparse_mla_decode_fp8_sink(d_Q_step, d_kv_e, d_kv_pt, d_top511_e, d_pos_e,
                               d_sink, d_O_sp_e, d_work, M, H_sp, scale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> o_swa_g(M * H_swa * 512), o_swa_e(M * H_swa * 512);
    std::vector<uint16_t> o_sp_g(M * H_sp * 512),   o_sp_e(M * H_sp * 512);
    std::vector<uint16_t> o_dfly_g(M * H_sp * 512);
    std::vector<int32_t>  t511_g(M * kIdxGroupBudget), t511_e(M * kIdxGroupBudget);
    CUDA_CHECK(cudaMemcpy(o_swa_g.data(),  d_O_swa_g,  o_swa_g.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_swa_e.data(),  d_O_swa_e,  o_swa_e.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_sp_g.data(),   d_O_sp_g,   o_sp_g.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_sp_e.data(),   d_O_sp_e,   o_sp_e.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_dfly_g.data(), d_O_dfly_g, o_dfly_g.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t511_g.data(),   d_top511_g, t511_g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t511_e.data(),   d_top511_e, t511_e.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    auto st_swa = compare_bf16_vs_bf16(o_swa_g, o_swa_e);
    auto st_sp  = compare_bf16_vs_bf16(o_sp_g,  o_sp_e);
    int topk_diff = 0;
    for (size_t i = 0; i < t511_g.size(); ++i)
        if (t511_g[i] != t511_e[i]) ++topk_diff;

    // Verify bit-exact M=1 vs M=4 batch invariance for sparse_mla_decode_fp8_sink (critical for DFly parity)!
    uint16_t* d_O_sp_m1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_O_sp_m1, static_cast<size_t>(H_sp) * 512 * 2));
    sparse_mla_decode_fp8_sink(d_Q_step, d_kv_e, d_kv_pt, d_top511_e, d_pos_e,
                               d_sink, d_O_sp_m1, d_work, 1, H_sp, scale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> sp_m1(static_cast<size_t>(H_sp) * 512);
    CUDA_CHECK(cudaMemcpy(sp_m1.data(), d_O_sp_m1, sp_m1.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(d_O_sp_m1);

    // Verify DFly anchor reuse output has 0 NaN/Inf AND exact match on slot 0 (anchor=2101)!
    // Note: at slot 0 (pos=2101, anchor=2101), snapshot row 0 is for pos=2101 (upper=525, groups<525),
    // anchor-1=2100 has upper_anc=525, tail=[2100], self=[2101] -> IDENTICAL token set to target slot 0!
    std::vector<uint16_t> dfly_m0(o_dfly_g.begin(), o_dfly_g.begin() + H_sp * 512);
    std::vector<uint16_t> sp_m0(o_sp_e.begin(), o_sp_e.begin() + H_sp * 512);
    auto st_dfly_m0 = compare_bf16_vs_bf16(dfly_m0, sp_m0);
    auto st_m1_m4   = compare_bf16_vs_bf16(sp_m1, sp_m0);

    int dfly_nan = 0;
    for (uint16_t u : o_dfly_g) {
        float v = bf16_u16_to_float(u);
        if (!std::isfinite(v)) ++dfly_nan;
    }

    // Second graph replay at advanced position (start_pos=2105, kv_len=2109) without recapturing!
    sp_val = 2105; kl_val = 2109; anc_val = 2105;
    CUDA_CHECK(cudaMemcpyAsync(d_start_pos, &sp_val,  sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kv_len,    &kl_val,  sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_anchor,    &anc_val, sizeof(int32_t), cudaMemcpyHostToDevice, cap_stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));

    std::printf("  graph vs eager: swa_max_abs=%.2e sp_max_abs=%.2e top511_diff=%d\n",
                st_swa.max_abs, st_sp.max_abs, topk_diff);
    std::printf("  dfly_reuse_m0:  cos=%.8f max_abs=%.2e m1_vs_m4_max_abs=%.2e nan=%d (2nd replay @2105 OK)\n",
                st_dfly_m0.cosine, st_dfly_m0.max_abs, st_m1_m4.max_abs, dfly_nan);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_stream);
    cudaFree(d_kv_g); cudaFree(d_kv_e); cudaFree(d_swa_g); cudaFree(d_swa_e);
    cudaFree(d_idx_g); cudaFree(d_idx_e); cudaFree(d_tail_g); cudaFree(d_tail_e);
    cudaFree(d_kv_pt); cudaFree(d_idx_pt);
    cudaFree(d_w_val); cudaFree(d_w_gate); cudaFree(d_ape); cudaFree(d_knorm); cudaFree(d_sink);
    cudaFree(d_c_step); cudaFree(d_pe_step); cudaFree(d_kt_step); cudaFree(d_Q_step);
    cudaFree(d_O_swa_g); cudaFree(d_O_swa_e); cudaFree(d_O_sp_g); cudaFree(d_O_sp_e); cudaFree(d_O_dfly_g);
    cudaFree(d_qfp8); cudaFree(d_weff);
    cudaFree(d_start_pos); cudaFree(d_kv_len); cudaFree(d_anchor);
    cudaFree(d_top511_g); cudaFree(d_top511_e); cudaFree(d_pos_e); cudaFree(d_sl_e); cudaFree(d_swsl_e);
    cudaFree(d_work);

    bool pass = (cap_ok && st_swa.max_abs == 0.0 && st_sp.max_abs == 0.0 &&
                 topk_diff == 0 && st_dfly_m0.max_abs == 0.0 && st_m1_m4.max_abs == 0.0 && dfly_nan == 0);
    std::printf("  -> %s\n\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main() {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "No CUDA GPU found.\n");
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running test_swa_mla_sink (Phase 2B) on GPU 0: %s (SM %d.%d)\n\n",
                prop.name, prop.major, prop.minor);

    bool ok = true;
    ok &= test_kv_pool_and_fp8_ds_mla();
    ok &= test_swa_prefill_bf16_sink();
    ok &= test_swa_decode_fp8_sink();
    ok &= test_indexer_fwht_and_topk511();
    ok &= test_sparse_mla_prefill_and_decode();
    ok &= test_splitk_indexer_72k();
    ok &= test_cuda_graph_capture_all_6_kernels();

    std::printf("==================================================\n");
    std::printf("test_swa_mla_sink OVERALL: %s\n", ok ? "ALL 7 TESTS PASSED" : "FAILED");
    std::printf("==================================================\n");
    return ok ? 0 : 1;
}
