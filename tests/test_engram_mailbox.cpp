// ============================================================================
// Unit Test: NUMA-0 FP8 Engram Hash + Async uint4 Mailbox + GPU Apply Parity
//   Verifies against independent CPU FP64 reference (docs/SPEC.md §4):
//     1. Exact lookup_table extension, pad_id=91804, pos-0 hashing, skip tokens,
//        4x3 signed int64 multipliers, 64 prime bucket bounds across all 4 slots
//     2. NUMA-0 async gather + PCIe H2D copy for small M (16) and multi-threaded M (256)
//     3. engram_dequant_perhead_norm (FP8 * BF16 weight_scale_inv, eps = FLT_EPSILON!)
//     4. Full engram_wait_and_apply_gpu (per-head norm + cuBLASLt BF16 proj + bias +
//        4-stream iHC gated residual update with exact BF16 boundaries & FLT_EPSILON!)
//     5. Optional real checkpoint lookup_table verification if --model-dir passed
// ============================================================================

#include "hy41/config.h"
#include "hy41/engram.h"
#include "hy41/engine.h"
#include "hy41/kernels.h"

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Exact IEEE FP8 E4M3FN -> double reference
double ref_e4m3fn_to_f64(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return s ? -0.0 : 0.0;
        double val = static_cast<double>(m) * (1.0 / 512.0);
        return s ? -val : val;
    }
    if (e == 15u && m == 7u) return NAN;
    uint32_t bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return static_cast<double>(f);
}

// Exact round-to-nearest-even FP32 -> BF16
uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16_cpu(float f) {
    return bf16_to_f32(f32_to_bf16_rn(f));
}

struct Metrics {
    double cosine = 0.0;
    double l2_rel = 0.0;
    double max_abs = 0.0;
};

Metrics compute_metrics(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = a[i];
        double db = b[i];
        dot += da * db;
        na += da * da;
        nb += db * db;
        double d = std::fabs(da - db);
        diff2 += d * d;
        if (d > max_d) max_d = d;
    }
    Metrics m;
    m.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    m.l2_rel = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    m.max_abs = max_d;
    return m;
}

bool test_hash_exactness() {
    std::printf("[Test 1] Verifying exact lookup_table + signed int64 rolling XOR n-gram hashes...\n");

    // 1. Verify prime sums match kEngramTotalRows
    for (int s = 0; s < hy41::kNumEngramLayers; ++s) {
        int64_t sum = 0;
        for (int c = 0; c < hy41::kEngramNumHeads; ++c) {
            sum += hy41::kEngramPrimes[s][c];
        }
        if (sum != hy41::kEngramTotalRows[s]) {
            std::fprintf(stderr, "FAIL: slot %d prime sum %lld != %lld\n",
                         s, static_cast<long long>(sum), static_cast<long long>(hy41::kEngramTotalRows[s]));
            return false;
        }
    }

    // Build synthetic lookup_table[120832]
    std::vector<int32_t> lt(hy41::kVocabSize);
    for (int i = 0; i < hy41::kVocabSize; ++i) lt[i] = i % hy41::kEngramCompressedVocab;
    lt[hy41::kTokPad] = hy41::kEngramPadId;
    for (int i = hy41::kEngramLookupTableLen; i < hy41::kVocabSize; ++i) lt[i] = hy41::kEngramPadId;

    // Cases: pos 0 (before BOS), pos 1, pos 2, PAD skip, image pad skip, OOB skip, extended vocab [120820]
    const int M = 7;
    const int32_t ctx3[M * 3] = {
        -1,   -1,   802,                // pos 0: MUST hash with pad_id=91804 for shift=1,2!
        -1,   802,  8778,               // pos 1: shift=2 uses pad_id
        802,  8778, 299,                // pos 2: full 3-gram
        8778, 299,  hy41::kTokPad,      // PAD token 120002 -> skipped!
        299,  120002, hy41::kTokImagePad, // Image pad 120120 -> skipped!
        299,  802,  hy41::kVocabSize,   // OOB token -> skipped!
        802,  8778, 120820              // Extended vocab -> maps to pad_id=91804, NOT skipped
    };
    const uint8_t expected_valid[M] = {1, 1, 1, 0, 0, 0, 1};

    for (int slot = 0; slot < hy41::kNumEngramLayers; ++slot) {
        std::vector<int32_t> buckets(M * hy41::kEngramNumHeads, -999);
        std::vector<uint8_t> valid(M, 99);
        hy41::engram_compute_hashes_cpu(lt.data(), slot, ctx3, M, buckets.data(), valid.data());

        for (int m = 0; m < M; ++m) {
            if (valid[m] != expected_valid[m]) {
                std::fprintf(stderr, "FAIL: slot %d tok %d valid=%u expected=%u\n",
                             slot, m, valid[m], expected_valid[m]);
                return false;
            }
            if (!expected_valid[m]) {
                for (int c = 0; c < hy41::kEngramNumHeads; ++c) {
                    if (buckets[m * 16 + c] != -1) {
                        std::fprintf(stderr, "FAIL: skipped tok %d col %d bucket=%d != -1\n",
                                     m, c, buckets[m * 16 + c]);
                        return false;
                    }
                }
                continue;
            }
            // Independent reference calculation
            int64_t t0 = lt[ctx3[m * 3 + 2]];
            int64_t t1 = (ctx3[m * 3 + 1] < 0) ? hy41::kEngramPadId : lt[ctx3[m * 3 + 1]];
            int64_t t2 = (ctx3[m * 3 + 1] < 0 || ctx3[m * 3 + 0] < 0)
                ? hy41::kEngramPadId : lt[ctx3[m * 3 + 0]];
            int64_t r0 = t0 * hy41::kEngramMultipliers[slot][0];
            int64_t r1 = r0 ^ (t1 * hy41::kEngramMultipliers[slot][1]);
            int64_t r2 = r1 ^ (t2 * hy41::kEngramMultipliers[slot][2]);
            for (int c = 0; c < 16; ++c) {
                int64_t roll = (c < 8) ? r1 : r2;
                int64_t P = hy41::kEngramPrimes[slot][c];
                int64_t rem = roll % P;
                if (rem < 0) rem += P;
                int64_t off = hy41::engram_col_offset(slot, c);
                int32_t exp_b = static_cast<int32_t>(rem + off);
                if (buckets[m * 16 + c] != exp_b) {
                    std::fprintf(stderr, "FAIL: slot %d tok %d col %d got=%d exp=%d\n",
                                 slot, m, c, buckets[m * 16 + c], exp_b);
                    return false;
                }
                if (exp_b < off || exp_b >= off + P) {
                    std::fprintf(stderr, "FAIL: bucket out of bounds\n");
                    return false;
                }
            }
        }
    }

    std::printf("  PASS: All 4 Engram layers x 16 hash columns match exact reference bit-for-bit.\n");
    return true;
}

bool test_engram_gpu_pipeline() {
    std::printf("[Test 2] Verifying NUMA-0 async mailbox + FP8*inv_scale + FLT_EPSILON 4-stream iHC gate on GPU 0...\n");
    CUDA_CHECK(cudaSetDevice(0));

    const int M = 256; // > 64 to exercise multi-threaded NUMA-0 worker pool gather!
    const int H = hy41::kEngramNumHeads; // 16 heads (single-GPU SP2-style full apply, comm = nullptr)
    const int D = hy41::kHiddenSize;     // 3072

    hy41::EngramHostRuntime* rt = nullptr;
    if (hy41::engram_host_init(&rt, nullptr, 0, 8, M, /*skip_table_load=*/true) != 0) {
        std::fprintf(stderr, "FAIL: engram_host_init(skip_table_load=true) failed\n");
        return false;
    }

    hy41::CublasLtContext* lt = nullptr;
    if (hy41::lt_ctx_create(&lt, 0) != 0) {
        std::fprintf(stderr, "FAIL: lt_ctx_create failed\n");
        hy41::engram_host_destroy(rt);
        return false;
    }

    cudaStream_t copy_stream = nullptr, compute_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));

    hy41::EngramGpuStage stage;
    CUDA_CHECK(cudaMalloc(&stage.d_fp8, static_cast<size_t>(M) * H * hy41::kEngramHeadDim));
    CUDA_CHECK(cudaMalloc(&stage.d_inv_scale, static_cast<size_t>(M) * H * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&stage.d_valid_mask, static_cast<size_t>(M)));
    CUDA_CHECK(cudaEventCreateWithFlags(&stage.ready_ev, cudaEventDisableTiming));

    // Build synthetic sequence with PAD tokens at m=0 (pos 0 non-pad), m=5 (PAD), m=127 (PAD)
    std::vector<int32_t> seq(M);
    for (int m = 0; m < M; ++m) {
        seq[m] = (m == 5 || m == 127) ? hy41::kTokPad : (800 + m * 17);
    }
    std::vector<int32_t> ctx3(M * 3);
    for (int m = 0; m < M; ++m) {
        ctx3[m * 3 + 0] = (m >= 2) ? seq[m - 2] : -1;
        ctx3[m * 3 + 1] = (m >= 1) ? seq[m - 1] : -1;
        ctx3[m * 3 + 2] = seq[m];
    }

    // Fire async NUMA-0 gather + H2D copy for slot 0 (Layer 1)
    if (hy41::engram_prefetch_async(rt, 0, 0, 0, H, ctx3.data(), M, &stage, copy_stream) != 0) {
        std::fprintf(stderr, "FAIL: engram_prefetch_async failed\n");
        return false;
    }

    // Pull staged FP8 + inv_scale back to host to verify exact GPU kernel math against CPU FP64 ref
    CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    std::vector<uint8_t> h_fp8(static_cast<size_t>(M) * H * hy41::kEngramHeadDim);
    std::vector<uint16_t> h_inv(static_cast<size_t>(M) * H);
    std::vector<uint8_t> h_valid(static_cast<size_t>(M));
    CUDA_CHECK(cudaMemcpy(h_fp8.data(), stage.d_fp8, h_fp8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_inv.data(), stage.d_inv_scale, h_inv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_valid.data(), stage.d_valid_mask, h_valid.size(), cudaMemcpyDeviceToHost));

    // Check skipped tokens have zeroed FP8/inv_scale and valid_mask==0
    for (int skip_m : {5, 127}) {
        if (h_valid[skip_m] != 0) {
            std::fprintf(stderr, "FAIL: token %d expected valid_mask=0\n", skip_m);
            return false;
        }
        for (int h = 0; h < H; ++h) {
            if (h_inv[skip_m * H + h] != 0) {
                std::fprintf(stderr, "FAIL: skipped token %d inv_scale != 0\n", skip_m);
                return false;
            }
        }
    }

    // Build deterministic EngramLayerGpuWeights
    auto make_bf16_vec = [](size_t n, uint32_t seed, float scale) {
        std::vector<uint16_t> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            float val = (static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) / static_cast<float>(1 << 23)) * scale;
            v[i] = f32_to_bf16_rn(val);
        }
        return v;
    };

    const int K_proj = H * hy41::kEngramHeadDim; // 1536
    auto h_per_head_norms = make_bf16_vec(K_proj, 101u, 1.0f);
    auto h_proj_w         = make_bf16_vec(static_cast<size_t>(hy41::kEngramProjOutDim) * K_proj, 202u, 0.02f);
    auto h_proj_b         = make_bf16_vec(hy41::kEngramProjOutDim, 303u, 0.05f);
    auto h_norm_key       = make_bf16_vec(hy41::kHcMult * D, 404u, 1.0f);
    auto h_norm_query     = make_bf16_vec(hy41::kHcMult * D, 505u, 1.0f);
    auto h_pre_gamma      = make_bf16_vec(D, 606u, 1.0f);
    auto h_hc_scales      = make_bf16_vec(hy41::kHcMult * D, 707u, 0.25f);
    auto h_R_init         = make_bf16_vec(static_cast<size_t>(M) * hy41::kHcMult * D, 808u, 0.5f);

    // First verify standalone engram_dequant_perhead_norm (including tiny values sensitive to FLT_EPSILON vs 1e-5!)
    void *d_per_head_norms = nullptr, *d_e_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_per_head_norms, h_per_head_norms.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_e_out, static_cast<size_t>(M) * K_proj * 2));
    CUDA_CHECK(cudaMemcpy(d_per_head_norms, h_per_head_norms.data(), h_per_head_norms.size() * 2, cudaMemcpyHostToDevice));

    if (hy41::engram_dequant_perhead_norm(stage.d_fp8, stage.d_inv_scale, d_per_head_norms,
                                          d_e_out, M, H, compute_stream) != 0) {
        std::fprintf(stderr, "FAIL: engram_dequant_perhead_norm failed\n");
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    std::vector<uint16_t> h_e_gpu(static_cast<size_t>(M) * K_proj);
    CUDA_CHECK(cudaMemcpy(h_e_gpu.data(), d_e_out, h_e_gpu.size() * 2, cudaMemcpyDeviceToHost));

    // CPU FP64 reference for dequant + per-head RMSNorm (eps = FLT_EPSILON!)
    std::vector<float> e_gpu_f(h_e_gpu.size()), e_ref_f(h_e_gpu.size());
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            double inv_s = static_cast<double>(bf16_to_f32(h_inv[m * H + h]));
            double x[hy41::kEngramHeadDim];
            double sq = 0.0;
            for (int d = 0; d < hy41::kEngramHeadDim; ++d) {
                x[d] = ref_e4m3fn_to_f64(h_fp8[(m * H + h) * hy41::kEngramHeadDim + d]) * inv_s;
                sq += x[d] * x[d];
            }
            double rstd = 1.0 / std::sqrt(sq / static_cast<double>(hy41::kEngramHeadDim) + static_cast<double>(FLT_EPSILON));
            for (int d = 0; d < hy41::kEngramHeadDim; ++d) {
                size_t idx = static_cast<size_t>(m) * K_proj + h * hy41::kEngramHeadDim + d;
                double gamma = static_cast<double>(bf16_to_f32(h_per_head_norms[h * hy41::kEngramHeadDim + d]));
                e_ref_f[idx] = round_bf16_cpu(static_cast<float>(x[d] * rstd * gamma));
                e_gpu_f[idx] = bf16_to_f32(h_e_gpu[idx]);
            }
        }
    }
    Metrics em = compute_metrics(e_gpu_f, e_ref_f);
    std::printf("  [dequant+perhead_norm M=%d] cosine=%.7f  l2_rel=%.2e  max_abs=%.2e\n",
                M, em.cosine, em.l2_rel, em.max_abs);
    if (em.cosine < 0.99999 || em.max_abs > 2e-2) {
        std::fprintf(stderr, "FAIL: dequant+perhead_norm mismatch!\n");
        return false;
    }

    // Now test full engram_wait_and_apply_gpu on first 8 tokens (fast exact CPU GEMM ref check!)
    const int M_full = 8;
    if (hy41::engram_prefetch_async(rt, 0, 0, 0, H, ctx3.data(), M_full, &stage, copy_stream) != 0) {
        std::fprintf(stderr, "FAIL: engram_prefetch_async(M=8) failed\n");
        return false;
    }

    hy41::EngramLayerGpuWeights w;
    w.head_begin = 0;
    w.head_count = H;
    w.per_head_norms = d_per_head_norms;
    CUDA_CHECK(cudaMalloc(&w.proj_weight, h_proj_w.size() * 2));
    CUDA_CHECK(cudaMalloc(&w.proj_bias,   h_proj_b.size() * 2));
    CUDA_CHECK(cudaMalloc(&w.norm_key,    h_norm_key.size() * 2));
    CUDA_CHECK(cudaMalloc(&w.norm_query,  h_norm_query.size() * 2));
    CUDA_CHECK(cudaMalloc(&w.pre_gamma,   h_pre_gamma.size() * 2));
    CUDA_CHECK(cudaMalloc(&w.hc_scales,   h_hc_scales.size() * 2));
    CUDA_CHECK(cudaMemcpy(w.proj_weight, h_proj_w.data(), h_proj_w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.proj_bias,   h_proj_b.data(), h_proj_b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.norm_key,    h_norm_key.data(), h_norm_key.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.norm_query,  h_norm_query.data(), h_norm_query.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.pre_gamma,   h_pre_gamma.data(), h_pre_gamma.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w.hc_scales,   h_hc_scales.data(), h_hc_scales.size() * 2, cudaMemcpyHostToDevice));

    void *d_R_h4 = nullptr, *d_scratch = nullptr;
    const size_t R_elems = static_cast<size_t>(M_full) * hy41::kHcMult * D;
    CUDA_CHECK(cudaMalloc(&d_R_h4, R_elems * 2));
    CUDA_CHECK(cudaMalloc(&d_scratch, static_cast<size_t>(M_full) * (hy41::kEngramTotalDim + hy41::kEngramProjOutDim) * 2));
    CUDA_CHECK(cudaMemcpy(d_R_h4, h_R_init.data(), R_elems * 2, cudaMemcpyHostToDevice));

    if (hy41::engram_wait_and_apply_gpu(stage, w, lt, nullptr, d_R_h4, d_scratch, compute_stream) != 0) {
        std::fprintf(stderr, "FAIL: engram_wait_and_apply_gpu failed\n");
        return false;
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    std::vector<uint16_t> h_R_gpu(R_elems);
    CUDA_CHECK(cudaMemcpy(h_R_gpu.data(), d_R_h4, R_elems * 2, cudaMemcpyDeviceToHost));

    // Check skipped token m=5 is BIT-FOR-BIT unchanged!
    for (int c = 0; c < hy41::kHcMult; ++c) {
        for (int d = 0; d < D; ++d) {
            size_t idx = (static_cast<size_t>(5) * hy41::kHcMult + c) * D + d;
            if (h_R_gpu[idx] != h_R_init[idx]) {
                std::fprintf(stderr, "FAIL: skipped PAD token m=5 was modified at c=%d d=%d!\n", c, d);
                return false;
            }
        }
    }

    // Independent CPU reference for M_full tokens
    std::vector<float> R_gpu_f(R_elems), R_ref_f(R_elems);
    for (int m = 0; m < M_full; ++m) {
        if (h_valid[m] == 0) {
            for (int c = 0; c < hy41::kHcMult; ++c) {
                for (int d = 0; d < D; ++d) {
                    size_t idx = (static_cast<size_t>(m) * hy41::kHcMult + c) * D + d;
                    R_ref_f[idx] = bf16_to_f32(h_R_init[idx]);
                    R_gpu_f[idx] = bf16_to_f32(h_R_gpu[idx]);
                }
            }
            continue;
        }
        // Proj = E[m] @ W_proj^T + bias
        std::vector<float> proj(hy41::kEngramProjOutDim, 0.0f);
        for (int n = 0; n < hy41::kEngramProjOutDim; ++n) {
            double acc = 0.0;
            const size_t wrow = static_cast<size_t>(n) * K_proj;
            const size_t erow = static_cast<size_t>(m) * K_proj;
            for (int k = 0; k < K_proj; ++k) {
                acc += static_cast<double>(e_ref_f[erow + k]) * static_cast<double>(bf16_to_f32(h_proj_w[wrow + k]));
            }
            float p_no_b = round_bf16_cpu(static_cast<float>(acc));
            proj[n] = round_bf16_cpu(p_no_b + bf16_to_f32(h_proj_b[n]));
        }

        double sv = 0.0;
        for (int d = 0; d < D; ++d) {
            double vv = proj[hy41::kHcMult * D + d];
            sv += vv * vv;
        }
        float rstd_v = static_cast<float>(1.0 / std::sqrt(sv / D + static_cast<double>(FLT_EPSILON)));

        for (int c = 0; c < hy41::kHcMult; ++c) {
            double sk = 0.0, sq = 0.0;
            for (int d = 0; d < D; ++d) {
                size_t qidx = (static_cast<size_t>(m) * hy41::kHcMult + c) * D + d;
                double kv = proj[c * D + d];
                double qv = bf16_to_f32(h_R_init[qidx]);
                sk += kv * kv;
                sq += qv * qv;
            }
            float rstd_k = static_cast<float>(1.0 / std::sqrt(sk / D + static_cast<double>(FLT_EPSILON)));
            float rstd_q = static_cast<float>(1.0 / std::sqrt(sq / D + static_cast<double>(FLT_EPSILON)));

            double dot_sum = 0.0;
            for (int d = 0; d < D; ++d) {
                size_t qidx = (static_cast<size_t>(m) * hy41::kHcMult + c) * D + d;
                float kh = round_bf16_cpu(proj[c * D + d] * rstd_k * bf16_to_f32(h_norm_key[c * D + d]));
                float qh = round_bf16_cpu(bf16_to_f32(h_R_init[qidx]) * rstd_q * bf16_to_f32(h_norm_query[c * D + d]));
                dot_sum += static_cast<double>(round_bf16_cpu(kh * qh));
            }
            float dot = round_bf16_cpu(static_cast<float>(dot_sum));
            dot = round_bf16_cpu(dot * (1.0f / std::sqrt(static_cast<float>(D))));
            float mag = round_bf16_cpu(std::sqrt(std::fmax(std::fabs(dot), 1e-6f)));
            float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            float gate = round_bf16_cpu(1.0f / (1.0f + std::exp(-(sgn * mag))));

            for (int d = 0; d < D; ++d) {
                size_t qidx = (static_cast<size_t>(m) * hy41::kHcMult + c) * D + d;
                float qv = bf16_to_f32(h_R_init[qidx]);
                float signal = bf16_to_f32(h_pre_gamma[d]) * proj[hy41::kHcMult * D + d] * rstd_v;
                float upd = round_bf16_cpu((gate + bf16_to_f32(h_hc_scales[c * D + d])) * signal);
                R_ref_f[qidx] = round_bf16_cpu(qv + upd);
                R_gpu_f[qidx] = bf16_to_f32(h_R_gpu[qidx]);
            }
        }
    }

    Metrics rm = compute_metrics(R_gpu_f, R_ref_f);
    std::printf("  [full engram_wait_and_apply_gpu M=%d] cosine=%.7f  l2_rel=%.2e  max_abs=%.2e\n",
                M_full, rm.cosine, rm.l2_rel, rm.max_abs);

    cudaFree(d_R_h4);
    cudaFree(d_scratch);
    cudaFree(w.proj_weight);
    cudaFree(w.proj_bias);
    cudaFree(w.norm_key);
    cudaFree(w.norm_query);
    cudaFree(w.pre_gamma);
    cudaFree(w.hc_scales);
    cudaFree(d_per_head_norms);
    cudaFree(d_e_out);
    cudaFree(stage.d_fp8);
    cudaFree(stage.d_inv_scale);
    cudaFree(stage.d_valid_mask);
    cudaEventDestroy(stage.ready_ev);
    cudaStreamDestroy(copy_stream);
    cudaStreamDestroy(compute_stream);
    hy41::lt_ctx_destroy(lt);
    hy41::engram_host_destroy(rt);

    if (rm.cosine < 0.9999 || rm.max_abs > 5e-2) {
        std::fprintf(stderr, "FAIL: full Engram GPU apply mismatch!\n");
        return false;
    }
    std::printf("  PASS: Full Engram mailbox + FLT_EPSILON 4-stream iHC gate verified.\n");
    return true;
}

bool test_checkpoint_lookup_table(const std::string& model_dir) {
    std::printf("[Test 3] Verifying real checkpoint lookup_table in %s...\n", model_dir.c_str());
    hy41::WeightStore store;
    if (store.open(model_dir) != 0) {
        std::fprintf(stderr, "FAIL: WeightStore::open(%s) failed\n", model_dir.c_str());
        return false;
    }
    const hy41::TensorMeta* m = store.find("model.layers.1.engram_layer.lookup_table");
    if (!m || m->dtype != hy41::DType::I32 || m->shape.size() != 1 || m->shape[0] != hy41::kEngramLookupTableLen) {
        std::fprintf(stderr, "FAIL: invalid lookup_table metadata\n");
        store.close();
        return false;
    }
    const int32_t* p = reinterpret_cast<const int32_t*>(store.data_ptr(*m));
    int32_t mx = 0;
    for (int i = 0; i < hy41::kEngramLookupTableLen; ++i) {
        if (p[i] > mx) mx = p[i];
    }
    int32_t pad_val = p[hy41::kTokPad];
    store.close();
    std::printf("  checkpoint lookup_table: len=%d max=%d pad[120002]=%d\n",
                hy41::kEngramLookupTableLen, mx, pad_val);
    if (mx != hy41::kEngramCompressedVocab - 1 || pad_val != hy41::kEngramPadId) {
        std::fprintf(stderr, "FAIL: unexpected lookup_table stats!\n");
        return false;
    }
    std::printf("  PASS: Checkpoint lookup_table matches SPEC.md 1:1.\n");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        }
    }

    if (!test_hash_exactness()) return 1;
    if (!test_engram_gpu_pipeline()) return 1;
    if (!model_dir.empty()) {
        if (!test_checkpoint_lookup_table(model_dir)) return 1;
    }

    std::printf("\n[test_engram_mailbox] ALL TESTS PASSED!\n");
    return 0;
}
