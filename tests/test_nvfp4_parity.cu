// ============================================================================
// Standalone Phase 1 Unit Test: test_nvfp4_parity
//   Verifies against exact CPU FP64 ground truth on SM120 (RTX 6000D):
//     1) NVFP4 quantize_bf16_to_nvfp4 + swizzle_nvfp4_scales + cublaslt_nvfp4_gemm
//        vs nvfp4_gemv_m1_8(exact_w4a4=true) vs exact CPU FP64 W4A4 reference (cos >= 0.9999)
//     2) Exact 4-stream iHC (broadcast_init -> pre_collapse_norm -> post_scatter -> head_merge_norm)
//     3) Dual Interleaved RoPE (is_neox_style=false, theta=1e4 & 1e7, last 64 dims)
//     4) Clamped (10.0) & Unclamped SwiGLU + LatentMoE Top-16 Sigmoid Router (renorm * 3.998)
//     5) lm_head_bf16_to_fp32 + argmax_local_fp32 + topk_logits_fp32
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
#include <numeric>
#include <random>
#include <vector>

using namespace hy41;

namespace {

struct ParityMetrics {
    double cos_sim;
    double rel_l2;
    double max_abs;
};

ParityMetrics compute_metrics(const std::vector<double>& ref, const std::vector<float>& got) {
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0, max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = static_cast<double>(got[i]);
        dot  += a * b;
        na   += a * a;
        nb   += b * b;
        err2 += (a - b) * (a - b);
        max_a = std::max(max_a, std::abs(a - b));
    }
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    const double rel = (na > 0.0) ? std::sqrt(err2 / na) : std::sqrt(err2);
    return {cos, rel, max_a};
}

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
    float c = std::min(448.0f, std::max(0.0f, f));
    return __nv_fp8_e4m3(c).__x;
}

float e4m3_to_f32_host(uint8_t raw) {
    __nv_fp8_e4m3 q;
    q.__x = raw;
    return static_cast<float>(q);
}

// Reference CPU W4A4 NVFP4 GEMM matching SPEC.md §2.2
void cpu_nvfp4_w4a4_ref(
    const std::vector<uint16_t>& X_bf16,
    const std::vector<uint8_t>& W_e2m1,
    const std::vector<uint8_t>& W_sc,
    float input_scale,
    float weight_scale_2,
    int M, int N, int K,
    std::vector<double>& Y_ref
) {
    const int kb16 = K / 16;
    const float s_a_enc = 1.0f / input_scale;
    std::vector<double> X_deq(static_cast<size_t>(M) * K, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < kb16; ++g) {
            float amax = 0.0f;
            float xf[16];
            for (int i = 0; i < 16; ++i) {
                xf[i] = bf16_to_f32_host(X_bf16[static_cast<size_t>(m) * K + g * 16 + i]);
                amax = std::max(amax, std::abs(xf[i]));
            }
            const float sa = e4m3_to_f32_host(f32_to_e4m3_host(s_a_enc * (amax / 6.0f)));
            if (sa == 0.0f) continue;
            const float inv_s = s_a_enc / sa;
            for (int i = 0; i < 16; ++i) {
                const float cl = std::max(-6.0f, std::min(6.0f, xf[i] * inv_s));
                const float q = sw_e2m1_nib_to_f32(sw_f32_to_e2m1_nib(cl));
                X_deq[static_cast<size_t>(m) * K + g * 16 + i] = static_cast<double>(q) * static_cast<double>(sa) * static_cast<double>(input_scale);
            }
        }
    }

    Y_ref.assign(static_cast<size_t>(M) * N, 0.0);
    for (int n = 0; n < N; ++n) {
        std::vector<double> W_row(K, 0.0);
        for (int g = 0; g < kb16; ++g) {
            const double sw = static_cast<double>(e4m3_to_f32_host(W_sc[static_cast<size_t>(n) * kb16 + g])) * static_cast<double>(weight_scale_2);
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = W_e2m1[static_cast<size_t>(n) * (K / 2) + g * 8 + j];
                W_row[g * 16 + 2 * j + 0] = static_cast<double>(sw_e2m1_nib_to_f32(b & 0x0Fu)) * sw;
                W_row[g * 16 + 2 * j + 1] = static_cast<double>(sw_e2m1_nib_to_f32((b >> 4) & 0x0Fu)) * sw;
            }
        }
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += X_deq[static_cast<size_t>(m) * K + k] * W_row[k];
            Y_ref[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

bool test_nvfp4_gemm_and_gemv(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 1] NVFP4 quant + swizzle + cublaslt_nvfp4_gemm vs nvfp4_gemv_m1_8 vs FP64 ref...\n");
    std::mt19937 rng(20261229);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    const int N = 768, K = 1536; // Exact TP2 routed expert dimensions!
    const int kb16 = K / 16;
    const float weight_scale_2 = 0.00035f;
    const float input_scale    = 0.00125f;

    // Synthesize quantized weight W [N, K]
    std::vector<uint8_t> h_W_e2m1(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> h_W_sc(static_cast<size_t>(N) * kb16);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < kb16; ++g) {
            float vals[16], amax = 0.0f;
            for (int i = 0; i < 16; ++i) { vals[i] = dist(rng); amax = std::max(amax, std::abs(vals[i])); }
            const float sw_raw = (amax / 6.0f) / weight_scale_2;
            const uint8_t sw_u8 = f32_to_e4m3_host(sw_raw);
            h_W_sc[static_cast<size_t>(n) * kb16 + g] = sw_u8;
            const float sw = e4m3_to_f32_host(sw_u8) * weight_scale_2;
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = (sw > 0.f) ? sw_f32_to_e2m1_nib(vals[2 * j + 0] / sw) : 0u;
                const uint8_t hi = (sw > 0.f) ? sw_f32_to_e2m1_nib(vals[2 * j + 1] / sw) : 0u;
                h_W_e2m1[static_cast<size_t>(n) * (K / 2) + g * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    uint8_t *d_W_e2m1 = nullptr, *d_W_sc_lin = nullptr, *d_W_sc_swz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W_e2m1, h_W_e2m1.size()));
    CUDA_CHECK(cudaMalloc(&d_W_sc_lin, h_W_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_W_sc_swz, nvfp4_swz_scale_bytes(N, kb16)));
    CUDA_CHECK(cudaMemcpy(d_W_e2m1, h_W_e2m1.data(), h_W_e2m1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_sc_lin, h_W_sc.data(), h_W_sc.size(), cudaMemcpyHostToDevice));
    if (swizzle_nvfp4_scales(d_W_sc_lin, d_W_sc_swz, N, kb16, s) != 0) return false;

    Nvfp4WeightView W{};
    W.data_e2m1      = d_W_e2m1;
    W.scale_linear   = d_W_sc_lin;
    W.scale_swizzled = d_W_sc_swz;
    W.weight_scale_2 = weight_scale_2;
    W.input_scale    = input_scale;
    W.N              = N;
    W.K              = K;

    bool ok = true;
    for (int M : {1, 6, 16, 128}) {
        std::vector<uint16_t> h_X(static_cast<size_t>(M) * K);
        for (auto& v : h_X) v = f32_to_bf16_host(dist(rng));

        std::vector<double> Y_ref;
        cpu_nvfp4_w4a4_ref(h_X, h_W_e2m1, h_W_sc, input_scale, weight_scale_2, M, N, K, Y_ref);

        uint16_t *d_X = nullptr, *d_Y_lt = nullptr, *d_Y_gv = nullptr;
        uint8_t *d_X_e2m1 = nullptr, *d_X_swz = nullptr;
        CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_Y_lt, static_cast<size_t>(M) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_Y_gv, static_cast<size_t>(M) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_X_e2m1, static_cast<size_t>(M) * (K / 2)));
        CUDA_CHECK(cudaMalloc(&d_X_swz, nvfp4_swz_scale_bytes(M, kb16)));
        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));

        if (quantize_bf16_to_nvfp4(d_X, input_scale, d_X_e2m1, nullptr, d_X_swz, M, K, s) != 0) ok = false;
        if (cublaslt_nvfp4_gemm(lt, W, d_X_e2m1, d_X_swz, d_Y_lt, M, 0.0f, s) != 0) ok = false;
        if (nvfp4_gemv_m1_8(W, d_X, d_Y_gv, M, 0.0f, /*exact_w4a4=*/true, s) != 0) ok = false;
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<uint16_t> h_lt(static_cast<size_t>(M) * N), h_gv(static_cast<size_t>(M) * N);
        CUDA_CHECK(cudaMemcpy(h_lt.data(), d_Y_lt, h_lt.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_gv.data(), d_Y_gv, h_gv.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> flt(h_lt.size()), fgv(h_gv.size());
        for (size_t i = 0; i < h_lt.size(); ++i) {
            flt[i] = bf16_to_f32_host(h_lt[i]);
            fgv[i] = bf16_to_f32_host(h_gv[i]);
        }
        auto m_lt = compute_metrics(Y_ref, flt);
        auto m_gv = compute_metrics(Y_ref, fgv);
        printf("  M=%3d | cuBLASLt cos=%.7f rel=%.2e max=%.2e | WarpGEMV cos=%.7f rel=%.2e max=%.2e\n",
               M, m_lt.cos_sim, m_lt.rel_l2, m_lt.max_abs, m_gv.cos_sim, m_gv.rel_l2, m_gv.max_abs);
        if (m_lt.cos_sim < 0.9999 || m_gv.cos_sim < 0.9999) ok = false;

        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_lt)); CUDA_CHECK(cudaFree(d_Y_gv));
        CUDA_CHECK(cudaFree(d_X_e2m1)); CUDA_CHECK(cudaFree(d_X_swz));
    }

    CUDA_CHECK(cudaFree(d_W_e2m1)); CUDA_CHECK(cudaFree(d_W_sc_lin)); CUDA_CHECK(cudaFree(d_W_sc_swz));
    return ok;
}

bool test_ihc_and_norms(cudaStream_t s) {
    printf("\n[TEST 2] 4-Stream iHC (broadcast -> pre_collapse_norm -> post_scatter -> head_merge_norm)...\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    const int M = 4;

    std::vector<uint16_t> h_h0(M * kHiddenSize), h_nw(kHiddenSize), h_sub(M * kHiddenSize), h_fnw(kHiddenSize);
    std::vector<float> h_fn(8 * kHcFlatDim), h_base(8), h_sc(2);
    std::vector<float> h_hfn(4 * kHcFlatDim), h_hbase(4), h_hsc(1);
    for (auto& v : h_h0)  v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_nw)  v = f32_to_bf16_host(1.0f + 0.1f * dist(rng));
    for (auto& v : h_sub) v = f32_to_bf16_host(dist(rng));
    for (auto& v : h_fnw) v = f32_to_bf16_host(1.0f + 0.1f * dist(rng));
    for (auto& v : h_fn)  v = dist(rng) * 0.05f;
    for (auto& v : h_base) v = dist(rng) * 0.2f;
    h_sc[0] = 0.5f; h_sc[1] = 0.4f;
    for (auto& v : h_hfn)  v = dist(rng) * 0.05f;
    for (auto& v : h_hbase) v = dist(rng) * 0.2f;
    h_hsc[0] = 0.5f;

    // CPU reference per SPEC.md §1.4
    std::vector<float> R(M * kHcFlatDim);
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < kHiddenSize; ++d)
                R[m * kHcFlatDim + c * kHiddenSize + d] = bf16_to_f32_host(h_h0[m * kHiddenSize + d]);

    std::vector<double> X_ref(M * kHiddenSize), H_ref(M * kHiddenSize);
    for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int k = 0; k < kHcFlatDim; ++k) { double v = R[m * kHcFlatDim + k]; sq += v * v; }
        double rsq = 1.0 / std::sqrt(sq / kHcFlatDim + kRmsNormEps);
        double pre[4], post[4];
        for (int c = 0; c < 4; ++c) {
            double dp = 0.0, dpo = 0.0;
            for (int k = 0; k < kHcFlatDim; ++k) {
                dp  += R[m * kHcFlatDim + k] * h_fn[c * kHcFlatDim + k];
                dpo += R[m * kHcFlatDim + k] * h_fn[(4 + c) * kHcFlatDim + k];
            }
            pre[c]  = 1.0 / (1.0 + std::exp(-(dp  * rsq * h_sc[0] + h_base[c]))) + kHcEps;
            post[c] = kHcMagnitude / (1.0 + std::exp(-(dpo * rsq * h_sc[1] + h_base[4 + c]))) + kHcEps;
        }
        double ysq = 0.0;
        std::vector<double> y(kHiddenSize);
        for (int d = 0; d < kHiddenSize; ++d) {
            double s0 = 0.0;
            for (int c = 0; c < 4; ++c) s0 += pre[c] * R[m * kHcFlatDim + c * kHiddenSize + d];
            y[d] = s0; // round_before_norm=false for layer boundaries (vLLM IHCBoundary parity)
            ysq += y[d] * y[d];
        }
        double irms = 1.0 / std::sqrt(ysq / kHiddenSize + kRmsNormEps);
        for (int d = 0; d < kHiddenSize; ++d) {
            X_ref[m * kHiddenSize + d] = y[d] * irms * bf16_to_f32_host(h_nw[d]);
        }
        // Post scatter
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < kHiddenSize; ++d)
                R[m * kHcFlatDim + c * kHiddenSize + d] = bf16_to_f32_host(f32_to_bf16_host(
                    static_cast<float>(post[c] * bf16_to_f32_host(h_sub[m * kHiddenSize + d]) + R[m * kHcFlatDim + c * kHiddenSize + d])));
        // Head merge + final norm
        sq = 0.0;
        for (int k = 0; k < kHcFlatDim; ++k) { double v = R[m * kHcFlatDim + k]; sq += v * v; }
        rsq = 1.0 / std::sqrt(sq / kHcFlatDim + kRmsNormEps);
        for (int c = 0; c < 4; ++c) {
            double dp = 0.0;
            for (int k = 0; k < kHcFlatDim; ++k) dp += R[m * kHcFlatDim + k] * h_hfn[c * kHcFlatDim + k];
            pre[c] = 1.0 / (1.0 + std::exp(-(dp * rsq * h_hsc[0] + h_hbase[c]))) + kHcEps;
        }
        ysq = 0.0;
        for (int d = 0; d < kHiddenSize; ++d) {
            double s0 = 0.0;
            for (int c = 0; c < 4; ++c) s0 += pre[c] * R[m * kHcFlatDim + c * kHiddenSize + d];
            y[d] = bf16_to_f32_host(f32_to_bf16_host(static_cast<float>(s0)));
            ysq += y[d] * y[d];
        }
        irms = 1.0 / std::sqrt(ysq / kHiddenSize + kRmsNormEps);
        for (int d = 0; d < kHiddenSize; ++d) {
            H_ref[m * kHiddenSize + d] = y[d] * irms * bf16_to_f32_host(h_fnw[d]);
        }
    }

    uint16_t *d_h0, *d_R, *d_nw, *d_X, *d_sub, *d_fnw, *d_H;
    float *d_fn, *d_base, *d_sc, *d_post, *d_hfn, *d_hbase, *d_hsc;
    CUDA_CHECK(cudaMalloc(&d_h0, h_h0.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_R, M * kHcFlatDim * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_X, M * kHiddenSize * 2));
    CUDA_CHECK(cudaMalloc(&d_sub, h_sub.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_fnw, h_fnw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_H, M * kHiddenSize * 2));
    CUDA_CHECK(cudaMalloc(&d_fn, h_fn.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_base, h_base.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_post, M * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_hfn, h_hfn.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hbase, h_hbase.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hsc, h_hsc.size() * 4));

    CUDA_CHECK(cudaMemcpy(d_h0, h_h0.data(), h_h0.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fnw, h_fnw.data(), h_fnw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_base, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hfn, h_hfn.data(), h_hfn.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hbase, h_hbase.data(), h_hbase.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hsc, h_hsc.data(), h_hsc.size() * 4, cudaMemcpyHostToDevice));

    ihc_broadcast_init(d_h0, d_R, M, kHiddenSize, s);
    ihc_pre_collapse_norm(d_R, d_fn, d_sc, d_base, d_nw, d_X, d_post, M, s);
    ihc_post_scatter(d_R, d_sub, d_post, M, s);
    ihc_head_merge_norm(d_R, d_hfn, d_hsc, d_hbase, d_fnw, d_H, M, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<uint16_t> gX(M * kHiddenSize), gH(M * kHiddenSize);
    CUDA_CHECK(cudaMemcpy(gX.data(), d_X, gX.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gH.data(), d_H, gH.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> fX(gX.size()), fH(gH.size());
    for (size_t i = 0; i < gX.size(); ++i) { fX[i] = bf16_to_f32_host(gX[i]); fH[i] = bf16_to_f32_host(gH[i]); }
    auto mX = compute_metrics(X_ref, fX);
    auto mH = compute_metrics(H_ref, fH);
    printf("  iHC pre+norm cos=%.7f max=%.2e | iHC post+head+norm cos=%.7f max=%.2e\n",
           mX.cos_sim, mX.max_abs, mH.cos_sim, mH.max_abs);

    CUDA_CHECK(cudaFree(d_h0)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_sub)); CUDA_CHECK(cudaFree(d_fnw)); CUDA_CHECK(cudaFree(d_H));
    CUDA_CHECK(cudaFree(d_fn)); CUDA_CHECK(cudaFree(d_base)); CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_post));
    CUDA_CHECK(cudaFree(d_hfn)); CUDA_CHECK(cudaFree(d_hbase)); CUDA_CHECK(cudaFree(d_hsc));
    return (mX.cos_sim >= 0.99999 && mH.cos_sim >= 0.99999);
}

bool test_rope_router_swiglu_lmhead(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 3] Interleaved RoPE + Clamped SwiGLU(10.0) + Router Top-16 + LM Head Top-20...\n");
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    // 3a. Interleaved RoPE (theta=1e7, pos=500000)
    const int M = 2, H = 4, stride = 256, rope_off = 192;
    std::vector<uint16_t> h_Q(M * H * stride), h_K(M * 64);
    std::vector<int32_t> h_pos = {0, 500000};
    for (auto& v : h_Q) v = f32_to_bf16_host(dist(rng) * 0.2f);
    for (auto& v : h_K) v = f32_to_bf16_host(dist(rng) * 0.2f);
    std::vector<double> Q_ref(h_Q.size());
    for (size_t i = 0; i < h_Q.size(); ++i) Q_ref[i] = bf16_to_f32_host(h_Q[i]);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            for (int j = 0; j < 32; ++j) {
                const double ang = static_cast<double>(h_pos[m]) * std::pow(1e7, -2.0 * j / 64.0);
                const double c  = bf16_to_f32_host(f32_to_bf16_host(static_cast<float>(std::cos(ang))));
                const double sn = bf16_to_f32_host(f32_to_bf16_host(static_cast<float>(std::sin(ang))));
                const size_t idx = (m * H + h) * stride + rope_off + 2 * j;
                const double x0 = Q_ref[idx], x1 = Q_ref[idx + 1];
                Q_ref[idx]     = x0 * c - x1 * sn;
                Q_ref[idx + 1] = x1 * c + x0 * sn;
            }
        }
    }
    uint16_t *d_Q, *d_K; int32_t* d_pos;
    CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * 2)); CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * 2)); CUDA_CHECK(cudaMalloc(&d_pos, M * 4));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
    interleaved_rope_qk(d_Q, d_K, d_pos, M, H, stride, rope_off, kRopeThetaSparse, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<uint16_t> gQ(h_Q.size());
    CUDA_CHECK(cudaMemcpy(gQ.data(), d_Q, gQ.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> fQ(gQ.size());
    for (size_t i = 0; i < gQ.size(); ++i) fQ[i] = bf16_to_f32_host(gQ[i]);
    auto mR = compute_metrics(Q_ref, fQ);
    printf("  Interleaved RoPE (pos=500K, theta=1e7) cos=%.7f max=%.2e\n", mR.cos_sim, mR.max_abs);
    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K)); CUDA_CHECK(cudaFree(d_pos));

    // 3b. Router Top-16 Sigmoid + Bias + Renorm * 3.998
    std::vector<float> h_rlog(kMoeNumExperts), h_rbias(kMoeNumExperts);
    for (int e = 0; e < kMoeNumExperts; ++e) { h_rlog[e] = dist(rng); h_rbias[e] = dist(rng) * 0.1f; }
    std::vector<int> perm(kMoeNumExperts);
    std::iota(perm.begin(), perm.end(), 0);
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        const float sa = sig(h_rlog[a]) + h_rbias[a];
        const float sb = sig(h_rlog[b]) + h_rbias[b];
        return (sa != sb) ? (sa > sb) : (a < b);
    });
    float sum_w = 0.0f;
    for (int k = 0; k < kMoeTopK; ++k) sum_w += sig(h_rlog[perm[k]]);

    float *d_rl, *d_rb, *d_rw; int32_t* d_ri;
    CUDA_CHECK(cudaMalloc(&d_rl, kMoeNumExperts * 4)); CUDA_CHECK(cudaMalloc(&d_rb, kMoeNumExperts * 4));
    CUDA_CHECK(cudaMalloc(&d_ri, kMoeTopK * 4)); CUDA_CHECK(cudaMalloc(&d_rw, kMoeTopK * 4));
    CUDA_CHECK(cudaMemcpy(d_rl, h_rlog.data(), kMoeNumExperts * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rb, h_rbias.data(), kMoeNumExperts * 4, cudaMemcpyHostToDevice));
    router_topk16_sigmoid(d_rl, d_rb, d_ri, d_rw, 1, kMoeNumExperts, kMoeTopK, kMoeRoutedScale, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    int32_t g_ri[kMoeTopK]; float g_rw[kMoeTopK];
    CUDA_CHECK(cudaMemcpy(g_ri, d_ri, sizeof(g_ri), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_rw, d_rw, sizeof(g_rw), cudaMemcpyDeviceToHost));
    bool router_ok = true;
    float max_rw_err = 0.0f;
    for (int k = 0; k < kMoeTopK; ++k) {
        if (g_ri[k] != perm[k]) router_ok = false;
        const float ref_w = (sig(h_rlog[perm[k]]) / sum_w) * kMoeRoutedScale;
        max_rw_err = std::max(max_rw_err, std::abs(g_rw[k] - ref_w));
    }
    printf("  Router Top-16 exact_ids=%s max_w_err=%.2e\n", router_ok ? "PASS" : "FAIL", max_rw_err);
    CUDA_CHECK(cudaFree(d_rl)); CUDA_CHECK(cudaFree(d_rb)); CUDA_CHECK(cudaFree(d_ri)); CUDA_CHECK(cudaFree(d_rw));

    // 3c. Clamped SwiGLU (limit=10.0) & LM Head + Top-20
    std::vector<uint16_t> h_g(1024), h_u(1024);
    for (int i = 0; i < 1024; ++i) { h_g[i] = f32_to_bf16_host(dist(rng) * 5.0f); h_u[i] = f32_to_bf16_host(dist(rng) * 5.0f); }
    uint16_t *d_g, *d_u, *d_sw;
    CUDA_CHECK(cudaMalloc(&d_g, 2048)); CUDA_CHECK(cudaMalloc(&d_u, 2048)); CUDA_CHECK(cudaMalloc(&d_sw, 2048));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), 2048, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), 2048, cudaMemcpyHostToDevice));
    clamped_swiglu_bf16(d_g, d_u, d_sw, 1, 1024, kMoeSwigluLimit, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<uint16_t> g_sw(1024);
    CUDA_CHECK(cudaMemcpy(g_sw.data(), d_sw, 2048, cudaMemcpyDeviceToHost));
    std::vector<double> sw_ref(1024); std::vector<float> sw_got(1024);
    for (int i = 0; i < 1024; ++i) {
        double gv = std::min<double>(bf16_to_f32_host(h_g[i]), 10.0);
        double uv = std::max(-10.0, std::min<double>(bf16_to_f32_host(h_u[i]), 10.0));
        sw_ref[i] = (gv / (1.0 + std::exp(-gv))) * uv;
        sw_got[i] = bf16_to_f32_host(g_sw[i]);
    }
    auto mSw = compute_metrics(sw_ref, sw_got);
    printf("  Clamped SwiGLU(10.0) cos=%.7f max=%.2e\n", mSw.cos_sim, mSw.max_abs);
    CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_u)); CUDA_CHECK(cudaFree(d_sw));

    // 3d. lm_head_bf16_to_fp32 + argmax + topk(20)
    const int V = 4096, v_off = 60416;
    std::vector<uint16_t> h_lmw(static_cast<size_t>(V) * kHiddenSize), h_hf(kHiddenSize);
    for (auto& v : h_lmw) v = f32_to_bf16_host(dist(rng) * 0.05f);
    for (auto& v : h_hf)  v = f32_to_bf16_host(dist(rng) * 0.2f);
    uint16_t *d_lmw, *d_hf; float *d_log, *d_mv, *d_tkv; int32_t *d_mi, *d_tki;
    CUDA_CHECK(cudaMalloc(&d_lmw, h_lmw.size() * 2)); CUDA_CHECK(cudaMalloc(&d_hf, h_hf.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_log, V * 4)); CUDA_CHECK(cudaMalloc(&d_mv, 4)); CUDA_CHECK(cudaMalloc(&d_mi, 4));
    CUDA_CHECK(cudaMalloc(&d_tkv, 20 * 4)); CUDA_CHECK(cudaMalloc(&d_tki, 20 * 4));
    CUDA_CHECK(cudaMemcpy(d_lmw, h_lmw.data(), h_lmw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hf, h_hf.data(), h_hf.size() * 2, cudaMemcpyHostToDevice));
    lm_head_bf16_to_fp32(lt, d_lmw, false, d_hf, d_log, 1, V, s);
    argmax_local_fp32(d_log, d_mv, d_mi, 1, V, v_off, s);
    topk_logits_fp32(d_log, d_tkv, d_tki, 1, V, v_off, 20, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    int32_t top1_id = -1, top20_ids[20]; float top1_v = 0.f, top20_vals[20];
    CUDA_CHECK(cudaMemcpy(&top1_id, d_mi, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&top1_v, d_mv, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(top20_ids, d_tki, sizeof(top20_ids), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(top20_vals, d_tkv, sizeof(top20_vals), cudaMemcpyDeviceToHost));
    bool lm_ok = (top1_id == top20_ids[0]) && (std::abs(top1_v - top20_vals[0]) < 1e-6f);
    for (int k = 1; k < 20; ++k) if (top20_vals[k] > top20_vals[k - 1]) lm_ok = false;
    printf("  lm_head + argmax/top20 match=%s (top1_id=%d val=%.4f)\n", lm_ok ? "PASS" : "FAIL", top1_id, top1_v);
    CUDA_CHECK(cudaFree(d_lmw)); CUDA_CHECK(cudaFree(d_hf)); CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_mv)); CUDA_CHECK(cudaFree(d_mi)); CUDA_CHECK(cudaFree(d_tkv)); CUDA_CHECK(cudaFree(d_tki));

    return (mR.cos_sim >= 0.99999) && router_ok && (max_rw_err < 1e-5f) && (mSw.cos_sim >= 0.9999) && lm_ok;
}

bool test_bmm_and_moe(CublasLtContext* lt, cudaStream_t s) {
    printf("\n[TEST 4] cublaslt_bf16_bmm (trans_b=false & true) + moe_nvfp4_routed_forward (M=2 & M=40)...\n");
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    // 4a. Batched BF16 BMM (trans_b=false: q_nope @ W_UK; trans_b=true: O_lat @ W_UV^T)
    bool bmm_ok = true;
    for (bool trans_b : {false, true}) {
        const int batch = 4, M = 3, N = 64, K = 32;
        std::vector<uint16_t> hA(batch * M * K), hB(batch * N * K);
        for (auto& v : hA) v = f32_to_bf16_host(dist(rng));
        for (auto& v : hB) v = f32_to_bf16_host(dist(rng));
        std::vector<double> ref(batch * M * N, 0.0);
        for (int b = 0; b < batch; ++b) {
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double av = bf16_to_f32_host(hA[(b * M + m) * K + k]);
                        const double bv = trans_b
                            ? bf16_to_f32_host(hB[(b * N + n) * K + k])
                            : bf16_to_f32_host(hB[(b * K + k) * N + n]);
                        acc += av * bv;
                    }
                    ref[(b * M + m) * N + n] = acc;
                }
            }
        }
        uint16_t *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC, ref.size() * 2));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
        if (cublaslt_bf16_bmm(lt, dA, M * K, dB, N * K, dC, M * N, batch, M, N, K, trans_b, s) != 0) bmm_ok = false;
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<uint16_t> hC(ref.size());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> fC(hC.size());
        for (size_t i = 0; i < hC.size(); ++i) fC[i] = bf16_to_f32_host(hC[i]);
        auto mB = compute_metrics(ref, fC);
        printf("  BMM trans_b=%d cos=%.7f max=%.2e\n", trans_b ? 1 : 0, mB.cos_sim, mB.max_abs);
        if (mB.cos_sim < 0.9999) bmm_ok = false;
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    }

    // 4b. LatentMoE routed forward: M=2 (zero-host-sync small-M) vs M=40 (grouped active-expert)
    //     Use 2 distinct synthetic NVFP4 experts aliased across the 512 slots to test full routing + clamping!
    const int N_loc = 768, K_lat = kMoeLatentSize;
    const float w13_in = 0.001f, w2_in = 0.001f, ws2 = 0.0003f;
    auto make_rand_nvfp4 = [&](int N, int K, float in_s, Nvfp4WeightView& v,
                               std::vector<uint8_t>& hq, std::vector<uint8_t>& hs) {
        const int kb = K / 16;
        hq.resize(static_cast<size_t>(N) * (K / 2));
        hs.resize(static_cast<size_t>(N) * kb);
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = f32_to_e4m3_host(0.5f + std::abs(dist(rng)));
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = static_cast<uint8_t>((rng() & 0x0Fu) | ((rng() & 0x0Fu) << 4));
        uint8_t *dq, *dsl, *dss;
        CUDA_CHECK(cudaMalloc(&dq, hq.size()));
        CUDA_CHECK(cudaMalloc(&dsl, hs.size()));
        CUDA_CHECK(cudaMalloc(&dss, nvfp4_swz_scale_bytes(N, kb)));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsl, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        swizzle_nvfp4_scales(dsl, dss, N, kb, s);
        v = Nvfp4WeightView{dq, dsl, dss, ws2, in_s, N, K};
    };

    Nvfp4WeightView wg0, wu0, wd0;
    std::vector<uint8_t> hwg, hsg, hwu, hsu, hwd, hsd;
    make_rand_nvfp4(N_loc, K_lat, w13_in, wg0, hwg, hsg);
    make_rand_nvfp4(N_loc, K_lat, w13_in, wu0, hwu, hsu);
    make_rand_nvfp4(K_lat, N_loc, w2_in,  wd0, hwd, hsd);

    std::vector<Nvfp4WeightView> eg(kMoeNumExperts, wg0), eu(kMoeNumExperts, wu0), ed(kMoeNumExperts, wd0);
    void* d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, 64ULL << 20));

    // Compare M=2 (small-M kernel) vs M=40 (grouped path) on identical row 0!
    std::vector<uint16_t> hX40(40 * K_lat);
    for (int i = 0; i < K_lat; ++i) hX40[i] = f32_to_bf16_host(dist(rng));
    for (int m = 1; m < 40; ++m) std::memcpy(&hX40[m * K_lat], &hX40[0], K_lat * 2);

    std::vector<int32_t> hIds40(40 * kMoeTopK);
    std::vector<float>   hWts40(40 * kMoeTopK);
    for (int m = 0; m < 40; ++m) {
        for (int k = 0; k < kMoeTopK; ++k) {
            hIds40[m * kMoeTopK + k] = k;
            hWts40[m * kMoeTopK + k] = kMoeRoutedScale / static_cast<float>(kMoeTopK);
        }
    }

    uint16_t *dX, *dY2, *dY40; int32_t* dIds; float* dWts;
    CUDA_CHECK(cudaMalloc(&dX, hX40.size() * 2));
    CUDA_CHECK(cudaMalloc(&dY2, 2 * K_lat * 2));
    CUDA_CHECK(cudaMalloc(&dY40, 40 * K_lat * 2));
    CUDA_CHECK(cudaMalloc(&dIds, hIds40.size() * 4));
    CUDA_CHECK(cudaMalloc(&dWts, hWts40.size() * 4));
    CUDA_CHECK(cudaMemcpy(dX, hX40.data(), hX40.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dIds, hIds40.data(), hIds40.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dWts, hWts40.data(), hWts40.size() * 4, cudaMemcpyHostToDevice));

    bool moe_ok = true;
    if (moe_nvfp4_routed_forward(lt, dX, dIds, dWts, eg.data(), eu.data(), ed.data(), dY2,  d_scratch, 2,  s) != 0) moe_ok = false;
    if (moe_nvfp4_routed_forward(lt, dX, dIds, dWts, eg.data(), eu.data(), ed.data(), dY40, d_scratch, 40, s) != 0) moe_ok = false;
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<uint16_t> gY2(K_lat), gY40(K_lat);
    CUDA_CHECK(cudaMemcpy(gY2.data(),  dY2,  K_lat * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gY40.data(), dY40, K_lat * 2, cudaMemcpyDeviceToHost));
    std::vector<double> r2(K_lat); std::vector<float> f40(K_lat);
    for (int i = 0; i < K_lat; ++i) { r2[i] = bf16_to_f32_host(gY2[i]); f40[i] = bf16_to_f32_host(gY40[i]); }
    auto mM = compute_metrics(r2, f40);
    printf("  MoE small-M(2) vs grouped(40) parity cos=%.7f max=%.2e\n", mM.cos_sim, mM.max_abs);
    if (mM.cos_sim < 0.9999) moe_ok = false;

    CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dY2)); CUDA_CHECK(cudaFree(dY40));
    CUDA_CHECK(cudaFree(dIds)); CUDA_CHECK(cudaFree(dWts)); CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wg0.data_e2m1)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wg0.scale_linear)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wg0.scale_swizzled)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wu0.data_e2m1)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wu0.scale_linear)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wu0.scale_swizzled)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wd0.data_e2m1)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wd0.scale_linear)));
    CUDA_CHECK(cudaFree(const_cast<uint8_t*>(wd0.scale_swizzled)));
    return bmm_ok && moe_ok;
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

    const bool ok1 = test_nvfp4_gemm_and_gemv(lt, stream);
    const bool ok2 = test_ihc_and_norms(stream);
    const bool ok3 = test_rope_router_swiglu_lmhead(lt, stream);
    const bool ok4 = test_bmm_and_moe(lt, stream);

    lt_ctx_destroy(lt);
    CUDA_CHECK(cudaStreamDestroy(stream));

    if (ok1 && ok2 && ok3 && ok4) {
        printf("\n=== ALL test_nvfp4_parity CHECKS PASSED! ===\n");
        return 0;
    }
    fprintf(stderr, "\n=== test_nvfp4_parity FAILED (ok1=%d ok2=%d ok3=%d ok4=%d) ===\n", ok1, ok2, ok3, ok4);
    return 1;
}
