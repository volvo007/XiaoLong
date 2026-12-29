// ============================================================================
// Hy4.1-flash Single-Layer TP=2 Forward Pass (Eager + CUDA-Graph Decode/Verify)
//   Canonical math: docs/SPEC.md §1–5 (100% 1:1 with golden_layers*.npz hooks)
//   Phase 2 upgrades:
//     - `use_ptx_moe` dispatch to `moe_nvfp4_routed_ptx_grouped` (with clean fallback)
//     - `hy41_layer_forward_tp2_graph`: 100% CUDA-Graph-capturable decode/verify (M<=8)
//       using `DeviceDecodeState` + all `*_graph` device-pointer kernels
//     - Optional DFly2.1 target top-511 snapshot capture on layers {25, 29, 33, 37, 41}
// ============================================================================

#include "hy41/engine.h"
#include "hy41/comm.h"
#include "hy41/engram.h"
#include "hy41/kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace hy41 {

// Weak fallback ONLY if linked without src/kernels/moe_grouped_nvfp4.o;
// strong symbol in moe_grouped_nvfp4.cu unconditionally overrides this.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak))
int moe_nvfp4_routed_ptx_grouped(const void*,
                                 const int32_t*,
                                 const float*,
                                 const Nvfp4WeightView*,
                                 const Nvfp4WeightView*,
                                 const Nvfp4WeightView*,
                                 void*,
                                 void*,
                                 int,
                                 cudaStream_t)
{
    std::fprintf(stderr,
                 "[HY41 ERROR] moe_nvfp4_routed_ptx_grouped called without linking moe_grouped_nvfp4.o\n");
    return -1;
}
#endif

namespace detail {
int engram_add_bias_bf16_inplace(void* y_bf16,
                                 const void* bias_bf16,
                                 int M,
                                 int N,
                                 cudaStream_t s);

int split_kv_a_and_norm_bf16(const void* kv_a_576_bf16,
                             const void* kv_a_norm_512_bf16,
                             void* out_c_kv_512_bf16,
                             void* out_k_pe_64_bf16,
                             int M,
                             float eps,
                             cudaStream_t s);

int mla_extract_q_nope_mhd_to_hmd(const void* q_b_m_h_256,
                                  void* q_nope_h_m_192,
                                  int M,
                                  int H,
                                  cudaStream_t s);

int mla_pack_q_abs_hmd_to_mhd(const void* q_abs_nope_h_m_512,
                              const void* q_b_m_h_256,
                              void* q_abs_m_h_576,
                              int M,
                              int H,
                              cudaStream_t s);

int mla_transpose_mhd_to_hmd(const void* in_m_h_d,
                             void* out_h_m_d,
                             int M,
                             int H,
                             int D,
                             cudaStream_t s);

int mla_transpose_hmd_to_mhd(const void* in_h_m_d,
                             void* out_m_h_d,
                             int M,
                             int H,
                             int D,
                             cudaStream_t s);

int compute_swa_slot_mapping(const int32_t* positions,
                             int32_t* out_slots,
                             int M,
                             int swa_cap,
                             cudaStream_t s);

int compute_swa_prefix_slots(int32_t* out_slots,
                             int prefix_start,
                             int prefix_len,
                             int swa_cap,
                             cudaStream_t s);

int unpack_swa_kv_b_with_kpe(const void* kv_b_448,
                             const void* k_pe_64,
                             void* out_K_256,
                             void* out_V_256,
                             int kv_len,
                             int H,
                             cudaStream_t s);

int indexer_assemble_groups_and_update_tail(const void* k_tok_bf16,
                                            float* tail_ring_16x131,
                                            void* out_k_4grp_bf16,
                                            int32_t* out_grp_start_pos,
                                            int start_pos,
                                            int M,
                                            int first_group_id,
                                            int num_new_groups,
                                            cudaStream_t s);
} // namespace detail

namespace {

inline int dfly_target_slot_for_layer(int layer_id) {
    for (int d = 0; d < kDflyNumLayers; ++d) {
        if (kDflyTargetSparseLayers[d] == layer_id) return d;
    }
    return -1;
}

inline int run_absorbed_q_proj(CublasLtContext* lt,
                               const AttnLayerWeights& aw,
                               ActivationScratch& sc,
                               int M,
                               int H_local,
                               cudaStream_t stream)
{
    int rc = 0;
    if (M == 1) {
        // Phase 2.5 zero-copy M == 1 skip: [1, H, 256] already places each head's q_nope[0..191]
        // at stride 256 -> feed sc.d_q_b directly into BMM (saves 42 launches, 0-ULP M=1..8 exact!)
        rc = cublaslt_bf16_bmm(lt,
                               sc.d_q_b,
                               static_cast<int64_t>(kQkHeadDim),
                               aw.w_uk,
                               static_cast<int64_t>(kQkNopeDim) * kKvLoraRank,
                               sc.d_attn_lat,
                               static_cast<int64_t>(kKvLoraRank),
                               H_local,
                               /*M=*/1,
                               kKvLoraRank,
                               kQkNopeDim,
                               /*trans_b=*/false,
                               stream);
        if (rc != 0) return rc;
        return detail::mla_pack_q_abs_hmd_to_mhd(sc.d_attn_lat, sc.d_q_b, sc.d_q_abs, 1, H_local, stream);
    }

    rc = detail::mla_extract_q_nope_mhd_to_hmd(sc.d_q_b, sc.d_attn_out, M, H_local, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_bmm(lt,
                           sc.d_attn_out,
                           static_cast<int64_t>(M) * kQkNopeDim,
                           aw.w_uk,
                           static_cast<int64_t>(kQkNopeDim) * kKvLoraRank,
                           sc.d_attn_lat,
                           static_cast<int64_t>(M) * kKvLoraRank,
                           H_local,
                           M,
                           kKvLoraRank,
                           kQkNopeDim,
                           /*trans_b=*/false,
                           stream);
    if (rc != 0) return rc;

    return detail::mla_pack_q_abs_hmd_to_mhd(sc.d_attn_lat, sc.d_q_b, sc.d_q_abs, M, H_local, stream);
}

inline int run_absorbed_o_proj(CublasLtContext* lt,
                               const AttnLayerWeights& aw,
                               ActivationScratch& sc,
                               int M,
                               int H_local,
                               cudaStream_t stream)
{
    if (M == 1) {
        // Phase 2.5 zero-copy M == 1 skip: [1, H, D] == [H, 1, D] in memory!
        // Skips BOTH mla_transpose_mhd_to_hmd and mla_transpose_hmd_to_mhd (-84 launches, 0-ULP exact!)
        return cublaslt_bf16_bmm(lt,
                                 sc.d_attn_lat,
                                 static_cast<int64_t>(kKvLoraRank),
                                 aw.w_uv,
                                 static_cast<int64_t>(kVHeadDim) * kKvLoraRank,
                                 sc.d_attn_out,
                                 static_cast<int64_t>(kVHeadDim),
                                 H_local,
                                 /*M=*/1,
                                 kVHeadDim,
                                 kKvLoraRank,
                                 /*trans_b=*/true,
                                 stream);
    }

    int rc = detail::mla_transpose_mhd_to_hmd(sc.d_attn_lat, sc.d_q_abs, M, H_local, kKvLoraRank, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_bmm(lt,
                           sc.d_q_abs,
                           static_cast<int64_t>(M) * kKvLoraRank,
                           aw.w_uv,
                           static_cast<int64_t>(kVHeadDim) * kKvLoraRank,
                           sc.d_q_b,
                           static_cast<int64_t>(M) * kVHeadDim,
                           H_local,
                           M,
                           kVHeadDim,
                           kKvLoraRank,
                           /*trans_b=*/true,
                           stream);
    if (rc != 0) return rc;

    return detail::mla_transpose_hmd_to_mhd(sc.d_q_b, sc.d_attn_out, M, H_local, kVHeadDim, stream);
}

inline int run_mlp_tp2_common(const LayerWeights& w,
                              ActivationScratch& sc,
                              CublasLtContext* lt,
                              CommContext& comm,
                              int M,
                              bool use_ptx_moe,
                              cudaStream_t stream,
                              int rank,
                              const LayerHookFn* hook)
{
    int rc = ihc_pre_collapse_norm(sc.d_R_h4,
                                   w.hc_mlp.hc_fn,
                                   w.hc_mlp.hc_scale,
                                   w.hc_mlp.hc_base,
                                   w.post_attn_norm,
                                   sc.d_x_norm,
                                   sc.d_hc_post,
                                   M,
                                   stream);
    if (rc != 0) return rc;

    if (!w.is_moe) {
        const DenseL0MlpWeights& dm = w.dense_l0;
        if (M <= 8) {
            rc = nvfp4_gemv_m1_8(dm.gate_proj, sc.d_x_norm, sc.d_mlp_gate, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
            rc = nvfp4_gemv_m1_8(dm.up_proj, sc.d_x_norm, sc.d_mlp_up, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
            rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M, dm.gate_proj.N, stream);
            if (rc != 0) return rc;
            rc = nvfp4_gemv_m1_8(dm.down_proj, sc.d_mlp_act, sc.d_sub_out, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
        } else {
            rc = quantize_bf16_to_nvfp4(sc.d_x_norm, dm.gate_proj.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M, dm.gate_proj.K, stream);
            if (rc != 0) return rc;
            rc = cublaslt_nvfp4_gemm(lt, dm.gate_proj, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_mlp_gate, M, 0.0f, stream);
            if (rc != 0) return rc;
            if (dm.up_proj.input_scale != dm.gate_proj.input_scale) {
                rc = quantize_bf16_to_nvfp4(sc.d_x_norm, dm.up_proj.input_scale,
                                            sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                            M, dm.up_proj.K, stream);
                if (rc != 0) return rc;
            }
            rc = cublaslt_nvfp4_gemm(lt, dm.up_proj, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_mlp_up, M, 0.0f, stream);
            if (rc != 0) return rc;
            rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M, dm.gate_proj.N, stream);
            if (rc != 0) return rc;
            rc = quantize_bf16_to_nvfp4(sc.d_mlp_act, dm.down_proj.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M, dm.down_proj.K, stream);
            if (rc != 0) return rc;
            rc = cublaslt_nvfp4_gemm(lt, dm.down_proj, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_sub_out, M, 0.0f, stream);
            if (rc != 0) return rc;
        }

        rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, dm.post_fc2_norm,
                                               sc.d_sub_out_ar, M, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;

        if (rank == 0 && hook && *hook && w.layer_id == 0) {
            (*hook)("layer0_mlp_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        }
    } else {
        const MoeLayerWeights& mw = w.moe;

        // Shared Expert (NVFP4, UNCLAMPED SwiGLU, TP2 N_local = 768) -> sc.d_sub_out
        if (M <= 8) {
            rc = nvfp4_gemv_m1_8(mw.shared_gate, sc.d_x_norm, sc.d_mlp_gate, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
            rc = nvfp4_gemv_m1_8(mw.shared_up, sc.d_x_norm, sc.d_mlp_up, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
            rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M, mw.shared_gate.N, stream);
            if (rc != 0) return rc;
            rc = nvfp4_gemv_m1_8(mw.shared_down, sc.d_mlp_act, sc.d_sub_out, M, 0.0f, /*exact_w4a4=*/true, stream);
            if (rc != 0) return rc;
        } else {
            rc = quantize_bf16_to_nvfp4(sc.d_x_norm, mw.shared_gate.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M, mw.shared_gate.K, stream);
            if (rc != 0) return rc;
            rc = cublaslt_nvfp4_gemm(lt, mw.shared_gate, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_mlp_gate, M, 0.0f, stream);
            if (rc != 0) return rc;
            if (mw.shared_up.input_scale != mw.shared_gate.input_scale) {
                rc = quantize_bf16_to_nvfp4(sc.d_x_norm, mw.shared_up.input_scale,
                                            sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                            M, mw.shared_up.K, stream);
                if (rc != 0) return rc;
            }
            rc = cublaslt_nvfp4_gemm(lt, mw.shared_up, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_mlp_up, M, 0.0f, stream);
            if (rc != 0) return rc;
            rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M, mw.shared_gate.N, stream);
            if (rc != 0) return rc;
            rc = quantize_bf16_to_nvfp4(sc.d_mlp_act, mw.shared_down.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M, mw.shared_down.K, stream);
            if (rc != 0) return rc;
            rc = cublaslt_nvfp4_gemm(lt, mw.shared_down, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                     sc.d_sub_out, M, 0.0f, stream);
            if (rc != 0) return rc;
        }

        // FP32 Router Gate + Sigmoid + e_score_correction_bias -> Top-16 (* 3.998)
        rc = cublaslt_fp32_gemm(lt, mw.router_gate_f32, sc.d_x_norm, sc.d_router_logits,
                                M, kMoeNumExperts, kHiddenSize, /*x_is_bf16=*/true, 0.0f, stream);
        if (rc != 0) return rc;
        rc = router_topk16_sigmoid(sc.d_router_logits, mw.router_bias_f32,
                                   sc.d_topk_ids, sc.d_topk_weights,
                                   M, kMoeNumExperts, kMoeTopK, kMoeRoutedScale, stream);
        if (rc != 0) return rc;

        // Latent Down-Projection [1536, 3072] BF16
        rc = cublaslt_bf16_gemm(lt, mw.latent_down_proj, sc.d_x_norm, sc.d_x_lat,
                                M, kMoeLatentSize, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        // 512 NVFP4 Routed Experts (Clamped SwiGLU limit = 10.0)
        if (use_ptx_moe) {
            rc = moe_nvfp4_routed_ptx_grouped(sc.d_x_lat, sc.d_topk_ids, sc.d_topk_weights,
                                              mw.experts_gate, mw.experts_up, mw.experts_down,
                                              sc.d_y_lat, sc.d_moe_work, M, stream);
        } else {
            rc = moe_nvfp4_routed_forward(lt, sc.d_x_lat, sc.d_topk_ids, sc.d_topk_weights,
                                          mw.experts_gate, mw.experts_up, mw.experts_down,
                                          sc.d_y_lat, sc.d_moe_work, M, stream);
        }
        if (rc != 0) return rc;

        // Commutative Latent Up-Projection [3072, 1536] BF16 accumulated onto y_shared_local (beta = 1.0)
        rc = cublaslt_bf16_gemm(lt, mw.latent_up_proj, sc.d_y_lat, sc.d_sub_out,
                                M, kHiddenSize, kMoeLatentSize, /*out_fp32=*/false, /*beta=*/1.0f, stream);
        if (rc != 0) return rc;

        // Single BAR1-Safe AllReduce + combine_output_norm (eps = 1e-5)
        rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, mw.combine_out_norm,
                                               sc.d_sub_out_ar, M, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;

        if (rank == 0 && hook && *hook && w.layer_id == 1) {
            (*hook)("layer1_mlp_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        }
    }

    rc = ihc_post_scatter(sc.d_R_h4, sc.d_sub_out_ar, sc.d_hc_post, M, stream);
    if (rc != 0) return rc;

    if (rank == 0 && hook && *hook) {
        if (w.layer_id == 0) {
            (*hook)("layer0_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 1) {
            (*hook)("layer1_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 2) {
            (*hook)("layer2_swa_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 5) {
            (*hook)("layer5_indexpool_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 11) {
            (*hook)("layer11_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 21) {
            (*hook)("layer21_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 31) {
            (*hook)("layer31_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        } else if (w.layer_id == 41) {
            (*hook)("layer41_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
        }
    }
    return 0;
}

} // namespace

namespace detail {

// Extended TP2 eager layer forward with Phase 2 PTX MoE toggle + DFly top-511 snapshot capture
int hy41_layer_forward_tp2_ex(int rank,
                              const LayerWeights& w,
                              KVPool& kv,
                              ActivationScratch& sc,
                              CublasLtContext* lt,
                              CommContext& comm,
                              int slot_id,
                              int start_pos,
                              int M,
                              bool use_ptx_moe,
                              int32_t* d_dfly_topk_all_rows, // Optional [5, 8, 511] for verify
                              bool capture_last_row_snap,    // True to capture row M-1 into sc.d_dfly_topk_snap
                              cudaStream_t stream,
                              const LayerHookFn* hook)
{
    if (M <= 0) return 0;
    int rc = 0;

    // 1. FP8 Engram (0-based layers {1, 11, 21, 31}) on 4-stream iHC R_h4
    if (w.has_engram) {
        const int eslot = kLayerToEngramIdx[w.layer_id];
        if (eslot >= 0 && sc.engram_stage[eslot].num_tokens == M) {
            CommContext* ar_comm = (sc.engram_stage[eslot].head_count < kEngramNumHeads) ? &comm : nullptr;
            rc = engram_wait_and_apply_gpu(sc.engram_stage[eslot],
                                           w.engram,
                                           lt,
                                           ar_comm,
                                           sc.d_R_h4,
                                           sc.d_engram_work,
                                           stream);
            if (rc != 0) return rc;
        }
        if (rank == 0 && hook && *hook) {
            if (w.layer_id == 1) {
                (*hook)("layer1_engram_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
            } else if (w.layer_id == 11) {
                (*hook)("layer11_engram_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
            } else if (w.layer_id == 21) {
                (*hook)("layer21_engram_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
            } else if (w.layer_id == 31) {
                (*hook)("layer31_engram_out", sc.d_R_h4, DType::BF16, M * kHcMult, kHiddenSize, stream);
            }
        }
    }

    // 2. Attention Pre-iHC Collapse + Input RMSNorm (eps = 1e-5)
    rc = ihc_pre_collapse_norm(sc.d_R_h4,
                               w.hc_attn.hc_fn,
                               w.hc_attn.hc_scale,
                               w.hc_attn.hc_base,
                               w.input_norm,
                               sc.d_x_norm,
                               sc.d_hc_post,
                               M,
                               stream);
    if (rc != 0) return rc;

    // 3. MLA Q/KV LoRA Projections, RMSNorms & Interleaved RoPE
    const AttnLayerWeights& aw = w.attn;
    const int H_local = aw.num_heads_local;

    rc = cublaslt_bf16_gemm(lt, aw.q_a_proj, sc.d_x_norm, sc.d_q_b,
                            M, kQLoraRank, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;
    rc = rms_norm_bf16(sc.d_q_b, aw.q_a_layernorm, sc.d_q_c, M, kQLoraRank, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.kv_a_proj, sc.d_x_norm, sc.d_kv_a,
                            M, kKvAbsorbedDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    uint16_t* d_c_kv = reinterpret_cast<uint16_t*>(sc.d_x_lat);
    uint16_t* d_k_pe = d_c_kv + static_cast<size_t>(M) * kKvLoraRank;
    rc = split_kv_a_and_norm_bf16(sc.d_kv_a, aw.kv_a_layernorm, d_c_kv, d_k_pe, M, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.q_b_proj, sc.d_q_c, sc.d_q_b,
                            M, H_local * kQkHeadDim, kQLoraRank, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    rc = interleaved_rope_qk(sc.d_q_b, d_k_pe, sc.d_positions,
                             M, H_local, kQkHeadDim, kQkNopeDim, aw.rope_theta, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.linear_gate, sc.d_x_norm, sc.d_linear_gate,
                            M, H_local * kVHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    // 4. Attention Core: IndexPool Sparse MLA (12L) OR Sliding-Window MLA (30L)
    bool gate_already_fused = false;

    if (aw.is_sparse) {
        const int s_idx = kLayerToSparseIdx[w.layer_id];
        uint8_t* layer_kv = kv.d_sparse_kv
                          + static_cast<size_t>(s_idx) * kv.num_sparse_pages * kKvPageBytes;
        const int32_t* kv_pt = kv.d_kv_page_tables
                             + static_cast<size_t>(slot_id) * kv.max_pages_per_slot;

        rc = kv_write_fp8_ds_mla(d_c_kv, d_k_pe, layer_kv, sc.d_slot_mapping, M, stream);
        if (rc != 0) return rc;

        const IndexerLayerWeights& iw = aw.indexer;
        rc = cublaslt_bf16_gemm(lt, iw.token_key_proj, sc.d_x_norm, sc.d_idx_q_bf16,
                                M, kIdxHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_idx_q_bf16, iw.token_key_norm, sc.d_idx_k_bf16,
                           M, kIdxHeadDim, kRmsNormEps, stream);
        if (rc != 0) return rc;

        const int first_group_id = start_pos / kIdxCompressRatio;
        const int end_group_id = (start_pos + M) / kIdxCompressRatio;
        const int num_new_groups = end_group_id - first_group_id;

        float* tail_ring = kv.d_idx_tail_cache
                         + (static_cast<size_t>(s_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                           * kIdxTailRingCap * kIdxTailEntryFloats;
        uint8_t* moe_tmp = reinterpret_cast<uint8_t*>(sc.d_moe_work);
        void* d_k_4grp = moe_tmp;
        int32_t* d_grp_pos = reinterpret_cast<int32_t*>(
            moe_tmp + align_up(static_cast<size_t>(std::max(1, num_new_groups))
                               * kIdxCompressRatio * kIdxHeadDim * sizeof(uint16_t), 256));

        rc = indexer_assemble_groups_and_update_tail(
            sc.d_idx_k_bf16, tail_ring, d_k_4grp, d_grp_pos,
            start_pos, M, first_group_id, num_new_groups, stream);
        if (rc != 0) return rc;

        uint8_t* layer_idx_pool = kv.d_idx_pool
                                + static_cast<size_t>(s_idx) * kv.num_idx_pages * kIdxPoolPageBytes;
        const int32_t* idx_pt = kv.d_idx_page_tables
                              + static_cast<size_t>(slot_id) * (kv.max_pages_per_slot / kIdxCompressRatio);

        if (num_new_groups > 0) {
            rc = indexer_compress_fwht_fp8(d_k_4grp,
                                           iw.key_value_proj,
                                           iw.key_gate_proj,
                                           iw.intra_group_ape,
                                           iw.key_norm,
                                           d_grp_pos,
                                           layer_idx_pool,
                                           idx_pt,
                                           first_group_id,
                                           num_new_groups,
                                           stream);
            if (rc != 0) return rc;
        }

        rc = cublaslt_bf16_gemm(lt, iw.query_proj, sc.d_q_c, sc.d_idx_q_bf16,
                                M, kIdxNumHeads * kIdxHeadDim, kQLoraRank,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, iw.head_weight_proj, sc.d_x_norm, sc.d_idx_hw_bf16,
                                M, kIdxNumHeads, kHiddenSize,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = indexer_q_fwht_fp8(sc.d_idx_q_bf16, sc.d_idx_hw_bf16, sc.d_positions,
                                sc.d_idx_q_fp8, sc.d_idx_w_eff, M, stream);
        if (rc != 0) return rc;
        rc = indexer_score_topk511(sc.d_idx_q_fp8, sc.d_idx_w_eff, layer_idx_pool, idx_pt,
                                   sc.d_positions, sc.d_idx_top511, sc.d_idx_work, M, stream);
        if (rc != 0) return rc;

        // Capture DFly2.1 target top-511 snapshot on layers {25, 29, 33, 37, 41}
        const int dfly_slot = dfly_target_slot_for_layer(w.layer_id);
        if (dfly_slot >= 0) {
            if (d_dfly_topk_all_rows != nullptr && M <= kDflyBlockSize) {
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    d_dfly_topk_all_rows + static_cast<size_t>(dfly_slot) * kDflyBlockSize * kIdxGroupBudget,
                    sc.d_idx_top511,
                    static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (capture_last_row_snap && sc.d_dfly_topk_snap != nullptr) {
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    sc.d_dfly_topk_snap + static_cast<size_t>(dfly_slot) * kIdxGroupBudget,
                    sc.d_idx_top511 + static_cast<size_t>(M - 1) * kIdxGroupBudget,
                    static_cast<size_t>(kIdxGroupBudget) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        rc = run_absorbed_q_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;

        if (M <= 8) {
            rc = sparse_mla_decode_fp8_sink(sc.d_q_abs, layer_kv, kv_pt, sc.d_idx_top511,
                                            sc.d_positions, aw.learnable_sink,
                                            sc.d_attn_lat, sc.d_idx_work,
                                            M, H_local, kAttnSoftmaxScale, stream);
        } else {
            rc = sparse_mla_prefill_sink(sc.d_q_abs, layer_kv, kv_pt, sc.d_idx_top511,
                                         sc.d_positions, aw.learnable_sink,
                                         sc.d_attn_lat, M, H_local, kAttnSoftmaxScale, stream);
        }
        if (rc != 0) return rc;

        rc = run_absorbed_o_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;
    } else {
        const int swa_idx = kLayerToSwaIdx[w.layer_id];
        uint8_t* swa_ring = kv.d_swa_rings
                          + (static_cast<size_t>(swa_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                            * kv.swa_circular_cap * kFp8DsMlaBytesPerTok;

        if (M <= 256) {
            int32_t* d_swa_slots = reinterpret_cast<int32_t*>(sc.d_idx_work);
            rc = compute_swa_slot_mapping(sc.d_positions, d_swa_slots, M,
                                          kv.swa_circular_cap, stream);
            if (rc != 0) return rc;
            rc = kv_write_fp8_ds_mla(d_c_kv, d_k_pe, swa_ring, d_swa_slots, M, stream);
            if (rc != 0) return rc;

            rc = run_absorbed_q_proj(lt, aw, sc, M, H_local, stream);
            if (rc != 0) return rc;

            rc = swa_decode_fp8_sink(sc.d_q_abs, swa_ring, sc.d_positions, aw.learnable_sink,
                                     sc.d_attn_lat, M, H_local, kv.swa_circular_cap,
                                     kSwaWindow, kAttnSoftmaxScale, stream);
            if (rc != 0) return rc;

            rc = run_absorbed_o_proj(lt, aw, sc, M, H_local, stream);
            if (rc != 0) return rc;
        } else {
            // Phase 2.5 Mega-Tile TP2 FlashSWA-2 (H_local = 32, M_sub = 3072 -> kv_len <= 3583 -> 224 MiB in d_moe_work):
            //   Cuts M=8192 TP2 SWA from 32 tiles (960 launches) -> 3 tiles (90 launches)!
            constexpr int kSwaSubChunk = 3072;
            uint8_t* idx_tmp = reinterpret_cast<uint8_t*>(sc.d_idx_work); // 48 MiB
            uint8_t* moe_tmp = reinterpret_cast<uint8_t*>(sc.d_moe_work); // >= 256 MiB

            int32_t*  d_swa_slots = reinterpret_cast<int32_t*>(idx_tmp);                    // <= 4 KiB
            uint16_t* d_c_kv_all  = reinterpret_cast<uint16_t*>(idx_tmp + (64ULL << 10));   // <= 3.50 MiB
            uint16_t* d_k_pe_all  = reinterpret_cast<uint16_t*>(idx_tmp + (4ULL << 20));    // <= 0.44 MiB
            uint16_t* d_kv_b_out  = reinterpret_cast<uint16_t*>(moe_tmp);                   // <= 97.97 MiB (res 104 MiB)
            uint16_t* d_K_exp     = reinterpret_cast<uint16_t*>(moe_tmp + (104ULL << 20));  // <= 55.98 MiB (res  64 MiB)
            uint16_t* d_V_exp     = reinterpret_cast<uint16_t*>(moe_tmp + (168ULL << 20));  // <= 55.98 MiB (end 224 MiB)

            for (int off = 0; off < M; off += kSwaSubChunk) {
                const int m_sub = std::min(kSwaSubChunk, M - off);
                const int sub_start = start_pos + off;
                const int kv_prefix = std::min(sub_start, kSwaWindow - 1);
                const int kv_len = kv_prefix + m_sub;

                if (kv_prefix > 0) {
                    rc = compute_swa_prefix_slots(d_swa_slots, sub_start - kv_prefix,
                                                  kv_prefix, kv.swa_circular_cap, stream);
                    if (rc != 0) return rc;
                    rc = kv_dequant_fp8_ds_mla(swa_ring, d_swa_slots, d_c_kv_all, d_k_pe_all,
                                               kv_prefix, stream);
                    if (rc != 0) return rc;
                }

                CUDA_CHECK_RET(cudaMemcpyAsync(
                    d_c_kv_all + static_cast<size_t>(kv_prefix) * kKvLoraRank,
                    d_c_kv + static_cast<size_t>(off) * kKvLoraRank,
                    static_cast<size_t>(m_sub) * kKvLoraRank * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    d_k_pe_all + static_cast<size_t>(kv_prefix) * kQkRopeDim,
                    d_k_pe + static_cast<size_t>(off) * kQkRopeDim,
                    static_cast<size_t>(m_sub) * kQkRopeDim * sizeof(uint16_t),
                    cudaMemcpyDeviceToDevice, stream));

                rc = cublaslt_bf16_gemm(lt, aw.kv_b_proj, d_c_kv_all, d_kv_b_out,
                                        kv_len, H_local * (kQkNopeDim + kVHeadDim), kKvLoraRank,
                                        /*out_fp32=*/false, 0.0f, stream);
                if (rc != 0) return rc;
                rc = unpack_swa_kv_b_with_kpe(d_kv_b_out, d_k_pe_all, d_K_exp, d_V_exp,
                                              kv_len, H_local, stream);
                if (rc != 0) return rc;

                const uint16_t* Q_sub = reinterpret_cast<const uint16_t*>(sc.d_q_b)
                                      + static_cast<size_t>(off) * H_local * kQkHeadDim;
                const uint16_t* gate_sub = reinterpret_cast<const uint16_t*>(sc.d_linear_gate)
                                         + static_cast<size_t>(off) * H_local * kVHeadDim;
                uint16_t* O_sub = reinterpret_cast<uint16_t*>(sc.d_attn_out)
                                + static_cast<size_t>(off) * H_local * kVHeadDim;
                rc = swa_prefill_bf16_sink(Q_sub, d_K_exp, d_V_exp, aw.learnable_sink,
                                           gate_sub, O_sub, m_sub, H_local, kv_prefix,
                                           kSwaWindow, kAttnSoftmaxScale, stream);
                if (rc != 0) return rc;

                // Guard circular-ring write to <= swa_circular_cap (1024) trailing tokens so
                // parallel CTAs NEVER race on duplicate (pos % 1024) ring slots!
                const int write_n = std::min(m_sub, kv.swa_circular_cap);
                const int write_off = off + (m_sub - write_n);
                rc = compute_swa_slot_mapping(sc.d_positions + write_off, d_swa_slots, write_n,
                                              kv.swa_circular_cap, stream);
                if (rc != 0) return rc;
                rc = kv_write_fp8_ds_mla(d_c_kv + static_cast<size_t>(write_off) * kKvLoraRank,
                                         d_k_pe + static_cast<size_t>(write_off) * kQkRopeDim,
                                         swa_ring, d_swa_slots, write_n, stream);
                if (rc != 0) return rc;
            }
            gate_already_fused = true;
        }
    }

    // 5. Gated MLA + o_proj + AllReduce + post_proj_norm + iHC Post
    if (!gate_already_fused) {
        rc = gated_mla_sigmoid_mul(sc.d_attn_out, sc.d_linear_gate, M, H_local * kVHeadDim, stream);
        if (rc != 0) return rc;
    }

    rc = cublaslt_bf16_gemm(lt, aw.o_proj, sc.d_attn_out, sc.d_sub_out,
                            M, kHiddenSize, H_local * kVHeadDim, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, aw.post_proj_norm,
                                           sc.d_sub_out_ar, M, kHiddenSize, kRmsNormEps, stream);
    if (rc != 0) return rc;

    if (rank == 0 && hook && *hook) {
        if (w.layer_id == 0) {
            (*hook)("layer0_self_attn_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        } else if (w.layer_id == 1) {
            (*hook)("layer1_attn_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        } else if (w.layer_id == 2) {
            (*hook)("layer2_swa_attn_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        } else if (w.layer_id == 5) {
            (*hook)("layer5_indexpool_attn_out", sc.d_sub_out_ar, DType::BF16, M, kHiddenSize, stream);
        }
    }

    rc = ihc_post_scatter(sc.d_R_h4, sc.d_sub_out_ar, sc.d_hc_post, M, stream);
    if (rc != 0) return rc;

    // 6-8. MLP + iHC Post + Layer Output Hooks
    return run_mlp_tp2_common(w, sc, lt, comm, M, use_ptx_moe, stream, rank, hook);
}

// 100% CUDA-Graph-Capturable Single-Layer TP=2 Decode/Verify Forward (M in [1..8])
//   - Reads dynamic positions/start_pos/kv_len strictly from sc.d_decode_state on device
//   - Zero host syncs, zero cross-stream cudaStreamWaitEvent (Engram staged on same stream pre-launch)
int hy41_layer_forward_tp2_graph(int rank,
                                 const LayerWeights& w,
                                 KVPool& kv,
                                 ActivationScratch& sc,
                                 CublasLtContext* lt,
                                 CommContext& comm,
                                 int slot_id,
                                 int M,
                                 bool use_engram,
                                 bool use_ptx_moe,
                                 int32_t* d_dfly_topk_all_rows,
                                 bool capture_last_row_snap,
                                 cudaStream_t stream)
{
    if (M <= 0 || M > kDflyBlockSize || !sc.d_decode_state) return -1;
    int rc = 0;

    const int32_t* d_start_pos = &sc.d_decode_state->d_start_pos;
    const int32_t* d_kv_len    = &sc.d_decode_state->d_kv_len;
    const int32_t* d_positions = sc.d_decode_state->d_positions;

    // 1. FP8 Engram (all 4 stages pre-copied onto `stream` right before cudaGraphLaunch -> zero event wait!)
    if (w.has_engram && use_engram) {
        const int eslot = kLayerToEngramIdx[w.layer_id];
        const EngramGpuStage& st = sc.engram_stage[eslot];
        const int hc = w.engram.head_count;

        uint16_t* d_e_bf16 = reinterpret_cast<uint16_t*>(sc.d_engram_work);
        uint16_t* d_proj_bf16 = d_e_bf16 + static_cast<size_t>(M) * kEngramTotalDim;

        rc = engram_dequant_perhead_norm(st.d_fp8, st.d_inv_scale, w.engram.per_head_norms,
                                         d_e_bf16, M, hc, stream);
        if (rc != 0) return rc;

        rc = cublaslt_bf16_gemm(lt, w.engram.proj_weight, d_e_bf16, d_proj_bf16,
                                M, kEngramProjOutDim, hc * kEngramHeadDim,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        if (w.engram.proj_bias != nullptr) {
            rc = engram_add_bias_bf16_inplace(d_proj_bf16, w.engram.proj_bias,
                                              M, kEngramProjOutDim, stream);
            if (rc != 0) return rc;
        }
        if (hc < kEngramNumHeads) {
            rc = comm_allreduce_bf16(comm, d_proj_bf16, d_proj_bf16, M * kEngramProjOutDim, stream);
            if (rc != 0) return rc;
        }
        rc = engram_dequant_gate_ihc_add(sc.d_R_h4, d_proj_bf16, st.d_valid_mask,
                                         w.engram.norm_key, w.engram.norm_query,
                                         w.engram.pre_gamma, w.engram.hc_scales,
                                         M, stream);
        if (rc != 0) return rc;
    }

    // 2. Attention Pre-iHC + Input RMSNorm
    rc = ihc_pre_collapse_norm(sc.d_R_h4,
                               w.hc_attn.hc_fn,
                               w.hc_attn.hc_scale,
                               w.hc_attn.hc_base,
                               w.input_norm,
                               sc.d_x_norm,
                               sc.d_hc_post,
                               M,
                               stream);
    if (rc != 0) return rc;

    // 3. MLA LoRA + Graph-Safe Interleaved RoPE + Linear Gate
    const AttnLayerWeights& aw = w.attn;
    const int H_local = aw.num_heads_local;

    rc = cublaslt_bf16_gemm(lt, aw.q_a_proj, sc.d_x_norm, sc.d_q_b,
                            M, kQLoraRank, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;
    rc = rms_norm_bf16(sc.d_q_b, aw.q_a_layernorm, sc.d_q_c, M, kQLoraRank, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.kv_a_proj, sc.d_x_norm, sc.d_kv_a,
                            M, kKvAbsorbedDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    uint16_t* d_c_kv = reinterpret_cast<uint16_t*>(sc.d_x_lat);
    uint16_t* d_k_pe = d_c_kv + static_cast<size_t>(M) * kKvLoraRank;
    rc = split_kv_a_and_norm_bf16(sc.d_kv_a, aw.kv_a_layernorm, d_c_kv, d_k_pe, M, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.q_b_proj, sc.d_q_c, sc.d_q_b,
                            M, H_local * kQkHeadDim, kQLoraRank, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    rc = interleaved_rope_qk_graph(sc.d_q_b, d_k_pe, d_start_pos,
                                   M, H_local, kQkHeadDim, kQkNopeDim, aw.rope_theta, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.linear_gate, sc.d_x_norm, sc.d_linear_gate,
                            M, H_local * kVHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    // 4. Graph-Safe Sparse MLA OR SWA Attention
    if (aw.is_sparse) {
        const int s_idx = kLayerToSparseIdx[w.layer_id];
        uint8_t* layer_kv = kv.d_sparse_kv
                          + static_cast<size_t>(s_idx) * kv.num_sparse_pages * kKvPageBytes;
        const int32_t* kv_pt = kv.d_kv_page_tables
                             + static_cast<size_t>(slot_id) * kv.max_pages_per_slot;

        rc = kv_write_fp8_ds_mla_graph(d_c_kv, d_k_pe, layer_kv, kv_pt, d_start_pos, M, stream);
        if (rc != 0) return rc;

        const IndexerLayerWeights& iw = aw.indexer;
        rc = cublaslt_bf16_gemm(lt, iw.token_key_proj, sc.d_x_norm, sc.d_idx_q_bf16,
                                M, kIdxHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_idx_q_bf16, iw.token_key_norm, sc.d_idx_k_bf16,
                           M, kIdxHeadDim, kRmsNormEps, stream);
        if (rc != 0) return rc;

        float* tail_ring = kv.d_idx_tail_cache
                         + (static_cast<size_t>(s_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                           * kIdxTailRingCap * kIdxTailEntryFloats;
        uint8_t* layer_idx_pool = kv.d_idx_pool
                                + static_cast<size_t>(s_idx) * kv.num_idx_pages * kIdxPoolPageBytes;
        const int32_t* idx_pt = kv.d_idx_page_tables
                              + static_cast<size_t>(slot_id) * (kv.max_pages_per_slot / kIdxCompressRatio);

        rc = indexer_compress_fwht_fp8_graph(sc.d_idx_k_bf16,
                                             tail_ring,
                                             iw.key_value_proj,
                                             iw.key_gate_proj,
                                             iw.intra_group_ape,
                                             iw.key_norm,
                                             d_start_pos,
                                             layer_idx_pool,
                                             idx_pt,
                                             M,
                                             stream);
        if (rc != 0) return rc;

        rc = cublaslt_bf16_gemm(lt, iw.query_proj, sc.d_q_c, sc.d_idx_q_bf16,
                                M, kIdxNumHeads * kIdxHeadDim, kQLoraRank,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, iw.head_weight_proj, sc.d_x_norm, sc.d_idx_hw_bf16,
                                M, kIdxNumHeads, kHiddenSize,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = indexer_q_fwht_fp8(sc.d_idx_q_bf16, sc.d_idx_hw_bf16, d_positions,
                                sc.d_idx_q_fp8, sc.d_idx_w_eff, M, stream);
        if (rc != 0) return rc;
        rc = indexer_score_topk511_graph(sc.d_idx_q_fp8, sc.d_idx_w_eff, layer_idx_pool, idx_pt,
                                         d_kv_len, sc.d_idx_top511, sc.d_idx_work, M, stream);
        if (rc != 0) return rc;

        const int dfly_slot = dfly_target_slot_for_layer(w.layer_id);
        if (dfly_slot >= 0) {
            if (d_dfly_topk_all_rows != nullptr) {
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    d_dfly_topk_all_rows + static_cast<size_t>(dfly_slot) * kDflyBlockSize * kIdxGroupBudget,
                    sc.d_idx_top511,
                    static_cast<size_t>(M) * kIdxGroupBudget * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (capture_last_row_snap && sc.d_dfly_topk_snap != nullptr) {
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    sc.d_dfly_topk_snap + static_cast<size_t>(dfly_slot) * kIdxGroupBudget,
                    sc.d_idx_top511 + static_cast<size_t>(M - 1) * kIdxGroupBudget,
                    static_cast<size_t>(kIdxGroupBudget) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        rc = run_absorbed_q_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;
        rc = sparse_mla_decode_fp8_sink_graph(sc.d_q_abs, layer_kv, kv_pt, sc.d_idx_top511,
                                              d_kv_len, aw.learnable_sink,
                                              sc.d_attn_lat, sc.d_idx_work,
                                              M, H_local, kAttnSoftmaxScale, stream, nullptr);
        if (rc != 0) return rc;
        rc = run_absorbed_o_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;
    } else {
        const int swa_idx = kLayerToSwaIdx[w.layer_id];
        uint8_t* swa_ring = kv.d_swa_rings
                          + (static_cast<size_t>(swa_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                            * kv.swa_circular_cap * kFp8DsMlaBytesPerTok;

        rc = kv_write_swa_ring_graph(d_c_kv, d_k_pe, swa_ring, d_start_pos,
                                     kv.swa_circular_cap, M, stream);
        if (rc != 0) return rc;

        rc = run_absorbed_q_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;
        rc = swa_decode_fp8_sink_graph(sc.d_q_abs, swa_ring, d_kv_len, aw.learnable_sink,
                                       sc.d_attn_lat, M, H_local, kv.swa_circular_cap,
                                       kSwaWindow, kAttnSoftmaxScale, stream);
        if (rc != 0) return rc;
        rc = run_absorbed_o_proj(lt, aw, sc, M, H_local, stream);
        if (rc != 0) return rc;
    }

    // 5. Gated MLA + o_proj + AllReduce + post_proj_norm + iHC Post
    rc = gated_mla_sigmoid_mul(sc.d_attn_out, sc.d_linear_gate, M, H_local * kVHeadDim, stream);
    if (rc != 0) return rc;
    rc = cublaslt_bf16_gemm(lt, aw.o_proj, sc.d_attn_out, sc.d_sub_out,
                            M, kHiddenSize, H_local * kVHeadDim, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;
    rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, aw.post_proj_norm,
                                           sc.d_sub_out_ar, M, kHiddenSize, kRmsNormEps, stream);
    if (rc != 0) return rc;
    rc = ihc_post_scatter(sc.d_R_h4, sc.d_sub_out_ar, sc.d_hc_post, M, stream);
    if (rc != 0) return rc;

    // 6-8. MLP + iHC Post (zero hooks during graph capture)
    return run_mlp_tp2_common(w, sc, lt, comm, M, use_ptx_moe, stream, rank, nullptr);
}

} // namespace detail

int hy41_layer_forward_tp2(int rank,
                           const LayerWeights& w,
                           KVPool& kv,
                           ActivationScratch& sc,
                           CublasLtContext* lt,
                           CommContext& comm,
                           int slot_id,
                           int start_pos,
                           int M,
                           cudaStream_t stream,
                           const LayerHookFn* hook)
{
    return detail::hy41_layer_forward_tp2_ex(rank, w, kv, sc, lt, comm, slot_id, start_pos, M,
                                             /*use_ptx_moe=*/false,
                                             /*d_dfly_topk_all_rows=*/nullptr,
                                             /*capture_last_row_snap=*/false,
                                             stream, hook);
}

} // namespace hy41
