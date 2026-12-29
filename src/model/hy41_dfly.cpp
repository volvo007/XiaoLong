// ============================================================================
// Hy4.1-flash DFly2.1 5-Layer Parallel Mask-Token Drafter (TP=2)
//   Canonical math: docs/SPEC.md §6.2 & vllm/models/hy_v4/{nvidia/dfly.py,common/dfly_speculator.py}
//   - Query block [bonus_token, MASK=120009, ..., MASK=120009] (N in [1..7])
//   - MTP fuse012 injecting anchor target hidden state into slots {0, 1, 2}
//   - 5 single-stream BF16 dense (9216, unclamped SwiGLU) MLA layers (NO iHC!)
//     aliasing target KV caches & top-511 snapshots of sparse layers [25,29,33,37,41]
//   - Shared BF16 lm_head + sequential rank-128 logit_correction (slot_scale[7])
//     + optional confidence_head — zero host sync inside step=0..N-1 loop!
// ============================================================================

#include "hy41/engine.h"
#include "hy41/comm.h"
#include "hy41/kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace hy41 {

namespace detail {
int embed_lookup_bf16(const void* embed_table_bf16,
                      const int32_t* token_ids,
                      void* out_bf16,
                      int M,
                      int D,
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

int dfly_norm_concat_6144_bf16(const void* a_3072,
                               const void* wa_3072,
                               const void* b_3072,
                               const void* wb_3072,
                               void* out_6144,
                               float eps,
                               cudaStream_t s);

int dfly_init_block_meta(int32_t* out_ids,
                         int32_t* out_anchor,
                         int32_t* out_kv_len,
                         int32_t* out_prev_id,
                         int32_t bonus_token,
                         int32_t anchor_pos,
                         int N,
                         cudaStream_t s);

int bf16_add_inplace(void* dst_bf16, const void* add_bf16, size_t n, cudaStream_t s);
int bf16_add_out(const void* a_bf16, const void* b_bf16, void* out_bf16, size_t n, cudaStream_t s);
int fp32_to_bf16(const float* src_f32, void* dst_bf16, size_t n, cudaStream_t s);

// 64B device-resident launch metadata at byte offset 0 of sc.d_dfly_work,
// updated via ONE 64B pinned H2D memcpy before cudaGraphLaunch so ONE captured
// CUDA Graph serves all anchor_pos / bonus_token values with zero re-capture!
struct alignas(64) DflyLaunchMeta {
    int32_t ids[kDflyBlockSize]; // [bonus_token, MASK, ..., MASK]
    int32_t anchor_pos;          // Anchor position in KV cache
    int32_t kv_len;              // anchor_pos + N
    int32_t prev_id;             // Initial previous token (= bonus_token) for step 0
    int32_t pad[5];
};
static_assert(sizeof(DflyLaunchMeta) == 64, "DflyLaunchMeta must be 64B");

namespace {

struct DflyWorkLayout {
    DflyLaunchMeta* d_meta         = nullptr; // offset 0    (64 B)
    int32_t*        d_out_ids      = nullptr; // offset 256  (32 B)
    float*          d_conf         = nullptr; // offset 512  (32 B)
    void*           d_block_h      = nullptr; // [8, 3072] BF16
    void*           d_block_res    = nullptr; // [8, 3072] BF16
    void*           d_final_h      = nullptr; // [8, 3072] BF16
    void*           d_prev_embed   = nullptr; // [3072]    BF16
    void*           d_base_logits  = nullptr; // [8, 60416] BF16
    float*          d_corr_logits  = nullptr; // [60416]   F32
    void*           d_lc_in        = nullptr; // [6144]    BF16
    void*           d_lc_gate      = nullptr; // [1536]    BF16
    void*           d_lc_up        = nullptr; // [1536]    BF16
    void*           d_lc_act       = nullptr; // [1536]    BF16
    void*           d_lc_low_part  = nullptr; // [128]     BF16
    void*           d_lc_low       = nullptr; // [128]     BF16
    void*           d_fuse_scratch = nullptr; // [9216]    BF16
};

inline DflyWorkLayout build_dfly_work_layout(void* d_dfly_work, int vocab_local) {
    DflyWorkLayout L;
    uint8_t* work = reinterpret_cast<uint8_t*>(d_dfly_work);
    size_t off = 0;
    auto bump = [&](size_t bytes) -> void* {
        off = align_up(off, 256);
        void* p = work + off;
        off += bytes;
        return p;
    };
    L.d_meta         = reinterpret_cast<DflyLaunchMeta*>(bump(sizeof(DflyLaunchMeta)));
    L.d_out_ids      = reinterpret_cast<int32_t*>(bump(kDflyBlockSize * sizeof(int32_t)));
    L.d_conf         = reinterpret_cast<float*>(bump(kDflyBlockSize * sizeof(float)));
    L.d_block_h      = bump(static_cast<size_t>(kDflyBlockSize) * kHiddenSize * 2);
    L.d_block_res    = bump(static_cast<size_t>(kDflyBlockSize) * kHiddenSize * 2);
    L.d_final_h      = bump(static_cast<size_t>(kDflyBlockSize) * kHiddenSize * 2);
    L.d_prev_embed   = bump(static_cast<size_t>(kHiddenSize) * 2);
    L.d_base_logits  = bump(static_cast<size_t>(kDflyBlockSize) * vocab_local * 2);
    L.d_corr_logits  = reinterpret_cast<float*>(bump(static_cast<size_t>(vocab_local) * sizeof(float)));
    L.d_lc_in        = bump(static_cast<size_t>(2 * kHiddenSize) * 2);
    L.d_lc_gate      = bump(static_cast<size_t>(kDflyLogitCorrInter / 2) * 2);
    L.d_lc_up        = bump(static_cast<size_t>(kDflyLogitCorrInter / 2) * 2);
    L.d_lc_act       = bump(static_cast<size_t>(kDflyLogitCorrInter / 2) * 2);
    L.d_lc_low_part  = bump(static_cast<size_t>(kDflyLogitCorrRank) * 2);
    L.d_lc_low       = bump(static_cast<size_t>(kDflyLogitCorrRank) * 2);
    L.d_fuse_scratch = bump(static_cast<size_t>(3 * kHiddenSize) * 2);
    return L;
}

} // namespace

void* dfly_work_meta_ptr(void* d_dfly_work) {
    return build_dfly_work_layout(d_dfly_work, kVocabSize / 2).d_meta;
}

int32_t* dfly_work_out_ids_ptr(void* d_dfly_work) {
    return build_dfly_work_layout(d_dfly_work, kVocabSize / 2).d_out_ids;
}

float* dfly_work_conf_ptr(void* d_dfly_work) {
    return build_dfly_work_layout(d_dfly_work, kVocabSize / 2).d_conf;
}

// 100% CUDA-Graph-capturable 5-layer DFly2.1 + 5-step sequential logit-correction body:
//   - Zero host syncs, zero kv.ensure_slot_capacity, zero host-value metadata args
//   - Reads DflyLaunchMeta at dfly_work_meta_ptr(sc.d_dfly_work)
//   - Writes N greedy draft token IDs to dfly_work_out_ids_ptr(sc.d_dfly_work)
int hy41_dfly_draft_tp2_record_body(const ModelWeights& w,
                                    KVPool& kv,
                                    ActivationScratch& sc,
                                    CublasLtContext* lt,
                                    CommContext& comm,
                                    int slot_id,
                                    int N,
                                    bool compute_conf,
                                    cudaStream_t stream)
{
    const DflyWeights& dfly = w.dfly;
    const DflyWorkLayout L = build_dfly_work_layout(sc.d_dfly_work, w.vocab_local);

    int32_t* d_dfly_ids     = L.d_meta->ids;
    int32_t* d_dfly_anchor  = &L.d_meta->anchor_pos;
    int32_t* d_dfly_kv_len  = &L.d_meta->kv_len;
    int32_t* d_dfly_prev0   = &L.d_meta->prev_id;
    int32_t* d_dfly_out_ids = L.d_out_ids;
    float*   d_dfly_conf    = L.d_conf;

    // 1. Embed query block [bonus_token, MASK=120009, ..., MASK=120009] -> d_block_h [N, 3072] BF16
    int rc = embed_lookup_bf16(w.embed_tokens, d_dfly_ids, L.d_block_h, N, kHiddenSize, stream);
    if (rc != 0) return rc;

    // 2. MTP Fusion (fuse012): injects anchor target hidden into slots {0, 1, 2}
    rc = dfly_fuse012_bf16(lt,
                           L.d_block_h,
                           sc.d_dfly_anchor_h,
                           dfly.fuse_enorm,
                           dfly.fuse_hnorm,
                           dfly.fuse_eh_proj,
                           dfly.fuse_gate,
                           dfly.fuse_gate1,
                           dfly.fuse_gate2,
                           L.d_fuse_scratch,
                           N,
                           stream);
    if (rc != 0) return rc;

    // 3. 5 Single-Stream BF16 Dense MLA Decoder Layers (NO iHC, aliases target KV & top-k of [25,29,33,37,41])
    const int32_t* kv_pt = kv.d_kv_page_tables + static_cast<size_t>(slot_id) * kv.max_pages_per_slot;
    uint16_t* d_c_kv = reinterpret_cast<uint16_t*>(sc.d_x_lat);
    uint16_t* d_k_pe = d_c_kv + static_cast<size_t>(N) * kKvLoraRank;

    for (int d = 0; d < kDflyNumLayers; ++d) {
        const DflyLayerWeights& dl = dfly.layers[d];
        const int H_local = dl.num_heads_local; // 16 in TP2
        const int s_idx = dl.target_sparse_idx; // {7, 8, 9, 10, 11}
        uint8_t* layer_kv = kv.d_sparse_kv + static_cast<size_t>(s_idx) * kv.num_sparse_pages * kKvPageBytes;

        // Save pre-attention residual
        CUDA_CHECK_RET(cudaMemcpyAsync(L.d_block_res, L.d_block_h,
                                       static_cast<size_t>(N) * kHiddenSize * sizeof(uint16_t),
                                       cudaMemcpyDeviceToDevice, stream));

        // 3A. Pre-Attention RMSNorm (eps = 1e-5)
        rc = rms_norm_bf16(L.d_block_h, dl.input_norm, sc.d_x_norm, N, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;

        // 3B. MLA Q/KV LoRA + Norms + Interleaved RoPE (theta = 1e7)
        rc = cublaslt_bf16_gemm(lt, dl.q_a_proj, sc.d_x_norm, sc.d_q_b,
                                N, kQLoraRank, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_q_b, dl.q_a_layernorm, sc.d_q_c, N, kQLoraRank, kRmsNormEps, stream);
        if (rc != 0) return rc;

        rc = cublaslt_bf16_gemm(lt, dl.kv_a_proj, sc.d_x_norm, sc.d_kv_a,
                                N, kKvAbsorbedDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = split_kv_a_and_norm_bf16(sc.d_kv_a, dl.kv_a_layernorm, d_c_kv, d_k_pe,
                                      N, kRmsNormEps, stream);
        if (rc != 0) return rc;

        rc = cublaslt_bf16_gemm(lt, dl.q_b_proj, sc.d_q_c, sc.d_q_b,
                                N, H_local * kQkHeadDim, kQLoraRank, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        rc = interleaved_rope_qk_graph(sc.d_q_b, d_k_pe, d_dfly_anchor,
                                       N, H_local, kQkHeadDim, kQkNopeDim,
                                       kRopeThetaSparse, stream);
        if (rc != 0) return rc;

        // 3C. Write DFly query-block KV into aliased target sparse layer slots [anchor .. anchor + N - 1]
        rc = kv_write_fp8_ds_mla_graph(d_c_kv, d_k_pe, layer_kv, kv_pt, d_dfly_anchor, N, stream);
        if (rc != 0) return rc;

        // 3D. Elementwise Gated MLA linear_gate(x_norm)
        rc = cublaslt_bf16_gemm(lt, dl.linear_gate, sc.d_x_norm, sc.d_linear_gate,
                                N, H_local * kVHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        // 3E. Absorbed Q -> Sparse MLA reusing target layer's top-511 snapshot + causal self-block -> Absorbed O
        rc = mla_extract_q_nope_mhd_to_hmd(sc.d_q_b, sc.d_attn_out, N, H_local, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_bmm(lt,
                               sc.d_attn_out, static_cast<int64_t>(N) * kQkNopeDim,
                               dl.w_uk,       static_cast<int64_t>(kQkNopeDim) * kKvLoraRank,
                               sc.d_attn_lat, static_cast<int64_t>(N) * kKvLoraRank,
                               H_local, N, kKvLoraRank, kQkNopeDim, /*trans_b=*/false, stream);
        if (rc != 0) return rc;
        rc = mla_pack_q_abs_hmd_to_mhd(sc.d_attn_lat, sc.d_q_b, sc.d_q_abs, N, H_local, stream);
        if (rc != 0) return rc;

        const int32_t* snap_top511 = sc.d_dfly_topk_snap + static_cast<size_t>(d) * kIdxGroupBudget;
        rc = sparse_mla_decode_fp8_sink_graph(sc.d_q_abs, layer_kv, kv_pt, snap_top511,
                                              d_dfly_kv_len, dl.learnable_sink,
                                              sc.d_attn_lat, sc.d_idx_work,
                                              N, H_local, kAttnSoftmaxScale, stream, d_dfly_anchor);
        if (rc != 0) return rc;

        rc = mla_transpose_mhd_to_hmd(sc.d_attn_lat, sc.d_q_abs, N, H_local, kKvLoraRank, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_bmm(lt,
                               sc.d_q_abs, static_cast<int64_t>(N) * kKvLoraRank,
                               dl.w_uv,    static_cast<int64_t>(kVHeadDim) * kKvLoraRank,
                               sc.d_q_b,   static_cast<int64_t>(N) * kVHeadDim,
                               H_local, N, kVHeadDim, kKvLoraRank, /*trans_b=*/true, stream);
        if (rc != 0) return rc;
        rc = mla_transpose_hmd_to_mhd(sc.d_q_b, sc.d_attn_out, N, H_local, kVHeadDim, stream);
        if (rc != 0) return rc;

        // 3F. Gated MLA + o_proj + AllReduce + post_proj_norm + single-stream residual add
        rc = gated_mla_sigmoid_mul(sc.d_attn_out, sc.d_linear_gate, N, H_local * kVHeadDim, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, dl.o_proj, sc.d_attn_out, sc.d_sub_out,
                                N, kHiddenSize, H_local * kVHeadDim, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        if (dl.post_proj_norm != nullptr) {
            rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, dl.post_proj_norm,
                                                   sc.d_sub_out_ar, N, kHiddenSize, kRmsNormEps, stream);
        } else {
            rc = comm_allreduce_bf16(comm, sc.d_sub_out, sc.d_sub_out_ar, N * kHiddenSize, stream);
        }
        if (rc != 0) return rc;

        rc = bf16_add_inplace(L.d_block_res, sc.d_sub_out_ar,
                              static_cast<size_t>(N) * kHiddenSize, stream);
        if (rc != 0) return rc;

        // 3G. Post-Attn RMSNorm + Dense Unclamped BF16 SwiGLU MLP (9216 -> 4608/GPU) + AR + residual
        rc = rms_norm_bf16(L.d_block_res, dl.post_attn_norm, sc.d_x_norm, N, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;

        const int I_local = kDflyIntermediate / 2; // 4608
        rc = cublaslt_bf16_gemm(lt, dl.mlp_gate_proj, sc.d_x_norm, sc.d_mlp_gate,
                                N, I_local, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, dl.mlp_up_proj, sc.d_x_norm, sc.d_mlp_up,
                                N, I_local, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, N, I_local, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, dl.mlp_down_proj, sc.d_mlp_act, sc.d_sub_out,
                                N, kHiddenSize, I_local, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        if (dl.post_fc2_norm != nullptr) {
            rc = comm_allreduce_bf16_sandwich_norm(comm, sc.d_sub_out, dl.post_fc2_norm,
                                                   sc.d_sub_out_ar, N, kHiddenSize, kRmsNormEps, stream);
        } else {
            rc = comm_allreduce_bf16(comm, sc.d_sub_out, sc.d_sub_out_ar, N * kHiddenSize, stream);
        }
        if (rc != 0) return rc;

        rc = bf16_add_out(L.d_block_res, sc.d_sub_out_ar, L.d_block_h,
                          static_cast<size_t>(N) * kHiddenSize, stream);
        if (rc != 0) return rc;
    }

    // 4. Final Norm -> d_final_h [N, 3072] BF16
    rc = rms_norm_bf16(L.d_block_h, dfly.final_norm, L.d_final_h, N, kHiddenSize, kRmsNormEps, stream);
    if (rc != 0) return rc;

    // 5. Parallel Base Logits via shared target lm_head (BF16 output matching dfly_enable_lm_head_fp32=false!)
    if (!w.lm_head_is_fp32) {
        rc = cublaslt_bf16_gemm(lt, w.lm_head, L.d_final_h, L.d_base_logits,
                                N, w.vocab_local, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
    } else {
        rc = lm_head_bf16_to_fp32(lt, w.lm_head, true, L.d_final_h, sc.d_logits_local,
                                  N, w.vocab_local, stream);
        if (rc != 0) return rc;
        rc = fp32_to_bf16(sc.d_logits_local, L.d_base_logits,
                          static_cast<size_t>(N) * w.vocab_local, stream);
        if (rc != 0) return rc;
    }

    // 6. Sequential Rank-128 Logit Correction + Optional Confidence Head + Distributed TP2 Argmax
    //    Writes directly to d_dfly_out_ids[step] (0 D2D copies, 0 host syncs, 100% Graph-safe!)
    const int lc_inter_local = kDflyLogitCorrInter / 2; // 1536
    for (int step = 0; step < N; ++step) {
        const uint16_t* h_step = reinterpret_cast<const uint16_t*>(L.d_final_h)
                               + static_cast<size_t>(step) * kHiddenSize;
        const uint16_t* base_step = reinterpret_cast<const uint16_t*>(L.d_base_logits)
                                  + static_cast<size_t>(step) * w.vocab_local;
        const int32_t* prev_ptr = (step == 0) ? d_dfly_prev0 : (d_dfly_out_ids + (step - 1));

        // 6A. Embed previous token ID (bonus_token on step 0, draft[step-1] thereafter)
        rc = embed_lookup_bf16(w.embed_tokens, prev_ptr, L.d_prev_embed, 1, kHiddenSize, stream);
        if (rc != 0) return rc;

        // 6B. [RMSNorm(h_step, lc_hidden_norm) || RMSNorm(embed(prev), lc_embed_norm)] -> [6144]
        rc = dfly_norm_concat_6144_bf16(h_step, dfly.lc_hidden_norm,
                                        L.d_prev_embed, dfly.lc_embed_norm,
                                        L.d_lc_in, kRmsNormEps, stream);
        if (rc != 0) return rc;

        // 6C. SwiGLU MLP (6144 -> 1536/GPU -> 128 + AR)
        rc = cublaslt_bf16_gemm(lt, dfly.lc_gate_proj, L.d_lc_in, L.d_lc_gate,
                                1, lc_inter_local, 2 * kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, dfly.lc_up_proj, L.d_lc_in, L.d_lc_up,
                                1, lc_inter_local, 2 * kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = unclamped_swiglu_bf16(L.d_lc_gate, L.d_lc_up, L.d_lc_act, 1, lc_inter_local, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, dfly.lc_down_proj, L.d_lc_act, L.d_lc_low_part,
                                1, kDflyLogitCorrRank, lc_inter_local, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = comm_allreduce_bf16(comm, L.d_lc_low_part, L.d_lc_low, kDflyLogitCorrRank, stream);
        if (rc != 0) return rc;

        // 6D. Add low-rank logit correction (+ optional confidence head)
        rc = dfly_logit_correction_fp32(lt,
                                        base_step,
                                        L.d_lc_low,
                                        dfly.lc_out_proj,
                                        dfly.h_slot_scale[step],
                                        L.d_corr_logits,
                                        w.vocab_local,
                                        stream,
                                        h_step,
                                        dfly.conf_proj_weight,
                                        dfly.conf_proj_bias,
                                        compute_conf ? (d_dfly_conf + step) : nullptr);
        if (rc != 0) return rc;

        // 6E. Distributed TP2 Greedy Argmax -> d_dfly_out_ids[step]
        rc = argmax_local_fp32(L.d_corr_logits, sc.d_argmax_val, sc.d_argmax_id,
                               /*M=*/1, w.vocab_local, w.vocab_offset, stream);
        if (rc != 0) return rc;
        rc = comm_argmax_tp2(comm, sc.d_argmax_val, sc.d_argmax_id, d_dfly_out_ids + step, /*M=*/1, stream);
        if (rc != 0) return rc;
    }

    return 0;
}

} // namespace detail

int hy41_dfly_draft_tp2(int rank,
                        const ModelWeights& w,
                        KVPool& kv,
                        ActivationScratch& sc,
                        CublasLtContext* lt,
                        CommContext& comm,
                        int slot_id,
                        int anchor_pos,
                        int32_t bonus_token,
                        int num_spec,
                        int32_t* out_draft_tokens_host,
                        float* out_confidences_host,
                        cudaStream_t stream)
{
    if (!w.dfly.loaded) {
        std::fprintf(stderr, "[HY41 DFly] Attempted to draft with dfly.loaded == false\n");
        return -1;
    }
    if (!sc.d_dfly_work || !sc.d_dfly_anchor_h || !sc.d_dfly_topk_snap) {
        std::fprintf(stderr, "[HY41 DFly] Missing DFly scratch buffers in ActivationScratch\n");
        return -1;
    }
    if (num_spec < 1 || num_spec > kDflyMaxSlots) {
        std::fprintf(stderr, "[HY41 DFly] num_spec=%d out of range [1..%d]\n", num_spec, kDflyMaxSlots);
        return -1;
    }

    const int N = num_spec;
    int rc = kv.ensure_slot_capacity(slot_id, anchor_pos + N, stream);
    if (rc != 0) return rc;

    auto* d_meta = reinterpret_cast<detail::DflyLaunchMeta*>(detail::dfly_work_meta_ptr(sc.d_dfly_work));
    rc = detail::dfly_init_block_meta(d_meta->ids, &d_meta->anchor_pos, &d_meta->kv_len, &d_meta->prev_id,
                                      bonus_token, anchor_pos, N, stream);
    if (rc != 0) return rc;

    const bool compute_conf = (out_confidences_host != nullptr);
    rc = detail::hy41_dfly_draft_tp2_record_body(w, kv, sc, lt, comm, slot_id, N, compute_conf, stream);
    if (rc != 0) return rc;

    if (rank == 0 && out_draft_tokens_host != nullptr) {
        CUDA_CHECK_RET(cudaMemcpyAsync(out_draft_tokens_host,
                                       detail::dfly_work_out_ids_ptr(sc.d_dfly_work),
                                       static_cast<size_t>(N) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
    }
    if (rank == 0 && out_confidences_host != nullptr) {
        CUDA_CHECK_RET(cudaMemcpyAsync(out_confidences_host,
                                       detail::dfly_work_conf_ptr(sc.d_dfly_work),
                                       static_cast<size_t>(N) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK_RET(cudaStreamSynchronize(stream));
    return 0;
}

} // namespace hy41
