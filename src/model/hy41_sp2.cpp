// ============================================================================
// Hy4.1-flash Sequence-Parallel (SP2) Prefill Layer Forward
//   Breakthrough 3: Replicated-Dense SP2 cuts 8K Prefill PCIe traffic by ~7.4x!
//     - Rank 0 owns tokens [0 .. M_sp - 1], Rank 1 owns [M_sp .. 2*M_sp - 1]
//     - Engram (4L): 0 B PCIe AR (each GPU runs replicated 16-head proj on M_sp)
//     - SWA (30L):   336 KiB bidirectional tail halo sync -> 0 B o_proj AR!
//     - Sparse (12L): compressed 656 B/tok KV + 256 B/tok k_tok AllGather so
//       both GPUs hold 100% identical full KV + IndexPool -> 0 B o_proj AR!
//     - L0 Dense MLP: 0 B PCIe AR (replicated full 13824 NVFP4 on M_sp)
//     - L1..41 LatentMoE: local replicated Shared Expert + Latent-1536 AllGather
//       -> TP2 Routed 512E PTX MoE -> Latent-1536 ReduceScatter -> local up_proj
//       + local combine_output_norm!
// ============================================================================

#include "hy41/engine.h"
#include "hy41/comm.h"
#include "hy41/engram.h"
#include "hy41/kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>

namespace hy41 {

namespace detail {
// Optional zero-overhead SP2 diagnostic hook (used ONLY by test_oracle_tvd0 Gate C bisector)
using Sp2DiagHookFn = std::function<void(int rank,
                                         const char* name,
                                         const void* d_ptr,
                                         int rows_per_tok,
                                         int M_sp,
                                         int cols,
                                         cudaStream_t stream)>;

static const Sp2DiagHookFn* g_sp2_diag_hook = nullptr;

void set_sp2_diag_hook(const Sp2DiagHookFn* fn) {
    g_sp2_diag_hook = fn;
}

const Sp2DiagHookFn* get_sp2_diag_hook() {
    return g_sp2_diag_hook;
}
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

int sp2_scatter_paged_kv_656b(const uint8_t* linear_src,
                              uint8_t* paged_dst,
                              const int32_t* slot_mapping,
                              int M,
                              cudaStream_t s);

int sp2_iota_i32(int32_t* out, int M, cudaStream_t s);

// SP2 Single-Layer Forward:
//   - `chunk_start_pos` is logical position of token 0 of the full `M`-token chunk
//   - `M = 2 * M_sp` (`M >= 256`, `M % 2 == 0`), each rank holds `M_sp` tokens in `sc.d_R_h4`
//   - `sc.d_positions` holds ALL `M` positions `[chunk_start_pos .. chunk_start_pos + M - 1]`
//   - `sc.d_slot_mapping` holds ALL `M` sparse KV physical slots
int hy41_layer_forward_sp2(int rank,
                           const LayerWeights& w,
                           KVPool& kv,
                           ActivationScratch& sc,
                           CublasLtContext* lt,
                           CommContext& comm,
                           int slot_id,
                           int chunk_start_pos,
                           int M,
                           bool use_ptx_moe,
                           bool capture_dfly_snap,
                           cudaStream_t stream)
{
    if (!w.sp2.valid || M < 256 || (M & 1) != 0) {
        std::fprintf(stderr, "[HY41 SP2] Invalid SP2 call (valid=%d, M=%d)\n",
                     w.sp2.valid ? 1 : 0, M);
        return -1;
    }

    const int M_sp = M / 2;
    const int local_start_pos = chunk_start_pos + rank * M_sp;
    const int32_t* d_pos_local = sc.d_positions + rank * M_sp;
    const Sp2ReplicatedLayerWeights& sp = w.sp2;
    int rc = 0;

    // ========================================================================
    // 1. FP8 Engram (0 B PCIe AR! Each rank runs full 16-head replicated proj)
    // ========================================================================
    const Sp2DiagHookFn* diag = g_sp2_diag_hook;
    if (w.has_engram) {
        const int eslot = kLayerToEngramIdx[w.layer_id];
        if (eslot >= 0 && sc.engram_stage[eslot].num_tokens == M_sp) {
            rc = engram_wait_and_apply_gpu(sc.engram_stage[eslot],
                                           sp.engram_full,
                                           lt,
                                           /*comm=*/nullptr, // Replicated -> ZERO AllReduce!
                                           sc.d_R_h4,
                                           sc.d_engram_work,
                                           stream);
            if (rc != 0) return rc;
        }
        if (diag && *diag) {
            if (w.layer_id == 1)       (*diag)(rank, "layer1_engram_out",  sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
            else if (w.layer_id == 11) (*diag)(rank, "layer11_engram_out", sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
            else if (w.layer_id == 21) (*diag)(rank, "layer21_engram_out", sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
            else if (w.layer_id == 31) (*diag)(rank, "layer31_engram_out", sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        }
    }

    // ========================================================================
    // 2. Attention Pre-iHC + Input Norm + MLA LoRA + RoPE (M_sp tokens, H_full)
    // ========================================================================
    rc = ihc_pre_collapse_norm(sc.d_R_h4,
                               w.hc_attn.hc_fn,
                               w.hc_attn.hc_scale,
                               w.hc_attn.hc_base,
                               w.input_norm,
                               sc.d_x_norm,
                               sc.d_hc_post,
                               M_sp,
                               stream);
    if (rc != 0) return rc;

    const AttnLayerWeights& aw = w.attn;
    const int H_full = aw.num_heads_full; // 32 (Sparse) or 64 (SWA)

    rc = cublaslt_bf16_gemm(lt, aw.q_a_proj, sc.d_x_norm, sc.d_q_b,
                            M_sp, kQLoraRank, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;
    rc = rms_norm_bf16(sc.d_q_b, aw.q_a_layernorm, sc.d_q_c, M_sp, kQLoraRank, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, aw.kv_a_proj, sc.d_x_norm, sc.d_kv_a,
                            M_sp, kKvAbsorbedDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    uint16_t* d_c_kv = reinterpret_cast<uint16_t*>(sc.d_x_lat);
    uint16_t* d_k_pe = d_c_kv + static_cast<size_t>(M_sp) * kKvLoraRank;
    rc = split_kv_a_and_norm_bf16(sc.d_kv_a, aw.kv_a_layernorm, d_c_kv, d_k_pe, M_sp, kRmsNormEps, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, sp.q_b_proj, sc.d_q_c, sc.d_q_b,
                            M_sp, H_full * kQkHeadDim, kQLoraRank, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    rc = interleaved_rope_qk(sc.d_q_b, d_k_pe, d_pos_local,
                             M_sp, H_full, kQkHeadDim, kQkNopeDim, aw.rope_theta, stream);
    if (rc != 0) return rc;

    rc = cublaslt_bf16_gemm(lt, sp.linear_gate, sc.d_x_norm, sc.d_linear_gate,
                            M_sp, H_full * kVHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;

    // ========================================================================
    // 3. Attention Core (Full H_full heads on M_sp tokens -> ZERO o_proj AR!)
    // ========================================================================
    bool gate_already_fused = false;

    if (aw.is_sparse) {
        const int s_idx = kLayerToSparseIdx[w.layer_id];
        uint8_t* layer_kv = kv.d_sparse_kv
                          + static_cast<size_t>(s_idx) * kv.num_sparse_pages * kKvPageBytes;
        const int32_t* kv_pt = kv.d_kv_page_tables
                             + static_cast<size_t>(slot_id) * kv.max_pages_per_slot;

        // 3A. Pack local M_sp compressed KV -> AllGather full M KV -> scatter into paged KV on both GPUs
        uint8_t* moe_tmp = reinterpret_cast<uint8_t*>(sc.d_moe_work);
        size_t off = 0;
        auto bump_moe = [&](size_t bytes) -> uint8_t* {
            off = align_up(off, 256);
            uint8_t* p = moe_tmp + off;
            off += bytes;
            return p;
        };

        const size_t kv_half_bytes = static_cast<size_t>(M_sp) * kFp8DsMlaBytesPerTok;
        int32_t* d_iota = reinterpret_cast<int32_t*>(bump_moe(static_cast<size_t>(M_sp) * sizeof(int32_t)));
        uint8_t* d_kv_local = bump_moe(kv_half_bytes);
        uint8_t* d_kv_full  = bump_moe(2 * kv_half_bytes);

        rc = sp2_iota_i32(d_iota, M_sp, stream);
        if (rc != 0) return rc;
        rc = kv_write_fp8_ds_mla(d_c_kv, d_k_pe, d_kv_local, d_iota, M_sp, stream);
        if (rc != 0) return rc;
        rc = comm_allgather(comm, d_kv_local, d_kv_full, kv_half_bytes, stream);
        if (rc != 0) return rc;
        rc = sp2_scatter_paged_kv_656b(d_kv_full, layer_kv, sc.d_slot_mapping, M, stream);
        if (rc != 0) return rc;

        // 3B. IndexPool: compute local k_tok [M_sp, 128] -> AllGather full [M, 128] -> identical pool update
        const IndexerLayerWeights& iw = aw.indexer;
        void* d_k_tok_local = bump_moe(static_cast<size_t>(M_sp) * kIdxHeadDim * sizeof(uint16_t));
        rc = cublaslt_bf16_gemm(lt, iw.token_key_proj, sc.d_x_norm, sc.d_idx_q_bf16,
                                M_sp, kIdxHeadDim, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_idx_q_bf16, iw.token_key_norm, d_k_tok_local,
                           M_sp, kIdxHeadDim, kRmsNormEps, stream);
        if (rc != 0) return rc;
        rc = comm_allgather(comm, d_k_tok_local, sc.d_idx_k_bf16,
                            static_cast<size_t>(M_sp) * kIdxHeadDim * sizeof(uint16_t), stream);
        if (rc != 0) return rc;

        const int first_group_id = chunk_start_pos / kIdxCompressRatio;
        const int end_group_id = (chunk_start_pos + M) / kIdxCompressRatio;
        const int num_new_groups = end_group_id - first_group_id;

        float* tail_ring = kv.d_idx_tail_cache
                         + (static_cast<size_t>(s_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                           * kIdxTailRingCap * kIdxTailEntryFloats;
        void* d_k_4grp = bump_moe(static_cast<size_t>(std::max(1, num_new_groups))
                                  * kIdxCompressRatio * kIdxHeadDim * sizeof(uint16_t));
        int32_t* d_grp_pos = reinterpret_cast<int32_t*>(
            bump_moe(static_cast<size_t>(std::max(1, num_new_groups)) * sizeof(int32_t)));

        rc = indexer_assemble_groups_and_update_tail(
            sc.d_idx_k_bf16, tail_ring, d_k_4grp, d_grp_pos,
            chunk_start_pos, M, first_group_id, num_new_groups, stream);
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

        // 3C. Local M_sp Indexer Q + Top-511 + Full-32-Head Sparse MLA
        rc = cublaslt_bf16_gemm(lt, iw.query_proj, sc.d_q_c, sc.d_idx_q_bf16,
                                M_sp, kIdxNumHeads * kIdxHeadDim, kQLoraRank,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, iw.head_weight_proj, sc.d_x_norm, sc.d_idx_hw_bf16,
                                M_sp, kIdxNumHeads, kHiddenSize,
                                /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;
        rc = indexer_q_fwht_fp8(sc.d_idx_q_bf16, sc.d_idx_hw_bf16, d_pos_local,
                                sc.d_idx_q_fp8, sc.d_idx_w_eff, M_sp, stream);
        if (rc != 0) return rc;
        rc = indexer_score_topk511(sc.d_idx_q_fp8, sc.d_idx_w_eff, layer_idx_pool, idx_pt,
                                   d_pos_local, sc.d_idx_top511, sc.d_idx_work, M_sp, stream);
        if (rc != 0) return rc;

        // Capture final token's DFly top-511 snapshot (lives on Rank 1 at local row M_sp - 1!)
        if (capture_dfly_snap && sc.d_dfly_topk_snap != nullptr) {
            int dfly_slot = -1;
            for (int d = 0; d < kDflyNumLayers; ++d) {
                if (kDflyTargetSparseLayers[d] == w.layer_id) { dfly_slot = d; break; }
            }
            if (dfly_slot >= 0 && rank == 1) {
                CUDA_CHECK_RET(cudaMemcpyAsync(
                    sc.d_dfly_topk_snap + static_cast<size_t>(dfly_slot) * kIdxGroupBudget,
                    sc.d_idx_top511 + static_cast<size_t>(M_sp - 1) * kIdxGroupBudget,
                    static_cast<size_t>(kIdxGroupBudget) * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        // Absorbed Q (H_full = 32) -> Sparse MLA -> Absorbed O (H_full = 32)
        rc = mla_extract_q_nope_mhd_to_hmd(sc.d_q_b, sc.d_attn_out, M_sp, H_full, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_bmm(lt,
                               sc.d_attn_out, static_cast<int64_t>(M_sp) * kQkNopeDim,
                               sp.w_uk,       static_cast<int64_t>(kQkNopeDim) * kKvLoraRank,
                               sc.d_attn_lat, static_cast<int64_t>(M_sp) * kKvLoraRank,
                               H_full, M_sp, kKvLoraRank, kQkNopeDim, /*trans_b=*/false, stream);
        if (rc != 0) return rc;
        rc = mla_pack_q_abs_hmd_to_mhd(sc.d_attn_lat, sc.d_q_b, sc.d_q_abs, M_sp, H_full, stream);
        if (rc != 0) return rc;

        rc = sparse_mla_prefill_sink(sc.d_q_abs, layer_kv, kv_pt, sc.d_idx_top511,
                                     d_pos_local, sp.learnable_sink,
                                     sc.d_attn_lat, M_sp, H_full, kAttnSoftmaxScale, stream);
        if (rc != 0) return rc;

        rc = mla_transpose_mhd_to_hmd(sc.d_attn_lat, sc.d_q_abs, M_sp, H_full, kKvLoraRank, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_bmm(lt,
                               sc.d_q_abs, static_cast<int64_t>(M_sp) * kKvLoraRank,
                               sp.w_uv,    static_cast<int64_t>(kVHeadDim) * kKvLoraRank,
                               sc.d_q_b,   static_cast<int64_t>(M_sp) * kVHeadDim,
                               H_full, M_sp, kVHeadDim, kKvLoraRank, /*trans_b=*/true, stream);
        if (rc != 0) return rc;
        rc = mla_transpose_hmd_to_mhd(sc.d_q_b, sc.d_attn_out, M_sp, H_full, kVHeadDim, stream);
        if (rc != 0) return rc;
    } else {
        // SWA Layer (30L, H_full = 64, window = 512):
        //   Exchange ONLY 336 KiB trailing tail halo between GPU 0 & GPU 1 -> 0 B o_proj AR!
        const int swa_idx = kLayerToSwaIdx[w.layer_id];
        uint8_t* swa_ring = kv.d_swa_rings
                          + (static_cast<size_t>(swa_idx) * kv.max_slots + static_cast<size_t>(slot_id))
                            * kv.swa_circular_cap * kFp8DsMlaBytesPerTok;

        const int halo = std::min(M_sp, kSwaWindow - 1); // <= 511
        const size_t halo_bytes = static_cast<size_t>(halo) * kFp8DsMlaBytesPerTok;

        uint8_t* idx_tmp = reinterpret_cast<uint8_t*>(sc.d_idx_work); // 48 MiB
        uint8_t* moe_tmp = reinterpret_cast<uint8_t*>(sc.d_moe_work); // >= 256 MiB

        int32_t*  d_swa_slots  = reinterpret_cast<int32_t*>(idx_tmp);
        uint8_t*  d_halo_local = idx_tmp + (64ULL << 10);
        uint8_t*  d_halo_both  = idx_tmp + (512ULL << 10);
        uint16_t* d_c_kv_all   = reinterpret_cast<uint16_t*>(idx_tmp + (2ULL << 20)); // <= 2.00 MiB (2047*512*2)
        uint16_t* d_k_pe_all   = reinterpret_cast<uint16_t*>(idx_tmp + (6ULL << 20)); // <= 0.25 MiB (2047*64*2)

        // Pack each rank's trailing `halo` tokens into contiguous fp8_ds_mla & AllGather (336 KiB!)
        rc = sp2_iota_i32(d_swa_slots, halo, stream);
        if (rc != 0) return rc;
        const int tail_off = M_sp - halo;
        rc = kv_write_fp8_ds_mla(d_c_kv + static_cast<size_t>(tail_off) * kKvLoraRank,
                                 d_k_pe + static_cast<size_t>(tail_off) * kQkRopeDim,
                                 d_halo_local, d_swa_slots, halo, stream);
        if (rc != 0) return rc;
        rc = comm_allgather(comm, d_halo_local, d_halo_both, halo_bytes, stream);
        if (rc != 0) return rc;

        // Rank 1 installs Rank 0's trailing `halo` tokens as its SWA boundary prefix BEFORE FlashSWA-2!
        if (rank == 1 && halo > 0) {
            const int r0_tail_pos = chunk_start_pos + M_sp - halo;
            rc = compute_swa_prefix_slots(d_swa_slots, r0_tail_pos, halo, kv.swa_circular_cap, stream);
            if (rc != 0) return rc;
            rc = sp2_scatter_paged_kv_656b(d_halo_both, swa_ring, d_swa_slots, halo, stream);
            if (rc != 0) return rc;
        }

        // Phase 2.5 Mega-Tile FlashSWA-2 (H_full = 64, M_sub = 1536 -> kv_len <= 2047 -> 248 MiB in d_moe_work):
        //   Cuts M_sp=4096 from 32 tiles (960 launches, 4.44x kv_b recompute) -> 3 tiles (90 launches, 1.22x)!
        constexpr int kSp2SwaSub = 1536;
        uint16_t* d_kv_b_out = reinterpret_cast<uint16_t*>(moe_tmp);                   // <= 111.95 MiB (res 116 MiB)
        uint16_t* d_K_exp    = reinterpret_cast<uint16_t*>(moe_tmp + (116ULL << 20));  // <=  63.97 MiB (res  68 MiB)
        uint16_t* d_V_exp    = reinterpret_cast<uint16_t*>(moe_tmp + (184ULL << 20));  // <=  63.97 MiB (end 248 MiB)

        for (int sub = 0; sub < M_sp; sub += kSp2SwaSub) {
            const int m_sub = std::min(kSp2SwaSub, M_sp - sub);
            const int sub_start = local_start_pos + sub;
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
                d_c_kv + static_cast<size_t>(sub) * kKvLoraRank,
                static_cast<size_t>(m_sub) * kKvLoraRank * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK_RET(cudaMemcpyAsync(
                d_k_pe_all + static_cast<size_t>(kv_prefix) * kQkRopeDim,
                d_k_pe + static_cast<size_t>(sub) * kQkRopeDim,
                static_cast<size_t>(m_sub) * kQkRopeDim * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, stream));

            rc = cublaslt_bf16_gemm(lt, sp.kv_b_proj, d_c_kv_all, d_kv_b_out,
                                    kv_len, H_full * (kQkNopeDim + kVHeadDim), kKvLoraRank,
                                    /*out_fp32=*/false, 0.0f, stream);
            if (rc != 0) return rc;
            rc = unpack_swa_kv_b_with_kpe(d_kv_b_out, d_k_pe_all, d_K_exp, d_V_exp,
                                          kv_len, H_full, stream);
            if (rc != 0) return rc;

            const uint16_t* Q_sub = reinterpret_cast<const uint16_t*>(sc.d_q_b)
                                  + static_cast<size_t>(sub) * H_full * kQkHeadDim;
            const uint16_t* gate_sub = reinterpret_cast<const uint16_t*>(sc.d_linear_gate)
                                     + static_cast<size_t>(sub) * H_full * kVHeadDim;
            uint16_t* O_sub = reinterpret_cast<uint16_t*>(sc.d_attn_out)
                            + static_cast<size_t>(sub) * H_full * kVHeadDim;
            rc = swa_prefill_bf16_sink(Q_sub, d_K_exp, d_V_exp, sp.learnable_sink,
                                       gate_sub, O_sub, m_sub, H_full, kv_prefix,
                                       kSwaWindow, kAttnSoftmaxScale, stream);
            if (rc != 0) return rc;

            // Guard circular-ring write to <= swa_circular_cap (1024) trailing tokens so
            // parallel CTAs NEVER race on duplicate (pos % 1024) ring slots!
            const int write_n = std::min(m_sub, kv.swa_circular_cap);
            const int write_off = sub + (m_sub - write_n);
            rc = compute_swa_slot_mapping(d_pos_local + write_off, d_swa_slots, write_n,
                                          kv.swa_circular_cap, stream);
            if (rc != 0) return rc;
            rc = kv_write_fp8_ds_mla(d_c_kv + static_cast<size_t>(write_off) * kKvLoraRank,
                                     d_k_pe + static_cast<size_t>(write_off) * kQkRopeDim,
                                     swa_ring, d_swa_slots, write_n, stream);
            if (rc != 0) return rc;
        }

        // Rank 0 installs Rank 1's trailing `halo` tokens so BOTH GPUs end with identical SWA tails!
        if (rank == 0 && halo > 0) {
            const int r1_tail_pos = chunk_start_pos + M - halo;
            rc = compute_swa_prefix_slots(d_swa_slots, r1_tail_pos, halo, kv.swa_circular_cap, stream);
            if (rc != 0) return rc;
            rc = sp2_scatter_paged_kv_656b(d_halo_both + halo_bytes, swa_ring, d_swa_slots, halo, stream);
            if (rc != 0) return rc;
        }
        gate_already_fused = true;
    }

    // ========================================================================
    // 4. Local Full o_proj + Local post_proj_norm (ZERO AllReduce!) + iHC Post
    // ========================================================================
    if (!gate_already_fused) {
        rc = gated_mla_sigmoid_mul(sc.d_attn_out, sc.d_linear_gate, M_sp, H_full * kVHeadDim, stream);
        if (rc != 0) return rc;
    }

    rc = cublaslt_bf16_gemm(lt, sp.o_proj, sc.d_attn_out, sc.d_sub_out,
                            M_sp, kHiddenSize, H_full * kVHeadDim, /*out_fp32=*/false, 0.0f, stream);
    if (rc != 0) return rc;
    rc = rms_norm_bf16(sc.d_sub_out, aw.post_proj_norm, sc.d_sub_out_ar,
                       M_sp, kHiddenSize, kRmsNormEps, stream);
    if (rc != 0) return rc;
    if (diag && *diag) {
        if (w.layer_id == 0)      (*diag)(rank, "layer0_self_attn_out",      sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 1) (*diag)(rank, "layer1_attn_out",           sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 2) (*diag)(rank, "layer2_swa_attn_out",       sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 5) (*diag)(rank, "layer5_indexpool_attn_out", sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
    }
    rc = ihc_post_scatter(sc.d_R_h4, sc.d_sub_out_ar, sc.d_hc_post, M_sp, stream);
    if (rc != 0) return rc;

    // ========================================================================
    // 5. MLP Pre-iHC + Post-Attention Norm (M_sp tokens)
    // ========================================================================
    rc = ihc_pre_collapse_norm(sc.d_R_h4,
                               w.hc_mlp.hc_fn,
                               w.hc_mlp.hc_scale,
                               w.hc_mlp.hc_base,
                               w.post_attn_norm,
                               sc.d_x_norm,
                               sc.d_hc_post,
                               M_sp,
                               stream);
    if (rc != 0) return rc;

    // ========================================================================
    // 6. Layer 0 Replicated Dense NVFP4 (ZERO AR) OR L1..41 Latent-Space SP2 MoE
    // ========================================================================
    if (!w.is_moe) {
        // Layer 0 Dense NVFP4 (full 13824 width on M_sp tokens -> M_sp * 13824 == M * 6912 fits!)
        rc = quantize_bf16_to_nvfp4(sc.d_x_norm, sp.shared_gate.input_scale,
                                    sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                    M_sp, sp.shared_gate.K, stream);
        if (rc != 0) return rc;
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_gate, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_mlp_gate, M_sp, 0.0f, stream);
        if (rc != 0) return rc;
        if (sp.shared_up.input_scale != sp.shared_gate.input_scale) {
            rc = quantize_bf16_to_nvfp4(sc.d_x_norm, sp.shared_up.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M_sp, sp.shared_up.K, stream);
            if (rc != 0) return rc;
        }
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_up, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_mlp_up, M_sp, 0.0f, stream);
        if (rc != 0) return rc;
        rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M_sp, sp.shared_gate.N, stream);
        if (rc != 0) return rc;
        rc = quantize_bf16_to_nvfp4(sc.d_mlp_act, sp.shared_down.input_scale,
                                    sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                    M_sp, sp.shared_down.K, stream);
        if (rc != 0) return rc;
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_down, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_sub_out, M_sp, 0.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_sub_out, w.dense_l0.post_fc2_norm, sc.d_sub_out_ar,
                           M_sp, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;
        if (diag && *diag && w.layer_id == 0) {
            (*diag)(rank, "layer0_mlp_out", sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
        }
    } else {
        const MoeLayerWeights& mw = w.moe;

        // 6A. Local Replicated Shared Expert (full 1536 width on M_sp -> sc.d_sub_out [M_sp, 3072], ZERO AR!)
        rc = quantize_bf16_to_nvfp4(sc.d_x_norm, sp.shared_gate.input_scale,
                                    sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                    M_sp, sp.shared_gate.K, stream);
        if (rc != 0) return rc;
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_gate, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_mlp_gate, M_sp, 0.0f, stream);
        if (rc != 0) return rc;
        if (sp.shared_up.input_scale != sp.shared_gate.input_scale) {
            rc = quantize_bf16_to_nvfp4(sc.d_x_norm, sp.shared_up.input_scale,
                                        sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                        M_sp, sp.shared_up.K, stream);
            if (rc != 0) return rc;
        }
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_up, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_mlp_up, M_sp, 0.0f, stream);
        if (rc != 0) return rc;
        rc = unclamped_swiglu_bf16(sc.d_mlp_gate, sc.d_mlp_up, sc.d_mlp_act, M_sp, sp.shared_gate.N, stream);
        if (rc != 0) return rc;
        rc = quantize_bf16_to_nvfp4(sc.d_mlp_act, sp.shared_down.input_scale,
                                    sc.d_nvfp4_act, nullptr, sc.d_nvfp4_sc_swz,
                                    M_sp, sp.shared_down.K, stream);
        if (rc != 0) return rc;
        rc = cublaslt_nvfp4_gemm(lt, sp.shared_down, sc.d_nvfp4_act, sc.d_nvfp4_sc_swz,
                                 sc.d_sub_out, M_sp, 0.0f, stream);
        if (rc != 0) return rc;

        // 6B. Local Router + Latent Down-Projection on M_sp tokens (stage in d_q_b, unused during MLP!)
        uint8_t* qb_tmp = reinterpret_cast<uint8_t*>(sc.d_q_b);
        void*    d_x_lat_local = qb_tmp;
        int32_t* d_ids_local   = reinterpret_cast<int32_t*>(
            qb_tmp + align_up(static_cast<size_t>(M_sp) * kMoeLatentSize * 2, 256));
        float*   d_w_local     = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(d_ids_local)
            + align_up(static_cast<size_t>(M_sp) * kMoeTopK * sizeof(int32_t), 256));

        rc = cublaslt_fp32_gemm(lt, mw.router_gate_f32, sc.d_x_norm, sc.d_router_logits,
                                M_sp, kMoeNumExperts, kHiddenSize, /*x_is_bf16=*/true, 0.0f, stream);
        if (rc != 0) return rc;
        rc = router_topk16_sigmoid(sc.d_router_logits, mw.router_bias_f32,
                                   d_ids_local, d_w_local,
                                   M_sp, kMoeNumExperts, kMoeTopK, kMoeRoutedScale, stream);
        if (rc != 0) return rc;
        rc = cublaslt_bf16_gemm(lt, mw.latent_down_proj, sc.d_x_norm, d_x_lat_local,
                                M_sp, kMoeLatentSize, kHiddenSize, /*out_fp32=*/false, 0.0f, stream);
        if (rc != 0) return rc;

        // 6C. AllGather in 1536-dim latent space -> TP2 512E PTX MoE -> ReduceScatter in 1536-dim latent space!
        rc = comm_allgather(comm, d_x_lat_local, sc.d_x_lat,
                            static_cast<size_t>(M_sp) * kMoeLatentSize * sizeof(uint16_t), stream);
        if (rc != 0) return rc;
        rc = comm_allgather(comm, d_ids_local, sc.d_topk_ids,
                            static_cast<size_t>(M_sp) * kMoeTopK * sizeof(int32_t), stream);
        if (rc != 0) return rc;
        rc = comm_allgather(comm, d_w_local, sc.d_topk_weights,
                            static_cast<size_t>(M_sp) * kMoeTopK * sizeof(float), stream);
        if (rc != 0) return rc;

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

        // ReduceScatter [2*M_sp, 1536] -> local [M_sp, 1536] (reusing d_x_lat_local inside d_q_b!)
        rc = comm_reduce_scatter(comm, sc.d_y_lat, d_x_lat_local, M_sp, kMoeLatentSize, stream);
        if (rc != 0) return rc;

        // 6D. Local Latent Up-Projection accumulated onto Shared Expert + local combine_output_norm!
        rc = cublaslt_bf16_gemm(lt, mw.latent_up_proj, d_x_lat_local, sc.d_sub_out,
                                M_sp, kHiddenSize, kMoeLatentSize, /*out_fp32=*/false, /*beta=*/1.0f, stream);
        if (rc != 0) return rc;
        rc = rms_norm_bf16(sc.d_sub_out, mw.combine_out_norm, sc.d_sub_out_ar,
                           M_sp, kHiddenSize, kRmsNormEps, stream);
        if (rc != 0) return rc;
        if (diag && *diag && w.layer_id == 1) {
            (*diag)(rank, "layer1_mlp_out", sc.d_sub_out_ar, 1, M_sp, kHiddenSize, stream);
        }
    }

    rc = ihc_post_scatter(sc.d_R_h4, sc.d_sub_out_ar, sc.d_hc_post, M_sp, stream);
    if (rc != 0) return rc;
    if (diag && *diag) {
        if (w.layer_id == 0)       (*diag)(rank, "layer0_out",           sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 1)  (*diag)(rank, "layer1_out",           sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 2)  (*diag)(rank, "layer2_swa_out",       sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 5)  (*diag)(rank, "layer5_indexpool_out", sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 11) (*diag)(rank, "layer11_out",          sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 21) (*diag)(rank, "layer21_out",          sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 31) (*diag)(rank, "layer31_out",          sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
        else if (w.layer_id == 41) (*diag)(rank, "layer41_out",          sc.d_R_h4, kHcMult, M_sp, kHiddenSize, stream);
    }
    return 0;
}

} // namespace detail
} // namespace hy41
