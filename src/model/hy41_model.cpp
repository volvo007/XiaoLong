// ============================================================================
// Hy4.1-flash Dual-GPU TP=2 / SP=2 Top-Level Engine (Hy41Engine)
//   Phase 2 upgrades:
//     - Pinned host decode staging & output buffers (ZERO pageable implicit syncs!)
//     - Full 42-layer CUDA Graph capture & replay for M=1 decode & M=1+N verify
//     - Dual-mode SP2 prefill (7.4x less PCIe when enable_sp2_prefill=true)
//     - Phase 2 persistent PTX mxf4nvf4 CSR grouped MoE wiring (enable_ptx_moe)
//     - Full DFly2.1 5-layer parallel speculative decoding (forward_verify_step,
//       truncate_slot_len, generate_speculative_dfly — 100% lossless greedy!)
// ============================================================================

#include "hy41/engine.h"
#include "hy41/comm.h"
#include "hy41/engram.h"
#include "hy41/kernels.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace hy41 {

namespace detail {
using Sp2DiagHookFn = std::function<void(int rank,
                                         const char* name,
                                         const void* d_ptr,
                                         int rows_per_tok,
                                         int M_sp,
                                         int cols,
                                         cudaStream_t stream)>;
const Sp2DiagHookFn* get_sp2_diag_hook();
int embed_lookup_bf16(const void* embed_table_bf16,
                      const int32_t* token_ids,
                      void* out_bf16,
                      int M,
                      int D,
                      cudaStream_t s);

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
                              int32_t* d_dfly_topk_all_rows,
                              bool capture_last_row_snap,
                              cudaStream_t stream,
                              const LayerHookFn* hook);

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
                                 cudaStream_t stream);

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
                           cudaStream_t stream);

struct alignas(64) DflyLaunchMeta {
    int32_t ids[kDflyBlockSize];
    int32_t anchor_pos;
    int32_t kv_len;
    int32_t prev_id;
    int32_t pad[5];
};
static_assert(sizeof(DflyLaunchMeta) == 64, "DflyLaunchMeta must be 64B");

void*    dfly_work_meta_ptr(void* d_dfly_work);
int32_t* dfly_work_out_ids_ptr(void* d_dfly_work);
float*   dfly_work_conf_ptr(void* d_dfly_work);

int hy41_dfly_draft_tp2_record_body(const ModelWeights& w,
                                    KVPool& kv,
                                    ActivationScratch& sc,
                                    CublasLtContext* lt,
                                    CommContext& comm,
                                    int slot_id,
                                    int N,
                                    bool compute_conf,
                                    cudaStream_t stream);

int dfly_select_anchor(const void* verify_h_all_bf16,
                       void* anchor_h_bf16,
                       const int32_t* verify_topk_all,
                       int32_t* topk_snap,
                       int k_row,
                       cudaStream_t s);
} // namespace detail

namespace {
constexpr int kMaxEngineTopK = 128; // Matches single-CTA radix topk_logits_fp32 limit
} // namespace

struct Hy41Engine::Impl {
    RuntimeConfig      cfg;
    CommContext        comm[kWorldSizeTP2];
    bool               comm_initialized = false;
    EngramHostRuntime* engram_rt        = nullptr;

    struct CapturedGraph {
        bool            valid          = false;
        int             slot_id        = -1;
        int             M              = 0;
        bool            capture_verify = false;
        cudaGraphExec_t exec           = nullptr;

        void reset() {
            if (exec != nullptr) {
                cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
            valid = false;
            slot_id = -1;
            M = 0;
            capture_verify = false;
        }
    };

    struct RankState {
        int               rank           = 0;
        int               device_id      = 0;
        CublasLtContext*  lt             = nullptr;
        ModelWeights      weights;
        KVPool            kv;
        ActivationScratch scratch;
        cudaStream_t      compute_stream = nullptr;
        cudaStream_t      engram_stream  = nullptr;

        // Dedicated tiny device top-k buffers & DFly verify multi-row capture buffers
        float*            d_topk_vals        = nullptr; // [128] F32
        int32_t*          d_topk_ids         = nullptr; // [128] I32
        void*             d_verify_h_all     = nullptr; // [8, 3072] BF16
        int32_t*          d_verify_topk_all  = nullptr; // [5, 8, 511] I32

        // Pinned host decode state, DFly launch metadata & output tokens (ZERO pageable implicit sync!)
        DeviceDecodeState*      h_decode_state    = nullptr;
        detail::DflyLaunchMeta* h_dfly_meta       = nullptr;
        int32_t*                h_out_tokens      = nullptr; // [8] pinned
        int32_t*                h_draft_tokens    = nullptr; // [8] pinned
        float*                  h_draft_confs     = nullptr; // [8] pinned

        // Persistent captured CUDA Graphs:
        //   - graph_decode: 42L M=1 decode
        //   - graph_verify: 42L M=1+N speculative verify
        //   - graph_dfly:   5L DFly2.1 + 5-step logit-correction drafter (1 launch vs ~250!)
        CapturedGraph     graph_decode;
        CapturedGraph     graph_verify;
        CapturedGraph     graph_dfly;
        bool              graph_disabled      = false;
        bool              dfly_graph_disabled = false;

        // Host staging buffers for prefill H2D/D2H
        std::vector<int32_t> h_positions;
        std::vector<int32_t> h_slot_mapping;
        std::vector<float>   h_topk_vals;
        std::vector<int32_t> h_topk_ids;
    };

    RankState ranks[kWorldSizeTP2];

    // Persistent 2-thread command dispatch
    enum class Cmd : uint8_t {
        None              = 0,
        Forward           = 1,
        Verify            = 2,
        DflyDraft         = 3,
        FinishVerifyRound = 4,
        TruncateSlot      = 5,
        ResetSlot         = 6,
        SetPrefixCache    = 7,
        ClearPrefixCache  = 8,
        PreparePrefix     = 9,
        CommitPrefix      = 10,
        Shutdown          = 11,
        WipeBootWarmup    = 12
    };

    struct ForwardArgs {
        int                slot_id        = 0;
        int                start_pos      = 0;
        int                M              = 0;
        bool               compute_logits = true;
        bool               all_row_logits = false; // True for forward_verify_step (M in [1..8])
        bool               use_sp2        = false;
        int                topk           = 0;
        const int32_t*     h_tokens       = nullptr;
        const int32_t*     h_ctx3         = nullptr;
        const LayerHookFn* hook           = nullptr;
    };

    struct DflyDraftArgs {
        int     slot_id      = 0;
        int     anchor_pos   = 0;
        int32_t bonus_token  = 0;
        int     num_spec     = 5;
        bool    compute_conf = false;
    };

    struct FinishVerifyArgs {
        int slot_id     = 0;
        int new_seq_len = 0;
        int accept_row  = 0;
    };

    struct PreparePrefixArgs {
        int            slot_id             = 0;
        const int32_t* h_tokens            = nullptr;
        int            n_tokens            = 0;
        int            same_slot_common    = 0;
        bool           same_slot_swa_valid = false;
    };

    std::mutex              api_mu;
    std::mutex              sync_mu;
    mutable std::mutex      metrics_mu;
    std::condition_variable start_cv;
    std::condition_variable done_cv;
    Cmd                     cur_cmd        = Cmd::None;
    ForwardArgs             fwd_args;
    DflyDraftArgs           dfly_args;
    FinishVerifyArgs        finish_args;
    PreparePrefixArgs       prefix_args;
    int                     cmd_slot_id    = 0;
    int                     cmd_int_arg    = 0;
    uint64_t                cmd_epoch      = 0;
    int                     done_count     = 0;
    int                     rank_rc[kWorldSizeTP2]            = {0, 0};
    int                     rank_cached_tokens[kWorldSizeTP2] = {0, 0};
    bool                    prefix_cache_on                   = false;
    Hy41Engine::RuntimeMetrics rt_metrics;
    std::thread             rank_threads[kWorldSizeTP2];
    bool                    threads_running = false;

    // 2-thread barrier for synchronized CUDA Graph capture across GPU 0 & GPU 1
    std::mutex              bar_mu;
    std::condition_variable bar_cv;
    int                     bar_count = 0;
    uint64_t                bar_gen   = 0;

    void rendezvous_ranks() {
        std::unique_lock<std::mutex> lk(bar_mu);
        const uint64_t gen = bar_gen;
        if (++bar_count == kWorldSizeTP2) {
            bar_count = 0;
            ++bar_gen;
            bar_cv.notify_all();
        } else {
            bar_cv.wait(lk, [&]() { return bar_gen != gen; });
        }
    }

    // ------------------------------------------------------------------------
    // 42-Layer Graph-Capturable Body for M in [1..8] (Decode & Spec Verify)
    // ------------------------------------------------------------------------
    int record_graph_body_on_rank(int r, int slot_id, int M, bool is_verify, cudaStream_t cs) {
        RankState& rs = ranks[r];
        ActivationScratch& sc = rs.scratch;
        const ModelWeights& mw = rs.weights;
        const bool use_engram = (engram_rt != nullptr);
        const bool use_ptx = cfg.enable_ptx_moe;
        const bool capture_snap = cfg.use_dfly();

        int rc = detail::embed_lookup_bf16(mw.embed_tokens, sc.d_decode_state->d_token_ids,
                                           sc.d_x_norm, M, kHiddenSize, cs);
        if (rc != 0) return rc;

        rc = ihc_broadcast_init(sc.d_x_norm, sc.d_R_h4, M, kHiddenSize, cs);
        if (rc != 0) return rc;

        for (int l = 0; l < kNumLayers; ++l) {
            rc = detail::hy41_layer_forward_tp2_graph(
                r, mw.layers[l], rs.kv, sc, rs.lt, comm[r],
                slot_id, M, use_engram, use_ptx,
                (is_verify && capture_snap) ? rs.d_verify_topk_all : nullptr,
                (!is_verify && capture_snap),
                cs);
            if (rc != 0) return rc;
        }

        rc = ihc_head_merge_norm(sc.d_R_h4, mw.hc_head_fn, mw.hc_head_scale,
                                 mw.hc_head_base, mw.final_norm, sc.d_x_norm, M, cs);
        if (rc != 0) return rc;

        // Capture final_norm hidden state(s) for DFly2.1 anchor fusion
        if (capture_snap) {
            if (is_verify && rs.d_verify_h_all != nullptr) {
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.d_verify_h_all, sc.d_x_norm,
                                               static_cast<size_t>(M) * kHiddenSize * sizeof(uint16_t),
                                               cudaMemcpyDeviceToDevice, cs));
            } else if (!is_verify && sc.d_dfly_anchor_h != nullptr) {
                const uint16_t* h_last = reinterpret_cast<const uint16_t*>(sc.d_x_norm)
                                       + static_cast<size_t>(M - 1) * kHiddenSize;
                CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_dfly_anchor_h, h_last,
                                               static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                               cudaMemcpyDeviceToDevice, cs));
            }
        }

        if (is_verify) {
            rc = lm_head_bf16_to_fp32(rs.lt, mw.lm_head, mw.lm_head_is_fp32,
                                      sc.d_x_norm, sc.d_logits_local,
                                      M, mw.vocab_local, cs);
            if (rc != 0) return rc;
            rc = argmax_local_fp32(sc.d_logits_local, sc.d_argmax_val, sc.d_argmax_id,
                                   M, mw.vocab_local, mw.vocab_offset, cs);
            if (rc != 0) return rc;
            rc = comm_argmax_tp2(comm[r], sc.d_argmax_val, sc.d_argmax_id,
                                 sc.d_global_id, M, cs);
            if (rc != 0) return rc;
        } else {
            const uint16_t* h_last = reinterpret_cast<const uint16_t*>(sc.d_x_norm)
                                   + static_cast<size_t>(M - 1) * kHiddenSize;
            rc = lm_head_bf16_to_fp32(rs.lt, mw.lm_head, mw.lm_head_is_fp32,
                                      h_last, sc.d_logits_local,
                                      /*M=*/1, mw.vocab_local, cs);
            if (rc != 0) return rc;
            rc = argmax_local_fp32(sc.d_logits_local, sc.d_argmax_val, sc.d_argmax_id,
                                   /*M=*/1, mw.vocab_local, mw.vocab_offset, cs);
            if (rc != 0) return rc;
            rc = comm_argmax_tp2(comm[r], sc.d_argmax_val, sc.d_argmax_id,
                                 sc.d_global_id, /*M=*/1, cs);
            if (rc != 0) return rc;
        }
        return 0;
    }

    int execute_graph_decode_on_rank(int r, const ForwardArgs& a) {
        RankState& rs = ranks[r];
        ActivationScratch& sc = rs.scratch;
        const int M = a.M;
        const int slot_id = a.slot_id;
        const int start_pos = a.start_pos;
        const bool is_verify = a.all_row_logits;
        cudaStream_t cs = rs.compute_stream;

        // 1. Ensure KV & IndexPool pages (only uploads page table once every 64 tokens!)
        int rc = rs.kv.ensure_slot_capacity(slot_id, start_pos + M, cs);
        if (rc != 0) return rc;

        // 2. Populate pinned DeviceDecodeState & async H2D copy (160B, zero pageable stall!)
        DeviceDecodeState& ds = *rs.h_decode_state;
        const auto& kv_pt = rs.kv.h_kv_pt[static_cast<size_t>(slot_id)];
        for (int m = 0; m < M; ++m) {
            const int pos = start_pos + m;
            ds.d_token_ids[m] = a.h_tokens[m];
            ds.d_positions[m] = pos;
            ds.d_slot_mapping[m] = kv_pt[static_cast<size_t>(pos / kKvPageSize)] * kKvPageSize
                                 + (pos % kKvPageSize);
            ds.d_swa_slots[m] = pos % rs.kv.swa_circular_cap;
        }
        ds.d_kv_len = start_pos + M;
        ds.d_start_pos = start_pos;
        ds.d_swa_write_pos = start_pos % rs.kv.swa_circular_cap;
        ds.d_num_tokens = M;
        ds.d_slot_id = slot_id;

        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_decode_state, &ds, sizeof(DeviceDecodeState),
                                       cudaMemcpyHostToDevice, cs));

        // 3. Stage all 4 Engram layers onto `cs` before launch (< 8 us total for M<=8!)
        if (engram_rt != nullptr) {
            for (int eslot = 0; eslot < kNumEngramLayers; ++eslot) {
                const int lid = kEngramLayerIds[eslot];
                rc = engram_prefetch_async(engram_rt, r, eslot,
                                           rs.weights.layers[lid].engram.head_begin,
                                           rs.weights.layers[lid].engram.head_count,
                                           a.h_ctx3, M, &sc.engram_stage[eslot], cs);
                if (rc != 0) return rc;
            }
        }

        // 4. Launch captured CUDA Graph (or warmup + capture on first use!)
        CapturedGraph& cg = is_verify ? rs.graph_verify : rs.graph_decode;
        const bool need_capture = !rs.graph_disabled &&
                                  (!cg.valid || cg.slot_id != slot_id || cg.M != M ||
                                   cg.capture_verify != is_verify);

        if (need_capture) {
            // Warmup eager pass executes this step AND warms all cuBLASLt descriptors/plans
            rc = record_graph_body_on_rank(r, slot_id, M, is_verify, cs);
            if (rc != 0) return rc;
            const int out_n = is_verify ? M : 1;
            CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                           static_cast<size_t>(out_n) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, cs));
            CUDA_CHECK_RET(cudaStreamSynchronize(cs));

            // Synchronize both GPU threads before capturing graph DAG in ThreadLocal mode
            rendezvous_ranks();
            cg.reset();
            cudaError_t cap_err = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                int cap_rc = record_graph_body_on_rank(r, slot_id, M, is_verify, cs);
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = cudaStreamEndCapture(cs, &graph);
                if (cap_rc == 0 && end_err == cudaSuccess && graph != nullptr) {
                    cudaError_t inst_err = cudaGraphInstantiateWithFlags(&cg.exec, graph, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess) {
                        cg.valid = true;
                        cg.slot_id = slot_id;
                        cg.M = M;
                        cg.capture_verify = is_verify;
                        if (r == 0 && cfg.verbose) {
                            std::fprintf(stderr, "[HY41 Graph] Captured 42L CUDA Graph (M=%d, verify=%d, slot=%d)\n",
                                         M, is_verify ? 1 : 0, slot_id);
                        }
                    } else {
                        rs.graph_disabled = true;
                        if (r == 0) {
                            std::fprintf(stderr, "[HY41 Graph] Instantiate failed (%d); falling back to eager.\n",
                                         static_cast<int>(inst_err));
                        }
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    rs.graph_disabled = true;
                    if (r == 0) {
                        std::fprintf(stderr, "[HY41 Graph] Capture failed (rc=%d, end=%d); falling back to eager.\n",
                                     cap_rc, static_cast<int>(end_err));
                    }
                }
            } else {
                rs.graph_disabled = true;
            }
            rendezvous_ranks();
        } else if (!rs.graph_disabled && cg.valid) {
            CUDA_CHECK_RET(cudaGraphLaunch(cg.exec, cs));
            const int out_n = is_verify ? M : 1;
            CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                           static_cast<size_t>(out_n) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, cs));
            CUDA_CHECK_RET(cudaStreamSynchronize(cs));
        } else {
            rc = record_graph_body_on_rank(r, slot_id, M, is_verify, cs);
            if (rc != 0) return rc;
            const int out_n = is_verify ? M : 1;
            CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                           static_cast<size_t>(out_n) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, cs));
            CUDA_CHECK_RET(cudaStreamSynchronize(cs));
        }

        rs.kv.h_slot_seq_len[static_cast<size_t>(slot_id)] = start_pos + M;
        auto& hist = rs.kv.h_slot_tokens[static_cast<size_t>(slot_id)];
        hist.insert(hist.end(), a.h_tokens, a.h_tokens + M);
        return 0;
    }

    // ------------------------------------------------------------------------
    // SP2 Prefill Execution on Rank r (M >= 256, M % 2 == 0, M_sp = M / 2)
    // ------------------------------------------------------------------------
    int execute_sp2_prefill_on_rank(int r, const ForwardArgs& a) {
        RankState& rs = ranks[r];
        ActivationScratch& sc = rs.scratch;
        const ModelWeights& mw = rs.weights;
        const int M = a.M;
        const int M_sp = M / 2;
        const int slot_id = a.slot_id;
        const int start_pos = a.start_pos;
        cudaStream_t cs = rs.compute_stream;
        cudaStream_t es = rs.engram_stream;

        int rc = rs.kv.ensure_slot_capacity(slot_id, start_pos + M, cs);
        if (rc != 0) return rc;

        // Upload ALL M positions & sparse KV slot mappings (needed by Sparse KV AllGather!)
        rs.h_positions.resize(static_cast<size_t>(M));
        rs.h_slot_mapping.resize(static_cast<size_t>(M));
        const auto& kv_pt = rs.kv.h_kv_pt[static_cast<size_t>(slot_id)];
        for (int m = 0; m < M; ++m) {
            const int pos = start_pos + m;
            rs.h_positions[static_cast<size_t>(m)] = pos;
            rs.h_slot_mapping[static_cast<size_t>(m)] =
                kv_pt[static_cast<size_t>(pos / kKvPageSize)] * kKvPageSize + (pos % kKvPageSize);
        }

        // Upload ONLY this rank's M_sp tokens for local embedding lookup
        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_token_ids, a.h_tokens + r * M_sp,
                                       static_cast<size_t>(M_sp) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));
        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_positions, rs.h_positions.data(),
                                       static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));
        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_slot_mapping, rs.h_slot_mapping.data(),
                                       static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));

        // Fire full 16-head Engram slot 0 prefetch for ONLY this rank's M_sp tokens (ZERO AR!)
        if (engram_rt != nullptr) {
            rc = engram_prefetch_async(engram_rt, r, /*layer_slot=*/0,
                                       /*head_begin=*/0, /*head_count=*/kEngramNumHeads,
                                       a.h_ctx3 + static_cast<size_t>(r) * M_sp * 3,
                                       M_sp, &sc.engram_stage[0], es);
            if (rc != 0) return rc;
        } else {
            for (int s = 0; s < kNumEngramLayers; ++s) sc.engram_stage[s].num_tokens = 0;
        }

        rc = detail::embed_lookup_bf16(mw.embed_tokens, sc.d_token_ids,
                                       sc.d_x_norm, M_sp, kHiddenSize, cs);
        if (rc != 0) return rc;
        const detail::Sp2DiagHookFn* sp2_diag = detail::get_sp2_diag_hook();
        if (sp2_diag && *sp2_diag) {
            (*sp2_diag)(r, "embed_out", sc.d_x_norm, 1, M_sp, kHiddenSize, cs);
        }
        rc = ihc_broadcast_init(sc.d_x_norm, sc.d_R_h4, M_sp, kHiddenSize, cs);
        if (rc != 0) return rc;

        const bool capture_dfly = a.compute_logits && cfg.use_dfly();
        for (int l = 0; l < kNumLayers; ++l) {
            rc = detail::hy41_layer_forward_sp2(
                r, mw.layers[l], rs.kv, sc, rs.lt, comm[r],
                slot_id, start_pos, M, cfg.enable_ptx_moe, capture_dfly, cs);
            if (rc != 0) return rc;

            if (engram_rt != nullptr) {
                int next_slot = -1;
                if (l == 1) next_slot = 1;
                else if (l == 11) next_slot = 2;
                else if (l == 21) next_slot = 3;
                if (next_slot >= 0) {
                    rc = engram_prefetch_async(engram_rt, r, next_slot,
                                               0, kEngramNumHeads,
                                               a.h_ctx3 + static_cast<size_t>(r) * M_sp * 3,
                                               M_sp, &sc.engram_stage[next_slot], es);
                    if (rc != 0) return rc;
                }
            }
        }

        if (a.compute_logits) {
            // Last token M-1 lives on Rank 1 at local row M_sp - 1!
            // Both ranks merge row (M_sp - 1) -> AllGather 6 KiB -> take Rank 1's merged vector!
            const uint16_t* R_last = reinterpret_cast<const uint16_t*>(sc.d_R_h4)
                                   + static_cast<size_t>(M_sp - 1) * kHcMult * kHiddenSize;
            rc = ihc_head_merge_norm(R_last, mw.hc_head_fn, mw.hc_head_scale,
                                     mw.hc_head_base, mw.final_norm, sc.d_x_norm, 1, cs);
            if (rc != 0) return rc;
            if (sp2_diag && *sp2_diag) {
                (*sp2_diag)(r, "final_norm_last", sc.d_x_norm, 1, 1, kHiddenSize, cs);
            }

            rc = comm_allgather(comm[r], sc.d_x_norm, sc.d_sub_out,
                                static_cast<size_t>(kHiddenSize) * sizeof(uint16_t), cs);
            if (rc != 0) return rc;

            const uint16_t* h_last = reinterpret_cast<const uint16_t*>(sc.d_sub_out) + kHiddenSize;

            // Sync DFly2.1 anchor hidden + Rank 1's [5, 511] top-k snapshot to both GPUs
            if (capture_dfly) {
                if (sc.d_dfly_anchor_h != nullptr) {
                    CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_dfly_anchor_h, h_last,
                                                   static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                                   cudaMemcpyDeviceToDevice, cs));
                }
                if (sc.d_dfly_topk_snap != nullptr && sc.d_dfly_work != nullptr) {
                    const size_t snap_bytes = static_cast<size_t>(kDflyNumLayers) * kIdxGroupBudget * sizeof(int32_t);
                    rc = comm_allgather(comm[r], sc.d_dfly_topk_snap, sc.d_dfly_work, snap_bytes, cs);
                    if (rc != 0) return rc;
                    if (r == 0) {
                        CUDA_CHECK_RET(cudaMemcpyAsync(
                            sc.d_dfly_topk_snap,
                            reinterpret_cast<const uint8_t*>(sc.d_dfly_work) + snap_bytes,
                            snap_bytes, cudaMemcpyDeviceToDevice, cs));
                    }
                }
            }

            rc = lm_head_bf16_to_fp32(rs.lt, mw.lm_head, mw.lm_head_is_fp32,
                                      h_last, sc.d_logits_local, 1, mw.vocab_local, cs);
            if (rc != 0) return rc;
            rc = argmax_local_fp32(sc.d_logits_local, sc.d_argmax_val, sc.d_argmax_id,
                                   1, mw.vocab_local, mw.vocab_offset, cs);
            if (rc != 0) return rc;
            rc = comm_argmax_tp2(comm[r], sc.d_argmax_val, sc.d_argmax_id,
                                 sc.d_global_id, 1, cs);
            if (rc != 0) return rc;
            CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, cs));

            if (a.topk > 0) {
                const int k = std::min(a.topk, kMaxEngineTopK);
                rc = topk_logits_fp32(sc.d_logits_local, rs.d_topk_vals, rs.d_topk_ids,
                                      1, mw.vocab_local, mw.vocab_offset, k, cs);
                if (rc != 0) return rc;
                rs.h_topk_vals.resize(static_cast<size_t>(k));
                rs.h_topk_ids.resize(static_cast<size_t>(k));
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_topk_vals.data(), rs.d_topk_vals,
                                               static_cast<size_t>(k) * sizeof(float),
                                               cudaMemcpyDeviceToHost, cs));
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_topk_ids.data(), rs.d_topk_ids,
                                               static_cast<size_t>(k) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, cs));
            }
        }

        CUDA_CHECK_RET(cudaStreamSynchronize(cs));
        rs.kv.h_slot_seq_len[static_cast<size_t>(slot_id)] = start_pos + M;
        auto& hist = rs.kv.h_slot_tokens[static_cast<size_t>(slot_id)];
        hist.insert(hist.end(), a.h_tokens, a.h_tokens + M);
        return 0;
    }

    // ------------------------------------------------------------------------
    // Graphed / Eager DFly2.1 5-Layer Drafter Execution on Rank r
    //   Captures all 5 MLA+MLP layers + fuse012 + lm_head + N sequential
    //   rank-128 logit-correction steps into ONE persistent CUDA Graph!
    // ------------------------------------------------------------------------
    int execute_dfly_draft_on_rank(int r, const DflyDraftArgs& da) {
        RankState& rs = ranks[r];
        ActivationScratch& sc = rs.scratch;
        const int N = da.num_spec;
        const bool want_conf = da.compute_conf;
        cudaStream_t cs = rs.compute_stream;

        if (!rs.weights.dfly.loaded) {
            std::fprintf(stderr, "[HY41 DFly] Attempted to draft with dfly.loaded == false\n");
            return -1;
        }
        if (!sc.d_dfly_work || !sc.d_dfly_anchor_h || !sc.d_dfly_topk_snap || !rs.h_dfly_meta) {
            std::fprintf(stderr, "[HY41 DFly] Missing DFly scratch/meta buffers\n");
            return -1;
        }
        if (N < 1 || N > kDflyMaxSlots) {
            std::fprintf(stderr, "[HY41 DFly] num_spec=%d out of range [1..%d]\n", N, kDflyMaxSlots);
            return -1;
        }

        // 1. Ensure KV pages exist for [anchor_pos .. anchor_pos + N - 1] (outside graph!)
        int rc = rs.kv.ensure_slot_capacity(da.slot_id, da.anchor_pos + N, cs);
        if (rc != 0) return rc;

        // 2. Populate 64B pinned DflyLaunchMeta & async H2D copy into sc.d_dfly_work[0..63]
        detail::DflyLaunchMeta& dm = *rs.h_dfly_meta;
        dm.ids[0] = da.bonus_token;
        for (int i = 1; i < N; ++i) dm.ids[i] = kDflyMaskTokenId;
        for (int i = N; i < kDflyBlockSize; ++i) dm.ids[i] = 0;
        dm.anchor_pos = da.anchor_pos;
        dm.kv_len     = da.anchor_pos + N;
        dm.prev_id    = da.bonus_token;

        CUDA_CHECK_RET(cudaMemcpyAsync(detail::dfly_work_meta_ptr(sc.d_dfly_work), &dm,
                                       sizeof(detail::DflyLaunchMeta), cudaMemcpyHostToDevice, cs));

        auto copy_outputs_and_sync = [&]() -> int {
            if (r == 0) {
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_draft_tokens,
                                               detail::dfly_work_out_ids_ptr(sc.d_dfly_work),
                                               static_cast<size_t>(N) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, cs));
                if (want_conf) {
                    CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_draft_confs,
                                                   detail::dfly_work_conf_ptr(sc.d_dfly_work),
                                                   static_cast<size_t>(N) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, cs));
                }
            }
            CUDA_CHECK_RET(cudaStreamSynchronize(cs));
            return 0;
        };

        // 3. Persistent CUDA Graph capture / replay (1 launch vs ~250 launches/round!)
        CapturedGraph& cg = rs.graph_dfly;
        const bool want_graph = cfg.use_cuda_graph() && !rs.dfly_graph_disabled;
        const bool need_capture = want_graph &&
                                  (!cg.valid || cg.slot_id != da.slot_id ||
                                   cg.M != N || cg.capture_verify != want_conf);

        if (need_capture) {
            // Warmup eager pass executes this round AND warms all cuBLASLt descriptors/algos
            rc = detail::hy41_dfly_draft_tp2_record_body(
                rs.weights, rs.kv, sc, rs.lt, comm[r], da.slot_id, N, want_conf, cs);
            if (rc != 0) return rc;
            rc = copy_outputs_and_sync();
            if (rc != 0) return rc;

            rendezvous_ranks();
            cg.reset();
            cudaError_t cap_err = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
            if (cap_err == cudaSuccess) {
                int cap_rc = detail::hy41_dfly_draft_tp2_record_body(
                    rs.weights, rs.kv, sc, rs.lt, comm[r], da.slot_id, N, want_conf, cs);
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = cudaStreamEndCapture(cs, &graph);
                if (cap_rc == 0 && end_err == cudaSuccess && graph != nullptr) {
                    cudaError_t inst_err = cudaGraphInstantiateWithFlags(&cg.exec, graph, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess) {
                        cg.valid = true;
                        cg.slot_id = da.slot_id;
                        cg.M = N;
                        cg.capture_verify = want_conf;
                        if (r == 0 && cfg.verbose) {
                            std::fprintf(stderr, "[HY41 Graph] Captured 5L DFly2.1 CUDA Graph (N=%d, conf=%d, slot=%d)\n",
                                         N, want_conf ? 1 : 0, da.slot_id);
                        }
                    } else {
                        rs.dfly_graph_disabled = true;
                        if (r == 0) {
                            std::fprintf(stderr, "[HY41 Graph] DFly instantiate failed (%d); falling back to eager.\n",
                                         static_cast<int>(inst_err));
                        }
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    rs.dfly_graph_disabled = true;
                    if (r == 0) {
                        std::fprintf(stderr, "[HY41 Graph] DFly capture failed (rc=%d, end=%d); falling back to eager.\n",
                                     cap_rc, static_cast<int>(end_err));
                    }
                }
            } else {
                rs.dfly_graph_disabled = true;
            }
            rendezvous_ranks();
            return 0;
        }

        if (want_graph && cg.valid) {
            CUDA_CHECK_RET(cudaGraphLaunch(cg.exec, cs));
            return copy_outputs_and_sync();
        }

        rc = detail::hy41_dfly_draft_tp2_record_body(
            rs.weights, rs.kv, sc, rs.lt, comm[r], da.slot_id, N, want_conf, cs);
        if (rc != 0) return rc;
        return copy_outputs_and_sync();
    }

    // ------------------------------------------------------------------------
    // Eager TP2 Forward Execution on Rank r (Prefill, Decode, or Verify)
    // ------------------------------------------------------------------------
    int execute_forward_on_rank(int r, const ForwardArgs& a) {
        if (a.use_sp2) {
            return execute_sp2_prefill_on_rank(r, a);
        }

        // Dispatch into 42-layer CUDA Graph path ONLY for M=1 decode OR M<=8 DFly verify!
        // Short prefills (M=2..8, !all_row_logits) stay eager so they NEVER clobber rs.graph_decode.
        const bool graph_shape_ok = a.all_row_logits
                                        ? (a.M >= 1 && a.M <= kDflyBlockSize)
                                        : (a.M == 1);
        const bool can_use_graph = cfg.use_cuda_graph() &&
                                   a.compute_logits &&
                                   a.topk == 0 &&
                                   a.hook == nullptr &&
                                   graph_shape_ok &&
                                   ranks[r].scratch.d_decode_state != nullptr;
        if (can_use_graph) {
            return execute_graph_decode_on_rank(r, a);
        }

        RankState& rs = ranks[r];
        ActivationScratch& sc = rs.scratch;
        const ModelWeights& mw = rs.weights;
        const int M = a.M;
        const int slot_id = a.slot_id;
        const int start_pos = a.start_pos;
        const bool is_verify = a.all_row_logits;
        const bool capture_snap = a.compute_logits && cfg.use_dfly();
        cudaStream_t cs = rs.compute_stream;
        cudaStream_t es = rs.engram_stream;

        int rc = rs.kv.ensure_slot_capacity(slot_id, start_pos + M, cs);
        if (rc != 0) return rc;

        rs.h_positions.resize(static_cast<size_t>(M));
        rs.h_slot_mapping.resize(static_cast<size_t>(M));
        const auto& kv_pt = rs.kv.h_kv_pt[static_cast<size_t>(slot_id)];
        for (int m = 0; m < M; ++m) {
            const int pos = start_pos + m;
            rs.h_positions[static_cast<size_t>(m)] = pos;
            rs.h_slot_mapping[static_cast<size_t>(m)] =
                kv_pt[static_cast<size_t>(pos / kKvPageSize)] * kKvPageSize + (pos % kKvPageSize);
        }

        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_token_ids, a.h_tokens,
                                       static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));
        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_positions, rs.h_positions.data(),
                                       static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));
        CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_slot_mapping, rs.h_slot_mapping.data(),
                                       static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, cs));

        if (engram_rt != nullptr) {
            const int hb = mw.layers[kEngramLayerIds[0]].engram.head_begin;
            const int hc = mw.layers[kEngramLayerIds[0]].engram.head_count;
            rc = engram_prefetch_async(engram_rt, r, 0, hb, hc, a.h_ctx3, M, &sc.engram_stage[0], es);
            if (rc != 0) return rc;
        } else {
            for (int s = 0; s < kNumEngramLayers; ++s) sc.engram_stage[s].num_tokens = 0;
        }

        rc = detail::embed_lookup_bf16(mw.embed_tokens, sc.d_token_ids,
                                       sc.d_x_norm, M, kHiddenSize, cs);
        if (rc != 0) return rc;

        if (r == 0 && a.hook && *a.hook) {
            (*a.hook)("embed_out", sc.d_x_norm, DType::BF16, M, kHiddenSize, cs);
        }

        rc = ihc_broadcast_init(sc.d_x_norm, sc.d_R_h4, M, kHiddenSize, cs);
        if (rc != 0) return rc;

        for (int l = 0; l < kNumLayers; ++l) {
            rc = detail::hy41_layer_forward_tp2_ex(
                r, mw.layers[l], rs.kv, sc, rs.lt, comm[r],
                slot_id, start_pos, M, cfg.enable_ptx_moe,
                (is_verify && capture_snap) ? rs.d_verify_topk_all : nullptr,
                (!is_verify && capture_snap),
                cs, (r == 0 ? a.hook : nullptr));
            if (rc != 0) return rc;

            if (engram_rt != nullptr) {
                int next_slot = -1;
                if (l == 1) next_slot = 1;
                else if (l == 11) next_slot = 2;
                else if (l == 21) next_slot = 3;
                if (next_slot >= 0) {
                    const int next_lid = kEngramLayerIds[next_slot];
                    rc = engram_prefetch_async(engram_rt, r, next_slot,
                                               mw.layers[next_lid].engram.head_begin,
                                               mw.layers[next_lid].engram.head_count,
                                               a.h_ctx3, M, &sc.engram_stage[next_slot], es);
                    if (rc != 0) return rc;
                }
            }
        }

        if (a.compute_logits || (r == 0 && a.hook && *a.hook)) {
            rc = ihc_head_merge_norm(sc.d_R_h4, mw.hc_head_fn, mw.hc_head_scale,
                                     mw.hc_head_base, mw.final_norm, sc.d_x_norm, M, cs);
            if (rc != 0) return rc;

            if (r == 0 && a.hook && *a.hook) {
                (*a.hook)("final_norm_out", sc.d_x_norm, DType::BF16, M, kHiddenSize, cs);
            }
        }

        if (capture_snap) {
            if (is_verify && rs.d_verify_h_all != nullptr && M <= kDflyBlockSize) {
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.d_verify_h_all, sc.d_x_norm,
                                               static_cast<size_t>(M) * kHiddenSize * sizeof(uint16_t),
                                               cudaMemcpyDeviceToDevice, cs));
            } else if (!is_verify && sc.d_dfly_anchor_h != nullptr) {
                const uint16_t* h_last = reinterpret_cast<const uint16_t*>(sc.d_x_norm)
                                       + static_cast<size_t>(M - 1) * kHiddenSize;
                CUDA_CHECK_RET(cudaMemcpyAsync(sc.d_dfly_anchor_h, h_last,
                                               static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                                               cudaMemcpyDeviceToDevice, cs));
            }
        }

        if (a.compute_logits) {
            if (is_verify) {
                rc = lm_head_bf16_to_fp32(rs.lt, mw.lm_head, mw.lm_head_is_fp32,
                                          sc.d_x_norm, sc.d_logits_local, M, mw.vocab_local, cs);
                if (rc != 0) return rc;
                rc = argmax_local_fp32(sc.d_logits_local, sc.d_argmax_val, sc.d_argmax_id,
                                       M, mw.vocab_local, mw.vocab_offset, cs);
                if (rc != 0) return rc;
                rc = comm_argmax_tp2(comm[r], sc.d_argmax_val, sc.d_argmax_id,
                                     sc.d_global_id, M, cs);
                if (rc != 0) return rc;
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                               static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, cs));
            } else {
                const uint16_t* h_last = reinterpret_cast<const uint16_t*>(sc.d_x_norm)
                                       + static_cast<size_t>(M - 1) * kHiddenSize;
                rc = lm_head_bf16_to_fp32(rs.lt, mw.lm_head, mw.lm_head_is_fp32,
                                          h_last, sc.d_logits_local, 1, mw.vocab_local, cs);
                if (rc != 0) return rc;
                rc = argmax_local_fp32(sc.d_logits_local, sc.d_argmax_val, sc.d_argmax_id,
                                       1, mw.vocab_local, mw.vocab_offset, cs);
                if (rc != 0) return rc;
                rc = comm_argmax_tp2(comm[r], sc.d_argmax_val, sc.d_argmax_id,
                                     sc.d_global_id, 1, cs);
                if (rc != 0) return rc;
                CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_out_tokens, sc.d_global_id,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, cs));

                if (a.topk > 0) {
                    const int k = std::min(a.topk, kMaxEngineTopK);
                    rc = topk_logits_fp32(sc.d_logits_local, rs.d_topk_vals, rs.d_topk_ids,
                                          1, mw.vocab_local, mw.vocab_offset, k, cs);
                    if (rc != 0) return rc;
                    rs.h_topk_vals.resize(static_cast<size_t>(k));
                    rs.h_topk_ids.resize(static_cast<size_t>(k));
                    CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_topk_vals.data(), rs.d_topk_vals,
                                                   static_cast<size_t>(k) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, cs));
                    CUDA_CHECK_RET(cudaMemcpyAsync(rs.h_topk_ids.data(), rs.d_topk_ids,
                                                   static_cast<size_t>(k) * sizeof(int32_t),
                                                   cudaMemcpyDeviceToHost, cs));
                }
            }
        }

        CUDA_CHECK_RET(cudaStreamSynchronize(cs));
        rs.kv.h_slot_seq_len[static_cast<size_t>(slot_id)] = start_pos + M;
        auto& hist = rs.kv.h_slot_tokens[static_cast<size_t>(slot_id)];
        hist.insert(hist.end(), a.h_tokens, a.h_tokens + M);
        return 0;
    }

    void rank_worker_loop(int r) {
        CUDA_CHECK(cudaSetDevice(ranks[r].device_id));
        uint64_t seen_epoch = 0;
        for (;;) {
            Cmd cmd = Cmd::None;
            ForwardArgs fa;
            DflyDraftArgs da;
            FinishVerifyArgs fva;
            PreparePrefixArgs ppa;
            int rslot = 0;
            int iarg = 0;
            {
                std::unique_lock<std::mutex> lk(sync_mu);
                start_cv.wait(lk, [&]() { return cmd_epoch > seen_epoch; });
                seen_epoch = cmd_epoch;
                cmd = cur_cmd;
                fa = fwd_args;
                da = dfly_args;
                fva = finish_args;
                ppa = prefix_args;
                rslot = cmd_slot_id;
                iarg = cmd_int_arg;
            }

            if (cmd == Cmd::Shutdown) {
                return;
            }

            int rc = 0;
            RankState& rs = ranks[r];
            if (cmd == Cmd::Forward || cmd == Cmd::Verify) {
                rc = execute_forward_on_rank(r, fa);
            } else if (cmd == Cmd::DflyDraft) {
                rc = execute_dfly_draft_on_rank(r, da);
            } else if (cmd == Cmd::FinishVerifyRound) {
                if (fva.slot_id >= 0 && fva.slot_id < rs.kv.max_slots) {
                    const int clamped = std::max(
                        0, std::min(fva.new_seq_len, rs.kv.h_slot_seq_len[static_cast<size_t>(fva.slot_id)]));
                    rs.kv.h_slot_seq_len[static_cast<size_t>(fva.slot_id)] = clamped;
                    auto& hist = rs.kv.h_slot_tokens[static_cast<size_t>(fva.slot_id)];
                    if (static_cast<int>(hist.size()) > clamped) {
                        hist.resize(static_cast<size_t>(clamped));
                    }
                }
                // Single-CTA async anchor selection onto compute_stream (0 host sync!)
                if (fva.accept_row >= 0 && fva.accept_row < kDflyBlockSize) {
                    rc = detail::dfly_select_anchor(rs.d_verify_h_all,
                                                    rs.scratch.d_dfly_anchor_h,
                                                    rs.d_verify_topk_all,
                                                    rs.scratch.d_dfly_topk_snap,
                                                    fva.accept_row,
                                                    rs.compute_stream);
                }
            } else if (cmd == Cmd::TruncateSlot) {
                if (rslot >= 0 && rslot < rs.kv.max_slots) {
                    const int clamped = std::max(0, std::min(iarg, rs.kv.h_slot_seq_len[static_cast<size_t>(rslot)]));
                    rs.kv.h_slot_seq_len[static_cast<size_t>(rslot)] = clamped;
                    auto& hist = rs.kv.h_slot_tokens[static_cast<size_t>(rslot)];
                    if (static_cast<int>(hist.size()) > clamped) {
                        hist.resize(static_cast<size_t>(clamped));
                    }
                }
            } else if (cmd == Cmd::ResetSlot) {
                rs.kv.reset_slot(rslot);
                if (rslot >= 0 && rslot < rs.kv.max_slots) {
                    rs.kv.h_slot_tokens[static_cast<size_t>(rslot)].clear();
                }
            } else if (cmd == Cmd::WipeBootWarmup) {
                CUDA_CHECK(cudaStreamSynchronize(rs.compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(rs.engram_stream));
                if (rslot >= 0 && rslot < rs.kv.max_slots) {
                    if (rs.kv.d_sparse_kv) {
                        for (int32_t pg : rs.kv.h_kv_pt[static_cast<size_t>(rslot)]) {
                            if (pg >= 0 && pg < rs.kv.num_sparse_pages) {
                                for (int l = 0; l < kNumSparseLayers; ++l) {
                                    uint8_t* dst = rs.kv.d_sparse_kv +
                                                   (static_cast<size_t>(l) * rs.kv.num_sparse_pages +
                                                    static_cast<size_t>(pg)) * kKvPageBytes;
                                    CUDA_CHECK(cudaMemset(dst, 0, kKvPageBytes));
                                }
                            }
                        }
                    }
                    if (rs.kv.d_idx_pool) {
                        for (int32_t pg : rs.kv.h_idx_pt[static_cast<size_t>(rslot)]) {
                            if (pg >= 0 && pg < rs.kv.num_idx_pages) {
                                for (int l = 0; l < kNumSparseLayers; ++l) {
                                    uint8_t* dst = rs.kv.d_idx_pool +
                                                   (static_cast<size_t>(l) * rs.kv.num_idx_pages +
                                                    static_cast<size_t>(pg)) * kIdxPoolPageBytes;
                                    CUDA_CHECK(cudaMemset(dst, 0, kIdxPoolPageBytes));
                                }
                            }
                        }
                    }
                    rs.kv.reset_slot(rslot);
                    rs.kv.h_slot_tokens[static_cast<size_t>(rslot)].clear();
                }
                if (rs.scratch.d_decode_state) {
                    CUDA_CHECK(cudaMemset(rs.scratch.d_decode_state, 0, sizeof(DeviceDecodeState)));
                }
                if (rs.scratch.d_dfly_topk_snap) {
                    CUDA_CHECK(cudaMemset(rs.scratch.d_dfly_topk_snap, 0xFF,
                                          static_cast<size_t>(kDflyNumLayers) * kIdxGroupBudget * sizeof(int32_t)));
                }
                if (rs.scratch.d_dfly_anchor_h) {
                    CUDA_CHECK(cudaMemset(rs.scratch.d_dfly_anchor_h, 0,
                                          static_cast<size_t>(kDflyBlockSize) * kHiddenSize * sizeof(uint16_t)));
                }
                if (rs.d_verify_h_all) {
                    CUDA_CHECK(cudaMemset(rs.d_verify_h_all, 0,
                                          static_cast<size_t>(kDflyBlockSize) * kHiddenSize * sizeof(uint16_t)));
                }
                if (rs.d_verify_topk_all) {
                    CUDA_CHECK(cudaMemset(rs.d_verify_topk_all, 0xFF,
                                          static_cast<size_t>(kDflyNumLayers) * kDflyBlockSize * kIdxGroupBudget * sizeof(int32_t)));
                }
                for (int s = 0; s < kNumEngramLayers; ++s) {
                    rs.scratch.engram_stage[s].num_tokens = 0;
                }
                if (rs.h_decode_state) *rs.h_decode_state = DeviceDecodeState{};
                if (rs.h_dfly_meta) *rs.h_dfly_meta = detail::DflyLaunchMeta{};
                if (rs.h_out_tokens) std::memset(rs.h_out_tokens, 0, kDflyBlockSize * sizeof(int32_t));
                if (rs.h_draft_tokens) std::memset(rs.h_draft_tokens, 0, kDflyBlockSize * sizeof(int32_t));
                if (rs.h_draft_confs) std::memset(rs.h_draft_confs, 0, kDflyBlockSize * sizeof(float));
                CUDA_CHECK(cudaDeviceSynchronize());
            } else if (cmd == Cmd::SetPrefixCache) {
                if (iarg != 0) {
                    rs.kv.enable_prefix_cache(0, kSwaWindow);
                } else {
                    rs.kv.disable_prefix_cache();
                }
            } else if (cmd == Cmd::ClearPrefixCache) {
                const bool was_on = (rs.kv.prefix_cache != nullptr && rs.kv.prefix_cache->enabled());
                rs.kv.disable_prefix_cache();
                if (was_on) {
                    rs.kv.enable_prefix_cache(0, kSwaWindow);
                }
            } else if (cmd == Cmd::PreparePrefix) {
                rank_cached_tokens[r] = 0;
                if (rs.kv.prefix_cache != nullptr && rs.kv.prefix_cache->enabled() &&
                    ppa.h_tokens != nullptr && ppa.n_tokens > kPrefixBlockTokens) {
                    PrefixMatchResult match = rs.kv.prefix_cache->match(
                        ppa.h_tokens, ppa.n_tokens, ppa.slot_id, ppa.same_slot_swa_valid);
                    if (match.same_slot_hit && match.reusable_tokens > ppa.same_slot_common) {
                        // Deeper prefix came from another slot -> rebuild 512-tok SWA tail cleanly
                        const int reduced = std::max(
                            0, ((match.reusable_tokens - kSwaWindow) / 256) * 256);
                        const int keep_blocks = reduced / kPrefixBlockTokens;
                        const int keep_idx = keep_blocks / kPrefixBlocksPerIdx;
                        match.reusable_tokens = reduced;
                        match.same_slot_hit = false;
                        match.swa_rebuild_tokens = std::min(kSwaWindow, ppa.n_tokens - reduced);
                        match.block_hashes.resize(static_cast<size_t>(keep_blocks));
                        match.kv_pages.resize(static_cast<size_t>(keep_blocks));
                        match.idx_pages.resize(static_cast<size_t>(keep_idx));
                    }
                    if (match.reusable_tokens > 0) {
                        rc = rs.kv.attach_prefix_pages(ppa.slot_id, match, ppa.h_tokens, rs.compute_stream);
                        if (rc == 0) {
                            CUDA_CHECK(cudaStreamSynchronize(rs.compute_stream));
                            rank_cached_tokens[r] = match.reusable_tokens;
                        }
                    } else {
                        rs.kv.reset_slot(ppa.slot_id);
                        if (ppa.slot_id >= 0 && ppa.slot_id < rs.kv.max_slots) {
                            rs.kv.h_slot_tokens[static_cast<size_t>(ppa.slot_id)].clear();
                        }
                    }
                } else {
                    rs.kv.reset_slot(ppa.slot_id);
                    if (ppa.slot_id >= 0 && ppa.slot_id < rs.kv.max_slots) {
                        rs.kv.h_slot_tokens[static_cast<size_t>(ppa.slot_id)].clear();
                    }
                }
            } else if (cmd == Cmd::CommitPrefix) {
                if (rs.kv.prefix_cache != nullptr && rs.kv.prefix_cache->enabled()) {
                    (void)rs.kv.commit_slot_prefix_blocks(rslot);
                }
            }

            {
                std::lock_guard<std::mutex> lk(sync_mu);
                rank_rc[r] = rc;
                if (++done_count == kWorldSizeTP2) {
                    done_cv.notify_one();
                }
            }
        }
    }

    int dispatch_cmd_all(Cmd cmd,
                         const ForwardArgs* fa = nullptr,
                         const DflyDraftArgs* da = nullptr,
                         int rslot = 0,
                         int iarg = 0,
                         const FinishVerifyArgs* fva = nullptr,
                         const PreparePrefixArgs* ppa = nullptr)
    {
        {
            std::lock_guard<std::mutex> lk(sync_mu);
            cur_cmd = cmd;
            if (fa) fwd_args = *fa;
            if (da) dfly_args = *da;
            if (fva) finish_args = *fva;
            if (ppa) prefix_args = *ppa;
            cmd_slot_id = rslot;
            cmd_int_arg = iarg;
            done_count = 0;
            rank_rc[0] = 0;
            rank_rc[1] = 0;
            ++cmd_epoch;
        }
        start_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(sync_mu);
            done_cv.wait(lk, [&]() { return done_count == kWorldSizeTP2; });
        }
        if (rank_rc[0] != 0) return rank_rc[0];
        if (rank_rc[1] != 0) return rank_rc[1];
        return 0;
    }

    void build_ctx3(int slot_id, const int32_t* h_tokens, int chunk_M, std::vector<int32_t>& h_ctx3) const {
        const int start_pos = ranks[0].kv.h_slot_seq_len[static_cast<size_t>(slot_id)];
        const auto& hist = ranks[0].kv.h_slot_tokens[static_cast<size_t>(slot_id)];
        h_ctx3.resize(static_cast<size_t>(chunk_M) * 3);
        auto token_at = [&](int pos) -> int32_t {
            if (pos < 0) return -1;
            if (pos < start_pos) {
                return (static_cast<size_t>(pos) < hist.size())
                    ? hist[static_cast<size_t>(pos)] : -1;
            }
            const int local_m = pos - start_pos;
            return (local_m < chunk_M) ? h_tokens[local_m] : -1;
        };
        for (int m = 0; m < chunk_M; ++m) {
            const int p = start_pos + m;
            h_ctx3[static_cast<size_t>(m) * 3 + 0] = token_at(p - 2);
            h_ctx3[static_cast<size_t>(m) * 3 + 1] = token_at(p - 1);
            h_ctx3[static_cast<size_t>(m) * 3 + 2] = h_tokens[m];
        }
    }

    int run_tokens_locked(int slot_id,
                          const int32_t* h_tokens,
                          int n_tokens,
                          bool all_row_logits,
                          int32_t* out_tokens,
                          float* h_topk_logits,
                          int32_t* h_topk_ids,
                          int topk,
                          const LayerHookFn* hook)
    {
        if (slot_id < 0 || slot_id >= cfg.max_concurrency) {
            std::fprintf(stderr, "[HY41 Engine] Invalid slot_id=%d (max=%d)\n",
                         slot_id, cfg.max_concurrency);
            return -1;
        }
        if (!h_tokens || n_tokens <= 0) return -1;
        if (all_row_logits && n_tokens > kDflyBlockSize) {
            std::fprintf(stderr, "[HY41 Engine] forward_verify_step requires M <= %d (got %d)\n",
                         kDflyBlockSize, n_tokens);
            return -1;
        }

        const int max_chunk = std::max(1, std::min(cfg.max_batch_tokens, cfg.max_prefill_chunk));
        const int clamped_topk = std::max(0, std::min(topk, kMaxEngineTopK));
        const bool sp2_ready = cfg.enable_sp2_prefill && ranks[0].weights.layers[0].sp2.valid;

        std::vector<int32_t> h_ctx3;

        int off = 0;
        while (off < n_tokens) {
            int chunk_M = std::min(max_chunk, n_tokens - off);
            // If SP2 enabled and chunk > 256 is odd, run an even SP2 prefix first, then 1-token tail
            if (sp2_ready && !all_row_logits && hook == nullptr && chunk_M > 256 && (chunk_M & 1) != 0) {
                chunk_M -= 1;
            }
            const bool is_last = (off + chunk_M == n_tokens);
            const int start_pos = ranks[0].kv.h_slot_seq_len[static_cast<size_t>(slot_id)];
            const bool use_sp2 = sp2_ready && !all_row_logits && hook == nullptr &&
                                 chunk_M >= 256 && (chunk_M % 2 == 0);

            build_ctx3(slot_id, h_tokens + off, chunk_M, h_ctx3);

            ForwardArgs fa;
            fa.slot_id = slot_id;
            fa.start_pos = start_pos;
            fa.M = chunk_M;
            fa.compute_logits = is_last;
            fa.all_row_logits = all_row_logits;
            fa.use_sp2 = use_sp2;
            fa.topk = (is_last && !all_row_logits && h_topk_logits && h_topk_ids) ? clamped_topk : 0;
            fa.h_tokens = h_tokens + off;
            fa.h_ctx3 = h_ctx3.data();
            fa.hook = hook;

            int rc = dispatch_cmd_all(all_row_logits ? Cmd::Verify : Cmd::Forward, &fa);
            if (rc != 0) return rc;
            off += chunk_M;
        }

        if (out_tokens) {
            if (all_row_logits) {
                std::memcpy(out_tokens, ranks[0].h_out_tokens, static_cast<size_t>(n_tokens) * sizeof(int32_t));
            } else {
                *out_tokens = ranks[0].h_out_tokens[0];
            }
        }

        if (!all_row_logits && clamped_topk > 0 && h_topk_logits && h_topk_ids) {
            std::vector<std::pair<float, int32_t>> merged;
            merged.reserve(static_cast<size_t>(clamped_topk) * 2);
            for (int r = 0; r < kWorldSizeTP2; ++r) {
                for (int i = 0; i < clamped_topk; ++i) {
                    merged.emplace_back(ranks[r].h_topk_vals[static_cast<size_t>(i)],
                                        ranks[r].h_topk_ids[static_cast<size_t>(i)]);
                }
            }
            std::sort(merged.begin(), merged.end(),
                      [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            for (int i = 0; i < clamped_topk; ++i) {
                h_topk_logits[i] = merged[static_cast<size_t>(i)].first;
                h_topk_ids[i] = merged[static_cast<size_t>(i)].second;
            }
        }

        return 0;
    }

    void cleanup() {
        if (threads_running) {
            {
                std::lock_guard<std::mutex> lk(sync_mu);
                cur_cmd = Cmd::Shutdown;
                ++cmd_epoch;
            }
            start_cv.notify_all();
            for (int r = 0; r < kWorldSizeTP2; ++r) {
                if (rank_threads[r].joinable()) rank_threads[r].join();
            }
            threads_running = false;
        }

        if (engram_rt) {
            engram_host_destroy(engram_rt);
            engram_rt = nullptr;
        }

        for (int r = 0; r < kWorldSizeTP2; ++r) {
            RankState& rs = ranks[r];
            cudaSetDevice(rs.device_id);
            rs.graph_decode.reset();
            rs.graph_verify.reset();
            rs.graph_dfly.reset();
            if (rs.h_decode_state) { cudaFreeHost(rs.h_decode_state); rs.h_decode_state = nullptr; }
            if (rs.h_dfly_meta) { cudaFreeHost(rs.h_dfly_meta); rs.h_dfly_meta = nullptr; }
            if (rs.h_out_tokens) { cudaFreeHost(rs.h_out_tokens); rs.h_out_tokens = nullptr; }
            if (rs.h_draft_tokens) { cudaFreeHost(rs.h_draft_tokens); rs.h_draft_tokens = nullptr; }
            if (rs.h_draft_confs) { cudaFreeHost(rs.h_draft_confs); rs.h_draft_confs = nullptr; }
            if (rs.d_topk_vals) { cudaFree(rs.d_topk_vals); rs.d_topk_vals = nullptr; }
            if (rs.d_topk_ids) { cudaFree(rs.d_topk_ids); rs.d_topk_ids = nullptr; }
            if (rs.d_verify_h_all) { cudaFree(rs.d_verify_h_all); rs.d_verify_h_all = nullptr; }
            if (rs.d_verify_topk_all) { cudaFree(rs.d_verify_topk_all); rs.d_verify_topk_all = nullptr; }
            rs.scratch.destroy();
            rs.kv.destroy();
            free_model_weights_rank(&rs.weights);
            if (rs.lt) { lt_ctx_destroy(rs.lt); rs.lt = nullptr; }
            if (rs.compute_stream) { cudaStreamDestroy(rs.compute_stream); rs.compute_stream = nullptr; }
            if (rs.engram_stream) { cudaStreamDestroy(rs.engram_stream); rs.engram_stream = nullptr; }
        }

        if (comm_initialized) {
            comm_destroy(comm);
            comm_initialized = false;
        }
    }
};

// ============================================================================
// Public Hy41Engine Methods (include/hy41/engine.h)
// ============================================================================

int Hy41Engine::create(const RuntimeConfig& cfg, Hy41Engine** out_engine) {
    if (!out_engine) return -1;
    *out_engine = nullptr;

    if (cfg.tp_size != kWorldSizeTP2) {
        std::fprintf(stderr, "[HY41 Engine] Engine requires tp_size == 2 (got %d)\n", cfg.tp_size);
        return -1;
    }

    int rc = validate_model_config(cfg);
    if (rc != 0) {
        std::fprintf(stderr, "[HY41 Engine] validate_model_config failed (%d)\n", rc);
        return rc;
    }

    auto* eng = new Hy41Engine();
    eng->impl_ = new Impl();
    Impl* impl = eng->impl_;
    impl->cfg = cfg;

    for (int r = 0; r < kWorldSizeTP2; ++r) {
        impl->ranks[r].rank = r;
        impl->ranks[r].device_id = cfg.gpu_ids[r];
    }

    rc = comm_init(impl->comm, cfg.gpu_ids);
    if (rc != 0) {
        std::fprintf(stderr, "[HY41 Engine] comm_init failed (%d)\n", rc);
        delete eng;
        return rc;
    }
    impl->comm_initialized = true;

    WeightStore store;
    rc = store.open(cfg.model_dir);
    if (rc != 0) {
        std::fprintf(stderr, "[HY41 Engine] WeightStore::open(%s) failed (%d)\n",
                     cfg.model_dir.c_str(), rc);
        delete eng;
        return rc;
    }

    int init_rc[kWorldSizeTP2] = {0, 0};
    std::thread init_threads[kWorldSizeTP2];
    const int engram_heads_per_gpu = cfg.enable_sp2_prefill ? kEngramNumHeads : (kEngramNumHeads / 2);

    for (int r = 0; r < kWorldSizeTP2; ++r) {
        init_threads[r] = std::thread([&, r]() {
            Impl::RankState& rs = impl->ranks[r];
            cudaError_t cerr = cudaSetDevice(rs.device_id);
            if (cerr != cudaSuccess) { init_rc[r] = static_cast<int>(cerr); return; }

            int low_prio = 0, high_prio = 0;
            cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
            if (cudaStreamCreateWithPriority(&rs.compute_stream, cudaStreamNonBlocking, high_prio) != cudaSuccess ||
                cudaStreamCreateWithFlags(&rs.engram_stream, cudaStreamNonBlocking) != cudaSuccess) {
                init_rc[r] = -1;
                return;
            }

            int lrc = lt_ctx_create(&rs.lt, rs.device_id);
            if (lrc != 0) { init_rc[r] = lrc; return; }

            lrc = load_model_weights_rank(store, cfg, r, &rs.weights, rs.compute_stream);
            if (lrc != 0) { init_rc[r] = lrc; return; }

            lrc = rs.kv.init(rs.device_id, cfg);
            if (lrc != 0) { init_rc[r] = lrc; return; }
            if (static_cast<int>(rs.kv.h_slot_tokens.size()) < cfg.max_concurrency) {
                rs.kv.h_slot_tokens.resize(static_cast<size_t>(cfg.max_concurrency));
            }
            if (static_cast<int>(rs.kv.h_slot_seq_len.size()) < cfg.max_concurrency) {
                rs.kv.h_slot_seq_len.resize(static_cast<size_t>(cfg.max_concurrency), 0);
            }

            lrc = rs.scratch.init(rs.device_id, cfg.max_batch_tokens, engram_heads_per_gpu);
            if (lrc != 0) { init_rc[r] = lrc; return; }

            if (cudaMalloc(&rs.d_topk_vals, static_cast<size_t>(kMaxEngineTopK) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&rs.d_topk_ids, static_cast<size_t>(kMaxEngineTopK) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&rs.d_verify_h_all, static_cast<size_t>(kDflyBlockSize) * kHiddenSize * 2) != cudaSuccess ||
                cudaMalloc(&rs.d_verify_topk_all,
                           static_cast<size_t>(kDflyNumLayers) * kDflyBlockSize * kIdxGroupBudget * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&rs.h_decode_state, sizeof(DeviceDecodeState), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&rs.h_dfly_meta, sizeof(detail::DflyLaunchMeta), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&rs.h_out_tokens, kDflyBlockSize * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&rs.h_draft_tokens, kDflyBlockSize * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&rs.h_draft_confs, kDflyBlockSize * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                init_rc[r] = -1;
                return;
            }
            *rs.h_decode_state = DeviceDecodeState{};
            *rs.h_dfly_meta    = detail::DflyLaunchMeta{};

            cerr = cudaStreamSynchronize(rs.compute_stream);
            if (cerr != cudaSuccess) { init_rc[r] = static_cast<int>(cerr); return; }
        });
    }
    for (int r = 0; r < kWorldSizeTP2; ++r) init_threads[r].join();

    store.advise_dontneed_all();
    store.close();

    if (init_rc[0] != 0 || init_rc[1] != 0) {
        std::fprintf(stderr, "[HY41 Engine] GPU init failed (r0=%d, r1=%d)\n", init_rc[0], init_rc[1]);
        delete eng;
        return (init_rc[0] != 0) ? init_rc[0] : init_rc[1];
    }

    if (cfg.load_engram_tables) {
        rc = engram_host_init(&impl->engram_rt,
                              cfg.model_dir.c_str(),
                              cfg.engram_numa_node,
                              cfg.engram_num_workers,
                              cfg.max_batch_tokens,
                              /*skip_table_load=*/false);
        if (rc != 0) {
            std::fprintf(stderr, "[HY41 Engine] engram_host_init failed (%d)\n", rc);
            delete eng;
            return rc;
        }
    }

    size_t bar1_used = 0, bar1_total = 0;
    if (comm_audit_bar1(cfg.gpu_ids[1], &bar1_used, &bar1_total) == 0 && cfg.verbose) {
        std::fprintf(stderr, "[HY41 Engine] GPU %d BAR1 used: %zu MiB / %zu MiB\n",
                     cfg.gpu_ids[1], bar1_used, bar1_total);
    }

    impl->threads_running = true;
    for (int r = 0; r < kWorldSizeTP2; ++r) {
        impl->rank_threads[r] = std::thread([impl, r]() { impl->rank_worker_loop(r); });
    }

    // Boot-time synthetic warmup & CUDA Graph pre-capture on slot 0:
    //   Pre-warms SP2/TP2 cuBLASLt descriptors & PtxExpertDesc GPU tables and pre-captures
    //   42L M=1 Decode, 5L DFly2.1 Draft, and 42L M=1+N Verify CUDA Graphs at boot so
    //   Cold-Boot Request #1 executes with warm TTFT and zero mid-request lazy capture,
    //   then wipes slot 0, prefix cache & runtime metrics back to spotless cold state!
    if (cfg.use_cuda_graph() &&
        cfg.max_model_len >= 64 &&
        impl->ranks[0].kv.max_slots > 0 &&
        impl->ranks[0].kv.num_sparse_pages >= 2 &&
        impl->ranks[0].kv.num_idx_pages >= 1) {
        const bool can_sp2_warm = cfg.enable_sp2_prefill &&
                                  impl->ranks[0].weights.layers[0].sp2.valid &&
                                  cfg.max_batch_tokens >= 256 &&
                                  cfg.max_model_len >= 320 &&
                                  impl->ranks[0].kv.num_sparse_pages >= 6 &&
                                  impl->ranks[0].kv.num_idx_pages >= 2;
        std::vector<int32_t> synth_toks(static_cast<size_t>(can_sp2_warm ? 256 : 16));
        for (size_t i = 0; i < synth_toks.size(); ++i) {
            synth_toks[i] = static_cast<int32_t>(512 + (i % 64));
        }

        int32_t warm_tok = 512;
        int wrc = impl->run_tokens_locked(/*slot_id=*/0,
                                          synth_toks.data(),
                                          static_cast<int>(synth_toks.size()),
                                          /*all_row_logits=*/false,
                                          &warm_tok,
                                          nullptr, nullptr, 0, nullptr);
        if (wrc == 0 && can_sp2_warm && cfg.max_batch_tokens >= 16) {
            wrc = impl->run_tokens_locked(/*slot_id=*/0,
                                          synth_toks.data(),
                                          16,
                                          /*all_row_logits=*/false,
                                          &warm_tok,
                                          nullptr, nullptr, 0, nullptr);
        }
        if (wrc == 0) {
            int32_t dec_tok = 512;
            wrc = impl->run_tokens_locked(/*slot_id=*/0,
                                          &warm_tok,
                                          1,
                                          /*all_row_logits=*/false,
                                          &dec_tok,
                                          nullptr, nullptr, 0, nullptr);
            warm_tok = dec_tok;
        }
        if (wrc == 0 && cfg.use_dfly() && impl->ranks[0].weights.dfly.loaded) {
            const int N = std::max(1, std::min(cfg.dfly_num_spec_tokens, kDflyMaxSlots));
            Impl::DflyDraftArgs da;
            da.slot_id = 0;
            da.anchor_pos = impl->ranks[0].kv.h_slot_seq_len[0];
            da.bonus_token = warm_tok;
            da.num_spec = N;
            da.compute_conf = false;
            wrc = impl->dispatch_cmd_all(Impl::Cmd::DflyDraft, nullptr, &da);
            if (wrc == 0) {
                int32_t verify_in[kDflyBlockSize]{};
                int32_t target_out[kDflyBlockSize]{};
                verify_in[0] = warm_tok;
                for (int i = 0; i < N; ++i) {
                    verify_in[1 + i] = impl->ranks[0].h_draft_tokens[i];
                }
                wrc = impl->run_tokens_locked(/*slot_id=*/0,
                                              verify_in,
                                              1 + N,
                                              /*all_row_logits=*/true,
                                              target_out,
                                              nullptr, nullptr, 0, nullptr);
            }
        }
        if (wrc != 0) {
            std::fprintf(stderr, "[HY41 Engine] Boot-time CUDA Graph pre-capture failed (%d)\n", wrc);
            delete eng;
            return wrc;
        }

        (void)impl->dispatch_cmd_all(Impl::Cmd::WipeBootWarmup, nullptr, nullptr, /*rslot=*/0);
        (void)impl->dispatch_cmd_all(Impl::Cmd::ClearPrefixCache);
        {
            std::lock_guard<std::mutex> mlk(impl->metrics_mu);
            impl->rt_metrics = RuntimeMetrics{};
        }
    }

    *out_engine = eng;
    return 0;
}

Hy41Engine::~Hy41Engine() {
    if (impl_) {
        impl_->cleanup();
        delete impl_;
        impl_ = nullptr;
    }
}

int Hy41Engine::forward_prefill(int slot_id,
                                const int32_t* h_tokens,
                                int n_tokens,
                                int32_t* out_next_token,
                                float* h_topk_logits,
                                int32_t* h_topk_ids,
                                int topk,
                                const LayerHookFn* hook)
{
    if (!impl_) return -1;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    return impl_->run_tokens_locked(slot_id, h_tokens, n_tokens, /*all_row_logits=*/false,
                                    out_next_token, h_topk_logits, h_topk_ids, topk, hook);
}

int Hy41Engine::forward_decode_step(int slot_id,
                                    int32_t input_token,
                                    int32_t* out_next_token,
                                    float* h_topk_logits,
                                    int32_t* h_topk_ids,
                                    int topk)
{
    if (!impl_) return -1;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    return impl_->run_tokens_locked(slot_id, &input_token, 1, /*all_row_logits=*/false,
                                    out_next_token, h_topk_logits, h_topk_ids, topk, nullptr);
}

int Hy41Engine::forward_verify_step(int slot_id,
                                    const int32_t* h_tokens,
                                    int M,
                                    int32_t* out_target_tokens)
{
    if (!impl_) return -1;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    return impl_->run_tokens_locked(slot_id, h_tokens, M, /*all_row_logits=*/true,
                                    out_target_tokens, nullptr, nullptr, 0, nullptr);
}

void Hy41Engine::truncate_slot_len(int slot_id, int new_seq_len) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    impl_->dispatch_cmd_all(Impl::Cmd::TruncateSlot, nullptr, nullptr, slot_id, new_seq_len);
}

int Hy41Engine::generate_speculative_dfly(int slot_id,
                                          int32_t first_token,
                                          int max_new_tokens,
                                          int32_t eos_token_id,
                                          std::vector<int32_t>* out_tokens,
                                          int* out_draft_rounds,
                                          double* out_mean_accept)
{
    if (!impl_ || !out_tokens || max_new_tokens < 0) return -1;
    out_tokens->clear();
    if (out_draft_rounds) *out_draft_rounds = 0;
    if (out_mean_accept) *out_mean_accept = 0.0;
    if (max_new_tokens == 0) return 0;

    out_tokens->push_back(first_token);
    if (max_new_tokens == 1 || (eos_token_id >= 0 && first_token == eos_token_id)) {
        return 0;
    }

    // Fallback to plain M=1 greedy decode if DFly weights were not loaded
    if (!impl_->ranks[0].weights.dfly.loaded) {
        int32_t cur = first_token;
        for (int step = 1; step < max_new_tokens; ++step) {
            int32_t next_tok = -1;
            int rc = forward_decode_step(slot_id, cur, &next_tok);
            if (rc != 0) return rc;
            out_tokens->push_back(next_tok);
            cur = next_tok;
            if (eos_token_id >= 0 && cur == eos_token_id) break;
        }
        if (out_draft_rounds) *out_draft_rounds = static_cast<int>(out_tokens->size()) - 1;
        if (out_mean_accept) *out_mean_accept = 1.0;
        return 0;
    }

    const int N = std::max(1, std::min(impl_->cfg.dfly_num_spec_tokens, kDflyMaxSlots));
    int32_t bonus = first_token;
    int rounds = 0;
    int total_emitted = 0;

    std::lock_guard<std::mutex> lock(impl_->api_mu);

    while (static_cast<int>(out_tokens->size()) < max_new_tokens) {
        const int anchor_pos = impl_->ranks[0].kv.h_slot_seq_len[static_cast<size_t>(slot_id)];

        // 1. Draft N speculative tokens via 5-layer DFly2.1
        Impl::DflyDraftArgs da;
        da.slot_id = slot_id;
        da.anchor_pos = anchor_pos;
        da.bonus_token = bonus;
        da.num_spec = N;
        int rc = impl_->dispatch_cmd_all(Impl::Cmd::DflyDraft, nullptr, &da);
        if (rc != 0) return rc;

        // 2. Verify [bonus, draft_0 .. draft_{N-1}] in 1 parallel target pass (M = 1 + N)
        int32_t verify_in[kDflyBlockSize];
        int32_t target_out[kDflyBlockSize];
        verify_in[0] = bonus;
        for (int i = 0; i < N; ++i) {
            verify_in[1 + i] = impl_->ranks[0].h_draft_tokens[i];
        }

        rc = impl_->run_tokens_locked(slot_id, verify_in, 1 + N, /*all_row_logits=*/true,
                                      target_out, nullptr, nullptr, 0, nullptr);
        if (rc != 0) return rc;

        // 3. Exact lossless greedy verification: accept longest prefix matching target_out
        int k = 0;
        while (k < N && verify_in[1 + k] == target_out[k]) {
            ++k;
        }
        const int32_t next_bonus = target_out[k];

        // 4. Roll back rejected suffix + select exact accepted row k anchor asynchronously in 1 dispatch!
        Impl::FinishVerifyArgs fva;
        fva.slot_id = slot_id;
        fva.new_seq_len = anchor_pos + k + 1;
        fva.accept_row = k;
        rc = impl_->dispatch_cmd_all(Impl::Cmd::FinishVerifyRound, nullptr, nullptr, 0, 0, &fva);
        if (rc != 0) return rc;

        ++rounds;
        total_emitted += (k + 1);

        bool stop = false;
        for (int i = 0; i < k; ++i) {
            if (static_cast<int>(out_tokens->size()) < max_new_tokens) {
                int32_t tok = verify_in[1 + i];
                out_tokens->push_back(tok);
                if (eos_token_id >= 0 && tok == eos_token_id) {
                    stop = true;
                    break;
                }
            }
        }
        if (!stop && static_cast<int>(out_tokens->size()) < max_new_tokens) {
            out_tokens->push_back(next_bonus);
            if (eos_token_id >= 0 && next_bonus == eos_token_id) {
                stop = true;
            }
        }
        if (stop) break;
        bonus = next_bonus;
    }

    if (out_draft_rounds) *out_draft_rounds = rounds;
    if (out_mean_accept) {
        *out_mean_accept = (rounds > 0) ? (static_cast<double>(total_emitted) / rounds) : 0.0;
    }
    return 0;
}

void Hy41Engine::reset_slot(int slot_id) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    impl_->dispatch_cmd_all(Impl::Cmd::ResetSlot, nullptr, nullptr, slot_id);
}

const RuntimeConfig& Hy41Engine::config() const {
    return impl_->cfg;
}

// ============================================================================
// Phase 3 Prefix Cache, Live Metrics & Streaming Generation API
// ============================================================================

void Hy41Engine::set_prefix_cache_enabled(bool enabled) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    impl_->prefix_cache_on = enabled;
    impl_->dispatch_cmd_all(Impl::Cmd::SetPrefixCache, nullptr, nullptr, 0, enabled ? 1 : 0);
}

bool Hy41Engine::prefix_cache_enabled() const {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    return impl_->prefix_cache_on;
}

PrefixCacheStats Hy41Engine::prefix_cache_stats() const {
    if (!impl_) return PrefixCacheStats{};
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    return impl_->ranks[0].kv.prefix_cache_stats();
}

void Hy41Engine::clear_prefix_cache() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    impl_->dispatch_cmd_all(Impl::Cmd::ClearPrefixCache);
}

Hy41Engine::RuntimeMetrics Hy41Engine::runtime_metrics() const {
    if (!impl_) return RuntimeMetrics{};
    RuntimeMetrics out;
    {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        out = impl_->rt_metrics;
    }
    std::lock_guard<std::mutex> lock(impl_->api_mu);
    out.prefix_cache = impl_->ranks[0].kv.prefix_cache_stats();
    return out;
}

int Hy41Engine::generate_stream(int slot_id,
                                const int32_t* prompt_tokens,
                                int n_prompt_tokens,
                                int max_new_tokens,
                                const std::vector<int32_t>& stop_token_ids,
                                float temperature,
                                float top_p,
                                int top_k,
                                uint64_t seed,
                                const StreamTokenCallback& on_token,
                                int* out_cached_prompt_tokens,
                                int* out_generated_tokens,
                                int* out_draft_rounds,
                                int* out_drafted_tokens,
                                int* out_accepted_tokens)
{
    (void)temperature;
    (void)top_p;
    (void)top_k;
    (void)seed;

    if (!impl_ || !prompt_tokens || n_prompt_tokens <= 0 || max_new_tokens < 0) return -1;
    if (out_cached_prompt_tokens) *out_cached_prompt_tokens = 0;
    if (out_generated_tokens) *out_generated_tokens = 0;
    if (out_draft_rounds) *out_draft_rounds = 0;
    if (out_drafted_tokens) *out_drafted_tokens = 0;
    if (out_accepted_tokens) *out_accepted_tokens = 0;

    std::lock_guard<std::mutex> lock(impl_->api_mu);

    {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        ++impl_->rt_metrics.total_requests;
        ++impl_->rt_metrics.active_requests;
    }
    struct ActiveGuard {
        std::mutex& mu;
        RuntimeMetrics& m;
        ~ActiveGuard() {
            std::lock_guard<std::mutex> mlk(mu);
            if (m.active_requests > 0) --m.active_requests;
        }
    } active_guard{impl_->metrics_mu, impl_->rt_metrics};

    if (slot_id < 0 || slot_id >= impl_->cfg.max_concurrency) {
        std::fprintf(stderr, "[HY41 Engine] Invalid slot_id=%d (max=%d)\n",
                     slot_id, impl_->cfg.max_concurrency);
        return -1;
    }

    auto is_stop = [&](int32_t tok) -> bool {
        for (int32_t s : stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    };

    // 1. Block-64 Radix Prefix Cache lookup & attachment (or clean cold reset)
    int cached_tokens = 0;
    if (impl_->prefix_cache_on && impl_->ranks[0].kv.prefix_cache != nullptr) {
        const auto& prev_hist = impl_->ranks[0].kv.h_slot_tokens[static_cast<size_t>(slot_id)];
        int common = 0;
        const int max_cmp = std::min(static_cast<int>(prev_hist.size()), n_prompt_tokens - 1);
        while (common < max_cmp && prev_hist[static_cast<size_t>(common)] == prompt_tokens[common]) {
            ++common;
        }
        const int swa_slack = impl_->ranks[0].kv.swa_circular_cap - kSwaWindow;
        const bool swa_intact = (common >= kPrefixBlockTokens) &&
                                (static_cast<int>(prev_hist.size()) - common <= swa_slack);

        Impl::PreparePrefixArgs ppa;
        ppa.slot_id = slot_id;
        ppa.h_tokens = prompt_tokens;
        ppa.n_tokens = n_prompt_tokens;
        ppa.same_slot_common = common;
        ppa.same_slot_swa_valid = swa_intact;

        int rc = impl_->dispatch_cmd_all(Impl::Cmd::PreparePrefix, nullptr, nullptr, 0, 0, nullptr, &ppa);
        if (rc != 0) return rc;
        cached_tokens = std::min(impl_->rank_cached_tokens[0], impl_->rank_cached_tokens[1]);
    } else {
        int rc = impl_->dispatch_cmd_all(Impl::Cmd::ResetSlot, nullptr, nullptr, slot_id);
        if (rc != 0) return rc;
    }

    if (cached_tokens >= n_prompt_tokens) cached_tokens = 0;
    const int suffix_len = n_prompt_tokens - cached_tokens;
    if (out_cached_prompt_tokens) *out_cached_prompt_tokens = cached_tokens;

    // 2. Prefill uncached suffix (always >= 1 token so exact logits & DFly anchor are produced!)
    int32_t first_tok = -1;
    int rc = impl_->run_tokens_locked(slot_id,
                                      prompt_tokens + cached_tokens,
                                      suffix_len,
                                      /*all_row_logits=*/false,
                                      &first_tok,
                                      nullptr,
                                      nullptr,
                                      0,
                                      nullptr);
    if (rc != 0) return rc;

    {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        impl_->rt_metrics.prefill_tokens += static_cast<uint64_t>(suffix_len);
    }

    if (impl_->prefix_cache_on) {
        (void)impl_->dispatch_cmd_all(Impl::Cmd::CommitPrefix, nullptr, nullptr, slot_id);
    }

    if (max_new_tokens == 0 || is_stop(first_tok)) {
        return 0;
    }

    int generated = 1;
    int rounds = 0;
    int drafted = 0;
    int accepted = 0;

    bool keep_going = true;
    if (on_token) {
        keep_going = on_token(first_tok);
    }

    // 3. Streaming decode: DFly2.1 speculative loop when loaded, else M=1 graphed/eager decode
    if (keep_going && generated < max_new_tokens) {
        if (impl_->cfg.use_dfly() && impl_->ranks[0].weights.dfly.loaded) {
            const int N = std::max(1, std::min(impl_->cfg.dfly_num_spec_tokens, kDflyMaxSlots));
            int32_t bonus = first_tok;

            while (keep_going && generated < max_new_tokens) {
                const int anchor_pos = impl_->ranks[0].kv.h_slot_seq_len[static_cast<size_t>(slot_id)];

                Impl::DflyDraftArgs da;
                da.slot_id = slot_id;
                da.anchor_pos = anchor_pos;
                da.bonus_token = bonus;
                da.num_spec = N;
                da.compute_conf = false;
                rc = impl_->dispatch_cmd_all(Impl::Cmd::DflyDraft, nullptr, &da);
                if (rc != 0) return rc;

                int32_t verify_in[kDflyBlockSize];
                int32_t target_out[kDflyBlockSize];
                verify_in[0] = bonus;
                for (int i = 0; i < N; ++i) {
                    verify_in[1 + i] = impl_->ranks[0].h_draft_tokens[i];
                }

                rc = impl_->run_tokens_locked(slot_id, verify_in, 1 + N, /*all_row_logits=*/true,
                                              target_out, nullptr, nullptr, 0, nullptr);
                if (rc != 0) return rc;

                int k = 0;
                while (k < N && verify_in[1 + k] == target_out[k]) {
                    ++k;
                }
                const int32_t next_bonus = target_out[k];

                Impl::FinishVerifyArgs fva;
                fva.slot_id = slot_id;
                fva.new_seq_len = anchor_pos + k + 1;
                fva.accept_row = k;
                rc = impl_->dispatch_cmd_all(Impl::Cmd::FinishVerifyRound, nullptr, nullptr, 0, 0, &fva);
                if (rc != 0) return rc;

                ++rounds;
                drafted += N;
                accepted += k;

                for (int i = 0; i < k && keep_going && generated < max_new_tokens; ++i) {
                    const int32_t tok = verify_in[1 + i];
                    if (is_stop(tok)) {
                        keep_going = false;
                        break;
                    }
                    ++generated;
                    if (on_token && !on_token(tok)) {
                        keep_going = false;
                        break;
                    }
                }
                if (keep_going && generated < max_new_tokens) {
                    if (is_stop(next_bonus)) {
                        keep_going = false;
                    } else {
                        ++generated;
                        if (on_token && !on_token(next_bonus)) {
                            keep_going = false;
                        }
                    }
                }
                bonus = next_bonus;
            }
        } else {
            int32_t cur = first_tok;
            while (keep_going && generated < max_new_tokens) {
                int32_t next_tok = -1;
                rc = impl_->run_tokens_locked(slot_id, &cur, 1, /*all_row_logits=*/false,
                                              &next_tok, nullptr, nullptr, 0, nullptr);
                if (rc != 0) return rc;
                if (is_stop(next_tok)) break;
                ++generated;
                if (on_token && !on_token(next_tok)) break;
                cur = next_tok;
            }
        }
    }

    // Skip post-decode prefix-cache commit on long (> 1024-token) CoT generations so
    // dense reasoning blocks never churn prompt prefix-cache capacity; short multi-turn /
    // tool-call replies (<= 1024 tokens) remain cached for instant same-slot continuation.
    if (impl_->prefix_cache_on && generated <= 1024) {
        (void)impl_->dispatch_cmd_all(Impl::Cmd::CommitPrefix, nullptr, nullptr, slot_id);
    }

    {
        std::lock_guard<std::mutex> mlk(impl_->metrics_mu);
        impl_->rt_metrics.decode_tokens += static_cast<uint64_t>(generated);
        impl_->rt_metrics.dfly_rounds += static_cast<uint64_t>(rounds);
        impl_->rt_metrics.dfly_drafted_tokens += static_cast<uint64_t>(drafted);
        impl_->rt_metrics.dfly_accepted_tokens += static_cast<uint64_t>(accepted);
    }

    if (out_generated_tokens) *out_generated_tokens = generated;
    if (out_draft_rounds) *out_draft_rounds = rounds;
    if (out_drafted_tokens) *out_drafted_tokens = drafted;
    if (out_accepted_tokens) *out_accepted_tokens = accepted;
    return 0;
}

} // namespace hy41
