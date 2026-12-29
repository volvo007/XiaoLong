#pragma once
// ============================================================================
// Hy4.1-flash Top-Level Engine, Weight Descriptors, KVPool & Scratch Contract
//   Exact shapes, dtypes, and TP=2 sharding annotations matching SPEC.md 1:1
//   so all 4 Phase 1 coders compile cleanly together on the first attempt.
// ============================================================================

#include "config.h"
#include "comm.h"
#include "engram.h"
#include "kernels.h"
#include "prefix_cache.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace hy41 {

// ============================================================================
// 1. Zero-Copy mmap Safetensors WeightStore (src/weights/safetensors.cpp)
// ============================================================================
enum class DType : uint8_t {
    Unknown = 0,
    U8      = 1,
    I32     = 2,
    F8_E4M3 = 3,
    BF16    = 4,
    F16     = 5,
    F32     = 6
};

struct TensorMeta {
    std::string          name;
    std::string          shard_path;
    DType                dtype      = DType::Unknown;
    std::vector<int64_t> shape;
    uint64_t             data_off   = 0; // Byte offset inside mmap'd shard file
    uint64_t             nbytes     = 0;
};

struct WeightStore {
    struct MappedShard {
        int         fd    = -1;
        void*       base  = nullptr;
        size_t      size  = 0;
        std::string path;
    };

    std::string                                model_dir;
    std::vector<MappedShard>                   shards;
    std::unordered_map<std::string, TensorMeta> tensors;
    std::unordered_map<std::string, size_t>    shard_idx_by_path;

    int open(const std::string& dir);
    void close();

    const TensorMeta* find(const std::string& name) const;
    const void* data_ptr(const TensorMeta& meta) const; // Direct mmap pointer (zero copy!)
    void advise_dontneed_all();                         // Release OS page cache post-GPU upload
};

// ============================================================================
// 2. Deterministic GPU VRAM Bump Arena (src/core/arena.cpp)
// ============================================================================
struct DeviceArena {
    int     device_id = 0;
    uint8_t* base     = nullptr;
    size_t  capacity  = 0;
    size_t  offset    = 0;

    int  init(int dev_id, size_t bytes);
    void destroy();
    void reset() { offset = 0; }
    void* alloc(size_t bytes, size_t alignment = 256);
};

// ============================================================================
// 3. Per-GPU Weight Hierarchy (Exact Shapes, Dtypes & TP=2 Sharding Rules!)
//    Notation: [REP] = replicated full tensor on both GPUs
//              [TP2] = sharded 1/2 per GPU (unless enable_sp2_prefill replicates)
// ============================================================================

struct IhcSubWeights {
    // All FP32 [REP] (SPEC.md §1.4)
    float* hc_fn    = nullptr; // [8, 12288] F32
    float* hc_base  = nullptr; // [8]        F32
    float* hc_scale = nullptr; // [2]        F32
};

struct EngramLayerGpuWeights {
    // Present ONLY on layers {1, 11, 21, 31}; NO short conv; ALL norms use FLT_EPSILON!
    // In Phase 1 TP2: head_count = 8 (R0 cols 0..7, R1 cols 8..15); in SP2: head_count = 16.
    void*  per_head_norms = nullptr; // [head_count, 96] BF16 (stacked lookup_per_head_norms)
    void*  proj_weight    = nullptr; // [15360, head_count*96] BF16 (stacked key_projs.0..3 + value_proj)
    void*  proj_bias      = nullptr; // [15360] BF16 (non-null on Rank 0 in TP2, or both in SP2; nullptr on Rank 1 in TP2)
    void*  norm_key       = nullptr; // [4, 3072] BF16 [REP]
    void*  norm_query     = nullptr; // [4, 3072] BF16 [REP]
    void*  pre_gamma      = nullptr; // [3072]    BF16 [REP] (unified_pre_gamma)
    void*  hc_scales      = nullptr; // [4, 3072] BF16 [REP] (stacked unified_per_hc_scales.0..3)
    int    head_begin     = 0;
    int    head_count     = 8;
};

struct IndexerLayerWeights {
    // Present ONLY on the 12 Sparse MLA layers; ALL [REP] (SPEC.md §3.3)
    void*  query_proj      = nullptr; // [2048, 1024] BF16
    void*  token_key_proj  = nullptr; // [128, 3072]  BF16
    void*  token_key_norm  = nullptr; // [128]        BF16
    void*  head_weight_proj = nullptr; // [16, 3072]  BF16
    float* key_value_proj  = nullptr; // [128, 128]   F32
    float* key_gate_proj   = nullptr; // [128, 128]   F32
    float* key_norm        = nullptr; // [128]        F32
    float* intra_group_ape = nullptr; // [4, 128]     F32
};

struct AttnLayerWeights {
    bool   is_sparse       = false;
    int    num_heads_full  = 64;      // 32 (Sparse) or 64 (SWA)
    int    num_heads_local = 32;      // 16 (Sparse) or 32 (SWA) in TP2; full in SP2
    float  rope_theta      = kRopeThetaSwa;

    // Replicated LoRA down-projections & norms [REP]
    void*  q_a_proj        = nullptr; // [1024, 3072] BF16
    void*  q_a_layernorm   = nullptr; // [1024]       BF16
    void*  kv_a_proj       = nullptr; // [576, 3072]  BF16 (kv_a_proj_with_mqa)
    void*  kv_a_layernorm  = nullptr; // [512]        BF16
    void*  post_proj_norm  = nullptr; // [3072]       BF16 (sandwich norm after o_proj + AR!)

    // Head-sharded projections [TP2] (or full in Phase 2 SP2 mode)
    void*  q_b_proj        = nullptr; // [H_local * 256, 1024] BF16
    void*  kv_b_proj       = nullptr; // [H_local * 448, 512]  BF16 (interleaved [192 UK | 256 UV] per head)
    void*  w_uk            = nullptr; // [H_local, 192, 512]   BF16 (contiguous slice of kv_b_proj for BMM)
    void*  w_uv            = nullptr; // [H_local, 256, 512]   BF16 (contiguous slice of kv_b_proj for BMM)
    void*  linear_gate     = nullptr; // [H_local * 256, 3072] BF16 (elementwise gated MLA)
    void*  o_proj          = nullptr; // [3072, H_local * 256] BF16 (RowParallel)
    float* learnable_sink  = nullptr; // [H_local]             F32  (positive +sink_h in softmax denom)

    // Valid ONLY when is_sparse == true
    IndexerLayerWeights indexer;
};

struct DenseL0MlpWeights {
    // Layer 0 ONLY: NVFP4, UNCLAMPED SwiGLU, [TP2] (13824 -> 6912/GPU)
    Nvfp4WeightView gate_proj;        // [6912, 3072] NVFP4 (note L0 ws2 quirk!)
    Nvfp4WeightView up_proj;          // [6912, 3072] NVFP4
    Nvfp4WeightView down_proj;        // [3072, 6912] NVFP4
    void*           post_fc2_norm = nullptr; // [3072] BF16 [REP]
};

struct MoeLayerWeights {
    // Layers 1..41 ONLY: LatentMoE (3072 -> 1536 -> 512 NVFP4 Experts -> 1536 -> 3072)
    float*          router_gate_f32  = nullptr; // [512, 3072]  F32  [REP] (upcast from BF16 at load!)
    float*          router_bias_f32  = nullptr; // [512]        F32  [REP] (e_score_correction_bias)
    void*           latent_down_proj = nullptr; // [1536, 3072] BF16 [REP]
    void*           latent_up_proj   = nullptr; // [3072, 1536] BF16 [REP] (commutes with TP AR!)
    void*           combine_out_norm = nullptr; // [3072]       BF16 [REP] (sandwich norm after AR!)

    // Shared Expert: NVFP4, UNCLAMPED SwiGLU, [TP2] (1536 -> 768/GPU)
    Nvfp4WeightView shared_gate;      // [768, 3072] NVFP4
    Nvfp4WeightView shared_up;        // [768, 3072] NVFP4
    Nvfp4WeightView shared_down;      // [3072, 768] NVFP4

    // 512 Routed Experts: NVFP4, CLAMPED SwiGLU (limit=10.0), [TP2] (N_local=768, K=1536)
    // Shared single w13_input_scale & w2_input_scale across all 512 experts in this layer!
    float           w13_input_scale  = 1.0f;
    float           w2_input_scale   = 1.0f;
    Nvfp4WeightView experts_gate[kMoeNumExperts]; // [768, 1536] each
    Nvfp4WeightView experts_up[kMoeNumExperts];   // [768, 1536] each
    Nvfp4WeightView experts_down[kMoeNumExperts]; // [1536, 768] each
};

struct Sp2ReplicatedLayerWeights {
    // Phase 2 Dual-Mode SP2 Replicated Dense weights (loaded ONLY when enable_sp2_prefill=true):
    //   - Keeps fast TP2 sharded weights on LayerWeights untouched for M<=8 decode
    //   - Eliminates 100% of attention/shared/engram AllReduces during M>=256 SP2 prefill!
    bool                  valid          = false;
    void*                 q_b_proj       = nullptr; // [H_full * 256, 1024] BF16
    void*                 kv_b_proj      = nullptr; // [H_full * 448, 512]  BF16
    void*                 w_uk           = nullptr; // [H_full, 192, 512]   BF16
    void*                 w_uv           = nullptr; // [H_full, 256, 512]   BF16
    void*                 linear_gate    = nullptr; // [H_full * 256, 3072] BF16
    void*                 o_proj         = nullptr; // [3072, H_full * 256] BF16
    float*                learnable_sink = nullptr; // [H_full]             F32
    Nvfp4WeightView       shared_gate;              // L1..41 [1536, 3072] or L0 [13824, 3072]
    Nvfp4WeightView       shared_up;                // L1..41 [1536, 3072] or L0 [13824, 3072]
    Nvfp4WeightView       shared_down;              // L1..41 [3072, 1536] or L0 [3072, 13824]
    EngramLayerGpuWeights engram_full;              // head_begin=0, head_count=16, bias non-null on both GPUs
};

struct LayerWeights {
    int                       layer_id       = 0;
    bool                      has_engram     = false;
    bool                      is_moe         = false;
    EngramLayerGpuWeights     engram;                // Valid if layer_id in {1, 11, 21, 31}
    IhcSubWeights             hc_attn;               // hc_attn_layer.hc_pre
    void*                     input_norm     = nullptr; // [3072] BF16 [REP]
    AttnLayerWeights          attn;
    IhcSubWeights             hc_mlp;                // hc_mlp_layer.hc_pre
    void*                     post_attn_norm = nullptr; // [3072] BF16 [REP]
    DenseL0MlpWeights         dense_l0;              // Valid if layer_id == 0
    MoeLayerWeights           moe;                   // Valid if layer_id >= 1
    Sp2ReplicatedLayerWeights sp2;                   // Optional replicated dense views when SP2 enabled
};

// DFly2.1 5-Layer Parallel Mask-Token Drafter Weights (SPEC.md §6.1, 91 BF16 checkpoint tensors)
struct DflyLayerWeights {
    int    layer_id          = 0;        // 0..4
    int    target_layer_id   = 25;       // {25, 29, 33, 37, 41}
    int    target_sparse_idx = 7;        // {7, 8, 9, 10, 11} in KVPool::d_sparse_kv
    int    num_heads_local   = 16;       // 32 full -> 16 local/GPU at TP=2

    void*  input_norm        = nullptr;  // [3072] BF16 [REP]
    void*  post_attn_norm    = nullptr;  // [3072] BF16 [REP]

    // Single-stream BF16 MLA (aliases target sparse layer's KV & top-k; NO iHC, NO indexer!)
    void*  q_a_proj          = nullptr;  // [1024, 3072] BF16 [REP]
    void*  q_a_layernorm     = nullptr;  // [1024]       BF16 [REP]
    void*  kv_a_proj         = nullptr;  // [576, 3072]  BF16 [REP]
    void*  kv_a_layernorm    = nullptr;  // [512]        BF16 [REP]
    void*  post_proj_norm    = nullptr;  // [3072]       BF16 [REP]
    void*  q_b_proj          = nullptr;  // [H_local*256, 1024] BF16 [TP2]
    void*  kv_b_proj         = nullptr;  // [H_local*448, 512]  BF16 [TP2]
    void*  w_uk              = nullptr;  // [H_local, 192, 512] BF16 [TP2]
    void*  w_uv              = nullptr;  // [H_local, 256, 512] BF16 [TP2]
    void*  linear_gate       = nullptr;  // [H_local*256, 3072] BF16 [TP2]
    void*  o_proj            = nullptr;  // [3072, H_local*256] BF16 [TP2]
    float* learnable_sink    = nullptr;  // [H_local] F32 [TP2] (upcast from BF16 at load!)

    // Dense Unclamped BF16 SwiGLU MLP (9216 -> 4608/GPU at TP=2)
    void*  mlp_gate_proj     = nullptr;  // [4608, 3072] BF16 [TP2]
    void*  mlp_up_proj       = nullptr;  // [4608, 3072] BF16 [TP2]
    void*  mlp_down_proj     = nullptr;  // [3072, 4608] BF16 [TP2]
    void*  post_fc2_norm     = nullptr;  // Optional (nullptr in canonical Hy4.1-flash checkpoint)
};

struct DflyWeights {
    bool             loaded = false;     // False when enable_dfly/enable_dfly_spec is off

    // MTP Fusion (fuse012) — all BF16 [REP]
    void*            fuse_enorm        = nullptr; // [3072]       BF16
    void*            fuse_hnorm        = nullptr; // [3072]       BF16
    void*            fuse_eh_proj      = nullptr; // [3072, 6144] BF16
    void*            fuse_gate         = nullptr; // [3072]       BF16 (slot 0)
    void*            fuse_gate1        = nullptr; // [3072]       BF16 (slot 1)
    void*            fuse_gate2        = nullptr; // [3072]       BF16 (slot 2)

    // 5 Dense BF16 MLA Decoder Layers
    DflyLayerWeights layers[kDflyNumLayers];

    // Final Norm [REP]
    void*            final_norm        = nullptr; // [3072] BF16

    // Low-Rank (rank=128) Sequential Logit Correction (7 slots)
    void*            lc_hidden_norm    = nullptr; // [3072]       BF16 [REP]
    void*            lc_embed_norm     = nullptr; // [3072]       BF16 [REP]
    void*            lc_gate_proj      = nullptr; // [1536, 6144] BF16 [TP2 ColParallel]
    void*            lc_up_proj        = nullptr; // [1536, 6144] BF16 [TP2 ColParallel]
    void*            lc_down_proj      = nullptr; // [128, 1536]  BF16 [TP2 RowParallel + AR]
    void*            lc_out_proj       = nullptr; // [60416, 128] BF16 [TP2 Vocab-sharded]
    float*           lc_slot_scale_f32 = nullptr; // [7]          F32  [REP] (upcast from BF16 at load)
    float            h_slot_scale[kDflyMaxSlots] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};

    // Confidence Head [REP]
    void*            conf_proj_weight  = nullptr; // [1, 3200]    BF16 [REP]
    void*            conf_proj_bias    = nullptr; // [1]          BF16 [REP]
};

struct ModelWeights {
    int         rank                 = 0;
    int         device_id            = 0;
    DeviceArena weight_arena;

    // Embeddings: [REP] [120832, 3072] BF16 (0.69 GiB; zero embed AllReduce!) or TP2 sharded
    void*       embed_tokens         = nullptr; // [120832, 3072] BF16 [REP]

    // 42 Decoder Layers
    LayerWeights layers[kNumLayers];

    // Final iHC Head + Final Norm [REP]
    float*      hc_head_fn           = nullptr; // [4, 12288] F32
    float*      hc_head_base         = nullptr; // [4]        F32
    float*      hc_head_scale        = nullptr; // [1]        F32
    void*       final_norm           = nullptr; // [3072]     BF16

    // LM Head [TP2] vocab-sharded: vocab_local = 60416 (R0: [0..60416), R1: [60416..120832))
    void*       lm_head              = nullptr; // [60416, 3072] BF16 (default) or F32
    bool        lm_head_is_fp32      = false;
    int         vocab_offset         = 0;
    int         vocab_local          = kVocabSize / 2;

    // Optional DFly2.1 5-layer parallel drafter (loaded when cfg.use_dfly())
    DflyWeights dfly;
};

// Loads weights for rank in {0, 1} onto device_id directly from mmap'd WeightStore
// (performs load-time 128x4 NVFP4 scale swizzle, router BF16->F32 upcast, kv_b split, L0 ws2 parity).
int load_model_weights_rank(const WeightStore& store,
                            const RuntimeConfig& cfg,
                            int rank,
                            ModelWeights* out_w,
                            cudaStream_t stream);
void free_model_weights_rank(ModelWeights* w);

// ============================================================================
// 4. Per-GPU KVPool (12L Sparse fp8_ds_mla + 12L IndexPool + 30L Circular SWA)
//    Exact 5.2383 GiB/GPU @ 512K (SPEC.md §7.1)
// ============================================================================
struct KVPool {
    int      device_id         = 0;
    int      max_slots         = 64;
    int      num_sparse_pages  = 8192;  // 8192 * 64 = 524,288 tokens (3.8438 GiB across 12L)
    int      num_idx_pages     = 2048;  // 2048 * 64 = 131,072 groups (0.1934 GiB across 12L)
    int      swa_circular_cap  = kSwaCircularCap; // 1024 tokens/slot (1.2012 GiB @ 64 slots x 30L)
    int      max_pages_per_slot = 8192; // Supports 512K single sequence

    // Device storage (allocated on device_id; NEVER P2P/BAR1-mapped!)
    uint8_t* d_sparse_kv       = nullptr; // [12, num_sparse_pages, 64, 656] B
    uint8_t* d_idx_pool        = nullptr; // [12, num_idx_pages, 8448] B (split [64,128] FP8 | [64] F32)
    uint8_t* d_swa_rings       = nullptr; // [30, max_slots, swa_circular_cap, 656] B

    // Per-slot page tables & uncommitted ratio-4 tail cache
    int32_t* d_kv_page_tables  = nullptr; // [max_slots, max_pages_per_slot] (shared across 12 sparse L)
    int32_t* d_idx_page_tables = nullptr; // [max_slots, max_pages_per_slot / 4]
    float*   d_idx_tail_cache  = nullptr; // [12, max_slots, 16, 131] F32 (uncommitted tail keys)

    // Host bookkeeping
    std::vector<int32_t> h_slot_seq_len;          // [max_slots] current sequence length
    std::vector<std::vector<int32_t>> h_kv_pt;    // [max_slots][pages]
    std::vector<std::vector<int32_t>> h_idx_pt;   // [max_slots][idx_pages]
    std::vector<int32_t> h_free_kv_pages;
    std::vector<int32_t> h_free_idx_pages;
    std::vector<std::vector<int32_t>> h_slot_tokens; // [max_slots] full token history for Engram n-grams!

    // Phase 3 Block-64 Radix Prefix Cache hook (nullable when disabled -> 0 link overhead on Phase 1 tests!)
    Block64PrefixCache* prefix_cache = nullptr;
    std::vector<std::vector<BlockHash128>> h_slot_pinned_blocks; // [max_slots] pinned cache block hashes

    int  init(int dev_id, const RuntimeConfig& cfg);
    void destroy();
    int  ensure_slot_capacity(int slot_id, int target_seq_len, cudaStream_t stream);
    void reset_slot(int slot_id);

    // Phase 3 Prefix Cache operations (implemented in src/runtime/prefix_cache.cpp)
    void enable_prefix_cache(int capacity_blocks = 0, int swa_rebuild_window = kSwaWindow);
    void disable_prefix_cache();
    int  attach_prefix_pages(int slot_id,
                             const PrefixMatchResult& match,
                             const int32_t* prefix_tokens,
                             cudaStream_t stream);
    int  commit_slot_prefix_blocks(int slot_id);
    PrefixCacheStats prefix_cache_stats() const;
};

// ============================================================================
// 5. Per-GPU ActivationScratch & CUDA-Graph Device Decode State
// ============================================================================
struct alignas(64) DeviceDecodeState {
    // Updated via one tiny async H2D memcpy before cudaGraphLaunch so ONE captured
    // CUDA Graph serves all sequence lengths [0..524,287] for M=1..8 decode/verify!
    int32_t d_token_ids[8]    = {}; // Input token IDs [M]
    int32_t d_positions[8]    = {}; // Logical sequence positions [M]
    int32_t d_slot_mapping[8] = {}; // Physical fp8_ds_mla slot indices [M]
    int32_t d_swa_slots[8]    = {}; // Circular SWA ring indices (pos % swa_circular_cap)
    int32_t d_kv_len          = 0;  // Post-write sequence length (start_pos + M)
    int32_t d_start_pos       = 0;  // Logical start position before these M tokens
    int32_t d_swa_write_pos   = 0;  // Circular SWA write head (start_pos % swa_circular_cap)
    int32_t d_num_tokens      = 1;  // Active M in [1..8]
    int32_t d_slot_id         = 0;  // Active KV slot
    int32_t d_out_token       = 0;  // Single-step greedy output token ID
    int32_t d_out_tokens[8]   = {}; // Multi-token verify greedy outputs [M]
    int32_t d_num_accepted    = 0;  // Speculative verify accepted count in [1..N+1]
};

struct ActivationScratch {
    int      device_id   = 0;
    int      max_tokens  = 0;
    DeviceArena arena;

    // Persistent residual & sub-block buffers
    void*    d_R_h4          = nullptr; // [max_M, 4, 3072] BF16 (iHC 4-stream residual)
    void*    d_x_norm        = nullptr; // [max_M, 3072]    BF16 (post-iHC pre + RMSNorm)
    float*   d_hc_post       = nullptr; // [max_M, 4]       F32  (iHC post weights)
    void*    d_sub_out       = nullptr; // [max_M, 3072]    BF16 (sub-block output pre-AR)
    void*    d_sub_out_ar    = nullptr; // [max_M, 3072]    BF16 (post-AR + post-sandwich-norm)

    // MLA / SWA / IndexPool scratch
    void*    d_q_c           = nullptr; // [max_M, 1024]    BF16
    void*    d_kv_a          = nullptr; // [max_M, 576]     BF16
    void*    d_q_b           = nullptr; // [max_M, 64*256]  BF16 (max H_local * 256)
    void*    d_q_abs         = nullptr; // [max_M, 64*576]  BF16 (absorbed MQA query)
    void*    d_linear_gate   = nullptr; // [max_M, 64*256]  BF16 (elementwise gated MLA)
    void*    d_attn_lat      = nullptr; // [max_M, 64*512]  BF16 (absorbed attention output)
    void*    d_attn_out      = nullptr; // [max_M, 64*256]  BF16 (post W_UV & gate)
    void*    d_idx_q_bf16    = nullptr; // [max_M, 16*128]  BF16
    void*    d_idx_k_bf16    = nullptr; // [max_M, 128]     BF16
    void*    d_idx_hw_bf16   = nullptr; // [max_M, 16]      BF16
    uint8_t* d_idx_q_fp8     = nullptr; // [max_M, 16*128]  FP8
    float*   d_idx_w_eff     = nullptr; // [max_M, 16]      F32
    int32_t* d_idx_top511    = nullptr; // [max_M, 511]     I32
    void*    d_idx_work      = nullptr; // Indexer / split-K MLA scratch (32 MiB)

    // Dense L0 / LatentMoE / NVFP4 scratch
    float*   d_router_logits = nullptr; // [max_M, 512]     F32
    int32_t* d_topk_ids      = nullptr; // [max_M, 16]      I32
    float*   d_topk_weights  = nullptr; // [max_M, 16]      F32
    void*    d_x_lat         = nullptr; // [max_M, 1536]    BF16
    void*    d_y_lat         = nullptr; // [max_M, 1536]    BF16
    void*    d_mlp_gate      = nullptr; // [max_M, 6912]    BF16 (L0 / shared gate)
    void*    d_mlp_up        = nullptr; // [max_M, 6912]    BF16 (L0 / shared up)
    void*    d_mlp_act       = nullptr; // [max_M, 6912]    BF16 (SwiGLU output)
    uint8_t* d_nvfp4_act     = nullptr; // [max_M, 6912/2]  U8   (dynamic E2M1 activation)
    uint8_t* d_nvfp4_sc_lin  = nullptr; // [max_M, 6912/16] U8
    uint8_t* d_nvfp4_sc_swz  = nullptr; // Swizzled UE4M3 activation scales
    void*    d_moe_work      = nullptr; // Per-expert / CSR scratch (64 MiB)

    // Engram GPU staging & projection scratch
    EngramGpuStage engram_stage[kNumEngramLayers];
    void*    d_engram_work   = nullptr; // [max_M, 1536 + 15360] BF16

    // Token metadata & LM Head logits
    int32_t* d_token_ids     = nullptr; // [max_M] I32
    int32_t* d_positions     = nullptr; // [max_M] I32
    int32_t* d_slot_mapping  = nullptr; // [max_M] I32
    float*   d_logits_local  = nullptr; // [60416] (or [8 * 60416] for verify) F32
    float*   d_argmax_val    = nullptr; // [max_M] F32
    int32_t* d_argmax_id     = nullptr; // [max_M] I32
    int32_t* d_global_id     = nullptr; // [max_M] I32

    // Phase 2/3 CUDA-Graph device decode state & DFly2.1 scratch (nullable when unused)
    DeviceDecodeState* d_decode_state   = nullptr; // Device-resident decode/verify metadata
    int32_t*           d_dfly_topk_snap = nullptr; // [5, 511] I32 top-511 group snapshots (L25,29,33,37,41)
    void*              d_dfly_anchor_h  = nullptr; // [3072]   BF16 target final_norm anchor hidden state
    void*              d_dfly_work      = nullptr; // DFly2.1 working buffer (draft hidden, base logits, low-rank)

    int  init(int dev_id, int max_M, int engram_heads);
    void destroy();
};

// ============================================================================
// 6. Layer-by-Layer Oracle Verification Hook & Top-Level Hy41Engine
// ============================================================================

// Optional callback invoked on Rank 0 during oracle debugging (matches golden_layers.npz names:
// "embed_out", "layer0_self_attn_out", "layer0_mlp_out", "layer0_out", "layer1_engram_out",
// "layer1_out", "layer2_swa_attn_out", "layer2_swa_out", "layer5_indexpool_attn_out",
// "layer5_indexpool_out", "layer41_out", "final_norm_out").
using LayerHookFn = std::function<void(const char* name,
                                       const void* d_ptr,
                                       DType dtype,
                                       int rows,
                                       int cols,
                                       cudaStream_t stream)>;

// Single-layer forward (src/model/hy41_layer.cpp)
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
                           const LayerHookFn* hook = nullptr);

// DFly2.1 parallel mask-token drafter step (src/model/hy41_dfly.cpp, SPEC.md §6.2):
//   Proposes `num_spec` (1..7) greedy draft tokens from `anchor_pos` given `bonus_token`,
//   `sc.d_dfly_anchor_h` [3072] BF16, and `sc.d_dfly_topk_snap` [5, 511] target snapshots.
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
                        cudaStream_t stream);

// Full dual-GPU inference engine (src/model/hy41_model.cpp)
class Hy41Engine {
public:
    static int create(const RuntimeConfig& cfg, Hy41Engine** out_engine);
    ~Hy41Engine();

    // Runs prompt tokens [0..n_tokens) on `slot_id`, returning last-token greedy ID
    // and optionally top-K (e.g. 20 or 64) logprobs/logits + IDs on host.
    int forward_prefill(int slot_id,
                        const int32_t* h_tokens,
                        int n_tokens,
                        int32_t* out_next_token,
                        float* h_topk_logits = nullptr,
                        int32_t* h_topk_ids = nullptr,
                        int topk = 0,
                        const LayerHookFn* hook = nullptr);

    // Single-token autoregressive greedy decode step on `slot_id`.
    int forward_decode_step(int slot_id,
                            int32_t input_token,
                            int32_t* out_next_token,
                            float* h_topk_logits = nullptr,
                            int32_t* h_topk_ids = nullptr,
                            int topk = 0);

    // Phase 2/3 Multi-token speculative verification step (M in [1..8] tokens in 1 pass):
    //   Runs all 42 layers for `h_tokens[0..M-1]` (typically [bonus, draft_0..draft_{N-1}]),
    //   captures L{25,29,33,37,41} top-511 snapshots + final_norm anchor hidden states,
    //   and returns greedy target argmax `out_target_tokens[0..M-1]`.
    int forward_verify_step(int slot_id,
                            const int32_t* h_tokens,
                            int M,
                            int32_t* out_target_tokens);

    // Phase 2/3 Lossless greedy DFly2.1 speculative decode loop (generates up to `max_new_tokens`,
    // stopping at `eos_token_id` when >= 0; reports draft rounds & mean accepted tokens/round).
    int generate_speculative_dfly(int slot_id,
                                  int32_t first_token,
                                  int max_new_tokens,
                                  int32_t eos_token_id,
                                  std::vector<int32_t>* out_tokens,
                                  int* out_draft_rounds = nullptr,
                                  double* out_mean_accept = nullptr);

    // Rewinds logical sequence length of `slot_id` (used after speculative verify rejection).
    void truncate_slot_len(int slot_id, int new_seq_len);

    void reset_slot(int slot_id);
    const RuntimeConfig& config() const;

    // ------------------------------------------------------------------------
    // Phase 3 Additive Streaming Generation, Block-64 Prefix Cache & Metrics
    // ------------------------------------------------------------------------
    struct RuntimeMetrics {
        uint64_t         total_requests       = 0;
        uint64_t         active_requests      = 0;
        uint64_t         prefill_tokens       = 0;
        uint64_t         decode_tokens        = 0;
        uint64_t         dfly_rounds          = 0;
        uint64_t         dfly_drafted_tokens  = 0;
        uint64_t         dfly_accepted_tokens = 0;
        PrefixCacheStats prefix_cache;
    };

    // Invoked for each emitted token; return false to stop/cancel generation early.
    using StreamTokenCallback = std::function<bool(int32_t token_id)>;

    void             set_prefix_cache_enabled(bool enabled);
    bool             prefix_cache_enabled() const;
    PrefixCacheStats prefix_cache_stats() const;
    void             clear_prefix_cache();
    RuntimeMetrics   runtime_metrics() const;

    // End-to-end cached prefill + streaming decode (auto-uses Block-64 prefix cache,
    // SP2 prefill, CUDA Graphs, and DFly2.1 speculative decoding when enabled).
    int generate_stream(int slot_id,
                        const int32_t* prompt_tokens,
                        int n_prompt_tokens,
                        int max_new_tokens,
                        const std::vector<int32_t>& stop_token_ids,
                        float temperature,
                        float top_p,
                        int top_k,
                        uint64_t seed,
                        const StreamTokenCallback& on_token,
                        int* out_cached_prompt_tokens = nullptr,
                        int* out_generated_tokens = nullptr,
                        int* out_draft_rounds = nullptr,
                        int* out_drafted_tokens = nullptr,
                        int* out_accepted_tokens = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    Hy41Engine() = default;
};

} // namespace hy41
