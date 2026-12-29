#pragma once
// ============================================================================
// Hy4.1-flash (Preyazz/Hy4.1-flash-NVFP4-EngramFP8) Canonical Configuration
// Single frozen source of compile-time model constants & runtime toggles
// matching docs/SPEC.md 1:1 (audited against all 254,172 checkpoint tensors).
// ============================================================================

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifndef HY41_HAS_NUMA_H
#define HY41_HAS_NUMA_H 0
#endif

// ----------------------------------------------------------------------------
// Strict CUDA & cuBLASLt Error-Checking Macros
// ----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _hy41_err = (call);                                       \
        if (_hy41_err != cudaSuccess) {                                       \
            std::fprintf(stderr, "[HY41 CUDA ERROR] %s:%d (%s): %s (%d)\n",   \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(_hy41_err),                       \
                         static_cast<int>(_hy41_err));                        \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#define CUDA_CHECK_RET(call)                                                  \
    do {                                                                      \
        cudaError_t _hy41_err = (call);                                       \
        if (_hy41_err != cudaSuccess) {                                       \
            std::fprintf(stderr, "[HY41 CUDA ERROR] %s:%d (%s): %s (%d)\n",   \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(_hy41_err),                       \
                         static_cast<int>(_hy41_err));                        \
            return static_cast<int>(_hy41_err);                               \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t _hy41_st = (call);                                     \
        if (_hy41_st != CUBLAS_STATUS_SUCCESS) {                              \
            std::fprintf(stderr, "[HY41 CUBLASLT ERROR] %s:%d (%s): %d\n",    \
                         __FILE__, __LINE__, #call,                           \
                         static_cast<int>(_hy41_st));                         \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK_RET(call)                                                \
    do {                                                                      \
        cublasStatus_t _hy41_st = (call);                                     \
        if (_hy41_st != CUBLAS_STATUS_SUCCESS) {                              \
            std::fprintf(stderr, "[HY41 CUBLASLT ERROR] %s:%d (%s): %d\n",    \
                         __FILE__, __LINE__, #call,                           \
                         static_cast<int>(_hy41_st));                         \
            return static_cast<int>(_hy41_st);                                \
        }                                                                     \
    } while (0)

namespace hy41 {

// ============================================================================
// 1. Core Backbone & 4-Stream iHC Constants (SPEC.md §1.1–1.5)
// ============================================================================
constexpr int   kWorldSizeTP2            = 2;
constexpr int   kVocabSize               = 120832;
constexpr int   kHiddenSize              = 3072;
constexpr int   kNumLayers               = 42;
constexpr int   kMaxPositionEmbeddings   = 1048576;   // 1M trained
constexpr int   kDefaultMaxModelLen      = 524288;    // 512K target

constexpr int   kHcMult                  = 4;         // [T, 4, 3072] iHC streams
constexpr int   kHcFlatDim               = kHcMult * kHiddenSize; // 12288
constexpr float kHcMagnitude             = 2.0f;
constexpr float kHcEps                   = 1e-6f;
constexpr float kRmsNormEps              = 1e-5f;
constexpr float kEngramEps               = FLT_EPSILON; // 2^-23 = 1.1920928955078125e-7f!

// ============================================================================
// 2. 42-Layer Topology Map (SPEC.md §1.2)
//    12 IndexPool Sparse MLA layers: {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
//    30 SWA (window=512, 64 heads) layers: all remaining
//    4 FP8 Engram layers (0-based): {1, 11, 21, 31}
// ============================================================================
constexpr int kNumSparseLayers = 12;
constexpr int kNumSwaLayers    = 30;
constexpr int kNumEngramLayers = 4;

constexpr int kSparseLayerIds[kNumSparseLayers] = {
    0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41
};

constexpr int kEngramLayerIds[kNumEngramLayers] = {
    1, 11, 21, 31
};

constexpr bool kIsSparseLayer[kNumLayers] = {
    true,  true,  false, false, false, true,  false, false, false, true,  false, false, false, true,
    false, false, false, true,  false, false, false, true,  false, false, false, true,  false, false,
    false, true,  false, false, false, true,  false, false, false, true,  false, false, false, true
};

// Maps global layer_id (0..41) -> sparse index (0..11) or -1
constexpr int kLayerToSparseIdx[kNumLayers] = {
     0,  1, -1, -1, -1,  2, -1, -1, -1,  3, -1, -1, -1,  4,
    -1, -1, -1,  5, -1, -1, -1,  6, -1, -1, -1,  7, -1, -1,
    -1,  8, -1, -1, -1,  9, -1, -1, -1, 10, -1, -1, -1, 11
};

// Maps global layer_id (0..41) -> SWA index (0..29) or -1
constexpr int kLayerToSwaIdx[kNumLayers] = {
    -1, -1,  0,  1,  2, -1,  3,  4,  5, -1,  6,  7,  8, -1,
     9, 10, 11, -1, 12, 13, 14, -1, 15, 16, 17, -1, 18, 19,
    20, -1, 21, 22, 23, -1, 24, 25, 26, -1, 27, 28, 29, -1
};

// Maps global layer_id (0..41) -> Engram slot (0..3) or -1
constexpr int kLayerToEngramIdx[kNumLayers] = {
    -1,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1,  2, -1, -1, -1, -1, -1, -1,
    -1, -1, -1,  3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

// ============================================================================
// 3. MLA + SWA + IndexPool + fp8_ds_mla KV Geometry (SPEC.md §3)
// ============================================================================
constexpr int   kQLoraRank               = 1024;
constexpr int   kKvLoraRank              = 512;
constexpr int   kQkNopeDim               = 192;
constexpr int   kQkRopeDim               = 64;        // Interleaved pairs (2i, 2i+1), last 64 dims
constexpr int   kQkHeadDim               = 256;       // 192 + 64
constexpr int   kVHeadDim                = 256;
constexpr int   kKvAbsorbedDim           = kKvLoraRank + kQkRopeDim; // 576
constexpr float kAttnSoftmaxScale        = 0.0625f;   // 1 / sqrt(256) exact power of 2
constexpr int   kSparseNumHeads          = 32;        // 16 local/GPU at TP=2
constexpr int   kSwaNumHeads             = 64;        // 32 local/GPU at TP=2
constexpr int   kSwaWindow               = 512;       // Causal window [max(0, p-511) .. p]
constexpr int   kSwaCircularCap          = 1024;      // Circular per-slot SWA ring tokens (SPEC.md §7.1)
constexpr float kRopeThetaSwa            = 10000.0f;
constexpr float kRopeThetaSparse         = 10000000.0f;

// fp8_ds_mla KV Cache Format (656 B/token, 64-token pages = 41,984 B/page)
constexpr int   kFp8DsMlaNopeBytes       = 512;       // [0:512) float8_e4m3fn[512]
constexpr int   kFp8DsMlaScaleBytes      = 16;        // [512:528) 4x pow2 float32 (1 per 128-dim tile)
constexpr int   kFp8DsMlaRopeBytes       = 128;       // [528:656) bfloat16[64] post-RoPE k_pe
constexpr int   kFp8DsMlaBytesPerTok     = 656;
constexpr int   kKvPageSize              = 64;
constexpr int   kKvPageBytes             = kKvPageSize * kFp8DsMlaBytesPerTok; // 41,984 B

// IndexPool Compressed Indexer (12 Sparse layers, SM120 split 64-group page = 8,448 B)
constexpr int   kIdxCompressRatio        = 4;
constexpr int   kIdxNumHeads             = 16;
constexpr int   kIdxHeadDim              = 128;
constexpr int   kIdxRopeDim              = 64;        // Last 64 dims [64:128], interleaved
constexpr int   kIdxGroupBudget          = 511;       // Top-511 complete groups + 1 partial (1..4 tok)
constexpr int   kIdxTopkTokens           = 2048;      // 511*4 + 4
constexpr int   kIdxPoolPageGroups       = 64;        // 256 tokens/page
constexpr int   kIdxPoolPageFp8Bytes     = 8192;      // [0:8192)    float8_e4m3fn[64, 128]
constexpr int   kIdxPoolPageScaleBytes   = 256;       // [8192:8448) float32[64]
constexpr int   kIdxPoolPageBytes        = 8448;      // 132 B/group = 33 B/tok
constexpr int   kIdxTailRingCap          = 16;        // Circular uncommitted tail slots/req
constexpr int   kIdxTailEntryFloats      = 131;       // 128 key dims + 3 M-RoPE coords

// ============================================================================
// 4. Dense L0, LatentMoE & NVFP4 Constants (SPEC.md §2 & §5)
// ============================================================================
constexpr int   kDenseL0Intermediate     = 13824;     // Unclamped SwiGLU; TP2 -> 6912
constexpr int   kMoeNumExperts           = 512;
constexpr int   kMoeTopK                 = 16;
constexpr int   kMoeLatentSize           = 1536;      // routed_expert_down/up_proj width
constexpr int   kMoeIntermediate         = 1536;      // Clamped SwiGLU(10.0); TP2 -> 768
constexpr int   kSharedIntermediate      = 1536;      // Unclamped SwiGLU; TP2 -> 768
constexpr float kMoeRoutedScale          = 3.998f;
constexpr float kMoeSwigluLimit          = 10.0f;     // Routed experts ONLY!
constexpr int   kNvfp4GroupSize          = 16;

// Layer 0 Dense MLP known ws2 asymmetry (SPEC.md §2.3)
constexpr float kL0GateWs2Expected       = 0.0003923688782379031f;
constexpr float kL0UpWs2Expected         = 0.0003618513001129031f;

// ============================================================================
// 5. FP8 Engram Constants (SPEC.md §4, NO short conv, eps = FLT_EPSILON)
// ============================================================================
constexpr int     kEngramLookupTableLen   = 120818;
constexpr int     kEngramCompressedVocab  = 92620;
constexpr int32_t kEngramPadId            = 91804;    // lookup_table[120002]
constexpr int     kEngramMaxNgram         = 3;        // 2-gram + 3-gram
constexpr int     kEngramHeadsPerOrder    = 8;
constexpr int     kEngramNumHeads         = 16;       // 2 * 8
constexpr int     kEngramHeadDim          = 96;
constexpr int     kEngramTotalDim         = 1536;     // 16 * 96
constexpr int     kEngramProjOutDim       = 15360;    // 5 * 3072 (4 key_projs + 1 value_proj)

// ============================================================================
// 6. DFly2.1 5-Layer Drafter Constants (SPEC.md §6, Single-Stream BF16, NO iHC)
// ============================================================================
constexpr int     kDflyNumLayers           = 5;
constexpr int     kDflyIntermediate        = 9216;      // Unclamped SwiGLU; TP2 -> 4608
constexpr int     kDflyNumHeads            = 32;        // 16 local/GPU at TP=2
constexpr int     kDflyBlockSize           = 8;
constexpr int     kDflyLogitCorrRank       = 128;
constexpr int     kDflyCorrRank            = kDflyLogitCorrRank;
constexpr int     kDflyLogitCorrInter      = 3072;      // TP2 -> 1536
constexpr int     kDflyLogitCorrSlots      = 7;
constexpr int     kDflyMaxSlots            = kDflyLogitCorrSlots;
constexpr int     kDflyConfInDim           = 3200;      // 3072 + 128
constexpr int32_t kDflyMaskTokenId         = 120009;    // <｜hy_place▁holder▁no▁120009｜>
constexpr int     kDflyTargetKvLayers[kDflyNumLayers]     = {25, 29, 33, 37, 41};
constexpr int     kDflyTargetSparseLayers[kDflyNumLayers] = {25, 29, 33, 37, 41};

// ============================================================================
// 7. Canonical hy_v4 Special Token IDs (SPEC.md §6.3)
// ============================================================================
constexpr int32_t kTokBos                = 120000;    // <｜hy_start:opensource｜>
constexpr int32_t kTokMiddle             = 120001;    // <｜hy_middle:opensource｜>
constexpr int32_t kTokPad                = 120002;    // <｜hy_pad:opensource｜> (Engram skip)
constexpr int32_t kTokEot                = 120008;    // <｜hy_EOT｜>
constexpr int32_t kTokDflyMask           = 120009;    // <｜hy_place▁holder▁no▁120009｜>
constexpr int32_t kTokEos                = 120025;    // <｜hy_end:opensource｜>
constexpr int32_t kTokThinkStart         = 120029;    // <think:opensource>
constexpr int32_t kTokThinkEnd           = 120030;    // </think:opensource>
constexpr int32_t kTokToolCallStart      = 120033;    // <tool_call:opensource>
constexpr int32_t kTokToolCallEnd        = 120034;    // </tool_call:opensource>
constexpr int32_t kTokToolCallsStart     = 120035;    // <tool_calls:opensource>
constexpr int32_t kTokToolCallsEnd       = 120036;    // </tool_calls:opensource>
constexpr int32_t kTokToolRespStart      = 120037;    // <tool_response:opensource>
constexpr int32_t kTokToolRespEnd        = 120038;    // </tool_response:opensource>
constexpr int32_t kTokReasoningMode      = 120039;    // <｜reasoning_mode:opensource｜>
constexpr int32_t kTokArgKeyStart        = 120040;    // <arg_key:opensource>
constexpr int32_t kTokArgKeyEnd          = 120041;    // </arg_key:opensource>
constexpr int32_t kTokArgValStart        = 120042;    // <arg_value:opensource>
constexpr int32_t kTokArgValEnd          = 120043;    // </arg_value:opensource>
constexpr int32_t kTokImagePad           = 120120;    // Skipped by Engram in VL mode
constexpr int32_t kTokVideoPad           = 120124;    // Skipped by Engram in VL mode

// ============================================================================
// 8. Runtime Configuration Struct & Config Loader
// ============================================================================
inline std::string default_hy41_model_dir() {
    const char* env = std::getenv("HY41_MODEL_DIR");
    return (env && env[0] != '\0')
               ? std::string(env)
               : std::string("./models/Hy4.1-flash-NVFP4-EngramFP8");
}

struct RuntimeConfig {
    std::string model_dir            = default_hy41_model_dir();
    int         gpu_ids[2]           = {0, 1};
    int         tp_size              = 2;
    int         max_model_len        = kDefaultMaxModelLen; // Up to 524288
    int         max_concurrency      = 64;                  // Concurrent active KV slots
    int         max_batch_tokens     = 8192;                // Prefill chunk size (SP2: 4096/GPU)
    int         kv_sparse_pages      = 8192;                // Default 524,288 tok (1x 512K); prod 26240 (3.2x)
    int         kv_idx_pages         = 2048;                // Default 131,072 grps (1x 512K); prod 6560 (3.2x)

    // Execution & Oracle Parity Toggles
    bool        enable_sp2_prefill   = false; // Phase 1: false (pure TP2); Phase 2+: true (SP2)
    bool        enable_dfly_spec     = false; // Phase 1: false; Phase 2/3: true (DFly2.1 N=5)
    bool        enable_dfly          = false; // Phase 2/3 alias for enable_dfly_spec
    int         dfly_num_spec_tokens = 5;     // N in [1..7]
    bool        enable_cuda_graphs   = false; // Phase 1: false; Phase 2/3: true
    bool        enable_cuda_graph    = false; // Phase 2/3 alias for enable_cuda_graphs
    bool        enable_ptx_moe       = false; // Phase 2: persistent PTX mxf4nvf4 CSR grouped MoE
    int         max_prefill_chunk    = 8192;  // Phase 2 chunk cap (SP2 splits 4096/GPU)
    bool        enable_attn_proj_fp8 = false; // Default false = exact BF16 TVD=0
    bool        vllm_l0_max_ws2      = true;  // True matches vLLM fused max(ws2) on L0 for TVD=0 oracle parity!
    bool        lm_head_fp32_weights = false; // False loads BF16 (matching vLLM); GEMM outputs FP32 target logits
    bool        load_engram_tables   = true;  // Loads 60.24 GiB FP8 Engram into NUMA-0 RAM
    int         engram_numa_node     = 0;     // GPU 0 & GPU 1 both on NUMA 0
    int         engram_num_workers   = 16;    // Pinned to NUMA-0 CPUs 0..15
    bool        verbose              = false;

    bool use_cuda_graph() const { return enable_cuda_graph || enable_cuda_graphs; }
    bool use_dfly() const       { return enable_dfly || enable_dfly_spec; }
};

// Validates model_dir/config.json & hf_quant_config.json against canonical constants.
// Returns 0 on success, non-zero on mismatch/IO error.
int validate_model_config(const RuntimeConfig& cfg);

// Convenience inline helper for aligned byte counts
constexpr size_t align_up(size_t val, size_t alignment) {
    return (val + alignment - 1) & ~(alignment - 1);
}

} // namespace hy41
