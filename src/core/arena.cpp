// ============================================================================
// Deterministic GPU VRAM Bump Arena (DeviceArena) & Per-GPU ActivationScratch
//   Plain cudaMalloc ONLY — NEVER IPC-exported or BAR1 P2P-mapped!
//   Phase 2: d_moe_work >= 256 MiB (handles M=8192 universal/anchor experts),
//            d_idx_work = 48 MiB, DeviceDecodeState + DFly2.1 scratch buffers.
// ============================================================================

#include "hy41/engine.h"
#include "sys_utils.h"

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace hy41 {

// ============================================================================
// 1. DeviceArena
// ============================================================================
int DeviceArena::init(int dev_id, size_t bytes) {
    destroy();
    device_id = dev_id;
    CUDA_CHECK_RET(cudaSetDevice(device_id));

    if (bytes == 0) {
        base = nullptr;
        capacity = 0;
        offset = 0;
        return 0;
    }

    const size_t aligned_bytes = align_up(bytes, 256);
    void* raw = nullptr;
    cudaError_t err = cudaMalloc(&raw, aligned_bytes);
    if (err != cudaSuccess) {
        log_error("[arena] gpu %d cudaMalloc(%zu B = %.2f MiB) failed: %s",
                  device_id, aligned_bytes,
                  static_cast<double>(aligned_bytes) / (1024.0 * 1024.0),
                  cudaGetErrorString(err));
        return static_cast<int>(err);
    }

    base = static_cast<uint8_t*>(raw);
    capacity = aligned_bytes;
    offset = 0;
    return 0;
}

void DeviceArena::destroy() {
    if (base != nullptr) {
        (void)cudaSetDevice(device_id);
        (void)cudaFree(base);
        base = nullptr;
    }
    capacity = 0;
    offset = 0;
}

void* DeviceArena::alloc(size_t bytes, size_t alignment) {
    if (alignment == 0) alignment = 256;
    const size_t aligned_off = align_up(offset, alignment);
    if (aligned_off > capacity || bytes > (capacity - aligned_off)) {
        log_error("[arena] gpu %d OOM: requested %zu B (align %zu) at off %zu / cap %zu B",
                  device_id, bytes, alignment, aligned_off, capacity);
        return nullptr;
    }
    void* ptr = base + aligned_off;
    offset = aligned_off + bytes;
    return ptr;
}

// ============================================================================
// 2. ActivationScratch (Pre-allocated for max_M tokens, zero runtime malloc!)
// ============================================================================
namespace {

constexpr size_t kScratchAlign     = 256;
constexpr size_t kIdxWorkBytes     =  48ULL << 20; // 48 MiB Indexer / Split-K MLA scratch
constexpr size_t kMoeWorkMinBytes  = 256ULL << 20; // >=256 MiB CSR/PTX MoE (handles M=8192 anchor experts!)
constexpr size_t kDflyWorkBytes    =  16ULL << 20; // 16 MiB DFly2.1 draft/logit-correction scratch

inline size_t add_aligned(size_t cur, size_t bytes) {
    return align_up(cur, kScratchAlign) + bytes;
}

} // namespace

int ActivationScratch::init(int dev_id, int max_M, int engram_heads) {
    destroy();
    if (max_M <= 0 || engram_heads <= 0) {
        log_error("[scratch] invalid init args: dev=%d max_M=%d engram_heads=%d",
                  dev_id, max_M, engram_heads);
        return -1;
    }

    device_id = dev_id;
    max_tokens = max_M;
    CUDA_CHECK_RET(cudaSetDevice(device_id));

    const size_t M             = static_cast<size_t>(max_M);
    const size_t eh            = static_cast<size_t>(engram_heads);
    const size_t m_arg         = std::max<size_t>(M, 256ULL);
    const size_t logits_m      = std::max<size_t>(8ULL, std::min<size_t>(M, 64ULL));
    const size_t vocab_loc     = static_cast<size_t>(kVocabSize / 2); // 60416
    // Extra 128 * 864 covers SP2 Layer-0 down_proj (K=13824 => 864 blocks) rounding pad
    const size_t sc_swz_len    = align_up(M, 128ULL) * 432ULL + 128ULL * 864ULL;
    const size_t moe_work_sz   = std::max<size_t>(kMoeWorkMinBytes, M * 32768ULL);
    const size_t dfly_snap_sz  = static_cast<size_t>(kDflyNumLayers) * kIdxGroupBudget * sizeof(int32_t);
    const size_t dfly_anc_sz   = 8ULL * kHiddenSize * 2ULL; // Up to M=8 verify anchor hidden states

    // Exact capacity calculation across all scratch buffers
    size_t total = 0;
    total = add_aligned(total, M * kHcMult * kHiddenSize * 2ULL); // d_R_h4
    total = add_aligned(total, M * kHiddenSize * 2ULL);           // d_x_norm
    total = add_aligned(total, M * kHcMult * sizeof(float));      // d_hc_post
    total = add_aligned(total, M * kHiddenSize * 2ULL);           // d_sub_out
    total = add_aligned(total, M * kHiddenSize * 2ULL);           // d_sub_out_ar

    // MLA / SWA / IndexPool scratch
    total = add_aligned(total, M * kQLoraRank * 2ULL);            // d_q_c
    total = add_aligned(total, M * kKvAbsorbedDim * 2ULL);        // d_kv_a
    total = add_aligned(total, M * kSwaNumHeads * 256ULL * 2ULL); // d_q_b
    total = add_aligned(total, M * kSwaNumHeads * 576ULL * 2ULL); // d_q_abs
    total = add_aligned(total, M * kSwaNumHeads * 256ULL * 2ULL); // d_linear_gate
    total = add_aligned(total, M * kSwaNumHeads * 512ULL * 2ULL); // d_attn_lat
    total = add_aligned(total, M * kSwaNumHeads * 256ULL * 2ULL); // d_attn_out
    total = add_aligned(total, M * kIdxNumHeads * kIdxHeadDim * 2ULL); // d_idx_q_bf16
    total = add_aligned(total, M * kIdxHeadDim * 2ULL);           // d_idx_k_bf16
    total = add_aligned(total, M * kIdxNumHeads * 2ULL);          // d_idx_hw_bf16
    total = add_aligned(total, M * kIdxNumHeads * kIdxHeadDim);   // d_idx_q_fp8
    total = add_aligned(total, M * kIdxNumHeads * sizeof(float)); // d_idx_w_eff
    total = add_aligned(total, M * kIdxGroupBudget * sizeof(int32_t)); // d_idx_top511
    total = add_aligned(total, kIdxWorkBytes);                    // d_idx_work (48 MiB)

    // Dense L0 / LatentMoE / NVFP4 scratch
    total = add_aligned(total, M * kMoeNumExperts * sizeof(float)); // d_router_logits
    total = add_aligned(total, M * kMoeTopK * sizeof(int32_t));   // d_topk_ids
    total = add_aligned(total, M * kMoeTopK * sizeof(float));     // d_topk_weights
    total = add_aligned(total, M * kMoeLatentSize * 2ULL);        // d_x_lat
    total = add_aligned(total, M * kMoeLatentSize * 2ULL);        // d_y_lat
    total = add_aligned(total, M * 6912ULL * 2ULL);               // d_mlp_gate
    total = add_aligned(total, M * 6912ULL * 2ULL);               // d_mlp_up
    total = add_aligned(total, M * 6912ULL * 2ULL);               // d_mlp_act
    total = add_aligned(total, M * (6912ULL / 2ULL));             // d_nvfp4_act
    total = add_aligned(total, M * (6912ULL / 16ULL));            // d_nvfp4_sc_lin
    total = add_aligned(total, sc_swz_len);                       // d_nvfp4_sc_swz
    total = add_aligned(total, moe_work_sz);                      // d_moe_work (>= 256 MiB)

    // Engram GPU staging & projection scratch
    for (int s = 0; s < kNumEngramLayers; ++s) {
        total = add_aligned(total, M * eh * kEngramHeadDim);      // d_fp8
        total = add_aligned(total, M * eh * sizeof(uint16_t));    // d_inv_scale
        total = add_aligned(total, M * sizeof(uint8_t));          // d_valid_mask
    }
    total = add_aligned(total, M * (kEngramTotalDim + kEngramProjOutDim) * 2ULL); // d_engram_work

    // Token metadata & LM Head logits / argmax
    total = add_aligned(total, M * sizeof(int32_t));              // d_token_ids
    total = add_aligned(total, M * sizeof(int32_t));              // d_positions
    total = add_aligned(total, M * sizeof(int32_t));              // d_slot_mapping
    total = add_aligned(total, logits_m * vocab_loc * sizeof(float)); // d_logits_local
    total = add_aligned(total, m_arg * sizeof(float));            // d_argmax_val
    total = add_aligned(total, m_arg * sizeof(int32_t));          // d_argmax_id
    total = add_aligned(total, m_arg * sizeof(int32_t));          // d_global_id

    // Phase 2/3 CUDA-Graph DeviceDecodeState & DFly2.1 scratch
    total = add_aligned(total, sizeof(DeviceDecodeState));        // d_decode_state
    total = add_aligned(total, dfly_snap_sz);                     // d_dfly_topk_snap
    total = add_aligned(total, dfly_anc_sz);                      // d_dfly_anchor_h
    total = add_aligned(total, kDflyWorkBytes);                   // d_dfly_work (16 MiB)

    int rc = arena.init(dev_id, total + 4096ULL);
    if (rc != 0) {
        destroy();
        return rc;
    }

    auto alloc_t = [&](auto*& dst, size_t bytes) -> bool {
        void* p = arena.alloc(bytes, kScratchAlign);
        if (!p) return false;
        dst = static_cast<std::remove_reference_t<decltype(dst)>>(p);
        return true;
    };

    bool ok = true;
    ok &= alloc_t(d_R_h4,          M * kHcMult * kHiddenSize * 2ULL);
    ok &= alloc_t(d_x_norm,        M * kHiddenSize * 2ULL);
    ok &= alloc_t(d_hc_post,       M * kHcMult * sizeof(float));
    ok &= alloc_t(d_sub_out,       M * kHiddenSize * 2ULL);
    ok &= alloc_t(d_sub_out_ar,    M * kHiddenSize * 2ULL);

    ok &= alloc_t(d_q_c,           M * kQLoraRank * 2ULL);
    ok &= alloc_t(d_kv_a,          M * kKvAbsorbedDim * 2ULL);
    ok &= alloc_t(d_q_b,           M * kSwaNumHeads * 256ULL * 2ULL);
    ok &= alloc_t(d_q_abs,         M * kSwaNumHeads * 576ULL * 2ULL);
    ok &= alloc_t(d_linear_gate,   M * kSwaNumHeads * 256ULL * 2ULL);
    ok &= alloc_t(d_attn_lat,      M * kSwaNumHeads * 512ULL * 2ULL);
    ok &= alloc_t(d_attn_out,      M * kSwaNumHeads * 256ULL * 2ULL);
    ok &= alloc_t(d_idx_q_bf16,    M * kIdxNumHeads * kIdxHeadDim * 2ULL);
    ok &= alloc_t(d_idx_k_bf16,    M * kIdxHeadDim * 2ULL);
    ok &= alloc_t(d_idx_hw_bf16,   M * kIdxNumHeads * 2ULL);
    ok &= alloc_t(d_idx_q_fp8,     M * kIdxNumHeads * kIdxHeadDim);
    ok &= alloc_t(d_idx_w_eff,     M * kIdxNumHeads * sizeof(float));
    ok &= alloc_t(d_idx_top511,    M * kIdxGroupBudget * sizeof(int32_t));
    ok &= alloc_t(d_idx_work,      kIdxWorkBytes);

    ok &= alloc_t(d_router_logits, M * kMoeNumExperts * sizeof(float));
    ok &= alloc_t(d_topk_ids,      M * kMoeTopK * sizeof(int32_t));
    ok &= alloc_t(d_topk_weights,  M * kMoeTopK * sizeof(float));
    ok &= alloc_t(d_x_lat,         M * kMoeLatentSize * 2ULL);
    ok &= alloc_t(d_y_lat,         M * kMoeLatentSize * 2ULL);
    ok &= alloc_t(d_mlp_gate,      M * 6912ULL * 2ULL);
    ok &= alloc_t(d_mlp_up,        M * 6912ULL * 2ULL);
    ok &= alloc_t(d_mlp_act,       M * 6912ULL * 2ULL);
    ok &= alloc_t(d_nvfp4_act,     M * (6912ULL / 2ULL));
    ok &= alloc_t(d_nvfp4_sc_lin,  M * (6912ULL / 16ULL));
    ok &= alloc_t(d_nvfp4_sc_swz,  sc_swz_len);
    ok &= alloc_t(d_moe_work,      moe_work_sz);

    for (int s = 0; s < kNumEngramLayers; ++s) {
        EngramGpuStage& st = engram_stage[s];
        ok &= alloc_t(st.d_fp8,        M * eh * kEngramHeadDim);
        ok &= alloc_t(st.d_inv_scale,  M * eh * sizeof(uint16_t));
        ok &= alloc_t(st.d_valid_mask, M * sizeof(uint8_t));
        st.num_tokens = 0;
        st.head_begin = 0;
        st.head_count = engram_heads;
        cudaError_t ev_err = cudaEventCreateWithFlags(&st.ready_ev, cudaEventDisableTiming);
        if (ev_err != cudaSuccess) {
            log_error("[scratch] gpu %d cudaEventCreateWithFlags failed: %s",
                      device_id, cudaGetErrorString(ev_err));
            destroy();
            return static_cast<int>(ev_err);
        }
    }
    ok &= alloc_t(d_engram_work,   M * (kEngramTotalDim + kEngramProjOutDim) * 2ULL);

    ok &= alloc_t(d_token_ids,     M * sizeof(int32_t));
    ok &= alloc_t(d_positions,     M * sizeof(int32_t));
    ok &= alloc_t(d_slot_mapping,  M * sizeof(int32_t));
    ok &= alloc_t(d_logits_local,  logits_m * vocab_loc * sizeof(float));
    ok &= alloc_t(d_argmax_val,    m_arg * sizeof(float));
    ok &= alloc_t(d_argmax_id,     m_arg * sizeof(int32_t));
    ok &= alloc_t(d_global_id,     m_arg * sizeof(int32_t));

    ok &= alloc_t(d_decode_state,   sizeof(DeviceDecodeState));
    ok &= alloc_t(d_dfly_topk_snap, dfly_snap_sz);
    ok &= alloc_t(d_dfly_anchor_h,  dfly_anc_sz);
    ok &= alloc_t(d_dfly_work,      kDflyWorkBytes);

    if (!ok) {
        log_error("[scratch] gpu %d internal arena sub-allocation failed", device_id);
        destroy();
        return -2;
    }

    // Zero DeviceDecodeState and initialize DFly top-k snapshots to -1
    CUDA_CHECK_RET(cudaMemset(d_decode_state, 0, sizeof(DeviceDecodeState)));
    CUDA_CHECK_RET(cudaMemset(d_dfly_topk_snap, 0xFF, dfly_snap_sz));
    CUDA_CHECK_RET(cudaMemset(d_dfly_anchor_h, 0, dfly_anc_sz));
    return 0;
}

void ActivationScratch::destroy() {
    for (int s = 0; s < kNumEngramLayers; ++s) {
        if (engram_stage[s].ready_ev != nullptr) {
            (void)cudaSetDevice(device_id);
            (void)cudaEventDestroy(engram_stage[s].ready_ev);
            engram_stage[s].ready_ev = nullptr;
        }
        engram_stage[s].d_fp8        = nullptr;
        engram_stage[s].d_inv_scale  = nullptr;
        engram_stage[s].d_valid_mask = nullptr;
        engram_stage[s].num_tokens   = 0;
    }

    arena.destroy();

    d_R_h4 = d_x_norm = d_sub_out = d_sub_out_ar = nullptr;
    d_hc_post = nullptr;
    d_q_c = d_kv_a = d_q_b = d_q_abs = d_linear_gate = d_attn_lat = d_attn_out = nullptr;
    d_idx_q_bf16 = d_idx_k_bf16 = d_idx_hw_bf16 = d_idx_work = nullptr;
    d_idx_q_fp8 = nullptr;
    d_idx_w_eff = nullptr;
    d_idx_top511 = nullptr;
    d_router_logits = d_topk_weights = nullptr;
    d_topk_ids = nullptr;
    d_x_lat = d_y_lat = d_mlp_gate = d_mlp_up = d_mlp_act = d_moe_work = nullptr;
    d_nvfp4_act = d_nvfp4_sc_lin = d_nvfp4_sc_swz = nullptr;
    d_engram_work = nullptr;
    d_token_ids = d_positions = d_slot_mapping = nullptr;
    d_logits_local = d_argmax_val = nullptr;
    d_argmax_id = d_global_id = nullptr;
    d_decode_state   = nullptr;
    d_dfly_topk_snap = nullptr;
    d_dfly_anchor_h  = nullptr;
    d_dfly_work      = nullptr;
    max_tokens = 0;
}

} // namespace hy41
