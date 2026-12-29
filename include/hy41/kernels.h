#pragma once
// ============================================================================
// Hy4.1-flash SM120 CUDA Kernel & cuBLASLt Dispatch Contract
//   Reconciled 1:1 with docs/SPEC.md & docs/DESIGN.md.
//   Strict SM120 hardware rules (enforced by `make audit-sass`):
//     1) 0 LOCAL / 0 STACK register spills across all active kernels
//     2) 0 odd-UR LDGSTS (NEVER attach .L2::cache_hint to cp.async!)
//     3) Immutable cublasLtMatmulDesc_t cache + 16x4 MiB rotating WS slices
// ============================================================================

#include "config.h"
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstddef>
#include <cstdint>

namespace hy41 {

struct CommContext;

// ============================================================================
// 1. cuBLASLt Context & NVFP4 Weight Descriptor
// ============================================================================
struct CublasLtContext; // Opaque: owns cublasLtHandle_t + immutable desc cache + 16x4 MiB WS ring

struct Nvfp4WeightView {
    const uint8_t* data_e2m1      = nullptr; // [N, K/2] packed uint8 (low nibble = even k)
    const uint8_t* scale_linear   = nullptr; // [N, K/16] row-major F8_E4M3 (decode warp-GEMV & PTX MoE)
    const uint8_t* scale_swizzled = nullptr; // [ceil(N/128), ceil(K/64), 512] F8_E4M3 (cuBLASLt VEC16_UE4M3)
    float          weight_scale_2 = 1.0f;    // Direct FP32 decode multiplier (SPEC.md §2.2)
    float          input_scale    = 1.0f;    // Static FP32 activation decode scale (S_A_enc = 1/input_scale)
    int            N              = 0;
    int            K              = 0;
};

int  lt_ctx_create(CublasLtContext** out, int device_id, size_t ws_bytes = (64ULL << 20));
void lt_ctx_destroy(CublasLtContext* ctx);

// ============================================================================
// 2. 4-Stream iHC, RMSNorms, Gated MLA & Dual Interleaved RoPE (SPEC.md §1.4-1.6)
// ============================================================================

// Broadcasts h0 [M, 3072] BF16 -> R_h4 [M, 4, 3072] BF16 at Layer 0 entry
int ihc_broadcast_init(const void* h0_bf16, void* R_h4_bf16, int M, int D, cudaStream_t s);

// HYV4HCPreLayer + RMSNorm(eps=1e-5):
//   R_h4 [M, 4, 3072] BF16 + FP32 hc_fn[8, 12288], hc_scale[2], hc_base[8]
//   -> X_norm [M, 3072] BF16 (after RMSNorm with norm_w_bf16) AND out_post [M, 4] FP32!
//   If norm_w_bf16 == nullptr, skips trailing RMSNorm and writes raw collapsed y [M, 3072].
int ihc_pre_collapse_norm(const void* R_h4_bf16,
                          const float* hc_fn_f32,
                          const float* hc_scale_f32,
                          const float* hc_base_f32,
                          const void* norm_w_bf16,
                          void* X_out_bf16,
                          float* out_post_f32,
                          int M,
                          cudaStream_t s);

// HYV4HCPostLayer: R_h4[t, c, d] = bf16(post_f32[t, c] * fp32(sub_out[t, d]) + fp32(R_h4[t, c, d]))
int ihc_post_scatter(void* R_h4_bf16,
                     const void* sub_out_bf16,
                     const float* post_f32,
                     int M,
                     cudaStream_t s);

// HYV4HCHeadLayer (after L41) + final model.norm (eps=1e-5):
//   R_h4 [M, 4, 3072] BF16 + FP32 hc_head_fn[4, 12288], hc_head_scale[1], hc_head_base[4]
//   -> h_final [M, 3072] BF16 (with round_before_norm=true matching SPEC.md §1.4).
int ihc_head_merge_norm(const void* R_h4_bf16,
                        const float* hc_head_fn_f32,
                        const float* hc_head_scale_f32,
                        const float* hc_head_base_f32,
                        const void* final_norm_w_bf16,
                        void* h_final_bf16,
                        int M,
                        cudaStream_t s);

// Standard BF16 RMSNorm (use eps=kRmsNormEps=1e-5 for backbone/sandwich norms, kEngramEps=FLT_EPSILON for Engram)
int rms_norm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16,
                  int M, int D, float eps, cudaStream_t s);

// FP32-weight RMSNorm (used for compressed_indexer.key_norm [128] FP32 -> BF16 round)
int rms_norm_fp32_w(const float* x_f32, const float* w_f32, void* y_bf16,
                    int M, int D, float eps, cudaStream_t s);

// Elementwise Gated MLA: attn_out[i] = bf16(fp32(attn_out[i]) * sigmoid(fp32(linear_gate[i])))
int gated_mla_sigmoid_mul(void* attn_out_bf16, const void* linear_gate_bf16,
                          int M, int num_cols, cudaStream_t s);

// Dual Interleaved RoPE (is_neox_style=false, pairs (2j, 2j+1) on LAST 64 dims):
//   - q_bf16: [M, H_q, q_stride] with rotary slice at [q_rope_off .. q_rope_off + 64)
//   - k_pe_bf16: [M, 64] (nullable if rotating Q only)
//   - theta: kRopeThetaSwa (10000.0f) or kRopeThetaSparse (10000000.0f)
int interleaved_rope_qk(void* q_bf16,
                        void* k_pe_bf16,
                        const int32_t* positions,
                        int M,
                        int H_q,
                        int q_stride,
                        int q_rope_off,
                        float rope_theta,
                        cudaStream_t s);

// Phase 2/3 Graph-safe RoPE overload: reads scalar *d_start_pos on device (pos[m] = *d_start_pos + m)
int interleaved_rope_qk_graph(void* q_bf16,
                              void* k_pe_bf16,
                              const int32_t* d_start_pos,
                              int M,
                              int H_q,
                              int q_stride,
                              int q_rope_off,
                              float rope_theta,
                              cudaStream_t s);

// ============================================================================
// 3. NVFP4 Quantization, Scale Swizzle, cuBLASLt GEMMs, Warp-GEMV & MoE
// ============================================================================

// Dynamic W4A4 activation quantization (SPEC.md §2.2 exact ties-to-even E2M1 + UE4M3 group-16):
//   Writes linear packed E2M1 [M, K/2], linear scales [M, K/16] (nullable), and/or
//   128x4 swizzled scales [ceil(M/128), ceil(K/64), 512] (nullable).
int quantize_bf16_to_nvfp4(const void* x_bf16,
                           float input_scale,
                           uint8_t* out_e2m1,
                           uint8_t* out_scale_linear,
                           uint8_t* out_scale_swizzled,
                           int M,
                           int K,
                           cudaStream_t s);

// Exact 128x4 VEC16_UE4M3 scale-factor swizzle (load-time for weights, runtime for activations)
int swizzle_nvfp4_scales(const uint8_t* src_linear_sc,
                         uint8_t* dst_swizzled_sc,
                         int rows,
                         int k_blocks_16,
                         cudaStream_t s);

// Cached cuBLASLt Block-Scaled NVFP4 GEMM (CUDA_R_4F_E2M1 + VEC16_UE4M3 -> BF16):
//   Computes Y = alpha * (X_fp4 @ W_fp4^T) + beta * Y, where alpha = input_scale * weight_scale_2.
int cublaslt_nvfp4_gemm(CublasLtContext* ctx,
                        const Nvfp4WeightView& W,
                        const uint8_t* X_e2m1,
                        const uint8_t* X_scale_swizzled,
                        void* Y_bf16,
                        int M,
                        float beta,
                        cudaStream_t s);

// Cached cuBLASLt BF16 GEMM (W [N, K] row-major, X [M, K] row-major -> Y [M, N] BF16 or FP32)
int cublaslt_bf16_gemm(CublasLtContext* ctx,
                       const void* W_bf16,
                       const void* X_bf16,
                       void* Y_out,
                       int M,
                       int N,
                       int K,
                       bool out_fp32,
                       float beta,
                       cudaStream_t s);

// Cached cuBLASLt FP32 GEMM (Router gate [512, 3072] FP32 with BF16 or FP32 input -> FP32 logits)
int cublaslt_fp32_gemm(CublasLtContext* ctx,
                       const float* W_f32,
                       const void* X_in,
                       float* Y_f32,
                       int M,
                       int N,
                       int K,
                       bool x_is_bf16,
                       float beta,
                       cudaStream_t s);

// Strided Batched BF16 GEMM for MLA weight absorption (q_nope @ W_UK and O_lat @ W_UV^T):
//   For b in [0..batch-1]: C[b] = A[b] @ B[b]^T (if trans_b) or A[b] @ B[b] (if !trans_b)
//   All matrices row-major: A [batch, M, K], B [batch, N, K] (trans_b=true) or [batch, K, N] (trans_b=false)
int cublaslt_bf16_bmm(CublasLtContext* ctx,
                      const void* A_bf16, int64_t stride_a,
                      const void* B_bf16, int64_t stride_b,
                      void* C_bf16,       int64_t stride_c,
                      int batch, int M, int N, int K,
                      bool trans_b,
                      cudaStream_t s);

// Custom SM120 NVFP4 Warp-GEMV for M = 1..8 (cvt.rn.f16x2.e2m1x2 unpack, L2::evict_first, 0 spills!)
// Reads BF16 activation directly (or pre-quantized E2M1 when exact_w4a4=true for TVD=0 oracle match!).
int nvfp4_gemv_m1_8(const Nvfp4WeightView& W,
                    const void* X_bf16,
                    void* Y_bf16,
                    int M,
                    float beta,
                    bool exact_w4a4,
                    cudaStream_t s);

// Clamped SwiGLU (limit = 10.0f) — Routed MoE Experts ONLY (SPEC.md §5.2)
int clamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                        int M, int I, float limit, cudaStream_t s);

// Unclamped SwiGLU — Dense Layer 0 MLP, 41L Shared Experts, and 5L DFly2.1 ONLY!
int unclamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16,
                          int M, int I, cudaStream_t s);

// LatentMoE Router (SPEC.md §5.2): sigmoid(logits_f32) + e_score_correction_bias -> top-16
// Gather unbiased sigmoid scores, renormalize, multiply by routed_scaling_factor (3.998f).
int router_topk16_sigmoid(const float* logits_f32,
                          const float* e_score_bias_f32,
                          int32_t* out_topk_ids,     // [M, 16]
                          float* out_topk_weights,   // [M, 16]
                          int M,
                          int num_experts,
                          int topk,
                          float routed_scale,
                          cudaStream_t s);

// Phase 1 LatentMoE Routed Experts Forward (TP2 N_local=768, K=1536, Clamped SwiGLU 10.0):
//   Computes Y_lat [M, 1536] BF16 = sum_{k=0..15} topk_w[m,k] * E_{id}(X_lat[m]).
//   Phase 1 uses exact W4A4 cuBLASLt / Warp-GEMV per active expert; Phase 2 plugs in PTX mxf4nvf4 CSR!
int moe_nvfp4_routed_forward(CublasLtContext* lt,
                             const void* X_lat_bf16,
                             const int32_t* topk_ids,
                             const float* topk_weights,
                             const Nvfp4WeightView* exp_gate, // [512]
                             const Nvfp4WeightView* exp_up,   // [512]
                             const Nvfp4WeightView* exp_down, // [512]
                             void* Y_lat_bf16,
                             void* scratch,
                             int M,
                             cudaStream_t s);

// Phase 2 Breakthrough — Zero-Sync Persistent SM120 PTX mxf4nvf4 CSR Grouped MoE
//   Fused W13+ClampedSwiGLU(10.0) & W2+WeightedSum for M=1..8192 (0 host sync, 0 spills!).
int moe_nvfp4_routed_ptx_grouped(const void* X_lat_bf16,
                                 const int32_t* topk_ids,
                                 const float* topk_weights,
                                 const Nvfp4WeightView* exp_gate, // [512]
                                 const Nvfp4WeightView* exp_up,   // [512]
                                 const Nvfp4WeightView* exp_down, // [512]
                                 void* Y_lat_bf16,
                                 void* scratch,
                                 int M,
                                 cudaStream_t s);

// ============================================================================
// 4. Attention: fp8_ds_mla KV, SWA-512 (+Sink), IndexPool FWHT + Top-511, Sparse MLA
// ============================================================================

// Quantizes c_kv [M, 512] BF16 (4 tiles x 128 -> FP8 + 4x pow2 FP32 scales) + copies k_pe [M, 64] BF16
// into 656 B/tok paged fp8_ds_mla KV cache at physical slot indices `slot_mapping[m]` (page*64 + off).
int kv_write_fp8_ds_mla(const void* c_kv_bf16,
                        const void* k_pe_bf16,
                        uint8_t* paged_kv_656b,
                        const int32_t* slot_mapping,
                        int M,
                        cudaStream_t s);

// Dequantizes `count` contiguous logical tokens [start_pos .. start_pos+count) from circular SWA
// or paged fp8_ds_mla cache into BF16 c_kv [count, 512] & k_pe [count, 64] (for unabsorbed FlashSWA-2 prefix).
int kv_dequant_fp8_ds_mla(const uint8_t* paged_kv_656b,
                          const int32_t* slot_mapping,
                          void* out_c_kv_bf16,
                          void* out_k_pe_bf16,
                          int count,
                          cudaStream_t s);

// Breakthrough 1 — SWA Prefill (+learnable_sink, window=512, optional fused gated_mla):
//   Unabsorbed FlashSWA-2: Q [M, H_local, 256], K [kv_len, H_local, 256], V [kv_len, H_local, 256] BF16
//   where kv_len = kv_prefix_len + M; query m is at causal key index kv_prefix_len + m.
//   If linear_gate_bf16 != nullptr, fuses O *= sigmoid(linear_gate) before store!
int swa_prefill_bf16_sink(const void* Q_bf16,
                          const void* K_bf16,
                          const void* V_bf16,
                          const float* sink_f32,
                          const void* linear_gate_bf16,
                          void* O_bf16,
                          int M,
                          int H_local,
                          int kv_prefix_len,
                          int swa_window,
                          float scale,
                          cudaStream_t s);

// SWA Decode / Small-M Absorbed MQA directly over circular fp8_ds_mla SWA ring (656 B/tok):
//   Q_abs [M, H_local, 576] BF16 -> O_lat [M, H_local, 512] BF16 with exact +sink_h & window=512.
int swa_decode_fp8_sink(const void* Q_abs_bf16,
                        const uint8_t* swa_ring_kv_656b, // [swa_circular_cap, 656] for active slot
                        const int32_t* positions,        // [M] logical positions
                        const float* sink_f32,           // [H_local]
                        void* O_lat_bf16,                // [M, H_local, 512]
                        int M,
                        int H_local,
                        int swa_circular_cap,
                        int swa_window,
                        float scale,
                        cudaStream_t s);

// Breakthrough 2 — IndexPool Ratio-4 Gated Softmax Pooling + 128-pt FWHT + Pow2 FP8 (SPEC.md §3.3):
//   Pools `num_new_groups` complete 4-token groups from `k_tok_4grp_bf16` [num_new_groups, 4, 128]
//   using FP32 key_value_proj/key_gate_proj/intra_group_ape/key_norm -> BF16 round ->
//   interleaved RoPE at group-start pos `grp_start_pos[g]` -> 128-pt FWHT (1/sqrt(128)) ->
//   pow2 FP8 written into SM120 split 8,448 B/page IndexPoolCache ([64,128] FP8 | [64] FP32).
int indexer_compress_fwht_fp8(const void* k_tok_4grp_bf16,
                              const float* w_key_val_f32,
                              const float* w_key_gate_f32,
                              const float* intra_group_ape_f32,
                              const float* key_norm_w_f32,
                              const int32_t* grp_start_pos,
                              uint8_t* paged_idx_pool_8448b,
                              const int32_t* idx_page_table,
                              int first_group_id,
                              int num_new_groups,
                              cudaStream_t s);

// IndexPool Query Transform: q_idx [M, 16, 128] BF16 + head_w [M, 16] BF16 ->
//   interleaved RoPE(1e7) + 128-pt FWHT + pow2 FP8 q_fp8 [M, 16, 128] +
//   w_eff [M, 16] FP32 = head_w * q_scale / sqrt(2048).
int indexer_q_fwht_fp8(const void* q_idx_bf16,
                       const void* head_w_bf16,
                       const int32_t* positions,
                       uint8_t* out_q_fp8,
                       float* out_w_eff_f32,
                       int M,
                       cudaStream_t s);

// IndexPool ReLU MQA Scoring + Single-CTA Exact Radix Top-511 (Zero-JIT, SPEC.md §3.3 Step E):
//   Scores strictly earlier complete groups g in [0, floor(pos[m]/4)) via WF-RegQ16 / paged scorer,
//   selects top-511 complete groups sorted ascending -> `out_top511_groups` [M, 511] int32 (-1 padded).
//   (Downstream Sparse MLA automatically appends current partial group 4*floor(pos/4)..pos!)
int indexer_score_topk511(const uint8_t* q_fp8,
                          const float* w_eff_f32,
                          const uint8_t* paged_idx_pool_8448b,
                          const int32_t* idx_page_table,
                          const int32_t* positions,
                          int32_t* out_top511_groups, // [M, 511] sorted ascending, -1 padded
                          void* scratch,
                          int M,
                          cudaStream_t s);

// Sparse MLA Prefill (+learnable_sink) directly over paged fp8_ds_mla KV (656 B/tok):
//   Expands top-511 sorted groups (<=2044 tok) + current partial group (1..4 tok) inline in SMEM!
//   Q_abs [M, H_local, 576] BF16 -> O_lat [M, H_local, 512] BF16.
int sparse_mla_prefill_sink(const void* Q_abs_bf16,
                            const uint8_t* paged_kv_656b,
                            const int32_t* kv_page_table,
                            const int32_t* top511_groups, // [M, 511] (ignored if pos < 2048 -> dense causal)
                            const int32_t* positions,
                            const float* sink_f32,
                            void* O_lat_bf16,
                            int M,
                            int H_local,
                            float scale,
                            cudaStream_t s);

// Sparse MLA Decode / M<=8 Fused Speculative Verify (+learnable_sink) over paged fp8_ds_mla KV:
//   Single-pass KV streaming across M<=8 tokens x H_local heads with deterministic Split-K combine.
int sparse_mla_decode_fp8_sink(const void* Q_abs_bf16,
                               const uint8_t* paged_kv_656b,
                               const int32_t* kv_page_table,
                               const int32_t* top511_groups,
                               const int32_t* positions,
                               const float* sink_f32,
                               void* O_lat_bf16,
                               void* split_scratch,
                               int M,
                               int H_local,
                               float scale,
                               cudaStream_t s);

// ============================================================================
// 5. Engram GPU Dequant + FLT_EPSILON 4-Stream iHC Gate & LM Head Sampling
// ============================================================================

// FP8 * BF16 weight_scale_inv dequant + 96-dim per-head RMSNorm (eps = FLT_EPSILON = 2^-23!)
int engram_dequant_perhead_norm(const uint8_t* rx_fp8,           // [M, head_count, 96]
                                const uint16_t* rx_inv_scale_bf16, // [M, head_count]
                                const void* per_head_norms_bf16, // [head_count, 96]
                                void* out_e_bf16,                // [M, head_count * 96]
                                int M,
                                int head_count,
                                cudaStream_t s);

// 4-Stream iHC Gated Engram Residual Update (SPEC.md §4.5 exact BF16 rounding & FLT_EPSILON!):
//   Applies K0..K3, V from proj_15360 [M, 15360] onto R_h4 [M, 4, 3072] in-place when valid_mask[m]!=0.
int engram_dequant_gate_ihc_add(void* R_h4_bf16,                 // [M, 4, 3072] in-place
                                const void* proj_15360_bf16,     // [M, 15360] = [K0, K1, K2, K3, V]
                                const uint8_t* valid_mask,       // [M]
                                const void* norm_key_4x3072,     // [4, 3072] BF16
                                const void* norm_query_4x3072,   // [4, 3072] BF16
                                const void* pre_gamma_3072,      // [3072] BF16
                                const void* hc_scales_4x3072,    // [4, 3072] BF16
                                int M,
                                cudaStream_t s);

// Vocab-sharded TP2 lm_head: h_final [M, 3072] BF16 x lm_head_shard [V_local, 3072] BF16/FP32 -> FP32 logits
int lm_head_bf16_to_fp32(CublasLtContext* ctx,
                         const void* lm_head_weight,
                         bool weight_is_fp32,
                         const void* h_final_bf16,
                         float* out_logits_f32,
                         int M,
                         int vocab_local,
                         cudaStream_t s);

// Local row-wise argmax over local vocab shard [M, vocab_local] FP32 -> (max_val[m], vocab_offset + local_idx)
int argmax_local_fp32(const float* logits_f32,
                      float* out_max_val,
                      int32_t* out_global_id,
                      int M,
                      int vocab_local,
                      int vocab_offset,
                      cudaStream_t s);

// Extracts top-K (e.g. K=20 or K=64) values + global token IDs per row from local/full FP32 logits
int topk_logits_fp32(const float* logits_f32,
                     float* out_vals,
                     int32_t* out_ids,
                     int M,
                     int vocab_size,
                     int vocab_offset,
                     int K,
                     cudaStream_t s);

// ============================================================================
// 6. Phase 2/3 CUDA-Graph Device-Pointer Decode Overloads & DFly2.1 Kernels
//    All overloads read dynamic seq_len/start_pos from GPU memory so ONE
//    captured CUDA Graph serves every decode position in [0..524,287] (M=1..8)!
// ============================================================================

// Graph-safe paged fp8_ds_mla KV write (computes physical slot from kv_page_table + *d_start_pos)
int kv_write_fp8_ds_mla_graph(const void* c_kv_bf16,
                              const void* k_pe_bf16,
                              uint8_t* paged_kv_656b,
                              const int32_t* kv_page_table,
                              const int32_t* d_start_pos,
                              int M,
                              cudaStream_t s);

// Graph-safe circular SWA ring fp8_ds_mla KV write (slot = (*d_start_pos + m) % swa_circular_cap)
int kv_write_swa_ring_graph(const void* c_kv_bf16,
                            const void* k_pe_bf16,
                            uint8_t* swa_ring_kv_656b,
                            const int32_t* d_start_pos,
                            int swa_circular_cap,
                            int M,
                            cudaStream_t s);

// Graph-safe SWA decode/verify over circular fp8_ds_mla ring (pos[m] = (*d_kv_len - M) + m)
int swa_decode_fp8_sink_graph(const void* Q_abs_bf16,
                              const uint8_t* swa_ring_kv_656b,
                              const int32_t* d_kv_len,
                              const float* sink_f32,
                              void* O_lat_bf16,
                              int M,
                              int H_local,
                              int swa_circular_cap,
                              int swa_window,
                              float scale,
                              cudaStream_t s);

// Graph-safe IndexPool tail-ring append + conditional ratio-4 group commit (0..2 groups/step)
int indexer_compress_fwht_fp8_graph(const void* k_tok_bf16,
                                    float* d_tail_ring_16x131,
                                    const float* w_key_val_f32,
                                    const float* w_key_gate_f32,
                                    const float* intra_group_ape_f32,
                                    const float* key_norm_w_f32,
                                    const int32_t* d_start_pos,
                                    uint8_t* paged_idx_pool_8448b,
                                    const int32_t* idx_page_table,
                                    int M,
                                    cudaStream_t s);

// Graph-safe IndexPool scoring + exact top-511 (pos[m] = (*d_kv_len - M) + m)
int indexer_score_topk511_graph(const uint8_t* q_fp8,
                                const float* w_eff_f32,
                                const uint8_t* paged_idx_pool_8448b,
                                const int32_t* idx_page_table,
                                const int32_t* d_kv_len,
                                int32_t* out_top511_groups,
                                void* scratch,
                                int M,
                                cudaStream_t s);

// Graph-safe Sparse MLA decode/verify (+ optional DFly2.1 target-KV/top-k reuse when d_dfly_anchor != null)
int sparse_mla_decode_fp8_sink_graph(const void* Q_abs_bf16,
                                     const uint8_t* paged_kv_656b,
                                     const int32_t* kv_page_table,
                                     const int32_t* top511_groups,
                                     const int32_t* d_kv_len,
                                     const float* sink_f32,
                                     void* O_lat_bf16,
                                     void* split_scratch,
                                     int M,
                                     int H_local,
                                     float scale,
                                     cudaStream_t s,
                                     const int32_t* d_dfly_anchor = nullptr);

// DFly2.1 MTP fuse012 (SPEC.md §6.2 Step 2):
//   f = eh_proj([RMSNorm(B[0], enorm, 1e-5) || RMSNorm(h_target, hnorm, 1e-5)])
//   B[0] += gate0 * f; if (N > 1) B[1] += gate1 * f; if (N > 2) B[2] += gate2 * f.
int dfly_fuse012_bf16(CublasLtContext* lt,
                      void* B_block_bf16,        // [N, 3072] BF16 in-place
                      const void* h_target_bf16, // [3072]    BF16
                      const void* enorm_bf16,    // [3072]    BF16
                      const void* hnorm_bf16,    // [3072]    BF16
                      const void* eh_proj_bf16,  // [3072, 6144] BF16
                      const void* gate0_bf16,    // [3072]    BF16
                      const void* gate1_bf16,    // [3072]    BF16
                      const void* gate2_bf16,    // [3072]    BF16
                      void* scratch_bf16,        // >= 9216 * 2 B
                      int N,
                      cudaStream_t s);

// DFly2.1 Sequential Low-Rank (rank=128) Logit Correction + Optional Confidence Head (SPEC.md §6.2):
//   out_logits_f32[v] = fp32(base_logits_bf16[v]) + fp32(((low_bf16 * slot_scale) @ lc_out_proj^T)[v])
int dfly_logit_correction_fp32(CublasLtContext* lt,
                               const void* base_logits_bf16, // [vocab_local] BF16
                               const void* low_bf16,         // [128] BF16 (post down_proj + AR)
                               const void* lc_out_proj_bf16, // [vocab_local, 128] BF16
                               float slot_scale,
                               float* out_logits_f32,        // [vocab_local] FP32
                               int vocab_local,
                               cudaStream_t s,
                               const void* h_draft_bf16 = nullptr,
                               const void* conf_w_bf16 = nullptr,
                               const void* conf_b_bf16 = nullptr,
                               float* out_conf_f32 = nullptr);

// DFly2.1 Lossless Greedy Speculative Verify (SPEC.md §6.2, GPU-side, zero host stall):
//   Accepts longest prefix where d_draft_ids[k] == d_target_ids[k], then appends d_target_ids[k]
//   as guaranteed bonus token -> writes d_out_num_accepted in [1..N+1] and d_out_accepted_ids[0..N].
int dfly_verify_greedy_accept(const int32_t* d_draft_ids,
                              const int32_t* d_target_ids,
                              int32_t* d_out_accepted_ids,
                              int32_t* d_out_num_accepted,
                              int N,
                              cudaStream_t s);

} // namespace hy41
