// ============================================================================
// Hy4.1-flash SM120 cuBLASLt NVFP4 / BF16 / FP32 / BMM & Phase 1 LatentMoE
//   - Self-contained TU (zero cross-TU deps on nvfp4_gemv.o / norm_rope_ihc.o!)
//   - Per-GPU lock-free CublasLtContext (safe for dual-GPU 2-thread TP2!)
//   - Immutable cublasLtMatmulDesc_t cache (zero in-flight descriptor mutation!)
//   - 16 x 4 MiB rotating workspace slices (zero Blackwell PDL aliasing!)
//   - Exact 128x4 VEC16_UE4M3 scale swizzle (0x00 zero-pad, NEVER 0x7F NaN!)
//   - Exact W4A4 dynamic activation quantization (SPEC.md §2.2)
//   - Pure-register kernels (ZERO address-of-local -> 0 LOCAL / 0 STACK spills!)
//   - Phase 1 LatentMoE active-expert dispatch:
//       * Zero-host-sync deterministic GPU path for M <= 32 (CUDA-Graph safe!)
//       * Active-expert grouped cuBLASLt/W4A4 path for M > 32 (fixed d_swz addr!)
// ============================================================================

#include "hy41/kernels.h"
#include "ptx_sm120.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace hy41 {

// ============================================================================
// 1. Per-GPU CublasLtContext (Immutable Desc Cache + Plan Cache + 16x4 MiB WS)
// ============================================================================
namespace {

static constexpr size_t kLtWsSliceBytes = 4ULL << 20;
static constexpr size_t kDescCacheCap   = 131072ULL; // Covers all 63,102 NVFP4 weights x 2 act buffers
static constexpr size_t kPlanCacheCap   = 8192ULL;

enum LtKind : int {
    kLtNvfp4Bf16 = 1,
    kLtBf16Bf16  = 2,
    kLtBf16F32   = 3,
    kLtF32F32    = 4,
    kLtBf16Bmm   = 5
};

struct DescKey {
    int         kind;
    int         trans_a;
    int         trans_b;
    const void* a_sc;
    const void* b_sc;
    bool operator==(const DescKey& o) const {
        return kind == o.kind && trans_a == o.trans_a && trans_b == o.trans_b &&
               a_sc == o.a_sc && b_sc == o.b_sc;
    }
};

struct DescKeyHash {
    size_t operator()(const DescKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.kind) * 0x9E3779B97F4A7C15ULL
                   ^ (static_cast<uint64_t>(k.trans_a * 4 + k.trans_b) * 0xD6E8FEB86659FD93ULL)
                   ^ (reinterpret_cast<uintptr_t>(k.a_sc) * 0xBF58476D1CE4E5B9ULL)
                   ^ (reinterpret_cast<uintptr_t>(k.b_sc) * 0x94D049BB133111EBULL);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct PlanKey {
    int     kind;
    int     M, N, K;
    int     batch;
    int     trans_a, trans_b;
    int64_t sA, sB, sC;
    bool operator==(const PlanKey& o) const {
        return kind == o.kind && M == o.M && N == o.N && K == o.K && batch == o.batch &&
               trans_a == o.trans_a && trans_b == o.trans_b &&
               sA == o.sA && sB == o.sB && sC == o.sC;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.kind);
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(k.M));
        mix(static_cast<uint64_t>(k.N));
        mix(static_cast<uint64_t>(k.K));
        mix(static_cast<uint64_t>(k.batch));
        mix(static_cast<uint64_t>(k.trans_a * 2 + k.trans_b));
        mix(static_cast<uint64_t>(k.sA));
        mix(static_cast<uint64_t>(k.sB));
        mix(static_cast<uint64_t>(k.sC));
        return static_cast<size_t>(h);
    }
};

struct PlanEntry {
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    size_t                 ws_needed = 0;
    bool                   valid     = false;
};

// Compact GPU-side descriptor of one routed expert (64B aligned) for zero-host-sync M<=32 MoE
struct alignas(64) DeviceExpertDesc {
    const uint8_t* w_gate;
    const uint8_t* s_gate;
    const uint8_t* w_up;
    const uint8_t* s_up;
    const uint8_t* w_down;
    const uint8_t* s_down;
    float          alpha_gate; // w13_input_scale * gate.weight_scale_2
    float          alpha_up;   // w13_input_scale * up.weight_scale_2
    float          alpha_down; // w2_input_scale  * down.weight_scale_2
    float          w13_in_inv; // 1.0f / w13_input_scale
    float          w2_in_inv;  // 1.0f / w2_input_scale
    int            n_local;    // 768 (TP2)
};

} // namespace

struct CublasLtContext {
    int              device_id = 0;
    cublasLtHandle_t handle    = nullptr;
    void*            ws_base   = nullptr;
    size_t           ws_bytes  = 0;
    uint32_t         ws_ring   = 0;

    std::unordered_map<DescKey, cublasLtMatmulDesc_t, DescKeyHash> desc_cache;
    std::unordered_map<PlanKey, PlanEntry, PlanKeyHash>            plan_cache;
    // Cached device mirrors of the 512 routed experts per layer (keyed by host exp_gate pointer)
    std::unordered_map<const void*, DeviceExpertDesc*>             moe_dev_tables;
    // Reusable BF16->FP32 conversion buffer for FP32 router / FP32 lm_head
    float*           d_f32_tmp       = nullptr;
    size_t           d_f32_tmp_elems = 0;

    void* next_ws_slice(size_t* out_slice_bytes) {
        if (ws_bytes >= (64ULL << 20)) {
            const uint32_t slot = (ws_ring++) & 15u;
            *out_slice_bytes = kLtWsSliceBytes;
            return static_cast<uint8_t*>(ws_base) + static_cast<size_t>(slot) * kLtWsSliceBytes;
        }
        if (ws_bytes >= (32ULL << 20)) {
            const uint32_t slot = (ws_ring++) & 7u;
            *out_slice_bytes = kLtWsSliceBytes;
            return static_cast<uint8_t*>(ws_base) + static_cast<size_t>(slot) * kLtWsSliceBytes;
        }
        *out_slice_bytes = ws_bytes;
        return ws_base;
    }

    static bool is_capturing(cudaStream_t s) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(s, &st) == cudaSuccess) && (st == cudaStreamCaptureStatusActive);
    }

    cublasLtMatmulDesc_t get_immutable_desc(
        cudaStream_t s,
        int kind, cublasOperation_t opA, cublasOperation_t opB,
        const void* a_sc, const void* b_sc
    ) {
        const DescKey key{kind, static_cast<int>(opA), static_cast<int>(opB), a_sc, b_sc};
        auto it = desc_cache.find(key);
        if (it != desc_cache.end()) return it->second;

        if (desc_cache.size() >= kDescCacheCap) {
            if (is_capturing(s)) return nullptr;
            cudaStreamSynchronize(s);
            for (auto& kv : desc_cache) {
                if (kv.second) cublasLtMatmulDescDestroy(kv.second);
            }
            desc_cache.clear();
        }

        cublasLtMatmulDesc_t desc = nullptr;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        if (kind == kLtNvfp4Bf16) {
            const int32_t sm = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));
        }
        desc_cache.emplace(key, desc);
        return desc;
    }

    const PlanEntry* get_or_create_plan(
        cudaStream_t s,
        int kind, int M, int N, int K,
        cublasOperation_t opA, cublasOperation_t opB,
        cublasLtMatmulDesc_t desc,
        size_t max_ws,
        int batch = 1, int64_t sA = 0, int64_t sB = 0, int64_t sC = 0
    ) {
        const PlanKey key{kind, M, N, K, batch, static_cast<int>(opA), static_cast<int>(opB), sA, sB, sC};
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) return it->second.valid ? &it->second : nullptr;

        if (plan_cache.size() >= kPlanCacheCap) {
            if (is_capturing(s)) return nullptr;
            cudaStreamSynchronize(s);
            for (auto& kv : plan_cache) {
                if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
                if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
                if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
            }
            plan_cache.clear();
        }

        PlanEntry e{};
        cudaDataType_t tA = CUDA_R_16BF, tB = CUDA_R_16BF, tC = CUDA_R_16BF;
        if (kind == kLtNvfp4Bf16) {
            tA = CUDA_R_4F_E2M1; tB = CUDA_R_4F_E2M1; tC = CUDA_R_16BF;
        } else if (kind == kLtBf16F32) {
            tA = CUDA_R_16BF; tB = CUDA_R_16BF; tC = CUDA_R_32F;
        } else if (kind == kLtF32F32) {
            tA = CUDA_R_32F; tB = CUDA_R_32F; tC = CUDA_R_32F;
        }

        // Column-major dimensions matching C_col[N, M] = opA(A_col) * opB(B_col):
        //   When opA == OP_T: A_col is [K, N], ld = K (row-major W[N, K])
        //   When opA == OP_N: A_col is [N, K], ld = N (row-major W[K, N])
        //   When opB == OP_N: B_col is [K, M], ld = K (row-major X[M, K])
        //   When opB == OP_T: B_col is [M, K], ld = M
        const uint64_t rowsA = (opA == CUBLAS_OP_T) ? K : N;
        const uint64_t colsA = (opA == CUBLAS_OP_T) ? N : K;
        const uint64_t rowsB = (opB == CUBLAS_OP_N) ? K : M;
        const uint64_t colsB = (opB == CUBLAS_OP_N) ? M : K;

        cublasLtMatrixLayoutCreate(&e.lA, tA, rowsA, colsA, static_cast<int64_t>(rowsA));
        cublasLtMatrixLayoutCreate(&e.lB, tB, rowsB, colsB, static_cast<int64_t>(rowsB));
        cublasLtMatrixLayoutCreate(&e.lC, tC, N, M, N);
        if (batch > 1) {
            cublasLtMatrixLayoutSetAttribute(e.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
            cublasLtMatrixLayoutSetAttribute(e.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA));
            cublasLtMatrixLayoutSetAttribute(e.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB));
            cublasLtMatrixLayoutSetAttribute(e.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC));
        }

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        // Restrict Split-K reductions to FP32 compute type (rejects INPLACE nondeterminism
        // and OUTPUT_TYPE BF16 partial truncation that adds 2-3e-3 noise on small-M GEMMs!)
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

        cublasLtMatmulHeuristicResult_t heurs[8]{};
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle, desc, e.lA, e.lB, e.lC, e.lC, pref, 8, heurs, &ret);
        cublasLtMatmulPreferenceDestroy(pref);

        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            for (int i = 0; i < ret; ++i) {
                if (heurs[i].workspaceSize <= max_ws) {
                    e.algo = heurs[i].algo;
                    e.ws_needed = heurs[i].workspaceSize;
                    e.valid = true;
                    break;
                }
            }
        }
        auto ins = plan_cache.emplace(key, e);
        return ins.first->second.valid ? &ins.first->second : nullptr;
    }

    DeviceExpertDesc* get_or_upload_moe_table(
        const Nvfp4WeightView* exp_gate,
        const Nvfp4WeightView* exp_up,
        const Nvfp4WeightView* exp_down
    ) {
        auto it = moe_dev_tables.find(exp_gate);
        if (it != moe_dev_tables.end()) return it->second;

        DeviceExpertDesc h_tbl[kMoeNumExperts]{};
        for (int e = 0; e < kMoeNumExperts; ++e) {
            h_tbl[e].w_gate     = exp_gate[e].data_e2m1;
            h_tbl[e].s_gate     = exp_gate[e].scale_linear;
            h_tbl[e].w_up       = exp_up[e].data_e2m1;
            h_tbl[e].s_up       = exp_up[e].scale_linear;
            h_tbl[e].w_down     = exp_down[e].data_e2m1;
            h_tbl[e].s_down     = exp_down[e].scale_linear;
            h_tbl[e].alpha_gate = exp_gate[e].input_scale * exp_gate[e].weight_scale_2;
            h_tbl[e].alpha_up   = exp_up[e].input_scale   * exp_up[e].weight_scale_2;
            h_tbl[e].alpha_down = exp_down[e].input_scale * exp_down[e].weight_scale_2;
            h_tbl[e].w13_in_inv = (exp_gate[e].input_scale > 0.0f) ? (1.0f / exp_gate[e].input_scale) : 1.0f;
            h_tbl[e].w2_in_inv  = (exp_down[e].input_scale > 0.0f) ? (1.0f / exp_down[e].input_scale) : 1.0f;
            h_tbl[e].n_local    = exp_gate[e].N;
        }
        DeviceExpertDesc* d_tbl = nullptr;
        if (cudaMalloc(&d_tbl, sizeof(h_tbl)) != cudaSuccess) return nullptr;
        // Synchronous H2D runs ONCE per layer (32 KiB, ~5 us) so stack h_tbl lifetime is 100% safe!
        if (cudaMemcpy(d_tbl, h_tbl, sizeof(h_tbl), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_tbl);
            return nullptr;
        }
        moe_dev_tables.emplace(exp_gate, d_tbl);
        return d_tbl;
    }
};

int lt_ctx_create(CublasLtContext** out, int device_id, size_t ws_bytes) {
    if (!out) return static_cast<int>(cudaErrorInvalidValue);
    CUDA_CHECK_RET(cudaSetDevice(device_id));
    CublasLtContext* ctx = new CublasLtContext();
    ctx->device_id = device_id;
    ctx->ws_bytes = ws_bytes;
    if (cublasLtCreate(&ctx->handle) != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return -1;
    }
    if (ws_bytes > 0) {
        cudaError_t err = cudaMalloc(&ctx->ws_base, ws_bytes);
        if (err != cudaSuccess) {
            cublasLtDestroy(ctx->handle);
            delete ctx;
            return static_cast<int>(err);
        }
    }
    *out = ctx;
    return 0;
}

void lt_ctx_destroy(CublasLtContext* ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device_id);
    for (auto& kv : ctx->desc_cache) {
        if (kv.second) cublasLtMatmulDescDestroy(kv.second);
    }
    for (auto& kv : ctx->plan_cache) {
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
    }
    for (auto& kv : ctx->moe_dev_tables) {
        if (kv.second) cudaFree(kv.second);
    }
    if (ctx->d_f32_tmp) cudaFree(ctx->d_f32_tmp);
    if (ctx->ws_base) cudaFree(ctx->ws_base);
    if (ctx->handle) cublasLtDestroy(ctx->handle);
    delete ctx;
}

// ============================================================================
// 2. NVFP4 Activation Quantization, Scale Swizzle & Pre-Quant W4A4 Fallback
// ============================================================================
namespace {

// 1 thread per group-16 block (256 threads/CTA) -> pure registers, exact SPEC.md §2.2 ties-to-even!
__global__ __launch_bounds__(256, 4)
void hy_quant_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ X,
    float s_a_enc,
    uint8_t* __restrict__ out_e2m1,
    uint8_t* __restrict__ out_sc_lin,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K
) {
    const int kb16 = K >> 4;
    const int kb_pad_4 = (kb16 + 3) >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_blks = static_cast<size_t>(M) * static_cast<size_t>(kb16);
    if (idx >= total_blks) return;

    const int m = static_cast<int>(idx / kb16);
    const int g = static_cast<int>(idx - static_cast<size_t>(m) * kb16);
    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + static_cast<size_t>(g) * 16ULL);
    const uint4 v0 = __ldg(xp + 0);
    const uint4 v1 = __ldg(xp + 1);

    const float2 f0 = ptx_u32_to_bf16x2_f32(v0.x);
    const float2 f1 = ptx_u32_to_bf16x2_f32(v0.y);
    const float2 f2 = ptx_u32_to_bf16x2_f32(v0.z);
    const float2 f3 = ptx_u32_to_bf16x2_f32(v0.w);
    const float2 f4 = ptx_u32_to_bf16x2_f32(v1.x);
    const float2 f5 = ptx_u32_to_bf16x2_f32(v1.y);
    const float2 f6 = ptx_u32_to_bf16x2_f32(v1.z);
    const float2 f7 = ptx_u32_to_bf16x2_f32(v1.w);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

    const uint8_t sf_u8 = ptx_f32_to_e4m3_u8(s_a_enc * (amax * (1.0f / 6.0f)));
    const float sf_f32  = ptx_e4m3_u8_to_f32(sf_u8);

    uint32_t lo_u32 = 0u, hi_u32 = 0u;
    if (sf_f32 != 0.0f) {
        const float inv_s = s_a_enc / sf_f32;
        auto qbyte = [&](float2 f) -> uint32_t {
            const float a = fmaxf(-6.0f, fminf(6.0f, f.x * inv_s));
            const float b = fmaxf(-6.0f, fminf(6.0f, f.y * inv_s));
            return static_cast<uint32_t>(ptx_f32x2_to_e2m1x2(a, b));
        };
        lo_u32 = qbyte(f0) | (qbyte(f1) << 8) | (qbyte(f2) << 16) | (qbyte(f3) << 24);
        hi_u32 = qbyte(f4) | (qbyte(f5) << 8) | (qbyte(f6) << 16) | (qbyte(f7) << 24);
    }

    reinterpret_cast<uint2*>(out_e2m1 + static_cast<size_t>(m) * (K >> 1))[g] = make_uint2(lo_u32, hi_u32);

    if (out_sc_lin != nullptr) {
        out_sc_lin[static_cast<size_t>(m) * kb16 + g] = sf_u8;
    }
    if (out_sc_swz != nullptr) {
        out_sc_swz[nvfp4_swz_scale_offset(m, g, kb_pad_4)] = sf_u8;
    }
}

// Exact 128x4 VEC16_UE4M3 scale swizzle kernel (0x00 zero-fills padded tail, NEVER 0x7F NaN!)
__global__ __launch_bounds__(256, 4)
void hy_swizzle_nvfp4_scales_kernel(
    const uint8_t* __restrict__ src_lin, // [rows, kb16]
    uint8_t* __restrict__ dst_swz,       // [r_pad/128, kb_pad/4, 512]
    int rows, int kb16
) {
    const int r_pad    = (rows + 127) & ~127;
    const int kb_pad_4 = (kb16 + 3) >> 2;
    const int kb_pad   = kb_pad_4 << 2;
    const size_t total = static_cast<size_t>(r_pad) * static_cast<size_t>(kb_pad);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int r = static_cast<int>(idx / kb_pad);
    const int k = static_cast<int>(idx - static_cast<size_t>(r) * kb_pad);
    uint8_t v = 0u; // 0x00 = +0.0 in FP8 E4M3FN (safe zero padding!)
    if (r < rows && k < kb16) {
        v = __ldg(src_lin + static_cast<size_t>(r) * kb16 + k);
    }
    dst_swz[nvfp4_swz_scale_offset(r, k, kb_pad_4)] = v;
}

// Self-contained exact bit-compatible pre-quantized E2M1 x E2M1 fallback kernel:
//   - Works for ANY M >= 1 (zero OOB writes, handles unaligned small M if cuBLASLt declines!)
//   - Works whether W.scale_linear OR only W.scale_swizzled is populated!
__global__ __launch_bounds__(128, 2)
void hy_nvfp4_prequant_fallback_kernel(
    const uint8_t* __restrict__ W_q,      // [N, K/2]
    const uint8_t* __restrict__ W_s_lin,  // [N, K/16] linear UE4M3 (nullable if W_s_swz != null)
    const uint8_t* __restrict__ W_s_swz,  // swizzled UE4M3 (nullable if W_s_lin != null)
    const uint8_t* __restrict__ X_q,      // [M, K/2]
    const uint8_t* __restrict__ X_s_swz,  // swizzled [ceil(M/128), ceil((K/16)/4), 512]
    __nv_bfloat16* __restrict__ Y,        // [M, N]
    float alpha,
    float beta,
    int M, int N, int K
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int m    = static_cast<int>(blockIdx.y);
    if (row >= N || m >= M) return;

    const int kb16 = K >> 4;
    const int kb_pad_4 = (kb16 + 3) >> 2;
    const uint2* w_row_u2 = reinterpret_cast<const uint2*>(W_q + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* ws_row = (W_s_lin != nullptr) ? (W_s_lin + static_cast<size_t>(row) * kb16) : nullptr;
    const uint2* x_row_u2 = reinterpret_cast<const uint2*>(X_q + static_cast<size_t>(m) * (K >> 1));
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    float acc = 0.0f;
    for (int g = lane; g < kb16; g += 32) {
        const uint2 wv = ptx_ld_nc_u2_pol(w_row_u2 + g, pol_ef);
        const uint2 xv = __ldg(x_row_u2 + g);
        const uint8_t ws_u8 = (ws_row != nullptr)
            ? __ldg(ws_row + g)
            : __ldg(W_s_swz + nvfp4_swz_scale_offset(row, g, kb_pad_4));
        const float ws = ptx_e4m3_u8_to_f32(ws_u8);
        const float xs = ptx_e4m3_u8_to_f32(__ldg(X_s_swz + nvfp4_swz_scale_offset(m, g, kb_pad_4)));
        if (ws != 0.0f && xs != 0.0f) {
            __half2 hd = __hmul2(ptx_e2m1x2_to_f16x2(xv.x),       ptx_e2m1x2_to_f16x2(wv.x));
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 8),          ptx_e2m1x2_to_f16x2(wv.x >> 8),  hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 16),         ptx_e2m1x2_to_f16x2(wv.x >> 16), hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.x >> 24),         ptx_e2m1x2_to_f16x2(wv.x >> 24), hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y),               ptx_e2m1x2_to_f16x2(wv.y),       hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 8),          ptx_e2m1x2_to_f16x2(wv.y >> 8),  hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 16),         ptx_e2m1x2_to_f16x2(wv.y >> 16), hd);
            hd = __hfma2(ptx_e2m1x2_to_f16x2(xv.y >> 24),         ptx_e2m1x2_to_f16x2(wv.y >> 24), hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws * xs, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const size_t yi = static_cast<size_t>(m) * N + row;
        float res = acc * alpha;
        if (beta != 0.0f) res = fmaf(beta, __bfloat162float(Y[yi]), res);
        Y[yi] = __float2bfloat16(res);
    }
}

__global__ __launch_bounds__(256, 4)
void hy_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ __launch_bounds__(256, 4)
void hy_moe_clamped_swiglu_internal_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t total_elems,
    float limit
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    const float g = fminf(__bfloat162float(gate[i]), limit);
    const float u = fmaxf(-limit, fminf(__bfloat162float(up[i]), limit));
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

// ============================================================================
// 3. Zero-Host-Sync Small-M (M <= 32) Routed MoE Kernels (CUDA-Graph Safe!)
//    Kernel 1: Fused W1 (gate) + W3 (up) + Clamped SwiGLU(10.0) -> mid_bf16 [M*16, N_local]
//    Kernel 2: W2 (down) + Deterministic Weighted Sum -> Y_lat_bf16 [M, 1536]
// ============================================================================
__global__ __launch_bounds__(128, 2)
void hy_moe_w13_clamped_smallm_kernel(
    const __nv_bfloat16* __restrict__ X_lat,     // [M, 1536]
    const int32_t* __restrict__ topk_ids,        // [M, 16]
    const DeviceExpertDesc* __restrict__ experts,// [512]
    __nv_bfloat16* __restrict__ mid_act,         // [M * 16, N_local]
    int M, int N_local
) {
    const int wid    = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wid;
    const int r_idx  = static_cast<int>(blockIdx.y); // 0 .. M*16 - 1
    if (row >= N_local || r_idx >= M * kMoeTopK) return;

    const int tok = r_idx / kMoeTopK;
    const int eid = topk_ids[r_idx];
    if (eid < 0 || eid >= kMoeNumExperts) {
        if (lane == 0) mid_act[static_cast<size_t>(r_idx) * N_local + row] = __float2bfloat16(0.0f);
        return;
    }

    const DeviceExpertDesc& ex = experts[eid];
    const int K = kMoeLatentSize; // 1536
    const int kb16 = K >> 4;      // 96 -> exact 3 iterations per lane!
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    const uint2* wg_u2 = reinterpret_cast<const uint2*>(ex.w_gate + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* sg  = ex.s_gate + static_cast<size_t>(row) * kb16;
    const uint2* wu_u2 = reinterpret_cast<const uint2*>(ex.w_up   + static_cast<size_t>(row) * (K >> 1));
    const uint8_t* su  = ex.s_up   + static_cast<size_t>(row) * kb16;
    const uint4* x_u4  = reinterpret_cast<const uint4*>(X_lat + static_cast<size_t>(tok) * K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    const float s_a_enc = ex.w13_in_inv;

    for (int g = lane; g < kb16; g += 32) {
        const uint4 xv0 = __ldg(x_u4 + g * 2 + 0);
        const uint4 xv1 = __ldg(x_u4 + g * 2 + 1);
        const float2 f0 = ptx_u32_to_bf16x2_f32(xv0.x);
        const float2 f1 = ptx_u32_to_bf16x2_f32(xv0.y);
        const float2 f2 = ptx_u32_to_bf16x2_f32(xv0.z);
        const float2 f3 = ptx_u32_to_bf16x2_f32(xv0.w);
        const float2 f4 = ptx_u32_to_bf16x2_f32(xv1.x);
        const float2 f5 = ptx_u32_to_bf16x2_f32(xv1.y);
        const float2 f6 = ptx_u32_to_bf16x2_f32(xv1.z);
        const float2 f7 = ptx_u32_to_bf16x2_f32(xv1.w);

        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

        const float sa = ptx_e4m3_u8_to_f32(ptx_f32_to_e4m3_u8(s_a_enc * (amax * (1.0f / 6.0f))));
        if (sa == 0.0f) continue;

        const float inv_s = s_a_enc / sa;
        auto qh2 = [&](float2 f) -> __half2 {
            const float a = fmaxf(-6.0f, fminf(6.0f, f.x * inv_s));
            const float b = fmaxf(-6.0f, fminf(6.0f, f.y * inv_s));
            return ptx_e2m1x2_to_f16x2(static_cast<uint32_t>(ptx_f32x2_to_e2m1x2(a, b)));
        };
        const __half2 q0 = qh2(f0), q1 = qh2(f1), q2 = qh2(f2), q3 = qh2(f3);
        const __half2 q4 = qh2(f4), q5 = qh2(f5), q6 = qh2(f6), q7 = qh2(f7);

        const uint2 wgv = ptx_ld_nc_u2_pol(wg_u2 + g, pol_ef);
        const float wgs = ptx_e4m3_u8_to_f32(__ldg(sg + g));
        if (wgs != 0.0f) {
            __half2 hd = __hmul2(q0, ptx_e2m1x2_to_f16x2(wgv.x));
            hd = __hfma2(q1, ptx_e2m1x2_to_f16x2(wgv.x >> 8),  hd);
            hd = __hfma2(q2, ptx_e2m1x2_to_f16x2(wgv.x >> 16), hd);
            hd = __hfma2(q3, ptx_e2m1x2_to_f16x2(wgv.x >> 24), hd);
            hd = __hfma2(q4, ptx_e2m1x2_to_f16x2(wgv.y),       hd);
            hd = __hfma2(q5, ptx_e2m1x2_to_f16x2(wgv.y >> 8),  hd);
            hd = __hfma2(q6, ptx_e2m1x2_to_f16x2(wgv.y >> 16), hd);
            hd = __hfma2(q7, ptx_e2m1x2_to_f16x2(wgv.y >> 24), hd);
            const float2 d2 = __half22float2(hd);
            g_acc = fmaf(d2.x + d2.y, wgs * sa, g_acc);
        }

        const uint2 wuv = ptx_ld_nc_u2_pol(wu_u2 + g, pol_ef);
        const float wus = ptx_e4m3_u8_to_f32(__ldg(su + g));
        if (wus != 0.0f) {
            __half2 hd = __hmul2(q0, ptx_e2m1x2_to_f16x2(wuv.x));
            hd = __hfma2(q1, ptx_e2m1x2_to_f16x2(wuv.x >> 8),  hd);
            hd = __hfma2(q2, ptx_e2m1x2_to_f16x2(wuv.x >> 16), hd);
            hd = __hfma2(q3, ptx_e2m1x2_to_f16x2(wuv.x >> 24), hd);
            hd = __hfma2(q4, ptx_e2m1x2_to_f16x2(wuv.y),       hd);
            hd = __hfma2(q5, ptx_e2m1x2_to_f16x2(wuv.y >> 8),  hd);
            hd = __hfma2(q6, ptx_e2m1x2_to_f16x2(wuv.y >> 16), hd);
            hd = __hfma2(q7, ptx_e2m1x2_to_f16x2(wuv.y >> 24), hd);
            const float2 d2 = __half22float2(hd);
            u_acc = fmaf(d2.x + d2.y, wus * sa, u_acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }

    if (lane == 0) {
        const float gf = __bfloat162float(__float2bfloat16(g_acc * ex.alpha_gate));
        const float uf = __bfloat162float(__float2bfloat16(u_acc * ex.alpha_up));
        const float gc = fminf(gf, kMoeSwigluLimit);
        const float uc = fmaxf(-kMoeSwigluLimit, fminf(uf, kMoeSwigluLimit));
        mid_act[static_cast<size_t>(r_idx) * N_local + row] = __float2bfloat16((gc / (1.0f + expf(-gc))) * uc);
    }
}

__global__ __launch_bounds__(128, 2)
void hy_moe_w2_accum_smallm_kernel(
    const __nv_bfloat16* __restrict__ mid_act,   // [M * 16, N_local]
    const int32_t* __restrict__ topk_ids,        // [M, 16]
    const float* __restrict__ topk_weights,      // [M, 16]
    const DeviceExpertDesc* __restrict__ experts,// [512]
    __nv_bfloat16* __restrict__ Y_lat,           // [M, 1536]
    int M, int N_local
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid; // 0 .. 1535
    const int tok  = static_cast<int>(blockIdx.y);           // 0 .. M - 1
    if (row >= kMoeLatentSize || tok >= M) return;

    const int kb16 = N_local >> 4; // 768 / 16 = 48
    const uint64_t pol_ef = ptx_l2_evict_first_policy();
    float total_out = 0.0f;

    // Sequential sum over the 16 selected experts per (tok, out_row) -> ZERO atomicAdd, 100% deterministic!
    for (int k = 0; k < kMoeTopK; ++k) {
        const int r_idx = tok * kMoeTopK + k;
        const int eid = topk_ids[r_idx];
        const float rw = topk_weights[r_idx];
        if (eid < 0 || eid >= kMoeNumExperts || rw == 0.0f) continue;

        const DeviceExpertDesc& ex = experts[eid];
        const uint2* wd_u2 = reinterpret_cast<const uint2*>(ex.w_down + static_cast<size_t>(row) * (N_local >> 1));
        const uint8_t* sd  = ex.s_down + static_cast<size_t>(row) * kb16;
        const uint4* a_u4  = reinterpret_cast<const uint4*>(mid_act + static_cast<size_t>(r_idx) * N_local);
        const float s_a_enc = ex.w2_in_inv;

        float acc = 0.0f;
        for (int g = lane; g < kb16; g += 32) {
            const uint4 av0 = __ldg(a_u4 + g * 2 + 0);
            const uint4 av1 = __ldg(a_u4 + g * 2 + 1);
            const float2 f0 = ptx_u32_to_bf16x2_f32(av0.x);
            const float2 f1 = ptx_u32_to_bf16x2_f32(av0.y);
            const float2 f2 = ptx_u32_to_bf16x2_f32(av0.z);
            const float2 f3 = ptx_u32_to_bf16x2_f32(av0.w);
            const float2 f4 = ptx_u32_to_bf16x2_f32(av1.x);
            const float2 f5 = ptx_u32_to_bf16x2_f32(av1.y);
            const float2 f6 = ptx_u32_to_bf16x2_f32(av1.z);
            const float2 f7 = ptx_u32_to_bf16x2_f32(av1.w);

            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

            const float sa = ptx_e4m3_u8_to_f32(ptx_f32_to_e4m3_u8(s_a_enc * (amax * (1.0f / 6.0f))));
            if (sa == 0.0f) continue;

            const uint2 wv = ptx_ld_nc_u2_pol(wd_u2 + g, pol_ef);
            const float ws = ptx_e4m3_u8_to_f32(__ldg(sd + g));
            if (ws == 0.0f) continue;

            const float inv_s = s_a_enc / sa;
            auto qh2 = [&](float2 f) -> __half2 {
                const float a = fmaxf(-6.0f, fminf(6.0f, f.x * inv_s));
                const float b = fmaxf(-6.0f, fminf(6.0f, f.y * inv_s));
                return ptx_e2m1x2_to_f16x2(static_cast<uint32_t>(ptx_f32x2_to_e2m1x2(a, b)));
            };

            __half2 hd = __hmul2(qh2(f0), ptx_e2m1x2_to_f16x2(wv.x));
            hd = __hfma2(qh2(f1), ptx_e2m1x2_to_f16x2(wv.x >> 8),  hd);
            hd = __hfma2(qh2(f2), ptx_e2m1x2_to_f16x2(wv.x >> 16), hd);
            hd = __hfma2(qh2(f3), ptx_e2m1x2_to_f16x2(wv.x >> 24), hd);
            hd = __hfma2(qh2(f4), ptx_e2m1x2_to_f16x2(wv.y),       hd);
            hd = __hfma2(qh2(f5), ptx_e2m1x2_to_f16x2(wv.y >> 8),  hd);
            hd = __hfma2(qh2(f6), ptx_e2m1x2_to_f16x2(wv.y >> 16), hd);
            hd = __hfma2(qh2(f7), ptx_e2m1x2_to_f16x2(wv.y >> 24), hd);
            const float2 d2 = __half22float2(hd);
            acc = fmaf(d2.x + d2.y, ws * sa, acc);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) {
            const float oe = __bfloat162float(__float2bfloat16(acc * ex.alpha_down));
            total_out = fmaf(rw, oe, total_out);
        }
    }

    if (lane == 0) {
        Y_lat[static_cast<size_t>(tok) * kMoeLatentSize + row] = __float2bfloat16(total_out);
    }
}

// Gather & scatter helpers for Phase 1 M > 32 active-expert path
__global__ __launch_bounds__(256, 4)
void hy_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int count, int D
) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= count || c >= D) return;
    const int src_r = row_ids[r];
    dst[static_cast<size_t>(r) * D + c] = src[static_cast<size_t>(src_r) * D + c];
}

__global__ __launch_bounds__(256, 4)
void hy_scatter_wadd_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    const float* __restrict__ weights,
    float* __restrict__ dst_f32,
    int count, int D
) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= count || c >= D) return;
    const int dst_r = row_ids[r];
    const float v = __bfloat162float(src[static_cast<size_t>(r) * D + c]) * weights[r];
    atomicAdd(&dst_f32[static_cast<size_t>(dst_r) * D + c], v);
}

__global__ __launch_bounds__(256, 4)
void hy_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// ============================================================================
// 3b. Phase 2A SM120 Small-M (M <= 8) Zero-Spill, 0-ULP Batch-Invariant Kernels
//     - Eliminates ~294 tiny cuBLASLt launches (31.2% of M=1 decode) + 41 routers!
//     - Unified compile-time MT = 1..8 templates:
//         * Unpacks W ONCE per MT tokens (cuts BF16->FP32 ops 6x at M=6!)
//         * Adaptive 1/2/4 warps/CTA saturates all 188 SMs on small-N shapes
//           (router 512, kv_a 576, token_key 128, head_weight 16, dfly lc_down 128)
//         * Identical per-row K-reduction tree across M=1..8 -> 0-ULP bit-exact
//           M=1 vs M=6 invariance for lossless DFly2.1 greedy parity!
//     - Pure FP32 accumulation, L2::evict_first on W, 0 LOCAL / 0 STACK spills
// ============================================================================
__device__ __forceinline__ float dot8_unpacked_w_u4(
    float2 w0, float2 w1, float2 w2, float2 w3, uint4 xv
) {
    const float2 x0 = ptx_u32_to_bf16x2_f32(xv.x);
    const float2 x1 = ptx_u32_to_bf16x2_f32(xv.y);
    const float2 x2 = ptx_u32_to_bf16x2_f32(xv.z);
    const float2 x3 = ptx_u32_to_bf16x2_f32(xv.w);
    float d = fmaf(w0.x, x0.x, w0.y * x0.y);
    d = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, d));
    d = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, d));
    d = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, d));
    return d;
}

template <bool OUT_FP32, int MT>
__global__ __launch_bounds__(128, 4)
void hy_bf16_gemv_mt_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [MT, K]
    void* __restrict__ Y_out,            // [MT, N] BF16 or FP32
    int N, int K, float beta
) {
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int wid   = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int row   = static_cast<int>(blockIdx.x) * warps + wid;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    float a0 = 0.f;
    float a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;

    auto step_u4 = [&](int idx, uint4 wv) {
        const float2 w0 = ptx_u32_to_bf16x2_f32(wv.x);
        const float2 w1 = ptx_u32_to_bf16x2_f32(wv.y);
        const float2 w2 = ptx_u32_to_bf16x2_f32(wv.z);
        const float2 w3 = ptx_u32_to_bf16x2_f32(wv.w);
        a0 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 0 * k8 + idx));
        if constexpr (MT > 1) a1 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 1 * k8 + idx));
        if constexpr (MT > 2) a2 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 2 * k8 + idx));
        if constexpr (MT > 3) a3 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 3 * k8 + idx));
        if constexpr (MT > 4) a4 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 4 * k8 + idx));
        if constexpr (MT > 5) a5 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 5 * k8 + idx));
        if constexpr (MT > 6) a6 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 6 * k8 + idx));
        if constexpr (MT > 7) a7 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 7 * k8 + idx));
    };

    // 2-ahead GDDR7 load pipelining (exact same sequential accumulation -> 0-ULP M=1..8 invariant!)
    int i = lane;
    for (; i + 32 < k8; i += 64) {
        const uint4 wv0 = ptx_ld_nc_u4_pol(w_u4 + i, pol_ef);
        const uint4 wv1 = ptx_ld_nc_u4_pol(w_u4 + i + 32, pol_ef);
        step_u4(i, wv0);
        step_u4(i + 32, wv1);
    }
    if (i < k8) {
        step_u4(i, ptx_ld_nc_u4_pol(w_u4 + i, pol_ef));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        if constexpr (MT > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        if constexpr (MT > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        if constexpr (MT > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        if constexpr (MT > 4) a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
        if constexpr (MT > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
        if constexpr (MT > 6) a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off);
        if constexpr (MT > 7) a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
    }
    if (lane == 0) {
        auto st = [&](int m, float v) {
            const size_t idx = static_cast<size_t>(m) * N + row;
            if constexpr (OUT_FP32) {
                float* yf = reinterpret_cast<float*>(Y_out);
                yf[idx] = (beta != 0.0f) ? fmaf(beta, yf[idx], v) : v;
            } else {
                __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y_out);
                const float res = (beta != 0.0f) ? fmaf(beta, __bfloat162float(yb[idx]), v) : v;
                yb[idx] = __float2bfloat16(res);
            }
        };
        st(0, a0);
        if constexpr (MT > 1) st(1, a1);
        if constexpr (MT > 2) st(2, a2);
        if constexpr (MT > 3) st(3, a3);
        if constexpr (MT > 4) st(4, a4);
        if constexpr (MT > 5) st(5, a5);
        if constexpr (MT > 6) st(6, a6);
        if constexpr (MT > 7) st(7, a7);
    }
}

// Half-warp (16-lane) BF16 GEMV for K <= 128 (e.g., DFly2.1 lc_out_proj [60416, 128] x 5/step):
// 100% active lanes (2x over 32-lane warp!), 8 rows/CTA, 0-ULP M=1..8 invariant!
template <bool OUT_FP32, int MT>
__global__ __launch_bounds__(128, 4)
void hy_bf16_gemv_k128_mt_kernel(
    const __nv_bfloat16* __restrict__ W, // [N, K], K <= 128, K % 8 == 0
    const __nv_bfloat16* __restrict__ X, // [MT, K]
    void* __restrict__ Y_out,            // [MT, N] BF16 or FP32
    int N, int K, float beta
) {
    const int hw   = static_cast<int>(threadIdx.x) >> 4; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 15; // 0..15
    const int row  = static_cast<int>(blockIdx.x) * 8 + hw;
    if (row >= N) return;

    const int k8 = K >> 3; // <= 16
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    float a0 = 0.f;
    float a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
    if (lane < k8) {
        const uint4 wv = ptx_ld_nc_u4_pol(w_u4 + lane, pol_ef);
        const float2 w0 = ptx_u32_to_bf16x2_f32(wv.x);
        const float2 w1 = ptx_u32_to_bf16x2_f32(wv.y);
        const float2 w2 = ptx_u32_to_bf16x2_f32(wv.z);
        const float2 w3 = ptx_u32_to_bf16x2_f32(wv.w);
        a0 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 0 * k8 + lane));
        if constexpr (MT > 1) a1 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 1 * k8 + lane));
        if constexpr (MT > 2) a2 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 2 * k8 + lane));
        if constexpr (MT > 3) a3 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 3 * k8 + lane));
        if constexpr (MT > 4) a4 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 4 * k8 + lane));
        if constexpr (MT > 5) a5 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 5 * k8 + lane));
        if constexpr (MT > 6) a6 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 6 * k8 + lane));
        if constexpr (MT > 7) a7 = dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(x_u4 + 7 * k8 + lane));
    }
    const unsigned mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(mask, a0, off, 16);
        if constexpr (MT > 1) a1 += __shfl_down_sync(mask, a1, off, 16);
        if constexpr (MT > 2) a2 += __shfl_down_sync(mask, a2, off, 16);
        if constexpr (MT > 3) a3 += __shfl_down_sync(mask, a3, off, 16);
        if constexpr (MT > 4) a4 += __shfl_down_sync(mask, a4, off, 16);
        if constexpr (MT > 5) a5 += __shfl_down_sync(mask, a5, off, 16);
        if constexpr (MT > 6) a6 += __shfl_down_sync(mask, a6, off, 16);
        if constexpr (MT > 7) a7 += __shfl_down_sync(mask, a7, off, 16);
    }
    if (lane == 0) {
        auto st = [&](int m, float v) {
            const size_t idx = static_cast<size_t>(m) * N + row;
            if constexpr (OUT_FP32) {
                float* yf = reinterpret_cast<float*>(Y_out);
                yf[idx] = (beta != 0.0f) ? fmaf(beta, yf[idx], v) : v;
            } else {
                __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y_out);
                const float res = (beta != 0.0f) ? fmaf(beta, __bfloat162float(yb[idx]), v) : v;
                yb[idx] = __float2bfloat16(res);
            }
        };
        st(0, a0);
        if constexpr (MT > 1) st(1, a1);
        if constexpr (MT > 2) st(2, a2);
        if constexpr (MT > 3) st(3, a3);
        if constexpr (MT > 4) st(4, a4);
        if constexpr (MT > 5) st(5, a5);
        if constexpr (MT > 6) st(6, a6);
        if constexpr (MT > 7) st(7, a7);
    }
}

template <bool OUT_FP32>
int launch_bf16_gemv_smallm(
    const __nv_bfloat16* W, const __nv_bfloat16* X, void* Y,
    int M, int N, int K, float beta, cudaStream_t s
) {
    if (K <= 128) {
        const int gx = (N + 7) / 8;
        switch (M) {
            case 1: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 1><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 2: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 2><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 3: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 3><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 4: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 4><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 5: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 5><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 6: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 6><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            case 7: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 7><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
            default: hy_bf16_gemv_k128_mt_kernel<OUT_FP32, 8><<<gx, 128, 0, s>>>(W, X, Y, N, K, beta); break;
        }
        return static_cast<int>(cudaGetLastError());
    }
    const int warps = (N <= 768) ? 1 : ((N <= 1536) ? 2 : 4);
    const int threads = warps * 32;
    const int gx = (N + warps - 1) / warps;
    switch (M) {
        case 1: hy_bf16_gemv_mt_kernel<OUT_FP32, 1><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 2: hy_bf16_gemv_mt_kernel<OUT_FP32, 2><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 3: hy_bf16_gemv_mt_kernel<OUT_FP32, 3><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 4: hy_bf16_gemv_mt_kernel<OUT_FP32, 4><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 5: hy_bf16_gemv_mt_kernel<OUT_FP32, 5><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 6: hy_bf16_gemv_mt_kernel<OUT_FP32, 6><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        case 7: hy_bf16_gemv_mt_kernel<OUT_FP32, 7><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
        default: hy_bf16_gemv_mt_kernel<OUT_FP32, 8><<<gx, threads, 0, s>>>(W, X, Y, N, K, beta); break;
    }
    return static_cast<int>(cudaGetLastError());
}

// Direct FP32-W x BF16-X Warp-GEMV for MT = 1..8 (LatentMoE 41L router + FP32 lm_head):
// Adaptive 1/2/4 warps/CTA saturates all 188 SMs on N=512 router; 0-ULP M=1..8 invariant!
template <int MT>
__global__ __launch_bounds__(128, 4)
void hy_fp32w_bf16x_gemv_mt_kernel(
    const float* __restrict__ W,         // [N, K] FP32
    const __nv_bfloat16* __restrict__ X, // [MT, K] BF16
    float* __restrict__ Y,               // [MT, N] FP32
    int N, int K, float beta
) {
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int wid   = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int row   = static_cast<int>(blockIdx.x) * warps + wid;
    if (row >= N) return;

    const int k4 = K >> 2;
    const float4* w_f4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    const uint2*  x_u2 = reinterpret_cast<const uint2*>(X);
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    auto dot4 = [](float4 wv, uint2 xv) -> float {
        const float2 x0 = ptx_u32_to_bf16x2_f32(xv.x);
        const float2 x1 = ptx_u32_to_bf16x2_f32(xv.y);
        return fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, wv.w * x1.y)));
    };

    float a0 = 0.f;
    float a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
    for (int i = lane; i < k4; i += 32) {
        const uint4 raw = ptx_ld_nc_u4_pol(reinterpret_cast<const uint4*>(w_f4 + i), pol_ef);
        const float4 wv = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y),
                                      __uint_as_float(raw.z), __uint_as_float(raw.w));
        a0 += dot4(wv, __ldg(x_u2 + 0 * k4 + i));
        if constexpr (MT > 1) a1 += dot4(wv, __ldg(x_u2 + 1 * k4 + i));
        if constexpr (MT > 2) a2 += dot4(wv, __ldg(x_u2 + 2 * k4 + i));
        if constexpr (MT > 3) a3 += dot4(wv, __ldg(x_u2 + 3 * k4 + i));
        if constexpr (MT > 4) a4 += dot4(wv, __ldg(x_u2 + 4 * k4 + i));
        if constexpr (MT > 5) a5 += dot4(wv, __ldg(x_u2 + 5 * k4 + i));
        if constexpr (MT > 6) a6 += dot4(wv, __ldg(x_u2 + 6 * k4 + i));
        if constexpr (MT > 7) a7 += dot4(wv, __ldg(x_u2 + 7 * k4 + i));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        if constexpr (MT > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        if constexpr (MT > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        if constexpr (MT > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        if constexpr (MT > 4) a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
        if constexpr (MT > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
        if constexpr (MT > 6) a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off);
        if constexpr (MT > 7) a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
    }
    if (lane == 0) {
        auto st = [&](int m, float v) {
            const size_t idx = static_cast<size_t>(m) * N + row;
            Y[idx] = (beta != 0.0f) ? fmaf(beta, Y[idx], v) : v;
        };
        st(0, a0);
        if constexpr (MT > 1) st(1, a1);
        if constexpr (MT > 2) st(2, a2);
        if constexpr (MT > 3) st(3, a3);
        if constexpr (MT > 4) st(4, a4);
        if constexpr (MT > 5) st(5, a5);
        if constexpr (MT > 6) st(6, a6);
        if constexpr (MT > 7) st(7, a7);
    }
}

// Small-M BF16 BMM (trans_b=true, e.g. O_lat [H, MT, 512] @ W_UV [H, 256, 512]^T):
// Unpacks B ONCE per MT tokens, L2::evict_first on B, 0-ULP M=1..8 invariant!
template <int MT>
__global__ __launch_bounds__(128, 4)
void hy_bf16_bmm_tt_mt_kernel(
    const __nv_bfloat16* __restrict__ A, int64_t stride_a,
    const __nv_bfloat16* __restrict__ B, int64_t stride_b,
    __nv_bfloat16* __restrict__ C,       int64_t stride_c,
    int batch, int N, int K
) {
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int b    = static_cast<int>(blockIdx.y);
    if (row >= N || b >= batch) return;

    const int k8 = K >> 3;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(A + static_cast<size_t>(b) * stride_a);
    const uint4* b_u4 = reinterpret_cast<const uint4*>(B + static_cast<size_t>(b) * stride_b + static_cast<size_t>(row) * K);
    __nv_bfloat16* c_b = C + static_cast<size_t>(b) * stride_c;
    const uint64_t pol_ef = ptx_l2_evict_first_policy();

    float a0 = 0.f;
    float a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;

    auto step_b = [&](int idx, uint4 bv) {
        const float2 w0 = ptx_u32_to_bf16x2_f32(bv.x);
        const float2 w1 = ptx_u32_to_bf16x2_f32(bv.y);
        const float2 w2 = ptx_u32_to_bf16x2_f32(bv.z);
        const float2 w3 = ptx_u32_to_bf16x2_f32(bv.w);
        a0 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 0 * k8 + idx));
        if constexpr (MT > 1) a1 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 1 * k8 + idx));
        if constexpr (MT > 2) a2 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 2 * k8 + idx));
        if constexpr (MT > 3) a3 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 3 * k8 + idx));
        if constexpr (MT > 4) a4 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 4 * k8 + idx));
        if constexpr (MT > 5) a5 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 5 * k8 + idx));
        if constexpr (MT > 6) a6 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 6 * k8 + idx));
        if constexpr (MT > 7) a7 += dot8_unpacked_w_u4(w0, w1, w2, w3, __ldg(a_u4 + 7 * k8 + idx));
    };

    // 2-ahead GDDR7 pipelining (for W_UV K=512 -> k8=64 -> issues BOTH loads simultaneously!)
    int i = lane;
    for (; i + 32 < k8; i += 64) {
        const uint4 bv0 = ptx_ld_nc_u4_pol(b_u4 + i, pol_ef);
        const uint4 bv1 = ptx_ld_nc_u4_pol(b_u4 + i + 32, pol_ef);
        step_b(i, bv0);
        step_b(i + 32, bv1);
    }
    if (i < k8) {
        step_b(i, ptx_ld_nc_u4_pol(b_u4 + i, pol_ef));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        if constexpr (MT > 1) a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        if constexpr (MT > 2) a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        if constexpr (MT > 3) a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
        if constexpr (MT > 4) a4 += __shfl_down_sync(0xFFFFFFFFu, a4, off);
        if constexpr (MT > 5) a5 += __shfl_down_sync(0xFFFFFFFFu, a5, off);
        if constexpr (MT > 6) a6 += __shfl_down_sync(0xFFFFFFFFu, a6, off);
        if constexpr (MT > 7) a7 += __shfl_down_sync(0xFFFFFFFFu, a7, off);
    }
    if (lane == 0) {
        c_b[0 * N + row] = __float2bfloat16(a0);
        if constexpr (MT > 1) c_b[1 * N + row] = __float2bfloat16(a1);
        if constexpr (MT > 2) c_b[2 * N + row] = __float2bfloat16(a2);
        if constexpr (MT > 3) c_b[3 * N + row] = __float2bfloat16(a3);
        if constexpr (MT > 4) c_b[4 * N + row] = __float2bfloat16(a4);
        if constexpr (MT > 5) c_b[5 * N + row] = __float2bfloat16(a5);
        if constexpr (MT > 6) c_b[6 * N + row] = __float2bfloat16(a6);
        if constexpr (MT > 7) c_b[7 * N + row] = __float2bfloat16(a7);
    }
}

// Small-M BF16 BMM (trans_b=false, e.g. q_nope [H, MT, 192] @ W_UK [H, 192, 512]):
// 32 threads/CTA (1 warp) x 2 adjacent cols/thread = 128B full coalesced cache-line load per warp!
// Halves LDG & smA traffic vs scalar BF16, 256 CTAs (SWA) / 128 CTAs (Sparse/DFly), 0-ULP invariant!
template <int MT>
__global__ __launch_bounds__(32, 8)
void hy_bf16_bmm_nt_mt_u32_kernel(
    const __nv_bfloat16* __restrict__ A, int64_t stride_a,
    const __nv_bfloat16* __restrict__ B, int64_t stride_b,
    __nv_bfloat16* __restrict__ C,       int64_t stride_c,
    int batch, int N, int K
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..31
    const int col2 = static_cast<int>(blockIdx.x) * 32 + tid;
    const int b    = static_cast<int>(blockIdx.y);
    if (b >= batch) return;

    __shared__ float smA[MT * 256];
    const __nv_bfloat16* a_b = A + static_cast<size_t>(b) * stride_a;
    const int total_a = MT * K;
    for (int i = tid; i < total_a; i += 32) {
        smA[i] = __bfloat162float(__ldg(a_b + i));
    }
    __syncwarp();

    const int n2 = N >> 1;
    if (col2 >= n2) return;

    const uint32_t* b_u32 = reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(b) * stride_b) + col2;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f, b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
    (void)b1; (void)b2; (void)b3; (void)b4; (void)b5; (void)b6; (void)b7;

    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        const float2 bv = ptx_u32_to_bf16x2_f32(__ldg(b_u32 + static_cast<size_t>(k) * n2));
        const float x0 = smA[0 * K + k]; a0 = fmaf(x0, bv.x, a0); b0 = fmaf(x0, bv.y, b0);
        if constexpr (MT > 1) { const float x1 = smA[1 * K + k]; a1 = fmaf(x1, bv.x, a1); b1 = fmaf(x1, bv.y, b1); }
        if constexpr (MT > 2) { const float x2 = smA[2 * K + k]; a2 = fmaf(x2, bv.x, a2); b2 = fmaf(x2, bv.y, b2); }
        if constexpr (MT > 3) { const float x3 = smA[3 * K + k]; a3 = fmaf(x3, bv.x, a3); b3 = fmaf(x3, bv.y, b3); }
        if constexpr (MT > 4) { const float x4 = smA[4 * K + k]; a4 = fmaf(x4, bv.x, a4); b4 = fmaf(x4, bv.y, b4); }
        if constexpr (MT > 5) { const float x5 = smA[5 * K + k]; a5 = fmaf(x5, bv.x, a5); b5 = fmaf(x5, bv.y, b5); }
        if constexpr (MT > 6) { const float x6 = smA[6 * K + k]; a6 = fmaf(x6, bv.x, a6); b6 = fmaf(x6, bv.y, b6); }
        if constexpr (MT > 7) { const float x7 = smA[7 * K + k]; a7 = fmaf(x7, bv.x, a7); b7 = fmaf(x7, bv.y, b7); }
    }
    uint32_t* c_u32 = reinterpret_cast<uint32_t*>(C + static_cast<size_t>(b) * stride_c);
    c_u32[0 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a0, b0);
    if constexpr (MT > 1) c_u32[1 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a1, b1);
    if constexpr (MT > 2) c_u32[2 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a2, b2);
    if constexpr (MT > 3) c_u32[3 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a3, b3);
    if constexpr (MT > 4) c_u32[4 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a4, b4);
    if constexpr (MT > 5) c_u32[5 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a5, b5);
    if constexpr (MT > 6) c_u32[6 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a6, b6);
    if constexpr (MT > 7) c_u32[7 * n2 + col2] = ptx_f32x2_to_bf16x2_u32(a7, b7);
}

// Generic odd-N fallback for Small-M BF16 BMM (trans_b=false)
template <int MT>
__global__ __launch_bounds__(64, 4)
void hy_bf16_bmm_nt_mt_kernel(
    const __nv_bfloat16* __restrict__ A, int64_t stride_a,
    const __nv_bfloat16* __restrict__ B, int64_t stride_b,
    __nv_bfloat16* __restrict__ C,       int64_t stride_c,
    int batch, int N, int K
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x) * 64 + tid;
    const int b   = static_cast<int>(blockIdx.y);
    if (b >= batch) return;

    __shared__ float smA[MT * 256];
    const __nv_bfloat16* a_b = A + static_cast<size_t>(b) * stride_a;
    const int total_a = MT * K;
    for (int i = tid; i < total_a; i += 64) {
        smA[i] = __bfloat162float(__ldg(a_b + i));
    }
    __syncthreads();
    if (col >= N) return;

    const __nv_bfloat16* b_col = B + static_cast<size_t>(b) * stride_b + col;
    float a0 = 0.f;
    float a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
    #pragma unroll 4
    for (int k = 0; k < K; ++k) {
        const float bv = __bfloat162float(__ldg(b_col + static_cast<size_t>(k) * N));
        a0 = fmaf(smA[0 * K + k], bv, a0);
        if constexpr (MT > 1) a1 = fmaf(smA[1 * K + k], bv, a1);
        if constexpr (MT > 2) a2 = fmaf(smA[2 * K + k], bv, a2);
        if constexpr (MT > 3) a3 = fmaf(smA[3 * K + k], bv, a3);
        if constexpr (MT > 4) a4 = fmaf(smA[4 * K + k], bv, a4);
        if constexpr (MT > 5) a5 = fmaf(smA[5 * K + k], bv, a5);
        if constexpr (MT > 6) a6 = fmaf(smA[6 * K + k], bv, a6);
        if constexpr (MT > 7) a7 = fmaf(smA[7 * K + k], bv, a7);
    }
    __nv_bfloat16* c_b = C + static_cast<size_t>(b) * stride_c;
    c_b[0 * N + col] = __float2bfloat16(a0);
    if constexpr (MT > 1) c_b[1 * N + col] = __float2bfloat16(a1);
    if constexpr (MT > 2) c_b[2 * N + col] = __float2bfloat16(a2);
    if constexpr (MT > 3) c_b[3 * N + col] = __float2bfloat16(a3);
    if constexpr (MT > 4) c_b[4 * N + col] = __float2bfloat16(a4);
    if constexpr (MT > 5) c_b[5 * N + col] = __float2bfloat16(a5);
    if constexpr (MT > 6) c_b[6 * N + col] = __float2bfloat16(a6);
    if constexpr (MT > 7) c_b[7 * N + col] = __float2bfloat16(a7);
}

int launch_prequant_fallback(
    const Nvfp4WeightView& W,
    const uint8_t* X_e2m1,
    const uint8_t* X_scale_swizzled,
    void* Y_bf16,
    int M,
    float beta,
    cudaStream_t s
) {
    if ((!W.scale_linear && !W.scale_swizzled) || !X_scale_swizzled) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const float alpha = W.weight_scale_2 * W.input_scale;
    const dim3 grid((W.N + 3) / 4, M, 1);
    hy_nvfp4_prequant_fallback_kernel<<<grid, 128, 0, s>>>(
        W.data_e2m1, W.scale_linear, W.scale_swizzled,
        X_e2m1, X_scale_swizzled,
        reinterpret_cast<__nv_bfloat16*>(Y_bf16),
        alpha, beta, M, W.N, W.K);
    return static_cast<int>(cudaGetLastError());
}

} // namespace

// ============================================================================
// 4. Public API Implementations
// ============================================================================
int quantize_bf16_to_nvfp4(
    const void* x_bf16,
    float input_scale,
    uint8_t* out_e2m1,
    uint8_t* out_scale_linear,
    uint8_t* out_scale_swizzled,
    int M,
    int K,
    cudaStream_t s
) {
    if (M <= 0 || K <= 0) return 0;
    if (!x_bf16 || !out_e2m1 || (K & 15) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int kb16 = K >> 4;
    if (out_scale_swizzled != nullptr) {
        // Zero padded 128x4 scale buffer so out-of-range rows/cols stay 0x00 (never NaN!)
        CUDA_CHECK_RET(cudaMemsetAsync(out_scale_swizzled, 0, nvfp4_swz_scale_bytes(M, kb16), s));
    }
    const float s_a_enc = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(kb16);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    hy_quant_bf16_to_nvfp4_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        s_a_enc, out_e2m1, out_scale_linear, out_scale_swizzled, M, K);
    return static_cast<int>(cudaGetLastError());
}

int swizzle_nvfp4_scales(
    const uint8_t* src_linear_sc,
    uint8_t* dst_swizzled_sc,
    int rows,
    int k_blocks_16,
    cudaStream_t s
) {
    if (rows <= 0 || k_blocks_16 <= 0) return 0;
    if (!src_linear_sc || !dst_swizzled_sc) return static_cast<int>(cudaErrorInvalidValue);
    const size_t total = nvfp4_swz_scale_bytes(rows, k_blocks_16);
    const int grid = static_cast<int>((total + 255ULL) / 256ULL);
    hy_swizzle_nvfp4_scales_kernel<<<grid, 256, 0, s>>>(src_linear_sc, dst_swizzled_sc, rows, k_blocks_16);
    return static_cast<int>(cudaGetLastError());
}

int cublaslt_nvfp4_gemm(
    CublasLtContext* ctx,
    const Nvfp4WeightView& W,
    const uint8_t* X_e2m1,
    const uint8_t* X_scale_swizzled,
    void* Y_bf16,
    int M,
    float beta,
    cudaStream_t s
) {
    if (M <= 0 || W.N <= 0 || W.K <= 0) return 0;
    if (!ctx || !W.data_e2m1 || !X_e2m1 || !Y_bf16) return static_cast<int>(cudaErrorInvalidValue);

    // Try native SM120 cuBLASLt VEC16_UE4M3 block-scaled NVFP4 Tensor Core GEMM
    if (W.scale_swizzled != nullptr && X_scale_swizzled != nullptr &&
        (W.N & 127) == 0 && (W.K & 63) == 0) {
        size_t slice_bytes = 0;
        void* ws_slice = ctx->next_ws_slice(&slice_bytes);
        cublasLtMatmulDesc_t desc = ctx->get_immutable_desc(
            s, kLtNvfp4Bf16, CUBLAS_OP_T, CUBLAS_OP_N, W.scale_swizzled, X_scale_swizzled);
        if (desc != nullptr) {
            const PlanEntry* plan = ctx->get_or_create_plan(
                s, kLtNvfp4Bf16, M, W.N, W.K, CUBLAS_OP_T, CUBLAS_OP_N, desc, slice_bytes);
            if (plan != nullptr && plan->ws_needed <= slice_bytes) {
                const float alpha = W.weight_scale_2 * W.input_scale;
                cublasStatus_t st = cublasLtMatmul(
                    ctx->handle, desc,
                    &alpha,
                    W.data_e2m1, plan->lA,
                    X_e2m1,      plan->lB,
                    &beta,
                    Y_bf16,      plan->lC,
                    Y_bf16,      plan->lC,
                    &plan->algo,
                    ws_slice, slice_bytes, s);
                if (st == CUBLAS_STATUS_SUCCESS) return 0;
            }
        }
    }

    // Exact bit-compatible W4A4 fallback (never OOB, handles arbitrary unaligned M on CUDA 12.8/13.0!)
    return launch_prequant_fallback(W, X_e2m1, X_scale_swizzled, Y_bf16, M, beta, s);
}

int cublaslt_bf16_gemm(
    CublasLtContext* ctx,
    const void* W_bf16,
    const void* X_bf16,
    void* Y_out,
    int M,
    int N,
    int K,
    bool out_fp32,
    float beta,
    cudaStream_t s
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!ctx || !W_bf16 || !X_bf16 || !Y_out) return static_cast<int>(cudaErrorInvalidValue);

    // Phase 2A SM120 fast-path for M <= 8 (zero cuBLASLt launch overhead, 0-ULP M=1..8 invariant!)
    if (M <= 8 && (K & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_bf16) | reinterpret_cast<uintptr_t>(X_bf16)) & 15ULL) == 0ULL) {
        if (out_fp32) {
            return launch_bf16_gemv_smallm<true>(
                reinterpret_cast<const __nv_bfloat16*>(W_bf16),
                reinterpret_cast<const __nv_bfloat16*>(X_bf16), Y_out, M, N, K, beta, s);
        }
        return launch_bf16_gemv_smallm<false>(
            reinterpret_cast<const __nv_bfloat16*>(W_bf16),
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), Y_out, M, N, K, beta, s);
    }

    const int kind = out_fp32 ? kLtBf16F32 : kLtBf16Bf16;
    size_t slice_bytes = 0;
    void* ws_slice = ctx->next_ws_slice(&slice_bytes);
    cublasLtMatmulDesc_t desc = ctx->get_immutable_desc(s, kind, CUBLAS_OP_T, CUBLAS_OP_N, nullptr, nullptr);
    if (!desc) return -1;
    const PlanEntry* plan = ctx->get_or_create_plan(
        s, kind, M, N, K, CUBLAS_OP_T, CUBLAS_OP_N, desc, slice_bytes);
    if (!plan) return -2;
    const float alpha = 1.0f;
    CUBLAS_CHECK_RET(cublasLtMatmul(
        ctx->handle, desc,
        &alpha,
        W_bf16, plan->lA,
        X_bf16, plan->lB,
        &beta,
        Y_out,  plan->lC,
        Y_out,  plan->lC,
        &plan->algo,
        ws_slice, slice_bytes, s));
    return 0;
}

int cublaslt_fp32_gemm(
    CublasLtContext* ctx,
    const float* W_f32,
    const void* X_in,
    float* Y_f32,
    int M,
    int N,
    int K,
    bool x_is_bf16,
    float beta,
    cudaStream_t s
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!ctx || !W_f32 || !X_in || !Y_f32) return static_cast<int>(cudaErrorInvalidValue);

    // Phase 2A SM120 fast-path for M <= 8 FP32 router / FP32 lm_head with BF16 input
    // (0 temp allocation, 0 BF16->FP32 launch, adaptive warps, 0-ULP M=1..8 invariant!)
    if (x_is_bf16 && M <= 8 && (K & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(W_f32) & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(X_in) & 7ULL) == 0ULL) {
        const int warps = (N <= 768) ? 1 : ((N <= 1536) ? 2 : 4);
        const int threads = warps * 32;
        const int gx = (N + warps - 1) / warps;
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(X_in);
        switch (M) {
            case 1: hy_fp32w_bf16x_gemv_mt_kernel<1><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 2: hy_fp32w_bf16x_gemv_mt_kernel<2><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 3: hy_fp32w_bf16x_gemv_mt_kernel<3><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 4: hy_fp32w_bf16x_gemv_mt_kernel<4><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 5: hy_fp32w_bf16x_gemv_mt_kernel<5><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 6: hy_fp32w_bf16x_gemv_mt_kernel<6><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            case 7: hy_fp32w_bf16x_gemv_mt_kernel<7><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
            default: hy_fp32w_bf16x_gemv_mt_kernel<8><<<gx, threads, 0, s>>>(W_f32, xb, Y_f32, N, K, beta); break;
        }
        return static_cast<int>(cudaGetLastError());
    }

    const float* X_f32_ptr = reinterpret_cast<const float*>(X_in);
    if (x_is_bf16) {
        const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
        if (need > ctx->d_f32_tmp_elems) {
            if (ctx->d_f32_tmp) cudaFree(ctx->d_f32_tmp);
            CUDA_CHECK_RET(cudaMalloc(&ctx->d_f32_tmp, need * sizeof(float)));
            ctx->d_f32_tmp_elems = need;
        }
        const int grid = static_cast<int>((need + 255ULL) / 256ULL);
        hy_bf16_to_f32_kernel<<<grid, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_in), ctx->d_f32_tmp, need);
        X_f32_ptr = ctx->d_f32_tmp;
    }

    size_t slice_bytes = 0;
    void* ws_slice = ctx->next_ws_slice(&slice_bytes);
    cublasLtMatmulDesc_t desc = ctx->get_immutable_desc(s, kLtF32F32, CUBLAS_OP_T, CUBLAS_OP_N, nullptr, nullptr);
    if (!desc) return -1;
    const PlanEntry* plan = ctx->get_or_create_plan(
        s, kLtF32F32, M, N, K, CUBLAS_OP_T, CUBLAS_OP_N, desc, slice_bytes);
    if (!plan) return -2;
    const float alpha = 1.0f;
    CUBLAS_CHECK_RET(cublasLtMatmul(
        ctx->handle, desc,
        &alpha,
        W_f32,     plan->lA,
        X_f32_ptr, plan->lB,
        &beta,
        Y_f32,     plan->lC,
        Y_f32,     plan->lC,
        &plan->algo,
        ws_slice, slice_bytes, s));
    return 0;
}

int cublaslt_bf16_bmm(
    CublasLtContext* ctx,
    const void* A_bf16, int64_t stride_a,
    const void* B_bf16, int64_t stride_b,
    void* C_bf16,       int64_t stride_c,
    int batch, int M, int N, int K,
    bool trans_b,
    cudaStream_t s
) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return 0;
    if (!ctx || !A_bf16 || !B_bf16 || !C_bf16) return static_cast<int>(cudaErrorInvalidValue);

    // Phase 2A SM120 fast-path for M <= 8 MLA absorption BMMs (0-ULP M=1..8 invariant!)
    if (M <= 8) {
        const auto* ab = reinterpret_cast<const __nv_bfloat16*>(A_bf16);
        const auto* bb = reinterpret_cast<const __nv_bfloat16*>(B_bf16);
        auto*       cb = reinterpret_cast<__nv_bfloat16*>(C_bf16);
        if (trans_b && (K & 7) == 0 && (stride_a & 7) == 0 && (stride_b & 7) == 0 &&
            ((reinterpret_cast<uintptr_t>(A_bf16) | reinterpret_cast<uintptr_t>(B_bf16)) & 15ULL) == 0ULL) {
            const dim3 grid((N + 3) / 4, batch, 1);
            switch (M) {
                case 1: hy_bf16_bmm_tt_mt_kernel<1><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 2: hy_bf16_bmm_tt_mt_kernel<2><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 3: hy_bf16_bmm_tt_mt_kernel<3><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 4: hy_bf16_bmm_tt_mt_kernel<4><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 5: hy_bf16_bmm_tt_mt_kernel<5><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 6: hy_bf16_bmm_tt_mt_kernel<6><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 7: hy_bf16_bmm_tt_mt_kernel<7><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                default: hy_bf16_bmm_tt_mt_kernel<8><<<grid, 128, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
            }
            return static_cast<int>(cudaGetLastError());
        }
        if (!trans_b && K <= 256) {
            if ((N & 1) == 0 && (stride_b & 1) == 0 && (stride_c & 1) == 0 &&
                ((reinterpret_cast<uintptr_t>(B_bf16) | reinterpret_cast<uintptr_t>(C_bf16)) & 3ULL) == 0ULL) {
                const dim3 grid((N + 63) / 64, batch, 1);
                switch (M) {
                    case 1: hy_bf16_bmm_nt_mt_u32_kernel<1><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 2: hy_bf16_bmm_nt_mt_u32_kernel<2><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 3: hy_bf16_bmm_nt_mt_u32_kernel<3><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 4: hy_bf16_bmm_nt_mt_u32_kernel<4><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 5: hy_bf16_bmm_nt_mt_u32_kernel<5><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 6: hy_bf16_bmm_nt_mt_u32_kernel<6><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    case 7: hy_bf16_bmm_nt_mt_u32_kernel<7><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                    default: hy_bf16_bmm_nt_mt_u32_kernel<8><<<grid, 32, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                }
                return static_cast<int>(cudaGetLastError());
            }
            const dim3 grid((N + 63) / 64, batch, 1);
            switch (M) {
                case 1: hy_bf16_bmm_nt_mt_kernel<1><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 2: hy_bf16_bmm_nt_mt_kernel<2><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 3: hy_bf16_bmm_nt_mt_kernel<3><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 4: hy_bf16_bmm_nt_mt_kernel<4><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 5: hy_bf16_bmm_nt_mt_kernel<5><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 6: hy_bf16_bmm_nt_mt_kernel<6><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                case 7: hy_bf16_bmm_nt_mt_kernel<7><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
                default: hy_bf16_bmm_nt_mt_kernel<8><<<grid, 64, 0, s>>>(ab, stride_a, bb, stride_b, cb, stride_c, batch, N, K); break;
            }
            return static_cast<int>(cudaGetLastError());
        }
    }

    // Row-major C[b, M, N] = A[b, M, K] * op(B[b])
    // In column-major: C_col[N, M] = opA(B_col) * A_col[K, M]
    //   - If trans_b == true : B is row-major [N, K] -> col-major [K, N] -> opA = OP_T
    //   - If trans_b == false: B is row-major [K, N] -> col-major [N, K] -> opA = OP_N
    const cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t opB = CUBLAS_OP_N;

    size_t slice_bytes = 0;
    void* ws_slice = ctx->next_ws_slice(&slice_bytes);
    cublasLtMatmulDesc_t desc = ctx->get_immutable_desc(s, kLtBf16Bmm, opA, opB, nullptr, nullptr);
    if (!desc) return -1;
    const PlanEntry* plan = ctx->get_or_create_plan(
        s, kLtBf16Bmm, M, N, K, opA, opB, desc, slice_bytes, batch, stride_b, stride_a, stride_c);
    if (!plan) return -2;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK_RET(cublasLtMatmul(
        ctx->handle, desc,
        &alpha,
        B_bf16, plan->lA,
        A_bf16, plan->lB,
        &beta,
        C_bf16, plan->lC,
        C_bf16, plan->lC,
        &plan->algo,
        ws_slice, slice_bytes, s));
    return 0;
}

// ============================================================================
// 5. Phase 1 LatentMoE Routed Experts Forward (512 Experts, Top-16, Clamped 10.0)
// ============================================================================
int moe_nvfp4_routed_forward(
    CublasLtContext* lt,
    const void* X_lat_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const Nvfp4WeightView* exp_gate,
    const Nvfp4WeightView* exp_up,
    const Nvfp4WeightView* exp_down,
    void* Y_lat_bf16,
    void* scratch,
    int M,
    cudaStream_t s
) {
    if (M <= 0) return 0;
    if (!lt || !X_lat_bf16 || !topk_ids || !topk_weights ||
        !exp_gate || !exp_up || !exp_down || !Y_lat_bf16 || !scratch) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int N_local = exp_gate[0].N; // 768 under TP=2

    // Fast zero-host-sync, 100% deterministic, CUDA-Graph-safe path for M <= 32 (decode + Phase 1 oracle!)
    if (M <= 32) {
        DeviceExpertDesc* d_tbl = lt->get_or_upload_moe_table(exp_gate, exp_up, exp_down);
        if (!d_tbl) return static_cast<int>(cudaErrorMemoryAllocation);

        __nv_bfloat16* d_mid = reinterpret_cast<__nv_bfloat16*>(scratch); // [M * 16, N_local]
        const dim3 g13((N_local + 3) / 4, M * kMoeTopK, 1);
        hy_moe_w13_clamped_smallm_kernel<<<g13, 128, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_lat_bf16),
            topk_ids, d_tbl, d_mid, M, N_local);
        CUDA_CHECK_RET(cudaGetLastError());

        const dim3 g2((kMoeLatentSize + 3) / 4, M, 1);
        hy_moe_w2_accum_smallm_kernel<<<g2, 128, 0, s>>>(
            d_mid, topk_ids, topk_weights, d_tbl,
            reinterpret_cast<__nv_bfloat16*>(Y_lat_bf16), M, N_local);
        return static_cast<int>(cudaGetLastError());
    }

    // Active-expert grouped dispatch for M > 32 (Phase 1 prefill; replaced by PTX mxf4nvf4 CSR in Phase 2)
    const int total_routes = M * kMoeTopK;
    std::vector<int32_t> h_ids(total_routes);
    std::vector<float>   h_wts(total_routes);
    CUDA_CHECK_RET(cudaMemcpyAsync(h_ids.data(), topk_ids, total_routes * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK_RET(cudaMemcpyAsync(h_wts.data(), topk_weights, total_routes * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK_RET(cudaStreamSynchronize(s));

    std::vector<std::vector<int32_t>> exp_toks(kMoeNumExperts);
    std::vector<std::vector<float>>   exp_wts(kMoeNumExperts);
    int max_cnt = 0;
    for (int r = 0; r < total_routes; ++r) {
        const int eid = h_ids[r];
        if (eid >= 0 && eid < kMoeNumExperts) {
            exp_toks[eid].push_back(r / kMoeTopK);
            exp_wts[eid].push_back(h_wts[r]);
            if (static_cast<int>(exp_toks[eid].size()) > max_cnt) {
                max_cnt = static_cast<int>(exp_toks[eid].size());
            }
        }
    }

    if (max_cnt == 0) {
        CUDA_CHECK_RET(cudaMemsetAsync(Y_lat_bf16, 0, static_cast<size_t>(M) * kMoeLatentSize * 2ULL, s));
        return 0;
    }

    // Partition scratch (>= 64 MiB):
    //   Put d_swz FIRST at offset 0 so its GPU address stays CONSTANT across varying M / max_cnt
    //   (zero cuBLASLt desc_cache churn!).
    uint8_t* ptr = reinterpret_cast<uint8_t*>(scratch);
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr;
        ptr += align_up(bytes, 256);
        return p;
    };

    uint8_t*       d_swz     = take(nvfp4_swz_scale_bytes(max_cnt, kMoeLatentSize / 16));
    uint8_t*       d_fp4     = take(static_cast<size_t>(max_cnt) * (kMoeLatentSize / 2));
    float*         d_y_f32   = reinterpret_cast<float*>(take(static_cast<size_t>(M) * kMoeLatentSize * sizeof(float)));
    int32_t*       d_tok_ids = reinterpret_cast<int32_t*>(take(max_cnt * sizeof(int32_t)));
    float*         d_tok_wts = reinterpret_cast<float*>(take(max_cnt * sizeof(float)));
    __nv_bfloat16* d_x_gath  = reinterpret_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_cnt) * kMoeLatentSize * 2ULL));
    __nv_bfloat16* d_gate    = reinterpret_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_cnt) * N_local * 2ULL));
    __nv_bfloat16* d_up      = reinterpret_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_cnt) * N_local * 2ULL));
    __nv_bfloat16* d_act     = reinterpret_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_cnt) * N_local * 2ULL));
    __nv_bfloat16* d_out     = reinterpret_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_cnt) * kMoeLatentSize * 2ULL));

    CUDA_CHECK_RET(cudaMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * kMoeLatentSize * sizeof(float), s));

    for (int e = 0; e < kMoeNumExperts; ++e) {
        const int cnt = static_cast<int>(exp_toks[e].size());
        if (cnt == 0) continue;

        CUDA_CHECK_RET(cudaMemcpyAsync(d_tok_ids, exp_toks[e].data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CUDA_CHECK_RET(cudaMemcpyAsync(d_tok_wts, exp_wts[e].data(), cnt * sizeof(float), cudaMemcpyHostToDevice, s));

        const dim3 g_gath((kMoeLatentSize + 255) / 256, cnt, 1);
        hy_gather_rows_bf16_kernel<<<g_gath, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_lat_bf16), d_tok_ids, d_x_gath, cnt, kMoeLatentSize);

        // Quantize gathered rows ONCE for both gate & up (all 512 experts share w13_input_scale!)
        int rc = quantize_bf16_to_nvfp4(d_x_gath, exp_gate[e].input_scale, d_fp4, nullptr, d_swz, cnt, kMoeLatentSize, s);
        if (rc != 0) return rc;
        if (cnt <= 8) {
            rc = launch_prequant_fallback(exp_gate[e], d_fp4, d_swz, d_gate, cnt, 0.0f, s);
            if (rc != 0) return rc;
            rc = launch_prequant_fallback(exp_up[e], d_fp4, d_swz, d_up, cnt, 0.0f, s);
            if (rc != 0) return rc;
        } else {
            rc = cublaslt_nvfp4_gemm(lt, exp_gate[e], d_fp4, d_swz, d_gate, cnt, 0.0f, s);
            if (rc != 0) return rc;
            rc = cublaslt_nvfp4_gemm(lt, exp_up[e], d_fp4, d_swz, d_up, cnt, 0.0f, s);
            if (rc != 0) return rc;
        }

        const size_t act_elems = static_cast<size_t>(cnt) * static_cast<size_t>(N_local);
        hy_moe_clamped_swiglu_internal_kernel<<<static_cast<int>((act_elems + 255ULL) / 256ULL), 256, 0, s>>>(
            d_gate, d_up, d_act, act_elems, kMoeSwigluLimit);

        rc = quantize_bf16_to_nvfp4(d_act, exp_down[e].input_scale, d_fp4, nullptr, d_swz, cnt, N_local, s);
        if (rc != 0) return rc;
        if (cnt <= 8) {
            rc = launch_prequant_fallback(exp_down[e], d_fp4, d_swz, d_out, cnt, 0.0f, s);
        } else {
            rc = cublaslt_nvfp4_gemm(lt, exp_down[e], d_fp4, d_swz, d_out, cnt, 0.0f, s);
        }
        if (rc != 0) return rc;

        hy_scatter_wadd_bf16_to_f32_kernel<<<g_gath, 256, 0, s>>>(
            d_out, d_tok_ids, d_tok_wts, d_y_f32, cnt, kMoeLatentSize);
    }

    const size_t total_out = static_cast<size_t>(M) * kMoeLatentSize;
    hy_f32_to_bf16_kernel<<<static_cast<int>((total_out + 255ULL) / 256ULL), 256, 0, s>>>(
        d_y_f32, reinterpret_cast<__nv_bfloat16*>(Y_lat_bf16), total_out);
    return static_cast<int>(cudaGetLastError());
}

} // namespace hy41
