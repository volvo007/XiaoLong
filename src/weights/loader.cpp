// ============================================================================
// Multi-Threaded Safetensors -> Per-GPU ModelWeights Loader (TP=2, SP2 & DFly)
//   - Strict tensor name, dtype & shape validation across all 42 layers (+91 DFly)
//   - Load-time 128x4 NVFP4 scale swizzle (keeps BOTH linear + swizzled scales)
//   - Exact Layer-0 Dense MLP vllm_l0_max_ws2 parity toggle (SPEC.md §2.3)
//   - Phase 2 Dual-Mode SP2 Replicated Dense (LayerWeights::sp2) with zero-copy
//     aliasing of ColParallel TP2 decode halves (~4.9 GiB/GPU VRAM saved!)
//   - Phase 2 DFly2.1 5-layer drafter loader (all 91 model.dfly_layers.* tensors,
//     FP32-upcast learnable_sink & slot_scale[7], TP2-sharded attn/MLP/LC)
//   - Bulk pinned-host staging + multi-threaded CPU packing (~2-3 s/GPU upload)
// ============================================================================

#include "hy41/engine.h"
#include "../core/sys_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace hy41 {

namespace {

constexpr size_t kWeightAlign   = 256;
constexpr size_t kStageBufBytes = 64ULL << 20; // 64 MiB reusable pinned staging buffer
constexpr int    kPackThreads   = 8;

inline size_t add_al(size_t cur, size_t bytes) {
    return align_up(cur, kWeightAlign) + bytes;
}

inline size_t swizzled_scale_bytes(int rows, int k_blocks_16) {
    size_t rt = static_cast<size_t>((rows + 127) / 128);
    size_t kt = static_cast<size_t>((k_blocks_16 + 3) / 4);
    return rt * kt * 512ULL;
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::U8:      return "U8";
        case DType::I32:     return "I32";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::BF16:    return "BF16";
        case DType::F16:     return "F16";
        case DType::F32:     return "F32";
        default:             return "Unknown";
    }
}

std::string shape_str(const std::vector<int64_t>& sh) {
    std::string s = "[";
    for (size_t i = 0; i < sh.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(sh[i]);
    }
    s += "]";
    return s;
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Exact IEEE-754 round-to-nearest-ties-to-even FP32 -> BF16
inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

const TensorMeta* require_tensor(const WeightStore& store,
                                 const std::string& name,
                                 DType exp_dtype,
                                 const std::vector<int64_t>& exp_shape) {
    const TensorMeta* m = store.find(name);
    if (!m) {
        log_error("[loader] MISSING required tensor '%s' (expected %s %s)",
                  name.c_str(), dtype_name(exp_dtype), shape_str(exp_shape).c_str());
        return nullptr;
    }
    if (m->dtype != exp_dtype) {
        log_error("[loader] DTYPE MISMATCH on '%s': got %s, expected %s",
                  name.c_str(), dtype_name(m->dtype), dtype_name(exp_dtype));
        return nullptr;
    }
    if (m->shape != exp_shape) {
        log_error("[loader] SHAPE MISMATCH on '%s': got %s, expected %s",
                  name.c_str(), shape_str(m->shape).c_str(), shape_str(exp_shape).c_str());
        return nullptr;
    }
    return m;
}

bool read_scalar_f32(const WeightStore& store, const std::string& name, float* out) {
    const TensorMeta* m = store.find(name);
    if (!m) {
        log_error("[loader] MISSING scalar tensor '%s'", name.c_str());
        return false;
    }
    if (m->dtype != DType::F32 || m->nbytes != sizeof(float) ||
        !(m->shape.empty() || (m->shape.size() == 1 && m->shape[0] == 1))) {
        log_error("[loader] BAD SCALAR '%s': dtype=%s shape=%s nbytes=%llu",
                  name.c_str(), dtype_name(m->dtype), shape_str(m->shape).c_str(),
                  static_cast<unsigned long long>(m->nbytes));
        return false;
    }
    const void* p = store.data_ptr(*m);
    if (!p) {
        log_error("[loader] NULL data_ptr for '%s'", name.c_str());
        return false;
    }
    std::memcpy(out, p, sizeof(float));
    return true;
}

// Reusable pinned host staging buffer with deterministic RAII cleanup
struct PinnedStage {
    uint8_t* ptr    = nullptr;
    size_t   cap    = 0;
    bool     pinned = false;

    int init(size_t bytes) {
        cap = bytes;
        void* raw = nullptr;
        if (cudaMallocHost(&raw, bytes) == cudaSuccess) {
            ptr = static_cast<uint8_t*>(raw);
            pinned = true;
            return 0;
        }
        ptr = static_cast<uint8_t*>(std::malloc(bytes));
        pinned = false;
        return ptr ? 0 : -1;
    }

    ~PinnedStage() {
        if (ptr) {
            if (pinned) (void)cudaFreeHost(ptr);
            else std::free(ptr);
            ptr = nullptr;
        }
    }
};

// Streaming upload from mmap'd host memory through pinned staging buffer
int upload_contiguous(void* d_dst, const void* h_src, size_t nbytes,
                      PinnedStage& stage, cudaStream_t stream) {
    if (nbytes == 0) return 0;
    const uint8_t* src = static_cast<const uint8_t*>(h_src);
    uint8_t* dst = static_cast<uint8_t*>(d_dst);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min(nbytes - done, stage.cap);
        std::memcpy(stage.ptr, src + done, chunk);
        CUDA_CHECK_RET(cudaMemcpyAsync(dst + done, stage.ptr, chunk,
                                       cudaMemcpyHostToDevice, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
        done += chunk;
    }
    return 0;
}

// Row-strided column-slice upload (for RowParallel matrices: o_proj, down_proj, engram proj)
int upload_col_slice_2d(void* d_dst, const void* h_src,
                        size_t rows, size_t full_row_bytes,
                        size_t col_byte_off, size_t local_row_bytes,
                        PinnedStage& stage, cudaStream_t stream) {
    if (rows == 0 || local_row_bytes == 0) return 0;
    if (col_byte_off == 0 && local_row_bytes == full_row_bytes) {
        return upload_contiguous(d_dst, h_src, rows * local_row_bytes, stage, stream);
    }

    const uint8_t* src = static_cast<const uint8_t*>(h_src);
    uint8_t* dst = static_cast<uint8_t*>(d_dst);
    const size_t rows_per_batch = std::max<size_t>(1, stage.cap / local_row_bytes);

    size_t r0 = 0;
    while (r0 < rows) {
        const size_t rc = std::min(rows - r0, rows_per_batch);
        for (size_t i = 0; i < rc; ++i) {
            std::memcpy(stage.ptr + i * local_row_bytes,
                        src + (r0 + i) * full_row_bytes + col_byte_off,
                        local_row_bytes);
        }
        const size_t chunk_bytes = rc * local_row_bytes;
        CUDA_CHECK_RET(cudaMemcpyAsync(dst + r0 * local_row_bytes, stage.ptr, chunk_bytes,
                                       cudaMemcpyHostToDevice, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
        r0 += rc;
    }
    return 0;
}

// Upload a single full replicated tensor with strict dtype & shape check
int load_rep_tensor(const WeightStore& store, DeviceArena& arena,
                    const std::string& name, DType dtype,
                    const std::vector<int64_t>& shape,
                    void** out_dev_ptr, PinnedStage& stage, cudaStream_t stream) {
    const TensorMeta* m = require_tensor(store, name, dtype, shape);
    if (!m) return -1;
    const void* src = store.data_ptr(*m);
    if (!src) {
        log_error("[loader] null mmap pointer for '%s'", name.c_str());
        return -1;
    }
    void* dst = arena.alloc(m->nbytes, kWeightAlign);
    if (!dst) return -2;
    int rc = upload_contiguous(dst, src, m->nbytes, stage, stream);
    if (rc != 0) return rc;
    *out_dev_ptr = dst;
    return 0;
}

// Upload a row-sliced (ColParallel) 2D tensor: slices rows [row_beg .. row_beg + row_cnt)
int load_row_slice_2d(const WeightStore& store, DeviceArena& arena,
                      const std::string& name, DType dtype,
                      int64_t full_rows, int64_t cols, size_t elem_bytes,
                      int64_t row_beg, int64_t row_cnt,
                      void** out_dev_ptr, PinnedStage& stage, cudaStream_t stream) {
    const TensorMeta* m = require_tensor(store, name, dtype, {full_rows, cols});
    if (!m) return -1;
    const uint8_t* src = static_cast<const uint8_t*>(store.data_ptr(*m));
    if (!src) return -1;

    const size_t row_bytes = static_cast<size_t>(cols) * elem_bytes;
    const size_t slice_bytes = static_cast<size_t>(row_cnt) * row_bytes;
    void* dst = arena.alloc(slice_bytes, kWeightAlign);
    if (!dst) return -2;
    int rc = upload_contiguous(dst, src + static_cast<size_t>(row_beg) * row_bytes,
                               slice_bytes, stage, stream);
    if (rc != 0) return rc;
    *out_dev_ptr = dst;
    return 0;
}

// Upload kv_b_proj + contiguous w_uk [h_cnt, 192, 512] + contiguous w_uv [h_cnt, 256, 512]
int load_kv_b_and_split(const WeightStore& store, DeviceArena& arena,
                        const std::string& name, int h_full, int h_beg, int h_cnt,
                        void** out_kvb, void** out_uk, void** out_uv,
                        PinnedStage& stage, cudaStream_t stream) {
    const TensorMeta* m_kvb = require_tensor(store, name, DType::BF16,
                                             {h_full * 448LL, kKvLoraRank});
    if (!m_kvb) return -1;
    const uint8_t* h_kvb_all = static_cast<const uint8_t*>(store.data_ptr(*m_kvb));
    if (!h_kvb_all) return -1;

    const size_t row_bytes  = static_cast<size_t>(kKvLoraRank) * 2ULL; // 1024 B
    const size_t head_bytes = 448ULL * row_bytes;
    const size_t uk_h_bytes = 192ULL * row_bytes;
    const size_t uv_h_bytes = 256ULL * row_bytes;

    const size_t kvb_bytes = static_cast<size_t>(h_cnt) * head_bytes;
    const size_t uk_bytes  = static_cast<size_t>(h_cnt) * uk_h_bytes;
    const size_t uv_bytes  = static_cast<size_t>(h_cnt) * uv_h_bytes;

    void* d_kvb = arena.alloc(kvb_bytes, kWeightAlign);
    void* d_uk  = arena.alloc(uk_bytes,  kWeightAlign);
    void* d_uv  = arena.alloc(uv_bytes,  kWeightAlign);
    if (!d_kvb || !d_uk || !d_uv) return -2;

    const uint8_t* h_kvb_loc = h_kvb_all + static_cast<size_t>(h_beg) * head_bytes;
    if (upload_contiguous(d_kvb, h_kvb_loc, kvb_bytes, stage, stream) != 0) return -3;

    // Pack contiguous w_uk [h_cnt, 192, 512] (max 64 * 192 * 1024 = 12 MiB << 64 MiB)
    for (int h = 0; h < h_cnt; ++h) {
        std::memcpy(stage.ptr + static_cast<size_t>(h) * uk_h_bytes,
                    h_kvb_loc + static_cast<size_t>(h) * head_bytes,
                    uk_h_bytes);
    }
    CUDA_CHECK_RET(cudaMemcpyAsync(d_uk, stage.ptr, uk_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK_RET(cudaStreamSynchronize(stream));

    // Pack contiguous w_uv [h_cnt, 256, 512] (max 64 * 256 * 1024 = 16 MiB << 64 MiB)
    for (int h = 0; h < h_cnt; ++h) {
        std::memcpy(stage.ptr + static_cast<size_t>(h) * uv_h_bytes,
                    h_kvb_loc + static_cast<size_t>(h) * head_bytes + uk_h_bytes,
                    uv_h_bytes);
    }
    CUDA_CHECK_RET(cudaMemcpyAsync(d_uv, stage.ptr, uv_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK_RET(cudaStreamSynchronize(stream));

    *out_kvb = d_kvb;
    *out_uk  = d_uk;
    *out_uv  = d_uv;
    return 0;
}

// Create a zero-copy TP2 row-sliced view from a full ColParallel Nvfp4WeightView
// (requires local_N % 128 == 0 so 128x4 swizzled row-tiles slice cleanly on tile boundary!)
Nvfp4WeightView slice_nvfp4_colparallel_view(const Nvfp4WeightView& full, int rank, int tp) {
    Nvfp4WeightView v = full;
    if (tp <= 1) return v;
    const int local_N = full.N / tp;
    const int n_beg   = rank * local_N;
    v.N              = local_N;
    v.K              = full.K;
    v.data_e2m1      = full.data_e2m1      + static_cast<size_t>(n_beg) * static_cast<size_t>(full.K / 2);
    v.scale_linear   = full.scale_linear   + static_cast<size_t>(n_beg) * static_cast<size_t>(full.K / 16);
    v.scale_swizzled = full.scale_swizzled + swizzled_scale_bytes(n_beg, full.K / 16);
    return v;
}

// Upload a single NVFP4 linear (L0 Dense or Shared Expert), keeping BOTH linear & swizzled scales
int load_nvfp4_linear(const WeightStore& store, DeviceArena& arena,
                      const std::string& prefix,
                      int full_N, int full_K,
                      bool shard_n, bool shard_k, int rank, int tp,
                      Nvfp4WeightView* out_view,
                      PinnedStage& stage, cudaStream_t stream) {
    const std::string w_name   = prefix + ".weight";
    const std::string ws_name  = prefix + ".weight_scale";
    const std::string ws2_name = prefix + ".weight_scale_2";
    const std::string is_name  = prefix + ".input_scale";

    const TensorMeta* mw  = require_tensor(store, w_name,  DType::U8,      {full_N, full_K / 2});
    const TensorMeta* mws = require_tensor(store, ws_name, DType::F8_E4M3, {full_N, full_K / 16});
    if (!mw || !mws) return -1;

    float ws2 = 1.0f, in_sc = 1.0f;
    if (!read_scalar_f32(store, ws2_name, &ws2) || !read_scalar_f32(store, is_name, &in_sc)) {
        return -1;
    }

    const int local_N = shard_n ? (full_N / tp) : full_N;
    const int local_K = shard_k ? (full_K / tp) : full_K;
    const int n_beg   = shard_n ? (rank * local_N) : 0;
    const int k_beg   = shard_k ? (rank * local_K) : 0;

    const size_t full_w_row  = static_cast<size_t>(full_K / 2);
    const size_t loc_w_row   = static_cast<size_t>(local_K / 2);
    const size_t w_col_off   = static_cast<size_t>(k_beg / 2);
    const size_t w_bytes     = static_cast<size_t>(local_N) * loc_w_row;

    const size_t full_sc_row = static_cast<size_t>(full_K / 16);
    const size_t loc_sc_row  = static_cast<size_t>(local_K / 16);
    const size_t sc_col_off  = static_cast<size_t>(k_beg / 16);
    const size_t sc_lin_bytes = static_cast<size_t>(local_N) * loc_sc_row;
    const size_t sc_swz_bytes = swizzled_scale_bytes(local_N, local_K / 16);

    uint8_t* d_w      = static_cast<uint8_t*>(arena.alloc(w_bytes, kWeightAlign));
    uint8_t* d_sc_lin = static_cast<uint8_t*>(arena.alloc(sc_lin_bytes, kWeightAlign));
    uint8_t* d_sc_swz = static_cast<uint8_t*>(arena.alloc(sc_swz_bytes, kWeightAlign));
    if (!d_w || !d_sc_lin || !d_sc_swz) return -2;

    const uint8_t* h_w  = static_cast<const uint8_t*>(store.data_ptr(*mw))  +
                          static_cast<size_t>(n_beg) * full_w_row;
    const uint8_t* h_sc = static_cast<const uint8_t*>(store.data_ptr(*mws)) +
                          static_cast<size_t>(n_beg) * full_sc_row;

    int rc = upload_col_slice_2d(d_w, h_w, static_cast<size_t>(local_N),
                                 full_w_row, w_col_off, loc_w_row, stage, stream);
    if (rc != 0) return rc;

    rc = upload_col_slice_2d(d_sc_lin, h_sc, static_cast<size_t>(local_N),
                             full_sc_row, sc_col_off, loc_sc_row, stage, stream);
    if (rc != 0) return rc;

    rc = swizzle_nvfp4_scales(d_sc_lin, d_sc_swz, local_N, local_K / 16, stream);
    if (rc != 0) return rc;

    out_view->data_e2m1      = d_w;
    out_view->scale_linear   = d_sc_lin;
    out_view->scale_swizzled = d_sc_swz;
    out_view->weight_scale_2 = ws2;
    out_view->input_scale    = in_sc;
    out_view->N              = local_N;
    out_view->K              = local_K;
    return 0;
}

// Fast batched loader for all 512 routed experts of one projection (gate/up/down) in layer `l`
int load_moe_experts_proj_batched(const WeightStore& store, DeviceArena& arena,
                                  int layer_id, const char* proj_name,
                                  bool shard_n, bool shard_k, int rank, int tp,
                                  Nvfp4WeightView out_views[kMoeNumExperts],
                                  float* out_shared_input_scale,
                                  PinnedStage& stage, cudaStream_t stream) {
    const int full_N  = kMoeLatentSize; // 1536
    const int full_K  = kMoeLatentSize; // 1536
    const int local_N = shard_n ? (full_N / tp) : full_N; // 768 (gate/up) or 1536 (down)
    const int local_K = shard_k ? (full_K / tp) : full_K; // 1536 (gate/up) or 768 (down)
    const int n_beg   = shard_n ? (rank * local_N) : 0;
    const int k_beg   = shard_k ? (rank * local_K) : 0;

    const size_t full_w_row   = static_cast<size_t>(full_K / 2);     // 768
    const size_t loc_w_row    = static_cast<size_t>(local_K / 2);    // 768 or 384
    const size_t w_col_off    = static_cast<size_t>(k_beg / 2);
    const size_t exp_w_bytes  = align_up(static_cast<size_t>(local_N) * loc_w_row, kWeightAlign);

    const size_t full_sc_row  = static_cast<size_t>(full_K / 16);    // 96
    const size_t loc_sc_row   = static_cast<size_t>(local_K / 16);   // 96 or 48
    const size_t sc_col_off   = static_cast<size_t>(k_beg / 16);
    const size_t exp_sc_bytes = align_up(static_cast<size_t>(local_N) * loc_sc_row, kWeightAlign);
    const size_t exp_swz_bytes = align_up(swizzled_scale_bytes(local_N, local_K / 16), kWeightAlign);

    // 1. Validate & gather host pointers + scalar scales for all 512 experts
    std::vector<const uint8_t*> h_w_ptrs(kMoeNumExperts, nullptr);
    std::vector<const uint8_t*> h_sc_ptrs(kMoeNumExperts, nullptr);
    std::vector<float>          ws2_vals(kMoeNumExperts, 1.0f);
    std::vector<float>          in_vals(kMoeNumExperts, 1.0f);

    const std::string layer_prefix = "model.layers." + std::to_string(layer_id) + ".mlp.experts.";
    for (int e = 0; e < kMoeNumExperts; ++e) {
        const std::string pfx = layer_prefix + std::to_string(e) + "." + proj_name;
        const TensorMeta* mw  = require_tensor(store, pfx + ".weight",       DType::U8,      {full_N, full_K / 2});
        const TensorMeta* mws = require_tensor(store, pfx + ".weight_scale", DType::F8_E4M3, {full_N, full_K / 16});
        if (!mw || !mws) return -1;
        if (!read_scalar_f32(store, pfx + ".weight_scale_2", &ws2_vals[e]) ||
            !read_scalar_f32(store, pfx + ".input_scale",    &in_vals[e])) {
            return -1;
        }
        const uint8_t* pw  = static_cast<const uint8_t*>(store.data_ptr(*mw));
        const uint8_t* psc = static_cast<const uint8_t*>(store.data_ptr(*mws));
        if (!pw || !psc) return -1;
        h_w_ptrs[e]  = pw  + static_cast<size_t>(n_beg) * full_w_row;
        h_sc_ptrs[e] = psc + static_cast<size_t>(n_beg) * full_sc_row;
    }

    // Verify per-layer shared input_scale consistency across all 512 experts (SPEC.md §2.3)
    const float ref_in_sc = in_vals[0];
    for (int e = 1; e < kMoeNumExperts; ++e) {
        if (std::fabs(in_vals[e] - ref_in_sc) > std::fabs(ref_in_sc) * 1e-6f + 1e-12f) {
            log_warn("[loader] layer %d %s expert %d input_scale=%.9g differs from expert 0 (%.9g)",
                     layer_id, proj_name, e, in_vals[e], ref_in_sc);
        }
    }
    if (out_shared_input_scale) *out_shared_input_scale = ref_in_sc;

    // 2. Allocate contiguous GPU slabs for all 512 experts
    uint8_t* d_w_base   = static_cast<uint8_t*>(arena.alloc(kMoeNumExperts * exp_w_bytes,   kWeightAlign));
    uint8_t* d_sc_base  = static_cast<uint8_t*>(arena.alloc(kMoeNumExperts * exp_sc_bytes,  kWeightAlign));
    uint8_t* d_swz_base = static_cast<uint8_t*>(arena.alloc(kMoeNumExperts * exp_swz_bytes, kWeightAlign));
    if (!d_w_base || !d_sc_base || !d_swz_base) return -2;

    // 3. Multi-threaded CPU pack + bulk pinned H2D upload for weights
    const int exp_per_w_batch = std::max(1, static_cast<int>(stage.cap / exp_w_bytes));
    for (int e0 = 0; e0 < kMoeNumExperts; e0 += exp_per_w_batch) {
        const int cnt = std::min(kMoeNumExperts - e0, exp_per_w_batch);
        const int n_th = std::min(kPackThreads, cnt);
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) {
            ths.emplace_back([&, t]() {
                for (int i = t; i < cnt; i += n_th) {
                    uint8_t* dst_e = stage.ptr + static_cast<size_t>(i) * exp_w_bytes;
                    const uint8_t* src_e = h_w_ptrs[e0 + i];
                    if (w_col_off == 0 && loc_w_row == full_w_row) {
                        std::memcpy(dst_e, src_e, static_cast<size_t>(local_N) * loc_w_row);
                    } else {
                        for (int r = 0; r < local_N; ++r) {
                            std::memcpy(dst_e + static_cast<size_t>(r) * loc_w_row,
                                        src_e + static_cast<size_t>(r) * full_w_row + w_col_off,
                                        loc_w_row);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        CUDA_CHECK_RET(cudaMemcpyAsync(d_w_base + static_cast<size_t>(e0) * exp_w_bytes,
                                       stage.ptr, static_cast<size_t>(cnt) * exp_w_bytes,
                                       cudaMemcpyHostToDevice, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
    }

    // 4. Multi-threaded CPU pack + bulk pinned H2D upload for linear scales
    const int exp_per_sc_batch = std::max(1, static_cast<int>(stage.cap / exp_sc_bytes));
    for (int e0 = 0; e0 < kMoeNumExperts; e0 += exp_per_sc_batch) {
        const int cnt = std::min(kMoeNumExperts - e0, exp_per_sc_batch);
        const int n_th = std::min(kPackThreads, cnt);
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_th));
        for (int t = 0; t < n_th; ++t) {
            ths.emplace_back([&, t]() {
                for (int i = t; i < cnt; i += n_th) {
                    uint8_t* dst_e = stage.ptr + static_cast<size_t>(i) * exp_sc_bytes;
                    const uint8_t* src_e = h_sc_ptrs[e0 + i];
                    if (sc_col_off == 0 && loc_sc_row == full_sc_row) {
                        std::memcpy(dst_e, src_e, static_cast<size_t>(local_N) * loc_sc_row);
                    } else {
                        for (int r = 0; r < local_N; ++r) {
                            std::memcpy(dst_e + static_cast<size_t>(r) * loc_sc_row,
                                        src_e + static_cast<size_t>(r) * full_sc_row + sc_col_off,
                                        loc_sc_row);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        CUDA_CHECK_RET(cudaMemcpyAsync(d_sc_base + static_cast<size_t>(e0) * exp_sc_bytes,
                                       stage.ptr, static_cast<size_t>(cnt) * exp_sc_bytes,
                                       cudaMemcpyHostToDevice, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
    }

    // 5. Swizzle all 512 experts' scales on GPU + bind views
    for (int e = 0; e < kMoeNumExperts; ++e) {
        uint8_t* d_w   = d_w_base   + static_cast<size_t>(e) * exp_w_bytes;
        uint8_t* d_lin = d_sc_base  + static_cast<size_t>(e) * exp_sc_bytes;
        uint8_t* d_swz = d_swz_base + static_cast<size_t>(e) * exp_swz_bytes;

        int rc = swizzle_nvfp4_scales(d_lin, d_swz, local_N, local_K / 16, stream);
        if (rc != 0) return rc;

        out_views[e].data_e2m1      = d_w;
        out_views[e].scale_linear   = d_lin;
        out_views[e].scale_swizzled = d_swz;
        out_views[e].weight_scale_2 = ws2_vals[e];
        out_views[e].input_scale    = in_vals[e];
        out_views[e].N              = local_N;
        out_views[e].K              = local_K;
    }
    return 0;
}

// Loads all 91 model.dfly_layers.* tensors (SPEC.md §6.1) into ModelWeights::dfly
int load_dfly_weights(const WeightStore& store, DeviceArena& arena,
                      int rank, int tp, int vocab_offset, int vocab_local,
                      DflyWeights* out_dfly, PinnedStage& stage, cudaStream_t stream) {
    *out_dfly = DflyWeights{};
    const std::string base = "model.dfly_layers";

    // 1. MTP Fusion (fuse012) [REP] (6 BF16 tensors)
    const std::string mf = base + ".mtp_fusion";
    if (load_rep_tensor(store, arena, mf + ".enorm.weight",   DType::BF16, {kHiddenSize}, &out_dfly->fuse_enorm,   stage, stream) != 0 ||
        load_rep_tensor(store, arena, mf + ".hnorm.weight",   DType::BF16, {kHiddenSize}, &out_dfly->fuse_hnorm,   stage, stream) != 0 ||
        load_rep_tensor(store, arena, mf + ".eh_proj.weight", DType::BF16, {kHiddenSize, 2 * kHiddenSize}, &out_dfly->fuse_eh_proj, stage, stream) != 0 ||
        load_rep_tensor(store, arena, mf + ".gate",           DType::BF16, {kHiddenSize}, &out_dfly->fuse_gate,    stage, stream) != 0 ||
        load_rep_tensor(store, arena, mf + ".gate1",          DType::BF16, {kHiddenSize}, &out_dfly->fuse_gate1,   stage, stream) != 0 ||
        load_rep_tensor(store, arena, mf + ".gate2",          DType::BF16, {kHiddenSize}, &out_dfly->fuse_gate2,   stage, stream) != 0) {
        return -1;
    }

    // 2. 5 Single-Stream BF16 Dense MLA Layers (75 BF16 tensors)
    const int h_full     = kDflyNumHeads;           // 32
    const int h_loc      = h_full / tp;             // 16 at TP=2
    const int h_beg      = rank * h_loc;
    const int inter_full = kDflyIntermediate;       // 9216
    const int inter_loc  = inter_full / tp;         // 4608 at TP=2
    const int inter_beg  = rank * inter_loc;

    for (int d = 0; d < kDflyNumLayers; ++d) {
        DflyLayerWeights& dl = out_dfly->layers[d];
        dl.layer_id          = d;
        dl.target_layer_id   = kDflyTargetSparseLayers[d];
        dl.target_sparse_idx = kLayerToSparseIdx[dl.target_layer_id];
        dl.num_heads_local   = h_loc;

        const std::string dp = base + "." + std::to_string(d);
        const std::string sa = dp + ".self_attn";

        // Replicated norms & LoRA down-projections
        if (load_rep_tensor(store, arena, dp + ".input_layernorm.weight",          DType::BF16, {kHiddenSize},                &dl.input_norm,     stage, stream) != 0 ||
            load_rep_tensor(store, arena, dp + ".post_attention_layernorm.weight", DType::BF16, {kHiddenSize},                &dl.post_attn_norm, stage, stream) != 0 ||
            load_rep_tensor(store, arena, sa + ".q_a_proj.weight",                 DType::BF16, {kQLoraRank, kHiddenSize},    &dl.q_a_proj,       stage, stream) != 0 ||
            load_rep_tensor(store, arena, sa + ".q_a_layernorm.weight",            DType::BF16, {kQLoraRank},                 &dl.q_a_layernorm,  stage, stream) != 0 ||
            load_rep_tensor(store, arena, sa + ".kv_a_proj_with_mqa.weight",       DType::BF16, {kKvAbsorbedDim, kHiddenSize},&dl.kv_a_proj,      stage, stream) != 0 ||
            load_rep_tensor(store, arena, sa + ".kv_a_layernorm.weight",           DType::BF16, {kKvLoraRank},                &dl.kv_a_layernorm, stage, stream) != 0 ||
            load_rep_tensor(store, arena, sa + ".post_proj_norm.weight",           DType::BF16, {kHiddenSize},                &dl.post_proj_norm, stage, stream) != 0) {
            return -2;
        }

        // Head-sharded q_b, linear_gate, kv_b (+ w_uk / w_uv)
        if (load_row_slice_2d(store, arena, sa + ".q_b_proj.weight", DType::BF16,
                              h_full * 256LL, kQLoraRank, 2, h_beg * 256LL, h_loc * 256LL,
                              &dl.q_b_proj, stage, stream) != 0 ||
            load_row_slice_2d(store, arena, sa + ".linear_gate.weight", DType::BF16,
                              h_full * 256LL, kHiddenSize, 2, h_beg * 256LL, h_loc * 256LL,
                              &dl.linear_gate, stage, stream) != 0 ||
            load_kv_b_and_split(store, arena, sa + ".kv_b_proj.weight", h_full, h_beg, h_loc,
                                &dl.kv_b_proj, &dl.w_uk, &dl.w_uv, stage, stream) != 0) {
            return -2;
        }

        // Head-sharded RowParallel o_proj [3072, H_loc * 256]
        {
            const TensorMeta* m_o = require_tensor(store, sa + ".o_proj.weight", DType::BF16,
                                                   {kHiddenSize, h_full * 256LL});
            if (!m_o) return -2;
            const size_t full_row_b = static_cast<size_t>(h_full) * 256ULL * 2ULL;
            const size_t loc_row_b  = static_cast<size_t>(h_loc)  * 256ULL * 2ULL;
            const size_t col_off_b  = static_cast<size_t>(h_beg)  * 256ULL * 2ULL;
            dl.o_proj = arena.alloc(static_cast<size_t>(kHiddenSize) * loc_row_b, kWeightAlign);
            if (!dl.o_proj ||
                upload_col_slice_2d(dl.o_proj, store.data_ptr(*m_o), kHiddenSize,
                                    full_row_b, col_off_b, loc_row_b, stage, stream) != 0) {
                return -2;
            }
        }

        // Head-sharded learnable_sink_param: BF16 [32] on disk -> upcast FP32 [H_loc] on GPU!
        {
            const TensorMeta* m_sk = require_tensor(store, sa + ".learnable_sink_param",
                                                    DType::BF16, {h_full});
            if (!m_sk) return -2;
            const uint16_t* h_bf16 = static_cast<const uint16_t*>(store.data_ptr(*m_sk));
            float* dst_f32 = reinterpret_cast<float*>(stage.ptr);
            for (int i = 0; i < h_loc; ++i) {
                dst_f32[i] = bf16_bits_to_f32(h_bf16[h_beg + i]);
            }
            const size_t bytes = static_cast<size_t>(h_loc) * sizeof(float);
            dl.learnable_sink = static_cast<float*>(arena.alloc(bytes, kWeightAlign));
            if (!dl.learnable_sink) return -2;
            CUDA_CHECK_RET(cudaMemcpyAsync(dl.learnable_sink, stage.ptr, bytes,
                                           cudaMemcpyHostToDevice, stream));
            CUDA_CHECK_RET(cudaStreamSynchronize(stream));
        }

        // Dense BF16 SwiGLU MLP (unclamped, 9216 -> 4608/GPU at TP=2)
        const std::string mp = dp + ".mlp";
        if (load_row_slice_2d(store, arena, mp + ".gate_proj.weight", DType::BF16,
                              inter_full, kHiddenSize, 2, inter_beg, inter_loc,
                              &dl.mlp_gate_proj, stage, stream) != 0 ||
            load_row_slice_2d(store, arena, mp + ".up_proj.weight", DType::BF16,
                              inter_full, kHiddenSize, 2, inter_beg, inter_loc,
                              &dl.mlp_up_proj, stage, stream) != 0) {
            return -2;
        }
        {
            const TensorMeta* m_dn = require_tensor(store, mp + ".down_proj.weight", DType::BF16,
                                                    {kHiddenSize, inter_full});
            if (!m_dn) return -2;
            const size_t full_row_b = static_cast<size_t>(inter_full) * 2ULL;
            const size_t loc_row_b  = static_cast<size_t>(inter_loc)  * 2ULL;
            const size_t col_off_b  = static_cast<size_t>(inter_beg)  * 2ULL;
            dl.mlp_down_proj = arena.alloc(static_cast<size_t>(kHiddenSize) * loc_row_b, kWeightAlign);
            if (!dl.mlp_down_proj ||
                upload_col_slice_2d(dl.mlp_down_proj, store.data_ptr(*m_dn), kHiddenSize,
                                    full_row_b, col_off_b, loc_row_b, stage, stream) != 0) {
                return -2;
            }
        }
        dl.post_fc2_norm = nullptr; // Absent in canonical Hy4.1-flash checkpoint
    }

    // 3. Final Norm [REP] (1 BF16 tensor)
    if (load_rep_tensor(store, arena, base + ".final_norm.weight", DType::BF16,
                        {kHiddenSize}, &out_dfly->final_norm, stage, stream) != 0) {
        return -3;
    }

    // 4. Low-Rank (rank=128) Sequential Logit Correction (7 BF16 tensors)
    const std::string lc = base + ".logit_correction";
    const int lc_inter_full = kDflyLogitCorrInter;       // 3072
    const int lc_inter_loc  = lc_inter_full / tp;        // 1536 at TP=2
    const int lc_inter_beg  = rank * lc_inter_loc;

    if (load_rep_tensor(store, arena, lc + ".hidden_norm.weight", DType::BF16,
                        {kHiddenSize}, &out_dfly->lc_hidden_norm, stage, stream) != 0 ||
        load_rep_tensor(store, arena, lc + ".embed_norm.weight", DType::BF16,
                        {kHiddenSize}, &out_dfly->lc_embed_norm, stage, stream) != 0 ||
        load_row_slice_2d(store, arena, lc + ".gate_proj.weight", DType::BF16,
                          lc_inter_full, 2 * kHiddenSize, 2, lc_inter_beg, lc_inter_loc,
                          &out_dfly->lc_gate_proj, stage, stream) != 0 ||
        load_row_slice_2d(store, arena, lc + ".up_proj.weight", DType::BF16,
                          lc_inter_full, 2 * kHiddenSize, 2, lc_inter_beg, lc_inter_loc,
                          &out_dfly->lc_up_proj, stage, stream) != 0 ||
        load_row_slice_2d(store, arena, lc + ".out_proj.weight", DType::BF16,
                          kVocabSize, kDflyLogitCorrRank, 2, vocab_offset, vocab_local,
                          &out_dfly->lc_out_proj, stage, stream) != 0) {
        return -4;
    }

    // lc_down_proj [128, 3072] -> RowParallel col-slice [128, lc_inter_loc]
    {
        const TensorMeta* m_ld = require_tensor(store, lc + ".down_proj.weight", DType::BF16,
                                                {kDflyLogitCorrRank, lc_inter_full});
        if (!m_ld) return -4;
        const size_t full_row_b = static_cast<size_t>(lc_inter_full) * 2ULL;
        const size_t loc_row_b  = static_cast<size_t>(lc_inter_loc)  * 2ULL;
        const size_t col_off_b  = static_cast<size_t>(lc_inter_beg)  * 2ULL;
        out_dfly->lc_down_proj = arena.alloc(static_cast<size_t>(kDflyLogitCorrRank) * loc_row_b, kWeightAlign);
        if (!out_dfly->lc_down_proj ||
            upload_col_slice_2d(out_dfly->lc_down_proj, store.data_ptr(*m_ld), kDflyLogitCorrRank,
                                full_row_b, col_off_b, loc_row_b, stage, stream) != 0) {
            return -4;
        }
    }

    // lc_slot_scale: BF16 [7] on disk -> upcast to FP32 on BOTH host & device!
    {
        const TensorMeta* m_ss = require_tensor(store, lc + ".slot_scale",
                                                DType::BF16, {kDflyMaxSlots});
        if (!m_ss) return -4;
        const uint16_t* h_bf16 = static_cast<const uint16_t*>(store.data_ptr(*m_ss));
        float* dst_f32 = reinterpret_cast<float*>(stage.ptr);
        for (int s = 0; s < kDflyMaxSlots; ++s) {
            float v = bf16_bits_to_f32(h_bf16[s]);
            out_dfly->h_slot_scale[s] = v;
            dst_f32[s] = v;
        }
        const size_t bytes = static_cast<size_t>(kDflyMaxSlots) * sizeof(float);
        out_dfly->lc_slot_scale_f32 = static_cast<float*>(arena.alloc(bytes, kWeightAlign));
        if (!out_dfly->lc_slot_scale_f32) return -4;
        CUDA_CHECK_RET(cudaMemcpyAsync(out_dfly->lc_slot_scale_f32, stage.ptr, bytes,
                                       cudaMemcpyHostToDevice, stream));
        CUDA_CHECK_RET(cudaStreamSynchronize(stream));
    }

    // 5. Confidence Head [REP] (2 BF16 tensors)
    if (load_rep_tensor(store, arena, base + ".confidence_head.proj.weight", DType::BF16,
                        {1, kDflyConfInDim}, &out_dfly->conf_proj_weight, stage, stream) != 0 ||
        load_rep_tensor(store, arena, base + ".confidence_head.proj.bias", DType::BF16,
                        {1}, &out_dfly->conf_proj_bias, stage, stream) != 0) {
        return -5;
    }

    out_dfly->loaded = true;
    return 0;
}

size_t compute_weight_arena_bytes(const RuntimeConfig& cfg, int rank) {
    const int  tp         = cfg.tp_size;
    const bool sp2        = (cfg.enable_sp2_prefill && tp == 2);
    const bool load_dfly  = cfg.use_dfly();
    const int  vocab_loc  = kVocabSize / tp;

    size_t total = 0;

    // Embeddings [REP] + hc_head [REP] + final_norm [REP] + lm_head [TP]
    total = add_al(total, static_cast<size_t>(kVocabSize) * kHiddenSize * 2ULL);
    total = add_al(total, static_cast<size_t>(kHcMult) * kHcFlatDim * sizeof(float));
    total = add_al(total, static_cast<size_t>(kHcMult) * sizeof(float));
    total = add_al(total, sizeof(float));
    total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);
    total = add_al(total, static_cast<size_t>(vocab_loc) * kHiddenSize *
                              (cfg.lm_head_fp32_weights ? 4ULL : 2ULL));

    for (int l = 0; l < kNumLayers; ++l) {
        // iHC (attn + mlp) + input/post_attn norms
        for (int k = 0; k < 2; ++k) {
            total = add_al(total, 8ULL * kHcFlatDim * sizeof(float));
            total = add_al(total, 8ULL * sizeof(float));
            total = add_al(total, 2ULL * sizeof(float));
        }
        total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);
        total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);

        // Attention: when SP2 enabled, ColParallel buffers are loaded full once & TP2 aliases half;
        // RowParallel o_proj loads BOTH TP2 local [3072, H_loc*256] AND SP2 full [3072, H_full*256].
        const bool is_sp  = kIsSparseLayer[l];
        const int  h_full = is_sp ? kSparseNumHeads : kSwaNumHeads;
        const int  h_loc  = h_full / tp;
        const int  h_col  = sp2 ? h_full : h_loc;

        total = add_al(total, static_cast<size_t>(kQLoraRank) * kHiddenSize * 2ULL);     // q_a
        total = add_al(total, static_cast<size_t>(kQLoraRank) * 2ULL);                   // q_a_ln
        total = add_al(total, static_cast<size_t>(kKvAbsorbedDim) * kHiddenSize * 2ULL); // kv_a
        total = add_al(total, static_cast<size_t>(kKvLoraRank) * 2ULL);                  // kv_a_ln
        total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);                  // post_proj_norm
        total = add_al(total, static_cast<size_t>(h_col) * 256ULL * kQLoraRank * 2ULL);  // q_b
        total = add_al(total, static_cast<size_t>(h_col) * 448ULL * kKvLoraRank * 2ULL); // kv_b
        total = add_al(total, static_cast<size_t>(h_col) * 192ULL * kKvLoraRank * 2ULL); // w_uk
        total = add_al(total, static_cast<size_t>(h_col) * 256ULL * kKvLoraRank * 2ULL); // w_uv
        total = add_al(total, static_cast<size_t>(h_col) * 256ULL * kHiddenSize * 2ULL); // linear_gate
        total = add_al(total, static_cast<size_t>(h_col) * sizeof(float));               // learnable_sink
        total = add_al(total, static_cast<size_t>(kHiddenSize) * h_loc * 256ULL * 2ULL); // TP2 o_proj
        if (sp2) {
            total = add_al(total, static_cast<size_t>(kHiddenSize) * h_full * 256ULL * 2ULL); // SP2 o_proj
        }

        if (is_sp) {
            total = add_al(total, 2048ULL * 1024ULL * 2ULL);
            total = add_al(total, 128ULL * 3072ULL * 2ULL);
            total = add_al(total, 128ULL * 2ULL);
            total = add_al(total, 16ULL * 3072ULL * 2ULL);
            total = add_al(total, 128ULL * 128ULL * sizeof(float));
            total = add_al(total, 128ULL * 128ULL * sizeof(float));
            total = add_al(total, 128ULL * sizeof(float));
            total = add_al(total, 4ULL * 128ULL * sizeof(float));
        }

        // Engram GPU weights
        if (kLayerToEngramIdx[l] >= 0) {
            const int hc_tp  = kEngramNumHeads / tp;
            const int hc_nrm = sp2 ? kEngramNumHeads : hc_tp;
            total = add_al(total, static_cast<size_t>(hc_nrm) * kEngramHeadDim * 2ULL);  // per_head_norms
            total = add_al(total, static_cast<size_t>(kEngramProjOutDim) * hc_tp * kEngramHeadDim * 2ULL);
            if (sp2) {
                total = add_al(total, static_cast<size_t>(kEngramProjOutDim) * kEngramTotalDim * 2ULL);
            }
            if (sp2 || tp == 1 || rank == 0) {
                total = add_al(total, static_cast<size_t>(kEngramProjOutDim) * 2ULL);    // proj_bias
            }
            total = add_al(total, 4ULL * kHiddenSize * 2ULL);                            // norm_key
            total = add_al(total, 4ULL * kHiddenSize * 2ULL);                            // norm_query
            total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);              // pre_gamma
            total = add_al(total, 4ULL * kHiddenSize * 2ULL);                            // hc_scales
        }

        // MLP (L0 Dense NVFP4 vs L1..41 LatentMoE NVFP4)
        if (l == 0) {
            const int inter_tp  = kDenseL0Intermediate / tp;
            const int inter_col = sp2 ? kDenseL0Intermediate : inter_tp;
            for (int k = 0; k < 2; ++k) {
                total = add_al(total, static_cast<size_t>(inter_col) * (kHiddenSize / 2));
                total = add_al(total, static_cast<size_t>(inter_col) * (kHiddenSize / 16));
                total = add_al(total, swizzled_scale_bytes(inter_col, kHiddenSize / 16));
            }
            // TP2 down_proj
            total = add_al(total, static_cast<size_t>(kHiddenSize) * (inter_tp / 2));
            total = add_al(total, static_cast<size_t>(kHiddenSize) * (inter_tp / 16));
            total = add_al(total, swizzled_scale_bytes(kHiddenSize, inter_tp / 16));
            if (sp2) {
                // SP2 full down_proj
                total = add_al(total, static_cast<size_t>(kHiddenSize) * (kDenseL0Intermediate / 2));
                total = add_al(total, static_cast<size_t>(kHiddenSize) * (kDenseL0Intermediate / 16));
                total = add_al(total, swizzled_scale_bytes(kHiddenSize, kDenseL0Intermediate / 16));
            }
            total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);              // post_fc2_norm
        } else {
            total = add_al(total, static_cast<size_t>(kMoeNumExperts) * kHiddenSize * sizeof(float));
            total = add_al(total, static_cast<size_t>(kMoeNumExperts) * sizeof(float));
            total = add_al(total, static_cast<size_t>(kMoeLatentSize) * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kHiddenSize) * kMoeLatentSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL);              // combine_out_norm

            // Shared expert
            const int sh_tp  = kSharedIntermediate / tp;
            const int sh_col = sp2 ? kSharedIntermediate : sh_tp;
            for (int k = 0; k < 2; ++k) {
                total = add_al(total, static_cast<size_t>(sh_col) * (kHiddenSize / 2));
                total = add_al(total, static_cast<size_t>(sh_col) * (kHiddenSize / 16));
                total = add_al(total, swizzled_scale_bytes(sh_col, kHiddenSize / 16));
            }
            total = add_al(total, static_cast<size_t>(kHiddenSize) * (sh_tp / 2));
            total = add_al(total, static_cast<size_t>(kHiddenSize) * (sh_tp / 16));
            total = add_al(total, swizzled_scale_bytes(kHiddenSize, sh_tp / 16));
            if (sp2) {
                total = add_al(total, static_cast<size_t>(kHiddenSize) * (kSharedIntermediate / 2));
                total = add_al(total, static_cast<size_t>(kHiddenSize) * (kSharedIntermediate / 16));
                total = add_al(total, swizzled_scale_bytes(kHiddenSize, kSharedIntermediate / 16));
            }

            // 512 routed experts (always TP-sharded along intermediate dim when tp == 2)
            const int exp_inter = kMoeIntermediate / tp;
            for (int k = 0; k < 2; ++k) {
                size_t ew = align_up(static_cast<size_t>(exp_inter) * (kMoeLatentSize / 2), kWeightAlign);
                size_t es = align_up(static_cast<size_t>(exp_inter) * (kMoeLatentSize / 16), kWeightAlign);
                size_t ez = align_up(swizzled_scale_bytes(exp_inter, kMoeLatentSize / 16), kWeightAlign);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * ew);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * es);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * ez);
            }
            {
                size_t ew = align_up(static_cast<size_t>(kMoeLatentSize) * (exp_inter / 2), kWeightAlign);
                size_t es = align_up(static_cast<size_t>(kMoeLatentSize) * (exp_inter / 16), kWeightAlign);
                size_t ez = align_up(swizzled_scale_bytes(kMoeLatentSize, exp_inter / 16), kWeightAlign);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * ew);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * es);
                total = add_al(total, static_cast<size_t>(kMoeNumExperts) * ez);
            }
        }
    }

    // Optional DFly2.1 5-layer parallel drafter (~0.88 GiB/GPU at TP=2)
    if (load_dfly) {
        const int dh_loc     = kDflyNumHeads / tp;
        const int dinter_loc = kDflyIntermediate / tp;
        const int lc_loc     = kDflyLogitCorrInter / tp;

        // fuse012
        total = add_al(total, 5ULL * kHiddenSize * 2ULL);
        total = add_al(total, static_cast<size_t>(kHiddenSize) * 2ULL * kHiddenSize * 2ULL);

        // 5 decoder layers
        for (int d = 0; d < kDflyNumLayers; ++d) {
            total = add_al(total, 3ULL * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kQLoraRank) * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kQLoraRank) * 2ULL);
            total = add_al(total, static_cast<size_t>(kKvAbsorbedDim) * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kKvLoraRank) * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * 256ULL * kQLoraRank * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * 448ULL * kKvLoraRank * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * 192ULL * kKvLoraRank * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * 256ULL * kKvLoraRank * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * 256ULL * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kHiddenSize) * dh_loc * 256ULL * 2ULL);
            total = add_al(total, static_cast<size_t>(dh_loc) * sizeof(float));
            total = add_al(total, 2ULL * static_cast<size_t>(dinter_loc) * kHiddenSize * 2ULL);
            total = add_al(total, static_cast<size_t>(kHiddenSize) * dinter_loc * 2ULL);
        }

        // final_norm + logit_correction + confidence_head
        total = add_al(total, 3ULL * kHiddenSize * 2ULL);
        total = add_al(total, 2ULL * static_cast<size_t>(lc_loc) * (2ULL * kHiddenSize) * 2ULL);
        total = add_al(total, static_cast<size_t>(kDflyLogitCorrRank) * lc_loc * 2ULL);
        total = add_al(total, static_cast<size_t>(vocab_loc) * kDflyLogitCorrRank * 2ULL);
        total = add_al(total, static_cast<size_t>(kDflyMaxSlots) * sizeof(float));
        total = add_al(total, static_cast<size_t>(kDflyConfInDim) * 2ULL);
        total = add_al(total, 2ULL);
    }

    return total + (32ULL << 20); // +32 MiB alignment safety margin
}

} // namespace

int load_model_weights_rank(const WeightStore& store,
                            const RuntimeConfig& cfg,
                            int rank,
                            ModelWeights* out_w,
                            cudaStream_t stream) {
    if (!out_w || rank < 0 || rank >= cfg.tp_size) {
        log_error("[loader] invalid args: out_w=%p rank=%d tp=%d",
                  static_cast<void*>(out_w), rank, cfg.tp_size);
        return -1;
    }

    free_model_weights_rank(out_w);

    const double t0     = now_ms();
    const int    tp     = cfg.tp_size;
    const bool   sp2    = (cfg.enable_sp2_prefill && tp == 2);
    const bool   dfly   = cfg.use_dfly();

    out_w->rank      = rank;
    out_w->device_id = cfg.gpu_ids[rank];
    CUDA_CHECK_RET(cudaSetDevice(out_w->device_id));

    const size_t arena_bytes = compute_weight_arena_bytes(cfg, rank);
    int rc = out_w->weight_arena.init(out_w->device_id, arena_bytes);
    if (rc != 0) {
        log_error("[loader] rank %d gpu %d failed to init weight arena (%.2f GiB)",
                  rank, out_w->device_id,
                  static_cast<double>(arena_bytes) / (1024.0 * 1024.0 * 1024.0));
        return rc;
    }

    PinnedStage stage;
    if (stage.init(kStageBufBytes) != 0) {
        log_error("[loader] failed to allocate %zu MiB host staging buffer", kStageBufBytes >> 20);
        free_model_weights_rank(out_w);
        return -2;
    }

    DeviceArena& arena = out_w->weight_arena;

    // ------------------------------------------------------------------------
    // 1. Embeddings [REP], hc_head [REP], final_norm [REP], lm_head [TP]
    // ------------------------------------------------------------------------
    if (load_rep_tensor(store, arena, "model.embed_tokens.weight", DType::BF16,
                        {kVocabSize, kHiddenSize}, &out_w->embed_tokens, stage, stream) != 0) {
        free_model_weights_rank(out_w);
        return -3;
    }

    {
        void* p_fn = nullptr;
        void* p_base = nullptr;
        void* p_scale = nullptr;
        if (load_rep_tensor(store, arena, "model.hc_head.hc_head_fn", DType::F32,
                            {kHcMult, kHcFlatDim}, &p_fn, stage, stream) != 0 ||
            load_rep_tensor(store, arena, "model.hc_head.hc_head_base", DType::F32,
                            {kHcMult}, &p_base, stage, stream) != 0 ||
            load_rep_tensor(store, arena, "model.hc_head.hc_head_scale", DType::F32,
                            {1}, &p_scale, stage, stream) != 0 ||
            load_rep_tensor(store, arena, "model.norm.weight", DType::BF16,
                            {kHiddenSize}, &out_w->final_norm, stage, stream) != 0) {
            free_model_weights_rank(out_w);
            return -3;
        }
        out_w->hc_head_fn    = static_cast<float*>(p_fn);
        out_w->hc_head_base  = static_cast<float*>(p_base);
        out_w->hc_head_scale = static_cast<float*>(p_scale);
    }

    // lm_head.weight: F32 [120832, 3072] on disk -> vocab-sharded [vocab_local, 3072] BF16 or F32
    {
        const TensorMeta* m_lm = require_tensor(store, "lm_head.weight", DType::F32,
                                                {kVocabSize, kHiddenSize});
        if (!m_lm) {
            free_model_weights_rank(out_w);
            return -3;
        }
        const float* h_lm_all = static_cast<const float*>(store.data_ptr(*m_lm));
        if (!h_lm_all) {
            free_model_weights_rank(out_w);
            return -3;
        }

        out_w->vocab_local     = kVocabSize / tp;
        out_w->vocab_offset    = rank * out_w->vocab_local;
        out_w->lm_head_is_fp32 = cfg.lm_head_fp32_weights;

        const float* h_lm_slice = h_lm_all + static_cast<size_t>(out_w->vocab_offset) * kHiddenSize;
        const size_t total_elems = static_cast<size_t>(out_w->vocab_local) * kHiddenSize;

        if (cfg.lm_head_fp32_weights) {
            const size_t bytes = total_elems * sizeof(float);
            out_w->lm_head = arena.alloc(bytes, kWeightAlign);
            if (!out_w->lm_head || upload_contiguous(out_w->lm_head, h_lm_slice, bytes, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -3;
            }
        } else {
            const size_t bytes = total_elems * sizeof(uint16_t);
            out_w->lm_head = arena.alloc(bytes, kWeightAlign);
            if (!out_w->lm_head) {
                free_model_weights_rank(out_w);
                return -3;
            }
            uint8_t* d_dst = static_cast<uint8_t*>(out_w->lm_head);
            const size_t elems_per_chunk = stage.cap / sizeof(uint16_t);
            size_t done = 0;
            while (done < total_elems) {
                const size_t cnt = std::min(total_elems - done, elems_per_chunk);
                uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(stage.ptr);
                for (size_t i = 0; i < cnt; ++i) {
                    dst_bf16[i] = f32_to_bf16_rn(h_lm_slice[done + i]);
                }
                CUDA_CHECK_RET(cudaMemcpyAsync(d_dst + done * sizeof(uint16_t), stage.ptr,
                                               cnt * sizeof(uint16_t),
                                               cudaMemcpyHostToDevice, stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(stream));
                done += cnt;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. All 42 Decoder Layers (TP2 always populated; SP2 populated if enabled)
    // ------------------------------------------------------------------------
    for (int l = 0; l < kNumLayers; ++l) {
        LayerWeights& lw = out_w->layers[l];
        lw.layer_id   = l;
        lw.has_engram = (kLayerToEngramIdx[l] >= 0);
        lw.is_moe     = (l >= 1);
        lw.sp2        = Sp2ReplicatedLayerWeights{};

        const std::string p = "model.layers." + std::to_string(l);

        // 2a. iHC sub-block weights (FP32 [REP]) + LayerNorms (BF16 [REP])
        auto load_ihc = [&](const std::string& sub, IhcSubWeights& dst) -> int {
            void* p_fn = nullptr;
            void* p_base = nullptr;
            void* p_scale = nullptr;
            if (load_rep_tensor(store, arena, p + "." + sub + ".hc_pre.hc_fn", DType::F32,
                                {8, kHcFlatDim}, &p_fn, stage, stream) != 0 ||
                load_rep_tensor(store, arena, p + "." + sub + ".hc_pre.hc_base", DType::F32,
                                {8}, &p_base, stage, stream) != 0 ||
                load_rep_tensor(store, arena, p + "." + sub + ".hc_pre.hc_scale", DType::F32,
                                {2}, &p_scale, stage, stream) != 0) {
                return -1;
            }
            dst.hc_fn    = static_cast<float*>(p_fn);
            dst.hc_base  = static_cast<float*>(p_base);
            dst.hc_scale = static_cast<float*>(p_scale);
            return 0;
        };

        if (load_ihc("hc_attn_layer", lw.hc_attn) != 0 ||
            load_ihc("hc_mlp_layer",  lw.hc_mlp)  != 0 ||
            load_rep_tensor(store, arena, p + ".input_layernorm.weight", DType::BF16,
                            {kHiddenSize}, &lw.input_norm, stage, stream) != 0 ||
            load_rep_tensor(store, arena, p + ".post_attention_layernorm.weight", DType::BF16,
                            {kHiddenSize}, &lw.post_attn_norm, stage, stream) != 0) {
            free_model_weights_rank(out_w);
            return -4;
        }

        // 2b. MLA / SWA Attention (+ IndexPool on 12 Sparse layers)
        {
            AttnLayerWeights& a = lw.attn;
            a.is_sparse       = kIsSparseLayer[l];
            a.num_heads_full  = a.is_sparse ? kSparseNumHeads : kSwaNumHeads;
            a.num_heads_local = a.num_heads_full / tp; // ALWAYS TP-sharded for half-read decode!
            a.rope_theta      = a.is_sparse ? kRopeThetaSparse : kRopeThetaSwa;

            const int h_full = a.num_heads_full;
            const int h_loc  = a.num_heads_local;
            const int h_beg  = rank * h_loc;
            const std::string sa = p + ".self_attn";

            // Replicated LoRA down-projections & norms
            if (load_rep_tensor(store, arena, sa + ".q_a_proj.weight", DType::BF16,
                                {kQLoraRank, kHiddenSize}, &a.q_a_proj, stage, stream) != 0 ||
                load_rep_tensor(store, arena, sa + ".q_a_layernorm.weight", DType::BF16,
                                {kQLoraRank}, &a.q_a_layernorm, stage, stream) != 0 ||
                load_rep_tensor(store, arena, sa + ".kv_a_proj_with_mqa.weight", DType::BF16,
                                {kKvAbsorbedDim, kHiddenSize}, &a.kv_a_proj, stage, stream) != 0 ||
                load_rep_tensor(store, arena, sa + ".kv_a_layernorm.weight", DType::BF16,
                                {kKvLoraRank}, &a.kv_a_layernorm, stage, stream) != 0 ||
                load_rep_tensor(store, arena, sa + ".post_proj_norm.weight", DType::BF16,
                                {kHiddenSize}, &a.post_proj_norm, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -5;
            }

            if (sp2) {
                // Load full unsharded ColParallel matrices once into lw.sp2 and zero-copy alias
                // this rank's TP2 slice into lw.attn (saves ~4.9 GiB VRAM / GPU!).
                void* p_sink_full = nullptr;
                if (load_row_slice_2d(store, arena, sa + ".q_b_proj.weight", DType::BF16,
                                      h_full * 256LL, kQLoraRank, 2, 0, h_full * 256LL,
                                      &lw.sp2.q_b_proj, stage, stream) != 0 ||
                    load_row_slice_2d(store, arena, sa + ".linear_gate.weight", DType::BF16,
                                      h_full * 256LL, kHiddenSize, 2, 0, h_full * 256LL,
                                      &lw.sp2.linear_gate, stage, stream) != 0 ||
                    load_kv_b_and_split(store, arena, sa + ".kv_b_proj.weight", h_full, 0, h_full,
                                        &lw.sp2.kv_b_proj, &lw.sp2.w_uk, &lw.sp2.w_uv,
                                        stage, stream) != 0 ||
                    load_rep_tensor(store, arena, sa + ".learnable_sink_param", DType::F32,
                                    {h_full}, &p_sink_full, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
                lw.sp2.learnable_sink = static_cast<float*>(p_sink_full);

                // Zero-copy TP2 aliases into the full SP2 slabs
                a.q_b_proj       = static_cast<uint8_t*>(lw.sp2.q_b_proj)    + static_cast<size_t>(h_beg) * 256ULL * kQLoraRank * 2ULL;
                a.kv_b_proj      = static_cast<uint8_t*>(lw.sp2.kv_b_proj)   + static_cast<size_t>(h_beg) * 448ULL * kKvLoraRank * 2ULL;
                a.w_uk           = static_cast<uint8_t*>(lw.sp2.w_uk)        + static_cast<size_t>(h_beg) * 192ULL * kKvLoraRank * 2ULL;
                a.w_uv           = static_cast<uint8_t*>(lw.sp2.w_uv)        + static_cast<size_t>(h_beg) * 256ULL * kKvLoraRank * 2ULL;
                a.linear_gate    = static_cast<uint8_t*>(lw.sp2.linear_gate) + static_cast<size_t>(h_beg) * 256ULL * kHiddenSize * 2ULL;
                a.learnable_sink = lw.sp2.learnable_sink + h_beg;

                // Full SP2 o_proj [3072, H_full * 256]
                if (load_rep_tensor(store, arena, sa + ".o_proj.weight", DType::BF16,
                                    {kHiddenSize, h_full * 256LL}, &lw.sp2.o_proj, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
            } else {
                // Pure TP2 (or TP1) ColParallel head-sharded loads
                if (load_row_slice_2d(store, arena, sa + ".q_b_proj.weight", DType::BF16,
                                      h_full * 256LL, kQLoraRank, 2, h_beg * 256LL, h_loc * 256LL,
                                      &a.q_b_proj, stage, stream) != 0 ||
                    load_row_slice_2d(store, arena, sa + ".linear_gate.weight", DType::BF16,
                                      h_full * 256LL, kHiddenSize, 2, h_beg * 256LL, h_loc * 256LL,
                                      &a.linear_gate, stage, stream) != 0 ||
                    load_kv_b_and_split(store, arena, sa + ".kv_b_proj.weight", h_full, h_beg, h_loc,
                                        &a.kv_b_proj, &a.w_uk, &a.w_uv, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -5;
                }

                // Head-sharded learnable_sink_param F32 [H_local]
                const TensorMeta* m_sk = require_tensor(store, sa + ".learnable_sink_param",
                                                        DType::F32, {h_full});
                if (!m_sk) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
                const float* h_sk = static_cast<const float*>(store.data_ptr(*m_sk));
                const size_t bytes = static_cast<size_t>(h_loc) * sizeof(float);
                a.learnable_sink = static_cast<float*>(arena.alloc(bytes, kWeightAlign));
                if (!a.learnable_sink ||
                    upload_contiguous(a.learnable_sink, h_sk + h_beg, bytes, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
            }

            // Head-sharded RowParallel TP2 o_proj [3072, H_loc * 256] (always needed for TP2 decode!)
            {
                const TensorMeta* m_o = require_tensor(store, sa + ".o_proj.weight", DType::BF16,
                                                       {kHiddenSize, h_full * 256LL});
                if (!m_o) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
                const size_t full_row_b = static_cast<size_t>(h_full) * 256ULL * 2ULL;
                const size_t loc_row_b  = static_cast<size_t>(h_loc)  * 256ULL * 2ULL;
                const size_t col_off_b  = static_cast<size_t>(h_beg)  * 256ULL * 2ULL;
                a.o_proj = arena.alloc(static_cast<size_t>(kHiddenSize) * loc_row_b, kWeightAlign);
                if (!a.o_proj ||
                    upload_col_slice_2d(a.o_proj, store.data_ptr(*m_o), kHiddenSize,
                                        full_row_b, col_off_b, loc_row_b, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -5;
                }
            }

            // 12 Sparse layers: IndexPool Compressed Indexer [REP]
            if (a.is_sparse) {
                const std::string ci = sa + ".compressed_indexer";
                IndexerLayerWeights& ix = a.indexer;
                void* p_kv = nullptr;
                void* p_kg = nullptr;
                void* p_kn = nullptr;
                void* p_ap = nullptr;
                if (load_rep_tensor(store, arena, ci + ".query_projection.weight", DType::BF16,
                                    {2048, kQLoraRank}, &ix.query_proj, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".token_key_projection.weight", DType::BF16,
                                    {kIdxHeadDim, kHiddenSize}, &ix.token_key_proj, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".token_key_norm.weight", DType::BF16,
                                    {kIdxHeadDim}, &ix.token_key_norm, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".head_weight_projection.weight", DType::BF16,
                                    {kIdxNumHeads, kHiddenSize}, &ix.head_weight_proj, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".key_value_projection.weight", DType::F32,
                                    {kIdxHeadDim, kIdxHeadDim}, &p_kv, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".key_gate_projection.weight", DType::F32,
                                    {kIdxHeadDim, kIdxHeadDim}, &p_kg, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".key_norm.weight", DType::F32,
                                    {kIdxHeadDim}, &p_kn, stage, stream) != 0 ||
                    load_rep_tensor(store, arena, ci + ".intra_group_ape", DType::F32,
                                    {kIdxCompressRatio, kIdxHeadDim}, &p_ap, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -6;
                }
                ix.key_value_proj  = static_cast<float*>(p_kv);
                ix.key_gate_proj   = static_cast<float*>(p_kg);
                ix.key_norm        = static_cast<float*>(p_kn);
                ix.intra_group_ape = static_cast<float*>(p_ap);
            }
        }

        // 2c. Engram GPU Projection & Norm Weights (Layers {1, 11, 21, 31})
        if (lw.has_engram) {
            const int slot = kLayerToEngramIdx[l];
            const std::string eg = p + ".engram_layer";
            EngramLayerGpuWeights& ew = lw.engram;

            ew.head_count = kEngramNumHeads / tp; // 8 at TP=2
            ew.head_begin = rank * ew.head_count;

            if (!require_tensor(store, eg + ".lookup_table", DType::I32, {kEngramLookupTableLen})) {
                free_model_weights_rank(out_w);
                return -7;
            }
            if (cfg.load_engram_tables) {
                const int64_t exp_rows = kEngramTotalRows[slot];
                if (!require_tensor(store, eg + ".multi_head_embedding.embedding.weight",
                                    DType::F8_E4M3, {exp_rows, kEngramHeadDim}) ||
                    !require_tensor(store, eg + ".multi_head_embedding.embedding.weight_scale_inv",
                                    DType::BF16, {exp_rows})) {
                    free_model_weights_rank(out_w);
                    return -7;
                }
            }

            // Stack norm_key [4, 3072], norm_query [4, 3072], hc_scales [4, 3072] + pre_gamma [3072]
            auto stack_4x3072 = [&](const std::string& pfx, const std::string& sfx, void** out_p) -> int {
                const size_t row_b = static_cast<size_t>(kHiddenSize) * 2ULL;
                const size_t tot_b = 4ULL * row_b;
                *out_p = arena.alloc(tot_b, kWeightAlign);
                if (!*out_p) return -1;
                for (int c = 0; c < 4; ++c) {
                    const TensorMeta* mc = require_tensor(
                        store, pfx + std::to_string(c) + sfx, DType::BF16, {kHiddenSize});
                    if (!mc) return -1;
                    std::memcpy(stage.ptr + static_cast<size_t>(c) * row_b,
                                store.data_ptr(*mc), row_b);
                }
                CUDA_CHECK_RET(cudaMemcpyAsync(*out_p, stage.ptr, tot_b,
                                               cudaMemcpyHostToDevice, stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(stream));
                return 0;
            };

            if (stack_4x3072(eg + ".norm_key.", ".weight", &ew.norm_key) != 0 ||
                stack_4x3072(eg + ".norm_query.", ".weight", &ew.norm_query) != 0 ||
                stack_4x3072(eg + ".unified_per_hc_scales.", "", &ew.hc_scales) != 0 ||
                load_rep_tensor(store, arena, eg + ".unified_pre_gamma", DType::BF16,
                                {kHiddenSize}, &ew.pre_gamma, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -7;
            }

            // Stack lookup_per_head_norms: full [16, 96] if SP2 (TP2 aliases [head_begin..]), else [head_count, 96]
            {
                const size_t row_b = static_cast<size_t>(kEngramHeadDim) * 2ULL;
                const int n_load   = sp2 ? kEngramNumHeads : ew.head_count;
                const int h_start  = sp2 ? 0 : ew.head_begin;
                const size_t tot_b = static_cast<size_t>(n_load) * row_b;
                void* d_norms = arena.alloc(tot_b, kWeightAlign);
                if (!d_norms) {
                    free_model_weights_rank(out_w);
                    return -7;
                }
                for (int h = 0; h < n_load; ++h) {
                    const int g_h = h_start + h;
                    const TensorMeta* mh = require_tensor(
                        store, eg + ".lookup_per_head_norms." + std::to_string(g_h) + ".weight",
                        DType::BF16, {kEngramHeadDim});
                    if (!mh) {
                        free_model_weights_rank(out_w);
                        return -7;
                    }
                    std::memcpy(stage.ptr + static_cast<size_t>(h) * row_b, store.data_ptr(*mh), row_b);
                }
                CUDA_CHECK_RET(cudaMemcpyAsync(d_norms, stage.ptr, tot_b,
                                               cudaMemcpyHostToDevice, stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(stream));

                if (sp2) {
                    lw.sp2.engram_full.per_head_norms = d_norms;
                    ew.per_head_norms = static_cast<uint8_t*>(d_norms) + static_cast<size_t>(ew.head_begin) * row_b;
                } else {
                    ew.per_head_norms = d_norms;
                }
            }

            // Helper to stack key_projs.0..3 + value_proj sliced to [hb .. hb + hc)
            auto load_engram_proj = [&](int hb, int hc, void** out_p) -> int {
                const size_t full_row_b = static_cast<size_t>(kEngramTotalDim) * 2ULL;
                const size_t loc_row_b  = static_cast<size_t>(hc) * kEngramHeadDim * 2ULL;
                const size_t col_off_b  = static_cast<size_t>(hb) * kEngramHeadDim * 2ULL;
                const size_t mat_b      = static_cast<size_t>(kHiddenSize) * loc_row_b;
                const size_t tot_b      = 5ULL * mat_b; // <= 45 MiB < 64 MiB

                *out_p = arena.alloc(tot_b, kWeightAlign);
                if (!*out_p) return -1;
                for (int m = 0; m < 5; ++m) {
                    const std::string wname = (m < 4)
                        ? (eg + ".key_projs." + std::to_string(m) + ".weight")
                        : (eg + ".value_proj.weight");
                    const TensorMeta* mw = require_tensor(store, wname, DType::BF16,
                                                          {kHiddenSize, kEngramTotalDim});
                    if (!mw) return -1;
                    const uint8_t* src = static_cast<const uint8_t*>(store.data_ptr(*mw));
                    uint8_t* dst = stage.ptr + static_cast<size_t>(m) * mat_b;
                    for (int r = 0; r < kHiddenSize; ++r) {
                        std::memcpy(dst + static_cast<size_t>(r) * loc_row_b,
                                    src + static_cast<size_t>(r) * full_row_b + col_off_b,
                                    loc_row_b);
                    }
                }
                CUDA_CHECK_RET(cudaMemcpyAsync(*out_p, stage.ptr, tot_b,
                                               cudaMemcpyHostToDevice, stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(stream));
                return 0;
            };

            if (load_engram_proj(ew.head_begin, ew.head_count, &ew.proj_weight) != 0) {
                free_model_weights_rank(out_w);
                return -7;
            }
            if (sp2) {
                if (load_engram_proj(0, kEngramNumHeads, &lw.sp2.engram_full.proj_weight) != 0) {
                    free_model_weights_rank(out_w);
                    return -7;
                }
            }

            // Stack biases [15360] BF16: TP2 Rank 0 only (nullptr on Rank 1); SP2 non-null on BOTH GPUs!
            {
                const size_t row_b   = static_cast<size_t>(kHiddenSize) * 2ULL;
                const size_t tot_b   = 5ULL * row_b;
                const bool need_bias = sp2 || (tp == 1) || (rank == 0);
                for (int m = 0; m < 5; ++m) {
                    const std::string bname = (m < 4)
                        ? (eg + ".key_projs." + std::to_string(m) + ".bias")
                        : (eg + ".value_proj.bias");
                    const TensorMeta* mb = require_tensor(store, bname, DType::BF16, {kHiddenSize});
                    if (!mb) {
                        free_model_weights_rank(out_w);
                        return -7;
                    }
                    if (need_bias) {
                        std::memcpy(stage.ptr + static_cast<size_t>(m) * row_b,
                                    store.data_ptr(*mb), row_b);
                    }
                }
                void* d_bias = nullptr;
                if (need_bias) {
                    d_bias = arena.alloc(tot_b, kWeightAlign);
                    if (!d_bias) {
                        free_model_weights_rank(out_w);
                        return -7;
                    }
                    CUDA_CHECK_RET(cudaMemcpyAsync(d_bias, stage.ptr, tot_b,
                                                   cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK_RET(cudaStreamSynchronize(stream));
                }
                ew.proj_bias = (tp == 1 || rank == 0) ? d_bias : nullptr;
                if (sp2) {
                    lw.sp2.engram_full.proj_bias  = d_bias; // Non-null on BOTH GPUs in SP2!
                    lw.sp2.engram_full.norm_key   = ew.norm_key;
                    lw.sp2.engram_full.norm_query = ew.norm_query;
                    lw.sp2.engram_full.pre_gamma  = ew.pre_gamma;
                    lw.sp2.engram_full.hc_scales  = ew.hc_scales;
                    lw.sp2.engram_full.head_begin = 0;
                    lw.sp2.engram_full.head_count = kEngramNumHeads;
                }
            }
        }

        // 2d. MLP: Layer 0 Dense NVFP4 vs Layers 1..41 LatentMoE NVFP4
        if (l == 0) {
            DenseL0MlpWeights& dm = lw.dense_l0;
            if (sp2) {
                // Load full gate/up once into lw.sp2 and zero-copy alias TP2 halves into dm!
                if (load_nvfp4_linear(store, arena, p + ".mlp.gate_proj",
                                      kDenseL0Intermediate, kHiddenSize,
                                      false, false, 0, 1, &lw.sp2.shared_gate, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, p + ".mlp.up_proj",
                                      kDenseL0Intermediate, kHiddenSize,
                                      false, false, 0, 1, &lw.sp2.shared_up, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, p + ".mlp.down_proj",
                                      kHiddenSize, kDenseL0Intermediate,
                                      false, false, 0, 1, &lw.sp2.shared_down, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -8;
                }
                if (cfg.vllm_l0_max_ws2) {
                    const float max_ws2 = std::max(lw.sp2.shared_gate.weight_scale_2,
                                                   lw.sp2.shared_up.weight_scale_2);
                    lw.sp2.shared_gate.weight_scale_2 = max_ws2;
                    lw.sp2.shared_up.weight_scale_2   = max_ws2;
                }
                dm.gate_proj = slice_nvfp4_colparallel_view(lw.sp2.shared_gate, rank, tp);
                dm.up_proj   = slice_nvfp4_colparallel_view(lw.sp2.shared_up,   rank, tp);
            } else {
                if (load_nvfp4_linear(store, arena, p + ".mlp.gate_proj",
                                      kDenseL0Intermediate, kHiddenSize,
                                      tp == 2, false, rank, tp, &dm.gate_proj, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, p + ".mlp.up_proj",
                                      kDenseL0Intermediate, kHiddenSize,
                                      tp == 2, false, rank, tp, &dm.up_proj, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -8;
                }
                if (cfg.vllm_l0_max_ws2) {
                    const float max_ws2 = std::max(dm.gate_proj.weight_scale_2,
                                                   dm.up_proj.weight_scale_2);
                    if (cfg.verbose && rank == 0) {
                        log_info("[loader] L0 vllm_l0_max_ws2=true: gate_ws2=%.9g up_ws2=%.9g -> %.9g",
                                 dm.gate_proj.weight_scale_2, dm.up_proj.weight_scale_2, max_ws2);
                    }
                    dm.gate_proj.weight_scale_2 = max_ws2;
                    dm.up_proj.weight_scale_2   = max_ws2;
                }
            }

            // TP2 down_proj + post_fc2_norm
            if (load_nvfp4_linear(store, arena, p + ".mlp.down_proj",
                                  kHiddenSize, kDenseL0Intermediate,
                                  false, tp == 2, rank, tp, &dm.down_proj, stage, stream) != 0 ||
                load_rep_tensor(store, arena, p + ".mlp.post_fc2_norm.weight", DType::BF16,
                                {kHiddenSize}, &dm.post_fc2_norm, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -8;
            }
        } else {
            MoeLayerWeights& mo = lw.moe;
            const std::string mp = p + ".mlp";

            // Router gate: BF16 [512, 3072] on disk -> upcast to FP32 [512, 3072] on GPU (SPEC.md §5.2)
            {
                const TensorMeta* mg = require_tensor(store, mp + ".gate.weight", DType::BF16,
                                                      {kMoeNumExperts, kHiddenSize});
                if (!mg) {
                    free_model_weights_rank(out_w);
                    return -9;
                }
                const uint16_t* h_bf16 = static_cast<const uint16_t*>(store.data_ptr(*mg));
                const size_t n_elems = static_cast<size_t>(kMoeNumExperts) * kHiddenSize;
                const size_t bytes   = n_elems * sizeof(float);
                mo.router_gate_f32 = static_cast<float*>(arena.alloc(bytes, kWeightAlign));
                if (!mo.router_gate_f32) {
                    free_model_weights_rank(out_w);
                    return -9;
                }
                float* dst_f32 = reinterpret_cast<float*>(stage.ptr);
                for (size_t i = 0; i < n_elems; ++i) {
                    dst_f32[i] = bf16_bits_to_f32(h_bf16[i]);
                }
                CUDA_CHECK_RET(cudaMemcpyAsync(mo.router_gate_f32, stage.ptr, bytes,
                                               cudaMemcpyHostToDevice, stream));
                CUDA_CHECK_RET(cudaStreamSynchronize(stream));
            }

            void* p_bias = nullptr;
            if (load_rep_tensor(store, arena, mp + ".gate.e_score_correction_bias", DType::F32,
                                {kMoeNumExperts}, &p_bias, stage, stream) != 0 ||
                load_rep_tensor(store, arena, mp + ".routed_expert_down_proj.weight", DType::BF16,
                                {kMoeLatentSize, kHiddenSize}, &mo.latent_down_proj, stage, stream) != 0 ||
                load_rep_tensor(store, arena, mp + ".routed_expert_up_proj.weight", DType::BF16,
                                {kHiddenSize, kMoeLatentSize}, &mo.latent_up_proj, stage, stream) != 0 ||
                load_rep_tensor(store, arena, mp + ".combine_output_norm.weight", DType::BF16,
                                {kHiddenSize}, &mo.combine_out_norm, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -9;
            }
            mo.router_bias_f32 = static_cast<float*>(p_bias);

            // Shared expert (NVFP4, UNCLAMPED SwiGLU): alias ColParallel halves when SP2 enabled
            if (sp2) {
                if (load_nvfp4_linear(store, arena, mp + ".shared_experts.gate_proj",
                                      kSharedIntermediate, kHiddenSize,
                                      false, false, 0, 1, &lw.sp2.shared_gate, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, mp + ".shared_experts.up_proj",
                                      kSharedIntermediate, kHiddenSize,
                                      false, false, 0, 1, &lw.sp2.shared_up, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, mp + ".shared_experts.down_proj",
                                      kHiddenSize, kSharedIntermediate,
                                      false, false, 0, 1, &lw.sp2.shared_down, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -9;
                }
                mo.shared_gate = slice_nvfp4_colparallel_view(lw.sp2.shared_gate, rank, tp);
                mo.shared_up   = slice_nvfp4_colparallel_view(lw.sp2.shared_up,   rank, tp);
            } else {
                if (load_nvfp4_linear(store, arena, mp + ".shared_experts.gate_proj",
                                      kSharedIntermediate, kHiddenSize,
                                      tp == 2, false, rank, tp, &mo.shared_gate, stage, stream) != 0 ||
                    load_nvfp4_linear(store, arena, mp + ".shared_experts.up_proj",
                                      kSharedIntermediate, kHiddenSize,
                                      tp == 2, false, rank, tp, &mo.shared_up, stage, stream) != 0) {
                    free_model_weights_rank(out_w);
                    return -9;
                }
            }
            if (load_nvfp4_linear(store, arena, mp + ".shared_experts.down_proj",
                                  kHiddenSize, kSharedIntermediate,
                                  false, tp == 2, rank, tp, &mo.shared_down, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -9;
            }

            // 512 Routed NVFP4 experts (TP=2 sharded along intermediate dim -> N_local=768)
            float w13_gate_in = 1.0f;
            float w13_up_in   = 1.0f;
            float w2_down_in  = 1.0f;
            const bool shard_exp = (tp == 2);
            if (load_moe_experts_proj_batched(store, arena, l, "gate_proj",
                                              shard_exp, false, rank, tp,
                                              mo.experts_gate, &w13_gate_in, stage, stream) != 0 ||
                load_moe_experts_proj_batched(store, arena, l, "up_proj",
                                              shard_exp, false, rank, tp,
                                              mo.experts_up, &w13_up_in, stage, stream) != 0 ||
                load_moe_experts_proj_batched(store, arena, l, "down_proj",
                                              false, shard_exp, rank, tp,
                                              mo.experts_down, &w2_down_in, stage, stream) != 0) {
                free_model_weights_rank(out_w);
                return -10;
            }
            if (std::fabs(w13_gate_in - w13_up_in) > std::fabs(w13_gate_in) * 1e-6f + 1e-12f) {
                log_warn("[loader] layer %d w13 input_scale mismatch: gate=%.9g up=%.9g",
                         l, w13_gate_in, w13_up_in);
            }
            mo.w13_input_scale = w13_gate_in;
            mo.w2_input_scale  = w2_down_in;
        }

        if (sp2) {
            lw.sp2.valid = true;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Optional DFly2.1 5-Layer Parallel Drafter (91 BF16 tensors)
    // ------------------------------------------------------------------------
    if (dfly) {
        if (load_dfly_weights(store, arena, rank, tp, out_w->vocab_offset, out_w->vocab_local,
                              &out_w->dfly, stage, stream) != 0) {
            log_error("[loader] rank %d failed to load DFly2.1 drafter weights", rank);
            free_model_weights_rank(out_w);
            return -11;
        }
    }

    CUDA_CHECK_RET(cudaStreamSynchronize(stream));

    const double elapsed_s = (now_ms() - t0) * 1e-3;
    const double used_gib  = static_cast<double>(arena.offset) / (1024.0 * 1024.0 * 1024.0);
    log_info("[loader] rank %d (gpu %d) loaded 42L%s%s weights: %.2f GiB VRAM in %.2f s (%.1f GB/s)",
             rank, out_w->device_id,
             sp2  ? "+SP2"  : "",
             dfly ? "+DFly" : "",
             used_gib, elapsed_s,
             (elapsed_s > 1e-6) ? (used_gib * 1.073741824 / elapsed_s) : 0.0);
    return 0;
}

void free_model_weights_rank(ModelWeights* w) {
    if (!w) return;
    w->weight_arena.destroy();
    w->embed_tokens    = nullptr;
    w->hc_head_fn      = nullptr;
    w->hc_head_base    = nullptr;
    w->hc_head_scale   = nullptr;
    w->final_norm      = nullptr;
    w->lm_head         = nullptr;
    w->lm_head_is_fp32 = false;
    w->vocab_offset    = 0;
    w->vocab_local     = kVocabSize / 2;
    w->dfly            = DflyWeights{};
    for (int l = 0; l < kNumLayers; ++l) {
        w->layers[l] = LayerWeights{};
    }
}

} // namespace hy41
