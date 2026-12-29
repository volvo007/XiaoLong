// ============================================================================
// Hy4.1-flash NUMA-0 Host-RAM FP8 Engram Runtime & Async uint4 Mailbox
//   Canonical math: docs/SPEC.md §4 (0-based layers {1, 11, 21, 31})
//   - Pins 60.2385 GiB FP8 tables + BF16 weight_scale_inv in NUMA-0 DDR5 RAM
//     using Linux SYS_mbind (no libnuma-dev header required!) + THP hugepages
//   - Frozen checkpoint lookup_table[120818] extended to 120832 with pad=91804
//   - Exact 4x3 signed int64 PCG64 rolling XOR hash & 64 prime bucket counts
//   - Persistent NUMA-0 worker pool gathers contiguous 16B-aligned rows into
//     pinned staging buffers and launches async H2D copy onto engram_stream
// ============================================================================

#include "hy41/engram.h"
#include "hy41/engine.h"
#include "hy41/kernels.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#if HY41_HAS_NUMA_H
#include <numa.h>
#include <numaif.h>
#endif
#endif

namespace hy41 {

namespace detail {
int engram_add_bias_bf16_inplace(void* y_bf16,
                                 const void* bias_bf16,
                                 int M,
                                 int N,
                                 cudaStream_t s);
} // namespace detail

// Weak fallback ONLY for single-GPU unit tests (test_engram_mailbox) that do
// not link src/kernels/p2p_comm.o. In all multi-GPU binaries (hy41_sm120,
// test_oracle_tvd0), the strong symbol in p2p_comm.cu overrides this cleanly.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak))
int comm_allreduce_bf16(CommContext&, const void*, void*, int, cudaStream_t) {
    std::fprintf(stderr,
                 "[HY41 ERROR] comm_allreduce_bf16 invoked without linking p2p_comm.o\n");
    return -1;
}
#endif

namespace {

constexpr int64_t kEngramOffsets[kNumEngramLayers][kEngramNumHeads] = {
    {
        engram_col_offset(0, 0),  engram_col_offset(0, 1),  engram_col_offset(0, 2),  engram_col_offset(0, 3),
        engram_col_offset(0, 4),  engram_col_offset(0, 5),  engram_col_offset(0, 6),  engram_col_offset(0, 7),
        engram_col_offset(0, 8),  engram_col_offset(0, 9),  engram_col_offset(0, 10), engram_col_offset(0, 11),
        engram_col_offset(0, 12), engram_col_offset(0, 13), engram_col_offset(0, 14), engram_col_offset(0, 15)
    },
    {
        engram_col_offset(1, 0),  engram_col_offset(1, 1),  engram_col_offset(1, 2),  engram_col_offset(1, 3),
        engram_col_offset(1, 4),  engram_col_offset(1, 5),  engram_col_offset(1, 6),  engram_col_offset(1, 7),
        engram_col_offset(1, 8),  engram_col_offset(1, 9),  engram_col_offset(1, 10), engram_col_offset(1, 11),
        engram_col_offset(1, 12), engram_col_offset(1, 13), engram_col_offset(1, 14), engram_col_offset(1, 15)
    },
    {
        engram_col_offset(2, 0),  engram_col_offset(2, 1),  engram_col_offset(2, 2),  engram_col_offset(2, 3),
        engram_col_offset(2, 4),  engram_col_offset(2, 5),  engram_col_offset(2, 6),  engram_col_offset(2, 7),
        engram_col_offset(2, 8),  engram_col_offset(2, 9),  engram_col_offset(2, 10), engram_col_offset(2, 11),
        engram_col_offset(2, 12), engram_col_offset(2, 13), engram_col_offset(2, 14), engram_col_offset(2, 15)
    },
    {
        engram_col_offset(3, 0),  engram_col_offset(3, 1),  engram_col_offset(3, 2),  engram_col_offset(3, 3),
        engram_col_offset(3, 4),  engram_col_offset(3, 5),  engram_col_offset(3, 6),  engram_col_offset(3, 7),
        engram_col_offset(3, 8),  engram_col_offset(3, 9),  engram_col_offset(3, 10), engram_col_offset(3, 11),
        engram_col_offset(3, 12), engram_col_offset(3, 13), engram_col_offset(3, 14), engram_col_offset(3, 15)
    }
};

inline void compute_token_hashes_inline(const int32_t* lookup_table_120832,
                                        int layer_slot,
                                        int32_t t_m2,
                                        int32_t t_m1,
                                        int32_t t_0,
                                        int32_t out_buckets[kEngramNumHeads],
                                        uint8_t& out_valid)
{
    const bool skip = (t_0 < 0 || t_0 >= kVocabSize ||
                       t_0 == kTokPad || t_0 == kTokImagePad || t_0 == kTokVideoPad);
    out_valid = skip ? 0u : 1u;
    if (skip) {
        for (int c = 0; c < kEngramNumHeads; ++c) {
            out_buckets[c] = -1;
        }
        return;
    }

    const int32_t raw_seq[3] = {t_0, t_m1, t_m2};
    const int64_t* mult = kEngramMultipliers[layer_slot];
    const int64_t* primes = kEngramPrimes[layer_slot];
    const int64_t* offsets = kEngramOffsets[layer_slot];

    int64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < kEngramMaxNgram; ++shift) {
        const int32_t raw = raw_seq[shift];
        int64_t val = static_cast<int64_t>(kEngramPadId);
        if (raw < 0 || raw >= kVocabSize) {
            blocked = true;
        } else if (!blocked) {
            val = static_cast<int64_t>(lookup_table_120832[raw]);
        }
        rolling ^= (val * mult[shift]);
        if (shift > 0) {
            const int col_base = (shift - 1) * kEngramHeadsPerOrder;
            for (int h = 0; h < kEngramHeadsPerOrder; ++h) {
                const int col = col_base + h;
                const int64_t P = primes[col];
                int64_t rem = rolling % P;
                if (rem < 0) rem += P;
                out_buckets[col] = static_cast<int32_t>(rem + offsets[col]);
            }
        }
    }
}

#if defined(__linux__)
std::vector<int> parse_numa_cpulist(int numa_node) {
    std::vector<int> cpus;
    std::string path = "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream f(path);
    std::string line;
    if (!f || !std::getline(f, line)) {
        return cpus;
    }
    size_t pos = 0;
    while (pos < line.size()) {
        size_t comma = line.find(',', pos);
        std::string tok = (comma == std::string::npos) ? line.substr(pos) : line.substr(pos, comma - pos);
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            if (!tok.empty()) cpus.push_back(std::atoi(tok.c_str()));
        } else {
            int lo = std::atoi(tok.substr(0, dash).c_str());
            int hi = std::atoi(tok.substr(dash + 1).c_str());
            for (int c = lo; c <= hi; ++c) cpus.push_back(c);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return cpus;
}

void pin_current_thread_to_cpu(int cpu_id) {
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void bind_memory_to_numa_node(void* ptr, size_t len, int numa_node) {
    if (!ptr || len == 0 || numa_node < 0 || numa_node >= 64) return;
#if defined(MADV_HUGEPAGE)
    madvise(ptr, len, MADV_HUGEPAGE);
#endif
    unsigned long nodemask = 1UL << static_cast<unsigned int>(numa_node);
#if HY41_HAS_NUMA_H
    long rc = mbind(ptr, len, MPOL_BIND, &nodemask, 64, MPOL_MF_MOVE);
#elif defined(SYS_mbind)
    constexpr int kMpolBind = 2;
    constexpr unsigned int kMpolMfMove = 2u;
    long rc = syscall(SYS_mbind, ptr, len, kMpolBind, &nodemask, 64UL, kMpolMfMove);
#else
    long rc = 0;
#endif
    if (rc != 0) {
        std::fprintf(stderr,
                     "[HY41 Engram] Notice: mbind(node=%d, %.2f GiB) returned errno=%d (%s); continuing with OS NUMA policy.\n",
                     numa_node, static_cast<double>(len) / (1024.0 * 1024.0 * 1024.0),
                     errno, std::strerror(errno));
    }
}
#endif

} // namespace

// ============================================================================
// EngramHostRuntime Implementation
// ============================================================================
struct EngramHostRuntime {
    static constexpr int kMaxRanks = 2;
    static constexpr size_t kSyntheticRows = 65536;

    int  numa_node            = 0;
    int  num_workers          = 16;
    int  max_tokens_per_chunk = 8192;
    bool synthetic_mode       = false;

    // Extended lookup table [120832]: indices [120818..120831] filled with kEngramPadId (91804)
    int32_t lookup_table[kVocabSize];

    // Single NUMA-0 mmap'd backing slab for all 4 FP8 Engram tables + BF16 weight_scale_inv
    void*     numa_slab       = nullptr;
    size_t    numa_slab_bytes = 0;
    uint8_t*  fp8_tables[kNumEngramLayers]  = {};
    uint16_t* inv_scales[kNumEngramLayers]  = {};
    size_t    layer_rows[kNumEngramLayers]  = {};

    // Per-(rank, layer_slot) pinned uint4-aligned host staging buffers for PCIe Gen5 H2D DMA
    struct PinnedStage {
        uint8_t*  h_fp8        = nullptr; // [max_tokens, 16, 96]
        uint16_t* h_inv_scale  = nullptr; // [max_tokens, 16]
        uint8_t*  h_valid_mask = nullptr; // [max_tokens]
        bool      in_flight    = false;
    };
    PinnedStage pinned[kMaxRanks][kNumEngramLayers];

    // Persistent NUMA-0 worker pool for large-M prefill gather
    struct GatherJob {
        int            layer_slot   = 0;
        int            head_begin   = 0;
        int            head_count   = 8;
        int            M            = 0;
        const int32_t* ctx3_tokens  = nullptr;
        uint8_t*       dst_fp8      = nullptr;
        uint16_t*      dst_inv      = nullptr;
        uint8_t*       dst_valid    = nullptr;
    };

    std::mutex              job_mu;
    std::mutex              pool_mu;
    std::condition_variable pool_cv;
    std::condition_variable done_cv;
    GatherJob               cur_job;
    uint64_t                job_epoch    = 0;
    int                     active_left  = 0;
    bool                    shutdown     = false;
    std::vector<std::thread> workers;

    void gather_token_range(const GatherJob& job, int t_begin, int t_end) const {
        const uint8_t* tbl = fp8_tables[job.layer_slot];
        const uint16_t* inv = inv_scales[job.layer_slot];
        const size_t nrows = layer_rows[job.layer_slot];
        const int h0 = job.head_begin;
        const int hc = job.head_count;

        int32_t buckets[kEngramNumHeads];
        for (int m = t_begin; m < t_end; ++m) {
            uint8_t valid = 0;
            compute_token_hashes_inline(lookup_table,
                                        job.layer_slot,
                                        job.ctx3_tokens[m * 3 + 0],
                                        job.ctx3_tokens[m * 3 + 1],
                                        job.ctx3_tokens[m * 3 + 2],
                                        buckets,
                                        valid);
            job.dst_valid[m] = valid;
            uint8_t* row_fp8_base = job.dst_fp8 + static_cast<size_t>(m) * hc * kEngramHeadDim;
            uint16_t* row_inv_base = job.dst_inv + static_cast<size_t>(m) * hc;

            for (int h = 0; h < hc; ++h) {
                const int32_t b = buckets[h0 + h];
                uint8_t* dst_fp8 = row_fp8_base + static_cast<size_t>(h) * kEngramHeadDim;
                if (!valid || b < 0) {
                    std::memset(dst_fp8, 0, kEngramHeadDim);
                    row_inv_base[h] = 0u;
                } else {
                    const size_t ridx = synthetic_mode
                        ? (static_cast<size_t>(b) % nrows)
                        : static_cast<size_t>(b);
                    if (ridx < nrows) {
                        std::memcpy(dst_fp8, tbl + ridx * kEngramHeadDim, kEngramHeadDim);
                        row_inv_base[h] = inv[ridx];
                    } else {
                        std::memset(dst_fp8, 0, kEngramHeadDim);
                        row_inv_base[h] = 0u;
                    }
                }
            }
        }
    }

    void worker_loop(int worker_idx, int cpu_id) {
#if defined(__linux__)
        pin_current_thread_to_cpu(cpu_id);
#else
        (void)cpu_id;
#endif
        uint64_t seen_epoch = 0;
        for (;;) {
            GatherJob job;
            int nworkers = static_cast<int>(workers.size());
            {
                std::unique_lock<std::mutex> lk(pool_mu);
                pool_cv.wait(lk, [&]() { return shutdown || job_epoch > seen_epoch; });
                if (shutdown) return;
                seen_epoch = job_epoch;
                job = cur_job;
            }
            const int chunk = (job.M + nworkers - 1) / nworkers;
            const int t_begin = worker_idx * chunk;
            const int t_end = std::min(job.M, t_begin + chunk);
            if (t_begin < t_end) {
                gather_token_range(job, t_begin, t_end);
            }
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                if (--active_left == 0) {
                    done_cv.notify_one();
                }
            }
        }
    }

    void dispatch_gather(const GatherJob& job) {
        if (job.M <= 64 || workers.empty()) {
            gather_token_range(job, 0, job.M);
            return;
        }
        std::lock_guard<std::mutex> serial_lk(job_mu);
        {
            std::lock_guard<std::mutex> lk(pool_mu);
            cur_job = job;
            active_left = static_cast<int>(workers.size());
            ++job_epoch;
        }
        pool_cv.notify_all();
        {
            std::unique_lock<std::mutex> lk(pool_mu);
            done_cv.wait(lk, [&]() { return active_left == 0; });
        }
    }
};

// ============================================================================
// Public API Implementations (include/hy41/engram.h)
// ============================================================================

void engram_compute_hashes_cpu(const int32_t* lookup_table_120832,
                               int layer_slot,
                               const int32_t* ctx3_tokens,
                               int M,
                               int32_t* out_buckets_16,
                               uint8_t* out_valid_mask)
{
    if (!lookup_table_120832 || !ctx3_tokens || !out_buckets_16 || !out_valid_mask) return;
    if (layer_slot < 0 || layer_slot >= kNumEngramLayers || M <= 0) return;

    for (int m = 0; m < M; ++m) {
        uint8_t valid = 0u;
        compute_token_hashes_inline(lookup_table_120832,
                                    layer_slot,
                                    ctx3_tokens[m * 3 + 0],
                                    ctx3_tokens[m * 3 + 1],
                                    ctx3_tokens[m * 3 + 2],
                                    out_buckets_16 + static_cast<size_t>(m) * kEngramNumHeads,
                                    valid);
        out_valid_mask[m] = valid;
    }
}

int engram_host_init(EngramHostRuntime** out_rt,
                     const char* model_dir,
                     int numa_node,
                     int num_workers,
                     int max_tokens_per_chunk,
                     bool skip_table_load)
{
    if (!out_rt) return -1;
    *out_rt = nullptr;

    auto* rt = new EngramHostRuntime();
    rt->numa_node = numa_node;
    rt->num_workers = std::max(1, std::min(num_workers, 32));
    rt->max_tokens_per_chunk = std::max(1, max_tokens_per_chunk);
    rt->synthetic_mode = skip_table_load;

    // 1. Allocate pinned host staging buffers per (rank, layer_slot)
    const size_t fp8_stage_bytes = align_up(
        static_cast<size_t>(rt->max_tokens_per_chunk) * kEngramNumHeads * kEngramHeadDim, 64);
    const size_t inv_stage_bytes = align_up(
        static_cast<size_t>(rt->max_tokens_per_chunk) * kEngramNumHeads * sizeof(uint16_t), 64);
    const size_t mask_stage_bytes = align_up(static_cast<size_t>(rt->max_tokens_per_chunk), 64);

    for (int r = 0; r < EngramHostRuntime::kMaxRanks; ++r) {
        for (int s = 0; s < kNumEngramLayers; ++s) {
            auto& p = rt->pinned[r][s];
            if (cudaHostAlloc(reinterpret_cast<void**>(&p.h_fp8), fp8_stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&p.h_inv_scale), inv_stage_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&p.h_valid_mask), mask_stage_bytes, cudaHostAllocDefault) != cudaSuccess) {
                std::fprintf(stderr, "[HY41 Engram] Failed to allocate pinned host staging buffers.\n");
                engram_host_destroy(rt);
                return -1;
            }
        }
    }

    // 2. Compute total NUMA-0 slab bytes
    size_t total_slab = 0;
    size_t fp8_offs[kNumEngramLayers];
    size_t inv_offs[kNumEngramLayers];
    for (int s = 0; s < kNumEngramLayers; ++s) {
        rt->layer_rows[s] = skip_table_load
            ? EngramHostRuntime::kSyntheticRows
            : static_cast<size_t>(kEngramTotalRows[s]);
        fp8_offs[s] = total_slab;
        total_slab += align_up(rt->layer_rows[s] * kEngramHeadDim, 4096);
        inv_offs[s] = total_slab;
        total_slab += align_up(rt->layer_rows[s] * sizeof(uint16_t), 4096);
    }

    void* slab = mmap(nullptr, total_slab, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (slab == MAP_FAILED) {
        std::fprintf(stderr, "[HY41 Engram] mmap(%.2f GiB) failed: %s\n",
                     static_cast<double>(total_slab) / (1024.0 * 1024.0 * 1024.0),
                     std::strerror(errno));
        engram_host_destroy(rt);
        return -1;
    }
    rt->numa_slab = slab;
    rt->numa_slab_bytes = total_slab;
#if defined(__linux__)
    bind_memory_to_numa_node(slab, total_slab, numa_node);
#endif

    for (int s = 0; s < kNumEngramLayers; ++s) {
        rt->fp8_tables[s] = reinterpret_cast<uint8_t*>(slab) + fp8_offs[s];
        rt->inv_scales[s] = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(slab) + inv_offs[s]);
    }

    // 3. Populate lookup_table[120832] and the 4 FP8 Engram tables
    if (skip_table_load) {
        // Deterministic synthetic tables for lightweight unit testing (zero disk I/O)
        for (int i = 0; i < kVocabSize; ++i) {
            rt->lookup_table[i] = i % kEngramCompressedVocab;
        }
        rt->lookup_table[kTokPad] = kEngramPadId;
        for (int i = kEngramLookupTableLen; i < kVocabSize; ++i) {
            rt->lookup_table[i] = kEngramPadId;
        }
        // Populate synthetic FP8 values (normal non-NaN E4M3FN codes) & BF16 inv scales (~0.25..1.0)
        for (int s = 0; s < kNumEngramLayers; ++s) {
            uint8_t* tbl = rt->fp8_tables[s];
            uint16_t* inv = rt->inv_scales[s];
            for (size_t r = 0; r < rt->layer_rows[s]; ++r) {
                uint32_t seed = static_cast<uint32_t>(r * 2654435761u + static_cast<uint32_t>(s) * 97u + 13u);
                // BF16 0.25f = 0x3E80, 0.5f = 0x3F00, 1.0f = 0x3F80
                inv[r] = static_cast<uint16_t>(0x3E80u + ((seed >> 24) & 0x7Fu));
                for (int d = 0; d < kEngramHeadDim; ++d) {
                    seed = seed * 1664525u + 1013904223u;
                    uint8_t sign = static_cast<uint8_t>((seed >> 31) & 1u);
                    // Exponent in [3..10], mantissa in [0..7] -> safe normal FP8 range
                    uint8_t exp = static_cast<uint8_t>(3u + ((seed >> 27) & 7u));
                    uint8_t mant = static_cast<uint8_t>((seed >> 24) & 7u);
                    tbl[r * kEngramHeadDim + d] = static_cast<uint8_t>((sign << 7) | (exp << 3) | mant);
                }
            }
        }
    } else {
        if (!model_dir || model_dir[0] == '\0') {
            std::fprintf(stderr, "[HY41 Engram] model_dir is null/empty.\n");
            engram_host_destroy(rt);
            return -1;
        }

        WeightStore store;
        if (store.open(model_dir) != 0) {
            std::fprintf(stderr, "[HY41 Engram] Failed to open WeightStore at %s\n", model_dir);
            engram_host_destroy(rt);
            return -1;
        }

        // Load canonical lookup_table[120818] (identical across all 4 Engram layers)
        const TensorMeta* lt_meta = store.find("model.layers.1.engram_layer.lookup_table");
        if (!lt_meta || lt_meta->dtype != DType::I32 || lt_meta->shape.size() != 1 ||
            lt_meta->shape[0] != kEngramLookupTableLen) {
            std::fprintf(stderr, "[HY41 Engram] Missing or invalid model.layers.1.engram_layer.lookup_table\n");
            store.close();
            engram_host_destroy(rt);
            return -1;
        }
        const int32_t* lt_src = reinterpret_cast<const int32_t*>(store.data_ptr(*lt_meta));
        std::memcpy(rt->lookup_table, lt_src, static_cast<size_t>(kEngramLookupTableLen) * sizeof(int32_t));
        const int32_t pad_mapped = rt->lookup_table[kTokPad];
        if (pad_mapped != kEngramPadId) {
            std::fprintf(stderr, "[HY41 Engram] Warning: lookup_table[120002]=%d (expected %d)\n",
                         pad_mapped, kEngramPadId);
        }
        for (int i = kEngramLookupTableLen; i < kVocabSize; ++i) {
            rt->lookup_table[i] = pad_mapped;
        }

        // Validate all 4 Engram FP8 shards before parallel NUMA-0 copy
        const void* src_fp8[kNumEngramLayers] = {};
        const void* src_inv[kNumEngramLayers] = {};
        size_t bytes_fp8[kNumEngramLayers] = {};
        size_t bytes_inv[kNumEngramLayers] = {};

        for (int s = 0; s < kNumEngramLayers; ++s) {
            const int lid = kEngramLayerIds[s];
            std::string prefix = "model.layers." + std::to_string(lid) +
                                 ".engram_layer.multi_head_embedding.embedding.";
            const TensorMeta* w_meta = store.find(prefix + "weight");
            const TensorMeta* sc_meta = store.find(prefix + "weight_scale_inv");
            if (!w_meta || !sc_meta) {
                std::fprintf(stderr, "[HY41 Engram] Missing Engram tensors for layer %d\n", lid);
                store.close();
                engram_host_destroy(rt);
                return -1;
            }
            if (w_meta->dtype != DType::F8_E4M3 || w_meta->shape.size() != 2 ||
                w_meta->shape[0] != kEngramTotalRows[s] || w_meta->shape[1] != kEngramHeadDim ||
                sc_meta->dtype != DType::BF16 || sc_meta->shape.size() != 1 ||
                sc_meta->shape[0] != kEngramTotalRows[s]) {
                std::fprintf(stderr, "[HY41 Engram] Shape/dtype mismatch for layer %d Engram table\n", lid);
                store.close();
                engram_host_destroy(rt);
                return -1;
            }
            src_fp8[s] = store.data_ptr(*w_meta);
            src_inv[s] = store.data_ptr(*sc_meta);
            bytes_fp8[s] = static_cast<size_t>(w_meta->nbytes);
            bytes_inv[s] = static_cast<size_t>(sc_meta->nbytes);
        }

        // Parallel NUMA-0 first-touch copy across 4 shards (with NUMA-0 CPU affinity)
#if defined(__linux__)
        std::vector<int> numa_cpus = parse_numa_cpulist(numa_node);
#endif
        const int copy_threads = std::min(16, std::max(4, rt->num_workers));
        std::vector<std::thread> loaders;
        loaders.reserve(static_cast<size_t>(copy_threads));

        // 4 shards x (copy_threads / 4) threads per shard for striped sequential copy
        const int threads_per_shard = std::max(1, copy_threads / kNumEngramLayers);
        for (int s = 0; s < kNumEngramLayers; ++s) {
            for (int t = 0; t < threads_per_shard; ++t) {
                int cpu_id = -1;
#if defined(__linux__)
                const int tidx = s * threads_per_shard + t;
                if (!numa_cpus.empty()) cpu_id = numa_cpus[static_cast<size_t>(tidx) % numa_cpus.size()];
#endif
                loaders.emplace_back([&, s, t, threads_per_shard, cpu_id]() {
#if defined(__linux__)
                    pin_current_thread_to_cpu(cpu_id);
#else
                    (void)cpu_id;
#endif
                    const size_t fp8_chunk = (bytes_fp8[s] + threads_per_shard - 1) / threads_per_shard;
                    const size_t fp8_lo = static_cast<size_t>(t) * fp8_chunk;
                    const size_t fp8_hi = std::min(bytes_fp8[s], fp8_lo + fp8_chunk);
                    if (fp8_lo < fp8_hi) {
                        std::memcpy(rt->fp8_tables[s] + fp8_lo,
                                    reinterpret_cast<const uint8_t*>(src_fp8[s]) + fp8_lo,
                                    fp8_hi - fp8_lo);
                    }
                    const size_t inv_chunk = (bytes_inv[s] + threads_per_shard - 1) / threads_per_shard;
                    const size_t inv_lo = static_cast<size_t>(t) * inv_chunk;
                    const size_t inv_hi = std::min(bytes_inv[s], inv_lo + inv_chunk);
                    if (inv_lo < inv_hi) {
                        std::memcpy(reinterpret_cast<uint8_t*>(rt->inv_scales[s]) + inv_lo,
                                    reinterpret_cast<const uint8_t*>(src_inv[s]) + inv_lo,
                                    inv_hi - inv_lo);
                    }
                });
            }
        }
        for (auto& th : loaders) th.join();

        // Release OS page cache of mmap'd Engram shards immediately so peak host RAM stays ~65 GiB!
        store.advise_dontneed_all();
        store.close();
    }

    // 4. Launch persistent NUMA-0 gather worker pool
#if defined(__linux__)
    std::vector<int> pool_cpus = parse_numa_cpulist(numa_node);
#endif
    rt->workers.reserve(static_cast<size_t>(rt->num_workers));
    for (int w = 0; w < rt->num_workers; ++w) {
        int cpu_id = -1;
#if defined(__linux__)
        if (!pool_cpus.empty()) cpu_id = pool_cpus[static_cast<size_t>(w) % pool_cpus.size()];
#endif
        rt->workers.emplace_back([rt, w, cpu_id]() { rt->worker_loop(w, cpu_id); });
    }

    *out_rt = rt;
    return 0;
}

void engram_host_destroy(EngramHostRuntime* rt) {
    if (!rt) return;

    {
        std::lock_guard<std::mutex> lk(rt->pool_mu);
        rt->shutdown = true;
    }
    rt->pool_cv.notify_all();
    for (auto& th : rt->workers) {
        if (th.joinable()) th.join();
    }
    rt->workers.clear();

    for (int r = 0; r < EngramHostRuntime::kMaxRanks; ++r) {
        for (int s = 0; s < kNumEngramLayers; ++s) {
            auto& p = rt->pinned[r][s];
            if (p.h_fp8) { cudaFreeHost(p.h_fp8); p.h_fp8 = nullptr; }
            if (p.h_inv_scale) { cudaFreeHost(p.h_inv_scale); p.h_inv_scale = nullptr; }
            if (p.h_valid_mask) { cudaFreeHost(p.h_valid_mask); p.h_valid_mask = nullptr; }
        }
    }

    if (rt->numa_slab && rt->numa_slab != MAP_FAILED) {
        munmap(rt->numa_slab, rt->numa_slab_bytes);
        rt->numa_slab = nullptr;
        rt->numa_slab_bytes = 0;
    }

    delete rt;
}

int engram_prefetch_async(EngramHostRuntime* rt,
                          int rank,
                          int layer_slot,
                          int head_begin,
                          int head_count,
                          const int32_t* h_ctx3_tokens,
                          int M,
                          EngramGpuStage* stage,
                          cudaStream_t copy_stream)
{
    if (!rt || !h_ctx3_tokens || !stage) return -1;
    if (rank < 0 || rank >= EngramHostRuntime::kMaxRanks) return -1;
    if (layer_slot < 0 || layer_slot >= kNumEngramLayers) return -1;
    if (head_begin < 0 || head_count <= 0 || head_begin + head_count > kEngramNumHeads) return -1;
    if (M <= 0 || M > rt->max_tokens_per_chunk) return -1;

    auto& pin = rt->pinned[rank][layer_slot];
    if (pin.in_flight && stage->ready_ev != nullptr) {
        cudaError_t q = cudaEventQuery(stage->ready_ev);
        if (q == cudaErrorNotReady) {
            CUDA_CHECK_RET(cudaEventSynchronize(stage->ready_ev));
        }
        pin.in_flight = false;
    }

    EngramHostRuntime::GatherJob job;
    job.layer_slot = layer_slot;
    job.head_begin = head_begin;
    job.head_count = head_count;
    job.M = M;
    job.ctx3_tokens = h_ctx3_tokens;
    job.dst_fp8 = pin.h_fp8;
    job.dst_inv = pin.h_inv_scale;
    job.dst_valid = pin.h_valid_mask;
    rt->dispatch_gather(job);

    const size_t fp8_bytes = static_cast<size_t>(M) * head_count * kEngramHeadDim;
    const size_t inv_bytes = static_cast<size_t>(M) * head_count * sizeof(uint16_t);
    const size_t mask_bytes = static_cast<size_t>(M);

    CUDA_CHECK_RET(cudaMemcpyAsync(stage->d_fp8, pin.h_fp8, fp8_bytes,
                                   cudaMemcpyHostToDevice, copy_stream));
    CUDA_CHECK_RET(cudaMemcpyAsync(stage->d_inv_scale, pin.h_inv_scale, inv_bytes,
                                   cudaMemcpyHostToDevice, copy_stream));
    CUDA_CHECK_RET(cudaMemcpyAsync(stage->d_valid_mask, pin.h_valid_mask, mask_bytes,
                                   cudaMemcpyHostToDevice, copy_stream));

    if (stage->ready_ev != nullptr) {
        CUDA_CHECK_RET(cudaEventRecord(stage->ready_ev, copy_stream));
        pin.in_flight = true;
    }

    stage->num_tokens = M;
    stage->head_begin = head_begin;
    stage->head_count = head_count;
    return 0;
}

int engram_wait_and_apply_gpu(const EngramGpuStage& stage,
                              const EngramLayerGpuWeights& w,
                              CublasLtContext* lt,
                              CommContext* comm,
                              void* R_h4_bf16,
                              void* scratch_bf16,
                              cudaStream_t compute_stream)
{
    const int M = stage.num_tokens;
    if (M <= 0) return 0;
    if (!lt || !R_h4_bf16 || !scratch_bf16) return -1;

    if (stage.ready_ev != nullptr) {
        CUDA_CHECK_RET(cudaStreamWaitEvent(compute_stream, stage.ready_ev, 0));
    }

    // scratch_bf16 layout: [M, 1536] d_e_bf16 | [M, 15360] d_proj_bf16
    uint16_t* d_e_bf16 = reinterpret_cast<uint16_t*>(scratch_bf16);
    uint16_t* d_proj_bf16 = d_e_bf16 + static_cast<size_t>(M) * kEngramTotalDim;

    // 1. FP8 * BF16 weight_scale_inv dequant + 96-dim per-head RMSNorm (eps = FLT_EPSILON!)
    int rc = engram_dequant_perhead_norm(stage.d_fp8,
                                         stage.d_inv_scale,
                                         w.per_head_norms,
                                         d_e_bf16,
                                         M,
                                         stage.head_count,
                                         compute_stream);
    if (rc != 0) return rc;

    // 2. Stacked [15360, head_count * 96] BF16 projection ([K0, K1, K2, K3, V])
    rc = cublaslt_bf16_gemm(lt,
                            w.proj_weight,
                            d_e_bf16,
                            d_proj_bf16,
                            M,
                            kEngramProjOutDim,
                            stage.head_count * kEngramHeadDim,
                            /*out_fp32=*/false,
                            /*beta=*/0.0f,
                            compute_stream);
    if (rc != 0) return rc;

    // 3. Add stacked projection bias (Rank 0 only in TP2, or both in SP2)
    if (w.proj_bias != nullptr) {
        rc = detail::engram_add_bias_bf16_inplace(d_proj_bf16,
                                                  w.proj_bias,
                                                  M,
                                                  kEngramProjOutDim,
                                                  compute_stream);
        if (rc != 0) return rc;
    }

    // 4. TP2 BAR1-safe AllReduce over [M, 15360] when sharded across 2 ranks (head_count == 8)
    if (comm != nullptr && stage.head_count < kEngramNumHeads) {
        rc = comm_allreduce_bf16(*comm,
                                 d_proj_bf16,
                                 d_proj_bf16,
                                 M * kEngramProjOutDim,
                                 compute_stream);
        if (rc != 0) return rc;
    }

    // 5. 4-Stream iHC gated residual update in-place on R_h4_bf16 [M, 4, 3072] (eps = FLT_EPSILON!)
    return engram_dequant_gate_ihc_add(R_h4_bf16,
                                       d_proj_bf16,
                                       stage.d_valid_mask,
                                       w.norm_key,
                                       w.norm_query,
                                       w.pre_gamma,
                                       w.hc_scales,
                                       M,
                                       compute_stream);
}

} // namespace hy41
