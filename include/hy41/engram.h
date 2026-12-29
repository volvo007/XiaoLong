#pragma once
// ============================================================================
// NUMA-0 Host-RAM FP8 Engram Runtime & Async uint4 Mailbox Contract
//   Canonical math: docs/SPEC.md §4 (0-based layers {1, 11, 21, 31}, NO short conv)
//   - 60.2385 GiB FP8 tables + BF16 weight_scale_inv pinned in NUMA-0 DDR5 RAM
//   - Frozen checkpoint lookup_table[120818] (compressed_vocab=92620, pad_id=91804)
//   - Exact 4x3 signed int64 PCG64 rolling XOR multipliers & 64 prime bucket counts
//   - ALL Engram RMSNorms use eps = FLT_EPSILON = 2^-23 (1.1920928955078125e-7f)
//   - Eliminates GPU UVA random 96B reads & protects GPU 1's 256 MiB BAR1
// ============================================================================

#include "config.h"
#include "comm.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace hy41 {

struct CublasLtContext;
struct EngramLayerGpuWeights;

// ============================================================================
// 1. Exact Canonical Engram Hash Constants (SPEC.md §4.2, Verified Bit-Exact)
// ============================================================================
constexpr int64_t kEngramMultipliers[kNumEngramLayers][3] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL}, // slot 0 -> Layer 1  (1-based 2)
    {19457948045719LL, 44729556510419LL, 84779352922315LL}, // slot 1 -> Layer 11 (1-based 12)
    {72974230057307LL, 21530602121221LL, 55998057243097LL}, // slot 2 -> Layer 21 (1-based 22)
    {29128509562787LL, 16745155128523LL, 22474588302733LL}  // slot 3 -> Layer 31 (1-based 32)
};

// Exact per-head prime bucket counts: cols 0..7 = 2-gram (Rank 0 TP2), cols 8..15 = 3-gram (Rank 1 TP2)
constexpr int64_t kEngramPrimes[kNumEngramLayers][kEngramNumHeads] = {
    // slot 0 -> Layer 1 ("2"): Rank 0 sum = 82,496,618; Rank 1 sum = 82,497,762; Total = 164,994,380
    {
        10312007LL, 10312021LL, 10312039LL, 10312069LL, 10312091LL, 10312121LL, 10312123LL, 10312147LL,
        10312177LL, 10312187LL, 10312207LL, 10312213LL, 10312229LL, 10312241LL, 10312249LL, 10312259LL
    },
    // slot 1 -> Layer 11 ("12"): Rank 0 sum = 82,498,736; Rank 1 sum = 82,500,272; Total = 164,999,008
    {
        10312277LL, 10312283LL, 10312301LL, 10312343LL, 10312373LL, 10312397LL, 10312409LL, 10312453LL,
        10312457LL, 10312483LL, 10312507LL, 10312513LL, 10312531LL, 10312543LL, 10312567LL, 10312571LL
    },
    // slot 2 -> Layer 21 ("22"): Rank 0 sum = 82,501,372; Rank 1 sum = 82,502,714; Total = 165,004,086
    {
        10312613LL, 10312619LL, 10312633LL, 10312657LL, 10312681LL, 10312699LL, 10312723LL, 10312747LL,
        10312759LL, 10312789LL, 10312811LL, 10312823LL, 10312867LL, 10312873LL, 10312889LL, 10312903LL
    },
    // slot 3 -> Layer 31 ("32"): Rank 0 sum = 82,503,780; Rank 1 sum = 82,505,162; Total = 165,008,942
    {
        10312909LL, 10312919LL, 10312927LL, 10312957LL, 10312979LL, 10313011LL, 10313021LL, 10313057LL,
        10313063LL, 10313117LL, 10313123LL, 10313129LL, 10313161LL, 10313179LL, 10313189LL, 10313201LL
    }
};

constexpr int64_t kEngramTotalRows[kNumEngramLayers] = {
    164994380LL, 164999008LL, 165004086LL, 165008942LL
};

constexpr int64_t engram_col_offset(int slot, int col) {
    int64_t off = 0;
    for (int i = 0; i < col; ++i) off += kEngramPrimes[slot][i];
    return off;
}

// ============================================================================
// 2. 64B Cache-Line Aligned Async Mailbox Header
// ============================================================================
struct alignas(64) EngramMailboxHeader {
    uint64_t doorbell_seq; // Incremented to dispatch a gather job
    uint64_t done_seq;     // Release-stored == doorbell_seq when staging buffer is ready
    uint32_t abort_flag;   // Non-zero on timeout/shutdown
    uint32_t layer_slot;   // 0..3 -> layers {1, 11, 21, 31}
    uint32_t num_tokens;   // M
    uint32_t head_begin;   // TP2: 0 (R0) or 8 (R1); SP2 replicated: 0
    uint32_t head_count;   // TP2: 8; SP2 replicated: 16
    uint32_t rank;         // 0 or 1
};

// Per-GPU staging buffer populated by engram_prefetch_async
struct EngramGpuStage {
    uint8_t*    d_fp8        = nullptr; // [max_M, head_count, 96] F8_E4M3 (16B uint4 aligned)
    uint16_t*   d_inv_scale  = nullptr; // [max_M, head_count]     BF16 weight_scale_inv
    uint8_t*    d_valid_mask = nullptr; // [max_M]                 1 if token not skipped, else 0
    cudaEvent_t ready_ev     = nullptr; // Recorded on copy_stream after H2D completes
    int         num_tokens   = 0;
    int         head_begin   = 0;
    int         head_count   = 8;
};

// Opaque NUMA-0 Host Runtime (owns 60.24 GiB FP8 tables via SYS_mbind(MPOL_BIND, node0),
// lookup_table[120832], pinned uint4 staging buffers, and AVX-512 worker pool).
struct EngramHostRuntime;

// ============================================================================
// 3. Host Lifecycle, Exact Hash API & Async Prefetch / GPU Apply API
// ============================================================================

// Loads all 4 Engram FP8 shards (60.2385 GiB) + lookup_table[120818] (extended to 120832 with
// kEngramPadId=91804) into NUMA-0 RAM (using raw Linux SYS_mbind when HY41_HAS_NUMA_H==0) and
// launches `num_workers` AVX-512 threads pinned to NUMA node `numa_node`.
// Pass `skip_table_load=true` ONLY in lightweight synthetic unit tests.
int engram_host_init(EngramHostRuntime** out_rt,
                     const char* model_dir,
                     int numa_node,
                     int num_workers,
                     int max_tokens_per_chunk,
                     bool skip_table_load = false);

void engram_host_destroy(EngramHostRuntime* rt);

// Pure-CPU exact hash function (SPEC.md §4.3) exposed for unit testing & verification:
//   `ctx3_tokens` is [M * 3] packed as (id[p-2], id[p-1], id[p]) with <0 indicating before BOS.
//   Writes `out_buckets` [M * 16] int32 (-1 when token is skipped) and `out_valid` [M] uint8.
void engram_compute_hashes_cpu(const int32_t* lookup_table_120832,
                               int layer_slot,
                               const int32_t* ctx3_tokens,
                               int M,
                               int32_t* out_buckets_16,
                               uint8_t* out_valid_mask);

// Asynchronous NUMA-0 gather + PCIe Gen5 uint4 H2D prefetch for layer_slot in {0..3}:
//   - Gathers [M, head_count, 96] FP8 + [M, head_count] BF16 weight_scale_inv into pinned host stage
//   - Launches cudaMemcpyAsync on `copy_stream` into `stage->d_*` and records `stage->ready_ev`
//   - Called 1..10 layers ahead so transfer overlaps compute completely!
int engram_prefetch_async(EngramHostRuntime* rt,
                          int rank,
                          int layer_slot,
                          int head_begin,
                          int head_count,
                          const int32_t* h_ctx3_tokens, // [M * 3]: (id[p-2], id[p-1], id[p])
                          int M,
                          EngramGpuStage* stage,
                          cudaStream_t copy_stream);

// Waits on `stage->ready_ev` (stream-level cudaStreamWaitEvent, zero host stall!) and executes:
//   1. FP8 * weight_scale_inv dequant + 96-dim per-head RMSNorm (eps = FLT_EPSILON!)
//   2. Stacked [15360, head_count*96] BF16 projection (bias added on rank 0 in TP2, or both in SP2)
//   3. If TP2 (head_count == 8): BAR1-safe comm_allreduce_bf16 over [M, 15360]
//   4. 4-stream iHC gated residual update on R_h4_bf16 [M, 4, 3072] (eps = FLT_EPSILON!)
int engram_wait_and_apply_gpu(const EngramGpuStage& stage,
                              const EngramLayerGpuWeights& w,
                              CublasLtContext* lt,
                              CommContext* comm,        // Required when stage.head_count == 8 (TP2); nullptr in SP2
                              void* R_h4_bf16,          // [M, 4, 3072] BF16 in-place update
                              void* scratch_bf16,       // Needs >= M * (1536 + 15360) * 2 B
                              cudaStream_t compute_stream);

} // namespace hy41
