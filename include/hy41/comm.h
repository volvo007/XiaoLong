#pragma once
// ============================================================================
// BAR1-Safe Dual-GPU TP2 / SP2 P2P Communication Contract
//   Hardware constraint: GPU 0 BAR1 = 128 GiB, GPU 1 BAR1 = 256 MiB (NUMA 0 NODE)
//   HARD INVARIANT: Total P2P-mapped VRAM per GPU <= 28 MiB (<11% of GPU 1 BAR1).
//   Weights, KV cache, and activation arenas are NEVER IPC-exported or P2P-mapped.
// ============================================================================

#include "config.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace hy41 {

// Strict Fixed P2P BAR1 Budget Per GPU (28 MiB Total)
constexpr size_t kCommDecRingBytes   =  8ULL << 20; // 8 MiB: 3-stage 0xFFFFFFFF sentinel ring (M<=64)
constexpr size_t kCommPrefPipeBytes  = 16ULL << 20; // 16 MiB: 4 x 4 MiB pipelined SP2 DMA staging
constexpr size_t kCommCtrlSlabBytes  =  4ULL << 20; // 4 MiB: epoch counters, flags, argmax/bcast
constexpr size_t kCommBar1CapBytes   = 28ULL << 20; // 28 MiB hard cap (<11% of 256 MiB BAR1)
constexpr size_t kCommPipeChunkBytes =  4ULL << 20; // Max single chunk in pref_pipe

// Maximum BF16 elements per single-shot decode sentinel AllReduce:
// 3 stages x 2.66 MiB/stage -> up to 1,310,720 BF16 elems (e.g. M=64 x 15360 = 983,040 fits!)
constexpr int kCommDecMaxBf16Elems = 1310720;

enum class CommTransport : uint8_t {
    P2pDirect        = 0, // Direct SM120 P2P via fixed 28 MiB slabs (primary, CUDA-Graph safe)
    HostPinnedBounce = 1  // NUMA-0 pinned host DDR5 staging fallback (~50 GB/s)
};

struct CommContext {
    int           world_size      = 2;
    int           rank            = 0;       // 0 or 1
    int           peer_rank       = 1;       // rank ^ 1
    int           device_id       = 0;       // Physical CUDA device ordinal
    int           peer_device_id  = 1;
    CommTransport transport       = CommTransport::P2pDirect;

    // Fixed <= 28 MiB P2P-accessible device allocations on both ranks:
    // Indexed by logical rank [0] and [1].
    void*         dec_ring[2]     = {nullptr, nullptr}; // 8 MiB/rank (3-stage sentinel ring)
    void*         pref_pipe[2]    = {nullptr, nullptr}; // 16 MiB/rank (4 x 4 MiB SP2 pipeline)
    uint32_t*     ctrl_slab[2]    = {nullptr, nullptr}; // 4 MiB/rank (flags, argmax, bcast)

    // Local device-resident monotonic epoch state (CUDA-Graph safe, 16 x u32)
    uint32_t*     d_epoch         = nullptr;

    // Optional NUMA-0 pinned host bounce buffer (16 MiB, shared across both ranks)
    void*         h_bounce_numa0  = nullptr;

    // Dedicated high-priority communication stream for SP2 DMA overlap
    cudaStream_t  comm_stream     = nullptr;
};

// Initializes TP=2 contexts on device_ids[0..1], allocates ONLY the 28 MiB staging slabs,
// enables P2P (or falls back cleanly to HostPinnedBounce), and audits GPU 1 BAR1 usage.
// Returns 0 on success.
int comm_init(CommContext ctx[2], const int device_ids[2], bool force_host_bounce = false);

// Releases all P2P staging buffers and streams cleanly.
void comm_destroy(CommContext ctx[2]);

// Queries current BAR1 used MiB via sysfs/NVML/CUDA diagnostic (returns -1 if unavailable).
// Test gate asserts GPU 1 BAR1 used < 64 MiB (28 MiB engine + driver baseline).
int comm_audit_bar1(int device_id, size_t* out_used_mib, size_t* out_total_mib);

// ----------------------------------------------------------------------------
// Collectives (All functions execute asynchronously on `stream`; both ranks
// MUST invoke the matching collective in identical order!)
// ----------------------------------------------------------------------------

// Exact-BF16 sum AllReduce (0-ULP deterministic across both ranks):
//   - For num_elems <= kCommDecMaxBf16Elems: single-kernel 3-stage 0xFFFFFFFF sentinel P2P
//     (~4-6 us, 100% CUDA-Graph-safe, zero host sync).
//   - For larger payloads: pipelined <= 4 MiB chunked DMA + accumulate via pref_pipe.
int comm_allreduce_bf16(CommContext& c,
                        const void* in_bf16,
                        void* out_bf16,
                        int num_elems,
                        cudaStream_t stream);

// Fused Decode AllReduce + Sandwich RMSNorm (saves 83 launches/step!):
//   Computes out_bf16 = RMSNorm(AllReduce_sum(in_bf16), norm_w_bf16, eps) on [M, H].
//   Falls back to comm_allreduce_bf16 + rms_norm_bf16 if M*H > kCommDecMaxBf16Elems.
int comm_allreduce_bf16_sandwich_norm(CommContext& c,
                                      const void* in_bf16,
                                      const void* norm_w_bf16,
                                      void* out_bf16,
                                      int M,
                                      int H,
                                      float eps,
                                      cudaStream_t stream);

// Pipelined AllGather (streams in <= 4 MiB chunks via pref_pipe; BAR1-safe for arbitrary size).
// `full_dst` receives [rank0_chunk | rank1_chunk] of total size 2 * bytes_per_rank.
int comm_allgather(CommContext& c,
                   const void* local_src,
                   void* full_dst,
                   size_t bytes_per_rank,
                   cudaStream_t stream);

// Pipelined BF16 ReduceScatter (SP2 LatentMoE: sums [2*M_sp, D] across ranks, outputs local [M_sp, D]).
int comm_reduce_scatter(CommContext& c,
                        const void* full_partial_bf16,
                        void* local_out_bf16,
                        int M_sp,
                        int D,
                        cudaStream_t stream);

// Broadcasts `count` int32 values from `root_rank` (0 or 1) to both ranks via ctrl_slab.
int comm_broadcast_i32(CommContext& c,
                       int32_t* buf_i32,
                       int count,
                       int root_rank,
                       cudaStream_t stream);

// Unidirectional GPU0 -> GPU1 SWA boundary halo transfer (512 tok x 656 B = 336 KiB/layer).
int comm_send_swa_halo(CommContext& c,
                       const void* gpu0_tail_kv,
                       void* gpu1_halo_kv,
                       size_t bytes,
                       cudaStream_t stream);

// Distributed TP2 Argmax: reduces local (val_f32[m], id_i32[m]) across both ranks -> global token_id[m].
// Tie-breaks deterministically by smaller global token ID. CUDA-Graph safe.
int comm_argmax_tp2(CommContext& c,
                    const float* local_max_val,
                    const int32_t* local_max_id,
                    int32_t* out_global_id,
                    int M,
                    cudaStream_t stream);

} // namespace hy41
