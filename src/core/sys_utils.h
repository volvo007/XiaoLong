#pragma once
// ============================================================================
// Internal Core Utilities: Timing, Logging, NUMA (SYS_mbind/mlock), BAR1 Audit
//   Shared across src/core/*, src/weights/*, and src/kernels/p2p_comm.cu
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace hy41 {

// High-resolution monotonic timestamps (steady_clock)
double now_ms();
double now_us();

// Structured logging to stderr (printf-style)
void log_info(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_warn(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// NUMA-aware page-aligned host allocation respecting -DHY41_HAS_NUMA_H=0/1.
// Uses Linux SYS_mbind(MPOL_BIND) when HY41_HAS_NUMA_H==0 and mbind() when ==1.
// Optionally requests transparent hugepages & mlock (non-fatal if ulimit restricts).
void* numa_alloc_pinned(size_t bytes, int numa_node, bool try_mlock = true);
void  numa_free_pinned(void* ptr, size_t bytes);

// Pins the calling OS thread to CPUs belonging to `numa_node` (best-effort on Linux).
// Returns 0 on success, non-zero if affinity could not be applied.
int numa_bind_current_thread(int numa_node);

// Audits CUDA device properties (compute cap, PCI bus ID, total VRAM, ECC).
// Returns 0 on success, non-zero on CUDA query failure.
int audit_cuda_device(int device_id, bool verbose = true);

// Queries physical BAR1 used & total MiB for CUDA `device_id` via dynamic NVML
// (libnvidia-ml.so.1) matched by PCI bus ID, with Linux sysfs fallback for total MiB.
// Returns 0 when both used and total MiB are obtained, -1 if unavailable.
int query_bar1_mib(int device_id, size_t* out_used_mib, size_t* out_total_mib);

} // namespace hy41
