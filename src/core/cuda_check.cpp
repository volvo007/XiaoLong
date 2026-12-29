// ============================================================================
// Core System Utilities: Timing, Logging, NUMA (SYS_mbind/mlock), CUDA & BAR1
//   Respects -DHY41_HAS_NUMA_H=0/1 so Linux hosts build cleanly without libnuma-dev
//   Queries live BAR1 MiB dynamically via libnvidia-ml.so.1 (dlopen, zero hdr)
// ============================================================================

#include "hy41/config.h"
#include "sys_utils.h"

#include <cuda_runtime.h>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#endif

#if HY41_HAS_NUMA_H
#include <numa.h>
#include <numaif.h>
#endif

namespace hy41 {

// ============================================================================
// 1. Monotonic Timing & Structured Logging
// ============================================================================
double now_ms() {
    using clock = std::chrono::steady_clock;
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  clock::now().time_since_epoch())
                  .count();
    return static_cast<double>(ns) * 1e-6;
}

double now_us() {
    using clock = std::chrono::steady_clock;
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  clock::now().time_since_epoch())
                  .count();
    return static_cast<double>(ns) * 1e-3;
}

namespace {

std::mutex& log_mutex() {
    static std::mutex mtx;
    return mtx;
}

void log_vprintf(const char* level, const char* fmt, va_list ap) {
    std::lock_guard<std::mutex> lk(log_mutex());
    std::fprintf(stderr, "[HY41 %s] ", level);
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
}

} // namespace

void log_info(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_vprintf("INFO", fmt, ap);
    va_end(ap);
}

void log_warn(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_vprintf("WARN", fmt, ap);
    va_end(ap);
}

void log_error(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_vprintf("ERROR", fmt, ap);
    va_end(ap);
}

// ============================================================================
// 2. NUMA-0 Pinned Memory Allocation & Thread Affinity (HY41_HAS_NUMA_H 0/1)
// ============================================================================
namespace {

#if !HY41_HAS_NUMA_H && defined(__linux__) && defined(SYS_mbind)
constexpr int      kLinuxMpolBind   = 2; // MPOL_BIND
constexpr unsigned kLinuxMpolMfMove = 2; // MPOL_MF_MOVE
#endif

inline size_t page_align_up(size_t bytes) {
    long ps = ::sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096ULL;
    return align_up(bytes, page_sz);
}

} // namespace

void* numa_alloc_pinned(size_t bytes, int numa_node, bool try_mlock) {
    if (bytes == 0) return nullptr;
    const size_t alloc_bytes = page_align_up(bytes);

    void* ptr = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        log_error("[numa] mmap(%zu B) failed: %s", alloc_bytes, std::strerror(errno));
        return nullptr;
    }

#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (alloc_bytes >= (2ULL << 20)) {
        (void)::madvise(ptr, alloc_bytes, MADV_HUGEPAGE);
    }
#endif

    // Bind memory policy to requested NUMA node (must happen BEFORE first-touch!)
#if HY41_HAS_NUMA_H || (defined(__linux__) && defined(SYS_mbind))
    if (numa_node >= 0 && numa_node < 63) {
        unsigned long nodemask = 1UL << static_cast<unsigned>(numa_node);
        unsigned long maxnode = sizeof(nodemask) * 8UL;
#if HY41_HAS_NUMA_H
        if (::mbind(ptr, alloc_bytes, MPOL_BIND, &nodemask, maxnode, MPOL_MF_MOVE) != 0) {
            log_warn("[numa] mbind(node=%d, %zu B) failed: %s (continuing with default policy)",
                     numa_node, alloc_bytes, std::strerror(errno));
        }
#else
        long rc = ::syscall(SYS_mbind, ptr, alloc_bytes, kLinuxMpolBind,
                            &nodemask, maxnode, kLinuxMpolMfMove);
        if (rc != 0) {
            log_warn("[numa] SYS_mbind(node=%d, %zu B) failed: %s (continuing with default policy)",
                     numa_node, alloc_bytes, std::strerror(errno));
        }
#endif
    }
#else
    (void)numa_node;
#endif

    if (try_mlock) {
        if (::mlock(ptr, alloc_bytes) != 0) {
            log_warn("[numa] mlock(%zu B) failed: %s (check ulimit -l; memory remains allocated)",
                     alloc_bytes, std::strerror(errno));
        }
    }
    return ptr;
}

void numa_free_pinned(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    const size_t alloc_bytes = page_align_up(bytes);
    (void)::munlock(ptr, alloc_bytes);
    (void)::munmap(ptr, alloc_bytes);
}

int numa_bind_current_thread(int numa_node) {
    if (numa_node < 0) return -1;
#ifdef __linux__
    std::string path = "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream ifs(path);
    if (!ifs) {
        return -1;
    }
    std::string line;
    std::getline(ifs, line);
    if (line.empty()) return -1;

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    int added = 0;

    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        size_t dash = tok.find('-');
        int lo = 0, hi = 0;
        if (dash == std::string::npos) {
            lo = hi = std::atoi(tok.c_str());
        } else {
            lo = std::atoi(tok.substr(0, dash).c_str());
            hi = std::atoi(tok.substr(dash + 1).c_str());
        }
        for (int cpu = lo; cpu <= hi && cpu < CPU_SETSIZE; ++cpu) {
            if (cpu >= 0) {
                CPU_SET(cpu, &cpuset);
                ++added;
            }
        }
    }
    if (added == 0) return -1;
    int rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
    return (rc == 0) ? 0 : -1;
#else
    return -1;
#endif
}

// ============================================================================
// 3. CUDA Device Audit & Dynamic NVML BAR1 Watermark Query
// ============================================================================
namespace {

// Exact stable NVIDIA NVML C ABI structs/signatures (loaded via dlopen, zero header dep)
struct NvmlBar1Memory {
    unsigned long long bar1Total;
    unsigned long long bar1Free;
    unsigned long long bar1Used;
};

using NvmlDevicePtr = void*;
using FnNvmlInitV2 = int (*)();
using FnNvmlGetByPciV2 = int (*)(const char*, NvmlDevicePtr*);
using FnNvmlGetBar1 = int (*)(NvmlDevicePtr, NvmlBar1Memory*);

struct NvmlApi {
    void*            lib          = nullptr;
    FnNvmlInitV2     init_v2      = nullptr;
    FnNvmlGetByPciV2 get_by_pci   = nullptr;
    FnNvmlGetBar1    get_bar1     = nullptr;
    bool             ready        = false;
};

const NvmlApi& get_nvml_api() {
    static NvmlApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* candidates[] = {
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"
        };
        for (const char* name : candidates) {
            api.lib = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (api.lib) break;
        }
        if (!api.lib) return;

        api.init_v2    = reinterpret_cast<FnNvmlInitV2>(::dlsym(api.lib, "nvmlInit_v2"));
        api.get_by_pci = reinterpret_cast<FnNvmlGetByPciV2>(
            ::dlsym(api.lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        api.get_bar1   = reinterpret_cast<FnNvmlGetBar1>(
            ::dlsym(api.lib, "nvmlDeviceGetBAR1MemoryInfo"));

        if (api.init_v2 && api.get_by_pci && api.get_bar1) {
            if (api.init_v2() == 0) {
                api.ready = true;
            }
        }
    });
    return api;
}

bool read_sysfs_bar1_total_mib(const char* pci_bus_id, size_t* out_total_mib) {
#ifdef __linux__
    // Convert "0000:61:00.0" -> lowercase "0000:61:00.0"
    std::string bdf(pci_bus_id);
    for (char& ch : bdf) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    // Handle 8-hex-digit domain ("00000000:61:00.0") -> 4-digit ("0000:61:00.0") if needed
    if (bdf.size() >= 16 && bdf.compare(0, 4, "0000") == 0 && bdf[8] == ':') {
        bdf.erase(0, 4);
    }
    std::string res_path = "/sys/bus/pci/devices/" + bdf + "/resource";
    std::ifstream ifs(res_path);
    if (!ifs) return false;
    // Line 0 = BAR0 (MMIO), Line 1 = BAR1 (VRAM aperture on NVIDIA GPUs, 64-bit BAR spans 1..2)
    std::string line;
    int line_idx = 0;
    while (std::getline(ifs, line)) {
        if (line_idx == 1) {
            unsigned long long start = 0, end = 0, flags = 0;
            if (std::sscanf(line.c_str(), "%llx %llx %llx", &start, &end, &flags) == 3 &&
                end > start) {
                unsigned long long bytes = (end - start) + 1ULL;
                *out_total_mib = static_cast<size_t>(bytes >> 20);
                return true;
            }
            break;
        }
        ++line_idx;
    }
#else
    (void)pci_bus_id;
    (void)out_total_mib;
#endif
    return false;
}

} // namespace

int query_bar1_mib(int device_id, size_t* out_used_mib, size_t* out_total_mib) {
    char pci_bus_id[64] = {};
    cudaError_t err = cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)),
                                            device_id);
    if (err != cudaSuccess) {
        log_error("[bar1] cudaDeviceGetPCIBusId(dev=%d) failed: %s",
                  device_id, cudaGetErrorString(err));
        return -1;
    }

    const NvmlApi& nvml = get_nvml_api();
    if (nvml.ready) {
        NvmlDevicePtr dev = nullptr;
        if (nvml.get_by_pci(pci_bus_id, &dev) == 0 && dev != nullptr) {
            NvmlBar1Memory mem{};
            if (nvml.get_bar1(dev, &mem) == 0 && mem.bar1Total > 0) {
                // Round up used MiB conservatively so we never under-report BAR1 usage
                size_t used_mib  = static_cast<size_t>((mem.bar1Used + (1ULL << 20) - 1ULL) >> 20);
                size_t total_mib = static_cast<size_t>(mem.bar1Total >> 20);
                if (out_used_mib)  *out_used_mib  = used_mib;
                if (out_total_mib) *out_total_mib = total_mib;
                return 0;
            }
        }
    }

    // Fallback: sysfs only gives total aperture, not live used MiB -> return -1
    size_t total_mib = 0;
    if (read_sysfs_bar1_total_mib(pci_bus_id, &total_mib)) {
        if (out_total_mib) *out_total_mib = total_mib;
    }
    return -1;
}

int audit_cuda_device(int device_id, bool verbose) {
    cudaDeviceProp prop{};
    CUDA_CHECK_RET(cudaGetDeviceProperties(&prop, device_id));

    char pci_bus_id[64] = {};
    CUDA_CHECK_RET(cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)),
                                         device_id));

    size_t bar1_used = 0, bar1_total = 0;
    int bar1_rc = query_bar1_mib(device_id, &bar1_used, &bar1_total);

    if (verbose) {
        double vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
        if (bar1_rc == 0) {
            log_info("[gpu %d] %s (SM %d.%d, PCI %s, %.2f GiB VRAM, ECC=%s, BAR1=%zu/%zu MiB)",
                     device_id, prop.name, prop.major, prop.minor, pci_bus_id, vram_gib,
                     prop.ECCEnabled ? "On" : "Off", bar1_used, bar1_total);
        } else {
            log_info("[gpu %d] %s (SM %d.%d, PCI %s, %.2f GiB VRAM, ECC=%s, BAR1=unavailable)",
                     device_id, prop.name, prop.major, prop.minor, pci_bus_id, vram_gib,
                     prop.ECCEnabled ? "On" : "Off");
        }
    }
    return 0;
}

} // namespace hy41
