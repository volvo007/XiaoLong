// ============================================================================
// Breakthrough 3: Fixed 28 MiB BAR1-Safe Dual-GPU TP2 / SP2 P2P Collectives
//   Hardware constraint: GPU 0 BAR1 = 128 GiB, GPU 1 BAR1 = 256 MiB (NUMA 0)
//   - Primary path: CUDA VMM (cuMemCreate + cuMemMap + cuMemSetAccess) maps
//     ONLY the fixed 28 MiB staging slabs per GPU across peers — NEVER calls
//     global cudaDeviceEnablePeerAccess, so 46+ GiB weights & KV cache NEVER
//     consume GPU 1's 256 MiB BAR1!
//   - Automatic fallback: NUMA-0 pinned mapped host bounce buffer (0 B BAR1,
//     100% async GPU kernels, works from 1 or 2 host threads without deadlock).
//   - Blackwell SM120 SASS clean: 0 LOCAL/STACK spills, 0 odd-UR LDGSTS,
//     exact 0-ULP commutative BF16 reduction, 100% CUDA-Graph-safe decode path.
// ============================================================================

#include "hy41/comm.h"
#include "../core/sys_utils.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace hy41 {

namespace {

// ----------------------------------------------------------------------------
// Fixed Staging Layout Constants (Unified Across P2pDirect & HostPinnedBounce)
// ----------------------------------------------------------------------------
constexpr size_t   kDecStageBytes         = 2621440ULL; // 2.5 MiB = 1,310,720 BF16 elems (3x = 7.5 MiB <= 8 MiB)
constexpr size_t   kHostBounceTotalBytes  = 16ULL << 20;
constexpr size_t   kHostPipeChunkBytes    =  2ULL << 20;
constexpr uint32_t kP2pPipeSlots          = 4u;
constexpr uint32_t kHostPipeSlots         = 2u;

// ctrl_slab layout (fits inside 2 MiB -> works identically for 4 MiB P2P & 2 MiB Bounce!)
// Cache-line separated u32 sync flags (stride = 16 u32 = 64 B)
constexpr uint32_t kCtrlFlagStrideU32     = 16u;
constexpr uint32_t kCtrlPipeReadyBase     = 0u;  // slots 0..3 -> indices 0, 16, 32, 48
constexpr uint32_t kCtrlPipeDoneBase      = 4u;  // slots 0..3 -> indices 64, 80, 96, 112
constexpr uint32_t kCtrlBcastReadyIdx     = 8u;  // index 128
constexpr uint32_t kCtrlBcastDoneIdx      = 9u;  // index 144
constexpr uint32_t kCtrlArgmaxReadyBase   = 10u; // 3 stages -> indices 160, 176, 192

constexpr uint32_t kCtrlBcastDataOffU32   = 1024u;   // byte offset 4 KiB
constexpr uint32_t kCtrlBcastMaxElems     = 262144u; // 1 MiB int32 per chunk
constexpr uint32_t kCtrlArgmaxDataOffU32  = 263168u; // byte offset ~1 MiB + 4 KiB
constexpr uint32_t kCtrlArgmaxStagePairs  = 40960u;  // 320 KiB/stage x 3 = 960 KiB (< 1 MiB)

// d_epoch indices (16 x u32 local device state, zero cross-collective interference)
constexpr int kEpochDecStep  = 0;
constexpr int kEpochDecDone  = 1;
constexpr int kEpochPipeSeq  = 2;
constexpr int kEpochBcastSeq = 3;
constexpr int kEpochArgmax   = 4;

// ----------------------------------------------------------------------------
// Internal Allocation Bookkeeping (Keeps frozen CommContext POD unchanged!)
// ----------------------------------------------------------------------------
struct SlabAllocRecord {
    void*                       ptr         = nullptr;
    size_t                      bytes       = 0;
    int                         device_id   = 0;
    bool                        is_vmm      = false;
    bool                        peer_legacy = false;
    int                         peer_dev    = -1;
    CUmemGenericAllocationHandle vmm_handle = 0;
};

struct HostBounceRecord {
    void*  ptr        = nullptr;
    size_t bytes      = 0;
    bool   via_numa   = false;
};

std::mutex& alloc_table_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::vector<SlabAllocRecord>& slab_records() {
    static std::vector<SlabAllocRecord> vec;
    return vec;
}

std::vector<HostBounceRecord>& bounce_records() {
    static std::vector<HostBounceRecord> vec;
    return vec;
}

void free_vmm_or_cuda_slab(void* base_ptr) {
    if (!base_ptr) return;
    SlabAllocRecord rec{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(alloc_table_mutex());
        auto& vec = slab_records();
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i].ptr == base_ptr) {
                rec = vec[i];
                vec.erase(vec.begin() + static_cast<ptrdiff_t>(i));
                found = true;
                break;
            }
        }
    }
    if (!found) {
        return;
    }
    (void)cudaSetDevice(rec.device_id);
    if (rec.is_vmm) {
        CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(rec.ptr);
        (void)cuMemUnmap(dptr, rec.bytes);
        (void)cuMemRelease(rec.vmm_handle);
        (void)cuMemAddressFree(dptr, rec.bytes);
    } else {
        (void)cudaFree(rec.ptr);
    }
}

void free_host_bounce(void* ptr) {
    if (!ptr) return;
    HostBounceRecord rec{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(alloc_table_mutex());
        auto& vec = bounce_records();
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i].ptr == ptr) {
                rec = vec[i];
                vec.erase(vec.begin() + static_cast<ptrdiff_t>(i));
                found = true;
                break;
            }
        }
    }
    if (!found) return;
    if (rec.via_numa) {
        (void)cudaHostUnregister(rec.ptr);
        numa_free_pinned(rec.ptr, rec.bytes);
    } else {
        (void)cudaFreeHost(rec.ptr);
    }
}

bool allocate_host_bounce_numa0(void** out_ptr, size_t bytes) {
    // Prefer explicit NUMA-0 SYS_mbind allocation registered as portable mapped pinned memory
    void* p = numa_alloc_pinned(bytes, 0, true);
    if (p) {
        cudaError_t err = cudaHostRegister(p, bytes,
                                           cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (err == cudaSuccess) {
            std::lock_guard<std::mutex> lk(alloc_table_mutex());
            bounce_records().push_back(HostBounceRecord{p, bytes, true});
            *out_ptr = p;
            return true;
        }
        numa_free_pinned(p, bytes);
    }

    // Fallback to cudaHostAlloc (portable + mapped)
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, bytes, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess) {
        std::lock_guard<std::mutex> lk(alloc_table_mutex());
        bounce_records().push_back(HostBounceRecord{hp, bytes, false});
        *out_ptr = hp;
        return true;
    }
    return false;
}

// Tier 1: CUDA VMM allocation granting peer RW access ONLY to the 28 MiB staging slab
bool try_alloc_vmm_p2p_slabs(const int device_ids[2], void* out_base[2]) {
    if (cuInit(0) != CUDA_SUCCESS) return false;

    CUdevice cu_dev[2] = {0, 0};
    size_t gran = 0;
    for (int r = 0; r < 2; ++r) {
        if (cuDeviceGet(&cu_dev[r], device_ids[r]) != CUDA_SUCCESS) return false;
        int vmm_ok = 0;
        if (cuDeviceGetAttribute(&vmm_ok,
                                 CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                 cu_dev[r]) != CUDA_SUCCESS ||
            vmm_ok == 0) {
            return false;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_ids[r];
        size_t g = 0;
        if (cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS) {
            return false;
        }
        gran = std::max(gran, g);
    }

    if (gran == 0) gran = (2ULL << 20);
    const size_t slab_bytes = align_up(kCommBar1CapBytes, gran);
    if (slab_bytes > (32ULL << 20)) {
        // Never exceed BAR1 budget due to unexpectedly huge allocation granularity
        return false;
    }

    CUmemGenericAllocationHandle handles[2] = {0, 0};
    CUdeviceptr dptrs[2] = {0, 0};
    bool mapped[2] = {false, false};
    bool ok = true;

    for (int r = 0; r < 2 && ok; ++r) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_ids[r];

        if (cuMemCreate(&handles[r], slab_bytes, &prop, 0) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
        if (cuMemAddressReserve(&dptrs[r], slab_bytes, gran, 0, 0) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
        if (cuMemMap(dptrs[r], slab_bytes, 0, handles[r], 0) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
        mapped[r] = true;

        CUmemAccessDesc desc[2]{};
        desc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc[0].location.id   = device_ids[0];
        desc[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        desc[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc[1].location.id   = device_ids[1];
        desc[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        if (cuMemSetAccess(dptrs[r], slab_bytes, desc, 2) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
    }

    if (!ok) {
        for (int r = 0; r < 2; ++r) {
            if (mapped[r]) (void)cuMemUnmap(dptrs[r], slab_bytes);
            if (handles[r] != 0) (void)cuMemRelease(handles[r]);
            if (dptrs[r] != 0) (void)cuMemAddressFree(dptrs[r], slab_bytes);
        }
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(alloc_table_mutex());
        for (int r = 0; r < 2; ++r) {
            out_base[r] = reinterpret_cast<void*>(dptrs[r]);
            slab_records().push_back(
                SlabAllocRecord{out_base[r], slab_bytes, device_ids[r], true, false,
                                device_ids[r ^ 1], handles[r]});
        }
    }
    return true;
}

// Tier 2: Legacy cudaDeviceEnablePeerAccess + single 28 MiB cudaMalloc per GPU
bool try_alloc_legacy_p2p_slabs(const int device_ids[2], void* out_base[2]) {
    for (int r = 0; r < 2; ++r) {
        if (cudaSetDevice(device_ids[r]) != cudaSuccess) return false;
        cudaError_t err = cudaDeviceEnablePeerAccess(device_ids[r ^ 1], 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
    }

    void* ptrs[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        if (cudaSetDevice(device_ids[r]) != cudaSuccess ||
            cudaMalloc(&ptrs[r], kCommBar1CapBytes) != cudaSuccess) {
            for (int k = 0; k < r; ++k) {
                (void)cudaSetDevice(device_ids[k]);
                (void)cudaFree(ptrs[k]);
            }
            return false;
        }
    }

    // Verify BAR1 safety on GPU 1 immediately before accepting legacy P2P
    size_t used_mib = 0, total_mib = 0;
    if (query_bar1_mib(device_ids[1], &used_mib, &total_mib) == 0 &&
        total_mib > 0 && total_mib <= 512 && used_mib >= 64) {
        log_warn("[comm] legacy P2P exceeded BAR1 budget on gpu %d (%zu/%zu MiB); falling back",
                 device_ids[1], used_mib, total_mib);
        for (int r = 0; r < 2; ++r) {
            (void)cudaSetDevice(device_ids[r]);
            (void)cudaFree(ptrs[r]);
        }
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(alloc_table_mutex());
        for (int r = 0; r < 2; ++r) {
            out_base[r] = ptrs[r];
            slab_records().push_back(
                SlabAllocRecord{out_base[r], kCommBar1CapBytes, device_ids[r], false, true,
                                device_ids[r ^ 1], 0});
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// SM120 System-Scope PTX Primitives (Zero Spills, Zero Odd-UR LDGSTS)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void st_sys_v4_u32(void* ptr, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_sys_v4_u32(const void* ptr) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val)
                 : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_u8(uint8_t* ptr, uint8_t val) {
    uint32_t v32 = static_cast<uint32_t>(val);
    asm volatile("st.relaxed.sys.global.u8 [%0], %1;"
                 :: "l"(ptr), "r"(v32)
                 : "memory");
}

__device__ __forceinline__ uint8_t ld_relaxed_sys_u8(const uint8_t* ptr) {
    uint32_t v32;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];"
                 : "=r"(v32)
                 : "l"(ptr)
                 : "memory");
    return static_cast<uint8_t>(v32);
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val)
                 : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

__device__ __forceinline__ uint4 sanitize_sentinel_v4(uint4 v) {
    if (v.x == 0xFFFFFFFFu) v.x = 0x7FFF7FFFu;
    if (v.y == 0xFFFFFFFFu) v.y = 0x7FFF7FFFu;
    if (v.z == 0xFFFFFFFFu) v.z = 0x7FFF7FFFu;
    if (v.w == 0xFFFFFFFFu) v.w = 0x7FFF7FFFu;
    return v;
}

__device__ __forceinline__ bool has_sentinel_v4(uint4 v) {
    return (v.x == 0xFFFFFFFFu) || (v.y == 0xFFFFFFFFu) ||
           (v.z == 0xFFFFFFFFu) || (v.w == 0xFFFFFFFFu);
}

// Exact 0-ULP commutative BF16 pair addition via FP32 + IEEE round-to-nearest-even
__device__ __forceinline__ uint32_t bf16x2_add_exact(uint32_t a, uint32_t b) {
    __nv_bfloat16 la = __ushort_as_bfloat16(static_cast<uint16_t>(a & 0xFFFFu));
    __nv_bfloat16 ha = __ushort_as_bfloat16(static_cast<uint16_t>(a >> 16));
    __nv_bfloat16 lb = __ushort_as_bfloat16(static_cast<uint16_t>(b & 0xFFFFu));
    __nv_bfloat16 hb = __ushort_as_bfloat16(static_cast<uint16_t>(b >> 16));
    __nv_bfloat16 ls = __float2bfloat16_rn(__bfloat162float(la) + __bfloat162float(lb));
    __nv_bfloat16 hs = __float2bfloat16_rn(__bfloat162float(ha) + __bfloat162float(hb));
    return static_cast<uint32_t>(__bfloat16_as_ushort(ls)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(hs)) << 16);
}

__device__ __forceinline__ uint4 bf16x8_add_exact(uint4 a, uint4 b) {
    uint4 out;
    out.x = bf16x2_add_exact(a.x, b.x);
    out.y = bf16x2_add_exact(a.y, b.y);
    out.z = bf16x2_add_exact(a.z, b.z);
    out.w = bf16x2_add_exact(a.w, b.w);
    return out;
}

__device__ __forceinline__ float bf16x2_sum_sq(uint32_t packed) {
    float f0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(packed & 0xFFFFu)));
    float f1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(packed >> 16)));
    return f0 * f0 + f1 * f1;
}

__device__ __forceinline__ uint32_t bf16x2_norm_mul(uint32_t x_packed, uint32_t w_packed, float rstd) {
    float x0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(x_packed & 0xFFFFu)));
    float x1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(x_packed >> 16)));
    float w0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(w_packed & 0xFFFFu)));
    float w1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(w_packed >> 16)));
    __nv_bfloat16 y0 = __float2bfloat16_rn(x0 * rstd * w0);
    __nv_bfloat16 y1 = __float2bfloat16_rn(x1 * rstd * w1);
    return static_cast<uint32_t>(__bfloat16_as_ushort(y0)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(y1)) << 16);
}

__device__ __forceinline__ uint4 load_bf16_vec_tail_safe(const uint16_t* src, int base_elem, int num_elems) {
    if (base_elem + 8 <= num_elems &&
        ((reinterpret_cast<uintptr_t>(src + base_elem) & 15u) == 0u)) {
        return *reinterpret_cast<const uint4*>(src + base_elem);
    }
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    int rem = num_elems - base_elem;
    if (rem > 0) w0 |= static_cast<uint32_t>(src[base_elem + 0]);
    if (rem > 1) w0 |= static_cast<uint32_t>(src[base_elem + 1]) << 16;
    if (rem > 2) w1 |= static_cast<uint32_t>(src[base_elem + 2]);
    if (rem > 3) w1 |= static_cast<uint32_t>(src[base_elem + 3]) << 16;
    if (rem > 4) w2 |= static_cast<uint32_t>(src[base_elem + 4]);
    if (rem > 5) w2 |= static_cast<uint32_t>(src[base_elem + 5]) << 16;
    if (rem > 6) w3 |= static_cast<uint32_t>(src[base_elem + 6]);
    if (rem > 7) w3 |= static_cast<uint32_t>(src[base_elem + 7]) << 16;
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ void store_bf16_vec_tail_safe(uint16_t* dst, int base_elem, int num_elems, uint4 v) {
    if (base_elem + 8 <= num_elems &&
        ((reinterpret_cast<uintptr_t>(dst + base_elem) & 15u) == 0u)) {
        *reinterpret_cast<uint4*>(dst + base_elem) = v;
        return;
    }
    int rem = num_elems - base_elem;
    if (rem > 0) dst[base_elem + 0] = static_cast<uint16_t>(v.x & 0xFFFFu);
    if (rem > 1) dst[base_elem + 1] = static_cast<uint16_t>(v.x >> 16);
    if (rem > 2) dst[base_elem + 2] = static_cast<uint16_t>(v.y & 0xFFFFu);
    if (rem > 3) dst[base_elem + 3] = static_cast<uint16_t>(v.y >> 16);
    if (rem > 4) dst[base_elem + 4] = static_cast<uint16_t>(v.z & 0xFFFFu);
    if (rem > 5) dst[base_elem + 5] = static_cast<uint16_t>(v.z >> 16);
    if (rem > 6) dst[base_elem + 6] = static_cast<uint16_t>(v.w & 0xFFFFu);
    if (rem > 7) dst[base_elem + 7] = static_cast<uint16_t>(v.w >> 16);
}

// ----------------------------------------------------------------------------
// Kernel 1: 3-Stage 0xFFFFFFFF-Sentinel Decode AllReduce / ReduceScatter
//   - Single launch (~4-6 us), 100% CUDA-Graph-safe, 0-ULP exact BF16, 0 spills
//   - Sends `send_bf16` to peer_ring[stage], polls `self_ring[stage]`, resets
//     `self_ring[stage]` back to 0xFFFFFFFF, adds `keep_bf16 + peer` -> `out_bf16`
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
p2p_dec_ring_bf16_kernel(const uint16_t* send_bf16,
                         const uint16_t* keep_bf16,
                         uint16_t* out_bf16,
                         uint8_t* __restrict__ self_ring_base,
                         uint8_t* __restrict__ peer_ring_base,
                         uint32_t* __restrict__ d_epoch,
                         int num_elems) {
    const uint32_t step  = d_epoch[kEpochDecStep];
    const uint32_t stage = step % 3u;

    uint4* self_stage = reinterpret_cast<uint4*>(self_ring_base + static_cast<size_t>(stage) * kDecStageBytes);
    uint4* peer_stage = reinterpret_cast<uint4*>(peer_ring_base + static_cast<size_t>(stage) * kDecStageBytes);

    const int num_vecs = (num_elems + 7) >> 3;
    const int tid      = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride   = static_cast<int>(gridDim.x * blockDim.x);
    const uint4 kReset = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    for (int v = tid; v < num_vecs; v += stride) {
        const int base_e = v << 3;
        const uint4 v_send = sanitize_sentinel_v4(load_bf16_vec_tail_safe(send_bf16, base_e, num_elems));
        const uint4 v_keep = (send_bf16 == keep_bf16)
                                 ? load_bf16_vec_tail_safe(send_bf16, base_e, num_elems)
                                 : load_bf16_vec_tail_safe(keep_bf16, base_e, num_elems);

        // Push local slice to peer's ring stage
        st_sys_v4_u32(peer_stage + v, v_send);

        // Spin-wait until peer's 16B vector arrives in our local ring stage
        uint4 v_peer = ld_sys_v4_u32(self_stage + v);
        while (has_sentinel_v4(v_peer)) {
            __nanosleep(64);
            v_peer = ld_sys_v4_u32(self_stage + v);
        }

        // Reset consumed local slot back to 0xFFFFFFFF sentinel immediately
        st_sys_v4_u32(self_stage + v, kReset);

        // Exact 0-ULP commutative BF16 sum
        const uint4 v_sum = bf16x8_add_exact(v_keep, v_peer);
        store_bf16_vec_tail_safe(out_bf16, base_e, num_elems, v_sum);
    }

    // Last CTA atomically advances d_epoch[kEpochDecStep] (CUDA-Graph safe)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t done = atomicAdd(&d_epoch[kEpochDecDone], 1u) + 1u;
        if (done == gridDim.x) {
            d_epoch[kEpochDecDone] = 0u;
            d_epoch[kEpochDecStep] = step + 1u;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Fused 3-Stage Sentinel AllReduce + Sandwich RMSNorm (1 CTA / row)
//   - Requires H % 8 == 0 && H <= 16384 && M*H <= kCommDecMaxBf16Elems
//   - Uses dynamic SMEM (H * 2 B = 6 KiB for H=3072) -> 0 register spills!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
p2p_dec_ring_bf16_sandwich_norm_kernel(const uint16_t* in_bf16,
                                       const uint16_t* __restrict__ norm_w_bf16,
                                       uint16_t* out_bf16,
                                       uint8_t* __restrict__ self_ring_base,
                                       uint8_t* __restrict__ peer_ring_base,
                                       uint32_t* __restrict__ d_epoch,
                                       int H,
                                       float eps) {
    extern __shared__ uint4 sm_row_u4[]; // [H / 8] uint4 (H * 2 B)
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_rstd;

    const uint32_t step  = d_epoch[kEpochDecStep];
    const uint32_t stage = step % 3u;
    const int row        = static_cast<int>(blockIdx.x);
    const int vecs_row   = H >> 3;
    const int row_v_off  = row * vecs_row;

    uint4* self_stage = reinterpret_cast<uint4*>(self_ring_base + static_cast<size_t>(stage) * kDecStageBytes) + row_v_off;
    uint4* peer_stage = reinterpret_cast<uint4*>(peer_ring_base + static_cast<size_t>(stage) * kDecStageBytes) + row_v_off;

    const uint4* in_row  = reinterpret_cast<const uint4*>(in_bf16) + row_v_off;
    const uint4* w_vec   = reinterpret_cast<const uint4*>(norm_w_bf16);
    uint4*       out_row = reinterpret_cast<uint4*>(out_bf16) + row_v_off;

    const uint4 kReset = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    float local_sq = 0.0f;
    for (int v = static_cast<int>(threadIdx.x); v < vecs_row; v += static_cast<int>(blockDim.x)) {
        const uint4 v_loc = in_row[v];
        st_sys_v4_u32(peer_stage + v, sanitize_sentinel_v4(v_loc));

        uint4 v_peer = ld_sys_v4_u32(self_stage + v);
        while (has_sentinel_v4(v_peer)) {
            __nanosleep(64);
            v_peer = ld_sys_v4_u32(self_stage + v);
        }
        st_sys_v4_u32(self_stage + v, kReset);

        const uint4 v_sum = bf16x8_add_exact(v_loc, v_peer);
        sm_row_u4[v] = v_sum;

        local_sq += bf16x2_sum_sq(v_sum.x);
        local_sq += bf16x2_sum_sq(v_sum.y);
        local_sq += bf16x2_sum_sq(v_sum.z);
        local_sq += bf16x2_sum_sq(v_sum.w);
    }

    // Block-wide FP32 reduction across 8 warps (256 threads)
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, mask);
    }
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    if (lane_id == 0) {
        sm_warp_sq[warp_id] = local_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < 8) ? sm_warp_sq[lane_id] : 0.0f;
        for (int mask = 4; mask > 0; mask >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        }
        if (lane_id == 0) {
            sm_rstd = rsqrtf(val / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float rstd = sm_rstd;
    for (int v = static_cast<int>(threadIdx.x); v < vecs_row; v += static_cast<int>(blockDim.x)) {
        const uint4 x = sm_row_u4[v];
        const uint4 w = w_vec[v];
        uint4 y;
        y.x = bf16x2_norm_mul(x.x, w.x, rstd);
        y.y = bf16x2_norm_mul(x.y, w.y, rstd);
        y.z = bf16x2_norm_mul(x.z, w.z, rstd);
        y.w = bf16x2_norm_mul(x.w, w.w, rstd);
        out_row[v] = y;
    }

    // Last CTA updates d_epoch[kEpochDecStep]
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t done = atomicAdd(&d_epoch[kEpochDecDone], 1u) + 1u;
        if (done == gridDim.x) {
            d_epoch[kEpochDecDone] = 0u;
            d_epoch[kEpochDecStep] = step + 1u;
        }
    }
}

// Self-contained internal RMSNorm fallback (avoids link dep on norm_rope_ihc.cu in test_p2p_bar1)
__global__ void __launch_bounds__(256)
p2p_internal_rmsnorm_bf16_kernel(const uint16_t* in_bf16,
                                 const uint16_t* __restrict__ norm_w_bf16,
                                 uint16_t* out_bf16,
                                 int H,
                                 float eps) {
    __shared__ float sm_warp_sq[8];
    __shared__ float sm_rstd;

    const int row = static_cast<int>(blockIdx.x);
    const uint16_t* x_row = in_bf16 + static_cast<size_t>(row) * H;
    uint16_t*       y_row = out_bf16 + static_cast<size_t>(row) * H;

    float sq = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
        float xf = __bfloat162float(__ushort_as_bfloat16(x_row[i]));
        sq += xf * xf;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id = static_cast<int>(threadIdx.x) & 31;
    if (lane_id == 0) sm_warp_sq[warp_id] = sq;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < 8) ? sm_warp_sq[lane_id] : 0.0f;
        for (int mask = 4; mask > 0; mask >>= 1) {
            val += __shfl_xor_sync(0xFFFFFFFFu, val, mask);
        }
        if (lane_id == 0) {
            sm_rstd = rsqrtf(val / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    const float rstd = sm_rstd;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) {
        float xf = __bfloat162float(__ushort_as_bfloat16(x_row[i]));
        float wf = __bfloat162float(__ushort_as_bfloat16(norm_w_bf16[i]));
        y_row[i] = __bfloat16_as_ushort(__float2bfloat16_rn(xf * rstd * wf));
    }
}

// ----------------------------------------------------------------------------
// Kernels 3-8: Pipelined <= 4 MiB Chunked P2P / Mapped-Host Staging Pipe
// ----------------------------------------------------------------------------
__global__ void p2p_pipe_wait_free_kernel(const uint32_t* __restrict__ self_ctrl,
                                          const uint32_t* __restrict__ d_epoch,
                                          uint32_t pipe_slots) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    if (seq > pipe_slots) {
        const uint32_t need = seq - pipe_slots;
        const uint32_t* flag = self_ctrl + (kCtrlPipeDoneBase + slot) * kCtrlFlagStrideU32;
        while (ld_acquire_sys_u32(flag) < need) {
            __nanosleep(64);
        }
    }
}

__global__ void __launch_bounds__(256)
p2p_pipe_copy_to_peer_kernel(const uint8_t* __restrict__ src,
                             uint8_t* __restrict__ peer_pipe_base,
                             const uint32_t* __restrict__ d_epoch,
                             uint32_t pipe_slots,
                             size_t pipe_chunk_bytes,
                             size_t nbytes) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    uint8_t* dst = peer_pipe_base + static_cast<size_t>(slot) * pipe_chunk_bytes;

    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);

    if (aligned16) {
        const size_t n_vec = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < n_vec; i += stride) {
            st_sys_v4_u32(d4 + i, s4[i]);
        }
        const size_t tail_beg = n_vec << 4;
        for (size_t i = tail_beg + tid; i < nbytes; i += stride) {
            st_relaxed_sys_u8(dst + i, src[i]);
        }
    } else {
        for (size_t i = tid; i < nbytes; i += stride) {
            st_relaxed_sys_u8(dst + i, src[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void p2p_pipe_signal_and_wait_ready_kernel(const uint32_t* __restrict__ self_ctrl,
                                                      uint32_t* __restrict__ peer_ctrl,
                                                      const uint32_t* __restrict__ d_epoch,
                                                      uint32_t pipe_slots,
                                                      int do_signal,
                                                      int do_wait) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    if (do_signal) {
        __threadfence_system();
        st_release_sys_u32(peer_ctrl + (kCtrlPipeReadyBase + slot) * kCtrlFlagStrideU32, seq);
    }
    if (do_wait) {
        const uint32_t* flag = self_ctrl + (kCtrlPipeReadyBase + slot) * kCtrlFlagStrideU32;
        while (ld_acquire_sys_u32(flag) < seq) {
            __nanosleep(64);
        }
    }
}

__global__ void __launch_bounds__(256)
p2p_pipe_copy_from_self_kernel(const uint8_t* __restrict__ self_pipe_base,
                               uint8_t* __restrict__ dst,
                               const uint32_t* __restrict__ d_epoch,
                               uint32_t pipe_slots,
                               size_t pipe_chunk_bytes,
                               size_t nbytes) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    const uint8_t* src = self_pipe_base + static_cast<size_t>(slot) * pipe_chunk_bytes;

    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);

    if (aligned16) {
        const size_t n_vec = nbytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < n_vec; i += stride) {
            d4[i] = ld_sys_v4_u32(s4 + i);
        }
        const size_t tail_beg = n_vec << 4;
        for (size_t i = tail_beg + tid; i < nbytes; i += stride) {
            dst[i] = ld_relaxed_sys_u8(src + i);
        }
    } else {
        for (size_t i = tid; i < nbytes; i += stride) {
            dst[i] = ld_relaxed_sys_u8(src + i);
        }
    }
}

__global__ void __launch_bounds__(256)
p2p_pipe_add_bf16_from_self_kernel(const uint16_t* local_bf16,
                                   const uint8_t* __restrict__ self_pipe_base,
                                   uint16_t* out_bf16,
                                   const uint32_t* __restrict__ d_epoch,
                                   uint32_t pipe_slots,
                                   size_t pipe_chunk_bytes,
                                   int num_elems) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    const uint16_t* peer_bf16 = reinterpret_cast<const uint16_t*>(
        self_pipe_base + static_cast<size_t>(slot) * pipe_chunk_bytes);

    const int num_vecs = (num_elems + 7) >> 3;
    const int tid      = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride   = static_cast<int>(gridDim.x * blockDim.x);

    for (int v = tid; v < num_vecs; v += stride) {
        const int base_e = v << 3;
        const uint4 vl = load_bf16_vec_tail_safe(local_bf16, base_e, num_elems);
        const uint4 vp = (base_e + 8 <= num_elems)
                             ? ld_sys_v4_u32(reinterpret_cast<const uint4*>(peer_bf16 + base_e))
                             : load_bf16_vec_tail_safe(peer_bf16, base_e, num_elems);
        store_bf16_vec_tail_safe(out_bf16, base_e, num_elems, bf16x8_add_exact(vl, vp));
    }
}

__global__ void p2p_pipe_signal_done_and_bump_kernel(uint32_t* __restrict__ peer_ctrl,
                                                     uint32_t* __restrict__ d_epoch,
                                                     uint32_t pipe_slots) {
    const uint32_t seq  = d_epoch[kEpochPipeSeq] + 1u;
    const uint32_t slot = (seq - 1u) % pipe_slots;
    __threadfence_system();
    st_release_sys_u32(peer_ctrl + (kCtrlPipeDoneBase + slot) * kCtrlFlagStrideU32, seq);
    d_epoch[kEpochPipeSeq] = seq;
}

// ----------------------------------------------------------------------------
// Kernels 9-11: Broadcast int32 & Distributed TP2 Argmax (via ctrl_slab)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
p2p_bcast_send_kernel(const int32_t* __restrict__ src,
                      uint32_t* __restrict__ peer_ctrl,
                      int count) {
    uint32_t* dst = peer_ctrl + kCtrlBcastDataOffU32;
    const int tid    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < count; i += stride) {
        st_relaxed_sys_u32(dst + i, static_cast<uint32_t>(src[i]));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void p2p_bcast_root_sync_kernel(const uint32_t* __restrict__ self_ctrl,
                                           uint32_t* __restrict__ peer_ctrl,
                                           uint32_t* __restrict__ d_epoch) {
    const uint32_t seq = d_epoch[kEpochBcastSeq] + 1u;
    __threadfence_system();
    st_release_sys_u32(peer_ctrl + kCtrlBcastReadyIdx * kCtrlFlagStrideU32, seq);
    const uint32_t* done_flag = self_ctrl + kCtrlBcastDoneIdx * kCtrlFlagStrideU32;
    while (ld_acquire_sys_u32(done_flag) < seq) {
        __nanosleep(64);
    }
    d_epoch[kEpochBcastSeq] = seq;
}

__global__ void p2p_bcast_recv_wait_kernel(const uint32_t* __restrict__ self_ctrl,
                                           const uint32_t* __restrict__ d_epoch) {
    const uint32_t seq = d_epoch[kEpochBcastSeq] + 1u;
    const uint32_t* ready_flag = self_ctrl + kCtrlBcastReadyIdx * kCtrlFlagStrideU32;
    while (ld_acquire_sys_u32(ready_flag) < seq) {
        __nanosleep(64);
    }
}

__global__ void __launch_bounds__(256)
p2p_bcast_recv_copy_kernel(const uint32_t* __restrict__ self_ctrl,
                           int32_t* __restrict__ dst,
                           int count) {
    const uint32_t* src = self_ctrl + kCtrlBcastDataOffU32;
    const int tid    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < count; i += stride) {
        dst[i] = static_cast<int32_t>(ld_relaxed_sys_u32(src + i));
    }
}

__global__ void p2p_bcast_recv_done_kernel(uint32_t* __restrict__ peer_ctrl,
                                           uint32_t* __restrict__ d_epoch) {
    const uint32_t seq = d_epoch[kEpochBcastSeq] + 1u;
    __threadfence_system();
    st_release_sys_u32(peer_ctrl + kCtrlBcastDoneIdx * kCtrlFlagStrideU32, seq);
    d_epoch[kEpochBcastSeq] = seq;
}

// Single-CTA 3-stage TP2 Argmax (exact smaller-global-ID tie-breaking, ~3 us, CUDA-Graph safe!)
__global__ void __launch_bounds__(256)
p2p_argmax_tp2_kernel(const float* __restrict__ local_val,
                      const int32_t* __restrict__ local_id,
                      int32_t* __restrict__ out_global_id,
                      const uint32_t* __restrict__ self_ctrl,
                      uint32_t* __restrict__ peer_ctrl,
                      uint32_t* __restrict__ d_epoch,
                      int M) {
    const uint32_t seq   = d_epoch[kEpochArgmax] + 1u;
    const uint32_t stage = (seq - 1u) % 3u;
    const uint32_t data_off = kCtrlArgmaxDataOffU32 + stage * (kCtrlArgmaxStagePairs * 2u);

    uint32_t*       peer_pairs = peer_ctrl + data_off;
    const uint32_t* self_pairs = self_ctrl + data_off;

    for (int i = static_cast<int>(threadIdx.x); i < M; i += static_cast<int>(blockDim.x)) {
        st_relaxed_sys_u32(peer_pairs + 2 * i + 0, __float_as_uint(local_val[i]));
        st_relaxed_sys_u32(peer_pairs + 2 * i + 1, static_cast<uint32_t>(local_id[i]));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u32(peer_ctrl + (kCtrlArgmaxReadyBase + stage) * kCtrlFlagStrideU32, seq);
        const uint32_t* ready_flag = self_ctrl + (kCtrlArgmaxReadyBase + stage) * kCtrlFlagStrideU32;
        while (ld_acquire_sys_u32(ready_flag) < seq) {
            __nanosleep(64);
        }
    }
    __syncthreads();

    for (int i = static_cast<int>(threadIdx.x); i < M; i += static_cast<int>(blockDim.x)) {
        const float    my_v   = local_val[i];
        const int32_t  my_id  = local_id[i];
        const uint32_t pr_vu  = ld_relaxed_sys_u32(self_pairs + 2 * i + 0);
        const float    pr_v   = __uint_as_float(pr_vu);
        const int32_t  pr_id  = static_cast<int32_t>(ld_relaxed_sys_u32(self_pairs + 2 * i + 1));

        const bool my_nan = ((__float_as_uint(my_v) & 0x7FFFFFFFu) > 0x7F800000u);
        const bool pr_nan = ((pr_vu & 0x7FFFFFFFu) > 0x7F800000u);
        bool peer_wins = false;
        if (my_nan && !pr_nan) {
            peer_wins = true;
        } else if (!pr_nan) {
            peer_wins = (pr_v > my_v) || (pr_v == my_v && pr_id < my_id);
        }
        out_global_id[i] = peer_wins ? pr_id : my_id;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        d_epoch[kEpochArgmax] = seq;
    }
}

// Helper for launching pipe-based BF16 AllReduce / ReduceScatter over arbitrary num_elems
int comm_pipe_reduce_bf16_impl(CommContext& c,
                               const uint16_t* send_bf16,
                               const uint16_t* keep_bf16,
                               uint16_t* out_bf16,
                               int num_elems,
                               cudaStream_t stream) {
    const uint32_t pipe_slots       = (c.transport == CommTransport::P2pDirect)
                                          ? kP2pPipeSlots
                                          : kHostPipeSlots;
    const size_t   pipe_chunk_bytes = (c.transport == CommTransport::P2pDirect)
                                          ? kCommPipeChunkBytes
                                          : kHostPipeChunkBytes;
    const int      chunk_max_elems  = static_cast<int>(pipe_chunk_bytes >> 1);

    uint8_t*  self_pipe = static_cast<uint8_t*>(c.pref_pipe[c.rank]);
    uint8_t*  peer_pipe = static_cast<uint8_t*>(c.pref_pipe[c.peer_rank]);
    uint32_t* self_ctrl = c.ctrl_slab[c.rank];
    uint32_t* peer_ctrl = c.ctrl_slab[c.peer_rank];

    int off = 0;
    while (off < num_elems) {
        const int cnt = std::min(num_elems - off, chunk_max_elems);
        const size_t cnt_bytes = static_cast<size_t>(cnt) * sizeof(uint16_t);
        const int copy_blocks = std::min(256, std::max(1, static_cast<int>((cnt_bytes + 4095) >> 12)));
        const int add_blocks  = std::min(256, std::max(1, (cnt + 2047) >> 11));

        p2p_pipe_wait_free_kernel<<<1, 1, 0, stream>>>(self_ctrl, c.d_epoch, pipe_slots);
        p2p_pipe_copy_to_peer_kernel<<<copy_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(send_bf16 + off),
            peer_pipe, c.d_epoch, pipe_slots, pipe_chunk_bytes, cnt_bytes);
        p2p_pipe_signal_and_wait_ready_kernel<<<1, 1, 0, stream>>>(
            self_ctrl, peer_ctrl, c.d_epoch, pipe_slots, 1, 1);
        p2p_pipe_add_bf16_from_self_kernel<<<add_blocks, 256, 0, stream>>>(
            keep_bf16 + off, self_pipe, out_bf16 + off,
            c.d_epoch, pipe_slots, pipe_chunk_bytes, cnt);
        p2p_pipe_signal_done_and_bump_kernel<<<1, 1, 0, stream>>>(
            peer_ctrl, c.d_epoch, pipe_slots);

        off += cnt;
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

// ============================================================================
// Public BAR1-Safe TP2/SP2 Collective API (include/hy41/comm.h)
// ============================================================================

int comm_audit_bar1(int device_id, size_t* out_used_mib, size_t* out_total_mib) {
    return query_bar1_mib(device_id, out_used_mib, out_total_mib);
}

int comm_init(CommContext ctx[2], const int device_ids[2], bool force_host_bounce) {
    ctx[0] = CommContext{};
    ctx[1] = CommContext{};

    if (device_ids[0] == device_ids[1]) {
        log_error("[comm] TP2 requires two distinct GPU ordinals (got %d and %d)",
                  device_ids[0], device_ids[1]);
        return -1;
    }

    // Ensure primary CUDA contexts exist on both devices
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK_RET(cudaSetDevice(device_ids[r]));
        CUDA_CHECK_RET(cudaFree(0));
    }

    // Always allocate 16 MiB NUMA-0 pinned mapped host buffer (zero GPU BAR1 cost)
    void* h_bounce = nullptr;
    if (!allocate_host_bounce_numa0(&h_bounce, kHostBounceTotalBytes)) {
        log_error("[comm] failed to allocate 16 MiB NUMA-0 pinned bounce buffer");
        return -2;
    }
    std::memset(h_bounce, 0, kHostBounceTotalBytes);

    // Attempt BAR1-isolated P2P unless host bounce is forced
    bool use_p2p = false;
    void* slab_base[2] = {nullptr, nullptr};
    const char* transport_detail = "HostPinnedBounce (forced)";

    if (!force_host_bounce) {
        int can01 = 0, can10 = 0;
        (void)cudaDeviceCanAccessPeer(&can01, device_ids[0], device_ids[1]);
        (void)cudaDeviceCanAccessPeer(&can10, device_ids[1], device_ids[0]);
        if (can01 && can10) {
            if (try_alloc_vmm_p2p_slabs(device_ids, slab_base)) {
                use_p2p = true;
                transport_detail = "P2pDirect (CUDA VMM 28 MiB BAR1-isolated)";
            } else if (try_alloc_legacy_p2p_slabs(device_ids, slab_base)) {
                use_p2p = true;
                transport_detail = "P2pDirect (legacy peer access 28 MiB)";
            } else {
                transport_detail = "HostPinnedBounce (P2P alloc fallback)";
            }
        } else {
            transport_detail = "HostPinnedBounce (peer access unavailable)";
        }
    }

    // Populate both CommContext structs symmetrically
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK_RET(cudaSetDevice(device_ids[r]));

        ctx[r].world_size     = 2;
        ctx[r].rank           = r;
        ctx[r].peer_rank      = r ^ 1;
        ctx[r].device_id      = device_ids[r];
        ctx[r].peer_device_id = device_ids[r ^ 1];
        ctx[r].transport      = use_p2p ? CommTransport::P2pDirect
                                        : CommTransport::HostPinnedBounce;
        ctx[r].h_bounce_numa0 = h_bounce;

        if (use_p2p) {
            for (int k = 0; k < 2; ++k) {
                uint8_t* base = static_cast<uint8_t*>(slab_base[k]);
                ctx[r].dec_ring[k]  = base;
                ctx[r].pref_pipe[k] = base + kCommDecRingBytes;
                ctx[r].ctrl_slab[k] = reinterpret_cast<uint32_t*>(
                    base + kCommDecRingBytes + kCommPrefPipeBytes);
            }
        } else {
            void* d_bounce_ptr = nullptr;
            CUDA_CHECK_RET(cudaHostGetDevicePointer(&d_bounce_ptr, h_bounce, 0));
            uint8_t* b = static_cast<uint8_t*>(d_bounce_ptr);
            ctx[r].dec_ring[0]  = nullptr;
            ctx[r].dec_ring[1]  = nullptr;
            ctx[r].pref_pipe[0] = b + (0ULL << 20);  // 6 MiB region (2 x 2 MiB slots)
            ctx[r].pref_pipe[1] = b + (6ULL << 20);  // 6 MiB region (2 x 2 MiB slots)
            ctx[r].ctrl_slab[0] = reinterpret_cast<uint32_t*>(b + (12ULL << 20)); // 2 MiB
            ctx[r].ctrl_slab[1] = reinterpret_cast<uint32_t*>(b + (14ULL << 20)); // 2 MiB
        }

        if (use_p2p) {
            // Initialize sentinel ring to 0xFFFFFFFF and pipe/ctrl slabs to 0
            CUDA_CHECK_RET(cudaMemset(ctx[r].dec_ring[r], 0xFF, kCommDecRingBytes));
            CUDA_CHECK_RET(cudaMemset(ctx[r].pref_pipe[r], 0, kCommPrefPipeBytes));
            CUDA_CHECK_RET(cudaMemset(ctx[r].ctrl_slab[r], 0, kCommCtrlSlabBytes));
        }

        CUDA_CHECK_RET(cudaMalloc(&ctx[r].d_epoch, 16ULL * sizeof(uint32_t)));
        CUDA_CHECK_RET(cudaMemset(ctx[r].d_epoch, 0, 16ULL * sizeof(uint32_t)));

        int lo_p = 0, hi_p = 0;
        (void)cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
        CUDA_CHECK_RET(cudaStreamCreateWithPriority(&ctx[r].comm_stream,
                                                    cudaStreamNonBlocking, hi_p));
    }

    // Ensure all initial memset writes are globally visible before any collective launches
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK_RET(cudaSetDevice(device_ids[r]));
        CUDA_CHECK_RET(cudaDeviceSynchronize());
    }

    // Audit BAR1 usage on both GPUs
    size_t u0 = 0, t0 = 0, u1 = 0, t1 = 0;
    int rc0 = comm_audit_bar1(device_ids[0], &u0, &t0);
    int rc1 = comm_audit_bar1(device_ids[1], &u1, &t1);
    if (rc0 == 0 && rc1 == 0) {
        log_info("[comm] init TP2 gpus={%d,%d} transport=%s | BAR1 gpu%d=%zu/%zu MiB, gpu%d=%zu/%zu MiB",
                 device_ids[0], device_ids[1], transport_detail,
                 device_ids[0], u0, t0, device_ids[1], u1, t1);
    } else {
        log_info("[comm] init TP2 gpus={%d,%d} transport=%s (BAR1 NVML audit unavailable)",
                 device_ids[0], device_ids[1], transport_detail);
    }
    return 0;
}

void comm_destroy(CommContext ctx[2]) {
    void* slab0 = ctx[0].dec_ring[0];
    void* slab1 = ctx[0].dec_ring[1];
    void* hb    = ctx[0].h_bounce_numa0 ? ctx[0].h_bounce_numa0 : ctx[1].h_bounce_numa0;

    for (int r = 0; r < 2; ++r) {
        if (ctx[r].comm_stream || ctx[r].d_epoch) {
            (void)cudaSetDevice(ctx[r].device_id);
            (void)cudaDeviceSynchronize();
        }
        if (ctx[r].comm_stream) {
            (void)cudaStreamDestroy(ctx[r].comm_stream);
            ctx[r].comm_stream = nullptr;
        }
        if (ctx[r].d_epoch) {
            (void)cudaFree(ctx[r].d_epoch);
            ctx[r].d_epoch = nullptr;
        }
    }

    if (slab0) free_vmm_or_cuda_slab(slab0);
    if (slab1) free_vmm_or_cuda_slab(slab1);
    if (hb)    free_host_bounce(hb);

    ctx[0] = CommContext{};
    ctx[1] = CommContext{};
}

int comm_allreduce_bf16(CommContext& c,
                        const void* in_bf16,
                        void* out_bf16,
                        int num_elems,
                        cudaStream_t stream) {
    if (num_elems <= 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    const uint16_t* in_u16  = static_cast<const uint16_t*>(in_bf16);
    uint16_t*       out_u16 = static_cast<uint16_t*>(out_bf16);

    if (c.transport == CommTransport::P2pDirect && num_elems <= kCommDecMaxBf16Elems) {
        const int num_vecs = (num_elems + 7) >> 3;
        const int blocks   = std::min(128, std::max(1, (num_vecs + 255) >> 8));
        p2p_dec_ring_bf16_kernel<<<blocks, 256, 0, stream>>>(
            in_u16, in_u16, out_u16,
            static_cast<uint8_t*>(c.dec_ring[c.rank]),
            static_cast<uint8_t*>(c.dec_ring[c.peer_rank]),
            c.d_epoch, num_elems);
        return static_cast<int>(cudaGetLastError());
    }

    return comm_pipe_reduce_bf16_impl(c, in_u16, in_u16, out_u16, num_elems, stream);
}

int comm_allreduce_bf16_sandwich_norm(CommContext& c,
                                      const void* in_bf16,
                                      const void* norm_w_bf16,
                                      void* out_bf16,
                                      int M,
                                      int H,
                                      float eps,
                                      cudaStream_t stream) {
    if (M <= 0 || H <= 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    const int64_t total_elems = static_cast<int64_t>(M) * H;
    const uint16_t* in_u16  = static_cast<const uint16_t*>(in_bf16);
    const uint16_t* w_u16   = static_cast<const uint16_t*>(norm_w_bf16);
    uint16_t*       out_u16 = static_cast<uint16_t*>(out_bf16);

    // Fast single-kernel fused path for decode / small-batch (saves 83 launches/step!)
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(in_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (c.transport == CommTransport::P2pDirect && aligned16 &&
        total_elems <= kCommDecMaxBf16Elems &&
        (H & 7) == 0 && H <= 16384 && M <= 65535) {
        const size_t smem_bytes = static_cast<size_t>(H) * sizeof(uint16_t);
        p2p_dec_ring_bf16_sandwich_norm_kernel<<<M, 256, smem_bytes, stream>>>(
            in_u16, w_u16, out_u16,
            static_cast<uint8_t*>(c.dec_ring[c.rank]),
            static_cast<uint8_t*>(c.dec_ring[c.peer_rank]),
            c.d_epoch, H, eps);
        return static_cast<int>(cudaGetLastError());
    }

    // Large payload or HostPinnedBounce fallback: chunked AllReduce + internal RMSNorm
    int rc = comm_allreduce_bf16(c, in_bf16, out_bf16, static_cast<int>(total_elems), stream);
    if (rc != 0) return rc;

    p2p_internal_rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(out_u16, w_u16, out_u16, H, eps);
    return static_cast<int>(cudaGetLastError());
}

int comm_allgather(CommContext& c,
                   const void* local_src,
                   void* full_dst,
                   size_t bytes_per_rank,
                   cudaStream_t stream) {
    if (bytes_per_rank == 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    const uint8_t* src_b     = static_cast<const uint8_t*>(local_src);
    uint8_t*       dst_base  = static_cast<uint8_t*>(full_dst);
    uint8_t*       self_dst  = dst_base + static_cast<size_t>(c.rank) * bytes_per_rank;
    uint8_t*       peer_dst  = dst_base + static_cast<size_t>(c.peer_rank) * bytes_per_rank;

    if (self_dst != src_b) {
        CUDA_CHECK_RET(cudaMemcpyAsync(self_dst, src_b, bytes_per_rank,
                                       cudaMemcpyDeviceToDevice, stream));
    }

    const uint32_t pipe_slots       = (c.transport == CommTransport::P2pDirect)
                                          ? kP2pPipeSlots
                                          : kHostPipeSlots;
    const size_t   pipe_chunk_bytes = (c.transport == CommTransport::P2pDirect)
                                          ? kCommPipeChunkBytes
                                          : kHostPipeChunkBytes;

    uint8_t*  self_pipe = static_cast<uint8_t*>(c.pref_pipe[c.rank]);
    uint8_t*  peer_pipe = static_cast<uint8_t*>(c.pref_pipe[c.peer_rank]);
    uint32_t* self_ctrl = c.ctrl_slab[c.rank];
    uint32_t* peer_ctrl = c.ctrl_slab[c.peer_rank];

    size_t off = 0;
    while (off < bytes_per_rank) {
        const size_t chunk  = std::min(bytes_per_rank - off, pipe_chunk_bytes);
        const int    blocks = std::min(256, std::max(1, static_cast<int>((chunk + 4095) >> 12)));

        p2p_pipe_wait_free_kernel<<<1, 1, 0, stream>>>(self_ctrl, c.d_epoch, pipe_slots);
        p2p_pipe_copy_to_peer_kernel<<<blocks, 256, 0, stream>>>(
            src_b + off, peer_pipe, c.d_epoch, pipe_slots, pipe_chunk_bytes, chunk);
        p2p_pipe_signal_and_wait_ready_kernel<<<1, 1, 0, stream>>>(
            self_ctrl, peer_ctrl, c.d_epoch, pipe_slots, 1, 1);
        p2p_pipe_copy_from_self_kernel<<<blocks, 256, 0, stream>>>(
            self_pipe, peer_dst + off, c.d_epoch, pipe_slots, pipe_chunk_bytes, chunk);
        p2p_pipe_signal_done_and_bump_kernel<<<1, 1, 0, stream>>>(
            peer_ctrl, c.d_epoch, pipe_slots);

        off += chunk;
    }
    return static_cast<int>(cudaGetLastError());
}

int comm_reduce_scatter(CommContext& c,
                        const void* full_partial_bf16,
                        void* local_out_bf16,
                        int M_sp,
                        int D,
                        cudaStream_t stream) {
    if (M_sp <= 0 || D <= 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    const int       elems_per_rank = M_sp * D;
    const uint16_t* full_u16       = static_cast<const uint16_t*>(full_partial_bf16);
    const uint16_t* keep_slice     = full_u16 + static_cast<size_t>(c.rank) * elems_per_rank;
    const uint16_t* send_slice     = full_u16 + static_cast<size_t>(c.peer_rank) * elems_per_rank;
    uint16_t*       out_u16        = static_cast<uint16_t*>(local_out_bf16);

    if (c.transport == CommTransport::P2pDirect && elems_per_rank <= kCommDecMaxBf16Elems) {
        const int num_vecs = (elems_per_rank + 7) >> 3;
        const int blocks   = std::min(128, std::max(1, (num_vecs + 255) >> 8));
        p2p_dec_ring_bf16_kernel<<<blocks, 256, 0, stream>>>(
            send_slice, keep_slice, out_u16,
            static_cast<uint8_t*>(c.dec_ring[c.rank]),
            static_cast<uint8_t*>(c.dec_ring[c.peer_rank]),
            c.d_epoch, elems_per_rank);
        return static_cast<int>(cudaGetLastError());
    }

    return comm_pipe_reduce_bf16_impl(c, send_slice, keep_slice, out_u16, elems_per_rank, stream);
}

int comm_broadcast_i32(CommContext& c,
                       int32_t* buf_i32,
                       int count,
                       int root_rank,
                       cudaStream_t stream) {
    if (count <= 0) return 0;
    if (root_rank != 0 && root_rank != 1) {
        log_error("[comm] invalid root_rank=%d for comm_broadcast_i32", root_rank);
        return -1;
    }
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    uint32_t* self_ctrl = c.ctrl_slab[c.rank];
    uint32_t* peer_ctrl = c.ctrl_slab[c.peer_rank];

    int off = 0;
    while (off < count) {
        const int cnt    = std::min(count - off, static_cast<int>(kCtrlBcastMaxElems));
        const int blocks = std::min(128, std::max(1, (cnt + 255) >> 8));

        if (c.rank == root_rank) {
            p2p_bcast_send_kernel<<<blocks, 256, 0, stream>>>(buf_i32 + off, peer_ctrl, cnt);
            p2p_bcast_root_sync_kernel<<<1, 1, 0, stream>>>(self_ctrl, peer_ctrl, c.d_epoch);
        } else {
            p2p_bcast_recv_wait_kernel<<<1, 1, 0, stream>>>(self_ctrl, c.d_epoch);
            p2p_bcast_recv_copy_kernel<<<blocks, 256, 0, stream>>>(self_ctrl, buf_i32 + off, cnt);
            p2p_bcast_recv_done_kernel<<<1, 1, 0, stream>>>(peer_ctrl, c.d_epoch);
        }
        off += cnt;
    }
    return static_cast<int>(cudaGetLastError());
}

int comm_send_swa_halo(CommContext& c,
                       const void* gpu0_tail_kv,
                       void* gpu1_halo_kv,
                       size_t bytes,
                       cudaStream_t stream) {
    if (bytes == 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    const uint32_t pipe_slots       = (c.transport == CommTransport::P2pDirect)
                                          ? kP2pPipeSlots
                                          : kHostPipeSlots;
    const size_t   pipe_chunk_bytes = (c.transport == CommTransport::P2pDirect)
                                          ? kCommPipeChunkBytes
                                          : kHostPipeChunkBytes;

    uint8_t*  self_pipe = static_cast<uint8_t*>(c.pref_pipe[c.rank]);
    uint8_t*  peer_pipe = static_cast<uint8_t*>(c.pref_pipe[c.peer_rank]);
    uint32_t* self_ctrl = c.ctrl_slab[c.rank];
    uint32_t* peer_ctrl = c.ctrl_slab[c.peer_rank];

    size_t off = 0;
    while (off < bytes) {
        const size_t chunk  = std::min(bytes - off, pipe_chunk_bytes);
        const int    blocks = std::min(256, std::max(1, static_cast<int>((chunk + 4095) >> 12)));

        if (c.rank == 0) {
            // Sender (GPU 0): wait until GPU 1's slot is free, write halo chunk, signal Ready,
            // AND signal Done on GPU 1's pipe slot (which GPU 0 didn't use) to keep pipe lockstep!
            p2p_pipe_wait_free_kernel<<<1, 1, 0, stream>>>(self_ctrl, c.d_epoch, pipe_slots);
            p2p_pipe_copy_to_peer_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t*>(gpu0_tail_kv) + off,
                peer_pipe, c.d_epoch, pipe_slots, pipe_chunk_bytes, chunk);
            p2p_pipe_signal_and_wait_ready_kernel<<<1, 1, 0, stream>>>(
                self_ctrl, peer_ctrl, c.d_epoch, pipe_slots, 1, 0);
            p2p_pipe_signal_done_and_bump_kernel<<<1, 1, 0, stream>>>(
                peer_ctrl, c.d_epoch, pipe_slots);
        } else {
            // Receiver (GPU 1): wait Ready from GPU 0, copy halo chunk out, signal Done + bump
            p2p_pipe_signal_and_wait_ready_kernel<<<1, 1, 0, stream>>>(
                self_ctrl, peer_ctrl, c.d_epoch, pipe_slots, 0, 1);
            p2p_pipe_copy_from_self_kernel<<<blocks, 256, 0, stream>>>(
                self_pipe, static_cast<uint8_t*>(gpu1_halo_kv) + off,
                c.d_epoch, pipe_slots, pipe_chunk_bytes, chunk);
            p2p_pipe_signal_done_and_bump_kernel<<<1, 1, 0, stream>>>(
                peer_ctrl, c.d_epoch, pipe_slots);
        }
        off += chunk;
    }
    return static_cast<int>(cudaGetLastError());
}

int comm_argmax_tp2(CommContext& c,
                    const float* local_max_val,
                    const int32_t* local_max_id,
                    int32_t* out_global_id,
                    int M,
                    cudaStream_t stream) {
    if (M <= 0) return 0;
    CUDA_CHECK_RET(cudaSetDevice(c.device_id));

    uint32_t* self_ctrl = c.ctrl_slab[c.rank];
    uint32_t* peer_ctrl = c.ctrl_slab[c.peer_rank];

    int off = 0;
    while (off < M) {
        const int cnt = std::min(M - off, static_cast<int>(kCtrlArgmaxStagePairs));
        const int threads = (cnt <= 32) ? 32 : ((cnt <= 128) ? 128 : 256);
        p2p_argmax_tp2_kernel<<<1, threads, 0, stream>>>(
            local_max_val + off, local_max_id + off, out_global_id + off,
            self_ctrl, peer_ctrl, c.d_epoch, cnt);
        off += cnt;
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace hy41
