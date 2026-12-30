#include "hy41/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hy41 {

int KVPool::init(int dev_id, const RuntimeConfig& cfg) {
    // Clean up any prior allocations if re-initialized.
    if (d_sparse_kv || d_idx_pool || d_swa_rings ||
        d_kv_page_tables || d_idx_page_tables || d_idx_tail_cache) {
        destroy();
    }

    device_id = dev_id;
    CUDA_CHECK_RET(cudaSetDevice(device_id));

    max_slots        = (cfg.max_concurrency > 0) ? cfg.max_concurrency : 64;
    num_sparse_pages = (cfg.kv_sparse_pages > 0) ? cfg.kv_sparse_pages : 8192;
    num_idx_pages    = (cfg.kv_idx_pages > 0) ? cfg.kv_idx_pages : 2048;
    swa_circular_cap = kSwaCircularCap;

    // Ensure max_pages_per_slot is a multiple of 4 so max_pages_per_slot / 4
    // cleanly indexes 64-group (256-token) IndexPoolCache pages.
    int pages_from_model = (cfg.max_model_len + kKvPageSize - 1) / kKvPageSize;
    if (pages_from_model < 4) pages_from_model = 4;
    max_pages_per_slot = ((pages_from_model + 3) / 4) * 4;

    const int max_idx_pages_per_slot = max_pages_per_slot / 4;

    const size_t sparse_kv_bytes =
        static_cast<size_t>(kNumSparseLayers) *
        static_cast<size_t>(num_sparse_pages) *
        static_cast<size_t>(kKvPageBytes);
    const size_t idx_pool_bytes =
        static_cast<size_t>(kNumSparseLayers) *
        static_cast<size_t>(num_idx_pages) *
        static_cast<size_t>(kIdxPoolPageBytes);
    const size_t swa_rings_bytes =
        static_cast<size_t>(kNumSwaLayers) *
        static_cast<size_t>(max_slots) *
        static_cast<size_t>(swa_circular_cap) *
        static_cast<size_t>(kFp8DsMlaBytesPerTok);
    const size_t kv_pt_bytes =
        static_cast<size_t>(max_slots) *
        static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t);
    const size_t idx_pt_bytes =
        static_cast<size_t>(max_slots) *
        static_cast<size_t>(max_idx_pages_per_slot) * sizeof(int32_t);
    const size_t idx_tail_bytes =
        static_cast<size_t>(kNumSparseLayers) *
        static_cast<size_t>(max_slots) *
        static_cast<size_t>(kIdxTailRingCap) *
        static_cast<size_t>(kIdxTailEntryFloats) * sizeof(float);

    // Strictly local device allocations (NEVER IPC-exported or BAR1 P2P-mapped).
    cudaError_t err = cudaSuccess;
    auto alloc_checked = [&](void** ptr, size_t bytes, const char* label) -> bool {
        err = cudaMalloc(ptr, bytes);
        if (err != cudaSuccess) {
            std::fprintf(stderr,
                         "[HY41 KVPool] dev=%d cudaMalloc(%s, %.2f MiB) failed: %s\n",
                         device_id, label,
                         static_cast<double>(bytes) / (1024.0 * 1024.0),
                         cudaGetErrorString(err));
            return false;
        }
        return true;
    };

    if (!alloc_checked(reinterpret_cast<void**>(&d_sparse_kv), sparse_kv_bytes, "d_sparse_kv") ||
        !alloc_checked(reinterpret_cast<void**>(&d_idx_pool), idx_pool_bytes, "d_idx_pool") ||
        !alloc_checked(reinterpret_cast<void**>(&d_swa_rings), swa_rings_bytes, "d_swa_rings") ||
        !alloc_checked(reinterpret_cast<void**>(&d_kv_page_tables), kv_pt_bytes, "d_kv_page_tables") ||
        !alloc_checked(reinterpret_cast<void**>(&d_idx_page_tables), idx_pt_bytes, "d_idx_page_tables") ||
        !alloc_checked(reinterpret_cast<void**>(&d_idx_tail_cache), idx_tail_bytes, "d_idx_tail_cache")) {
        destroy();
        return static_cast<int>(err);
    }

    // Initialize page tables to -1 (0xFF bytes) and zero-init cache pools.
    if ((err = cudaMemset(d_kv_page_tables, 0xFF, kv_pt_bytes)) != cudaSuccess ||
        (err = cudaMemset(d_idx_page_tables, 0xFF, idx_pt_bytes)) != cudaSuccess ||
        (err = cudaMemset(d_idx_tail_cache, 0, idx_tail_bytes)) != cudaSuccess ||
        (err = cudaMemset(d_swa_rings, 0, swa_rings_bytes)) != cudaSuccess ||
        (err = cudaMemset(d_idx_pool, 0, idx_pool_bytes)) != cudaSuccess ||
        (err = cudaMemset(d_sparse_kv, 0, sparse_kv_bytes)) != cudaSuccess) {
        std::fprintf(stderr, "[HY41 KVPool] dev=%d cudaMemset failed: %s\n",
                     device_id, cudaGetErrorString(err));
        destroy();
        return static_cast<int>(err);
    }

    h_slot_seq_len.assign(static_cast<size_t>(max_slots), 0);
    h_kv_pt.assign(static_cast<size_t>(max_slots), {});
    h_idx_pt.assign(static_cast<size_t>(max_slots), {});
    h_slot_tokens.assign(static_cast<size_t>(max_slots), {});
    h_slot_pinned_blocks.assign(static_cast<size_t>(max_slots), {});

    // Populate free stacks in reverse order so sequential pop_back yields 0, 1, 2, ...
    h_free_kv_pages.resize(static_cast<size_t>(num_sparse_pages));
    for (int i = 0; i < num_sparse_pages; ++i) {
        h_free_kv_pages[static_cast<size_t>(i)] = num_sparse_pages - 1 - i;
    }
    h_free_idx_pages.resize(static_cast<size_t>(num_idx_pages));
    for (int i = 0; i < num_idx_pages; ++i) {
        h_free_idx_pages[static_cast<size_t>(i)] = num_idx_pages - 1 - i;
    }

    if (cfg.verbose) {
        const double total_gib =
            static_cast<double>(sparse_kv_bytes + idx_pool_bytes + swa_rings_bytes +
                                kv_pt_bytes + idx_pt_bytes + idx_tail_bytes) /
            (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[HY41 KVPool] dev=%d initialized: %.4f GiB "
                     "(sparse_pages=%d, idx_pages=%d, slots=%d, swa_cap=%d, max_pages/slot=%d)\n",
                     device_id, total_gib, num_sparse_pages, num_idx_pages,
                     max_slots, swa_circular_cap, max_pages_per_slot);
    }
    return 0;
}

void KVPool::destroy() {
    if (prefix_cache != nullptr) {
        delete prefix_cache;
        prefix_cache = nullptr;
    }
    if (d_sparse_kv || d_idx_pool || d_swa_rings ||
        d_kv_page_tables || d_idx_page_tables || d_idx_tail_cache) {
        cudaSetDevice(device_id);
    }
    if (d_sparse_kv)       { cudaFree(d_sparse_kv);       d_sparse_kv = nullptr; }
    if (d_idx_pool)        { cudaFree(d_idx_pool);        d_idx_pool = nullptr; }
    if (d_swa_rings)       { cudaFree(d_swa_rings);       d_swa_rings = nullptr; }
    if (d_kv_page_tables)  { cudaFree(d_kv_page_tables);  d_kv_page_tables = nullptr; }
    if (d_idx_page_tables) { cudaFree(d_idx_page_tables); d_idx_page_tables = nullptr; }
    if (d_idx_tail_cache)  { cudaFree(d_idx_tail_cache);  d_idx_tail_cache = nullptr; }

    h_slot_seq_len.clear();
    h_kv_pt.clear();
    h_idx_pt.clear();
    h_free_kv_pages.clear();
    h_free_idx_pages.clear();
    h_slot_tokens.clear();
    h_slot_pinned_blocks.clear();
}

int KVPool::ensure_slot_capacity(int slot_id, int target_seq_len, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots || target_seq_len < 0) {
        std::fprintf(stderr,
                     "[HY41 KVPool] ensure_slot_capacity invalid args: slot=%d (max=%d), target=%d\n",
                     slot_id, max_slots, target_seq_len);
        return -1;
    }
    if (target_seq_len == 0) return 0;

    constexpr int kTokensPerIdxPage = kIdxPoolPageGroups * kIdxCompressRatio; // 64 * 4 = 256
    const int req_kv_pages  = (target_seq_len + kKvPageSize - 1) / kKvPageSize;
    const int req_idx_pages = (target_seq_len + kTokensPerIdxPage - 1) / kTokensPerIdxPage;
    const int max_idx_pages_per_slot = max_pages_per_slot / 4;

    if (req_kv_pages > max_pages_per_slot || req_idx_pages > max_idx_pages_per_slot) {
        std::fprintf(stderr,
                     "[HY41 KVPool] slot=%d target_seq_len=%d exceeds per-slot page limit "
                     "(req_kv=%d/%d, req_idx=%d/%d)\n",
                     slot_id, target_seq_len, req_kv_pages, max_pages_per_slot,
                     req_idx_pages, max_idx_pages_per_slot);
        return -1;
    }

    auto& kv_pt  = h_kv_pt[static_cast<size_t>(slot_id)];
    auto& idx_pt = h_idx_pt[static_cast<size_t>(slot_id)];

    const int old_kv  = static_cast<int>(kv_pt.size());
    const int old_idx = static_cast<int>(idx_pt.size());
    const int need_kv  = std::max(0, req_kv_pages - old_kv);
    const int need_idx = std::max(0, req_idx_pages - old_idx);

    if (need_kv == 0 && need_idx == 0) return 0;

    // On-demand leaf-first LRU eviction from prefix cache if free pages run low.
    if (prefix_cache != nullptr && prefix_cache->enabled()) {
        while (static_cast<size_t>(need_kv) > h_free_kv_pages.size() ||
               static_cast<size_t>(need_idx) > h_free_idx_pages.size()) {
            int32_t ev_kv = -1, ev_idx = -1;
            if (!prefix_cache->evict_one_leaf(&ev_kv, &ev_idx)) break;
            if (ev_kv >= 0) h_free_kv_pages.push_back(ev_kv);
            if (ev_idx >= 0) h_free_idx_pages.push_back(ev_idx);
        }
    }

    // Atomic free-page check before mutating host state.
    if (static_cast<size_t>(need_kv) > h_free_kv_pages.size() ||
        static_cast<size_t>(need_idx) > h_free_idx_pages.size()) {
        std::fprintf(stderr,
                     "[HY41 KVPool] dev=%d OOM pages for slot=%d: need_kv=%d (free=%zu), need_idx=%d (free=%zu)\n",
                     device_id, slot_id, need_kv, h_free_kv_pages.size(),
                     need_idx, h_free_idx_pages.size());
        return -1;
    }

    CUDA_CHECK_RET(cudaSetDevice(device_id));

    if (need_kv > 0) {
        kv_pt.reserve(static_cast<size_t>(req_kv_pages));
        for (int i = 0; i < need_kv; ++i) {
            kv_pt.push_back(h_free_kv_pages.back());
            h_free_kv_pages.pop_back();
        }
        int32_t* dst = d_kv_page_tables +
                       static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot) +
                       static_cast<size_t>(old_kv);
        CUDA_CHECK_RET(cudaMemcpyAsync(dst,
                                       kv_pt.data() + old_kv,
                                       static_cast<size_t>(need_kv) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice,
                                       stream));
    }

    if (need_idx > 0) {
        idx_pt.reserve(static_cast<size_t>(req_idx_pages));
        for (int i = 0; i < need_idx; ++i) {
            idx_pt.push_back(h_free_idx_pages.back());
            h_free_idx_pages.pop_back();
        }
        int32_t* dst = d_idx_page_tables +
                       static_cast<size_t>(slot_id) * static_cast<size_t>(max_idx_pages_per_slot) +
                       static_cast<size_t>(old_idx);
        CUDA_CHECK_RET(cudaMemcpyAsync(dst,
                                       idx_pt.data() + old_idx,
                                       static_cast<size_t>(need_idx) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice,
                                       stream));
    }

    return 0;
}

void KVPool::reset_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;

    if (prefix_cache != nullptr &&
        static_cast<size_t>(slot_id) < h_slot_pinned_blocks.size() &&
        !h_slot_pinned_blocks[static_cast<size_t>(slot_id)].empty()) {
        prefix_cache->unpin_blocks(h_slot_pinned_blocks[static_cast<size_t>(slot_id)]);
        h_slot_pinned_blocks[static_cast<size_t>(slot_id)].clear();
    }

    auto& kv_pt  = h_kv_pt[static_cast<size_t>(slot_id)];
    auto& idx_pt = h_idx_pt[static_cast<size_t>(slot_id)];

    // Return only non-cache-owned pages in reverse order; cache-owned pages stay resident for reuse!
    for (auto it = kv_pt.rbegin(); it != kv_pt.rend(); ++it) {
        if (prefix_cache == nullptr || !prefix_cache->owns_kv_page(*it)) {
            h_free_kv_pages.push_back(*it);
        }
    }
    kv_pt.clear();

    for (auto it = idx_pt.rbegin(); it != idx_pt.rend(); ++it) {
        if (prefix_cache == nullptr || !prefix_cache->owns_idx_page(*it)) {
            h_free_idx_pages.push_back(*it);
        }
    }
    idx_pt.clear();

    h_slot_seq_len[static_cast<size_t>(slot_id)] = 0;
    h_slot_tokens[static_cast<size_t>(slot_id)].clear();

    if (d_kv_page_tables || d_idx_page_tables || d_idx_tail_cache || d_swa_rings) {
        cudaSetDevice(device_id);
        const int max_idx_pages_per_slot = max_pages_per_slot / 4;
        if (d_kv_page_tables) {
            int32_t* row = d_kv_page_tables +
                           static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot);
            CUDA_CHECK(cudaMemset(row, 0xFF, static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
        }
        if (d_idx_page_tables) {
            int32_t* row = d_idx_page_tables +
                           static_cast<size_t>(slot_id) * static_cast<size_t>(max_idx_pages_per_slot);
            CUDA_CHECK(cudaMemset(row, 0xFF, static_cast<size_t>(max_idx_pages_per_slot) * sizeof(int32_t)));
        }
        if (d_idx_tail_cache) {
            const size_t slot_tail_floats =
                static_cast<size_t>(kIdxTailRingCap) * static_cast<size_t>(kIdxTailEntryFloats);
            for (int l = 0; l < kNumSparseLayers; ++l) {
                float* dst = d_idx_tail_cache +
                             (static_cast<size_t>(l) * static_cast<size_t>(max_slots) +
                              static_cast<size_t>(slot_id)) * slot_tail_floats;
                CUDA_CHECK(cudaMemset(dst, 0, slot_tail_floats * sizeof(float)));
            }
        }
        if (d_swa_rings && swa_circular_cap > 0) {
            const size_t slot_swa_bytes =
                static_cast<size_t>(swa_circular_cap) * static_cast<size_t>(kFp8DsMlaBytesPerTok);
            for (int l = 0; l < kNumSwaLayers; ++l) {
                uint8_t* dst = d_swa_rings +
                               (static_cast<size_t>(l) * static_cast<size_t>(max_slots) +
                                static_cast<size_t>(slot_id)) * slot_swa_bytes;
                CUDA_CHECK(cudaMemset(dst, 0, slot_swa_bytes));
            }
        }
    }
}

void KVPool::enable_prefix_cache(int capacity_blocks, int swa_rebuild_window) {
    if (prefix_cache == nullptr) {
        prefix_cache = new Block64PrefixCache();
    }
    const int cap = (capacity_blocks > 0) ? capacity_blocks : num_sparse_pages;
    prefix_cache->init(cap, swa_rebuild_window);
    if (static_cast<int>(h_slot_pinned_blocks.size()) < max_slots) {
        h_slot_pinned_blocks.resize(static_cast<size_t>(max_slots));
    }
}

void KVPool::disable_prefix_cache() {
    if (prefix_cache == nullptr) return;

    for (auto& pins : h_slot_pinned_blocks) {
        if (!pins.empty()) {
            prefix_cache->unpin_blocks(pins);
            pins.clear();
        }
    }

    std::vector<int32_t> released_kv;
    std::vector<int32_t> released_idx;
    prefix_cache->clear(&released_kv, &released_idx);

    // Only return pages that are NOT currently referenced by any active slot.
    std::vector<uint8_t> active_kv(static_cast<size_t>(std::max(0, num_sparse_pages)), 0);
    std::vector<uint8_t> active_idx(static_cast<size_t>(std::max(0, num_idx_pages)), 0);
    for (const auto& pt : h_kv_pt) {
        for (int32_t pg : pt) {
            if (pg >= 0 && static_cast<size_t>(pg) < active_kv.size()) {
                active_kv[static_cast<size_t>(pg)] = 1;
            }
        }
    }
    for (const auto& pt : h_idx_pt) {
        for (int32_t pg : pt) {
            if (pg >= 0 && static_cast<size_t>(pg) < active_idx.size()) {
                active_idx[static_cast<size_t>(pg)] = 1;
            }
        }
    }

    for (int32_t pg : released_kv) {
        if (pg >= 0 && static_cast<size_t>(pg) < active_kv.size() && !active_kv[static_cast<size_t>(pg)]) {
            h_free_kv_pages.push_back(pg);
        }
    }
    for (int32_t pg : released_idx) {
        if (pg >= 0 && static_cast<size_t>(pg) < active_idx.size() && !active_idx[static_cast<size_t>(pg)]) {
            h_free_idx_pages.push_back(pg);
        }
    }

    delete prefix_cache;
    prefix_cache = nullptr;
}

int KVPool::attach_prefix_pages(int slot_id,
                                const PrefixMatchResult& match,
                                const int32_t* prefix_tokens,
                                cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= max_slots) {
        std::fprintf(stderr, "[HY41 KVPool] attach_prefix_pages invalid slot_id=%d (max=%d)\n",
                     slot_id, max_slots);
        return -1;
    }
    if (match.reusable_tokens <= 0 || match.kv_pages.empty()) {
        reset_slot(slot_id);
        return 0;
    }

    const int req_kv  = static_cast<int>(match.kv_pages.size());
    const int req_idx = static_cast<int>(match.idx_pages.size());
    const int max_idx_pages_per_slot = max_pages_per_slot / 4;

    if (match.reusable_tokens != req_kv * kKvPageSize ||
        req_kv > max_pages_per_slot ||
        req_idx > max_idx_pages_per_slot) {
        std::fprintf(stderr,
                     "[HY41 KVPool] attach_prefix_pages invalid match: reusable=%d kv=%d/%d idx=%d/%d\n",
                     match.reusable_tokens, req_kv, max_pages_per_slot,
                     req_idx, max_idx_pages_per_slot);
        return -1;
    }

    if (static_cast<int>(h_slot_pinned_blocks.size()) < max_slots) {
        h_slot_pinned_blocks.resize(static_cast<size_t>(max_slots));
    }

    auto& kv_pt    = h_kv_pt[static_cast<size_t>(slot_id)];
    auto& idx_pt   = h_idx_pt[static_cast<size_t>(slot_id)];
    auto& old_pins = h_slot_pinned_blocks[static_cast<size_t>(slot_id)];

    // Pin the newly attached blocks BEFORE unpinning old slot blocks so shared blocks never drop to 0.
    if (prefix_cache != nullptr && !match.block_hashes.empty()) {
        prefix_cache->pin_blocks(match.block_hashes);
    }
    if (prefix_cache != nullptr && !old_pins.empty()) {
        prefix_cache->unpin_blocks(old_pins);
    }
    old_pins = match.block_hashes;

    const bool preserve_same_slot =
        match.same_slot_hit &&
        static_cast<int>(kv_pt.size()) >= req_kv &&
        std::equal(match.kv_pages.begin(), match.kv_pages.end(), kv_pt.begin()) &&
        static_cast<int>(idx_pt.size()) >= req_idx &&
        std::equal(match.idx_pages.begin(), match.idx_pages.end(), idx_pt.begin());

    if (preserve_same_slot) {
        // Keep existing prefix KV + SWA ring + partial IndexPool page (if reusable_tokens % 256 != 0).
        for (int i = static_cast<int>(kv_pt.size()) - 1; i >= req_kv; --i) {
            const int32_t pg = kv_pt[static_cast<size_t>(i)];
            if (prefix_cache == nullptr || !prefix_cache->owns_kv_page(pg)) {
                h_free_kv_pages.push_back(pg);
            }
        }
        kv_pt.resize(static_cast<size_t>(req_kv));

        constexpr int kTokensPerIdxPage = kIdxPoolPageGroups * kIdxCompressRatio; // 256
        const int keep_idx = std::min(static_cast<int>(idx_pt.size()),
                                      (match.reusable_tokens + kTokensPerIdxPage - 1) / kTokensPerIdxPage);
        for (int i = static_cast<int>(idx_pt.size()) - 1; i >= keep_idx; --i) {
            const int32_t pg = idx_pt[static_cast<size_t>(i)];
            if (prefix_cache == nullptr || !prefix_cache->owns_idx_page(pg)) {
                h_free_idx_pages.push_back(pg);
            }
        }
        idx_pt.resize(static_cast<size_t>(keep_idx));
    } else {
        // Cross-slot or fresh attach: release any non-cache-owned pages previously held by slot_id.
        for (auto it = kv_pt.rbegin(); it != kv_pt.rend(); ++it) {
            if (prefix_cache == nullptr || !prefix_cache->owns_kv_page(*it)) {
                h_free_kv_pages.push_back(*it);
            }
        }
        for (auto it = idx_pt.rbegin(); it != idx_pt.rend(); ++it) {
            if (prefix_cache == nullptr || !prefix_cache->owns_idx_page(*it)) {
                h_free_idx_pages.push_back(*it);
            }
        }
        kv_pt  = match.kv_pages;
        idx_pt = match.idx_pages;
    }

    h_slot_seq_len[static_cast<size_t>(slot_id)] = match.reusable_tokens;
    if (prefix_tokens != nullptr) {
        h_slot_tokens[static_cast<size_t>(slot_id)].assign(
            prefix_tokens, prefix_tokens + match.reusable_tokens);
    } else {
        h_slot_tokens[static_cast<size_t>(slot_id)].clear();
    }

    if (d_kv_page_tables || d_idx_page_tables || (!preserve_same_slot && d_idx_tail_cache)) {
        CUDA_CHECK_RET(cudaSetDevice(device_id));
        if (d_kv_page_tables && !kv_pt.empty()) {
            int32_t* dst = d_kv_page_tables +
                           static_cast<size_t>(slot_id) * static_cast<size_t>(max_pages_per_slot);
            CUDA_CHECK_RET(cudaMemcpyAsync(dst,
                                           kv_pt.data(),
                                           kv_pt.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice,
                                           stream));
        }
        if (d_idx_page_tables && !idx_pt.empty()) {
            int32_t* dst = d_idx_page_tables +
                           static_cast<size_t>(slot_id) * static_cast<size_t>(max_idx_pages_per_slot);
            CUDA_CHECK_RET(cudaMemcpyAsync(dst,
                                           idx_pt.data(),
                                           idx_pt.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice,
                                           stream));
        }
        if (!preserve_same_slot && d_idx_tail_cache) {
            const size_t slot_tail_floats =
                static_cast<size_t>(kIdxTailRingCap) * static_cast<size_t>(kIdxTailEntryFloats);
            for (int l = 0; l < kNumSparseLayers; ++l) {
                float* dst = d_idx_tail_cache +
                             (static_cast<size_t>(l) * static_cast<size_t>(max_slots) +
                              static_cast<size_t>(slot_id)) * slot_tail_floats;
                CUDA_CHECK_RET(cudaMemsetAsync(dst, 0, slot_tail_floats * sizeof(float), stream));
            }
        }
    }

    return 0;
}

int KVPool::commit_slot_prefix_blocks(int slot_id) {
    if (prefix_cache == nullptr || !prefix_cache->enabled()) return 0;
    if (slot_id < 0 || slot_id >= max_slots) return 0;

    const auto& toks   = h_slot_tokens[static_cast<size_t>(slot_id)];
    const auto& kv_pt  = h_kv_pt[static_cast<size_t>(slot_id)];
    const auto& idx_pt = h_idx_pt[static_cast<size_t>(slot_id)];

    const int n_tokens = std::min(h_slot_seq_len[static_cast<size_t>(slot_id)],
                                  static_cast<int>(toks.size()));
    int n_blocks = n_tokens / kKvPageSize;
    if (n_blocks > static_cast<int>(kv_pt.size())) {
        n_blocks = static_cast<int>(kv_pt.size());
    }
    if (n_blocks <= 0) return 0;

    std::vector<int32_t> evicted_kv;
    std::vector<int32_t> evicted_idx;
    const int inserted = prefix_cache->insert_prefix(
        toks.data(),
        n_blocks * kKvPageSize,
        kv_pt,
        idx_pt,
        slot_id,
        &evicted_kv,
        &evicted_idx);

    for (int32_t pg : evicted_kv)  h_free_kv_pages.push_back(pg);
    for (int32_t pg : evicted_idx) h_free_idx_pages.push_back(pg);

    // Pin every block whose physical KV page is now owned by the prefix cache so
    // active slots can never have their live KV/IndexPool pages evicted mid-request.
    std::vector<BlockHash128> new_pins;
    new_pins.reserve(static_cast<size_t>(n_blocks));
    BlockHash128 h{};
    for (int b = 0; b < n_blocks; ++b) {
        h = compute_block64_hash(
            h,
            toks.data() + static_cast<size_t>(b) * static_cast<size_t>(kKvPageSize),
            kKvPageSize);
        if (prefix_cache->owns_kv_page(kv_pt[static_cast<size_t>(b)])) {
            new_pins.push_back(h);
        }
    }

    if (static_cast<int>(h_slot_pinned_blocks.size()) < max_slots) {
        h_slot_pinned_blocks.resize(static_cast<size_t>(max_slots));
    }
    auto& old_pins = h_slot_pinned_blocks[static_cast<size_t>(slot_id)];
    if (!new_pins.empty()) {
        prefix_cache->pin_blocks(new_pins);
    }
    if (!old_pins.empty()) {
        prefix_cache->unpin_blocks(old_pins);
    }
    old_pins = std::move(new_pins);

    return inserted;
}

PrefixCacheStats KVPool::prefix_cache_stats() const {
    if (prefix_cache == nullptr) return PrefixCacheStats{};
    return prefix_cache->stats();
}

} // namespace hy41
