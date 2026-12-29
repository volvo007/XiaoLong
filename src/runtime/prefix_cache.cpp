#include "hy41/prefix_cache.h"

#include <algorithm>
#include <set>
#include <unordered_map>
#include <utility>

namespace hy41 {

struct Block64PrefixCache::Impl {
    struct Node {
        BlockHash128 hash{};
        BlockHash128 parent_hash{};
        int32_t      kv_page_id      = -1;
        int32_t      idx_page_id     = -1;
        int          owner_slot_id   = -1;
        int          pin_count       = 0;
        int          temp_pin        = 0; // Internal guard during insert_prefix
        int          child_count     = 0;
        uint64_t     last_access_seq = 0;
        bool         in_evict_lru    = false;
    };

    int      capacity_blocks_    = 0;
    int      swa_rebuild_window_ = kPrefixDefaultSwaTail;
    uint64_t access_clock_       = 0;

    std::unordered_map<BlockHash128, std::unique_ptr<Node>, BlockHash128Hash> nodes_;
    // Ordered strictly by (last_access_seq, node*) -> .begin() is always the LRU unpinned leaf!
    std::set<std::pair<uint64_t, Node*>> evictable_leaves_;
    // Physical page ownership reference counts across resident blocks.
    std::unordered_map<int32_t, int> kv_page_refcnt_;
    std::unordered_map<int32_t, int> idx_page_refcnt_;

    PrefixCacheStats stats_{};

    void sync_evictable(Node* n) {
        const bool can_evict = (n->child_count == 0 && n->pin_count == 0 && n->temp_pin == 0);
        if (can_evict && !n->in_evict_lru) {
            evictable_leaves_.emplace(n->last_access_seq, n);
            n->in_evict_lru = true;
        } else if (!can_evict && n->in_evict_lru) {
            evictable_leaves_.erase(std::make_pair(n->last_access_seq, n));
            n->in_evict_lru = false;
        }
    }

    void touch_node(Node* n) {
        if (n->in_evict_lru) {
            evictable_leaves_.erase(std::make_pair(n->last_access_seq, n));
            n->last_access_seq = ++access_clock_;
            evictable_leaves_.emplace(n->last_access_seq, n);
        } else {
            n->last_access_seq = ++access_clock_;
        }
    }

    bool evict_one_leaf_impl(int32_t* out_kv_page, int32_t* out_idx_page) {
        if (out_kv_page) *out_kv_page = -1;
        if (out_idx_page) *out_idx_page = -1;

        if (evictable_leaves_.empty()) return false;

        auto first_it = evictable_leaves_.begin();
        Node* victim = first_it->second;
        evictable_leaves_.erase(first_it);
        victim->in_evict_lru = false;

        const BlockHash128 victim_hash = victim->hash;
        const BlockHash128 parent_hash = victim->parent_hash;
        const int32_t kv_pg  = victim->kv_page_id;
        const int32_t idx_pg = victim->idx_page_id;

        if (kv_pg >= 0) {
            auto kit = kv_page_refcnt_.find(kv_pg);
            if (kit != kv_page_refcnt_.end()) {
                if (--(kit->second) <= 0) {
                    kv_page_refcnt_.erase(kit);
                    if (out_kv_page) *out_kv_page = kv_pg;
                }
            }
        }
        if (idx_pg >= 0) {
            auto iit = idx_page_refcnt_.find(idx_pg);
            if (iit != idx_page_refcnt_.end()) {
                if (--(iit->second) <= 0) {
                    idx_page_refcnt_.erase(iit);
                    if (out_idx_page) *out_idx_page = idx_pg;
                }
            }
        }

        nodes_.erase(victim_hash);
        stats_.evictions++;
        stats_.cached_blocks = static_cast<uint64_t>(nodes_.size());

        if (!parent_hash.is_zero()) {
            auto pit = nodes_.find(parent_hash);
            if (pit != nodes_.end()) {
                Node* parent = pit->second.get();
                if (parent->child_count > 0) {
                    parent->child_count--;
                }
                sync_evictable(parent);
            }
        }
        return true;
    }

    void clear_impl(std::vector<int32_t>* released_kv_pages,
                    std::vector<int32_t>* released_idx_pages) {
        if (released_kv_pages) {
            released_kv_pages->reserve(released_kv_pages->size() + kv_page_refcnt_.size());
            for (const auto& kv : kv_page_refcnt_) {
                if (kv.second > 0) released_kv_pages->push_back(kv.first);
            }
        }
        if (released_idx_pages) {
            released_idx_pages->reserve(released_idx_pages->size() + idx_page_refcnt_.size());
            for (const auto& kv : idx_page_refcnt_) {
                if (kv.second > 0) released_idx_pages->push_back(kv.first);
            }
        }
        evictable_leaves_.clear();
        nodes_.clear();
        kv_page_refcnt_.clear();
        idx_page_refcnt_.clear();
        stats_.cached_blocks = 0;
        stats_.pinned_blocks = 0;
    }
};

Block64PrefixCache::Block64PrefixCache() : impl_(std::make_unique<Impl>()) {}
Block64PrefixCache::~Block64PrefixCache() = default;
Block64PrefixCache::Block64PrefixCache(Block64PrefixCache&&) noexcept = default;
Block64PrefixCache& Block64PrefixCache::operator=(Block64PrefixCache&&) noexcept = default;

void Block64PrefixCache::init(int capacity_blocks, int swa_rebuild_window) {
    if (!impl_) impl_ = std::make_unique<Impl>();

    if (capacity_blocks <= 0) {
        impl_->clear_impl(nullptr, nullptr);
        impl_->capacity_blocks_    = 0;
        impl_->swa_rebuild_window_ = std::max(0, swa_rebuild_window);
        impl_->stats_.capacity_blocks = 0;
        return;
    }

    impl_->capacity_blocks_       = capacity_blocks;
    impl_->swa_rebuild_window_    = std::max(0, swa_rebuild_window);
    impl_->stats_.capacity_blocks = static_cast<uint64_t>(capacity_blocks);

    // If shrinking an active cache, evict unpinned LRU leaves down to the new cap.
    while (static_cast<int>(impl_->nodes_.size()) > impl_->capacity_blocks_) {
        if (!impl_->evict_one_leaf_impl(nullptr, nullptr)) break;
    }
}

void Block64PrefixCache::clear(std::vector<int32_t>* released_kv_pages,
                               std::vector<int32_t>* released_idx_pages) {
    if (!impl_) return;
    impl_->clear_impl(released_kv_pages, released_idx_pages);
}

bool Block64PrefixCache::enabled() const {
    return impl_ && impl_->capacity_blocks_ > 0;
}

int Block64PrefixCache::capacity_blocks() const {
    return impl_ ? impl_->capacity_blocks_ : 0;
}

PrefixMatchResult Block64PrefixCache::match(const int32_t* tokens,
                                            int n_tokens,
                                            int preferred_slot_id,
                                            bool same_slot_swa_valid) {
    PrefixMatchResult res;
    if (!impl_ || impl_->capacity_blocks_ <= 0) return res;

    impl_->stats_.queries++;
    if (n_tokens > 0) {
        impl_->stats_.total_prompt_tokens += static_cast<uint64_t>(n_tokens);
    }
    if (tokens == nullptr || n_tokens < kPrefixBlockTokens) {
        return res;
    }

    const int max_full_blocks = n_tokens / kPrefixBlockTokens;
    std::vector<Impl::Node*> matched_nodes;
    matched_nodes.reserve(static_cast<size_t>(max_full_blocks));

    BlockHash128 h{};
    for (int b = 0; b < max_full_blocks; ++b) {
        h = compute_block64_hash(
            h, tokens + static_cast<size_t>(b) * static_cast<size_t>(kPrefixBlockTokens),
            kPrefixBlockTokens);
        auto it = impl_->nodes_.find(h);
        if (it == impl_->nodes_.end()) break;
        matched_nodes.push_back(it->second.get());
    }

    if (matched_nodes.empty()) {
        return res;
    }

    res.matched_blocks_64  = static_cast<int>(matched_nodes.size());
    res.matched_tokens     = res.matched_blocks_64 * kPrefixBlockTokens;
    res.matched_owner_slot = matched_nodes.back()->owner_slot_id;
    impl_->stats_.hits++;

    // Touch all matched blocks in LRU order so the active prefix stays hot.
    for (Impl::Node* n : matched_nodes) {
        impl_->touch_node(n);
    }

    // Guarantee at least 1 trailing token remains for forward logits (reusable_tokens < n_tokens).
    const int limit_tokens = std::min(res.matched_tokens, n_tokens - 1);
    const bool same_slot =
        same_slot_swa_valid &&
        (preferred_slot_id >= 0) &&
        (res.matched_owner_slot == preferred_slot_id || res.matched_owner_slot < 0);

    if (same_slot) {
        res.same_slot_hit      = true;
        res.swa_rebuild_tokens = 0;
        res.reusable_tokens    = (limit_tokens / kPrefixBlockTokens) * kPrefixBlockTokens;
    } else {
        res.same_slot_hit = false;
        constexpr int kIdxPageTokens = kPrefixBlocksPerIdx * kPrefixBlockTokens; // 256
        const int raw = limit_tokens - impl_->swa_rebuild_window_;
        if (raw >= kIdxPageTokens) {
            res.reusable_tokens = (raw / kIdxPageTokens) * kIdxPageTokens;
            res.swa_rebuild_tokens =
                std::min(impl_->swa_rebuild_window_, res.matched_tokens - res.reusable_tokens);
        } else {
            res.reusable_tokens    = 0;
            res.swa_rebuild_tokens = 0;
        }
    }

    if (res.reusable_tokens <= 0) {
        res.reusable_tokens = 0;
        return res;
    }

    const int reusable_blocks = res.reusable_tokens / kPrefixBlockTokens;
    res.block_hashes.reserve(static_cast<size_t>(reusable_blocks));
    res.kv_pages.reserve(static_cast<size_t>(reusable_blocks));
    res.idx_pages.reserve(static_cast<size_t>(reusable_blocks / kPrefixBlocksPerIdx));

    for (int b = 0; b < reusable_blocks; ++b) {
        const Impl::Node* n = matched_nodes[static_cast<size_t>(b)];
        res.block_hashes.push_back(n->hash);
        res.kv_pages.push_back(n->kv_page_id);
        if ((b % kPrefixBlocksPerIdx) == 0 &&
            (b + kPrefixBlocksPerIdx) <= reusable_blocks &&
            n->idx_page_id >= 0) {
            res.idx_pages.push_back(n->idx_page_id);
        }
    }

    impl_->stats_.warm_reuses++;
    impl_->stats_.cached_tokens_hit += static_cast<uint64_t>(res.reusable_tokens);
    return res;
}

void Block64PrefixCache::pin_blocks(const std::vector<BlockHash128>& hashes) {
    if (!impl_) return;
    for (const BlockHash128& h : hashes) {
        auto it = impl_->nodes_.find(h);
        if (it == impl_->nodes_.end()) continue;
        Impl::Node* n = it->second.get();
        if (n->pin_count == 0) {
            impl_->stats_.pinned_blocks++;
        }
        n->pin_count++;
        impl_->sync_evictable(n);
    }
}

void Block64PrefixCache::unpin_blocks(const std::vector<BlockHash128>& hashes) {
    if (!impl_) return;
    for (const BlockHash128& h : hashes) {
        auto it = impl_->nodes_.find(h);
        if (it == impl_->nodes_.end()) continue;
        Impl::Node* n = it->second.get();
        if (n->pin_count > 0) {
            n->pin_count--;
            if (n->pin_count == 0) {
                if (impl_->stats_.pinned_blocks > 0) {
                    impl_->stats_.pinned_blocks--;
                }
                impl_->touch_node(n);
                impl_->sync_evictable(n);
            }
        }
    }
}

int Block64PrefixCache::insert_prefix(const int32_t* tokens,
                                      int n_tokens,
                                      const std::vector<int32_t>& kv_pages,
                                      const std::vector<int32_t>& idx_pages,
                                      int owner_slot_id,
                                      std::vector<int32_t>* evicted_kv_pages,
                                      std::vector<int32_t>* evicted_idx_pages) {
    if (!impl_ || impl_->capacity_blocks_ <= 0 || tokens == nullptr || n_tokens < kPrefixBlockTokens) {
        return 0;
    }

    int n_blocks = n_tokens / kPrefixBlockTokens;
    if (n_blocks > static_cast<int>(kv_pages.size())) {
        n_blocks = static_cast<int>(kv_pages.size());
    }
    if (n_blocks <= 0) return 0;

    std::vector<Impl::Node*> chain;
    chain.reserve(static_cast<size_t>(n_blocks));

    int newly_inserted = 0;
    BlockHash128 parent_hash{};
    Impl::Node* parent_node = nullptr;

    for (int b = 0; b < n_blocks; ++b) {
        const BlockHash128 h = compute_block64_hash(
            parent_hash,
            tokens + static_cast<size_t>(b) * static_cast<size_t>(kPrefixBlockTokens),
            kPrefixBlockTokens);

        auto it = impl_->nodes_.find(h);
        Impl::Node* cur = nullptr;

        if (it != impl_->nodes_.end()) {
            cur = it->second.get();
            if (owner_slot_id >= 0) {
                cur->owner_slot_id = owner_slot_id;
            }
            impl_->touch_node(cur);
        } else {
            const int32_t kv_pg = kv_pages[static_cast<size_t>(b)];
            if (kv_pg < 0) break;

            // Ensure room within capacity_blocks_ by evicting unpinned LRU leaves
            // (current prefix chain has temp_pin > 0 so ancestors are never evicted).
            while (static_cast<int>(impl_->nodes_.size()) >= impl_->capacity_blocks_) {
                int32_t ev_kv = -1, ev_idx = -1;
                if (!impl_->evict_one_leaf_impl(&ev_kv, &ev_idx)) {
                    break;
                }
                if (ev_kv >= 0 && evicted_kv_pages) evicted_kv_pages->push_back(ev_kv);
                if (ev_idx >= 0 && evicted_idx_pages) evicted_idx_pages->push_back(ev_idx);
            }
            if (static_cast<int>(impl_->nodes_.size()) >= impl_->capacity_blocks_) {
                break; // Cache saturated with pinned blocks; stop cleanly.
            }

            auto node_uptr = std::make_unique<Impl::Node>();
            cur = node_uptr.get();
            cur->hash            = h;
            cur->parent_hash     = parent_hash;
            cur->kv_page_id      = kv_pg;
            cur->idx_page_id     = -1;
            cur->owner_slot_id   = owner_slot_id;
            cur->last_access_seq = ++impl_->access_clock_;

            if (parent_node != nullptr) {
                parent_node->child_count++;
                impl_->sync_evictable(parent_node);
            }

            impl_->nodes_.emplace(h, std::move(node_uptr));
            impl_->kv_page_refcnt_[kv_pg]++;
            impl_->stats_.cached_blocks = static_cast<uint64_t>(impl_->nodes_.size());
            newly_inserted++;
        }

        // Temporarily guard nodes in this insertion chain against self-eviction.
        cur->temp_pin++;
        impl_->sync_evictable(cur);
        chain.push_back(cur);

        // Atomically bind a complete 256-token (4-block) IndexPool page when block 4k+3 lands.
        if ((b % kPrefixBlocksPerIdx) == (kPrefixBlocksPerIdx - 1)) {
            const int idx_k = b / kPrefixBlocksPerIdx;
            if (idx_k < static_cast<int>(idx_pages.size()) && idx_pages[static_cast<size_t>(idx_k)] >= 0) {
                const int32_t idx_pg = idx_pages[static_cast<size_t>(idx_k)];
                const int base_b = b - (kPrefixBlocksPerIdx - 1);
                bool any_bound = false;
                for (int r = 0; r < kPrefixBlocksPerIdx; ++r) {
                    if (chain[static_cast<size_t>(base_b + r)]->idx_page_id >= 0) {
                        any_bound = true;
                        break;
                    }
                }
                if (!any_bound) {
                    for (int r = 0; r < kPrefixBlocksPerIdx; ++r) {
                        chain[static_cast<size_t>(base_b + r)]->idx_page_id = idx_pg;
                    }
                    impl_->idx_page_refcnt_[idx_pg] += kPrefixBlocksPerIdx;
                }
            }
        }

        parent_hash = h;
        parent_node = cur;
    }

    // Release temporary internal chain pins so new leaves enter the LRU eviction set cleanly.
    for (Impl::Node* n : chain) {
        n->temp_pin--;
        impl_->sync_evictable(n);
    }

    return newly_inserted;
}

bool Block64PrefixCache::evict_one_leaf(int32_t* out_kv_page, int32_t* out_idx_page) {
    if (!impl_) {
        if (out_kv_page) *out_kv_page = -1;
        if (out_idx_page) *out_idx_page = -1;
        return false;
    }
    return impl_->evict_one_leaf_impl(out_kv_page, out_idx_page);
}

bool Block64PrefixCache::owns_kv_page(int32_t kv_page_id) const {
    if (!impl_ || kv_page_id < 0) return false;
    auto it = impl_->kv_page_refcnt_.find(kv_page_id);
    return (it != impl_->kv_page_refcnt_.end() && it->second > 0);
}

bool Block64PrefixCache::owns_idx_page(int32_t idx_page_id) const {
    if (!impl_ || idx_page_id < 0) return false;
    auto it = impl_->idx_page_refcnt_.find(idx_page_id);
    return (it != impl_->idx_page_refcnt_.end() && it->second > 0);
}

PrefixCacheStats Block64PrefixCache::stats() const {
    if (!impl_) return PrefixCacheStats{};
    return impl_->stats_;
}

} // namespace hy41
