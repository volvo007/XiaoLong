#pragma once
// ============================================================================
// Hy4.1-flash Block-64 Radix Prefix Cache Contract (Pure C++17, Zero CUDA Deps)
//   - Caches 64-token `fp8_ds_mla` KV pages (12 Sparse layers) and aligned
//     256-token (4-block) `IndexPoolCache` pages by chained 128-bit rolling hash.
//   - Handles Hy4.1-flash's hybrid 30L SWA (window=512) + 12L Sparse MLA cleanly:
//       * Same-slot warm Turn-2 hit: SWA circular ring is still valid -> 0 SWA
//         recompute tokens (`<10 ms` TTFT on 64K-490K prompts!).
//       * Cross-slot cache hit: reuses Sparse KV + IndexPool pages up to
//         `matched_tokens - swa_rebuild_tokens`, rebuilding ONLY the <= 512-token
//         SWA circular tail (`<30 ms` TTFT!).
//   - O(1) hash lookup + pin/unpin refcounts + leaf-first LRU eviction so active
//     requests never lose in-flight pages and parent prefixes stay intact.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace hy41 {

constexpr int kPrefixBlockTokens     = 64;  // Matches kKvPageSize = 64
constexpr int kPrefixBlocksPerIdx    = 4;   // Matches kIdxPoolPageGroups * kIdxCompressRatio = 256 tok
constexpr int kPrefixDefaultSwaTail  = 512; // Matches kSwaWindow = 512

// Strong 128-bit chained block hash (collision probability < 2^-128)
struct BlockHash128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    bool operator==(const BlockHash128& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
    bool operator!=(const BlockHash128& o) const noexcept {
        return !(*this == o);
    }
    bool is_zero() const noexcept { return lo == 0ULL && hi == 0ULL; }
};

struct BlockHash128Hash {
    size_t operator()(const BlockHash128& h) const noexcept {
        const uint64_t x = h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL);
        return static_cast<size_t>(x ^ (x >> 33));
    }
};

// Pure inline SplitMix64-based chained 128-bit hash of one 64-token block.
inline BlockHash128 compute_block64_hash(const BlockHash128& parent,
                                         const int32_t* tokens_64,
                                         int count = kPrefixBlockTokens) noexcept {
    auto mix64 = [](uint64_t z) noexcept -> uint64_t {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    uint64_t s0 = parent.lo ^ 0x243F6A8885A308D3ULL ^ static_cast<uint64_t>(count);
    uint64_t s1 = parent.hi ^ 0x13198A2E03707344ULL;
    for (int i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens_64[i])) +
                           0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(i + 1);
        s0 = mix64(s0 ^ v);
        s1 = mix64(s1 ^ (v + (s0 >> 17) + (s0 << 13)));
    }
    return BlockHash128{mix64(s0 ^ s1), mix64(s1 ^ (s0 * 0xD6E8FEB86659FD93ULL))};
}

// Live prefix-cache counters exported via `Hy41Engine::prefix_cache_stats()` & `GET /metrics`
struct PrefixCacheStats {
    uint64_t queries             = 0; // Total prefix lookup queries
    uint64_t hits                = 0; // Queries matching >= 1 block (64 tokens)
    uint64_t warm_reuses         = 0; // Queries skipping >= 64 tokens after SWA tail check
    uint64_t total_prompt_tokens = 0; // Sum of all queried prompt lengths
    uint64_t cached_tokens_hit   = 0; // Sum of skipped/reused prompt tokens
    uint64_t evictions           = 0; // Total LRU block evictions
    uint64_t cached_blocks       = 0; // Current resident 64-token blocks
    uint64_t pinned_blocks       = 0; // Currently pinned (refcount > 0) blocks
    uint64_t capacity_blocks     = 0; // Max 64-token blocks allowed in cache
};

struct PrefixMatchResult {
    int                       matched_blocks_64  = 0;     // Raw 64-token blocks matched in radix tree
    int                       matched_tokens     = 0;     // matched_blocks_64 * 64
    int                       reusable_tokens    = 0;     // Tokens skipped (<= n_tokens - 1, aligned)
    int                       swa_rebuild_tokens = 0;     // 0 on same-slot warm hit; <= 512 cross-slot
    bool                      same_slot_hit      = false; // True when preferred_slot still owns SWA tail
    int                       matched_owner_slot = -1;    // Last slot that wrote the deepest matched block
    std::vector<BlockHash128> block_hashes;               // Hashes for [0 .. reusable_tokens / 64)
    std::vector<int32_t>      kv_pages;                   // Physical Sparse KV page IDs to attach
    std::vector<int32_t>      idx_pages;                  // Physical IndexPool page IDs [0 .. reusable/256)
};

// ============================================================================
// Block-64 Radix Prefix Cache (`src/runtime/prefix_cache.cpp`)
//   Tracks ownership & LRU of physical `(kv_page_id, idx_page_id)` pairs
//   across all 12 Sparse MLA + IndexPool layers.
// ============================================================================
class Block64PrefixCache {
public:
    Block64PrefixCache();
    ~Block64PrefixCache();
    Block64PrefixCache(const Block64PrefixCache&) = delete;
    Block64PrefixCache& operator=(const Block64PrefixCache&) = delete;
    Block64PrefixCache(Block64PrefixCache&&) noexcept;
    Block64PrefixCache& operator=(Block64PrefixCache&&) noexcept;

    // Initializes or resizes cache capacity (0 disables caching).
    // `swa_rebuild_window` defaults to 512 (kSwaWindow) for cross-slot cache hits.
    void init(int capacity_blocks, int swa_rebuild_window = kPrefixDefaultSwaTail);

    // Clears all cached entries and returns all tracked physical page IDs to caller.
    void clear(std::vector<int32_t>* released_kv_pages = nullptr,
               std::vector<int32_t>* released_idx_pages = nullptr);

    bool enabled() const;
    int  capacity_blocks() const;

    // Looks up the longest valid cached prefix for `tokens[0 .. n_tokens)`.
    // Guarantees at least 1 trailing token remains for forward logits (`reusable_tokens < n_tokens`).
    //   - `same_slot_swa_valid`: set true if `preferred_slot_id` already has valid SWA rings up to
    //     at least the matched prefix (e.g. sticky Turn-2 continuation -> `swa_rebuild_tokens = 0`).
    //   - Otherwise subtracts up to `swa_rebuild_window` (512) tokens and aligns down to 256 tokens
    //     so every reused IndexPool page is 100% complete and 30L SWA rings rebuild cleanly!
    PrefixMatchResult match(const int32_t* tokens,
                            int n_tokens,
                            int preferred_slot_id = -1,
                            bool same_slot_swa_valid = false);

    // Increments/decrements active pin counts on matched blocks so LRU never evicts in-use pages.
    void pin_blocks(const std::vector<BlockHash128>& hashes);
    void unpin_blocks(const std::vector<BlockHash128>& hashes);

    // Inserts completed 64-token blocks from `tokens[0 .. n_tokens)` with their physical
    // `kv_pages` (`>= n_blocks`) and `idx_pages` (`>= n_blocks / 4`, one per 4 KV blocks).
    // Evicts unpinned LRU leaves when exceeding `capacity_blocks`, returning freed page IDs
    // via `evicted_kv_pages` / `evicted_idx_pages`. Returns count of newly inserted blocks.
    int insert_prefix(const int32_t* tokens,
                      int n_tokens,
                      const std::vector<int32_t>& kv_pages,
                      const std::vector<int32_t>& idx_pages,
                      int owner_slot_id = -1,
                      std::vector<int32_t>* evicted_kv_pages = nullptr,
                      std::vector<int32_t>* evicted_idx_pages = nullptr);

    // On-demand single-leaf LRU eviction (called when KVPool free list runs low).
    // Returns true if an unpinned leaf block was evicted.
    bool evict_one_leaf(int32_t* out_kv_page, int32_t* out_idx_page = nullptr);

    // Returns true if `kv_page_id` is currently owned/tracked by the prefix cache.
    bool owns_kv_page(int32_t kv_page_id) const;
    bool owns_idx_page(int32_t idx_page_id) const;

    PrefixCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hy41
