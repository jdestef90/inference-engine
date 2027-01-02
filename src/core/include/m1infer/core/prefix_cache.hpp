#pragma once

// INTERNAL SEAM (Spec #410, Ticket #424):
// Low-level paged radix tree & checkpoint manager owned by PrefixState.
// External callers outside src/core/ must coordinate Prefix State exclusively
// through <m1infer/core/prefix_state.hpp> rather than including this header
// directly.

#include <m1infer/core/memory_ledger.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace m1infer::core {

inline constexpr std::uint32_t kDefaultKvPageTokens = 256;
inline constexpr std::uint32_t kInvalidKvPageId = 0xFFFFFFFFu;

// Polymorphic layer-state seam (ADR-0002, ARCHITECTURE.md §7).
enum class LayerStateKind {
    PagedGlobalKV,
    SlidingWindowKV,
    OpaqueCheckpointState,
};

struct LayerStateSpec {
    std::uint32_t layer_idx = 0;
    LayerStateKind kind = LayerStateKind::PagedGlobalKV;
    // For PagedGlobalKV / SlidingWindowKV: bytes per 256-token KV Page (K + V).
    std::uint64_t kv_page_bytes = 0;
    // For SlidingWindowKV: sliding window size in tokens (e.g. 1024).
    std::uint32_t window_size = 0;
    // For OpaqueCheckpointState: bytes per layer snapshot (e.g. FP32 SSM + conv).
    std::uint64_t checkpoint_bytes = 0;
};

enum class CheckpointKind {
    SystemBoundary,
    TurnTip,
    Periodic,
    AbortBoundary,
};

// Snapshot of non-trimmable layer state (OpaqueCheckpointState) anchored at a
// token boundary.
struct PrefixCheckpointData {
    CheckpointKind kind = CheckpointKind::TurnTip;
    std::uint32_t token_pos = 0;
    std::uint64_t branch_id = 0;
    // One blob per OpaqueCheckpointState layer (or empty in metadata-only tests).
    std::vector<std::vector<std::uint8_t>> layer_blobs;
    // Accounted RAM size in bytes (defaults to sum of layer_blobs if 0).
    std::uint64_t accounted_bytes = 0;

    std::uint64_t effective_bytes() const {
        if (accounted_bytes > 0) {
            return accounted_bytes;
        }
        std::uint64_t sum = 0;
        for (const auto& b : layer_blobs) {
            sum += b.size();
        }
        return sum;
    }
};

// Synchronous spill record emitted before RAM reclamation when historical
// checkpoints or evicted branch KV Pages + tip Prefix Checkpoints are flushed.
struct PrefixSpillRecord {
    std::vector<std::int32_t> tokens;
    std::vector<std::uint32_t> physical_page_ids;
    bool has_checkpoint = false;
    PrefixCheckpointData checkpoint;
    bool is_branch_tip = false;
};

using PrefixSpillCallback = std::function<void(const PrefixSpillRecord&)>;

struct PrefixCacheConfig {
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    std::uint32_t max_physical_pages = 0; // 0 = unbounded by page count (bounded by max_ram_bytes)
    std::uint64_t max_ram_bytes = 1ULL << 30; // 1 GiB default
    double historical_checkpoint_soft_cap_ratio = 0.40; // <= 40% soft cap
    std::uint32_t periodic_checkpoint_interval = 4096;
    std::uint32_t abort_checkpoint_min_new_tokens = 1024;
    std::vector<LayerStateSpec> layers;
    // Optional callback invoked synchronously before evicting KV Pages / checkpoints.
    PrefixSpillCallback spill_callback;
    // Optional callback invoked when a physical KV page needs CoW copy:
    // (src_page_id, dst_page_id, valid_tokens_in_page).
    std::function<void(std::uint32_t, std::uint32_t, std::uint32_t)> cow_page_copy;
    // Optional MemoryLedger to track PrefixCheckpoint RAM in LedgerCategory::PrefixState.
    MemoryLedger* ledger = nullptr;
};

struct PrefixLookupResult {
    // Exact longest common prefix of tokens in the radix tree.
    std::uint32_t lcp_tokens = 0;
    // Usable cached token count (equals lcp_tokens for pure-attention models,
    // or snaps to the latest Prefix Checkpoint <= lcp_tokens for hybrid models).
    std::uint32_t cache_n = 0;
    // Physical page IDs for logical pages [0 .. ceil(cache_n / page_tokens)).
    std::vector<std::uint32_t> page_table;
    // True if the tail page (cache_n % page_tokens != 0) needs CoW before writing.
    bool tail_needs_cow = false;
    // Latest Prefix Checkpoint at `cache_n` (if hybrid / checkpointed).
    std::shared_ptr<const PrefixCheckpointData> checkpoint;
    // Opaque handle to the matched node (0 if root / empty).
    std::uint64_t matched_node_id = 0;
};

struct PrefixCacheStats {
    std::uint64_t kv_pages_ram_bytes = 0;
    std::uint64_t tip_checkpoints_ram_bytes = 0;
    std::uint64_t historical_checkpoints_ram_bytes = 0;
    std::uint64_t total_ram_bytes = 0;
    std::uint32_t active_physical_pages = 0;
    std::uint32_t active_tip_checkpoints = 0;
    std::uint32_t active_historical_checkpoints = 0;
    std::uint64_t cow_copies = 0;
    std::uint64_t historical_spills = 0;
    std::uint64_t tip_spills = 0;
    std::uint64_t page_evictions = 0;
};

struct PrefixPoolSnapshot {
    std::uint32_t active_requests = 0;
    std::uint32_t total_pages = 0;
    std::uint32_t free_pages = 0;
    std::uint32_t pinned_pages = 0;
    std::uint32_t evictable_pages = 0;
};

struct PrefixAdmissionResult {
    bool admitted = true;
    std::uint32_t requested_tokens = 0;
    std::uint32_t needed_pages = 0;
    std::uint32_t reusable_pages = 0;
    PrefixPoolSnapshot snapshot;
};

class PinnedBranchGuard;

// In-memory Paged Block Radix Tree & two-tier Prefix Checkpoint manager
// (GLOSSARY: Prefix State, KV Page, Prefix Checkpoint; ADR-0002).
class PrefixCache {
public:
    explicit PrefixCache(PrefixCacheConfig cfg);
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    const PrefixCacheConfig& config() const { return cfg_; }
    bool has_opaque_state() const { return has_opaque_state_; }
    std::uint64_t bytes_per_kv_page() const { return bytes_per_kv_page_; }

    // Strict longest-common-prefix lookup (no RoPE shifting).
    PrefixLookupResult lookup(std::span<const std::int32_t> tokens);

    // Prepares a writable page table for appending `tokens` starting from
    // `lookup_result.cache_n`, allocating new physical KV pages and performing
    // CoW on any shared partial tail page. Pins the active branch until
    // `unpin_branch` is called.
    struct BranchWritePlan {
        std::uint64_t pin_handle = 0;
        std::uint32_t start_pos = 0;
        // Full page table covering [0 .. ceil(tokens.size() / page_tokens)).
        std::vector<std::uint32_t> page_table;
    };
    BranchWritePlan begin_branch_write(std::span<const std::int32_t> tokens,
                                       const PrefixLookupResult& match);

    // Dynamically allocates one physical KV page for an active decode write
    // pinned by `pin_handle`, appending it to `plan.page_table` and tracking
    // it under `pin_handle` for commit or abort cleanup.
    std::uint32_t allocate_decode_page(std::uint64_t pin_handle,
                                       BranchWritePlan& plan);

    // Expands the physical page capacity (and optionally max_ram_bytes) without
    // destroying any live cached branches or checkpoints.
    void expand_physical_pages(std::uint32_t new_max_physical_pages,
                               std::uint64_t new_max_ram_bytes = 0);

    // Commits the written tokens and optional Prefix Checkpoints into the radix
    // tree, unpinning `pin_handle`.
    void commit_branch_write(std::uint64_t pin_handle,
                             std::span<const std::int32_t> tokens,
                             const BranchWritePlan& plan,
                             std::uint64_t branch_id,
                             std::vector<PrefixCheckpointData> checkpoints = {});

    // Aborts an in-flight branch write, unpinning `pin_handle` and optionally
    // committing any completed pages + an AbortBoundary checkpoint if
    // `completed_tokens - start_pos >= abort_checkpoint_min_new_tokens`.
    void abort_branch_write(std::uint64_t pin_handle,
                            std::span<const std::int32_t> completed_tokens,
                            const BranchWritePlan& plan,
                            std::uint64_t branch_id,
                            std::optional<PrefixCheckpointData> abort_checkpoint = std::nullopt);

    // Pre-pin admission check: computes `needed_pages` (accounting for reusable
    // prefix pages and optional generation headroom) against
    // `free_pages + evictable_pages`.
    PrefixAdmissionResult check_admission(std::span<const std::int32_t> tokens,
                                          const PrefixLookupResult& match,
                                          std::uint32_t gen_headroom_tokens = 0) const;

    // Live snapshot of pool capacity and pin/eviction state.
    PrefixPoolSnapshot pool_snapshot() const;

    // Number of distinct physical pages currently pinned.
    std::uint32_t pinned_page_count() const;

    // Emits the structured exhaustion/admission-failure diagnostic log line.
    void log_pool_exhausted(std::uint32_t requested_tokens,
                            std::uint32_t needed_pages,
                            const PrefixPoolSnapshot& snap) const;

    // Attaches a checkpoint to an already-committed prefix (e.g. end of turn).
    void add_checkpoint(std::span<const std::int32_t> tokens,
                        PrefixCheckpointData checkpoint);

    // Returns physical page refcount (for testing CoW & branch-aware LRU).
    std::uint32_t page_refcount(std::uint32_t phys_page_id) const;

    // Collects all flushable Prefix State records >= `min_tokens` currently
    // resident in the radix tree (checkpoints for hybrid models, or leaves for
    // pure-attention models) without evicting them.
    std::vector<PrefixSpillRecord> snapshot_flushable_prefixes(
        std::uint32_t min_tokens = 512) const;

    PrefixCacheStats stats() const;
    void clear();

private:
    struct Impl;
    PrefixCacheConfig cfg_;
    bool has_opaque_state_ = false;
    std::uint64_t bytes_per_kv_page_ = 0;
    std::unique_ptr<Impl> impl_;
};

// Move-only RAII guard for a PrefixCache::BranchWritePlan pin handle.
// Unconditionally aborts/unpins any held branch write on destruction (normal
// scope exit, early return, thrown exception, or stream disconnect).
class PinnedBranchGuard {
public:
    PinnedBranchGuard() = default;
    PinnedBranchGuard(PrefixCache& cache, PrefixCache::BranchWritePlan plan) noexcept
        : cache_(&cache), plan_(std::move(plan)), active_(plan_.pin_handle != 0) {}

    ~PinnedBranchGuard() noexcept {
        reset();
    }

    PinnedBranchGuard(const PinnedBranchGuard&) = delete;
    PinnedBranchGuard& operator=(const PinnedBranchGuard&) = delete;

    PinnedBranchGuard(PinnedBranchGuard&& other) noexcept
        : cache_(other.cache_), plan_(std::move(other.plan_)), active_(other.active_) {
        other.cache_ = nullptr;
        other.plan_.pin_handle = 0;
        other.active_ = false;
    }

    PinnedBranchGuard& operator=(PinnedBranchGuard&& other) noexcept {
        if (this != &other) {
            reset();
            cache_ = other.cache_;
            plan_ = std::move(other.plan_);
            active_ = other.active_;
            other.cache_ = nullptr;
            other.plan_.pin_handle = 0;
            other.active_ = false;
        }
        return *this;
    }

    void commit(std::span<const std::int32_t> tokens,
                std::uint64_t branch_id,
                std::vector<PrefixCheckpointData> checkpoints = {}) {
        if (!active_ || cache_ == nullptr) return;
        PrefixCache* c = cache_;
        const std::uint64_t handle = plan_.pin_handle;
        active_ = false;
        cache_ = nullptr;
        plan_.pin_handle = 0;
        c->commit_branch_write(handle, tokens, plan_, branch_id, std::move(checkpoints));
    }

    void abort(std::span<const std::int32_t> completed_tokens = {},
               std::uint64_t branch_id = 0,
               std::optional<PrefixCheckpointData> abort_checkpoint = std::nullopt) noexcept {
        if (!active_ || cache_ == nullptr) return;
        PrefixCache* c = cache_;
        const std::uint64_t handle = plan_.pin_handle;
        active_ = false;
        cache_ = nullptr;
        plan_.pin_handle = 0;
        try {
            c->abort_branch_write(handle, completed_tokens, plan_, branch_id,
                                  std::move(abort_checkpoint));
        } catch (...) {
        }
    }

    void reset() noexcept {
        abort();
    }

    PrefixCache::BranchWritePlan release() noexcept {
        active_ = false;
        cache_ = nullptr;
        return std::move(plan_);
    }

    bool active() const noexcept { return active_; }
    explicit operator bool() const noexcept { return active_; }
    PrefixCache::BranchWritePlan& plan() noexcept { return plan_; }
    const PrefixCache::BranchWritePlan& plan() const noexcept { return plan_; }

private:
    PrefixCache* cache_ = nullptr;
    PrefixCache::BranchWritePlan plan_{};
    bool active_ = false;
};

} // namespace m1infer::core
