#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

// ---------------------------------------------------------------------------
// Expert-Streamed Memory Ledger partition (ADR-0006)
// ---------------------------------------------------------------------------

// Sized to cover Qwen3.6 runner activation scratch (~0.56 GiB at M=2048) +
// lazy GDN WY chunk scratch (~0.17 GiB) + verify/rollback headroom (~0.07 GiB)
// without tripping MemoryLedger OOM after PrefixCache fills its budget (#312).
inline constexpr std::uint64_t kExpertStreamedScratchBytes = (80ULL << 30) / 100ULL; // ~0.80 GiB
inline constexpr std::uint64_t kExpertStreamedPrefixCapBytes = (175ULL << 30) / 100ULL; // 1.75 GiB (legacy fallback)
// Pinned --ctx-size defaults (ADR-0006 amendment, 2026-12-29):
inline constexpr std::uint32_t kDefaultPinnedContextTokens = 131072u; // 128K
inline constexpr std::uint64_t kHotCheckpointSliceBytes = 384ULL * 1024ULL * 1024ULL; // 384 MiB
inline constexpr std::uint64_t kMinExpertCacheFloorBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB

struct PinnedPrefixBudget {
    std::uint32_t effective_context_tokens = 0;
    std::uint32_t kv_pages = 0;
    std::uint64_t kv_bytes = 0;
    std::uint64_t checkpoint_slice_bytes = 0;
    std::uint64_t total_prefix_cap_bytes = 0;
};

// Computes the load-time Prefix State budget from a pinned context window
// (ADR-0006 amendment):
//   - requested_ctx_tokens == 0 uses kDefaultPinnedContextTokens (131072) as an
//     implicit default (clamped down to max context that fits when not explicit).
//   - explicit_ctx == true throws std::invalid_argument if the requested context
//     exceeds `max_prefix_budget_bytes` (reporting the exact max context that
//     fits and hinting --kv-q4 when kv_is_q4 is false).
PinnedPrefixBudget plan_pinned_prefix_budget(
    std::uint32_t requested_ctx_tokens,
    bool explicit_ctx,
    std::uint32_t model_arch_max_context,
    std::uint64_t kv_bytes_per_page,
    std::uint32_t page_tokens,
    std::uint64_t max_prefix_budget_bytes,
    bool kv_is_q4,
    std::uint64_t checkpoint_slice_bytes = kHotCheckpointSliceBytes);
// Cap on the double-buffered Prefill Staging Ring. Sized so a whole layer of
// experts fits per side on the 16 GB MoE packs (Gemma-4-26B-A4B's full ring is
// just over 1 GiB): below that the Mode-A prefetch falls back to serial waves.
// Measured +58% prefill throughput on Gemma-4-26B-A4B with decode flat (#222).
inline constexpr std::uint64_t kExpertStreamedMaxStagingBytes = 1280ULL * 1024 * 1024;
inline constexpr std::uint64_t kExpertCacheTrimStepBytes = 256ULL * 1024 * 1024;
// Small-turn / decode threshold for cached-first wave splitting (ADR-0004).
// Legacy fixed Mode-A cutoff, still used by runners not yet migrated to the
// adaptive policy below (#359 migrated Qwen3.6-35B-A3B; #360 migrated Qwen4).
inline constexpr std::uint32_t kModeBMaxTokens = 256;

// ---------------------------------------------------------------------------
// Adaptive Mode-A threshold policy (#359, spec #357)
// ---------------------------------------------------------------------------
// Expected distinct routed experts per layer for a T-token chunk under
// uniform routing (each token picks top_k of N experts without replacement,
// independently across tokens): E(T) = N * (1 - (1 - k/N)^T). Mode-A
// cross-layer double-buffered prefetch activates once E(T) reaches 80% of
// the layer. For the 256-expert top_k=8 geometry of the 35B MoE models that
// is T=51 -- inside the T >= 48-64 band called out in #357/#359 (measured
// concentrated routing routes ~170-210 distinct experts per layer at T=64,
// i.e. the majority-of-layer regime where whole-layer prefetch wins).
inline constexpr double kModeAActivationDensity = 0.8;

struct AdaptiveModeAPlan {
    // True when this chunk should run Mode-A (cross-layer prefetch). Always
    // false for degenerate routing inputs and when no staging slots exist.
    bool use_mode_a = false;
    // ceil(E(T)) clamped to [0, n_experts]; 0 for degenerate inputs.
    std::uint32_t expected_distinct_per_layer = 0;
    // Proportional elastic Prefill Staging Ring borrow request per side:
    // Mode-A sizes to the expected distinct count (the partial-prefetch
    // tail-wave fallback absorbs any overshoot above the mean), Mode-B sizes
    // to the hard upper bound min(T*top_k, n_experts) because its miss wave
    // has no tail fallback and must fit. Always <= max_staging_slots_per_side
    // and <= n_experts; 0 when there is no staging capacity.
    std::uint32_t staging_slots_per_side = 0;
    // Smallest T >= 1 activating Mode-A for this (n_experts, top_k) geometry
    // (a pure property of the geometry, reported even for n_tokens == 0);
    // 0 only when n_experts == 0 or top_k == 0.
    std::uint32_t threshold_tokens = 0;
};

// Pure shared policy (#359): no cache, ledger, or IO state is touched, so
// every MoE runner (and unit tests) price the same geometry identically.
// top_k is clamped to n_experts. max_staging_slots_per_side is the caller's
// staging budget per side (e.g. ExpertStreamedBudget::staging_slots_per_side).
AdaptiveModeAPlan plan_adaptive_mode_a(std::uint32_t n_tokens, std::uint32_t n_experts,
                                       std::uint32_t top_k,
                                       std::uint32_t max_staging_slots_per_side);

// Minimum chunk size for background Mode-A Prefill Staging Ring SoA repacking
// (#373). Below this threshold, per-layer Metal GPU execution is too short to
// hide the CPU repack cost on I/O workers, so staged experts stay in AoS while
// Expert Cache slots keep their SoA layout unchanged.
inline constexpr std::uint32_t kModeAStagingSoAMinTokens = 512u;

// Pure shared policy (#373): true iff a chunk should repack Mode-A Prefill
// Staging Ring slots to SoA on I/O workers and dispatch gather-GEMM with
// staging_is_soa = true.
constexpr bool should_repack_mode_a_staging_soa(bool mode_a, bool soa_repack_enabled,
                                                  std::uint32_t n_tokens) noexcept {
    return mode_a && soa_repack_enabled && n_tokens >= kModeAStagingSoAMinTokens;
}

struct ExpertStreamedBudget {
    std::uint64_t ceiling_bytes = 0;
    std::uint64_t pinned_bytes = 0;              // page-aligned non-expert weights
    std::uint64_t staging_ring_bytes = 0;         // double-buffered Prefill Staging Ring (0 when elastic)
    std::uint32_t staging_slots_per_side = 0;
    std::uint64_t scratch_bytes = 0;              // page-aligned activation scratch allowance
    std::uint64_t prefix_state_cap_bytes = 0;     // fixed lazy Prefix State cap
    std::uint64_t expert_cache_capacity_bytes = 0; // remaining budget for the Expert Cache
    std::uint64_t slot_bytes = 0;                  // per-expert slot stride
    bool elastic_staging = false;                  // #340: staging slots borrowed from Expert Cache
};

// Computes the fixed Expert-Streamed load-time partition (ADR-0006): pinned
// non-experts + permanently reserved double-buffered Prefill Staging Ring +
// ~0.80 GiB scratch + fixed 1.75 GiB lazy Prefix State cap + Expert Cache
// from the remaining budget. When `elastic_staging` is true (#340), no
// separate staging ring is reserved and that capacity is granted directly to
// the Expert Cache (Mode-A prefill borrows cold unpinned slots via
// ExpertResidency::borrow_staging). Throws std::bad_alloc when it cannot fit.
ExpertStreamedBudget compute_expert_streamed_budget(
    const MemoryLedger& ledger, std::uint64_t pinned_bytes, std::uint64_t slot_bytes,
    std::uint32_t expert_count, std::uint64_t scratch_bytes = kExpertStreamedScratchBytes,
    std::uint64_t prefix_state_cap_bytes = kExpertStreamedPrefixCapBytes,
    bool elastic_staging = false);

// ---------------------------------------------------------------------------
// Expert keys and the SLRU/TinyLFU Expert Cache (ADR-0003/0006)
// ---------------------------------------------------------------------------

inline std::uint64_t expert_key(std::uint32_t layer, std::uint32_t expert_id) {
    return (static_cast<std::uint64_t>(layer) << 32) | expert_id;
}

inline std::uint32_t expert_key_layer(std::uint64_t key) {
    return static_cast<std::uint32_t>(key >> 32);
}

inline std::uint32_t expert_key_id(std::uint64_t key) {
    return static_cast<std::uint32_t>(key & 0xffffffffu);
}

// Host-side identifier for a hot MoE expert retained across model swaps (#285).
struct ExpertRef {
    std::uint32_t layer = 0;
    std::uint32_t expert_id = 0;
    bool operator==(const ExpertRef&) const = default;
};

// Default cap on protected_lru_ entries retained per model across swaps (~2 KiB).
inline constexpr std::size_t kDefaultHotExpertRetainCount = 256;

// Scan-resistant bounded cache of individual MoE experts across layers.
// Segmented LRU: one-hit wonders live in a small probation segment and are
// evicted first; repeated hits (TinyLFU sketch frequency >= threshold)
// promote entries to the protected segment. Memory-ledger reserve/release
// hooks fire per slot gained/lost so the ledger can track resident cache
// bytes lazily while the underlying pool buffer is sized at load time.
class ExpertResidency;
class ExpertStreamedModelPool;

class ExpertCache {
public:
    struct Stats {
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
        std::uint64_t inserts = 0;
        std::uint64_t evictions = 0;
        std::uint64_t trims = 0;
        double hit_rate() const {
            const std::uint64_t total = hits + misses;
            return total > 0 ? static_cast<double>(hits) / static_cast<double>(total) : 0.0;
        }
    };

    ExpertCache(std::uint64_t capacity_bytes, std::uint64_t slot_bytes);
    ~ExpertCache() = default;
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Returns the slot index for `key`, recording a hit (and promoting on
    // repeated hits), or nullopt while counting a miss.
    std::optional<std::uint32_t> lookup(std::uint64_t key);
    // Slot for `key` if resident, without touching frequency/LRU state: used
    // to build a full expert->slot table for GPU-side router resolution.
    std::optional<std::uint32_t> peek(std::uint64_t key) const;
    bool contains(std::uint64_t key) const;

    // Admits `key` into a (possibly evicted) slot. Returns nullopt when the
    // ledger hook refuses a new reservation under pressure.
    std::optional<std::uint32_t> insert(std::uint64_t key);

    // Evicts `key` if resident and unpinned (used to roll back failed warm I/O).
    bool evict_key(std::uint64_t key);

    // Returns up to `max_entries` entries from the protected LRU segment,
    // ordered MRU-first.
    std::vector<ExpertRef> hot_protected_entries(
        std::size_t max_entries = kDefaultHotExpertRetainCount) const;

    // Evicts coldest-first (probation LRU, then protected LRU) until at
    // least `bytes` were evicted or the cache is empty. Returns evicted bytes.
    // Pinned slots are skipped; with every remaining slot pinned nothing is
    // evicted, because an in-flight dispatch still reads them.
    std::uint64_t trim_bytes(std::uint64_t bytes);
    // Evicts every unpinned entry; pinned slots stay resident until their
    // dispatch completes. Borrowed staging slots (#340) are untouched.
    void clear();

    // Read-only elastic staging pool sizing queries (#340, ADR-0006 amendment).
    // Slot borrowing and return are internalized behind ExpertResidency.
    std::uint32_t borrowed_slot_count() const {
        return static_cast<std::uint32_t>(borrowed_slots_.size());
    }
    std::uint32_t effective_cache_capacity_slots() const {
        return capacity_slots_ > borrowed_slot_count() ? capacity_slots_ - borrowed_slot_count()
                                                       : 0u;
    }

    // Dispatch pinning (#163): while a GPU dispatch that reads cache slots is
    // in flight, the host admission policy must not evict those slots. Open a
    // scope before resolving/encoding the dispatch; every slot touched by
    // lookup()/insert() while it is open is pinned. Nested scopes are allowed
    // and pins release when the outermost scope closes.
    void begin_dispatch();
    void end_dispatch();
    // Pin an already-resident slot (e.g. from peek()) for the active dispatch
    // scope without touching SLRU recency or stats.
    void pin_dispatch_slot(std::uint32_t slot) { note_dispatch_use(slot); }

    // RAII form of begin_dispatch()/end_dispatch().
    class DispatchScope {
    public:
        explicit DispatchScope(ExpertCache& cache) : cache_(&cache) { cache_->begin_dispatch(); }
        ~DispatchScope() {
            if (cache_ != nullptr) cache_->end_dispatch();
        }
        DispatchScope(const DispatchScope&) = delete;
        DispatchScope& operator=(const DispatchScope&) = delete;
        DispatchScope(DispatchScope&& other) noexcept : cache_(other.cache_) {
            other.cache_ = nullptr;
        }
        DispatchScope& operator=(DispatchScope&& other) noexcept {
            if (this != &other) {
                if (cache_ != nullptr) cache_->end_dispatch();
                cache_ = other.cache_;
                other.cache_ = nullptr;
            }
            return *this;
        }

    private:
        ExpertCache* cache_;
    };

    void set_ledger_hooks(std::function<bool()> on_acquire_slot,
                          std::function<void()> on_release_slot) {
        acquire_hook_ = std::move(on_acquire_slot);
        release_hook_ = std::move(on_release_slot);
    }

    std::uint64_t capacity_bytes() const { return capacity_slots_ * slot_bytes_; }
    std::uint32_t capacity_slots() const { return capacity_slots_; }
    std::uint32_t protected_cap_slots() const { return protected_cap_slots_; }
    std::uint64_t slot_bytes() const { return slot_bytes_; }
    std::uint32_t resident_count() const { return static_cast<std::uint32_t>(index_.size()); }
    std::uint64_t resident_bytes() const { return resident_count() * slot_bytes_; }
    const Stats& stats() const { return stats_; }

    // Slot-change mirror hooks: each fires with resident=true (key, slot) when
    // an expert is admitted and resident=false when its slot is evicted (trim,
    // clear or pressure). A caller can keep an expert->slot mirror current in
    // O(1) per change instead of rescanning the cache, which is the decode hot
    // path. Hooks run on the thread that mutates the cache, after the change;
    // remove them before the owning object dies.
    using SlotChangeHook =
        std::function<void(std::uint64_t key, std::uint32_t slot, bool resident)>;
    std::uint64_t add_slot_change_hook(SlotChangeHook hook);
    void remove_slot_change_hook(std::uint64_t hook_id);

private:
    friend class ExpertResidency;
    friend class ExpertStreamedModelPool;

    // Records a read-only cache probe hit/miss without touching frequency,
    // LRU recency, or pinning (used by ExpertResidency speculative verify_batch).
    void record_probe(bool hit) {
        if (hit) {
            ++stats_.hits;
        } else {
            ++stats_.misses;
        }
    }

    // Warm-restore admission (#285): admits `key` directly into the protected
    // segment (when capacity allows) without touching hit/miss stats so a
    // pre-warmed hot set survives cold prefill scans and subsequent swaps.
    std::optional<std::uint32_t> insert_warm(std::uint64_t key);

    // Elastic shared staging pool (#340, ADR-0006 amendment):
    // Internalized behind ExpertResidency::borrow_staging(). Borrowed slots
    // are invisible to lookup(), insert(), trim_bytes(), and clear() until
    // returned via return_staging_slots().
    std::vector<std::uint32_t> borrow_staging_slots(std::uint32_t count);
    void return_staging_slots(std::span<const std::uint32_t> slots);

    // RAII borrow/return scope for elastic staging slots (#340).
    // Wrapped publicly by ExpertResidency::StagingScope.
    class ElasticStagingScope {
    public:
        ElasticStagingScope() = default;
        ElasticStagingScope(ExpertCache& cache, std::uint32_t requested_per_side,
                            bool double_buffered = true);
        ~ElasticStagingScope();
        ElasticStagingScope(const ElasticStagingScope&) = delete;
        ElasticStagingScope& operator=(const ElasticStagingScope&) = delete;
        ElasticStagingScope(ElasticStagingScope&& other) noexcept;
        ElasticStagingScope& operator=(ElasticStagingScope&& other) noexcept;

        void release() noexcept;
        bool active() const { return cache_ != nullptr && per_side_ > 0; }
        std::uint32_t slots_per_side() const { return per_side_; }
        std::uint32_t borrowed_count() const {
            return static_cast<std::uint32_t>(slots_.size());
        }
        std::uint32_t physical_slot(std::uint32_t side, std::uint32_t local_slot) const {
            if (!active()) return local_slot;
            const std::uint32_t idx =
                (double_buffered_ ? (side & 1u) * per_side_ : 0u) + local_slot;
            return slots_.at(idx);
        }

    private:
        ExpertCache* cache_ = nullptr;
        std::vector<std::uint32_t> slots_;
        std::uint32_t per_side_ = 0;
        bool double_buffered_ = true;
    };

    struct Entry {
        std::uint64_t key = 0;
        std::uint32_t freq = 0;
        std::uint32_t pins = 0; // in-flight dispatch references (#163)
        int segment = 0; // 0 probation, 1 protected
        std::list<std::uint32_t>::iterator lru_it;
    };

    void touch_freq(std::uint64_t key);
    void record_hit(std::uint32_t slot);
    void rebalance();
    void evict_slot(std::uint32_t slot);
    void remove_from_lru(Entry& e);
    void push_mru(int segment, std::uint32_t slot);
    void note_dispatch_use(std::uint32_t slot);
    std::optional<std::uint32_t> pick_victim() const;

    std::uint64_t slot_bytes_ = 0;
    std::uint32_t capacity_slots_ = 0;
    std::uint32_t probation_cap_slots_ = 0;
    std::uint32_t protected_cap_slots_ = 0;
    std::vector<Entry> entries_;
    std::vector<std::uint32_t> free_slots_;
    std::vector<std::uint32_t> borrowed_slots_;
    std::vector<bool> is_borrowed_;
    std::unordered_map<std::uint64_t, std::uint32_t> index_;
    std::unordered_map<std::uint64_t, std::uint32_t> freq_sketch_;
    std::list<std::uint32_t> probation_lru_; // front = coldest
    std::list<std::uint32_t> protected_lru_; // front = coldest
    std::uint64_t sketch_accesses_ = 0;
    std::uint32_t open_dispatches_ = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> dispatch_pins_; // slot -> refs
    Stats stats_{};
    std::function<bool()> acquire_hook_;
    std::function<void()> release_hook_;
    std::vector<std::pair<std::uint64_t, SlotChangeHook>> slot_change_hooks_;
    std::uint64_t next_hook_id_ = 1;
    void notify_slot_change(std::uint64_t key, std::uint32_t slot, bool resident);
};

// ---------------------------------------------------------------------------
// MoE router (CPU final stage of the split GPU top-k pipeline, ADR-0004)
// ---------------------------------------------------------------------------

struct RouterTopK {
    std::vector<std::uint32_t> ids;
    std::vector<float> weights; // softmax probabilities renormalized over top-k
};

// Softmax over `logits` (one token's router row), top-k selection by
// probability (ties broken by smaller expert id). Weights are the raw
// softmax probabilities (qwen35moe norm_topk_prob=false semantics, verified
// against llama.cpp greedy parity); pass renormalize=true for models that
// renormalize the top-k mass to sum to 1.
RouterTopK compute_router_topk(std::span<const float> logits, std::uint32_t top_k,
                               bool renormalize = false);

// Allocation-free variant of compute_router_topk writing `min(top_k, logits.size())`
// winners directly into `out_ids` and `out_weights`. Returns the number of entries
// written. Both buffers must have space for at least `min(top_k, logits.size())` items.
std::uint32_t compute_router_topk_into(std::span<const float> logits, std::uint32_t top_k,
                                       bool renormalize, std::uint32_t* out_ids,
                                       float* out_weights);

// ---------------------------------------------------------------------------
// Two-mode streaming plans (ADR-0004)
// ---------------------------------------------------------------------------

struct ExpertPlacement {
    std::uint32_t expert_id = 0;
    std::uint32_t pool_id = 0; // 0 = Expert Cache, 1 = Prefill Staging Ring
    std::uint32_t slot_index = 0;
};

struct LayerPlan {
    std::vector<ExpertPlacement> placements;     // one per needed expert, in needed order
    std::vector<std::uint32_t> experts_to_stream; // ring misses, in load order
    std::vector<std::uint32_t> ring_slots;        // parallel to experts_to_stream
};

// Mode A (chunks >= 256 tokens): cache hits stay in the Expert Cache, every
// other needed expert streams into the Prefill Staging Ring. Nothing is
// inserted into the Expert Cache, so a large prefill sweep cannot evict hot
// decode experts. When `no_admit` is true (speculative draft-verify isolation,
// #302), residency checks use peek() so rejected draft misses do not touch the
// frequency sketch, LRU order, or hit/miss stats. Throws std::invalid_argument
// when the misses exceed the staging slots available for this wave.
LayerPlan plan_mode_a(ExpertCache& cache, std::uint32_t layer,
                      std::span<const std::uint32_t> needed_experts, std::uint32_t ring_slots,
                      bool no_admit = false);

// Admits experts routed by accepted tokens into the Expert Cache using normal
// residency semantics after a no-admit verify pass (#302). Already-resident
// entries record a hit and promote; missing entries attempt insert(). Returns
// the number of newly inserted slots.
std::size_t admit_accepted_experts(ExpertCache& cache, std::uint32_t layer,
                                   std::span<const std::uint32_t> expert_ids);

struct DecodePartition {
    std::vector<ExpertPlacement> cached; // pool_id 0 placements (deduped)
    std::vector<std::uint32_t> misses;   // deduped miss expert ids, route order
};

// Ring slot marker for an expert that is resident in the Expert Cache or
// deferred to the tail wave of a partial-layer prefetch.
inline constexpr std::int32_t kNoRingSlot = -1;

// Marker for an expert id skipped in a partial-layer MoE wave dispatch (must
// be >= num_experts so moe_count_and_bin and moe_reduce_tokens skip it).
inline constexpr std::uint32_t kSkippedExpert = 0xffffffffu;

// Mode-A prefetch plan covering either the full uncached set of `layer`
// (tail_experts empty) or a partial prefix fitting in `ring_slots` when the
// uncached set exceeds one Prefill Staging Ring side.
struct LayerPrefetchPlan {
    std::vector<std::uint32_t> experts_to_stream; // in load order (<= ring_slots)
    std::vector<std::uint32_t> ring_slots;        // parallel to experts_to_stream
    std::vector<std::int32_t> ring_slot_of;       // per expert, kNoRingSlot = cached or tail
    std::vector<std::uint32_t> tail_experts;      // uncached experts beyond ring_slots
    bool is_partial() const { return !tail_experts.empty(); }
};

// Plans a whole-layer prefetch without touching the cache's LRU/frequency state
// or its hit/miss counters (contains() only). Returns nullopt when the
// non-cached set does not fit `ring_slots`; the caller then falls back to the
// per-layer load path.
std::optional<LayerPrefetchPlan> plan_layer_prefetch(const ExpertCache& cache,
                                                     std::uint32_t layer,
                                                     std::uint32_t expert_count,
                                                     std::uint32_t ring_slots);

// Plans a Mode-A prefetch that fills up to `ring_slots` uncached experts of
// `layer` into one Prefill Staging Ring side without touching the cache's
// LRU/frequency state or hit/miss counters. When every uncached expert fits,
// tail_experts is empty (identical to plan_layer_prefetch).
LayerPrefetchPlan plan_partial_layer_prefetch(const ExpertCache& cache, std::uint32_t layer,
                                              std::uint32_t expert_count,
                                              std::uint32_t ring_slots);

// Disjoint wave partition for a partial Mode-A prefetch: Wave 0 dispatches
// Expert Cache hits plus prefetched experts immediately; each TailWave streams
// at most `ring_slots` remaining uncached routed experts into the freed ring
// side without duplicating any expert across waves.
struct PartialModeAWavePlan {
    std::vector<std::uint32_t> ready_topk_ids; // non-ready pairs = kSkippedExpert
    struct TailWave {
        std::vector<std::uint32_t> experts_to_stream; // distinct, <= ring_slots
        std::vector<std::uint32_t> ring_slots;        // 0..experts_to_stream.size()-1
        std::vector<std::uint32_t> topk_ids;          // non-wave pairs = kSkippedExpert
    };
    std::vector<TailWave> tail_waves;
};

PartialModeAWavePlan plan_partial_mode_a_waves(
    const ExpertCache& cache, std::uint32_t layer,
    std::span<const std::uint32_t> routed_topk_ids,
    std::span<const std::int32_t> prefetched_ring_slot_of, std::uint32_t ring_slots);

// Mode B (decode / <256 tokens): partition one token's routed experts into
// Expert Cache hits (dispatched immediately) and misses (streamed in
// parallel while the shared expert and cached wave run).
DecodePartition partition_decode_token(ExpertCache& cache, std::uint32_t layer,
                                       std::span<const std::uint32_t> routed_experts);

// ---------------------------------------------------------------------------
// Async NVMe expert streamer: 4 F_NOCACHE pread workers (ADR-0004)
// ---------------------------------------------------------------------------

class ExpertStreamer {
public:
    struct Job {
        std::uint64_t file_offset = 0;
        void* dst = nullptr;
        std::size_t bytes = 0;
    };

    struct Stats {
        std::uint64_t jobs_completed = 0;
        std::uint64_t bytes_completed = 0;
    };

    struct BatchState {
        std::mutex mutex;
        std::condition_variable cv;
        std::uint64_t remaining = 0;
        bool finished = false;
        bool complete_notified = false;
        // True once the completion callback (if any) has run to completion
        // on a worker. Batch::wait() joins this, not just `finished`, so a
        // drain can never return while a worker is still executing a
        // callback (e.g. an on-admission SoA repack) through state the
        // caller is about to release (#361).
        bool callback_done = false;
        std::exception_ptr error;
        std::function<void()> on_complete;
        // Submit-time callback (#361): registered before any job is
        // enqueued, so it always runs on the worker that finishes the last
        // job - never inline on the submitter. `ok` is false when any job
        // in the batch failed (the error itself still surfaces via wait()).
        std::function<void(bool)> on_complete_ok;
    };

    class Batch {
    public:
        Batch() = default;
        explicit Batch(std::shared_ptr<BatchState> state) : state_(std::move(state)) {}
        // Registers a callback invoked exactly once by the worker that
        // finishes the last job (or immediately, on the calling thread, when
        // the batch already finished). This is the shared-event seam: GPU
        // waits are encoded while I/O is in flight and signalled from here,
        // so the CPU never has to batch.wait() before encoding. wait()
        // remains the proper CPU sync point, joins the callback body, and
        // still surfaces I/O errors. Callers that must guarantee background
        // execution (e.g. on-admission SoA repacking, #361) should use the
        // submit-time callback overload instead: a late registration on an
        // already-finished batch fires inline on the registering thread.
        void set_on_complete(std::function<void()> callback);
        void wait();
        // True once every job in the batch finished (without blocking). Used
        // by the decode expert-I/O pipeline to prove a drain never blocked
        // because the GPU had already consumed the batch's shared event.
        bool done() const;
        bool valid() const { return state_ != nullptr; }

    private:
        std::shared_ptr<BatchState> state_;
    };

    explicit ExpertStreamer(const std::filesystem::path& path, std::uint32_t workers = 4);
    ~ExpertStreamer();
    ExpertStreamer(const ExpertStreamer&) = delete;
    ExpertStreamer& operator=(const ExpertStreamer&) = delete;

    Batch submit(std::vector<Job> jobs, bool high_priority = false);
    // Submit-time completion callback (#361): registered in the batch state
    // before any job is enqueued, so the worker finishing the last job
    // always runs it - the submitting thread never executes it inline, even
    // for a batch that completes instantly. The argument is false when any
    // job failed; the error is still rethrown by Batch::wait() (which also
    // joins the callback body). An empty batch has no worker to own the
    // callback, so it runs inline during submit (it carries no I/O or
    // repack work). A throwing callback is captured into the batch error
    // instead of killing the worker.
    Batch submit(std::vector<Job> jobs, bool high_priority,
                 std::function<void(bool)> on_complete);
    bool busy() const { return pending_jobs_.load(std::memory_order_acquire) > 0; }
    Stats stats() const {
        return {jobs_completed_.load(std::memory_order_relaxed),
                bytes_completed_.load(std::memory_order_relaxed)};
    }
    const std::filesystem::path& path() const { return path_; }

private:
    struct WorkItem {
        Job job;
        std::shared_ptr<BatchState> batch;
    };
    void worker_loop(int fd);
    void enqueue(Job job, std::shared_ptr<BatchState> batch, bool high_priority = false);

    std::filesystem::path path_;
    std::vector<std::thread> workers_;
    std::vector<int> worker_fds_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<WorkItem> queue_;
    bool shutdown_ = false;
    std::atomic<std::uint64_t> pending_jobs_{0};
    std::atomic<std::uint64_t> jobs_completed_{0};
    std::atomic<std::uint64_t> bytes_completed_{0};
};

// Translates one expert extent into streamer jobs: a single aligned pread
// for .m1pack payloads, or the 2-3 separate raw-GGUF slices (gate/up/down
// at their packed offsets inside the destination slot).
std::vector<ExpertStreamer::Job> expert_stream_jobs(const weights::ExpertExtent& ext,
                                                    bool is_m1pack, void* dst);

// ---------------------------------------------------------------------------
// On-admission in-RAM SoA expert repacking seam (ADR-0003 amendment, #351)
// ---------------------------------------------------------------------------
// On-disk .m1pack v2 Weight Packs stay 100% bit-exact AoS GGUF layouts.
// When an IQ4_NL expert is admitted into a resident Expert Cache slot in
// unified memory, its blocks are losslessly permuted into a GPU-coalesced
// Structure-of-Arrays (SoA) layout with the EXACT same byte footprint:
//   [0, num_blocks * 16)                : uint4 qs[num_blocks] (16-byte aligned)
//   [num_blocks * 16, num_blocks * 18)  : half  d[num_blocks]  (2-byte aligned)
// Placing qs first guarantees 16-byte alignment for vectorized uint4 loads on
// every matrix dimension, including odd N or odd nb, with zero padding bytes.
inline constexpr std::size_t kIq4NlBlockBytes = 18u;
inline constexpr std::size_t kIq4NlQsBytes = 16u;
inline constexpr std::size_t kIq4NlScaleBytes = 2u;

void repack_iq4_nl_aos_to_soa(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks);
void repack_iq4_nl_soa_to_aos(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks);
// Repacks one IQ4_NL matrix slice in-place using `scratch` (grown if needed).
// Throws std::invalid_argument if `byte_size` is not a multiple of 18 bytes.
void repack_iq4_nl_slot_matrix_in_place(std::uint8_t* data, std::size_t byte_size,
                                        std::vector<std::uint8_t>& scratch);

// On-admission in-RAM SoA repacking for IQ4_XS super-blocks (#352, ADR-0003).
// Exact same byte footprint as AoS (136 B / 256-element super-block, 0 padding):
//   [0, num_blocks * 128)                 : uint8_t qs[num_blocks][128] (128-byte aligned)
//   [num_blocks * 128, num_blocks * 136)  : uint2   hdr[num_blocks]     (8-byte aligned)
// Placing qs first guarantees natural 128-byte alignment for coalesced uint2/uint4
// nibble loads on every matrix dimension, while keeping {d, scales_h, scales_l[4]}
// packed in a single 8-byte aligned uint2 header per super-block.
inline constexpr std::size_t kIq4XsBlockBytes = 136u;
inline constexpr std::size_t kIq4XsHeaderBytes = 8u;
inline constexpr std::size_t kIq4XsQsBytes = 128u;

void repack_iq4_xs_aos_to_soa(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks);
void repack_iq4_xs_soa_to_aos(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks);
// Repacks one IQ4_XS matrix slice in-place using `scratch` (grown if needed).
// Throws std::invalid_argument if `byte_size` is not a multiple of 136 bytes.
void repack_iq4_xs_slot_matrix_in_place(std::uint8_t* data, std::size_t byte_size,
                                        std::vector<std::uint8_t>& scratch);

} // namespace m1infer::core
