#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace m1infer::core {

// Execution mode passed to ExpertResidency::place_layer().
enum class PlacementMode : std::uint8_t {
    // Large prefill (ADR-0004 Mode-A): cache hits stay in Expert Cache, misses
    // stream into the Prefill Staging Ring. Never admits to Expert Cache or
    // evicts protected entries.
    ModeAPrefill,
    // Decode / small turn (ADR-0004 Mode-B): dispatch-pinned; cache hits
    // promote and misses admit into Expert Cache per `verify_policy` /
    // `allow_admission` / `admit_misses_to_cache`.
    ModeBDecode,
    // Speculative draft verify_batch (ADR-0004 Mode-B): dispatch-pinned;
    // `verify_policy` controls whether misses admit, stay read-only, or admit
    // only token-0 anchor experts.
    ModeBVerify,
};

// Admission policy for Mode-B decode and speculative verify_batch placements.
enum class VerifyAdmissionPolicy : std::uint8_t {
    // Normal decode / post-accept replay: lookup() hits promote, misses admit
    // (or route to staging ring when `admit_misses_to_cache` is false).
    AdmitAll,
    // Read-only verify isolation (Gemma4MoeRunner / Qwen35MoeRunner):
    // peek() hits + pin dispatch slot + record_probe(); never inserts/evicts.
    // Misses always route to the Prefill Staging Ring.
    ReadOnlyNoAdmit,
    // Token-0 anchor admission (Qwen4ExpMetalRunner verify_no_admit_):
    // experts listed in `anchor_experts` use lookup()/insert() into Expert
    // Cache; draft-only experts use peek() + pin + record_probe() and route
    // misses strictly to the Prefill Staging Ring.
    AnchorOnly,
};

struct LayerPlacementRequest {
    std::uint32_t layer = 0;
    std::span<const std::uint32_t> routed_experts{};
    PlacementMode mode = PlacementMode::ModeBDecode;
    VerifyAdmissionPolicy verify_policy = VerifyAdmissionPolicy::AdmitAll;
    // Optional token-0 anchor experts (consulted when
    // mode == ModeBVerify && verify_policy == AnchorOnly).
    std::span<const std::uint32_t> anchor_experts{};
    // Staging ring slots available for this wave (per side). 0 forbids staging
    // misses and throws std::invalid_argument if a miss requires staging.
    std::uint32_t ring_slots = 0;
    // Guard allowing runners (e.g. Qwen4 cache_fits_layer check) to disable
    // admission for a layer even when `verify_policy` would otherwise admit.
    bool allow_admission = true;
    // Deduplicate `routed_experts` in order of first appearance.
    bool deduplicate = true;
    // When true and admission is permitted, misses admit into Expert Cache
    // (pool_id = 0) and appear in `misses` with pool_id = 0. When false, misses
    // are routed to the Prefill Staging Ring (pool_id = 1).
    bool admit_misses_to_cache = true;
    // For ModeAPrefill only: when the staging ring is full and
    // `allow_admission` is true, overflow misses admit into Expert Cache
    // (pool_id = 0) under a dispatch pin instead of throwing.
    bool overflow_to_cache = false;
    // When true, read-only peek probes record hits/misses via record_probe().
    // Callers requiring zero telemetry mutation (e.g. Qwen35 no_admit verify)
    // set this to false.
    bool record_stats = true;
};

struct ExpertResidencyPlacement {
    std::uint32_t expert_id = 0;
    std::uint32_t pool_id = 0; // 0 = Expert Cache, 1 = Prefill Staging Ring
    std::uint32_t slot_index = 0;
    bool newly_admitted = false;
    bool is_anchor = false;
};

struct ExpertMissLoad {
    std::uint32_t expert_id = 0;
    std::uint32_t pool_id = 0;    // 0 = Expert Cache (admitted slot), 1 = Prefill Staging Ring
    std::uint32_t slot_index = 0; // Destination slot inside `pool_id`
};

// Move-only RAII scope returned by ExpertResidency::place_layer().
// Holds an active ExpertCache::DispatchScope pin for Mode-B decode/verify
// requests so trim_bytes() and concurrent admissions cannot evict resident
// slots referenced by an in-flight dispatch.
class LayerPlacementScope {
public:
    LayerPlacementScope() = default;
    ~LayerPlacementScope() = default;
    LayerPlacementScope(LayerPlacementScope&& other) noexcept = default;
    LayerPlacementScope& operator=(LayerPlacementScope&& other) noexcept = default;
    LayerPlacementScope(const LayerPlacementScope&) = delete;
    LayerPlacementScope& operator=(const LayerPlacementScope&) = delete;

    void release() noexcept;
    bool dispatch_pinned() const noexcept { return dispatch_scope_.has_value(); }

    std::uint32_t layer = 0;
    PlacementMode mode = PlacementMode::ModeBDecode;
    std::vector<ExpertResidencyPlacement> placements;
    std::vector<ExpertMissLoad> misses;
    std::uint32_t cache_hits = 0;
    std::uint32_t cache_misses = 0;
    std::uint32_t staging_misses = 0;
    std::uint32_t admitted_count = 0;

private:
    friend class ExpertResidency;
    std::optional<ExpertCache::DispatchScope> dispatch_scope_;
};

struct SlotStrideResult {
    std::uint64_t slot_stride_bytes = 0; // Aligned to `alignment` (16 KiB for .m1pack)
    std::uint64_t max_extent_bytes = 0;  // Maximum extent size across trunk layers
    std::uint32_t trunk_layers = 0;
    std::uint32_t validated_extents = 0;
};

// Single source of truth for aligned Weight Pack slot-stride calculation and
// overflow validation across heterogeneous expert tensor sizes:
//   - Validates uint64 overflow on gate/up/down offsets + sizes, even split of
//     fused gate_up extents, and payload bounds.
//   - For `.m1pack`, requires non-zero `aligned_size >= payload_size` and
//     `aligned_size` divisible by `weights::kWeightPackPageSize` (16 KiB), and
//     enforces `alignment >= kWeightPackPageSize` rounded to a multiple of
//     `kWeightPackPageSize`.
//   - Excludes trailing nextn/MTP layers (`layer >= trunk_layers`) from trunk
//     stride sizing while still validating their extents.
// Throws std::invalid_argument / std::runtime_error on invalid extents or
// stride overflow.
SlotStrideResult compute_expert_slot_stride(
    std::span<const weights::ExpertExtent> extents,
    bool is_m1pack,
    std::uint32_t trunk_layers = 0,
    std::uint64_t alignment = weights::kWeightPackPageSize);

SlotStrideResult compute_expert_slot_stride(const weights::WeightPack& pack);

// Unified Expert Residency layer-placement coordinator (Spec #409 / #416).
// Owns Expert Cache lookup/admission/eviction, Prefill Staging Ring elastic
// borrow/return lifecycle, aligned Weight Pack slot-stride validation, and
// ADR-0009 memory-pressure trim_bytes() behind one small interface.
class ExpertResidency {
public:
    explicit ExpertResidency(ExpertCache& cache, bool elastic_staging = false);

    // Primary layer-placement seam for Mode-A prefill and Mode-B decode/verify.
    LayerPlacementScope place_layer(const LayerPlacementRequest& req);

    // Admits experts routed by accepted speculative tokens into the Expert
    // Cache. `max_new_admissions` caps newly inserted slots (0 = unlimited).
    std::size_t admit_accepted(std::uint32_t layer,
                               std::span<const std::uint32_t> expert_ids,
                               std::size_t max_new_admissions = 0);

    // Same as admit_accepted(), returning the newly admitted {expert_id, pool_id,
    // slot_index} loads so callers can stream weights and repack slots.
    std::vector<ExpertMissLoad> admit_accepted_with_slots(
        std::uint32_t layer,
        std::span<const std::uint32_t> expert_ids,
        std::size_t max_new_admissions = 0);

    // Non-mutating lookup of an already-resident expert's Expert Cache slot.
    std::optional<std::uint32_t> peek_slot(std::uint32_t layer, std::uint32_t expert_id) const;

    // Promotes an already-resident expert without ever inserting a miss.
    bool touch_resident(std::uint32_t layer, std::uint32_t expert_id);

    // Non-mutating residency check and cache slot-change hook forwarding.
    bool contains(std::uint32_t layer, std::uint32_t expert_id) const {
        return cache_.contains(expert_key(layer, expert_id));
    }
    std::uint64_t add_slot_change_hook(ExpertCache::SlotChangeHook hook) {
        return cache_.add_slot_change_hook(std::move(hook));
    }
    void remove_slot_change_hook(std::uint64_t hook_id) {
        cache_.remove_slot_change_hook(hook_id);
    }

    // RAII Prefill Staging Ring elastic borrow/return scope. Internalizes
    // ExpertCache::ElasticStagingScope so callers never touch raw slot
    // borrowing primitives.
    class StagingScope {
    public:
        StagingScope() = default;
        StagingScope(StagingScope&& other) noexcept = default;
        StagingScope& operator=(StagingScope&& other) noexcept = default;
        StagingScope(const StagingScope&) = delete;
        StagingScope& operator=(const StagingScope&) = delete;

        void release() noexcept { inner_.release(); }
        bool active() const { return inner_.active(); }
        std::uint32_t slots_per_side() const { return inner_.slots_per_side(); }
        std::uint32_t borrowed_count() const { return inner_.borrowed_count(); }
        std::uint32_t physical_slot(std::uint32_t side, std::uint32_t local_slot) const {
            return inner_.physical_slot(side, local_slot);
        }

    private:
        friend class ExpertResidency;
        explicit StagingScope(ExpertCache::ElasticStagingScope inner)
            : inner_(std::move(inner)) {}
        ExpertCache::ElasticStagingScope inner_;
    };

    StagingScope borrow_staging(std::uint32_t requested_per_side, bool double_buffered = true);

    // Non-mutating Mode-A prefetch planning helpers (never evict protected entries).
    std::optional<LayerPrefetchPlan> plan_whole_layer_prefetch(std::uint32_t layer,
                                                               std::uint32_t expert_count,
                                                               std::uint32_t ring_slots) const;
    LayerPrefetchPlan plan_partial_prefetch(std::uint32_t layer,
                                            std::uint32_t expert_count,
                                            std::uint32_t ring_slots) const;
    PartialModeAWavePlan plan_tail_waves(std::uint32_t layer,
                                         std::span<const std::uint32_t> routed_topk_ids,
                                         std::span<const std::int32_t> prefetched_ring_slot_of,
                                         std::uint32_t ring_slots) const;

    // ADR-0009 memory-pressure trim and clear. Pinned dispatch slots and
    // borrowed elastic staging slots are strictly preserved.
    std::uint64_t trim_bytes(std::uint64_t bytes);
    void clear();

    // Telemetry and read-only sizing queries.
    const ExpertCache::Stats& stats() const { return cache_.stats(); }
    std::uint32_t resident_count() const { return cache_.resident_count(); }
    std::uint64_t resident_bytes() const { return cache_.resident_bytes(); }
    std::uint32_t capacity_slots() const { return cache_.capacity_slots(); }
    std::uint32_t effective_cache_capacity_slots() const {
        return cache_.effective_cache_capacity_slots();
    }
    std::uint64_t capacity_bytes() const { return cache_.capacity_bytes(); }
    std::uint64_t slot_bytes() const { return cache_.slot_bytes(); }
    std::uint32_t borrowed_slot_count() const { return cache_.borrowed_slot_count(); }
    bool elastic_staging() const { return elastic_staging_; }
    std::vector<ExpertRef> hot_protected_entries(
        std::size_t max_entries = kDefaultHotExpertRetainCount) const {
        return cache_.hot_protected_entries(max_entries);
    }

private:
    ExpertCache& cache_;
    bool elastic_staging_ = false;
};

} // namespace m1infer::core
