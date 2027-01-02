#include <m1infer/core/expert_residency.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace m1infer::core {

namespace {

std::uint64_t checked_align_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0) {
        throw std::invalid_argument("compute_expert_slot_stride: alignment must be > 0");
    }
    const std::uint64_t rem = value % alignment;
    if (rem == 0) {
        return value;
    }
    const std::uint64_t pad = alignment - rem;
    if (value > std::numeric_limits<std::uint64_t>::max() - pad) {
        throw std::overflow_error("compute_expert_slot_stride: aligned slot stride overflow");
    }
    return value + pad;
}

void validate_slice(std::uint32_t offset, std::uint32_t size, std::uint64_t payload_size,
                    const char* slice_name) {
    const std::uint64_t off64 = offset;
    const std::uint64_t sz64 = size;
    if (off64 > std::numeric_limits<std::uint64_t>::max() - sz64 || off64 + sz64 > payload_size) {
        throw std::runtime_error(std::string("compute_expert_slot_stride: ") + slice_name +
                                 " slice exceeds expert payload");
    }
}

std::uint32_t resolve_trunk_layers(const weights::WeightPack& pack) {
    std::uint32_t trunk_layers = pack.layer_count();
    const std::string arch = pack.get_string_or("general.architecture", "");
    if (!arch.empty()) {
        const std::string nextn_key = arch + ".nextn_predict_layers";
        const std::string block_key = arch + ".block_count";
        if (pack.has_kv(nextn_key)) {
            const std::uint32_t nextn = pack.get_u32(nextn_key);
            const std::uint32_t total =
                pack.has_kv(block_key) ? pack.get_u32(block_key) : pack.layer_count();
            if (nextn > 0 && nextn < total) {
                trunk_layers = total - nextn;
            }
        }
    }
    return trunk_layers;
}

} // namespace

void LayerPlacementScope::release() noexcept {
    dispatch_scope_.reset();
}

SlotStrideResult compute_expert_slot_stride(std::span<const weights::ExpertExtent> extents,
                                            bool is_m1pack,
                                            std::uint32_t trunk_layers,
                                            std::uint64_t alignment) {
    if (extents.empty()) {
        throw std::runtime_error("compute_expert_slot_stride: weight pack has no expert extents");
    }
    if (alignment == 0) {
        throw std::invalid_argument("compute_expert_slot_stride: alignment must be > 0");
    }
    if (is_m1pack && (alignment < weights::kWeightPackPageSize ||
                      (alignment % weights::kWeightPackPageSize) != 0)) {
        throw std::invalid_argument(
            "compute_expert_slot_stride: .m1pack alignment must be a positive multiple of 16 KiB");
    }

    std::uint32_t effective_trunk = trunk_layers;
    if (effective_trunk == 0) {
        for (const auto& e : extents) {
            if (e.layer >= effective_trunk) {
                effective_trunk = e.layer + 1u;
            }
        }
    }

    std::uint64_t max_extent = 0;
    for (const auto& e : extents) {
        validate_slice(e.gate_offset, e.gate_size, e.payload_size, "gate");
        validate_slice(e.down_offset, e.down_size, e.payload_size, "down");
        if (!e.is_fused_gate_up) {
            validate_slice(e.up_offset, e.up_size, e.payload_size, "up");
        } else if ((e.gate_size % 2u) != 0) {
            throw std::runtime_error(
                "compute_expert_slot_stride: fused gate_up extent is not evenly splittable");
        }

        if (is_m1pack) {
            if (e.aligned_size == 0 ||
                (e.aligned_size % weights::kWeightPackPageSize) != 0) {
                throw std::runtime_error(
                    "compute_expert_slot_stride: .m1pack expert aligned_size must be a non-zero "
                    "multiple of 16 KiB");
            }
            if (e.aligned_size < e.payload_size) {
                throw std::runtime_error(
                    "compute_expert_slot_stride: .m1pack expert aligned_size is smaller than "
                    "payload_size");
            }
        }

        const std::uint64_t slot_need = is_m1pack ? e.aligned_size : e.payload_size;
        if (e.layer < effective_trunk) {
            max_extent = std::max(max_extent, slot_need);
        }
    }

    if (max_extent == 0) {
        for (const auto& e : extents) {
            const std::uint64_t slot_need = is_m1pack ? e.aligned_size : e.payload_size;
            max_extent = std::max(max_extent, slot_need);
        }
    }

    const std::uint64_t stride = checked_align_up(max_extent, alignment);
    for (const auto& e : extents) {
        if (e.layer < effective_trunk) {
            const std::uint64_t slot_need = is_m1pack ? e.aligned_size : e.payload_size;
            if (slot_need > stride || e.payload_size > stride) {
                throw std::runtime_error(
                    "compute_expert_slot_stride: expert extent exceeds computed slot stride");
            }
        }
    }

    SlotStrideResult out;
    out.slot_stride_bytes = stride;
    out.max_extent_bytes = max_extent;
    out.trunk_layers = effective_trunk;
    out.validated_extents = static_cast<std::uint32_t>(extents.size());
    return out;
}

SlotStrideResult compute_expert_slot_stride(const weights::WeightPack& pack) {
    constexpr std::uint64_t kRawGgufSlotAlign = 256u;
    const std::uint64_t align = pack.is_m1pack() ? weights::kWeightPackPageSize : kRawGgufSlotAlign;
    return compute_expert_slot_stride(pack.expert_extents(), pack.is_m1pack(),
                                      resolve_trunk_layers(pack), align);
}

ExpertResidency::ExpertResidency(ExpertCache& cache, bool elastic_staging)
    : cache_(cache), elastic_staging_(elastic_staging) {}

LayerPlacementScope ExpertResidency::place_layer(const LayerPlacementRequest& req) {
    LayerPlacementScope scope;
    scope.layer = req.layer;
    scope.mode = req.mode;
    scope.placements.reserve(req.routed_experts.size());

    std::unordered_set<std::uint32_t> seen;
    if (req.deduplicate) {
        seen.reserve(req.routed_experts.size());
    }

    std::uint32_t next_ring_slot = 0;
    auto push_staging_miss = [&](std::uint32_t expert_id, bool is_anchor) {
        if (next_ring_slot >= req.ring_slots) {
            throw std::invalid_argument(
                "ExpertResidency::place_layer: staging ring too small for this wave's misses");
        }
        const std::uint32_t ring_slot = next_ring_slot++;
        scope.placements.push_back({expert_id, 1u, ring_slot, /*newly_admitted=*/false, is_anchor});
        scope.misses.push_back({expert_id, 1u, ring_slot});
        ++scope.staging_misses;
    };

    if (req.mode == PlacementMode::ModeAPrefill) {
        // Mode-A Cold Prefill: peek-only so large prefills never mutate LRU,
        // frequency sketch, or evict protected Expert Cache entries. When
        // `overflow_to_cache && allow_admission`, pin hits so overflow
        // inserts can never evict an already-placed slot in this layer.
        const bool can_overflow = req.overflow_to_cache && req.allow_admission;
        if (can_overflow) {
            scope.dispatch_scope_.emplace(cache_);
        }
        for (const std::uint32_t expert_id : req.routed_experts) {
            if (req.deduplicate && !seen.insert(expert_id).second) {
                continue;
            }
            const std::uint64_t key = expert_key(req.layer, expert_id);
            const auto slot = cache_.peek(key);
            if (slot.has_value()) {
                if (can_overflow) {
                    cache_.pin_dispatch_slot(*slot);
                }
                scope.placements.push_back(
                    {expert_id, 0u, *slot, /*newly_admitted=*/false, /*is_anchor=*/false});
                ++scope.cache_hits;
            } else if (next_ring_slot < req.ring_slots) {
                push_staging_miss(expert_id, /*is_anchor=*/false);
            } else if (can_overflow) {
                if (const auto inserted = cache_.insert(key); inserted.has_value()) {
                    scope.placements.push_back(
                        {expert_id, 0u, *inserted, /*newly_admitted=*/true, /*is_anchor=*/false});
                    scope.misses.push_back({expert_id, 0u, *inserted});
                    ++scope.cache_misses;
                    ++scope.admitted_count;
                } else {
                    push_staging_miss(expert_id, /*is_anchor=*/false);
                }
            } else {
                push_staging_miss(expert_id, /*is_anchor=*/false);
            }
        }
        return scope;
    }

    // Mode-B decode / speculative verify_batch: pin active dispatch slots.
    scope.dispatch_scope_.emplace(cache_);

    std::unordered_set<std::uint32_t> anchor_set;
    if (req.mode == PlacementMode::ModeBVerify &&
        req.verify_policy == VerifyAdmissionPolicy::AnchorOnly && !req.anchor_experts.empty()) {
        anchor_set.reserve(req.anchor_experts.size());
        for (const std::uint32_t id : req.anchor_experts) {
            anchor_set.insert(id);
        }
    }

    for (const std::uint32_t expert_id : req.routed_experts) {
        if (req.deduplicate && !seen.insert(expert_id).second) {
            continue;
        }
        const std::uint64_t key = expert_key(req.layer, expert_id);
        const bool is_anchor = anchor_set.contains(expert_id);
        const bool can_admit =
            req.allow_admission &&
            (req.verify_policy == VerifyAdmissionPolicy::AdmitAll ||
             (req.verify_policy == VerifyAdmissionPolicy::AnchorOnly && is_anchor));

        if (can_admit) {
            const auto slot = cache_.lookup(key);
            if (slot.has_value()) {
                scope.placements.push_back(
                    {expert_id, 0u, *slot, /*newly_admitted=*/false, is_anchor});
                ++scope.cache_hits;
                continue;
            }
            ++scope.cache_misses;
            if (req.admit_misses_to_cache) {
                const auto inserted = cache_.insert(key);
                if (inserted.has_value()) {
                    scope.placements.push_back(
                        {expert_id, 0u, *inserted, /*newly_admitted=*/true, is_anchor});
                    scope.misses.push_back({expert_id, 0u, *inserted});
                    ++scope.admitted_count;
                    continue;
                }
            }
            push_staging_miss(expert_id, is_anchor);
        } else {
            const auto slot = cache_.peek(key);
            if (req.record_stats) {
                cache_.record_probe(slot.has_value());
            }
            if (slot.has_value()) {
                cache_.pin_dispatch_slot(*slot);
                scope.placements.push_back(
                    {expert_id, 0u, *slot, /*newly_admitted=*/false, is_anchor});
                ++scope.cache_hits;
            } else {
                ++scope.cache_misses;
                push_staging_miss(expert_id, is_anchor);
            }
        }
    }

    return scope;
}

std::vector<ExpertMissLoad> ExpertResidency::admit_accepted_with_slots(
    std::uint32_t layer,
    std::span<const std::uint32_t> expert_ids,
    std::size_t max_new_admissions) {
    std::vector<ExpertMissLoad> loads;
    for (const std::uint32_t expert_id : expert_ids) {
        const std::uint64_t key = expert_key(layer, expert_id);
        if (cache_.contains(key)) {
            (void)cache_.lookup(key);
            continue;
        }
        if (max_new_admissions > 0 && loads.size() >= max_new_admissions) {
            continue;
        }
        if (const auto slot = cache_.insert(key); slot.has_value()) {
            loads.push_back({expert_id, 0u, *slot});
        }
    }
    return loads;
}

std::size_t ExpertResidency::admit_accepted(std::uint32_t layer,
                                            std::span<const std::uint32_t> expert_ids,
                                            std::size_t max_new_admissions) {
    return admit_accepted_with_slots(layer, expert_ids, max_new_admissions).size();
}

std::optional<std::uint32_t> ExpertResidency::peek_slot(std::uint32_t layer,
                                                        std::uint32_t expert_id) const {
    return cache_.peek(expert_key(layer, expert_id));
}

bool ExpertResidency::touch_resident(std::uint32_t layer, std::uint32_t expert_id) {
    const std::uint64_t key = expert_key(layer, expert_id);
    if (!cache_.contains(key)) {
        return false;
    }
    return cache_.lookup(key).has_value();
}

ExpertResidency::StagingScope ExpertResidency::borrow_staging(std::uint32_t requested_per_side,
                                                              bool double_buffered) {
    if (!elastic_staging_ || requested_per_side == 0) {
        return StagingScope{};
    }
    return StagingScope(
        ExpertCache::ElasticStagingScope(cache_, requested_per_side, double_buffered));
}

std::optional<LayerPrefetchPlan> ExpertResidency::plan_whole_layer_prefetch(
    std::uint32_t layer, std::uint32_t expert_count, std::uint32_t ring_slots) const {
    return plan_layer_prefetch(cache_, layer, expert_count, ring_slots);
}

LayerPrefetchPlan ExpertResidency::plan_partial_prefetch(std::uint32_t layer,
                                                         std::uint32_t expert_count,
                                                         std::uint32_t ring_slots) const {
    return plan_partial_layer_prefetch(cache_, layer, expert_count, ring_slots);
}

PartialModeAWavePlan ExpertResidency::plan_tail_waves(
    std::uint32_t layer,
    std::span<const std::uint32_t> routed_topk_ids,
    std::span<const std::int32_t> prefetched_ring_slot_of,
    std::uint32_t ring_slots) const {
    return plan_partial_mode_a_waves(cache_, layer, routed_topk_ids, prefetched_ring_slot_of,
                                     ring_slots);
}

std::uint64_t ExpertResidency::trim_bytes(std::uint64_t bytes) {
    return cache_.trim_bytes(bytes);
}

void ExpertResidency::clear() {
    cache_.clear();
}

} // namespace m1infer::core
