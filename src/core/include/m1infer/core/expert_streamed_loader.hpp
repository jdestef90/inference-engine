#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

struct LoadedDenseTensorView {
    weights::TensorDescriptor descriptor;
    std::uint64_t buffer_offset = 0;
    void* data = nullptr;
};

// Per-layer expert slot layout. Layers may differ in quant types and slice
// sizes (e.g. Gemma-4-26B-A4B: IQ3_S gate_up + IQ4_NL down, with a different
// last layer), so the layout is resolved per layer instead of assuming one
// uniform slot. For fused gate_up extents, up_offset points at the second
// half of the fused slice (gate rows first, then up rows).
struct ExpertLayerLayout {
    std::uint32_t gate_offset = 0;
    std::uint32_t up_offset = 0;
    std::uint32_t down_offset = 0;
    std::uint32_t gate_size = 0;
    std::uint32_t up_size = 0;
    std::uint32_t down_size = 0;
    weights::GgmlType gate_type = weights::GgmlType::F32;
    weights::GgmlType up_type = weights::GgmlType::F32;
    weights::GgmlType down_type = weights::GgmlType::F32;
    bool fused_gate_up = false;
};

struct ExpertStreamedLoadOptions {
    std::uint64_t scratch_bytes = kExpertStreamedScratchBytes;
    std::uint64_t prefix_state_cap_bytes = kExpertStreamedPrefixCapBytes;
    std::uint32_t io_workers = 4;
    // Test/synthetic override: cap the allocated Expert Cache pool at this
    // many bytes instead of the full budget remainder (0 = full budget).
    std::uint64_t expert_cache_capacity_bytes_override = 0;
    // Elastic shared pool (#340, ADR-0006 amendment): do not reserve a separate
    // Prefill Staging Ring; grant that capacity to the Expert Cache and share
    // `cache_buffer_` for borrowed Mode-A staging slots.
    bool elastic_staging = false;
    // On-admission in-RAM SoA repacking (#351, ADR-0003 amendment): when true,
    // IQ4_NL experts admitted into resident Expert Cache slots via warm_experts()
    // are losslessly repacked in unified memory into coalesced SoA layout.
    bool enable_soa_repack = false;
    // Optional filter for dense tensors that must stay out of the pinned
    // dense pool (e.g. the NVMe-streamed PLE table, which the runner reads
    // directly from storage). Returning true skips the tensor: it is neither
    // reserved in the Memory Ledger nor loaded into the dense buffer. Empty
    // keeps every dense tensor, as before.
    std::function<bool(std::string_view)> skip_dense_tensor;
    // Best-effort mlock/munlock hooks for pinned dense weights (empty uses
    // ::mlock / ::munlock). Non-fatal fallback on failure: emits a clear
    // diagnostic log without throwing.
    std::function<int(const void*, std::size_t)> mlock_fn;
    std::function<int(const void*, std::size_t)> munlock_fn;
    // Optional sink for mlock diagnostic messages (empty writes to stderr).
    std::function<void(std::string_view)> log_fn;
};

// Owns an Expert-Streamed model's pinned dense weights, Expert Cache pool,
// Prefill Staging Ring, SLRU/TinyLFU Expert Cache, and NVMe streamer.
class ExpertStreamedModelPool {
public:
    ExpertStreamedModelPool() = default;
    ~ExpertStreamedModelPool();
    ExpertStreamedModelPool(const ExpertStreamedModelPool&) = delete;
    ExpertStreamedModelPool& operator=(const ExpertStreamedModelPool&) = delete;
    ExpertStreamedModelPool(ExpertStreamedModelPool&& other) noexcept;
    ExpertStreamedModelPool& operator=(ExpertStreamedModelPool&& other) noexcept;

    static ExpertStreamedModelPool load(const weights::WeightPack& pack, MemoryLedger& ledger,
                                        const ExpertStreamedLoadOptions& opts = {});

    void unload() noexcept;
    bool trim_expert_cache(std::size_t bytes);

    // Hot-set retention & warm-restore (#285): captures up to `max_entries`
    // MRU-first protected LRU entries, and pre-warms retained entries on
    // reload via bounded parallel F_NOCACHE preads through `streamer_`.
    std::vector<ExpertRef> hot_protected_entries(
        std::size_t max_entries = kDefaultHotExpertRetainCount) const;
    std::size_t warm_experts(std::span<const ExpertRef> experts);

    // On-admission in-RAM SoA repacking seam (#351, #352, ADR-0003 amendment).
    // Losslessly permutes IQ4_NL / IQ4_XS gate/up/down matrices in a resident
    // Expert Cache slot between AoS and coalesced SoA layout (0 bytes overhead).
    // Returns true if any matrix slice in `slot` was repacked.
    bool repack_expert_slot_soa(std::uint32_t layer, std::uint32_t slot) const;
    bool repack_staging_slot_soa(std::uint32_t layer, std::uint32_t slot,
                                 std::uint64_t side_offset_bytes = 0) const;
    bool repack_expert_slot_aos(std::uint32_t layer, std::uint32_t slot) const;
    bool soa_repack_enabled() const { return soa_repack_enabled_; }
    bool layer_uses_iq4_nl(std::uint32_t layer) const;
    bool layer_uses_iq4_xs(std::uint32_t layer) const;

    bool is_loaded() const { return is_loaded_; }
    const ExpertStreamedBudget& budget() const { return budget_; }
    const weights::WeightPack& weight_pack() const { return pack_; }
    const metal::ZeroCopyBuffer& dense_buffer() const { return dense_buffer_; }
    const metal::ZeroCopyBuffer& expert_cache_buffer() const { return cache_buffer_; }
    const metal::ZeroCopyBuffer& staging_ring_buffer() const {
        return budget_.elastic_staging ? cache_buffer_ : ring_buffer_;
    }
    bool elastic_staging() const { return budget_.elastic_staging; }
    // The cache/streamer are mutated by the runner during generation even
    // through a const pool handle (unique_ptr pointee mutability).
    ExpertCache& expert_cache() const { return *cache_; }
    ExpertStreamer& streamer() const { return *streamer_; }

    const std::vector<LoadedDenseTensorView>& tensors() const { return tensors_; }
    const LoadedDenseTensorView* find_tensor(std::string_view name) const;

    // Per-layer slot layout + quant types. Throws std::out_of_range for a
    // layer without experts in the pack.
    ExpertLayerLayout expert_layout(std::uint32_t layer) const;

    std::uint64_t slot_stride_bytes() const { return slot_stride_; }
    std::uint32_t gate_offset_in_slot() const { return gate_offset_; }
    std::uint32_t up_offset_in_slot() const { return up_offset_; }
    std::uint32_t down_offset_in_slot() const { return down_offset_; }
    std::uint32_t expert_count() const { return pack_.expert_count(); }
    std::uint64_t resident_bytes() const;
    bool dense_mlocked() const { return dense_mlocked_; }
    std::size_t dense_mlocked_bytes() const { return dense_mlocked_bytes_; }

private:
    bool repack_slot_ptr_soa(std::uint32_t layer, std::uint8_t* slot_ptr) const;
    void unlock_dense() noexcept;

    MemoryLedger* ledger_ = nullptr;
    ExpertStreamedBudget budget_{};
    weights::WeightPack pack_;
    metal::ZeroCopyBuffer dense_buffer_;
    metal::ZeroCopyBuffer cache_buffer_;
    metal::ZeroCopyBuffer ring_buffer_;
    std::unique_ptr<ExpertCache> cache_;
    std::unique_ptr<ExpertStreamer> streamer_;
    std::vector<LoadedDenseTensorView> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
    std::vector<ExpertLayerLayout> layer_layouts_;
    std::uint64_t slot_stride_ = 0;
    std::uint32_t gate_offset_ = 0;
    std::uint32_t up_offset_ = 0;
    std::uint32_t down_offset_ = 0;
    std::uint64_t pinned_reserved_ = 0;
    std::uint64_t staging_reserved_ = 0;
    std::function<int(const void*, std::size_t)> munlock_fn_;
    bool dense_mlocked_ = false;
    std::size_t dense_mlocked_bytes_ = 0;
    bool soa_repack_enabled_ = false;
    bool is_loaded_ = false;
};

} // namespace m1infer::core
