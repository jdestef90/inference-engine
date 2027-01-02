#pragma once

#include <m1infer/core/ane_bundle.hpp>
#include <m1infer/core/ane_prefill.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen35_runner.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

namespace m1infer::metal {
class DenseKernels;
class GatedDeltaNet;
} // namespace m1infer::metal

namespace m1infer::core {

// Owned internal ANE Prefill Executor for Qwen35PrefillRunner.
//
// Encapsulates:
// - ANE Prefill Bundle manifest validation and strict pre-compiled loading
// - AneLayerModel per (layer, bucket) sharing a pooled set of 8 zero-copy
//   AneSharedSurface buffers per distinct bucket across sequential layers
// - Dual MemoryLedger accounting (Weights for bundle residency, Scratch for surfaces)
// - Bucket lookup & padding via AneShapeBuckets (exact match or >=50% util for M>=64)
// - pre_gdn / post_gdn dispatch around the runner's Metal encoder sync callbacks
class Qwen35AneExecutor {
public:
    using SyncCallbacks = Qwen35PrefillRunner::AneSyncCallbacks;
    // Optional internal seam for unit tests: intercepts CoreML model loading
    // while keeping bundle validation, AneSharedSurface allocation, and dual
    // MemoryLedger accounting identical to production.
    using ModelLoaderFn = std::function<void(std::uint32_t layer_idx,
                                             std::uint32_t bucket_tokens,
                                             const std::string& model_path)>;

    Qwen35AneExecutor(const Qwen35Config& cfg,
                      MemoryLedger* ledger = nullptr,
                      ModelLoaderFn model_loader = {});
    ~Qwen35AneExecutor();

    Qwen35AneExecutor(const Qwen35AneExecutor&) = delete;
    Qwen35AneExecutor& operator=(const Qwen35AneExecutor&) = delete;

    enum class LayerRunResult {
        Fallback,      // ANE path not used; caller runs full Metal layer.
        AttnOnlyDone,  // pre_gdn + GDN + ssm_out + residual add done; caller runs post_norm + FFN.
        FullLayerDone, // Full dense GDN + FFN layer done on ANE; caller skips rest of layer.
    };

    void attach_layer(std::uint32_t layer_idx,
                      std::uint32_t bucket_tokens,
                      const std::string& model_path,
                      bool is_proj_only = false);

    // Loads every `compiled: true` layer from a validated ANE Prefill Bundle
    // manifest strictly from pre-compiled `.mlmodelc` paths and accounts for
    // bundle residency under LedgerCategory::Weights and surfaces under
    // LedgerCategory::Scratch. On any failure, clears all state and returns false.
    bool load_bundle(const AneBundleManifest& manifest,
                     const std::filesystem::path& bundle_dir,
                     std::string* error_out = nullptr);

    bool has_layer(std::uint32_t layer_idx) const;
    bool is_proj_only_layer(std::uint32_t layer_idx, std::uint32_t bucket_tokens) const;
    std::uint32_t layer_count() const;
    std::uint32_t surface_pool_count() const;
    std::uint32_t surface_count() const;
    std::uint64_t bundle_bytes() const { return bundle_bytes_; }
    std::uint64_t bundle_reserved_bytes() const { return bundle_reserved_; }
    std::uint64_t surface_reserved_bytes() const { return surface_reserved_; }

    // Returns the bucket capacity for (layer_idx, n_tokens) using AneShapeBuckets
    // (exact match, or smallest bucket >= n_tokens when n_tokens >= 64 and
    // utilization is >= 50%), or 0 if no eligible bucket is loaded.
    std::uint32_t select_bucket(std::uint32_t layer_idx, std::uint32_t n_tokens) const;

    void set_sync_callbacks(SyncCallbacks callbacks);
    void clear();

    // Runs pre_gdn -> Metal GDN -> post_gdn for a GDN layer if an eligible ANE
    // bucket and sync callbacks are present. Returns Fallback to run the full
    // Metal layer, AttnOnlyDone for projection-only MoE GDN layers ("gdn_proj"),
    // or FullLayerDone for full dense GDN + FFN layers ("gdn").
    LayerRunResult try_run_layer(
        void* cmd_buf,
        const ActivationChunk& activation_chunk,
        const LayerWeightsView& lw,
        ActivePrefixState& active_prefix_state,
        metal::DenseKernels& kernels,
        metal::GatedDeltaNet& gdn,
        const std::function<std::pair<void*, std::size_t>(std::uint32_t)>& ensure_wy_scratch);

private:
    struct AneSurfaceSet;
    struct AneLayerState;

    static constexpr std::uint64_t layer_key(std::uint32_t layer_idx,
                                             std::uint32_t bucket_tokens) {
        return (static_cast<std::uint64_t>(layer_idx) << 32) |
               static_cast<std::uint64_t>(bucket_tokens);
    }

    AneSurfaceSet* ensure_surface_pool(std::uint32_t bucket_tokens);
    void insert_layer_state(std::uint32_t layer_idx,
                            std::uint32_t bucket_tokens,
                            std::unique_ptr<AneLayerState> state);
    void rebuild_buckets_for_layer(std::uint32_t layer_idx);

    Qwen35Config cfg_;
    MemoryLedger* ledger_ = nullptr;
    ModelLoaderFn model_loader_{};
    std::unordered_map<std::uint32_t, std::unique_ptr<AneSurfaceSet>> surface_pools_;
    std::unordered_map<std::uint64_t, std::unique_ptr<AneLayerState>> layers_;
    std::unordered_map<std::uint32_t, AneShapeBuckets> layer_buckets_;
    std::uint64_t bundle_bytes_ = 0;
    std::uint64_t bundle_reserved_ = 0;
    std::uint64_t surface_reserved_ = 0;
    SyncCallbacks sync_{};
};

} // namespace m1infer::core
