#include "qwen35_ane_executor.hpp"

#include <m1infer/metal/ane_layer_model.hpp>
#include <m1infer/metal/ane_shared_surface.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstring>
#include <exception>
#include <new>
#include <optional>
#include <stdexcept>
#include <vector>

namespace m1infer::core {

struct Qwen35AneExecutor::AneSurfaceSet {
    static constexpr std::uint32_t kSurfaceCount = 8u;

    metal::AneSharedSurface x_norm;
    metal::AneSharedSurface qkv;
    metal::AneSharedSurface gate;
    metal::AneSharedSurface alpha;
    metal::AneSharedSurface beta;
    metal::AneSharedSurface gdn_out;
    metal::AneSharedSurface x_in;
    metal::AneSharedSurface x_out;

    AneSurfaceSet(const Qwen35Config& cfg, std::uint32_t M)
        : x_norm({1, M, cfg.d_model}, 2)
        , qkv({1, M, (2u * cfg.ssm_group_count + cfg.ssm_time_step_rank) * cfg.ssm_state_size}, 2)
        , gate({1, M, cfg.ssm_time_step_rank * cfg.ssm_state_size}, 2)
        , alpha({1, M, cfg.ssm_time_step_rank}, 2)
        , beta({1, M, cfg.ssm_time_step_rank}, 2)
        , gdn_out({1, M, cfg.ssm_time_step_rank * cfg.ssm_state_size}, 2)
        , x_in({1, M, cfg.d_model}, 2)
        , x_out({1, M, cfg.d_model}, 2) {}

    std::uint64_t surface_bytes() const {
        return static_cast<std::uint64_t>(x_norm.size_bytes()) +
               qkv.size_bytes() +
               gate.size_bytes() +
               alpha.size_bytes() +
               beta.size_bytes() +
               gdn_out.size_bytes() +
               x_in.size_bytes() +
               x_out.size_bytes();
    }
};

struct Qwen35AneExecutor::AneLayerState {
    std::uint32_t bucket_tokens = 0;
    bool is_proj_only = false;
    std::optional<metal::AneLayerModel> pre_gdn;
    std::optional<metal::AneLayerModel> post_gdn;
    AneSurfaceSet* surfaces = nullptr;

    AneLayerState(std::uint32_t M, const std::string& model_path, bool proj_only = false)
        : bucket_tokens(M)
        , is_proj_only(proj_only) {
        if (!model_path.empty()) {
            pre_gdn.emplace(model_path, "pre_gdn");
            post_gdn.emplace(model_path, "post_gdn");
        }
    }
};

Qwen35AneExecutor::Qwen35AneExecutor(const Qwen35Config& cfg,
                                     MemoryLedger* ledger,
                                     ModelLoaderFn model_loader)
    : cfg_(cfg)
    , ledger_(ledger)
    , model_loader_(std::move(model_loader)) {}

Qwen35AneExecutor::~Qwen35AneExecutor() {
    clear();
}

void Qwen35AneExecutor::rebuild_buckets_for_layer(std::uint32_t layer_idx) {
    std::vector<std::uint32_t> caps;
    for (const auto& [key, _] : layers_) {
        if (static_cast<std::uint32_t>(key >> 32) == layer_idx) {
            caps.push_back(static_cast<std::uint32_t>(key & 0xFFFFFFFFu));
        }
    }
    if (caps.empty()) {
        layer_buckets_.erase(layer_idx);
    } else {
        layer_buckets_.insert_or_assign(layer_idx, AneShapeBuckets(std::move(caps)));
    }
}

Qwen35AneExecutor::AneSurfaceSet* Qwen35AneExecutor::ensure_surface_pool(
    std::uint32_t bucket_tokens) {
    auto existing = surface_pools_.find(bucket_tokens);
    if (existing != surface_pools_.end()) {
        return existing->second.get();
    }
    auto pool = std::make_unique<AneSurfaceSet>(cfg_, bucket_tokens);
    std::uint64_t reserved = page_align(pool->surface_bytes());
    if (ledger_ != nullptr && reserved > 0) {
        reserved = ledger_->reserve(reserved, LedgerCategory::Scratch);
    } else {
        reserved = 0;
    }
    surface_reserved_ += reserved;
    auto [it, _] = surface_pools_.emplace(bucket_tokens, std::move(pool));
    return it->second.get();
}

void Qwen35AneExecutor::insert_layer_state(std::uint32_t layer_idx,
                                           std::uint32_t bucket_tokens,
                                           std::unique_ptr<AneLayerState> state) {
    state->surfaces = ensure_surface_pool(bucket_tokens);
    const std::uint64_t key = layer_key(layer_idx, bucket_tokens);
    layers_.insert_or_assign(key, std::move(state));
    rebuild_buckets_for_layer(layer_idx);
}

void Qwen35AneExecutor::attach_layer(std::uint32_t layer_idx,
                                     std::uint32_t bucket_tokens,
                                     const std::string& model_path,
                                     bool is_proj_only) {
    if (bucket_tokens == 0) {
        throw std::invalid_argument("Qwen35AneExecutor::attach_layer: bucket_tokens must be > 0");
    }
    auto state = std::make_unique<AneLayerState>(bucket_tokens, model_path, is_proj_only);
    insert_layer_state(layer_idx, bucket_tokens, std::move(state));
}

bool Qwen35AneExecutor::load_bundle(const AneBundleManifest& manifest,
                                    const std::filesystem::path& bundle_dir,
                                    std::string* error_out) {
    clear();

    std::vector<const AneBundleLayerEntry*> compiled_entries;
    std::uint64_t total_bytes = 0;
    for (const auto& entry : manifest.layers) {
        if (!entry.compiled) {
            continue;
        }
        if (entry.bucket_tokens == 0 || entry.mlmodelc_path.empty()) {
            if (error_out != nullptr) {
                *error_out = "invalid compiled entry at layer " +
                             std::to_string(entry.layer_index);
            }
            return false;
        }
        const std::filesystem::path model_path = bundle_dir / entry.mlmodelc_path;
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            if (error_out != nullptr) {
                *error_out = "missing compiled .mlmodelc for layer " +
                             std::to_string(entry.layer_index) + ": " +
                             model_path.string();
            }
            return false;
        }
        const std::uint64_t layer_bytes =
            entry.bytes > 0 ? entry.bytes : directory_size_bytes(model_path);
        total_bytes += layer_bytes;
        compiled_entries.push_back(&entry);
    }

    if (compiled_entries.empty()) {
        if (error_out != nullptr) {
            *error_out = "manifest contains no compiled layers";
        }
        return false;
    }

    // Reserve ANE bundle residency in the Memory Ledger under Weights before
    // loading CoreML layer models so oversized bundles fail cleanly and fall
    // back to Metal GPU.
    if (ledger_ != nullptr && total_bytes > 0) {
        try {
            bundle_reserved_ =
                ledger_->reserve(page_align(total_bytes), LedgerCategory::Weights);
        } catch (const std::bad_alloc&) {
            if (error_out != nullptr) {
                *error_out = "ANE bundle (" + std::to_string(total_bytes) +
                             " bytes) exceeds remaining Memory Ledger ceiling";
            }
            return false;
        }
    }
    bundle_bytes_ = total_bytes;

    try {
        for (const AneBundleLayerEntry* entry : compiled_entries) {
            const std::filesystem::path model_path = bundle_dir / entry->mlmodelc_path;
            const bool is_proj_only = (entry->kind == "gdn_proj");
            if (model_loader_) {
                model_loader_(entry->layer_index, entry->bucket_tokens, model_path.string());
                // Reserve and track AneSharedSurface buffers even through the
                // internal loader seam so layer_count() and Scratch ledger match reality.
                auto state = std::make_unique<AneLayerState>(
                    entry->bucket_tokens, std::string{}, is_proj_only);
                insert_layer_state(entry->layer_index, entry->bucket_tokens, std::move(state));
            } else {
                attach_layer(entry->layer_index, entry->bucket_tokens, model_path.string(),
                             is_proj_only);
            }
        }
    } catch (const std::exception& e) {
        clear();
        if (error_out != nullptr) {
            *error_out = e.what();
        }
        return false;
    }

    return true;
}

bool Qwen35AneExecutor::has_layer(std::uint32_t layer_idx) const {
    return layer_buckets_.find(layer_idx) != layer_buckets_.end();
}

bool Qwen35AneExecutor::is_proj_only_layer(std::uint32_t layer_idx,
                                           std::uint32_t bucket_tokens) const {
    const auto it = layers_.find(layer_key(layer_idx, bucket_tokens));
    return it != layers_.end() && it->second->is_proj_only;
}

std::uint32_t Qwen35AneExecutor::layer_count() const {
    return static_cast<std::uint32_t>(layers_.size());
}

std::uint32_t Qwen35AneExecutor::surface_pool_count() const {
    return static_cast<std::uint32_t>(surface_pools_.size());
}

std::uint32_t Qwen35AneExecutor::surface_count() const {
    return surface_pool_count() * AneSurfaceSet::kSurfaceCount;
}

std::uint32_t Qwen35AneExecutor::select_bucket(std::uint32_t layer_idx,
                                               std::uint32_t n_tokens) const {
    const auto it = layer_buckets_.find(layer_idx);
    if (it == layer_buckets_.end()) {
        return 0;
    }
    const AneShapeBuckets& buckets = it->second;
    if (!buckets.fits(n_tokens)) {
        return 0;
    }
    const std::uint32_t bucket_m = buckets.capacity_for(n_tokens);
    if (bucket_m == n_tokens) {
        return bucket_m;
    }
    // Pad only when M >= 64 and utilization is >= 50% (since pre_gdn and
    // post_gdn are token-wise [1, B, C] graphs and GDN recurrence still runs
    // on Metal for M rows).
    if (n_tokens >= 64u && n_tokens * 2u >= bucket_m) {
        return bucket_m;
    }
    return 0;
}

void Qwen35AneExecutor::set_sync_callbacks(SyncCallbacks callbacks) {
    sync_ = std::move(callbacks);
}

void Qwen35AneExecutor::clear() {
    layers_.clear();
    layer_buckets_.clear();
    surface_pools_.clear();
    bundle_bytes_ = 0;
    if (ledger_ != nullptr && surface_reserved_ > 0) {
        ledger_->release(surface_reserved_, LedgerCategory::Scratch);
        surface_reserved_ = 0;
    }
    if (ledger_ != nullptr && bundle_reserved_ > 0) {
        ledger_->release(bundle_reserved_, LedgerCategory::Weights);
        bundle_reserved_ = 0;
    }
}

Qwen35AneExecutor::LayerRunResult Qwen35AneExecutor::try_run_layer(
    void* cmd_buf,
    const ActivationChunk& activation_chunk,
    const LayerWeightsView& lw,
    ActivePrefixState& active_prefix_state,
    metal::DenseKernels& kernels,
    metal::GatedDeltaNet& gdn,
    const std::function<std::pair<void*, std::size_t>(std::uint32_t)>& ensure_wy_scratch) {
    if (lw.is_full_attention || layers_.empty() ||
        !sync_.flush_and_wait || !sync_.reopen_encoder) {
        return LayerRunResult::Fallback;
    }

    const std::uint32_t M = activation_chunk.n_tokens;
    const std::uint32_t bucket_m = select_bucket(lw.layer_idx, M);
    if (bucket_m == 0) {
        return LayerRunResult::Fallback;
    }

    auto it = layers_.find(layer_key(lw.layer_idx, bucket_m));
    if (it == layers_.end() || !it->second->pre_gdn || !it->second->post_gdn ||
        it->second->surfaces == nullptr) {
        return LayerRunResult::Fallback;
    }

    AneLayerState& ane = *it->second;
    AneSurfaceSet& surf = *ane.surfaces;
    const std::uint32_t pad_tokens = layer_buckets_.at(lw.layer_idx).padding_for(M);
    void* x_buf = activation_chunk.mtl_buffer;
    const std::size_t x_off = activation_chunk.offset;
    const std::size_t x_bytes =
        static_cast<std::size_t>(M) * cfg_.d_model * sizeof(std::uint16_t);
    const std::size_t pad_x_bytes =
        static_cast<std::size_t>(pad_tokens) * cfg_.d_model * sizeof(std::uint16_t);

    // 1. Pre-SSM RMSNorm on Metal GPU directly into zero-copy AneSharedSurface.
    kernels.encode_rmsnorm(cmd_buf,
                           x_buf, x_off,
                           lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                           surf.x_norm.metal_buffer(), 0,
                           M, cfg_.d_model, cfg_.rms_norm_eps,
                           /*weight_offset=*/0.0f,
                           /*x_is_f16=*/true, /*w_is_f16=*/false, /*out_is_f16=*/true);
    sync_.flush_and_wait();
    if (pad_x_bytes > 0) {
        std::memset(static_cast<std::uint8_t*>(surf.x_norm.base_address()) + x_bytes,
                    0, pad_x_bytes);
    }

    // 2. pre_gdn projections on ANE over AneSharedSurface (zero-copy).
    ane.pre_gdn->predict(
        {{"x_norm", &surf.x_norm}},
        {{"qkv", &surf.qkv}, {"gate", &surf.gate}, {"alpha", &surf.alpha}, {"beta", &surf.beta}});

    // 3. GatedDeltaNet recurrence on Metal GPU reading/writing AneSharedSurface directly.
    cmd_buf = sync_.reopen_encoder();
    const std::size_t ssm_idx = active_prefix_state.layer_state_index[lw.layer_idx];
    auto& ssm_state = active_prefix_state.ssm_states[ssm_idx];
    const auto [wy_buf, wy_size] = ensure_wy_scratch(M);
    gdn.forward_offset(cmd_buf, cfg_.ssm_config(),
                       surf.qkv.metal_buffer(), 0,
                       surf.alpha.metal_buffer(), 0,
                       surf.beta.metal_buffer(), 0,
                       surf.gate.metal_buffer(), 0,
                       lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset,
                       lw.ssm_a.mtl_buffer, lw.ssm_a.offset,
                       lw.ssm_dt_bias.mtl_buffer, lw.ssm_dt_bias.offset,
                       lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset,
                       ssm_state,
                       surf.gdn_out.metal_buffer(), 0,
                       M,
                       wy_buf, 0, wy_size);
    sync_.flush_and_wait();

    // 4. post_gdn on ANE (ssm_out + residual for gdn_proj; + post_norm + SwiGLU FFN + residual for full gdn).
    if (pad_x_bytes > 0) {
        const std::size_t gdn_dim =
            static_cast<std::size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size;
        const std::size_t gdn_bytes =
            static_cast<std::size_t>(M) * gdn_dim * sizeof(std::uint16_t);
        const std::size_t pad_gdn_bytes =
            static_cast<std::size_t>(pad_tokens) * gdn_dim * sizeof(std::uint16_t);
        std::memset(static_cast<std::uint8_t*>(surf.gdn_out.base_address()) + gdn_bytes,
                    0, pad_gdn_bytes);
    }
    if (x_buf != surf.x_in.metal_buffer() || x_off != 0) {
        const auto* src = static_cast<const std::uint8_t*>(
                              metal::metal_buffer_contents(x_buf)) + x_off;
        std::memcpy(surf.x_in.base_address(), src, x_bytes);
    }
    if (pad_x_bytes > 0) {
        std::memset(static_cast<std::uint8_t*>(surf.x_in.base_address()) + x_bytes,
                    0, pad_x_bytes);
    }
    ane.post_gdn->predict(
        {{"gdn_out", &surf.gdn_out}, {"x_in", &surf.x_in}},
        {{"x_out", &surf.x_out}});
    if (x_buf != surf.x_out.metal_buffer() || x_off != 0) {
        auto* dst = static_cast<std::uint8_t*>(
                        metal::metal_buffer_contents(x_buf)) + x_off;
        std::memcpy(dst, surf.x_out.base_address(), x_bytes);
    }

    // Re-open the caller's encoder so subsequent stages proceed cleanly.
    (void)sync_.reopen_encoder();
    return ane.is_proj_only ? LayerRunResult::AttnOnlyDone : LayerRunResult::FullLayerDone;
}

} // namespace m1infer::core
