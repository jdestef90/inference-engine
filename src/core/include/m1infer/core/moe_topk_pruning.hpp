#pragma once

// Decode-only, opt-in MoE active-expert (top-k / top-p) pruning (Spec #274 /
// Ticket #311). Default keeps full k_train (lossless, zero output change).
//
// When enabled, pruning applies only on single-token decode (chunk_n == 1),
// preserves the first and last `protect_edge_layers` (default 2) layers at full
// k_train, and uses Decoupled Renormalization (retains each surviving expert's
// original k_train-normalized weight without rescaling up to 1.0).

#include <m1infer/core/expert_streamed.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace m1infer::core {

struct MoeTopKConfig {
    static constexpr std::uint32_t kDefaultMinK = 4;
    static constexpr std::uint32_t kDefaultProtectEdgeLayers = 2;

    std::uint32_t top_k = 0; // 0 = off (full k_train)
    float top_p = 0.0f;      // 0 = off; valid range when enabled: (0, 1]
    std::uint32_t k_min = kDefaultMinK;
    std::uint32_t protect_edge_layers = kDefaultProtectEdgeLayers;

    bool enabled() const { return top_k > 0 || top_p > 0.0f; }

    bool is_edge_layer(std::uint32_t layer, std::uint32_t n_layers) const {
        if (protect_edge_layers == 0) {
            return false;
        }
        return layer < protect_edge_layers || layer >= n_layers ||
               (n_layers - layer) <= protect_edge_layers;
    }
};

// Returns an error message when cfg is invalid, or std::nullopt when valid.
inline std::optional<std::string> validate_moe_topk_config(const MoeTopKConfig& cfg) {
    if (std::isnan(cfg.top_p) || std::isinf(cfg.top_p) || cfg.top_p < 0.0f ||
        cfg.top_p > 1.0f) {
        return "--moe-top-p must be in (0, 1]";
    }
    if (cfg.top_k > 0 && cfg.top_p > 0.0f) {
        return "--moe-top-k and --moe-top-p are mutually exclusive";
    }
    if (cfg.top_p > 0.0f && cfg.k_min == 0) {
        return "moe top-p k_min must be >= 1";
    }
    return std::nullopt;
}

// Applies decode-only pruning in place on a descending-sorted RouterTopK whose
// weights are already normalized over k_train (Decoupled Renormalization).
// Returns the active expert count kept_k in [0, min(k_train, route.ids.size())].
inline std::uint32_t apply_moe_topk_pruning(RouterTopK& route,
                                            std::uint32_t layer,
                                            std::uint32_t n_layers,
                                            std::uint32_t k_train,
                                            std::uint32_t chunk_n,
                                            const MoeTopKConfig& cfg) {
    const std::uint32_t max_k = static_cast<std::uint32_t>(
        std::min<std::size_t>({k_train, route.ids.size(), route.weights.size()}));
    if (chunk_n != 1 || !cfg.enabled() || max_k <= 1) {
        return max_k;
    }
    if (cfg.is_edge_layer(layer, n_layers)) {
        return max_k;
    }

    std::uint32_t kept_k = max_k;
    if (cfg.top_k > 0) {
        if (cfg.top_k < max_k) {
            kept_k = std::max<std::uint32_t>(1, cfg.top_k);
        }
    } else if (cfg.top_p > 0.0f) {
        const std::uint32_t floor_k =
            std::min(std::max<std::uint32_t>(1, cfg.k_min), max_k);
        float total = 0.0f;
        for (std::uint32_t i = 0; i < max_k; ++i) {
            total += route.weights[i];
        }
        if (total <= 0.0f) {
            return max_k;
        }
        const float target = total * cfg.top_p;
        float acc = 0.0f;
        kept_k = max_k;
        for (std::uint32_t i = 0; i < max_k; ++i) {
            acc += route.weights[i];
            if (i + 1 >= floor_k && acc >= target) {
                kept_k = i + 1;
                break;
            }
        }
    }

    if (kept_k < max_k) {
        // Decoupled Renormalization: truncate to the surviving kept_k experts
        // without rescaling their weights up to 1.0.
        route.ids.resize(kept_k);
        route.weights.resize(kept_k);
    }
    return kept_k;
}

} // namespace m1infer::core
