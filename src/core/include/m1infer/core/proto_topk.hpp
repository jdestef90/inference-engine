#pragma once

// PROTOTYPE (#263, throwaway branch prototype/moe-topk-tuning):
// Runtime configurable & dynamic MoE active-expert (top-k) pruning helper
// for decode-only (chunk_n == 1) experiments. No-op when
// M1INFER_PROTO_TOPK_MODE is unset or "off".

#include <m1infer/core/expert_streamed.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace m1infer::core::proto_topk {

enum class Mode { Off, Static, TopP, Beta };
enum class Renorm { Decoupled, Naive };

struct Config {
    Mode mode = Mode::Off;
    Renorm renorm = Renorm::Decoupled;
    std::uint32_t k_static = 0;     // 0 = full k_train
    std::uint32_t k_min = 4;
    float top_p = 0.90f;            // cumulative mass threshold within top-k_train
    float beta = 0.20f;             // ratio-to-top-1 threshold (w_i >= beta * w_0)
    bool protect_edges = true;      // keep full k_train on first 2 and last 2 layers
};

inline Config load_config() {
    Config cfg;
    const char* mode_s = std::getenv("M1INFER_PROTO_TOPK_MODE");
    if (!mode_s || std::strcmp(mode_s, "off") == 0 || mode_s[0] == '\0') {
        return cfg;
    }
    if (std::strcmp(mode_s, "static") == 0) {
        cfg.mode = Mode::Static;
    } else if (std::strcmp(mode_s, "top_p") == 0) {
        cfg.mode = Mode::TopP;
    } else if (std::strcmp(mode_s, "beta") == 0) {
        cfg.mode = Mode::Beta;
    } else {
        return cfg;
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_K")) {
        cfg.k_static = static_cast<std::uint32_t>(std::max(0, std::atoi(s)));
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_MIN")) {
        cfg.k_min = static_cast<std::uint32_t>(std::max(1, std::atoi(s)));
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_P")) {
        cfg.top_p = static_cast<float>(std::atof(s));
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_BETA")) {
        cfg.beta = static_cast<float>(std::atof(s));
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_RENORM")) {
        if (std::strcmp(s, "naive") == 0) {
            cfg.renorm = Renorm::Naive;
        }
    }
    if (const char* s = std::getenv("M1INFER_PROTO_TOPK_PROTECT_EDGES")) {
        cfg.protect_edges = (std::atoi(s) != 0);
    }
    return cfg;
}

// Applies decode-only pruning in place on a descending-sorted RouterTopK
// whose weights are already normalized over k_train (decoupled renorm).
// Returns the active expert count r in [1, k_train].
inline std::uint32_t apply(RouterTopK& route,
                           std::uint32_t layer,
                           std::uint32_t n_layers,
                           std::uint32_t k_train,
                           const Config& cfg) {
    const std::uint32_t n = static_cast<std::uint32_t>(
        std::min<std::size_t>(k_train, route.ids.size()));
    if (cfg.mode == Mode::Off || n <= 1) {
        return n;
    }
    if (cfg.protect_edges && (layer < 2 || layer + 2 >= n_layers)) {
        return n;
    }

    const std::uint32_t k_min = std::min(std::max<std::uint32_t>(1, cfg.k_min), n);
    std::uint32_t r = n;

    if (cfg.mode == Mode::Static) {
        if (cfg.k_static > 0 && cfg.k_static < n) {
            r = std::max<std::uint32_t>(1, cfg.k_static);
        }
    } else if (cfg.mode == Mode::TopP) {
        float total = 0.0f;
        for (std::uint32_t i = 0; i < n; ++i) total += route.weights[i];
        const float target = total * cfg.top_p;
        float acc = 0.0f;
        r = n;
        for (std::uint32_t i = 0; i < n; ++i) {
            acc += route.weights[i];
            if (i + 1 >= k_min && acc >= target) {
                r = i + 1;
                break;
            }
        }
    } else if (cfg.mode == Mode::Beta) {
        const float thresh = route.weights[0] * cfg.beta;
        r = k_min;
        for (std::uint32_t i = k_min; i < n; ++i) {
            if (route.weights[i] >= thresh) {
                r = i + 1;
            } else {
                break;
            }
        }
    }

    if (r < n) {
        route.ids.resize(r);
        route.weights.resize(r);
        if (cfg.renorm == Renorm::Naive) {
            float sum = 0.0f;
            for (float w : route.weights) sum += w;
            if (sum > 0.0f) {
                for (float& w : route.weights) w /= sum;
            }
        }
    }
    return r;
}

// Optional running stats printed on request via M1INFER_PROTO_TOPK_STATS=1.
struct Stats {
    std::uint64_t total_layers = 0;
    std::uint64_t total_active_experts = 0;
    std::uint64_t total_full_experts = 0;
    void record(std::uint32_t active_k, std::uint32_t full_k) {
        ++total_layers;
        total_active_experts += active_k;
        total_full_experts += full_k;
    }
    double avg_k() const {
        return total_layers ? static_cast<double>(total_active_experts) /
                                  static_cast<double>(total_layers)
                            : 0.0;
    }
};

} // namespace m1infer::core::proto_topk
