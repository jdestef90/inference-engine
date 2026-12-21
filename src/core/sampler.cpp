#include <m1infer/core/sampler.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

SampleResult Sampler::sample(std::span<const metal::TopKCandidate> candidates,
                             const SamplingParams& params,
                             std::span<const std::int32_t> recent_tokens,
                             std::mt19937_64& rng) {
    if (candidates.empty()) {
        throw std::invalid_argument("Sampler::sample: empty candidate list");
    }

    // Count recent token occurrences within repeat_last_n window.
    std::unordered_map<std::uint32_t, std::uint32_t> counts;
    const bool apply_penalties =
        (params.repeat_penalty != 1.0f || params.presence_penalty != 0.0f ||
         params.frequency_penalty != 0.0f) &&
        params.repeat_last_n > 0 && !recent_tokens.empty();
    if (apply_penalties) {
        const std::size_t start = recent_tokens.size() > params.repeat_last_n
            ? (recent_tokens.size() - params.repeat_last_n)
            : 0;
        for (std::size_t i = start; i < recent_tokens.size(); ++i) {
            if (recent_tokens[i] >= 0) {
                ++counts[static_cast<std::uint32_t>(recent_tokens[i])];
            }
        }
    }

    struct Scored {
        float logit;
        std::uint32_t token_id;
    };
    std::vector<Scored> active;
    active.reserve(candidates.size());
    for (const auto& c : candidates) {
        float l = c.logit;
        if (apply_penalties) {
            auto it = counts.find(c.token_id);
            if (it != counts.end() && it->second > 0) {
                if (params.repeat_penalty != 1.0f) {
                    l = (l > 0.0f) ? (l / params.repeat_penalty) : (l * params.repeat_penalty);
                }
                l -= params.presence_penalty;
                l -= static_cast<float>(it->second) * params.frequency_penalty;
            }
        }
        active.push_back({l, c.token_id});
    }

    std::sort(active.begin(), active.end(), [](const Scored& a, const Scored& b) {
        if (a.logit != b.logit) {
            return a.logit > b.logit;
        }
        return a.token_id < b.token_id;
    });

    auto make_result = [&](std::uint32_t id) -> SampleResult {
        const std::int32_t tid = static_cast<std::int32_t>(id);
        const bool is_stop = std::find(params.stop_tokens.begin(),
                                       params.stop_tokens.end(),
                                       tid) != params.stop_tokens.end();
        return SampleResult{tid, is_stop};
    };

    if (params.temperature <= 0.0f || active.size() == 1 || params.top_k == 1) {
        return make_result(active[0].token_id);
    }

    if (params.top_k > 0 && params.top_k < active.size()) {
        active.resize(params.top_k);
    }

    const float inv_temp = 1.0f / params.temperature;
    const float max_logit = active[0].logit;
    std::vector<double> probs(active.size());
    double sum_p = 0.0;
    for (std::size_t i = 0; i < active.size(); ++i) {
        const double p = std::exp(static_cast<double>((active[i].logit - max_logit) * inv_temp));
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || !std::isfinite(sum_p)) {
        return make_result(active[0].token_id);
    }
    for (double& p : probs) {
        p /= sum_p;
    }

    // min_p filtering (relative to top probability probs[0]).
    std::size_t keep = active.size();
    if (params.min_p > 0.0f) {
        const double threshold = static_cast<double>(params.min_p) * probs[0];
        keep = 1;
        while (keep < active.size() && probs[keep] >= threshold) {
            ++keep;
        }
    }

    // top_p nucleus filtering (always keep at least 1 token).
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        std::size_t nucleus_keep = 0;
        for (std::size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            ++nucleus_keep;
            if (cum >= static_cast<double>(params.top_p)) {
                break;
            }
        }
        keep = std::max<std::size_t>(1, nucleus_keep);
    }

    double kept_sum = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        kept_sum += probs[i];
    }

    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    const double u = dist(rng);
    double acc = 0.0;
    for (std::size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) {
            return make_result(active[i].token_id);
        }
    }
    return make_result(active[keep - 1].token_id);
}

std::vector<metal::TopKCandidate> top_k_candidates(std::span<const float> logits,
                                                   std::size_t k) {
    std::vector<metal::TopKCandidate> cands(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
    }
    const std::size_t keep = std::min(k, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep),
                      cands.end(), [](const auto& a, const auto& b) {
                          return a.logit != b.logit ? (a.logit > b.logit)
                                                   : (a.token_id < b.token_id);
                      });
    cands.resize(keep);
    return cands;
}

SampleResult sample_logits(std::span<const float> logits,
                           const SamplingParams& params,
                           std::span<const std::int32_t> recent_tokens,
                           std::mt19937_64& rng,
                           std::size_t k) {
    const auto cands = top_k_candidates(logits, k);
    return Sampler::sample(cands, params, recent_tokens, rng);
}

} // namespace m1infer::core
