#include <m1infer/core/sampler.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

std::vector<TokenProb> Sampler::compute_distribution(
    std::span<const metal::TopKCandidate> candidates,
    const SamplingParams& params,
    std::span<const std::int32_t> recent_tokens) {
    if (candidates.empty()) {
        throw std::invalid_argument("Sampler::compute_distribution: empty candidate list");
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

    if (params.temperature <= 0.0f || active.size() == 1 || params.top_k == 1) {
        return {TokenProb{active[0].token_id, 1.0}};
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
        return {TokenProb{active[0].token_id, 1.0}};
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
    if (kept_sum <= 0.0 || !std::isfinite(kept_sum)) {
        return {TokenProb{active[0].token_id, 1.0}};
    }

    std::vector<TokenProb> out;
    out.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        out.push_back({active[i].token_id, probs[i] / kept_sum});
    }
    return out;
}

std::int32_t Sampler::sample_from_distribution(std::span<const TokenProb> dist,
                                               std::mt19937_64& rng) {
    if (dist.empty()) {
        throw std::invalid_argument("Sampler::sample_from_distribution: empty distribution");
    }
    if (dist.size() == 1) {
        return static_cast<std::int32_t>(dist[0].token_id);
    }
    double total = 0.0;
    for (const auto& tp : dist) {
        total += tp.prob;
    }
    if (total <= 0.0 || !std::isfinite(total)) {
        return static_cast<std::int32_t>(dist[0].token_id);
    }
    std::uniform_real_distribution<double> udist(0.0, total);
    const double u = udist(rng);
    double acc = 0.0;
    for (const auto& tp : dist) {
        acc += tp.prob;
        if (u <= acc) {
            return static_cast<std::int32_t>(tp.token_id);
        }
    }
    return static_cast<std::int32_t>(dist.back().token_id);
}

SpecSampleStepOutcome Sampler::verify_speculative_step(
    std::span<const TokenProb> target_dist,
    std::int32_t drafted_token,
    std::span<const TokenProb> draft_dist,
    std::mt19937_64& rng) {
    if (target_dist.empty()) {
        throw std::invalid_argument("Sampler::verify_speculative_step: empty target_dist");
    }
    auto find_prob = [](std::span<const TokenProb> dist, std::uint32_t tid) -> double {
        for (const auto& tp : dist) {
            if (tp.token_id == tid) {
                return tp.prob;
            }
        }
        return 0.0;
    };

    const std::uint32_t d_id =
        drafted_token >= 0 ? static_cast<std::uint32_t>(drafted_token) : 0xFFFFFFFFu;
    const double p_d = find_prob(target_dist, d_id);
    const bool point_mass_draft = draft_dist.empty();
    const double q_d = point_mass_draft ? 1.0 : find_prob(draft_dist, d_id);

    double accept_prob = 0.0;
    if (p_d > 0.0) {
        accept_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 1.0;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (accept_prob >= 1.0 || u01(rng) < accept_prob) {
        return {true, drafted_token};
    }

    // Rejected: sample replacement token from exact normalized residual max(0, p(x) - q(x)).
    std::vector<TokenProb> residual;
    residual.reserve(target_dist.size());
    double res_sum = 0.0;
    for (const auto& tp : target_dist) {
        const double q_x = point_mass_draft
            ? ((tp.token_id == d_id) ? 1.0 : 0.0)
            : find_prob(draft_dist, tp.token_id);
        const double r = tp.prob - q_x;
        if (r > 0.0) {
            residual.push_back({tp.token_id, r});
            res_sum += r;
        }
    }
    if (res_sum > 0.0 && !residual.empty()) {
        return {false, sample_from_distribution(residual, rng)};
    }
    // Floating-point tie fallback (can only occur if p == q up to rounding).
    return {false, sample_from_distribution(target_dist, rng)};
}

SampleResult Sampler::sample(std::span<const metal::TopKCandidate> candidates,
                             const SamplingParams& params,
                             std::span<const std::int32_t> recent_tokens,
                             std::mt19937_64& rng) {
    if (candidates.empty()) {
        throw std::invalid_argument("Sampler::sample: empty candidate list");
    }
    const auto dist = compute_distribution(candidates, params, recent_tokens);
    const std::int32_t tid = sample_from_distribution(dist, rng);
    const bool is_stop = std::find(params.stop_tokens.begin(),
                                   params.stop_tokens.end(),
                                   tid) != params.stop_tokens.end();
    return SampleResult{tid, is_stop};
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
