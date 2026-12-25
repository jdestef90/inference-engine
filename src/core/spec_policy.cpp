#include <m1infer/core/spec_policy.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace m1infer::core {

std::int32_t spec_argmax(std::span<const float> values) noexcept {
    if (values.empty()) return 0;
    std::size_t best = 0;
    float best_val = values[0];
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] > best_val) {
            best_val = values[i];
            best = i;
        }
    }
    return static_cast<std::int32_t>(best);
}

AdaptiveDraftController::AdaptiveDraftController(const AdaptiveSpecConfig& cfg)
    : cfg_(cfg) {
    if (cfg_.min_k > cfg_.max_k) {
        std::swap(cfg_.min_k, cfg_.max_k);
    }
    current_k_ = resolve_initial_k();
}

std::uint32_t AdaptiveDraftController::resolve_initial_k() const noexcept {
    const std::uint32_t raw =
        (cfg_.initial_k == kAdaptiveSpecInitialKUnset) ? cfg_.max_k : cfg_.initial_k;
    return std::clamp(raw, cfg_.min_k, cfg_.max_k);
}

void AdaptiveDraftController::reset() noexcept {
    current_k_ = resolve_initial_k();
    rolling_accept_ = 1.0;
    has_accept_sample_ = false;
    total_steps_ = 0;
    draft_steps_ = 0;
    fallback_rounds_ = 0;
    total_drafted_ = 0;
    total_accepted_ = 0;
    k_decreases_ = 0;
    k_increases_ = 0;
    steps_since_change_ = 0;
    fallback_tokens_since_probe_ = 0;
}

std::uint32_t AdaptiveDraftController::observe(std::uint32_t drafted,
                                               std::uint32_t accepted,
                                               double cache_hit_rate) {
    if (cfg_.mode == AdaptiveKMode::ImmediateAcceptedPlusOne) {
        const std::uint32_t cap =
            cfg_.max_allowed_offered > 0 ? cfg_.max_allowed_offered : cfg_.max_k;
        if (accepted > drafted || drafted > cap) {
            throw std::invalid_argument(
                "AdaptiveDraftController::observe: accepted/drafted out of range");
        }
        ++total_steps_;
        total_drafted_ += drafted;
        total_accepted_ += accepted;
        if (drafted == 0 || !cfg_.enabled) return current_k_;
        ++draft_steps_;
        const std::uint32_t prev_k = current_k_;
        if (accepted == drafted) {
            current_k_ = std::min(cfg_.max_k, current_k_ + 1u);
        } else {
            current_k_ = std::clamp(accepted + 1u, cfg_.min_k, cfg_.max_k);
        }
        if (current_k_ < prev_k) ++k_decreases_;
        else if (current_k_ > prev_k) ++k_increases_;
        return current_k_;
    }

    if (cfg_.max_allowed_offered > 0 && (accepted > drafted || drafted > cfg_.max_allowed_offered)) {
        throw std::invalid_argument(
            "AdaptiveDraftController::observe: accepted/drafted out of range");
    }

    ++total_steps_;
    total_drafted_ += drafted;
    total_accepted_ += accepted;

    if (drafted > 0) {
        const double step_rate = std::min(
            1.0, std::max(0.0, static_cast<double>(accepted) / static_cast<double>(drafted)));
        if (!has_accept_sample_) {
            rolling_accept_ = step_rate;
            has_accept_sample_ = true;
        } else {
            rolling_accept_ =
                (1.0 - cfg_.ema_alpha) * rolling_accept_ + cfg_.ema_alpha * step_rate;
        }
        ++draft_steps_;
    }

    if (!cfg_.enabled) return current_k_;

    if (cfg_.step_by_one) {
        // Optional Expert Cache hit-rate gating still caps K immediately.
        if (cache_hit_rate >= 0.0) {
            std::uint32_t cache_cap = cfg_.max_k;
            if (cache_hit_rate < cfg_.min_hit_rate_for_k1) {
                cache_cap = 0;
            } else if (cache_hit_rate < cfg_.min_hit_rate_for_k2) {
                cache_cap = 1;
            }
            if (cache_cap < current_k_) {
                current_k_ = std::max(cfg_.min_k, cache_cap);
                steps_since_change_ = 0;
                fallback_tokens_since_probe_ = 0;
                ++k_decreases_;
                return current_k_;
            }
        }
        if (drafted == 0) return current_k_;
        ++steps_since_change_;
        if (steps_since_change_ < cfg_.warmup_steps) return current_k_;
        if (rolling_accept_ < cfg_.min_accept_for_k2 && current_k_ > cfg_.min_k) {
            --current_k_;
            steps_since_change_ = 0;
            fallback_tokens_since_probe_ = 0;
            ++k_decreases_;
        } else if (rolling_accept_ > cfg_.high_accept_threshold && current_k_ < cfg_.max_k) {
            ++current_k_;
            steps_since_change_ = 0;
            ++k_increases_;
        }
        return current_k_;
    }

    std::uint32_t target_k = cfg_.max_k;
    if (cache_hit_rate >= 0.0) {
        if (cache_hit_rate < cfg_.min_hit_rate_for_k1) {
            target_k = 0;
        } else if (cache_hit_rate < cfg_.min_hit_rate_for_k2) {
            target_k = std::min<std::uint32_t>(target_k, 1u);
        }
    }

    if (has_accept_sample_ && draft_steps_ >= cfg_.warmup_steps) {
        if (rolling_accept_ < cfg_.min_accept_for_k1) {
            target_k = 0;
        } else if (rolling_accept_ < cfg_.min_accept_for_k2) {
            target_k = std::min<std::uint32_t>(target_k, 1u);
        }
    }

    target_k = std::max(cfg_.min_k, target_k);

    if (target_k < current_k_) {
        current_k_ = target_k;
        steps_since_change_ = 0;
        fallback_tokens_since_probe_ = 0;
        ++k_decreases_;
    } else if (current_k_ < cfg_.max_k) {
        const bool can_probe =
            (target_k > current_k_) ||
            (current_k_ == 0u &&
             (cache_hit_rate < 0.0 || cache_hit_rate >= cfg_.min_hit_rate_for_k1));
        if (can_probe) {
            ++steps_since_change_;
            if (steps_since_change_ >= cfg_.probe_interval) {
                ++current_k_;
                steps_since_change_ = 0;
                ++k_increases_;
            }
        } else {
            steps_since_change_ = 0;
        }
    } else {
        steps_since_change_ = 0;
    }

    return current_k_;
}

std::uint32_t AdaptiveDraftController::observe_fallback_token(double cache_hit_rate) noexcept {
    ++fallback_rounds_;
    if (!cfg_.enabled || current_k_ > 0 || cfg_.max_k == 0) return current_k_;
    if (cfg_.probe_interval == 0) return current_k_;
    if (cache_hit_rate >= 0.0 && cache_hit_rate < cfg_.min_hit_rate_for_k1) {
        fallback_tokens_since_probe_ = 0;
        return current_k_;
    }
    ++fallback_tokens_since_probe_;
    if (fallback_tokens_since_probe_ >= cfg_.probe_interval) {
        current_k_ = std::clamp<std::uint32_t>(1u, cfg_.min_k, cfg_.max_k);
        steps_since_change_ = 0;
        fallback_tokens_since_probe_ = 0;
        has_accept_sample_ = false;
        ++k_increases_;
    }
    return current_k_;
}

void SpecDecodeStats::record_round(std::uint32_t offered,
                                   std::uint32_t accepted_in_round,
                                   std::uint32_t emitted_in_round,
                                   bool is_fallback,
                                   std::uint32_t next_k,
                                   double round_draft_ms,
                                   double round_verify_ms,
                                   double round_rollback_ms) noexcept {
    ++steps;
    if (is_fallback) {
        ++fallback_tokens;
    } else if (offered > 0) {
        ++draft_rounds;
    }
    drafted += offered;
    accepted += accepted_in_round;
    emitted += emitted_in_round;
    if (!is_fallback && accepted_in_round == offered) {
        ++bonus_tokens;
    }
    if (offered > accepted_in_round) {
        ++rollbacks;
        tokens_rolled_back += (offered - accepted_in_round);
    }
    draft_ms += round_draft_ms;
    verify_ms += round_verify_ms;
    rollback_ms += round_rollback_ms;
    final_k = next_k;
}

GreedyVerifyOutcome verify_greedy_speculative_tokens(
    std::span<const std::int32_t> drafted,
    std::span<const std::int32_t> row_argmax) {
    if (row_argmax.size() < drafted.size() + 1u) {
        throw std::invalid_argument(
            "verify_greedy_speculative_tokens: row_argmax smaller than K+1");
    }
    return verify_greedy_speculative_lazy(
        drafted, [&](std::uint32_t row) -> std::int32_t { return row_argmax[row]; });
}

GreedyVerifyOutcome verify_greedy_speculative_logits(
    std::span<const std::int32_t> drafted,
    std::span<const float> batch_logits,
    std::uint32_t vocab_size) {
    const std::uint32_t K = static_cast<std::uint32_t>(drafted.size());
    if (vocab_size == 0) {
        throw std::invalid_argument("verify_greedy_speculative_logits: vocab_size is 0");
    }
    if (batch_logits.size() < static_cast<std::size_t>(K + 1u) * vocab_size) {
        throw std::invalid_argument(
            "verify_greedy_speculative_logits: batch_logits smaller than (K+1)*vocab_size");
    }
    return verify_greedy_speculative_lazy(drafted, [&](std::uint32_t row) -> std::int32_t {
        return spec_argmax(
            batch_logits.subspan(static_cast<std::size_t>(row) * vocab_size, vocab_size));
    });
}

} // namespace m1infer::core
