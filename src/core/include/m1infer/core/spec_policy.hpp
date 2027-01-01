#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace m1infer::core {

// Pure-CPU, model-agnostic speculative decoding policy, greedy verification,
// round statistics, and shared argmax helper. Zero Metal, CoreML, or I/O deps.

// Returns the index of the maximum element (first occurrence on ties), or 0 if empty.
std::int32_t spec_argmax(std::span<const float> values) noexcept;

// Controls how AdaptiveDraftController adjusts draft depth K after each round.
enum class AdaptiveKMode : std::uint8_t {
    // EMA acceptance + optional Expert Cache hit-rate gating + K=0 fallback probing.
    ThresholdGated = 0,
    // Immediate reaction: full acceptance grows K by 1 (capped at max_k); any
    // rejection shrinks K to clamp(accepted + 1, min_k, max_k).
    ImmediateAcceptedPlusOne = 1,
};

inline constexpr std::uint32_t kAdaptiveSpecInitialKUnset =
    std::numeric_limits<std::uint32_t>::max();

// Unified configuration for adaptive speculative draft depth K across
// qwen4exp (nextn), qwen3next (external draft), and gemma4 (MTP assistant).
struct AdaptiveSpecConfig {
    AdaptiveKMode mode = AdaptiveKMode::ThresholdGated;
    bool enabled = true;
    // Starting draft length. Defaults to max_k when left as kAdaptiveSpecInitialKUnset.
    std::uint32_t initial_k = kAdaptiveSpecInitialKUnset;
    std::uint32_t min_k = 0;
    std::uint32_t max_k = 2;
    double ema_alpha = 0.25;
    // Optional Expert Cache hit-rate thresholds (ignored when cache_hit_rate < 0.0).
    double min_hit_rate_for_k2 = 0.85;
    double min_hit_rate_for_k1 = 0.70;
    // Acceptance thresholds for ThresholdGated mode.
    double min_accept_for_k2 = 0.60;
    double min_accept_for_k1 = 0.40;
    std::uint32_t warmup_steps = 2;
    std::uint32_t probe_interval = 16;
    // When true in ThresholdGated mode, acceptance below min_accept_for_k2 steps K
    // down by 1 per cooldown instead of jumping directly to the threshold target,
    // and acceptance above high_accept_threshold steps K up by 1.
    bool step_by_one = false;
    double high_accept_threshold = 1.01;
    // Optional validation cap on `drafted` passed to observe(); 0 disables check.
    std::uint32_t max_allowed_offered = 0;

    static AdaptiveSpecConfig qwen3next_default() noexcept {
        AdaptiveSpecConfig cfg;
        cfg.mode = AdaptiveKMode::ThresholdGated;
        cfg.enabled = true;
        cfg.initial_k = 4;
        cfg.min_k = 0;
        cfg.max_k = 6;
        cfg.ema_alpha = 0.25;
        cfg.min_accept_for_k2 = 0.35;
        cfg.min_accept_for_k1 = 0.35;
        cfg.high_accept_threshold = 0.65;
        cfg.warmup_steps = 4;
        cfg.probe_interval = 32;
        cfg.step_by_one = true;
        return cfg;
    }

    static AdaptiveSpecConfig dflash2_default() noexcept {
        AdaptiveSpecConfig cfg;
        cfg.mode = AdaptiveKMode::ThresholdGated;
        cfg.enabled = true;
        cfg.initial_k = 3;
        cfg.min_k = 0;
        // Calibrated post-#349/#356 K-sweep: stay tight (K=2..3) on moderate-acceptance
        // coding/reasoning and ramp up to K=5 on high-acceptance repetitive edits.
        cfg.max_k = 5;
        cfg.ema_alpha = 0.25;
        cfg.min_accept_for_k2 = 0.35;
        cfg.min_accept_for_k1 = 0.35;
        cfg.high_accept_threshold = 0.72;
        cfg.warmup_steps = 3;
        cfg.probe_interval = 32;
        cfg.step_by_one = true;
        return cfg;
    }

    static AdaptiveSpecConfig nextn_default() noexcept {
        AdaptiveSpecConfig cfg;
        cfg.mode = AdaptiveKMode::ThresholdGated;
        cfg.enabled = true;
        cfg.initial_k = 3;
        cfg.min_k = 0;
        // Serial nextn MTP drafting peaks at K=2..3 and regresses at K>=4 (#356).
        cfg.max_k = 3;
        cfg.ema_alpha = 0.25;
        cfg.min_accept_for_k2 = 0.35;
        cfg.min_accept_for_k1 = 0.35;
        cfg.high_accept_threshold = 0.65;
        cfg.warmup_steps = 4;
        cfg.probe_interval = 32;
        cfg.step_by_one = true;
        return cfg;
    }

    static AdaptiveSpecConfig gemma4_mtp_default(std::uint32_t tuned_cap,
                                                 std::uint32_t hard_cap) noexcept {
        AdaptiveSpecConfig cfg;
        cfg.mode = AdaptiveKMode::ImmediateAcceptedPlusOne;
        cfg.enabled = true;
        cfg.initial_k = tuned_cap;
        cfg.min_k = 1;
        cfg.max_k = tuned_cap;
        cfg.max_allowed_offered = hard_cap;
        return cfg;
    }
};

// Lightweight, zero-allocation adaptive draft-length controller.
class AdaptiveDraftController {
public:
    explicit AdaptiveDraftController(const AdaptiveSpecConfig& cfg = {});

    std::uint32_t current_k() const noexcept { return current_k_; }
    double rolling_acceptance() const noexcept { return rolling_accept_; }
    std::uint64_t total_steps() const noexcept { return total_steps_; }
    std::uint64_t fallback_rounds() const noexcept { return fallback_rounds_; }
    std::uint64_t total_drafted() const noexcept { return total_drafted_; }
    std::uint64_t total_accepted() const noexcept { return total_accepted_; }
    std::uint64_t k_decreases() const noexcept { return k_decreases_; }
    std::uint64_t k_increases() const noexcept { return k_increases_; }
    const AdaptiveSpecConfig& config() const noexcept { return cfg_; }

    void reset() noexcept;

    // Updates rolling acceptance and optional cache hit-rate policy, returning
    // the draft depth K to use on the next speculative step.
    // Pass cache_hit_rate < 0.0 when no Expert Cache delta is available.
    // Throws std::invalid_argument in ImmediateAcceptedPlusOne mode or when
    // max_allowed_offered is set and accepted/drafted exceed bounds.
    std::uint32_t observe(std::uint32_t drafted,
                          std::uint32_t accepted,
                          double cache_hit_rate = -1.0);

    // Records one non-speculative fallback token while current_k() == 0.
    // Re-enables K=1 probe once probe_interval fallback tokens have elapsed
    // (when cache_hit_rate < 0.0 or >= min_hit_rate_for_k1).
    std::uint32_t observe_fallback_token(double cache_hit_rate = -1.0) noexcept;

private:
    std::uint32_t resolve_initial_k() const noexcept;

    AdaptiveSpecConfig cfg_;
    std::uint32_t current_k_ = 0;
    double rolling_accept_ = 1.0;
    bool has_accept_sample_ = false;
    std::uint64_t total_steps_ = 0;
    std::uint64_t draft_steps_ = 0;
    std::uint64_t fallback_rounds_ = 0;
    std::uint64_t total_drafted_ = 0;
    std::uint64_t total_accepted_ = 0;
    std::uint64_t k_decreases_ = 0;
    std::uint64_t k_increases_ = 0;
    std::uint32_t steps_since_change_ = 0;
    std::uint32_t fallback_tokens_since_probe_ = 0;
};

// Unified observable statistics for one speculative decode run.
struct SpecDecodeStats {
    std::uint64_t steps = 0;              // total steps (draft rounds + fallback steps)
    std::uint64_t draft_rounds = 0;       // rounds that actually drafted (offered > 0)
    std::uint64_t fallback_tokens = 0;    // non-speculative fallback steps
    std::uint64_t drafted = 0;            // total drafted tokens offered
    std::uint64_t accepted = 0;           // total drafted tokens accepted
    std::uint64_t emitted = 0;            // total tokens emitted (accepted + bonus/corrected)
    std::uint64_t bonus_tokens = 0;       // bonus tokens emitted after all K drafts accepted
    std::uint64_t rollbacks = 0;          // rounds requiring rollback
    std::uint64_t tokens_rolled_back = 0; // total rejected draft tokens rolled back
    double draft_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double selector_cpu_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    std::uint32_t final_k = 0;
    // MoE speculative verify telemetry (ticket #397).
    std::uint64_t verify_union_unique = 0;
    std::uint64_t verify_union_steps = 0;
    double expert_cache_hit_rate = -1.0;          // < 0 means unavailable
    double baseline_expert_cache_hit_rate = -1.0; // < 0 means unavailable

    void record_round(std::uint32_t offered,
                      std::uint32_t accepted_in_round,
                      std::uint32_t emitted_in_round,
                      bool is_fallback,
                      std::uint32_t next_k,
                      double round_draft_ms = 0.0,
                      double round_verify_ms = 0.0,
                      double round_rollback_ms = 0.0) noexcept;

    void record_verify_union(std::uint64_t unique_experts) noexcept {
        verify_union_unique += unique_experts;
        ++verify_union_steps;
    }
    double mean_verify_union_unique() const noexcept {
        return verify_union_steps > 0
                   ? static_cast<double>(verify_union_unique) /
                         static_cast<double>(verify_union_steps)
                   : 0.0;
    }
    bool has_expert_cache_hit_rate_delta() const noexcept {
        return expert_cache_hit_rate >= 0.0 && baseline_expert_cache_hit_rate >= 0.0;
    }
    double expert_cache_hit_rate_delta() const noexcept {
        return has_expert_cache_hit_rate_delta()
                   ? (expert_cache_hit_rate - baseline_expert_cache_hit_rate)
                   : 0.0;
    }

    double accept_rate() const noexcept {
        return drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
    }
    double tokens_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(emitted) / static_cast<double>(steps) : 0.0;
    }
    double offered_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(drafted) / static_cast<double>(steps) : 0.0;
    }
    double accepted_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(accepted) / static_cast<double>(steps) : 0.0;
    }
    double mean_draft_ms() const noexcept {
        return draft_rounds > 0 ? draft_ms / static_cast<double>(draft_rounds) : 0.0;
    }
    double mean_draft_gpu_ms() const noexcept {
        return draft_rounds > 0 ? draft_gpu_ms / static_cast<double>(draft_rounds) : 0.0;
    }
    double mean_selector_cpu_ms() const noexcept {
        return draft_rounds > 0 ? selector_cpu_ms / static_cast<double>(draft_rounds) : 0.0;
    }
    double mean_verify_ms() const noexcept {
        return steps > 0 ? verify_ms / static_cast<double>(steps) : 0.0;
    }
    double verify_ms_per_round() const noexcept {
        const std::uint64_t non_fallback = steps - fallback_tokens;
        return non_fallback > 0 ? verify_ms / static_cast<double>(non_fallback) : 0.0;
    }
};

// Pure greedy speculative verify decision (temperature = 0).
struct GreedyVerifyOutcome {
    std::uint32_t accepted = 0;
    std::int32_t bonus_token = 0;
    std::vector<std::int32_t> emitted;
};

// Lazy greedy verification for callers with expensive per-row LM head eval.
// Stops calling `row_argmax_fn(i)` at the first rejected draft token.
template <typename RowArgmaxFn>
GreedyVerifyOutcome verify_greedy_speculative_lazy(
    std::span<const std::int32_t> drafted,
    RowArgmaxFn&& row_argmax_fn) {
    const std::uint32_t K = static_cast<std::uint32_t>(drafted.size());
    GreedyVerifyOutcome out;
    out.emitted.reserve(static_cast<std::size_t>(K) + 1u);
    for (std::uint32_t i = 0; i < K; ++i) {
        const std::int32_t target = row_argmax_fn(i);
        if (target == drafted[i]) {
            out.emitted.push_back(drafted[i]);
            ++out.accepted;
        } else {
            out.bonus_token = target;
            out.emitted.push_back(target);
            return out;
        }
    }
    out.bonus_token = row_argmax_fn(K);
    out.emitted.push_back(out.bonus_token);
    return out;
}

// Greedy verification from precomputed target argmax tokens row_argmax[0..K].
GreedyVerifyOutcome verify_greedy_speculative_tokens(
    std::span<const std::int32_t> drafted,
    std::span<const std::int32_t> row_argmax);

// Greedy verification from flat target logits rows [K+1, vocab_size].
GreedyVerifyOutcome verify_greedy_speculative_logits(
    std::span<const std::int32_t> drafted,
    std::span<const float> batch_logits,
    std::uint32_t vocab_size);

} // namespace m1infer::core
