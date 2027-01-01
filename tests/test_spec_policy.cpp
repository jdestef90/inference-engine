#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/spec_policy.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

using m1infer::core::AdaptiveDraftController;
using m1infer::core::AdaptiveKMode;
using m1infer::core::AdaptiveSpecConfig;
using m1infer::core::SpecDecodeStats;
using m1infer::core::spec_argmax;
using m1infer::core::verify_greedy_speculative_lazy;
using m1infer::core::verify_greedy_speculative_logits;
using m1infer::core::verify_greedy_speculative_tokens;

TEST_CASE("spec_argmax returns first maximum and handles empty input") {
    CHECK(spec_argmax({}) == 0);
    const std::vector<float> single = {-42.0f};
    CHECK(spec_argmax(single) == 0);
    const std::vector<float> vals = {1.0f, 3.5f, 3.5f, -2.0f, 2.0f};
    CHECK(spec_argmax(vals) == 1);
    const std::vector<float> neg = {-5.0f, -1.0f, -3.0f};
    CHECK(spec_argmax(neg) == 1);
}

TEST_CASE("AdaptiveDraftController threshold-gated mode with cache-hit gating and K=0 probing") {
    AdaptiveSpecConfig cfg;
    cfg.max_k = 2;
    cfg.min_hit_rate_for_k2 = 0.85;
    cfg.min_hit_rate_for_k1 = 0.70;
    cfg.min_accept_for_k2 = 0.60;
    cfg.min_accept_for_k1 = 0.40;
    cfg.warmup_steps = 2;
    cfg.probe_interval = 3;
    cfg.ema_alpha = 0.5;

    AdaptiveDraftController ctrl(cfg);
    CHECK(ctrl.current_k() == 2);

    // High hit rate + high acceptance holds at K=2.
    CHECK(ctrl.observe(2, 2, 0.92) == 2);
    CHECK(ctrl.observe(2, 2, 0.90) == 2);

    // Cache hit rate drop steps down immediately.
    CHECK(ctrl.observe(2, 2, 0.80) == 1);
    CHECK(ctrl.observe(1, 1, 0.65) == 0);
    CHECK(ctrl.k_decreases() == 2);

    // Probe stays suppressed while cache hit rate is below min_hit_rate_for_k1.
    CHECK(ctrl.observe(0, 0, 0.60) == 0);
    CHECK(ctrl.observe(0, 0, 0.60) == 0);
    CHECK(ctrl.observe(0, 0, 0.60) == 0);
    CHECK(ctrl.observe_fallback_token(0.60) == 0);

    // Good cache hit rate (or <0.0 disabled) allows K=0 -> 1 -> 2 probing.
    CHECK(ctrl.observe(0, 0, 0.95) == 0);
    CHECK(ctrl.observe(0, 0, 0.95) == 0);
    CHECK(ctrl.observe(0, 0, 0.95) == 1);
    CHECK(ctrl.observe(1, 1, -1.0) == 1);
    CHECK(ctrl.observe(1, 1, -1.0) == 1);
    CHECK(ctrl.observe(1, 1, -1.0) == 2);
    CHECK(ctrl.k_increases() == 2);

    // Acceptance drop steps down to K=1 then K=0 after warmup.
    ctrl.reset();
    CHECK(ctrl.current_k() == 2);
    CHECK(ctrl.total_steps() == 0);
    CHECK(ctrl.k_decreases() == 0);
    CHECK(ctrl.k_increases() == 0);
    CHECK(ctrl.observe(2, 1, -1.0) == 2); // warmup step 1 (ema=0.5)
    CHECK(ctrl.observe(2, 1, -1.0) == 1); // warmup step 2 (ema=0.5 < 0.60)
    CHECK(ctrl.observe(1, 0, -1.0) == 0); // ema=0.25 < 0.40 -> K=0
}

TEST_CASE("AdaptiveDraftController step-by-one mode with K=0 fallback token probing") {
    AdaptiveSpecConfig cfg = AdaptiveSpecConfig::qwen3next_default();
    cfg.initial_k = 3;
    cfg.max_k = 5;
    cfg.ema_alpha = 0.5;
    cfg.warmup_steps = 2;
    cfg.probe_interval = 4;

    AdaptiveDraftController ctrl(cfg);
    CHECK(ctrl.current_k() == 3);

    // Repeated 0% acceptance drives K: 3 -> 2 -> 1 -> 0.
    for (int i = 0; i < 6; ++i) {
        ctrl.observe(ctrl.current_k() > 0 ? ctrl.current_k() : 1, 0);
    }
    CHECK(ctrl.current_k() == 0);
    CHECK(ctrl.k_decreases() == 3);

    // Fallback tokens re-probe K=1 after probe_interval.
    for (int i = 0; i < 3; ++i) {
        CHECK(ctrl.observe_fallback_token() == 0);
    }
    CHECK(ctrl.observe_fallback_token() == 1);
    CHECK(ctrl.fallback_rounds() == 4);

    // High acceptance climbs back up to max_k.
    for (int i = 0; i < 12; ++i) {
        ctrl.observe(ctrl.current_k(), ctrl.current_k());
    }
    CHECK(ctrl.current_k() == 5);
    CHECK(ctrl.k_increases() > 0);

    // Disabled keeps initial_k fixed.
    cfg.enabled = false;
    AdaptiveDraftController fixed(cfg);
    for (int i = 0; i < 8; ++i) {
        fixed.observe(3, 0);
    }
    CHECK(fixed.current_k() == 3);
}

TEST_CASE("AdaptiveDraftController immediate accepted+1 mode validates bounds") {
    AdaptiveSpecConfig cfg = AdaptiveSpecConfig::gemma4_mtp_default(3, 4);
    CHECK(cfg.mode == AdaptiveKMode::ImmediateAcceptedPlusOne);
    AdaptiveDraftController ctrl(cfg);
    CHECK(ctrl.current_k() == 3);

    CHECK(ctrl.observe(4, 4) == 3); // capped at tuned max_k
    CHECK(ctrl.observe(4, 1) == 2); // accepted + 1
    CHECK(ctrl.observe(2, 0) == 1); // floored at min_k = 1
    CHECK(ctrl.observe(1, 1) == 2);
    CHECK(ctrl.observe(2, 2) == 3);
    CHECK_THROWS_AS(ctrl.observe(4, 5), std::invalid_argument);
    CHECK_THROWS_AS(ctrl.observe(5, 0), std::invalid_argument);
}

TEST_CASE("verify_greedy_speculative helpers handle full, partial, zero, K=0, and lazy exit") {
    constexpr std::uint32_t V = 6;
    auto make_row = [&](std::uint32_t winner) {
        std::vector<float> row(V, -1.0f);
        row[winner] = 5.0f;
        return row;
    };
    auto concat_rows = [](std::initializer_list<std::vector<float>> rows) {
        std::vector<float> out;
        for (const auto& r : rows) out.insert(out.end(), r.begin(), r.end());
        return out;
    };

    const std::int32_t drafted[2] = {2, 4};

    // Full accept + bonus token.
    {
        const auto logits = concat_rows({make_row(2), make_row(4), make_row(5)});
        const auto res = verify_greedy_speculative_logits(drafted, logits, V);
        CHECK(res.accepted == 2);
        CHECK(res.bonus_token == 5);
        CHECK(res.emitted == std::vector<std::int32_t>{2, 4, 5});

        const std::int32_t argmaxes[3] = {2, 4, 5};
        const auto tok_res = verify_greedy_speculative_tokens(drafted, argmaxes);
        CHECK(tok_res.accepted == 2);
        CHECK(tok_res.bonus_token == 5);
        CHECK(tok_res.emitted == res.emitted);
    }

    // Partial accept + lazy early exit on rejection.
    {
        std::uint32_t calls = 0;
        const std::int32_t argmaxes[3] = {2, 1, 5};
        const auto res = verify_greedy_speculative_lazy(drafted, [&](std::uint32_t row) {
            ++calls;
            return argmaxes[row];
        });
        CHECK(calls == 2);
        CHECK(res.accepted == 1);
        CHECK(res.bonus_token == 1);
        CHECK(res.emitted == std::vector<std::int32_t>{2, 1});
    }

    // K=0.
    {
        const auto res = verify_greedy_speculative_logits({}, make_row(4), V);
        CHECK(res.accepted == 0);
        CHECK(res.bonus_token == 4);
        CHECK(res.emitted == std::vector<std::int32_t>{4});
    }

    // Bounds checks.
    CHECK_THROWS_AS(verify_greedy_speculative_logits(drafted, make_row(0), V),
                    std::invalid_argument);
    CHECK_THROWS_AS(verify_greedy_speculative_logits({}, make_row(0), 0),
                    std::invalid_argument);
    const std::int32_t short_argmax[2] = {2, 4};
    CHECK_THROWS_AS(verify_greedy_speculative_tokens(drafted, short_argmax),
                    std::invalid_argument);
}

TEST_CASE("SpecDecodeStats records draft, rollback, fallback, and zero-safe rates") {
    SpecDecodeStats stats;
    CHECK(stats.accept_rate() == 0.0);
    CHECK(stats.tokens_per_step() == 0.0);
    CHECK(stats.offered_per_step() == 0.0);
    CHECK(stats.accepted_per_step() == 0.0);
    CHECK(stats.mean_draft_ms() == 0.0);
    CHECK(stats.mean_verify_ms() == 0.0);
    CHECK(stats.verify_ms_per_round() == 0.0);

    // Round 1: K=2, both accepted (emits 3 including bonus).
    stats.record_round(2, 2, 3, /*is_fallback=*/false, /*next_k=*/2, 1.0, 2.0, 0.0);
    // Round 2: K=2, 1 accepted (emits 2, 1 rolled back).
    stats.record_round(2, 1, 2, /*is_fallback=*/false, /*next_k=*/1, 1.5, 2.5, 0.5);
    // Round 3: K=0 fallback (emits 1).
    stats.record_round(0, 0, 1, /*is_fallback=*/true, /*next_k=*/0, 0.0, 0.8, 0.0);

    CHECK(stats.steps == 3);
    CHECK(stats.draft_rounds == 2);
    CHECK(stats.fallback_tokens == 1);
    CHECK(stats.drafted == 4);
    CHECK(stats.accepted == 3);
    CHECK(stats.emitted == 6);
    CHECK(stats.bonus_tokens == 1);
    CHECK(stats.rollbacks == 1);
    CHECK(stats.tokens_rolled_back == 1);
    CHECK(stats.final_k == 0);
    CHECK(stats.accept_rate() == doctest::Approx(0.75));
    CHECK(stats.tokens_per_step() == doctest::Approx(2.0));
    CHECK(stats.offered_per_step() == doctest::Approx(4.0 / 3.0));
    CHECK(stats.accepted_per_step() == doctest::Approx(1.0));
    CHECK(stats.mean_draft_ms() == doctest::Approx(1.25));
    CHECK(stats.mean_verify_ms() == doctest::Approx(5.3 / 3.0));
    CHECK(stats.verify_ms_per_round() == doctest::Approx(2.65));
}

TEST_CASE("SpecDecodeStats tracks expert-union unique count and Expert Cache hit-rate delta") {
    SpecDecodeStats stats;
    CHECK(stats.mean_verify_union_unique() == 0.0);
    CHECK_FALSE(stats.has_expert_cache_hit_rate_delta());
    CHECK(stats.expert_cache_hit_rate_delta() == 0.0);

    stats.record_verify_union(420);
    stats.record_verify_union(480);
    CHECK(stats.verify_union_steps == 2);
    CHECK(stats.verify_union_unique == 900);
    CHECK(stats.mean_verify_union_unique() == doctest::Approx(450.0));

    stats.expert_cache_hit_rate = 0.82;
    CHECK_FALSE(stats.has_expert_cache_hit_rate_delta());
    stats.baseline_expert_cache_hit_rate = 0.90;
    CHECK(stats.has_expert_cache_hit_rate_delta());
    CHECK(stats.expert_cache_hit_rate_delta() == doctest::Approx(-0.08));
}
