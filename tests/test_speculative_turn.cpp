#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/speculative_turn.hpp>

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

using namespace m1infer::core;

namespace {

struct SyntheticRound {
    std::vector<std::int32_t> draft_tokens;
    std::uint32_t accepted = 0;
    std::vector<std::int32_t> emitted;
    double draft_ms = 1.0;
    double draft_gpu_ms = 0.0;
    double selector_cpu_ms = 0.0;
    double verify_ms = 2.0;
    double rollback_ms = 0.0;
    std::optional<std::uint64_t> union_unique;
    std::uint64_t cache_hits_delta = 0;
    std::uint64_t cache_misses_delta = 0;
};

struct SyntheticFallback {
    std::int32_t token = 0;
    double verify_ms = 1.5;
    std::uint64_t cache_hits_delta = 0;
    std::uint64_t cache_misses_delta = 0;
};

class SyntheticSpecAdapter final : public SpeculativeTurnAdapter {
public:
    std::uint32_t seq_len = 0;
    std::uint32_t base_seq_len_before_round = 0;
    std::uint32_t draft_calls = 0;
    std::uint32_t verify_calls = 0;
    std::uint32_t fallback_calls = 0;
    std::uint32_t rollback_calls = 0;
    std::vector<std::uint32_t> draft_k_history;
    std::vector<std::uint32_t> rollback_indices;

    bool has_cache = false;
    std::uint64_t cache_hits = 0;
    std::uint64_t cache_misses = 0;

    std::deque<SyntheticRound> rounds;
    std::deque<SyntheticFallback> fallbacks;
    std::vector<std::int32_t> default_target_stream;
    std::size_t target_cursor = 0;

    std::uint32_t current_seq_len() const override { return seq_len; }

    SpecDraftStep draft(std::uint32_t draft_k) override {
        ++draft_calls;
        draft_k_history.push_back(draft_k);
        base_seq_len_before_round = seq_len;
        if (!rounds.empty()) {
            const auto& r = rounds.front();
            SpecDraftStep out;
            const std::size_t n = std::min<std::size_t>(draft_k, r.draft_tokens.size());
            out.tokens.assign(r.draft_tokens.begin(), r.draft_tokens.begin() + static_cast<std::ptrdiff_t>(n));
            out.draft_ms = r.draft_ms;
            out.draft_gpu_ms = r.draft_gpu_ms;
            out.selector_cpu_ms = r.selector_cpu_ms;
            pending_round_ = r;
            rounds.pop_front();
            has_pending_round_ = true;
            return out;
        }
        SpecDraftStep out;
        out.draft_ms = 1.0;
        for (std::uint32_t i = 0; i < draft_k; ++i) {
            out.tokens.push_back(static_cast<std::int32_t>(100 + i));
        }
        has_pending_round_ = false;
        return out;
    }

    SpecVerifyStep verify(std::span<const std::int32_t> drafted) override {
        ++verify_calls;
        SpecVerifyStep out;
        if (has_pending_round_) {
            const auto& r = pending_round_;
            has_pending_round_ = false;
            out.accepted = std::min<std::uint32_t>(r.accepted, static_cast<std::uint32_t>(drafted.size()));
            out.emitted = r.emitted;
            out.verify_ms = r.verify_ms;
            out.rollback_ms = r.rollback_ms;
            out.verify_union_unique = r.union_unique;
            cache_hits += r.cache_hits_delta;
            cache_misses += r.cache_misses_delta;
            seq_len += static_cast<std::uint32_t>(out.emitted.size());
            return out;
        }
        // Default stream fallback: reject everything and emit next target token.
        const std::int32_t tok = target_cursor < default_target_stream.size()
                                     ? default_target_stream[target_cursor++]
                                     : 999;
        out.accepted = 0;
        out.emitted = {tok};
        out.verify_ms = 2.0;
        seq_len += 1u;
        return out;
    }

    SpecFallbackStep fallback_decode() override {
        ++fallback_calls;
        base_seq_len_before_round = seq_len;
        SpecFallbackStep out;
        if (!fallbacks.empty()) {
            const auto fb = fallbacks.front();
            fallbacks.pop_front();
            out.token = fb.token;
            out.verify_ms = fb.verify_ms;
            cache_hits += fb.cache_hits_delta;
            cache_misses += fb.cache_misses_delta;
        } else {
            out.token = target_cursor < default_target_stream.size()
                            ? default_target_stream[target_cursor++]
                            : 777;
            out.verify_ms = 1.5;
        }
        seq_len += 1u;
        return out;
    }

    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        ++rollback_calls;
        rollback_indices.push_back(keep_emitted);
        seq_len = base_seq_len_before_round + keep_emitted;
        return seq_len;
    }

    ExpertCacheSnapshot expert_cache_snapshot() const noexcept override {
        return ExpertCacheSnapshot{cache_hits, cache_misses, has_cache};
    }

private:
    bool has_pending_round_ = false;
    SyntheticRound pending_round_{};
};

struct ScopedEnvVar {
    const char* name;
    std::string old_value;
    bool had_old = false;

    ScopedEnvVar(const char* n, const char* value) : name(n) {
        if (const char* cur = std::getenv(n)) {
            old_value = cur;
            had_old = true;
        }
        if (value) {
            setenv(n, value, 1);
        } else {
            unsetenv(n);
        }
    }
    ~ScopedEnvVar() {
        if (had_old) {
            setenv(name, old_value.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

} // namespace

TEST_CASE("speculative_turn: resolve_spec_config prefers override over family default") {
    const auto family = AdaptiveSpecConfig::qwen3next_default();
    const std::optional<AdaptiveSpecConfig> none;
    const auto defaulted = resolve_spec_config(none, family);
    CHECK(defaulted.initial_k == family.initial_k);
    CHECK(defaulted.max_k == family.max_k);
    CHECK(defaulted.mode == family.mode);

    AdaptiveSpecConfig custom;
    custom.mode = AdaptiveKMode::ImmediateAcceptedPlusOne;
    custom.enabled = false;
    custom.initial_k = 2;
    custom.min_k = 1;
    custom.max_k = 3;
    const auto resolved = resolve_spec_config(custom, family);
    CHECK(resolved.mode == AdaptiveKMode::ImmediateAcceptedPlusOne);
    CHECK_FALSE(resolved.enabled);
    CHECK(resolved.initial_k == 2u);
    CHECK(resolved.min_k == 1u);
    CHECK(resolved.max_k == 3u);
}

TEST_CASE("speculative_turn: resolve_dflash2_runtime_config precedence, clamping, and validation") {
    const auto def = resolve_dflash2_runtime_config({
        .ckpt_max_block_size = 8,
        .runner_max_verify_rows = 8,
        .ckpt_max_top_k = 16,
    });
    CHECK(def.block_size == 8u);
    CHECK(def.top_k == 16u);

    const auto from_entry = resolve_dflash2_runtime_config({
        .entry_block_size = 6u,
        .ckpt_max_block_size = 8,
        .runner_max_verify_rows = 8,
        .entry_top_k = 10u,
        .ckpt_max_top_k = 16,
    });
    CHECK(from_entry.block_size == 6u);
    CHECK(from_entry.top_k == 10u);

    const auto cli_wins = resolve_dflash2_runtime_config({
        .cli_block_size = 4,
        .entry_block_size = 6u,
        .ckpt_max_block_size = 8,
        .runner_max_verify_rows = 8,
        .cli_top_k = 8,
        .entry_top_k = 10u,
        .ckpt_max_top_k = 16,
    });
    CHECK(cli_wins.block_size == 4u);
    CHECK(cli_wins.top_k == 8u);

    const auto clamped = resolve_dflash2_runtime_config({
        .ckpt_max_block_size = 12,
        .runner_max_verify_rows = 8,
        .ckpt_max_top_k = 16,
    });
    CHECK(clamped.block_size == 8u);

    CHECK_THROWS_AS(resolve_dflash2_runtime_config({
                        .cli_block_size = 9,
                        .ckpt_max_block_size = 8,
                        .runner_max_verify_rows = 8,
                        .ckpt_max_top_k = 16,
                    }),
                    std::invalid_argument);
    CHECK_THROWS_AS(resolve_dflash2_runtime_config({
                        .cli_block_size = 9,
                        .ckpt_max_block_size = 12,
                        .runner_max_verify_rows = 8,
                        .ckpt_max_top_k = 16,
                    }),
                    std::invalid_argument);
    CHECK_THROWS_AS(resolve_dflash2_runtime_config({
                        .cli_block_size = 1,
                        .ckpt_max_block_size = 8,
                        .runner_max_verify_rows = 8,
                        .ckpt_max_top_k = 16,
                    }),
                    std::invalid_argument);
    CHECK_THROWS_AS(resolve_dflash2_runtime_config({
                        .ckpt_max_block_size = 8,
                        .runner_max_verify_rows = 8,
                        .cli_top_k = 17,
                        .ckpt_max_top_k = 16,
                    }),
                    std::invalid_argument);
}

TEST_CASE("speculative_turn: compute_expert_cache_hit_rate handles edge cases") {
    CHECK(compute_expert_cache_hit_rate({0, 0, false}, {10, 2, true}) < 0.0);
    CHECK(compute_expert_cache_hit_rate({10, 2, true}, {10, 2, true}) < 0.0);
    CHECK(compute_expert_cache_hit_rate({10, 2, true}, {9, 2, true}) < 0.0);
    CHECK(compute_expert_cache_hit_rate({10, 5, true}, {26, 9, true}) == doctest::Approx(0.8));
}

TEST_CASE("speculative_turn: format_spec_turn_attribution matches info and verbose semantics") {
    SpecDecodeStats s;
    s.record_round(4, 3, 4, false, 4, 2.5, 12.0, 0.2);
    s.draft_gpu_ms = 1.9;
    s.selector_cpu_ms = 0.6;
    s.record_verify_union(51);
    s.expert_cache_hit_rate = 0.9125;
    s.baseline_expert_cache_hit_rate = 0.8625;

    SpecTurnLogOptions opts{"gemma4moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr, true};

    const std::string info = format_spec_turn_attribution(opts, s, false);
    CHECK(info.find("level=info msg=\"gemma4moe-dflash2:") != std::string::npos);
    CHECK(info.find("emitted=4 steps=1 accept=75.0% tok/step=4.00") != std::string::npos);
    CHECK(info.find("final_k=4\"") != std::string::npos);

    SpecTurnLogOptions quiet{"gemma4moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr, false};
    CHECK(format_spec_turn_attribution(quiet, s, false).empty());

    const std::string verbose = format_spec_turn_attribution(opts, s, true);
    CHECK(verbose.find("[gemma4moe-dflash2]") == 0u);
    CHECK(verbose.find("draft_gpu_ms=1.90") != std::string::npos);
    CHECK(verbose.find("selector_cpu_ms=0.60") != std::string::npos);
    CHECK(verbose.find("verify_ms=12.00") != std::string::npos);
    CHECK(verbose.find("mean_union_unique=51.00") != std::string::npos);
    CHECK(verbose.find("accepted_per_step=3.000") != std::string::npos);
    CHECK(verbose.find("expert_cache_hit_rate=0.9125") != std::string::npos);
    CHECK(verbose.find("expert_cache_hit_rate_delta=+0.0500") != std::string::npos);
}

TEST_CASE("speculative_turn: full accept emits all drafts plus bonus token") {
    SyntheticSpecAdapter adapter;
    adapter.seq_len = 10;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {11, 12, 13},
        .accepted = 3,
        .emitted = {11, 12, 13, 14}, // 3 accepted + 1 bonus
        .draft_ms = 2.0,
        .draft_gpu_ms = 1.4,
        .selector_cpu_ms = 0.6,
        .verify_ms = 5.0,
        .union_unique = 42,
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(/*tuned_cap=*/3, /*hard_cap=*/4);
    cfg.gen_cap = 4;
    cfg.log_opts.tag = "test-full";
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    std::uint32_t max_reserved = 0;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };
    cbs.ensure_pages = [&](std::uint32_t req) { max_reserved = std::max(max_reserved, req); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::Length);
    CHECK(emitted == std::vector<std::int32_t>{11, 12, 13, 14});
    CHECK(res.emitted_count == 4u);
    CHECK(res.final_seq_len == 14u);
    CHECK(max_reserved == 14u); // 10 + max_k(3) + 1
    CHECK(res.stats.steps == 1u);
    CHECK(res.stats.draft_rounds == 1u);
    CHECK(res.stats.drafted == 3u);
    CHECK(res.stats.accepted == 3u);
    CHECK(res.stats.bonus_tokens == 1u);
    CHECK(res.stats.rollbacks == 0u);
    CHECK(res.stats.tokens_rolled_back == 0u);
    CHECK(res.stats.draft_gpu_ms == doctest::Approx(1.4));
    CHECK(res.stats.selector_cpu_ms == doctest::Approx(0.6));
    CHECK(res.stats.mean_verify_union_unique() == doctest::Approx(42.0));
}

TEST_CASE("speculative_turn: partial accept tracks rollback counts and shrinks ImmediateAcceptedPlusOne K") {
    SyntheticSpecAdapter adapter;
    adapter.seq_len = 0;
    // Round 1: K=3 drafted, 1 accepted + correction token => next K = clamp(1+1, 1, 3) = 2
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {10, 11, 12},
        .accepted = 1,
        .emitted = {10, 21},
        .draft_ms = 1.0,
        .verify_ms = 3.0,
        .rollback_ms = 0.5,
    });
    // Round 2: K=2 drafted, 2 accepted + bonus => next K = min(3, 2+1) = 3
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {22, 23},
        .accepted = 2,
        .emitted = {22, 23, 24},
        .draft_ms = 1.0,
        .verify_ms = 3.0,
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(/*tuned_cap=*/3, /*hard_cap=*/4);
    cfg.gen_cap = 5;
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::Length);
    CHECK(emitted == std::vector<std::int32_t>{10, 21, 22, 23, 24});
    CHECK(adapter.draft_k_history == std::vector<std::uint32_t>{3u, 2u});
    CHECK(res.stats.steps == 2u);
    CHECK(res.stats.drafted == 5u);
    CHECK(res.stats.accepted == 3u);
    CHECK(res.stats.bonus_tokens == 1u);
    CHECK(res.stats.rollbacks == 1u);
    CHECK(res.stats.tokens_rolled_back == 2u);
    CHECK(res.stats.rollback_ms == doctest::Approx(0.5));
    CHECK(res.stats.final_k == 3u);
}

TEST_CASE("speculative_turn: zero accept drops K to 0, falls back to plain decode, and probes back") {
    SyntheticSpecAdapter adapter;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {10, 11},
        .accepted = 0,
        .emitted = {50},
    });
    adapter.fallbacks.push_back(SyntheticFallback{.token = 51, .verify_ms = 1.0});
    adapter.fallbacks.push_back(SyntheticFallback{.token = 52, .verify_ms = 1.0});
    // After 2 fallback tokens (probe_interval=2), K probes back to 1.
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {53},
        .accepted = 1,
        .emitted = {53, 54},
    });

    AdaptiveSpecConfig adaptive;
    adaptive.mode = AdaptiveKMode::ThresholdGated;
    adaptive.enabled = true;
    adaptive.initial_k = 2;
    adaptive.min_k = 0;
    adaptive.max_k = 2;
    adaptive.warmup_steps = 1;
    adaptive.probe_interval = 2;
    adaptive.min_accept_for_k1 = 0.4;
    adaptive.min_accept_for_k2 = 0.6;

    SpeculativeTurnConfig cfg;
    cfg.adaptive = adaptive;
    cfg.gen_cap = 5;
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::Length);
    CHECK(emitted == std::vector<std::int32_t>{50, 51, 52, 53, 54});
    CHECK(adapter.draft_calls == 2u);
    CHECK(adapter.verify_calls == 2u);
    CHECK(adapter.fallback_calls == 2u);
    CHECK(adapter.draft_k_history == std::vector<std::uint32_t>{2u, 1u});
    CHECK(res.stats.steps == 4u);
    CHECK(res.stats.draft_rounds == 2u);
    CHECK(res.stats.fallback_tokens == 2u);
    CHECK(res.stats.drafted == 3u);
    CHECK(res.stats.accepted == 1u);
    CHECK(res.stats.bonus_tokens == 1u);
    CHECK(res.stats.rollbacks == 1u);
    CHECK(res.stats.tokens_rolled_back == 2u);
}

TEST_CASE("speculative_turn: tracks Expert Cache hit-rate delta and logs verbose attribution") {
    ScopedEnvVar env("M1INFER_MTP_STATS", "1");

    SyntheticSpecAdapter adapter;
    adapter.has_cache = true;
    adapter.cache_hits = 100;
    adapter.cache_misses = 20;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {1, 2},
        .accepted = 2,
        .emitted = {1, 2, 3},
        .cache_hits_delta = 18,
        .cache_misses_delta = 2, // delta hit rate = 0.9000
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(2, 4);
    cfg.gen_cap = 3;
    cfg.baseline_expert_cache_hit_rate = 0.8000;
    cfg.log_opts = SpecTurnLogOptions{"mtp", "M1INFER_MTP_STATS", "M1INFER_STAGE_PROFILE", true};
    cfg.log_attribution = false;

    const auto res = run_speculative_turn(adapter, cfg, {});
    CHECK(res.stats.expert_cache_hit_rate == doctest::Approx(0.9));
    CHECK(res.stats.has_expert_cache_hit_rate_delta());
    CHECK(res.stats.expert_cache_hit_rate_delta() == doctest::Approx(0.1));
    CHECK(res.attribution_line.find("[mtp]") == 0u);
    CHECK(res.attribution_line.find("expert_cache_hit_rate=0.9000") != std::string::npos);
    CHECK(res.attribution_line.find("expert_cache_hit_rate_delta=+0.1000") != std::string::npos);
}

TEST_CASE("speculative_turn: empty draft falls back to single plain decode token") {
    SyntheticSpecAdapter adapter;
    adapter.rounds.push_back(SyntheticRound{.draft_tokens = {}});
    adapter.fallbacks.push_back(SyntheticFallback{.token = 42, .verify_ms = 2.5});

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(2, 4);
    cfg.gen_cap = 1;
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(emitted == std::vector<std::int32_t>{42});
    CHECK(adapter.verify_calls == 0u);
    CHECK(adapter.fallback_calls == 1u);
    CHECK(res.stats.fallback_tokens == 1u);
    CHECK(res.stats.draft_rounds == 0u);
}

TEST_CASE("speculative_turn: mid-round stop token rolls back to exact index") {
    SyntheticSpecAdapter adapter;
    adapter.seq_len = 8;
    const std::int32_t stop_tok = 99;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {10, stop_tok, 12},
        .accepted = 3,
        .emitted = {10, stop_tok, 12, 13},
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(3, 4);
    cfg.gen_cap = 16;
    cfg.stop_tokens = {stop_tok};
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::StopToken);
    CHECK(emitted == std::vector<std::int32_t>{10});
    CHECK(adapter.rollback_calls == 1u);
    CHECK(adapter.rollback_indices == std::vector<std::uint32_t>{1u});
    CHECK(res.final_seq_len == 9u);
}

TEST_CASE("speculative_turn: reasoning-close budget cut rolls back to exact index") {
    SyntheticSpecAdapter adapter;
    adapter.seq_len = 5;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {30, 31, 32},
        .accepted = 3,
        .emitted = {30, 31, 32, 33},
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(3, 4);
    cfg.gen_cap = 16;
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };
    cbs.should_inject_reasoning_close = [&]() { return emitted.size() == 2u; };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::BudgetCut);
    CHECK(emitted == std::vector<std::int32_t>{30, 31});
    CHECK(adapter.rollback_calls == 1u);
    CHECK(adapter.rollback_indices == std::vector<std::uint32_t>{1u});
    CHECK(res.final_seq_len == 6u);
}

TEST_CASE("speculative_turn: abort stops loop cleanly after current round") {
    SyntheticSpecAdapter adapter;
    adapter.seq_len = 10;
    adapter.rounds.push_back(SyntheticRound{
        .draft_tokens = {20, 21},
        .accepted = 2,
        .emitted = {20, 21},
    });

    SpeculativeTurnConfig cfg;
    cfg.adaptive = AdaptiveSpecConfig::gemma4_mtp_default(2, 4);
    cfg.gen_cap = 16;
    cfg.max_draft_k = 4;
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    std::uint32_t reserved = 0;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };
    cbs.ensure_pages = [&](std::uint32_t req) { reserved = req; };
    cbs.should_abort = [&]() { return adapter.verify_calls >= 1u; };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::Aborted);
    CHECK(reserved == 15u); // 10 + max_draft_k(4) + 1
    CHECK(emitted == std::vector<std::int32_t>{20, 21});
    CHECK(res.final_seq_len == 12u);
}

namespace {

class SyntheticRoundAdapter final : public SpeculativeRoundAdapter {
public:
    std::uint32_t seq_len = 0;
    std::uint32_t base_seq_len_before_round = 0;
    std::uint32_t rollback_calls = 0;
    std::vector<std::uint32_t> rollback_indices;
    std::uint32_t last_max_new_tokens = 0;
    bool has_cache = false;
    std::uint64_t cache_hits = 0;
    std::uint64_t cache_misses = 0;
    SpecDecodeStats spec_stats{};

    struct Round {
        std::vector<std::int32_t> emitted;
        std::uint32_t offered = 0;
        std::uint32_t accepted = 0;
        double draft_ms = 1.0;
        double verify_ms = 2.0;
        std::optional<std::uint64_t> union_unique;
        std::uint64_t cache_hits_delta = 0;
        std::uint64_t cache_misses_delta = 0;
    };
    std::deque<Round> rounds;

    std::uint32_t current_seq_len() const override { return seq_len; }

    std::vector<std::int32_t> step_round(std::uint32_t max_new_tokens) override {
        last_max_new_tokens = max_new_tokens;
        base_seq_len_before_round = seq_len;
        if (rounds.empty()) return {};
        const Round r = std::move(rounds.front());
        rounds.pop_front();
        spec_stats.record_round(r.offered, r.accepted,
                                static_cast<std::uint32_t>(r.emitted.size()),
                                /*is_fallback=*/false, r.offered, r.draft_ms, r.verify_ms, 0.0);
        if (r.union_unique.has_value()) {
            spec_stats.record_verify_union(*r.union_unique);
        }
        cache_hits += r.cache_hits_delta;
        cache_misses += r.cache_misses_delta;
        seq_len += static_cast<std::uint32_t>(r.emitted.size());
        return r.emitted;
    }

    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        ++rollback_calls;
        rollback_indices.push_back(keep_emitted);
        seq_len = base_seq_len_before_round + keep_emitted;
        return seq_len;
    }

    SpecDecodeStats stats() const override { return spec_stats; }

    ExpertCacheSnapshot expert_cache_snapshot() const noexcept override {
        return ExpertCacheSnapshot{cache_hits, cache_misses, has_cache};
    }
};

} // namespace

TEST_CASE("speculative_turn: round adapter tracks stats, cache delta, and verbose attribution") {
    ScopedEnvVar env("M1INFER_STAGE_PROFILE", "1");

    SyntheticRoundAdapter adapter;
    adapter.seq_len = 12;
    adapter.has_cache = true;
    adapter.cache_hits = 50;
    adapter.cache_misses = 10;
    adapter.rounds.push_back({
        .emitted = {10, 11, 12},
        .offered = 2,
        .accepted = 2,
        .draft_ms = 1.5,
        .verify_ms = 4.0,
        .union_unique = 37,
        .cache_hits_delta = 18,
        .cache_misses_delta = 2, // delta hit rate = 0.9000
    });

    SpeculativeTurnConfig cfg;
    cfg.gen_cap = 3;
    cfg.max_draft_k = 3;
    cfg.baseline_expert_cache_hit_rate = 0.8500;
    cfg.log_opts = SpecTurnLogOptions{"gemma4moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr, false};
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    std::uint32_t max_reserved = 0;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };
    cbs.ensure_pages = [&](std::uint32_t req) { max_reserved = std::max(max_reserved, req); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::Length);
    CHECK(emitted == std::vector<std::int32_t>{10, 11, 12});
    CHECK(res.emitted_count == 3u);
    CHECK(res.final_seq_len == 15u);
    CHECK(max_reserved == 16u); // 12 + max_draft_k(3) + 1
    CHECK(res.stats.draft_ms == doctest::Approx(1.5));
    CHECK(res.stats.verify_ms == doctest::Approx(4.0));
    CHECK(res.stats.mean_verify_union_unique() == doctest::Approx(37.0));
    CHECK(res.stats.expert_cache_hit_rate == doctest::Approx(0.9));
    CHECK(res.stats.expert_cache_hit_rate_delta() == doctest::Approx(0.05));
    CHECK(res.attribution_line.find("[gemma4moe-dflash2]") == 0u);
    CHECK(res.attribution_line.find("mean_union_unique=37.00") != std::string::npos);
    CHECK(res.attribution_line.find("expert_cache_hit_rate_delta=+0.0500") != std::string::npos);
}

TEST_CASE("speculative_turn: round adapter rolls back mid-round stop token to exact index") {
    SyntheticRoundAdapter adapter;
    adapter.seq_len = 8;
    adapter.rounds.push_back({
        .emitted = {1, 99, 3},
        .offered = 2,
        .accepted = 2,
    });

    SpeculativeTurnConfig cfg;
    cfg.gen_cap = 16;
    cfg.stop_tokens = {99};
    cfg.log_attribution = false;

    std::vector<std::int32_t> emitted;
    SpeculativeTurnCallbacks cbs;
    cbs.emit_token = [&](std::int32_t tok) { emitted.push_back(tok); };

    const auto res = run_speculative_turn(adapter, cfg, cbs);
    CHECK(res.stop == SpeculativeTurnStop::StopToken);
    CHECK(emitted == std::vector<std::int32_t>{1});
    CHECK(adapter.rollback_calls == 1u);
    CHECK(adapter.rollback_indices == std::vector<std::uint32_t>{1u});
    CHECK(res.final_seq_len == 9u);
}

TEST_CASE("speculative_turn: round adapter preserves speculator hit rate without snapshot") {
    SyntheticRoundAdapter adapter;
    adapter.has_cache = false;
    adapter.spec_stats.expert_cache_hit_rate = 0.725;
    adapter.rounds.push_back({.emitted = {7}, .offered = 1, .accepted = 0});

    SpeculativeTurnConfig cfg;
    cfg.gen_cap = 1;
    cfg.log_attribution = false;

    const auto res = run_speculative_turn(adapter, cfg, {});
    CHECK(res.stats.expert_cache_hit_rate == doctest::Approx(0.725));
}
