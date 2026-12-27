#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/memory_ledger.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

using namespace m1infer::core;

namespace {

class MockDraftBackend final : public DFlash2DraftBackend {
public:
    explicit MockDraftBackend(std::uint32_t max_k = 5) : max_k_(max_k) {}

    std::uint32_t max_draft_tokens() const noexcept override { return max_k_; }

    std::vector<std::int32_t> draft_block(std::int32_t /*anchor_token*/,
                                          std::uint32_t /*anchor_pos*/,
                                          std::uint32_t draft_k) override {
        ++draft_calls;
        last_draft_k = draft_k;
        if (draft_delay.count() > 0) {
            std::this_thread::sleep_for(draft_delay);
        }
        std::vector<std::int32_t> out;
        for (std::uint32_t i = 0; i < draft_k && i < next_drafts.size(); ++i) {
            out.push_back(next_drafts[i]);
        }
        return out;
    }

    void reset() noexcept override { ++reset_calls; }

    std::uint32_t max_k_ = 5;
    std::vector<std::int32_t> next_drafts;
    std::uint64_t draft_calls = 0;
    std::uint64_t reset_calls = 0;
    std::uint32_t last_draft_k = 0;
    std::chrono::microseconds draft_delay{0};
};

class MockTargetBackend final : public DFlash2TargetBackend {
public:
    explicit MockTargetBackend(std::vector<std::int32_t> oracle_stream)
        : oracle_(std::move(oracle_stream)) {}

    std::uint32_t current_seq_len() const noexcept override { return seq_len; }

    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override {
        ++verify_calls;
        if (verify_delay.count() > 0) {
            std::this_thread::sleep_for(verify_delay);
        }
        last_batch.assign(tokens.begin(), tokens.end());
        last_start_pos = start_pos;
        seq_len = start_pos + static_cast<std::uint32_t>(tokens.size());
    }

    std::int32_t greedy_at_row(std::uint32_t row) override {
        const std::size_t idx = static_cast<std::size_t>(last_start_pos + row);
        if (idx < oracle_.size()) {
            return oracle_[idx];
        }
        return 999;
    }

    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens) override {
        last_admitted = accepted_tokens;
        return accepted_tokens;
    }

    void rollback_replay_to(std::uint32_t accepted_tokens) override {
        ++rollback_calls;
        if (rollback_delay.count() > 0) {
            std::this_thread::sleep_for(rollback_delay);
        }
        last_rollback_accepted = accepted_tokens;
        seq_len = last_start_pos + accepted_tokens;
    }

    void commit_replay() override { ++commit_calls; }

    std::int32_t decode_greedy_single(std::int32_t /*token*/, std::uint32_t pos) override {
        ++fallback_calls;
        if (verify_delay.count() > 0) {
            std::this_thread::sleep_for(verify_delay);
        }
        seq_len = pos + 1u;
        return pos < oracle_.size() ? oracle_[pos] : 999;
    }

    std::vector<std::int32_t> oracle_;
    std::uint32_t seq_len = 0;
    std::uint32_t last_start_pos = 0;
    std::vector<std::int32_t> last_batch;
    std::uint32_t last_admitted = 0;
    std::uint32_t last_rollback_accepted = 0;
    std::uint64_t verify_calls = 0;
    std::uint64_t rollback_calls = 0;
    std::uint64_t commit_calls = 0;
    std::uint64_t fallback_calls = 0;
    std::chrono::microseconds verify_delay{0};
    std::chrono::microseconds rollback_delay{0};
};

} // namespace

TEST_CASE("DFlash2Speculator defaults to max_k = 5 (M <= 6)") {
    const auto cfg = AdaptiveSpecConfig::dflash2_default();
    CHECK(cfg.enabled);
    CHECK(cfg.mode == AdaptiveKMode::ThresholdGated);
    CHECK(cfg.initial_k == 5);
    CHECK(cfg.min_k == 0);
    CHECK(cfg.max_k == 5);
    CHECK(DFlash2Speculator::default_suffix_config().max_k == 5);
}

TEST_CASE("DFlash2Speculator suffix hit skips DFlash 2 draft call") {
    // Prefix repeats [10, 20, 30] -> continuation [40, 50, 60, 70].
    std::vector<std::int32_t> prefix = {10, 20, 30, 40, 50, 60, 70, 10, 20};
    std::int32_t pending = 30;
    // Oracle matches the repeated continuation [40, 50, 60, 70], then 80.
    std::vector<std::int32_t> oracle(prefix.size() + 6, 0);
    oracle[prefix.size() + 0] = 40;
    oracle[prefix.size() + 1] = 50;
    oracle[prefix.size() + 2] = 60;
    oracle[prefix.size() + 3] = 70;
    oracle[prefix.size() + 4] = 80;

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(5);
    draft.next_drafts = {1, 2, 3, 4, 5}; // Should never be called.

    DFlash2Speculator spec(target, draft);
    spec.reset(prefix, pending);

    const auto r = spec.step(10);
    CHECK(r.used_suffix);
    CHECK_FALSE(r.used_dflash2);
    CHECK_FALSE(r.used_fallback);
    CHECK(draft.draft_calls == 0);
    CHECK(spec.suffix_hit_rounds() == 1);
    CHECK(spec.dflash2_rounds() == 0);
    CHECK(target.verify_calls == 1);
    CHECK(r.emitted.size() >= 4);
    CHECK(r.emitted[0] == 40);
    CHECK(r.emitted[1] == 50);
    CHECK(r.emitted[2] == 60);
    CHECK(r.emitted[3] == 70);
}

TEST_CASE("DFlash2Speculator suffix miss invokes DFlash 2 draft and handles partial accept") {
    std::vector<std::int32_t> prefix = {1, 2, 3, 4};
    std::int32_t pending = 5;
    std::vector<std::int32_t> oracle(prefix.size() + 8, 99);
    // Accept first 2 drafts (100, 101), reject 3rd (oracle says 200 vs draft 102).
    oracle[prefix.size() + 0] = 100;
    oracle[prefix.size() + 1] = 101;
    oracle[prefix.size() + 2] = 200;

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(5);
    draft.next_drafts = {100, 101, 102, 103, 104};

    DFlash2Speculator spec(target, draft);
    spec.reset(prefix, pending);

    const auto r = spec.step(10);
    CHECK_FALSE(r.used_suffix);
    CHECK(r.used_dflash2);
    CHECK_FALSE(r.used_fallback);
    CHECK(r.rolled_back);
    CHECK(draft.draft_calls == 1);
    CHECK(draft.last_draft_k == 5);
    CHECK(target.last_batch.size() == 6); // M = K + 1 = 6
    CHECK(r.drafted == 5);
    CHECK(r.accepted == 2);
    CHECK(r.emitted == std::vector<std::int32_t>{100, 101, 200});
    CHECK(target.last_admitted == 3); // anchor + 2 accepted drafts
    CHECK(target.rollback_calls == 1);
    CHECK(target.last_rollback_accepted == 3);
    CHECK(target.seq_len == prefix.size() + 3);
    CHECK(spec.position() == prefix.size() + 3);
    CHECK(spec.pending_token() == 200);
}

TEST_CASE("DFlash2Speculator drops to K=0 and falls back to M=1 decode without calling draft") {
    std::vector<std::int32_t> prefix = {1, 2, 3};
    std::int32_t pending = 4;
    std::vector<std::int32_t> oracle(64, 500);

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(5);
    draft.next_drafts = {10, 11, 12, 13, 14}; // Always rejected (oracle is 500).

    AdaptiveSpecConfig acfg = AdaptiveSpecConfig::dflash2_default();
    acfg.initial_k = 1;
    acfg.max_k = 1;
    acfg.min_k = 0;
    acfg.warmup_steps = 1;
    acfg.ema_alpha = 1.0;
    acfg.min_accept_for_k1 = 0.5;
    acfg.probe_interval = 100;

    DFlash2Speculator spec(target, draft, acfg);
    spec.reset(prefix, pending);

    // Round 1: K=1, rejected -> controller drops K to 0.
    const auto r1 = spec.step(10);
    CHECK(r1.used_dflash2);
    CHECK(r1.accepted == 0);
    CHECK(spec.adaptive_k().current_k() == 0);
    CHECK(draft.draft_calls == 1);

    // Round 2: K=0 -> M=1 fallback, DFlash 2 draft must NOT be invoked.
    const auto r2 = spec.step(10);
    CHECK(r2.used_fallback);
    CHECK_FALSE(r2.used_dflash2);
    CHECK_FALSE(r2.used_suffix);
    CHECK(r2.emitted == std::vector<std::int32_t>{500});
    CHECK(draft.draft_calls == 1);
    CHECK(target.fallback_calls == 1);
    CHECK(spec.fallback_rounds() == 1);
}

TEST_CASE("DFlash2Speculator telemetry accumulates timing and acceptance across full-accept, partial-accept, and K=0 fallback rounds") {
    std::vector<std::int32_t> prefix = {1, 2, 3, 4};
    std::int32_t pending = 5;
    std::vector<std::int32_t> oracle(20, -1);
    // Round 1 (pos 4): full accept of 5 drafts + bonus 15.
    oracle[4] = 10;
    oracle[5] = 11;
    oracle[6] = 12;
    oracle[7] = 13;
    oracle[8] = 14;
    oracle[9] = 15;
    // Round 2 (pos 10): partial accept of 2 drafts, then corrected token 300.
    oracle[10] = 20;
    oracle[11] = 21;
    oracle[12] = 300;
    // Round 3 (pos 13): K=0 fallback emits 400.
    oracle[13] = 400;

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    target.verify_delay = std::chrono::microseconds(150);
    target.rollback_delay = std::chrono::microseconds(100);
    MockDraftBackend draft(5);
    draft.draft_delay = std::chrono::microseconds(200);
    draft.next_drafts = {10, 11, 12, 13, 14};

    AdaptiveSpecConfig acfg = AdaptiveSpecConfig::dflash2_default();
    acfg.ema_alpha = 1.0;
    acfg.warmup_steps = 1;
    acfg.step_by_one = false;
    acfg.min_accept_for_k2 = 0.6;
    acfg.min_accept_for_k1 = 0.5;
    acfg.probe_interval = 1000;
    SuffixDrafterConfig scfg = DFlash2Speculator::default_suffix_config();
    scfg.max_k = 0; // isolate DFlash 2 rounds from suffix hits

    DFlash2Speculator spec(target, draft, acfg, scfg);
    spec.reset(prefix, pending);

    const auto& tel = spec.telemetry();
    CHECK(tel.rounds == 0);
    CHECK(tel.drafted_tokens == 0);
    CHECK(tel.accepted_tokens == 0);
    CHECK(tel.emitted_tokens == 0);
    CHECK(tel.acceptance_rate() == 0.0);
    CHECK(tel.tokens_per_round() == 0.0);

    // Round 1: full acceptance (5/5 drafted + 1 bonus).
    const auto r1 = spec.step(10);
    CHECK(r1.used_dflash2);
    CHECK(r1.drafted == 5);
    CHECK(r1.accepted == 5);
    CHECK(r1.emitted == std::vector<std::int32_t>{10, 11, 12, 13, 14, 15});
    CHECK_FALSE(r1.rolled_back);
    CHECK(tel.rounds == 1);
    CHECK(tel.drafted_tokens == 5);
    CHECK(tel.accepted_tokens == 5);
    CHECK(tel.emitted_tokens == 6);
    CHECK(tel.rollback_ms == 0.0);

    // Round 2: partial acceptance (2/5 drafted) with ReplaySSM rollback.
    draft.next_drafts = {20, 21, 22, 23, 24};
    const auto r2 = spec.step(10);
    CHECK(r2.used_dflash2);
    CHECK(r2.drafted == 5);
    CHECK(r2.accepted == 2);
    CHECK(r2.emitted == std::vector<std::int32_t>{20, 21, 300});
    CHECK(r2.rolled_back);
    CHECK(spec.adaptive_k().current_k() == 0);

    // Round 3: K=0 fallback (no draft call).
    const auto r3 = spec.step(10);
    CHECK(r3.used_fallback);
    CHECK(r3.k_used == 0);
    CHECK(r3.drafted == 0);
    CHECK(r3.accepted == 0);
    CHECK(r3.emitted == std::vector<std::int32_t>{400});
    CHECK(draft.draft_calls == 2);
    CHECK(target.fallback_calls == 1);

    CHECK(tel.rounds == 3);
    CHECK(tel.fallback_rounds == 1);
    CHECK(tel.rollbacks == 1);
    CHECK(tel.drafted_tokens == 10);
    CHECK(tel.accepted_tokens == 7);
    CHECK(tel.emitted_tokens == 10);
    CHECK(tel.acceptance_rate() == doctest::Approx(0.7));
    CHECK(tel.tokens_per_round() == doctest::Approx(10.0 / 3.0));
    CHECK(std::isfinite(tel.draft_ms));
    CHECK(std::isfinite(tel.verify_ms));
    CHECK(std::isfinite(tel.rollback_ms));
    CHECK(tel.draft_ms > 0.0);
    CHECK(tel.verify_ms > 0.0);
    CHECK(tel.rollback_ms > 0.0);
    CHECK(spec.stats().steps == 3);
    CHECK(spec.stats().drafted == 10);
    CHECK(spec.stats().accepted == 7);
    CHECK(spec.stats().emitted == 10);

    // reset() clears telemetry for the next turn.
    spec.reset(prefix, pending);
    CHECK(tel.rounds == 0);
    CHECK(tel.drafted_tokens == 0);
    CHECK(tel.accepted_tokens == 0);
    CHECK(tel.emitted_tokens == 0);
    CHECK(tel.draft_ms == 0.0);
    CHECK(tel.verify_ms == 0.0);
    CHECK(tel.rollback_ms == 0.0);
    CHECK(tel.acceptance_rate() == 0.0);
    CHECK(tel.tokens_per_round() == 0.0);
}

TEST_CASE("DFlash2Speculator rollback_emitted_tail resets draft and trims replay & suffix cleanly") {
    std::vector<std::int32_t> prefix = {1, 2, 3, 4};
    std::int32_t pending = 5;
    std::vector<std::int32_t> oracle(prefix.size() + 10, 0);
    oracle[prefix.size() + 0] = 10;
    oracle[prefix.size() + 1] = 20;
    oracle[prefix.size() + 2] = 30;
    oracle[prefix.size() + 3] = 40;
    oracle[prefix.size() + 4] = 50;

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(4);
    draft.next_drafts = {10, 20, 30, 40};

    DFlash2Speculator spec(target, draft);
    spec.reset(prefix, pending);
    CHECK(draft.reset_calls == 1);

    const auto r = spec.step(10);
    CHECK(r.accepted == 4);
    CHECK(r.emitted == std::vector<std::int32_t>{10, 20, 30, 40, 50});
    CHECK(spec.position() == prefix.size() + 5);

    // Mid-round stop token at emitted index 1 (token 20).
    const std::uint32_t rb_pos = spec.rollback_emitted_tail(1);
    CHECK(rb_pos == prefix.size() + 2);
    CHECK(spec.position() == prefix.size() + 2);
    CHECK(spec.pending_token() == 20);
    CHECK(target.last_rollback_accepted == 2);
    CHECK(target.seq_len == prefix.size() + 2);
    CHECK(draft.reset_calls == 2);
    // Suffix drafter history trimmed back to prefix + pending + [10, 20].
    CHECK(spec.suffix_drafter().total_tokens() == prefix.size() + 1 + 2);
}

TEST_CASE("DFlash2CompanionBudgetReservation carves budget before ExpertCache sizing and leaks 0 bytes") {
    constexpr std::uint64_t kPinned = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr std::uint64_t kSlot = 2ULL * 1024ULL * 1024ULL;
    constexpr std::uint32_t kExperts = 256;

    DFlash2Config cfg;
    cfg.n_layers = 6;
    cfg.d_model = 2048;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.swa_window = 512;
    cfg.block_size = 8;
    cfg.target_layer_ids = {1, 6, 11, 16, 22, 27, 32, 37};

    constexpr std::uint64_t kDraftWeights = 267ULL * 1024ULL * 1024ULL; // ~Q8_0
    const auto est = estimate_dflash2_companion_bytes(cfg, kDraftWeights);
    CHECK(est.weights_bytes >= kDraftWeights);
    CHECK(est.swa_kv_ring_bytes >= 3ULL * 1024ULL * 1024ULL); // 6*2*512*2*128*2 B = 3 MiB
    CHECK(est.tap_bytes >= 256ULL * 1024ULL);                 // 8*8*2048*2 B = 0.25 MiB
    CHECK(est.scratch_bytes == kDFlash2DefaultScratchBytes);

    MemoryLedger ledger(13.5);
    const auto baseline_budget =
        compute_expert_streamed_budget(ledger, kPinned, kSlot, kExperts);

    {
        DFlash2CompanionBudgetReservation reservation;
        reservation.reserve(ledger, est);
        CHECK(reservation.active());
        CHECK(ledger.reserved_bytes() == est.total_bytes());

        const auto companion_budget =
            compute_expert_streamed_budget(ledger, kPinned, kSlot, kExperts);
        CHECK(companion_budget.expert_cache_capacity_bytes <
              baseline_budget.expert_cache_capacity_bytes);
        const std::uint64_t delta =
            baseline_budget.expert_cache_capacity_bytes -
            companion_budget.expert_cache_capacity_bytes;
        CHECK(delta >= est.total_bytes() - kSlot);
        CHECK(delta <= est.total_bytes() + kSlot);

        reservation.release();
        CHECK_FALSE(reservation.active());
        CHECK(ledger.reserved_bytes() == 0);
    }

    // Double-release / destructor safety & zero leaks across categories.
    CHECK(ledger.reserved_bytes() == 0);
    CHECK(ledger.usage(LedgerCategory::Weights).reserved_bytes == 0);
    CHECK(ledger.usage(LedgerCategory::PrefixState).reserved_bytes == 0);
    CHECK(ledger.usage(LedgerCategory::Scratch).reserved_bytes == 0);
}
