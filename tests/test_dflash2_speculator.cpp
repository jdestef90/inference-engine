#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/memory_ledger.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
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
};

class MockTargetBackend final : public DFlash2TargetBackend {
public:
    explicit MockTargetBackend(std::vector<std::int32_t> oracle_stream)
        : oracle_(std::move(oracle_stream)) {}

    std::uint32_t current_seq_len() const noexcept override { return seq_len; }

    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override {
        ++verify_calls;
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

    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                              bool /*allow_bg_reload*/ = true) override {
        last_admitted = accepted_tokens;
        return accepted_tokens;
    }

    void rollback_replay_to(std::uint32_t accepted_tokens) override {
        ++rollback_calls;
        last_rollback_accepted = accepted_tokens;
        seq_len = last_start_pos + accepted_tokens;
    }

    void commit_replay() override { ++commit_calls; }

    std::int32_t decode_greedy_single(std::int32_t /*token*/, std::uint32_t pos) override {
        ++fallback_calls;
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
};

} // namespace

TEST_CASE("DFlash2Speculator defaults to initial_k = 3, max_k = 5 (calibrated #356)") {
    const auto cfg = AdaptiveSpecConfig::dflash2_default();
    CHECK(cfg.enabled);
    CHECK(cfg.mode == AdaptiveKMode::ThresholdGated);
    CHECK(cfg.initial_k == 3);
    CHECK(cfg.min_k == 0);
    CHECK(cfg.max_k == 5);
    CHECK(cfg.high_accept_threshold == doctest::Approx(0.72));
    CHECK(DFlash2Speculator::default_suffix_config().max_k == 5);

    const auto ncfg = AdaptiveSpecConfig::nextn_default();
    CHECK(ncfg.enabled);
    CHECK(ncfg.initial_k == 3);
    CHECK(ncfg.max_k == 3);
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
    CHECK(draft.last_draft_k == 3);
    CHECK(target.last_batch.size() == 4); // M = K + 1 = 4
    CHECK(r.drafted == 3);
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
    CHECK(r.accepted == 3);
    CHECK(r.emitted == std::vector<std::int32_t>{10, 20, 30, 40});
    CHECK(spec.position() == prefix.size() + 4);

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

TEST_CASE("DFlash2 companion budget report logs exact reserved bytes and remaining ExpertCache MiB") {
    DFlash2Config cfg;
    cfg.n_layers = 6;
    cfg.d_model = 2048;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.swa_window = 512;
    cfg.block_size = 8;
    cfg.target_layer_ids = {1, 6, 11, 16, 22, 27, 32, 37};

    constexpr std::uint64_t kDraftWeights = 267ULL * 1024ULL * 1024ULL;
    const auto est = estimate_dflash2_companion_bytes(cfg, kDraftWeights);
    // Independent expectations from the documented layout (research plan §3):
    //   267 MiB draft weights, 6*2*512*2*128*2 = 3 MiB SWA KV ring,
    //   8*8*2048*2 = 0.25 MiB hidden-state tap, 40 MiB scratch reserve.
    CHECK(est.weights_bytes == 279969792ULL);
    CHECK(est.swa_kv_ring_bytes == 3145728ULL);
    CHECK(est.tap_bytes == 262144ULL);
    CHECK(est.scratch_bytes == 41943040ULL);
    CHECK(est.total_bytes() == 325320704ULL);

    constexpr std::uint64_t kSlot = 2ULL * 1024ULL * 1024ULL;
    const std::string line =
        format_dflash2_companion_budget(est, 6ULL * 1024ULL * 1024ULL * 1024ULL, kSlot);
    CHECK(line.find("weights=279969792B") != std::string::npos);
    CHECK(line.find("swa_kv_ring=3145728B") != std::string::npos);
    CHECK(line.find("tap=262144B") != std::string::npos);
    CHECK(line.find("scratch=41943040B") != std::string::npos);
    CHECK(line.find("total=325320704B") != std::string::npos);
    CHECK(line.find("ExpertCache remaining=6144.00MiB") != std::string::npos);
    CHECK(line.find("3072 slots") != std::string::npos);
    CHECK(line.find("status=ok") != std::string::npos);
    CHECK(line.find('\n') == std::string::npos);
    CHECK(line.find('"') == std::string::npos);
}

TEST_CASE("DFlash2 companion budget report flags ExpertCache starvation and matches ledger budget") {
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
    const auto est = estimate_dflash2_companion_bytes(cfg, 267ULL * 1024ULL * 1024ULL);

    CHECK_FALSE(dflash2_companion_starves_expert_cache(64ULL * 1024ULL * 1024ULL, kSlot));
    CHECK(dflash2_companion_starves_expert_cache(2ULL * 1024ULL * 1024ULL, kSlot));
    CHECK(dflash2_companion_starves_expert_cache(0, kSlot));
    CHECK(format_dflash2_companion_budget(est, kSlot, kSlot).find("status=starved") !=
          std::string::npos);

    MemoryLedger ledger(13.5);
    DFlash2CompanionBudgetReservation reservation;
    reservation.reserve(ledger, est);
    const auto budget = compute_expert_streamed_budget(ledger, kPinned, kSlot, kExperts);
    const std::string line = format_dflash2_companion_budget(
        est, budget.expert_cache_capacity_bytes, budget.slot_bytes);
    const std::string marker = "ExpertCache remaining=";
    const auto pos = line.find(marker);
    REQUIRE(pos != std::string::npos);
    const double logged_mib = std::stod(line.substr(pos + marker.size()));
    const double expected_mib =
        static_cast<double>(budget.expert_cache_capacity_bytes) / (1024.0 * 1024.0);
    CHECK(logged_mib == doctest::Approx(expected_mib).epsilon(0.0001));
    CHECK(line.find("status=ok") != std::string::npos);
}

TEST_CASE("DFlash2Speculator dflash2_stats accumulates full-accept round") {
    std::vector<std::int32_t> prefix = {1, 2, 3, 4};
    std::int32_t pending = 5;
    std::vector<std::int32_t> oracle(prefix.size() + 8, 99);
    // All 5 drafts accepted, bonus = oracle[9]
    oracle[prefix.size() + 0] = 10;
    oracle[prefix.size() + 1] = 11;
    oracle[prefix.size() + 2] = 12;
    oracle[prefix.size() + 3] = 13;
    oracle[prefix.size() + 4] = 14;
    oracle[prefix.size() + 5] = 999; // bonus

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(5);
    draft.next_drafts = {10, 11, 12, 13, 14};

    DFlash2Speculator spec(target, draft);
    spec.reset(prefix, pending);

    const auto r = spec.step(10);
    CHECK(r.drafted == 3);
    CHECK(r.accepted == 3);
    CHECK(r.emitted.size() == 4);

    const auto& s = spec.dflash2_stats();
    CHECK(s.rounds == 1);
    CHECK(s.drafted_tokens == 3);
    CHECK(s.accepted_tokens == 3);
    CHECK(s.emitted_tokens == 4);
    CHECK(s.draft_ms >= 0.0);
    CHECK(s.verify_ms >= 0.0);
    CHECK(s.rollback_ms == 0.0);
    CHECK(s.acceptance_rate() == doctest::Approx(1.0));
    CHECK(s.tokens_per_round() == doctest::Approx(4.0));
}

TEST_CASE("DFlash2Speculator dflash2_stats accumulates partial-accept round") {
    std::vector<std::int32_t> prefix = {1, 2, 3, 4};
    std::int32_t pending = 5;
    std::vector<std::int32_t> oracle(prefix.size() + 8, 99);
    // Accept first 2 drafts, reject 3rd (oracle says 200 vs draft 102).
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
    CHECK(r.drafted == 3);
    CHECK(r.accepted == 2);
    CHECK(r.emitted == std::vector<std::int32_t>{100, 101, 200});

    const auto& s = spec.dflash2_stats();
    CHECK(s.rounds == 1);
    CHECK(s.drafted_tokens == 3);
    CHECK(s.accepted_tokens == 2);
    CHECK(s.emitted_tokens == 3);
    CHECK(s.draft_ms >= 0.0);
    CHECK(s.verify_ms >= 0.0);
    CHECK(s.rollback_ms >= 0.0);
    CHECK(s.acceptance_rate() == doctest::Approx(2.0 / 3.0));
    CHECK(s.tokens_per_round() == doctest::Approx(3.0));
}

TEST_CASE("DFlash2Speculator dflash2_stats accumulates K=0 fallback round") {
    std::vector<std::int32_t> prefix = {1, 2, 3};
    std::int32_t pending = 4;
    std::vector<std::int32_t> oracle(64, 500);

    MockTargetBackend target(oracle);
    target.seq_len = static_cast<std::uint32_t>(prefix.size());
    MockDraftBackend draft(5);
    draft.next_drafts = {10, 11, 12, 13, 14};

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

    // Round 2: K=0 -> M=1 fallback.
    const auto r2 = spec.step(10);
    CHECK(r2.used_fallback);
    CHECK(r2.emitted == std::vector<std::int32_t>{500});

    const auto& s = spec.dflash2_stats();
    CHECK(s.rounds == 2);
    CHECK(s.drafted_tokens == 1); // only round 1 drafted
    CHECK(s.accepted_tokens == 0);
    CHECK(s.emitted_tokens == 2); // 1 from draft round + 1 fallback
    CHECK(s.acceptance_rate() == doctest::Approx(0.0));
    CHECK(s.tokens_per_round() == doctest::Approx(1.0));
}

TEST_CASE("DFlash2Speculator lossless non-greedy sampling accepts, rolls back, and emits bonus") {
    using m1infer::core::DFlash2SampledDraft;
    using m1infer::core::SamplingParams;
    using m1infer::core::TokenProb;
    using m1infer::metal::TopKCandidate;

    struct SampledMockTarget final : public m1infer::core::DFlash2TargetBackend {
        std::uint32_t seq_len = 0;
        std::uint32_t verify_k = 1;
        std::vector<std::vector<TopKCandidate>> row_cands;
        std::uint64_t commit_calls = 0;
        std::uint64_t rollback_calls = 0;
        std::uint32_t last_rollback_accepted = 0;

        std::uint32_t current_seq_len() const noexcept override { return seq_len; }
        void set_verify_top_k(std::uint32_t k) noexcept override { verify_k = k; }
        void forward_verify_batch(std::span<const std::int32_t> tokens, std::uint32_t) override {
            seq_len += static_cast<std::uint32_t>(tokens.size());
        }
        std::int32_t greedy_at_row(std::uint32_t r) override {
            return static_cast<std::int32_t>(row_cands[r][0].token_id);
        }
        std::vector<TopKCandidate> topk_rows(std::uint32_t n_rows, std::uint32_t) override {
            std::vector<TopKCandidate> flat;
            const std::size_t width = row_cands[0].size();
            flat.reserve(static_cast<std::size_t>(n_rows) * width);
            for (std::uint32_t r = 0; r < n_rows; ++r) {
                flat.insert(flat.end(), row_cands[r].begin(), row_cands[r].end());
            }
            return flat;
        }
        std::size_t admit_accepted_verify_experts(std::uint32_t, bool) override { return 0; }
        void rollback_replay_to(std::uint32_t accepted_tokens) override {
            ++rollback_calls;
            last_rollback_accepted = accepted_tokens;
        }
        void commit_replay() override { ++commit_calls; }
        std::int32_t decode_greedy_single(std::int32_t, std::uint32_t) override {
            ++seq_len;
            return 99;
        }
        std::vector<TopKCandidate> decode_topk_single(std::int32_t, std::uint32_t,
                                                      std::uint32_t) override {
            ++seq_len;
            return {{5.0f, 77u}, {-10.0f, 78u}};
        }
    };

    struct SampledMockDraft final : public m1infer::core::DFlash2DraftBackend {
        DFlash2SampledDraft next;
        std::uint64_t sampled_calls = 0;
        std::uint32_t max_draft_tokens() const noexcept override { return 5; }
        std::vector<std::int32_t> draft_block(std::int32_t, std::uint32_t, std::uint32_t) override {
            return next.tokens;
        }
        DFlash2SampledDraft draft_block_sampled(std::int32_t, std::uint32_t, std::uint32_t,
                                                const SamplingParams&, std::mt19937_64&,
                                                std::span<const std::int32_t>) override {
            ++sampled_calls;
            return next;
        }
        void reset() noexcept override {}
    };

    SampledMockTarget target;
    target.seq_len = 3;
    // Target puts ~100% mass on token 10, 11, 12, bonus 13.
    target.row_cands = {
        {{20.0f, 10u}, {-20.0f, 99u}},
        {{20.0f, 11u}, {-20.0f, 99u}},
        {{20.0f, 12u}, {-20.0f, 99u}},
        {{20.0f, 13u}, {-20.0f, 99u}},
    };

    SampledMockDraft draft;
    draft.next.tokens = {10, 11, 12};
    draft.next.slot_probs = {
        {TokenProb{10u, 1.0}},
        {TokenProb{11u, 1.0}},
        {TokenProb{12u, 1.0}},
    };

    AdaptiveSpecConfig acfg = AdaptiveSpecConfig::dflash2_default();
    acfg.initial_k = 3;
    acfg.max_k = 3;
    SamplingParams sparams;
    sparams.temperature = 0.8f;
    sparams.top_p = 0.95f;
    std::mt19937_64 rng(42);

    DFlash2Speculator spec(target, draft, acfg);
    spec.set_sampling(&sparams, &rng);
    CHECK(target.verify_k == m1infer::core::kDefaultTopK);
    spec.reset(std::vector<std::int32_t>{1, 2, 3}, 4);

    // Round 1: full acceptance + bonus token sampled at temp=0.8.
    const auto r1 = spec.step(10);
    CHECK(draft.sampled_calls == 1);
    CHECK(r1.used_dflash2);
    CHECK(r1.accepted == 3);
    CHECK(r1.emitted == std::vector<std::int32_t>{10, 11, 12, 13});
    CHECK(target.rollback_calls == 0);

    // Round 2: commits previous round's deferred replay, then draft[1] is rejected -> rollback.
    draft.next.tokens = {10, 99, 12};
    draft.next.slot_probs = {
        {TokenProb{10u, 1.0}},
        {TokenProb{99u, 1.0}},
        {TokenProb{12u, 1.0}},
    };
    const auto r2 = spec.step(10);
    CHECK(target.commit_calls == 1);
    CHECK(r2.accepted == 1);
    CHECK(r2.rolled_back);
    CHECK(r2.emitted == std::vector<std::int32_t>{10, 11});
    CHECK(target.rollback_calls == 1);
    CHECK(target.last_rollback_accepted == 2); // anchor + 1 accepted

    // Mid-round stop-token tail trim right after partial rollback must sub-rollback cleanly.
    spec.rollback_emitted_tail(0);
    CHECK(target.rollback_calls == 2);
    CHECK(target.last_rollback_accepted == 1);
    CHECK(target.commit_calls == 2);
}

TEST_CASE("DFlash2Speculator propagates draft/selector/union/cache telemetry and tap re-seed fallback (#402)") {
    struct TelemetryMockTarget final : public m1infer::core::DFlash2TargetBackend {
        std::uint32_t seq_len = 0;
        std::uint64_t verify_union_next = 0;
        double hit_rate_val = 0.875;
        bool tap_needs_reseed = true;
        std::uint64_t single_decode_calls = 0;
        std::uint64_t verify_calls = 0;

        std::uint32_t current_seq_len() const noexcept override { return seq_len; }
        void forward_verify_batch(std::span<const std::int32_t> tokens, std::uint32_t) override {
            ++verify_calls;
            seq_len += static_cast<std::uint32_t>(tokens.size());
        }
        std::int32_t greedy_at_row(std::uint32_t row) override {
            return static_cast<std::int32_t>(20 + row);
        }
        std::vector<std::int32_t> greedy_rows(std::uint32_t n_rows) override {
            std::vector<std::int32_t> out;
            out.reserve(n_rows);
            for (std::uint32_t i = 0; i < n_rows; ++i) {
                out.push_back(static_cast<std::int32_t>(20 + i));
            }
            return out;
        }
        std::size_t admit_accepted_verify_experts(std::uint32_t, bool) override { return 0; }
        void rollback_replay_to(std::uint32_t accepted) override {
            seq_len = seq_len - 1u; // unused in full-accept path
            (void)accepted;
        }
        void commit_replay() override {}
        std::int32_t decode_greedy_single(std::int32_t, std::uint32_t) override {
            ++single_decode_calls;
            ++seq_len;
            tap_needs_reseed = false; // single-token step re-seeds anchor taps
            return 20;
        }
        double expert_cache_hit_rate() const noexcept override { return hit_rate_val; }
        std::uint64_t last_verify_union_unique() const noexcept override { return verify_union_next; }
    };

    struct TelemetryMockDraft final : public m1infer::core::DFlash2DraftBackend {
        const bool& tap_needs_reseed;
        double gpu_ms = 1.75;
        double sel_ms = 0.42;
        double last_gpu_ = 0.0;
        double last_sel_ = 0.0;
        std::uint64_t draft_calls = 0;

        explicit TelemetryMockDraft(const bool& reseed_flag) : tap_needs_reseed(reseed_flag) {}
        std::uint32_t max_draft_tokens() const noexcept override { return 5; }
        std::vector<std::int32_t> draft_block(std::int32_t, std::uint32_t, std::uint32_t k) override {
            if (tap_needs_reseed) {
                last_gpu_ = 0.0;
                last_sel_ = 0.0;
                return {}; // simulate DFlash2RunnerAdapter returning empty on needs_reseed()
            }
            ++draft_calls;
            last_gpu_ = gpu_ms;
            last_sel_ = sel_ms;
            std::vector<std::int32_t> out;
            for (std::uint32_t i = 0; i < k; ++i) {
                out.push_back(static_cast<std::int32_t>(20 + i));
            }
            return out;
        }
        double last_draft_gpu_ms() const noexcept override { return last_gpu_; }
        double last_selector_cpu_ms() const noexcept override { return last_sel_; }
        void reset() noexcept override {
            last_gpu_ = 0.0;
            last_sel_ = 0.0;
        }
    };

    TelemetryMockTarget target;
    target.seq_len = 8;
    target.verify_union_next = 42;
    TelemetryMockDraft draft(target.tap_needs_reseed);

    AdaptiveSpecConfig acfg = AdaptiveSpecConfig::dflash2_default();
    acfg.initial_k = 3;
    acfg.max_k = 3;
    acfg.min_k = 1;
    SuffixDrafterConfig scfg;
    scfg.max_k = 0; // force DFlash 2 path instead of suffix match

    DFlash2Speculator spec(target, draft, acfg, scfg);
    spec.reset(std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8}, 19);

    // Step 1: restored/warm turn has needs_reseed=true -> runs 1 single-token fallback step.
    const auto r1 = spec.step(16);
    CHECK(r1.used_fallback);
    CHECK_FALSE(r1.used_dflash2);
    CHECK(target.single_decode_calls == 1);
    CHECK(draft.draft_calls == 0);
    CHECK_FALSE(target.tap_needs_reseed);

    // Step 2: anchor tap is now seeded -> DFlash 2 drafting resumes immediately.
    const auto r2 = spec.step(16);
    CHECK(r2.used_dflash2);
    CHECK(draft.draft_calls == 1);
    CHECK(target.verify_calls == 1);
    CHECK(r2.accepted == 3);

    const auto& s = spec.stats();
    CHECK(s.draft_gpu_ms == doctest::Approx(1.75));
    CHECK(s.selector_cpu_ms == doctest::Approx(0.42));
    CHECK(s.mean_draft_gpu_ms() == doctest::Approx(1.75));
    CHECK(s.mean_selector_cpu_ms() == doctest::Approx(0.42));
    CHECK(s.verify_union_steps == 1);
    CHECK(s.mean_verify_union_unique() == doctest::Approx(42.0));
    CHECK(s.expert_cache_hit_rate == doctest::Approx(0.875));
    CHECK(spec.dflash2_stats().draft_gpu_ms == doctest::Approx(1.75));
    CHECK(spec.dflash2_stats().selector_cpu_ms == doctest::Approx(0.42));
}
