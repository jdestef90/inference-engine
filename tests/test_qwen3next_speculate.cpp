#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/qwen3next_speculate.hpp>

#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

using m1infer::core::AdaptiveDraftController;
using m1infer::core::AdaptiveSpecConfig;
using m1infer::core::ActivePrefixState;
using m1infer::core::GdnRollbackLayout;
using m1infer::core::GdnRollbackSnapshot;
using m1infer::core::LedgerCategory;
using m1infer::core::MemoryLedger;
using m1infer::core::Qwen3NextDraftBackend;
using m1infer::core::Qwen3NextDraftSync;
using m1infer::core::Qwen3NextSpeculator;
using m1infer::core::Qwen3NextTargetBackend;
using m1infer::metal::GatedDeltaNetConfig;
using m1infer::metal::ZeroCopyBuffer;

namespace {

// Deterministic mock draft model storing the exact token history in its KV
// cache and proposing tokens from a caller-provided callback.
class MockDraftBackend final : public Qwen3NextDraftBackend {
public:
    using ProposeFn = std::int32_t (*)(std::span<const std::int32_t> history,
                                       std::int32_t next_tok,
                                       std::uint32_t step_idx);

    explicit MockDraftBackend(std::int32_t mismatch_offset = 0)
        : mismatch_offset_(mismatch_offset) {}

    std::uint32_t current_seq_len() const noexcept override {
        return static_cast<std::uint32_t>(kv_tokens_.size());
    }

    void forward_no_logits(std::span<const std::int32_t> tokens) override {
        kv_tokens_.insert(kv_tokens_.end(), tokens.begin(), tokens.end());
        forward_calls_ += 1;
        forwarded_tokens_ += static_cast<std::uint32_t>(tokens.size());
    }

    std::vector<std::int32_t> draft_tokens(std::int32_t first_token,
                                           std::uint32_t steps) override {
        std::vector<std::int32_t> out;
        out.reserve(steps);
        std::int32_t cur = first_token;
        for (std::uint32_t i = 0; i < steps; ++i) {
            kv_tokens_.push_back(cur);
            std::int32_t prop = predict(kv_tokens_);
            if (force_mismatch_fn_ && force_mismatch_fn_(i, kv_tokens_.size())) {
                prop += mismatch_offset_ != 0 ? mismatch_offset_ : 99;
            }
            out.push_back(prop);
            cur = prop;
        }
        return out;
    }

    void rollback_kv(std::uint32_t new_len) override {
        REQUIRE(new_len <= kv_tokens_.size());
        rollbacks_ += 1;
        tokens_rolled_back_ += static_cast<std::uint32_t>(kv_tokens_.size()) - new_len;
        kv_tokens_.resize(new_len);
    }

    void reset() noexcept override {
        kv_tokens_.clear();
        resets_ += 1;
    }

    const std::vector<std::int32_t>& kv_tokens() const noexcept { return kv_tokens_; }
    std::uint32_t forward_calls() const noexcept { return forward_calls_; }
    std::uint32_t forwarded_tokens() const noexcept { return forwarded_tokens_; }
    std::uint32_t rollbacks() const noexcept { return rollbacks_; }
    std::uint32_t tokens_rolled_back() const noexcept { return tokens_rolled_back_; }
    std::uint32_t resets() const noexcept { return resets_; }

    void set_predict_fn(std::function<std::int32_t(const std::vector<std::int32_t>&)> fn) {
        predict_fn_ = std::move(fn);
    }
    void set_force_mismatch_fn(std::function<bool(std::uint32_t, std::size_t)> fn) {
        force_mismatch_fn_ = std::move(fn);
    }

private:
    std::int32_t predict(const std::vector<std::int32_t>& hist) const {
        if (predict_fn_) return predict_fn_(hist);
        return static_cast<std::int32_t>((hist.back() * 7 + static_cast<std::int32_t>(hist.size())) % 500);
    }

    std::int32_t mismatch_offset_ = 0;
    std::vector<std::int32_t> kv_tokens_;
    std::function<std::int32_t(const std::vector<std::int32_t>&)> predict_fn_;
    std::function<bool(std::uint32_t, std::size_t)> force_mismatch_fn_;
    std::uint32_t forward_calls_ = 0;
    std::uint32_t forwarded_tokens_ = 0;
    std::uint32_t rollbacks_ = 0;
    std::uint32_t tokens_rolled_back_ = 0;
    std::uint32_t resets_ = 0;
};

// Deterministic mock target backed by a real GdnRollbackSnapshot + FP32 GDN/conv1d
// buffers so every verify pass and rollback exercises #239's real seam.
class MockTargetBackend final : public Qwen3NextTargetBackend {
public:
    MockTargetBackend(MemoryLedger& ledger,
                      std::uint32_t n_ssm_layers,
                      std::uint32_t n_k_heads = 2,
                      std::uint32_t n_v_heads = 2,
                      std::uint32_t d_head = 32)
        : snapshot_(&ledger) {
        GatedDeltaNetConfig cfg;
        cfg.n_k_heads = n_k_heads;
        cfg.n_v_heads = n_v_heads;
        cfg.d_head = d_head;
        cfg.conv_kernel = 4;
        cfg.ssm_a_is_log = false;
        cfg.kv_head_repeat_interleave = true;
        state_.ssm_states.reserve(n_ssm_layers);
        for (std::uint32_t l = 0; l < n_ssm_layers; ++l) {
            state_.ssm_states.emplace_back(cfg);
            state_.ssm_states.back().zero();
        }
        conv_floats_ = static_cast<std::uint32_t>(state_.ssm_states[0].conv_bytes() / sizeof(float));
        ssm_floats_ = static_cast<std::uint32_t>(state_.ssm_states[0].ssm_bytes() / sizeof(float));
        snapshot_.ensure_for_state(state_);
    }

    void seed_prefix(std::span<const std::int32_t> prefix) {
        kv_tokens_.clear();
        state_.current_seq_len = 0;
        for (auto& layer : state_.ssm_states) {
            layer.zero();
        }
        for (std::int32_t tok : prefix) {
            advance_one(tok);
        }
    }

    std::uint32_t vocab_size() const noexcept override { return 512; }
    std::uint32_t current_seq_len() const noexcept override { return state_.current_seq_len; }

    void snapshot_state() override {
        snapshot_.snapshot(state_);
        snapshots_taken_ += 1;
    }

    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override {
        REQUIRE(start_pos == kv_tokens_.size());
        REQUIRE(start_pos == state_.current_seq_len);
        last_batch_predictions_.clear();
        last_batch_predictions_.reserve(tokens.size());
        for (std::int32_t tok : tokens) {
            advance_one(tok);
            last_batch_predictions_.push_back(predict(kv_tokens_));
        }
        batch_verify_calls_ += 1;
    }

    std::int32_t greedy_at_row(std::uint32_t row) override {
        REQUIRE(row < last_batch_predictions_.size());
        lm_head_evals_ += 1;
        return last_batch_predictions_[row];
    }

    void rollback_and_advance(std::uint32_t start_pos,
                              std::span<const std::int32_t> accepted_prefix,
                              bool keep_snapshot = false) override {
        if (keep_snapshot) {
            snapshot_.restore(state_);
            kv_tokens_.resize(start_pos);
            for (std::int32_t tok : accepted_prefix) {
                advance_one(tok);
            }
        } else {
            snapshot_.rollback_to(state_, static_cast<std::uint32_t>(accepted_prefix.size()),
                                  [this, start_pos, accepted_prefix](std::uint32_t) {
                                      kv_tokens_.resize(start_pos);
                                      for (std::int32_t tok : accepted_prefix) {
                                          advance_one(tok);
                                      }
                                  });
        }
        rollbacks_ += 1;
    }

    void discard_snapshot() noexcept override { snapshot_.discard(); }

    std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) override {
        REQUIRE(pos == kv_tokens_.size());
        REQUIRE(pos == state_.current_seq_len);
        advance_one(token);
        single_decode_calls_ += 1;
        return predict(kv_tokens_);
    }

    const std::vector<std::int32_t>& kv_tokens() const noexcept { return kv_tokens_; }
    const ActivePrefixState& prefix_state() const noexcept { return state_; }
    const GdnRollbackSnapshot& rollback_snapshot() const noexcept { return snapshot_; }
    std::uint32_t lm_head_evals() const noexcept { return lm_head_evals_; }
    std::uint32_t rollbacks() const noexcept { return rollbacks_; }
    std::uint32_t snapshots_taken() const noexcept { return snapshots_taken_; }
    std::uint32_t single_decode_calls() const noexcept { return single_decode_calls_; }
    std::uint32_t batch_verify_calls() const noexcept { return batch_verify_calls_; }

    void reset_counters() {
        lm_head_evals_ = 0;
        rollbacks_ = 0;
        snapshots_taken_ = 0;
        single_decode_calls_ = 0;
        batch_verify_calls_ = 0;
    }

    void release_snapshot() { snapshot_.release(); }

    std::vector<float> ssm_fingerprint() const {
        std::vector<float> fp;
        for (const auto& l : state_.ssm_states) {
            const float* c = l.conv_ptr();
            const float* s = l.ssm_ptr();
            fp.insert(fp.end(), c, c + conv_floats_);
            fp.insert(fp.end(), s, s + ssm_floats_);
        }
        return fp;
    }

private:
    void advance_one(std::int32_t tok) {
        kv_tokens_.push_back(tok);
        state_.current_seq_len = static_cast<std::uint32_t>(kv_tokens_.size());
        for (std::size_t l = 0; l < state_.ssm_states.size(); ++l) {
            float* c = state_.ssm_states[l].conv_ptr();
            float* s = state_.ssm_states[l].ssm_ptr();
            // Shift conv window and mix token into recurrent state deterministically.
            for (std::uint32_t i = conv_floats_ - 1; i > 0; --i) {
                c[i] = c[i - 1];
            }
            c[0] = static_cast<float>(tok + static_cast<std::int32_t>(l) * 13);
            for (std::uint32_t i = 0; i < ssm_floats_; ++i) {
                s[i] = s[i] * 0.93f + static_cast<float>(tok + static_cast<std::int32_t>(i + l)) * 0.01f;
            }
        }
    }

    static std::int32_t predict(const std::vector<std::int32_t>& hist) {
        return static_cast<std::int32_t>((hist.back() * 7 + static_cast<std::int32_t>(hist.size())) % 500);
    }

    ActivePrefixState state_;
    GdnRollbackSnapshot snapshot_;
    std::uint32_t conv_floats_ = 0;
    std::uint32_t ssm_floats_ = 0;
    std::vector<std::int32_t> kv_tokens_;
    std::vector<std::int32_t> last_batch_predictions_;
    std::uint32_t lm_head_evals_ = 0;
    std::uint32_t rollbacks_ = 0;
    std::uint32_t snapshots_taken_ = 0;
    std::uint32_t single_decode_calls_ = 0;
    std::uint32_t batch_verify_calls_ = 0;
};

std::vector<std::int32_t> run_reference_greedy(MemoryLedger& ledger,
                                               std::span<const std::int32_t> prompt,
                                               std::int32_t first_tok,
                                               std::uint32_t total_gen_tokens,
                                               std::vector<float>* out_ssm_fp = nullptr) {
    MockTargetBackend ref(ledger, 4);
    ref.seed_prefix(prompt);
    std::vector<std::int32_t> out;
    out.push_back(first_tok);
    std::int32_t pending = first_tok;
    while (out.size() < total_gen_tokens) {
        const std::int32_t next = ref.decode_greedy_single(pending, ref.current_seq_len());
        out.push_back(next);
        pending = next;
    }
    if (out_ssm_fp) *out_ssm_fp = ref.ssm_fingerprint();
    ref.release_snapshot();
    return out;
}

} // namespace

TEST_CASE("Qwen3NextSpeculator exact greedy parity + GDN/KV rollback for a in [0..K]") {
    MemoryLedger ledger(2.0);
    const std::vector<std::int32_t> prompt = {1, 5, 9, 14, 22};
    const std::int32_t first_tok = 33;
    constexpr std::uint32_t kTotalGen = 12;
    constexpr std::uint32_t kDraftK = 4;

    std::vector<float> ref_ssm;
    const auto ref_tokens = run_reference_greedy(ledger, prompt, first_tok, kTotalGen, &ref_ssm);

    // Test every forced rejection point a in [0..K] (including a=K all accepted + bonus).
    for (std::uint32_t force_a = 0; force_a <= kDraftK; ++force_a) {
        CAPTURE(force_a);
        MockTargetBackend target(ledger, 4);
        MockDraftBackend draft(17);
        Qwen3NextDraftSync sync;
        target.seed_prefix(prompt);

        // Force exact mismatch at step `force_a` on round 0 only.
        bool first_round = true;
        draft.set_force_mismatch_fn([&](std::uint32_t step_idx, std::size_t) {
            return first_round && step_idx == force_a;
        });

        AdaptiveSpecConfig k_cfg = AdaptiveSpecConfig::qwen3next_default();
        k_cfg.initial_k = kDraftK;
        k_cfg.min_k = kDraftK;
        k_cfg.max_k = kDraftK;
        k_cfg.enabled = false;

        Qwen3NextSpeculator spec(target, draft, sync, k_cfg);
        spec.reset(prompt, first_tok);

        std::vector<std::int32_t> got = {first_tok};
        const auto r0 = spec.step(kTotalGen - static_cast<std::uint32_t>(got.size()));
        first_round = false;

        CHECK(r0.drafted == kDraftK);
        CHECK(r0.accepted == force_a);
        CHECK(r0.emitted.size() == force_a + 1u);
        CHECK(r0.rolled_back == (force_a < kDraftK));
        // Early-exit LM head: exactly a+1 evaluations (never K+1 on early reject).
        CHECK(target.lm_head_evals() == force_a + 1u);
        // Draft and target KV must remain strictly in lockstep after every round.
        CHECK(target.current_seq_len() == draft.current_seq_len());
        CHECK(target.kv_tokens() == draft.kv_tokens());
        CHECK(sync.tokens() == draft.kv_tokens());

        got.insert(got.end(), r0.emitted.begin(), r0.emitted.end());
        while (got.size() < kTotalGen) {
            const auto r = spec.step(kTotalGen - static_cast<std::uint32_t>(got.size()));
            CHECK(target.current_seq_len() == draft.current_seq_len());
            CHECK(target.kv_tokens() == draft.kv_tokens());
            CHECK(sync.tokens() == draft.kv_tokens());
            got.insert(got.end(), r.emitted.begin(), r.emitted.end());
        }

        CHECK(got == ref_tokens);
        // Bit-exact GDN + conv1d recurrent state parity against non-speculative reference.
        CHECK(target.ssm_fingerprint() == ref_ssm);
        target.release_snapshot();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen3NextDraftSync handles Cold Prefill, linear Warm Prefix, and branched turns") {
    MemoryLedger ledger(2.0);
    MockTargetBackend target(ledger, 2);
    MockDraftBackend draft(5);
    Qwen3NextDraftSync sync;

    AdaptiveSpecConfig k_cfg = AdaptiveSpecConfig::qwen3next_default();
    k_cfg.initial_k = 3;
    k_cfg.enabled = false;
    Qwen3NextSpeculator spec(target, draft, sync, k_cfg);

    // 1. Cold prefill turn.
    const std::vector<std::int32_t> turn1 = {10, 20, 30, 40};
    target.seed_prefix(turn1);
    spec.reset(turn1, 50);
    CHECK(draft.current_seq_len() == turn1.size());
    CHECK(draft.kv_tokens() == turn1);
    CHECK(draft.rollbacks() == 0);

    const auto r1 = spec.step(4);
    CHECK(r1.emitted.size() >= 1);
    CHECK(target.kv_tokens() == draft.kv_tokens());

    // 2. Linear warm-prefix continuation (same prefix + new suffix).
    std::vector<std::int32_t> turn2 = target.kv_tokens();
    turn2.push_back(77);
    turn2.push_back(88);
    target.seed_prefix(turn2);
    const std::uint32_t rb_before_linear = draft.rollbacks();
    const std::uint32_t fwd_before_linear = draft.forwarded_tokens();
    spec.reset(turn2, 99);
    CHECK(draft.rollbacks() == rb_before_linear); // no rollback on linear hit
    CHECK(draft.forwarded_tokens() == fwd_before_linear + 2u); // only suffix forwarded
    CHECK(draft.kv_tokens() == turn2);

    // 3. Diverged branched warm-prefix turn (shares [10, 20] then diverges).
    const std::vector<std::int32_t> branch = {10, 20, 111, 222, 333};
    target.seed_prefix(branch);
    const std::uint32_t rb_before_branch = draft.rollbacks();
    const std::uint32_t fwd_before_branch = draft.forwarded_tokens();
    spec.reset(branch, 444);
    CHECK(draft.rollbacks() == rb_before_branch + 1u);
    CHECK(draft.forwarded_tokens() == fwd_before_branch + 3u); // [111, 222, 333] only
    CHECK(draft.kv_tokens() == branch);
    CHECK(sync.tokens() == branch);

    // 4. Shorter prefix turn (rolls back cleanly with 0 forwards).
    const std::vector<std::int32_t> shorter = {10, 20};
    target.seed_prefix(shorter);
    const std::uint32_t fwd_before_short = draft.forwarded_tokens();
    spec.reset(shorter, 55);
    CHECK(draft.forwarded_tokens() == fwd_before_short);
    CHECK(draft.kv_tokens() == shorter);

    target.release_snapshot();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("AdaptiveDraftController drops to K=0 fallback on low acceptance and recovers") {
    AdaptiveSpecConfig cfg = AdaptiveSpecConfig::qwen3next_default();
    cfg.initial_k = 3;
    cfg.min_k = 0;
    cfg.max_k = 5;
    cfg.enabled = true;
    cfg.ema_alpha = 0.5;
    cfg.min_accept_for_k2 = 0.35;
    cfg.min_accept_for_k1 = 0.35;
    cfg.high_accept_threshold = 0.65;
    cfg.warmup_steps = 2;
    cfg.probe_interval = 4;

    AdaptiveDraftController ak(cfg);
    CHECK(ak.current_k() == 3);

    // Repeated 0% acceptance drives K: 3 -> 2 -> 1 -> 0.
    for (int i = 0; i < 6; ++i) {
        ak.observe(ak.current_k() > 0 ? ak.current_k() : 1, 0);
    }
    CHECK(ak.current_k() == 0);
    CHECK(ak.k_decreases() == 3);

    // Fallback tokens re-probe K=1 after probe_interval.
    for (int i = 0; i < 3; ++i) {
        ak.observe_fallback_token();
        CHECK(ak.current_k() == 0);
    }
    ak.observe_fallback_token();
    CHECK(ak.current_k() == 1);

    // High acceptance climbs back up to max_k.
    for (int i = 0; i < 12; ++i) {
        ak.observe(ak.current_k(), ak.current_k());
    }
    CHECK(ak.current_k() == 5);
    CHECK(ak.k_increases() > 0);

    // Disabled adaptive K keeps initial_k fixed.
    cfg.enabled = false;
    AdaptiveDraftController fixed(cfg);
    for (int i = 0; i < 10; ++i) {
        fixed.observe(3, 0);
    }
    CHECK(fixed.current_k() == 3);
}

TEST_CASE("Qwen3NextSpeculator uses non-speculative fallback when adaptive K reaches 0") {
    MemoryLedger ledger(2.0);
    const std::vector<std::int32_t> prompt = {3, 6, 9};
    MockTargetBackend target(ledger, 2);
    MockDraftBackend draft(11);
    Qwen3NextDraftSync sync;
    target.seed_prefix(prompt);

    AdaptiveSpecConfig k_cfg = AdaptiveSpecConfig::qwen3next_default();
    k_cfg.initial_k = 0;
    k_cfg.min_k = 0;
    k_cfg.max_k = 4;
    k_cfg.probe_interval = 100;

    Qwen3NextSpeculator spec(target, draft, sync, k_cfg);
    spec.reset(prompt, 12);

    const auto r = spec.step(5);
    CHECK(r.used_fallback);
    CHECK(r.k_used == 0);
    CHECK(r.emitted.size() == 1);
    CHECK(target.single_decode_calls() == 1);
    CHECK(target.batch_verify_calls() == 0);
    CHECK(target.kv_tokens() == draft.kv_tokens());
    CHECK(spec.stats().fallback_tokens == 1);

    target.release_snapshot();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Qwen3Next MemoryLedger accounting reserves draft + GDN rollback inside 13.5 GiB") {
    constexpr double kCeilingGiB = 13.5;
    constexpr std::uint64_t kDraftMiB = 600ULL * 1024ULL * 1024ULL;
    MemoryLedger ledger(kCeilingGiB);

    // Simulate draft model reserving ~600 MiB (weights + scratch + KV) BEFORE
    // ExpertStreamedModelPool sizes the Expert Cache.
    const std::uint64_t avail_before = ledger.available_bytes();
    const std::uint64_t draft_reserved =
        ledger.reserve(kDraftMiB, LedgerCategory::Weights);
    REQUIRE(draft_reserved > 0);
    CHECK(ledger.available_bytes() == avail_before - draft_reserved);

    // Reserve Qwen3-Next 36-layer GDN rollback snapshot in LedgerCategory::Scratch.
    GatedDeltaNetConfig ssm_cfg;
    ssm_cfg.n_k_heads = 16;
    ssm_cfg.n_v_heads = 32;
    ssm_cfg.d_head = 128;
    ssm_cfg.conv_kernel = 4;
    ssm_cfg.ssm_a_is_log = false;
    ssm_cfg.kv_head_repeat_interleave = true;
    const auto layout = GdnRollbackLayout::from_config(36, ssm_cfg);
    {
        GdnRollbackSnapshot snap(&ledger);
        snap.reserve(layout);
        CHECK(snap.is_allocated());
        CHECK(snap.reserved_bytes() > 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == snap.reserved_bytes());
        CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());
        // Simulate clean unload: snapshot released automatically.
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);

    // Simulate draft runner unload().
    ledger.release(draft_reserved, LedgerCategory::Weights);
    CHECK(ledger.reserved_bytes() == 0);

    // Over-budget reservation rejects cleanly without leaking bytes.
    MemoryLedger tiny(0.05);
    GdnRollbackSnapshot rejected(&tiny);
    CHECK_THROWS_AS(rejected.reserve(layout), std::bad_alloc);
    CHECK(tiny.reserved_bytes() == 0);
}

TEST_CASE("Qwen3NextSpeculator::rollback_emitted_tail restores exact KV + GDN/conv1d state") {
    MemoryLedger ledger(2.0);
    const std::vector<std::int32_t> prompt = {2, 4, 8, 16};
    const std::int32_t first_tok = 32;
    constexpr std::uint32_t kDraftK = 4;

    // Cover both partial acceptance (force_a = 2 < K) and full acceptance (force_a = K).
    for (std::uint32_t force_a : {2u, kDraftK}) {
        for (std::uint32_t keep = 0; keep <= force_a; ++keep) {
            CAPTURE(force_a);
            CAPTURE(keep);

            MockTargetBackend target(ledger, 4);
            MockDraftBackend draft(19);
            Qwen3NextDraftSync sync;
            target.seed_prefix(prompt);

            draft.set_force_mismatch_fn([&](std::uint32_t step_idx, std::size_t) {
                return step_idx == force_a;
            });

            AdaptiveSpecConfig k_cfg = AdaptiveSpecConfig::qwen3next_default();
            k_cfg.initial_k = kDraftK;
            k_cfg.min_k = kDraftK;
            k_cfg.max_k = kDraftK;
            k_cfg.enabled = false;

            Qwen3NextSpeculator spec(target, draft, sync, k_cfg);
            spec.reset(prompt, first_tok);

            const auto round = spec.step(kDraftK + 2u);
            REQUIRE(round.accepted == force_a);
            REQUIRE(round.emitted.size() == force_a + 1u);

            const std::uint32_t expected_len =
                static_cast<std::uint32_t>(prompt.size()) + 1u + keep;
            const std::uint32_t new_pos = spec.rollback_emitted_tail(keep);
            CHECK(new_pos == expected_len);
            CHECK(spec.position() == expected_len);
            CHECK(target.current_seq_len() == expected_len);
            CHECK(draft.current_seq_len() == expected_len);
            CHECK(target.kv_tokens() == draft.kv_tokens());
            CHECK(sync.tokens() == draft.kv_tokens());
            CHECK(spec.pending_token() == round.emitted[keep]);

            // Build non-speculative reference over the exact retained prefix.
            std::vector<std::int32_t> expected_tokens = prompt;
            expected_tokens.push_back(first_tok);
            for (std::uint32_t j = 0; j < keep; ++j) {
                expected_tokens.push_back(round.emitted[j]);
            }
            CHECK(target.kv_tokens() == expected_tokens);

            MockTargetBackend ref(ledger, 4);
            ref.seed_prefix(expected_tokens);
            CHECK(target.ssm_fingerprint() == ref.ssm_fingerprint());
            ref.release_snapshot();
            target.release_snapshot();
        }
    }
    CHECK(ledger.reserved_bytes() == 0);
}
