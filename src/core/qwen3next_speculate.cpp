#include <m1infer/core/qwen3next_speculate.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace m1infer::core {

namespace {

std::uint32_t common_prefix_len(std::span<const std::int32_t> a,
                                std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return static_cast<std::uint32_t>(i);
}

} // namespace

// --- Qwen3NextDraftSync ----------------------------------------------------

void Qwen3NextDraftSync::sync_prefix(Qwen3NextDraftBackend& draft,
                                     std::span<const std::int32_t> target_prefix) {
    // Defensive reset if external code cleared or diverged draft KV length.
    if (draft.current_seq_len() != draft_tokens_.size()) {
        draft.reset();
        draft_tokens_.clear();
    }

    const std::uint32_t lcp = common_prefix_len(draft_tokens_, target_prefix);
    if (lcp < draft_tokens_.size()) {
        draft.rollback_kv(lcp);
        draft_tokens_.resize(lcp);
    }
    if (lcp < target_prefix.size()) {
        const auto suffix = target_prefix.subspan(lcp);
        draft.forward_no_logits(suffix);
        draft_tokens_.insert(draft_tokens_.end(), suffix.begin(), suffix.end());
    }
}

void Qwen3NextDraftSync::sync_prefix(Qwen2DraftRunner& draft,
                                     std::span<const std::int32_t> target_prefix) {
    Qwen2DraftBackendAdapter adapter(draft);
    sync_prefix(adapter, target_prefix);
}

void Qwen3NextDraftSync::record_appended(std::span<const std::int32_t> tokens) {
    draft_tokens_.insert(draft_tokens_.end(), tokens.begin(), tokens.end());
}

void Qwen3NextDraftSync::truncate_to(std::uint32_t new_len) {
    if (new_len < draft_tokens_.size()) {
        draft_tokens_.resize(new_len);
    }
}

// --- Qwen2DraftBackendAdapter ----------------------------------------------

void Qwen2DraftBackendAdapter::forward_no_logits(std::span<const std::int32_t> tokens) {
    if (tokens.empty()) return;
    runner_.forward_logits(tokens, {});
}

std::vector<std::int32_t> Qwen2DraftBackendAdapter::draft_tokens(std::int32_t first_token,
                                                                 std::uint32_t steps) {
    return runner_.draft_tokens(first_token, steps);
}

void Qwen2DraftBackendAdapter::rollback_kv(std::uint32_t new_len) {
    (void)runner_.rollback_kv(new_len);
}

// --- Qwen3NextTargetBackendAdapter -----------------------------------------

Qwen3NextTargetBackendAdapter::Qwen3NextTargetBackendAdapter(Qwen35MoeRunner& runner,
                                                             ActivePrefixState& state)
    : runner_(runner), state_(state) {}

void Qwen3NextTargetBackendAdapter::snapshot_state() {
    auto& snap = runner_.rollback_snapshot();
    snap.ensure_for_state(state_);
    snap.snapshot(state_);
}

void Qwen3NextTargetBackendAdapter::forward_verify_batch(
    std::span<const std::int32_t> tokens, std::uint32_t start_pos) {
    runner_.forward_verify_batch(tokens, start_pos, state_);
}

std::int32_t Qwen3NextTargetBackendAdapter::greedy_at_row(std::uint32_t row) {
    runner_.run_lm_head_wait(row);
    return spec_argmax(std::span<const float>(runner_.logits_ptr(), runner_.vocab_size()));
}

void Qwen3NextTargetBackendAdapter::rollback_and_advance(
    std::uint32_t start_pos, std::span<const std::int32_t> accepted_prefix,
    bool keep_snapshot) {
    auto& snap = runner_.rollback_snapshot();
    if (keep_snapshot) {
        snap.restore(state_);
        if (!accepted_prefix.empty()) {
            runner_.forward_verify_batch(accepted_prefix, start_pos, state_);
        }
        return;
    }
    snap.rollback_to(state_, static_cast<std::uint32_t>(accepted_prefix.size()),
                     [this, start_pos, accepted_prefix](std::uint32_t) {
                         runner_.forward_verify_batch(accepted_prefix, start_pos, state_);
                     });
}

void Qwen3NextTargetBackendAdapter::discard_snapshot() noexcept {
    runner_.rollback_snapshot().discard();
}

std::int32_t Qwen3NextTargetBackendAdapter::decode_greedy_single(std::int32_t token,
                                                                 std::uint32_t pos) {
    const auto cands = runner_.decode_step(token, pos, state_, /*top_k=*/1);
    if (cands.empty()) {
        throw std::runtime_error("Qwen3NextTargetBackendAdapter: decode_step returned no candidates");
    }
    return static_cast<std::int32_t>(cands[0].token_id);
}

// --- Qwen3NextSpeculator ---------------------------------------------------

Qwen3NextSpeculator::Qwen3NextSpeculator(Qwen3NextTargetBackend& target,
                                         Qwen3NextDraftBackend& draft,
                                         Qwen3NextDraftSync& sync,
                                         const AdaptiveSpecConfig& k_cfg)
    : owned_target_(nullptr),
      owned_draft_(nullptr),
      target_(target),
      draft_(draft),
      sync_(sync),
      adaptive_k_(k_cfg) {}

Qwen3NextSpeculator::Qwen3NextSpeculator(Qwen35MoeRunner& runner,
                                         ActivePrefixState& state,
                                         Qwen2DraftRunner& draft_runner,
                                         Qwen3NextDraftSync& sync,
                                         const AdaptiveSpecConfig& k_cfg)
    : owned_target_(std::make_unique<Qwen3NextTargetBackendAdapter>(runner, state)),
      owned_draft_(std::make_unique<Qwen2DraftBackendAdapter>(draft_runner)),
      target_(*owned_target_),
      draft_(*owned_draft_),
      sync_(sync),
      adaptive_k_(k_cfg) {}

void Qwen3NextSpeculator::reset(std::span<const std::int32_t> prefilled_prefix,
                                std::int32_t pending_token) {
    if (last_round_has_snapshot_) {
        target_.discard_snapshot();
        last_round_has_snapshot_ = false;
    }
    last_round_batch_.clear();
    last_round_start_pos_ = 0;
    last_round_accepted_ = 0;
    sync_.sync_prefix(draft_, prefilled_prefix);
    pos_ = static_cast<std::uint32_t>(prefilled_prefix.size());
    pending_token_ = pending_token;
    stats_ = {};
    stats_.final_k = adaptive_k_.current_k();
    initialized_ = true;
}

Qwen3NextSpecRoundResult Qwen3NextSpeculator::step(std::uint32_t max_new_tokens) {
    if (!initialized_) {
        throw std::logic_error("Qwen3NextSpeculator::step: reset() has not been called");
    }
    if (last_round_has_snapshot_) {
        target_.discard_snapshot();
        last_round_has_snapshot_ = false;
    }
    Qwen3NextSpecRoundResult result;
    if (max_new_tokens == 0) {
        return result;
    }

    const std::uint32_t k_cur = adaptive_k_.current_k();
    const std::uint32_t k = std::min(k_cur, max_new_tokens - 1u);

    // Fallback to non-speculative single-token decode when adaptive K == 0
    // or only 1 token remains before gen_cap.
    if (k == 0) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::int32_t next_tok = target_.decode_greedy_single(pending_token_, pos_);
        const auto t1 = std::chrono::steady_clock::now();
        const double step_verify_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Keep draft KV strictly in lockstep with target.
        const std::int32_t fed[1] = {pending_token_};
        draft_.forward_no_logits(fed);
        sync_.record_appended(fed);

        pos_ += 1u;
        pending_token_ = next_tok;
        result.emitted.push_back(next_tok);
        result.used_fallback = true;
        result.k_used = 0;

        const std::uint32_t next_k =
            (k_cur == 0) ? adaptive_k_.observe_fallback_token() : adaptive_k_.current_k();
        stats_.record_round(0, 0, 1, /*is_fallback=*/true, next_k, 0.0, step_verify_ms, 0.0);
        return result;
    }

    // 1. Propose K greedy draft tokens starting from pending_token_.
    //    After this call draft KV holds [0..pos_-1, pending_token_, d_1..d_{K-1}]
    //    (length = pos_ + K). d_K has NOT been fed into draft yet.
    const auto t_draft0 = std::chrono::steady_clock::now();
    const auto drafts = draft_.draft_tokens(pending_token_, k);
    const auto t_draft1 = std::chrono::steady_clock::now();
    const double round_draft_ms =
        std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count();

    const std::uint32_t actual_k = static_cast<std::uint32_t>(drafts.size());
    std::vector<std::int32_t> batch;
    batch.reserve(static_cast<std::size_t>(actual_k) + 1u);
    batch.push_back(pending_token_);
    batch.insert(batch.end(), drafts.begin(), drafts.end());
    // Track draft's newly appended KV rows: [pending_token_, d_1..d_{actual_k-1}].
    if (actual_k > 0) {
        sync_.record_appended(std::span<const std::int32_t>(batch.data(), actual_k));
    }

    // 2. Snapshot target GDN + conv1d state and run batched M = K + 1 verify.
    target_.snapshot_state();
    const auto t_ver0 = std::chrono::steady_clock::now();
    target_.forward_verify_batch(batch, pos_);

    // 3. Greedy verification with early-exit LM head on first rejection.
    auto outcome = verify_greedy_speculative_lazy(
        drafts, [&](std::uint32_t row) -> std::int32_t { return target_.greedy_at_row(row); });
    const std::uint32_t accepted = outcome.accepted;
    const std::int32_t target_tok = outcome.bonus_token;
    result.emitted = std::move(outcome.emitted);
    const auto t_ver1 = std::chrono::steady_clock::now();
    const double round_verify_ms =
        std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();

    // 4. Sync target (GDN + conv1d + KV) and draft KV to new_pos = pos_ + accepted + 1.
    //    Keep the pre-verify snapshot active until the next step()/reset()/
    //    rollback_emitted_tail() so callers can roll back mid-round on a stop
    //    token or reasoning-close budget cut.
    const std::uint32_t new_pos = pos_ + accepted + 1u;
    double round_rollback_ms = 0.0;
    if (accepted == actual_k) {
        // All K drafts accepted: target is already exact at new_pos.
        // Draft still needs d_K fed so its KV length matches target's new_pos.
        if (actual_k > 0) {
            const std::int32_t last_draft[1] = {drafts.back()};
            draft_.forward_no_logits(last_draft);
            sync_.record_appended(last_draft);
        } else {
            const std::int32_t fed[1] = {pending_token_};
            draft_.forward_no_logits(fed);
            sync_.record_appended(fed);
        }
    } else {
        // Rejection at index `accepted`: rollback target GDN/conv1d/KV and
        // re-advance strictly over accepted prefix [pending_token_, d_1..d_a].
        const auto t_rb0 = std::chrono::steady_clock::now();
        const auto accepted_prefix =
            std::span<const std::int32_t>(batch.data(), static_cast<std::size_t>(accepted) + 1u);
        target_.rollback_and_advance(pos_, accepted_prefix, /*keep_snapshot=*/true);
        // Rollback draft KV tail [new_pos, pos_ + actual_k).
        if (new_pos < draft_.current_seq_len()) {
            draft_.rollback_kv(new_pos);
            sync_.truncate_to(new_pos);
        }
        const auto t_rb1 = std::chrono::steady_clock::now();
        round_rollback_ms = std::chrono::duration<double, std::milli>(t_rb1 - t_rb0).count();
        result.rolled_back = true;
    }

    last_round_start_pos_ = pos_;
    last_round_accepted_ = accepted;
    last_round_batch_ = std::move(batch);
    last_round_has_snapshot_ = true;

    pos_ = new_pos;
    pending_token_ = target_tok;
    result.drafted = actual_k;
    result.accepted = accepted;
    result.k_used = actual_k;

    const std::uint32_t next_k = adaptive_k_.observe(actual_k, accepted);
    stats_.record_round(actual_k, accepted,
                        static_cast<std::uint32_t>(result.emitted.size()),
                        /*is_fallback=*/false, next_k,
                        round_draft_ms, round_verify_ms, round_rollback_ms);
    return result;
}

std::uint32_t Qwen3NextSpeculator::rollback_emitted_tail(std::uint32_t keep_emitted) {
    if (!last_round_has_snapshot_ || keep_emitted >= last_round_accepted_) {
        return pos_;
    }
    const std::uint32_t new_pos = last_round_start_pos_ + keep_emitted + 1u;
    const auto accepted_prefix = std::span<const std::int32_t>(
        last_round_batch_.data(), static_cast<std::size_t>(keep_emitted) + 1u);
    target_.rollback_and_advance(last_round_start_pos_, accepted_prefix,
                                 /*keep_snapshot=*/false);
    if (new_pos < draft_.current_seq_len()) {
        draft_.rollback_kv(new_pos);
        sync_.truncate_to(new_pos);
    }
    pos_ = new_pos;
    pending_token_ = last_round_batch_[static_cast<std::size_t>(keep_emitted) + 1u];
    last_round_accepted_ = keep_emitted;
    last_round_has_snapshot_ = false;
    return new_pos;
}

} // namespace m1infer::core
