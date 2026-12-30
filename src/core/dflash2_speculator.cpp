#include <m1infer/core/dflash2_speculator.hpp>

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace m1infer::core {

// --- Companion-model MemoryLedger carve-out helpers -------------------------

DFlash2BudgetEstimate estimate_dflash2_companion_bytes(
    const DFlash2Config& cfg,
    std::uint64_t weights_bytes,
    std::uint64_t scratch_bytes) noexcept {
    DFlash2BudgetEstimate est;
    est.weights_bytes = page_align(weights_bytes);
    est.swa_kv_ring_bytes = page_align(SwaKvRing::total_kv_bytes(
        cfg.n_layers, cfg.swa_window, cfg.n_kv_heads, cfg.head_dim));
    est.tap_bytes = page_align(HiddenStateTap::required_bytes(
        cfg.num_taps(), cfg.block_size, cfg.d_model));
    est.scratch_bytes = page_align(scratch_bytes);
    return est;
}

DFlash2CompanionBudgetReservation::~DFlash2CompanionBudgetReservation() noexcept {
    release();
}

DFlash2CompanionBudgetReservation::DFlash2CompanionBudgetReservation(
    DFlash2CompanionBudgetReservation&& other) noexcept
    : ledger_(other.ledger_),
      weights_reserved_(other.weights_reserved_),
      kv_reserved_(other.kv_reserved_),
      scratch_reserved_(other.scratch_reserved_) {
    other.ledger_ = nullptr;
    other.weights_reserved_ = 0;
    other.kv_reserved_ = 0;
    other.scratch_reserved_ = 0;
}

DFlash2CompanionBudgetReservation& DFlash2CompanionBudgetReservation::operator=(
    DFlash2CompanionBudgetReservation&& other) noexcept {
    if (this != &other) {
        release();
        ledger_ = other.ledger_;
        weights_reserved_ = other.weights_reserved_;
        kv_reserved_ = other.kv_reserved_;
        scratch_reserved_ = other.scratch_reserved_;
        other.ledger_ = nullptr;
        other.weights_reserved_ = 0;
        other.kv_reserved_ = 0;
        other.scratch_reserved_ = 0;
    }
    return *this;
}

void DFlash2CompanionBudgetReservation::reserve(MemoryLedger& ledger,
                                                const DFlash2BudgetEstimate& estimate) {
    release();
    ledger_ = &ledger;
    try {
        if (estimate.weights_bytes > 0u) {
            weights_reserved_ = ledger.reserve(estimate.weights_bytes, LedgerCategory::Weights);
        }
        if (estimate.swa_kv_ring_bytes > 0u) {
            kv_reserved_ =
                ledger.reserve(estimate.swa_kv_ring_bytes, LedgerCategory::PrefixState);
        }
        const std::uint64_t total_scratch = estimate.tap_bytes + estimate.scratch_bytes;
        if (total_scratch > 0u) {
            scratch_reserved_ = ledger.reserve(total_scratch, LedgerCategory::Scratch);
        }
    } catch (...) {
        release();
        throw;
    }
}

void DFlash2CompanionBudgetReservation::release() noexcept {
    if (ledger_ != nullptr) {
        if (scratch_reserved_ > 0u) {
            ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        }
        if (kv_reserved_ > 0u) {
            ledger_->release(kv_reserved_, LedgerCategory::PrefixState);
        }
        if (weights_reserved_ > 0u) {
            ledger_->release(weights_reserved_, LedgerCategory::Weights);
        }
    }
    ledger_ = nullptr;
    weights_reserved_ = 0;
    kv_reserved_ = 0;
    scratch_reserved_ = 0;
}

// --- DFlash2Speculator ------------------------------------------------------

DFlash2Speculator::DFlash2Speculator(DFlash2TargetBackend& target,
                                     DFlash2DraftBackend& draft,
                                     const AdaptiveSpecConfig& adaptive_cfg,
                                     const SuffixDrafterConfig& suffix_cfg)
    : target_(target),
      draft_(draft),
      adaptive_k_(adaptive_cfg),
      suffix_drafter_(suffix_cfg) {
    const std::size_t cap = static_cast<std::size_t>(
        std::max(adaptive_cfg.max_k, suffix_cfg.max_k));
    suffix_scratch_.reserve(cap);
    batch_scratch_.reserve(cap + 1u);
}

void DFlash2Speculator::reset(std::span<const std::int32_t> prefilled_prefix,
                              std::int32_t pending_token) {
    suffix_drafter_.reset();
    suffix_drafter_.append(prefilled_prefix);
    suffix_drafter_.append(pending_token);

    committed_history_.assign(prefilled_prefix.begin(), prefilled_prefix.end());
    committed_history_.push_back(pending_token);

    draft_.reset();
    adaptive_k_.reset();

    pos_ = static_cast<std::uint32_t>(prefilled_prefix.size());
    pending_token_ = pending_token;
    stats_ = {};
    suffix_hit_rounds_ = 0;
    dflash2_rounds_ = 0;
    fallback_rounds_ = 0;
    dflash2_stats_ = {};
    last_round_valid_ = false;
    last_round_used_replay_ = false;
    last_round_start_pos_ = 0;
    last_round_accepted_ = 0;
    last_round_history_len_before_ = 0;
    last_round_batch_.clear();
    initialized_ = true;
}

DFlash2SpecRoundResult DFlash2Speculator::step(std::uint32_t max_new_tokens) {
    if (!initialized_) {
        throw std::logic_error("DFlash2Speculator::step: reset() has not been called");
    }
    DFlash2SpecRoundResult result;
    if (max_new_tokens == 0u) {
        return result;
    }

    const std::uint32_t current_k = adaptive_k_.current_k();
    const std::uint32_t k_cap = std::min(current_k, max_new_tokens - 1u);
    const double hit_rate = target_.expert_cache_hit_rate();

    auto run_fallback = [&](double draft_ms) -> DFlash2SpecRoundResult {
        const auto t_ver0 = std::chrono::steady_clock::now();
        const std::int32_t next_tok = target_.decode_greedy_single(pending_token_, pos_);
        const auto t_ver1 = std::chrono::steady_clock::now();
        const double verify_ms =
            std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();

        last_round_history_len_before_ = committed_history_.size();
        last_round_start_pos_ = pos_;
        last_round_accepted_ = 0;
        last_round_used_replay_ = false;
        last_round_batch_.assign(1u, pending_token_);
        last_round_valid_ = true;

        pos_ += 1u;
        pending_token_ = next_tok;
        draft_.set_pending_tap_tokens(1u);
        suffix_drafter_.append(next_tok);
        committed_history_.push_back(next_tok);

        std::uint32_t next_k = adaptive_k_.current_k();
        if (next_k == 0u) {
            next_k = adaptive_k_.observe_fallback_token(hit_rate);
        }

        result.emitted.push_back(next_tok);
        result.k_used = 0;
        result.used_fallback = true;
        fallback_rounds_ += 1u;

        stats_.record_round(/*offered=*/0u, /*accepted_in_round=*/0u,
                            /*emitted_in_round=*/1u, /*is_fallback=*/true,
                            next_k, draft_ms, verify_ms, 0.0);

        dflash2_stats_.rounds += 1u;
        dflash2_stats_.emitted_tokens += 1u;
        dflash2_stats_.draft_ms += draft_ms;
        dflash2_stats_.verify_ms += verify_ms;
        return result;
    };

    // Adaptive K == 0 or only 1 token remaining -> M=1 decode (skips draft completely).
    if (k_cap == 0u) {
        return run_fallback(0.0);
    }

    // 1. Try SuffixDrafter first (0 ms, 0 GPU cost).
    const auto t_draft0 = std::chrono::steady_clock::now();
    std::vector<std::int32_t> drafts;
    bool used_suffix = false;
    bool used_dflash2 = false;

    const std::uint32_t suffix_cap = std::min(k_cap, suffix_drafter_.config().max_k);
    if (suffix_cap > 0u) {
        suffix_scratch_.resize(suffix_cap);
        const std::size_t n_suffix = suffix_drafter_.draft(suffix_cap, suffix_scratch_);
        if (n_suffix > 0u) {
            drafts.assign(suffix_scratch_.begin(),
                          suffix_scratch_.begin() + static_cast<std::ptrdiff_t>(n_suffix));
            used_suffix = true;
        }
    }

    // 2. Fall back to DFlash2Runner on suffix miss.
    if (!used_suffix) {
        const std::uint32_t df_cap = std::min(k_cap, draft_.max_draft_tokens());
        if (df_cap > 0u) {
            drafts = draft_.draft_block(pending_token_, pos_, df_cap);
            if (drafts.size() > df_cap) {
                drafts.resize(df_cap);
            }
            if (!drafts.empty()) {
                used_dflash2 = true;
            }
        }
    }
    const auto t_draft1 = std::chrono::steady_clock::now();
    const double draft_ms =
        std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count();

    if (drafts.empty()) {
        return run_fallback(draft_ms);
    }

    // 3. Batched M = K + 1 verify with lazy greedy exit and ReplaySSM rollback.
    const std::uint32_t actual_k = static_cast<std::uint32_t>(drafts.size());
    batch_scratch_.clear();
    batch_scratch_.push_back(pending_token_);
    batch_scratch_.insert(batch_scratch_.end(), drafts.begin(), drafts.end());

    const auto t_ver0 = std::chrono::steady_clock::now();
    target_.forward_verify_batch(batch_scratch_, pos_);
    const auto batched_argmax = target_.greedy_rows(actual_k + 1u);
    GreedyVerifyOutcome outcome;
    if (batched_argmax.size() >= static_cast<std::size_t>(actual_k) + 1u) {
        outcome = verify_greedy_speculative_tokens(drafts, batched_argmax);
    } else {
        outcome = verify_greedy_speculative_lazy(
            drafts, [&](std::uint32_t row) -> std::int32_t {
                return target_.greedy_at_row(row);
            });
    }
    const auto t_ver1 = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();

    const std::uint32_t accepted = outcome.accepted;
    const std::int32_t bonus_tok = outcome.bonus_token;
    result.emitted = std::move(outcome.emitted);
    result.drafted = actual_k;
    result.accepted = accepted;
    result.k_used = actual_k;
    result.used_suffix = used_suffix;
    result.used_dflash2 = used_dflash2;

    // Only reload accepted draft-token misses from NVMe in the background when
    // DFlash 2 drafted (giving ~22-28 ms of idle SSD overlap); skip duplicate
    // NVMe reloads on fast SuffixDrafter hits (~0.5 ms) so the next verify's
    // PLE gather and Layer 0..39 reads are never stalled.
    target_.admit_accepted_verify_experts(accepted + 1u, /*allow_bg_reload=*/!used_suffix);
    draft_.set_pending_tap_tokens(accepted + 1u);

    double rollback_ms = 0.0;
    if (accepted < actual_k) {
        const auto t_rb0 = std::chrono::steady_clock::now();
        target_.rollback_replay_to(accepted + 1u);
        const auto t_rb1 = std::chrono::steady_clock::now();
        rollback_ms = std::chrono::duration<double, std::milli>(t_rb1 - t_rb0).count();
        result.rolled_back = true;
    } else {
        target_.commit_replay();
    }

    last_round_history_len_before_ = committed_history_.size();
    last_round_start_pos_ = pos_;
    last_round_accepted_ = accepted;
    last_round_used_replay_ = true;
    last_round_batch_ = batch_scratch_;
    last_round_valid_ = true;

    for (const std::int32_t tok : result.emitted) {
        suffix_drafter_.append(tok);
        committed_history_.push_back(tok);
    }

    pos_ += accepted + 1u;
    pending_token_ = bonus_tok;

    if (used_suffix) {
        suffix_hit_rounds_ += 1u;
    } else if (used_dflash2) {
        dflash2_rounds_ += 1u;
    }

    // Update AdaptiveDraftController on DFlash 2 rounds so free suffix hits
    // do not skew DFlash 2's acceptance-length estimate.
    const std::uint32_t next_k =
        used_dflash2 ? adaptive_k_.observe(actual_k, accepted, hit_rate)
                     : adaptive_k_.current_k();

    stats_.record_round(actual_k, accepted,
                        static_cast<std::uint32_t>(result.emitted.size()),
                        /*is_fallback=*/false, next_k,
                        draft_ms, verify_ms, rollback_ms);

    dflash2_stats_.rounds += 1u;
    dflash2_stats_.drafted_tokens += actual_k;
    dflash2_stats_.accepted_tokens += accepted;
    dflash2_stats_.emitted_tokens += static_cast<std::uint64_t>(result.emitted.size());
    dflash2_stats_.draft_ms += draft_ms;
    dflash2_stats_.verify_ms += verify_ms;
    dflash2_stats_.rollback_ms += rollback_ms;
    return result;
}

void DFlash2Speculator::rebuild_suffix_drafter_to_kept_history(std::size_t kept_len) {
    if (kept_len < committed_history_.size()) {
        committed_history_.resize(kept_len);
    }
    suffix_drafter_.reset();
    suffix_drafter_.append(committed_history_);
}

std::uint32_t DFlash2Speculator::rollback_emitted_tail(std::uint32_t keep_emitted) {
    if (!last_round_valid_ || keep_emitted >= last_round_accepted_) {
        return pos_;
    }
    const std::uint32_t new_pos = last_round_start_pos_ + keep_emitted + 1u;
    if (last_round_used_replay_) {
        target_.rollback_replay_to(keep_emitted + 1u);
    }
    // Reset DFlash 2 SWA KV ring so no stale future context remains.
    draft_.reset();
    // Trim suffix drafter history back to [prefix..., anchor, d_0..d_{keep_emitted}].
    const std::size_t kept_history_len =
        last_round_history_len_before_ + static_cast<std::size_t>(keep_emitted) + 1u;
    rebuild_suffix_drafter_to_kept_history(kept_history_len);

    pos_ = new_pos;
    if (keep_emitted + 1u < last_round_batch_.size()) {
        pending_token_ = last_round_batch_[static_cast<std::size_t>(keep_emitted) + 1u];
    }
    last_round_accepted_ = keep_emitted;
    last_round_valid_ = false;
    return new_pos;
}

// --- DFlash2RunnerAdapter ---------------------------------------------------

std::vector<std::int32_t> DFlash2RunnerAdapter::draft_block(std::int32_t anchor_token,
                                                            std::uint32_t anchor_pos,
                                                            std::uint32_t draft_k) {
    if (!tap_.configured() || tap_.captured_tokens() == 0u || draft_k == 0u) {
        return {};
    }
    const std::uint32_t k = std::min(draft_k, runner_.config().max_draft_tokens());
    if (k == 0u) {
        return {};
    }
    const std::uint32_t avail = tap_.captured_tokens();
    const std::uint32_t keep = (pending_tap_tokens_ > 0u) ? std::min(pending_tap_tokens_, avail) : avail;
    auto res = runner_.draft_block(anchor_token, tap_, keep, anchor_pos, k);
    pending_tap_tokens_ = 0u;
    return std::move(res.tokens);
}

// --- Qwen35DFlash2TargetAdapter ---------------------------------------------

std::uint32_t Qwen35DFlash2TargetAdapter::current_seq_len() const noexcept {
    return state_.current_seq_len;
}

void Qwen35DFlash2TargetAdapter::forward_verify_batch(std::span<const std::int32_t> tokens,
                                                      std::uint32_t start_pos) {
    runner_.replay_rollback().ensure_for_state(state_, max_verify_tokens_);
    runner_.replay_rollback().begin_verify(state_, static_cast<std::uint32_t>(tokens.size()));
    runner_.forward_verify_batch(tokens, start_pos, state_, /*no_admit=*/true,
                                 /*record_replay=*/true);
}

std::int32_t Qwen35DFlash2TargetAdapter::greedy_at_row(std::uint32_t row) {
    runner_.run_lm_head_wait(row);
    return spec_argmax(std::span<const float>(runner_.logits_ptr(), runner_.vocab_size()));
}

std::vector<std::int32_t> Qwen35DFlash2TargetAdapter::greedy_rows(std::uint32_t n_rows) {
    return runner_.greedy_verify_rows(n_rows);
}

std::size_t Qwen35DFlash2TargetAdapter::admit_accepted_verify_experts(
    std::uint32_t accepted_tokens, bool /*allow_bg_reload*/) {
    return runner_.admit_accepted_verify_experts(accepted_tokens);
}

void Qwen35DFlash2TargetAdapter::rollback_replay_to(std::uint32_t accepted_tokens) {
    runner_.rollback_replay_to(state_, accepted_tokens);
}

void Qwen35DFlash2TargetAdapter::commit_replay() {
    runner_.replay_rollback().commit();
}

std::int32_t Qwen35DFlash2TargetAdapter::decode_greedy_single(std::int32_t token,
                                                               std::uint32_t pos) {
    const auto cands = runner_.decode_step(token, pos, state_, /*top_k=*/1);
    if (cands.empty()) {
        throw std::runtime_error("Qwen35DFlash2TargetAdapter: decode_step returned no candidates");
    }
    return static_cast<std::int32_t>(cands[0].token_id);
}

double Qwen35DFlash2TargetAdapter::expert_cache_hit_rate() const noexcept {
    if (expert_cache_ == nullptr) {
        return -1.0;
    }
    const auto st = expert_cache_->stats();
    const std::uint64_t total = st.hits + st.misses;
    return total > 0u ? st.hit_rate() : -1.0;
}

// --- Qwen4ExpDFlash2TargetAdapter -------------------------------------------

Qwen4ExpDFlash2TargetAdapter::Qwen4ExpDFlash2TargetAdapter(
    Qwen4ExpMetalRunner& runner,
    Qwen4ExpMetalState& state,
    std::uint32_t max_verify_tokens,
    const ExpertCache* expert_cache) noexcept
    : runner_(runner),
      state_(state),
      max_verify_tokens_(max_verify_tokens),
      expert_cache_(expert_cache) {
    // Disable embedded nextn MTP Head whenever DFlash 2 is attached (#325).
    runner_.set_nextn_enabled(false);
}

std::uint32_t Qwen4ExpDFlash2TargetAdapter::current_seq_len() const noexcept {
    return state_.prefix.current_seq_len;
}

void Qwen4ExpDFlash2TargetAdapter::forward_verify_batch(std::span<const std::int32_t> tokens,
                                                         std::uint32_t start_pos) {
    const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
    if (max_verify_tokens_ > 0u && n > max_verify_tokens_) {
        throw std::invalid_argument(
            "Qwen4ExpDFlash2TargetAdapter::forward_verify_batch: batch exceeds max_verify_tokens");
    }
    runner_.ensure_decode_pages(state_, start_pos + n);
    batch_logits_.clear();
    last_verify_rows_ = n;
    batch_greedy_ = runner_.eval_greedy_verify_batch(
        tokens, state_, start_pos, batch_streams_,
        /*no_admit=*/true, /*record_replay=*/true);
}

std::span<const float> Qwen4ExpDFlash2TargetAdapter::last_batch_logits() const noexcept {
    if (!batch_logits_.empty()) {
        return batch_logits_;
    }
    return runner_.last_verify_logits_span(last_verify_rows_);
}

std::int32_t Qwen4ExpDFlash2TargetAdapter::greedy_at_row(std::uint32_t row) {
    if (row < batch_greedy_.size()) {
        return batch_greedy_[row];
    }
    const std::size_t vocab = runner_.config().vocab_size;
    const std::size_t off = static_cast<std::size_t>(row) * vocab;
    if (off + vocab > batch_logits_.size()) {
        throw std::out_of_range("Qwen4ExpDFlash2TargetAdapter::greedy_at_row: row out of range");
    }
    return spec_argmax(std::span<const float>(batch_logits_.data() + off, vocab));
}

std::vector<std::int32_t> Qwen4ExpDFlash2TargetAdapter::greedy_rows(std::uint32_t n_rows) {
    if (batch_greedy_.size() >= n_rows) {
        return std::vector<std::int32_t>(batch_greedy_.begin(),
                                         batch_greedy_.begin() + static_cast<std::ptrdiff_t>(n_rows));
    }
    const std::size_t vocab = runner_.config().vocab_size;
    std::vector<std::int32_t> out(n_rows);
    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * vocab;
        if (off + vocab > batch_logits_.size()) {
            throw std::out_of_range("Qwen4ExpDFlash2TargetAdapter::greedy_rows: row out of range");
        }
        out[r] = spec_argmax(std::span<const float>(batch_logits_.data() + off, vocab));
    }
    return out;
}

std::size_t Qwen4ExpDFlash2TargetAdapter::admit_accepted_verify_experts(
    std::uint32_t accepted_tokens, bool allow_bg_reload) {
    return runner_.admit_accepted_verify_experts(accepted_tokens, allow_bg_reload);
}

void Qwen4ExpDFlash2TargetAdapter::rollback_replay_to(std::uint32_t accepted_tokens) {
    runner_.rollback_replay_to(state_, accepted_tokens);
    const std::size_t H =
        static_cast<std::size_t>(runner_.config().hyper_connection_count) *
        runner_.config().d_model;
    if (accepted_tokens > 0u) {
        const std::size_t row_off = static_cast<std::size_t>(accepted_tokens - 1u) * H;
        if (row_off + H <= batch_streams_.size()) {
            state_.last_streams.assign(batch_streams_.data() + row_off,
                                       batch_streams_.data() + row_off + H);
        }
    }
}

void Qwen4ExpDFlash2TargetAdapter::commit_replay() {
    runner_.replay_rollback().commit();
}

std::int32_t Qwen4ExpDFlash2TargetAdapter::decode_greedy_single(std::int32_t token,
                                                                  std::uint32_t pos) {
    runner_.ensure_decode_pages(state_, pos + 1u);
    const std::int32_t one[1] = {token};
    const auto top = runner_.eval_topk_f32(std::span<const std::int32_t>(one, 1), state_, pos, 1u);
    if (top.empty()) {
        throw std::runtime_error("Qwen4ExpDFlash2TargetAdapter: eval_topk_f32 returned empty");
    }
    return static_cast<std::int32_t>(top[0].token_id);
}

double Qwen4ExpDFlash2TargetAdapter::expert_cache_hit_rate() const noexcept {
    if (expert_cache_ == nullptr) {
        return -1.0;
    }
    const auto st = expert_cache_->stats();
    const std::uint64_t total = st.hits + st.misses;
    return total > 0u ? st.hit_rate() : -1.0;
}

} // namespace m1infer::core
