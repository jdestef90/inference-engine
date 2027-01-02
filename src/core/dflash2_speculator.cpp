#include <m1infer/core/dflash2_speculator.hpp>

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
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
    if (replay_pending_commit_) {
        target_.commit_replay();
        replay_pending_commit_ = false;
    }
    last_round_start_pos_ = 0;
    last_round_accepted_ = 0;
    last_round_history_len_before_ = 0;
    last_round_batch_.clear();
    initialized_ = true;
}

void DFlash2Speculator::set_sampling(const SamplingParams* params,
                                     std::mt19937_64* rng) noexcept {
    sampling_ = params;
    rng_ = rng;
    target_.set_verify_top_k(use_sampled_verify() ? static_cast<std::uint32_t>(kDefaultTopK) : 1u);
}

bool DFlash2Speculator::use_sampled_verify() const noexcept {
    if (sampling_ == nullptr || rng_ == nullptr) {
        return false;
    }
    return sampling_->temperature > 0.0f ||
           sampling_->repeat_penalty != 1.0f ||
           sampling_->presence_penalty != 0.0f ||
           sampling_->frequency_penalty != 0.0f;
}

DFlash2SpecRoundResult DFlash2Speculator::step(std::uint32_t max_new_tokens) {
    if (!initialized_) {
        throw std::logic_error("DFlash2Speculator::step: reset() has not been called");
    }
    if (replay_pending_commit_) {
        target_.commit_replay();
        replay_pending_commit_ = false;
    }
    DFlash2SpecRoundResult result;
    if (max_new_tokens == 0u) {
        return result;
    }

    const std::uint32_t current_k = adaptive_k_.current_k();
    const std::uint32_t k_cap = std::min(current_k, max_new_tokens - 1u);
    const double hit_rate = target_.expert_cache_hit_rate();
    const bool sampled_mode = use_sampled_verify();
    const std::uint32_t verify_k = static_cast<std::uint32_t>(kDefaultTopK);

    auto run_fallback = [&](double draft_ms) -> DFlash2SpecRoundResult {
        const auto t_ver0 = std::chrono::steady_clock::now();
        std::int32_t next_tok = 0;
        if (sampled_mode) {
            const auto cands = target_.decode_topk_single(pending_token_, pos_, verify_k);
            if (!cands.empty()) {
                next_tok = Sampler::sample(cands, *sampling_, committed_history_, *rng_).token_id;
            } else {
                next_tok = target_.decode_greedy_single(pending_token_, pos_);
            }
        } else {
            next_tok = target_.decode_greedy_single(pending_token_, pos_);
        }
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
    std::vector<std::vector<TokenProb>> draft_slot_probs;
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
            if (sampled_mode) {
                auto sampled = draft_.draft_block_sampled(
                    pending_token_, pos_, df_cap, *sampling_, *rng_, committed_history_);
                drafts = std::move(sampled.tokens);
                draft_slot_probs = std::move(sampled.slot_probs);
            } else {
                drafts = draft_.draft_block(pending_token_, pos_, df_cap);
            }
            if (drafts.size() > df_cap) {
                drafts.resize(df_cap);
            }
            if (draft_slot_probs.size() > drafts.size()) {
                draft_slot_probs.resize(drafts.size());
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

    // 3. Batched M = K + 1 verify (exact greedy or lossless Leviathan rejection sampling).
    const std::uint32_t actual_k = static_cast<std::uint32_t>(drafts.size());
    batch_scratch_.clear();
    batch_scratch_.push_back(pending_token_);
    batch_scratch_.insert(batch_scratch_.end(), drafts.begin(), drafts.end());

    const auto t_ver0 = std::chrono::steady_clock::now();
    target_.forward_verify_batch(batch_scratch_, pos_);
    GreedyVerifyOutcome outcome;
    if (sampled_mode) {
        const auto flat_topk = target_.topk_rows(actual_k + 1u, verify_k);
        const std::size_t n_rows = static_cast<std::size_t>(actual_k) + 1u;
        if (!flat_topk.empty() && (flat_topk.size() % n_rows) == 0u) {
            const std::size_t row_k = flat_topk.size() / n_rows;
            // Build token-by-token recent window for exact repeat/presence/frequency penalties.
            std::vector<std::int32_t> step_recent;
            const std::size_t keep_recent = sampling_->repeat_last_n;
            if (keep_recent > 0u && !committed_history_.empty()) {
                const std::size_t start = committed_history_.size() > keep_recent
                                              ? (committed_history_.size() - keep_recent)
                                              : 0u;
                step_recent.assign(
                    committed_history_.begin() + static_cast<std::ptrdiff_t>(start),
                    committed_history_.end());
                step_recent.reserve(step_recent.size() + actual_k);
            }
            outcome.emitted.reserve(n_rows);
            bool rejected = false;
            for (std::uint32_t i = 0; i < actual_k; ++i) {
                const std::span<const metal::TopKCandidate> row_cands(
                    flat_topk.data() + static_cast<std::size_t>(i) * row_k, row_k);
                const auto p_dist = Sampler::compute_distribution(row_cands, *sampling_, step_recent);
                const std::span<const TokenProb> q_dist =
                    (i < draft_slot_probs.size())
                        ? std::span<const TokenProb>(draft_slot_probs[i])
                        : std::span<const TokenProb>{};
                const auto step_res =
                    Sampler::verify_speculative_step(p_dist, drafts[i], q_dist, *rng_);
                outcome.emitted.push_back(step_res.token_id);
                if (step_res.accepted) {
                    outcome.accepted += 1u;
                    if (keep_recent > 0u) {
                        step_recent.push_back(step_res.token_id);
                    }
                } else {
                    outcome.bonus_token = step_res.token_id;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const std::span<const metal::TopKCandidate> bonus_cands(
                    flat_topk.data() + static_cast<std::size_t>(actual_k) * row_k, row_k);
                const auto bonus_dist =
                    Sampler::compute_distribution(bonus_cands, *sampling_, step_recent);
                outcome.bonus_token = Sampler::sample_from_distribution(bonus_dist, *rng_);
                outcome.emitted.push_back(outcome.bonus_token);
            }
        } else {
            const auto batched_argmax = target_.greedy_rows(actual_k + 1u);
            if (batched_argmax.size() >= n_rows) {
                outcome = verify_greedy_speculative_tokens(drafts, batched_argmax);
            } else {
                outcome = verify_greedy_speculative_lazy(
                    drafts, [&](std::uint32_t row) -> std::int32_t {
                        return target_.greedy_at_row(row);
                    });
            }
        }
    } else {
        const auto batched_argmax = target_.greedy_rows(actual_k + 1u);
        if (batched_argmax.size() >= static_cast<std::size_t>(actual_k) + 1u) {
            outcome = verify_greedy_speculative_tokens(drafts, batched_argmax);
        } else {
            outcome = verify_greedy_speculative_lazy(
                drafts, [&](std::uint32_t row) -> std::int32_t {
                    return target_.greedy_at_row(row);
                });
        }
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
        replay_pending_commit_ = true;
    } else {
        // Defer commit_replay() until the next step/reset so mid-round stop-token
        // or reasoning-budget rollback_emitted_tail() still has an active replay record.
        replay_pending_commit_ = true;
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
    if (used_dflash2) {
        const double dg = draft_.last_draft_gpu_ms();
        const double sc = draft_.last_selector_cpu_ms();
        stats_.draft_gpu_ms += dg;
        stats_.selector_cpu_ms += sc;
        dflash2_stats_.draft_gpu_ms += dg;
        dflash2_stats_.selector_cpu_ms += sc;
    }
    if (const std::uint64_t uniq = target_.last_verify_union_unique(); uniq > 0u) {
        stats_.record_verify_union(uniq);
    }
    if (hit_rate >= 0.0) {
        stats_.expert_cache_hit_rate = hit_rate;
    }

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
        target_.commit_replay();
        replay_pending_commit_ = false;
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

bool DFlash2RunnerAdapter::run_draft_common(std::int32_t anchor_token,
                                            std::uint32_t anchor_pos,
                                            std::uint32_t draft_k,
                                            const SamplingParams* sampling,
                                            std::mt19937_64* rng,
                                            std::span<const std::int32_t> recent_tokens,
                                            DFlash2DraftResult& out) {
    last_draft_gpu_ms_ = 0.0;
    last_selector_cpu_ms_ = 0.0;
    if (!tap_.configured() || tap_.needs_reseed() || tap_.captured_tokens() == 0u ||
        draft_k == 0u) {
        return false;
    }
    const std::uint32_t k = std::min(draft_k, runner_.config().max_draft_tokens());
    if (k == 0u) {
        return false;
    }
    const std::uint32_t avail = tap_.captured_tokens();
    const std::uint32_t keep =
        (pending_tap_tokens_ > 0u) ? std::min(pending_tap_tokens_, avail) : avail;
    out = runner_.draft_block(anchor_token, tap_, keep, anchor_pos, k,
                              sampling, rng, recent_tokens);
    last_draft_gpu_ms_ = out.draft_gpu_ms;
    last_selector_cpu_ms_ = out.selector_cpu_ms;
    pending_tap_tokens_ = 0u;
    return true;
}

std::vector<std::int32_t> DFlash2RunnerAdapter::draft_block(std::int32_t anchor_token,
                                                            std::uint32_t anchor_pos,
                                                            std::uint32_t draft_k) {
    DFlash2DraftResult res;
    if (!run_draft_common(anchor_token, anchor_pos, draft_k, nullptr, nullptr, {}, res)) {
        return {};
    }
    return std::move(res.tokens);
}

DFlash2SampledDraft DFlash2RunnerAdapter::draft_block_sampled(
    std::int32_t anchor_token,
    std::uint32_t anchor_pos,
    std::uint32_t draft_k,
    const SamplingParams& sampling,
    std::mt19937_64& rng,
    std::span<const std::int32_t> recent_tokens) {
    DFlash2DraftResult res;
    if (!run_draft_common(anchor_token, anchor_pos, draft_k, &sampling, &rng, recent_tokens, res)) {
        return {};
    }
    return {std::move(res.tokens), std::move(res.slot_probs)};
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

std::vector<metal::TopKCandidate> Qwen35DFlash2TargetAdapter::topk_rows(std::uint32_t n_rows,
                                                                       std::uint32_t top_k) {
    return runner_.topk_verify_rows(n_rows, top_k);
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

std::vector<metal::TopKCandidate> Qwen35DFlash2TargetAdapter::decode_topk_single(
    std::int32_t token, std::uint32_t pos, std::uint32_t top_k) {
    const auto cands = runner_.decode_step(token, pos, state_, top_k);
    return std::vector<metal::TopKCandidate>(cands.begin(), cands.end());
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
    if (verify_top_k_ > 1u) {
        batch_topk_ = runner_.eval_topk_verify_batch(
            tokens, state_, start_pos, verify_top_k_, batch_streams_,
            /*no_admit=*/true, /*record_replay=*/true);
        batch_topk_width_ = (n > 0u && !batch_topk_.empty())
                                ? static_cast<std::uint32_t>(batch_topk_.size() / n)
                                : 0u;
        batch_greedy_.resize(n);
        for (std::uint32_t r = 0; r < n; ++r) {
            batch_greedy_[r] =
                (batch_topk_width_ > 0u)
                    ? static_cast<std::int32_t>(
                          batch_topk_[static_cast<std::size_t>(r) * batch_topk_width_].token_id)
                    : 0;
        }
    } else {
        batch_topk_.clear();
        batch_topk_width_ = 0u;
        batch_greedy_ = runner_.eval_greedy_verify_batch(
            tokens, state_, start_pos, batch_streams_,
            /*no_admit=*/true, /*record_replay=*/true);
    }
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

std::vector<metal::TopKCandidate> Qwen4ExpDFlash2TargetAdapter::topk_rows(std::uint32_t n_rows,
                                                                         std::uint32_t top_k) {
    if (batch_topk_width_ > 0u &&
        batch_topk_.size() >= static_cast<std::size_t>(n_rows) * batch_topk_width_) {
        const std::uint32_t keep = std::min(top_k, batch_topk_width_);
        if (keep == batch_topk_width_ &&
            batch_topk_.size() == static_cast<std::size_t>(n_rows) * batch_topk_width_) {
            return batch_topk_;
        }
        std::vector<metal::TopKCandidate> out;
        out.reserve(static_cast<std::size_t>(n_rows) * keep);
        for (std::uint32_t r = 0; r < n_rows; ++r) {
            const auto* row = batch_topk_.data() + static_cast<std::size_t>(r) * batch_topk_width_;
            out.insert(out.end(), row, row + keep);
        }
        return out;
    }
    return {};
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

std::vector<metal::TopKCandidate> Qwen4ExpDFlash2TargetAdapter::decode_topk_single(
    std::int32_t token, std::uint32_t pos, std::uint32_t top_k) {
    runner_.ensure_decode_pages(state_, pos + 1u);
    const std::int32_t one[1] = {token};
    return runner_.eval_topk_f32(std::span<const std::int32_t>(one, 1), state_, pos, top_k);
}

double Qwen4ExpDFlash2TargetAdapter::expert_cache_hit_rate() const noexcept {
    if (expert_cache_ == nullptr) {
        return -1.0;
    }
    const auto st = expert_cache_->stats();
    const std::uint64_t total = st.hits + st.misses;
    return total > 0u ? st.hit_rate() : -1.0;
}

// --- Gemma4MoeDFlash2TargetAdapter (#401) -----------------------------------

Gemma4MoeDFlash2TargetAdapter::Gemma4MoeDFlash2TargetAdapter(
    Gemma4MoeRunner& runner,
    ActivePrefixState& state,
    RollbackKvFn rollback_kv_fn,
    std::uint32_t max_verify_tokens,
    const ExpertCache* expert_cache) noexcept
    : runner_(runner),
      state_(state),
      rollback_kv_fn_(std::move(rollback_kv_fn)),
      max_verify_tokens_(max_verify_tokens),
      expert_cache_(expert_cache) {
    // Keep the runner's verify_admit_cache setting (default true, matching Spec 1)
    // so verify_batch takes the pipelined Mode-B path (pipeline_warm_cb_ +
    // shared_event_ I/O overlap) instead of synchronous per-layer waits and
    // duplicate post-verify NVMe re-reads (#405).
}

std::uint32_t Gemma4MoeDFlash2TargetAdapter::current_seq_len() const noexcept {
    return state_.current_seq_len;
}

void Gemma4MoeDFlash2TargetAdapter::forward_verify_batch(std::span<const std::int32_t> tokens,
                                                         std::uint32_t start_pos) {
    const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
    if (max_verify_tokens_ > 0u && n > max_verify_tokens_) {
        throw std::invalid_argument(
            "Gemma4MoeDFlash2TargetAdapter::forward_verify_batch: batch exceeds max_verify_tokens");
    }
    last_verify_start_pos_ = start_pos;
    last_verify_rows_ = n;
    const auto res = runner_.verify_batch(tokens, state_, start_pos);
    last_row_argmax_ = res.row_argmax;
    last_verify_union_unique_ = res.verify_union_unique;
}

std::int32_t Gemma4MoeDFlash2TargetAdapter::greedy_at_row(std::uint32_t row) {
    if (row >= last_row_argmax_.size()) {
        throw std::out_of_range("Gemma4MoeDFlash2TargetAdapter::greedy_at_row: row out of range");
    }
    return last_row_argmax_[row];
}

std::vector<std::int32_t> Gemma4MoeDFlash2TargetAdapter::greedy_rows(std::uint32_t n_rows) {
    if (n_rows > last_row_argmax_.size()) {
        throw std::invalid_argument(
            "Gemma4MoeDFlash2TargetAdapter::greedy_rows: n_rows exceeds last verify batch");
    }
    return std::vector<std::int32_t>(last_row_argmax_.begin(),
                                     last_row_argmax_.begin() + static_cast<std::ptrdiff_t>(n_rows));
}

std::vector<metal::TopKCandidate> Gemma4MoeDFlash2TargetAdapter::topk_rows(std::uint32_t n_rows,
                                                                           std::uint32_t top_k) {
    return runner_.topk_verify_rows(n_rows, top_k);
}

std::size_t Gemma4MoeDFlash2TargetAdapter::admit_accepted_verify_experts(
    std::uint32_t accepted_tokens, bool /*allow_bg_reload*/) {
    if (runner_.verify_admit_cache()) {
        // Already admitted during pipelined verify_batch; avoid redundant
        // post-verify cache scans and synchronous NVMe re-reads (#405).
        return 0u;
    }
    return runner_.admit_accepted_verify_experts(accepted_tokens);
}

void Gemma4MoeDFlash2TargetAdapter::rollback_replay_to(std::uint32_t accepted_tokens) {
    const std::uint32_t new_seq_len = last_verify_start_pos_ + accepted_tokens;
    if (rollback_kv_fn_) {
        rollback_kv_fn_(state_, new_seq_len);
    }
    state_.current_seq_len = new_seq_len;
    runner_.rollback_hidden_taps(new_seq_len);
}

void Gemma4MoeDFlash2TargetAdapter::commit_replay() {
    // Gemma-4 MoE has no recurrent SSM state; KV pages and taps are already
    // positioned at the accepted prefix.
}

std::int32_t Gemma4MoeDFlash2TargetAdapter::decode_greedy_single(std::int32_t token,
                                                                 std::uint32_t pos) {
    const auto cands = runner_.decode_step(token, pos, state_, /*top_k=*/1u);
    if (cands.empty()) {
        throw std::runtime_error("Gemma4MoeDFlash2TargetAdapter: decode_step returned no candidates");
    }
    return static_cast<std::int32_t>(cands[0].token_id);
}

std::vector<metal::TopKCandidate> Gemma4MoeDFlash2TargetAdapter::decode_topk_single(
    std::int32_t token, std::uint32_t pos, std::uint32_t top_k) {
    const auto cands = runner_.decode_step(token, pos, state_, top_k);
    return std::vector<metal::TopKCandidate>(cands.begin(), cands.end());
}

double Gemma4MoeDFlash2TargetAdapter::expert_cache_hit_rate() const noexcept {
    if (expert_cache_ == nullptr) {
        return -1.0;
    }
    const auto st = expert_cache_->stats();
    const std::uint64_t total = st.hits + st.misses;
    return total > 0u ? st.hit_rate() : -1.0;
}

} // namespace m1infer::core
