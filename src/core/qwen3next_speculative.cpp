#include <m1infer/core/qwen3next_speculative.hpp>

#include <m1infer/core/stage_profiler.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace m1infer::core {

namespace {

std::size_t qwen35_kv_row_bytes(const metal::PagedAttentionConfig& acfg) {
    if (acfg.kv_type == metal::KvQuantType::Q8_0) {
        return static_cast<std::size_t>(acfg.d_head / 32u) * 34u;
    }
    return static_cast<std::size_t>(acfg.d_head) * sizeof(std::uint16_t);
}

void zero_qwen35_kv_pool_range(const metal::PagedAttentionConfig& acfg,
                               void* pool_base,
                               const std::uint32_t* page_table,
                               std::uint32_t begin_tok,
                               std::uint32_t end_tok) {
    if (!pool_base || !page_table || begin_tok >= end_tok) {
        return;
    }
    const std::size_t row_bytes = qwen35_kv_row_bytes(acfg);
    const std::size_t page_stride = metal::PagedAttention::kv_page_bytes(acfg);
    const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
    std::uint32_t pos = begin_tok;
    while (pos < end_tok) {
        const std::uint32_t lpage = pos / acfg.page_tokens;
        const std::uint32_t slot_begin = pos % acfg.page_tokens;
        const std::uint32_t count = std::min(acfg.page_tokens - slot_begin, end_tok - pos);
        const std::uint32_t pid = page_table[lpage];
        auto* dst_page =
            static_cast<std::uint8_t*>(pool_base) + static_cast<std::size_t>(pid) * page_stride;
        for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
            auto* dst = dst_page + static_cast<std::size_t>(h) * head_stride +
                        static_cast<std::size_t>(slot_begin) * row_bytes;
            std::memset(dst, 0, static_cast<std::size_t>(count) * row_bytes);
        }
        pos += count;
    }
}

} // namespace

Qwen3NextAdaptiveK::Qwen3NextAdaptiveK(std::uint32_t initial_k, std::uint32_t max_k)
    : initial_k_(std::max(1u, std::min(initial_k, std::max(1u, max_k)))),
      max_k_(std::max(1u, max_k)),
      current_(initial_k_) {}

std::uint32_t Qwen3NextAdaptiveK::next_after_round(std::uint32_t accepted,
                                                   std::uint32_t offered) noexcept {
    if (offered == 0) {
        return current_;
    }
    if (accepted >= offered) {
        current_ = std::min(max_k_, current_ + 1u);
    } else {
        current_ = std::clamp<std::uint32_t>(accepted + 1u, 1u, max_k_);
    }
    return current_;
}

Qwen35KvTailRollback rollback_qwen35_kv_tail_bases(const Qwen35Config& cfg,
                                                    ActivePrefixState& state,
                                                    std::uint32_t new_len,
                                                    std::span<void* const> k_bases,
                                                    std::span<void* const> v_bases) {
    if (new_len > state.current_seq_len) {
        throw std::invalid_argument(
            "rollback_qwen35_kv_tail_bases: new_len exceeds current_seq_len");
    }
    if (state.current_seq_len > state.max_seq_len()) {
        throw std::invalid_argument(
            "rollback_qwen35_kv_tail_bases: current_seq_len exceeds capacity");
    }
    Qwen35KvTailRollback out;
    out.old_len = state.current_seq_len;
    out.new_len = new_len;
    out.tokens_rolled_back = state.current_seq_len - new_len;
    const metal::PagedAttentionConfig acfg = cfg.attn_config(state.kv_type);
    out.first_page = acfg.page_tokens > 0 ? new_len / acfg.page_tokens : 0u;
    out.last_page = (out.tokens_rolled_back > 0 && acfg.page_tokens > 0)
                        ? (state.current_seq_len - 1u) / acfg.page_tokens
                        : out.first_page;
    if (out.tokens_rolled_back == 0) {
        return out;
    }

    if (k_bases.size() != state.attn_kv.size() || v_bases.size() != state.attn_kv.size()) {
        throw std::invalid_argument("rollback_qwen35_kv_tail_bases: pool base count mismatch");
    }
    const auto* page_table = static_cast<const std::uint32_t*>(state.page_table_buf.contents());
    for (std::size_t i = 0; i < state.attn_kv.size(); ++i) {
        zero_qwen35_kv_pool_range(acfg, k_bases[i], page_table, new_len, state.current_seq_len);
        zero_qwen35_kv_pool_range(acfg, v_bases[i], page_table, new_len, state.current_seq_len);
    }
    state.current_seq_len = new_len;
    return out;
}

Qwen35KvTailRollback rollback_qwen35_kv_tail(const Qwen35Config& cfg,
                                              ActivePrefixState& state,
                                              std::uint32_t new_len) {
    std::vector<void*> k_bases;
    std::vector<void*> v_bases;
    k_bases.reserve(state.attn_kv.size());
    v_bases.reserve(state.attn_kv.size());
    for (auto& kv : state.attn_kv) {
        if (kv.k_pages.size() == 0 || kv.v_pages.size() == 0) {
            throw std::invalid_argument(
                "rollback_qwen35_kv_tail: pool-backed state must use Qwen35PrefixPool::rollback_kv_tail");
        }
        k_bases.push_back(kv.k_pages.contents());
        v_bases.push_back(kv.v_pages.contents());
    }
    return rollback_qwen35_kv_tail_bases(cfg, state, new_len, k_bases, v_bases);
}

Qwen35PrefixPool::KvTailRollback Qwen35PrefixPool::rollback_kv_tail(ActivePrefixState& state,
                                                                    std::uint32_t new_len) {
    std::vector<void*> k_bases;
    std::vector<void*> v_bases;
    k_bases.reserve(k_pools_.size());
    v_bases.reserve(v_pools_.size());
    for (std::size_t i = 0; i < k_pools_.size(); ++i) {
        k_bases.push_back(k_pools_[i].contents());
        v_bases.push_back(v_pools_[i].contents());
    }
    const auto r = rollback_qwen35_kv_tail_bases(cfg_, state, new_len, k_bases, v_bases);
    return KvTailRollback{r.old_len, r.new_len, r.tokens_rolled_back, r.first_page, r.last_page};
}

Qwen3NextExternalDraftSpeculator::Qwen3NextExternalDraftSpeculator(
    Qwen35MoeRunner& target,
    Qwen2DraftRunner& draft,
    RollbackFn kv_rollback_fn,
    std::vector<std::int32_t>* draft_history)
    : target_(target),
      draft_(draft),
      kv_rollback_fn_(std::move(kv_rollback_fn)),
      draft_history_(draft_history) {
    if (!kv_rollback_fn_) {
        throw std::invalid_argument(
            "Qwen3NextExternalDraftSpeculator: kv_rollback_fn must not be empty");
    }
}

std::uint32_t Qwen3NextExternalDraftSpeculator::draft_max_context(
    const Qwen2DraftRunner& draft) noexcept {
    const std::uint32_t allocated_cap =
        draft.kv_state().max_pages * draft.config().page_tokens;
    if (allocated_cap == 0) {
        return draft.config().context_length;
    }
    return draft.config().context_length > 0
               ? std::min(draft.config().context_length, allocated_cap)
               : allocated_cap;
}

bool Qwen3NextExternalDraftSpeculator::can_speculate_for_prompt(
    const Qwen2DraftRunner& draft,
    std::uint32_t prompt_len) noexcept {
    const std::uint32_t cap = draft_max_context(draft);
    return prompt_len + 2u <= cap;
}

void Qwen3NextExternalDraftSpeculator::reset(std::span<const std::int32_t> prefix_tokens,
                                             std::int32_t last_token,
                                             std::uint32_t seq_len) {
    const std::uint32_t max_ctx = draft_max_context(draft_);
    if (prefix_tokens.size() > max_ctx) {
        throw std::invalid_argument(
            "Qwen3NextExternalDraftSpeculator::reset: prefix exceeds draft KV capacity");
    }
    adaptive_.reset();
    stats_ = {};
    last_token_ = last_token;
    seq_len_ = seq_len;
    last_round_start_seq_len_ = seq_len;
    last_round_emitted_count_ = 0;
    started_ = true;
    last_round_active_ = false;

    auto& hist = history();
    if (hist.size() != draft_.current_seq_len()) {
        // External modification or fresh owned history: reset conservatively.
        if (draft_.current_seq_len() > 0) {
            (void)draft_.rollback_kv(0);
        } else {
            draft_.reset();
        }
        hist.clear();
    }

    std::size_t lcp = 0;
    const std::size_t min_len = std::min(hist.size(), prefix_tokens.size());
    while (lcp < min_len && hist[lcp] == prefix_tokens[lcp]) {
        ++lcp;
    }

    if (lcp < hist.size()) {
        (void)draft_.rollback_kv(static_cast<std::uint32_t>(lcp));
        hist.resize(lcp);
    }
    stats_.draft_prefix_reused_tokens = lcp;

    if (lcp < prefix_tokens.size()) {
        const auto suffix = prefix_tokens.subspan(lcp);
        const std::size_t max_chunk = 256;
        for (std::size_t off = 0; off < suffix.size(); off += max_chunk) {
            const std::size_t n = std::min(max_chunk, suffix.size() - off);
            draft_.forward_logits(suffix.subspan(off, n), {});
        }
        hist.insert(hist.end(), suffix.begin(), suffix.end());
        ++stats_.draft_resyncs;
    }
}

Qwen3NextSpeculativeRoundResult Qwen3NextExternalDraftSpeculator::step(
    ActivePrefixState& state,
    std::uint32_t emit_limit) {
    if (!started_) {
        throw std::logic_error(
            "Qwen3NextExternalDraftSpeculator::step: reset() must be called first");
    }
    Qwen3NextSpeculativeRoundResult round;
    if (emit_limit == 0) {
        return round;
    }
    if (state.current_seq_len != seq_len_) {
        throw std::runtime_error(
            "Qwen3NextExternalDraftSpeculator::step: target state length diverged from speculator");
    }

    const std::uint32_t target_k =
        std::min<std::uint32_t>(fixed_k_ > 0 ? fixed_k_ : adaptive_.current(),
                                kQwen3NextMaxDraftSteps);
    const std::uint32_t k = std::min(target_k, emit_limit - 1u);
    const std::uint32_t max_draft_ctx = draft_max_context(draft_);
    const std::uint32_t draft_cap =
        (max_draft_ctx > seq_len_ + 1u) ? (max_draft_ctx - seq_len_ - 1u) : 0u;
    const std::uint32_t effective_k = std::min(k, draft_cap);

    last_round_start_seq_len_ = seq_len_;
    last_round_emitted_count_ = 0;
    last_round_active_ = false;

    // Lazily allocate the shared GDN rollback snapshot (#239) only when
    // speculative decode is actually exercised.
    auto& gdn_snap = target_.rollback_snapshot();
    gdn_snap.ensure_for_state(state);
    gdn_snap.snapshot(state);

    // 1. Draft `effective_k` greedy tokens from Qwen2DraftRunner.
    const auto t_draft0 = std::chrono::steady_clock::now();
    std::vector<std::int32_t> drafts;
    auto& hist = history();
    if (effective_k > 0) {
        drafts = draft_.draft_tokens(last_token_, effective_k);
        // draft_tokens(last_token_, k) appended [last_token_, d_0, ..., d_{k-2}]
        // (total k tokens) into draft KV.
        hist.push_back(last_token_);
        for (std::uint32_t i = 0; i + 1u < drafts.size(); ++i) {
            hist.push_back(drafts[i]);
        }
    }
    const double draft_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_draft0)
                                .count();
    stats_.total_draft_ms += draft_ms;

    // 2. Build M = effective_k + 1 verify batch and run target verify.
    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1u + drafts.size());
    verify_tokens.push_back(last_token_);
    for (std::int32_t tok : drafts) {
        verify_tokens.push_back(tok);
    }

    const auto t_verify0 = std::chrono::steady_clock::now();
    const std::vector<std::int32_t> target_argmax =
        target_.verify_batch(verify_tokens, seq_len_, state);
    const double verify_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_verify0)
                                 .count();
    stats_.total_verify_ms += verify_ms;

    // 3. Exact greedy verification: accept longest matching prefix.
    std::uint32_t accepted = 0;
    while (accepted < drafts.size() && target_argmax[accepted] == drafts[accepted]) {
        round.emitted.push_back(drafts[accepted]);
        ++accepted;
    }
    const std::int32_t corrected = target_argmax[accepted];
    round.emitted.push_back(corrected);
    round.accepted_drafts = accepted;
    round.offered_drafts = static_cast<std::uint32_t>(drafts.size());
    round.bonus_token = (accepted == drafts.size());
    round.rolled_back = static_cast<std::uint32_t>(drafts.size()) - accepted;

    const std::uint32_t new_len = seq_len_ + accepted + 1u;

    // 4. Synchronize target (GDN + KV tail) and draft KV state.
    const auto t_rb0 = std::chrono::steady_clock::now();
    if (round.rolled_back > 0) {
        // First zero full-attention KV tail [new_len, seq_len_ + drafts.size() + 1).
        kv_rollback_fn_(state, new_len);
        // Restore GDN + conv1d snapshot to S_0 and replay ONLY the accepted
        // prefix's captured GDN inputs (`accepted + 1` tokens) in one command
        // buffer (zero MoE/attention replay). Keep gdn_snap active until the
        // next step() so rollback_last_round() can handle mid-round stops.
        gdn_snap.restore(state);
        target_.replay_gdn_from_captured(accepted + 1u, seq_len_, state);
        // Truncate draft KV tail in place to new_len.
        // Draft KV currently holds [prefix, last_token_, d_0, ..., d_{k-2}]
        // (length seq_len_ + k). Since accepted < k, new_len <= seq_len_ + k.
        if (draft_.current_seq_len() > new_len) {
            (void)draft_.rollback_kv(new_len);
        }
        if (hist.size() > new_len) {
            hist.resize(new_len);
        }
        StageProfiler::instance().lap("spec.rollback_cpu");
    } else {
        // Draft KV needs the final token of the accepted run so that its
        // sequence length equals new_len (matching target), provided there is
        // still capacity in the draft KV pool.
        if (draft_.current_seq_len() + 1u <= max_draft_ctx) {
            const std::int32_t tok = drafts.empty() ? last_token_ : drafts.back();
            draft_.forward_logits(std::span<const std::int32_t>(&tok, 1), {});
            hist.push_back(tok);
        }
    }
    const double rb_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_rb0)
                             .count();
    stats_.total_rollback_ms += rb_ms;

    last_token_ = corrected;
    seq_len_ = new_len;
    last_round_emitted_count_ = static_cast<std::uint32_t>(round.emitted.size());
    last_round_active_ = true;
    if (round.offered_drafts > 0) {
        adaptive_.next_after_round(accepted, round.offered_drafts);
    }

    ++stats_.rounds;
    if (round.offered_drafts > 0) {
        ++stats_.draft_rounds;
    }
    stats_.drafts_offered += round.offered_drafts;
    stats_.drafts_accepted += round.accepted_drafts;
    stats_.tokens_emitted += round.emitted.size();
    if (round.rolled_back > 0) {
        ++stats_.rollbacks;
        stats_.tokens_rolled_back += round.rolled_back;
    }
    return round;
}

void Qwen3NextExternalDraftSpeculator::rollback_last_round(ActivePrefixState& state,
                                                           std::uint32_t keep_emitted) {
    if (!last_round_active_) {
        return;
    }
    if (keep_emitted > last_round_emitted_count_) {
        throw std::invalid_argument(
            "Qwen3NextExternalDraftSpeculator::rollback_last_round: keep_emitted out of range");
    }
    const std::uint32_t target_len = last_round_start_seq_len_ + keep_emitted + 1u;
    if (target_len < state.current_seq_len) {
        kv_rollback_fn_(state, target_len);
        auto& gdn_snap = target_.rollback_snapshot();
        gdn_snap.rollback_to(state, keep_emitted + 1u, [&](std::uint32_t adv) {
            target_.replay_gdn_from_captured(adv, last_round_start_seq_len_, state);
        });
    } else {
        target_.rollback_snapshot().discard();
    }
    if (draft_.current_seq_len() > target_len) {
        (void)draft_.rollback_kv(target_len);
    }
    auto& hist = history();
    if (hist.size() > target_len) {
        hist.resize(target_len);
    }
    seq_len_ = target_len;
    last_round_active_ = false;
}

} // namespace m1infer::core
