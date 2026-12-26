#include <m1infer/core/suffix_drafter.hpp>

#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/spec_policy.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace m1infer::core {

namespace {

bool is_power_of_two(std::uint32_t v) noexcept {
    return v != 0 && (v & (v - 1u)) == 0;
}

std::uint32_t round_up_pow2(std::uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    std::uint32_t p = 1u;
    while (p < v && p < (1u << 30)) {
        p <<= 1u;
    }
    return p;
}

inline std::uint64_t mix64(std::uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

} // namespace

// --- SuffixDrafter ----------------------------------------------------------

SuffixDrafter::SuffixDrafter(const SuffixDrafterConfig& cfg) : cfg_(cfg) {
    if (cfg_.min_n == 0) {
        throw std::invalid_argument("SuffixDrafter: min_n must be >= 1");
    }
    if (cfg_.max_n < cfg_.min_n) {
        throw std::invalid_argument("SuffixDrafter: max_n must be >= min_n");
    }
    if (!is_power_of_two(cfg_.max_history_tokens)) {
        cfg_.max_history_tokens = round_up_pow2(cfg_.max_history_tokens);
    }
    if (!is_power_of_two(cfg_.buckets_per_order)) {
        cfg_.buckets_per_order = round_up_pow2(cfg_.buckets_per_order);
    }
    history_mask_ = cfg_.max_history_tokens - 1u;
    bucket_mask_ = cfg_.buckets_per_order - 1u;
    n_orders_ = (cfg_.max_n - cfg_.min_n) + 1u;

    history_.assign(cfg_.max_history_tokens, 0);
    tables_.assign(static_cast<std::size_t>(n_orders_) * cfg_.buckets_per_order, Bucket{});
}

void SuffixDrafter::reset() noexcept {
    total_seen_ = 0;
    std::fill(tables_.begin(), tables_.end(), Bucket{});
}

std::int32_t SuffixDrafter::token_at(std::uint64_t logical_pos) const noexcept {
    return history_[static_cast<std::size_t>(logical_pos & history_mask_)];
}

std::uint64_t SuffixDrafter::hash_ngram(std::uint64_t end_pos, std::uint32_t n) const noexcept {
    std::uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(n) * 0xbf58476d1ce4e5b9ULL);
    for (std::uint32_t i = n; i > 0; --i) {
        const std::uint64_t tok = static_cast<std::uint32_t>(token_at(end_pos + 1u - i));
        h = mix64(h ^ (tok + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2)));
    }
    return h;
}

bool SuffixDrafter::ngram_matches(std::uint64_t end_a, std::uint64_t end_b, std::uint32_t n) const noexcept {
    for (std::uint32_t i = 0; i < n; ++i) {
        if (token_at(end_a - i) != token_at(end_b - i)) {
            return false;
        }
    }
    return true;
}

std::uint64_t SuffixDrafter::resolve_pos(std::uint32_t encoded_pos) const noexcept {
    if (encoded_pos == kEmptyPos) {
        return UINT64_MAX;
    }
    // Reconstruct the most recent logical position <= total_seen_ with matching low 32 bits.
    const std::uint64_t hi = total_seen_ & ~0xFFFFFFFFULL;
    std::uint64_t candidate = hi | static_cast<std::uint64_t>(encoded_pos);
    if (candidate >= total_seen_) {
        if (hi == 0) {
            return UINT64_MAX;
        }
        candidate -= (1ULL << 32);
    }
    return candidate;
}

bool SuffixDrafter::is_live_pos(std::uint64_t pos, std::uint32_t n) const noexcept {
    if (pos == UINT64_MAX || pos + 1u >= total_seen_) {
        return false;
    }
    const std::uint64_t oldest_live =
        total_seen_ > cfg_.max_history_tokens ? (total_seen_ - cfg_.max_history_tokens) : 0ULL;
    if (pos + 1u < n) {
        return false;
    }
    return (pos + 1u - n) >= oldest_live;
}

void SuffixDrafter::append(std::int32_t token) noexcept {
    const std::uint64_t pos = total_seen_;
    history_[static_cast<std::size_t>(pos & history_mask_)] = token;
    total_seen_ = pos + 1u;

    const std::uint32_t encoded = static_cast<std::uint32_t>(pos & 0xFFFFFFFFu);
    for (std::uint32_t n = cfg_.min_n; n <= cfg_.max_n; ++n) {
        if (total_seen_ < n) {
            break;
        }
        const std::uint64_t h = hash_ngram(pos, n);
        const std::size_t order_idx = static_cast<std::size_t>(n - cfg_.min_n);
        Bucket& b = tables_[order_idx * cfg_.buckets_per_order + (h & bucket_mask_)];
        // Shift old most-recent into pos1, store new most-recent in pos0.
        b.pos1 = b.pos0;
        b.pos0 = encoded;
    }
}

void SuffixDrafter::append(std::span<const std::int32_t> tokens) noexcept {
    for (const std::int32_t tok : tokens) {
        append(tok);
    }
}

std::size_t SuffixDrafter::draft(std::uint32_t max_k, std::span<std::int32_t> out) const noexcept {
    const std::uint32_t k_cap = std::min({max_k, cfg_.max_k, static_cast<std::uint32_t>(out.size())});
    if (k_cap == 0 || total_seen_ <= cfg_.min_n) {
        return 0;
    }
    const std::uint64_t cur_end = total_seen_ - 1u;

    // Prefer longest matching suffix first (max_n -> min_n), and within the
    // same order prefer the most-recent valid match (pos0 then pos1).
    const std::uint32_t max_order =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(cfg_.max_n, total_seen_ - 1u));
    for (std::uint32_t n = max_order; n >= cfg_.min_n; --n) {
        const std::uint64_t h = hash_ngram(cur_end, n);
        const std::size_t order_idx = static_cast<std::size_t>(n - cfg_.min_n);
        const Bucket& b = tables_[order_idx * cfg_.buckets_per_order + (h & bucket_mask_)];

        const std::uint32_t candidates[2] = {b.pos0, b.pos1};
        for (const std::uint32_t enc : candidates) {
            const std::uint64_t cand = resolve_pos(enc);
            if (cand == cur_end || !is_live_pos(cand, n)) {
                continue;
            }
            if (!ngram_matches(cand, cur_end, n)) {
                continue;
            }
            const std::uint64_t available = total_seen_ - (cand + 1u);
            const std::size_t emit = std::min<std::size_t>(k_cap, static_cast<std::size_t>(available));
            if (emit == 0) {
                continue;
            }
            for (std::size_t i = 0; i < emit; ++i) {
                out[i] = token_at(cand + 1u + i);
            }
            return emit;
        }
        if (n == cfg_.min_n) {
            break;
        }
    }
    return 0;
}

std::vector<std::int32_t> SuffixDrafter::draft(std::uint32_t max_k) const {
    const std::uint32_t k_cap = std::min(max_k, cfg_.max_k);
    if (k_cap == 0) {
        return {};
    }
    std::vector<std::int32_t> out(k_cap);
    const std::size_t n = draft(k_cap, out);
    out.resize(n);
    return out;
}

std::size_t SuffixDrafter::memory_bytes() const noexcept {
    return history_.capacity() * sizeof(std::int32_t) +
           tables_.capacity() * sizeof(Bucket);
}

// --- Qwen35SuffixSpeculator -------------------------------------------------

Qwen35SuffixSpeculator::Qwen35SuffixSpeculator(Qwen35MoeRunner& runner,
                                               ActivePrefixState& state,
                                               const SuffixDrafterConfig& drafter_cfg)
    : runner_(runner), state_(state), drafter_(drafter_cfg) {
    draft_scratch_.reserve(drafter_cfg.max_k);
    batch_scratch_.reserve(static_cast<std::size_t>(drafter_cfg.max_k) + 1u);
}

void Qwen35SuffixSpeculator::reset(std::span<const std::int32_t> prefilled_prefix,
                                   std::int32_t pending_token) {
    drafter_.reset();
    drafter_.append(prefilled_prefix);
    drafter_.append(pending_token);
    pos_ = static_cast<std::uint32_t>(prefilled_prefix.size());
    pending_token_ = pending_token;
    stats_ = {};
    initialized_ = true;
}

SuffixSpecRoundResult Qwen35SuffixSpeculator::step(std::uint32_t max_new_tokens) {
    if (!initialized_) {
        throw std::logic_error("Qwen35SuffixSpeculator::step: reset() has not been called");
    }
    SuffixSpecRoundResult result;
    if (max_new_tokens == 0) {
        return result;
    }

    const std::uint32_t max_k = std::min(drafter_.config().max_k, max_new_tokens - 1u);
    draft_scratch_.resize(max_k);

    const auto t_draft0 = std::chrono::steady_clock::now();
    const std::size_t k = max_k > 0 ? drafter_.draft(max_k, draft_scratch_) : 0;
    const auto t_draft1 = std::chrono::steady_clock::now();
    const double draft_ms =
        std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count();
    draft_scratch_.resize(k);

    // K = 0 fallback: exact single-token decode with zero verify/rollback overhead.
    if (k == 0) {
        const auto t_ver0 = std::chrono::steady_clock::now();
        const auto cands = runner_.decode_step(pending_token_, pos_, state_, /*top_k=*/1);
        const auto t_ver1 = std::chrono::steady_clock::now();
        if (cands.empty()) {
            throw std::runtime_error("Qwen35SuffixSpeculator: decode_step returned no candidates");
        }
        const std::int32_t next_tok = static_cast<std::int32_t>(cands[0].token_id);
        pos_ += 1u;
        pending_token_ = next_tok;
        drafter_.append(next_tok);

        result.emitted.push_back(next_tok);
        result.used_fallback = true;
        result.k_used = 0;

        stats_.rounds += 1;
        stats_.fallback_rounds += 1;
        stats_.emitted_tokens += 1;
        stats_.draft_ms += draft_ms;
        stats_.verify_ms += std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
        return result;
    }

    // M = K + 1 verify with no-admit Prefill Staging Ring (#302) + ReplaySSM undo (#303).
    const std::uint32_t m = static_cast<std::uint32_t>(k) + 1u;
    batch_scratch_.clear();
    batch_scratch_.push_back(pending_token_);
    batch_scratch_.insert(batch_scratch_.end(), draft_scratch_.begin(), draft_scratch_.end());

    const auto t_ver0 = std::chrono::steady_clock::now();
    runner_.replay_rollback().ensure_for_state(state_, drafter_.config().max_k + 1u);
    runner_.replay_rollback().begin_verify(state_, m);
    runner_.forward_verify_batch(batch_scratch_, pos_, state_, /*no_admit=*/true,
                                 /*record_replay=*/true);

    auto outcome = verify_greedy_speculative_lazy(
        draft_scratch_, [&](std::uint32_t row) -> std::int32_t {
            runner_.run_lm_head_wait(row);
            return spec_argmax(std::span<const float>(runner_.logits_ptr(), runner_.vocab_size()));
        });
    const auto t_ver1 = std::chrono::steady_clock::now();
    const double verify_ms =
        std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();

    const std::uint32_t accepted = outcome.accepted;
    const std::int32_t bonus_tok = outcome.bonus_token;
    result.emitted = std::move(outcome.emitted);
    result.drafted = static_cast<std::uint32_t>(k);
    result.accepted = accepted;
    result.k_used = static_cast<std::uint32_t>(k);

    // Admit experts routed only by the accepted prefix [pending_token_, d_1..d_accepted].
    runner_.admit_accepted_verify_experts(accepted + 1u);

    double rollback_ms = 0.0;
    if (accepted < static_cast<std::uint32_t>(k)) {
        const auto t_rb0 = std::chrono::steady_clock::now();
        runner_.rollback_replay_to(state_, accepted + 1u);
        const auto t_rb1 = std::chrono::steady_clock::now();
        rollback_ms = std::chrono::duration<double, std::milli>(t_rb1 - t_rb0).count();
        result.rolled_back = true;
        stats_.rollbacks += 1;
    } else {
        runner_.replay_rollback().commit();
    }

    // Advance drafter with newly committed tokens (accepted drafts + bonus token).
    for (const std::int32_t tok : result.emitted) {
        drafter_.append(tok);
    }

    pos_ += accepted + 1u;
    pending_token_ = bonus_tok;

    stats_.rounds += 1;
    stats_.verify_rounds += 1;
    stats_.drafted_tokens += k;
    stats_.accepted_tokens += accepted;
    stats_.emitted_tokens += result.emitted.size();
    stats_.draft_ms += draft_ms;
    stats_.verify_ms += verify_ms;
    stats_.rollback_ms += rollback_ms;
    return result;
}

} // namespace m1infer::core
