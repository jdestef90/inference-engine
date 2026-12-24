#pragma once

#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace m1infer::core {

// External-draft speculative decoding for Qwen3-Next-80B-A3B (#243):
// wires Qwen2DraftRunner (#242) together with the shared GdnRollbackSnapshot
// seam (#239), in-place tail KV Page rollback, and batched M = K+1 MoE
// verification in Qwen35MoeRunner / Qwen3NextRunner.
//
// Opt-in policy: external draft is NOT enabled by default until the live
// Quiet Run go/no-go gate passes on both agent and code prompts. Callers opt
// in via `--draft-model` / `models.json` `draft_model`.

// Hard maximum draft length per round (K <= 4).
inline constexpr std::uint32_t kQwen3NextMaxDraftSteps = 4;

// Default steady-state draft cap for the adaptive controller.
inline constexpr std::uint32_t kQwen3NextDefaultDraftCap = 3;

// Hard Memory Ledger cap for Qwen3-Next + Qwen2.5-0.5B draft + GDN rollback.
inline constexpr std::uint64_t kQwen3NextExternalDraftLedgerBudgetBytes =
    14495514624ULL; // 13.5 GiB

// Adaptive draft-length controller: starts at `initial_k` (default 3), grows
// by +1 (capped at `max_k`, default 4) after a fully accepted round, and
// shrinks to clamp(accepted + 1, 1, max_k) after a rejection.
class Qwen3NextAdaptiveK {
public:
    explicit Qwen3NextAdaptiveK(std::uint32_t initial_k = kQwen3NextDefaultDraftCap,
                                std::uint32_t max_k = kQwen3NextMaxDraftSteps);

    std::uint32_t current() const noexcept { return current_; }
    std::uint32_t max_k() const noexcept { return max_k_; }
    void reset() noexcept { current_ = initial_k_; }
    std::uint32_t next_after_round(std::uint32_t accepted, std::uint32_t offered) noexcept;

private:
    std::uint32_t initial_k_;
    std::uint32_t max_k_;
    std::uint32_t current_;
};

// Outcome of an in-place KV Page tail rollback for Qwen3.5 / Qwen3-Next.
struct Qwen35KvTailRollback {
    std::uint32_t old_len = 0;
    std::uint32_t new_len = 0;
    std::uint32_t tokens_rolled_back = 0;
    std::uint32_t first_page = 0;
    std::uint32_t last_page = 0;
};

// Zeroes KV rows [new_len, state.current_seq_len) across KV Page boundaries
// for every full-attention layer using the supplied per-layer pool bases
// (aligned to state.attn_kv order) and truncates state.current_seq_len to
// new_len. Throws std::invalid_argument if new_len > state.current_seq_len.
Qwen35KvTailRollback rollback_qwen35_kv_tail_bases(const Qwen35Config& cfg,
                                                    ActivePrefixState& state,
                                                    std::uint32_t new_len,
                                                    std::span<void* const> k_bases,
                                                    std::span<void* const> v_bases);

// Owned-buffer variant for standalone states (Qwen35MoeRunner::create_prefix_state).
Qwen35KvTailRollback rollback_qwen35_kv_tail(const Qwen35Config& cfg,
                                              ActivePrefixState& state,
                                              std::uint32_t new_len);

struct Qwen3NextSpeculativeStats {
    std::uint64_t rounds = 0;
    std::uint64_t draft_rounds = 0;
    std::uint64_t drafts_offered = 0;
    std::uint64_t drafts_accepted = 0;
    std::uint64_t tokens_emitted = 0;
    std::uint64_t rollbacks = 0;
    std::uint64_t tokens_rolled_back = 0;
    std::uint64_t draft_resyncs = 0;
    std::uint64_t draft_prefix_reused_tokens = 0;
    double total_draft_ms = 0.0;
    double total_verify_ms = 0.0;
    double total_rollback_ms = 0.0;

    double acceptance_rate() const noexcept {
        return drafts_offered > 0
                   ? static_cast<double>(drafts_accepted) / static_cast<double>(drafts_offered)
                   : 0.0;
    }

    double tokens_per_round() const noexcept {
        return rounds > 0
                   ? static_cast<double>(tokens_emitted) / static_cast<double>(rounds)
                   : 0.0;
    }

    double verify_ms_per_round() const noexcept {
        return rounds > 0 ? total_verify_ms / static_cast<double>(rounds) : 0.0;
    }
};

struct Qwen3NextSpeculativeRoundResult {
    std::vector<std::int32_t> emitted; // accepted drafts + corrected/bonus token
    std::uint32_t accepted_drafts = 0;
    std::uint32_t offered_drafts = 0;
    bool bonus_token = false; // all drafts accepted; last emitted is the bonus
    std::uint32_t rolled_back = 0;
};

// Speculative decoding driver pairing a Qwen3-Next (or Qwen3.5 MoE) target
// with a Qwen2DraftRunner.
//
// Between every call to step():
//   * Target has processed tokens[0 .. seq_len_ - 1] (state.current_seq_len == seq_len_).
//   * Draft has processed tokens[0 .. seq_len_ - 1] (draft_.current_seq_len() == seq_len_).
//   * `last_token_` is the newest sampled token not yet fed to either model.
//
// Exact greedy temperature=0 parity is guaranteed:
//   * Every draft token proposed by Qwen2DraftRunner is verified by the target
//     in a single M = K+1 batched decode-math pass (sequential FP32 GDN).
//   * On rejection at index `a < K`: target full-attention KV tail [new_len,
//     seq_len + K + 1) is zeroed in place, GDN + conv1d state is restored from
//     GdnRollbackSnapshot and replayed over the `a + 1` accepted tokens via
//     captured GDN inputs (zero MoE/attention replay), and draft KV is
//     truncated in place to `new_len`.
//   * On full acceptance (`a == K`): draft is fed the final accepted draft
//     token `d[K-1]` so draft KV stays synchronized at `new_len`.
//   * Across Warm Prefix Turns, passing a persistent `draft_history` vector
//     lets reset() reuse the longest common prefix in draft KV via in-place
//     rollback_kv(lcp) and evaluate only the uncached suffix.
class Qwen3NextExternalDraftSpeculator {
public:
    using RollbackFn = std::function<void(ActivePrefixState&, std::uint32_t)>;

    Qwen3NextExternalDraftSpeculator(Qwen35MoeRunner& target,
                                     Qwen2DraftRunner& draft,
                                     RollbackFn kv_rollback_fn,
                                     std::vector<std::int32_t>* draft_history = nullptr);

    // Effective draft KV capacity (tokens).
    static std::uint32_t draft_max_context(const Qwen2DraftRunner& draft) noexcept;

    // True when `prompt_len` fits inside the draft KV pool with room for at
    // least one speculative step.
    static bool can_speculate_for_prompt(const Qwen2DraftRunner& draft,
                                         std::uint32_t prompt_len) noexcept;

    // Synchronizes the draft KV cache with `prefix_tokens` (incremental prefix
    // reuse on Warm Prefix Turns when `draft_history` is supplied, full sync on
    // Cold Prefill) and sets the round boundary state to (last_token, seq_len).
    void reset(std::span<const std::int32_t> prefix_tokens,
               std::int32_t last_token,
               std::uint32_t seq_len);

    // Runs one speculative round with adaptive K (or fixed K if set_fixed_k > 0)
    // and emits at most `emit_limit` tokens.
    Qwen3NextSpeculativeRoundResult step(ActivePrefixState& state, std::uint32_t emit_limit);

    // Rolls back target KV tail, target GDN state, and draft KV after a
    // mid-round stop token or reasoning budget cut so only `keep_emitted`
    // tokens from the most recent step() remain committed in KV/GDN
    // (final sequence length = last_round_start_seq_len + keep_emitted + 1).
    void rollback_last_round(ActivePrefixState& state, std::uint32_t keep_emitted);

    const Qwen3NextSpeculativeStats& stats() const noexcept { return stats_; }
    std::uint32_t current_k() const noexcept { return adaptive_.current(); }
    void set_fixed_k(std::uint32_t k) noexcept { fixed_k_ = k; }
    std::uint32_t seq_len() const noexcept { return seq_len_; }
    std::int32_t last_token() const noexcept { return last_token_; }

private:
    std::vector<std::int32_t>& history() noexcept {
        return draft_history_ ? *draft_history_ : owned_draft_history_;
    }

    Qwen35MoeRunner& target_;
    Qwen2DraftRunner& draft_;
    RollbackFn kv_rollback_fn_;
    std::vector<std::int32_t>* draft_history_ = nullptr;
    std::vector<std::int32_t> owned_draft_history_;
    Qwen3NextAdaptiveK adaptive_{};
    Qwen3NextSpeculativeStats stats_{};
    std::int32_t last_token_ = 0;
    std::uint32_t seq_len_ = 0;
    std::uint32_t last_round_start_seq_len_ = 0;
    std::uint32_t last_round_emitted_count_ = 0;
    std::uint32_t fixed_k_ = 0;
    bool started_ = false;
    bool last_round_active_ = false;
};

} // namespace m1infer::core
