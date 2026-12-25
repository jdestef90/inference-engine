#pragma once

#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace m1infer::core {

// Adaptive draft length controller for Qwen3-Next external speculative decode
// (#243). Steps K down when acceptance drops (falling all the way back to K=0
// non-speculative decode when drafting stops paying off), and recovers K back
// up when acceptance climbs above high_threshold.
struct AdaptiveKConfig {
    std::uint32_t initial_k = 4;
    std::uint32_t min_k = 0;
    std::uint32_t max_k = 6;
    bool enabled = true;
    // Exponential moving average weight for each round's acceptance rate.
    double ema_alpha = 0.25;
    // Drop K by 1 when EMA acceptance falls below low_threshold after
    // `min_rounds_before_change` rounds at the current K.
    double low_threshold = 0.35;
    // Raise K by 1 when EMA acceptance rises above high_threshold after
    // `min_rounds_before_change` rounds at the current K.
    double high_threshold = 0.65;
    std::uint32_t min_rounds_before_change = 4;
    // When K falls to 0 (non-speculative fallback), re-probe K=1 after this
    // many non-speculative tokens so recovery is possible if the prompt phase
    // shifts (e.g. prose -> code).
    std::uint32_t fallback_probe_interval = 32;
};

struct AdaptiveKStats {
    std::uint32_t current_k = 0;
    double ema_acceptance = 0.0;
    std::uint64_t total_rounds = 0;
    std::uint64_t fallback_rounds = 0;
    std::uint64_t k_decreases = 0;
    std::uint64_t k_increases = 0;
};

class AdaptiveDraftK {
public:
    explicit AdaptiveDraftK(const AdaptiveKConfig& cfg = {});

    std::uint32_t current_k() const noexcept { return current_k_; }
    const AdaptiveKConfig& config() const noexcept { return cfg_; }

    // Records the outcome of a speculative verify round (drafted > 0).
    void observe_round(std::uint32_t drafted, std::uint32_t accepted);

    // Records one non-speculative fallback token while current_k() == 0.
    // Re-enables K=1 probe once fallback_probe_interval tokens have elapsed.
    void observe_fallback_token();

    void reset() noexcept;

    AdaptiveKStats stats() const noexcept {
        return AdaptiveKStats{
            current_k_, ema_acceptance_, total_rounds_,
            fallback_rounds_, k_decreases_, k_increases_};
    }

private:
    AdaptiveKConfig cfg_;
    std::uint32_t current_k_ = 0;
    std::uint32_t rounds_at_k_ = 0;
    std::uint32_t fallback_tokens_since_probe_ = 0;
    bool ema_initialized_ = false;
    double ema_acceptance_ = 0.0;
    std::uint64_t total_rounds_ = 0;
    std::uint64_t fallback_rounds_ = 0;
    std::uint64_t k_decreases_ = 0;
    std::uint64_t k_increases_ = 0;
};

// Telemetry reported for Qwen3-Next external-draft speculative decode (#243).
struct Qwen3NextSpecStats {
    std::uint64_t rounds = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t emitted_tokens = 0;
    std::uint64_t bonus_tokens = 0;
    std::uint64_t rollbacks = 0;
    std::uint64_t tokens_rolled_back = 0;
    std::uint64_t fallback_tokens = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    std::uint32_t final_k = 0;

    double acceptance_rate() const noexcept {
        return drafted_tokens > 0
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens)
                   : 0.0;
    }

    double tokens_per_round() const noexcept {
        const std::uint64_t total_steps = rounds + fallback_tokens;
        return total_steps > 0
                   ? static_cast<double>(emitted_tokens) / static_cast<double>(total_steps)
                   : 0.0;
    }

    double verify_ms_per_round() const noexcept {
        return rounds > 0 ? verify_ms / static_cast<double>(rounds) : 0.0;
    }
};

struct Qwen3NextSpecRoundResult {
    // Greedy tokens accepted/emitted in this round (length in [1..K+1]).
    std::vector<std::int32_t> emitted;
    std::uint32_t drafted = 0;
    std::uint32_t accepted = 0;
    bool rolled_back = false;
    bool used_fallback = false;
    std::uint32_t k_used = 0;
};

// Abstract draft-side interface so the speculative verify loop, KV sync, and
// adaptive K can be unit-tested with deterministic mock runners without loading
// full-size models.
class Qwen3NextDraftBackend {
public:
    virtual ~Qwen3NextDraftBackend() = default;
    virtual std::uint32_t current_seq_len() const noexcept = 0;
    virtual void forward_no_logits(std::span<const std::int32_t> tokens) = 0;
    virtual std::vector<std::int32_t> draft_tokens(std::int32_t first_token,
                                                   std::uint32_t steps) = 0;
    virtual void rollback_kv(std::uint32_t new_len) = 0;
    virtual void reset() noexcept = 0;
};

// Abstract target-side interface matching Qwen35MoeRunner / Qwen3NextRunner's
// batched M = K + 1 verify + GdnRollbackSnapshot seam.
class Qwen3NextTargetBackend {
public:
    virtual ~Qwen3NextTargetBackend() = default;
    virtual std::uint32_t vocab_size() const noexcept = 0;
    virtual std::uint32_t current_seq_len() const noexcept = 0;
    // Captures a pre-verify GDN + conv1d snapshot at the current position.
    virtual void snapshot_state() = 0;
    // Runs batched M = K + 1 forward starting at start_pos (updating KV + GDN).
    virtual void forward_verify_batch(std::span<const std::int32_t> tokens,
                                      std::uint32_t start_pos) = 0;
    // Returns greedy argmax token for batch row `row` in [0..M-1].
    virtual std::int32_t greedy_at_row(std::uint32_t row) = 0;
    // Restores pre-verify GDN + conv1d snapshot and advances strictly over
    // `accepted_prefix` tokens ([x_0, d_1, ..., d_a]), leaving KV/GDN at
    // start_pos + accepted_prefix.size().
    // When `keep_snapshot` is true, keeps the pre-verify snapshot active so a
    // caller can roll back further within the same round (e.g. mid-round stop
    // token or reasoning-close budget cut) before the next step/reset/discard.
    virtual void rollback_and_advance(std::uint32_t start_pos,
                                      std::span<const std::int32_t> accepted_prefix,
                                      bool keep_snapshot = false) = 0;
    // Marks the pre-verify snapshot discarded when all K drafts are accepted.
    virtual void discard_snapshot() noexcept = 0;
    // Non-speculative single-token decode step (used when adaptive K == 0).
    virtual std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) = 0;
};

// Tracks the exact token IDs resident in the external draft model's KV cache
// and synchronizes it on Cold Prefill, linear Warm Prefix hits, and diverged
// branched Warm Prefix turns via longest-common-prefix (LCP) rollback + append.
class Qwen3NextDraftSync {
public:
    void sync_prefix(Qwen3NextDraftBackend& draft,
                     std::span<const std::int32_t> target_prefix);
    void sync_prefix(Qwen2DraftRunner& draft,
                     std::span<const std::int32_t> target_prefix);

    void record_appended(std::span<const std::int32_t> tokens);
    void truncate_to(std::uint32_t new_len);
    void clear() noexcept { draft_tokens_.clear(); }

    const std::vector<std::int32_t>& tokens() const noexcept { return draft_tokens_; }
    std::uint32_t length() const noexcept { return static_cast<std::uint32_t>(draft_tokens_.size()); }

private:
    std::vector<std::int32_t> draft_tokens_;
};

// Concrete adapter around Qwen2DraftRunner (#242).
class Qwen2DraftBackendAdapter final : public Qwen3NextDraftBackend {
public:
    explicit Qwen2DraftBackendAdapter(Qwen2DraftRunner& runner) : runner_(runner) {}

    std::uint32_t current_seq_len() const noexcept override { return runner_.current_seq_len(); }
    void forward_no_logits(std::span<const std::int32_t> tokens) override;
    std::vector<std::int32_t> draft_tokens(std::int32_t first_token,
                                           std::uint32_t steps) override;
    void rollback_kv(std::uint32_t new_len) override;
    void reset() noexcept override { runner_.reset(); }

private:
    Qwen2DraftRunner& runner_;
};

// Concrete adapter around Qwen35MoeRunner / Qwen3NextRunner using the shared
// GdnRollbackSnapshot seam (#239).
class Qwen3NextTargetBackendAdapter final : public Qwen3NextTargetBackend {
public:
    Qwen3NextTargetBackendAdapter(Qwen35MoeRunner& runner, ActivePrefixState& state);

    std::uint32_t vocab_size() const noexcept override { return runner_.vocab_size(); }
    std::uint32_t current_seq_len() const noexcept override { return state_.current_seq_len; }
    void snapshot_state() override;
    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override;
    std::int32_t greedy_at_row(std::uint32_t row) override;
    void rollback_and_advance(std::uint32_t start_pos,
                              std::span<const std::int32_t> accepted_prefix,
                              bool keep_snapshot = false) override;
    void discard_snapshot() noexcept override;
    std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) override;

private:
    Qwen35MoeRunner& runner_;
    ActivePrefixState& state_;
};

// Parity-exact greedy (temperature = 0) external-draft speculative decode loop
// for Qwen3-Next-80B-A3B.
//
// Invariant maintained across every call:
//   * Before each round: target.current_seq_len() == draft.current_seq_len() == pos_
//   * Draft has processed tokens [0 .. pos_-1]; pending_token_ is token[pos_]
//     (not yet fed into either target or draft).
//   * Each round proposes K tokens [d_1..d_K], verifies M = K + 1 tokens
//     [pending_token_, d_1..d_K] on the target in one batched forward, accepts
//     longest matching prefix a in [0..K], emits [d_1..d_a, t_a], and leaves
//     both target and draft synced at pos_ + a + 1 with pending_token_ = t_a.
class Qwen3NextSpeculator {
public:
    Qwen3NextSpeculator(Qwen3NextTargetBackend& target,
                        Qwen3NextDraftBackend& draft,
                        Qwen3NextDraftSync& sync,
                        const AdaptiveKConfig& k_cfg = {});

    // Synchronizes draft KV with target's already-prefilled prompt prefix
    // `prefilled_prefix` (i.e. prompt_ids[0..prompt_len-2]) and sets
    // `pending_token` (prompt_ids.back()) as the next token to verify.
    void reset(std::span<const std::int32_t> prefilled_prefix,
               std::int32_t pending_token);

    // Executes one speculative verify round (or one non-speculative step when
    // adaptive K == 0 or max_new_tokens == 1), returning emitted tokens.
    Qwen3NextSpecRoundResult step(std::uint32_t max_new_tokens);

    // Rolls back target KV + GDN/conv1d state and draft KV/sync to the exact
    // boundary after keeping the first `keep_emitted` tokens of the most recent
    // step()'s `emitted` vector (e.g. when a stop token or reasoning-close
    // budget cut fires mid-round). No-op when `keep_emitted` is already at or
    // past the end of the accepted prefix (or after a fallback step).
    // Returns the resulting synced KV length (position()).
    std::uint32_t rollback_emitted_tail(std::uint32_t keep_emitted);

    std::uint32_t position() const noexcept { return pos_; }
    std::int32_t pending_token() const noexcept { return pending_token_; }
    const Qwen3NextSpecStats& stats() const noexcept { return stats_; }
    const AdaptiveDraftK& adaptive_k() const noexcept { return adaptive_k_; }

private:
    Qwen3NextTargetBackend& target_;
    Qwen3NextDraftBackend& draft_;
    Qwen3NextDraftSync& sync_;
    AdaptiveDraftK adaptive_k_;
    Qwen3NextSpecStats stats_;
    std::uint32_t pos_ = 0;
    std::int32_t pending_token_ = 0;
    bool initialized_ = false;
    std::uint32_t last_round_start_pos_ = 0;
    std::uint32_t last_round_accepted_ = 0;
    std::vector<std::int32_t> last_round_batch_;
    bool last_round_has_snapshot_ = false;
};

} // namespace m1infer::core
