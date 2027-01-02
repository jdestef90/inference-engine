#pragma once

// Unified core Speculative Turn module (Spec #407, Ticket #411).
//
// Pure-CPU, model-agnostic speculative decode turn orchestration below
// `server/` and `cli/`. Zero Metal, CoreML, or server dependencies.
//
// Owns:
//   - speculative / adaptive K config resolution & DFlash 2 runtime validation
//   - draft / verify / rollback / fallback-to-plain-decode turn loop
//   - accept / reject / bonus / rollback accounting via SpecDecodeStats
//   - Expert Cache hit-rate delta tracking from cumulative counter snapshots
//   - concise info-level and verbose (M1INFER_STAGE_PROFILE / M1INFER_MTP_STATS)
//     attribution formatting and stderr logging

#include <m1infer/core/spec_policy.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

// ---------------------------------------------------------------------------
// Configuration resolution
// ---------------------------------------------------------------------------

// Resolves an explicit AdaptiveSpecConfig override against a family default.
AdaptiveSpecConfig resolve_spec_config(
    const std::optional<AdaptiveSpecConfig>& override_cfg,
    const AdaptiveSpecConfig& family_default) noexcept;

struct DFlash2RuntimeConfigInput {
    std::uint32_t cli_block_size = 0;
    std::optional<std::uint32_t> entry_block_size = std::nullopt;
    std::uint32_t ckpt_max_block_size = 0;
    std::uint32_t runner_max_verify_rows = 0;
    std::uint32_t cli_top_k = 0;
    std::optional<std::uint32_t> entry_top_k = std::nullopt;
    std::uint32_t ckpt_max_top_k = 0;
};

struct DFlash2RuntimeConfig {
    std::uint32_t block_size = 0;
    std::uint32_t top_k = 0;
};

// Resolves and validates DFlash 2 block size B and selector top-K with
// precedence: CLI > models.json > checkpoint default (with default B clamped
// to `runner_max_verify_rows`). Explicit out-of-range values throw
// std::invalid_argument.
DFlash2RuntimeConfig resolve_dflash2_runtime_config(const DFlash2RuntimeConfigInput& input);

// ---------------------------------------------------------------------------
// Expert Cache delta tracking
// ---------------------------------------------------------------------------

struct ExpertCacheSnapshot {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    bool valid = false;
};

// Returns delta hit rate in [0.0, 1.0], or -1.0 if either snapshot is invalid,
// counters moved backwards, or zero accesses occurred between them.
double compute_expert_cache_hit_rate(const ExpertCacheSnapshot& before,
                                     const ExpertCacheSnapshot& after) noexcept;

// ---------------------------------------------------------------------------
// Stage attribution formatting & logging
// ---------------------------------------------------------------------------

struct SpecTurnLogOptions {
    const char* tag = "spec";
    const char* primary_env = "M1INFER_STAGE_PROFILE";
    const char* secondary_env = nullptr; // optional extra env var (e.g. M1INFER_MTP_STATS)
    bool always_log_summary = true;      // emit concise 1-line level=info summary per turn
};

// Formats a single-line decode attribution summary for either verbose profiler
// output (`M1INFER_STAGE_PROFILE=1` / `M1INFER_MTP_STATS`) or concise info log.
std::string format_spec_turn_attribution(const SpecTurnLogOptions& opts,
                                         const SpecDecodeStats& stats,
                                         bool verbose);

// Emits a single-line decode attribution summary to stderr. Prints full
// profiler breakdown when the configured env var(s) are set, or a concise
// structured info line during normal serving when `always_log_summary` is true.
void log_spec_turn_attribution(const SpecTurnLogOptions& opts,
                               const SpecDecodeStats& stats);

// ---------------------------------------------------------------------------
// Verifier / drafter adapter contract
// ---------------------------------------------------------------------------

struct SpecDraftStep {
    std::vector<std::int32_t> tokens;
    double draft_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double selector_cpu_ms = 0.0;
};

struct SpecVerifyStep {
    std::uint32_t accepted = 0;
    // Accepted draft prefix followed by either the correction token (when
    // accepted < drafted.size()) or the bonus token (when all drafts accepted).
    std::vector<std::int32_t> emitted;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    std::optional<std::uint64_t> verify_union_unique;
};

struct SpecFallbackStep {
    std::int32_t token = 0;
    double verify_ms = 0.0;
};

class SpeculativeTurnAdapter {
public:
    virtual ~SpeculativeTurnAdapter() = default;

    // Current synced target KV sequence length.
    virtual std::uint32_t current_seq_len() const = 0;

    // Draft up to `draft_k` candidate tokens from the current state.
    virtual SpecDraftStep draft(std::uint32_t draft_k) = 0;

    // Verify `drafted` against the target model and return the accepted count
    // plus emitted tokens (accepted prefix + correction or bonus token).
    virtual SpecVerifyStep verify(std::span<const std::int32_t> drafted) = 0;

    // Plain single-token decode step used when adaptive K drops to 0.
    virtual SpecFallbackStep fallback_decode() = 0;

    // Rolls back target (and draft, if applicable) state to keep the first
    // `keep_emitted` tokens of the most recent round. Returns resulting seq_len.
    virtual std::uint32_t rollback_to_index(std::uint32_t keep_emitted) = 0;

    // Optional cumulative Expert Cache counter snapshot for delta tracking.
    virtual ExpertCacheSnapshot expert_cache_snapshot() const noexcept { return {}; }
};

// ---------------------------------------------------------------------------
// Turn configuration, callbacks, and results
// ---------------------------------------------------------------------------

struct SpeculativeTurnConfig {
    AdaptiveSpecConfig adaptive{};
    std::uint32_t gen_cap = 0;
    std::vector<std::int32_t> stop_tokens{};
    // Optional baseline plain-decode Expert Cache hit rate (< 0 = unavailable).
    double baseline_expert_cache_hit_rate = -1.0;
    // Max draft depth for page reservation (0 uses adaptive.max_k).
    std::uint32_t max_draft_k = 0;
    // Attribution logging configuration.
    SpecTurnLogOptions log_opts{};
    // Whether to print the attribution line to stderr when the turn completes.
    bool log_attribution = true;
};

struct SpeculativeTurnCallbacks {
    std::function<void(std::int32_t token)> emit_token;
    std::function<void(std::uint32_t required_seq_len)> ensure_pages;
    std::function<bool()> should_abort;
    std::function<bool()> should_inject_reasoning_close;
};

enum class SpeculativeTurnStop : std::uint8_t {
    Length = 0,
    StopToken = 1,
    Aborted = 2,
    BudgetCut = 3,
};

struct SpeculativeTurnResult {
    SpeculativeTurnStop stop = SpeculativeTurnStop::Length;
    std::uint32_t final_seq_len = 0;
    std::uint32_t emitted_count = 0;
    SpecDecodeStats stats{};
    std::string attribution_line{};
};

// Runs one speculative decode turn to completion (length cap, stop token,
// abort, or reasoning-close budget cut).
SpeculativeTurnResult run_speculative_turn(
    SpeculativeTurnAdapter& adapter,
    const SpeculativeTurnConfig& config,
    const SpeculativeTurnCallbacks& callbacks);

// Adapter seam for stateful speculators that already encapsulate draft, verify,
// adaptive-K, and SpecDecodeStats accounting inside a single round step
// (e.g., Gemma4MtpSpeculator, DFlash2Speculator, Qwen3NextSpeculator).
// Kept intentionally distinct from SpeculativeTurnAdapter (which drives
// stateless draft/verify/fallback steps and pure-CPU synthetic tests) so
// stateful speculators avoid double-accounting or dummy draft vectors.
class SpeculativeRoundAdapter {
public:
    virtual ~SpeculativeRoundAdapter() = default;

    // Current synced target KV sequence length.
    virtual std::uint32_t current_seq_len() const = 0;

    // Execute one speculative round emitting at most `max_new_tokens`.
    virtual std::vector<std::int32_t> step_round(std::uint32_t max_new_tokens) = 0;

    // Rolls back target (and draft, if applicable) state to keep the first
    // `keep_emitted` tokens of the most recent round. Returns resulting seq_len.
    virtual std::uint32_t rollback_to_index(std::uint32_t keep_emitted) = 0;

    // Snapshot of cumulative SpecDecodeStats maintained by the speculator.
    virtual SpecDecodeStats stats() const = 0;

    // Optional cumulative Expert Cache counter snapshot for delta tracking.
    virtual ExpertCacheSnapshot expert_cache_snapshot() const noexcept { return {}; }
};

// Runs one speculative decode turn driven by a stateful round-stepping adapter.
SpeculativeTurnResult run_speculative_turn(
    SpeculativeRoundAdapter& adapter,
    const SpeculativeTurnConfig& config,
    const SpeculativeTurnCallbacks& callbacks);

} // namespace m1infer::core
