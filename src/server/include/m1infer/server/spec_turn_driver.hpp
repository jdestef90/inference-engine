#pragma once

#include <m1infer/core/spec_policy.hpp>
#include <m1infer/server/generation_engine.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace m1infer::server {

// Resolves an explicit AdaptiveSpecConfig override against a family default.
inline core::AdaptiveSpecConfig resolve_spec_config(
    const std::optional<core::AdaptiveSpecConfig>& override_cfg,
    const core::AdaptiveSpecConfig& family_default) noexcept {
    return override_cfg.has_value() ? *override_cfg : family_default;
}

struct DFlash2RuntimeConfig {
    std::uint32_t block_size = 0;
    std::uint32_t top_k = 0;
};

// Resolves and validates DFlash 2 block size B and selector top-K with
// precedence: CLI > models.json > checkpoint default (with default B clamped
// to `runner_max_verify_rows`). Explicit out-of-range values throw.
inline DFlash2RuntimeConfig resolve_dflash2_runtime_config(
    std::uint32_t cli_block_size,
    std::optional<std::uint32_t> entry_block_size,
    std::uint32_t ckpt_max_block_size,
    std::uint32_t runner_max_verify_rows,
    std::uint32_t cli_top_k,
    std::optional<std::uint32_t> entry_top_k,
    std::uint32_t ckpt_max_top_k) {
    DFlash2RuntimeConfig out;
    const std::uint32_t max_allowed_b =
        runner_max_verify_rows > 0u
            ? std::min(ckpt_max_block_size, runner_max_verify_rows)
            : ckpt_max_block_size;
    const std::uint32_t requested_b =
        cli_block_size > 0u ? cli_block_size
                            : (entry_block_size.has_value() ? *entry_block_size : 0u);
    if (requested_b > 0u) {
        if (requested_b < 2u || requested_b > ckpt_max_block_size) {
            throw std::invalid_argument(
                "dflash_block_size (" + std::to_string(requested_b) +
                ") must be in [2, " + std::to_string(ckpt_max_block_size) + "]");
        }
        if (runner_max_verify_rows > 0u && requested_b > runner_max_verify_rows) {
            throw std::invalid_argument(
                "dflash_block_size (" + std::to_string(requested_b) +
                ") exceeds verify cap (" + std::to_string(runner_max_verify_rows) + ")");
        }
        out.block_size = requested_b;
    } else {
        out.block_size = max_allowed_b;
    }

    const std::uint32_t requested_tk =
        cli_top_k > 0u ? cli_top_k
                       : (entry_top_k.has_value() ? *entry_top_k : 0u);
    if (requested_tk > 0u) {
        if (requested_tk > ckpt_max_top_k) {
            throw std::invalid_argument(
                "dflash_top_k (" + std::to_string(requested_tk) +
                ") exceeds checkpoint selector_top_k (" +
                std::to_string(ckpt_max_top_k) + ")");
        }
        out.top_k = requested_tk;
    } else {
        out.top_k = ckpt_max_top_k;
    }
    return out;
}

// Attribution logging options for a speculative turn.
struct SpecTurnLogOptions {
    const char* tag = "spec";
    const char* primary_env = "M1INFER_STAGE_PROFILE";
    const char* secondary_env = nullptr; // optional extra env var (e.g. M1INFER_MTP_STATS)
    bool always_log_summary = true;      // emit concise 1-line level=info summary per turn
};

// Formats a single-line decode attribution summary for either verbose profiler
// output (`M1INFER_STAGE_PROFILE=1` / `M1INFER_MTP_STATS`) or concise info log.
inline std::string format_spec_turn_attribution(const SpecTurnLogOptions& opts,
                                                const core::SpecDecodeStats& s,
                                                bool verbose) {
    char buf[1024];
    const char* tag = opts.tag ? opts.tag : "spec";
    if (!verbose) {
        if (!opts.always_log_summary || s.steps == 0) return {};
        std::snprintf(buf, sizeof(buf),
                      "level=info msg=\"%s: emitted=%llu steps=%llu accept=%.1f%% "
                      "tok/step=%.2f mean_draft_ms=%.1f mean_verify_ms=%.1f final_k=%u\"",
                      tag,
                      static_cast<unsigned long long>(s.emitted),
                      static_cast<unsigned long long>(s.steps),
                      s.accept_rate() * 100.0,
                      s.tokens_per_step(),
                      s.mean_draft_ms(),
                      s.mean_verify_ms(),
                      s.final_k);
        return std::string(buf);
    }

    int n = std::snprintf(
        buf, sizeof(buf),
        "[%s] steps=%llu draft_rounds=%llu drafted=%llu accepted=%llu "
        "emitted=%llu bonus=%llu rollbacks=%llu rolled_back=%llu "
        "fallback=%llu accept_rate=%.3f offered_per_step=%.3f "
        "accepted_per_step=%.3f tok_per_step=%.3f draft_ms=%.2f "
        "verify_ms=%.2f rollback_ms=%.2f mean_draft_ms=%.2f "
        "mean_verify_ms=%.2f final_k=%u",
        tag,
        static_cast<unsigned long long>(s.steps),
        static_cast<unsigned long long>(s.draft_rounds),
        static_cast<unsigned long long>(s.drafted),
        static_cast<unsigned long long>(s.accepted),
        static_cast<unsigned long long>(s.emitted),
        static_cast<unsigned long long>(s.bonus_tokens),
        static_cast<unsigned long long>(s.rollbacks),
        static_cast<unsigned long long>(s.tokens_rolled_back),
        static_cast<unsigned long long>(s.fallback_tokens),
        s.accept_rate(),
        s.offered_per_step(),
        s.accepted_per_step(),
        s.tokens_per_step(),
        s.draft_ms,
        s.verify_ms,
        s.rollback_ms,
        s.mean_draft_ms(),
        s.mean_verify_ms(),
        s.final_k);
    std::string out(buf, n > 0 ? static_cast<std::size_t>(n) : 0u);
    if (s.draft_gpu_ms > 0.0 || s.selector_cpu_ms > 0.0) {
        char extra[192];
        std::snprintf(extra, sizeof(extra),
                      " draft_gpu_ms=%.2f selector_cpu_ms=%.2f"
                      " mean_draft_gpu_ms=%.2f mean_selector_cpu_ms=%.2f",
                      s.draft_gpu_ms, s.selector_cpu_ms,
                      s.mean_draft_gpu_ms(), s.mean_selector_cpu_ms());
        out += extra;
    }
    if (s.verify_union_steps > 0) {
        char extra[128];
        std::snprintf(extra, sizeof(extra), " mean_union_unique=%.2f",
                      s.mean_verify_union_unique());
        out += extra;
    }
    if (s.expert_cache_hit_rate >= 0.0) {
        char extra[128];
        std::snprintf(extra, sizeof(extra), " expert_cache_hit_rate=%.4f",
                      s.expert_cache_hit_rate);
        out += extra;
    }
    if (s.has_expert_cache_hit_rate_delta()) {
        char extra[128];
        std::snprintf(extra, sizeof(extra), " expert_cache_hit_rate_delta=%+.4f",
                      s.expert_cache_hit_rate_delta());
        out += extra;
    }
    return out;
}

// Emits a single-line decode attribution summary to stderr. Prints full
// profiler breakdown when the configured env var(s) are set, or a concise
// structured info line during normal serving when `always_log_summary` is true.
inline void log_spec_turn_attribution(const SpecTurnLogOptions& opts,
                                      const core::SpecDecodeStats& s) {
    const bool verbose =
        (opts.primary_env != nullptr && std::getenv(opts.primary_env) != nullptr) ||
        (opts.secondary_env != nullptr && std::getenv(opts.secondary_env) != nullptr);
    const std::string line = format_spec_turn_attribution(opts, s, verbose);
    if (line.empty()) return;
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

// Hooks describing a single speculative backend for drive_speculative_turn().
// Both stop-token and reasoning-close rollbacks pass the exact emitted index
// `keep_emitted` (0-based index of the stop/budget-cut token in the most recent
// round's emitted vector) through one rollback-to-index contract.
struct SpecTurnHooks {
    // Current synced target KV length.
    std::function<std::uint32_t()> current_seq_len;
    // Executes one speculative round with at most `max_new_tokens` emitted.
    std::function<std::vector<std::int32_t>(std::uint32_t max_new_tokens)> step_round;
    // Rolls back target (and draft, if applicable) state to keep the first
    // `keep_emitted` tokens of the most recent round. Returns resulting KV len.
    std::function<std::uint32_t(std::uint32_t keep_emitted)> rollback_to_index;
    // Returns cumulative stats for optional attribution logging.
    std::function<const core::SpecDecodeStats&()> stats;
    // KV pages to reserve before each step: current_seq_len() + max_draft_k + 1.
    std::uint32_t max_draft_k = 0;
    // Attribution logging configuration.
    SpecTurnLogOptions log_opts{};
};

// Shared speculative turn orchestration driver used by both Qwen3-Next external
// draft and Gemma-4 MTP serving paths.
//
// Returns true if the speculative turn completed normally (length, stop token,
// or abort). Returns false if a reasoning-close budget cut fired mid-round; in
// that case `pos` is set to the exact rolled-back KV length and `budget_cut` is
// set to true so the caller can inject the closing tag and resume decode.
template <typename EmitFn, typename EnsurePagesFn>
inline bool drive_speculative_turn(
    const SpecTurnHooks& hooks,
    std::span<const std::int32_t> stop_tokens,
    std::uint32_t gen_cap,
    std::vector<std::int32_t>& generated,
    const GenerationCallbacks& callbacks,
    GenerationResult& result,
    EmitFn&& emit_token,
    EnsurePagesFn&& ensure_pages,
    std::uint32_t& pos,
    bool& hit_length,
    bool& budget_cut) {
    auto flush_stats = [&]() {
        if (hooks.stats) {
            const auto& s = hooks.stats();
            result.timings.spec_drafted += s.drafted;
            result.timings.spec_accepted += s.accepted;
            result.timings.spec_steps += s.steps;
            log_spec_turn_attribution(hooks.log_opts, s);
        }
    };
    bool stop_hit = false;
    while (!hit_length && generated.size() < gen_cap && !stop_hit) {
        if (callbacks.should_abort && callbacks.should_abort()) {
            result.stop = StopKind::Aborted;
            break;
        }
        ensure_pages(hooks.current_seq_len() + hooks.max_draft_k + 1u);
        const std::uint32_t remaining =
            static_cast<std::uint32_t>(gen_cap - generated.size());
        const auto emitted = hooks.step_round(remaining);
        for (std::size_t i = 0; i < emitted.size(); ++i) {
            const std::int32_t tok = emitted[i];
            if (std::find(stop_tokens.begin(), stop_tokens.end(), tok) !=
                stop_tokens.end()) {
                (void)hooks.rollback_to_index(static_cast<std::uint32_t>(i));
                stop_hit = true;
                break;
            }
            emit_token(tok);
            if (generated.size() >= gen_cap) {
                hit_length = true;
                break;
            }
            if (callbacks.should_inject_reasoning_close &&
                callbacks.should_inject_reasoning_close()) {
                const std::uint32_t rollback_len =
                    hooks.rollback_to_index(static_cast<std::uint32_t>(i));
                pos = rollback_len;
                budget_cut = true;
                flush_stats();
                return false;
            }
        }
    }
    pos = hooks.current_seq_len();
    flush_stats();
    return true;
}

} // namespace m1infer::server
