#include <m1infer/core/speculative_turn.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace m1infer::core {

AdaptiveSpecConfig resolve_spec_config(
    const std::optional<AdaptiveSpecConfig>& override_cfg,
    const AdaptiveSpecConfig& family_default) noexcept {
    return override_cfg.has_value() ? *override_cfg : family_default;
}

DFlash2RuntimeConfig resolve_dflash2_runtime_config(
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

double compute_expert_cache_hit_rate(const ExpertCacheSnapshot& before,
                                     const ExpertCacheSnapshot& after) noexcept {
    if (!before.valid || !after.valid) return -1.0;
    if (after.hits < before.hits || after.misses < before.misses) return -1.0;
    const std::uint64_t dh = after.hits - before.hits;
    const std::uint64_t dm = after.misses - before.misses;
    const std::uint64_t total = dh + dm;
    if (total == 0u) return -1.0;
    return static_cast<double>(dh) / static_cast<double>(total);
}

namespace {

bool is_verbose_attribution_enabled(const SpecTurnLogOptions& opts) noexcept {
    return (opts.primary_env != nullptr && std::getenv(opts.primary_env) != nullptr) ||
           (opts.secondary_env != nullptr && std::getenv(opts.secondary_env) != nullptr);
}

bool is_stop_token(std::span<const std::int32_t> stop_tokens, std::int32_t tok) noexcept {
    return std::find(stop_tokens.begin(), stop_tokens.end(), tok) != stop_tokens.end();
}

template <typename RollbackFn>
bool process_turn_emitted(std::span<const std::int32_t> tokens,
                          const SpeculativeTurnConfig& config,
                          const SpeculativeTurnCallbacks& callbacks,
                          SpeculativeTurnResult& result,
                          RollbackFn&& rollback_to_index) {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t tok = tokens[i];
        if (is_stop_token(config.stop_tokens, tok)) {
            result.final_seq_len = rollback_to_index(static_cast<std::uint32_t>(i));
            result.stop = SpeculativeTurnStop::StopToken;
            return true;
        }
        if (callbacks.emit_token) {
            callbacks.emit_token(tok);
        }
        ++result.emitted_count;
        if (result.emitted_count >= config.gen_cap) {
            result.stop = SpeculativeTurnStop::Length;
            return true;
        }
        if (callbacks.should_inject_reasoning_close &&
            callbacks.should_inject_reasoning_close()) {
            result.final_seq_len = rollback_to_index(static_cast<std::uint32_t>(i));
            result.stop = SpeculativeTurnStop::BudgetCut;
            return true;
        }
    }
    return false;
}

void finalize_turn_result(SpeculativeTurnResult& result,
                          const SpeculativeTurnConfig& config,
                          std::uint32_t current_seq_len,
                          const ExpertCacheSnapshot& cache_before,
                          const ExpertCacheSnapshot& cache_after,
                          bool preserve_existing_hit_rate) {
    if (result.stop != SpeculativeTurnStop::StopToken &&
        result.stop != SpeculativeTurnStop::BudgetCut) {
        result.final_seq_len = current_seq_len;
    }
    const double cache_hr = compute_expert_cache_hit_rate(cache_before, cache_after);
    if (!preserve_existing_hit_rate || cache_hr >= 0.0) {
        result.stats.expert_cache_hit_rate = cache_hr;
    }
    if (config.baseline_expert_cache_hit_rate >= 0.0) {
        result.stats.baseline_expert_cache_hit_rate = config.baseline_expert_cache_hit_rate;
    }
    result.attribution_line = format_spec_turn_attribution(
        config.log_opts, result.stats, is_verbose_attribution_enabled(config.log_opts));
    if (config.log_attribution && !result.attribution_line.empty()) {
        std::fprintf(stderr, "%s\n", result.attribution_line.c_str());
        std::fflush(stderr);
    }
}

} // namespace

std::string format_spec_turn_attribution(const SpecTurnLogOptions& opts,
                                         const SpecDecodeStats& s,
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

void log_spec_turn_attribution(const SpecTurnLogOptions& opts,
                               const SpecDecodeStats& s) {
    const std::string line =
        format_spec_turn_attribution(opts, s, is_verbose_attribution_enabled(opts));
    if (line.empty()) return;
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

SpeculativeTurnResult run_speculative_turn(
    SpeculativeTurnAdapter& adapter,
    const SpeculativeTurnConfig& config,
    const SpeculativeTurnCallbacks& callbacks) {
    SpeculativeTurnResult result;
    result.stats.baseline_expert_cache_hit_rate = config.baseline_expert_cache_hit_rate;

    AdaptiveDraftController controller(config.adaptive);
    const std::uint32_t page_k =
        config.max_draft_k > 0u ? config.max_draft_k : controller.config().max_k;
    const ExpertCacheSnapshot cache_before = adapter.expert_cache_snapshot();

    bool stopped_early = false;
    auto process_emitted = [&](std::span<const std::int32_t> tokens) {
        stopped_early = process_turn_emitted(
            tokens, config, callbacks, result,
            [&](std::uint32_t idx) { return adapter.rollback_to_index(idx); });
    };

    while (!stopped_early && result.emitted_count < config.gen_cap) {
        if (callbacks.should_abort && callbacks.should_abort()) {
            result.stop = SpeculativeTurnStop::Aborted;
            break;
        }
        if (callbacks.ensure_pages) {
            callbacks.ensure_pages(adapter.current_seq_len() + page_k + 1u);
        }

        const std::uint32_t remaining = config.gen_cap - result.emitted_count;
        const std::uint32_t current_k = controller.current_k();

        if (current_k == 0u) {
            const SpecFallbackStep fb = adapter.fallback_decode();
            const double hit_rate =
                compute_expert_cache_hit_rate(cache_before, adapter.expert_cache_snapshot());
            const std::uint32_t next_k = controller.observe_fallback_token(hit_rate);
            result.stats.record_round(
                /*offered=*/0u,
                /*accepted_in_round=*/0u,
                /*emitted_in_round=*/1u,
                /*is_fallback=*/true,
                next_k,
                /*round_draft_ms=*/0.0,
                fb.verify_ms,
                /*round_rollback_ms=*/0.0);
            const std::int32_t single[1] = {fb.token};
            process_emitted(single);
            continue;
        }

        const std::uint32_t draft_k = std::min(current_k, remaining);
        const SpecDraftStep drafted = adapter.draft(draft_k);
        if (drafted.tokens.empty()) {
            const SpecFallbackStep fb = adapter.fallback_decode();
            const double hit_rate =
                compute_expert_cache_hit_rate(cache_before, adapter.expert_cache_snapshot());
            const std::uint32_t next_k = controller.observe_fallback_token(hit_rate);
            result.stats.record_round(
                /*offered=*/0u,
                /*accepted_in_round=*/0u,
                /*emitted_in_round=*/1u,
                /*is_fallback=*/true,
                next_k,
                drafted.draft_ms,
                fb.verify_ms,
                /*round_rollback_ms=*/0.0);
            const std::int32_t single[1] = {fb.token};
            process_emitted(single);
            continue;
        }

        const SpecVerifyStep verified = adapter.verify(drafted.tokens);
        const std::uint32_t offered = static_cast<std::uint32_t>(drafted.tokens.size());
        const std::uint32_t accepted = std::min(verified.accepted, offered);
        const double hit_rate =
            compute_expert_cache_hit_rate(cache_before, adapter.expert_cache_snapshot());
        const std::uint32_t next_k = controller.observe(offered, accepted, hit_rate);

        result.stats.draft_gpu_ms += drafted.draft_gpu_ms;
        result.stats.selector_cpu_ms += drafted.selector_cpu_ms;
        if (verified.verify_union_unique.has_value()) {
            result.stats.record_verify_union(*verified.verify_union_unique);
        }
        result.stats.record_round(
            offered,
            accepted,
            static_cast<std::uint32_t>(verified.emitted.size()),
            /*is_fallback=*/false,
            next_k,
            drafted.draft_ms,
            verified.verify_ms,
            verified.rollback_ms);

        process_emitted(verified.emitted);
    }

    result.stats.final_k = controller.current_k();
    finalize_turn_result(result, config, adapter.current_seq_len(),
                         cache_before, adapter.expert_cache_snapshot(),
                         /*preserve_existing_hit_rate=*/false);
    return result;
}

SpeculativeTurnResult run_speculative_turn(
    SpeculativeRoundAdapter& adapter,
    const SpeculativeTurnConfig& config,
    const SpeculativeTurnCallbacks& callbacks) {
    SpeculativeTurnResult result;
    const std::uint32_t page_k = config.max_draft_k;
    const ExpertCacheSnapshot cache_before = adapter.expert_cache_snapshot();

    bool stopped_early = false;
    while (!stopped_early && result.emitted_count < config.gen_cap) {
        if (callbacks.should_abort && callbacks.should_abort()) {
            result.stop = SpeculativeTurnStop::Aborted;
            break;
        }
        if (callbacks.ensure_pages) {
            callbacks.ensure_pages(adapter.current_seq_len() + page_k + 1u);
        }
        const std::uint32_t remaining = config.gen_cap - result.emitted_count;
        const std::vector<std::int32_t> emitted = adapter.step_round(remaining);
        if (emitted.empty()) {
            break;
        }
        stopped_early = process_turn_emitted(
            emitted, config, callbacks, result,
            [&](std::uint32_t idx) { return adapter.rollback_to_index(idx); });
    }

    result.stats = adapter.stats();
    finalize_turn_result(result, config, adapter.current_seq_len(),
                         cache_before, adapter.expert_cache_snapshot(),
                         /*preserve_existing_hit_rate=*/true);
    return result;
}

} // namespace m1infer::core
