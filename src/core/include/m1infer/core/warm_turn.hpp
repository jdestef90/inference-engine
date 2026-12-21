#pragma once

// One Warm Prefix Turn lifecycle shared by the family runners.
//
// The turn walks the Prefix Cache radix tree from the longest cached prefix,
// evaluates only the uncached suffix in chunks, captures Prefix Checkpoints at
// the configured boundaries (SystemBoundary, Periodic, TurnTip, AbortBoundary),
// commits the branch and hands eligible prefixes to the Prefix Store.
//
// A family runner supplies only what is genuinely family-specific through the
// small interface below:
//   std::uint32_t max_chunk_tokens() const;
//   void prefill(std::span<const std::int32_t>, ActivePrefixState&, std::uint32_t start_pos
//                [, bool prefill_math]);
//   void run_lm_head_wait(std::uint32_t token_row);   // encode + commit + wait
//   const float* logits_ptr() const;
//   std::uint32_t vocab_size() const;
// and a Prefix Pool with cache(), capture_checkpoint(), restore_checkpoint(),
// try_restore_from_prefix_store() and maybe_enqueue_async_write_behind().

#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/qwen35_runner.hpp> // ActivePrefixState, WarmPrefillOptions/Result
#include <m1infer/core/stage_profiler.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace m1infer::core {

// How an aborted Warm Prefix Turn settles the branch it was writing.
enum class WarmAbortPolicy {
    // Preserve checkpoints captured so far, add an AbortBoundary when enough
    // new tokens ran since the last checkpoint, and commit the evaluated
    // prefix (qwen35, qwen35moe, qwen4exp).
    PreserveCaptured,
    // Discard captured checkpoints and commit only an AbortBoundary (or
    // nothing) measured from the cache hit (gemma4, gemma4moe).
    AbortCheckpointOnly,
};

struct WarmTurnPolicy {
    WarmAbortPolicy abort_policy = WarmAbortPolicy::PreserveCaptured;
    // Reset opaque state when the cache hit carries no checkpoint. False keeps
    // whatever the state already held (gemma4).
    bool reset_on_miss = true;
    // eval_logits_f32_warm: return no logits when the turn aborted.
    bool aborted_returns_empty = true;
    // eval_logits_f32_warm: reset opaque state on a 100% cache hit without a
    // checkpoint. qwen35/qwen35moe reset, gemma4/gemma4moe do not.
    bool reset_on_miss_eval = true;
    // eval_logits_f32_warm: dump the last-token logits to the StageProfiler.
    bool dump_logits = true;
};

namespace warm_detail {

template <typename Runner>
std::uint32_t chunk_limit(Runner& r) {
    if constexpr (requires { r.max_chunk_tokens(); }) {
        return r.max_chunk_tokens();
    } else {
        return r.prefill_runner().max_chunk_tokens();
    }
}

template <typename Runner>
void prefill_chunk(Runner& r,
                   std::span<const std::int32_t> tokens,
                   ActivePrefixState& state,
                   std::uint32_t start_pos,
                   bool prefill_math = true) {
    if constexpr (requires {
                      r.prefill(tokens, state, start_pos, prefill_math);
                  }) {
        r.prefill(tokens, state, start_pos, prefill_math);
    } else {
        r.prefill(tokens, state, start_pos);
    }
}

} // namespace warm_detail

// Runs the shared Warm Prefix Turn. Returns the same WarmPrefillResult the
// per-family implementations used to build by hand.
template <typename Runner, typename Pool>
WarmPrefillResult run_warm_turn(Runner& r,
                                Pool& pool,
                                std::span<const std::int32_t> tokens,
                                ActivePrefixState& state,
                                const WarmPrefillOptions& opts,
                                WarmTurnPolicy policy = {}) {
    if (tokens.empty()) {
        return {};
    }
    if (tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("prefill_warm: sequence exceeds ActivePrefixState capacity");
    }

    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    double restore_ms = 0.0;
    const bool restored = pool.try_restore_from_prefix_store(tokens, opts.branch_id, &restore_ms);

    auto& cache = pool.cache();
    const auto match = cache.lookup(tokens);
    const std::uint32_t cache_n = match.cache_n;
    auto plan = cache.begin_branch_write(tokens, match);

    if (plan.page_table.size() > state.max_pages) {
        cache.abort_branch_write(plan.pin_handle, {}, plan, opts.branch_id, std::nullopt);
        throw std::runtime_error("prefill_warm: page_table exceeds ActivePrefixState max_pages");
    }
    auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
    for (std::size_t i = 0; i < plan.page_table.size(); ++i) {
        pt[i] = plan.page_table[i];
    }

    if (match.checkpoint != nullptr) {
        pool.restore_checkpoint(state, *match.checkpoint);
    } else if (policy.reset_on_miss) {
        state.reset();
    }

    std::vector<PrefixCheckpointData> captured;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t periodic = cache.config().periodic_checkpoint_interval;
    std::uint32_t pos = cache_n;

    while (pos < total) {
        if (opts.should_abort && opts.should_abort()) {
            const auto elapsed_ms = [&] {
                return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            };
            if (policy.abort_policy == WarmAbortPolicy::AbortCheckpointOnly) {
                std::optional<PrefixCheckpointData> abort_cp;
                if (pos - cache_n >= cache.config().abort_checkpoint_min_new_tokens) {
                    abort_cp = pool.capture_checkpoint(state, CheckpointKind::AbortBoundary,
                                                       pos, opts.branch_id);
                }
                cache.abort_branch_write(plan.pin_handle, tokens.subspan(0, pos), plan,
                                         opts.branch_id, std::move(abort_cp));
                state.current_seq_len = pos;
                const double ms = elapsed_ms();
                return WarmPrefillResult{cache_n,
                                         pos - cache_n,
                                         ms,
                                         ms,
                                         restore_ms,
                                         restored,
                                         true,
                                         static_cast<std::uint32_t>(captured.size())};
            }
            const std::uint32_t last_cp_pos =
                captured.empty() ? cache_n : captured.back().token_pos;
            std::vector<PrefixCheckpointData> commit_cps = captured;
            if (pos - last_cp_pos >= cache.config().abort_checkpoint_min_new_tokens) {
                commit_cps.push_back(pool.capture_checkpoint(
                    state, CheckpointKind::AbortBoundary, pos, opts.branch_id));
            }
            const std::uint32_t n_cp = static_cast<std::uint32_t>(commit_cps.size());
            if (pos > cache_n) {
                cache.commit_branch_write(plan.pin_handle, tokens.subspan(0, pos), plan,
                                          opts.branch_id, std::move(commit_cps));
            } else {
                cache.abort_branch_write(plan.pin_handle, tokens.subspan(0, pos), plan,
                                         opts.branch_id, std::nullopt);
            }
            state.current_seq_len = pos;
            const double ms = elapsed_ms();
            return WarmPrefillResult{
                cache_n, pos - cache_n, ms, ms, restore_ms, restored, true, n_cp};
        }

        std::uint32_t next_stop =
            std::min(total, pos + warm_detail::chunk_limit(r));
        if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
            next_stop = opts.system_prefix_len;
        }
        if (periodic > 0) {
            const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
            if (next_periodic > pos && next_periodic < next_stop) {
                next_stop = next_periodic;
            }
        }

        warm_detail::prefill_chunk(r, tokens.subspan(pos, next_stop - pos), state, pos);
        pos = next_stop;

        if (opts.system_prefix_len > 0 && pos == opts.system_prefix_len && pos > cache_n) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::SystemBoundary, pos, opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(
                pool.capture_checkpoint(state, CheckpointKind::Periodic, pos, opts.branch_id));
        }
    }

    if (opts.capture_turn_tip && total > cache_n) {
        captured.push_back(
            pool.capture_checkpoint(state, CheckpointKind::TurnTip, total, opts.branch_id));
    }

    const std::uint32_t n_cp = static_cast<std::uint32_t>(captured.size());
    std::optional<PrefixCheckpointData> async_cp;
    if (!captured.empty() && captured.back().token_pos == total) {
        async_cp = captured.back();
    }
    std::vector<PrefixCheckpointData> extra_store_cps;
    for (const auto& cp : captured) {
        if (cp.token_pos > cache_n && cp.token_pos < total &&
            (cp.kind == CheckpointKind::SystemBoundary ||
             cp.kind == CheckpointKind::Periodic)) {
            extra_store_cps.push_back(cp);
        }
    }
    cache.commit_branch_write(plan.pin_handle, tokens, plan, opts.branch_id,
                              std::move(captured));
    state.current_seq_len = total;

    if (total > cache_n) {
        for (const auto& cp : extra_store_cps) {
            const std::size_t cp_pages = (static_cast<std::size_t>(cp.token_pos) + 255u) / 256u;
            pool.maybe_enqueue_async_write_behind(
                tokens.subspan(0, cp.token_pos),
                std::span<const std::uint32_t>(plan.page_table.data(),
                                              std::min(cp_pages, plan.page_table.size())),
                &cp,
                /*is_branch_tip=*/false,
                cp.token_pos - cache_n);
        }
        pool.maybe_enqueue_async_write_behind(tokens, plan.page_table,
                                             async_cp ? &*async_cp : nullptr,
                                             opts.capture_turn_tip, total - cache_n);
    }

    const double ms =
        std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    return WarmPrefillResult{cache_n, total - cache_n, ms, ms, restore_ms, restored, false, n_cp};
}

// eval_logits_f32_warm: run the turn, then produce full-vocabulary FP32 logits
// for the last evaluated token.
template <typename Runner, typename Pool>
std::vector<float> run_eval_logits_warm(Runner& r,
                                        Pool& pool,
                                        std::span<const std::int32_t> tokens,
                                        ActivePrefixState& state,
                                        const WarmPrefillOptions& opts,
                                        WarmPrefillResult* out_result = nullptr,
                                        WarmTurnPolicy policy = {}) {
    if (tokens.empty()) {
        throw std::invalid_argument("eval_logits_f32_warm: empty tokens");
    }
    const WarmPrefillResult res = run_warm_turn(r, pool, tokens, state, opts, policy);
    if (out_result != nullptr) {
        *out_result = res;
    }
    if (policy.aborted_returns_empty && res.aborted) {
        // The submitted chunk drained at the abort boundary; there is no
        // valid last-token row to run the LM head over.
        return {};
    }

    const std::uint32_t chunk = warm_detail::chunk_limit(r);
    std::uint32_t last_row = 0;
    if (res.prompt_n == 0) {
        // 100% cache hit: continue from the checkpoint (or the state) with
        // decode-sized arithmetic, matching what decode_step wrote.
        const auto prev_tokens = tokens.subspan(0, tokens.size() - 1);
        auto m_prev = pool.cache().lookup(prev_tokens);
        if (m_prev.cache_n == 0 && !prev_tokens.empty()) {
            if (pool.try_restore_from_prefix_store(prev_tokens, opts.branch_id)) {
                m_prev = pool.cache().lookup(prev_tokens);
            }
        }
        if (m_prev.checkpoint != nullptr) {
            pool.restore_checkpoint(state, *m_prev.checkpoint);
        } else if (policy.reset_on_miss_eval) {
            state.reset();
        }
        const std::uint32_t rem_start = m_prev.cache_n;
        const std::uint32_t rem_n = static_cast<std::uint32_t>(tokens.size()) - rem_start;
        warm_detail::prefill_chunk(r, tokens.subspan(rem_start, rem_n), state, rem_start,
                                   /*prefill_math=*/false);
        const std::uint32_t chunk_rem = rem_n % chunk;
        last_row = (chunk_rem == 0 ? chunk : chunk_rem) - 1u;
    } else {
        // prefill_warm split at checkpoint boundaries; recompute the final
        // chunk length exactly so the LM head reads its last row.
        const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t periodic = pool.cache().config().periodic_checkpoint_interval;
        std::uint32_t pos = res.cache_n;
        std::uint32_t last_chunk_n = 1;
        while (pos < total) {
            std::uint32_t next_stop = std::min(total, pos + chunk);
            if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
                next_stop = opts.system_prefix_len;
            }
            if (periodic > 0) {
                const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
                if (next_periodic > pos && next_periodic < next_stop) {
                    next_stop = next_periodic;
                }
            }
            last_chunk_n = next_stop - pos;
            pos = next_stop;
        }
        last_row = last_chunk_n - 1u;
    }

    r.run_lm_head_wait(last_row);

    const float* logits_ptr = r.logits_ptr();
    if (policy.dump_logits) {
        StageProfiler::instance().dump("logits",
                                       "warm_pos" + std::to_string(tokens.size() - 1u),
                                       logits_ptr, r.vocab_size(), /*src_is_f16=*/false);
    }
    return std::vector<float>(logits_ptr, logits_ptr + r.vocab_size());
}

} // namespace m1infer::core
