#pragma once

// One Warm Prefix Turn lifecycle shared by the family runners.
//
// The turn walks the Prefix Cache radix tree from the longest cached prefix,
// evaluates only the uncached suffix in chunks, captures Prefix Checkpoints at
// the configured boundaries (SystemBoundary, Periodic, TurnTip, AbortBoundary),
// commits the branch and hands eligible prefixes to the Prefix Store.
//
// A family supplies only what is genuinely family-specific through an Ops
// policy (see ActiveTurnOps and the qwen4exp policies):
//   validate(state, tokens)
//   max_chunk_tokens()
//   plan_fits(state, plan)
//   bind_plan(state, plan, tokens, cache_n)
//   reset(state)
//   evaluate(state, tokens, pos, prefill_math) -> optional logits
//   set_position(state, pos)
// and optionally before_plan() / after_commit().

#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/qwen35_runner.hpp> // ActivePrefixState, WarmPrefillOptions/Result
#include <m1infer/core/stage_profiler.hpp>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace m1infer::core {

struct WarmLmHeadAccess {
    template <typename Runner>
    static void run_lm_head_wait(Runner& r, std::uint32_t token_row_idx) {
        r.run_lm_head_wait(token_row_idx);
    }
    template <typename Runner>
    static const float* logits_ptr(const Runner& r) {
        return r.logits_ptr();
    }
    template <typename Runner>
    static std::uint32_t vocab_size(const Runner& r) {
        return r.vocab_size();
    }
};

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
    // whatever the state already held (the Ops may bind/reset itself instead).
    bool reset_on_miss = true;
    // eval_logits_f32_warm: return no logits when the turn aborted.
    bool aborted_returns_empty = true;
    // eval_logits_f32_warm: reset opaque state on a 100% cache hit without a
    // checkpoint.
    bool reset_on_miss_eval = true;
    // eval_logits_f32_warm: dump the last-token logits to the StageProfiler.
    bool dump_logits = true;
};

// Result of the shared turn, independent of each family's public result type.
struct WarmTurnOutcome {
    std::uint32_t cache_n = 0;
    std::uint32_t prompt_n = 0;
    std::uint32_t checkpoints_captured = 0;
    double prompt_ms = 0.0;
    double ttft_ms = 0.0;
    double prefix_restore_ms = 0.0;
    bool restored_from_prefix_store = false;
    bool aborted = false;
    // Logits of the last evaluated chunk for families that evaluate inline.
    std::vector<float> logits;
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
bool prefill_chunk(Runner& r,
                   std::span<const std::int32_t> tokens,
                   ActivePrefixState& state,
                   std::uint32_t start_pos,
                   bool prefill_math = true,
                   const std::function<bool()>& should_abort = {}) {
    if constexpr (requires { r.prefill(tokens, state, start_pos, prefill_math, should_abort); }) {
        return r.prefill(tokens, state, start_pos, prefill_math, should_abort).aborted;
    } else if constexpr (requires { r.prefill(tokens, state, start_pos, prefill_math); }) {
        r.prefill(tokens, state, start_pos, prefill_math);
        return false;
    } else {
        r.prefill(tokens, state, start_pos);
        return false;
    }
}

template <typename Options>
inline std::uint32_t scheduled_chunk(std::span<const std::int32_t> tokens,
                                     std::uint32_t pos,
                                     std::uint32_t chunk_limit,
                                     const Options& opts,
                                     std::uint32_t periodic) {
    std::uint32_t next_stop =
        std::min(static_cast<std::uint32_t>(tokens.size()), pos + chunk_limit);
    if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
        next_stop = opts.system_prefix_len;
    }
    if (opts.pre_think_prefix_len > pos && opts.pre_think_prefix_len < next_stop) {
        next_stop = opts.pre_think_prefix_len;
    }
    if (periodic > 0) {
        const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
        if (next_periodic > pos && next_periodic < next_stop) {
            next_stop = next_periodic;
        }
    }
    return next_stop;
}

} // namespace warm_detail

// The shared turn. `match` is the Prefix Cache lookup the family prepared (a
// qwen4exp family may downgrade a 100% hit to its parent before calling).
template <typename State, typename Pool, typename Ops, typename Options>
WarmTurnOutcome run_warm_turn_core(State& state,
                                   Pool& pool,
                                   std::span<const std::int32_t> tokens,
                                   const Options& opts,
                                   Ops& ops,
                                   WarmTurnPolicy policy,
                                   const PrefixLookupResult* precomputed_match = nullptr,
                                   double precomputed_restore_ms = 0.0,
                                   bool precomputed_restored = false) {
    WarmTurnOutcome out;
    if (tokens.empty()) {
        return out;
    }

    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const auto elapsed_ms = [&] {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };

    if (precomputed_match != nullptr) {
        out.prefix_restore_ms = precomputed_restore_ms;
        out.restored_from_prefix_store = precomputed_restored;
    } else {
        double restore_ms = 0.0;
        out.restored_from_prefix_store =
            pool.try_restore_from_prefix_store(tokens, opts.branch_id, &restore_ms);
        out.prefix_restore_ms = restore_ms;
    }

    auto& cache = pool.cache();
    const PrefixLookupResult match =
        precomputed_match != nullptr ? *precomputed_match : cache.lookup(tokens);
    const std::uint32_t cache_n = match.cache_n;
    out.cache_n = cache_n;

    if constexpr (requires { ops.before_plan(pool, tokens, cache); }) {
        ops.before_plan(pool, tokens, cache);
    }
    ops.validate(state, tokens);

    PinnedBranchGuard pin_guard(cache, cache.begin_branch_write(tokens, match));
    auto& plan = pin_guard.plan();
    if (!ops.plan_fits(state, plan)) {
        pin_guard.abort({}, opts.branch_id, std::nullopt);
        throw std::runtime_error("prefill_warm: page table exceeds capacity");
    }
    ops.bind_plan(state, plan, tokens, cache_n);

    if (match.checkpoint != nullptr) {
        pool.restore_checkpoint(state, *match.checkpoint);
    } else if (policy.reset_on_miss) {
        ops.reset(state);
    }

    std::vector<PrefixCheckpointData> captured;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t periodic = cache.config().periodic_checkpoint_interval;
    std::uint32_t pos = cache_n;

    const auto settle_abort = [&](bool capture_abort_cp) {
        if (policy.abort_policy == WarmAbortPolicy::AbortCheckpointOnly) {
            std::optional<PrefixCheckpointData> abort_cp;
            if (capture_abort_cp &&
                pos - cache_n >= cache.config().abort_checkpoint_min_new_tokens) {
                abort_cp = pool.capture_checkpoint(state, CheckpointKind::AbortBoundary,
                                                   pos, opts.branch_id);
            }
            pin_guard.abort(tokens.subspan(0, pos), opts.branch_id, std::move(abort_cp));
            ops.set_position(state, pos);
            out.prompt_n = pos - cache_n;
            out.checkpoints_captured = static_cast<std::uint32_t>(captured.size());
            out.aborted = true;
            out.prompt_ms = out.ttft_ms = elapsed_ms();
            return out;
        }
        const std::uint32_t last_cp_pos =
            captured.empty() ? cache_n : captured.back().token_pos;
        std::vector<PrefixCheckpointData> commit_cps = captured;
        if (capture_abort_cp &&
            pos - last_cp_pos >= cache.config().abort_checkpoint_min_new_tokens) {
            commit_cps.push_back(pool.capture_checkpoint(
                state, CheckpointKind::AbortBoundary, pos, opts.branch_id));
        }
        out.checkpoints_captured = static_cast<std::uint32_t>(commit_cps.size());
        if (pos > cache_n) {
            pin_guard.commit(tokens.subspan(0, pos), opts.branch_id, std::move(commit_cps));
        } else {
            pin_guard.abort(tokens.subspan(0, pos), opts.branch_id, std::nullopt);
        }
        ops.set_position(state, pos);
        out.prompt_n = pos - cache_n;
        out.aborted = true;
        out.prompt_ms = out.ttft_ms = elapsed_ms();
        return out;
    };

    while (pos < total) {
        if (opts.should_abort && opts.should_abort()) {
            return settle_abort(/*capture_abort_cp=*/true);
        }

        const std::uint32_t next_stop = warm_detail::scheduled_chunk(
            tokens, pos, ops.max_chunk_tokens(), opts, periodic);
        bool chunk_aborted = false;
        std::vector<float> logits;
        if constexpr (requires {
                          ops.evaluate(state, tokens.subspan(pos, next_stop - pos), pos,
                                       /*prefill_math=*/true, opts.should_abort, chunk_aborted);
                      }) {
            logits = ops.evaluate(state, tokens.subspan(pos, next_stop - pos), pos,
                                  /*prefill_math=*/true, opts.should_abort, chunk_aborted);
        } else {
            logits = ops.evaluate(state, tokens.subspan(pos, next_stop - pos), pos,
                                  /*prefill_math=*/true);
        }
        if (chunk_aborted) {
            // On a mid-chunk abort, PreserveCaptured (hybrid SSM) models may
            // have partially mutated in-place recurrent state, so we must not
            // capture a torn AbortBoundary Prefix Checkpoint at `pos`. Gemma4's
            // SWA checkpoint only reads untouched KV pages strictly before `pos`.
            const bool allow_abort_cp =
                (policy.abort_policy == WarmAbortPolicy::AbortCheckpointOnly);
            return settle_abort(allow_abort_cp);
        }
        if (!logits.empty()) {
            out.logits = std::move(logits);
        }
        pos = next_stop;

        if (opts.system_prefix_len > 0 && pos == opts.system_prefix_len && pos > cache_n) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::SystemBoundary, pos, opts.branch_id));
        } else if (opts.pre_think_prefix_len > 0 && pos == opts.pre_think_prefix_len &&
                   pos > cache_n && pos < total) {
            captured.push_back(
                pool.capture_checkpoint(state, CheckpointKind::Periodic, pos, opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(
                pool.capture_checkpoint(state, CheckpointKind::Periodic, pos, opts.branch_id));
        }
    }

    if (opts.capture_turn_tip && total > cache_n) {
        captured.push_back(
            pool.capture_checkpoint(state, CheckpointKind::TurnTip, total, opts.branch_id));
    }

    out.checkpoints_captured = static_cast<std::uint32_t>(captured.size());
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
    pin_guard.commit(tokens, opts.branch_id, std::move(captured));
    ops.set_position(state, total);

    if constexpr (requires {
                      ops.after_commit(pool, state, tokens, plan, cache_n, opts, async_cp,
                                       extra_store_cps);
                  }) {
        if (total > cache_n) {
            ops.after_commit(pool, state, tokens, plan, cache_n, opts, async_cp,
                             extra_store_cps);
        }
    }

    out.prompt_n = total - cache_n;
    out.prompt_ms = out.ttft_ms = elapsed_ms();
    return out;
}

// ---------------------------------------------------------------------------
// ActivePrefixState families (qwen35, gemma4, qwen35moe, gemma4moe)
// ---------------------------------------------------------------------------

template <typename Runner>
struct ActiveTurnOps {
    Runner& r;

    void validate(ActivePrefixState& state, std::span<const std::int32_t> tokens) {
        if (tokens.size() > state.max_seq_len()) {
            throw std::runtime_error(
                "prefill_warm: sequence exceeds ActivePrefixState capacity");
        }
    }
    std::uint32_t max_chunk_tokens() { return warm_detail::chunk_limit(r); }
    bool plan_fits(ActivePrefixState& state, const PrefixCache::BranchWritePlan& plan) {
        return plan.page_table.size() <= state.max_pages;
    }
    void bind_plan(ActivePrefixState& state,
                   const PrefixCache::BranchWritePlan& plan,
                   std::span<const std::int32_t>,
                   std::uint32_t) {
        auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
        for (std::size_t i = 0; i < plan.page_table.size(); ++i) {
            pt[i] = plan.page_table[i];
        }
    }
    void reset(ActivePrefixState& state) { state.reset(); }
    std::vector<float> evaluate(ActivePrefixState& state,
                                std::span<const std::int32_t> tokens,
                                std::uint32_t pos,
                                bool prefill_math,
                                const std::function<bool()>& should_abort,
                                bool& aborted) {
        aborted = warm_detail::prefill_chunk(r, tokens, state, pos, prefill_math, should_abort);
        return {};
    }
    void set_position(ActivePrefixState& state, std::uint32_t pos) {
        state.current_seq_len = pos;
    }
    template <typename Pool, typename Options>
    void after_commit(Pool& pool,
                      ActivePrefixState& /*state*/,
                      std::span<const std::int32_t> tokens,
                      const PrefixCache::BranchWritePlan& plan,
                      std::uint32_t cache_n,
                      const Options& opts,
                      const std::optional<PrefixCheckpointData>& async_cp,
                      const std::vector<PrefixCheckpointData>& extra_store_cps) {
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
                                             opts.capture_turn_tip,
                                             static_cast<std::uint32_t>(tokens.size()) -
                                                 cache_n);
    }
};

template <typename Runner, typename Pool>
WarmPrefillResult run_warm_turn(Runner& r,
                                Pool& pool,
                                std::span<const std::int32_t> tokens,
                                ActivePrefixState& state,
                                const WarmPrefillOptions& opts,
                                WarmTurnPolicy policy = {}) {
    ActiveTurnOps<Runner> ops{r};
    const auto out = run_warm_turn_core(state, pool, tokens, opts, ops, policy);
    return WarmPrefillResult{out.cache_n,
                             out.prompt_n,
                             out.prompt_ms,
                             out.ttft_ms,
                             out.prefix_restore_ms,
                             out.restored_from_prefix_store,
                             out.aborted,
                             out.checkpoints_captured};
}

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
        return {};
    }

    const std::uint32_t chunk = warm_detail::chunk_limit(r);
    std::uint32_t last_row = 0;
    if (res.prompt_n == 0) {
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
        const std::uint32_t rem_n =
            static_cast<std::uint32_t>(tokens.size()) - rem_start;
        warm_detail::prefill_chunk(r, tokens.subspan(rem_start, rem_n), state, rem_start,
                                   /*prefill_math=*/false);
        const std::uint32_t chunk_rem = rem_n % chunk;
        last_row = (chunk_rem == 0 ? chunk : chunk_rem) - 1u;
    } else {
        const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t periodic = pool.cache().config().periodic_checkpoint_interval;
        std::uint32_t pos = res.cache_n;
        std::uint32_t last_chunk_n = 1;
        while (pos < total) {
            const std::uint32_t next_stop = warm_detail::scheduled_chunk(
                tokens, pos, chunk, opts, periodic);
            last_chunk_n = next_stop - pos;
            pos = next_stop;
        }
        last_row = last_chunk_n - 1u;
    }

    if constexpr (requires {
                      { r.verify_logits_row(last_row) } -> std::same_as<std::span<const float>>;
                  }) {
        const auto logits = r.verify_logits_row(last_row);
        if (policy.dump_logits) {
            StageProfiler::instance().dump("logits",
                                           "warm_pos" + std::to_string(tokens.size() - 1u),
                                           logits.data(), logits.size(), /*src_is_f16=*/false);
        }
        return std::vector<float>(logits.begin(), logits.end());
    } else {
        WarmLmHeadAccess::run_lm_head_wait(r, last_row);

        const float* logits_ptr = WarmLmHeadAccess::logits_ptr(r);
        const std::uint32_t vocab_size = WarmLmHeadAccess::vocab_size(r);
        if (policy.dump_logits) {
            StageProfiler::instance().dump("logits",
                                           "warm_pos" + std::to_string(tokens.size() - 1u),
                                           logits_ptr, vocab_size, /*src_is_f16=*/false);
        }
        return std::vector<float>(logits_ptr, logits_ptr + vocab_size);
    }
}

} // namespace m1infer::core
