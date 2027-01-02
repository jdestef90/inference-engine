#include <m1infer/server/generation_engine.hpp>
#include <m1infer/core/speculative_turn.hpp>

#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/prefix_state.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/qwen3next_speculate.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/ple_table.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <malloc/malloc.h>

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>

namespace m1infer::server {
namespace {

// Logs the exact DFlash 2 companion MemoryLedger carve-out and the remaining
// Expert Cache capacity after ExpertStreamedModelPool::load (#333). Starvation
// of the cache is logged at warn level so --draft-model's cost is visible.
void log_dflash2_companion_budget(const core::DFlash2BudgetEstimate& estimate,
                                  const core::ExpertStreamedBudget& budget) {
    const bool starved = core::dflash2_companion_starves_expert_cache(
        budget.expert_cache_capacity_bytes, budget.slot_bytes);
    const std::string msg = core::format_dflash2_companion_budget(
        estimate, budget.expert_cache_capacity_bytes, budget.slot_bytes);
    std::fprintf(stderr, "level=%s msg=\"%s\"\n", starved ? "warn" : "info", msg.c_str());
    std::fflush(stderr);
}

core::SpeculativeTurnConfig make_step_turn_config(
    std::uint32_t gen_cap,
    std::size_t already_generated,
    const std::vector<std::int32_t>& stop_tokens,
    std::uint32_t max_draft_k,
    const core::SpecTurnLogOptions& log_opts,
    double baseline_expert_cache_hit_rate = -1.0) {
    core::SpeculativeTurnConfig cfg;
    // Inner speculators own adaptive K scheduling (including suffix hits and
    // fallback probing); keep the outer turn loop strictly in step mode so
    // adaptive controllers cannot diverge or double-count.
    cfg.adaptive.enabled = false;
    cfg.adaptive.min_k = 1u;
    cfg.adaptive.max_k = std::max(1u, max_draft_k);
    cfg.adaptive.initial_k = cfg.adaptive.max_k;
    cfg.gen_cap = gen_cap > already_generated
                      ? static_cast<std::uint32_t>(gen_cap - already_generated)
                      : 0u;
    cfg.stop_tokens = stop_tokens;
    cfg.baseline_expert_cache_hit_rate = baseline_expert_cache_hit_rate;
    cfg.max_draft_k = max_draft_k;
    cfg.log_opts = log_opts;
    cfg.log_attribution = false;
    return cfg;
}

template <typename EmitFn, typename EnsurePagesFn>
core::SpeculativeTurnCallbacks make_turn_callbacks(const GenerationCallbacks& callbacks,
                                                   EmitFn&& emit_token,
                                                   EnsurePagesFn&& ensure_pages) {
    core::SpeculativeTurnCallbacks turn_cbs;
    turn_cbs.emit_token = [&emit_token](std::int32_t tok) { emit_token(tok); };
    turn_cbs.ensure_pages = [&ensure_pages](std::uint32_t req_len) { ensure_pages(req_len); };
    turn_cbs.should_abort = callbacks.should_abort;
    turn_cbs.should_inject_reasoning_close = callbacks.should_inject_reasoning_close;
    return turn_cbs;
}

bool apply_spec_turn_result(core::SpeculativeTurnResult& turn,
                            const core::SpeculativeTurnConfig& turn_cfg,
                            std::uint32_t final_k,
                            const core::ExpertCacheSnapshot& cache_before,
                            const core::ExpertCacheSnapshot& cache_after,
                            GenerationResult& result,
                            std::uint32_t& pos,
                            bool& hit_length,
                            bool& budget_cut) {
    turn.stats.final_k = final_k;
    if (cache_before.valid && cache_after.valid) {
        turn.stats.expert_cache_hit_rate =
            core::compute_expert_cache_hit_rate(cache_before, cache_after);
    }
    result.timings.spec_drafted += turn.stats.drafted;
    result.timings.spec_accepted += turn.stats.accepted;
    result.timings.spec_steps += turn.stats.steps;
    core::log_spec_turn_attribution(turn_cfg.log_opts, turn.stats);

    if (turn.stop == core::SpeculativeTurnStop::Aborted) {
        result.stop = StopKind::Aborted;
    } else if (turn.stop == core::SpeculativeTurnStop::Length) {
        hit_length = true;
    }
    pos = turn.final_seq_len;
    if (turn.stop == core::SpeculativeTurnStop::BudgetCut) {
        budget_cut = true;
        return false;
    }
    return true;
}

class DFlash2TurnAdapter final : public core::SpeculativeTurnAdapter {
public:
    DFlash2TurnAdapter(core::DFlash2Speculator& spec,
                       const core::ActivePrefixState& state,
                       std::uint32_t gen_cap,
                       const std::vector<std::int32_t>& generated)
        : spec_(spec), state_(state), gen_cap_(gen_cap), generated_(generated) {}

    std::uint32_t current_seq_len() const override { return state_.current_seq_len; }

    core::SpecDraftStep draft(std::uint32_t) override {
        const core::SpecDecodeStats prev = spec_.stats();
        const auto round = spec_.step(remaining());
        const core::SpecDecodeStats& cur = spec_.stats();

        const double draft_ms = cur.draft_ms - prev.draft_ms;
        const double draft_gpu_ms = cur.draft_gpu_ms - prev.draft_gpu_ms;
        const double selector_cpu_ms = cur.selector_cpu_ms - prev.selector_cpu_ms;
        const double verify_ms = cur.verify_ms - prev.verify_ms;
        const double rollback_ms = cur.rollback_ms - prev.rollback_ms;
        std::optional<std::uint64_t> union_delta;
        if (cur.verify_union_steps > prev.verify_union_steps) {
            union_delta = cur.verify_union_unique - prev.verify_union_unique;
        }

        if (round.used_fallback || round.drafted == 0u) {
            pending_fallback_ = core::SpecFallbackStep{
                round.emitted.empty() ? 0 : round.emitted.front(),
                verify_ms};
            return core::SpecDraftStep{{}, draft_ms, draft_gpu_ms, selector_cpu_ms};
        }
        pending_verify_ = core::SpecVerifyStep{
            round.accepted,
            round.emitted,
            verify_ms,
            rollback_ms,
            union_delta};
        return core::SpecDraftStep{
            std::vector<std::int32_t>(round.drafted, 0),
            draft_ms,
            draft_gpu_ms,
            selector_cpu_ms};
    }

    core::SpecVerifyStep verify(std::span<const std::int32_t>) override {
        return std::move(pending_verify_);
    }

    core::SpecFallbackStep fallback_decode() override {
        if (pending_fallback_.has_value()) {
            core::SpecFallbackStep fb = *pending_fallback_;
            pending_fallback_.reset();
            return fb;
        }
        const core::SpecDecodeStats prev = spec_.stats();
        const auto round = spec_.step(remaining());
        const core::SpecDecodeStats& cur = spec_.stats();
        return core::SpecFallbackStep{
            round.emitted.empty() ? 0 : round.emitted.front(),
            cur.verify_ms - prev.verify_ms};
    }

    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        return spec_.rollback_emitted_tail(keep_emitted);
    }

private:
    std::uint32_t remaining() const noexcept {
        return gen_cap_ > generated_.size()
                   ? static_cast<std::uint32_t>(gen_cap_ - generated_.size())
                   : 0u;
    }

    core::DFlash2Speculator& spec_;
    const core::ActivePrefixState& state_;
    std::uint32_t gen_cap_;
    const std::vector<std::int32_t>& generated_;
    core::SpecVerifyStep pending_verify_{};
    std::optional<core::SpecFallbackStep> pending_fallback_{};
};

template <typename PrefixPool>
class Gemma4MtpTurnAdapter final : public core::SpeculativeTurnAdapter {
public:
    Gemma4MtpTurnAdapter(core::Gemma4MtpSpeculator& spec,
                         PrefixPool& prefix_pool,
                         core::ActivePrefixState& state,
                         std::uint32_t prompt_len,
                         std::uint32_t gen_cap,
                         const std::vector<std::int32_t>& generated)
        : spec_(spec),
          prefix_pool_(prefix_pool),
          state_(state),
          prompt_len_(prompt_len),
          round_base_len_(prompt_len),
          gen_cap_(gen_cap),
          generated_(generated) {}

    std::uint32_t current_seq_len() const override { return state_.current_seq_len; }

    core::SpecDraftStep draft(std::uint32_t) override {
        round_base_len_ = prompt_len_ + static_cast<std::uint32_t>(generated_.size());
        const auto round = spec_.step(state_, remaining());
        if (round.offered_drafts == 0u) {
            pending_fallback_ = core::SpecFallbackStep{
                round.emitted.empty() ? 0 : round.emitted.front(),
                round.verify_ms};
            return core::SpecDraftStep{{}, round.draft_ms, 0.0, 0.0};
        }
        pending_verify_ = core::SpecVerifyStep{
            round.accepted_drafts,
            round.emitted,
            round.verify_ms,
            round.rollback_ms,
            std::nullopt};
        return core::SpecDraftStep{
            std::vector<std::int32_t>(round.offered_drafts, 0),
            round.draft_ms,
            0.0,
            0.0};
    }

    core::SpecVerifyStep verify(std::span<const std::int32_t>) override {
        return std::move(pending_verify_);
    }

    core::SpecFallbackStep fallback_decode() override {
        if (pending_fallback_.has_value()) {
            core::SpecFallbackStep fb = *pending_fallback_;
            pending_fallback_.reset();
            return fb;
        }
        round_base_len_ = prompt_len_ + static_cast<std::uint32_t>(generated_.size());
        const auto round = spec_.step(state_, remaining());
        return core::SpecFallbackStep{
            round.emitted.empty() ? 0 : round.emitted.front(),
            round.verify_ms};
    }

    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        const std::uint32_t target_kv_len = round_base_len_ + keep_emitted;
        if (state_.current_seq_len > target_kv_len) {
            (void)prefix_pool_.rollback_kv_tail(state_, target_kv_len);
        }
        return target_kv_len;
    }

private:
    std::uint32_t remaining() const noexcept {
        return gen_cap_ > generated_.size()
                   ? static_cast<std::uint32_t>(gen_cap_ - generated_.size())
                   : 0u;
    }

    core::Gemma4MtpSpeculator& spec_;
    PrefixPool& prefix_pool_;
    core::ActivePrefixState& state_;
    std::uint32_t prompt_len_;
    std::uint32_t round_base_len_;
    std::uint32_t gen_cap_;
    const std::vector<std::int32_t>& generated_;
    core::SpecVerifyStep pending_verify_{};
    std::optional<core::SpecFallbackStep> pending_fallback_{};
};

class Qwen4ExpHybridTurnAdapter final : public core::SpeculativeTurnAdapter {
public:
    Qwen4ExpHybridTurnAdapter(core::Qwen4ExpHybridSpecSession& spec,
                              core::Qwen4ExpMetalState& trunk_state,
                              core::Qwen4ExpNextnMetalState& mtp_state,
                              std::int32_t initial_pending_token)
        : spec_(spec),
          trunk_state_(trunk_state),
          mtp_state_(mtp_state),
          next_tok_(initial_pending_token) {}

    std::uint32_t current_seq_len() const override {
        return trunk_state_.prefix.current_seq_len;
    }

    core::SpecDraftStep draft(std::uint32_t) override {
        const auto prev = spec_.stats();
        const auto outcome = spec_.step_greedy(next_tok_, trunk_state_, mtp_state_);
        next_tok_ = outcome.bonus_token;
        const auto& cur = spec_.stats();

        const std::uint32_t offered =
            static_cast<std::uint32_t>(cur.drafted_tokens - prev.drafted_tokens);
        const std::uint32_t accepted =
            static_cast<std::uint32_t>(cur.accepted_tokens - prev.accepted_tokens);
        const double draft_ms = cur.draft_ms - prev.draft_ms;
        const double verify_ms = cur.verify_ms - prev.verify_ms;
        const double rollback_ms = cur.rollback_ms - prev.rollback_ms;
        const bool is_fallback =
            (cur.fallback_rounds > prev.fallback_rounds) || (offered == 0u);

        if (is_fallback) {
            pending_fallback_ = core::SpecFallbackStep{
                outcome.emitted.empty() ? outcome.bonus_token : outcome.emitted.front(),
                verify_ms};
            return core::SpecDraftStep{{}, draft_ms, 0.0, 0.0};
        }
        pending_verify_ = core::SpecVerifyStep{
            accepted,
            outcome.emitted,
            verify_ms,
            rollback_ms,
            std::nullopt};
        return core::SpecDraftStep{
            std::vector<std::int32_t>(offered, 0),
            draft_ms,
            0.0,
            0.0};
    }

    core::SpecVerifyStep verify(std::span<const std::int32_t>) override {
        return std::move(pending_verify_);
    }

    core::SpecFallbackStep fallback_decode() override {
        if (pending_fallback_.has_value()) {
            core::SpecFallbackStep fb = *pending_fallback_;
            pending_fallback_.reset();
            return fb;
        }
        const auto prev = spec_.stats();
        const auto outcome = spec_.step_greedy(next_tok_, trunk_state_, mtp_state_);
        next_tok_ = outcome.bonus_token;
        const auto& cur = spec_.stats();
        return core::SpecFallbackStep{
            outcome.emitted.empty() ? outcome.bonus_token : outcome.emitted.front(),
            cur.verify_ms - prev.verify_ms};
    }

    std::uint32_t rollback_to_index(std::uint32_t) override {
        return trunk_state_.prefix.current_seq_len;
    }

private:
    core::Qwen4ExpHybridSpecSession& spec_;
    core::Qwen4ExpMetalState& trunk_state_;
    core::Qwen4ExpNextnMetalState& mtp_state_;
    std::int32_t next_tok_;
    core::SpecVerifyStep pending_verify_{};
    std::optional<core::SpecFallbackStep> pending_fallback_{};
};

struct ResolvedCtxRequest {
    std::uint32_t tokens = core::kDefaultPinnedContextTokens;
    bool is_explicit = false;
};

ResolvedCtxRequest resolve_ctx_request(const RealEngineConfig& cfg,
                                       const core::ModelDescriptor& entry) {
    if (entry.context_tokens > 0) {
        return {entry.context_tokens, true};
    }
    if (cfg.ctx_size_explicit && cfg.ctx_size_tokens > 0) {
        return {cfg.ctx_size_tokens, true};
    }
    return {core::kDefaultPinnedContextTokens, false};
}

std::uint64_t compute_max_prefix_budget_for_moe(std::uint64_t available_bytes,
                                                std::uint64_t dense_bytes,
                                                std::uint64_t extra_fixed_bytes,
                                                std::uint64_t kv_bytes_per_page) {
    const std::uint64_t base_fixed =
        core::page_align(dense_bytes) + core::kExpertStreamedScratchBytes + extra_fixed_bytes;
    if (available_bytes <= base_fixed) {
        return 0;
    }
    const std::uint64_t rem = available_bytes - base_fixed;
    // Leave at least kMinExpertCacheFloorBytes for the Expert Cache (which also
    // backs elastic Mode-A staging under #340), unless this is a tiny synthetic
    // ledger test where total remaining RAM is smaller than the floor.
    if (rem > core::kMinExpertCacheFloorBytes + kv_bytes_per_page) {
        return rem - core::kMinExpertCacheFloorBytes;
    }
    return rem;
}

// ADR-0011: Expert-Streamed defaults to 4,096-token chunks when the Memory
// Ledger has headroom for the larger activation scratch, falling back to 2,048
// on std::bad_alloc.
template <typename Runner, typename Options, typename MakeRunner>
std::unique_ptr<Runner> make_runner_with_chunk_fallback(Options& ropts, MakeRunner&& make_runner) {
    ropts.max_chunk_tokens =
        core::default_prefill_chunk_tokens(core::ResidencyMode::ExpertStreamed, true);
    try {
        return make_runner(ropts);
    } catch (const std::bad_alloc&) {
        ropts.max_chunk_tokens =
            core::default_prefill_chunk_tokens(core::ResidencyMode::ExpertStreamed, false);
        return make_runner(ropts);
    }
}

// Partial-sort the full-vocabulary logits down to the sampler's Top-K input.
std::vector<metal::TopKCandidate> topk_from_full_logits(const std::vector<float>& full_logits,
                                                        std::size_t k = 256) {
    std::vector<metal::TopKCandidate> cands(full_logits.size());
    for (std::size_t i = 0; i < full_logits.size(); ++i) {
        cands[i] = {full_logits[i], static_cast<std::uint32_t>(i)};
    }
    k = std::min(k, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k),
                      cands.end(), [](const auto& a, const auto& b) {
                          return a.logit != b.logit ? (a.logit > b.logit)
                                                    : (a.token_id < b.token_id);
                      });
    cands.resize(k);
    return cands;
}

core::SampleResult sample_from_full_logits(
    const std::vector<float>& full_logits,
    const core::SamplingParams& params,
    std::span<const std::int32_t> recent,
    std::mt19937_64& rng) {
    const auto cands = topk_from_full_logits(full_logits);
    return core::Sampler::sample(
        std::span<const metal::TopKCandidate>(cands.data(), cands.size()), params, recent, rng);
}

// Prompt-side statistics one family fills while prefilling.
struct PrefillStats {
    double prompt_ms = 0.0;
    std::int64_t cache_n = 0;
    std::int64_t prompt_n = 0;
    double prefix_restore_ms = 0.0;
    double prefill_attn_ms = 0.0;
    double prefill_ssm_ms = 0.0;
    double prefill_moe_ms = 0.0;
    double ple_wait_ms = 0.0;
    double sparse_gather_ms = 0.0;
    std::uint64_t kv_len = 0;
    bool sparse_indexer_active = false;
    bool aborted = false;
};

// State shared by the one generation loop and the family session that
// materialises KV for it.
struct DecodeLoop {
    const ResolvedSampling& sampling;
    core::SamplingParams& params;
    std::vector<std::int32_t>& recent;
    std::vector<std::int32_t>& generated;
    std::mt19937_64& rng;
    std::uint32_t gen_cap = 0;
    std::uint32_t prompt_len = 0;
    const GenerationCallbacks& callbacks;
    GenerationResult& result;
    std::function<void(std::int32_t)> emit_token;
    bool& hit_length;
    bool& budget_cut;
};

// A turn's KV materialisation policy: pinned KV Pages with a branch write plan
// (paged families) or contiguous KV copy-back owned by the runner (qwen4exp).
// The loop above owns sampling and stop/budget handling; the session owns only
// how tokens are written into Prefix State.
class GenerationSession {
public:
    virtual ~GenerationSession() = default;

    virtual std::vector<float> prefill(std::span<const std::int32_t> ids,
                                      std::uint32_t system_prefix_len,
                                      std::uint32_t pre_think_prefix_len,
                                      const GenerationCallbacks& callbacks,
                                      PrefillStats& stats) = 0;
    virtual std::vector<metal::TopKCandidate> decode_step(std::int32_t token) = 0;
    // Optional family-specific speculative decode (gemma4-assistant MTP).
    virtual bool run_speculative(DecodeLoop&) { return false; }
    // Commit or discard the turn's KV writes. Safe to call once; the
    // destructor discards anything left uncommitted.
    virtual void finish(bool aborted, std::span<const std::int32_t> recent_tokens) = 0;
    virtual std::uint32_t kv_len() const = 0;
};

// Family policy behind the one generation loop: metadata, loading and the
// per-turn KV session. Dispatch is the choice of strategy, not a forwarding
// facade over whole engines.
class FamilyStrategy {
public:
    virtual ~FamilyStrategy() = default;

    virtual bool supports_arch(std::string_view arch) const = 0;
    virtual std::string_view unsupported_message() const = 0;

    virtual void ensure_metadata(const core::ModelDescriptor& entry) = 0;
    virtual std::string architecture() const = 0;
    virtual std::uint32_t max_context_tokens() = 0;
    virtual std::uint32_t prompt_token_count(std::string_view rendered_prompt) = 0;
    virtual std::string chat_template() const = 0;
    virtual std::vector<std::int32_t> tokenize_prompt(std::string_view rendered_prompt) = 0;

    virtual std::string_view system_marker() const = 0;
    virtual std::string_view user_marker() const = 0;
    virtual std::string_view reasoning_close_tag() const = 0;
    virtual std::vector<std::int32_t> encode(std::string_view text,
                                            bool parse_special) = 0;
    virtual std::string decode(std::span<const std::int32_t> ids,
                               bool skip_special_tokens) = 0;
    virtual std::int32_t bos_token_id() const = 0;
    virtual std::int32_t token_to_id(std::string_view token) const = 0;
    virtual std::int32_t end_turn_token_id() const = 0;
    virtual std::int32_t eos_token_id() const = 0;

    virtual void ensure_loaded(const core::ModelDescriptor& entry,
                               const std::function<void()>& on_keepalive,
                               double& swap_ms_out) = 0;
    virtual void unload() = 0;
    virtual bool loaded() const = 0;
    virtual std::string model_id() const = 0;
    virtual EngineStatus status() const = 0;
    virtual std::size_t flush_prefix_state_on_shutdown() = 0;
    virtual std::size_t shed_cold_prefix_state() = 0;
    virtual bool trim_expert_cache(std::size_t bytes) = 0;
    virtual void set_expert_cache_trim_callback(
        std::function<bool(std::size_t)> callback) = 0;
    virtual void set_prefill_chunk_tokens(std::uint32_t tokens) = 0;
    virtual std::uint32_t prefill_chunk_tokens() const = 0;
    virtual std::uint64_t tokenizer_parses() const = 0;

    virtual std::unique_ptr<GenerationSession> begin_turn(
        std::span<const std::int32_t> ids, std::uint32_t gen_cap,
        const GenerationCallbacks& callbacks) = 0;
};

struct Qwen35Traits {
    using Tokenizer = core::Qwen35Tokenizer;
    using Config = core::Qwen35Config;
    // Type shared by the dense and MoE configs for the active-config view.
    using RuntimeConfig = Config;
    using DenseRunner = core::Qwen35Runner;
    using DenseRunnerOptions = core::Qwen35RunnerOptions;
    using MoeRunner = core::Qwen35MoeRunner;
    using MoeRunnerOptions = core::Qwen35MoeRunnerOptions;
    using PrefixPool = core::Qwen35PrefixPool;

    struct ExtraState {
        std::optional<weights::WeightPack> dflash2_pack;
        core::DFlash2Config dflash2_cfg;
        core::DFlash2BudgetEstimate dflash2_estimate;
        core::DFlash2CompanionBudgetReservation dflash2_reservation;
        core::HiddenStateTap hidden_tap;
        std::unique_ptr<core::DFlash2Runner> dflash2_runner;
        core::Qwen35MoeRunner* attached_target = nullptr;

        void unload() {
            if (attached_target != nullptr) {
                attached_target->set_hidden_state_tap(nullptr);
                attached_target = nullptr;
            }
            dflash2_runner.reset();
            hidden_tap.release();
            dflash2_reservation.release();
            dflash2_pack.reset();
            dflash2_estimate = {};
        }
    };

    static constexpr const char* kSystemMarker = "<|im_start|>system";
    static constexpr const char* kUserMarker = "<|im_start|>user";
    static constexpr const char* kEndTurnToken = "<|im_end|>";
    static constexpr std::string_view kReasoningCloseTag = "</think>\n";
    static constexpr const char* kUnsupportedMsg =
        "m1infer serve: unsupported architecture (qwen35/qwen35moe runners supported in v1)";

    static bool supports_arch(std::string_view arch) {
        return arch == "qwen35" || arch == "qwen35moe";
    }
    static bool is_moe_arch(std::string_view arch, const Config&) {
        return arch == "qwen35moe";
    }
    static std::string context_key(std::string_view arch) {
        return std::string(arch) + ".context_length";
    }
    static std::uint64_t kv_bytes_per_page(const Config& cfg,
                                           metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) {
        return cfg.kv_bytes_per_page(kv_type);
    }
    static void load_extra(const RealEngineConfig&, const core::ModelDescriptor&,
                           core::MemoryLedger&, const core::RamResidentModelPool&,
                           const DenseRunner&, ExtraState&, metal::ShaderRuntime*) {}
    static void load_moe_extra(const RealEngineConfig& cfg,
                               const core::ModelDescriptor& entry,
                               core::MemoryLedger& ledger,
                               ExtraState& extra,
                               metal::ShaderRuntime*) {
        // Opt-in DFlash 2 companion drafter (Spec #315 / Ticket #324):
        // models.json `draft_model` wins over --draft-model. Carve out
        // draft weights + SWA KV ring + hidden-state tap + scratch from the
        // shared MemoryLedger BEFORE ExpertStreamedModelPool::load runs
        // compute_expert_streamed_budget(...), mirroring qwen2 / gemma4-assistant.
        const std::filesystem::path draft_path =
            entry.draft_model.empty() ? cfg.draft_model_path
                                      : std::filesystem::path(entry.draft_model);
        if (draft_path.empty()) return;
        auto pack = weights::WeightPack::open(draft_path);
        if (!core::is_dflash2_weight_pack(pack)) return;

        core::DFlash2Config dcfg = core::DFlash2Config::from_weight_pack(pack);
        const std::uint64_t draft_weights_bytes = core::dflash2_aligned_weights_bytes(pack);
        const auto est = core::estimate_dflash2_companion_bytes(dcfg, draft_weights_bytes);
        extra.dflash2_reservation.reserve(ledger, est);
        extra.dflash2_estimate = est;
        extra.dflash2_cfg = std::move(dcfg);
        extra.dflash2_pack.emplace(std::move(pack));
    }
    static void attach_moe_extra(const RealEngineConfig& cfg,
                                 core::MemoryLedger& ledger,
                                 const core::ExpertStreamedModelPool&,
                                 MoeRunner& moe_runner,
                                 ExtraState& extra,
                                 metal::ShaderRuntime* shared_shader_runtime) {
        if (!extra.dflash2_pack.has_value()) return;
        core::SharedTargetViews views;
        const auto& embd = moe_runner.token_embd_slice();
        const auto& out_w = moe_runner.output_weight_slice();
        views.token_embd_buf = embd.mtl_buffer;
        views.token_embd_offset = embd.offset;
        views.token_embd_type = embd.qtype;
        views.output_buf = out_w.mtl_buffer;
        views.output_offset = out_w.offset;
        views.output_type = out_w.qtype;
        views.vocab_size = moe_runner.vocab_size();
        views.d_model = moe_runner.config().d_model;

        // Release pre-reservation right before exact runner + tap allocations
        // so bytes are never double-counted in MemoryLedger.
        extra.dflash2_reservation.release();
        extra.hidden_tap.allocate(&ledger, extra.dflash2_cfg.target_layer_ids,
                                  extra.dflash2_cfg.block_size,
                                  extra.dflash2_cfg.d_model);
        core::DFlash2RunnerOptions dopts;
        dopts.shader_dir = cfg.shader_dir;
        dopts.no_shader_cache = cfg.no_shader_cache;
        dopts.shared_shader_runtime = shared_shader_runtime;
        extra.dflash2_runner = std::make_unique<core::DFlash2Runner>(
            *extra.dflash2_pack, views, &ledger, dopts);
        moe_runner.set_hidden_state_tap(&extra.hidden_tap);
        extra.attached_target = &moe_runner;
        extra.dflash2_pack.reset();
    }
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_mtp_decode(ExtraState&, DenseRunner&, PrefixPool&,
                               core::ActivePrefixState&,
                               const std::optional<core::AdaptiveSpecConfig>&,
                               const ResolvedSampling&,
                               const core::SamplingParams&, std::uint32_t, std::uint32_t,
                               std::vector<std::int32_t>&,
                               const GenerationCallbacks&, GenerationResult&,
                               EmitFn&&, EnsurePagesFn&&, std::uint32_t&, bool&, bool&) {
        return false;
    }
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_moe_speculative(ExtraState& extra, MoeRunner& runner, PrefixPool&,
                                    core::ActivePrefixState& state,
                                    std::span<const std::int32_t> prompt_ids,
                                    const std::optional<core::AdaptiveSpecConfig>& spec_config,
                                    const ResolvedSampling&,
                                    const core::SamplingParams& params,
                                    std::mt19937_64& rng,
                                    std::uint32_t, std::uint32_t gen_cap,
                                    std::vector<std::int32_t>& generated,
                                    const GenerationCallbacks& callbacks,
                                    GenerationResult& result,
                                    EmitFn&& emit_token, EnsurePagesFn&& ensure_pages,
                                    std::uint32_t& pos, bool& hit_length, bool& budget_cut) {
        if (!extra.dflash2_runner || generated.empty()) {
            return false;
        }
        core::AdaptiveSpecConfig k_cfg = core::resolve_spec_config(
            spec_config, core::AdaptiveSpecConfig::dflash2_default());
        const std::uint32_t runner_max_k = extra.dflash2_runner->config().max_draft_tokens();
        if (runner_max_k > 0u && k_cfg.max_k > runner_max_k) {
            k_cfg.max_k = runner_max_k;
        }
        if (k_cfg.initial_k != core::kAdaptiveSpecInitialKUnset &&
            k_cfg.initial_k > k_cfg.max_k) {
            k_cfg.initial_k = k_cfg.max_k;
        }
        core::SuffixDrafterConfig scfg = core::DFlash2Speculator::default_suffix_config();
        scfg.max_k = k_cfg.max_k;

        core::DFlash2RunnerAdapter draft_adapter(*extra.dflash2_runner, extra.hidden_tap);
        core::Qwen35DFlash2TargetAdapter target_adapter(runner, state, k_cfg.max_k + 1u);
        core::DFlash2Speculator spec(target_adapter, draft_adapter, k_cfg, scfg);
        spec.set_sampling(&params, &rng);
        spec.reset(prompt_ids, generated.back());

        DFlash2TurnAdapter turn_adapter(spec, state, gen_cap, generated);
        const core::SpeculativeTurnConfig turn_cfg = make_step_turn_config(
            gen_cap, generated.size(), params.stop_tokens, spec.adaptive_k().config().max_k,
            core::SpecTurnLogOptions{"dflash2-spec", "M1INFER_STAGE_PROFILE", nullptr});
        core::SpeculativeTurnResult turn = core::run_speculative_turn(
            turn_adapter, turn_cfg,
            make_turn_callbacks(callbacks, std::forward<EmitFn>(emit_token),
                                std::forward<EnsurePagesFn>(ensure_pages)));
        return apply_spec_turn_result(
            turn, turn_cfg, spec.adaptive_k().current_k(), {}, {},
            result, pos, hit_length, budget_cut);
    }
};

// Gemma4 follows the same traits contract as Qwen35.

struct Gemma4Traits {
    using Tokenizer = core::Gemma4Tokenizer;
    using Config = core::Gemma4Config;
    using RuntimeConfig = Config;
    using DenseRunner = core::Gemma4Runner;
    using DenseRunnerOptions = core::Gemma4RunnerOptions;
    using MoeRunner = core::Gemma4MoeRunner;
    using MoeRunnerOptions = core::Gemma4MoeRunnerOptions;
    using PrefixPool = core::Gemma4PrefixPool;

    struct ExtraState {
        std::unique_ptr<core::RamResidentModelPool> draft_pool;
        std::unique_ptr<core::Gemma4AssistantRunner> draft_runner;
        std::optional<weights::WeightPack> draft_pack;
        core::MemoryLedger* draft_scratch_ledger = nullptr;
        std::uint64_t draft_scratch_reserved = 0;

        void release_draft_scratch() noexcept {
            if (draft_scratch_ledger != nullptr && draft_scratch_reserved > 0) {
                draft_scratch_ledger->release(draft_scratch_reserved, core::LedgerCategory::Scratch);
                draft_scratch_reserved = 0;
                draft_scratch_ledger = nullptr;
            }
        }

        std::optional<std::uint32_t> model_spec_k;
        double baseline_expert_cache_hit_rate = -1.0;

        // Optional DFlash 2 companion drafter (#402).
        std::optional<weights::WeightPack> dflash2_pack;
        core::DFlash2Config dflash2_cfg;
        core::DFlash2BudgetEstimate dflash2_estimate;
        core::DFlash2CompanionBudgetReservation dflash2_reservation;
        core::HiddenStateTap hidden_tap;
        std::unique_ptr<core::DFlash2Runner> dflash2_runner;
        core::Gemma4MoeRunner* attached_dflash_target = nullptr;
        std::uint32_t dflash_block_size = 0;
        std::uint32_t dflash_top_k = 0;

        void unload() {
            model_spec_k.reset();
            baseline_expert_cache_hit_rate = -1.0;
            if (attached_dflash_target != nullptr) {
                attached_dflash_target->set_hidden_state_tap(nullptr);
                attached_dflash_target = nullptr;
            }
            dflash2_runner.reset();
            hidden_tap.release();
            dflash2_reservation.release();
            dflash2_pack.reset();
            dflash2_estimate = {};
            dflash_block_size = 0;
            dflash_top_k = 0;
            draft_runner.reset();
            release_draft_scratch();
            if (draft_pool) {
                draft_pool->unload();
                draft_pool.reset();
            }
            draft_pack.reset();
        }
    };

    static constexpr const char* kSystemMarker = "<|turn>system";
    static constexpr const char* kUserMarker = "<|turn>user";
    static constexpr const char* kEndTurnToken = "<turn|>";
    static constexpr std::string_view kReasoningCloseTag = "<channel|>";
    static constexpr const char* kUnsupportedMsg =
        "m1infer serve: unsupported architecture (gemma4 runner only)";

    static bool supports_arch(std::string_view arch) {
        return arch == "gemma4";
    }
    static bool is_moe_arch(std::string_view, const Config& cfg) {
        return cfg.is_moe;
    }
    static std::string context_key(std::string_view) {
        return "gemma4.context_length";
    }
    static std::uint64_t kv_bytes_per_page(const Config& cfg,
                                           metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) {
        return cfg.kv_bytes_per_page(kv_type);
    }
    static void load_extra(const RealEngineConfig& cfg,
                           const core::ModelDescriptor& entry,
                           core::MemoryLedger& ledger,
                           const core::RamResidentModelPool& target_pool,
                           const DenseRunner& target_runner, ExtraState& extra,
                           metal::ShaderRuntime* shared_shader_runtime) {
        // Optional gemma4-assistant MTP draft (ticket #27): models.json
        // `draft_model` wins over the serve --draft-model override. The
        // pair must fit the 8.45 GiB pinned budget inside the same ledger.
        const std::filesystem::path draft_path =
            entry.draft_model.empty() ? cfg.draft_model_path
                                      : std::filesystem::path(entry.draft_model);
        if (draft_path.empty()) return;
        const auto draft_pack = weights::WeightPack::open(draft_path);
        extra.draft_pool = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(draft_pack, ledger, /*scratch_bytes=*/0));
        if (!core::gemma4_mtp_within_pinned_budget(target_pool.budget().weights_bytes,
                                                   extra.draft_pool->budget().weights_bytes)) {
            throw std::runtime_error(
                "m1infer serve: Gemma-4-12b + gemma4-assistant pinned weights exceed "
                "the 8.45 GiB MTP budget");
        }
        core::Gemma4AssistantRunnerOptions dopts;
        dopts.shader_dir = cfg.shader_dir;
        dopts.no_shader_cache = cfg.no_shader_cache;
        dopts.shared_shader_runtime = shared_shader_runtime;
        extra.model_spec_k = entry.spec_k;
        extra.draft_runner = std::make_unique<core::Gemma4AssistantRunner>(
            draft_pack, *extra.draft_pool, target_runner.target_embedding(),
            target_runner.config(), dopts, &ledger);
    }
    template <typename TargetRunner, typename EmitFn, typename EnsurePagesFn>
    static bool run_gemma4_mtp_turn(const char* log_tag,
                                    ExtraState& extra,
                                    TargetRunner& runner,
                                    PrefixPool& prefix_pool,
                                    core::ActivePrefixState& state,
                                    const std::optional<core::AdaptiveSpecConfig>& spec_config,
                                    const ResolvedSampling& sampling,
                                    const core::SamplingParams& params,
                                    std::uint32_t prompt_len, std::uint32_t gen_cap,
                                    std::vector<std::int32_t>& generated,
                                    const GenerationCallbacks& callbacks,
                                    GenerationResult& result, EmitFn&& emit_token,
                                    EnsurePagesFn&& ensure_pages, std::uint32_t& pos,
                                    bool& hit_length, bool& budget_cut) {
        if (!extra.draft_runner || sampling.temperature != 0.0f || generated.empty()) {
            return false;
        }
        // GPU-chained gemma4-assistant MTP (tickets #27, #396): greedy only —
        // non-greedy requests explicitly fall back to plain decode rather than
        // substituting argmax. Verification accepts on exact argmax equality so
        // the emitted stream matches the non-draft greedy path token-for-token.
        const core::AdaptiveSpecConfig default_k_cfg =
            extra.model_spec_k.has_value()
                ? core::AdaptiveSpecConfig::gemma4_mtp_default(
                      std::min(*extra.model_spec_k, core::kGemma4MtpMaxDraftSteps),
                      core::kGemma4MtpMaxDraftSteps)
                : core::AdaptiveSpecConfig::gemma4_mtp_default(
                      core::kGemma4MtpTunedDraftCap, core::kGemma4MtpMaxDraftSteps);
        const core::AdaptiveSpecConfig k_cfg =
            core::resolve_spec_config(spec_config, default_k_cfg);
        core::ExpertCacheSnapshot cache_before;
        if constexpr (requires { runner.expert_cache_stats(); }) {
            const auto& cs = runner.expert_cache_stats();
            cache_before = {cs.hits, cs.misses, true};
        }
        core::Gemma4MtpSpeculator spec(
            [&runner](std::span<const std::int32_t> tokens, core::ActivePrefixState& s,
                      std::uint32_t start_pos) {
                return runner.verify_batch(tokens, s, start_pos);
            },
            *extra.draft_runner,
            [&prefix_pool](core::ActivePrefixState& s, std::uint32_t new_len) {
                (void)prefix_pool.rollback_kv_tail(s, new_len);
            },
            k_cfg);
        spec.reset(generated.back(), prompt_len, runner.last_h_nextn_f16());

        Gemma4MtpTurnAdapter<PrefixPool> turn_adapter(
            spec, prefix_pool, state, prompt_len, gen_cap, generated);
        const core::SpeculativeTurnConfig turn_cfg = make_step_turn_config(
            gen_cap, generated.size(), params.stop_tokens,
            std::max(k_cfg.max_k, core::kGemma4MtpMaxDraftSteps),
            core::SpecTurnLogOptions{log_tag, "M1INFER_MTP_STATS", "M1INFER_STAGE_PROFILE"},
            extra.baseline_expert_cache_hit_rate);
        core::SpeculativeTurnResult turn = core::run_speculative_turn(
            turn_adapter, turn_cfg,
            make_turn_callbacks(callbacks, std::forward<EmitFn>(emit_token),
                                std::forward<EnsurePagesFn>(ensure_pages)));
        core::ExpertCacheSnapshot cache_after;
        if constexpr (requires { runner.expert_cache_stats(); }) {
            const auto& cs = runner.expert_cache_stats();
            cache_after = {cs.hits, cs.misses, true};
        }
        return apply_spec_turn_result(
            turn, turn_cfg, spec.stats().final_k, cache_before, cache_after,
            result, pos, hit_length, budget_cut);
    }
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_mtp_decode(ExtraState& extra, DenseRunner& runner, PrefixPool& prefix_pool,
                               core::ActivePrefixState& state,
                               const std::optional<core::AdaptiveSpecConfig>& spec_config,
                               const ResolvedSampling& sampling,
                               const core::SamplingParams& params,
                               std::uint32_t prompt_len, std::uint32_t gen_cap,
                               std::vector<std::int32_t>& generated,
                               const GenerationCallbacks& callbacks,
                               GenerationResult& result, EmitFn&& emit_token,
                               EnsurePagesFn&& ensure_pages, std::uint32_t& pos,
                               bool& hit_length, bool& budget_cut) {
        return run_gemma4_mtp_turn(
            "mtp", extra, runner, prefix_pool, state, spec_config, sampling, params, prompt_len,
            gen_cap, generated, callbacks, result, std::forward<EmitFn>(emit_token),
            std::forward<EnsurePagesFn>(ensure_pages), pos, hit_length, budget_cut);
    }
    static void load_moe_extra(const RealEngineConfig& cfg,
                               const core::ModelDescriptor& entry,
                               core::MemoryLedger& ledger,
                               ExtraState& extra,
                               metal::ShaderRuntime*) {
        // Expert-Streamed Gemma-4 MoE + gemma4-assistant pairing (#395):
        // serve --draft-model overrides models.json `draft_model` when non-empty
        // (matching `m1infer bench`).
        // Unlike the RAM-Resident 8.45 GiB pinned-budget check, the draft
        // weights (.gguf or .m1pack Weight Pack) and assistant scratch are
        // reserved in the shared Memory Ledger BEFORE target KV Pages and the
        // Expert Cache are sized (gemma4-assistant shares the target's KV
        // cache, so its own KV page reservation is 0 bytes).
        const std::filesystem::path draft_path =
            !cfg.draft_model_path.empty() ? cfg.draft_model_path
                                          : std::filesystem::path(entry.draft_model);
        if (draft_path.empty()) return;
        auto draft_pack = weights::WeightPack::open(draft_path);
        const bool is_dflash2 = core::is_dflash2_weight_pack(draft_pack);
        if (is_dflash2) {
            core::DFlash2Config dcfg = core::DFlash2Config::from_weight_pack(draft_pack);
            const auto resolved = core::resolve_dflash2_runtime_config(
                cfg.dflash_block_size, entry.dflash_block_size, dcfg.block_size,
                core::Gemma4MoeRunner::max_verify_rows(),
                cfg.dflash_top_k, entry.dflash_top_k, dcfg.selector_top_k);
            const std::uint64_t draft_weights_bytes =
                core::dflash2_aligned_weights_bytes(draft_pack);
            const auto est = core::estimate_dflash2_companion_bytes(dcfg, draft_weights_bytes);
            extra.dflash2_reservation.reserve(ledger, est);
            extra.dflash2_estimate = est;
            extra.dflash2_cfg = std::move(dcfg);
            extra.dflash_block_size = resolved.block_size;
            extra.dflash_top_k = resolved.top_k;
            extra.dflash2_pack.emplace(std::move(draft_pack));
            return;
        }
        const auto draft_cfg = core::Gemma4AssistantConfig::from_weight_source(draft_pack);
        const std::uint64_t draft_scratch_bytes =
            core::gemma4_assistant_scratch_bytes(draft_cfg);
        try {
            extra.draft_pool = std::make_unique<core::RamResidentModelPool>(
                core::RamResidentModelPool::load(draft_pack, ledger, /*scratch_bytes=*/0));
        } catch (const std::bad_alloc&) {
            throw std::bad_alloc();
        }
        if (draft_scratch_bytes > 0) {
            extra.draft_scratch_reserved =
                ledger.reserve(draft_scratch_bytes, core::LedgerCategory::Scratch);
            extra.draft_scratch_ledger = &ledger;
        }
        extra.model_spec_k = entry.spec_k;
        extra.draft_pack.emplace(std::move(draft_pack));
    }
    static void attach_moe_extra(const RealEngineConfig& cfg,
                                 core::MemoryLedger& ledger,
                                 const core::ExpertStreamedModelPool&,
                                 MoeRunner& moe_runner,
                                 ExtraState& extra,
                                 metal::ShaderRuntime* shared_shader_runtime) {
        if (extra.dflash2_pack.has_value()) {
            core::SharedTargetViews views;
            const auto& embd = moe_runner.target_embedding();
            const auto& out_w = moe_runner.output_weight_slice();
            views.token_embd_buf = embd.mtl_buffer;
            views.token_embd_offset = embd.offset;
            views.token_embd_type = embd.qtype;
            views.output_buf = out_w.mtl_buffer;
            views.output_offset = out_w.offset;
            views.output_type = out_w.qtype;
            views.vocab_size = moe_runner.config().vocab_size;
            views.d_model = moe_runner.config().d_model;

            // Release pre-reservation right before exact runner + tap allocations
            // so bytes are never double-counted in MemoryLedger.
            extra.dflash2_reservation.release();
            extra.hidden_tap.allocate(
                &ledger, extra.dflash2_cfg.target_layer_ids,
                std::max<std::uint32_t>(extra.dflash2_cfg.block_size,
                                        core::Gemma4MoeRunner::max_verify_rows()),
                moe_runner.config().d_model);
            core::DFlash2RunnerOptions dopts;
            dopts.shader_dir = cfg.shader_dir;
            dopts.no_shader_cache = cfg.no_shader_cache;
            dopts.shared_shader_runtime = shared_shader_runtime;
            extra.dflash2_runner = std::make_unique<core::DFlash2Runner>(
                *extra.dflash2_pack, views, &ledger, dopts);
            if (extra.dflash_top_k > 0u) {
                extra.dflash2_runner->set_selector_top_k(extra.dflash_top_k);
            }
            moe_runner.set_hidden_state_tap(&extra.hidden_tap);
            extra.attached_dflash_target = &moe_runner;
            extra.dflash2_pack.reset();
            return;
        }
        if (!extra.draft_pack.has_value() || !extra.draft_pool) return;
        // Release the pre-reservation right before exact runner allocation so
        // bytes are never double-counted in the Memory Ledger.
        extra.release_draft_scratch();
        core::Gemma4AssistantRunnerOptions dopts;
        dopts.shader_dir = cfg.shader_dir;
        dopts.no_shader_cache = cfg.no_shader_cache;
        dopts.shared_shader_runtime = shared_shader_runtime;
        extra.draft_runner = std::make_unique<core::Gemma4AssistantRunner>(
            *extra.draft_pack, *extra.draft_pool, moe_runner.target_embedding(),
            moe_runner.config(), dopts, &ledger);
        extra.draft_pack.reset();
    }
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_moe_speculative(ExtraState& extra, MoeRunner& runner, PrefixPool& prefix_pool,
                                    core::ActivePrefixState& state,
                                    std::span<const std::int32_t> prompt_ids,
                                    const std::optional<core::AdaptiveSpecConfig>& spec_config,
                                    const ResolvedSampling& sampling,
                                    const core::SamplingParams& params,
                                    std::mt19937_64& rng,
                                    std::uint32_t prompt_len, std::uint32_t gen_cap,
                                    std::vector<std::int32_t>& generated,
                                    const GenerationCallbacks& callbacks,
                                    GenerationResult& result,
                                    EmitFn&& emit_token, EnsurePagesFn&& ensure_pages,
                                    std::uint32_t& pos, bool& hit_length, bool& budget_cut) {
        if (extra.dflash2_runner && !generated.empty()) {
            const std::uint32_t eff_block_size =
                extra.dflash_block_size > 0u
                    ? extra.dflash_block_size
                    : std::min<std::uint32_t>(extra.dflash2_runner->config().block_size,
                                              core::Gemma4MoeRunner::max_verify_rows());
            const std::uint32_t block_max_k = eff_block_size > 0u ? (eff_block_size - 1u) : 0u;
            const std::uint32_t max_k =
                std::min(extra.dflash2_runner->config().max_draft_tokens(), block_max_k);
            core::AdaptiveSpecConfig k_cfg = core::resolve_spec_config(
                spec_config, core::AdaptiveSpecConfig::dflash2_default());
            if (max_k > 0u && k_cfg.max_k > max_k) {
                k_cfg.max_k = max_k;
            }
            if (k_cfg.initial_k != core::kAdaptiveSpecInitialKUnset &&
                k_cfg.initial_k > k_cfg.max_k) {
                k_cfg.initial_k = k_cfg.max_k;
            }
            core::SuffixDrafterConfig scfg = core::DFlash2Speculator::default_suffix_config();
            scfg.max_k = k_cfg.max_k;

            const auto cs_before = runner.expert_cache_stats();
            const core::ExpertCacheSnapshot cache_before{cs_before.hits, cs_before.misses, true};
            core::DFlash2RunnerAdapter draft_adapter(*extra.dflash2_runner, extra.hidden_tap);
            core::Gemma4MoeDFlash2TargetAdapter target_adapter(
                runner, state,
                [&prefix_pool](core::ActivePrefixState& s, std::uint32_t new_len) {
                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                },
                eff_block_size, /*expert_cache=*/nullptr);
            core::DFlash2Speculator spec(target_adapter, draft_adapter, k_cfg, scfg);
            spec.set_sampling(&params, &rng);
            spec.reset(prompt_ids, generated.back());

            DFlash2TurnAdapter turn_adapter(spec, state, gen_cap, generated);
            const core::SpeculativeTurnConfig turn_cfg = make_step_turn_config(
                gen_cap, generated.size(), params.stop_tokens, spec.adaptive_k().config().max_k,
                core::SpecTurnLogOptions{"gemma4moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr},
                extra.baseline_expert_cache_hit_rate);
            core::SpeculativeTurnResult turn = core::run_speculative_turn(
                turn_adapter, turn_cfg,
                make_turn_callbacks(callbacks, std::forward<EmitFn>(emit_token),
                                    std::forward<EnsurePagesFn>(ensure_pages)));
            const auto cs_after = runner.expert_cache_stats();
            const core::ExpertCacheSnapshot cache_after{cs_after.hits, cs_after.misses, true};
            return apply_spec_turn_result(
                turn, turn_cfg, spec.adaptive_k().current_k(), cache_before, cache_after,
                result, pos, hit_length, budget_cut);
        }
        return run_gemma4_mtp_turn(
            "gemma4moe-mtp", extra, runner, prefix_pool, state, spec_config, sampling, params,
            prompt_len, gen_cap, generated, callbacks, result, std::forward<EmitFn>(emit_token),
            std::forward<EnsurePagesFn>(ensure_pages), pos, hit_length, budget_cut);
    }
};

// qwen4exp family facts shared by the engine and the HTTP layer. The native
// format is ChatML-style with ` thinking` reasoning and XML tool calls, the same
// shape the Qwen streaming parser understands.
struct Qwen4ExpTraits {
    using Tokenizer = core::Qwen35Tokenizer;

    static constexpr const char* kSystemMarker = "<|im_start|>system";
    static constexpr const char* kUserMarker = "<|im_start|>user";
    static constexpr const char* kEndTurnToken = "<|im_end|>";
    // Qwen4's chat template writes `' + reasoning + '' + content`, so the
    // injected close has no trailing newline.
    static constexpr std::string_view kReasoningCloseTag = "</think>";
    static constexpr const char* kUnsupportedMsg =
        "m1infer serve: unsupported architecture (qwen4exp runner only)";

    static bool supports_arch(std::string_view arch) { return arch == "qwen4exp"; }
    static std::string context_key(std::string_view) { return "qwen4exp.context_length"; }
};

// Paged family strategy: Prefix Pool of pinned KV Pages shared across branches.
// This is the qwen35/qwen35moe and gemma4 (dense + MoE) policy.
template <typename Traits>
class PagedFamilyStrategy final : public FamilyStrategy {
public:
    explicit PagedFamilyStrategy(
        RealEngineConfig cfg, core::MemoryLedger& ledger,
        std::function<metal::ShaderRuntime*()> get_shader_runtime = {})
        : cfg_(std::move(cfg)),
          ledger_(ledger),
          get_shader_runtime_(std::move(get_shader_runtime)) {}

    ~PagedFamilyStrategy() override { unload(); }

    bool supports_arch(std::string_view arch) const override {
        return Traits::supports_arch(arch);
    }
    std::string_view unsupported_message() const override { return Traits::kUnsupportedMsg; }

    void ensure_metadata(const core::ModelDescriptor& entry) override {
        meta_ctx_req_ = resolve_ctx_request(cfg_, entry);
        const auto canonical = entry.canonical_path();
        {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            if (auto it = meta_cache_.find(canonical); it != meta_cache_.end()) {
                apply_cached_metadata(canonical, it->second);
                return;
            }
        }
        const auto pack = weights::WeightPack::open(entry.path);
        ensure_metadata_from(entry, pack);
    }

    void ensure_metadata_from(const core::ModelDescriptor& entry,
                              const weights::WeightPack& pack) {
        meta_ctx_req_ = resolve_ctx_request(cfg_, entry);
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (auto it = meta_cache_.find(canonical); it != meta_cache_.end()) {
            apply_cached_metadata(canonical, it->second);
            return;
        }
        CachedMetadata cm;
        cm.arch = pack.architecture();
        const std::string ctx_key = Traits::context_key(cm.arch);
        cm.context = pack.has_kv(ctx_key) ? pack.get_u32(ctx_key) : 262144u;
        const auto model_cfg = Config::from_weight_pack(pack);
        cm.is_moe = Traits::is_moe_arch(cm.arch, model_cfg);
        const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
        cm.kv_bytes_per_page = Traits::kv_bytes_per_page(model_cfg, kv_t);
        cm.weights_bytes = 0;
        for (const auto& t : pack.dense_tensors()) {
            cm.weights_bytes =
                ((cm.weights_bytes + 31ULL) / 32ULL) * 32ULL + t.byte_size;
        }
        // Conservative runner-scratch estimate for pre-load context checks
        // (dense RAM-Resident runners reserve a ~0.5-0.7 GiB activation heap).
        // MoE runners reserve scratch from the MoE budget, not the ledger path
        // we subtract from here, so keep this at 0 for MoE.
        cm.runner_scratch_estimate_bytes = 0;
        if (!cm.is_moe) {
            // Dense runner scratch scales roughly with d_model*vocab and chunk.
            // Use a conservative fixed 768 MiB estimate (covers Qwen3.5-4B and
            // Gemma-4-12b at 2048 chunk). Over-estimating is safe (stricter).
            cm.runner_scratch_estimate_bytes = 768ULL * 1024ULL * 1024ULL;
        }
        cm.draft_weights_bytes = 0;
        const std::filesystem::path draft_path =
            !cfg_.draft_model_path.empty() ? cfg_.draft_model_path
                                           : std::filesystem::path(entry.draft_model);
        if (!draft_path.empty()) {
            try {
                const auto draft = weights::WeightPack::open(draft_path);
                for (const auto& t : draft.dense_tensors()) {
                    cm.draft_weights_bytes =
                        ((cm.draft_weights_bytes + 31ULL) / 32ULL) * 32ULL + t.byte_size;
                }
            } catch (...) {
                // If draft can't be read, leave at 0; actual load will fail loudly.
            }
        }
        cm.chat_template = pack.get_string_or("tokenizer.chat_template", "");
        cm.tokenizer = Tokenizer::from_weight_pack(pack);
        ++tokenizer_parses_;
        auto [it, _] = meta_cache_.emplace(canonical, std::move(cm));
        apply_cached_metadata(canonical, it->second);
    }

    std::string architecture() const override { return meta_arch_; }

    std::uint32_t max_context_tokens() override {
        const auto canonical = meta_path_;
        if (meta_is_moe_) {
            if (moe_pool_ && loaded_ctx_tokens_ > 0) {
                return loaded_ctx_tokens_;
            }
            const std::uint64_t avail = ledger_.ceiling_bytes() > meta_draft_weights_bytes_
                                            ? (ledger_.ceiling_bytes() - meta_draft_weights_bytes_)
                                            : 0ULL;
            const std::uint64_t max_prefix = compute_max_prefix_budget_for_moe(
                avail, meta_weights_bytes_, 0ULL, meta_kv_bytes_per_page_);
            const auto pinned = core::plan_pinned_prefix_budget(
                meta_ctx_req_.tokens, /*explicit_ctx=*/false, meta_context_,
                meta_kv_bytes_per_page_, core::kDefaultKvPageTokens, max_prefix, cfg_.kv_q4);
            return pinned.effective_context_tokens;
        }
        std::uint64_t prefix_budget_bytes = 0;
        if (pool_ && loaded_path_ == canonical) {
            prefix_budget_bytes =
                ledger_.available_bytes() +
                ledger_.reserved_bytes(core::LedgerCategory::PrefixState);
        } else {
            std::uint64_t fixed = core::page_align(meta_weights_bytes_);
            fixed += meta_runner_scratch_estimate_bytes_;
            fixed += meta_draft_weights_bytes_;
            prefix_budget_bytes = ledger_.ceiling_bytes() > fixed
                ? ledger_.ceiling_bytes() - fixed
                : 0;
        }
        const std::uint32_t ledger_max = core::compute_effective_max_context_tokens(
            meta_context_, prefix_budget_bytes, meta_kv_bytes_per_page_,
            core::kDefaultKvPageTokens);
        // On RAM-Resident models, --ctx-size caps single-turn max context while
        // keeping 100% of remaining ledger RAM available to Prefix State for
        // sibling branches and checkpoints (ADR-0006 amendment).
        if (meta_ctx_req_.is_explicit) {
            return std::min(ledger_max, meta_ctx_req_.tokens);
        }
        return std::min(ledger_max, meta_ctx_req_.tokens);
    }

    std::uint32_t prompt_token_count(std::string_view rendered_prompt) override {
        if (!active_tokenizer()) return static_cast<std::uint32_t>(rendered_prompt.size() / 4 + 1);
        return static_cast<std::uint32_t>(
            active_tokenizer()->encode(rendered_prompt, /*parse_special=*/true).size());
    }

    std::string chat_template() const override { return meta_chat_template_; }

    std::vector<std::int32_t> tokenize_prompt(std::string_view rendered_prompt) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->encode(rendered_prompt, /*parse_special=*/true);
    }

    std::string_view system_marker() const override { return Traits::kSystemMarker; }
    std::string_view user_marker() const override { return Traits::kUserMarker; }
    std::string_view reasoning_close_tag() const override {
        return Traits::kReasoningCloseTag;
    }
    std::vector<std::int32_t> encode(std::string_view text, bool parse_special) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->encode(text, parse_special);
    }
    std::string decode(std::span<const std::int32_t> ids,
                       bool skip_special_tokens) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->decode(ids, skip_special_tokens);
    }
    std::int32_t bos_token_id() const override {
        return active_tokenizer() ? active_tokenizer()->bos_token_id() : -1;
    }
    std::int32_t token_to_id(std::string_view token) const override {
        return active_tokenizer() ? active_tokenizer()->token_to_id(token) : -1;
    }
    std::int32_t end_turn_token_id() const override {
        return token_to_id(Traits::kEndTurnToken);
    }
    std::int32_t eos_token_id() const override {
        if (!runner_ && !moe_runner_) return -1;
        return active_config().eos_token_id;
    }

    void ensure_loaded(const core::ModelDescriptor& entry,
                       const std::function<void()>& on_keepalive,
                       double& swap_ms_out) override {
        ensure_loaded_impl(entry, on_keepalive, swap_ms_out);
    }

    void unload() override {
        if (prefix_state_) {
            if (prefix_flushed_for_unload_) {
                prefix_state_->detach_store();
            }
            prefix_state_->release();
            prefix_state_.reset();
        }
        prefix_pool_.reset();
        prefix_flushed_for_unload_ = false;
        extra_.unload();
        runner_.reset();
        moe_runner_.reset();
        if (moe_pool_) {
            if (!loaded_path_.empty()) {
                auto hot = moe_pool_->hot_protected_entries(core::kDefaultHotExpertRetainCount);
                if (!hot.empty()) {
                    retained_hot_experts_[loaded_path_.string()] = std::move(hot);
                }
            }
            moe_pool_->unload();
            moe_pool_.reset();
        }
        if (pool_) {
            pool_->unload();
            pool_.reset();
        }
        loaded_id_.clear();
        loaded_path_.clear();
        pool_pages_ = 0;
        // Keep parsed model metadata and tokenizer alive in meta_cache_ across
        // unload() so Model-Swap Turns avoid re-parsing the vocab (#282).
        // libmalloc's unpurgeable large cache is disabled for `serve` at
        // startup (see maybe_reexec_without_large_cache in main.cpp); this
        // still releases whatever free pages the allocator will give back.
        (void)malloc_zone_pressure_relief(nullptr, 0);
    }

    bool loaded() const override { return runner_ != nullptr || moe_runner_ != nullptr; }
    std::string model_id() const override { return loaded_id_; }

    EngineStatus status() const override {
        EngineStatus st;
        st.loaded = runner_ != nullptr || moe_runner_ != nullptr;
        st.model_id = loaded_id_;
        if (st.loaded) {
            st.residency_mode = moe_runner_ ? "Expert-Streamed" : "RAM-Resident";
        }
        st.ledger_ceiling_bytes = ledger_.ceiling_bytes();
        st.ledger_reserved_bytes = ledger_.reserved_bytes();
        st.ledger_weights_bytes =
            ledger_.usage(core::LedgerCategory::Weights).reserved_bytes;
        st.ledger_caches_bytes = ledger_.usage(core::LedgerCategory::Caches).reserved_bytes;
        st.ledger_scratch_bytes = ledger_.usage(core::LedgerCategory::Scratch).reserved_bytes;
        st.ledger_prefix_state_bytes =
            ledger_.usage(core::LedgerCategory::PrefixState).reserved_bytes;
        st.prefill_chunk_tokens = prefill_chunk_tokens();
        if (prefix_state_) {
            const auto pm = prefix_state_->metrics();
            if (pm.has_store) {
                st.prefix_store_bytes = pm.store.total_disk_bytes;
                st.prefix_store_segments = pm.store.segment_count;
                st.prefix_store_sync_flushes = pm.store.sync_flushes;
                st.prefix_store_async_enqueued = pm.store.async_enqueued;
                st.prefix_store_async_completed = pm.store.async_completed;
                st.prefix_store_async_dropped = pm.store.async_dropped;
                st.prefix_store_async_rejected = pm.store.async_rejected;
            }
        }
        return st;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!prefix_state_) return 0;
        const std::size_t flushed = prefix_state_->spill_all(/*clear_after=*/false);
        prefix_flushed_for_unload_ = true;
        return flushed;
    }

    std::size_t shed_cold_prefix_state() override {
        if (!prefix_state_) return 0;
        const std::size_t flushed = prefix_state_->spill_all(/*clear_after=*/true);
        prefix_flushed_for_unload_ = true;
        return flushed;
    }

    bool trim_expert_cache(std::size_t bytes) override {
        if (moe_pool_) return moe_pool_->trim_expert_cache(bytes);
        return trim_callback_ ? trim_callback_(bytes) : false;
    }

    void set_expert_cache_trim_callback(
        std::function<bool(std::size_t)> callback) override {
        trim_callback_ = std::move(callback);
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        chunk_override_set_ = true;
        desired_chunk_tokens_ = tokens;
        if (runner_) runner_->prefill_runner().set_max_chunk_tokens(tokens);
        if (moe_runner_) moe_runner_->set_max_chunk_tokens(tokens);
    }

    std::uint32_t prefill_chunk_tokens() const override {
        if (moe_runner_) return moe_runner_->max_chunk_tokens();
        return runner_ ? runner_->prefill_runner().max_chunk_tokens() : desired_chunk_tokens_;
    }

    std::uint64_t tokenizer_parses() const override {
        std::lock_guard<std::mutex> lock(meta_mutex_);
        return tokenizer_parses_;
    }

    std::unique_ptr<GenerationSession> begin_turn(
        std::span<const std::int32_t> ids, std::uint32_t gen_cap,
        const GenerationCallbacks& callbacks) override {
        const std::uint32_t seq_cap =
            static_cast<std::uint32_t>(ids.size()) + gen_cap + 256u;
        ensure_pool_capacity(seq_cap, ids);
        prefix_flushed_for_unload_ = false;
        return std::make_unique<Session>(*this, ids, seq_cap, callbacks);
    }

private:
    using Config = typename Traits::Config;
    using RuntimeConfig = typename Traits::RuntimeConfig;
    using DenseRunner = typename Traits::DenseRunner;
    using DenseRunnerOptions = typename Traits::DenseRunnerOptions;
    using MoeRunner = typename Traits::MoeRunner;
    using MoeRunnerOptions = typename Traits::MoeRunnerOptions;
    using PrefixPool = typename Traits::PrefixPool;
    using Tokenizer = typename Traits::Tokenizer;

    const RuntimeConfig& active_config() const {
        return moe_runner_ ? static_cast<const RuntimeConfig&>(moe_cfg_)
                           : runner_->config();
    }

    std::uint32_t moe_prefix_page_cap() const {
        if (!moe_pool_) return UINT32_MAX;
        const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
        const std::uint64_t per_page = Traits::kv_bytes_per_page(moe_cfg_, kv_t);
        if (per_page == 0) return UINT32_MAX;
        if (loaded_ctx_kv_pages_ > 0) return loaded_ctx_kv_pages_;
        const std::uint64_t cap = moe_pool_->budget().prefix_state_cap_bytes / per_page;
        return cap > 0 ? static_cast<std::uint32_t>(cap) : 1;
    }

    std::uint64_t prefix_state_ram_cap_bytes() const {
        if (moe_pool_) {
            return moe_pool_->budget().prefix_state_cap_bytes;
        }
        return ledger_.available_bytes() +
               ledger_.reserved_bytes(core::LedgerCategory::PrefixState);
    }

    core::PrefixStateStoreConfig make_prefix_store_config() const {
        core::PrefixStateStoreConfig ps_cfg;
        if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
        ps_cfg.max_bytes =
            static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
        // The async write-behind queue owns full copies of KV payloads, so its
        // RAM cap is derived from the Prefix State budget instead of a fixed
        // number: 1/16 of that budget, clamped to [64 MiB, 256 MiB]. This keeps
        // a large-context model from duplicating GiB of Prefix State in the
        // queue while still allowing useful write-behind on a small model.
        constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
        ps_cfg.max_async_queue_bytes = std::clamp<std::uint64_t>(
            prefix_state_ram_cap_bytes() / 16ULL, 64ULL * kMiB, 256ULL * kMiB);
        return ps_cfg;
    }

    void ensure_loaded_impl(const core::ModelDescriptor& entry,
                            const std::function<void()>& on_keepalive,
                            double& swap_ms_out) {
        const auto canonical = entry.canonical_path();
        if ((runner_ || moe_runner_) && loaded_path_ == canonical) {
            loaded_id_ = entry.id; // same-weight alias: adopt the new id, 0 ms
            swap_ms_out = 0.0;
            return;
        }
        if (runner_ || moe_runner_) {
            if (on_keepalive) on_keepalive();
            unload();
            if (ledger_.reserved_bytes() != 0) {
                throw std::runtime_error(
                    "zero-overlap invariant violated: " +
                    std::to_string(ledger_.reserved_bytes()) +
                    " ledger bytes remain after releasing the outgoing model");
            }
            if (on_keepalive) on_keepalive();
        }
        const auto pack = weights::WeightPack::open(entry.path);
        ensure_metadata_from(entry, pack);
        if (!Traits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Traits::kUnsupportedMsg);
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        const auto model_cfg = Config::from_weight_pack(pack);
        const auto ps_cfg = make_prefix_store_config();

        metal::ShaderRuntime* shared_rt =
            get_shader_runtime_ ? get_shader_runtime_() : nullptr;
        if (Traits::is_moe_arch(meta_arch_, model_cfg)) {
            try {
            moe_cfg_ = model_cfg;
            Traits::load_moe_extra(cfg_, entry, ledger_, extra_, shared_rt);
            const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
            const std::uint64_t kv_per_page = Traits::kv_bytes_per_page(model_cfg, kv_t);
            const auto ctx_req = resolve_ctx_request(cfg_, entry);
            const std::uint64_t max_prefix = compute_max_prefix_budget_for_moe(
                ledger_.available_bytes(), meta_weights_bytes_, 0ULL, kv_per_page);
            const auto pinned = core::plan_pinned_prefix_budget(
                ctx_req.tokens, ctx_req.is_explicit, meta_context_, kv_per_page,
                core::kDefaultKvPageTokens, max_prefix, cfg_.kv_q4);

            core::ExpertStreamedLoadOptions lopts;
            lopts.elastic_staging = true; // ADR-0006 amendment (#340)
            lopts.enable_soa_repack = true; // ADR-0003 amendment (#351/#352)
            lopts.prefix_state_cap_bytes = pinned.total_prefix_cap_bytes;
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_, lopts));
            loaded_ctx_tokens_ = pinned.effective_context_tokens;
            loaded_ctx_kv_pages_ = pinned.kv_pages;
            if constexpr (requires { extra_.dflash2_estimate; }) {
                if (extra_.dflash2_estimate.total_bytes() > 0) {
                    log_dflash2_companion_budget(extra_.dflash2_estimate, moe_pool_->budget());
                }
            }
            if (const auto it = retained_hot_experts_.find(canonical.string());
                it != retained_hot_experts_.end() && !it->second.empty()) {
                (void)moe_pool_->warm_experts(it->second);
            }
            MoeRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.shared_shader_runtime = shared_rt;
            if constexpr (std::is_same_v<MoeRunnerOptions, core::Qwen35MoeRunnerOptions>) {
                ropts.moe_topk = cfg_.moe_topk;
            } else if (cfg_.moe_topk.enabled()) {
                throw std::runtime_error(
                    "--moe-top-k/--moe-top-p is currently only supported on "
                    "Qwen3.5/3.6/Qwen3Next MoE runners");
            }
            moe_runner_ = make_runner_with_chunk_fallback<MoeRunner>(
                ropts, [this](const MoeRunnerOptions& opts) {
                    return std::make_unique<MoeRunner>(*moe_pool_, moe_cfg_, &ledger_, opts);
                });
            Traits::attach_moe_extra(cfg_, ledger_, *moe_pool_, *moe_runner_, extra_, shared_rt);
            if (chunk_override_set_ && desired_chunk_tokens_ != ropts.max_chunk_tokens) {
                moe_runner_->set_max_chunk_tokens(
                    std::min(desired_chunk_tokens_, ropts.max_chunk_tokens));
            }
            pending_store_cfg_ = ps_cfg;
            pending_store_cfg_.expert_streaming_busy_hook =
                [this]() { return moe_pool_ && moe_pool_->streamer().busy(); };
            loaded_path_ = canonical;
            loaded_id_ = entry.id;
            create_prefix_pool(64);
            swap_ms_out = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
            return;
            } catch (...) {
                const bool failed_before_moe_pool = (moe_pool_ == nullptr);
                const std::uint64_t reserved_before_fail = ledger_.reserved_bytes();
                const std::uint64_t ceiling = ledger_.ceiling_bytes();
                unload();
                try {
                    std::rethrow_exception(std::current_exception());
                } catch (const std::bad_alloc&) {
                    throw std::runtime_error(
                        "m1infer serve: Expert-Streamed model + draft pairing does not fit "
                        "within Memory Ledger ceiling (" +
                        std::to_string(ceiling / (1024ULL * 1024ULL)) + " MiB ceiling; " +
                        std::to_string(core::page_align(meta_weights_bytes_) / (1024ULL * 1024ULL)) +
                        " MiB target dense weights, " +
                        std::to_string(reserved_before_fail / (1024ULL * 1024ULL)) +
                        (failed_before_moe_pool
                             ? " MiB reserved by draft before Expert Cache sizing)"
                             : " MiB reserved across target and draft before failure)"));
                }
            }
        }

        if (cfg_.moe_topk.enabled()) {
            throw std::runtime_error(
                "--moe-top-k/--moe-top-p is currently only supported on "
                "Qwen3.5/3.6/Qwen3Next MoE runners");
        }
        pool_ = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(pack, ledger_, /*scratch_bytes=*/0));
        DenseRunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        ropts.shared_shader_runtime = shared_rt;
        // Always allocate scratch at the 2048 ceiling so a memory-pressure
        // step-down can later be restored; apply the desired chunk after.
        ropts.max_chunk_tokens =
            core::default_prefill_chunk_tokens(core::ResidencyMode::RamResident);
        runner_ = std::make_unique<DenseRunner>(pack, *pool_, ropts, &ledger_);
        if (chunk_override_set_ && desired_chunk_tokens_ != ropts.max_chunk_tokens) {
            runner_->prefill_runner().set_max_chunk_tokens(desired_chunk_tokens_);
        }
        Traits::load_extra(cfg_, entry, ledger_, *pool_, *runner_, extra_, shared_rt);

        // Validate explicit --ctx-size on RAM-Resident models against remaining
        // ledger headroom (ADR-0006 amendment: fail loudly if it cannot fit).
        const auto ctx_req = resolve_ctx_request(cfg_, entry);
        if (ctx_req.is_explicit && meta_kv_bytes_per_page_ > 0) {
            const std::uint64_t avail = ledger_.available_bytes();
            const std::uint32_t max_fit = core::compute_effective_max_context_tokens(
                meta_context_, avail, meta_kv_bytes_per_page_, core::kDefaultKvPageTokens);
            if (ctx_req.tokens > max_fit) {
                unload();
                throw std::invalid_argument(
                    "m1infer serve: requested --ctx-size " + std::to_string(ctx_req.tokens) +
                    " exceeds available RAM-Resident Memory Ledger headroom; max context that fits is " +
                    std::to_string(max_fit) + " tokens" +
                    (cfg_.kv_q4 ? "" : " (try --kv-q4 or a smaller --ctx-size)"));
            }
        }

        pending_store_cfg_ = ps_cfg;
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
        swap_ms_out = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    }

    class PoolCheckpointAdapter final : public core::PrefixCheckpointAdapter {
    public:
        explicit PoolCheckpointAdapter(PrefixPool& pool) : pool_(pool) {}

        core::WarmAbortPolicy abort_policy() const noexcept override {
            if constexpr (std::is_same_v<PrefixPool, core::Gemma4PrefixPool>) {
                return core::WarmAbortPolicy::AbortCheckpointOnly;
            }
            return core::WarmAbortPolicy::PreserveCaptured;
        }

        core::PrefixCheckpointData capture(const void* state,
                                           core::CheckpointKind kind,
                                           std::uint32_t token_pos,
                                           std::uint64_t branch_id) const override {
            return pool_.capture_checkpoint(
                *static_cast<const core::ActivePrefixState*>(state),
                kind, token_pos, branch_id);
        }

        void restore(void* state, const core::PrefixCheckpointData& cp) const override {
            pool_.restore_checkpoint(
                *static_cast<core::ActivePrefixState*>(state), cp);
        }

    private:
        PrefixPool& pool_;
    };

    void create_prefix_pool(std::uint32_t pages) {
        if (moe_pool_) {
            pages = std::min(pages, moe_prefix_page_cap());
        }
        const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
        prefix_pool_ = std::make_unique<PrefixPool>(
            active_config(), ledger_, pages, prefix_state_ram_cap_bytes(),
            kv_t);
        auto adapter = std::make_shared<PoolCheckpointAdapter>(*prefix_pool_);
        prefix_state_ = core::PrefixState::wrap(prefix_pool_.get(), &ledger_, std::move(adapter));
        pending_store_cfg_.model_file_fingerprint =
            core::PrefixState::compute_model_fingerprint(loaded_path_) ^
            (cfg_.kv_q4 ? 0x51345F30ULL : 0ULL);
        prefix_state_->open_store(pending_store_cfg_);
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap, std::span<const std::int32_t> ids = {}) {
        std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        const std::uint32_t cap = moe_pool_ ? moe_prefix_page_cap() : 0u;
        if (prefix_state_) {
            // Keep the branches already resident while this turn writes: a
            // return to a long session must not evict (and synchronously
            // re-spill) the pages it is about to reuse.
            pool_pages_ = prefix_state_->ensure_turn_capacity_for_tokens(needed, ids, cap);
            return;
        }
        if (cap > 0) needed = std::min(needed, cap);
        create_prefix_pool(needed);
    }

    // One turn's KV materialisation: pinned KV Pages + a branch write plan.
    class Session final : public GenerationSession {
    public:
        Session(PagedFamilyStrategy& owner, std::span<const std::int32_t> ids,
                 std::uint32_t seq_cap, const GenerationCallbacks&) 
            : owner_(owner),
              state_(owner.prefix_pool_->create_active_state(seq_cap)),
              ids_(ids.begin(), ids.end()),
              prompt_len_(static_cast<std::uint32_t>(ids.size())),
              pos_(static_cast<std::uint32_t>(ids.size())) {
            // Pause Prefix Store async write-behind while expert streaming runs.
            if (owner_.moe_runner_ && owner_.prefix_state_) {
                busy_guard_ = owner_.prefix_state_->pause_async_writes();
            }
        }

        ~Session() override = default;

        std::vector<float> prefill(std::span<const std::int32_t> ids,
                                  std::uint32_t system_prefix_len,
                                  std::uint32_t pre_think_prefix_len,
                                  const GenerationCallbacks& callbacks,
                                  PrefillStats& stats) override {
            core::WarmPrefillOptions wopts;
            // branch_id kept at 1: serve turns are serialized by the prefix queue
            // and the coordinator turn mutex, so there is exactly one live branch
            // per turn sequence; divergence is resolved by cache lookup within it.
            wopts.branch_id = branch_id_;
            wopts.system_prefix_len = system_prefix_len;
            wopts.pre_think_prefix_len = pre_think_prefix_len;
            wopts.should_abort = [&]() {
                if (callbacks.should_abort && callbacks.should_abort()) return true;
                if (callbacks.on_keepalive) callbacks.on_keepalive();
                return false;
            };

            core::WarmPrefillResult wres;
            if (owner_.moe_runner_) {
                if constexpr (requires { owner_.moe_runner_->invalidate_hidden_taps(); }) {
                    owner_.moe_runner_->invalidate_hidden_taps();
                }
            }
            const auto t_prefill0 = std::chrono::steady_clock::now();
            auto logits =
                owner_.moe_runner_
                    ? owner_.moe_runner_->eval_logits_f32_warm(ids, *owner_.prefix_pool_,
                                                               state_, wopts, &wres)
                    : owner_.runner_->eval_logits_f32_warm(ids, *owner_.prefix_pool_,
                                                           state_, wopts, &wres);
            const auto t_prefill1 = std::chrono::steady_clock::now();
            stats.prompt_ms =
                wres.prompt_ms > 0.0
                    ? wres.prompt_ms
                    : std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0)
                          .count();
            stats.cache_n = wres.cache_n;
            // On abort, only wres.prompt_n tokens actually ran (up to the chunk
            // boundary); the un-evaluated remainder was discarded.
            stats.prompt_n =
                wres.aborted
                    ? static_cast<std::int64_t>(wres.prompt_n)
                    : static_cast<std::int64_t>(ids.size()) -
                          static_cast<std::int64_t>(wres.cache_n);
            stats.prefix_restore_ms = wres.prefix_restore_ms;
            stats.aborted = wres.aborted;
            if (wres.aborted || (callbacks.should_abort && callbacks.should_abort())) {
                return logits;
            }

            // Acquire a pinned decode Lease through PrefixState so post-prompt
            // decode allocates real physical KV Pages at each 256-token boundary
            // with admission and pin invariants enforced inside PrefixState.
            lease_ = owner_.prefix_state_->acquire(ids_, branch_id_);
            if (!lease_.active()) {
                throw std::runtime_error(
                    "Session::prefill: PrefixState failed to admit decode lease");
            }
            page_table_ = static_cast<std::uint32_t*>(state_.page_table_buf.contents());
            const auto pt = lease_.page_table();
            for (std::size_t i = 0; i < pt.size() && i < state_.max_pages; ++i) {
                page_table_[i] = pt[i];
            }
            return logits;
        }

        std::vector<metal::TopKCandidate> decode_step(std::int32_t token) override {
            ensure_pages(pos_ + 1);
            const auto cands =
                owner_.moe_runner_
                    ? owner_.moe_runner_->decode_step(token, pos_, state_)
                    : owner_.runner_->decode_step(token, pos_, state_);
            ++pos_;
            return std::vector<metal::TopKCandidate>(cands.begin(), cands.end());
        }

        bool run_speculative(DecodeLoop& dl) override {
            if (owner_.moe_runner_) {
                const bool ran = Traits::run_moe_speculative(
                    owner_.extra_, *owner_.moe_runner_, *owner_.prefix_pool_, state_, ids_,
                    owner_.cfg_.spec_config, dl.sampling, dl.params, dl.rng, dl.prompt_len,
                    dl.gen_cap, dl.generated, dl.callbacks, dl.result, dl.emit_token,
                    [this](std::uint32_t target) { ensure_pages(target); }, pos_,
                    dl.hit_length, dl.budget_cut);
                ran_mtp_ = ran;
                if (!ran) {
                    if constexpr (requires {
                                      owner_.extra_.baseline_expert_cache_hit_rate;
                                      owner_.moe_runner_->expert_cache_stats();
                                  }) {
                        const auto& cs = owner_.moe_runner_->expert_cache_stats();
                        cache_hits_at_plain_begin_ = cs.hits;
                        cache_misses_at_plain_begin_ = cs.misses;
                        tracking_plain_moe_decode_ = true;
                    }
                }
                return ran;
            }
            if (!owner_.runner_) return false;
            const bool ran = Traits::run_mtp_decode(
                owner_.extra_, *owner_.runner_, *owner_.prefix_pool_, state_,
                owner_.cfg_.spec_config, dl.sampling, dl.params, dl.prompt_len, dl.gen_cap,
                dl.generated, dl.callbacks, dl.result, dl.emit_token,
                [this](std::uint32_t target) { ensure_pages(target); }, pos_,
                dl.hit_length, dl.budget_cut);
            ran_mtp_ = ran;
            return ran;
        }

        void finish(bool aborted, std::span<const std::int32_t> recent_tokens) override {
            if (!aborted && tracking_plain_moe_decode_ && !ran_mtp_ && owner_.moe_runner_) {
                if constexpr (requires {
                                  owner_.extra_.baseline_expert_cache_hit_rate;
                                  owner_.moe_runner_->expert_cache_stats();
                              }) {
                    const auto& cs = owner_.moe_runner_->expert_cache_stats();
                    const std::uint64_t dh = cs.hits - cache_hits_at_plain_begin_;
                    const std::uint64_t dm = cs.misses - cache_misses_at_plain_begin_;
                    if (dh + dm > 0) {
                        owner_.extra_.baseline_expert_cache_hit_rate =
                            static_cast<double>(dh) / static_cast<double>(dh + dm);
                    }
                }
            }
            if (!lease_.active()) return;
            const std::uint32_t kv = kv_len();
            if (aborted) {
                // ADR-0007: discard incomplete assistant tail while preserving
                // 100% of prompt Prefix State.
                lease_.abort();
            } else if (kv > prompt_len_) {
                if (kv > recent_tokens.size()) {
                    throw std::logic_error(
                        "Session::finish: kv_len exceeds recent_tokens length");
                }
                lease_.capture_checkpoint(core::CheckpointKind::TurnTip, kv, &state_);
                const auto committed =
                    std::span<const std::int32_t>(recent_tokens.data(), kv);
                lease_.commit(committed, kv - prompt_len_);
            } else {
                lease_.abort();
            }
        }

        std::uint32_t kv_len() const override {
            return ran_mtp_ ? state_.current_seq_len : pos_;
        }

    private:
        void ensure_pages(std::uint32_t target_seq_len) {
            lease_.ensure_pages(target_seq_len, state_.max_pages, page_table_);
        }

        PagedFamilyStrategy& owner_;
        core::ActivePrefixState state_;
        std::vector<std::int32_t> ids_;
        core::PrefixState::Lease lease_;
        std::uint64_t branch_id_ = 1;
        std::uint32_t* page_table_ = nullptr;
        std::uint32_t prompt_len_ = 0;
        std::uint32_t pos_ = 0;
        bool ran_mtp_ = false;
        bool tracking_plain_moe_decode_ = false;
        std::uint64_t cache_hits_at_plain_begin_ = 0;
        std::uint64_t cache_misses_at_plain_begin_ = 0;
        core::PrefixState::StreamingBusyGuard busy_guard_;
    };

    struct CachedMetadata {
        std::string arch;
        std::uint32_t context = 262144;
        bool is_moe = false;
        std::uint64_t kv_bytes_per_page = 0;
        std::uint64_t weights_bytes = 0;
        std::uint64_t runner_scratch_estimate_bytes = 0;
        std::uint64_t draft_weights_bytes = 0;
        std::string chat_template;
        std::optional<Tokenizer> tokenizer;
    };

    void apply_cached_metadata(const std::filesystem::path& canonical,
                               CachedMetadata& cm) {
        meta_path_ = canonical;
        meta_arch_ = cm.arch;
        meta_context_ = cm.context;
        meta_is_moe_ = cm.is_moe;
        meta_kv_bytes_per_page_ = cm.kv_bytes_per_page;
        meta_weights_bytes_ = cm.weights_bytes;
        meta_runner_scratch_estimate_bytes_ = cm.runner_scratch_estimate_bytes;
        meta_draft_weights_bytes_ = cm.draft_weights_bytes;
        meta_chat_template_ = cm.chat_template;
        active_meta_ = &cm;
        meta_loaded_ = true;
    }

    Tokenizer* active_tokenizer() {
        return (active_meta_ && active_meta_->tokenizer) ? &*active_meta_->tokenizer : nullptr;
    }
    const Tokenizer* active_tokenizer() const {
        return (active_meta_ && active_meta_->tokenizer) ? &*active_meta_->tokenizer : nullptr;
    }

    RealEngineConfig cfg_;
    core::MemoryLedger& ledger_;
    std::function<metal::ShaderRuntime*()> get_shader_runtime_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 262144;
    bool meta_is_moe_ = false;
    std::uint64_t meta_kv_bytes_per_page_ = 0;
    std::uint64_t meta_weights_bytes_ = 0;
    ResolvedCtxRequest meta_ctx_req_{};
    std::uint32_t loaded_ctx_tokens_ = 0;
    std::uint32_t loaded_ctx_kv_pages_ = 0;
    std::uint64_t meta_runner_scratch_estimate_bytes_ = 0;
    std::uint64_t meta_draft_weights_bytes_ = 0;
    std::string meta_chat_template_;
    std::map<std::filesystem::path, CachedMetadata> meta_cache_;
    CachedMetadata* active_meta_ = nullptr;
    std::uint64_t tokenizer_parses_ = 0;

    std::unique_ptr<core::RamResidentModelPool> pool_;
    std::unique_ptr<DenseRunner> runner_;
    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<MoeRunner> moe_runner_;
    Config moe_cfg_{};
    typename Traits::ExtraState extra_;
    std::unique_ptr<PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixState> prefix_state_;
    core::PrefixStateStoreConfig pending_store_cfg_;
    bool prefix_flushed_for_unload_ = false;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::map<std::string, std::vector<core::ExpertRef>> retained_hot_experts_;
    std::uint32_t desired_chunk_tokens_ = core::kDefaultRamResidentPrefillChunkTokens;
    bool chunk_override_set_ = false;
    std::uint32_t pool_pages_ = 0;
    std::function<bool(std::size_t)> trim_callback_;
};

// qwen4exp strategy over the Metal Expert-Streamed runner (#82/#83/#86). The
// runner owns the Prefix State pool (KV Pages + SSM/PLE checkpoints) and the
// decode continuation, so KV materialisation here is contiguous copy-back
// rather than a caller-managed branch write plan.
class Qwen4ExpFamilyStrategy final : public FamilyStrategy {
public:
    explicit Qwen4ExpFamilyStrategy(
        RealEngineConfig cfg, core::MemoryLedger& ledger,
        std::function<metal::ShaderRuntime*()> get_shader_runtime = {})
        : cfg_(std::move(cfg)),
          ledger_(ledger),
          get_shader_runtime_(std::move(get_shader_runtime)) {}

    ~Qwen4ExpFamilyStrategy() override { unload(); }

    bool supports_arch(std::string_view arch) const override {
        return Qwen4ExpTraits::supports_arch(arch);
    }
    std::string_view unsupported_message() const override {
        return Qwen4ExpTraits::kUnsupportedMsg;
    }

    void ensure_metadata(const core::ModelDescriptor& entry) override {
        meta_ctx_req_ = resolve_ctx_request(cfg_, entry);
        const auto canonical = entry.canonical_path();
        {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            if (auto it = meta_cache_.find(canonical); it != meta_cache_.end()) {
                apply_cached_metadata(canonical, it->second);
                return;
            }
        }
        const auto pack = weights::WeightPack::open(entry.path);
        ensure_metadata_from(entry, pack);
    }

    void ensure_metadata_from(const core::ModelDescriptor& entry,
                              const weights::WeightPack& pack) {
        meta_ctx_req_ = resolve_ctx_request(cfg_, entry);
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (auto it = meta_cache_.find(canonical); it != meta_cache_.end()) {
            apply_cached_metadata(canonical, it->second);
            return;
        }
        CachedMetadata cm;
        cm.arch = pack.architecture();
        if (!Qwen4ExpTraits::supports_arch(cm.arch)) {
            throw std::runtime_error(Qwen4ExpTraits::kUnsupportedMsg);
        }
        const std::string ctx_key = Qwen4ExpTraits::context_key(cm.arch);
        cm.context = pack.has_kv(ctx_key) ? pack.get_u32(ctx_key) : 1048576u;
        cm.cfg = core::Qwen4ExpConfig::from_weight_pack(pack);
        const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
        try {
            cm.kv_bytes_per_page = cm.cfg.prefix_page_bytes(kv_t);
        } catch (const std::exception&) {
            // Tiny synthetic configs may have a head width the paged KV
            // layout does not accept; context is then bounded by the model
            // metadata only.
            cm.kv_bytes_per_page = 0;
        }
        cm.weights_bytes = 0;
        for (const auto& t : pack.dense_tensors()) {
            if (t.name == "per_layer_token_embd.weight") continue;
            cm.weights_bytes =
                ((cm.weights_bytes + 31ULL) / 32ULL) * 32ULL + t.byte_size;
        }
        cm.ple_cache_bytes =
            weights::ple_table_geometry(pack).valid() ? core::kPleCacheBytes : 0ULL;
        cm.chat_template = pack.get_string_or("tokenizer.chat_template", "");
        cm.tokenizer.emplace(Qwen4ExpTraits::Tokenizer::from_weight_pack(pack));
        ++tokenizer_parses_;
        auto [it, _] = meta_cache_.emplace(canonical, std::move(cm));
        apply_cached_metadata(canonical, it->second);
    }

    std::string architecture() const override { return meta_arch_; }

    std::uint32_t max_context_tokens() override {
        if (runner_) {
            const auto& pool = runner_->prefix_pool();
            const std::uint32_t pages =
                pool.cap_pages() > 0 ? pool.cap_pages() : pool.max_pool_pages();
            const std::uint32_t pool_max =
                std::min(meta_context_, pages * pool.kv_pages().page_tokens);
            return loaded_ctx_tokens_ > 0 ? std::min(loaded_ctx_tokens_, pool_max) : pool_max;
        }
        const std::uint64_t max_prefix = compute_max_prefix_budget_for_moe(
            ledger_.ceiling_bytes(), meta_weights_bytes_, meta_ple_cache_bytes_,
            meta_kv_bytes_per_page_);
        const auto pinned = core::plan_pinned_prefix_budget(
            meta_ctx_req_.tokens, /*explicit_ctx=*/false, meta_context_,
            meta_kv_bytes_per_page_, core::kDefaultKvPageTokens, max_prefix, cfg_.kv_q4);
        return pinned.effective_context_tokens;
    }

    std::uint32_t prompt_token_count(std::string_view rendered_prompt) override {
        if (!active_tokenizer()) return static_cast<std::uint32_t>(rendered_prompt.size() / 4 + 1);
        return static_cast<std::uint32_t>(
            active_tokenizer()->encode(rendered_prompt, /*parse_special=*/true).size());
    }

    std::string chat_template() const override { return meta_chat_template_; }

    std::vector<std::int32_t> tokenize_prompt(std::string_view rendered_prompt) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->encode(rendered_prompt, /*parse_special=*/true);
    }

    std::string_view system_marker() const override { return Qwen4ExpTraits::kSystemMarker; }
    std::string_view user_marker() const override { return Qwen4ExpTraits::kUserMarker; }
    std::string_view reasoning_close_tag() const override {
        return Qwen4ExpTraits::kReasoningCloseTag;
    }
    std::vector<std::int32_t> encode(std::string_view text, bool parse_special) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->encode(text, parse_special);
    }
    std::string decode(std::span<const std::int32_t> ids,
                       bool skip_special_tokens) override {
        if (!active_tokenizer()) return {};
        return active_tokenizer()->decode(ids, skip_special_tokens);
    }
    std::int32_t bos_token_id() const override {
        return active_tokenizer() ? active_tokenizer()->bos_token_id() : -1;
    }
    std::int32_t token_to_id(std::string_view token) const override {
        return active_tokenizer() ? active_tokenizer()->token_to_id(token) : -1;
    }
    std::int32_t end_turn_token_id() const override {
        return token_to_id(Qwen4ExpTraits::kEndTurnToken);
    }
    std::int32_t eos_token_id() const override { return meta_cfg_.eos_token_id; }

    void ensure_loaded(const core::ModelDescriptor& entry,
                       const std::function<void()>& on_keepalive,
                       double& swap_ms_out) override {
        ensure_loaded_impl(entry, on_keepalive, swap_ms_out);
    }

    void unload() override {
        // The runner owns the Prefix State pool: destroying it flushes to the
        // attached Prefix Store (unless flush_prefix_state_on_shutdown()
        // already did) and releases its ledger reservation. Release the runner
        // before the store it points at.
        if (runner_) {
            runner_->set_hidden_state_tap(nullptr);
        }
        dflash2_runner_.reset();
        nextn_head_.reset();
        hidden_tap_.release();
        dflash2_reservation_.release();
        dflash2_pack_.reset();
        dflash2_estimate_ = {};
        if (prefix_state_) {
            if (prefix_flushed_for_unload_) {
                prefix_state_->detach_store();
            }
            prefix_state_.reset();
        }
        prefix_flushed_for_unload_ = false;
        runner_.reset();
        if (moe_pool_) {
            if (!loaded_path_.empty()) {
                auto hot = moe_pool_->hot_protected_entries(core::kDefaultHotExpertRetainCount);
                if (!hot.empty()) {
                    retained_hot_experts_[loaded_path_.string()] = std::move(hot);
                }
            }
            moe_pool_->unload();
            moe_pool_.reset();
        }
        // Releases every PLE cache slot's ledger reservation; resident bytes
        // are 0 only after this (the coordinator checks it before returning).
        ple_cache_.reset();
        ple_backing_.clear();
        ple_backing_.shrink_to_fit();
        loaded_id_.clear();
        loaded_path_.clear();
        // Keep parsed model metadata and tokenizer alive in meta_cache_ across
        // unload() so Model-Swap Turns avoid re-parsing the vocab (#282).
    }

    bool loaded() const override { return runner_ != nullptr; }
    std::string model_id() const override { return loaded_id_; }

    EngineStatus status() const override {
        EngineStatus st;
        st.loaded = runner_ != nullptr;
        st.model_id = loaded_id_;
        if (st.loaded) st.residency_mode = "Expert-Streamed";
        st.ledger_ceiling_bytes = ledger_.ceiling_bytes();
        st.ledger_reserved_bytes = ledger_.reserved_bytes();
        st.ledger_weights_bytes =
            ledger_.usage(core::LedgerCategory::Weights).reserved_bytes;
        st.ledger_caches_bytes = ledger_.usage(core::LedgerCategory::Caches).reserved_bytes;
        st.ledger_scratch_bytes = ledger_.usage(core::LedgerCategory::Scratch).reserved_bytes;
        st.ledger_prefix_state_bytes =
            ledger_.usage(core::LedgerCategory::PrefixState).reserved_bytes;
        st.prefill_chunk_tokens = prefill_chunk_tokens();
        st.has_ple_cache = ple_cache_ != nullptr;
        if (ple_cache_) st.ple_cache = ple_cache_->stats();
        if (runner_) {
            st.has_sparse_indexer = true;
            st.sparse_indexer_enabled = runner_->sparse_indexer_supported();
            if (!st.sparse_indexer_enabled) {
                st.sparse_indexer_reason =
                    (runner_->kv_type() != metal::KvQuantType::F16 &&
                     runner_->kv_type() != metal::KvQuantType::Q8_0 &&
                     runner_->kv_type() != metal::KvQuantType::Q4_0)
                        ? "unsupported KV quant type for sparse gather attention"
                        : "model has no sparse indexer geometry";
            }
        }
        if (prefix_state_) {
            const auto pm = prefix_state_->metrics();
            if (pm.has_store) {
                st.prefix_store_bytes = pm.store.total_disk_bytes;
                st.prefix_store_segments = pm.store.segment_count;
                st.prefix_store_sync_flushes = pm.store.sync_flushes;
            }
        }
        return st;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!prefix_state_) return 0;
        const std::size_t flushed = prefix_state_->spill_all(/*clear_after=*/false);
        prefix_flushed_for_unload_ = true;
        return flushed;
    }

    std::size_t shed_cold_prefix_state() override {
        if (!prefix_state_) return 0;
        const std::size_t flushed = prefix_state_->spill_all(/*clear_after=*/true);
        prefix_flushed_for_unload_ = true;
        return flushed;
    }

    bool trim_expert_cache(std::size_t bytes) override {
        bool trimmed = false;
        // Pressure ladder step 2: release expert slots and PLE blocks before
        // stepping the prefill chunk down.
        if (moe_pool_) trimmed = moe_pool_->trim_expert_cache(bytes) || trimmed;
        if (ple_cache_ && ple_cache_->trim(bytes) > 0) trimmed = true;
        if (trim_callback_) trimmed = trim_callback_(bytes) || trimmed;
        return trimmed;
    }

    void set_expert_cache_trim_callback(
        std::function<bool(std::size_t)> callback) override {
        trim_callback_ = std::move(callback);
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        chunk_override_set_ = true;
        desired_chunk_tokens_ = tokens;
    }
    std::uint32_t prefill_chunk_tokens() const override {
        if (runner_ || chunk_override_set_) return desired_chunk_tokens_;
        return core::kDefaultRamResidentPrefillChunkTokens;
    }

    std::uint64_t tokenizer_parses() const override {
        std::lock_guard<std::mutex> lock(meta_mutex_);
        return tokenizer_parses_;
    }

    std::unique_ptr<GenerationSession> begin_turn(
        std::span<const std::int32_t> ids, std::uint32_t gen_cap,
        const GenerationCallbacks& callbacks) override {
        const std::uint32_t seq_cap =
            std::max<std::uint32_t>(1, static_cast<std::uint32_t>(ids.size()) + gen_cap);
        prefix_flushed_for_unload_ = false;
        return std::make_unique<Session>(*this, ids, seq_cap, callbacks);
    }

private:
    void ensure_loaded_impl(const core::ModelDescriptor& entry,
                            const std::function<void()>& on_keepalive,
                            double& swap_ms_out) {
        const auto canonical = entry.canonical_path();
        if (runner_ && loaded_path_ == canonical) {
            loaded_id_ = entry.id; // same-weight alias: 0 ms
            swap_ms_out = 0.0;
            return;
        }
        if (runner_) {
            if (on_keepalive) on_keepalive();
            unload();
            if (on_keepalive) on_keepalive();
        }
        const auto pack = weights::WeightPack::open(entry.path);
        ensure_metadata_from(entry, pack);
        if (!Qwen4ExpTraits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Qwen4ExpTraits::kUnsupportedMsg);
        }
        if (const auto err = core::validate_moe_topk_config(cfg_.moe_topk)) {
            throw std::invalid_argument(*err);
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const auto model_cfg = core::Qwen4ExpConfig::from_weight_pack(pack);

            // Carve out DFlash 2 companion budget BEFORE sizing ExpertCache (#325).
            const std::filesystem::path draft_path =
                entry.draft_model.empty() ? cfg_.draft_model_path
                                          : std::filesystem::path(entry.draft_model);
            if (!draft_path.empty()) {
                auto dpack = weights::WeightPack::open(draft_path);
                if (core::is_dflash2_weight_pack(dpack)) {
                    auto dcfg = core::DFlash2Config::from_weight_pack(dpack);
                    if (dcfg.swa_window > 512u) dcfg.swa_window = 512u;
                    const auto est = core::estimate_dflash2_companion_bytes(dcfg, dpack.file_size());
                    dflash2_reservation_.reserve(ledger_, est);
                    dflash2_estimate_ = est;
                    dflash2_cfg_ = std::move(dcfg);
                    dflash2_pack_.emplace(std::move(dpack));
                }
            }

            const auto kv_t = cfg_.kv_q4 ? metal::KvQuantType::Q4_0 : metal::KvQuantType::Q8_0;
            const std::uint64_t kv_page_bytes = model_cfg.prefix_page_bytes(kv_t);
            const auto ctx_req = resolve_ctx_request(cfg_, entry);
            const std::uint64_t max_prefix = compute_max_prefix_budget_for_moe(
                ledger_.available_bytes(), meta_weights_bytes_, meta_ple_cache_bytes_,
                kv_page_bytes);
            const auto pinned = core::plan_pinned_prefix_budget(
                ctx_req.tokens, ctx_req.is_explicit, meta_context_, kv_page_bytes,
                core::kDefaultKvPageTokens, max_prefix, cfg_.kv_q4);

            core::ExpertStreamedLoadOptions lopts;
            lopts.elastic_staging = true; // ADR-0006 amendment (#340)
            lopts.enable_soa_repack = true; // ADR-0003 amendment (#351/#352)
            lopts.scratch_bytes = core::kExpertStreamedScratchBytes + meta_ple_cache_bytes_;
            lopts.prefix_state_cap_bytes = pinned.total_prefix_cap_bytes;
            // The PLE table is the second NVMe stream: it must never be pinned
            // in the dense pool, or the ~11 GiB table would blow the ledger.
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_, lopts));
            loaded_ctx_tokens_ = pinned.effective_context_tokens;
            if (dflash2_estimate_.total_bytes() > 0) {
                log_dflash2_companion_budget(dflash2_estimate_, moe_pool_->budget());
            }
            if (const auto it = retained_hot_experts_.find(canonical.string());
                it != retained_hot_experts_.end() && !it->second.empty()) {
                (void)moe_pool_->warm_experts(it->second);
            }

            core::Qwen4ExpMetalRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.shared_shader_runtime =
                get_shader_runtime_ ? get_shader_runtime_() : nullptr;
            ropts.kv_type = kv_t;
            // ADR-0006 amendment: size KV Page cap directly to 1 * pinned_ctx
            // (with 384 MiB hot checkpoint headroom), replacing the legacy
            // 50/50 split. Pool still grows lazily from <= 64 initial pages.
            const std::uint32_t cap_pages = std::max<std::uint32_t>(1u, pinned.kv_pages);
            ropts.prefix_pool_pages = std::min<std::uint32_t>(64u, cap_pages);
            ropts.prefix_max_kv_bytes = pinned.kv_bytes;
            ropts.prefix_max_ram_bytes = pinned.total_prefix_cap_bytes;
            ropts.moe_topk = cfg_.moe_topk;
            runner_ = make_runner_with_chunk_fallback<core::Qwen4ExpMetalRunner>(
                ropts, [this](const core::Qwen4ExpMetalRunnerOptions& opts) {
                    return std::make_unique<core::Qwen4ExpMetalRunner>(*moe_pool_, &ledger_, opts);
                });
            if (!chunk_override_set_) {
                desired_chunk_tokens_ = ropts.max_chunk_tokens;
            } else if (desired_chunk_tokens_ > ropts.max_chunk_tokens) {
                desired_chunk_tokens_ = ropts.max_chunk_tokens;
            }

            open_ple_cache(pack);
            if (ple_cache_) runner_->attach_ple_cache(ple_cache_.get());

            // Attach DFlash 2 companion drafter and disable nextn MTP Head (#325).
            if (dflash2_pack_.has_value()) {
                runner_->set_nextn_enabled(false);
                const auto* emb_tv = moe_pool_->find_tensor("token_embd.weight");
                const auto* out_tv = moe_pool_->find_tensor("output.weight");
                if (emb_tv == nullptr || out_tv == nullptr) {
                    throw std::runtime_error(
                        "m1infer serve: qwen4exp pool missing token_embd.weight or output.weight for DFlash 2");
                }
                auto to_qt = [](weights::GgmlType t) -> metal::QuantType {
                    switch (t) {
                        case weights::GgmlType::F32: return metal::QuantType::F32;
                        case weights::GgmlType::F16: return metal::QuantType::F16;
                        case weights::GgmlType::Q5_0: return metal::QuantType::Q5_0;
                        case weights::GgmlType::Q8_0: return metal::QuantType::Q8_0;
                        case weights::GgmlType::Q4_K: return metal::QuantType::Q4_K;
                        case weights::GgmlType::Q5_K: return metal::QuantType::Q5_K;
                        case weights::GgmlType::Q6_K: return metal::QuantType::Q6_K;
                        case weights::GgmlType::IQ4_XS: return metal::QuantType::IQ4_XS;
                        case weights::GgmlType::IQ4_NL: return metal::QuantType::IQ4_NL;
                        default: return metal::QuantType::Q8_0;
                    }
                };
                dflash2_reservation_.release();
                hidden_tap_.allocate(&ledger_, dflash2_cfg_.target_layer_ids,
                                     dflash2_cfg_.block_size, dflash2_cfg_.d_model);
                core::SharedTargetViews views;
                views.token_embd_buf = moe_pool_->dense_buffer().native_buffer();
                views.token_embd_offset = emb_tv->buffer_offset;
                views.token_embd_type = to_qt(emb_tv->descriptor.type);
                views.output_buf = moe_pool_->dense_buffer().native_buffer();
                views.output_offset = out_tv->buffer_offset;
                views.output_type = to_qt(out_tv->descriptor.type);
                views.vocab_size = dflash2_cfg_.vocab_size;
                views.d_model = dflash2_cfg_.d_model;
                core::DFlash2RunnerOptions dopts;
                dopts.shader_dir = cfg_.shader_dir;
                dopts.no_shader_cache = cfg_.no_shader_cache;
                dopts.shared_shader_runtime =
                    get_shader_runtime_ ? get_shader_runtime_() : nullptr;
                dflash2_runner_ = std::make_unique<core::DFlash2Runner>(
                    *dflash2_pack_, views, &ledger_, dopts);
                runner_->set_hidden_state_tap(&hidden_tap_);
                dflash2_pack_.reset();
            } else if (runner_->has_nextn_body() && runner_->nextn_enabled()) {
                // Zero-companion fallback (#337): embedded Metal nextn MTP Head
                // paired with zero-RAM suffix drafter for greedy requests.
                const auto* out_tv = moe_pool_->find_tensor("output.weight");
                const std::uint8_t* ext_out =
                    out_tv != nullptr
                        ? (static_cast<const std::uint8_t*>(moe_pool_->dense_buffer().contents()) +
                           out_tv->buffer_offset)
                        : nullptr;
                nextn_head_ = std::make_unique<core::Qwen4ExpNextnHead>(
                    runner_->weights(),
                    core::Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
                    ext_out);
            }

            prefix_state_ =
                core::PrefixState::wrap(&runner_->prefix_pool(), &ledger_);
            if (!cfg_.prefix_store_dir.empty()) {
                core::PrefixStateStoreConfig ps_cfg;
                ps_cfg.store_dir = cfg_.prefix_store_dir;
                ps_cfg.max_bytes = static_cast<std::uint64_t>(
                    cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
                // Mix KV quant mode into fingerprint so Q4_0 and Q8_0 Prefix Store
                // segments can never collide (#346).
                ps_cfg.model_file_fingerprint =
                    core::PrefixState::compute_model_fingerprint(entry.path) ^
                    (cfg_.kv_q4 ? 0x51345F30ULL : 0ULL);
                prefix_state_->open_store(ps_cfg);
            }
        } catch (const std::exception& e) {
            unload();
            throw std::runtime_error("m1infer serve: failed to load qwen4exp model '" +
                                     entry.path.string() + "': " + e.what());
        }
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        swap_ms_out = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    }

    // Contiguous KV copy-back: the runner owns the decode continuation and
    // commits/aborts Prefix State itself.
    class Session final : public GenerationSession {
    public:
        Session(Qwen4ExpFamilyStrategy& owner, std::span<const std::int32_t> ids,
                std::uint32_t seq_cap, const GenerationCallbacks&)
            : owner_(owner),
              state_(owner.runner_->create_state(
                  seq_cap, owner.cfg_.kv_q4 ? metal::KvQuantType::Q4_0
                                            : metal::KvQuantType::Q8_0)),
              prompt_ids_(ids.begin(), ids.end()),
              pos_(static_cast<std::uint32_t>(ids.size())) {}

        ~Session() override {
            if (decode_started_ && owner_.runner_) {
                try {
                    owner_.runner_->abort_decode(state_);
                } catch (...) {
                }
                decode_started_ = false;
            }
        }

        std::vector<float> prefill(std::span<const std::int32_t> ids,
                                  std::uint32_t system_prefix_len,
                                  std::uint32_t pre_think_prefix_len,
                                  const GenerationCallbacks& callbacks,
                                  PrefillStats& stats) override {
            // Prefill in the coordinator's current chunk size so a memory-pressure
            // step-down (2048 -> 1024 -> 512) actually shrinks the working set and
            // an abort is observed between chunks, not only between decode tokens.
            core::Qwen4ExpWarmOptions wopts;
            branch_id_ = owner_.next_branch_++;
            wopts.branch_id = branch_id_;
            wopts.chunk_tokens =
                owner_.desired_chunk_tokens_ > 0 ? owner_.desired_chunk_tokens_ : 2048u;
            wopts.should_abort = callbacks.should_abort;
            // Commit a TurnTip checkpoint at the prompt tip so begin_decode can pin
            // the branch; the decode finish captures the new tip after generation.
            wopts.capture_turn_tip = true;
            wopts.system_prefix_len = system_prefix_len;
            wopts.pre_think_prefix_len = pre_think_prefix_len;
            core::Qwen4ExpWarmResult warm;
            if (callbacks.on_phase) {
                callbacks.on_phase(GenerationPhase::PrefixRestore, 0);
            }
            const auto t_prefill0 = std::chrono::steady_clock::now();
            auto logits = owner_.runner_->eval_logits_f32_warm(ids, state_, wopts, &warm);
            const auto t_prefill1 = std::chrono::steady_clock::now();
            stats.prompt_ms =
                std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
            stats.cache_n = warm.cache_n;
            stats.prompt_n = warm.aborted
                                 ? static_cast<std::int64_t>(warm.prompt_n)
                                 : static_cast<std::int64_t>(ids.size()) -
                                       static_cast<std::int64_t>(warm.cache_n);
            stats.prefix_restore_ms = warm.prefix_restore_ms;
            stats.kv_len = ids.size();
            stats.sparse_indexer_active = owner_.runner_->sparse_indexer_supported();
            stats.aborted = warm.aborted;
            if (callbacks.on_phase) {
                callbacks.on_phase(GenerationPhase::Decode,
                                   static_cast<std::uint64_t>(std::max<std::int64_t>(0, warm.cache_n)));
            }
            return logits;
        }

        std::vector<metal::TopKCandidate> decode_step(std::int32_t token) override {
            ensure_decode();
            auto top = owner_.runner_->decode_step_topk(token, state_, 256u);
            ++pos_;
            return top;
        }

        bool run_speculative(DecodeLoop& dl) override {
            if (dl.generated.empty()) {
                return false;
            }
            if (!owner_.dflash2_runner_) {
                if (dl.sampling.temperature != 0.0f ||
                    !owner_.nextn_head_ || !owner_.runner_->has_nextn_body() ||
                    !owner_.runner_->nextn_enabled()) {
                    return false;
                }
                const core::AdaptiveSpecConfig k_cfg = core::resolve_spec_config(
                    owner_.cfg_.spec_config, core::AdaptiveSpecConfig::nextn_default());
                if (k_cfg.max_k == 0u || (!k_cfg.enabled && k_cfg.initial_k == 0u)) {
                    return false;
                }
                ensure_decode();
                core::Qwen4ExpHybridSpecConfig hcfg;
                hcfg.adaptive = k_cfg;
                const std::uint32_t eff_max_k =
                    (!k_cfg.enabled && k_cfg.initial_k != core::kAdaptiveSpecInitialKUnset)
                        ? k_cfg.initial_k
                        : k_cfg.max_k;
                hcfg.adaptive.max_k = std::min<std::uint32_t>(eff_max_k, 7u);
                if (hcfg.adaptive.initial_k != core::kAdaptiveSpecInitialKUnset &&
                    hcfg.adaptive.initial_k > hcfg.adaptive.max_k) {
                    hcfg.adaptive.initial_k = hcfg.adaptive.max_k;
                }
                hcfg.max_draft_k = hcfg.adaptive.max_k;
                hcfg.suffix.max_k = hcfg.adaptive.max_k;
                core::Qwen4ExpHybridSpecSession spec(*owner_.runner_, *owner_.nextn_head_, hcfg);
                auto mtp_state = owner_.runner_->create_nextn_state(state_.prefix.max_seq_len());
                spec.seed_prompt(prompt_ids_);

                Qwen4ExpHybridTurnAdapter turn_adapter(
                    spec, state_, mtp_state, dl.generated.back());
                const core::SpeculativeTurnConfig turn_cfg = make_step_turn_config(
                    dl.gen_cap, dl.generated.size(), dl.params.stop_tokens, hcfg.max_draft_k,
                    core::SpecTurnLogOptions{"qwen4-nextn-spec", "M1INFER_STAGE_PROFILE", nullptr});
                core::SpeculativeTurnResult turn = core::run_speculative_turn(
                    turn_adapter, turn_cfg,
                    make_turn_callbacks(dl.callbacks, dl.emit_token, [](std::uint32_t) {}));
                return apply_spec_turn_result(
                    turn, turn_cfg, spec.controller().current_k(), {}, {},
                    dl.result, pos_, dl.hit_length, dl.budget_cut);
            }
            ensure_decode();
            core::AdaptiveSpecConfig k_cfg = core::resolve_spec_config(
                owner_.cfg_.spec_config, core::AdaptiveSpecConfig::dflash2_default());
            const std::uint32_t runner_max_k =
                owner_.dflash2_runner_->config().max_draft_tokens();
            if (runner_max_k > 0u && k_cfg.max_k > runner_max_k) {
                k_cfg.max_k = runner_max_k;
            }
            if (k_cfg.initial_k != core::kAdaptiveSpecInitialKUnset &&
                k_cfg.initial_k > k_cfg.max_k) {
                k_cfg.initial_k = k_cfg.max_k;
            }
            core::SuffixDrafterConfig scfg =
                core::DFlash2Speculator::default_suffix_config();
            scfg.max_k = k_cfg.max_k;

            // Do not pass cumulative ExpertCache* to AdaptiveDraftController: cold prefill
            // misses would immediately cap K=5 -> K=1 on round 1 (matching Qwen35Traits).
            core::DFlash2RunnerAdapter draft_adapter(
                *owner_.dflash2_runner_, owner_.hidden_tap_);
            core::Qwen4ExpDFlash2TargetAdapter target_adapter(
                *owner_.runner_, state_, k_cfg.max_k + 1u, nullptr);
            core::DFlash2Speculator spec(target_adapter, draft_adapter, k_cfg, scfg);
            spec.set_sampling(&dl.params, &dl.rng);
            spec.reset(prompt_ids_, dl.generated.back());

            DFlash2TurnAdapter turn_adapter(spec, state_.prefix, dl.gen_cap, dl.generated);
            const core::SpeculativeTurnConfig turn_cfg = make_step_turn_config(
                dl.gen_cap, dl.generated.size(), dl.params.stop_tokens,
                spec.adaptive_k().config().max_k,
                core::SpecTurnLogOptions{"qwen4-dflash2-spec", "M1INFER_STAGE_PROFILE", nullptr});
            core::SpeculativeTurnResult turn = core::run_speculative_turn(
                turn_adapter, turn_cfg,
                make_turn_callbacks(dl.callbacks, dl.emit_token, [](std::uint32_t) {}));
            return apply_spec_turn_result(
                turn, turn_cfg, spec.adaptive_k().current_k(), {}, {},
                dl.result, pos_, dl.hit_length, dl.budget_cut);
        }

        void finish(bool aborted, std::span<const std::int32_t>) override {
            if (!decode_started_) return;
            if (aborted) {
                owner_.runner_->abort_decode(state_); // preserves completed KV Pages
            } else {
                owner_.runner_->finish_decode(state_, core::CheckpointKind::TurnTip);
            }
            decode_started_ = false;
        }

        std::uint32_t kv_len() const override { return pos_; }

    private:
        void ensure_decode() {
            if (decode_started_) return;
            owner_.runner_->begin_decode(state_, branch_id_);
            decode_started_ = true;
        }

        Qwen4ExpFamilyStrategy& owner_;
        core::Qwen4ExpMetalState state_;
        std::vector<std::int32_t> prompt_ids_;
        std::uint32_t pos_ = 0;
        std::uint64_t branch_id_ = 1;
        bool decode_started_ = false;
    };

    void open_ple_cache(const weights::WeightPack& pack) {
        ple_cache_.reset();
        ple_backing_.clear();

        // The weights module owns the table geometry; the cache only adds its
        // own slicing policy on top.
        const auto geometry = weights::ple_table_geometry(pack);
        if (!geometry.valid()) {
            return; // no PLE table in this model: /status renders ple_cache: null
        }
        // One slot is a fixed 16 KiB row block, so a miss is one pread.
        const auto layout = core::PleTableLayout::from_geometry(
            geometry, static_cast<std::uint32_t>(std::max<std::uint64_t>(
                          1, core::kPleSlotTargetBytes / geometry.row_bytes)));
        const std::uint64_t capacity = layout.capacity_bytes(core::kPleCacheBytes);
        ple_backing_.assign(static_cast<std::size_t>(capacity), 0);
        ple_cache_ = std::make_unique<core::PleTableCache>(
            layout, ple_backing_.data(), capacity, ledger_);
    }

    struct CachedMetadata {
        std::string arch;
        std::uint32_t context = 1048576;
        std::uint64_t kv_bytes_per_page = 0;
        std::uint64_t weights_bytes = 0;
        std::uint64_t ple_cache_bytes = 0;
        core::Qwen4ExpConfig cfg{};
        std::string chat_template;
        std::optional<core::Qwen35Tokenizer> tokenizer;
    };

    void apply_cached_metadata(const std::filesystem::path& canonical,
                               CachedMetadata& cm) {
        meta_path_ = canonical;
        meta_arch_ = cm.arch;
        meta_context_ = cm.context;
        meta_kv_bytes_per_page_ = cm.kv_bytes_per_page;
        meta_weights_bytes_ = cm.weights_bytes;
        meta_ple_cache_bytes_ = cm.ple_cache_bytes;
        meta_cfg_ = cm.cfg;
        meta_chat_template_ = cm.chat_template;
        active_meta_ = &cm;
        meta_loaded_ = true;
    }

    core::Qwen35Tokenizer* active_tokenizer() {
        return (active_meta_ && active_meta_->tokenizer) ? &*active_meta_->tokenizer : nullptr;
    }
    const core::Qwen35Tokenizer* active_tokenizer() const {
        return (active_meta_ && active_meta_->tokenizer) ? &*active_meta_->tokenizer : nullptr;
    }

    RealEngineConfig cfg_;
    core::MemoryLedger& ledger_;
    std::function<metal::ShaderRuntime*()> get_shader_runtime_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 1048576;
    std::uint64_t meta_kv_bytes_per_page_ = 0;
    std::uint64_t meta_weights_bytes_ = 0;
    std::uint64_t meta_ple_cache_bytes_ = 0;
    ResolvedCtxRequest meta_ctx_req_{};
    std::uint32_t loaded_ctx_tokens_ = 0;
    core::Qwen4ExpConfig meta_cfg_{};
    std::string meta_chat_template_;
    std::map<std::filesystem::path, CachedMetadata> meta_cache_;
    CachedMetadata* active_meta_ = nullptr;
    std::uint64_t tokenizer_parses_ = 0;

    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<core::Qwen4ExpMetalRunner> runner_;
    std::optional<weights::WeightPack> dflash2_pack_;
    core::DFlash2Config dflash2_cfg_{};
    core::DFlash2BudgetEstimate dflash2_estimate_{};
    core::DFlash2CompanionBudgetReservation dflash2_reservation_;
    core::HiddenStateTap hidden_tap_;
    std::unique_ptr<core::DFlash2Runner> dflash2_runner_;
    std::unique_ptr<core::Qwen4ExpNextnHead> nextn_head_;
    std::unique_ptr<core::PrefixState> prefix_state_;
    bool prefix_flushed_for_unload_ = false;
    std::uint64_t next_branch_ = 1;
    std::vector<std::uint8_t> ple_backing_;
    std::unique_ptr<core::PleTableCache> ple_cache_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::map<std::string, std::vector<core::ExpertRef>> retained_hot_experts_;
    std::uint32_t desired_chunk_tokens_ = core::kDefaultRamResidentPrefillChunkTokens;
    bool chunk_override_set_ = false;
    std::function<bool(std::size_t)> trim_callback_;
};

// The one generation module: a single prefill/decode loop over a family
// strategy. Dispatch is the choice of strategy; there is no per-family engine
// to forward to.
class RealGenerationEngine final : public GenerationEngine {
public:
    explicit RealGenerationEngine(RealEngineConfig cfg) : cfg_(std::move(cfg)), ledger_(cfg_.max_memory_gib) {}

    ~RealGenerationEngine() override { unload(); }

    std::string_view kv_quant_mode() const override {
        return cfg_.kv_q4 ? "q4_0" : "q8_0";
    }

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        auto& s = strategy_for(entry);
        s.ensure_metadata(entry);
        return s.max_context_tokens();
    }

    std::uint32_t prompt_token_count(const ModelEntry& entry,
                                     std::string_view rendered_prompt) override {
        auto& s = strategy_for(entry);
        s.ensure_metadata(entry);
        return s.prompt_token_count(rendered_prompt);
    }

    std::string chat_template(const ModelEntry& entry) override {
        auto& s = strategy_for(entry);
        s.ensure_metadata(entry);
        return s.chat_template();
    }

    std::vector<std::int32_t> tokenize_prompt(const ModelEntry& entry,
                                              std::string_view rendered_prompt) override {
        auto& s = strategy_for(entry);
        s.ensure_metadata(entry);
        return s.tokenize_prompt(rendered_prompt);
    }

    void load_model(const core::ModelDescriptor& entry,
                    const std::function<void()>& on_keepalive) override {
        auto& s = strategy_for(entry);
        unload_others(s);
        double swap_ms = 0.0;
        s.ensure_loaded(entry, on_keepalive, swap_ms);
    }

    GenerationResult generate(const ModelEntry& entry, std::string_view rendered_prompt,
                              const ResolvedSampling& sampling, std::uint32_t max_tokens,
                              std::uint64_t seed, const GenerationCallbacks& callbacks) override {
        GenerationResult result;
        auto& strategy = strategy_for(entry);
        unload_others(strategy);
        double swap_ms = 0.0;
        strategy.ensure_loaded(entry, callbacks.on_keepalive, swap_ms);
        result.swapped = swap_ms > 0.0;
        result.timings.swap_ms = swap_ms;
        strategy.ensure_metadata(entry);
        if (!strategy.supports_arch(strategy.architecture())) {
            throw std::runtime_error(std::string(strategy.unsupported_message()));
        }

        auto ids = !callbacks.pretokenized_prompt.empty()
                       ? std::vector<std::int32_t>(callbacks.pretokenized_prompt.begin(),
                                                   callbacks.pretokenized_prompt.end())
                       : strategy.encode(rendered_prompt, /*parse_special=*/true);
        if (ids.empty()) {
            const std::int32_t bos = strategy.bos_token_id();
            ids.push_back(bos >= 0 ? bos : 0);
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        const std::uint32_t effective_max = strategy.max_context_tokens();
        const std::uint32_t room = effective_max > ids.size()
                                       ? effective_max - static_cast<std::uint32_t>(ids.size())
                                       : 0;
        const std::uint32_t gen_cap = std::min(max_tokens, room);

        core::SamplingParams params;
        params.temperature = sampling.temperature;
        params.top_p = sampling.top_p;
        params.top_k = sampling.top_k;
        params.min_p = sampling.min_p;
        const std::int32_t eos = strategy.eos_token_id();
        if (eos >= 0) params.stop_tokens.push_back(eos);
        const std::int32_t end_turn = strategy.end_turn_token_id();
        if (end_turn >= 0) params.stop_tokens.push_back(end_turn);

        auto session = strategy.begin_turn(ids, gen_cap, callbacks);

        // System-boundary checkpoint (finding #4): capture Prefix State at
        // the end of the system+tools preamble (before the first user turn),
        // tokenized from the rendered prompt and clamped to a true token
        // boundary of the full prompt.
        std::uint32_t system_prefix_len = 0;
        if (const std::size_t sys_end = system_tools_prefix_end(
                rendered_prompt, strategy.system_marker(), strategy.user_marker());
            sys_end > 0) {
            const auto prefix_ids = strategy.encode(rendered_prompt.substr(0, sys_end),
                                                    /*parse_special=*/true);
            system_prefix_len = system_prefix_token_len(
                rendered_prompt, strategy.system_marker(), strategy.user_marker(), ids,
                prefix_ids);
        }

        std::uint32_t pre_think_prefix_len = 0;
        if (const std::size_t think_pos = trailing_think_open_tag_pos(rendered_prompt);
            think_pos > 0) {
            const auto prefix_ids = strategy.encode(rendered_prompt.substr(0, think_pos),
                                                    /*parse_special=*/true);
            pre_think_prefix_len = pre_think_prefix_token_len(rendered_prompt, ids, prefix_ids);
        }

        PrefillStats stats;
        auto logits =
            session->prefill(ids, system_prefix_len, pre_think_prefix_len, callbacks, stats);
        result.timings.prompt_ms = stats.prompt_ms;
        result.timings.cache_n = stats.cache_n;
        result.timings.prompt_n = stats.prompt_n;
        result.timings.prefix_restore_ms = stats.prefix_restore_ms;
        result.timings.prefill_attn_ms = stats.prefill_attn_ms;
        result.timings.prefill_ssm_ms = stats.prefill_ssm_ms;
        result.timings.prefill_moe_ms = stats.prefill_moe_ms;
        result.timings.ple_wait_ms = stats.ple_wait_ms;
        result.timings.sparse_gather_ms = stats.sparse_gather_ms;
        result.timings.kv_len = stats.kv_len > 0 ? stats.kv_len : ids.size();
        result.timings.sparse_indexer_active = stats.sparse_indexer_active;

        if (stats.aborted || (callbacks.should_abort && callbacks.should_abort())) {
            result.stop = StopKind::Aborted;
            return result;
        }

        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> recent = ids;
        std::vector<std::int32_t> generated;
        const auto t_decode0 = std::chrono::steady_clock::now();

        auto emit_token = [&](std::int32_t token_id) {
            generated.push_back(token_id);
            recent.push_back(token_id);
            if (callbacks.on_token) {
                const std::int32_t one[1] = {token_id};
                callbacks.on_token(strategy.decode(
                    std::span<const std::int32_t>(one, 1), /*skip_special_tokens=*/false));
            }
        };

        if (gen_cap > 0) {
            auto first = sample_from_full_logits(logits, params, recent, rng);
            if (first.token_id >= 0 && !first.is_stop) {
                emit_token(first.token_id);
            } else {
                result.timings.predicted_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_decode0)
                        .count();
                result.timings.predicted_n = 0;
                session->finish(/*aborted=*/false, recent);
                return result;
            }
        }

        bool hit_length = gen_cap > 0 && generated.size() >= gen_cap;
        bool stop_hit = false;
        bool budget_cut = !hit_length && !generated.empty() &&
                          callbacks.should_inject_reasoning_close &&
                          callbacks.should_inject_reasoning_close();

        DecodeLoop dl{sampling,
                      params,
                      recent,
                      generated,
                      rng,
                      gen_cap,
                      static_cast<std::uint32_t>(ids.size()),
                      callbacks,
                      result,
                      emit_token,
                      hit_length,
                      budget_cut};

        auto maybe_inject_close = [&](bool force_pending) {
            if (hit_length || stop_hit || generated.empty() || generated.size() >= gen_cap) {
                return;
            }
            const bool should_inject =
                force_pending ||
                (callbacks.should_inject_reasoning_close &&
                 callbacks.should_inject_reasoning_close());
            if (!should_inject) return;
            const auto close_ids =
                strategy.encode(strategy.reasoning_close_tag(), /*parse_special=*/true);
            auto cands = session->decode_step(generated.back());
            for (std::int32_t cid : close_ids) {
                recent.push_back(cid);
                cands = session->decode_step(cid);
            }
            auto next_res = core::Sampler::sample(
                std::span<const metal::TopKCandidate>(cands.data(), cands.size()), params,
                recent, rng);
            if (next_res.token_id < 0 || next_res.is_stop) {
                stop_hit = true;
                return;
            }
            emit_token(next_res.token_id);
            if (generated.size() >= gen_cap) hit_length = true;
        };

        const bool ran_speculative =
            !budget_cut && !hit_length && session->run_speculative(dl);
        if (!ran_speculative) {
            if (budget_cut) {
                maybe_inject_close(/*force_pending=*/true);
                budget_cut = false;
            }
            while (!hit_length && !stop_hit && generated.size() < gen_cap) {
                if (callbacks.should_abort && callbacks.should_abort()) {
                    result.stop = StopKind::Aborted;
                    break;
                }
                auto cands = session->decode_step(generated.back());
                auto res = core::Sampler::sample(
                    std::span<const metal::TopKCandidate>(cands.data(), cands.size()), params,
                    recent, rng);
                if (res.token_id < 0 || res.is_stop) break;
                emit_token(res.token_id);
                if (generated.size() >= gen_cap) {
                    hit_length = true;
                    break;
                }
                maybe_inject_close(/*force_pending=*/false);
            }
        }
        if (hit_length && generated.size() >= gen_cap) {
            result.stop = StopKind::Length;
        }
        session->finish(result.stop == StopKind::Aborted, recent);
        result.timings.predicted_n = static_cast<std::int64_t>(generated.size());
        result.timings.predicted_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_decode0)
                .count();
        return result;
    }

    EngineStatus status() const override {
        EngineStatus st;
        if (qwen35_ && qwen35_->loaded()) {
            st = qwen35_->status();
        } else if (gemma4_ && gemma4_->loaded()) {
            st = gemma4_->status();
        } else if (qwen4_ && qwen4_->loaded()) {
            st = qwen4_->status();
        } else {
            st.ledger_ceiling_bytes = ledger_.ceiling_bytes();
            st.ledger_reserved_bytes = ledger_.reserved_bytes();
            st.ledger_weights_bytes =
                ledger_.usage(core::LedgerCategory::Weights).reserved_bytes;
            st.ledger_caches_bytes = ledger_.usage(core::LedgerCategory::Caches).reserved_bytes;
            st.ledger_scratch_bytes = ledger_.usage(core::LedgerCategory::Scratch).reserved_bytes;
            st.ledger_prefix_state_bytes =
                ledger_.usage(core::LedgerCategory::PrefixState).reserved_bytes;
            st.prefill_chunk_tokens = prefill_chunk_tokens();
        }
        {
            std::lock_guard<std::mutex> lock(shader_mutex_);
            if (shader_runtime_) {
                st.shader_library_compiles = shader_runtime_->library_compile_count();
                st.shader_pipeline_compiles = shader_runtime_->pipeline_compile_count();
            }
        }
        if (qwen35_) st.tokenizer_parses += qwen35_->tokenizer_parses();
        if (gemma4_) st.tokenizer_parses += gemma4_->tokenizer_parses();
        if (qwen4_) st.tokenizer_parses += qwen4_->tokenizer_parses();
        return st;
    }

    std::string architecture(const ModelEntry& entry) override {
        auto& s = strategy_for(entry);
        s.ensure_metadata(entry);
        return s.architecture();
    }

    std::uint64_t resident_model_bytes() const override {
        return ledger_.reserved_bytes();
    }

    core::MemoryLedger* memory_ledger() override { return &ledger_; }

    std::size_t flush_prefix_state_on_shutdown() override {
        std::size_t n = 0;
        if (qwen35_) n += qwen35_->flush_prefix_state_on_shutdown();
        if (gemma4_) n += gemma4_->flush_prefix_state_on_shutdown();
        if (qwen4_) n += qwen4_->flush_prefix_state_on_shutdown();
        return n;
    }

    std::size_t shed_cold_prefix_state() override {
        std::size_t n = 0;
        if (qwen35_) n += qwen35_->shed_cold_prefix_state();
        if (gemma4_) n += gemma4_->shed_cold_prefix_state();
        if (qwen4_) n += qwen4_->shed_cold_prefix_state();
        return n;
    }

    bool trim_expert_cache(std::size_t bytes) override {
        bool trimmed = false;
        if (qwen35_) trimmed = qwen35_->trim_expert_cache(bytes) || trimmed;
        if (gemma4_) trimmed = gemma4_->trim_expert_cache(bytes) || trimmed;
        if (qwen4_) trimmed = qwen4_->trim_expert_cache(bytes) || trimmed;
        return trimmed;
    }

    void set_expert_cache_trim_callback(
        std::function<bool(std::size_t)> callback) override {
        trim_callback_ = callback;
        if (qwen35_) qwen35_->set_expert_cache_trim_callback(callback);
        if (gemma4_) gemma4_->set_expert_cache_trim_callback(callback);
        if (qwen4_) qwen4_->set_expert_cache_trim_callback(callback);
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        chunk_override_set_ = true;
        desired_chunk_tokens_ = tokens;
        if (qwen35_) qwen35_->set_prefill_chunk_tokens(tokens);
        if (gemma4_) gemma4_->set_prefill_chunk_tokens(tokens);
        if (qwen4_) qwen4_->set_prefill_chunk_tokens(tokens);
    }

    std::uint32_t prefill_chunk_tokens() const override {
        if (qwen35_ && qwen35_->loaded()) return qwen35_->prefill_chunk_tokens();
        if (gemma4_ && gemma4_->loaded()) return gemma4_->prefill_chunk_tokens();
        if (qwen4_ && qwen4_->loaded()) return qwen4_->prefill_chunk_tokens();
        if (chunk_override_set_) return desired_chunk_tokens_;
        return core::kDefaultRamResidentPrefillChunkTokens;
    }

    void unload() override {
        if (qwen35_) qwen35_->unload();
        if (gemma4_) gemma4_->unload();
        if (qwen4_) qwen4_->unload();
    }

private:
    enum class Family { Qwen35, Gemma4, Qwen4Exp };

    std::string peek_architecture(const core::ModelDescriptor& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(arch_mutex_);
        const auto it = arch_cache_.find(canonical);
        if (it != arch_cache_.end()) return it->second;
        std::string arch;
        try {
            arch = weights::WeightPack::open(entry.path).architecture();
        } catch (...) {
            arch.clear();
        }
        arch_cache_.emplace(canonical, arch);
        return arch;
    }

    metal::ShaderRuntime* get_shader_runtime() {
        std::lock_guard<std::mutex> lock(shader_mutex_);
        if (!shader_runtime_) {
            metal_device_ = std::make_unique<metal::MetalDevice>();
            shader_runtime_ = std::make_unique<metal::ShaderRuntime>(
                metal_device_->handle(), core::make_shader_options(cfg_));
        }
        return shader_runtime_.get();
    }

    FamilyStrategy& make(Family family) {
        auto provider = [this]() { return get_shader_runtime(); };
        switch (family) {
            case Family::Gemma4:
                if (!gemma4_) {
                    gemma4_ = std::make_unique<PagedFamilyStrategy<Gemma4Traits>>(
                        cfg_, ledger_, provider);
                    configure(*gemma4_);
                }
                return *gemma4_;
            case Family::Qwen4Exp:
                if (!qwen4_) {
                    qwen4_ = std::make_unique<Qwen4ExpFamilyStrategy>(
                        cfg_, ledger_, provider);
                    configure(*qwen4_);
                }
                return *qwen4_;
            case Family::Qwen35:
            default:
                if (!qwen35_) {
                    qwen35_ = std::make_unique<PagedFamilyStrategy<Qwen35Traits>>(
                        cfg_, ledger_, provider);
                    configure(*qwen35_);
                }
                return *qwen35_;
        }
    }

    void configure(FamilyStrategy& s) {
        if (trim_callback_) s.set_expert_cache_trim_callback(trim_callback_);
        if (chunk_override_set_) s.set_prefill_chunk_tokens(desired_chunk_tokens_);
    }

    FamilyStrategy& strategy_for(const core::ModelDescriptor& entry) {
        const std::string arch = peek_architecture(entry);
        if (arch == "gemma4") return make(Family::Gemma4);
        if (arch == "qwen4exp") return make(Family::Qwen4Exp);
        return make(Family::Qwen35);
    }

    void unload_others(FamilyStrategy& keep) {
        if (qwen35_ && qwen35_.get() != &keep) qwen35_->unload();
        if (gemma4_ && gemma4_.get() != &keep) gemma4_->unload();
        if (qwen4_ && qwen4_.get() != &keep) qwen4_->unload();
    }

    RealEngineConfig cfg_;
    core::MemoryLedger ledger_;
    // Owned for the lifetime of RealGenerationEngine so compiled Metal shaders
    // and PSOs persist across unload()/reload() Model-Swap Turns (#282).
    // Declared before the family strategies so runners are destroyed first.
    mutable std::mutex shader_mutex_;
    std::unique_ptr<metal::MetalDevice> metal_device_;
    std::unique_ptr<metal::ShaderRuntime> shader_runtime_;
    std::unique_ptr<PagedFamilyStrategy<Qwen35Traits>> qwen35_;
    std::unique_ptr<PagedFamilyStrategy<Gemma4Traits>> gemma4_;
    std::unique_ptr<Qwen4ExpFamilyStrategy> qwen4_;
    mutable std::mutex arch_mutex_;
    mutable std::map<std::string, std::string> arch_cache_;
    std::uint32_t desired_chunk_tokens_ = core::kDefaultRamResidentPrefillChunkTokens;
    bool chunk_override_set_ = false;
    std::function<bool(std::size_t)> trim_callback_;
};

} // namespace

std::unique_ptr<GenerationEngine> make_unified_engine(RealEngineConfig cfg) {
    return std::make_unique<RealGenerationEngine>(std::move(cfg));
}

} // namespace m1infer::server
