#include <m1infer/server/generation_engine.hpp>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_prefix.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <malloc/malloc.h>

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

struct StreamingBusyGuard {
    core::PrefixStore* store = nullptr;
    ~StreamingBusyGuard() {
        if (store != nullptr) store->set_expert_streaming_busy(false);
    }
};

core::SampleResult sample_from_full_logits(
    const std::vector<float>& full_logits,
    const core::SamplingParams& params,
    std::span<const std::int32_t> recent,
    std::mt19937_64& rng) {
    std::vector<metal::TopKCandidate> cands(full_logits.size());
    for (std::size_t i = 0; i < full_logits.size(); ++i) {
        cands[i] = {full_logits[i], static_cast<std::uint32_t>(i)};
    }
    const std::size_t k = std::min<std::size_t>(256, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k),
                      cands.end(), [](const auto& a, const auto& b) {
                          return a.logit != b.logit ? (a.logit > b.logit)
                                                    : (a.token_id < b.token_id);
                      });
    return core::Sampler::sample(
        std::span<const metal::TopKCandidate>(cands.data(), k), params, recent, rng);
}

struct Qwen35Traits {
    using Tokenizer = core::Qwen35Tokenizer;
    using Config = core::Qwen35Config;
    using DenseRunner = core::Qwen35Runner;
    using DenseRunnerOptions = core::Qwen35RunnerOptions;
    using MoeRunner = core::Qwen35MoeRunner;
    using MoeRunnerOptions = core::Qwen35MoeRunnerOptions;
    using PrefixPool = core::Qwen35PrefixPool;

    struct ExtraState {
        void unload() {}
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
    static std::uint64_t kv_bytes_per_page(const Config& cfg) {
        return cfg.kv_bytes_per_page();
    }
    static void load_extra(const RealEngineConfig&, const ModelEntry&,
                           core::MemoryLedger&, const core::RamResidentModelPool&,
                           const DenseRunner&, ExtraState&) {}
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_mtp_decode(ExtraState&, DenseRunner&, PrefixPool&,
                               core::ActivePrefixState&, const ResolvedSampling&,
                               const core::SamplingParams&, std::uint32_t, std::uint32_t,
                               std::vector<std::int32_t>&,
                               const GenerationCallbacks&, GenerationResult&,
                               EmitFn&&, EnsurePagesFn&&, std::uint32_t&, bool&, bool&) {
        return false;
    }
};

struct Gemma4Traits {
    using Tokenizer = core::Gemma4Tokenizer;
    using Config = core::Gemma4Config;
    using DenseRunner = core::Gemma4Runner;
    using DenseRunnerOptions = core::Gemma4RunnerOptions;
    using MoeRunner = core::Gemma4MoeRunner;
    using MoeRunnerOptions = core::Gemma4MoeRunnerOptions;
    using PrefixPool = core::Gemma4PrefixPool;

    struct ExtraState {
        std::unique_ptr<core::RamResidentModelPool> draft_pool;
        std::unique_ptr<core::Gemma4AssistantRunner> draft_runner;

        void unload() {
            draft_runner.reset();
            if (draft_pool) {
                draft_pool->unload();
                draft_pool.reset();
            }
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
    static std::uint64_t kv_bytes_per_page(const Config& cfg) {
        return static_cast<std::uint64_t>(cfg.n_layers) * 2ULL *
               cfg.uniform_page_stride_bytes(metal::KvQuantType::Q8_0);
    }
    static void load_extra(const RealEngineConfig& cfg, const ModelEntry& entry,
                           core::MemoryLedger& ledger,
                           const core::RamResidentModelPool& target_pool,
                           const DenseRunner& target_runner, ExtraState& extra) {
        // Optional gemma4-assistant MTP draft (ticket #27): models.json
        // `draft_model` wins over the serve --draft-model override. The
        // pair must fit the 8.45 GiB pinned budget inside the same ledger.
        const std::filesystem::path draft_path =
            entry.draft_model.empty() ? cfg.draft_model_path
                                      : std::filesystem::path(entry.draft_model);
        if (draft_path.empty()) return;
        const auto draft_gguf = weights::GgufFile::open(draft_path);
        extra.draft_pool = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(draft_gguf, ledger, /*scratch_bytes=*/0));
        if (!core::gemma4_mtp_within_pinned_budget(target_pool.budget().weights_bytes,
                                                   extra.draft_pool->budget().weights_bytes)) {
            throw std::runtime_error(
                "m1infer serve: Gemma-4-12b + gemma4-assistant pinned weights exceed "
                "the 8.45 GiB MTP budget");
        }
        core::Gemma4AssistantRunnerOptions dopts;
        dopts.shader_dir = cfg.shader_dir;
        dopts.no_shader_cache = cfg.no_shader_cache;
        extra.draft_runner = std::make_unique<core::Gemma4AssistantRunner>(
            draft_gguf, *extra.draft_pool, target_runner.target_embedding(),
            target_runner.config(), dopts, &ledger);
    }
    template <typename EmitFn, typename EnsurePagesFn>
    static bool run_mtp_decode(ExtraState& extra, DenseRunner& runner, PrefixPool& prefix_pool,
                               core::ActivePrefixState& state,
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
        // GPU-chained gemma4-assistant MTP (ticket #27): greedy only —
        // verification accepts on exact argmax equality, so the emitted
        // stream is bit-identical to the non-draft greedy path.
        core::Gemma4MtpSpeculator spec(
            runner, *extra.draft_runner,
            [&prefix_pool](core::ActivePrefixState& s, std::uint32_t new_len) {
                (void)prefix_pool.rollback_kv_tail(s, new_len);
            });
        spec.reset(generated.back(), prompt_len, runner.last_h_nextn_f16());
        bool stop_hit = false;
        while (!hit_length && generated.size() < gen_cap && !stop_hit) {
            if (callbacks.should_abort && callbacks.should_abort()) {
                result.stop = StopKind::Aborted;
                break;
            }
            ensure_pages(state.current_seq_len + core::kGemma4MtpMaxDraftSteps + 1u);
            const auto round = spec.step(
                state, static_cast<std::uint32_t>(gen_cap - generated.size()));
            for (std::int32_t tok : round.emitted) {
                if (std::find(params.stop_tokens.begin(), params.stop_tokens.end(),
                              tok) != params.stop_tokens.end()) {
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
                        prompt_len + static_cast<std::uint32_t>(generated.size()) - 1u;
                    (void)prefix_pool.rollback_kv_tail(state, rollback_len);
                    pos = rollback_len;
                    budget_cut = true;
                    return false;
                }
            }
        }
        return true;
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

template <typename Traits>
class FamilyEngine final : public GenerationEngine {
public:
    explicit FamilyEngine(RealEngineConfig cfg)
        : cfg_(std::move(cfg)), ledger_(cfg_.max_memory_gib) {}

    ~FamilyEngine() override {
        unload();
    }

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        ensure_metadata(entry);
        const auto canonical = entry.canonical_path();
        std::uint64_t prefix_budget_bytes = 0;
        if (meta_is_moe_) {
            if (moe_pool_) {
                prefix_budget_bytes = moe_pool_->budget().prefix_state_cap_bytes;
            } else {
                // Conservative pre-load estimate: reserve dense weights + staging
                // ring + scratch + fixed prefix cap within ceiling.
                const std::uint64_t fixed =
                    core::page_align(meta_weights_bytes_) +
                    core::kExpertStreamedMaxStagingBytes +
                    core::kExpertStreamedScratchBytes;
                const std::uint64_t cap = std::min(core::page_align(core::kExpertStreamedPrefixCapBytes),
                                                   ledger_.ceiling_bytes());
                const std::uint64_t avail = ledger_.ceiling_bytes() > fixed ? ledger_.ceiling_bytes() - fixed : 0;
                prefix_budget_bytes = std::min(cap, avail);
            }
        } else if (pool_ && loaded_path_ == canonical) {
            // Loaded: prefix budget is whatever the ledger can still give to
            // PrefixState after weights/scratch/draft are already reserved.
            prefix_budget_bytes =
                ledger_.available_bytes() +
                ledger_.reserved_bytes(core::LedgerCategory::PrefixState);
        } else {
            // Pre-load: subtract weights + runner scratch estimate + draft weights.
            std::uint64_t fixed = core::page_align(meta_weights_bytes_);
            fixed += meta_runner_scratch_estimate_bytes_;
            fixed += meta_draft_weights_bytes_;
            prefix_budget_bytes = ledger_.ceiling_bytes() > fixed
                ? ledger_.ceiling_bytes() - fixed
                : 0;
        }
        return core::compute_effective_max_context_tokens(
            meta_context_, prefix_budget_bytes, meta_kv_bytes_per_page_,
            core::kDefaultKvPageTokens);
    }

    std::uint32_t prompt_token_count(const ModelEntry& entry,
                                     std::string_view rendered_prompt) override {
        ensure_metadata(entry);
        if (!meta_tokenizer_) return static_cast<std::uint32_t>(rendered_prompt.size() / 4 + 1);
        return static_cast<std::uint32_t>(
            meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true).size());
    }

    std::string chat_template(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_chat_template_;
    }

    void load_model(const ModelEntry& entry, const std::function<void()>& on_keepalive) override {
        double swap_ms = 0.0;
        ensure_loaded(entry, on_keepalive, swap_ms);
    }

    std::vector<std::int32_t> tokenize_prompt(const ModelEntry& entry,
                                              std::string_view rendered_prompt) override {
        ensure_metadata(entry);
        if (!meta_tokenizer_) return {};
        return meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
    }

    std::uint64_t resident_model_bytes() const override { return ledger_.reserved_bytes(); }

    std::size_t shed_cold_prefix_state() override {
        if (!prefix_pool_) return 0;
        const std::size_t flushed = prefix_pool_->flush_to_prefix_store();
        prefix_pool_->cache().clear(); // cold Prefix State shed after flushing
        return flushed;
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        desired_chunk_tokens_ = tokens;
        if (runner_) runner_->prefill_runner().set_max_chunk_tokens(tokens);
        if (moe_runner_) moe_runner_->set_max_chunk_tokens(tokens);
    }

    std::uint32_t prefill_chunk_tokens() const override {
        if (moe_runner_) return moe_runner_->max_chunk_tokens();
        return runner_ ? runner_->prefill_runner().max_chunk_tokens() : desired_chunk_tokens_;
    }

    bool trim_expert_cache(std::size_t bytes) override {
        if (moe_pool_) {
            return moe_pool_->trim_expert_cache(bytes);
        }
        return GenerationEngine::trim_expert_cache(bytes);
    }

    GenerationResult generate(const ModelEntry& entry, std::string_view rendered_prompt,
                              const ResolvedSampling& sampling, std::uint32_t max_tokens,
                              std::uint64_t seed, const GenerationCallbacks& callbacks) override {
        GenerationResult result;
        double swap_ms = 0.0;
        ensure_loaded(entry, callbacks.on_keepalive, swap_ms);
        result.swapped = swap_ms > 0.0;
        result.timings.swap_ms = swap_ms;

        ensure_metadata(entry);
        if (!Traits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Traits::kUnsupportedMsg);
        }

        // Pause Prefix Store async write-behind while expert streaming runs.
        StreamingBusyGuard busy_guard;
        if (moe_runner_ && prefix_store_) {
            prefix_store_->set_expert_streaming_busy(true);
            busy_guard.store = prefix_store_.get();
        }

        auto ids = !callbacks.pretokenized_prompt.empty()
                       ? std::vector<std::int32_t>(callbacks.pretokenized_prompt.begin(),
                                                   callbacks.pretokenized_prompt.end())
                       : meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
        if (ids.empty()) {
            ids.push_back(meta_tokenizer_->bos_token_id() >= 0
                              ? meta_tokenizer_->bos_token_id()
                              : 0);
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        const std::uint32_t effective_max = max_context_tokens(entry);
        const std::uint32_t room = effective_max > ids.size()
                                       ? effective_max - static_cast<std::uint32_t>(ids.size())
                                       : 0;
        const std::uint32_t gen_cap = std::min(max_tokens, room);
        const std::uint32_t seq_cap = static_cast<std::uint32_t>(ids.size()) + gen_cap + 256u;
        ensure_pool_capacity(seq_cap);

        core::SamplingParams params;
        params.temperature = sampling.temperature;
        params.top_p = sampling.top_p;
        params.top_k = sampling.top_k;
        params.min_p = sampling.min_p;
        if (active_config().eos_token_id >= 0) {
            params.stop_tokens.push_back(active_config().eos_token_id);
        }
        if (const std::int32_t end_turn = meta_tokenizer_->token_to_id(Traits::kEndTurnToken);
            end_turn >= 0) {
            params.stop_tokens.push_back(end_turn);
        }

        auto state = prefix_pool_->create_active_state(seq_cap);
        core::WarmPrefillOptions wopts;
        // branch_id kept at 1: serve turns are serialized by the prefix queue
        // and the coordinator turn mutex, so there is exactly one live branch
        // per turn sequence; divergence is resolved by cache lookup within it.
        wopts.branch_id = 1;
        // System-boundary checkpoint (finding #4): capture Prefix State at
        // the end of the system+tools preamble (before the first user turn),
        // tokenized from the rendered prompt and clamped to a true token
        // boundary of the full prompt.
        if (const std::size_t sys_end = system_tools_prefix_end(
                rendered_prompt, Traits::kSystemMarker, Traits::kUserMarker);
            sys_end > 0) {
            const auto prefix_ids = meta_tokenizer_->encode(
                rendered_prompt.substr(0, sys_end), /*parse_special=*/true);
            wopts.system_prefix_len = system_prefix_token_len(
                rendered_prompt, Traits::kSystemMarker, Traits::kUserMarker, ids, prefix_ids);
        }
        wopts.should_abort = [&]() {
            if (callbacks.should_abort && callbacks.should_abort()) return true;
            if (callbacks.on_keepalive) callbacks.on_keepalive();
            return false;
        };

        core::WarmPrefillResult wres;
        const auto t_prefill0 = std::chrono::steady_clock::now();
        const auto logits = moe_runner_
                                ? moe_runner_->eval_logits_f32_warm(ids, *prefix_pool_, state,
                                                                    wopts, &wres)
                                : runner_->eval_logits_f32_warm(ids, *prefix_pool_, state, wopts,
                                                                &wres);
        const auto t_prefill1 = std::chrono::steady_clock::now();
        result.timings.prompt_ms =
            wres.prompt_ms > 0.0
                ? wres.prompt_ms
                : std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        result.timings.cache_n = wres.cache_n;
        // On abort, only wres.prompt_n tokens actually ran (up to the chunk
        // boundary); the un-evaluated remainder was discarded.
        result.timings.prompt_n =
            wres.aborted
                ? static_cast<std::int64_t>(wres.prompt_n)
                : static_cast<std::int64_t>(ids.size()) - static_cast<std::int64_t>(wres.cache_n);
        result.timings.prefix_restore_ms = wres.prefix_restore_ms;
        last_prompt_token_count_ = static_cast<std::uint32_t>(ids.size());

        if (wres.aborted || (callbacks.should_abort && callbacks.should_abort())) {
            result.stop = StopKind::Aborted;
            return result;
        }

        // Open a pinned decode write plan on PrefixCache so post-prompt decode
        // allocates real physical KV Pages at each 256-token boundary (never
        // aliasing onto a single shared page or clobbering sibling branches).
        auto& cache = prefix_pool_->cache();
        const auto decode_match = cache.lookup(ids);
        auto decode_plan = cache.begin_branch_write(ids, decode_match);
        struct DecodePinGuard {
            core::PrefixCache& cache;
            core::PrefixCache::BranchWritePlan& plan;
            std::uint64_t branch_id;
            bool active = true;
            ~DecodePinGuard() {
                if (active) {
                    cache.abort_branch_write(plan.pin_handle, {}, plan, branch_id, std::nullopt);
                }
            }
            void dismiss() { active = false; }
        } decode_pin_guard{cache, decode_plan, wopts.branch_id};

        auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
        for (std::size_t i = 0; i < decode_plan.page_table.size() && i < state.max_pages; ++i) {
            pt[i] = decode_plan.page_table[i];
        }
        auto ensure_decode_pages = [&](std::uint32_t target_seq_len) {
            const std::uint32_t needed_pages =
                (target_seq_len + core::kDefaultKvPageTokens - 1u) / core::kDefaultKvPageTokens;
            while (decode_plan.page_table.size() < needed_pages &&
                   decode_plan.page_table.size() < state.max_pages) {
                const std::uint32_t idx = static_cast<std::uint32_t>(decode_plan.page_table.size());
                pt[idx] = cache.allocate_decode_page(decode_plan.pin_handle, decode_plan);
            }
        };

        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> recent = ids;
        std::vector<std::int32_t> generated;
        const auto t_decode0 = std::chrono::steady_clock::now();

        auto emit_token = [&](std::int32_t token_id) {
            generated.push_back(token_id);
            recent.push_back(token_id);
            if (callbacks.on_token) {
                const std::int32_t one[1] = {token_id};
                const std::string text = meta_tokenizer_->decode(
                    std::span<const std::int32_t>(one, 1), /*skip_special_tokens=*/false);
                callbacks.on_token(text);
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
                return result;
            }
        }

        std::uint32_t pos = static_cast<std::uint32_t>(ids.size());
        bool hit_length = gen_cap > 0 && generated.size() >= gen_cap;
        bool stop_hit = false;
        bool budget_cut = !hit_length && !generated.empty() &&
                          callbacks.should_inject_reasoning_close &&
                          callbacks.should_inject_reasoning_close();

        auto run_decode_step = [&](std::int32_t tok, std::uint32_t step_pos) {
            ensure_decode_pages(step_pos + 1);
            return moe_runner_
                       ? moe_runner_->decode_step(tok, step_pos, state)
                       : runner_->decode_step(tok, step_pos, state);
        };
        auto maybe_inject_close = [&](bool force_pending) {
            if (hit_length || stop_hit || generated.empty() || generated.size() >= gen_cap) {
                return;
            }
            const bool should_inject =
                force_pending ||
                (callbacks.should_inject_reasoning_close &&
                 callbacks.should_inject_reasoning_close());
            if (!should_inject) return;
            const auto close_ids = meta_tokenizer_->encode(
                Traits::kReasoningCloseTag, /*parse_special=*/true);
            auto cands = run_decode_step(generated.back(), pos++);
            for (std::int32_t cid : close_ids) {
                recent.push_back(cid);
                cands = run_decode_step(cid, pos++);
            }
            auto next_res = core::Sampler::sample(cands, params, recent, rng);
            if (next_res.token_id < 0 || next_res.is_stop) {
                stop_hit = true;
                return;
            }
            emit_token(next_res.token_id);
            if (generated.size() >= gen_cap) hit_length = true;
        };

        const bool ran_mtp =
            !budget_cut && !hit_length && runner_ &&
            Traits::run_mtp_decode(
                extra_, *runner_, *prefix_pool_, state, sampling, params,
                static_cast<std::uint32_t>(ids.size()), gen_cap, generated,
                callbacks, result, emit_token, ensure_decode_pages, pos, hit_length,
                budget_cut);
        if (!ran_mtp) {
            if (budget_cut) {
                maybe_inject_close(/*force_pending=*/true);
                budget_cut = false;
            }
            while (!hit_length && !stop_hit && generated.size() < gen_cap) {
                if (callbacks.should_abort && callbacks.should_abort()) {
                    result.stop = StopKind::Aborted;
                    break;
                }
                const auto cands = run_decode_step(generated.back(), pos++);
                auto res = core::Sampler::sample(cands, params, recent, rng);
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
        const std::uint32_t kv_len = ran_mtp ? state.current_seq_len : pos;
        if (result.stop == StopKind::Aborted) {
            // ADR-0007: discard incomplete assistant tail while preserving 100% of prompt Prefix State.
            cache.abort_branch_write(decode_plan.pin_handle, {}, decode_plan, wopts.branch_id,
                                     std::nullopt);
            decode_pin_guard.dismiss();
        } else if (kv_len > ids.size()) {
            std::vector<core::PrefixCheckpointData> cps;
            cps.push_back(prefix_pool_->capture_checkpoint(
                state, core::CheckpointKind::TurnTip, kv_len, wopts.branch_id));
            const auto committed_tokens =
                std::span<const std::int32_t>(recent.data(), kv_len);
            const auto async_cp = cps.back();
            cache.commit_branch_write(decode_plan.pin_handle, committed_tokens, decode_plan,
                                      wopts.branch_id, std::move(cps));
            decode_pin_guard.dismiss();
            prefix_pool_->maybe_enqueue_async_write_behind(
                committed_tokens, decode_plan.page_table, &async_cp,
                /*is_branch_tip=*/true, kv_len - static_cast<std::uint32_t>(ids.size()));
        }
        result.timings.predicted_n = static_cast<std::int64_t>(generated.size());
        result.timings.predicted_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_decode0)
                .count();
        return result;
    }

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
        if (prefix_store_) {
            const auto ps = prefix_store_->stats();
            st.prefix_store_bytes = ps.total_disk_bytes;
            st.prefix_store_segments = ps.segment_count;
            st.prefix_store_sync_flushes = ps.sync_flushes;
            st.prefix_store_async_enqueued = ps.async_enqueued;
            st.prefix_store_async_completed = ps.async_completed;
            st.prefix_store_async_dropped = ps.async_dropped;
            st.prefix_store_async_rejected = ps.async_rejected;
        }
        return st;
    }

    std::string architecture(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_arch_;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!prefix_pool_) return 0;
        return prefix_pool_->flush_to_prefix_store();
    }

    void unload() override {
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        extra_.unload();
        runner_.reset();
        moe_runner_.reset();
        if (moe_pool_) {
            moe_pool_->unload();
            moe_pool_.reset();
        }
        if (pool_) {
            pool_->unload();
            pool_.reset();
        }
        prefix_store_.reset();
        loaded_id_.clear();
        loaded_path_.clear();
        pool_pages_ = 0;
        {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            meta_loaded_ = false;
            meta_path_.clear();
            meta_arch_.clear();
            meta_context_ = 262144;
            meta_is_moe_ = false;
            meta_kv_bytes_per_page_ = 0;
            meta_weights_bytes_ = 0;
            meta_chat_template_.clear();
            meta_tokenizer_.reset();
        }
        // libmalloc's unpurgeable large cache is disabled for `serve` at
        // startup (see maybe_reexec_without_large_cache in main.cpp); this
        // still releases whatever free pages the allocator will give back.
        (void)malloc_zone_pressure_relief(nullptr, 0);
    }

private:
    using Config = typename Traits::Config;
    using DenseRunner = typename Traits::DenseRunner;
    using DenseRunnerOptions = typename Traits::DenseRunnerOptions;
    using MoeRunner = typename Traits::MoeRunner;
    using MoeRunnerOptions = typename Traits::MoeRunnerOptions;
    using PrefixPool = typename Traits::PrefixPool;
    using Tokenizer = typename Traits::Tokenizer;

    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        const auto pack = weights::WeightPack::open(entry.path);
        meta_arch_ = pack.architecture();
        const std::string ctx_key = Traits::context_key(meta_arch_);
        meta_context_ = pack.has_kv(ctx_key) ? pack.get_u32(ctx_key) : 262144u;
        const auto model_cfg = Config::from_weight_pack(pack);
        meta_is_moe_ = Traits::is_moe_arch(meta_arch_, model_cfg);
        meta_kv_bytes_per_page_ = Traits::kv_bytes_per_page(model_cfg);
        meta_weights_bytes_ = 0;
        for (const auto& t : pack.dense_tensors()) {
            meta_weights_bytes_ =
                ((meta_weights_bytes_ + 31ULL) / 32ULL) * 32ULL + t.byte_size;
        }
        // Conservative runner-scratch estimate for pre-load context checks
        // (dense RAM-Resident runners reserve a ~0.5-0.7 GiB activation heap).
        // MoE runners reserve scratch from the MoE budget, not the ledger path
        // we subtract from here, so keep this at 0 for MoE.
        meta_runner_scratch_estimate_bytes_ = 0;
        if (!meta_is_moe_) {
            // Dense runner scratch scales roughly with d_model*vocab and chunk.
            // Use a conservative fixed 768 MiB estimate (covers Qwen3.5-4B and
            // Gemma-4-12b at 2048 chunk). Over-estimating is safe (stricter).
            meta_runner_scratch_estimate_bytes_ = 768ULL * 1024ULL * 1024ULL;
        }
        meta_draft_weights_bytes_ = 0;
        if (!entry.draft_model.empty()) {
            try {
                const auto draft = weights::WeightPack::open(entry.draft_model);
                for (const auto& t : draft.dense_tensors()) {
                    meta_draft_weights_bytes_ =
                        ((meta_draft_weights_bytes_ + 31ULL) / 32ULL) * 32ULL + t.byte_size;
                }
            } catch (...) {
                // If draft can't be read, leave at 0; actual load will fail loudly.
            }
        }
        meta_chat_template_ = pack.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_ = Tokenizer::from_weight_pack(pack);
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    const Config& active_config() const {
        return moe_runner_ ? moe_cfg_ : runner_->config();
    }

    std::uint32_t moe_prefix_page_cap() const {
        if (!moe_pool_) return UINT32_MAX;
        const std::uint64_t per_page = Traits::kv_bytes_per_page(moe_cfg_);
        if (per_page == 0) return UINT32_MAX;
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

    core::PrefixStoreConfig make_prefix_store_config() const {
        core::PrefixStoreConfig ps_cfg;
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

    void ensure_loaded(const ModelEntry& entry, const std::function<void()>& on_keepalive,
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
        ensure_metadata(entry);
        if (!Traits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Traits::kUnsupportedMsg);
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        const auto pack = weights::WeightPack::open(entry.path);
        const auto model_cfg = Config::from_weight_pack(pack);
        const auto ps_cfg = make_prefix_store_config();

        if (Traits::is_moe_arch(meta_arch_, model_cfg)) {
            moe_cfg_ = model_cfg;
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_));
            MoeRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
            moe_runner_ = std::make_unique<MoeRunner>(*moe_pool_, moe_cfg_, &ledger_, ropts);
            if (desired_chunk_tokens_ != core::kDefaultPrefillChunkTokens) {
                moe_runner_->set_max_chunk_tokens(desired_chunk_tokens_);
            }
            prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
            prefix_store_->set_expert_streaming_busy_hook(
                [this]() { return moe_pool_ && moe_pool_->streamer().busy(); });
            loaded_path_ = canonical;
            loaded_id_ = entry.id;
            create_prefix_pool(64);
            swap_ms_out = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
            return;
        }

        const auto gguf = weights::GgufFile::open(entry.path);
        pool_ = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(gguf, ledger_, /*scratch_bytes=*/0));
        DenseRunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        // Always allocate scratch at the 2048 ceiling so a memory-pressure
        // step-down can later be restored; apply the desired chunk after.
        ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
        runner_ = std::make_unique<DenseRunner>(gguf, *pool_, ropts, &ledger_);
        if (desired_chunk_tokens_ != core::kDefaultPrefillChunkTokens) {
            runner_->prefill_runner().set_max_chunk_tokens(desired_chunk_tokens_);
        }
        Traits::load_extra(cfg_, entry, ledger_, *pool_, *runner_, extra_);

        prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
        swap_ms_out = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    }

    void create_prefix_pool(std::uint32_t pages) {
        if (moe_pool_) {
            pages = std::min(pages, moe_prefix_page_cap());
        }
        prefix_pool_ = std::make_unique<PrefixPool>(
            active_config(), ledger_, pages, prefix_state_ram_cap_bytes(),
            metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(loaded_path_));
        }
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap) {
        std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        if (moe_pool_) {
            needed = std::min(needed, moe_prefix_page_cap());
        }
        if (prefix_pool_ && pool_pages_ >= needed) return;
        if (prefix_pool_) {
            // Grow in-place without destroying live cached branches mid-session.
            if (prefix_pool_->grow(needed)) {
                pool_pages_ = prefix_pool_->max_pool_pages();
            }
            return;
        }
        create_prefix_pool(needed);
    }

    RealEngineConfig cfg_;
    core::MemoryLedger ledger_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 262144;
    bool meta_is_moe_ = false;
    std::uint64_t meta_kv_bytes_per_page_ = 0;
    std::uint64_t meta_weights_bytes_ = 0;
    std::uint64_t meta_runner_scratch_estimate_bytes_ = 0;
    std::uint64_t meta_draft_weights_bytes_ = 0;
    std::string meta_chat_template_;
    std::optional<Tokenizer> meta_tokenizer_;

    std::unique_ptr<core::RamResidentModelPool> pool_;
    std::unique_ptr<DenseRunner> runner_;
    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<MoeRunner> moe_runner_;
    Config moe_cfg_{};
    typename Traits::ExtraState extra_;
    std::unique_ptr<PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t desired_chunk_tokens_ = 2048;
    std::uint32_t pool_pages_ = 0;
    std::uint32_t last_prompt_token_count_ = 0;
};

using Qwen35Engine = FamilyEngine<Qwen35Traits>;
using Gemma4Engine = FamilyEngine<Gemma4Traits>;

// qwen4exp engine over the Metal Expert-Streamed runner (#82/#83/#86). It owns
// the Expert-Streamed pool, the bounded PLE stream and the runner's Prefix State
// pool (KV Pages + SSM/PLE checkpoints), so the GenerationEngine seam is
// implemented directly while the family facts (end-turn token, reasoning close
// tag, context key) stay in Qwen4ExpTraits. The CPU tracer stays available as a
// reference/parity oracle; it is no longer the served path.
class Qwen4ExpEngine final : public GenerationEngine {
public:
    explicit Qwen4ExpEngine(RealEngineConfig cfg)
        : cfg_(std::move(cfg)), ledger_(cfg_.max_memory_gib) {}

    ~Qwen4ExpEngine() override { unload(); }

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        ensure_metadata(entry);
        if (runner_) {
            // The runner owns a fixed Prefix State pool; a sequence can never
            // address more KV Pages than that pool holds.
            const auto& pool = runner_->prefix_pool();
            return std::min(meta_context_,
                            pool.max_pool_pages() * pool.kv_pages().page_tokens);
        }
        // Pre-load estimate: half the Prefix State cap is what ensure_loaded
        // gives to KV Pages (the other half is checkpoint headroom), so this
        // matches the pool the runner will actually own.
        const std::uint64_t kv_budget =
            std::min(core::kExpertStreamedPrefixCapBytes, ledger_.ceiling_bytes()) / 2;
        return core::compute_effective_max_context_tokens(
            meta_context_, kv_budget, meta_kv_bytes_per_page_,
            core::kDefaultKvPageTokens);
    }

    std::uint32_t prompt_token_count(const ModelEntry& entry,
                                     std::string_view rendered_prompt) override {
        ensure_metadata(entry);
        if (!meta_tokenizer_) return static_cast<std::uint32_t>(rendered_prompt.size() / 4 + 1);
        return static_cast<std::uint32_t>(
            meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true).size());
    }

    std::string chat_template(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_chat_template_;
    }

    std::vector<std::int32_t> tokenize_prompt(const ModelEntry& entry,
                                              std::string_view rendered_prompt) override {
        ensure_metadata(entry);
        if (!meta_tokenizer_) return {};
        return meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
    }

    void load_model(const ModelEntry& entry, const std::function<void()>& on_keepalive) override {
        double swap_ms = 0.0;
        ensure_loaded(entry, on_keepalive, swap_ms);
    }

    GenerationResult generate(const ModelEntry& entry, std::string_view rendered_prompt,
                              const ResolvedSampling& sampling, std::uint32_t max_tokens,
                              std::uint64_t seed, const GenerationCallbacks& callbacks) override {
        GenerationResult result;
        double swap_ms = 0.0;
        ensure_loaded(entry, callbacks.on_keepalive, swap_ms);
        result.swapped = swap_ms > 0.0;
        result.timings.swap_ms = swap_ms;
        ensure_metadata(entry);

        auto ids = !callbacks.pretokenized_prompt.empty()
                       ? std::vector<std::int32_t>(callbacks.pretokenized_prompt.begin(),
                                                  callbacks.pretokenized_prompt.end())
                       : meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
        if (ids.empty()) {
            ids.push_back(meta_tokenizer_->bos_token_id() >= 0
                              ? meta_tokenizer_->bos_token_id()
                              : 0);
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        const std::uint32_t effective_max = max_context_tokens(entry);
        const std::uint32_t room = effective_max > ids.size()
                                      ? effective_max - static_cast<std::uint32_t>(ids.size())
                                      : 0;
        const std::uint32_t gen_cap = std::min(max_tokens, room);

        core::SamplingParams params;
        params.temperature = sampling.temperature;
        params.top_p = sampling.top_p;
        params.top_k = sampling.top_k;
        params.min_p = sampling.min_p;
        if (meta_cfg_.eos_token_id >= 0) {
            params.stop_tokens.push_back(meta_cfg_.eos_token_id);
        }
        if (const std::int32_t end_turn =
                meta_tokenizer_->token_to_id(Qwen4ExpTraits::kEndTurnToken);
            end_turn >= 0) {
            params.stop_tokens.push_back(end_turn);
        }

        const std::uint32_t seq_cap =
            std::max<std::uint32_t>(1, static_cast<std::uint32_t>(ids.size()) + gen_cap);
        auto state = runner_->create_state(seq_cap, metal::KvQuantType::Q8_0);
        const auto t_prefill0 = std::chrono::steady_clock::now();
        // Prefill in the coordinator's current chunk size so a memory-pressure
        // step-down (2048 -> 1024 -> 512) actually shrinks the working set and
        // an abort is observed between chunks, not only between decode tokens.
        core::Qwen4ExpWarmOptions wopts;
        wopts.branch_id = next_branch_++;
        wopts.chunk_tokens = desired_chunk_tokens_ > 0 ? desired_chunk_tokens_ : 2048u;
        wopts.should_abort = callbacks.should_abort;
        // Commit a TurnTip checkpoint at the prompt tip so begin_decode can pin
        // the branch; the decode finish captures the new tip after generation.
        wopts.capture_turn_tip = true;
        if (const std::size_t sys_end = system_tools_prefix_end(
                rendered_prompt, Qwen4ExpTraits::kSystemMarker,
                Qwen4ExpTraits::kUserMarker);
            sys_end > 0) {
            const auto prefix_ids = meta_tokenizer_->encode(
                rendered_prompt.substr(0, sys_end), /*parse_special=*/true);
            wopts.system_prefix_len = system_prefix_token_len(
                rendered_prompt, Qwen4ExpTraits::kSystemMarker,
                Qwen4ExpTraits::kUserMarker, ids, prefix_ids);
        }
        core::Qwen4ExpWarmResult warm;
        auto logits = runner_->eval_logits_f32_warm(ids, state, wopts, &warm);
        const auto t_prefill1 = std::chrono::steady_clock::now();
        result.timings.prompt_ms =
            std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        result.timings.cache_n = warm.cache_n;
        result.timings.prompt_n =
            warm.aborted ? static_cast<std::int64_t>(warm.prompt_n)
                         : static_cast<std::int64_t>(ids.size()) -
                               static_cast<std::int64_t>(warm.cache_n);
        result.timings.prefix_restore_ms = warm.prefix_restore_ms;
        if (warm.aborted || (callbacks.should_abort && callbacks.should_abort())) {
            result.stop = StopKind::Aborted;
            return result;
        }

        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> recent = ids;
        std::vector<std::int32_t> generated;
        auto emit_token = [&](std::int32_t token_id) {
            generated.push_back(token_id);
            recent.push_back(token_id);
            if (callbacks.on_token) {
                const std::int32_t one[1] = {token_id};
                callbacks.on_token(meta_tokenizer_->decode(
                    std::span<const std::int32_t>(one, 1), /*skip_special_tokens=*/false));
            }
        };

        if (gen_cap > 0) {
            auto first = sample_from_full_logits(logits, params, recent, rng);
            if (first.token_id >= 0 && !first.is_stop) {
                emit_token(first.token_id);
            } else {
                result.timings.predicted_n = 0;
                return result;
            }
        }

        bool hit_length = gen_cap > 0 && generated.size() >= gen_cap;
        bool stop_hit = false;
        bool decode_started = false;

        // The runner owns the decode continuation: it pins the committed
        // branch, grows the page table at each 256-token boundary, and commits
        // a TurnTip checkpoint (or an AbortBoundary one) when the turn ends.
        auto ensure_decode = [&]() {
            if (!decode_started) {
                runner_->begin_decode(state, wopts.branch_id);
                decode_started = true;
            }
        };
        auto run_step = [&](std::int32_t tok) {
            ensure_decode();
            return runner_->decode_step(tok, state);
        };
        auto maybe_inject_close = [&](bool force_pending) {
            if (hit_length || stop_hit || generated.empty() || generated.size() >= gen_cap) {
                return;
            }
            const bool should_inject =
                force_pending ||
                (callbacks.should_inject_reasoning_close &&
                 callbacks.should_inject_reasoning_close());
            if (!should_inject) return;
            const auto close_ids = meta_tokenizer_->encode(
                Qwen4ExpTraits::kReasoningCloseTag, /*parse_special=*/true);
            auto cands = run_step(generated.back());
            for (std::int32_t cid : close_ids) {
                recent.push_back(cid);
                cands = run_step(cid);
            }
            auto next_res = sample_from_full_logits(cands, params, recent, rng);
            if (next_res.token_id < 0 || next_res.is_stop) {
                stop_hit = true;
                return;
            }
            emit_token(next_res.token_id);
            if (generated.size() >= gen_cap) hit_length = true;
        };

        const auto t_decode0 = std::chrono::steady_clock::now();
        if (!hit_length && !generated.empty() && callbacks.should_inject_reasoning_close &&
            callbacks.should_inject_reasoning_close()) {
            maybe_inject_close(/*force_pending=*/true);
        }
        while (!hit_length && !stop_hit && generated.size() < gen_cap) {
            if (callbacks.should_abort && callbacks.should_abort()) {
                result.stop = StopKind::Aborted;
                break;
            }
            const auto cands = run_step(generated.back());
            auto res = sample_from_full_logits(cands, params, recent, rng);
            if (res.token_id < 0 || res.is_stop) break;
            emit_token(res.token_id);
            if (generated.size() >= gen_cap) {
                hit_length = true;
                break;
            }
            maybe_inject_close(/*force_pending=*/false);
        }
        if (hit_length && generated.size() >= gen_cap) {
            result.stop = StopKind::Length;
        }
        if (decode_started) {
            if (result.stop == StopKind::Aborted) {
                runner_->abort_decode(state); // preserves completed KV Pages
            } else {
                runner_->finish_decode(state, core::CheckpointKind::TurnTip);
            }
        }
        result.timings.predicted_n = static_cast<std::int64_t>(generated.size());
        result.timings.predicted_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_decode0)
                .count();
        return result;
    }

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
            // The indexer's gather-attention kernel reads F16 KV Pages, so the
            // served Q8_0 path reports it as unavailable instead of silently
            // running dense.
            st.has_sparse_indexer = true;
            st.sparse_indexer_enabled = runner_->sparse_indexer_supported();
            if (!st.sparse_indexer_enabled) {
                st.sparse_indexer_reason =
                    runner_->kv_type() == metal::KvQuantType::Q8_0
                        ? "Q8_0 KV Pages: sparse gather attention requires F16"
                        : "model has no sparse indexer geometry";
            }
        }
        if (prefix_store_) {
            const auto ps = prefix_store_->stats();
            st.prefix_store_bytes = ps.total_disk_bytes;
            st.prefix_store_segments = ps.segment_count;
            st.prefix_store_sync_flushes = ps.sync_flushes;
        }
        return st;
    }

    // Every byte this engine holds is accounted to the Memory Ledger, so the
    // coordinator's synchronous-unload check sees the PLE cache too (it is 0
    // only once the cache has been released).
    std::uint64_t resident_model_bytes() const override {
        return ledger_.reserved_bytes();
    }

    std::string architecture(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_arch_;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!runner_) return 0;
        return runner_->prefix_pool().flush_to_prefix_store();
    }
    std::size_t shed_cold_prefix_state() override {
        if (!runner_) return 0;
        auto& pool = runner_->prefix_pool();
        const std::size_t flushed = pool.flush_to_prefix_store();
        pool.cache().clear(); // cold Prefix State shed after flushing
        return flushed;
    }
    bool trim_expert_cache(std::size_t bytes) override {
        bool trimmed = false;
        // Pressure ladder step 2: release expert slots and PLE blocks before
        // stepping the prefill chunk down.
        if (moe_pool_) trimmed = moe_pool_->trim_expert_cache(bytes) || trimmed;
        if (ple_cache_ && ple_cache_->trim(bytes) > 0) trimmed = true;
        return GenerationEngine::trim_expert_cache(bytes) || trimmed;
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        desired_chunk_tokens_ = tokens;
    }
    std::uint32_t prefill_chunk_tokens() const override { return desired_chunk_tokens_; }

    void unload() override {
        // The runner owns the Prefix State pool: destroying it flushes to the
        // attached Prefix Store and releases its ledger reservation. Release
        // the runner before the store it points at.
        runner_.reset();
        prefix_store_.reset();
        if (moe_pool_) {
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
        std::lock_guard<std::mutex> lock(meta_mutex_);
        meta_loaded_ = false;
        meta_path_.clear();
        meta_arch_.clear();
        meta_context_ = 1048576;
        meta_kv_bytes_per_page_ = 0;
        meta_chat_template_.clear();
        meta_tokenizer_.reset();
    }

private:
    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        const auto pack = weights::WeightPack::open(entry.path);
        meta_arch_ = pack.architecture();
        if (!Qwen4ExpTraits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Qwen4ExpTraits::kUnsupportedMsg);
        }
        const std::string ctx_key = Qwen4ExpTraits::context_key(meta_arch_);
        meta_context_ = pack.has_kv(ctx_key) ? pack.get_u32(ctx_key) : 1048576u;
        meta_cfg_ = core::Qwen4ExpConfig::from_weight_pack(pack);
        try {
            meta_kv_bytes_per_page_ = meta_cfg_.kv_bytes_per_page();
        } catch (const std::exception&) {
            // Tiny synthetic configs may have a head width the paged KV
            // layout does not accept; context is then bounded by the model
            // metadata only.
            meta_kv_bytes_per_page_ = 0;
        }
        meta_chat_template_ = pack.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_.emplace(Qwen4ExpTraits::Tokenizer::from_weight_pack(pack));
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    void ensure_loaded(const ModelEntry& entry, const std::function<void()>& on_keepalive,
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
        ensure_metadata(entry);
        if (!Qwen4ExpTraits::supports_arch(meta_arch_)) {
            throw std::runtime_error(Qwen4ExpTraits::kUnsupportedMsg);
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const auto pack = weights::WeightPack::open(entry.path);
            const auto model_cfg = core::Qwen4ExpConfig::from_weight_pack(pack);

            core::ExpertStreamedLoadOptions lopts;
            // The PLE table is the second NVMe stream: it must never be pinned
            // in the dense pool, or the ~11 GiB table would blow the ledger.
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_, lopts));

            core::Qwen4ExpMetalRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
            ropts.kv_type = metal::KvQuantType::Q8_0;
            // ADR-0006 partition: split the fixed Prefix State cap between KV
            // Pages and opaque SSM/PLE checkpoints, and never size the pool
            // past the model's declared context.
            const std::uint64_t kv_page_bytes = model_cfg.kv_bytes_per_page();
            const std::uint64_t prefix_cap = moe_pool_->budget().prefix_state_cap_bytes;
            const std::uint64_t kv_budget = prefix_cap / 2;
            std::uint32_t pages = 64;
            if (kv_page_bytes > 0) {
                pages = static_cast<std::uint32_t>(
                    std::max<std::uint64_t>(1, kv_budget / kv_page_bytes));
            }
            const std::uint32_t context_pages =
                (meta_context_ + core::kDefaultKvPageTokens - 1u) /
                core::kDefaultKvPageTokens;
            pages = std::max<std::uint32_t>(1, std::min(pages, context_pages));
            ropts.prefix_pool_pages = pages;
            // The cache cap covers KV page references plus opaque
            // checkpoints; the KV pool itself reserved only half above, so
            // the two together stay within the ADR-0006 Prefix State cap.
            ropts.prefix_max_ram_bytes = prefix_cap;
            runner_ = std::make_unique<core::Qwen4ExpMetalRunner>(*moe_pool_, &ledger_, ropts);

            open_ple_cache(entry.path);
            if (ple_cache_) runner_->attach_ple_cache(ple_cache_.get());

            if (!cfg_.prefix_store_dir.empty()) {
                core::PrefixStoreConfig ps_cfg;
                ps_cfg.store_dir = cfg_.prefix_store_dir;
                ps_cfg.max_bytes = static_cast<std::uint64_t>(
                    cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
                prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
                runner_->prefix_pool().attach_prefix_store(
                    prefix_store_.get(),
                    core::PrefixStore::compute_model_fingerprint(entry.path));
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

    RealEngineConfig cfg_;
    core::MemoryLedger ledger_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 1048576;
    std::uint64_t meta_kv_bytes_per_page_ = 0;
    core::Qwen4ExpConfig meta_cfg_{};
    std::string meta_chat_template_;
    std::optional<core::Qwen35Tokenizer> meta_tokenizer_;

    // Bounded NVMe PLE stream owned by this engine. It is attached to the
    // runner as the gather source, is the accounted resident region the
    // memory-pressure ladder trims and /status reports, and unload releases it
    // (its ledger reservation) before returning.
    void open_ple_cache(const std::filesystem::path& path) {
        ple_cache_.reset();
        ple_backing_.clear();
        const auto pack = weights::WeightPack::open(path);

        core::PleTableLayout layout;
        layout.table_rows = 0;
        if (const auto* ple = pack.find_ple("per_layer_token_embd.weight")) {
            if (ple->n_dims >= 2 && ple->dims[1] > 0 && ple->payload_size > 0) {
                layout.path = pack.shard_path(ple->shard);
                layout.file_offset = ple->file_offset;
                layout.table_rows = ple->dims[1];
                layout.row_bytes = ple->payload_size / ple->dims[1];
            }
        } else if (const auto* dense = pack.find_dense_tensor("per_layer_token_embd.weight")) {
            if (dense->n_dims >= 2 && dense->dims[1] > 0 && dense->byte_size > 0) {
                layout.path = pack.shard_path(dense->shard);
                layout.file_offset = dense->file_offset;
                layout.table_rows = dense->dims[1];
                layout.row_bytes = dense->byte_size / dense->dims[1];
            }
        }
        if (layout.table_rows == 0 || layout.row_bytes == 0 || layout.path.empty()) {
            return; // no PLE table in this model: /status renders ple_cache: null
        }
        // One slot is a fixed row block (~144 KiB on the real IQ4_NL table), so
        // a miss is one pread.
        layout.rows_per_block = std::max<std::uint64_t>(
            1, kPleSlotTargetBytes / layout.row_bytes);
        const std::uint64_t slot_bytes = layout.slot_bytes();
        std::uint64_t capacity = kPleCacheBytes;
        if (layout.block_count() < capacity / slot_bytes) {
            capacity = layout.block_count() * slot_bytes;
        }
        capacity = std::max(capacity, slot_bytes);
        ple_backing_.assign(static_cast<std::size_t>(capacity), 0);
        ple_cache_ = std::make_unique<core::PleTableCache>(
            layout, ple_backing_.data(), capacity, ledger_);
    }

    static constexpr std::uint64_t kPleSlotTargetBytes = 144ULL * 1024;
    static constexpr std::uint64_t kPleCacheBytes = 128ULL * 1024 * 1024;

    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<core::Qwen4ExpMetalRunner> runner_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::uint64_t next_branch_ = 1;
    std::vector<std::uint8_t> ple_backing_;
    std::unique_ptr<core::PleTableCache> ple_cache_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t desired_chunk_tokens_ = 2048;
};

class UnifiedEngine final : public GenerationEngine {
public:
    explicit UnifiedEngine(RealEngineConfig cfg) : cfg_(std::move(cfg)) {}

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        return pick(entry)->max_context_tokens(entry);
    }
    std::uint32_t prompt_token_count(const ModelEntry& entry,
                                     std::string_view rendered_prompt) override {
        return pick(entry)->prompt_token_count(entry, rendered_prompt);
    }
    std::string chat_template(const ModelEntry& entry) override {
        return pick(entry)->chat_template(entry);
    }
    std::vector<std::int32_t> tokenize_prompt(const ModelEntry& entry,
                                              std::string_view rendered_prompt) override {
        return pick(entry)->tokenize_prompt(entry, rendered_prompt);
    }
    GenerationResult generate(const ModelEntry& entry, std::string_view rendered_prompt,
                              const ResolvedSampling& sampling, std::uint32_t max_tokens,
                              std::uint64_t seed, const GenerationCallbacks& callbacks) override {
        return pick(entry)->generate(entry, rendered_prompt, sampling, max_tokens, seed, callbacks);
    }
    EngineStatus status() const override {
        if (gemma_ && gemma_->status().loaded) return gemma_->status();
        if (qwen4_ && qwen4_->status().loaded) return qwen4_->status();
        if (qwen_ && qwen_->status().loaded) return qwen_->status();
        return engine().status();
    }
    void load_model(const ModelEntry& entry, const std::function<void()>& on_keepalive) override {
        GenerationEngine* picked = pick(entry);
        // Zero-overlap: every other family's resident weights are released
        // before the incoming family loads.
        if (picked != qwen_.get() && qwen_) qwen_->unload();
        if (picked != gemma_.get() && gemma_) gemma_->unload();
        if (picked != qwen4_.get() && qwen4_) qwen4_->unload();
        if (desired_chunk_tokens_ != 2048) picked->set_prefill_chunk_tokens(desired_chunk_tokens_);
        picked->load_model(entry, on_keepalive);
    }
    std::uint64_t resident_model_bytes() const override {
        std::uint64_t n = 0;
        if (qwen_) n += qwen_->resident_model_bytes();
        if (gemma_) n += gemma_->resident_model_bytes();
        if (qwen4_) n += qwen4_->resident_model_bytes();
        return n;
    }
    std::size_t shed_cold_prefix_state() override {
        std::size_t n = 0;
        if (qwen_) n += qwen_->shed_cold_prefix_state();
        if (gemma_) n += gemma_->shed_cold_prefix_state();
        if (qwen4_) n += qwen4_->shed_cold_prefix_state();
        return n;
    }
    bool trim_expert_cache(std::size_t bytes) override {
        bool trimmed = false;
        if (qwen_) trimmed = qwen_->trim_expert_cache(bytes) || trimmed;
        if (gemma_) trimmed = gemma_->trim_expert_cache(bytes) || trimmed;
        if (qwen4_) trimmed = qwen4_->trim_expert_cache(bytes) || trimmed;
        return trimmed;
    }
    void set_expert_cache_trim_callback(std::function<bool(std::size_t)> callback) override {
        trim_callback_ = callback;
        if (qwen_) qwen_->set_expert_cache_trim_callback(callback);
        if (gemma_) gemma_->set_expert_cache_trim_callback(callback);
        if (qwen4_) qwen4_->set_expert_cache_trim_callback(callback);
    }
    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        desired_chunk_tokens_ = tokens;
        if (qwen_) qwen_->set_prefill_chunk_tokens(tokens);
        if (gemma_) gemma_->set_prefill_chunk_tokens(tokens);
        if (qwen4_) qwen4_->set_prefill_chunk_tokens(tokens);
    }
    std::uint32_t prefill_chunk_tokens() const override {
        if (gemma_ && gemma_->status().loaded) return gemma_->prefill_chunk_tokens();
        if (qwen4_ && qwen4_->status().loaded) return qwen4_->prefill_chunk_tokens();
        if (qwen_ && qwen_->status().loaded) return qwen_->prefill_chunk_tokens();
        if (gemma_) return gemma_->prefill_chunk_tokens();
        if (qwen4_) return qwen4_->prefill_chunk_tokens();
        if (qwen_) return qwen_->prefill_chunk_tokens();
        return desired_chunk_tokens_;
    }
    std::string architecture(const ModelEntry& entry) override {
        return pick(entry)->architecture(entry);
    }
    std::size_t flush_prefix_state_on_shutdown() override {
        std::size_t n = 0;
        if (qwen_) n += qwen_->flush_prefix_state_on_shutdown();
        if (gemma_) n += gemma_->flush_prefix_state_on_shutdown();
        if (qwen4_) n += qwen4_->flush_prefix_state_on_shutdown();
        return n;
    }
    void unload() override {
        if (qwen_) qwen_->unload();
        if (gemma_) gemma_->unload();
        if (qwen4_) qwen4_->unload();
    }

private:
    std::string peek_architecture(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(arch_mutex_);
        const auto it = arch_cache_.find(canonical);
        if (it != arch_cache_.end()) return it->second;
        std::string arch;
        try {
            arch = weights::WeightPack::open(entry.path).architecture();
        } catch (...) {
            try {
                arch = weights::GgufFile::open(entry.path).architecture();
            } catch (...) {
                arch.clear();
            }
        }
        arch_cache_.emplace(canonical, arch);
        return arch;
    }
    GenerationEngine& engine() const {
        if (!qwen_) {
            qwen_ = std::make_unique<Qwen35Engine>(cfg_);
            if (trim_callback_) qwen_->set_expert_cache_trim_callback(trim_callback_);
            if (desired_chunk_tokens_ != 2048) {
                qwen_->set_prefill_chunk_tokens(desired_chunk_tokens_);
            }
        }
        return *qwen_;
    }
    GenerationEngine* pick(const ModelEntry& entry) {
        const std::string arch = peek_architecture(entry);
        if (arch == "gemma4") {
            if (!gemma_) {
                gemma_ = std::make_unique<Gemma4Engine>(cfg_);
                if (trim_callback_) gemma_->set_expert_cache_trim_callback(trim_callback_);
                if (desired_chunk_tokens_ != 2048) {
                    gemma_->set_prefill_chunk_tokens(desired_chunk_tokens_);
                }
            }
            return gemma_.get();
        }
        if (arch == "qwen4exp") {
            if (!qwen4_) {
                qwen4_ = std::make_unique<Qwen4ExpEngine>(cfg_);
                if (trim_callback_) qwen4_->set_expert_cache_trim_callback(trim_callback_);
                if (desired_chunk_tokens_ != 2048) {
                    qwen4_->set_prefill_chunk_tokens(desired_chunk_tokens_);
                }
            }
            return qwen4_.get();
        }
        return &engine();
    }

    RealEngineConfig cfg_;
    mutable std::unique_ptr<GenerationEngine> qwen_;
    mutable std::unique_ptr<GenerationEngine> gemma_;
    mutable std::unique_ptr<GenerationEngine> qwen4_;
    mutable std::mutex arch_mutex_;
    mutable std::map<std::string, std::string> arch_cache_;
    std::uint32_t desired_chunk_tokens_ = 2048;
    std::function<bool(std::size_t)> trim_callback_;
};

} // namespace

std::unique_ptr<GenerationEngine> make_unified_engine(RealEngineConfig cfg) {
    return std::make_unique<UnifiedEngine>(std::move(cfg));
}

} // namespace m1infer::server

