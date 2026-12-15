#include <m1infer/server/generation_engine.hpp>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <malloc/malloc.h>

#include <algorithm>
#include <map>
#include <chrono>
#include <mutex>
#include <random>
#include <stdexcept>

namespace m1infer::server {
namespace {

class Qwen35Engine final : public GenerationEngine {
public:
    explicit Qwen35Engine(RealEngineConfig cfg)
        : cfg_(std::move(cfg)), ledger_(cfg_.max_memory_gib) {}

    ~Qwen35Engine() override {
        unload();
    }

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_context_;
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
        ensure_loaded(entry, on_keepalive);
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

    // Memory-pressure ladder step 2 (ADR-0006): 256 MiB-step Expert Cache
    // trim wired into the coordinator callback seam.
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
        const bool already_loaded =
            (runner_ || moe_runner_) && loaded_path_ == entry.canonical_path();
        const auto t_load0 = std::chrono::steady_clock::now();
        ensure_loaded(entry, callbacks.on_keepalive);
        const double swap_ms =
            already_loaded
                ? 0.0
                : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                            t_load0)
                      .count();
        result.swapped = swap_ms > 0.0;
        result.timings.swap_ms = swap_ms;

        ensure_metadata(entry);
        if (meta_arch_ != "qwen35" && meta_arch_ != "qwen35moe") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (qwen35/qwen35moe runners supported in v1)");
        }
        // Pause Prefix Store async write-behind while expert streaming runs.
        struct StreamingBusyGuard {
            core::PrefixStore* store = nullptr;
            ~StreamingBusyGuard() {
                if (store != nullptr) store->set_expert_streaming_busy(false);
            }
        } busy_guard;
        if (moe_runner_ && prefix_store_) {
            prefix_store_->set_expert_streaming_busy(true);
            busy_guard.store = prefix_store_.get();
        }
        auto ids = meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
        if (ids.empty()) {
            ids.push_back(meta_tokenizer_->bos_token_id() >= 0 ? meta_tokenizer_->bos_token_id() : 0);
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        const std::uint32_t room = meta_context_ > ids.size()
                                       ? meta_context_ - static_cast<std::uint32_t>(ids.size())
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
        if (const std::int32_t im_end = meta_tokenizer_->token_to_id("<|im_end|>"); im_end >= 0) {
            params.stop_tokens.push_back(im_end);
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
                rendered_prompt, "<|im_start|>system", "<|im_start|>user");
            sys_end > 0) {
            const auto prefix_ids = meta_tokenizer_->encode(
                rendered_prompt.substr(0, sys_end), /*parse_special=*/true);
            wopts.system_prefix_len = system_prefix_token_len(
                rendered_prompt, "<|im_start|>system", "<|im_start|>user", ids, prefix_ids);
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
        result.timings.prompt_ms = wres.prompt_ms > 0.0
                                       ? wres.prompt_ms
                                       : std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        result.timings.cache_n = wres.cache_n;
        // On abort, only wres.prompt_n tokens actually ran (up to the chunk
        // boundary); the un-evaluated remainder was discarded.
        result.timings.prompt_n = wres.aborted
                                      ? static_cast<std::int64_t>(wres.prompt_n)
                                      : static_cast<std::int64_t>(ids.size()) -
                                            static_cast<std::int64_t>(wres.cache_n);
        result.timings.prefix_restore_ms = wres.prefix_restore_ms;
        last_prompt_token_count_ = static_cast<std::uint32_t>(ids.size());

        if (wres.aborted || (callbacks.should_abort && callbacks.should_abort())) {
            result.stop = StopKind::Aborted;
            return result;
        }

        {
            auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
            const std::uint32_t used_pages =
                (static_cast<std::uint32_t>(ids.size()) + 255u) / 256u;
            for (std::uint32_t p = used_pages; p < state.max_pages; ++p) {
                pt[p] = prefix_pool_->max_pool_pages() - 1u;
            }
        }

        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> recent = ids;
        std::vector<std::int32_t> generated;
        const auto t_decode0 = std::chrono::steady_clock::now();

        auto sample_from = [&](const std::vector<float>& full_logits) {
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
        };
        auto emit_token = [&](std::int32_t token_id) {
            generated.push_back(token_id);
            recent.push_back(token_id);
            if (callbacks.on_token) {
                const std::int32_t one[1] = {token_id};
                const std::string text =
                    meta_tokenizer_->decode(std::span<const std::int32_t>(one, 1),
                                            /*skip_special_tokens=*/false);
                callbacks.on_token(text);
            }
        };

        if (gen_cap > 0) {
            auto first = sample_from(logits);
            if (first.token_id >= 0 && !first.is_stop) {
                emit_token(first.token_id);
            } else {
                result.timings.predicted_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
                result.timings.predicted_n = 0;
                return result;
            }
        }
        std::uint32_t pos = static_cast<std::uint32_t>(ids.size());
        bool hit_length = gen_cap > 0 && generated.size() >= gen_cap;
        while (!hit_length && generated.size() < gen_cap) {
            if (callbacks.should_abort && callbacks.should_abort()) {
                result.stop = StopKind::Aborted;
                break;
            }
            const std::span<const metal::TopKCandidate> cands =
                moe_runner_ ? moe_runner_->decode_step(generated.back(), pos++, state)
                            : runner_->decode_step(generated.back(), pos++, state);
            auto res = core::Sampler::sample(cands, params, recent, rng);
            if (res.token_id < 0 || res.is_stop) break;
            emit_token(res.token_id);
            if (generated.size() >= gen_cap) hit_length = true;
        }
        if (hit_length && generated.size() >= gen_cap) {
            result.stop = StopKind::Length;
        }
        result.timings.predicted_n = static_cast<std::int64_t>(generated.size());
        result.timings.predicted_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
        return result;
    }

    EngineStatus status() const override {
        EngineStatus st;
        st.loaded = runner_ != nullptr || moe_runner_ != nullptr;
        st.model_id = loaded_id_;
        if (st.loaded) {
            st.residency_mode = meta_arch_ == "qwen35moe" ? "Expert-Streamed" : "RAM-Resident";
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
        }
        return st;
    }

    std::string architecture(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_arch_;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!prefix_pool_) return 0;
        // Qwen35PrefixPool::flush_to_prefix_store only flushes prefixes at or
        // above PrefixStoreConfig::min_sync_flush_tokens (512).
        return prefix_pool_->flush_to_prefix_store();
    }

    void unload() override {
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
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
        prefix_store_.reset(); // release store threads/object with the model
        loaded_id_.clear();
        loaded_path_.clear();
        pool_pages_ = 0;
        // Drop tokenizer/metadata too: after unload the process must be back
        // at the unloaded footprint, and the next load re-reads the header.
        {
            std::lock_guard<std::mutex> lock(meta_mutex_);
            meta_loaded_ = false;
            meta_path_.clear();
            meta_arch_.clear();
            meta_context_ = 262144;
            meta_chat_template_.clear();
            meta_tokenizer_.reset();
        }
        // Return freed malloc pages to the OS so phys_footprint drops
        // promptly (the synchronous clean-unload contract), instead of
        // leaving allocator arenas resident until the next pressure event.
        (void)malloc_zone_pressure_relief(nullptr, 0);
    }

private:
    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        const auto pack = weights::WeightPack::open(entry.path);
        meta_arch_ = pack.architecture();
        const std::string ctx_key = meta_arch_ + ".context_length";
        meta_context_ = pack.has_kv(ctx_key) ? pack.get_u32(ctx_key) : 262144u;
        meta_chat_template_ = pack.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_ = core::Qwen35Tokenizer::from_weight_pack(pack);
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    const core::Qwen35Config& active_config() const {
        return moe_runner_ ? moe_cfg_ : runner_->config();
    }

    std::uint32_t moe_prefix_page_cap() const {
        if (!moe_pool_) return UINT32_MAX;
        const auto& cfg = moe_cfg_;
        std::uint32_t n_attn = 0;
        for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
            if (cfg.is_full_attention(l)) ++n_attn;
        }
        const std::uint64_t page_bytes =
            metal::PagedAttention::kv_page_bytes(cfg.attn_config(metal::KvQuantType::Q8_0));
        const std::uint64_t per_page = static_cast<std::uint64_t>(n_attn) * 2ULL * page_bytes;
        if (per_page == 0) return UINT32_MAX;
        const std::uint64_t cap = moe_pool_->budget().prefix_state_cap_bytes / per_page;
        return cap > 0 ? static_cast<std::uint32_t>(cap) : 1;
    }

    void ensure_loaded(const ModelEntry& entry, const std::function<void()>& on_keepalive) {
        const auto canonical = entry.canonical_path();
        if ((runner_ || moe_runner_) && loaded_path_ == canonical) {
            loaded_id_ = entry.id; // same-weight alias: adopt the new id, 0 ms
            return;
        }
        if (runner_ || moe_runner_) {
            // Zero-overlap swap steps 1-3: flush + release 100% of the
            // outgoing model, then verify GPU/ledger idle before any load.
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
        if (meta_arch_ != "qwen35" && meta_arch_ != "qwen35moe") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (qwen35/qwen35moe runners supported in v1)");
        }
        if (on_keepalive) on_keepalive();
        if (meta_arch_ == "qwen35moe") {
            const auto pack = weights::WeightPack::open(entry.path);
            moe_cfg_ = core::Qwen35Config::from_weight_pack(pack);
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_));
            core::Qwen35MoeRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
            moe_runner_ =
                std::make_unique<core::Qwen35MoeRunner>(*moe_pool_, moe_cfg_, &ledger_, ropts);
            if (desired_chunk_tokens_ != core::kDefaultPrefillChunkTokens) {
                moe_runner_->set_max_chunk_tokens(desired_chunk_tokens_);
            }
            core::PrefixStoreConfig ps_cfg;
            if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
            ps_cfg.max_bytes =
                static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
            prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
            prefix_store_->set_expert_streaming_busy_hook(
                [this]() { return moe_pool_ && moe_pool_->streamer().busy(); });
            loaded_path_ = canonical;
            loaded_id_ = entry.id;
            create_prefix_pool(64);
            return;
        }
        const auto gguf = weights::GgufFile::open(entry.path);
        pool_ = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(gguf, ledger_));
        core::Qwen35RunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        // Always allocate scratch at the 2048 ceiling so a memory-pressure
        // step-down can later be restored; apply the desired chunk after.
        ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
        runner_ = std::make_unique<core::Qwen35Runner>(gguf, *pool_, ropts);
        if (desired_chunk_tokens_ != core::kDefaultPrefillChunkTokens) {
            runner_->prefill_runner().set_max_chunk_tokens(desired_chunk_tokens_);
        }

        core::PrefixStoreConfig ps_cfg;
        if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
        ps_cfg.max_bytes =
            static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
        prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
    }

    void create_prefix_pool(std::uint32_t pages) {
        if (moe_pool_) {
            pages = std::min(pages, moe_prefix_page_cap());
        }
        prefix_pool_ = std::make_unique<core::Qwen35PrefixPool>(
            active_config(), ledger_, pages, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(loaded_path_));
        }
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap) {
        std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        if (prefix_pool_ && pool_pages_ >= needed) return;
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        // Preserve the model fingerprint across pool recreation.
        const auto path = loaded_path_;
        if (moe_pool_) {
            needed = std::min(needed, moe_prefix_page_cap());
        }
        prefix_pool_ = std::make_unique<core::Qwen35PrefixPool>(
            active_config(), ledger_, needed, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(path));
        }
        pool_pages_ = needed;
    }

    RealEngineConfig cfg_;
    core::MemoryLedger ledger_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 262144;
    std::string meta_chat_template_;
    std::optional<core::Qwen35Tokenizer> meta_tokenizer_;

    std::unique_ptr<core::RamResidentModelPool> pool_;
    std::unique_ptr<core::Qwen35Runner> runner_;
    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<core::Qwen35MoeRunner> moe_runner_;
    core::Qwen35Config moe_cfg_{};
    std::unique_ptr<core::Qwen35PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t desired_chunk_tokens_ = 2048;
    std::uint32_t pool_pages_ = 0;
    std::uint32_t last_prompt_token_count_ = 0;
};

class Gemma4Engine final : public GenerationEngine {
public:
    explicit Gemma4Engine(RealEngineConfig cfg)
        : cfg_(std::move(cfg)), ledger_(cfg_.max_memory_gib) {}

    ~Gemma4Engine() override {
        unload();
    }

    std::uint32_t max_context_tokens(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_context_;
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

    // Memory-pressure ladder step 1 (ADR-0006), mirroring Qwen35Engine.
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
        if (meta_arch_ != "gemma4") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (gemma4 runner only)");
        }
        // Pause Prefix Store async write-behind while expert streaming runs.
        struct StreamingBusyGuard {
            core::PrefixStore* store = nullptr;
            ~StreamingBusyGuard() {
                if (store != nullptr) store->set_expert_streaming_busy(false);
            }
        } busy_guard;
        if (moe_runner_ && prefix_store_) {
            prefix_store_->set_expert_streaming_busy(true);
            busy_guard.store = prefix_store_.get();
        }
        auto ids = meta_tokenizer_->encode(rendered_prompt, /*parse_special=*/true);
        if (ids.empty()) {
            ids.push_back(meta_tokenizer_->bos_token_id() >= 0 ? meta_tokenizer_->bos_token_id() : 0);
        }
        result.prompt_tokens = static_cast<std::uint32_t>(ids.size());
        const std::uint32_t room = meta_context_ > ids.size()
                                       ? meta_context_ - static_cast<std::uint32_t>(ids.size())
                                       : 0;
        const std::uint32_t gen_cap = std::min(max_tokens, room);
        const std::uint32_t seq_cap = static_cast<std::uint32_t>(ids.size()) + gen_cap + 256u;
        ensure_pool_capacity(seq_cap);

        core::SamplingParams params;
        params.temperature = sampling.temperature;
        params.top_p = sampling.top_p;
        params.top_k = sampling.top_k;
        params.min_p = sampling.min_p;
        const std::int32_t eos_id =
            moe_runner_ ? moe_cfg_.eos_token_id : runner_->config().eos_token_id;
        if (eos_id >= 0) {
            params.stop_tokens.push_back(eos_id);
        }
        if (const std::int32_t im_end = meta_tokenizer_->token_to_id("<turn|>"); im_end >= 0) {
            params.stop_tokens.push_back(im_end);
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
                rendered_prompt, "<start_of_turn>system", "<start_of_turn>user");
            sys_end > 0) {
            const auto prefix_ids = meta_tokenizer_->encode(
                rendered_prompt.substr(0, sys_end), /*parse_special=*/true);
            wopts.system_prefix_len = system_prefix_token_len(
                rendered_prompt, "<start_of_turn>system", "<start_of_turn>user", ids,
                prefix_ids);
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
        result.timings.prompt_ms = wres.prompt_ms > 0.0
                                       ? wres.prompt_ms
                                       : std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        result.timings.cache_n = wres.cache_n;
        result.timings.prompt_n =
            static_cast<std::int64_t>(ids.size()) - static_cast<std::int64_t>(wres.cache_n);
        result.timings.prefix_restore_ms = wres.prefix_restore_ms;
        last_prompt_token_count_ = static_cast<std::uint32_t>(ids.size());

        if (wres.aborted || (callbacks.should_abort && callbacks.should_abort())) {
            result.stop = StopKind::Aborted;
            return result;
        }

        {
            auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
            const std::uint32_t used_pages =
                (static_cast<std::uint32_t>(ids.size()) + 255u) / 256u;
            for (std::uint32_t p = used_pages; p < state.max_pages; ++p) {
                pt[p] = prefix_pool_->max_pool_pages() - 1u;
            }
        }

        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> recent = ids;
        std::vector<std::int32_t> generated;
        const auto t_decode0 = std::chrono::steady_clock::now();

        auto sample_from = [&](const std::vector<float>& full_logits) {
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
        };
        auto emit_token = [&](std::int32_t token_id) {
            generated.push_back(token_id);
            recent.push_back(token_id);
            if (callbacks.on_token) {
                const std::int32_t one[1] = {token_id};
                const std::string text =
                    meta_tokenizer_->decode(std::span<const std::int32_t>(one, 1),
                                            /*skip_special_tokens=*/false);
                callbacks.on_token(text);
            }
        };

        if (gen_cap > 0) {
            auto first = sample_from(logits);
            if (first.token_id >= 0 && !first.is_stop) {
                emit_token(first.token_id);
            } else {
                result.timings.predicted_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
                result.timings.predicted_n = 0;
                return result;
            }
        }
        std::uint32_t pos = static_cast<std::uint32_t>(ids.size());
        bool hit_length = gen_cap > 0 && generated.size() >= gen_cap;
        const bool use_mtp = draft_runner_ != nullptr && sampling.temperature == 0.0f &&
                             !generated.empty();
        if (use_mtp) {
            // GPU-chained gemma4-assistant MTP (ticket #27): greedy only —
            // verification accepts on exact argmax equality, so the emitted
            // stream is bit-identical to the non-draft greedy path above.
            core::Gemma4MtpSpeculator spec(
                *runner_, *draft_runner_,
                [this](core::ActivePrefixState& s, std::uint32_t new_len) {
                    (void)prefix_pool_->rollback_kv_tail(s, new_len);
                });
            spec.reset(generated.back(), static_cast<std::uint32_t>(ids.size()),
                       runner_->last_h_nextn_f16());
            bool stop_hit = false;
            while (!hit_length && generated.size() < gen_cap && !stop_hit) {
                if (callbacks.should_abort && callbacks.should_abort()) {
                    result.stop = StopKind::Aborted;
                    break;
                }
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
                }
            }
        } else {
            while (!hit_length && generated.size() < gen_cap) {
                if (callbacks.should_abort && callbacks.should_abort()) {
                    result.stop = StopKind::Aborted;
                    break;
                }
                const auto cands = moe_runner_
                                       ? moe_runner_->decode_step(generated.back(), pos++, state)
                                       : runner_->decode_step(generated.back(), pos++, state);
                auto res = core::Sampler::sample(cands, params, recent, rng);
                if (res.token_id < 0 || res.is_stop) break;
                emit_token(res.token_id);
                if (generated.size() >= gen_cap) hit_length = true;
            }
        }
        if (hit_length && generated.size() >= gen_cap) {
            result.stop = StopKind::Length;
        }
        result.timings.predicted_n = static_cast<std::int64_t>(generated.size());
        result.timings.predicted_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
        return result;
    }

    EngineStatus status() const override {
        EngineStatus st;
        st.loaded = runner_ != nullptr || moe_runner_ != nullptr;
        st.model_id = loaded_id_;
        if (st.loaded) {
            st.residency_mode = moe_runner_ ? "Expert-Streamed" : "RAM-Resident";
        }
        st.prefill_chunk_tokens = prefill_chunk_tokens();
        st.ledger_ceiling_bytes = ledger_.ceiling_bytes();
        st.ledger_reserved_bytes = ledger_.reserved_bytes();
        st.ledger_weights_bytes =
            ledger_.usage(core::LedgerCategory::Weights).reserved_bytes;
        st.ledger_caches_bytes = ledger_.usage(core::LedgerCategory::Caches).reserved_bytes;
        st.ledger_scratch_bytes = ledger_.usage(core::LedgerCategory::Scratch).reserved_bytes;
        st.ledger_prefix_state_bytes =
            ledger_.usage(core::LedgerCategory::PrefixState).reserved_bytes;
        if (prefix_store_) {
            const auto ps = prefix_store_->stats();
            st.prefix_store_bytes = ps.total_disk_bytes;
            st.prefix_store_segments = ps.segment_count;
            st.prefix_store_sync_flushes = ps.sync_flushes;
        }
        return st;
    }

    std::string architecture(const ModelEntry& entry) override {
        ensure_metadata(entry);
        return meta_arch_;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        if (!prefix_pool_) return 0;
        // Gemma4PrefixPool::flush_to_prefix_store only flushes prefixes at or
        // above PrefixStoreConfig::min_sync_flush_tokens (512).
        return prefix_pool_->flush_to_prefix_store();
    }

    void unload() override {
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        draft_runner_.reset();
        if (draft_pool_) {
            draft_pool_->unload();
            draft_pool_.reset();
        }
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
    }

private:
    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        // WeightPack::open transparently handles both .m1pack and raw .gguf.
        const auto pack = weights::WeightPack::open(entry.path);
        meta_arch_ = pack.architecture();
        meta_context_ = pack.has_kv("gemma4.context_length")
                            ? pack.get_u32("gemma4.context_length")
                            : 262144u;
        meta_chat_template_ = pack.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_ = core::Gemma4Tokenizer::from_weight_pack(pack);
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    std::uint32_t moe_prefix_page_cap() const {
        if (!moe_pool_) return UINT32_MAX;
        const std::uint64_t per_page = static_cast<std::uint64_t>(moe_cfg_.n_layers) * 2ULL *
                                       moe_cfg_.uniform_page_stride_bytes(metal::KvQuantType::Q8_0);
        if (per_page == 0) return UINT32_MAX;
        const std::uint64_t cap = moe_pool_->budget().prefix_state_cap_bytes / per_page;
        return cap > 0 ? static_cast<std::uint32_t>(cap) : 1;
    }

    const core::Gemma4Config& active_config() const {
        return moe_runner_ ? moe_cfg_ : runner_->config();
    }

    void ensure_loaded(const ModelEntry& entry,
                       const std::function<void()>& on_keepalive, double& swap_ms_out) {
        const auto canonical = entry.canonical_path();
        if ((runner_ || moe_runner_) && loaded_path_ == canonical) {
            loaded_id_ = entry.id; // same-weight alias: adopt the new id, 0 ms
            swap_ms_out = 0.0;
            return;
        }
        if (runner_ || moe_runner_) unload(); // zero-overlap swap: flush + release outgoing first
        ensure_metadata(entry);
        if (meta_arch_ != "gemma4") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (gemma4 runner only)");
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        const auto pack = weights::WeightPack::open(entry.path);
        const auto gemma_cfg = core::Gemma4Config::from_weight_pack(pack);

        core::PrefixStoreConfig ps_cfg;
        if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
        ps_cfg.max_bytes =
            static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);

        if (gemma_cfg.is_moe) {
            // Expert-Streamed Gemma-4-26B-A4B via .m1pack or raw .gguf fallback.
            moe_cfg_ = gemma_cfg;
            moe_pool_ = std::make_unique<core::ExpertStreamedModelPool>(
                core::ExpertStreamedModelPool::load(pack, ledger_));
            core::Gemma4MoeRunnerOptions ropts;
            ropts.shader_dir = cfg_.shader_dir;
            ropts.no_shader_cache = cfg_.no_shader_cache;
            ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
            moe_runner_ =
                std::make_unique<core::Gemma4MoeRunner>(*moe_pool_, moe_cfg_, &ledger_, ropts);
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
            core::RamResidentModelPool::load(gguf, ledger_));
        core::Gemma4RunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        ropts.max_chunk_tokens = core::kDefaultPrefillChunkTokens;
        runner_ = std::make_unique<core::Gemma4Runner>(gguf, *pool_, ropts);
        if (desired_chunk_tokens_ != core::kDefaultPrefillChunkTokens) {
            runner_->prefill_runner().set_max_chunk_tokens(desired_chunk_tokens_);
        }

        // Optional gemma4-assistant MTP draft (ticket #27): models.json
        // `draft_model` wins over the serve --draft-model override. The
        // pair must fit the 8.45 GiB pinned budget inside the same ledger.
        const std::filesystem::path draft_path =
            entry.draft_model.empty() ? cfg_.draft_model_path
                                      : std::filesystem::path(entry.draft_model);
        if (!draft_path.empty()) {
            const auto draft_gguf = weights::GgufFile::open(draft_path);
            draft_pool_ = std::make_unique<core::RamResidentModelPool>(
                core::RamResidentModelPool::load(draft_gguf, ledger_,
                                                 /*scratch_bytes=*/0));
            if (!core::gemma4_mtp_within_pinned_budget(pool_->budget().weights_bytes,
                                                       draft_pool_->budget().weights_bytes)) {
                throw std::runtime_error(
                    "m1infer serve: Gemma-4-12b + gemma4-assistant pinned weights exceed "
                    "the 8.45 GiB MTP budget");
            }
            core::Gemma4AssistantRunnerOptions dopts;
            dopts.shader_dir = cfg_.shader_dir;
            dopts.no_shader_cache = cfg_.no_shader_cache;
            draft_runner_ = std::make_unique<core::Gemma4AssistantRunner>(
                draft_gguf, *draft_pool_, runner_->target_embedding(), runner_->config(),
                dopts);
        }

        prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
        swap_ms_out =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void create_prefix_pool(std::uint32_t pages) {
        if (moe_pool_) {
            pages = std::min(pages, moe_prefix_page_cap());
        }
        prefix_pool_ = std::make_unique<core::Gemma4PrefixPool>(
            active_config(), ledger_, pages, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(loaded_path_));
        }
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap) {
        std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        if (prefix_pool_ && pool_pages_ >= needed) return;
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        // Preserve the model fingerprint across pool recreation.
        const auto path = loaded_path_;
        if (moe_pool_) {
            needed = std::min(needed, moe_prefix_page_cap());
        }
        prefix_pool_ = std::make_unique<core::Gemma4PrefixPool>(
            active_config(), ledger_, needed, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(path));
        }
        pool_pages_ = needed;
    }

    RealEngineConfig cfg_;
    core::MemoryLedger ledger_;

    mutable std::mutex meta_mutex_;
    bool meta_loaded_ = false;
    std::filesystem::path meta_path_;
    std::string meta_arch_;
    std::uint32_t meta_context_ = 262144;
    std::string meta_chat_template_;
    std::optional<core::Gemma4Tokenizer> meta_tokenizer_;

    std::unique_ptr<core::RamResidentModelPool> pool_;
    std::unique_ptr<core::Gemma4Runner> runner_;
    std::unique_ptr<core::ExpertStreamedModelPool> moe_pool_;
    std::unique_ptr<core::Gemma4MoeRunner> moe_runner_;
    core::Gemma4Config moe_cfg_{};
    std::unique_ptr<core::RamResidentModelPool> draft_pool_;
    std::unique_ptr<core::Gemma4AssistantRunner> draft_runner_;
    std::unique_ptr<core::Gemma4PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t desired_chunk_tokens_ = 2048;
    std::uint32_t pool_pages_ = 0;
    std::uint32_t last_prompt_token_count_ = 0;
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
        if (qwen_ && qwen_->status().loaded) return qwen_->status();
        return engine().status();
    }
    // Finding #1: --preload goes through load_model, so it must reach the
    // picked per-architecture engine and really load weights; the inherited
    // base-class no-op previously let the coordinator claim Loaded over
    // empty pools. Cross-arch loads first release the other engine to keep
    // the zero-overlap invariant (the coordinator unload protocol normally
    // already did this via unload() below).
    void load_model(const ModelEntry& entry, const std::function<void()>& on_keepalive) override {
        GenerationEngine* picked = pick(entry);
        if (picked == gemma_.get()) {
            if (qwen_) qwen_->unload();
        } else if (gemma_) {
            gemma_->unload();
        }
        if (desired_chunk_tokens_ != 2048) picked->set_prefill_chunk_tokens(desired_chunk_tokens_);
        picked->load_model(entry, on_keepalive);
    }
    std::uint64_t resident_model_bytes() const override {
        std::uint64_t n = 0;
        if (qwen_) n += qwen_->resident_model_bytes();
        if (gemma_) n += gemma_->resident_model_bytes();
        return n;
    }
    std::size_t shed_cold_prefix_state() override {
        std::size_t n = 0;
        if (qwen_) n += qwen_->shed_cold_prefix_state();
        if (gemma_) n += gemma_->shed_cold_prefix_state();
        return n;
    }
    bool trim_expert_cache(std::size_t bytes) override {
        bool trimmed = false;
        if (qwen_) trimmed = qwen_->trim_expert_cache(bytes) || trimmed;
        if (gemma_) trimmed = gemma_->trim_expert_cache(bytes) || trimmed;
        return trimmed;
    }
    void set_expert_cache_trim_callback(std::function<bool(std::size_t)> callback) override {
        trim_callback_ = callback;
        if (qwen_) qwen_->set_expert_cache_trim_callback(callback);
        if (gemma_) gemma_->set_expert_cache_trim_callback(callback);
    }
    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        desired_chunk_tokens_ = tokens;
        if (qwen_) qwen_->set_prefill_chunk_tokens(tokens);
        if (gemma_) gemma_->set_prefill_chunk_tokens(tokens);
    }
    std::uint32_t prefill_chunk_tokens() const override {
        if (gemma_ && gemma_->status().loaded) return gemma_->prefill_chunk_tokens();
        if (qwen_ && qwen_->status().loaded) return qwen_->prefill_chunk_tokens();
        if (gemma_) return gemma_->prefill_chunk_tokens();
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
        return n;
    }
    void unload() override {
        if (qwen_) qwen_->unload();
        if (gemma_) gemma_->unload();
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
        if (peek_architecture(entry) == "gemma4") {
            if (!gemma_) {
                gemma_ = std::make_unique<Gemma4Engine>(cfg_);
                if (trim_callback_) gemma_->set_expert_cache_trim_callback(trim_callback_);
                if (desired_chunk_tokens_ != 2048) {
                    gemma_->set_prefill_chunk_tokens(desired_chunk_tokens_);
                }
            }
            return gemma_.get();
        }
        return &engine();
    }

    RealEngineConfig cfg_;
    mutable std::unique_ptr<GenerationEngine> qwen_;
    mutable std::unique_ptr<GenerationEngine> gemma_;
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
