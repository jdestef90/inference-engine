#include <m1infer/server/generation_engine.hpp>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/weights/gguf.hpp>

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

    GenerationResult generate(const ModelEntry& entry, std::string_view rendered_prompt,
                              const ResolvedSampling& sampling, std::uint32_t max_tokens,
                              std::uint64_t seed, const GenerationCallbacks& callbacks) override {
        GenerationResult result;
        double swap_ms = 0.0;
        ensure_loaded(entry, callbacks.on_keepalive, swap_ms);
        result.swapped = swap_ms > 0.0;
        result.timings.swap_ms = swap_ms;

        ensure_metadata(entry);
        if (meta_arch_ != "qwen35") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (qwen35 runner only in v1)");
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
        if (runner_->config().eos_token_id >= 0) {
            params.stop_tokens.push_back(runner_->config().eos_token_id);
        }
        if (const std::int32_t im_end = meta_tokenizer_->token_to_id("<|im_end|>"); im_end >= 0) {
            params.stop_tokens.push_back(im_end);
        }

        auto state = prefix_pool_->create_active_state(seq_cap);
        core::WarmPrefillOptions wopts;
        wopts.branch_id = 1;
        wopts.should_abort = [&]() {
            if (callbacks.should_abort && callbacks.should_abort()) return true;
            if (callbacks.on_keepalive) callbacks.on_keepalive();
            return false;
        };
        core::WarmPrefillResult wres;
        const auto t_prefill0 = std::chrono::steady_clock::now();
        const auto logits = runner_->eval_logits_f32_warm(ids, *prefix_pool_, state, wopts, &wres);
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
        while (!hit_length && generated.size() < gen_cap) {
            if (callbacks.should_abort && callbacks.should_abort()) {
                result.stop = StopKind::Aborted;
                break;
            }
            const auto cands = runner_->decode_step(generated.back(), pos++, state);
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
        st.loaded = runner_ != nullptr;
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
        if (pool_) {
            pool_->unload();
            pool_.reset();
        }
        loaded_id_.clear();
        loaded_path_.clear();
        pool_pages_ = 0;
    }

private:
    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        const auto gguf = weights::GgufFile::open(entry.path);
        meta_arch_ = gguf.architecture();
        meta_context_ = gguf.has_kv("qwen35.context_length")
                            ? gguf.get_u32("qwen35.context_length")
                            : 262144u;
        meta_chat_template_ = gguf.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_ = core::Qwen35Tokenizer::from_gguf(gguf);
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    void ensure_loaded(const ModelEntry& entry,
                       const std::function<void()>& on_keepalive, double& swap_ms_out) {
        const auto canonical = entry.canonical_path();
        if (runner_ && loaded_path_ == canonical) {
            swap_ms_out = 0.0;
            return;
        }
        if (runner_) unload(); // zero-overlap swap: flush + release outgoing first
        ensure_metadata(entry);
        if (meta_arch_ != "qwen35") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (qwen35moe/gemma4 runners land in later tickets)");
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        const auto gguf = weights::GgufFile::open(entry.path);
        pool_ = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(gguf, ledger_));
        core::Qwen35RunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        runner_ = std::make_unique<core::Qwen35Runner>(gguf, *pool_, ropts);

        core::PrefixStoreConfig ps_cfg;
        if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
        ps_cfg.max_bytes =
            static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
        prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
        swap_ms_out =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void create_prefix_pool(std::uint32_t pages) {
        prefix_pool_ = std::make_unique<core::Qwen35PrefixPool>(
            runner_->config(), ledger_, pages, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(loaded_path_));
        }
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap) {
        const std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        if (prefix_pool_ && pool_pages_ >= needed) return;
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        // Preserve the model fingerprint across pool recreation.
        const auto path = loaded_path_;
        prefix_pool_ = std::make_unique<core::Qwen35PrefixPool>(
            runner_->config(), ledger_, needed, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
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
    std::unique_ptr<core::Qwen35PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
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
        if (runner_->config().eos_token_id >= 0) {
            params.stop_tokens.push_back(runner_->config().eos_token_id);
        }
        if (const std::int32_t im_end = meta_tokenizer_->token_to_id("<turn|>"); im_end >= 0) {
            params.stop_tokens.push_back(im_end);
        }

        auto state = prefix_pool_->create_active_state(seq_cap);
        core::WarmPrefillOptions wopts;
        wopts.branch_id = 1;
        wopts.should_abort = [&]() {
            if (callbacks.should_abort && callbacks.should_abort()) return true;
            if (callbacks.on_keepalive) callbacks.on_keepalive();
            return false;
        };
        core::WarmPrefillResult wres;
        const auto t_prefill0 = std::chrono::steady_clock::now();
        const auto logits = runner_->eval_logits_f32_warm(ids, *prefix_pool_, state, wopts, &wres);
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
        while (!hit_length && generated.size() < gen_cap) {
            if (callbacks.should_abort && callbacks.should_abort()) {
                result.stop = StopKind::Aborted;
                break;
            }
            const auto cands = runner_->decode_step(generated.back(), pos++, state);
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
        st.loaded = runner_ != nullptr;
        st.model_id = loaded_id_;
        if (st.loaded) {
            st.residency_mode = "RAM-Resident";
        }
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
        runner_.reset();
        if (pool_) {
            pool_->unload();
            pool_.reset();
        }
        loaded_id_.clear();
        loaded_path_.clear();
        pool_pages_ = 0;
    }

private:
    void ensure_metadata(const ModelEntry& entry) {
        const auto canonical = entry.canonical_path();
        std::lock_guard<std::mutex> lock(meta_mutex_);
        if (meta_loaded_ && meta_path_ == canonical) return;
        const auto gguf = weights::GgufFile::open(entry.path);
        meta_arch_ = gguf.architecture();
        meta_context_ = gguf.has_kv("gemma4.context_length")
                            ? gguf.get_u32("gemma4.context_length")
                            : 262144u;
        meta_chat_template_ = gguf.get_string_or("tokenizer.chat_template", "");
        meta_tokenizer_ = core::Gemma4Tokenizer::from_gguf(gguf);
        meta_path_ = canonical;
        meta_loaded_ = true;
    }

    void ensure_loaded(const ModelEntry& entry,
                       const std::function<void()>& on_keepalive, double& swap_ms_out) {
        const auto canonical = entry.canonical_path();
        if (runner_ && loaded_path_ == canonical) {
            swap_ms_out = 0.0;
            return;
        }
        if (runner_) unload(); // zero-overlap swap: flush + release outgoing first
        ensure_metadata(entry);
        if (meta_arch_ != "gemma4") {
            throw std::runtime_error("m1infer serve: unsupported architecture '" + meta_arch_ +
                                     "' (gemma4 RAM-Resident only)");
        }
        if (on_keepalive) on_keepalive();
        const auto t0 = std::chrono::steady_clock::now();
        const auto gguf = weights::GgufFile::open(entry.path);
        pool_ = std::make_unique<core::RamResidentModelPool>(
            core::RamResidentModelPool::load(gguf, ledger_));
        core::Gemma4RunnerOptions ropts;
        ropts.shader_dir = cfg_.shader_dir;
        ropts.no_shader_cache = cfg_.no_shader_cache;
        runner_ = std::make_unique<core::Gemma4Runner>(gguf, *pool_, ropts);

        core::PrefixStoreConfig ps_cfg;
        if (!cfg_.prefix_store_dir.empty()) ps_cfg.store_dir = cfg_.prefix_store_dir;
        ps_cfg.max_bytes =
            static_cast<std::uint64_t>(cfg_.prefix_store_gib * 1024.0 * 1024.0 * 1024.0);
        prefix_store_ = std::make_unique<core::PrefixStore>(ps_cfg);
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        create_prefix_pool(64);
        swap_ms_out =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void create_prefix_pool(std::uint32_t pages) {
        prefix_pool_ = std::make_unique<core::Gemma4PrefixPool>(
            runner_->config(), ledger_, pages, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
        if (prefix_store_) {
            prefix_pool_->attach_prefix_store(
                prefix_store_.get(), core::PrefixStore::compute_model_fingerprint(loaded_path_));
        }
        pool_pages_ = pages;
    }

    void ensure_pool_capacity(std::uint32_t seq_cap) {
        const std::uint32_t needed = std::max<std::uint32_t>(64, (seq_cap + 255u) / 256u + 8u);
        if (prefix_pool_ && pool_pages_ >= needed) return;
        if (prefix_pool_) {
            (void)prefix_pool_->flush_to_prefix_store();
            prefix_pool_->release();
            prefix_pool_.reset();
        }
        // Preserve the model fingerprint across pool recreation.
        const auto path = loaded_path_;
        prefix_pool_ = std::make_unique<core::Gemma4PrefixPool>(
            runner_->config(), ledger_, needed, /*max_ram_bytes=*/0, metal::KvQuantType::Q8_0);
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
    std::unique_ptr<core::Gemma4PrefixPool> prefix_pool_;
    std::unique_ptr<core::PrefixStore> prefix_store_;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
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
            arch = weights::GgufFile::open(entry.path).architecture();
        } catch (...) {
            arch.clear();
        }
        arch_cache_.emplace(canonical, arch);
        return arch;
    }
    GenerationEngine& engine() const {
        if (!qwen_) qwen_ = std::make_unique<Qwen35Engine>(cfg_);
        return *qwen_;
    }
    GenerationEngine* pick(const ModelEntry& entry) {
        if (peek_architecture(entry) == "gemma4") {
            if (!gemma_) gemma_ = std::make_unique<Gemma4Engine>(cfg_);
            return gemma_.get();
        }
        return &engine();
    }

    RealEngineConfig cfg_;
    mutable std::unique_ptr<GenerationEngine> qwen_;
    mutable std::unique_ptr<GenerationEngine> gemma_;
    mutable std::mutex arch_mutex_;
    mutable std::map<std::string, std::string> arch_cache_;
};

} // namespace

std::unique_ptr<GenerationEngine> make_qwen35_engine(RealEngineConfig cfg) {
    return std::make_unique<UnifiedEngine>(std::move(cfg));
}

} // namespace m1infer::server
