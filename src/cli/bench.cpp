#include "bench.hpp"
#include "bench_driver.hpp"

#include <m1infer/core/dflash2_runner.hpp>
#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/prefix_state.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/qwen3next_speculate.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/suffix_drafter.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_nextn.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/core/speculative_turn.hpp>
#include <m1infer/weights/ple_table.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::cli {
namespace {

// Slack over the sub-agent handoff suffix when checking that the restored main
// turn did not re-prefill its whole prefix. Mirrors SUBAGENT_SUFFIX_SLACK in
// scripts/bench_suite.py; a unit test pins the two values together.
constexpr std::uint32_t kSubagentSuffixSlack = 2;

// Per-phase Expert Cache hit rate as the delta between two stat snapshots. The
// aggregate hit rate mixes the Mode-A prefill sweep with decode admission, so
// prefill and decode are reported separately (ticket #222).
std::string cache_phase_stats(const char* phase, const m1infer::core::ExpertCache::Stats& before,
                              const m1infer::core::ExpertCache::Stats& after) {
    const std::uint64_t hits = after.hits - before.hits;
    const std::uint64_t misses = after.misses - before.misses;
    const std::uint64_t total = hits + misses;
    const double rate =
        total > 0 ? static_cast<double>(hits) / static_cast<double>(total) : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  " expert_cache_%s_hits=%llu expert_cache_%s_misses=%llu"
                  " expert_cache_%s_hit_rate=%.4f",
                  phase, static_cast<unsigned long long>(hits), phase,
                  static_cast<unsigned long long>(misses), phase, rate);
    return std::string(buf);
}

// Cold reference for warm-prefix parity that keeps the warm turn's chunk
// segmentation: prefill the shared prefix in one call, then evaluate the
// uncached suffix from `cache_n`. Chunked prefill is not bitwise
// length-invariant (measured on Qwen3.6-35B-A3B: the same 31-token prompt is
// cosine 0.9974 between one 31-token chunk and a 23+8 split), so a single-call
// cold reference would measure the chunker rather than prefix reuse.
template <typename Runner, typename State>
std::vector<float> eval_cold_matched(Runner& runner,
                                     std::span<const std::int32_t> ids,
                                     std::uint32_t cache_n,
                                     State& state) {
    if (cache_n == 0 || cache_n >= ids.size()) {
        return runner.eval_logits_f32(ids, state, 0);
    }
    (void)runner.prefill(ids.subspan(0, cache_n), state, 0);
    return runner.eval_logits_f32(ids.subspan(cache_n), state, cache_n);
}

inline m1infer::core::ExpertCacheSnapshot make_cache_snapshot(
    const m1infer::core::ExpertCache* cache) noexcept {
    if (cache == nullptr) return {};
    const auto s = cache->stats();
    return m1infer::core::ExpertCacheSnapshot{s.hits, s.misses, true};
}

class DFlash2BenchAdapter final : public m1infer::core::SpeculativeRoundAdapter {
public:
    DFlash2BenchAdapter(m1infer::core::DFlash2Speculator& spec,
                        const m1infer::core::ExpertCache* cache) noexcept
        : spec_(spec), cache_(cache) {}

    std::uint32_t current_seq_len() const override { return spec_.position(); }
    std::vector<std::int32_t> step_round(std::uint32_t max_new_tokens) override {
        return spec_.step(max_new_tokens).emitted;
    }
    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        return spec_.rollback_emitted_tail(keep_emitted);
    }
    m1infer::core::SpecDecodeStats stats() const override { return spec_.stats(); }
    m1infer::core::ExpertCacheSnapshot expert_cache_snapshot() const noexcept override {
        return make_cache_snapshot(cache_);
    }

private:
    m1infer::core::DFlash2Speculator& spec_;
    const m1infer::core::ExpertCache* cache_ = nullptr;
};

class Gemma4MtpBenchAdapter final : public m1infer::core::SpeculativeRoundAdapter {
public:
    Gemma4MtpBenchAdapter(m1infer::core::Gemma4MtpSpeculator& spec,
                          m1infer::core::ActivePrefixState& state,
                          std::function<void(m1infer::core::ActivePrefixState&, std::uint32_t)> rollback_fn,
                          const m1infer::core::ExpertCache* cache) noexcept
        : spec_(spec), state_(state), rollback_fn_(std::move(rollback_fn)), cache_(cache) {}

    std::uint32_t current_seq_len() const override { return state_.current_seq_len; }
    std::vector<std::int32_t> step_round(std::uint32_t max_new_tokens) override {
        last_round_start_pos_ = spec_.seq_len();
        return spec_.step(state_, max_new_tokens).emitted;
    }
    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        const std::uint32_t target_len = last_round_start_pos_ + keep_emitted + 1u;
        if (rollback_fn_ && target_len < state_.current_seq_len) {
            rollback_fn_(state_, target_len);
        }
        return state_.current_seq_len;
    }
    m1infer::core::SpecDecodeStats stats() const override { return spec_.stats(); }
    m1infer::core::ExpertCacheSnapshot expert_cache_snapshot() const noexcept override {
        return make_cache_snapshot(cache_);
    }

private:
    m1infer::core::Gemma4MtpSpeculator& spec_;
    m1infer::core::ActivePrefixState& state_;
    std::function<void(m1infer::core::ActivePrefixState&, std::uint32_t)> rollback_fn_;
    const m1infer::core::ExpertCache* cache_ = nullptr;
    std::uint32_t last_round_start_pos_ = 0;
};

class Qwen3NextBenchAdapter final : public m1infer::core::SpeculativeRoundAdapter {
public:
    Qwen3NextBenchAdapter(m1infer::core::Qwen3NextSpeculator& spec,
                          const m1infer::core::ExpertCache* cache = nullptr) noexcept
        : spec_(spec), cache_(cache) {}

    std::uint32_t current_seq_len() const override { return spec_.position(); }
    std::vector<std::int32_t> step_round(std::uint32_t max_new_tokens) override {
        return spec_.step(max_new_tokens).emitted;
    }
    std::uint32_t rollback_to_index(std::uint32_t keep_emitted) override {
        return spec_.rollback_emitted_tail(keep_emitted);
    }
    m1infer::core::SpecDecodeStats stats() const override { return spec_.stats(); }
    m1infer::core::ExpertCacheSnapshot expert_cache_snapshot() const noexcept override {
        return make_cache_snapshot(cache_);
    }

private:
    m1infer::core::Qwen3NextSpeculator& spec_;
    const m1infer::core::ExpertCache* cache_ = nullptr;
};

template <typename Session, typename TrunkState, typename MtpState>
class Qwen4ExpBenchAdapter final : public m1infer::core::SpeculativeRoundAdapter {
public:
    Qwen4ExpBenchAdapter(Session& spec,
                         TrunkState& state,
                         MtpState& mtp_state,
                         std::int32_t first_next_tok) noexcept
        : spec_(spec), state_(state), mtp_state_(mtp_state), next_tok_(first_next_tok) {}

    std::uint32_t current_seq_len() const override { return state_.prefix.current_seq_len; }
    std::vector<std::int32_t> step_round(std::uint32_t /*max_new_tokens*/) override {
        const auto outcome = spec_.step_greedy(next_tok_, state_, mtp_state_);
        next_tok_ = outcome.bonus_token;
        return outcome.emitted;
    }
    std::uint32_t rollback_to_index(std::uint32_t /*keep_emitted*/) override {
        return state_.prefix.current_seq_len;
    }
    m1infer::core::SpecDecodeStats stats() const override {
        if constexpr (requires { spec_.stats().draft_rounds; }) {
            return spec_.stats();
        } else {
            const auto& hs = spec_.stats();
            m1infer::core::SpecDecodeStats s;
            s.steps = hs.rounds;
            s.draft_rounds = hs.nextn_draft_rounds + hs.suffix_hit_rounds;
            s.fallback_tokens = hs.fallback_rounds;
            s.drafted = hs.drafted_tokens;
            s.accepted = hs.accepted_tokens;
            s.emitted = hs.emitted_tokens;
            s.rollbacks = hs.rollbacks;
            s.draft_ms = hs.draft_ms;
            s.verify_ms = hs.verify_ms;
            s.rollback_ms = hs.rollback_ms;
            s.final_k = spec_.controller().current_k();
            return s;
        }
    }

private:
    Session& spec_;
    TrunkState& state_;
    MtpState& mtp_state_;
    std::int32_t next_tok_ = 0;
};

} // namespace

int run_bench(const GlobalOptions& globals, const std::vector<std::string>& args) {
    std::string model_path;
    std::string prompt = "Explain why Apple Silicon unified memory helps local LLM inference.";
    std::string prompt_file;
    std::string dump_logits_path;
    // Workload Tier gate default: the medium tier (1024 generated tokens);
    // short/medium/long = 256/1024/4096 via --tier. Prompt length is separate.
    std::uint32_t max_tokens = 1024;
    bool max_tokens_set = false;
    std::string tier;
    std::uint32_t chunk_size = 0;
    bool chunk_size_explicit = false;
    auto resolve_chunk_size = [&](m1infer::core::ResidencyMode mode) {
        return chunk_size_explicit ? chunk_size
                                   : m1infer::core::default_prefill_chunk_tokens(mode);
    };
    std::uint32_t prompt_tokens_synth = 0;
    bool kv_f16 = false;
    bool warm_prefix = false;
    std::string branch_suffix = " And then briefly continue.";
    bool prefix_store_flush = false;
    bool prefix_store_restore = false;
    bool subagent_handoff = false;
    std::uint32_t subagent_main_tokens = 8192;
    std::uint32_t subagent_sub_tokens = 2048;
    bool verify_parity = false;
    bool cpu_oracle = false;
    bool spec_nextn = false;
    bool spec_hybrid = false;
    bool spec_suffix = false;
    std::uint32_t spec_suffix_k = 3;
    std::uint32_t spec_k = 2;
    bool prefix_store_evict_test = false;
    bool prefix_store_64k_bench = false;
    std::string ps_dir = globals.prefix_store_dir;
    double ps_gib = globals.prefix_store_gib;
    m1infer::core::MoeTopKConfig moe_topk = globals.moe_topk;
    std::uint32_t system_tokens = 6000;
    std::string draft_model_path;
    std::string config_path;
    std::uint32_t dflash_block_size = 0; // 0 = checkpoint default
    std::uint32_t dflash_top_k = 0;      // 0 = checkpoint default
    bool spec_k_explicit = false;
    bool spec_min_k_explicit = false;
    bool spec_max_k_explicit = false;
    m1infer::core::AdaptiveSpecConfig spec_k_cfg =
        m1infer::core::AdaptiveSpecConfig::qwen3next_default();
    m1infer::core::SamplingParams sampling;
    std::uint64_t seed = 0;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(std::string(flag) + " requires a value");
            }
            return args[++i];
        };
        if (a == "--model") {
            model_path = need_val("--model");
        } else if (a == "--prompt") {
            prompt = need_val("--prompt");
        } else if (a == "--prompt-file") {
            prompt_file = need_val("--prompt-file");
        } else if (a == "--prompt-tokens") {
            prompt_tokens_synth = static_cast<std::uint32_t>(std::stoul(need_val("--prompt-tokens")));
        } else if (a == "--max-tokens") {
            max_tokens = static_cast<std::uint32_t>(std::stoul(need_val("--max-tokens")));
            max_tokens_set = true;
        } else if (a == "--tier") {
            tier = need_val("--tier");
        } else if (a == "--temperature") {
            sampling.temperature = std::stof(need_val("--temperature"));
        } else if (a == "--top-k") {
            sampling.top_k = static_cast<std::uint32_t>(std::stoul(need_val("--top-k")));
        } else if (a == "--top-p") {
            sampling.top_p = std::stof(need_val("--top-p"));
        } else if (a == "--min-p") {
            sampling.min_p = std::stof(need_val("--min-p"));
        } else if (a == "--repeat-penalty") {
            sampling.repeat_penalty = std::stof(need_val("--repeat-penalty"));
        } else if (a == "--seed") {
            seed = std::stoull(need_val("--seed"));
        } else if (a == "--dump-logits") {
            dump_logits_path = need_val("--dump-logits");
        } else if (a == "--kv-f16") {
            kv_f16 = true;
        } else if (a == "--warm-prefix") {
            warm_prefix = true;
        } else if (a == "--subagent-handoff") {
            subagent_handoff = true;
        } else if (a == "--subagent-main-tokens") {
            subagent_main_tokens =
                static_cast<std::uint32_t>(std::stoul(need_val("--subagent-main-tokens")));
        } else if (a == "--subagent-sub-tokens") {
            subagent_sub_tokens =
                static_cast<std::uint32_t>(std::stoul(need_val("--subagent-sub-tokens")));
        } else if (a == "--branch-suffix") {
            branch_suffix = need_val("--branch-suffix");
        } else if (a == "--prefix-store-dir") {
            ps_dir = need_val("--prefix-store-dir");
        } else if (a == "--prefix-store-gib") {
            ps_gib = std::stod(need_val("--prefix-store-gib"));
        } else if (a == "--prefix-store-flush") {
            prefix_store_flush = true;
        } else if (a == "--prefix-store-restore") {
            prefix_store_restore = true;
        } else if (a == "--verify-parity") {
            verify_parity = true;
        } else if (a == "--cpu-oracle") {
            cpu_oracle = true;
        } else if (a == "--prefix-store-evict-test") {
            prefix_store_evict_test = true;
        } else if (a == "--prefix-store-64k-bench") {
            prefix_store_64k_bench = true;
        } else if (a == "--system-tokens") {
            system_tokens = static_cast<std::uint32_t>(std::stoul(need_val("--system-tokens")));
        } else if (a == "--chunk-size") {
            chunk_size = static_cast<std::uint32_t>(std::stoul(need_val("--chunk-size")));
            chunk_size_explicit = true;
        } else if (a == "--draft-model") {
            draft_model_path = need_val("--draft-model");
        } else if (a == "--dflash-block-size") {
            dflash_block_size = static_cast<std::uint32_t>(std::stoul(need_val("--dflash-block-size")));
        } else if (a == "--dflash-top-k") {
            dflash_top_k = static_cast<std::uint32_t>(std::stoul(need_val("--dflash-top-k")));
        } else if (a == "--config") {
            config_path = need_val("--config");
        } else if (a == "--spec-nextn") {
            spec_nextn = true;
        } else if (a == "--spec-hybrid") {
            spec_hybrid = true;
        } else if (a == "--spec-suffix") {
            spec_suffix = true;
        } else if (a == "--spec-suffix-k") {
            spec_suffix_k = static_cast<std::uint32_t>(std::stoul(need_val("--spec-suffix-k")));
        } else if (a == "--spec-k") {
            const auto k_val = static_cast<std::uint32_t>(std::stoul(need_val("--spec-k")));
            spec_k_cfg.initial_k = k_val;
            spec_k = k_val;
            spec_k_explicit = true;
        } else if (a == "--spec-min-k") {
            spec_k_cfg.min_k = static_cast<std::uint32_t>(std::stoul(need_val("--spec-min-k")));
            spec_min_k_explicit = true;
        } else if (a == "--spec-max-k") {
            spec_k_cfg.max_k = static_cast<std::uint32_t>(std::stoul(need_val("--spec-max-k")));
            spec_max_k_explicit = true;
        } else if (a == "--no-adaptive-k") {
            spec_k_cfg.enabled = false;
        } else if (std::string moe_err;
                   m1infer::cli::parse_moe_topk_option(a, args, i, moe_topk, moe_err)) {
            if (!moe_err.empty()) {
                std::cerr << "m1infer bench: " << moe_err << "\n";
                return 2;
            }
        } else {
            std::cerr << "m1infer bench: unknown option '" << a << "'\n";
            return 2;
        }
    }

    if (spec_nextn && spec_k > 3u) {
        std::cerr << "m1infer bench: --spec-k must be in 0..3 with --spec-nextn "
                     "(M = K+1 must be <= 4 for small-M verify fast path)\n";
        return 2;
    }
    if (spec_suffix && spec_suffix_k > 3u) {
        std::cerr << "m1infer bench: --spec-suffix-k must be in 0..3 "
                     "(M = K+1 must be <= 4 for small-M verify fast path)\n";
        return 2;
    }
    if (spec_suffix && spec_nextn) {
        std::cerr << "m1infer bench: --spec-suffix and --spec-nextn are mutually exclusive\n";
        return 2;
    }
    if (spec_hybrid && (spec_suffix || spec_nextn)) {
        std::cerr << "m1infer bench: --spec-hybrid is mutually exclusive with --spec-suffix and --spec-nextn\n";
        return 2;
    }
    if (spec_hybrid && spec_k > 3u) {
        std::cerr << "m1infer bench: --spec-k must be in 0..3 for --spec-hybrid "
                     "(M = K+1 must be <= 4 for small-M verify fast path)\n";
        return 2;
    }
    if (!spec_nextn && spec_k_cfg.min_k > spec_k_cfg.max_k) {
        std::cerr << "m1infer bench: --spec-min-k (" << spec_k_cfg.min_k
                  << ") must be <= --spec-max-k (" << spec_k_cfg.max_k << ")\n";
        return 2;
    }
    if (!spec_nextn && spec_k_cfg.initial_k > spec_k_cfg.max_k) {
        std::cerr << "m1infer bench: --spec-k (" << spec_k_cfg.initial_k
                  << ") must be <= --spec-max-k (" << spec_k_cfg.max_k << ")\n";
        return 2;
    }

    if (!tier.empty()) {
        std::uint32_t tier_tokens = 0;
        if (tier == "short") {
            tier_tokens = 256;
        } else if (tier == "medium") {
            tier_tokens = 1024;
        } else if (tier == "long") {
            tier_tokens = 4096;
        } else {
            std::cerr << "m1infer bench: unknown --tier '" << tier
                      << "' (choose short|medium|long)\n";
            return 2;
        }
        // --tier is the workload budget of the plain decode/throughput path.
        // Parity, prefix-store, evict/64k and sub-agent modes have fixed
        // semantics (exact-match budgets, deterministic store tests, prefix
        // restore checks), so they keep their own --max-tokens.
        const bool fixed_budget_mode =
            warm_prefix || subagent_handoff || prefix_store_flush ||
            prefix_store_restore || prefix_store_evict_test ||
            prefix_store_64k_bench || verify_parity || !dump_logits_path.empty();
        if (!max_tokens_set && !fixed_budget_mode) {
            max_tokens = tier_tokens;
        } else if (!max_tokens_set) {
            std::cout << "m1infer bench: --tier only sets the plain decode budget; "
                         "keeping max_tokens=" << max_tokens << " for this mode\n";
        }
    }

    if (const auto err = m1infer::core::validate_moe_topk_config(moe_topk)) {
        std::cerr << "m1infer bench: " << *err << "\n";
        return 2;
    }

    if (model_path.empty()) {
        std::cerr << "m1infer bench: --model <path> is required\n";
        return 2;
    }

    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file);
        if (!pf) {
            std::cerr << "m1infer bench: cannot open --prompt-file '" << prompt_file << "'\n";
            return 1;
        }
        prompt.assign(std::istreambuf_iterator<char>(pf), std::istreambuf_iterator<char>());
    }

    try {
        const auto bench_pack = m1infer::weights::WeightPack::open(model_path);
        // Validate --subagent-handoff once against the resolved architecture
        // instead of repeating the same guard in every model branch. The
        // qwen35 dense path and qwen4exp (runner-owned Qwen4ExpPrefixPool)
        // own the paged PrefixPool the scenario needs.
        if (subagent_handoff && bench_pack.architecture() != "qwen35" &&
            bench_pack.architecture() != "qwen4exp") {
            std::cerr << "m1infer bench: --subagent-handoff is not wired for "
                      << bench_pack.architecture()
                      << " (wired for the qwen35 dense and qwen4exp bench paths)\n";
            return 2;
        }
        if (moe_topk.enabled() && bench_pack.architecture() != "qwen35moe") {
            std::cerr << "m1infer bench: --moe-top-k/--moe-top-p is currently only "
                         "supported on Qwen3.5/3.6 MoE runners (got "
                      << bench_pack.architecture() << ")\n";
            return 2;
        }
        if (bench_pack.architecture() == "qwen4exp") {
            // qwen4exp benchmarks the Metal Expert-Streamed runner by default
            // (#88): the CPU tracer is the reference/parity oracle, not the
            // measured path. --cpu-oracle selects the tracer explicitly.
            // Warm Prefix / PrefixStore / sub-agent modes run on the runner's
            // owned Qwen4ExpPrefixPool (the Prefix State path serve uses), so
            // they are only available on the Metal runner with Q8_0 KV Pages.
            if (prefix_store_evict_test || prefix_store_64k_bench) {
                std::cerr << "m1infer bench: --prefix-store-evict-test / "
                             "--prefix-store-64k-bench are not wired for qwen4exp\n";
                return 2;
            }
            const bool q4_prefix_mode = warm_prefix || subagent_handoff ||
                                        prefix_store_flush || prefix_store_restore;
            if (subagent_handoff && (prefix_store_flush || prefix_store_restore)) {
                std::cerr << "m1infer bench: --subagent-handoff cannot be combined with "
                             "--prefix-store-flush/--prefix-store-restore\n";
                return 2;
            }
            if (q4_prefix_mode && kv_f16) {
                std::cerr << "m1infer bench: qwen4exp Prefix State requires Q8_0 KV "
                             "Pages; drop --kv-f16\n";
                return 2;
            }
            if (q4_prefix_mode && cpu_oracle) {
                std::cerr << "m1infer bench: qwen4exp warm modes run on the Metal "
                             "Expert-Streamed runner; drop --cpu-oracle\n";
                return 2;
            }
            if (!draft_model_path.empty() && cpu_oracle) {
                std::cerr << "m1infer bench: qwen4exp --draft-model runs on the Metal "
                             "Expert-Streamed runner; drop --cpu-oracle\n";
                return 2;
            }
            if (!draft_model_path.empty() && q4_prefix_mode) {
                std::cerr << "m1infer bench: --draft-model cannot be combined with "
                             "qwen4exp warm/prefix modes\n";
                return 2;
            }
            if (!draft_model_path.empty() && (spec_nextn || spec_hybrid)) {
                std::cerr << "m1infer bench: --draft-model is mutually exclusive with "
                             "--spec-nextn / --spec-hybrid on qwen4exp\n";
                return 2;
            }
            const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_weight_pack(bench_pack);
            std::vector<std::int32_t> prompt_ids;
            if (prompt_tokens_synth > 0) {
                prompt_ids.resize(prompt_tokens_synth);
                for (std::uint32_t i = 0; i < prompt_tokens_synth; ++i) {
                    prompt_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
            } else {
                prompt_ids = tokenizer.encode(prompt, /*parse_special=*/true);
            }
            if (prompt_ids.empty()) {
                std::cerr << "m1infer bench: prompt tokenized to 0 tokens\n";
                return 1;
            }
            if (const std::int32_t im_end = tokenizer.token_to_id("<|im_end|>"); im_end >= 0) {
                sampling.stop_tokens.push_back(im_end);
            }

            // Shared generation driver: both runners expose
            // eval_logits_f32(span, state, start_pos) and a monotonic position.
            auto run_generate = [&](auto& runner, auto& state, auto&& position,
                                    double load_ms, auto&& cache_stats) {
                if (runner.config().eos_token_id >= 0) {
                    sampling.stop_tokens.push_back(runner.config().eos_token_id);
                }
                const auto t_prefill0 = std::chrono::steady_clock::now();
                const auto logits = runner.eval_logits_f32(prompt_ids, state, 0);
                const auto t_prefill1 = std::chrono::steady_clock::now();
                const double prefill_ms =
                    std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
                if (!write_logits_file(dump_logits_path, logits)) return 1;

                BenchDriver driver(sampling, seed, max_tokens);
                auto& sampler = driver.sampler();
                const auto decoded = driver.decode(
                    prompt_ids,
                    [&](std::span<const std::int32_t> recent)
                        -> std::optional<m1infer::core::SampleResult> {
                        return sampler.from_logits(logits, recent);
                    },
                    [&](std::int32_t token, std::uint32_t pos,
                        std::span<const std::int32_t> recent) {
                        const std::int32_t one[1] = {token};
                        return sampler.from_logits(
                            runner.eval_logits_f32(
                                std::span<const std::int32_t>(one, 1), state, pos),
                            recent);
                    },
                    [] {});
                (void)position; // position is implied by the prompt length
                const auto& generated = decoded.generated;
                const double decode_ms = decoded.decode_ms;
                const double prompt_tps = prefill_ms > 0.0
                                              ? static_cast<double>(prompt_ids.size()) * 1000.0 /
                                                    prefill_ms
                                              : 0.0;
                const double decode_tps =
                    decode_ms > 0.0 && !generated.empty()
                        ? static_cast<double>(generated.size()) * 1000.0 / decode_ms
                        : 0.0;
                const std::string gen_text =
                    tokenizer.decode(generated, /*skip_special_tokens=*/false);
                std::cout << std::fixed << std::setprecision(2)
                          << "model=" << model_path
                          << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                          << " prompt_n=" << prompt_ids.size()
                          << " predicted_n=" << generated.size()
                          << " prefill_ms=" << prefill_ms
                          << " prompt_per_second=" << prompt_tps
                          << " decode_ms=" << decode_ms
                          << " predicted_per_second=" << decode_tps
                          << " load_ms=" << load_ms << cache_stats() << "\n";
                print_ids_line("prompt_token_ids", prompt_ids);
                print_ids_line("generated_token_ids", generated);
                std::cout << "generated_text=" << gen_text << "\n";
                return 0;
            };

            const std::uint32_t max_seq =
                static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 16u;
            if (cpu_oracle) {
                const auto t_load0 = std::chrono::steady_clock::now();
                m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
                m1infer::core::Qwen4ExpRunner runner(bench_pack);
                const double load_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - t_load0)
                                           .count();
                auto state = runner.create_forward_state(max_seq);
                state.kv_f16 = kv_f16;
                return run_generate(runner, state,
                                    [](auto& s) { return s.n_tokens; }, load_ms,
                                    [] { return std::string(); });
            }

            const auto t_load0 = std::chrono::steady_clock::now();
            m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
            std::optional<m1infer::weights::WeightPack> draft_pack;
            std::optional<m1infer::core::DFlash2Config> dflash_cfg;
            std::optional<m1infer::core::DFlash2RuntimeConfig> dflash_runtime_cfg;
            m1infer::core::DFlash2CompanionBudgetReservation dflash_reservation;
            std::unique_ptr<m1infer::core::DFlash2Runner> dflash_runner;
            m1infer::core::HiddenStateTap dflash_tap;
            bool is_dflash2_draft = false;
            std::uint64_t draft_ledger_bytes = 0;
            if (!draft_model_path.empty()) {
                draft_pack.emplace(m1infer::weights::WeightPack::open(draft_model_path));
                if (!m1infer::core::is_dflash2_weight_pack(*draft_pack)) {
                    std::cerr << "m1infer bench: qwen4exp draft model '" << draft_model_path
                              << "' is not a DFlash2 pack (arch="
                              << draft_pack->architecture() << ")\n";
                    return 2;
                }
                is_dflash2_draft = true;
                auto df_cfg = m1infer::core::DFlash2Config::from_weight_pack(*draft_pack);
                if (df_cfg.swa_window > 512u) df_cfg.swa_window = 512u;
                const std::uint32_t runner_max_rows = std::max<std::uint32_t>(
                    df_cfg.block_size,
                    m1infer::core::AdaptiveSpecConfig::dflash2_default().max_k + 1u);
                try {
                    dflash_runtime_cfg = m1infer::core::resolve_dflash2_runtime_config({
                        .cli_block_size = dflash_block_size,
                        .entry_block_size = std::nullopt,
                        .ckpt_max_block_size = df_cfg.block_size,
                        .runner_max_verify_rows = runner_max_rows,
                        .cli_top_k = dflash_top_k,
                        .entry_top_k = std::nullopt,
                        .ckpt_max_top_k = df_cfg.selector_top_k,
                    });
                } catch (const std::invalid_argument& e) {
                    std::cerr << "m1infer bench: " << e.what() << "\n";
                    return 2;
                }
                const std::uint64_t df_weights_bytes =
                    m1infer::core::dflash2_aligned_weights_bytes(*draft_pack);
                const auto est = m1infer::core::estimate_dflash2_companion_bytes(
                    df_cfg, df_weights_bytes);
                dflash_reservation.reserve(ledger, est);
                draft_ledger_bytes = est.total_bytes();
                dflash_cfg.emplace(std::move(df_cfg));
            }
            m1infer::core::ExpertStreamedLoadOptions lopts;
            lopts.elastic_staging = true;
            lopts.enable_soa_repack = true;
            // The PLE table is the second NVMe stream: never pin it dense.
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            auto pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger, lopts);

            std::vector<std::uint8_t> ple_backing;
            std::unique_ptr<m1infer::core::PleTableCache> ple_cache;
            {
                // The weights module owns the table geometry; the cache only
                // adds its own slicing policy on top.
                const auto geometry =
                    m1infer::weights::ple_table_geometry(bench_pack);
                if (geometry.valid()) {
                    constexpr std::uint64_t kCacheBytes =
                        m1infer::core::kPleCacheBytes;
                    const auto layout = m1infer::core::PleTableLayout::from_geometry(
                        geometry, static_cast<std::uint32_t>(std::max<std::uint64_t>(
                                      1, m1infer::core::kPleSlotTargetBytes /
                                             geometry.row_bytes)));
                    const std::uint64_t capacity = layout.capacity_bytes(kCacheBytes);
                    ple_backing.assign(static_cast<std::size_t>(capacity), 0);
                    ple_cache = std::make_unique<m1infer::core::PleTableCache>(
                        layout, ple_backing.data(), capacity, ledger);
                }
            }

            m1infer::core::Qwen4ExpMetalRunnerOptions ropts;
            ropts.shader_dir = globals.shader_dir;
            ropts.no_shader_cache = globals.no_shader_cache;
            const std::uint32_t q4_chunk =
                resolve_chunk_size(m1infer::core::ResidencyMode::ExpertStreamed);
            ropts.max_chunk_tokens = q4_chunk;
            ropts.kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                   : m1infer::metal::KvQuantType::Q8_0;
            if (q4_prefix_mode) {
                // Size the runner-owned Prefix State pool for every branch the
                // warm / sub-agent scenario keeps live at once (main prefix,
                // sub-agent prompt and their decode tails). The pool can grow,
                // but starting big enough avoids a ledger re-reservation in
                // the middle of a measured turn.
                const std::uint32_t main_len =
                    std::max<std::uint32_t>(512, subagent_main_tokens);
                const std::uint32_t sub_len =
                    std::max<std::uint32_t>(256, subagent_sub_tokens);
                const std::uint32_t span =
                    subagent_handoff
                        ? main_len + sub_len + 2u * max_tokens + 4096u
                        : static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
                ropts.prefix_pool_pages = std::max<std::uint32_t>(
                    64, ((span + 255u) / 256u) * 2u + 16u);
            }
            const double load_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_load0)
                                       .count();
            auto stats_line = [&pool] {
                const auto st = pool.expert_cache().stats();
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              " expert_cache_hits=%llu expert_cache_misses=%llu"
                              " expert_cache_hit_rate=%.4f",
                              static_cast<unsigned long long>(st.hits),
                              static_cast<unsigned long long>(st.misses), st.hit_rate());
                return std::string(buf);
            };
            // Store config used once the runner-owned PrefixPool is wrapped by
            // PrefixState below (flushed & detached before runner teardown).
            m1infer::core::PrefixStateStoreConfig q4_store_cfg;
            if (q4_prefix_mode) {
                if (!ps_dir.empty()) q4_store_cfg.store_dir = ps_dir;
                q4_store_cfg.max_bytes =
                    static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                q4_store_cfg.model_file_fingerprint =
                    m1infer::core::PrefixState::compute_model_fingerprint(model_path);
            }
            int rc = 0;
            {
                // The runner owns the Prefix State pool; destroy it before the
                // pool and PLE cache so the ledger really returns to zero.
                m1infer::core::Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
                if (ple_cache) runner.attach_ple_cache(ple_cache.get());
                if (is_dflash2_draft && draft_pack.has_value() && dflash_cfg.has_value()) {
                    runner.set_nextn_enabled(false);
                    const auto* emb_tv = pool.find_tensor("token_embd.weight");
                    const auto* out_tv = pool.find_tensor("output.weight");
                    if (emb_tv == nullptr || out_tv == nullptr) {
                        throw std::runtime_error(
                            "m1infer bench: qwen4exp pool missing token_embd.weight or "
                            "output.weight for DFlash 2");
                    }
                    auto to_qt = [](m1infer::weights::GgmlType t) -> m1infer::metal::QuantType {
                        switch (t) {
                            case m1infer::weights::GgmlType::F32:
                                return m1infer::metal::QuantType::F32;
                            case m1infer::weights::GgmlType::F16:
                                return m1infer::metal::QuantType::F16;
                            case m1infer::weights::GgmlType::Q5_0:
                                return m1infer::metal::QuantType::Q5_0;
                            case m1infer::weights::GgmlType::Q8_0:
                                return m1infer::metal::QuantType::Q8_0;
                            case m1infer::weights::GgmlType::Q4_K:
                                return m1infer::metal::QuantType::Q4_K;
                            case m1infer::weights::GgmlType::Q5_K:
                                return m1infer::metal::QuantType::Q5_K;
                            case m1infer::weights::GgmlType::Q6_K:
                                return m1infer::metal::QuantType::Q6_K;
                            case m1infer::weights::GgmlType::IQ4_XS:
                                return m1infer::metal::QuantType::IQ4_XS;
                            case m1infer::weights::GgmlType::IQ4_NL:
                                return m1infer::metal::QuantType::IQ4_NL;
                            default:
                                return m1infer::metal::QuantType::Q8_0;
                        }
                    };
                    dflash_reservation.release();
                    dflash_tap.allocate(&ledger, dflash_cfg->target_layer_ids,
                                        dflash_cfg->block_size, dflash_cfg->d_model);
                    m1infer::core::SharedTargetViews views;
                    views.token_embd_buf = pool.dense_buffer().native_buffer();
                    views.token_embd_offset = emb_tv->buffer_offset;
                    views.token_embd_type = to_qt(emb_tv->descriptor.type);
                    views.output_buf = pool.dense_buffer().native_buffer();
                    views.output_offset = out_tv->buffer_offset;
                    views.output_type = to_qt(out_tv->descriptor.type);
                    views.vocab_size = dflash_cfg->vocab_size;
                    views.d_model = dflash_cfg->d_model;
                    m1infer::core::DFlash2RunnerOptions dopts;
                    dopts.shader_dir = globals.shader_dir;
                    dopts.no_shader_cache = globals.no_shader_cache;
                    dflash_runner = std::make_unique<m1infer::core::DFlash2Runner>(
                        *draft_pack, views, &ledger, dopts);
                    if (dflash_runtime_cfg.has_value() && dflash_runtime_cfg->top_k > 0u) {
                        dflash_runner->set_selector_top_k(dflash_runtime_cfg->top_k);
                    }
                    runner.set_hidden_state_tap(&dflash_tap);
                    draft_ledger_bytes =
                        dflash_runner->memory_bytes() + dflash_tap.reserved_bytes();
                    draft_pack.reset();
                }
                struct Q4DraftReleaseGuard {
                    m1infer::core::Qwen4ExpMetalRunner* runner;
                    std::unique_ptr<m1infer::core::DFlash2Runner>* dflash_runner;
                    m1infer::core::HiddenStateTap* dflash_tap;
                    m1infer::core::DFlash2CompanionBudgetReservation* dflash_reservation;
                    ~Q4DraftReleaseGuard() {
                        if (*dflash_runner) {
                            runner->set_hidden_state_tap(nullptr);
                            dflash_tap->release();
                            dflash_runner->reset();
                        }
                        dflash_reservation->release();
                    }
                } q4_draft_guard{&runner, &dflash_runner, &dflash_tap, &dflash_reservation};
                if (!q4_prefix_mode && dflash_runner && dump_logits_path.empty()) {
                    if (runner.config().eos_token_id >= 0) {
                        sampling.stop_tokens.push_back(runner.config().eos_token_id);
                    }
                    const auto& dflt_k = m1infer::core::AdaptiveSpecConfig::dflash2_default();
                    const std::uint32_t eff_block_size =
                        dflash_runtime_cfg.has_value() ? dflash_runtime_cfg->block_size
                                                       : dflash_runner->config().block_size;
                    std::uint32_t eff_max_k = dflash_runner->config().max_draft_tokens();
                    if (eff_block_size > 1u && eff_block_size - 1u < eff_max_k) {
                        eff_max_k = eff_block_size - 1u;
                    }
                    if (spec_k_explicit && spec_k > 0u && spec_k < eff_max_k) {
                        eff_max_k = spec_k;
                    } else if (spec_max_k_explicit && spec_k_cfg.max_k > 0u &&
                               spec_k_cfg.max_k < eff_max_k) {
                        eff_max_k = spec_k_cfg.max_k;
                    }
                    auto acfg_override = dflt_k;
                    acfg_override.initial_k =
                        spec_k_explicit ? std::min(spec_k, eff_max_k) : eff_max_k;
                    acfg_override.max_k = eff_max_k;
                    acfg_override.min_k =
                        spec_min_k_explicit ? std::min(spec_k_cfg.min_k, eff_max_k) : eff_max_k;
                    acfg_override.enabled = spec_k_cfg.enabled;
                    const auto acfg = m1infer::core::resolve_spec_config(acfg_override, dflt_k);
                    m1infer::core::SuffixDrafterConfig scfg =
                        m1infer::core::DFlash2Speculator::default_suffix_config();
                    scfg.max_k = acfg.max_k;
                    const auto is_stop = [&](std::int32_t tok) {
                        return std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                         tok) != sampling.stop_tokens.end();
                    };

                    auto state = runner.create_state(max_seq, ropts.kv_type);
                    const auto cache_stats_before_prefill = pool.expert_cache().stats();
                    const auto t_p0 = std::chrono::steady_clock::now();
                    const auto first_logits = runner.eval_logits_f32(prompt_ids, state, 0);
                    const double prefill_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_p0)
                            .count();
                    const auto cache_stats_after_prefill = pool.expert_cache().stats();

                    std::vector<std::int32_t> generated;
                    generated.reserve(max_tokens);
                    m1infer::core::DFlash2SpecStats df_stats{};
                    const auto t_dec0 = std::chrono::steady_clock::now();
                    if (max_tokens > 0) {
                        BenchSampler sampler(sampling, seed);
                        const auto first_tok = sampler.from_logits(first_logits, prompt_ids);
                        generated.push_back(first_tok.token_id);
                        if (!is_stop(first_tok.token_id) && generated.size() < max_tokens) {
                            // Do not pass cumulative ExpertCache* to AdaptiveDraftController:
                            // cold prefill misses would clamp K=5 -> K=1 on round 1.
                            m1infer::core::Qwen4ExpDFlash2TargetAdapter target_adapter(
                                runner, state, acfg.max_k + 1u, nullptr);
                            m1infer::core::DFlash2RunnerAdapter draft_adapter(
                                *dflash_runner, dflash_tap);
                            m1infer::core::DFlash2Speculator spec(
                                target_adapter, draft_adapter, acfg, scfg);
                            spec.reset(prompt_ids, first_tok.token_id);
                            DFlash2BenchAdapter round_adapter(spec, &pool.expert_cache());
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap =
                                static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.stop_tokens = sampling.stop_tokens;
                            tcfg.max_draft_k = acfg.max_k;
                            tcfg.log_opts = {
                                "qwen4exp-dflash2", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(round_adapter, tcfg, tcbs);
                            df_stats = spec.dflash2_stats();
                        }
                    }
                    const double decode_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_dec0)
                            .count();
                    const auto cache_stats = pool.expert_cache().stats();
                    const double decode_tps =
                        decode_ms > 0.0
                            ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                            : 0.0;
                    const std::string gen_text =
                        tokenizer.decode(generated, /*skip_special_tokens=*/false);
                    std::cout << std::fixed << std::setprecision(2)
                              << "model=" << model_path << " mode=spec_qwen4exp_dflash2"
                              << " draft_model=" << draft_model_path
                              << " draft_ledger_bytes=" << draft_ledger_bytes
                              << " dflash_block_size=" << eff_block_size
                              << " dflash_top_k=" << dflash_runner->config().selector_top_k
                              << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                              << " prompt_n=" << prompt_ids.size()
                              << " predicted_n=" << generated.size()
                              << " prefill_ms=" << prefill_ms
                              << " decode_ms=" << decode_ms
                              << " predicted_per_second=" << decode_tps
                              << " load_ms=" << load_ms
                              << " spec_rounds=" << df_stats.rounds
                              << " spec_drafted=" << df_stats.drafted_tokens
                              << " spec_accepted=" << df_stats.accepted_tokens
                              << " spec_accept_rate=" << std::setprecision(4)
                              << df_stats.acceptance_rate()
                              << " spec_tok_per_round=" << std::setprecision(3)
                              << df_stats.tokens_per_round()
                              << std::setprecision(2)
                              << " spec_draft_ms=" << df_stats.draft_ms
                              << " spec_verify_ms=" << df_stats.verify_ms
                              << " spec_rollback_ms=" << df_stats.rollback_ms
                              << " expert_cache_hits=" << cache_stats.hits
                              << " expert_cache_misses=" << cache_stats.misses
                              << " expert_cache_hit_rate=" << std::setprecision(4)
                              << cache_stats.hit_rate()
                              << cache_phase_stats("prefill", cache_stats_before_prefill,
                                                   cache_stats_after_prefill)
                              << cache_phase_stats("decode", cache_stats_after_prefill,
                                                   cache_stats)
                              << "\n";
                    print_ids_line("prompt_token_ids", prompt_ids);
                    print_ids_line("generated_token_ids", generated);
                    std::cout << "generated_text=" << gen_text << "\n";
                } else if (!q4_prefix_mode && (spec_nextn || spec_hybrid)) {
                    const auto* out_tv = pool.find_tensor("output.weight");
                    const std::uint8_t* ext_out =
                        out_tv != nullptr
                            ? (static_cast<const std::uint8_t*>(pool.dense_buffer().contents()) +
                               out_tv->buffer_offset)
                            : nullptr;
                    m1infer::core::Qwen4ExpNextnHead nextn_head(
                        runner.weights(),
                        m1infer::core::Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
                        ext_out);
                    auto state = runner.create_state(max_seq, ropts.kv_type);
                    std::vector<std::int32_t> generated;
                    generated.reserve(max_tokens);
                    double ttft_ms = 0.0;
                    double decode_ms = 0.0;

                    if (spec_hybrid) {
                        m1infer::core::Qwen4ExpHybridSpecConfig hcfg;
                        hcfg.adaptive.enabled = spec_k_cfg.enabled;
                        hcfg.adaptive.max_k = spec_k;
                        hcfg.max_draft_k = spec_k;
                        hcfg.suffix.max_k = spec_k;
                        m1infer::core::Qwen4ExpHybridSpecSession spec(runner, nextn_head, hcfg);
                        auto mtp_state = runner.create_nextn_state(max_seq);

                        std::vector<float> prompt_streams;
                        const auto t_p0 = std::chrono::steady_clock::now();
                        const auto first_logits = runner.eval_logits_and_streams_f32(
                            prompt_ids, state, 0, prompt_streams);
                        spec.prefill(prompt_ids, prompt_streams, mtp_state);
                        const auto t_p1 = std::chrono::steady_clock::now();
                        ttft_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

                        std::int32_t next_tok = m1infer::core::spec_argmax(first_logits);
                        if (max_tokens > 0) generated.push_back(next_tok);

                        const auto t_d0 = std::chrono::steady_clock::now();
                        if (generated.size() < max_tokens) {
                            Qwen4ExpBenchAdapter adapter(spec, state, mtp_state, next_tok);
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.max_draft_k = spec_k;
                            tcfg.log_opts = {"qwen4-hybrid", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(adapter, tcfg, tcbs);
                        }
                        const auto t_d1 = std::chrono::steady_clock::now();
                        decode_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                        const double decode_tok_s =
                            decode_ms > 0.0
                                ? (static_cast<double>(generated.size() > 1 ? generated.size() - 1 : 0) /
                                   (decode_ms / 1000.0))
                                : 0.0;
                        const auto& hs = spec.stats();
                        std::cout << std::fixed << std::setprecision(2)
                                  << "mode=spec_hybrid"
                                  << " load_ms=" << load_ms
                                  << " ttft_ms=" << ttft_ms
                                  << " decode_ms=" << decode_ms
                                  << " decode_tok_s=" << decode_tok_s
                                  << " predicted_n=" << generated.size()
                                  << " spec_k_max=" << spec_k
                                  << " drafter_mib="
                                  << (static_cast<double>(spec.drafter_memory_bytes()) /
                                      (1024.0 * 1024.0))
                                  << " replay_mib="
                                  << (static_cast<double>(runner.replay_rollback().storage_bytes()) /
                                      (1024.0 * 1024.0))
                                  << " rounds=" << hs.rounds
                                  << " suffix_hit_rounds=" << hs.suffix_hit_rounds
                                  << " nextn_draft_rounds=" << hs.nextn_draft_rounds
                                  << " fallback_rounds=" << hs.fallback_rounds
                                  << " spec_drafted=" << hs.drafted_tokens
                                  << " spec_accepted=" << hs.accepted_tokens
                                  << " spec_accept_rate=" << (hs.acceptance_rate() * 100.0) << "%"
                                  << " spec_tok_per_step=" << hs.tokens_per_round()
                                  << " spec_rollbacks=" << hs.rollbacks
                                  << " draft_ms=" << hs.draft_ms
                                  << " verify_ms=" << hs.verify_ms
                                  << " rollback_ms=" << hs.rollback_ms
                                  << "\n";
                    } else if (runner.has_nextn_body()) {
                        m1infer::core::AdaptiveSpecConfig acfg;
                        acfg.enabled = spec_k_cfg.enabled;
                        acfg.max_k = spec_k;
                        m1infer::core::Qwen4ExpSpeculativeSession spec(runner, nextn_head, acfg);
                        auto mtp_state = runner.create_nextn_state(max_seq);

                        std::vector<float> prompt_streams;
                        const auto t_p0 = std::chrono::steady_clock::now();
                        const auto first_logits = runner.eval_logits_and_streams_f32(
                            prompt_ids, state, 0, prompt_streams);
                        spec.prefill_nextn(prompt_ids, prompt_streams, mtp_state);
                        const auto t_p1 = std::chrono::steady_clock::now();
                        ttft_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

                        std::int32_t next_tok = m1infer::core::spec_argmax(first_logits);
                        if (max_tokens > 0) generated.push_back(next_tok);

                        const auto t_d0 = std::chrono::steady_clock::now();
                        if (generated.size() < max_tokens) {
                            Qwen4ExpBenchAdapter adapter(spec, state, mtp_state, next_tok);
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.max_draft_k = spec_k;
                            tcfg.log_opts = {"qwen4-nextn-metal", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(adapter, tcfg, tcbs);
                        }
                        const auto t_d1 = std::chrono::steady_clock::now();
                        decode_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                        const double decode_tok_s =
                            decode_ms > 0.0
                                ? (static_cast<double>(generated.size() > 1 ? generated.size() - 1 : 0) /
                                   (decode_ms / 1000.0))
                                : 0.0;
                        const auto& ss = spec.stats();
                        std::cout << std::fixed << std::setprecision(2)
                                  << "mode=spec_nextn_metal"
                                  << " load_ms=" << load_ms
                                  << " ttft_ms=" << ttft_ms
                                  << " decode_ms=" << decode_ms
                                  << " decode_tok_s=" << decode_tok_s
                                  << " predicted_n=" << generated.size()
                                  << " spec_k_max=" << spec_k
                                  << " spec_k_final=" << ss.final_k
                                  << " spec_steps=" << ss.steps
                                  << " spec_drafted=" << ss.drafted
                                  << " spec_accepted=" << ss.accepted
                                  << " spec_accept_rate=" << (ss.accept_rate() * 100.0) << "%"
                                  << " spec_tok_per_step=" << ss.tokens_per_step()
                                  << " spec_rollbacks=" << ss.rollbacks
                                  << "\n";
                    } else {
                        m1infer::core::AdaptiveSpecConfig acfg;
                        acfg.enabled = spec_k_cfg.enabled;
                        acfg.max_k = spec_k;
                        m1infer::core::Qwen4ExpSpeculativeSession spec(runner, nextn_head, acfg);
                        auto mtp_state = nextn_head.create_state(max_seq);

                        std::vector<float> prompt_streams;
                        const auto t_p0 = std::chrono::steady_clock::now();
                        const auto first_logits = runner.eval_logits_and_streams_f32(
                            prompt_ids, state, 0, prompt_streams);
                        spec.prefill_nextn(prompt_ids, prompt_streams, mtp_state);
                        const auto t_p1 = std::chrono::steady_clock::now();
                        ttft_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

                        std::int32_t next_tok = m1infer::core::spec_argmax(first_logits);
                        if (max_tokens > 0) generated.push_back(next_tok);

                        const auto t_d0 = std::chrono::steady_clock::now();
                        if (generated.size() < max_tokens) {
                            Qwen4ExpBenchAdapter adapter(spec, state, mtp_state, next_tok);
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.max_draft_k = spec_k;
                            tcfg.log_opts = {"qwen4-nextn-cpu", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(adapter, tcfg, tcbs);
                        }
                        const auto t_d1 = std::chrono::steady_clock::now();
                        decode_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
                        const double decode_tok_s =
                            decode_ms > 0.0
                                ? (static_cast<double>(generated.size() > 1 ? generated.size() - 1 : 0) /
                                   (decode_ms / 1000.0))
                                : 0.0;
                        const auto& ss = spec.stats();
                        std::cout << std::fixed << std::setprecision(2)
                                  << "mode=spec_nextn_cpu"
                                  << " load_ms=" << load_ms
                                  << " ttft_ms=" << ttft_ms
                                  << " decode_ms=" << decode_ms
                                  << " decode_tok_s=" << decode_tok_s
                                  << " predicted_n=" << generated.size()
                                  << " spec_k_max=" << spec_k
                                  << " spec_k_final=" << ss.final_k
                                  << " spec_steps=" << ss.steps
                                  << " spec_drafted=" << ss.drafted
                                  << " spec_accepted=" << ss.accepted
                                  << " spec_accept_rate=" << (ss.accept_rate() * 100.0) << "%"
                                  << " spec_tok_per_step=" << ss.tokens_per_step()
                                  << " spec_rollbacks=" << ss.rollbacks
                                  << "\n";
                    }

                    if (verify_parity) {
                        auto ref_state = runner.create_state(max_seq, ropts.kv_type);
                        const auto ref_first = runner.eval_logits_f32(prompt_ids, ref_state, 0);
                        std::vector<std::int32_t> ref_gen;
                        ref_gen.reserve(max_tokens);
                        std::int32_t rt = m1infer::core::spec_argmax(ref_first);
                        if (max_tokens > 0) ref_gen.push_back(rt);
                        while (ref_gen.size() < max_tokens) {
                            const std::int32_t one[1] = {rt};
                            const auto rl = runner.eval_logits_f32(
                                std::span<const std::int32_t>(one, 1),
                                ref_state, ref_state.prefix.current_seq_len);
                            rt = m1infer::core::spec_argmax(rl);
                            ref_gen.push_back(rt);
                        }
                        bool exact = (ref_gen == generated);
                        std::size_t first_mismatch = ref_gen.size();
                        for (std::size_t i = 0; i < std::min(ref_gen.size(), generated.size()); ++i) {
                            if (ref_gen[i] != generated[i]) {
                                first_mismatch = i;
                                break;
                            }
                        }
                        std::cout << "spec_parity=" << (exact ? "PASS" : "FAIL")
                                  << " compared=" << generated.size()
                                  << " first_mismatch=" << first_mismatch << "\n";
                        if (!exact) rc = 1;
                    }
                    std::cout << stats_line() << "\n";
                } else if (!q4_prefix_mode) {
                    auto state = runner.create_state(max_seq, ropts.kv_type);
                    rc = run_generate(
                        runner, state,
                        [](auto& s) { return static_cast<std::uint32_t>(s.tokens.size()); },
                        load_ms, stats_line);
                } else {
                    // Warm Prefix / PrefixStore / Sub-agent handoff (#99) over
                    // the runner-owned pool wrapped by PrefixState.
                    auto& ppool = runner.prefix_pool();
                    auto pstate = m1infer::core::PrefixState::wrap(&ppool, &ledger);
                    pstate->open_store(q4_store_cfg);
                    struct Q4StoreDetachGuard {
                        m1infer::core::PrefixState* s;
                        ~Q4StoreDetachGuard() {
                            s->spill_all(false);
                            s->detach_store();
                        }
                    } q4_store_guard{pstate.get()};

                    // Decode one turn through the runner's pinned decode
                    // continuation: the first decoded token pins the committed
                    // prefix branch and the tail is committed on finish.
                    auto decode_turn = [&](m1infer::core::Qwen4ExpMetalState& st,
                                           std::span<const std::int32_t> ctx,
                                           const std::vector<float>& logits,
                                           std::uint64_t branch_id) {
                        BenchDriver driver(sampling, seed, max_tokens);
                        auto& sampler = driver.sampler();
                        bool decode_started = false;
                        auto decoded = driver.decode(
                            std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                            [&](std::span<const std::int32_t> rec)
                                -> std::optional<m1infer::core::SampleResult> {
                                return sampler.from_logits(logits, rec);
                            },
                            [&](std::int32_t token, std::uint32_t,
                                std::span<const std::int32_t> rec) {
                                if (!decode_started) {
                                    runner.begin_decode(st, branch_id);
                                    decode_started = true;
                                }
                                return sampler.from_logits(runner.decode_step(token, st),
                                                           rec);
                            },
                            [] {});
                        if (decode_started) runner.finish_decode(st);
                        return decoded.generated;
                    };

                    // Cold decode continuation for the warm-vs-cold parity
                    // reference (no Prefix branch pinning).
                    auto decode_cold = [&](m1infer::core::Qwen4ExpMetalState& st,
                                           std::span<const std::int32_t> ctx,
                                           const std::vector<float>& logits) {
                        BenchDriver driver(sampling, seed, max_tokens);
                        auto& sampler = driver.sampler();
                        return driver
                            .decode(
                                std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                                [&](std::span<const std::int32_t> rec)
                                    -> std::optional<m1infer::core::SampleResult> {
                                    return sampler.from_logits(logits, rec);
                                },
                                [&](std::int32_t token, std::uint32_t pos,
                                    std::span<const std::int32_t> rec) {
                                    const std::int32_t one[1] = {token};
                                    return sampler.from_logits(
                                        runner.eval_logits_f32(
                                            std::span<const std::int32_t>(one, 1), st, pos),
                                        rec);
                                },
                                [] {})
                            .generated;
                    };

                    if (subagent_handoff) {
                        // Sub-agent handoff scenario (#95) on qwen4exp: build
                        // the main prefix, spill it to the Prefix Store, run
                        // one sub-agent turn on a separate prompt, restore the
                        // main prefix, then run one warm main turn. The
                        // restored turn must evaluate only the suffix plus the
                        // new turn, never the whole prefix.
                        const std::uint32_t main_len =
                            std::max<std::uint32_t>(512, subagent_main_tokens);
                        const std::uint32_t sub_len =
                            std::max<std::uint32_t>(256, subagent_sub_tokens);
                        const std::uint32_t suffix_len = 64;

                        std::vector<std::int32_t> main_prefix(main_len);
                        for (std::uint32_t i = 0; i < main_len; ++i) {
                            main_prefix[i] = static_cast<std::int32_t>(100 + (i % 1000));
                        }
                        auto with_suffix = [&](std::uint32_t base) {
                            auto ids = main_prefix;
                            for (std::uint32_t i = 0; i < suffix_len; ++i) {
                                ids.push_back(static_cast<std::int32_t>(base + i));
                            }
                            return ids;
                        };
                        const auto main_seed = with_suffix(2000);
                        const auto main_before = with_suffix(3000);
                        const auto main_after = with_suffix(4000);
                        std::vector<std::int32_t> sub_prompt(sub_len);
                        for (std::uint32_t i = 0; i < sub_len; ++i) {
                            sub_prompt[i] = static_cast<std::int32_t>(7000 + (i % 1000));
                        }

                        auto warm_st = runner.create_state(
                            main_len + suffix_len + max_tokens + 2048u, ropts.kv_type);
                        auto sub_st = runner.create_state(
                            sub_len + max_tokens + 2048u, ropts.kv_type);

                        auto run_turn = [&](const char* label,
                                            std::span<const std::int32_t> ids,
                                            std::uint64_t branch_id,
                                            std::uint32_t sys_prefix_len,
                                            m1infer::core::Qwen4ExpMetalState& st,
                                            m1infer::core::Qwen4ExpWarmResult* out) {
                            m1infer::core::Qwen4ExpWarmOptions wopts;
                            wopts.branch_id = branch_id;
                            wopts.system_prefix_len = sys_prefix_len;
                            wopts.chunk_tokens = q4_chunk;
                            wopts.capture_turn_tip = true;
                            m1infer::core::Qwen4ExpWarmResult wres;
                            const auto t0 = std::chrono::steady_clock::now();
                            const auto logits = runner.eval_logits_f32_warm(
                                ids, st, wopts, &wres);
                            const auto t1 = std::chrono::steady_clock::now();
                            const double ttft_ms =
                                std::chrono::duration<double, std::milli>(t1 - t0).count();
                            const auto gen = decode_turn(st, ids, logits, branch_id);
                            std::cout << std::fixed << std::setprecision(2)
                                      << "turn=" << label
                                      << " cache_n=" << wres.cache_n
                                      << " prompt_n=" << wres.prompt_n
                                      << " prefix_restore_ms=" << wres.prefix_restore_ms
                                      << " ttft_ms=" << ttft_ms
                                      << " restored="
                                      << (wres.restored_from_prefix_store ? 1 : 0)
                                      << " predicted_n=" << gen.size() << "\n";
                            if (out != nullptr) *out = wres;
                            return ttft_ms;
                        };

                        // 1. Build the main prefix (cold) and record a normal warm turn.
                        (void)run_turn("handoff_main_seed", main_seed, 1, main_len,
                                       warm_st, nullptr);
                        m1infer::core::Qwen4ExpWarmResult before_res;
                        const double before_ttft = run_turn(
                            "handoff_main_before", main_before, 2, 0, warm_st, &before_res);

                        // 2. Spill the main prefix to the Prefix Store (timed, so
                        // the report carries spill duration next to restore).
                        const auto stats_before = pstate->metrics().store;
                        const auto spill_t0 = std::chrono::steady_clock::now();
                        const std::size_t flushed = pstate->spill_all(false);
                        const double prefix_spill_ms =
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - spill_t0).count();
                        const auto stats_flushed = pstate->metrics().store;
                        const std::uint64_t spill_bytes =
                            stats_flushed.total_disk_bytes > stats_before.total_disk_bytes
                                ? stats_flushed.total_disk_bytes - stats_before.total_disk_bytes
                                : 0;
                        const std::uint64_t restore_bytes =
                            pstate->best_store_match_bytes(main_prefix);
                        pstate->clear();

                        // 3. One sub-agent turn on a separate prompt.
                        m1infer::core::Qwen4ExpWarmResult sub_res;
                        const double sub_ttft = run_turn(
                            "handoff_subagent", sub_prompt, 7, 0, sub_st, &sub_res);

                        // 4-5. Restore the main prefix and run one warm main turn.
                        m1infer::core::Qwen4ExpWarmResult after_res;
                        const double after_ttft = run_turn(
                            "handoff_main_after", main_after, 3, 0, warm_st, &after_res);

                        const auto stats_after = pstate->metrics().store;
                        std::cout << std::fixed << std::setprecision(2)
                                  << "subagent_handoff main_prefix_n=" << main_len
                                  << " suffix_n=" << suffix_len
                                  << " main_before_ttft_ms=" << before_ttft
                                  << " main_before_cache_n=" << before_res.cache_n
                                  << " main_after_ttft_ms=" << after_ttft
                                  << " main_after_cache_n=" << after_res.cache_n
                                  << " main_after_prompt_n=" << after_res.prompt_n
                                  << " prefix_spill_ms=" << prefix_spill_ms
                                  << " prefix_restore_ms=" << after_res.prefix_restore_ms
                                  << " restored="
                                  << (after_res.restored_from_prefix_store ? 1 : 0)
                                  << " sub_prompt_n=" << sub_prompt.size()
                                  << " sub_ttft_ms=" << sub_ttft
                                  << " spill_bytes=" << spill_bytes
                                  << " restore_bytes=" << restore_bytes
                                  << " store_segments=" << stats_after.segment_count
                                  << " store_sync_flushes=" << stats_after.sync_flushes
                                  << " store_restores=" << stats_after.restores << "\n";

                        const bool evaluated_suffix_only =
                            after_res.restored_from_prefix_store &&
                            after_res.cache_n >= main_len &&
                            after_res.prompt_n <= suffix_len + kSubagentSuffixSlack &&
                            after_res.prompt_n < main_len;
                        const bool ok = evaluated_suffix_only && flushed > 0 &&
                                        spill_bytes > 0 && restore_bytes > 0;
                        if (!ok) {
                            std::cerr
                                << "m1infer bench: sub-agent handoff did not restore "
                                   "the main prefix (restored="
                                << after_res.restored_from_prefix_store
                                << " cache_n=" << after_res.cache_n
                                << " prompt_n=" << after_res.prompt_n
                                << " flushed=" << flushed
                                << " spill_bytes=" << spill_bytes
                                << " restore_bytes=" << restore_bytes << ")\n";
                        }
                        rc = ok ? 0 : 1;
                    } else {
                        // Warm Prefix / PrefixStore parity on qwen4exp: one
                        // warm turn, an optional spill/restore, then a
                        // branched suffix turn compared against a cold run.
                        const std::uint32_t seq_cap =
                            static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens +
                            2048u;
                        auto st = runner.create_state(seq_cap, ropts.kv_type);
                        m1infer::core::Qwen4ExpWarmOptions wopts;
                        wopts.branch_id = 1;
                        wopts.chunk_tokens = q4_chunk;
                        wopts.capture_turn_tip = true;
                        m1infer::core::Qwen4ExpWarmResult wres1;
                        const auto logits1 = runner.eval_logits_f32_warm(
                            prompt_ids, st, wopts, &wres1);
                        (void)decode_turn(st, prompt_ids, logits1, 1);

                        std::size_t flushed = 0;
                        if (prefix_store_restore) {
                            flushed = pstate->spill_all(/*clear_after=*/true); // turn2 must restore from the store
                        }
                        auto suffix = tokenizer.encode(branch_suffix, true);
                        if (!suffix.empty() &&
                            suffix.front() == tokenizer.bos_token_id()) {
                            suffix.erase(suffix.begin());
                        }
                        auto turn2 = prompt_ids;
                        turn2.insert(turn2.end(), suffix.begin(), suffix.end());

                        m1infer::core::Qwen4ExpWarmResult wres2;
                        const auto warm_logits =
                            runner.eval_logits_f32_warm(turn2, st, wopts, &wres2);
                        const auto warm_gen = decode_turn(st, turn2, warm_logits, 1);

                        auto cold_st = runner.create_state(seq_cap, ropts.kv_type);
                        const auto cold_logits =
                            runner.eval_logits_f32(turn2, cold_st, 0);
                        const auto cold_gen = decode_cold(cold_st, turn2, cold_logits);

                        if (prefix_store_flush) {
                            flushed = pstate->spill_all(false);
                        }
                        const auto ps_stats = pstate->metrics().store;
                        std::cout << std::fixed << std::setprecision(2)
                                  << "prefix_store restored="
                                  << (wres2.restored_from_prefix_store ? 1 : 0)
                                  << " cache_n=" << wres2.cache_n
                                  << " prompt_n=" << wres2.prompt_n
                                  << " prefix_restore_ms=" << wres2.prefix_restore_ms
                                  << " flushed=" << flushed
                                  << " store_segments=" << ps_stats.segment_count
                                  << " store_bytes=" << ps_stats.total_disk_bytes << "\n";

                        const double cos_sim =
                            cosine_similarity(warm_logits, cold_logits);
                        const std::size_t n_cmp =
                            std::min(warm_gen.size(), cold_gen.size());
                        const std::size_t exact = exact_token_match(warm_gen, cold_gen);
                        std::cout << std::setprecision(6)
                                  << "parity cosine=" << cos_sim
                                  << " token_match=" << exact << "/" << n_cmp
                                  << " cache_n=" << wres2.cache_n << "\n";
                        // The warm-branch continuation, under its own key: the
                        // oracle chain must compare this, not the first turn's.
                        print_ids_line("warm_branch_token_ids", warm_gen);
                        bool ok = cos_sim >= 0.999 && n_cmp > 0 && exact == n_cmp;
                        if (prefix_store_restore && !wres2.restored_from_prefix_store) {
                            std::cerr << "m1infer bench: --prefix-store-restore did not "
                                         "restore from the PrefixStore (flushed="
                                      << flushed << "); refusing to pass a silently "
                                      << "cold run\n";
                            ok = false;
                        }
                        rc = ok ? 0 : 1;
                    }
                }
            }
            pool.unload();
            ple_cache.reset();
            ple_backing.clear();
            ple_backing.shrink_to_fit();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return rc == 0 && ledger.reserved_bytes() == 0 ? 0 : 1;
        }
        if (bench_pack.architecture() == "qwen35moe") {
            if (prefix_store_evict_test || prefix_store_64k_bench) {
                // Explicitly unwired sub-modes (finding #8): never run these
                // silently cold. --warm-prefix / --prefix-store-flush /
                // --prefix-store-restore are wired below via the same
                // PrefixPool + PrefixStore warm path serve uses.
                std::cerr << "m1infer bench: --prefix-store-evict-test / "
                             "--prefix-store-64k-bench are not wired for qwen35moe\n";
                return 2;
            }
            const auto t_load0 = std::chrono::steady_clock::now();
            m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
            std::unique_ptr<m1infer::core::Qwen2DraftRunner> draft_runner;
            std::optional<m1infer::weights::WeightPack> draft_pack;
            std::optional<m1infer::core::DFlash2Config> dflash_cfg;
            std::optional<m1infer::core::DFlash2RuntimeConfig> dflash_runtime_cfg;
            m1infer::core::DFlash2CompanionBudgetReservation dflash_reservation;
            std::unique_ptr<m1infer::core::DFlash2Runner> dflash_runner;
            m1infer::core::HiddenStateTap dflash_tap;
            bool is_dflash2_draft = false;
            std::uint64_t draft_ledger_bytes = 0;
            if (!draft_model_path.empty()) {
                // Open via WeightPack so both .gguf and .m1pack drafts work cleanly,
                // and carve out the draft footprint BEFORE Expert Cache sizing
                // so the pair fits cleanly inside globals.max_memory_gib.
                draft_pack.emplace(m1infer::weights::WeightPack::open(draft_model_path));
                const auto draft_fmt = classify_bench_draft(
                    draft_pack->is_m1pack(),
                    m1infer::core::is_dflash2_weight_pack(*draft_pack));
                if (draft_fmt == BenchDraftFormat::DFlash2) {
                    is_dflash2_draft = true;
                    auto df_cfg = m1infer::core::DFlash2Config::from_weight_pack(*draft_pack);
                    const std::uint32_t runner_max_rows = std::max<std::uint32_t>(
                        df_cfg.block_size,
                        m1infer::core::AdaptiveSpecConfig::dflash2_default().max_k + 1u);
                    try {
                        dflash_runtime_cfg = m1infer::core::resolve_dflash2_runtime_config({
                            .cli_block_size = dflash_block_size,
                            .entry_block_size = std::nullopt,
                            .ckpt_max_block_size = df_cfg.block_size,
                            .runner_max_verify_rows = runner_max_rows,
                            .cli_top_k = dflash_top_k,
                            .entry_top_k = std::nullopt,
                            .ckpt_max_top_k = df_cfg.selector_top_k,
                        });
                    } catch (const std::invalid_argument& e) {
                        std::cerr << "m1infer bench: " << e.what() << "\n";
                        return 2;
                    }
                    const std::uint64_t df_weights_bytes =
                        m1infer::core::dflash2_aligned_weights_bytes(*draft_pack);
                    const auto est = m1infer::core::estimate_dflash2_companion_bytes(
                        df_cfg, df_weights_bytes);
                    dflash_reservation.reserve(ledger, est);
                    draft_ledger_bytes = est.total_bytes();
                    dflash_cfg.emplace(std::move(df_cfg));
                } else if (draft_fmt == BenchDraftFormat::UnsupportedM1Pack) {
                    std::cerr << "m1infer bench: qwen35moe .m1pack draft model '"
                              << draft_model_path
                              << "' is not a DFlash2 pack (arch="
                              << draft_pack->architecture() << ")\n";
                    return 2;
                } else {
                    draft_pack.reset();
                    const auto draft_gguf = m1infer::weights::GgufFile::open(draft_model_path);
                    m1infer::core::Qwen2DraftRunnerOptions dopts;
                    dopts.shader_dir = globals.shader_dir;
                    dopts.no_shader_cache = globals.no_shader_cache;
                    draft_runner =
                        m1infer::core::Qwen2DraftRunner::load(draft_gguf, ledger, dopts);
                    draft_ledger_bytes = draft_runner->ledger_usage().total_bytes();
                }
            }
            m1infer::core::ExpertStreamedLoadOptions q36_lopts;
            q36_lopts.elastic_staging = true;
            q36_lopts.enable_soa_repack = true;
            auto moe_pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger, q36_lopts);
            const double load_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_load0)
                                       .count();
            const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_weight_pack(bench_pack);
            const auto moe_cfg = m1infer::core::Qwen35Config::from_weight_pack(bench_pack);
            m1infer::core::Qwen35MoeRunnerOptions ropts;
            ropts.shader_dir = globals.shader_dir;
            ropts.no_shader_cache = globals.no_shader_cache;
            ropts.max_chunk_tokens =
                resolve_chunk_size(m1infer::core::ResidencyMode::ExpertStreamed);
            ropts.moe_topk = moe_topk;
            auto moe_runner = [&]() -> std::unique_ptr<m1infer::core::Qwen35MoeRunner> {
                return std::make_unique<m1infer::core::Qwen35MoeRunner>(moe_pool, moe_cfg,
                                                                        &ledger, ropts);
            }();
            if (is_dflash2_draft && draft_pack.has_value() && dflash_cfg.has_value()) {
                dflash_reservation.release();
                const auto& tok_embd = moe_runner->token_embd_slice();
                const auto& out_w = moe_runner->output_weight_slice();
                m1infer::core::SharedTargetViews views;
                views.token_embd_buf = tok_embd.mtl_buffer;
                views.token_embd_offset = tok_embd.offset;
                views.token_embd_type = tok_embd.qtype;
                views.output_buf = out_w.mtl_buffer;
                views.output_offset = out_w.offset;
                views.output_type = out_w.qtype;
                views.vocab_size = moe_cfg.vocab_size;
                views.d_model = moe_cfg.d_model;

                m1infer::core::DFlash2RunnerOptions dopts;
                dopts.shader_dir = globals.shader_dir;
                dopts.no_shader_cache = globals.no_shader_cache;
                dflash_runner = std::make_unique<m1infer::core::DFlash2Runner>(
                    *draft_pack, views, &ledger, dopts);
                if (dflash_runtime_cfg.has_value() && dflash_runtime_cfg->top_k > 0u) {
                    dflash_runner->set_selector_top_k(dflash_runtime_cfg->top_k);
                }
                dflash_tap.allocate(&ledger, dflash_cfg->target_layer_ids,
                                    dflash_cfg->block_size, dflash_cfg->d_model);
                moe_runner->set_hidden_state_tap(&dflash_tap);
                draft_ledger_bytes = dflash_runner->memory_bytes() + dflash_tap.reserved_bytes();
                draft_pack.reset();
            }
            auto release_draft = [&]() {
                if (dflash_runner) {
                    moe_runner->set_hidden_state_tap(nullptr);
                    dflash_tap.release();
                    dflash_runner.reset();
                }
                dflash_reservation.release();
                if (draft_runner) {
                    draft_runner->unload();
                    draft_runner.reset();
                }
            };

            std::vector<std::int32_t> prompt_ids;
            if (prompt_tokens_synth > 0) {
                prompt_ids.resize(prompt_tokens_synth);
                for (std::uint32_t i = 0; i < prompt_tokens_synth; ++i) {
                    prompt_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
            } else {
                prompt_ids = tokenizer.encode(prompt, /*parse_special=*/true);
            }
            if (prompt_ids.empty()) {
                std::cerr << "m1infer bench: prompt tokenized to 0 tokens\n";
                return 1;
            }
            const std::uint32_t max_seq =
                static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 256u;
            const auto kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                        : m1infer::metal::KvQuantType::Q8_0;
            if (moe_cfg.eos_token_id >= 0) {
                sampling.stop_tokens.push_back(moe_cfg.eos_token_id);
            }
            if (const std::int32_t im_end = tokenizer.token_to_id("<|im_end|>"); im_end >= 0) {
                sampling.stop_tokens.push_back(im_end);
            }
            if (warm_prefix || prefix_store_flush || prefix_store_restore) {
                // Warm Prefix / PrefixStore bench for MoE (finding #8): the
                // same PrefixPool + PrefixStore + eval_logits_f32_warm path
                // serve uses (real_engine.cpp), with warm-vs-cold parity.
                const bool use_store = prefix_store_flush || prefix_store_restore;
                const std::uint32_t seq_cap =
                    static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
                const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                m1infer::core::Qwen35PrefixPool prefix_pool(moe_cfg, ledger, pool_pages, 0, kv_type);
                auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                if (use_store) {
                    m1infer::core::PrefixStateStoreConfig ps_cfg;
                    if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                    ps_cfg.max_bytes =
                        static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                    ps_cfg.model_file_fingerprint =
                        m1infer::core::PrefixState::compute_model_fingerprint(model_path);
                    pstate->open_store(ps_cfg);
                }
                auto st = prefix_pool.create_active_state(seq_cap);
                m1infer::core::Qwen3NextDraftSync warm_draft_sync;
                auto gen_from = [&](const std::vector<float>& logits,
                                    std::span<const std::int32_t> ctx,
                                    m1infer::core::ActivePrefixState& run_state,
                                    bool warm_state) {
                    if (warm_state && draft_runner && sampling.temperature == 0.0f &&
                        !logits.empty()) {
                        auto* pt = static_cast<std::uint32_t*>(
                            run_state.page_table_buf.contents());
                        const std::uint32_t used_pages =
                            (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                        for (std::uint32_t pi = used_pages; pi < run_state.max_pages; ++pi) {
                            pt[pi] = pool_pages - 1u;
                        }
                        const auto is_stop = [&](std::int32_t tok) {
                            return std::find(sampling.stop_tokens.begin(),
                                             sampling.stop_tokens.end(),
                                             tok) != sampling.stop_tokens.end();
                        };
                        BenchDriver driver(sampling, seed, max_tokens);
                        const auto first = driver.sampler().from_logits(logits, ctx);
                        std::vector<std::int32_t> out;
                        if (is_stop(first.token_id)) return out;
                        out.push_back(first.token_id);
                        m1infer::core::Qwen3NextSpeculator spec(*moe_runner, run_state, *draft_runner,
                                                                warm_draft_sync, spec_k_cfg);
                        spec.reset(ctx, first.token_id);
                        if (out.size() < max_tokens) {
                            Qwen3NextBenchAdapter adapter(spec, &moe_pool.expert_cache());
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - out.size());
                            tcfg.stop_tokens = sampling.stop_tokens;
                            tcfg.max_draft_k = spec_k_cfg.max_k;
                            tcfg.log_opts = {"qwen3next-warm", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { out.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(adapter, tcfg, tcbs);
                        }
                        return out;
                    }
                    BenchDriver driver(sampling, seed, max_tokens);
                    auto& sampler = driver.sampler();
                    return driver
                        .decode(
                            std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                            [&](std::span<const std::int32_t> rec)
                                -> std::optional<m1infer::core::SampleResult> {
                                if (logits.empty()) return std::nullopt;
                                return sampler.from_logits(logits, rec);
                            },
                            [&](std::int32_t token, std::uint32_t pos,
                                std::span<const std::int32_t> rec) {
                                return sampler.from_candidates(
                                    moe_runner->decode_step(token, pos, run_state), rec);
                            },
                            [&] {
                                if (!warm_state) return;
                                auto* pt = static_cast<std::uint32_t*>(
                                    run_state.page_table_buf.contents());
                                const std::uint32_t used_pages =
                                    (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                                for (std::uint32_t pi = used_pages; pi < run_state.max_pages; ++pi) {
                                    pt[pi] = pool_pages - 1u;
                                }
                            })
                        .generated;
                };

                m1infer::core::WarmPrefillResult wres1;
                const auto logits1 = moe_runner->eval_logits_f32_warm(
                    prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                if (!write_logits_file(dump_logits_path, logits1)) {
                    prefix_pool.release();
                    return 1;
                }
                auto generated = gen_from(logits1, prompt_ids, st, true);
                std::cout << std::fixed << std::setprecision(2)
                          << "turn=turn1_warm cache_n=" << wres1.cache_n
                          << " prompt_n=" << wres1.prompt_n
                          << " prompt_ms=" << wres1.prompt_ms << "\n";

                std::size_t flushed = 0;
                if (prefix_store_restore) {
                    flushed = pstate->spill_all(/*clear_after=*/true); // turn2 must restore from PrefixStore
                }
                auto suffix = tokenizer.encode(branch_suffix, true);
                if (!suffix.empty() && suffix.front() == tokenizer.bos_token_id()) {
                    suffix.erase(suffix.begin());
                }
                auto turn2 = prompt_ids;
                turn2.insert(turn2.end(), suffix.begin(), suffix.end());
                m1infer::core::WarmPrefillResult wres2;
                const auto logits2 = moe_runner->eval_logits_f32_warm(
                    turn2, prefix_pool, st, {.branch_id = 1}, &wres2);
                const auto warm_gen = gen_from(logits2, turn2, st, true);

                auto cold_st = moe_runner->create_prefix_state(seq_cap, kv_type);
                const auto cold_logits =
                    eval_cold_matched(*moe_runner, turn2, wres2.cache_n, cold_st);
                const auto cold_gen = gen_from(cold_logits, turn2, cold_st, false);

                double dot = 0.0, na = 0.0, nb = 0.0;
                for (std::size_t i = 0; i < logits2.size(); ++i) {
                    dot += static_cast<double>(logits2[i]) * cold_logits[i];
                    na += static_cast<double>(logits2[i]) * logits2[i];
                    nb += static_cast<double>(cold_logits[i]) * cold_logits[i];
                }
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                std::size_t exact = 0;
                const std::size_t n_cmp = std::min(warm_gen.size(), cold_gen.size());
                for (std::size_t i = 0; i < n_cmp; ++i) {
                    if (warm_gen[i] == cold_gen[i]) ++exact;
                }
                std::cout << std::setprecision(6)
                          << "parity cosine=" << cos_sim << " token_match=" << exact << "/"
                          << n_cmp << " cache_n=" << wres2.cache_n
                          << " restored=" << (wres2.restored_from_prefix_store ? 1 : 0) << "\n";
                bool ok = cos_sim >= 0.999 && exact == n_cmp && n_cmp > 0;
                if (prefix_store_restore && !wres2.restored_from_prefix_store) {
                    std::cerr << "m1infer bench: --prefix-store-restore did not restore "
                                 "from the PrefixStore (flushed="
                              << flushed
                              << "); refusing to pass a silently cold run\n";
                    ok = false;
                }
                if (prefix_store_flush) flushed = pstate->spill_all(false);
                if (use_store) {
                    const auto ps = pstate->metrics().store;
                    std::cout << "prefix_store cache_n=" << wres2.cache_n
                              << " flushed=" << flushed
                              << " store_segments=" << ps.segment_count
                              << " store_bytes=" << ps.total_disk_bytes << "\n";
                }
                std::cout << std::fixed << std::setprecision(2)
                          << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                          << " prompt_n=" << prompt_ids.size()
                          << " predicted_n=" << generated.size() << "\n";
                print_ids_line("generated_token_ids", warm_gen);
                // The warm-branch continuation, under its own key: the oracle
                // chain must compare this, not the first turn's.
                print_ids_line("warm_branch_token_ids", warm_gen);
                std::cout << "generated_text="
                          << tokenizer.decode(warm_gen, false) << "\n";
                prefix_pool.release();
                release_draft();
                moe_runner.reset();
                moe_pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
            }
            auto state = moe_runner->create_prefix_state(max_seq, kv_type);
            m1infer::core::PrefillStats pstats{};
            std::vector<float> first_logits;
            const auto cache_stats_before_prefill = moe_pool.expert_cache().stats();
            if (!dump_logits_path.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                first_logits = moe_runner->eval_logits_f32(prompt_ids, state, 0);
                const auto t1 = std::chrono::steady_clock::now();
                pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
                pstats.elapsed_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!write_logits_file(dump_logits_path, first_logits)) return 1;
            } else if (prompt_ids.size() > 1) {
                pstats = moe_runner->prefill(
                    std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                    state, 0);
            }
            const auto cache_stats_after_prefill = moe_pool.expert_cache().stats();
            std::vector<std::int32_t> generated;
            double decode_ms = 0.0;
            m1infer::core::SpecDecodeStats spec_stats{};
            const bool use_spec =
                draft_runner != nullptr && sampling.temperature == 0.0f &&
                dump_logits_path.empty();
            m1infer::core::SuffixSpecStats suffix_stats{};
            bool suffix_parity_failed = false;
            if (spec_suffix) {
                // Zero-RAM suffix speculation (#304/#305): first token from a
                // single decode_step on the final prompt token, then
                // Qwen35SuffixSpeculator rounds (M = K+1 <= 4 verify).
                const auto is_stop = [&](std::int32_t tok) {
                    return std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                     tok) != sampling.stop_tokens.end();
                };
                const auto t_dec0 = std::chrono::steady_clock::now();
                const auto first_cands = moe_runner->decode_step(
                    prompt_ids.back(), static_cast<std::uint32_t>(prompt_ids.size() - 1), state,
                    /*top_k=*/1);
                if (!first_cands.empty()) {
                    const std::int32_t first_tok =
                        static_cast<std::int32_t>(first_cands[0].token_id);
                    if (!is_stop(first_tok)) {
                        generated.push_back(first_tok);
                        m1infer::core::SuffixDrafterConfig dcfg;
                        dcfg.max_k = spec_suffix_k;
                        m1infer::core::Qwen35SuffixSpeculator spec(*moe_runner, state, dcfg);
                        spec.reset(prompt_ids, first_tok);
                        while (generated.size() < max_tokens) {
                            const auto round = spec.step(
                                max_tokens - static_cast<std::uint32_t>(generated.size()));
                            if (round.emitted.empty()) break;
                            for (std::int32_t tok : round.emitted) {
                                if (is_stop(tok) || generated.size() >= max_tokens) break;
                                generated.push_back(tok);
                            }
                            if (is_stop(round.emitted.back())) break;
                        }
                        suffix_stats = spec.stats();
                        std::cout << std::fixed << std::setprecision(2)
                                  << "mode=spec_suffix drafter_mib="
                                  << (static_cast<double>(spec.drafter_memory_bytes()) /
                                      (1024.0 * 1024.0))
                                  << " suffix_rounds=" << suffix_stats.rounds
                                  << " suffix_fallback=" << suffix_stats.fallback_rounds
                                  << " suffix_verify=" << suffix_stats.verify_rounds
                                  << " suffix_drafted=" << suffix_stats.drafted_tokens
                                  << " suffix_accepted=" << suffix_stats.accepted_tokens
                                  << " suffix_accept_rate="
                                  << (suffix_stats.acceptance_rate() * 100.0) << "%"
                                  << " suffix_tok_per_round="
                                  << suffix_stats.tokens_per_round()
                                  << " suffix_rollbacks=" << suffix_stats.rollbacks
                                  << " suffix_draft_ms=" << suffix_stats.draft_ms
                                  << " suffix_verify_ms=" << suffix_stats.verify_ms
                                  << " suffix_rollback_ms=" << suffix_stats.rollback_ms << "\n";
                    }
                }
                decode_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_dec0)
                                .count();
                if (verify_parity && !generated.empty()) {
                    auto ref_state = moe_runner->create_prefix_state(max_seq, kv_type);
                    if (prompt_ids.size() > 1) {
                        (void)moe_runner->prefill(
                            std::span<const std::int32_t>(prompt_ids.data(),
                                                          prompt_ids.size() - 1),
                            ref_state, 0);
                    }
                    std::vector<std::int32_t> ref_gen;
                    ref_gen.reserve(generated.size());
                    std::int32_t pending = prompt_ids.back();
                    std::uint32_t rpos = static_cast<std::uint32_t>(prompt_ids.size() - 1);
                    while (ref_gen.size() < generated.size()) {
                        const auto cands = moe_runner->decode_step(pending, rpos, ref_state,
                                                                   /*top_k=*/1);
                        if (cands.empty()) break;
                        pending = static_cast<std::int32_t>(cands[0].token_id);
                        ref_gen.push_back(pending);
                        ++rpos;
                    }
                    std::size_t first_mismatch = ref_gen.size();
                    for (std::size_t i = 0; i < std::min(ref_gen.size(), generated.size()); ++i) {
                        if (ref_gen[i] != generated[i]) {
                            first_mismatch = i;
                            break;
                        }
                    }
                    const bool exact = (ref_gen == generated);
                    std::cout << "spec_parity=" << (exact ? "PASS" : "FAIL")
                              << " compared=" << generated.size()
                              << " first_mismatch=" << first_mismatch;
                    if (!exact && first_mismatch < ref_gen.size() &&
                        first_mismatch < generated.size()) {
                        std::cout << " spec_tok=" << generated[first_mismatch]
                                  << " ref_tok=" << ref_gen[first_mismatch];
                    }
                    std::cout << "\n";
                    suffix_parity_failed = !exact;
                }
            } else if (dflash_runner && dump_logits_path.empty()) {
                const auto& dflt_k = m1infer::core::AdaptiveSpecConfig::dflash2_default();
                const std::uint32_t eff_block_size =
                    dflash_runtime_cfg.has_value() ? dflash_runtime_cfg->block_size
                                                   : dflash_runner->config().block_size;
                std::uint32_t eff_max_k =
                    dflash_runner->config().max_draft_tokens();
                if (spec_k_explicit && spec_k > 0u && spec_k < eff_max_k) {
                    eff_max_k = spec_k;
                } else if (spec_max_k_explicit && spec_k_cfg.max_k > 0u &&
                           spec_k_cfg.max_k < eff_max_k) {
                    eff_max_k = spec_k_cfg.max_k;
                }
                auto acfg_override = dflt_k;
                acfg_override.initial_k =
                    spec_k_explicit ? std::min(spec_k, eff_max_k) : eff_max_k;
                acfg_override.max_k = eff_max_k;
                acfg_override.min_k =
                    spec_min_k_explicit ? std::min(spec_k_cfg.min_k, eff_max_k) : eff_max_k;
                acfg_override.enabled = spec_k_cfg.enabled;
                const auto acfg = m1infer::core::resolve_spec_config(acfg_override, dflt_k);
                m1infer::core::SuffixDrafterConfig scfg =
                    m1infer::core::DFlash2Speculator::default_suffix_config();
                scfg.max_k = acfg.max_k;
                const auto is_stop = [&](std::int32_t tok) {
                    return std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                     tok) != sampling.stop_tokens.end();
                };
                const auto t_dec0 = std::chrono::steady_clock::now();
                m1infer::core::DFlash2SpecStats df_stats{};
                if (max_tokens > 0) {
                    const auto first_cands = moe_runner->decode_step(
                        prompt_ids.back(),
                        static_cast<std::uint32_t>(prompt_ids.size() - 1), state);
                    BenchSampler sampler(sampling, seed);
                    const auto first_tok = sampler.from_candidates(first_cands, prompt_ids);
                    generated.push_back(first_tok.token_id);
                    if (!is_stop(first_tok.token_id) && generated.size() < max_tokens) {
                        m1infer::core::Qwen35DFlash2TargetAdapter target_adapter(
                            *moe_runner, state, acfg.max_k + 1u, &moe_pool.expert_cache());
                        m1infer::core::DFlash2RunnerAdapter draft_adapter(
                            *dflash_runner, dflash_tap);
                        m1infer::core::DFlash2Speculator spec(
                            target_adapter, draft_adapter, acfg, scfg);
                        spec.reset(prompt_ids, first_tok.token_id);
                        DFlash2BenchAdapter round_adapter(spec, &moe_pool.expert_cache());
                        m1infer::core::SpeculativeTurnConfig tcfg;
                        tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                        tcfg.stop_tokens = sampling.stop_tokens;
                        tcfg.max_draft_k = acfg.max_k;
                        tcfg.log_opts = {
                            "qwen35moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr, false};
                        m1infer::core::SpeculativeTurnCallbacks tcbs;
                        tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                        (void)m1infer::core::run_speculative_turn(round_adapter, tcfg, tcbs);
                        df_stats = spec.dflash2_stats();
                    }
                }
                decode_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_dec0)
                                .count();
                const auto cache_stats = moe_pool.expert_cache().stats();
                const double decode_tps =
                    decode_ms > 0.0
                        ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                        : 0.0;
                const std::string gen_text =
                    tokenizer.decode(generated, /*skip_special_tokens=*/false);
                std::cout << std::fixed << std::setprecision(2)
                          << "model=" << model_path << " mode=spec_qwen35moe_dflash2"
                          << " draft_model=" << draft_model_path
                          << " draft_ledger_bytes=" << draft_ledger_bytes
                          << " dflash_block_size=" << eff_block_size
                          << " dflash_top_k=" << dflash_runner->config().selector_top_k
                          << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                          << " prompt_n=" << prompt_ids.size()
                          << " predicted_n=" << generated.size()
                          << " prefill_ms=" << pstats.elapsed_ms
                          << " decode_ms=" << decode_ms
                          << " predicted_per_second=" << decode_tps
                          << " load_ms=" << load_ms
                          << " spec_rounds=" << df_stats.rounds
                          << " spec_drafted=" << df_stats.drafted_tokens
                          << " spec_accepted=" << df_stats.accepted_tokens
                          << " spec_accept_rate=" << std::setprecision(4)
                          << df_stats.acceptance_rate()
                          << " spec_tok_per_round=" << std::setprecision(3)
                          << df_stats.tokens_per_round()
                          << std::setprecision(2)
                          << " spec_draft_ms=" << df_stats.draft_ms
                          << " spec_verify_ms=" << df_stats.verify_ms
                          << " spec_rollback_ms=" << df_stats.rollback_ms
                          << " expert_cache_hits=" << cache_stats.hits
                          << " expert_cache_misses=" << cache_stats.misses
                          << " expert_cache_hit_rate=" << std::setprecision(4)
                          << cache_stats.hit_rate()
                          << cache_phase_stats("prefill", cache_stats_before_prefill,
                                               cache_stats_after_prefill)
                          << cache_phase_stats("decode", cache_stats_after_prefill, cache_stats)
                          << "\n";
                print_ids_line("prompt_token_ids", prompt_ids);
                print_ids_line("generated_token_ids", generated);
                std::cout << "generated_text=" << gen_text << "\n";
                release_draft();
                moe_runner.reset();
                moe_pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return ledger.reserved_bytes() == 0 ? 0 : 1;
            } else if (use_spec) {
                const auto is_stop = [&](std::int32_t tok) {
                    return std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                     tok) != sampling.stop_tokens.end();
                };
                // First token comes from the final prompt token at prompt_ids.size() - 1.
                const auto t_dec0 = std::chrono::steady_clock::now();
                const auto first_cands = moe_runner->decode_step(
                    prompt_ids.back(), static_cast<std::uint32_t>(prompt_ids.size() - 1), state,
                    /*top_k=*/1);
                if (!first_cands.empty()) {
                    const std::int32_t first_tok =
                        static_cast<std::int32_t>(first_cands[0].token_id);
                    if (!is_stop(first_tok)) {
                        generated.push_back(first_tok);
                        m1infer::core::Qwen3NextDraftSync draft_sync;
                        m1infer::core::Qwen3NextSpeculator spec(*moe_runner, state, *draft_runner,
                                                                draft_sync, spec_k_cfg);
                        spec.reset(prompt_ids, first_tok);
                        if (generated.size() < max_tokens) {
                            Qwen3NextBenchAdapter adapter(spec, &moe_pool.expert_cache());
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.stop_tokens = sampling.stop_tokens;
                            tcfg.max_draft_k = spec_k_cfg.max_k;
                            tcfg.log_opts = {"qwen3next-spec", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            spec_stats = m1infer::core::run_speculative_turn(adapter, tcfg, tcbs).stats;
                        } else {
                            spec_stats = spec.stats();
                        }
                    }
                }
                const auto t_dec1 = std::chrono::steady_clock::now();
                decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
            } else {
                BenchDriver driver(sampling, seed, max_tokens);
                auto& sampler = driver.sampler();
                const auto decoded = driver.decode(
                    prompt_ids,
                    [&](std::span<const std::int32_t> recent)
                        -> std::optional<m1infer::core::SampleResult> {
                        if (!dump_logits_path.empty()) {
                            return sampler.from_logits(first_logits, recent);
                        }
                        return sampler.from_candidates(
                            moe_runner->decode_step(
                                prompt_ids.back(),
                                static_cast<std::uint32_t>(prompt_ids.size() - 1), state),
                            recent);
                    },
                    [&](std::int32_t token, std::uint32_t pos,
                        std::span<const std::int32_t> recent) {
                        return sampler.from_candidates(
                            moe_runner->decode_step(token, pos, state), recent);
                    },
                    [] {});
                generated = decoded.generated;
                decode_ms = decoded.decode_ms;
            }
            const double decode_tps =
                decode_ms > 0.0 ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                                : 0.0;
            const std::string gen_text =
                tokenizer.decode(generated, /*skip_special_tokens=*/false);
            const auto cache_stats = moe_pool.expert_cache().stats();
            std::cout << std::fixed << std::setprecision(2)
                      << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                      << " prompt_n=" << prompt_ids.size()
                      << " predicted_n=" << generated.size()
                      << " prefill_ms=" << pstats.elapsed_ms
                      << " prompt_per_second=" << pstats.tok_per_sec()
                      << " decode_ms=" << decode_ms
                      << " predicted_per_second=" << decode_tps
                      << " load_ms=" << load_ms
                      << " expert_cache_hits=" << cache_stats.hits
                      << " expert_cache_misses=" << cache_stats.misses
                      << " expert_cache_hit_rate=" << cache_stats.hit_rate()
                      << cache_phase_stats("prefill", cache_stats_before_prefill,
                                           cache_stats_after_prefill)
                      << cache_phase_stats("decode", cache_stats_after_prefill, cache_stats);
            if (draft_runner) {
                std::cout << " draft_model=" << draft_model_path
                          << " draft_ledger_bytes=" << draft_ledger_bytes
                          << " spec_rounds=" << (spec_stats.steps - spec_stats.fallback_tokens)
                          << " spec_drafted=" << spec_stats.drafted
                          << " spec_accepted=" << spec_stats.accepted
                          << " spec_accept_rate=" << spec_stats.accept_rate()
                          << " spec_rollbacks=" << spec_stats.rollbacks
                          << " spec_fallback_tokens=" << spec_stats.fallback_tokens
                          << " spec_draft_ms=" << spec_stats.draft_ms
                          << " spec_verify_ms=" << spec_stats.verify_ms
                          << " spec_rollback_ms=" << spec_stats.rollback_ms
                          << " spec_verify_ms_per_round=" << spec_stats.verify_ms_per_round()
                          << " spec_final_k=" << spec_stats.final_k;
            }
            std::cout << "\n";
            print_ids_line("prompt_token_ids", prompt_ids);
            print_ids_line("generated_token_ids", generated);
            std::cout << "generated_text=" << gen_text << "\n";
            release_draft();
            moe_runner.reset();
            moe_pool.unload();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return (!suffix_parity_failed && ledger.reserved_bytes() == 0) ? 0 : 1;
        }
        if (bench_pack.architecture() == "gemma4") {
            const auto gemma_cfg = m1infer::core::Gemma4Config::from_weight_pack(bench_pack);
            if (gemma_cfg.is_moe) {
                if (prefix_store_evict_test || prefix_store_64k_bench) {
                    // Explicitly unwired sub-modes (finding #8): never run
                    // these silently cold. --warm-prefix / flush / restore
                    // are wired below via the serve PrefixPool path.
                    std::cerr << "m1infer bench: --prefix-store-evict-test / "
                                 "--prefix-store-64k-bench are not wired for gemma4moe\n";
                    return 2;
                }
                const auto t_load0 = std::chrono::steady_clock::now();
                std::optional<std::uint32_t> model_spec_k;
                std::optional<std::uint32_t> model_dflash_block_size;
                std::optional<std::uint32_t> model_dflash_top_k;
                if (!config_path.empty()) {
                    const auto reg = m1infer::server::ModelRegistry::from_file(config_path);
                    const auto target_canon =
                        std::filesystem::weakly_canonical(std::filesystem::path(model_path));
                    for (const auto& entry : reg.models()) {
                        if (entry.canonical_path() == target_canon ||
                            entry.id == model_path) {
                            if (draft_model_path.empty() && !entry.draft_model.empty()) {
                                draft_model_path = entry.draft_model;
                            }
                            if (entry.spec_k.has_value()) {
                                model_spec_k = entry.spec_k;
                            }
                            if (entry.dflash_block_size.has_value()) {
                                model_dflash_block_size = entry.dflash_block_size;
                            }
                            if (entry.dflash_top_k.has_value()) {
                                model_dflash_top_k = entry.dflash_top_k;
                            }
                            break;
                        }
                    }
                }
                std::optional<m1infer::core::DFlash2RuntimeConfig> dflash_runtime_cfg;
                const auto gemma_spec_res =
                    !draft_model_path.empty()
                        ? std::optional<Gemma4MoeSpecResolution>(resolve_gemma4moe_spec_config(
                              spec_k_explicit, spec_k, spec_min_k_explicit, spec_k_cfg.min_k,
                              spec_max_k_explicit, spec_k_cfg.max_k, spec_k_cfg.enabled,
                              model_spec_k, m1infer::core::kGemma4MtpTunedDraftCap,
                              m1infer::core::kGemma4MtpMaxDraftSteps))
                        : std::nullopt;
                m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
                std::optional<m1infer::weights::WeightPack> draft_pack;
                std::unique_ptr<m1infer::core::RamResidentModelPool> draft_pool;
                std::optional<m1infer::core::DFlash2Config> dflash_cfg;
                m1infer::core::DFlash2CompanionBudgetReservation dflash_reservation;
                bool is_dflash2_draft = false;
                std::uint64_t draft_scratch_reserved = 0;
                std::uint64_t draft_ledger_bytes = 0;
                if (!draft_model_path.empty()) {
                    // Reserve draft companion weights and scratch BEFORE sizing
                    // target KV Pages and the Expert Cache (ADR-0006, #395, #401).
                    draft_pack.emplace(m1infer::weights::WeightPack::open(draft_model_path));
                    is_dflash2_draft = m1infer::core::is_dflash2_weight_pack(*draft_pack);
                    if (is_dflash2_draft) {
                        auto df_cfg = m1infer::core::DFlash2Config::from_weight_pack(*draft_pack);
                        try {
                            dflash_runtime_cfg = m1infer::core::resolve_dflash2_runtime_config({
                                .cli_block_size = dflash_block_size,
                                .entry_block_size = model_dflash_block_size,
                                .ckpt_max_block_size = df_cfg.block_size,
                                .runner_max_verify_rows =
                                    m1infer::core::Gemma4MoeRunner::max_verify_rows(),
                                .cli_top_k = dflash_top_k,
                                .entry_top_k = model_dflash_top_k,
                                .ckpt_max_top_k = df_cfg.selector_top_k,
                            });
                        } catch (const std::invalid_argument& e) {
                            std::cerr << "m1infer bench: " << e.what() << "\n";
                            return 2;
                        }
                        const std::uint64_t df_weights_bytes =
                            m1infer::core::dflash2_aligned_weights_bytes(*draft_pack);
                        const auto est = m1infer::core::estimate_dflash2_companion_bytes(
                            df_cfg, df_weights_bytes);
                        dflash_reservation.reserve(ledger, est);
                        draft_ledger_bytes = est.total_bytes();
                        dflash_cfg.emplace(std::move(df_cfg));
                    } else {
                        const auto draft_cfg =
                            m1infer::core::Gemma4AssistantConfig::from_weight_source(*draft_pack);
                        const std::uint64_t draft_scratch_bytes =
                            m1infer::core::gemma4_assistant_scratch_bytes(draft_cfg);
                        draft_pool = std::make_unique<m1infer::core::RamResidentModelPool>(
                            m1infer::core::RamResidentModelPool::load(*draft_pack, ledger,
                                                                      /*scratch_bytes=*/0));
                        if (draft_scratch_bytes > 0) {
                            draft_scratch_reserved = ledger.reserve(
                                draft_scratch_bytes, m1infer::core::LedgerCategory::Scratch);
                        }
                        draft_ledger_bytes =
                            draft_pool->budget().weights_bytes + draft_scratch_bytes;
                    }
                }
                m1infer::core::ExpertStreamedLoadOptions q36_lopts;
                q36_lopts.elastic_staging = true;
                q36_lopts.enable_soa_repack = true;
                auto moe_pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger, q36_lopts);
                const double load_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - t_load0)
                                           .count();
                const auto tokenizer =
                    m1infer::core::Gemma4Tokenizer::from_weight_pack(bench_pack);
                m1infer::core::Gemma4MoeRunnerOptions ropts;
                ropts.shader_dir = globals.shader_dir;
                ropts.no_shader_cache = globals.no_shader_cache;
                ropts.max_chunk_tokens =
                    resolve_chunk_size(m1infer::core::ResidencyMode::ExpertStreamed);
                auto moe_runner = std::make_unique<m1infer::core::Gemma4MoeRunner>(
                    moe_pool, gemma_cfg, &ledger, ropts);
                std::unique_ptr<m1infer::core::Gemma4AssistantRunner> draft_runner;
                std::unique_ptr<m1infer::core::DFlash2Runner> dflash_runner;
                m1infer::core::HiddenStateTap dflash_tap;
                if (is_dflash2_draft && draft_pack.has_value() && dflash_cfg.has_value()) {
                    dflash_reservation.release();
                    const auto& tok_embd = moe_runner->target_embedding();
                    const auto& out_w = moe_runner->output_weight_slice();
                    m1infer::core::SharedTargetViews views;
                    views.token_embd_buf = tok_embd.mtl_buffer;
                    views.token_embd_offset = tok_embd.offset;
                    views.token_embd_type = tok_embd.qtype;
                    views.output_buf = out_w.mtl_buffer;
                    views.output_offset = out_w.offset;
                    views.output_type = out_w.qtype;
                    views.vocab_size = gemma_cfg.vocab_size;
                    views.d_model = gemma_cfg.d_model;

                    m1infer::core::DFlash2RunnerOptions dopts;
                    dopts.shader_dir = globals.shader_dir;
                    dopts.no_shader_cache = globals.no_shader_cache;
                    dflash_runner = std::make_unique<m1infer::core::DFlash2Runner>(
                        *draft_pack, views, &ledger, dopts);
                    if (dflash_runtime_cfg.has_value() && dflash_runtime_cfg->top_k > 0u) {
                        dflash_runner->set_selector_top_k(dflash_runtime_cfg->top_k);
                    }
                    dflash_tap.allocate(&ledger, dflash_cfg->target_layer_ids,
                                        std::max<std::uint32_t>(dflash_cfg->block_size,
                                                                m1infer::core::Gemma4MoeRunner::max_verify_rows()),
                                        gemma_cfg.d_model);
                    moe_runner->set_hidden_state_tap(&dflash_tap);
                    draft_ledger_bytes = dflash_runner->memory_bytes() + dflash_tap.reserved_bytes();
                    draft_pack.reset();
                } else if (draft_pack.has_value() && draft_pool) {
                    if (draft_scratch_reserved > 0) {
                        ledger.release(draft_scratch_reserved,
                                       m1infer::core::LedgerCategory::Scratch);
                        draft_scratch_reserved = 0;
                    }
                    m1infer::core::Gemma4AssistantRunnerOptions dopts;
                    dopts.shader_dir = globals.shader_dir;
                    dopts.no_shader_cache = globals.no_shader_cache;
                    draft_runner = std::make_unique<m1infer::core::Gemma4AssistantRunner>(
                        *draft_pack, *draft_pool, moe_runner->target_embedding(),
                        moe_runner->config(), dopts, &ledger);
                    draft_pack.reset();
                }

                std::vector<std::int32_t> prompt_ids;
                if (prompt_tokens_synth > 0) {
                    prompt_ids.resize(prompt_tokens_synth);
                    for (std::uint32_t i = 0; i < prompt_tokens_synth; ++i) {
                        prompt_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
                    }
                } else {
                    prompt_ids = tokenizer.encode(prompt, /*parse_special=*/true);
                }
                if (prompt_ids.empty()) {
                    std::cerr << "m1infer bench: prompt tokenized to 0 tokens\n";
                    return 1;
                }
                const std::uint32_t max_seq =
                    static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 256u;
                const auto kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                            : m1infer::metal::KvQuantType::Q8_0;
                if (gemma_cfg.eos_token_id >= 0) {
                    sampling.stop_tokens.push_back(gemma_cfg.eos_token_id);
                }
                if (const std::int32_t turn_end = tokenizer.token_to_id("<turn|>"); turn_end >= 0 &&
                    std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), turn_end) ==
                        sampling.stop_tokens.end()) {
                    sampling.stop_tokens.push_back(turn_end);
                }
                if (warm_prefix || prefix_store_flush || prefix_store_restore) {
                    // Warm Prefix / PrefixStore bench for MoE (finding #8): the
                    // same PrefixPool + PrefixStore + eval_logits_f32_warm path
                    // serve uses (real_engine.cpp), with warm-vs-cold parity.
                    const bool use_store = prefix_store_flush || prefix_store_restore;
                    const std::uint32_t seq_cap =
                        static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
                    const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                    m1infer::core::Gemma4PrefixPool prefix_pool(gemma_cfg, ledger, pool_pages, 0, kv_type);
                    auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                    if (use_store) {
                        m1infer::core::PrefixStateStoreConfig ps_cfg;
                        if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                        ps_cfg.max_bytes =
                            static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                        ps_cfg.model_file_fingerprint =
                            m1infer::core::PrefixState::compute_model_fingerprint(model_path);
                        pstate->open_store(ps_cfg);
                    }
                    auto st = prefix_pool.create_active_state(seq_cap);
                    auto gen_from = [&](const std::vector<float>& logits,
                                        std::span<const std::int32_t> ctx,
                                        m1infer::core::ActivePrefixState& run_state,
                                        bool warm_state) {
                        BenchDriver driver(sampling, seed, max_tokens);
                        auto& sampler = driver.sampler();
                        return driver
                            .decode(
                                std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                                [&](std::span<const std::int32_t> rec)
                                    -> std::optional<m1infer::core::SampleResult> {
                                    if (logits.empty()) return std::nullopt;
                                    return sampler.from_logits(logits, rec);
                                },
                                [&](std::int32_t token, std::uint32_t pos,
                                    std::span<const std::int32_t> rec) {
                                    return sampler.from_candidates(
                                        moe_runner->decode_step(token, pos, run_state), rec);
                                },
                                [&] {
                                    if (!warm_state) return;
                                    auto* pt = static_cast<std::uint32_t*>(
                                        run_state.page_table_buf.contents());
                                    const std::uint32_t used_pages =
                                        (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                                    for (std::uint32_t pi = used_pages;
                                         pi < run_state.max_pages; ++pi) {
                                        pt[pi] = pool_pages - 1u;
                                    }
                                })
                            .generated;
                    };

                    m1infer::core::WarmPrefillResult wres1;
                    const auto logits1 = moe_runner->eval_logits_f32_warm(
                        prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                    if (!write_logits_file(dump_logits_path, logits1)) {
                        prefix_pool.release();
                        return 1;
                    }
                    auto generated = gen_from(logits1, prompt_ids, st, true);
                    std::cout << std::fixed << std::setprecision(2)
                              << "turn=turn1_warm cache_n=" << wres1.cache_n
                              << " prompt_n=" << wres1.prompt_n
                              << " prompt_ms=" << wres1.prompt_ms << "\n";

                    std::size_t flushed = 0;
                    if (prefix_store_restore) {
                        flushed = pstate->spill_all(/*clear_after=*/true); // turn2 must restore from PrefixStore
                    }
                    auto suffix = tokenizer.encode(branch_suffix, true);
                    if (!suffix.empty() && suffix.front() == tokenizer.bos_token_id()) {
                        suffix.erase(suffix.begin());
                    }
                    auto turn2 = prompt_ids;
                    turn2.insert(turn2.end(), suffix.begin(), suffix.end());
                    m1infer::core::WarmPrefillResult wres2;
                    const auto logits2 = moe_runner->eval_logits_f32_warm(
                        turn2, prefix_pool, st, {.branch_id = 1}, &wres2);
                    const auto warm_gen = gen_from(logits2, turn2, st, true);

                    auto cold_st = moe_runner->create_prefix_state(seq_cap, kv_type);
                    const auto cold_logits =
                        eval_cold_matched(*moe_runner, turn2, wres2.cache_n, cold_st);
                    const auto cold_gen = gen_from(cold_logits, turn2, cold_st, false);

                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (std::size_t i = 0; i < logits2.size(); ++i) {
                        dot += static_cast<double>(logits2[i]) * cold_logits[i];
                        na += static_cast<double>(logits2[i]) * logits2[i];
                        nb += static_cast<double>(cold_logits[i]) * cold_logits[i];
                    }
                    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                    std::size_t exact = 0;
                    const std::size_t n_cmp = std::min(warm_gen.size(), cold_gen.size());
                    for (std::size_t i = 0; i < n_cmp; ++i) {
                        if (warm_gen[i] == cold_gen[i]) ++exact;
                    }
                    std::cout << std::setprecision(6)
                              << "parity cosine=" << cos_sim << " token_match=" << exact << "/"
                              << n_cmp << " cache_n=" << wres2.cache_n
                              << " restored=" << (wres2.restored_from_prefix_store ? 1 : 0) << "\n";
                    bool ok = cos_sim >= 0.999 && exact == n_cmp && n_cmp > 0;
                    if (prefix_store_restore && !wres2.restored_from_prefix_store) {
                        std::cerr << "m1infer bench: --prefix-store-restore did not restore "
                                     "from the PrefixStore (flushed="
                                  << flushed
                                  << "); refusing to pass a silently cold run\n";
                        ok = false;
                    }
                    if (prefix_store_flush) flushed = pstate->spill_all(false);
                    if (use_store) {
                        const auto ps = pstate->metrics().store;
                        std::cout << "prefix_store cache_n=" << wres2.cache_n
                                  << " flushed=" << flushed
                                  << " store_segments=" << ps.segment_count
                                  << " store_bytes=" << ps.total_disk_bytes << "\n";
                    }
                    std::cout << std::fixed << std::setprecision(2)
                              << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                              << " prompt_n=" << prompt_ids.size()
                              << " predicted_n=" << generated.size() << "\n";
                    print_ids_line("generated_token_ids", warm_gen);
                    // The warm-branch continuation, under its own key: the
                    // oracle chain must compare this, not the first turn's.
                    print_ids_line("warm_branch_token_ids", warm_gen);
                    std::cout << "generated_text="
                              << tokenizer.decode(warm_gen, false) << "\n";
                    prefix_pool.release();
                    draft_runner.reset();
                    if (draft_pool) {
                        draft_pool->unload();
                        draft_pool.reset();
                    }
                    moe_runner.reset();
                    moe_pool.unload();
                    std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                    return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
                }
                if (dflash_runner && sampling.temperature == 0.0f && dump_logits_path.empty()) {
                    const std::uint32_t eff_block_size =
                        dflash_runtime_cfg.has_value()
                            ? dflash_runtime_cfg->block_size
                            : std::min(dflash_runner->config().block_size,
                                       m1infer::core::Gemma4MoeRunner::max_verify_rows());
                    const std::uint32_t eff_max_k = eff_block_size - 1u;
                    const std::uint32_t seq_cap = max_seq + 256u;
                    const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                    m1infer::core::Gemma4PrefixPool prefix_pool(gemma_cfg, ledger, pool_pages, 0, kv_type);
                    auto spec_state = prefix_pool.create_active_state(seq_cap);
                    auto pad_state_pages = [&](m1infer::core::ActivePrefixState& s,
                                               std::uint32_t used_tokens) {
                        auto* pt = static_cast<std::uint32_t*>(s.page_table_buf.contents());
                        const std::uint32_t used_pages = (used_tokens + 255u) / 256u;
                        for (std::uint32_t pi = used_pages; pi < s.max_pages; ++pi) {
                            pt[pi] = pool_pages - 1u;
                        }
                    };
                    m1infer::core::PrefillStats pstats{};
                    if (prompt_ids.size() > 1) {
                        pstats = moe_runner->prefill(
                            std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                            spec_state, 0);
                    }
                    const auto cache_stats_before_decode = moe_pool.expert_cache().stats();
                    const auto t_dec0 = std::chrono::steady_clock::now();
                    std::vector<std::int32_t> generated;
                    m1infer::core::DFlash2SpecStats df_stats{};
                    if (max_tokens > 0) {
                        const auto first_cands = moe_runner->decode_step(
                            prompt_ids.back(),
                            static_cast<std::uint32_t>(prompt_ids.size() - 1), spec_state);
                        BenchSampler sampler(sampling, seed);
                        const auto first_tok = sampler.from_candidates(first_cands, prompt_ids);
                        generated.push_back(first_tok.token_id);
                        auto is_stop = [&](std::int32_t tok) {
                            return !sampling.stop_tokens.empty() &&
                                   std::find(sampling.stop_tokens.begin(),
                                             sampling.stop_tokens.end(), tok) !=
                                       sampling.stop_tokens.end();
                        };
                        if (!is_stop(first_tok.token_id) && generated.size() < max_tokens) {
                            pad_state_pages(spec_state,
                                            static_cast<std::uint32_t>(prompt_ids.size()) +
                                                eff_block_size + 1u);
                            m1infer::core::Gemma4MoeDFlash2TargetAdapter target_adapter(
                                *moe_runner, spec_state,
                                [&](m1infer::core::ActivePrefixState& s, std::uint32_t new_len) {
                                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                                },
                                eff_block_size, &moe_pool.expert_cache());
                            m1infer::core::DFlash2RunnerAdapter draft_adapter(
                                *dflash_runner, dflash_tap);
                            auto acfg_override = m1infer::core::AdaptiveSpecConfig::dflash2_default();
                            acfg_override.initial_k = eff_max_k;
                            acfg_override.max_k = eff_max_k;
                            acfg_override.min_k =
                                spec_min_k_explicit ? std::min(spec_k_cfg.min_k, eff_max_k) : eff_max_k;
                            acfg_override.enabled = spec_k_cfg.enabled;
                            const auto acfg = m1infer::core::resolve_spec_config(
                                acfg_override, m1infer::core::AdaptiveSpecConfig::dflash2_default());
                            m1infer::core::SuffixDrafterConfig scfg;
                            scfg.max_k = eff_max_k;
                            m1infer::core::DFlash2Speculator spec(
                                target_adapter, draft_adapter, acfg, scfg);
                            spec.reset(prompt_ids, first_tok.token_id);
                            DFlash2BenchAdapter round_adapter(spec, &moe_pool.expert_cache());
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.stop_tokens = sampling.stop_tokens;
                            tcfg.max_draft_k = eff_max_k;
                            tcfg.log_opts = {
                                "gemma4moe-dflash2", "M1INFER_STAGE_PROFILE", nullptr, false};
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            (void)m1infer::core::run_speculative_turn(round_adapter, tcfg, tcbs);
                            df_stats = spec.dflash2_stats();
                        }
                    }
                    const double decode_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_dec0)
                            .count();
                    const auto cache_stats_after_decode = moe_pool.expert_cache().stats();
                    const std::uint64_t dh =
                        cache_stats_after_decode.hits - cache_stats_before_decode.hits;
                    const std::uint64_t dm =
                        cache_stats_after_decode.misses - cache_stats_before_decode.misses;
                    const double decode_hit_rate =
                        (dh + dm) > 0 ? static_cast<double>(dh) / static_cast<double>(dh + dm) : 0.0;
                    const double decode_tps =
                        decode_ms > 0.0
                            ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                            : 0.0;
                    const std::string gen_text =
                        tokenizer.decode(generated, /*skip_special_tokens=*/false);
                    std::cout << std::fixed << std::setprecision(2)
                              << "model=" << model_path << " mode=spec_gemma4moe_dflash2"
                              << " draft_model=" << draft_model_path
                              << " draft_ledger_bytes=" << draft_ledger_bytes
                              << " dflash_block_size=" << eff_block_size
                              << " dflash_top_k=" << dflash_runner->config().selector_top_k
                              << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                              << " prompt_n=" << prompt_ids.size()
                              << " predicted_n=" << generated.size()
                              << " prefill_ms=" << pstats.elapsed_ms
                              << " decode_ms=" << decode_ms
                              << " predicted_per_second=" << decode_tps
                              << " load_ms=" << load_ms
                              << " spec_rounds=" << df_stats.rounds
                              << " spec_drafted=" << df_stats.drafted_tokens
                              << " spec_accepted=" << df_stats.accepted_tokens
                              << " spec_accept_rate=" << std::setprecision(4)
                              << df_stats.acceptance_rate()
                              << " spec_tok_per_round=" << std::setprecision(3)
                              << df_stats.tokens_per_round()
                              << std::setprecision(2)
                              << " spec_draft_ms=" << df_stats.draft_ms
                              << " spec_verify_ms=" << df_stats.verify_ms
                              << " spec_rollback_ms=" << df_stats.rollback_ms
                              << " expert_cache_hits=" << cache_stats_after_decode.hits
                              << " expert_cache_misses=" << cache_stats_after_decode.misses
                              << " expert_cache_hit_rate=" << std::setprecision(4)
                              << decode_hit_rate
                              << " generated_text=" << std::quoted(gen_text) << "\n";
                    moe_runner->set_hidden_state_tap(nullptr);
                    dflash_tap.release();
                    dflash_runner.reset();
                    return 0;
                }
                if (draft_runner && sampling.temperature == 0.0f && dump_logits_path.empty()) {
                    const std::uint32_t seq_cap = max_seq + 256u;
                    const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                    m1infer::core::Gemma4PrefixPool prefix_pool(gemma_cfg, ledger, pool_pages, 0, kv_type);
                    auto spec_state = prefix_pool.create_active_state(seq_cap);
                    auto pad_state_pages = [&](m1infer::core::ActivePrefixState& s,
                                               std::uint32_t used_tokens) {
                        auto* pt = static_cast<std::uint32_t*>(s.page_table_buf.contents());
                        const std::uint32_t used_pages = (used_tokens + 255u) / 256u;
                        for (std::uint32_t pi = used_pages; pi < s.max_pages; ++pi) {
                            pt[pi] = pool_pages - 1u;
                        }
                    };
                    m1infer::core::PrefillStats pstats{};
                    if (prompt_ids.size() > 1) {
                        pstats = moe_runner->prefill(
                            std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                            spec_state, 0);
                    }
                    const auto cache_stats_before_decode = moe_pool.expert_cache().stats();
                    const auto t_dec0 = std::chrono::steady_clock::now();
                    std::vector<std::int32_t> generated;
                    m1infer::core::SpecDecodeStats spec_stats{};
                    if (max_tokens > 0) {
                        const auto first_cands = moe_runner->decode_step(
                            prompt_ids.back(),
                            static_cast<std::uint32_t>(prompt_ids.size() - 1), spec_state);
                        BenchSampler sampler(sampling, seed);
                        const auto first_tok = sampler.from_candidates(first_cands, prompt_ids);
                        generated.push_back(first_tok.token_id);
                        auto is_stop = [&](std::int32_t tok) {
                            return !sampling.stop_tokens.empty() &&
                                   std::find(sampling.stop_tokens.begin(),
                                             sampling.stop_tokens.end(), tok) !=
                                       sampling.stop_tokens.end();
                        };
                        if (!is_stop(first_tok.token_id) && generated.size() < max_tokens) {
                            pad_state_pages(spec_state,
                                            static_cast<std::uint32_t>(prompt_ids.size()) +
                                                m1infer::core::kGemma4MtpMaxDraftSteps + 1u);
                            const auto rollback_kv_fn =
                                [&](m1infer::core::ActivePrefixState& s, std::uint32_t new_len) {
                                    (void)prefix_pool.rollback_kv_tail(s, new_len);
                                };
                            const auto resolved_mtp_cfg = m1infer::core::resolve_spec_config(
                                gemma_spec_res->cfg,
                                m1infer::core::AdaptiveSpecConfig::gemma4_mtp_default(
                                    m1infer::core::kGemma4MtpTunedDraftCap,
                                    m1infer::core::kGemma4MtpMaxDraftSteps));
                            m1infer::core::Gemma4MtpSpeculator spec(
                                [&](std::span<const std::int32_t> tokens,
                                    m1infer::core::ActivePrefixState& s,
                                    std::uint32_t start_pos) {
                                    return moe_runner->verify_batch(tokens, s, start_pos);
                                },
                                *draft_runner, rollback_kv_fn, resolved_mtp_cfg);
                            if (gemma_spec_res->fixed_k > 0) {
                                spec.set_fixed_k(gemma_spec_res->fixed_k);
                            }
                            spec.reset(first_tok.token_id,
                                       static_cast<std::uint32_t>(prompt_ids.size()),
                                       moe_runner->last_h_nextn_f16());
                            Gemma4MtpBenchAdapter round_adapter(
                                spec, spec_state, rollback_kv_fn, &moe_pool.expert_cache());
                            m1infer::core::SpeculativeTurnConfig tcfg;
                            tcfg.gen_cap = static_cast<std::uint32_t>(max_tokens - generated.size());
                            tcfg.stop_tokens = sampling.stop_tokens;
                            tcfg.max_draft_k = m1infer::core::kGemma4MtpMaxDraftSteps;
                            tcfg.log_opts = {
                                "gemma4moe-mtp", "M1INFER_STAGE_PROFILE", "M1INFER_MTP_STATS", false};
                            tcfg.log_attribution = false;
                            m1infer::core::SpeculativeTurnCallbacks tcbs;
                            tcbs.emit_token = [&](std::int32_t tok) { generated.push_back(tok); };
                            spec_stats = m1infer::core::run_speculative_turn(
                                             round_adapter, tcfg, tcbs)
                                             .stats;
                        }
                    }
                    const double decode_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_dec0)
                            .count();
                    const auto cache_stats_after_decode = moe_pool.expert_cache().stats();
                    const double decode_hit_rate = m1infer::core::compute_expert_cache_hit_rate(
                        {cache_stats_before_decode.hits, cache_stats_before_decode.misses, true},
                        {cache_stats_after_decode.hits, cache_stats_after_decode.misses, true});
                    if (decode_hit_rate >= 0.0) {
                        spec_stats.expert_cache_hit_rate = decode_hit_rate;
                    }
                    bool parity_ok = true;
                    if (verify_parity) {
                        auto ref_state = moe_runner->create_prefix_state(max_seq, kv_type);
                        if (prompt_ids.size() > 1) {
                            (void)moe_runner->prefill(
                                std::span<const std::int32_t>(prompt_ids.data(),
                                                              prompt_ids.size() - 1),
                                ref_state, 0);
                        }
                        const auto ref_before = moe_pool.expert_cache().stats();
                        BenchDriver ref_driver(sampling, seed, max_tokens);
                        auto& ref_sampler = ref_driver.sampler();
                        const auto ref_decoded = ref_driver.decode(
                            prompt_ids,
                            [&](std::span<const std::int32_t> rec)
                                -> std::optional<m1infer::core::SampleResult> {
                                return ref_sampler.from_candidates(
                                    moe_runner->decode_step(
                                        prompt_ids.back(),
                                        static_cast<std::uint32_t>(prompt_ids.size() - 1),
                                        ref_state),
                                    rec);
                            },
                            [&](std::int32_t token, std::uint32_t pos,
                                std::span<const std::int32_t> rec) {
                                return ref_sampler.from_candidates(
                                    moe_runner->decode_step(token, pos, ref_state), rec);
                            },
                            [] {});
                        const auto ref_after = moe_pool.expert_cache().stats();
                        const double baseline_hr = m1infer::core::compute_expert_cache_hit_rate(
                            {ref_before.hits, ref_before.misses, true},
                            {ref_after.hits, ref_after.misses, true});
                        if (baseline_hr >= 0.0) {
                            spec_stats.baseline_expert_cache_hit_rate = baseline_hr;
                        }
                        const std::size_t n_cmp =
                            std::min(generated.size(), ref_decoded.generated.size());
                        const std::size_t exact =
                            exact_token_match(generated, ref_decoded.generated);
                        parity_ok =
                            (generated.size() == ref_decoded.generated.size() && exact == n_cmp);
                        std::cout << "spec_parity=" << (parity_ok ? "PASS" : "FAIL")
                                  << " exact=" << exact << "/" << n_cmp << "\n";
                    }
                    const double decode_tps =
                        decode_ms > 0.0
                            ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                            : 0.0;
                    const std::string gen_text =
                        tokenizer.decode(generated, /*skip_special_tokens=*/false);
                    const auto cache_stats = moe_pool.expert_cache().stats();
                    std::cout << std::fixed << std::setprecision(2)
                              << "model=" << model_path << " mode=spec_gemma4moe_mtp"
                              << " draft_model=" << draft_model_path
                              << " draft_ledger_bytes=" << draft_ledger_bytes
                              << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                              << " prompt_n=" << prompt_ids.size()
                              << " predicted_n=" << generated.size()
                              << " prefill_ms=" << pstats.elapsed_ms
                              << " decode_ms=" << decode_ms
                              << " predicted_per_second=" << decode_tps
                              << " load_ms=" << load_ms
                              << " spec_k_initial=" << gemma_spec_res->cfg.initial_k
                              << " spec_k_max=" << gemma_spec_res->cfg.max_k
                              << " spec_k_final=" << spec_stats.final_k
                              << " spec_rounds=" << spec_stats.draft_rounds
                              << " spec_drafted=" << spec_stats.drafted
                              << " spec_accepted=" << spec_stats.accepted
                              << " spec_accept_rate=" << std::setprecision(4)
                              << spec_stats.accept_rate()
                              << " spec_accepted_per_step=" << std::setprecision(3)
                              << spec_stats.accepted_per_step()
                              << " spec_tok_per_step=" << spec_stats.tokens_per_step()
                              << std::setprecision(2)
                              << " spec_draft_ms=" << spec_stats.draft_ms
                              << " spec_verify_ms=" << spec_stats.verify_ms
                              << " spec_rollback_ms=" << spec_stats.rollback_ms
                              << " spec_mean_draft_ms=" << spec_stats.mean_draft_ms()
                              << " spec_mean_verify_ms=" << spec_stats.mean_verify_ms()
                              << " expert_union_unique_per_step="
                              << spec_stats.mean_verify_union_unique()
                              << " expert_cache_hits=" << cache_stats.hits
                              << " expert_cache_misses=" << cache_stats.misses
                              << " expert_cache_hit_rate=" << std::setprecision(4)
                              << (spec_stats.expert_cache_hit_rate >= 0.0
                                      ? spec_stats.expert_cache_hit_rate
                                      : cache_stats.hit_rate());
                    if (spec_stats.has_expert_cache_hit_rate_delta()) {
                        std::cout << " expert_cache_hit_rate_delta="
                                  << std::showpos << spec_stats.expert_cache_hit_rate_delta()
                                  << std::noshowpos;
                    }
                    std::cout << "\n";
                    if (std::getenv("M1INFER_STAGE_PROFILE") != nullptr) {
                        m1infer::core::SpecTurnLogOptions log_opts{
                            "gemma4moe-mtp", "M1INFER_STAGE_PROFILE", "M1INFER_MTP_STATS", false};
                        m1infer::core::log_spec_turn_attribution(log_opts, spec_stats);
                    }
                    print_ids_line("prompt_token_ids", prompt_ids);
                    print_ids_line("generated_token_ids", generated);
                    std::cout << "generated_text=" << gen_text << "\n";
                    draft_runner.reset();
                    if (draft_pool) {
                        draft_pool->unload();
                        draft_pool.reset();
                    }
                    prefix_pool.release();
                    moe_runner.reset();
                    moe_pool.unload();
                    std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes()
                              << "\n";
                    return (parity_ok && ledger.reserved_bytes() == 0) ? 0 : 1;
                }
                auto state = moe_runner->create_prefix_state(max_seq, kv_type);
                m1infer::core::PrefillStats pstats{};
                std::vector<float> first_logits;
                const auto cache_stats_before_prefill = moe_pool.expert_cache().stats();
                if (!dump_logits_path.empty()) {
                    const auto t0 = std::chrono::steady_clock::now();
                    first_logits = moe_runner->eval_logits_f32(prompt_ids, state, 0);
                    const auto t1 = std::chrono::steady_clock::now();
                    pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
                    pstats.elapsed_ms =
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    if (!write_logits_file(dump_logits_path, first_logits)) return 1;
                } else if (prompt_ids.size() > 1) {
                    pstats = moe_runner->prefill(
                        std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                        state, 0);
                }
                const auto cache_stats_after_prefill = moe_pool.expert_cache().stats();
                BenchDriver driver(sampling, seed, max_tokens);
                auto& sampler = driver.sampler();
                const auto decoded = driver.decode(
                    prompt_ids,
                    [&](std::span<const std::int32_t> recent)
                        -> std::optional<m1infer::core::SampleResult> {
                        if (!dump_logits_path.empty()) {
                            return sampler.from_logits(first_logits, recent);
                        }
                        return sampler.from_candidates(
                            moe_runner->decode_step(
                                prompt_ids.back(),
                                static_cast<std::uint32_t>(prompt_ids.size() - 1), state),
                            recent);
                    },
                    [&](std::int32_t token, std::uint32_t pos,
                        std::span<const std::int32_t> recent) {
                        return sampler.from_candidates(
                            moe_runner->decode_step(token, pos, state), recent);
                    },
                    [] {});
                const auto& generated = decoded.generated;
                const double decode_ms = decoded.decode_ms;
                const double decode_tps =
                    decode_ms > 0.0 ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                                    : 0.0;
                const std::string gen_text =
                    tokenizer.decode(generated, /*skip_special_tokens=*/false);
                const auto cache_stats = moe_pool.expert_cache().stats();
                std::cout << std::fixed << std::setprecision(2)
                          << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                          << " prompt_n=" << prompt_ids.size()
                          << " predicted_n=" << generated.size()
                          << " prefill_ms=" << pstats.elapsed_ms
                          << " prompt_per_second=" << pstats.tok_per_sec()
                          << " decode_ms=" << decode_ms
                          << " predicted_per_second=" << decode_tps
                          << " load_ms=" << load_ms
                          << " expert_cache_hits=" << cache_stats.hits
                          << " expert_cache_misses=" << cache_stats.misses
                          << " expert_cache_hit_rate=" << cache_stats.hit_rate()
                          << cache_phase_stats("prefill", cache_stats_before_prefill,
                                               cache_stats_after_prefill)
                          << cache_phase_stats("decode", cache_stats_after_prefill, cache_stats)
                          << "\n";
                print_ids_line("prompt_token_ids", prompt_ids);
                print_ids_line("generated_token_ids", generated);
                std::cout << "generated_text=" << gen_text << "\n";
                draft_runner.reset();
                if (draft_pool) {
                    draft_pool->unload();
                    draft_pool.reset();
                }
                moe_runner.reset();
                moe_pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return ledger.reserved_bytes() == 0 ? 0 : 1;
            }
        }
        m1infer::core::MemoryLedger ledger(globals.max_memory_gib);

        if (bench_pack.architecture() == "gemma4") {
            auto gpool = m1infer::core::RamResidentModelPool::load(bench_pack, ledger);
            const auto gtokenizer = m1infer::core::Gemma4Tokenizer::from_weight_pack(bench_pack);
            m1infer::core::Gemma4RunnerOptions gropts;
            gropts.shader_dir = globals.shader_dir;
            gropts.no_shader_cache = globals.no_shader_cache;
            gropts.max_chunk_tokens =
                resolve_chunk_size(m1infer::core::ResidencyMode::RamResident);
            m1infer::core::Gemma4Runner grunner(bench_pack, gpool, gropts);

            std::vector<std::int32_t> prompt_ids;
            if (prompt_tokens_synth > 0) {
                prompt_ids.resize(prompt_tokens_synth);
                for (std::uint32_t i = 0; i < prompt_tokens_synth; ++i) {
                    prompt_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
            } else {
                prompt_ids = gtokenizer.encode(prompt, true);
            }
            if (prompt_ids.empty()) {
                std::cerr << "m1infer bench: prompt tokenized to 0 tokens\n";
                return 1;
            }
            const auto kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                        : m1infer::metal::KvQuantType::Q8_0;
            if (grunner.config().eos_token_id >= 0) {
                sampling.stop_tokens.push_back(grunner.config().eos_token_id);
            }
            if (const std::int32_t turn_end = gtokenizer.token_to_id("<turn|>"); turn_end >= 0 &&
                std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), turn_end) ==
                    sampling.stop_tokens.end()) {
                sampling.stop_tokens.push_back(turn_end);
            }

            auto gen_from = [&](const std::vector<float>& logits,
                                std::span<const std::int32_t> ctx,
                                m1infer::core::ActivePrefixState& st) {
                BenchDriver driver(sampling, seed, max_tokens);
                auto& sampler = driver.sampler();
                return driver
                    .decode(
                        std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                        [&](std::span<const std::int32_t> rec)
                            -> std::optional<m1infer::core::SampleResult> {
                            return sampler.from_logits(logits, rec);
                        },
                        [&](std::int32_t token, std::uint32_t pos,
                            std::span<const std::int32_t> rec) {
                            return sampler.from_candidates(
                                grunner.decode_step(token, pos, st), rec);
                        },
                        [] {})
                    .generated;
            };

            const bool use_warm =
                warm_prefix || prefix_store_flush || prefix_store_restore;
            const std::uint32_t seq_cap =
                static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
            std::vector<std::int32_t> generated;
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            bool ok = true;

            if (use_warm) {
                const bool use_store = prefix_store_flush || prefix_store_restore;
                const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                m1infer::core::Gemma4PrefixPool prefix_pool(
                    grunner.config(), ledger, pool_pages, 0, kv_type);
                auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                if (use_store) {
                    m1infer::core::PrefixStateStoreConfig ps_cfg;
                    if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                    ps_cfg.max_bytes = static_cast<std::uint64_t>(
                        ps_gib * 1024.0 * 1024.0 * 1024.0);
                    ps_cfg.model_file_fingerprint =
                        m1infer::core::PrefixState::compute_model_fingerprint(model_path);
                    pstate->open_store(ps_cfg);
                }
                auto st = prefix_pool.create_active_state(seq_cap);

                const auto t0 = std::chrono::steady_clock::now();
                m1infer::core::WarmPrefillResult wres1;
                const auto logits1 = grunner.eval_logits_f32_warm(
                    prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                const auto t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!write_logits_file(dump_logits_path, logits1)) return 1;
                const auto dt0 = std::chrono::steady_clock::now();
                generated = gen_from(logits1, prompt_ids, st);
                const auto dt1 = std::chrono::steady_clock::now();
                decode_ms = std::chrono::duration<double, std::milli>(dt1 - dt0).count();

                // Branched/linear second turn vs Cold Prefill self-parity.
                auto suffix = gtokenizer.encode(branch_suffix, true);
                if (!suffix.empty() &&
                    suffix.front() == gtokenizer.bos_token_id()) {
                    suffix.erase(suffix.begin());
                }
                auto turn2 = prompt_ids;
                turn2.insert(turn2.end(), suffix.begin(), suffix.end());
                m1infer::core::WarmPrefillResult wres2;
                const auto warm_logits2 = grunner.eval_logits_f32_warm(
                    turn2, prefix_pool, st, {.branch_id = 1}, &wres2);
                const auto warm_gen2 = gen_from(warm_logits2, turn2, st);

                auto cold_st = grunner.create_prefix_state(seq_cap, kv_type);
                const auto cold_logits2 =
                    eval_cold_matched(grunner, turn2, wres2.cache_n, cold_st);
                const auto cold_gen2 = gen_from(cold_logits2, turn2, cold_st);

                double dot = 0.0, na = 0.0, nb = 0.0;
                for (std::size_t i = 0; i < warm_logits2.size(); ++i) {
                    dot += static_cast<double>(warm_logits2[i]) * cold_logits2[i];
                    na += static_cast<double>(warm_logits2[i]) * warm_logits2[i];
                    nb += static_cast<double>(cold_logits2[i]) * cold_logits2[i];
                }
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                std::size_t exact = 0;
                const std::size_t n_cmp = std::min(warm_gen2.size(), cold_gen2.size());
                for (std::size_t i = 0; i < n_cmp; ++i) {
                    if (warm_gen2[i] == cold_gen2[i]) ++exact;
                }
                std::cout << std::setprecision(6)
                          << "parity cosine=" << cos_sim << " token_match=" << exact << "/"
                          << n_cmp << " cache_n=" << wres2.cache_n
                          << " restored=" << (wres2.restored_from_prefix_store ? 1 : 0) << "\n";
                // The warm-branch continuation, under its own key: the oracle
                // chain must compare this, not the first turn's.
                print_ids_line("warm_branch_token_ids", warm_gen2);
                ok = cos_sim >= 0.999 && exact == n_cmp;

                std::size_t flushed = 0;
                if (prefix_store_flush) flushed = pstate->spill_all(false);
                if (use_store) {
                    const auto ps = pstate->metrics().store;
                    std::cout << "prefix_store cache_n=" << wres2.cache_n
                              << " flushed=" << flushed
                              << " store_segments=" << ps.segment_count
                              << " store_bytes=" << ps.total_disk_bytes << "\n";
                }
                prefix_pool.release();
            } else {
                auto st = grunner.create_prefix_state(seq_cap, kv_type);
                const auto t0 = std::chrono::steady_clock::now();
                const auto logits = grunner.eval_logits_f32(prompt_ids, st, 0);
                const auto t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!write_logits_file(dump_logits_path, logits)) return 1;
                const auto dt0 = std::chrono::steady_clock::now();
                generated = gen_from(logits, prompt_ids, st);
                const auto dt1 = std::chrono::steady_clock::now();
                decode_ms = std::chrono::duration<double, std::milli>(dt1 - dt0).count();
            }

            const double prompt_tps = prefill_ms > 0.0
                ? static_cast<double>(prompt_ids.size()) * 1000.0 / prefill_ms
                : 0.0;
            const double decode_tps = (decode_ms > 0.0 && !generated.empty())
                ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
                : 0.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "model=" << model_path
                      << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                      << " prompt_n=" << prompt_ids.size()
                      << " predicted_n=" << generated.size()
                      << " prefill_ms=" << prefill_ms
                      << " prompt_per_second=" << prompt_tps
                      << " decode_ms=" << decode_ms
                      << " predicted_per_second=" << decode_tps << "\n";
            print_ids_line("prompt_token_ids", prompt_ids);
            print_ids_line("generated_token_ids", generated);
            std::cout << "generated_text="
                      << gtokenizer.decode(generated, false) << "\n";
            return ok ? 0 : 1;
        }

        auto pool = m1infer::core::RamResidentModelPool::load(bench_pack, ledger);
        const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_weight_pack(bench_pack);

        m1infer::core::Qwen35RunnerOptions runner_opts;
        runner_opts.shader_dir = globals.shader_dir;
        runner_opts.no_shader_cache = globals.no_shader_cache;
        runner_opts.max_chunk_tokens =
            resolve_chunk_size(m1infer::core::ResidencyMode::RamResident);
        m1infer::core::Qwen35Runner runner(bench_pack, pool, runner_opts, &ledger);

        std::vector<std::int32_t> prompt_ids;
        if (prompt_tokens_synth > 0) {
            prompt_ids.resize(prompt_tokens_synth);
            for (std::uint32_t i = 0; i < prompt_tokens_synth; ++i) {
                prompt_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
            }
        } else {
            prompt_ids = tokenizer.encode(prompt, /*parse_special=*/true);
        }
        if (prompt_ids.empty()) {
            std::cerr << "m1infer bench: prompt tokenized to 0 tokens\n";
            return 1;
        }

        const std::uint32_t max_seq = static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 256u;
        const auto kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                    : m1infer::metal::KvQuantType::Q8_0;

        if (runner.config().eos_token_id >= 0) {
            sampling.stop_tokens.push_back(runner.config().eos_token_id);
        }
        if (const std::int32_t im_end = tokenizer.token_to_id("<|im_end|>"); im_end >= 0) {
            sampling.stop_tokens.push_back(im_end);
        }

        if (prefix_store_flush || prefix_store_restore || prefix_store_evict_test || prefix_store_64k_bench) {
            if (subagent_handoff) {
                std::cerr << "m1infer bench: --subagent-handoff cannot be combined with "
                             "--prefix-store-flush/--prefix-store-restore\n";
                return 2;
            }
            m1infer::core::PrefixStateStoreConfig ps_cfg;
            if (!ps_dir.empty()) {
                ps_cfg.store_dir = ps_dir;
            }
            ps_cfg.max_bytes = static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
            ps_cfg.model_file_fingerprint =
                m1infer::core::PrefixState::compute_model_fingerprint(model_path);

            auto sample_from_logits = [&](const std::vector<float>& logits,
                                          std::span<const std::int32_t> ctx,
                                          m1infer::core::ActivePrefixState& st) {
                BenchDriver driver(sampling, seed, max_tokens);
                auto& sampler = driver.sampler();
                return driver
                    .decode(
                        std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                        [&](std::span<const std::int32_t> rec)
                            -> std::optional<m1infer::core::SampleResult> {
                            return sampler.from_logits(logits, rec);
                        },
                        [&](std::int32_t token, std::uint32_t pos,
                            std::span<const std::int32_t> rec) {
                            return sampler.from_candidates(
                                runner.decode_step(token, pos, st), rec);
                        },
                        [] {})
                    .generated;
            };

            auto check_parity = [&](const std::vector<float>& warm_logits,
                                    const std::vector<std::int32_t>& warm_gen,
                                    std::span<const std::int32_t> full_tokens,
                                    std::uint32_t seq_cap) -> bool {
                auto cold_st = runner.create_prefix_state(seq_cap, kv_type);
                const auto cold_logits = runner.eval_logits_f32(full_tokens, cold_st, 0);
                const auto cold_gen = sample_from_logits(cold_logits, full_tokens, cold_st);
                const double cos_sim = cosine_similarity(warm_logits, cold_logits);
                const std::size_t n_cmp = std::min(warm_gen.size(), cold_gen.size());
                const std::size_t exact = exact_token_match(warm_gen, cold_gen);
                std::cout << std::setprecision(6)
                          << "parity cosine=" << cos_sim
                          << " token_match=" << exact << "/" << n_cmp << "\n";
                return cos_sim >= 0.999 && exact == n_cmp;
            };

            if (prefix_store_64k_bench) {
                const std::uint32_t branch_len = std::max<std::uint32_t>(512, system_tokens);
                const std::uint32_t branch_pages = (branch_len + 255u) / 256u;
                const std::uint32_t pool_pages = branch_pages + 16u;

                const auto attn_cfg = runner.config().attn_config(kv_type);
                const std::uint64_t page_bytes_per_layer =
                    m1infer::metal::PagedAttention::kv_page_bytes(attn_cfg);
                std::uint32_t n_attn = 0;
                for (std::uint32_t l = 0; l < runner.config().n_layers; ++l) {
                    if (runner.config().is_full_attention(l)) ++n_attn;
                }
                const std::uint64_t bytes_per_kv_page =
                    static_cast<std::uint64_t>(n_attn) * 2ULL * page_bytes_per_layer;
                const auto ssm_cfg = runner.config().ssm_config();
                const std::uint64_t ssm_cp_bytes =
                    static_cast<std::uint64_t>(runner.config().n_layers - n_attn) *
                    (static_cast<std::uint64_t>(ssm_cfg.conv_history_len()) * ssm_cfg.qkv_dim() * sizeof(float) +
                     static_cast<std::uint64_t>(ssm_cfg.n_v_heads) * ssm_cfg.d_head * ssm_cfg.d_head * sizeof(float));
                // Allow branch_a (branch_pages + 1 TurnTip) to fit, while a 512-token branch_b
                // forces eviction of branch_a's active tip to PrefixStore.
                const std::uint64_t max_ram_bytes =
                    static_cast<std::uint64_t>(branch_pages) * bytes_per_kv_page +
                    ssm_cp_bytes + 1024ULL;

                m1infer::core::Qwen35PrefixPool prefix_pool(
                    runner.config(), ledger, pool_pages, max_ram_bytes, kv_type);
                auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                pstate->open_store(ps_cfg);

                std::vector<std::int32_t> branch_a(branch_len);
                for (std::uint32_t i = 0; i < branch_len; ++i) {
                    branch_a[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
                std::vector<std::int32_t> branch_b(512);
                for (std::uint32_t i = 0; i < 512; ++i) {
                    branch_b[i] = static_cast<std::int32_t>(5100 + (i % 1000));
                }

                // Populate branch_a KV pages and SSM checkpoint deterministically.
                auto lease_a = pstate->acquire(branch_a, /*branch_id=*/1);
                const auto pt_a = lease_a.page_table();
                auto kv_view = prefix_pool.kv_pool_view();
                for (std::uint32_t pi = 0; pi < branch_pages; ++pi) {
                    const std::uint32_t pid = pt_a[pi];
                    for (std::uint32_t l = 0; l < n_attn; ++l) {
                        auto* kp = static_cast<std::uint8_t*>(kv_view.k_pools[l]) +
                                   static_cast<std::size_t>(pid) * page_bytes_per_layer;
                        auto* vp = static_cast<std::uint8_t*>(kv_view.v_pools[l]) +
                                   static_cast<std::size_t>(pid) * page_bytes_per_layer;
                        std::memset(kp, static_cast<int>((pi + l * 7 + 1) & 0xFF), page_bytes_per_layer);
                        std::memset(vp, static_cast<int>((pi + l * 13 + 5) & 0xFF), page_bytes_per_layer);
                    }
                }
                auto st_tmp = prefix_pool.create_active_state(branch_len + 256u);
                auto cp_a = prefix_pool.capture_checkpoint(
                    st_tmp, m1infer::core::CheckpointKind::TurnTip, branch_len, /*branch_id=*/1);
                for (std::size_t l = 0; l < cp_a.layer_blobs.size(); ++l) {
                    if (!cp_a.layer_blobs[l].empty()) {
                        cp_a.layer_blobs[l][0] = static_cast<std::uint8_t>((l + 1) & 0xFF);
                        cp_a.layer_blobs[l].back() = static_cast<std::uint8_t>((l * 3 + 7) & 0xFF);
                    }
                }
                const auto expected_cp_blobs = cp_a.layer_blobs;
                lease_a.record_checkpoint(std::move(cp_a));
                lease_a.commit(branch_a);

                // Commit competing branch_b -> evicts branch_a's active tip to PrefixStore.
                auto lease_b = pstate->acquire(branch_b, /*branch_id=*/2);
                auto cp_b = prefix_pool.capture_checkpoint(
                    st_tmp, m1infer::core::CheckpointKind::TurnTip, 512, /*branch_id=*/2);
                lease_b.record_checkpoint(std::move(cp_b));
                lease_b.commit(branch_b);

                const auto after_evict = pstate->lookup(branch_a);
                const auto cache_st = pstate->metrics().cache;
                std::cout << "bench64k cache_n_after_evict=" << after_evict.cache_n
                          << " tip_spills=" << cache_st.tip_spills << "\n";

                double restore_ms = 0.0;
                const bool restored = prefix_pool.try_restore_from_prefix_store(
                    branch_a, /*branch_id=*/1, &restore_ms);
                const auto after_restore = pstate->lookup(branch_a);

                bool bit_exact = restored &&
                                 (after_evict.cache_n == 0) &&
                                 (cache_st.tip_spills >= 1) &&
                                 (after_restore.cache_n == branch_len) &&
                                 (after_restore.page_table.size() == branch_pages) &&
                                 (after_restore.checkpoint != nullptr) &&
                                 (after_restore.checkpoint->layer_blobs == expected_cp_blobs);
                if (bit_exact) {
                    for (std::uint32_t pi = 0; pi < branch_pages && bit_exact; ++pi) {
                        const std::uint32_t pid = after_restore.page_table[pi];
                        for (std::uint32_t l = 0; l < n_attn; ++l) {
                            const auto* kp = static_cast<const std::uint8_t*>(kv_view.k_pools[l]) +
                                             static_cast<std::size_t>(pid) * page_bytes_per_layer;
                            const auto* vp = static_cast<const std::uint8_t*>(kv_view.v_pools[l]) +
                                             static_cast<std::size_t>(pid) * page_bytes_per_layer;
                            const std::uint8_t ek = static_cast<std::uint8_t>((pi + l * 7 + 1) & 0xFF);
                            const std::uint8_t ev = static_cast<std::uint8_t>((pi + l * 13 + 5) & 0xFF);
                            if (kp[0] != ek || kp[page_bytes_per_layer - 1] != ek ||
                                vp[0] != ev || vp[page_bytes_per_layer - 1] != ev) {
                                bit_exact = false;
                                break;
                            }
                        }
                    }
                }

                std::cout << std::fixed << std::setprecision(2)
                          << "bench64k restored=" << (restored ? 1 : 0)
                          << " cache_n=" << after_restore.cache_n
                          << " prefix_restore_ms=" << restore_ms
                          << " bit_exact=" << (bit_exact ? 1 : 0) << "\n";

                prefix_pool.release();
                pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return (bit_exact && restore_ms < 500.0 && ledger.reserved_bytes() == 0) ? 0 : 1;
            }

            if (prefix_store_evict_test) {
                const std::uint32_t branch_len = std::max<std::uint32_t>(512, system_tokens);
                const std::uint32_t branch_pages = (branch_len + 255u) / 256u;
                const std::uint32_t pool_pages = branch_pages + 16u;

                const auto attn_cfg = runner.config().attn_config(kv_type);
                const std::uint64_t page_bytes_per_layer =
                    m1infer::metal::PagedAttention::kv_page_bytes(attn_cfg);
                std::uint32_t n_attn = 0;
                for (std::uint32_t l = 0; l < runner.config().n_layers; ++l) {
                    if (runner.config().is_full_attention(l)) ++n_attn;
                }
                const std::uint64_t bytes_per_kv_page =
                    static_cast<std::uint64_t>(n_attn) * 2ULL * page_bytes_per_layer;
                const auto ssm_cfg = runner.config().ssm_config();
                const std::uint64_t ssm_cp_bytes =
                    static_cast<std::uint64_t>(runner.config().n_layers - n_attn) *
                    (static_cast<std::uint64_t>(ssm_cfg.conv_history_len()) * ssm_cfg.qkv_dim() * sizeof(float) +
                     static_cast<std::uint64_t>(ssm_cfg.n_v_heads) * ssm_cfg.d_head * ssm_cfg.d_head * sizeof(float));
                const std::uint64_t max_ram_bytes =
                    static_cast<std::uint64_t>(branch_pages) * bytes_per_kv_page +
                    ssm_cp_bytes + 4ULL * 1024ULL * 1024ULL;

                m1infer::core::Qwen35PrefixPool prefix_pool(
                    runner.config(), ledger, pool_pages, max_ram_bytes, kv_type);
                auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                pstate->open_store(ps_cfg);
                auto st = prefix_pool.create_active_state(branch_len + 2048u);

                std::vector<std::int32_t> branch_a(branch_len);
                for (std::uint32_t i = 0; i < branch_len; ++i) {
                    branch_a[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
                std::vector<std::int32_t> branch_b(512);
                for (std::uint32_t i = 0; i < 512; ++i) {
                    branch_b[i] = static_cast<std::int32_t>(2100 + (i % 1000));
                }
                std::vector<std::int32_t> suffix_64(64);
                for (std::uint32_t i = 0; i < 64; ++i) {
                    suffix_64[i] = static_cast<std::int32_t>(4000 + i);
                }
                auto branch_a_ext = branch_a;
                branch_a_ext.insert(branch_a_ext.end(), suffix_64.begin(), suffix_64.end());

                // 1. Single Cold Prefill of branch_a.
                (void)runner.prefill_warm(branch_a, prefix_pool, st, {.branch_id = 1});

                // 2. Capture exact parity reference on branch_a + suffix_64 using spare tail pages
                //    so branch_a's committed pages [0..branch_pages-1] remain untouched.
                std::vector<float> ref_logits;
                std::vector<std::int32_t> ref_gen;
                {
                    auto ref_st = prefix_pool.create_active_state(branch_len + 2048u);
                    const auto a_match = pstate->lookup(branch_a);
                    auto* ref_pt = static_cast<std::uint32_t*>(ref_st.page_table_buf.contents());
                    for (std::uint32_t p = 0; p < a_match.page_table.size(); ++p) {
                        ref_pt[p] = a_match.page_table[p];
                    }
                    for (std::uint32_t p = static_cast<std::uint32_t>(a_match.page_table.size());
                         p < ref_st.max_pages; ++p) {
                        ref_pt[p] = pool_pages - 1u;
                    }
                    if (a_match.checkpoint != nullptr) {
                        prefix_pool.restore_checkpoint(ref_st, *a_match.checkpoint);
                    }
                    ref_logits = runner.eval_logits_f32(suffix_64, ref_st, branch_len);
                    ref_gen = sample_from_logits(ref_logits, branch_a_ext, ref_st);
                }

                // 3. Run competing 512-token branch_b -> forces eviction of branch_a's active tip.
                (void)runner.prefill_warm(branch_b, prefix_pool, st, {.branch_id = 2});

                const auto after_evict = pstate->lookup(branch_a);
                const auto cache_st = pstate->metrics().cache;
                std::cout << "evict_check cache_n_after_evict=" << after_evict.cache_n
                          << " tip_spills=" << cache_st.tip_spills
                          << " page_evictions=" << cache_st.page_evictions << "\n";

                // 4. Restore branch_a from PrefixStore and extend with suffix_64.
                m1infer::core::WarmPrefillResult wres;
                const auto warm_logits = runner.eval_logits_f32_warm(
                    branch_a_ext, prefix_pool, st, {.branch_id = 1}, &wres);
                {
                    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
                    const std::uint32_t used_pages =
                        (static_cast<std::uint32_t>(branch_a_ext.size()) + 255u) / 256u;
                    for (std::uint32_t p = used_pages; p < st.max_pages; ++p) {
                        pt[p] = pool_pages - 1u;
                    }
                }
                const auto warm_gen = sample_from_logits(warm_logits, branch_a_ext, st);
                std::cout << std::fixed << std::setprecision(2)
                          << "evict_restore restored=" << (wres.restored_from_prefix_store ? 1 : 0)
                          << " cache_n=" << wres.cache_n
                          << " prompt_n=" << wres.prompt_n
                          << " prefix_restore_ms=" << wres.prefix_restore_ms
                          << " ttft_ms=" << wres.ttft_ms << "\n";

                double dot = 0.0, na = 0.0, nb = 0.0;
                for (std::size_t i = 0; i < warm_logits.size(); ++i) {
                    dot += static_cast<double>(warm_logits[i]) * ref_logits[i];
                    na += static_cast<double>(warm_logits[i]) * warm_logits[i];
                    nb += static_cast<double>(ref_logits[i]) * ref_logits[i];
                }
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                std::size_t exact = 0;
                const std::size_t n_cmp = std::min(warm_gen.size(), ref_gen.size());
                for (std::size_t i = 0; i < n_cmp; ++i) {
                    if (warm_gen[i] == ref_gen[i]) ++exact;
                }
                std::cout << std::setprecision(6)
                          << "parity cosine=" << cos_sim
                          << " token_match=" << exact << "/" << n_cmp << "\n";

                const bool ok = wres.restored_from_prefix_store &&
                                (after_evict.cache_n == 0) &&
                                (cache_st.tip_spills >= 1) &&
                                (cos_sim >= 0.999) &&
                                (exact == n_cmp);
                prefix_pool.release();
                pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
            }

            const std::uint32_t seq_cap = static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
            const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 8u;
            m1infer::core::Qwen35PrefixPool prefix_pool(
                runner.config(), ledger, pool_pages, /*max_ram_bytes=*/0, kv_type);
            auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
            pstate->open_store(ps_cfg);
            auto st = prefix_pool.create_active_state(seq_cap);

            m1infer::core::WarmPrefillResult wres;
            const auto warm_logits = runner.eval_logits_f32_warm(
                prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres);
            {
                auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
                const std::uint32_t used_pages =
                    (static_cast<std::uint32_t>(prompt_ids.size()) + 255u) / 256u;
                for (std::uint32_t p = used_pages; p < st.max_pages; ++p) {
                    pt[p] = pool_pages - 1u;
                }
            }
            const auto warm_gen = sample_from_logits(warm_logits, prompt_ids, st);

            std::size_t flushed = 0;
            if (prefix_store_flush) {
                flushed = pstate->spill_all(false);
            }
            const auto ps_stats = pstate->metrics().store;
            std::cout << std::fixed << std::setprecision(2)
                      << "prefix_store restored=" << (wres.restored_from_prefix_store ? 1 : 0)
                      << " cache_n=" << wres.cache_n
                      << " prompt_n=" << wres.prompt_n
                      << " prefix_restore_ms=" << wres.prefix_restore_ms
                      << " ttft_ms=" << wres.ttft_ms
                      << " flushed=" << flushed
                      << " store_segments=" << ps_stats.segment_count
                      << " store_bytes=" << ps_stats.total_disk_bytes << "\n";

            bool parity_ok = true;
            if (verify_parity) {
                parity_ok = check_parity(warm_logits, warm_gen, prompt_ids, seq_cap);
            }
            prefix_pool.release();
            pool.unload();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return (parity_ok && ledger.reserved_bytes() == 0) ? 0 : 1;
        }

        // Shared sampler/decode loop for the warm and sub-agent handoff paths:
        // one first-token sample from the prefill logits, page-table padding so
        // decode tokens crossing into a new 256-token page cannot alias page 0,
        // then greedy/sampled decode up to max_tokens.
        auto sample_decode = [&](m1infer::core::ActivePrefixState& st,
                                 std::span<const std::int32_t> ctx,
                                 const std::vector<float>& logits,
                                 std::uint32_t pool_pages) {
            BenchDriver driver(sampling, seed, max_tokens);
            auto& sampler = driver.sampler();
            return driver
                .decode(
                    std::vector<std::int32_t>(ctx.begin(), ctx.end()),
                    [&](std::span<const std::int32_t> rec)
                        -> std::optional<m1infer::core::SampleResult> {
                        return sampler.from_logits(logits, rec);
                    },
                    [&](std::int32_t token, std::uint32_t pos,
                        std::span<const std::int32_t> rec) {
                        return sampler.from_candidates(
                            runner.decode_step(token, pos, st), rec);
                    },
                    [&] {
                        auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
                        const std::uint32_t used_pages =
                            (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                        for (std::uint32_t p = used_pages; p < st.max_pages; ++p) {
                            pt[p] = pool_pages - 1u;
                        }
                    })
                .generated;
        };

        if (warm_prefix || subagent_handoff) {
            if (subagent_handoff) {
                // Sub-agent handoff scenario (#95), sequential on one model:
                // build the main prefix, spill it to the Prefix Store, run one
                // sub-agent turn on a separate prompt, restore the main prefix,
                // then run one warm main turn. The restored turn must evaluate
                // only the suffix plus the new turn, never the whole prefix.
                const std::uint32_t main_len =
                    std::max<std::uint32_t>(512, subagent_main_tokens);
                const std::uint32_t sub_len =
                    std::max<std::uint32_t>(256, subagent_sub_tokens);
                const std::uint32_t suffix_len = 64;
                const std::uint32_t pool_pages =
                    ((main_len + sub_len + max_tokens * 2u + 4096u) / 256u) * 3u + 16u;

                m1infer::core::Qwen35PrefixPool prefix_pool(
                    runner.config(), ledger, pool_pages, /*max_ram_bytes=*/0, kv_type);
                auto pstate = m1infer::core::PrefixState::wrap(&prefix_pool, &ledger);
                m1infer::core::PrefixStateStoreConfig ps_cfg;
                if (!ps_dir.empty()) {
                    ps_cfg.store_dir = ps_dir;
                }
                ps_cfg.max_bytes =
                    static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                ps_cfg.model_file_fingerprint =
                    m1infer::core::PrefixState::compute_model_fingerprint(model_path);
                pstate->open_store(ps_cfg);

                std::vector<std::int32_t> main_prefix(main_len);
                for (std::uint32_t i = 0; i < main_len; ++i) {
                    main_prefix[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
                auto with_suffix = [&](std::uint32_t base) {
                    auto ids = main_prefix;
                    for (std::uint32_t i = 0; i < suffix_len; ++i) {
                        ids.push_back(static_cast<std::int32_t>(base + i));
                    }
                    return ids;
                };
                const auto main_seed = with_suffix(2000);
                const auto main_before = with_suffix(3000);
                const auto main_after = with_suffix(4000);
                std::vector<std::int32_t> sub_prompt(sub_len);
                for (std::uint32_t i = 0; i < sub_len; ++i) {
                    sub_prompt[i] = static_cast<std::int32_t>(7000 + (i % 1000));
                }

                auto warm_st =
                    prefix_pool.create_active_state(main_len + suffix_len + 2048u);
                auto sub_st =
                    prefix_pool.create_active_state(sub_len + max_tokens + 2048u);

                auto decode_from = [&](std::span<const std::int32_t> ctx,
                                       const std::vector<float>& logits,
                                       m1infer::core::ActivePrefixState& st) {
                    return sample_decode(st, ctx, logits, pool_pages);
                };

                auto run_turn = [&](const char* label, std::span<const std::int32_t> ids,
                                    std::uint64_t branch_id, std::uint32_t sys_prefix_len,
                                    m1infer::core::ActivePrefixState& st,
                                    m1infer::core::WarmPrefillResult* out) {
                    m1infer::core::WarmPrefillOptions wopts;
                    wopts.branch_id = branch_id;
                    wopts.system_prefix_len = sys_prefix_len;
                    m1infer::core::WarmPrefillResult wres;
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto logits =
                        runner.eval_logits_f32_warm(ids, prefix_pool, st, wopts, &wres);
                    const auto t1 = std::chrono::steady_clock::now();
                    const double ttft_ms =
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    const auto gen = decode_from(ids, logits, st);
                    std::cout << std::fixed << std::setprecision(2)
                              << "turn=" << label << " cache_n=" << wres.cache_n
                              << " prompt_n=" << wres.prompt_n
                              << " prompt_ms=" << wres.prompt_ms
                              << " ttft_ms=" << ttft_ms
                              << " restored=" << (wres.restored_from_prefix_store ? 1 : 0)
                              << " predicted_n=" << gen.size() << "\n";
                    if (out != nullptr) {
                        *out = wres;
                    }
                    return ttft_ms;
                };

                // 1. Build the main prefix (cold) and record a normal warm turn.
                (void)run_turn("handoff_main_seed", main_seed, 1, main_len, warm_st,
                               nullptr);
                m1infer::core::WarmPrefillResult before_res;
                const double before_ttft = run_turn("handoff_main_before", main_before, 2,
                                                    0, warm_st, &before_res);

                // 2. Spill the main prefix to the Prefix Store (timed, so the
                // report carries spill duration next to restore duration).
                const auto stats_before = pstate->metrics().store;
                const auto spill_t0 = std::chrono::steady_clock::now();
                const std::size_t flushed = pstate->spill_all(false);
                const double prefix_spill_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - spill_t0).count();
                const auto stats_flushed = pstate->metrics().store;
                const std::uint64_t spill_bytes =
                    stats_flushed.total_disk_bytes > stats_before.total_disk_bytes
                        ? stats_flushed.total_disk_bytes - stats_before.total_disk_bytes
                        : 0;
                const std::uint64_t restore_bytes =
                    pstate->best_store_match_bytes(main_prefix);
                pstate->clear();

                // 3. One sub-agent turn on a separate prompt: cold prefill + short decode.
                m1infer::core::WarmPrefillResult sub_res;
                const double sub_ttft = run_turn("handoff_subagent", sub_prompt, 7, 0,
                                                 sub_st, &sub_res);

                // 4-5. Restore the main prefix and run one warm main turn.
                m1infer::core::WarmPrefillResult after_res;
                const double after_ttft = run_turn("handoff_main_after", main_after, 3, 0,
                                                   warm_st, &after_res);

                const auto stats_after = pstate->metrics().store;
                std::cout << std::fixed << std::setprecision(2)
                          << "subagent_handoff main_prefix_n=" << main_len
                          << " suffix_n=" << suffix_len
                          << " main_before_ttft_ms=" << before_ttft
                          << " main_before_cache_n=" << before_res.cache_n
                          << " main_after_ttft_ms=" << after_ttft
                          << " main_after_cache_n=" << after_res.cache_n
                          << " main_after_prompt_n=" << after_res.prompt_n
                          << " prefix_spill_ms=" << prefix_spill_ms
                          << " prefix_restore_ms=" << after_res.prefix_restore_ms
                          << " restored=" << (after_res.restored_from_prefix_store ? 1 : 0)
                          << " sub_prompt_n=" << sub_prompt.size()
                          << " sub_ttft_ms=" << sub_ttft
                          << " spill_bytes=" << spill_bytes
                          << " restore_bytes=" << restore_bytes
                          << " store_segments=" << stats_after.segment_count
                          << " store_sync_flushes=" << stats_after.sync_flushes
                          << " store_restores=" << stats_after.restores << "\n";

                const bool evaluated_suffix_only =
                    after_res.restored_from_prefix_store &&
                    after_res.cache_n >= main_len &&
                    after_res.prompt_n <= suffix_len + kSubagentSuffixSlack &&
                    after_res.prompt_n < main_len;
                const bool ok = evaluated_suffix_only && flushed > 0 && spill_bytes > 0 &&
                                restore_bytes > 0;
                if (!ok) {
                    std::cerr
                        << "m1infer bench: sub-agent handoff did not restore the main prefix "
                           "(restored="
                        << after_res.restored_from_prefix_store
                        << " cache_n=" << after_res.cache_n
                        << " prompt_n=" << after_res.prompt_n << " flushed=" << flushed
                        << " spill_bytes=" << spill_bytes
                        << " restore_bytes=" << restore_bytes << ")\n";
                }
                prefix_pool.release();
                pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
            }
            const std::uint32_t sys_len = std::max<std::uint32_t>(512, system_tokens);
            const std::uint32_t pool_pages = ((sys_len + 2048u) / 256u) * 3u;
            m1infer::core::Qwen35PrefixPool prefix_pool(
                runner.config(), ledger, pool_pages, /*max_ram_bytes=*/0, kv_type);
            auto warm_st = prefix_pool.create_active_state(sys_len + 2048u);

            std::vector<std::int32_t> sys_ids(sys_len);
            for (std::uint32_t i = 0; i < sys_len; ++i) {
                sys_ids[i] = static_cast<std::int32_t>(100 + (i % 1000));
            }
            auto turn1 = sys_ids;
            for (std::uint32_t i = 0; i < 64; ++i) {
                turn1.push_back(static_cast<std::int32_t>(2000 + i));
            }
            auto turn2_linear = turn1;
            for (std::uint32_t i = 0; i < 64; ++i) {
                turn2_linear.push_back(static_cast<std::int32_t>(3000 + i));
            }
            auto turn3_branch = sys_ids;
            for (std::uint32_t i = 0; i < 64; ++i) {
                turn3_branch.push_back(static_cast<std::int32_t>(4000 + i));
            }

            auto run_warm_turn = [&](const char* label,
                                     std::span<const std::int32_t> t_ids,
                                     std::uint64_t branch_id,
                                     std::uint32_t s_len,
                                     std::vector<float>* out_logits,
                                     std::vector<std::int32_t>* out_gen,
                                     std::uint32_t* out_cache_n = nullptr) {
                m1infer::core::WarmPrefillOptions wopts;
                wopts.branch_id = branch_id;
                wopts.system_prefix_len = s_len;
                m1infer::core::WarmPrefillResult wres;
                const auto dt0 = std::chrono::steady_clock::now();
                auto logits = runner.eval_logits_f32_warm(t_ids, prefix_pool, warm_st, wopts, &wres);
                const auto dt_first = std::chrono::steady_clock::now();
                const double ttft_ms = std::chrono::duration<double, std::milli>(dt_first - dt0).count();

                const auto gen = sample_decode(warm_st, t_ids, logits, pool_pages);
                const auto dt1 = std::chrono::steady_clock::now();
                const double dec_ms = std::chrono::duration<double, std::milli>(dt1 - dt_first).count();
                const double dec_tps = dec_ms > 0.0 ? (static_cast<double>(gen.size()) * 1000.0 / dec_ms) : 0.0;

                std::cout << std::fixed << std::setprecision(2)
                          << "turn=" << label
                          << " cache_n=" << wres.cache_n
                          << " prompt_n=" << wres.prompt_n
                          << " prompt_ms=" << wres.prompt_ms
                          << " ttft_ms=" << ttft_ms
                          << " predicted_n=" << gen.size()
                          << " predicted_per_second=" << dec_tps << "\n";
                if (out_logits) *out_logits = std::move(logits);
                if (out_gen) *out_gen = std::move(gen);
                if (out_cache_n) *out_cache_n = wres.cache_n;
            };

            std::vector<float> warm_branch_logits;
            std::vector<std::int32_t> warm_branch_gen;
            std::uint32_t warm_branch_cache_n = 0;
            run_warm_turn("turn1_cold", turn1, 1, sys_len, nullptr, nullptr);
            run_warm_turn("turn2_linear_warm", turn2_linear, 1, 0, nullptr, nullptr);
            run_warm_turn("turn3_branched_warm", turn3_branch, 2, 0, &warm_branch_logits,
                          &warm_branch_gen, &warm_branch_cache_n);

            // Cold Prefill parity reference for turn3_branch, using the same
            // chunk segmentation as the warm turn (see eval_cold_matched).
            auto cold_st = runner.create_prefix_state(sys_len + 2048u, kv_type);
            const auto cold_branch_logits =
                eval_cold_matched(runner, turn3_branch, warm_branch_cache_n, cold_st);
            // Parity reference keeps the greedy argmax first token, then
            // samples the rest through the shared driver.
            BenchDriver cold_driver(sampling, seed, max_tokens);
            auto& cold_sampler = cold_driver.sampler();
            const auto cold_branch_gen = cold_driver
                .decode(
                    turn3_branch,
                    [&](std::span<const std::int32_t>)
                        -> std::optional<m1infer::core::SampleResult> {
                        const auto best = static_cast<std::int32_t>(std::distance(
                            cold_branch_logits.begin(),
                            std::max_element(cold_branch_logits.begin(),
                                             cold_branch_logits.end())));
                        return m1infer::core::SampleResult{best, false};
                    },
                    [&](std::int32_t token, std::uint32_t pos,
                        std::span<const std::int32_t> rec) {
                        return cold_sampler.from_candidates(
                            runner.decode_step(token, pos, cold_st), rec);
                    },
                    [] {})
                .generated;

            const double cos_sim =
                cosine_similarity(warm_branch_logits, cold_branch_logits);
            const std::size_t n_cmp =
                std::min(warm_branch_gen.size(), cold_branch_gen.size());
            const std::size_t exact_matches =
                exact_token_match(warm_branch_gen, cold_branch_gen);
            // The branch prompt here is the synthetic system prefix + branch
            // tokens, not the CLI text prompt, so the harness must not chain
            // this run to an oracle completion of the text prompt.
            std::cout << std::setprecision(6)
                      << "parity branch_cosine=" << cos_sim
                      << " token_match=" << exact_matches << "/" << n_cmp
                      << " scenario=synthetic_system_prefix\n";
            print_ids_line("warm_branch_token_ids", warm_branch_gen);

            prefix_pool.release();
            pool.unload();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return (cos_sim >= 0.999 && exact_matches == n_cmp && ledger.reserved_bytes() == 0) ? 0 : 1;
        }

        auto state = runner.create_prefix_state(max_seq, kv_type);

        // Prefill (+ optional full logit dump on last prompt token)
        m1infer::core::PrefillStats pstats{};
        std::vector<float> first_logits;
        if (!dump_logits_path.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            first_logits = runner.eval_logits_f32(prompt_ids, state, 0);
            const auto t1 = std::chrono::steady_clock::now();
            pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
            pstats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (!write_logits_file(dump_logits_path, first_logits)) return 1;
        } else if (prompt_ids.size() > 1) {
            pstats = runner.prefill(
                std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                state, 0);
        }

        BenchDriver driver(sampling, seed, max_tokens);
        auto& sampler = driver.sampler();
        const auto decoded = driver.decode(
            prompt_ids,
            [&](std::span<const std::int32_t> recent)
                -> std::optional<m1infer::core::SampleResult> {
                if (!dump_logits_path.empty()) {
                    return sampler.from_logits(first_logits, recent);
                }
                return sampler.from_candidates(
                    runner.decode_step(prompt_ids.back(),
                                       static_cast<std::uint32_t>(prompt_ids.size() - 1), state),
                    recent);
            },
            [&](std::int32_t token, std::uint32_t pos,
                std::span<const std::int32_t> recent) {
                return sampler.from_candidates(runner.decode_step(token, pos, state), recent);
            },
            [] {});
        const auto& generated = decoded.generated;
        const double decode_ms = decoded.decode_ms;
        const double decode_tps = decode_ms > 0.0
            ? (static_cast<double>(generated.size()) * 1000.0 / decode_ms)
            : 0.0;

        const std::string gen_text = tokenizer.decode(generated, /*skip_special_tokens=*/false);

        std::cout << std::fixed << std::setprecision(2)
                  << "model=" << model_path
                  << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                  << " prompt_n=" << prompt_ids.size()
                  << " predicted_n=" << generated.size()
                  << " prefill_ms=" << pstats.elapsed_ms
                  << " prompt_per_second=" << pstats.tok_per_sec()
                  << " decode_ms=" << decode_ms
                  << " predicted_per_second=" << decode_tps << "\n";
        print_ids_line("prompt_token_ids", prompt_ids);
        print_ids_line("generated_token_ids", generated);
        std::cout << "generated_text=" << gen_text << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "m1infer bench: error: " << e.what() << "\n";
        return 1;
    }
}

} // namespace m1infer::cli
