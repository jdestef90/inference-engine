// On-demand live Gemma-4-12b + gemma4-assistant MTP verification (not a
// ctest case; mirrors verify_live_qwen35.cpp). Compares greedy tokens from
// the speculative path against this repo's own non-draft Gemma4Runner
// (the ticket #27 identity criterion) and reports decode throughput.
//
// Usage:
//   verify_live_gemma4_mtp --model <gemma4.gguf> --draft <mtp-gemma-4-12b-it.gguf>
//                          [--prompt "..."] [--max-tokens N]
//                          [--max-memory-gib G] [--shader-dir <dir>]

#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string flag_value(const std::vector<std::string>& args, const std::string& flag,
                         const std::string& fallback) {
    for (std::size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == flag) return args[i + 1];
    }
    return fallback;
}

std::int32_t argmax_of(const std::vector<float>& v) {
    return static_cast<std::int32_t>(std::distance(
        v.begin(), std::max_element(v.begin(), v.end())));
}

} // namespace

int main(int argc, char** argv) {
    using namespace m1infer::core;
    const std::vector<std::string> args(argv + 1, argv + argc);
    const std::string model_path = flag_value(args, "--model", "");
    const std::string draft_path = flag_value(args, "--draft", "");
    const std::string prompt =
        flag_value(args, "--prompt", "The capital of France is");
    std::uint32_t max_tokens = 64;
    if (const std::string v = flag_value(args, "--max-tokens", ""); !v.empty()) {
        max_tokens = static_cast<std::uint32_t>(std::stoul(v));
    }
    double max_memory_gib = MemoryLedger::kDefaultCeilingGiB;
    if (const std::string v = flag_value(args, "--max-memory-gib", ""); !v.empty()) {
        max_memory_gib = std::stod(v);
    }
    const std::string shader_dir = flag_value(args, "--shader-dir", "");
    if (model_path.empty() || draft_path.empty()) {
        std::cerr << "usage: verify_live_gemma4_mtp --model <gemma4.gguf> "
                     "--draft <assistant.gguf> [--prompt ...] [--max-tokens N]\n";
        return 2;
    }

    try {
        const auto gguf_t = m1infer::weights::GgufFile::open(model_path);
        const auto gguf_d = m1infer::weights::GgufFile::open(draft_path);
        const auto tokenizer = Gemma4Tokenizer::from_gguf(gguf_t);
        auto prompt_ids = tokenizer.encode("<start_of_turn>user\n" + prompt +
                                               "<end_of_turn>\n<start_of_turn>model\n",
                                           /*parse_special=*/true);
        if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.bos_token_id());
        const std::uint32_t seq_cap =
            static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 256u;

        MemoryLedger ledger(max_memory_gib);
        auto pool_t = RamResidentModelPool::load(gguf_t, ledger);
        auto pool_d = RamResidentModelPool::load(gguf_d, ledger, /*scratch_bytes=*/0);
        const std::uint64_t pinned = gemma4_mtp_pinned_bytes(pool_t.budget().weights_bytes,
                                                             pool_d.budget().weights_bytes);
        std::cout << "pinned_bytes=" << pinned
                  << " budget_ok=" << (gemma4_mtp_within_pinned_budget(
                                           pool_t.budget().weights_bytes,
                                           pool_d.budget().weights_bytes)
                                       ? 1
                                       : 0)
                  << " ledger_reserved=" << ledger.reserved_bytes() << "\n";

        Gemma4RunnerOptions opts;
        opts.shader_dir = shader_dir;
        Gemma4Runner runner(gguf_t, pool_t, opts);
        Gemma4AssistantRunnerOptions dopts;
        dopts.shader_dir = shader_dir;
        Gemma4AssistantRunner draft(gguf_d, pool_d, runner.target_embedding(),
                                    runner.config(), dopts);

        // --- Non-draft greedy reference ---
        std::vector<std::int32_t> reference;
        double ref_decode_ms = 0.0;
        {
            auto st = runner.create_prefix_state(seq_cap, m1infer::metal::KvQuantType::Q8_0);
            const auto logits = runner.eval_logits_f32(prompt_ids, st, 0);
            const auto t0 = std::chrono::steady_clock::now();
            std::int32_t cur = argmax_of(logits);
            reference.push_back(cur);
            std::uint32_t pos = static_cast<std::uint32_t>(prompt_ids.size());
            while (reference.size() < max_tokens) {
                const auto cands = runner.decode_step(cur, pos++, st);
                cur = static_cast<std::int32_t>(cands[0].token_id);
                reference.push_back(cur);
            }
            ref_decode_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        }

        // --- Speculative greedy ---
        std::vector<std::int32_t> speculative;
        double spec_decode_ms = 0.0;
        Gemma4MtpStats stats;
        std::uint64_t verify_buffers = 0;
        {
            auto st = runner.create_prefix_state(seq_cap, m1infer::metal::KvQuantType::Q8_0);
            const auto logits = runner.eval_logits_f32(prompt_ids, st, 0);
            const auto t0 = std::chrono::steady_clock::now();
            const std::int32_t first = argmax_of(logits);
            speculative.push_back(first);
            Gemma4MtpSpeculator spec(
                runner, draft,
                [&runner](ActivePrefixState& s, std::uint32_t new_len) {
                    (void)rollback_gemma4_kv_tail(runner.config(), s, new_len);
                });
            spec.reset(first, static_cast<std::uint32_t>(prompt_ids.size()),
                       runner.last_h_nextn_f16());
            while (speculative.size() < max_tokens) {
                const auto round = spec.step(
                    st, static_cast<std::uint32_t>(max_tokens - speculative.size()));
                for (auto tok : round.emitted) {
                    if (speculative.size() >= max_tokens) break;
                    speculative.push_back(tok);
                }
            }
            spec_decode_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            stats = spec.stats();
            verify_buffers = runner.verify_command_buffers();
        }

        const double ref_tps = ref_decode_ms > 0
                                   ? reference.size() * 1000.0 / ref_decode_ms
                                   : 0.0;
        const double spec_tps = spec_decode_ms > 0
                                    ? speculative.size() * 1000.0 / spec_decode_ms
                                    : 0.0;
        std::size_t exact = 0;
        const std::size_t n_cmp = std::min(reference.size(), speculative.size());
        for (std::size_t i = 0; i < n_cmp; ++i) {
            if (reference[i] == speculative[i]) ++exact;
        }
        const bool identical = exact == n_cmp && reference.size() == speculative.size();
        const std::string ref_text = tokenizer.decode(reference, false);
        const std::string spec_text = tokenizer.decode(speculative, false);

        std::cout << std::fixed << std::setprecision(2)
                  << "prompt_tokens=" << prompt_ids.size()
                  << " max_tokens=" << max_tokens << "\n"
                  << "nondraft predicted_n=" << reference.size()
                  << " decode_ms=" << ref_decode_ms
                  << " predicted_per_second=" << ref_tps << "\n"
                  << "mtp predicted_n=" << speculative.size()
                  << " decode_ms=" << spec_decode_ms
                  << " predicted_per_second=" << spec_tps << "\n"
                  << "mtp rounds=" << stats.rounds
                  << " draft_rounds=" << stats.draft_rounds
                  << " drafts_offered=" << stats.drafts_offered
                  << " drafts_accepted=" << stats.drafts_accepted
                  << " acceptance_rate=" << stats.acceptance_rate()
                  << " rollbacks=" << stats.rollbacks
                  << " tokens_rolled_back=" << stats.tokens_rolled_back
                  << " chain_buffers=" << draft.chain_command_buffers()
                  << " chain_steps=" << draft.chain_steps_executed()
                  << " verify_buffers=" << verify_buffers << "\n"
                  << "identity identical=" << (identical ? 1 : 0)
                  << " token_match=" << exact << "/" << n_cmp << "\n"
                  << "nondraft_text=" << ref_text << "\n"
                  << "mtp_text=" << spec_text << "\n";

        const bool budget_ok = gemma4_mtp_within_pinned_budget(
            pool_t.budget().weights_bytes, pool_d.budget().weights_bytes);
        // Phase timings: isolate draft-chain vs verify cost (diagnostics).
        {
            auto st = runner.create_prefix_state(seq_cap, m1infer::metal::KvQuantType::Q8_0);
            const auto logits = runner.eval_logits_f32(prompt_ids, st, 0);
            const auto h = runner.last_h_nextn_f16();
            const std::uint32_t L = static_cast<std::uint32_t>(prompt_ids.size());
            constexpr int kReps = 10;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) {
                (void)draft.draft_chain(argmax_of(logits), h, L, L, st, 4);
            }
            const double chain_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count() /
                                    kReps;
            const std::vector<std::int32_t> five = {reference[0], reference[1], reference[2],
                                                    reference[3], reference[4]};
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) {
                (void)runner.verify_batch(five, st, L);
            }
            const double verify_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - t1)
                                         .count() /
                                     kReps;
            const auto t2 = std::chrono::steady_clock::now();
            for (int i = 0; i < kReps; ++i) {
                (void)runner.decode_step(five[0], L, st);
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - t2)
                                         .count() /
                                     kReps;
            std::cout << "phase_ms draft_chain_k4=" << chain_ms
                      << " verify_batch_m5=" << verify_ms
                      << " decode_step_m1=" << decode_ms << "\n";
            for (std::uint32_t mrows : {1u, 2u, 3u}) {
                const std::vector<std::int32_t> rows(five.begin(), five.begin() + mrows);
                const auto tv = std::chrono::steady_clock::now();
                for (int i = 0; i < kReps; ++i) {
                    (void)runner.verify_batch(rows, st, L);
                }
                std::cout << "phase_ms verify_batch_m" << mrows << "="
                          << std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - tv)
                                 .count() /
                                 kReps
                          << "\n";
            }
        }

        pool_t.unload();
        pool_d.unload();
        std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
        return (identical && budget_ok && ledger.reserved_bytes() == 0) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "verify_live_gemma4_mtp: error: " << e.what() << "\n";
        return 1;
    }
}
