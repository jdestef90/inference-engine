// m1infer CLI — single-binary entry point (ADR-0005).
//
// Subcommands: serve | pack | bench. Ticket #16 lands the bootstrap:
// argument parsing, --help surface, and global flags (--max-memory-gib,
// --shader-dir, --no-shader-cache). The subcommands themselves are stubs
// until tickets #23 (serve), #28 (pack), and #32 (bench).

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weights.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct GlobalOptions {
    double max_memory_gib = m1infer::core::MemoryLedger::kDefaultCeilingGiB;
    std::string shader_dir;
    bool no_shader_cache = false;
};

void print_usage(std::ostream& out) {
    out << R"(m1infer — M1 local LLM inference engine

Usage:
  m1infer [options] <subcommand> [subcommand options]

Subcommands:
  serve    Start the OpenAI-compatible HTTP/SSE server
  pack     Convert a GGUF model into a .m1pack Weight Pack
  bench    Run the M1 benchmark harness

Global options:
  --max-memory-gib <GiB>   Memory Ledger ceiling (default 13.5, max 14.0)
  --shader-dir <path>      Load .metal sources from a directory instead of
                           the embedded sources
  --no-shader-cache        Bypass the MTLBinaryArchive shader cache
  -h, --help               Show this help
  --version                Show version information
)";
}

void print_version(std::ostream& out) {
    out << "m1infer 0.1.0\n"
        << m1infer::weights::version() << "\n"
        << m1infer::server::version() << "\n";
}

// Parses global options up to the subcommand. Returns the subcommand name,
// or an empty string when only global options / help were given.
std::string parse_globals(const std::vector<std::string>& args, GlobalOptions& opts,
                          bool& want_help, bool& want_version, std::string& error,
                          std::vector<std::string>& sub_args) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "-h" || arg == "--help") {
            want_help = true;
            continue;
        }
        if (arg == "--version") {
            want_version = true;
            continue;
        }
        if (arg == "--max-memory-gib") {
            if (i + 1 >= args.size()) {
                error = "--max-memory-gib requires a value";
                return {};
            }
            try {
                opts.max_memory_gib = std::stod(args[++i]);
            } catch (const std::exception&) {
                error = "--max-memory-gib expects a number, got '" + args[i] + "'";
                return {};
            }
            continue;
        }
        if (arg == "--shader-dir") {
            if (i + 1 >= args.size()) {
                error = "--shader-dir requires a path";
                return {};
            }
            opts.shader_dir = args[++i];
            continue;
        }
        if (arg == "--no-shader-cache") {
            opts.no_shader_cache = true;
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            error = "unknown option '" + arg + "'";
            return {};
        }
        // First non-option argument is the subcommand; the rest belong to it.
        sub_args.assign(args.begin() + static_cast<std::ptrdiff_t>(i + 1), args.end());
        return arg;
    }
    return {};
}

int run_serve(const GlobalOptions&, const std::vector<std::string>&) {
    std::cerr << "m1infer serve: not yet implemented (ticket #23)\n";
    return 1;
}

int run_pack(const GlobalOptions&, const std::vector<std::string>&) {
    std::cerr << "m1infer pack: not yet implemented (ticket #28)\n";
    return 1;
}

int run_bench(const GlobalOptions& globals, const std::vector<std::string>& args) {
    std::string model_path;
    std::string prompt = "Explain why Apple Silicon unified memory helps local LLM inference.";
    std::string prompt_file;
    std::string dump_logits_path;
    std::uint32_t max_tokens = 32;
    std::uint32_t chunk_size = m1infer::core::kDefaultPrefillChunkTokens;
    std::uint32_t prompt_tokens_synth = 0;
    bool kv_f16 = false;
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
        } else if (a == "--chunk-size") {
            chunk_size = static_cast<std::uint32_t>(std::stoul(need_val("--chunk-size")));
        } else {
            std::cerr << "m1infer bench: unknown option '" << a << "'\n";
            return 2;
        }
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
        m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
        const auto gguf = m1infer::weights::GgufFile::open(model_path);
        auto pool = m1infer::core::RamResidentModelPool::load(gguf, ledger);
        const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_gguf(gguf);

        m1infer::core::Qwen35RunnerOptions runner_opts;
        runner_opts.shader_dir = globals.shader_dir;
        runner_opts.no_shader_cache = globals.no_shader_cache;
        runner_opts.max_chunk_tokens = chunk_size;
        m1infer::core::Qwen35Runner runner(gguf, pool, runner_opts);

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
        auto state = runner.create_prefix_state(max_seq, kv_type);

        if (runner.config().eos_token_id >= 0) {
            sampling.stop_tokens.push_back(runner.config().eos_token_id);
        }
        if (const std::int32_t im_end = tokenizer.token_to_id("<|im_end|>"); im_end >= 0) {
            sampling.stop_tokens.push_back(im_end);
        }

        // Prefill (+ optional full logit dump on last prompt token)
        std::mt19937_64 rng(seed);
        std::vector<std::int32_t> generated;
        std::vector<std::int32_t> recent = prompt_ids;
        m1infer::core::PrefillStats pstats{};
        std::chrono::steady_clock::time_point dt0;

        if (!dump_logits_path.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            auto first_logits = runner.eval_logits_f32(prompt_ids, state, 0);
            const auto t1 = std::chrono::steady_clock::now();
            pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
            pstats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::ofstream lf(dump_logits_path, std::ios::binary);
            if (!lf) {
                std::cerr << "m1infer bench: failed to open --dump-logits '" << dump_logits_path << "'\n";
                return 1;
            }
            lf.write(reinterpret_cast<const char*>(first_logits.data()),
                     static_cast<std::streamsize>(first_logits.size() * sizeof(float)));

            dt0 = std::chrono::steady_clock::now();
            if (max_tokens > 0) {
                std::vector<m1infer::metal::TopKCandidate> cands(first_logits.size());
                for (std::size_t i = 0; i < first_logits.size(); ++i) {
                    cands[i] = {first_logits[i], static_cast<std::uint32_t>(i)};
                }
                const std::size_t k = std::min<std::size_t>(256, cands.size());
                std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.logit != b.logit ? (a.logit > b.logit) : (a.token_id < b.token_id);
                                  });
                auto res = m1infer::core::Sampler::sample(
                    std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                    sampling, recent, rng);
                generated.push_back(res.token_id);
                recent.push_back(res.token_id);
            }
        } else {
            if (prompt_ids.size() > 1) {
                pstats = runner.prefill(
                    std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                    state, 0);
            }
            dt0 = std::chrono::steady_clock::now();
            if (max_tokens > 0) {
                const auto cands = runner.decode_step(
                    prompt_ids.back(), static_cast<std::uint32_t>(prompt_ids.size() - 1), state);
                auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
                generated.push_back(res.token_id);
                recent.push_back(res.token_id);
            }
        }

        std::uint32_t pos = static_cast<std::uint32_t>(prompt_ids.size());
        while (generated.size() < max_tokens) {
            if (!sampling.stop_tokens.empty() &&
                std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), generated.back()) !=
                    sampling.stop_tokens.end()) {
                break;
            }
            const auto cands = runner.decode_step(generated.back(), pos++, state);
            auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
            generated.push_back(res.token_id);
            recent.push_back(res.token_id);
            if (res.is_stop) {
                break;
            }
        }
        const auto dt1 = std::chrono::steady_clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(dt1 - dt0).count();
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
        std::cout << "prompt_token_ids=[";
        for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << prompt_ids[i];
        }
        std::cout << "]\n";
        std::cout << "generated_token_ids=[";
        for (std::size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << generated[i];
        }
        std::cout << "]\n";
        std::cout << "generated_text=" << gen_text << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "m1infer bench: error: " << e.what() << "\n";
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    GlobalOptions opts;
    bool want_help = false;
    bool want_version = false;
    std::string error;
    std::vector<std::string> sub_args;

    const std::string subcommand = parse_globals(args, opts, want_help, want_version, error, sub_args);
    if (!error.empty()) {
        std::cerr << "m1infer: " << error << "\n";
        print_usage(std::cerr);
        return 2;
    }
    if (want_help) {
        print_usage(std::cout);
        return 0;
    }
    if (subcommand.empty()) {
        // No subcommand: show usage. Explicit --version still wins.
        if (want_version) {
            print_version(std::cout);
            return 0;
        }
        print_usage(std::cout);
        return args.empty() ? 0 : 2;
    }
    if (want_version) {
        print_version(std::cout);
        return 0;
    }

    // Validate the Memory Ledger ceiling early so bad flags fail fast.
    try {
        m1infer::core::MemoryLedger::validated_ceiling_gib(opts.max_memory_gib);
    } catch (const std::invalid_argument& e) {
        std::cerr << "m1infer: " << e.what() << "\n";
        return 2;
    }

    if (subcommand == "serve") {
        return run_serve(opts, sub_args);
    }
    if (subcommand == "pack") {
        return run_pack(opts, sub_args);
    }
    if (subcommand == "bench") {
        return run_bench(opts, sub_args);
    }

    std::cerr << "m1infer: unknown subcommand '" << subcommand << "'\n";
    print_usage(std::cerr);
    return 2;
}