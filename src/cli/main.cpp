// m1infer CLI — single-binary entry point (ADR-0005).
//
// Subcommands: serve | pack | bench -- all implemented (serve #23 with the
// Model Coordinator, pack #28, bench #32). Global flags (--max-memory-gib,
// --shader-dir, --no-shader-cache, --prefix-store-dir/-gib) are parsed
// before the subcommand; see print_usage / per-subcommand usage below.

#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_tokenizer.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>
#include <m1infer/weights/weights.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

#if defined(__APPLE__)
// macOS libmalloc parks freed large blocks in a process-wide cache. On the
// current release malloc_zone_pressure_relief() reclaims 0 bytes from it
// (measured after a 4-model rotation: ~200 MiB retained, all MALLOC_LARGE /
// MALLOC_SMALL "empty" regions), so POST /unload cannot honour the < 50 MiB
// footprint contract by relieving pressure alone. MallocLargeCache is read
// once at process start, so re-exec ourselves before any work when `serve`
// needs the post-unload guarantee. Setting `MallocLargeCache` in the parent
// environment (or `M1INFER_NO_REEXEC`) opts out of the re-exec; because the
// knob is read at process start, the unload gate depends on the environment
// that launched `m1infer`, not on a runtime toggle.
void maybe_reexec_without_large_cache(char** argv) {
    if (std::getenv("MallocLargeCache") != nullptr ||
        std::getenv("M1INFER_NO_REEXEC") != nullptr) {
        return;
    }
    char path[4096];
    std::uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0) return;
    if (setenv("MallocLargeCache", "0", 1) != 0) return;
    if (execv(path, argv) != 0) {
        unsetenv("MallocLargeCache");
    }
}
#endif

struct GlobalOptions {
    double max_memory_gib = m1infer::core::MemoryLedger::kDefaultCeilingGiB;
    std::string shader_dir;
    bool no_shader_cache = false;
    std::string prefix_store_dir;
    double prefix_store_gib = 16.0;
};

// Slack over the sub-agent handoff suffix when checking that the restored main
// turn did not re-prefill its whole prefix. Mirrors SUBAGENT_SUFFIX_SLACK in
// scripts/bench_suite.py; a unit test pins the two values together.
constexpr std::uint32_t kSubagentSuffixSlack = 2;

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
  --prefix-store-dir <dir> Persistent NVMe Prefix Store directory
                           (default ~/Library/Caches/m1infer/prefix-store/)
  --prefix-store-gib <GiB> Prefix Store disk quota in GiB (default 16.0)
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
// Populates `sub_args` with all arguments following the subcommand.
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
        if (arg == "--prefix-store-dir") {
            if (i + 1 >= args.size()) {
                error = "--prefix-store-dir requires a path";
                return {};
            }
            opts.prefix_store_dir = args[++i];
            continue;
        }
        if (arg == "--prefix-store-gib") {
            if (i + 1 >= args.size()) {
                error = "--prefix-store-gib requires a value";
                return {};
            }
            try {
                opts.prefix_store_gib = std::stod(args[++i]);
                if (opts.prefix_store_gib <= 0.0) {
                    error = "--prefix-store-gib must be > 0";
                    return {};
                }
            } catch (const std::exception&) {
                error = "--prefix-store-gib expects a number, got '" + args[i] + "'";
                return {};
            }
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

void print_pack_usage(std::ostream& out) {
    out << R"(Usage:
  m1infer pack <input.gguf> [-o <output.m1pack> | <output.m1pack>] [--verify]

Options:
  -o, --output <path>   Output .m1pack path (default: <input_stem>.m1pack)
  --verify              Verify checksum, alignment, and bit-for-bit dense,
                        expert, and PLE tensor parity
  -h, --help            Show this help
)";
}

void print_serve_usage(std::ostream& out) {
    out << R"(Usage:
  m1infer serve [--host <addr>] [--port <port>] [--api-key <key>]
                [--config models.json | --model <path>] [--log-level info|debug|warn|error]

Options:
  --host <addr>          Bind address (default 127.0.0.1)
  --port <port>          Bind port (default 8080)
  --api-key <key>        Require Authorization: Bearer <key> (default: off,
                         dummy Bearer headers are ignored)
  --config <path>        models.json registry file
  --model <path>         Single-model shorthand (ID = file stem)
  --preload <model>      Load a model (registry ID or GGUF path) at boot
                         instead of starting unloaded (ADR-0006)
  --draft-model <path>   gemma4-assistant MTP draft GGUF for Gemma-4-12b
                         (overridden by models.json draft_model; #27)
  --log-level <level>    debug|info|warn|error (default info)
  -h, --help             Show this help
)";
}

int run_serve(const GlobalOptions& globals, const std::vector<std::string>& args) {
    using namespace m1infer::server;
    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 8080;
    LogLevel log_level = LogLevel::Info;
    std::string config_path;
    std::string model_path;
    std::string preload_model;
    std::string draft_model_path;
    std::string prefix_store_dir = globals.prefix_store_dir;
    double prefix_store_gib = globals.prefix_store_gib;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(std::string(flag) + " requires a value");
            }
            return args[++i];
        };
        try {
            if (a == "-h" || a == "--help") {
                print_serve_usage(std::cout);
                return 0;
            } else if (a == "--host") {
                cfg.host = need_val("--host");
            } else if (a == "--port") {
                cfg.port = std::stoi(need_val("--port"));
                if (cfg.port < 0 || cfg.port > 65535) {
                    std::cerr << "m1infer serve: --port out of range\n";
                    return 2;
                }
            } else if (a == "--api-key") {
                cfg.api_key = need_val("--api-key");
            } else if (a == "--config") {
                config_path = need_val("--config");
            } else if (a == "--model") {
                model_path = need_val("--model");
            } else if (a == "--preload") {
                preload_model = need_val("--preload");
            } else if (a == "--draft-model") {
                draft_model_path = need_val("--draft-model");
            } else if (a == "--prefix-store-dir") {
                prefix_store_dir = need_val("--prefix-store-dir");
            } else if (a == "--prefix-store-gib") {
                prefix_store_gib = std::stod(need_val("--prefix-store-gib"));
            } else if (a == "--log-level") {
                const std::string v = need_val("--log-level");
                auto parsed = parse_log_level(v);
                if (!parsed) {
                    std::cerr << "m1infer serve: invalid --log-level '" << v << "'\n";
                    return 2;
                }
                log_level = *parsed;
            } else {
                std::cerr << "m1infer serve: unknown option '" << a << "'\n";
                print_serve_usage(std::cerr);
                return 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "m1infer serve: " << e.what() << "\n";
            return 2;
        }
    }
    cfg.log_level = log_level;
    ServerLogger logger(log_level);

    try {
        if (!config_path.empty()) {
            cfg.registry = ModelRegistry::from_file(config_path);
        }
        if (!model_path.empty()) {
            cfg.registry.add_model_shorthand(model_path);
        }
        if (!preload_model.empty()) {
            if (cfg.registry.find(preload_model)) {
                cfg.preload_model = preload_model;
            } else {
                // Treat as a weight path: register its shorthand ID.
                cfg.registry.add_model_shorthand(preload_model);
                cfg.preload_model = ModelRegistry::model_id_from_path(preload_model);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "m1infer serve: " << e.what() << "\n";
        return 1;
    }
    if (cfg.registry.empty()) {
        logger.warn("no models configured; /v1/models will be empty and completions return 503");
    }

    RealEngineConfig engine_cfg;
    engine_cfg.shader_dir = globals.shader_dir;
    engine_cfg.no_shader_cache = globals.no_shader_cache;
    engine_cfg.draft_model_path = draft_model_path;
    engine_cfg.max_memory_gib = globals.max_memory_gib;
    engine_cfg.prefix_store_dir = prefix_store_dir;
    engine_cfg.prefix_store_gib = prefix_store_gib;

    HttpServer server(std::move(cfg), make_unified_engine(std::move(engine_cfg)));
    server.install_signal_handlers();
    return server.run();
}

int run_pack(const GlobalOptions&, const std::vector<std::string>& sub_args) {
    std::filesystem::path input_path;
    std::filesystem::path output_path;
    bool verify = false;

    for (std::size_t i = 0; i < sub_args.size(); ++i) {
        const std::string& arg = sub_args[i];
        if (arg == "-h" || arg == "--help") {
            print_pack_usage(std::cout);
            return 0;
        }
        if (arg == "--verify") {
            verify = true;
            continue;
        }
        if (arg == "-o" || arg == "--output") {
            if (i + 1 >= sub_args.size()) {
                std::cerr << "m1infer pack: " << arg << " requires a path\n";
                return 2;
            }
            output_path = sub_args[++i];
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "m1infer pack: unknown option '" << arg << "'\n";
            print_pack_usage(std::cerr);
            return 2;
        }
        if (input_path.empty()) {
            input_path = arg;
        } else if (output_path.empty()) {
            output_path = arg;
        } else {
            std::cerr << "m1infer pack: unexpected positional argument '" << arg << "'\n";
            return 2;
        }
    }

    if (input_path.empty()) {
        std::cerr << "m1infer pack: missing <input.gguf>\n";
        print_pack_usage(std::cerr);
        return 2;
    }
    if (output_path.empty()) {
        output_path = input_path;
        output_path.replace_extension(".m1pack");
    }

    try {
        const auto res = m1infer::weights::pack_gguf_to_m1pack(
            input_path, output_path, {.verify_after_write = verify});
        std::cout << "packed " << res.output_path.string()
                  << " arch=" << res.architecture
                  << " layers=" << res.layer_count
                  << " experts=" << res.expert_count
                  << " dense_tensors=" << res.dense_tensor_count
                  << " expert_extents=" << res.expert_extent_count
                  << " ple_extents=" << res.ple_extent_count
                  << " dense_bytes=" << res.dense_region_size
                  << " expert_bytes=" << res.expert_region_size
                  << " ple_bytes=" << res.ple_region_size
                  << " total_bytes=" << res.total_file_size
                  << " xxhash64=0x" << std::hex << std::setw(16) << std::setfill('0')
                  << res.checksum << std::dec << "\n";
        if (verify) {
            if (!m1infer::weights::verify_pack_bit_parity(input_path, output_path)) {
                std::cerr << "m1infer pack: bit-for-bit parity verification FAILED\n";
                return 1;
            }
            std::cout << "verified bit-for-bit parity OK\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "m1infer pack error: " << e.what() << "\n";
        return 1;
    }
}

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
    std::uint32_t chunk_size = m1infer::core::kDefaultPrefillChunkTokens;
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
    bool prefix_store_evict_test = false;
    bool prefix_store_64k_bench = false;
    std::string ps_dir = globals.prefix_store_dir;
    double ps_gib = globals.prefix_store_gib;
    std::uint32_t system_tokens = 6000;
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
        } else {
            std::cerr << "m1infer bench: unknown option '" << a << "'\n";
            return 2;
        }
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
        // instead of repeating the same guard in every model branch. Only the
        // qwen35 dense path owns the paged PrefixPool the scenario needs.
        if (subagent_handoff && bench_pack.architecture() != "qwen35") {
            std::cerr << "m1infer bench: --subagent-handoff is not wired for "
                      << bench_pack.architecture()
                      << " (only the qwen35 dense bench path is wired)\n";
            return 2;
        }
        if (bench_pack.architecture() == "qwen4exp") {
            // qwen4exp benchmarks the Metal Expert-Streamed runner by default
            // (#88): the CPU tracer is the reference/parity oracle, not the
            // measured path. --cpu-oracle selects the tracer explicitly.
            // Warm Prefix / PrefixStore modes need the paged PrefixPool the
            // tracer does not own, so they are rejected rather than run cold.
            if (warm_prefix || prefix_store_flush || prefix_store_restore ||
                prefix_store_evict_test || prefix_store_64k_bench) {
                std::cerr << "m1infer bench: --warm-prefix / --prefix-store-* "
                             "are not wired for qwen4exp\n";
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
                std::mt19937_64 rng(seed);
                std::vector<std::int32_t> generated;
                std::vector<std::int32_t> recent = prompt_ids;
                auto sample_logits = [&](const std::vector<float>& logits) {
                    std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                    for (std::size_t i = 0; i < logits.size(); ++i) {
                        cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                    }
                    const std::size_t k = std::min<std::size_t>(256, cands.size());
                    std::partial_sort(cands.begin(),
                                      cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                                      [](const auto& a, const auto& b) {
                                          return a.logit != b.logit ? (a.logit > b.logit)
                                                                   : (a.token_id < b.token_id);
                                      });
                    return m1infer::core::Sampler::sample(
                        std::span<const m1infer::metal::TopKCandidate>(cands.data(), k), sampling,
                        recent, rng);
                };

                const auto t_prefill0 = std::chrono::steady_clock::now();
                const auto logits = runner.eval_logits_f32(prompt_ids, state, 0);
                const auto t_prefill1 = std::chrono::steady_clock::now();
                const double prefill_ms =
                    std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
                if (!dump_logits_path.empty()) {
                    std::ofstream lf(dump_logits_path, std::ios::binary);
                    if (!lf) {
                        std::cerr << "m1infer bench: failed to open --dump-logits '"
                                  << dump_logits_path << "'\n";
                        return 1;
                    }
                    lf.write(reinterpret_cast<const char*>(logits.data()),
                             static_cast<std::streamsize>(logits.size() * sizeof(float)));
                }

                const auto t_decode0 = std::chrono::steady_clock::now();
                if (max_tokens > 0) {
                    auto res = sample_logits(logits);
                    generated.push_back(res.token_id);
                    recent.push_back(res.token_id);
                }
                std::uint32_t pos = position(state);
                while (generated.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                  generated.back()) != sampling.stop_tokens.end()) {
                        break;
                    }
                    const std::int32_t one[1] = {generated.back()};
                    const auto next = runner.eval_logits_f32(
                        std::span<const std::int32_t>(one, 1), state, pos++);
                    auto res = sample_logits(next);
                    generated.push_back(res.token_id);
                    recent.push_back(res.token_id);
                    if (res.is_stop) break;
                }
                const double decode_ms = std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - t_decode0)
                                             .count();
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
            m1infer::core::ExpertStreamedLoadOptions lopts;
            // The PLE table is the second NVMe stream: never pin it dense.
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            auto pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger, lopts);

            std::vector<std::uint8_t> ple_backing;
            std::unique_ptr<m1infer::core::PleTableCache> ple_cache;
            {
                m1infer::core::PleTableLayout layout;
                if (const auto* ple = bench_pack.find_ple("per_layer_token_embd.weight")) {
                    if (ple->n_dims >= 2 && ple->dims[1] > 0 && ple->payload_size > 0) {
                        layout.path = bench_pack.shard_path(ple->shard);
                        layout.file_offset = ple->file_offset;
                        layout.table_rows = ple->dims[1];
                        layout.row_bytes = ple->payload_size / ple->dims[1];
                    }
                } else if (const auto* dense =
                               bench_pack.find_dense_tensor("per_layer_token_embd.weight")) {
                    if (dense->n_dims >= 2 && dense->dims[1] > 0 && dense->byte_size > 0) {
                        layout.path = bench_pack.shard_path(dense->shard);
                        layout.file_offset = dense->file_offset;
                        layout.table_rows = dense->dims[1];
                        layout.row_bytes = dense->byte_size / dense->dims[1];
                    }
                }
                if (layout.table_rows > 0 && layout.row_bytes > 0 && !layout.path.empty()) {
                    constexpr std::uint64_t kSlotTarget = 144ULL * 1024;
                    constexpr std::uint64_t kCacheBytes = 128ULL * 1024 * 1024;
                    layout.rows_per_block =
                        std::max<std::uint64_t>(1, kSlotTarget / layout.row_bytes);
                    const std::uint64_t slot_bytes = layout.slot_bytes();
                    std::uint64_t capacity = kCacheBytes;
                    if (layout.block_count() < capacity / slot_bytes) {
                        capacity = layout.block_count() * slot_bytes;
                    }
                    capacity = std::max(capacity, slot_bytes);
                    ple_backing.assign(static_cast<std::size_t>(capacity), 0);
                    ple_cache = std::make_unique<m1infer::core::PleTableCache>(
                        layout, ple_backing.data(), capacity, ledger);
                }
            }

            m1infer::core::Qwen4ExpMetalRunnerOptions ropts;
            ropts.shader_dir = globals.shader_dir;
            ropts.no_shader_cache = globals.no_shader_cache;
            ropts.max_chunk_tokens = chunk_size;
            ropts.kv_type = kv_f16 ? m1infer::metal::KvQuantType::F16
                                   : m1infer::metal::KvQuantType::Q8_0;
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
            int rc = 0;
            {
                // The runner owns the Prefix State pool; destroy it before the
                // pool and PLE cache so the ledger really returns to zero.
                m1infer::core::Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
                if (ple_cache) runner.attach_ple_cache(ple_cache.get());
                auto state = runner.create_state(max_seq, ropts.kv_type);
                rc = run_generate(
                    runner, state,
                    [](auto& s) { return static_cast<std::uint32_t>(s.tokens.size()); },
                    load_ms, stats_line);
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
            auto moe_pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger);
            const double load_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_load0)
                                       .count();
            const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_weight_pack(bench_pack);
            const auto moe_cfg = m1infer::core::Qwen35Config::from_weight_pack(bench_pack);
            m1infer::core::Qwen35MoeRunnerOptions ropts;
            ropts.shader_dir = globals.shader_dir;
            ropts.no_shader_cache = globals.no_shader_cache;
            ropts.max_chunk_tokens = chunk_size;
            auto moe_runner =
                std::make_unique<m1infer::core::Qwen35MoeRunner>(moe_pool, moe_cfg, &ledger, ropts);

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
                std::unique_ptr<m1infer::core::PrefixStore> pstore;
                if (use_store) {
                    m1infer::core::PrefixStoreConfig ps_cfg;
                    if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                    ps_cfg.max_bytes =
                        static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                    pstore = std::make_unique<m1infer::core::PrefixStore>(ps_cfg);
                }
                const std::uint32_t seq_cap =
                    static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
                const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                m1infer::core::Qwen35PrefixPool prefix_pool(moe_cfg, ledger, pool_pages, 0, kv_type);
                if (pstore) {
                    prefix_pool.attach_prefix_store(
                        pstore.get(),
                        m1infer::core::PrefixStore::compute_model_fingerprint(model_path));
                }
                auto st = prefix_pool.create_active_state(seq_cap);
                auto gen_from = [&](const std::vector<float>& logits,
                                    std::span<const std::int32_t> ctx,
                                    m1infer::core::ActivePrefixState& run_state,
                                    bool warm_state) {
                    std::vector<std::int32_t> gen;
                    std::vector<std::int32_t> rec(ctx.begin(), ctx.end());
                    std::mt19937_64 rng2(seed);
                    if (max_tokens > 0 && !logits.empty()) {
                        std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                        for (std::size_t i = 0; i < logits.size(); ++i) {
                            cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                        }
                        const std::size_t k = std::min<std::size_t>(256, cands.size());
                        std::partial_sort(cands.begin(),
                                          cands.begin() + static_cast<std::ptrdiff_t>(k),
                                          cands.end(), [](const auto& a, const auto& b) {
                                              return a.logit != b.logit ? (a.logit > b.logit)
                                                                        : (a.token_id < b.token_id);
                                          });
                        auto res = m1infer::core::Sampler::sample(
                            std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                            sampling, rec, rng2);
                        gen.push_back(res.token_id);
                        rec.push_back(res.token_id);
                    }
                    if (warm_state) {
                        auto* pt = static_cast<std::uint32_t*>(run_state.page_table_buf.contents());
                        const std::uint32_t used_pages =
                            (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                        for (std::uint32_t pi = used_pages; pi < run_state.max_pages; ++pi) {
                            pt[pi] = pool_pages - 1u;
                        }
                    }
                    std::uint32_t dpos = static_cast<std::uint32_t>(ctx.size());
                    while (gen.size() < max_tokens) {
                        if (!sampling.stop_tokens.empty() &&
                            std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                      gen.back()) != sampling.stop_tokens.end()) {
                            break;
                        }
                        const auto cands = moe_runner->decode_step(gen.back(), dpos++, run_state);
                        auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng2);
                        gen.push_back(res.token_id);
                        rec.push_back(res.token_id);
                        if (res.is_stop) break;
                    }
                    return gen;
                };

                m1infer::core::WarmPrefillResult wres1;
                const auto logits1 = moe_runner->eval_logits_f32_warm(
                    prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                if (!dump_logits_path.empty()) {
                    std::ofstream lf(dump_logits_path, std::ios::binary);
                    if (!lf) {
                        std::cerr << "m1infer bench: failed to open --dump-logits '"
                                  << dump_logits_path << "'\n";
                        prefix_pool.release();
                        return 1;
                    }
                    lf.write(reinterpret_cast<const char*>(logits1.data()),
                             static_cast<std::streamsize>(logits1.size() * sizeof(float)));
                }
                auto generated = gen_from(logits1, prompt_ids, st, true);
                std::cout << std::fixed << std::setprecision(2)
                          << "turn=turn1_warm cache_n=" << wres1.cache_n
                          << " prompt_n=" << wres1.prompt_n
                          << " prompt_ms=" << wres1.prompt_ms << "\n";

                std::size_t flushed = 0;
                if (prefix_store_restore) {
                    flushed = prefix_pool.flush_to_prefix_store();
                    prefix_pool.cache().clear(); // turn2 must restore from PrefixStore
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
                const auto cold_logits = moe_runner->eval_logits_f32(turn2, cold_st, 0);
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
                if (prefix_store_flush) flushed = prefix_pool.flush_to_prefix_store();
                if (pstore) {
                    const auto ps = pstore->stats();
                    std::cout << "prefix_store cache_n=" << wres2.cache_n
                              << " flushed=" << flushed
                              << " store_segments=" << ps.segment_count
                              << " store_bytes=" << ps.total_disk_bytes << "\n";
                }
                std::cout << std::fixed << std::setprecision(2)
                          << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                          << " prompt_n=" << prompt_ids.size()
                          << " predicted_n=" << generated.size() << "\n";
                std::cout << "generated_token_ids=[";
                for (std::size_t i = 0; i < warm_gen.size(); ++i) {
                    if (i > 0) std::cout << ",";
                    std::cout << warm_gen[i];
                }
                std::cout << "]\n";
                std::cout << "generated_text="
                          << tokenizer.decode(warm_gen, false) << "\n";
                prefix_pool.release();
                moe_runner.reset();
                moe_pool.unload();
                std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
            }
            auto state = moe_runner->create_prefix_state(max_seq, kv_type);
            std::mt19937_64 rng(seed);
            std::vector<std::int32_t> generated;
            std::vector<std::int32_t> recent = prompt_ids;
            m1infer::core::PrefillStats pstats{};
            std::chrono::steady_clock::time_point dt0;
            if (!dump_logits_path.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                auto first_logits = moe_runner->eval_logits_f32(prompt_ids, state, 0);
                const auto t1 = std::chrono::steady_clock::now();
                pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
                pstats.elapsed_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::ofstream lf(dump_logits_path, std::ios::binary);
                if (!lf) {
                    std::cerr << "m1infer bench: failed to open --dump-logits '" << dump_logits_path
                              << "'\n";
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
                    std::partial_sort(
                        cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                        [](const auto& a, const auto& b) {
                            return a.logit != b.logit ? (a.logit > b.logit)
                                                      : (a.token_id < b.token_id);
                        });
                    auto res = m1infer::core::Sampler::sample(
                        std::span<const m1infer::metal::TopKCandidate>(cands.data(), k), sampling,
                        recent, rng);
                    generated.push_back(res.token_id);
                    recent.push_back(res.token_id);
                }
            } else {
                if (prompt_ids.size() > 1) {
                    pstats = moe_runner->prefill(
                        std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                        state, 0);
                }
                dt0 = std::chrono::steady_clock::now();
                if (max_tokens > 0) {
                    const auto cands = moe_runner->decode_step(
                        prompt_ids.back(), static_cast<std::uint32_t>(prompt_ids.size() - 1), state);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
                    generated.push_back(res.token_id);
                    recent.push_back(res.token_id);
                }
            }
            std::uint32_t pos = static_cast<std::uint32_t>(prompt_ids.size());
            while (generated.size() < max_tokens) {
                if (!sampling.stop_tokens.empty() &&
                    std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                              generated.back()) != sampling.stop_tokens.end()) {
                    break;
                }
                const auto cands = moe_runner->decode_step(generated.back(), pos++, state);
                auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
                generated.push_back(res.token_id);
                recent.push_back(res.token_id);
                if (res.is_stop) {
                    break;
                }
            }
            const auto dt1 = std::chrono::steady_clock::now();
            const double decode_ms =
                std::chrono::duration<double, std::milli>(dt1 - dt0).count();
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
                      << " expert_cache_hit_rate=" << cache_stats.hit_rate() << "\n";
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
            moe_runner.reset();
            moe_pool.unload();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return ledger.reserved_bytes() == 0 ? 0 : 1;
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
                m1infer::core::MemoryLedger ledger(globals.max_memory_gib);
                auto moe_pool = m1infer::core::ExpertStreamedModelPool::load(bench_pack, ledger);
                const double load_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - t_load0)
                                           .count();
                const auto tokenizer =
                    m1infer::core::Gemma4Tokenizer::from_weight_pack(bench_pack);
                m1infer::core::Gemma4MoeRunnerOptions ropts;
                ropts.shader_dir = globals.shader_dir;
                ropts.no_shader_cache = globals.no_shader_cache;
                ropts.max_chunk_tokens = chunk_size;
                auto moe_runner = std::make_unique<m1infer::core::Gemma4MoeRunner>(
                    moe_pool, gemma_cfg, &ledger, ropts);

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
                    std::unique_ptr<m1infer::core::PrefixStore> pstore;
                    if (use_store) {
                        m1infer::core::PrefixStoreConfig ps_cfg;
                        if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                        ps_cfg.max_bytes =
                            static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                        pstore = std::make_unique<m1infer::core::PrefixStore>(ps_cfg);
                    }
                    const std::uint32_t seq_cap =
                        static_cast<std::uint32_t>(prompt_ids.size()) + max_tokens + 2048u;
                    const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                    m1infer::core::Gemma4PrefixPool prefix_pool(gemma_cfg, ledger, pool_pages, 0, kv_type);
                    if (pstore) {
                        prefix_pool.attach_prefix_store(
                            pstore.get(),
                            m1infer::core::PrefixStore::compute_model_fingerprint(model_path));
                    }
                    auto st = prefix_pool.create_active_state(seq_cap);
                    auto gen_from = [&](const std::vector<float>& logits,
                                        std::span<const std::int32_t> ctx,
                                        m1infer::core::ActivePrefixState& run_state,
                                        bool warm_state) {
                        std::vector<std::int32_t> gen;
                        std::vector<std::int32_t> rec(ctx.begin(), ctx.end());
                        std::mt19937_64 rng2(seed);
                        if (max_tokens > 0 && !logits.empty()) {
                            std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                            for (std::size_t i = 0; i < logits.size(); ++i) {
                                cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                            }
                            const std::size_t k = std::min<std::size_t>(256, cands.size());
                            std::partial_sort(cands.begin(),
                                              cands.begin() + static_cast<std::ptrdiff_t>(k),
                                              cands.end(), [](const auto& a, const auto& b) {
                                                  return a.logit != b.logit ? (a.logit > b.logit)
                                                                            : (a.token_id < b.token_id);
                                              });
                            auto res = m1infer::core::Sampler::sample(
                                std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                                sampling, rec, rng2);
                            gen.push_back(res.token_id);
                            rec.push_back(res.token_id);
                        }
                        if (warm_state) {
                            auto* pt = static_cast<std::uint32_t*>(run_state.page_table_buf.contents());
                            const std::uint32_t used_pages =
                                (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                            for (std::uint32_t pi = used_pages; pi < run_state.max_pages; ++pi) {
                                pt[pi] = pool_pages - 1u;
                            }
                        }
                        std::uint32_t dpos = static_cast<std::uint32_t>(ctx.size());
                        while (gen.size() < max_tokens) {
                            if (!sampling.stop_tokens.empty() &&
                                std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                          gen.back()) != sampling.stop_tokens.end()) {
                                break;
                            }
                            const auto cands = moe_runner->decode_step(gen.back(), dpos++, run_state);
                            auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng2);
                            gen.push_back(res.token_id);
                            rec.push_back(res.token_id);
                            if (res.is_stop) break;
                        }
                        return gen;
                    };

                    m1infer::core::WarmPrefillResult wres1;
                    const auto logits1 = moe_runner->eval_logits_f32_warm(
                        prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                    if (!dump_logits_path.empty()) {
                        std::ofstream lf(dump_logits_path, std::ios::binary);
                        if (!lf) {
                            std::cerr << "m1infer bench: failed to open --dump-logits '"
                                      << dump_logits_path << "'\n";
                            prefix_pool.release();
                            return 1;
                        }
                        lf.write(reinterpret_cast<const char*>(logits1.data()),
                                 static_cast<std::streamsize>(logits1.size() * sizeof(float)));
                    }
                    auto generated = gen_from(logits1, prompt_ids, st, true);
                    std::cout << std::fixed << std::setprecision(2)
                              << "turn=turn1_warm cache_n=" << wres1.cache_n
                              << " prompt_n=" << wres1.prompt_n
                              << " prompt_ms=" << wres1.prompt_ms << "\n";

                    std::size_t flushed = 0;
                    if (prefix_store_restore) {
                        flushed = prefix_pool.flush_to_prefix_store();
                        prefix_pool.cache().clear(); // turn2 must restore from PrefixStore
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
                    const auto cold_logits = moe_runner->eval_logits_f32(turn2, cold_st, 0);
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
                    if (prefix_store_flush) flushed = prefix_pool.flush_to_prefix_store();
                    if (pstore) {
                        const auto ps = pstore->stats();
                        std::cout << "prefix_store cache_n=" << wres2.cache_n
                                  << " flushed=" << flushed
                                  << " store_segments=" << ps.segment_count
                                  << " store_bytes=" << ps.total_disk_bytes << "\n";
                    }
                    std::cout << std::fixed << std::setprecision(2)
                              << "model=" << model_path << " kv_type=" << (kv_f16 ? "F16" : "Q8_0")
                              << " prompt_n=" << prompt_ids.size()
                              << " predicted_n=" << generated.size() << "\n";
                    std::cout << "generated_token_ids=[";
                    for (std::size_t i = 0; i < warm_gen.size(); ++i) {
                        if (i > 0) std::cout << ",";
                        std::cout << warm_gen[i];
                    }
                    std::cout << "]\n";
                    std::cout << "generated_text="
                              << tokenizer.decode(warm_gen, false) << "\n";
                    prefix_pool.release();
                    moe_runner.reset();
                    moe_pool.unload();
                    std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
                    return (ok && ledger.reserved_bytes() == 0) ? 0 : 1;
                }
                auto state = moe_runner->create_prefix_state(max_seq, kv_type);
                std::mt19937_64 rng(seed);
                std::vector<std::int32_t> generated;
                std::vector<std::int32_t> recent = prompt_ids;
                m1infer::core::PrefillStats pstats{};
                std::chrono::steady_clock::time_point dt0;
                if (!dump_logits_path.empty()) {
                    const auto t0 = std::chrono::steady_clock::now();
                    auto first_logits = moe_runner->eval_logits_f32(prompt_ids, state, 0);
                    const auto t1 = std::chrono::steady_clock::now();
                    pstats.tokens_processed = static_cast<std::uint32_t>(prompt_ids.size());
                    pstats.elapsed_ms =
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    std::ofstream lf(dump_logits_path, std::ios::binary);
                    if (!lf) {
                        std::cerr << "m1infer bench: failed to open --dump-logits '"
                                  << dump_logits_path << "'\n";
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
                        std::partial_sort(
                            cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                            [](const auto& a, const auto& b) {
                                return a.logit != b.logit ? (a.logit > b.logit)
                                                          : (a.token_id < b.token_id);
                            });
                        auto res = m1infer::core::Sampler::sample(
                            std::span<const m1infer::metal::TopKCandidate>(cands.data(), k), sampling,
                            recent, rng);
                        generated.push_back(res.token_id);
                        recent.push_back(res.token_id);
                    }
                } else {
                    if (prompt_ids.size() > 1) {
                        pstats = moe_runner->prefill(
                            std::span<const std::int32_t>(prompt_ids.data(), prompt_ids.size() - 1),
                            state, 0);
                    }
                    dt0 = std::chrono::steady_clock::now();
                    if (max_tokens > 0) {
                        const auto cands = moe_runner->decode_step(
                            prompt_ids.back(), static_cast<std::uint32_t>(prompt_ids.size() - 1), state);
                        auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
                        generated.push_back(res.token_id);
                        recent.push_back(res.token_id);
                    }
                }
                std::uint32_t pos = static_cast<std::uint32_t>(prompt_ids.size());
                while (generated.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                  generated.back()) != sampling.stop_tokens.end()) {
                        break;
                    }
                    const auto cands = moe_runner->decode_step(generated.back(), pos++, state);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, recent, rng);
                    generated.push_back(res.token_id);
                    recent.push_back(res.token_id);
                    if (res.is_stop) {
                        break;
                    }
                }
                const auto dt1 = std::chrono::steady_clock::now();
                const double decode_ms =
                    std::chrono::duration<double, std::milli>(dt1 - dt0).count();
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
                          << " expert_cache_hit_rate=" << cache_stats.hit_rate() << "\n";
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
            gropts.max_chunk_tokens = chunk_size;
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
                std::vector<std::int32_t> gen;
                std::vector<std::int32_t> rec(ctx.begin(), ctx.end());
                std::mt19937_64 rng(seed);
                if (max_tokens > 0) {
                    std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                    for (std::size_t i = 0; i < logits.size(); ++i) {
                        cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                    }
                    const std::size_t k = std::min<std::size_t>(256, cands.size());
                    std::partial_sort(
                        cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k),
                        cands.end(),
                        [](const auto& a, const auto& b) {
                            return a.logit != b.logit ? (a.logit > b.logit)
                                                      : (a.token_id < b.token_id);
                        });
                    auto res = m1infer::core::Sampler::sample(
                        std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                        sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                }
                std::uint32_t dpos = static_cast<std::uint32_t>(ctx.size());
                while (gen.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                                  gen.back()) != sampling.stop_tokens.end()) {
                        break;
                    }
                    const auto cands = grunner.decode_step(gen.back(), dpos++, st);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                    if (res.is_stop) break;
                }
                return gen;
            };

            auto dump_logits = [&](const std::vector<float>& logits) -> bool {
                if (dump_logits_path.empty()) return true;
                std::ofstream lf(dump_logits_path, std::ios::binary);
                if (!lf) {
                    std::cerr << "m1infer bench: failed to open --dump-logits '"
                              << dump_logits_path << "'\n";
                    return false;
                }
                lf.write(reinterpret_cast<const char*>(logits.data()),
                         static_cast<std::streamsize>(logits.size() * sizeof(float)));
                return true;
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
                std::unique_ptr<m1infer::core::PrefixStore> pstore;
                if (use_store) {
                    m1infer::core::PrefixStoreConfig ps_cfg;
                    if (!ps_dir.empty()) ps_cfg.store_dir = ps_dir;
                    ps_cfg.max_bytes = static_cast<std::uint64_t>(
                        ps_gib * 1024.0 * 1024.0 * 1024.0);
                    pstore = std::make_unique<m1infer::core::PrefixStore>(ps_cfg);
                }
                const std::uint32_t pool_pages = ((seq_cap + 255u) / 256u) + 16u;
                m1infer::core::Gemma4PrefixPool prefix_pool(
                    grunner.config(), ledger, pool_pages, 0, kv_type);
                if (pstore) {
                    prefix_pool.attach_prefix_store(
                        pstore.get(),
                        m1infer::core::PrefixStore::compute_model_fingerprint(model_path));
                }
                auto st = prefix_pool.create_active_state(seq_cap);

                const auto t0 = std::chrono::steady_clock::now();
                m1infer::core::WarmPrefillResult wres1;
                const auto logits1 = grunner.eval_logits_f32_warm(
                    prompt_ids, prefix_pool, st, {.branch_id = 1}, &wres1);
                const auto t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!dump_logits(logits1)) return 1;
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
                const auto cold_logits2 = grunner.eval_logits_f32(turn2, cold_st, 0);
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
                ok = cos_sim >= 0.999 && exact == n_cmp;

                std::size_t flushed = 0;
                if (prefix_store_flush) flushed = prefix_pool.flush_to_prefix_store();
                if (pstore) {
                    const auto ps = pstore->stats();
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
                if (!dump_logits(logits)) return 1;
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
            std::cout << "generated_text="
                      << gtokenizer.decode(generated, false) << "\n";
            return ok ? 0 : 1;
        }

        auto pool = m1infer::core::RamResidentModelPool::load(bench_pack, ledger);
        const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_weight_pack(bench_pack);

        m1infer::core::Qwen35RunnerOptions runner_opts;
        runner_opts.shader_dir = globals.shader_dir;
        runner_opts.no_shader_cache = globals.no_shader_cache;
        runner_opts.max_chunk_tokens = chunk_size;
        m1infer::core::Qwen35Runner runner(bench_pack, pool, runner_opts);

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
            m1infer::core::PrefixStoreConfig ps_cfg;
            if (!ps_dir.empty()) {
                ps_cfg.store_dir = ps_dir;
            }
            ps_cfg.max_bytes = static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
            m1infer::core::PrefixStore pstore(ps_cfg);
            const std::uint64_t model_fp =
                m1infer::core::PrefixStore::compute_model_fingerprint(model_path);

            auto sample_from_logits = [&](const std::vector<float>& logits,
                                          std::span<const std::int32_t> ctx,
                                          m1infer::core::ActivePrefixState& st) {
                std::vector<std::int32_t> gen;
                std::vector<std::int32_t> rec(ctx.begin(), ctx.end());
                std::mt19937_64 rng(seed);
                if (max_tokens > 0) {
                    std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                    for (std::size_t i = 0; i < logits.size(); ++i) {
                        cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                    }
                    const std::size_t k = std::min<std::size_t>(256, cands.size());
                    std::partial_sort(
                        cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                        [](const auto& a, const auto& b) {
                            return a.logit != b.logit ? (a.logit > b.logit) : (a.token_id < b.token_id);
                        });
                    auto res = m1infer::core::Sampler::sample(
                        std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                        sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                }
                std::uint32_t dpos = static_cast<std::uint32_t>(ctx.size());
                while (gen.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), gen.back()) !=
                            sampling.stop_tokens.end()) {
                        break;
                    }
                    const auto cands = runner.decode_step(gen.back(), dpos++, st);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                    if (res.is_stop) break;
                }
                return gen;
            };

            auto check_parity = [&](const std::vector<float>& warm_logits,
                                    const std::vector<std::int32_t>& warm_gen,
                                    std::span<const std::int32_t> full_tokens,
                                    std::uint32_t seq_cap) -> bool {
                auto cold_st = runner.create_prefix_state(seq_cap, kv_type);
                const auto cold_logits = runner.eval_logits_f32(full_tokens, cold_st, 0);
                const auto cold_gen = sample_from_logits(cold_logits, full_tokens, cold_st);
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (std::size_t i = 0; i < warm_logits.size(); ++i) {
                    dot += static_cast<double>(warm_logits[i]) * cold_logits[i];
                    na += static_cast<double>(warm_logits[i]) * warm_logits[i];
                    nb += static_cast<double>(cold_logits[i]) * cold_logits[i];
                }
                const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
                std::size_t exact = 0;
                const std::size_t n_cmp = std::min(warm_gen.size(), cold_gen.size());
                for (std::size_t i = 0; i < n_cmp; ++i) {
                    if (warm_gen[i] == cold_gen[i]) ++exact;
                }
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
                prefix_pool.attach_prefix_store(&pstore, model_fp);

                std::vector<std::int32_t> branch_a(branch_len);
                for (std::uint32_t i = 0; i < branch_len; ++i) {
                    branch_a[i] = static_cast<std::int32_t>(100 + (i % 1000));
                }
                std::vector<std::int32_t> branch_b(512);
                for (std::uint32_t i = 0; i < 512; ++i) {
                    branch_b[i] = static_cast<std::int32_t>(5100 + (i % 1000));
                }

                // Populate branch_a KV pages and SSM checkpoint deterministically.
                auto& cache = prefix_pool.cache();
                auto m_a = cache.lookup(branch_a);
                auto p_a = cache.begin_branch_write(branch_a, m_a);
                auto kv_view = prefix_pool.kv_pool_view();
                for (std::uint32_t pi = 0; pi < branch_pages; ++pi) {
                    const std::uint32_t pid = p_a.page_table[pi];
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
                cache.commit_branch_write(p_a.pin_handle, branch_a, p_a, /*branch_id=*/1, {std::move(cp_a)});

                // Commit competing branch_b -> evicts branch_a's active tip to PrefixStore.
                auto m_b = cache.lookup(branch_b);
                auto p_b = cache.begin_branch_write(branch_b, m_b);
                auto cp_b = prefix_pool.capture_checkpoint(
                    st_tmp, m1infer::core::CheckpointKind::TurnTip, 512, /*branch_id=*/2);
                cache.commit_branch_write(p_b.pin_handle, branch_b, p_b, /*branch_id=*/2, {std::move(cp_b)});

                const auto after_evict = cache.lookup(branch_a);
                const auto cache_st = cache.stats();
                std::cout << "bench64k cache_n_after_evict=" << after_evict.cache_n
                          << " tip_spills=" << cache_st.tip_spills << "\n";

                double restore_ms = 0.0;
                const bool restored = prefix_pool.try_restore_from_prefix_store(
                    branch_a, /*branch_id=*/1, &restore_ms);
                const auto after_restore = cache.lookup(branch_a);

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
                prefix_pool.attach_prefix_store(&pstore, model_fp);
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
                    const auto a_match = prefix_pool.cache().lookup(branch_a);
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

                const auto after_evict = prefix_pool.cache().lookup(branch_a);
                const auto cache_st = prefix_pool.cache().stats();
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
            prefix_pool.attach_prefix_store(&pstore, model_fp);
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
                flushed = prefix_pool.flush_to_prefix_store();
            }
            const auto ps_stats = pstore.stats();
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
            std::vector<std::int32_t> gen;
            std::vector<std::int32_t> rec(ctx.begin(), ctx.end());
            std::mt19937_64 rng(seed);
            if (max_tokens > 0) {
                std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                }
                const std::size_t k = std::min<std::size_t>(256, cands.size());
                std::partial_sort(
                    cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k),
                    cands.end(), [](const auto& a, const auto& b) {
                        return a.logit != b.logit ? (a.logit > b.logit)
                                                  : (a.token_id < b.token_id);
                    });
                auto res = m1infer::core::Sampler::sample(
                    std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                    sampling, rec, rng);
                gen.push_back(res.token_id);
                rec.push_back(res.token_id);
            }
            {
                auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
                const std::uint32_t used_pages =
                    (static_cast<std::uint32_t>(ctx.size()) + 255u) / 256u;
                for (std::uint32_t p = used_pages; p < st.max_pages; ++p) {
                    pt[p] = pool_pages - 1u;
                }
            }
            std::uint32_t dpos = static_cast<std::uint32_t>(ctx.size());
            while (gen.size() < max_tokens) {
                if (!sampling.stop_tokens.empty() &&
                    std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(),
                              gen.back()) != sampling.stop_tokens.end()) {
                    break;
                }
                const auto cands = runner.decode_step(gen.back(), dpos++, st);
                auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng);
                gen.push_back(res.token_id);
                rec.push_back(res.token_id);
                if (res.is_stop) {
                    break;
                }
            }
            return gen;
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
                m1infer::core::PrefixStoreConfig ps_cfg;
                if (!ps_dir.empty()) {
                    ps_cfg.store_dir = ps_dir;
                }
                ps_cfg.max_bytes =
                    static_cast<std::uint64_t>(ps_gib * 1024.0 * 1024.0 * 1024.0);
                m1infer::core::PrefixStore pstore(ps_cfg);
                prefix_pool.attach_prefix_store(
                    &pstore,
                    m1infer::core::PrefixStore::compute_model_fingerprint(model_path));
                const auto scope = prefix_pool.prefix_store_scope();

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
                const auto stats_before = pstore.stats();
                const auto spill_t0 = std::chrono::steady_clock::now();
                const std::size_t flushed = prefix_pool.flush_to_prefix_store();
                const double prefix_spill_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - spill_t0).count();
                const auto stats_flushed = pstore.stats();
                const std::uint64_t spill_bytes =
                    stats_flushed.total_disk_bytes > stats_before.total_disk_bytes
                        ? stats_flushed.total_disk_bytes - stats_before.total_disk_bytes
                        : 0;
                const auto main_seg = pstore.find_best_match(scope, main_prefix);
                const std::uint64_t restore_bytes =
                    main_seg.has_value() ? main_seg->total_file_size : 0;
                prefix_pool.cache().clear();

                // 3. One sub-agent turn on a separate prompt: cold prefill + short decode.
                m1infer::core::WarmPrefillResult sub_res;
                const double sub_ttft = run_turn("handoff_subagent", sub_prompt, 7, 0,
                                                 sub_st, &sub_res);

                // 4-5. Restore the main prefix and run one warm main turn.
                m1infer::core::WarmPrefillResult after_res;
                const double after_ttft = run_turn("handoff_main_after", main_after, 3, 0,
                                                   warm_st, &after_res);

                const auto stats_after = pstore.stats();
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
                                     std::vector<std::int32_t>* out_gen) {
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
            };

            std::vector<float> warm_branch_logits;
            std::vector<std::int32_t> warm_branch_gen;
            run_warm_turn("turn1_cold", turn1, 1, sys_len, nullptr, nullptr);
            run_warm_turn("turn2_linear_warm", turn2_linear, 1, 0, nullptr, nullptr);
            run_warm_turn("turn3_branched_warm", turn3_branch, 2, 0, &warm_branch_logits, &warm_branch_gen);

            // Cold Prefill parity reference for turn3_branch
            auto cold_st = runner.create_prefix_state(sys_len + 2048u, kv_type);
            const auto cold_branch_logits = runner.eval_logits_f32(turn3_branch, cold_st, 0);
            std::vector<std::int32_t> cold_branch_gen;
            {
                std::vector<std::int32_t> rec = turn3_branch;
                std::mt19937_64 rng(seed);
                if (max_tokens > 0) {
                    auto best = static_cast<std::int32_t>(std::distance(
                        cold_branch_logits.begin(),
                        std::max_element(cold_branch_logits.begin(), cold_branch_logits.end())));
                    cold_branch_gen.push_back(best);
                    rec.push_back(best);
                }
                std::uint32_t dpos = static_cast<std::uint32_t>(turn3_branch.size());
                while (cold_branch_gen.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), cold_branch_gen.back()) !=
                            sampling.stop_tokens.end()) {
                        break;
                    }
                    const auto cands = runner.decode_step(cold_branch_gen.back(), dpos++, cold_st);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng);
                    cold_branch_gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                    if (res.is_stop) break;
                }
            }

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (std::size_t i = 0; i < warm_branch_logits.size(); ++i) {
                dot += static_cast<double>(warm_branch_logits[i]) * cold_branch_logits[i];
                na += static_cast<double>(warm_branch_logits[i]) * warm_branch_logits[i];
                nb += static_cast<double>(cold_branch_logits[i]) * cold_branch_logits[i];
            }
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            std::size_t exact_matches = 0;
            const std::size_t n_cmp = std::min(warm_branch_gen.size(), cold_branch_gen.size());
            for (std::size_t i = 0; i < n_cmp; ++i) {
                if (warm_branch_gen[i] == cold_branch_gen[i]) ++exact_matches;
            }
            std::cout << std::setprecision(6)
                      << "parity branch_cosine=" << cos_sim
                      << " token_match=" << exact_matches << "/" << n_cmp << "\n";

            prefix_pool.release();
            pool.unload();
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
            return (cos_sim >= 0.999 && exact_matches == n_cmp && ledger.reserved_bytes() == 0) ? 0 : 1;
        }

        auto state = runner.create_prefix_state(max_seq, kv_type);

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
#if defined(__APPLE__)
        maybe_reexec_without_large_cache(argv);
#endif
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