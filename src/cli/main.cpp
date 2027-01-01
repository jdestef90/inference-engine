// m1infer CLI — single-binary entry point (ADR-0005).
//
// Subcommands: serve | pack | bench -- all implemented (serve #23 with the
// Model Coordinator, pack #28, bench #32). Global flags (--max-memory-gib,
// --shader-dir, --no-shader-cache, --prefix-store-dir/-gib) are parsed
// before the subcommand; see print_usage / per-subcommand usage below.

#include <m1infer/core/ane_bundle.hpp>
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
#include "ane_offline_compile.hpp"
#include "bench.hpp"
#include "global_options.hpp"
#include <m1infer/metal/ane_layer_model.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>
#include <m1infer/weights/weights.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

using m1infer::cli::GlobalOptions;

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
  --moe-top-k <n>          Opt-in decode-only MoE active experts (0 = off,
                           default: full k_train; 2 protected edge layers,
                           decoupled renormalization)
  --moe-top-p <p>          Opt-in decode-only MoE cumulative routing mass in
                           (0, 1] (default: off; mutually exclusive with
                           --moe-top-k)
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
        if (m1infer::cli::parse_moe_topk_option(arg, args, i, opts.moe_topk, error)) {
            if (!error.empty()) {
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
               [--quantize-shared-q8] [--quantize-shared-min-bytes <n>]
  m1infer pack <input.gguf> --ane [--ane-buckets <csv>] [--ane-layers <csv>]
                            [--ane-cache-dir <dir>]

Options:
  -o, --output <path>     Output .m1pack path (default: <input_stem>.m1pack)
  --verify                Verify checksum, alignment, and bit-for-bit dense,
                          expert, and PLE tensor parity
  --ane                   Build an offline ANE Prefill Bundle (linear_u8_per_channel)
                          into the keyed disk cache; deletes each intermediate
                          .mlpackage immediately after compilation
  --ane-buckets <csv>     Comma-separated M bucket capacities (default: 64,128,256,512,1024,2048)
  --ane-layers <csv>      Comma-separated layer indices to compile (default: all)
  --ane-cache-dir <dir>   ANE bundle cache root (default: ~/Library/Caches/m1infer/ane)
  -h, --help              Show this help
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
  --draft-model <path>   Optional companion draft model (DFlash 2 or MTP;
                         overridden by models.json draft_model)
  --dflash-block-size <n> DFlash 2 block size B (including anchor; overrides
                         models.json dflash_block_size)
  --dflash-top-k <n>     DFlash 2 selector top-K width (overrides models.json
                         dflash_top_k)
  --ctx-size <n>         Pinned context window in tokens (default: 131072;
                         overridden by models.json context_tokens)
  --kv-q4                Opt-in 4-bit (Q4_0) KV Pages (default: Q8_0)
  --spec-k <n>           Initial speculative draft length K
  --spec-min-k <n>       Minimum adaptive speculative draft length K
  --spec-max-k <n>       Maximum adaptive speculative draft length K
  --no-adaptive-k        Disable adaptive draft-length control (fixed --spec-k)
  --moe-top-k <n>        Opt-in decode-only MoE active experts (0 = off,
                         default: full k_train; 2 protected edge layers,
                         decoupled renormalization)
  --moe-top-p <p>        Opt-in decode-only MoE cumulative routing mass in
                         (0, 1] (default: off; mutually exclusive with
                         --moe-top-k)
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
    std::uint32_t dflash_block_size = 0;
    std::uint32_t dflash_top_k = 0;
    std::string prefix_store_dir = globals.prefix_store_dir;
    double prefix_store_gib = globals.prefix_store_gib;
    bool kv_q4 = false;
    std::uint32_t ctx_size_tokens = 0;
    bool ctx_size_explicit = false;
    m1infer::core::MoeTopKConfig moe_topk = globals.moe_topk;
    std::optional<m1infer::core::AdaptiveSpecConfig> spec_config;
    auto ensure_spec_cfg = [&]() -> m1infer::core::AdaptiveSpecConfig& {
        if (!spec_config.has_value()) {
            spec_config = m1infer::core::AdaptiveSpecConfig::qwen3next_default();
        }
        return *spec_config;
    };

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
            } else if (a == "--dflash-block-size") {
                const auto parsed = std::stoul(need_val("--dflash-block-size"));
                if (parsed < 2ul) {
                    std::cerr << "m1infer serve: --dflash-block-size must be >= 2\n";
                    return 2;
                }
                dflash_block_size = static_cast<std::uint32_t>(parsed);
            } else if (a == "--dflash-top-k") {
                const auto parsed = std::stoul(need_val("--dflash-top-k"));
                if (parsed == 0ul) {
                    std::cerr << "m1infer serve: --dflash-top-k must be >= 1\n";
                    return 2;
                }
                dflash_top_k = static_cast<std::uint32_t>(parsed);
            } else if (a == "--spec-k") {
                ensure_spec_cfg().initial_k =
                    static_cast<std::uint32_t>(std::stoul(need_val("--spec-k")));
            } else if (a == "--spec-min-k") {
                ensure_spec_cfg().min_k =
                    static_cast<std::uint32_t>(std::stoul(need_val("--spec-min-k")));
            } else if (a == "--spec-max-k") {
                ensure_spec_cfg().max_k =
                    static_cast<std::uint32_t>(std::stoul(need_val("--spec-max-k")));
            } else if (a == "--no-adaptive-k") {
                ensure_spec_cfg().enabled = false;
            } else if (a == "--prefix-store-dir") {
                prefix_store_dir = need_val("--prefix-store-dir");
            } else if (a == "--kv-q4") {
                kv_q4 = true;
            } else if (a == "--ctx-size") {
                const auto parsed = std::stoul(need_val("--ctx-size"));
                if (parsed == 0) {
                    std::cerr << "m1infer serve: --ctx-size must be > 0\n";
                    return 2;
                }
                ctx_size_tokens = static_cast<std::uint32_t>(parsed);
                ctx_size_explicit = true;
            } else if (a == "--prefix-store-gib") {
                prefix_store_gib = std::stod(need_val("--prefix-store-gib"));
            } else if ([&]() {
                std::string moe_err;
                if (!m1infer::cli::parse_moe_topk_option(a, args, i, moe_topk, moe_err)) {
                    return false;
                }
                if (!moe_err.empty()) {
                    throw std::invalid_argument(moe_err);
                }
                return true;
            }()) {
                // Parsed into moe_topk by shared helper.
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

    if (spec_config.has_value()) {
        if (spec_config->min_k > spec_config->max_k) {
            std::cerr << "m1infer serve: --spec-min-k (" << spec_config->min_k
                      << ") must be <= --spec-max-k (" << spec_config->max_k << ")\n";
            return 2;
        }
        if (spec_config->initial_k != m1infer::core::kAdaptiveSpecInitialKUnset &&
            spec_config->initial_k > spec_config->max_k) {
            std::cerr << "m1infer serve: --spec-k (" << spec_config->initial_k
                      << ") must be <= --spec-max-k (" << spec_config->max_k << ")\n";
            return 2;
        }
    }

    if (const auto err = m1infer::core::validate_moe_topk_config(moe_topk)) {
        std::cerr << "m1infer serve: " << *err << "\n";
        return 2;
    }

    RealEngineConfig engine_cfg;
    engine_cfg.shader_dir = globals.shader_dir;
    engine_cfg.no_shader_cache = globals.no_shader_cache;
    engine_cfg.draft_model_path = draft_model_path;
    engine_cfg.dflash_block_size = dflash_block_size;
    engine_cfg.dflash_top_k = dflash_top_k;
    engine_cfg.max_memory_gib = globals.max_memory_gib;
    engine_cfg.prefix_store_dir = prefix_store_dir;
    engine_cfg.prefix_store_gib = prefix_store_gib;
    engine_cfg.kv_q4 = kv_q4;
    engine_cfg.ctx_size_tokens = ctx_size_tokens;
    engine_cfg.ctx_size_explicit = ctx_size_explicit;
    engine_cfg.spec_config = spec_config;
    engine_cfg.moe_topk = moe_topk;

    HttpServer server(std::move(cfg), make_unified_engine(std::move(engine_cfg)));
    server.install_signal_handlers();
    return server.run();
}

int run_pack(const GlobalOptions&, const std::vector<std::string>& sub_args) {
    std::filesystem::path input_path;
    std::filesystem::path output_path;
    bool verify = false;
    bool build_ane = false;
    bool quantize_shared_q8 = false;
    std::uint64_t quantize_shared_min_bytes = 256ULL * 1024ULL;
    std::string ane_buckets_csv;
    std::string ane_layers_csv;
    std::filesystem::path ane_cache_dir;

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
        if (arg == "--quantize-shared-q8") {
            quantize_shared_q8 = true;
            continue;
        }
        if (arg == "--quantize-shared-min-bytes") {
            if (i + 1 >= sub_args.size()) {
                std::cerr << "m1infer pack: --quantize-shared-min-bytes requires a value\n";
                return 2;
            }
            quantize_shared_min_bytes = std::stoull(sub_args[++i]);
            continue;
        }
        if (arg == "--ane") {
            build_ane = true;
            continue;
        }
        if (arg == "--ane-buckets") {
            if (i + 1 >= sub_args.size()) {
                std::cerr << "m1infer pack: --ane-buckets requires a value\n";
                return 2;
            }
            ane_buckets_csv = sub_args[++i];
            continue;
        }
        if (arg == "--ane-layers") {
            if (i + 1 >= sub_args.size()) {
                std::cerr << "m1infer pack: --ane-layers requires a value\n";
                return 2;
            }
            ane_layers_csv = sub_args[++i];
            continue;
        }
        if (arg == "--ane-cache-dir") {
            if (i + 1 >= sub_args.size()) {
                std::cerr << "m1infer pack: --ane-cache-dir requires a path\n";
                return 2;
            }
            ane_cache_dir = sub_args[++i];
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

    if (build_ane) {
        try {
            m1infer::core::AnePackOptions opts;
            if (!ane_buckets_csv.empty()) {
                opts.bucket_shapes = m1infer::core::parse_bucket_shape_list(ane_buckets_csv);
            }
            if (!ane_layers_csv.empty()) {
                opts.layer_indices = m1infer::core::parse_layer_index_list(ane_layers_csv);
            }
            opts.cache_root = ane_cache_dir;
            opts.os_version = m1infer::metal::ane_host_os_version();
            opts.gpu_name = m1infer::metal::ane_host_gpu_name();

            const auto res = m1infer::core::pack_ane_prefill_bundle(
                input_path,
                opts,
                m1infer::cli::ane_compile_mlpackage_offline,
                m1infer::cli::ane_warmup_mlmodelc_offline);
            std::cout << (res.cache_hit ? "ane bundle cache hit " : "packed ane bundle ")
                      << res.bundle_dir.string()
                      << " cache_key=" << res.cache_key
                      << " compiled_layers=" << res.compiled_layer_count
                      << " skipped_layers=" << res.skipped_layer_count
                      << " warmed_layers=" << res.warmed_layer_count
                      << " total_bytes=" << res.total_bytes
                      << " manifest=" << res.manifest_path.string() << "\n";
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "m1infer pack --ane error: " << e.what() << "\n";
            return 1;
        }
    }

    if (output_path.empty()) {
        output_path = input_path;
        output_path.replace_extension(".m1pack");
    }

    try {
        m1infer::weights::PackOptions pack_opts;
        pack_opts.verify_after_write = verify;
        pack_opts.quantize_shared_q8 = quantize_shared_q8;
        pack_opts.quantize_shared_min_bytes = quantize_shared_min_bytes;
        const auto res = m1infer::weights::pack_gguf_to_m1pack(
            input_path, output_path, pack_opts);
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
                  << " downcast_tensors=" << res.downcast_tensor_count
                  << " saved_bytes=" << res.downcast_bytes_saved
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
        return m1infer::cli::run_bench(opts, sub_args);
    }

    std::cerr << "m1infer: unknown subcommand '" << subcommand << "'\n";
    print_usage(std::cerr);
    return 2;
}