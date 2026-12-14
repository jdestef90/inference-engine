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
  --verify              Verify checksum, alignment, and bit-for-bit tensor parity
  -h, --help            Show this help
)";
}

bool verify_bit_parity(const std::filesystem::path& gguf_path,
                       const std::filesystem::path& m1pack_path) {
    using namespace m1infer::weights;
    const GgufFile src = GgufFile::open(gguf_path);
    const WeightPack wp = WeightPack::open(m1pack_path);

    const int src_fd = ::open(gguf_path.c_str(), O_RDONLY);
    const int dst_fd = ::open(m1pack_path.c_str(), O_RDONLY);
    if (src_fd < 0 || dst_fd < 0) {
        if (src_fd >= 0) ::close(src_fd);
        if (dst_fd >= 0) ::close(dst_fd);
        return false;
    }

    auto read_all = [](int fd, void* dst, std::size_t n, std::uint64_t off) -> bool {
        auto* p = static_cast<std::uint8_t*>(dst);
        std::size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (r <= 0) return false;
            done += static_cast<std::size_t>(r);
        }
        return true;
    };

    std::vector<std::uint8_t> buf_a;
    std::vector<std::uint8_t> buf_b;
    constexpr std::size_t kChunk = 4ULL * 1024 * 1024;
    buf_a.resize(kChunk);
    buf_b.resize(kChunk);

    for (const auto& dt : wp.dense_tensors()) {
        const auto* st = src.find_tensor(dt.name);
        if (!st || st->byte_size != dt.byte_size || st->type != dt.type) {
            ::close(src_fd);
            ::close(dst_fd);
            return false;
        }
        std::uint64_t rem = dt.byte_size;
        std::uint64_t off = 0;
        while (rem > 0) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kChunk));
            if (!read_all(src_fd, buf_a.data(), take, st->file_offset + off) ||
                !read_all(dst_fd, buf_b.data(), take, dt.file_offset + off) ||
                std::memcmp(buf_a.data(), buf_b.data(), take) != 0) {
                ::close(src_fd);
                ::close(dst_fd);
                return false;
            }
            off += take;
            rem -= take;
        }
    }

    for (const auto& ext : wp.expert_extents()) {
        std::vector<std::uint8_t> packed(static_cast<std::size_t>(ext.aligned_size));
        wp.read_expert(ext.layer, ext.expert_id, packed.data(), packed.size());

        const std::string prefix = "blk." + std::to_string(ext.layer) + ".";
        const auto* g_t = src.find_tensor(
            prefix + (ext.is_fused_gate_up ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight"));
        const auto* d_t = src.find_tensor(prefix + "ffn_down_exps.weight");
        if (!g_t || !d_t) {
            ::close(src_fd);
            ::close(dst_fd);
            return false;
        }
        std::vector<std::uint8_t> raw_g(ext.gate_size);
        if (!read_all(src_fd, raw_g.data(), ext.gate_size,
                      g_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.gate_size) ||
            std::memcmp(packed.data() + ext.gate_offset, raw_g.data(), ext.gate_size) != 0) {
            ::close(src_fd);
            ::close(dst_fd);
            return false;
        }
        if (!ext.is_fused_gate_up && ext.up_size > 0) {
            const auto* u_t = src.find_tensor(prefix + "ffn_up_exps.weight");
            std::vector<std::uint8_t> raw_u(ext.up_size);
            if (!u_t ||
                !read_all(src_fd, raw_u.data(), ext.up_size,
                          u_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.up_size) ||
                std::memcmp(packed.data() + ext.up_offset, raw_u.data(), ext.up_size) != 0) {
                ::close(src_fd);
                ::close(dst_fd);
                return false;
            }
        }
        std::vector<std::uint8_t> raw_d(ext.down_size);
        if (!read_all(src_fd, raw_d.data(), ext.down_size,
                      d_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.down_size) ||
            std::memcmp(packed.data() + ext.down_offset, raw_d.data(), ext.down_size) != 0) {
            ::close(src_fd);
            ::close(dst_fd);
            return false;
        }
    }

    ::close(src_fd);
    ::close(dst_fd);
    return true;
}

int run_serve(const GlobalOptions&, const std::vector<std::string>&) {
    std::cerr << "m1infer serve: not yet implemented (ticket #23)\n";
    return 1;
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
                  << " dense_bytes=" << res.dense_region_size
                  << " expert_bytes=" << res.expert_region_size
                  << " total_bytes=" << res.total_file_size
                  << " xxhash64=0x" << std::hex << std::setw(16) << std::setfill('0')
                  << res.checksum << std::dec << "\n";
        if (verify) {
            if (!verify_bit_parity(input_path, output_path)) {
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
    std::uint32_t max_tokens = 32;
    std::uint32_t chunk_size = m1infer::core::kDefaultPrefillChunkTokens;
    std::uint32_t prompt_tokens_synth = 0;
    bool kv_f16 = false;
    bool warm_prefix = false;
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
        } else if (a == "--system-tokens") {
            system_tokens = static_cast<std::uint32_t>(std::stoul(need_val("--system-tokens")));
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

        if (runner.config().eos_token_id >= 0) {
            sampling.stop_tokens.push_back(runner.config().eos_token_id);
        }
        if (const std::int32_t im_end = tokenizer.token_to_id("<|im_end|>"); im_end >= 0) {
            sampling.stop_tokens.push_back(im_end);
        }

        if (warm_prefix) {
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

                std::vector<std::int32_t> gen;
                std::vector<std::int32_t> rec(t_ids.begin(), t_ids.end());
                std::mt19937_64 rng(seed);
                if (max_tokens > 0) {
                    std::vector<m1infer::metal::TopKCandidate> cands(logits.size());
                    for (std::size_t i = 0; i < logits.size(); ++i) {
                        cands[i] = {logits[i], static_cast<std::uint32_t>(i)};
                    }
                    const std::size_t k = std::min<std::size_t>(256, cands.size());
                    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k), cands.end(),
                                      [](const auto& a, const auto& b) {
                                          return a.logit != b.logit ? (a.logit > b.logit) : (a.token_id < b.token_id);
                                      });
                    auto res = m1infer::core::Sampler::sample(
                        std::span<const m1infer::metal::TopKCandidate>(cands.data(), k),
                        sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                }
                std::uint32_t dpos = static_cast<std::uint32_t>(t_ids.size());
                // Ensure decode tokens crossing into a new 256-token page do not
                // alias physical page 0 in the shared pool.
                {
                    auto* pt = static_cast<std::uint32_t*>(warm_st.page_table_buf.contents());
                    const std::uint32_t used_pages =
                        (static_cast<std::uint32_t>(t_ids.size()) + 255u) / 256u;
                    for (std::uint32_t p = used_pages; p < warm_st.max_pages; ++p) {
                        pt[p] = pool_pages - 1u;
                    }
                }
                while (gen.size() < max_tokens) {
                    if (!sampling.stop_tokens.empty() &&
                        std::find(sampling.stop_tokens.begin(), sampling.stop_tokens.end(), gen.back()) !=
                            sampling.stop_tokens.end()) {
                        break;
                    }
                    const auto cands = runner.decode_step(gen.back(), dpos++, warm_st);
                    auto res = m1infer::core::Sampler::sample(cands, sampling, rec, rng);
                    gen.push_back(res.token_id);
                    rec.push_back(res.token_id);
                    if (res.is_stop) break;
                }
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