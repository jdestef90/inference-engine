// m1infer CLI — single-binary entry point (ADR-0005).
//
// Subcommands: serve | pack | bench. Ticket #16 lands the bootstrap:
// argument parsing, --help surface, and global flags (--max-memory-gib,
// --shader-dir, --no-shader-cache). The subcommands themselves are stubs
// until tickets #23 (serve), #28 (pack), and #32 (bench).

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/weights/weight_pack.hpp>
#include <m1infer/weights/weights.hpp>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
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

int run_serve(const GlobalOptions&) {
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

int run_bench(const GlobalOptions&) {
    std::cerr << "m1infer bench: not yet implemented (ticket #32)\n";
    return 1;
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
        return run_serve(opts);
    }
    if (subcommand == "pack") {
        return run_pack(opts, sub_args);
    }
    if (subcommand == "bench") {
        return run_bench(opts);
    }

    std::cerr << "m1infer: unknown subcommand '" << subcommand << "'\n";
    print_usage(std::cerr);
    return 2;
}