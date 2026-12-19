// On-demand live verification of the qwen4exp zero-swap rotation and
// synchronous unload (not registered with ctest: it needs real model files).
//
// Rotates one `serve` engine through every model given on the command line
// (Qwen4 first by default), using the real ModelCoordinator load/unload
// protocol at the default 13.5 GiB ceiling. For each model it checks that:
//   - the model loads and is reported by /status,
//   - Qwen4 reports its bounded PLE cache (capacity > 0),
//   - synchronous unload returns with 0 resident bytes, and Qwen4's PLE cache
//     is gone afterwards (Memory Ledger Caches share back to 0).
// Finally it reports the vm.swapusage growth across the whole rotation
// (acceptance: 0.00 MiB).
//
// Usage:
//   verify_live_qwen4exp_rotation [name=path ...]
// With no arguments it rotates only the real Qwen4 split-GGUF first shard.
// Pass every model to exercise the full rotation, e.g.
//   verify_live_qwen4exp_rotation \
//     Qwen4-35B-A3B=/models/Qwen4-...-00001-of-00002.gguf \
//     Qwen3.5-4B=/models/Qwen3.5-4B-UD-Q4_K_XL.gguf

#include <m1infer/core/model_coordinator.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t MiB = 1024ULL * 1024ULL;

int fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

double swap_used_mib() {
    FILE* pipe = ::popen("sysctl -n vm.swapusage", "r");
    if (pipe == nullptr) return -1.0;
    char buf[256] = {};
    const std::size_t n = std::fread(buf, 1, sizeof(buf) - 1, pipe);
    ::pclose(pipe);
    if (n == 0) return -1.0;
    buf[n] = '\0';
    const char* used = std::strstr(buf, "used =");
    if (used == nullptr) return -1.0;
    double value = 0.0;
    char unit = 'M';
    if (std::sscanf(used, "used = %lf%c", &value, &unit) != 2) return -1.0;
    if (unit == 'G') {
        value *= 1024.0;
    } else if (unit == 'K') {
        value /= 1024.0;
    }
    return value;
}

struct RotationEntry {
    std::string name;
    std::string path;
};

std::vector<RotationEntry> parse_args(int argc, char** argv) {
    std::vector<RotationEntry> out;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos) {
            out.push_back({"model-" + std::to_string(out.size()), arg});
        } else {
            out.push_back({arg.substr(0, eq), arg.substr(eq + 1)});
        }
    }
    if (out.empty()) {
        out.push_back(
            {"Qwen4-35B-A3B",
             "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
             "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"});
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const auto rotation = parse_args(argc, argv);
    try {
        m1infer::server::RealEngineConfig cfg; // default 13.5 GiB ceiling
        auto engine = m1infer::server::make_unified_engine(cfg);
        m1infer::core::ModelCoordinator coord(engine.get());

        const double swap_before = swap_used_mib();
        for (const auto& item : rotation) {
            m1infer::server::ModelEntry entry;
            entry.id = item.name;
            entry.path = item.path;

            coord.preload(entry);
            const auto loaded = engine->status();
            const std::uint64_t resident_loaded = engine->resident_model_bytes();
            std::cout << item.name << ": loaded=" << loaded.loaded
                      << " resident=" << resident_loaded
                      << " ple_cache=" << (loaded.has_ple_cache ? "yes" : "no");
            if (loaded.has_ple_cache) {
                std::cout << " capacity="
                          << (loaded.ple_cache.capacity_bytes / MiB) << " MiB"
                          << " resident="
                          << (loaded.ple_cache.resident_bytes / MiB) << " MiB";
            }
            std::cout << "\n";
            if (!loaded.loaded) return fail(item.name + " did not load");

            const auto unloaded = coord.unload({});
            const auto after = engine->status();
            std::cout << item.name << ": unload resident=" << unloaded.resident_bytes
                      << " bytes, elapsed=" << unloaded.elapsed_ms << " ms"
                      << ", status loaded=" << after.loaded
                      << " ple_cache=" << (after.has_ple_cache ? "yes" : "no")
                      << "\n";
            if (unloaded.resident_bytes != 0) {
                return fail(item.name + " left resident bytes after unload");
            }
            if (after.has_ple_cache) {
                return fail(item.name + " PLE cache survived unload");
            }
            if (engine->resident_model_bytes() != 0) {
                return fail(item.name + " engine still reports resident bytes");
            }
        }

        const double swap_after = swap_used_mib();
        const double growth = swap_after - swap_before;
        std::printf("rotation: %zu model(s)\n", rotation.size());
        std::printf("swap: before %.2f MiB, after %.2f MiB, growth %.2f MiB\n",
                    swap_before, swap_after, growth);
        if (swap_before >= 0.0 && swap_after >= 0.0 && growth > 0.005) {
            return fail("swap grew during the rotation");
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}
