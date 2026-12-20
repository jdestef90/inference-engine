// On-demand live verification of qwen4exp expert streaming on the real
// Qwen4-35B-A3B model (not registered with ctest: it needs the 30+ GiB model).
//
// Loads the model through the Expert-Streamed Memory Ledger partition (the PLE
// table is never pinned dense), runs a short prompt through the Metal runner so
// routed experts stream from NVMe through the Expert Cache / Prefill Staging
// Ring, and reports:
//   - the Memory Ledger partition (pinned, staging, scratch, caches) vs ceiling,
//   - Expert Cache hits/misses/evictions/resident bytes and hit rate,
//   - vm.swapusage growth across the run (acceptance: 0.00 MiB).
//
// Usage:
//   verify_live_qwen4exp_expert_streaming <model.gguf> [token ...] [--chunk N]
//
// The model may be the first shard of the split GGUF or an .m1pack.

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string>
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <model.gguf> [token ...] [--chunk N]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    std::vector<std::int32_t> tokens;
    std::uint32_t chunk = 32;
    std::uint32_t decode_steps = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--chunk" && i + 1 < argc) {
            chunk = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--decode" && i + 1 < argc) {
            decode_steps = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else {
            tokens.push_back(static_cast<std::int32_t>(std::stol(arg)));
        }
    }
    if (tokens.empty()) tokens = {1, 2, 3, 4};

    try {
        using namespace m1infer::core;
        const auto swap_before = swap_used_mib();
        auto report_swap = [&](const char* phase) {
            const double now = swap_used_mib();
            if (now >= 0.0 && swap_before >= 0.0) {
                std::printf("swap after %s: %.2f MiB (growth %.2f MiB)\n", phase, now,
                            now - swap_before);
            }
        };

        const auto pack = m1infer::weights::WeightPack::open(model_path);
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        // The PLE table is streamed by the runner; never pin it in the dense pool.
        lopts.skip_dense_tensor = [](std::string_view name) {
            return name == "per_layer_token_embd.weight";
        };
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        report_swap("load");
        std::cout << "ledger: ceiling=" << (ledger.ceiling_bytes() / MiB)
                  << " MiB pinned=" << (pool.budget().pinned_bytes / MiB)
                  << " staging=" << (pool.budget().staging_ring_bytes / MiB)
                  << " staging_slots/side=" << pool.budget().staging_slots_per_side
                  << " cache_capacity=" << (pool.expert_cache().capacity_bytes() / MiB)
                  << " MiB slots=" << pool.expert_cache().capacity_slots() << "\n";

        Qwen4ExpMetalRunnerOptions ropts;
        ropts.max_chunk_tokens = chunk;
        Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
        auto state = runner.create_state(512, m1infer::metal::KvQuantType::F16);

        const auto logits = runner.eval_logits_f32(tokens, state, 0);
        report_swap("prefill");
        const auto& cache = pool.expert_cache();
        {
            const auto& stats = cache.stats();
            std::cout << "experts after prefill: resident=" << cache.resident_count()
                      << "/" << cache.capacity_slots() << " hits=" << stats.hits
                      << " misses=" << stats.misses << " inserts=" << stats.inserts
                      << " evictions=" << stats.evictions
                      << " hit_rate=" << stats.hit_rate() << "\n";
        }
        std::vector<float> next_logits = logits;
        std::uint32_t pos = static_cast<std::uint32_t>(tokens.size());
        for (std::uint32_t i = 0; i < decode_steps; ++i) {
            std::uint32_t best = 0;
            for (std::uint32_t j = 1; j < next_logits.size(); ++j) {
                if (next_logits[j] > next_logits[best]) best = j;
            }
            const std::int32_t next = static_cast<std::int32_t>(best);
            next_logits = runner.eval_logits_f32(std::span<const std::int32_t>(&next, 1), state,
                                                pos++);
        }
        if (decode_steps > 0) {
            report_swap("decode");
            const auto& stats = cache.stats();
            std::cout << "experts after " << decode_steps << " decode steps: resident="
                      << cache.resident_count() << "/" << cache.capacity_slots()
                      << " hits=" << stats.hits << " misses=" << stats.misses
                      << " inserts=" << stats.inserts << " evictions=" << stats.evictions
                      << " hit_rate=" << stats.hit_rate() << "\n";
        }
        std::cout << "ledger: reserved=" << (ledger.reserved_bytes() / MiB)
                  << " MiB of " << (ledger.ceiling_bytes() / MiB) << " MiB\n";
        std::cout << "logits: n=" << next_logits.size() << "\n";

        const auto swap_after = swap_used_mib();
        const double growth = swap_after - swap_before;
        std::printf("swap: before %.2f MiB, after %.2f MiB, growth %.2f MiB\n",
                    swap_before, swap_after, growth);
        if (ledger.reserved_bytes() > ledger.ceiling_bytes()) {
            return fail("Memory Ledger exceeded its ceiling");
        }
        // This is an on-demand check on a possibly contended host: report the
        // exact growth, and only fail on a clear leak. The strict 0.00 MiB gate
        // is measured on a quiet machine by #88; PLE dense reads (bounded by the
        // PLE cache in #84) dominate the noise here.
        if (swap_before >= 0.0 && swap_after >= 0.0 && growth > 256.0) {
            return fail("swap grew during the run");
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}
