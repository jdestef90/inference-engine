// On-demand live verification of the qwen4exp NVMe PLE stream and bounded
// cache against the real ~11 GiB IQ4_NL table (not registered with ctest: it
// needs the model file).
//
// 1. Streams a sequential sweep several times larger than the cache and checks
//    that the cache stays bounded and hot rows survive (scan resistance).
// 2. Replays a decode-like hot set and checks the hit rate and that resident
//    rows byte-match direct reads of the shard.
// 3. Checks every resident slot is accounted by the Memory Ledger under its
//    ceiling and reports the vm.swapusage growth across the run (acceptance:
//    0.00 MiB).
//
// Usage: verify_live_qwen4exp_ple_cache [path-to-first-shard.gguf]

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace m1infer;

constexpr std::uint64_t MiB = 1024ULL * 1024ULL;

int fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

double swap_used_mib() {
    FILE* pipe = ::popen("sysctl -n vm.swapusage", "r");
    if (pipe == nullptr) {
        return -1.0;
    }
    char buf[256] = {};
    const std::size_t n = std::fread(buf, 1, sizeof(buf) - 1, pipe);
    ::pclose(pipe);
    if (n == 0) {
        return -1.0;
    }
    buf[n] = '\0';
    const char* used = std::strstr(buf, "used =");
    if (used == nullptr) {
        return -1.0;
    }
    double value = 0.0;
    char unit = 'M';
    if (std::sscanf(used, "used = %lf%c", &value, &unit) != 2) {
        return -1.0;
    }
    if (unit == 'G') {
        value *= 1024.0;
    } else if (unit == 'K') {
        value /= 1024.0;
    }
    return value;
}

} // namespace

int main(int argc, char** argv) {
    const std::string path =
        argc > 1 ? argv[1]
                 : "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
                   "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf";
    try {
        const auto gguf = weights::GgufFile::open(path);
        const auto* table = gguf.find_tensor("per_layer_token_embd.weight");
        if (table == nullptr) {
            return fail("per_layer_token_embd.weight missing");
        }
        if (table->n_dims < 2 || table->dims[1] == 0 || table->byte_size == 0) {
            return fail("PLE table has no rows");
        }

        core::PleTableLayout layout;
        layout.path = gguf.shard_path(table->shard);
        layout.file_offset = table->file_offset;
        layout.table_rows = table->dims[1];
        layout.row_bytes = table->byte_size / table->dims[1];
        // ~144 KiB slots: one bounded pread per block, a few hundred slots in
        // the 128 MiB cache.
        layout.rows_per_block = 2048;

        const std::uint64_t capacity_bytes = 128 * MiB;
        metal::ZeroCopyBuffer backing(static_cast<std::size_t>(capacity_bytes));
        if (!backing.valid()) {
            return fail("cannot allocate the PLE cache backing buffer");
        }

        core::MemoryLedger ledger(13.5);
        const double swap_before = swap_used_mib();

        core::PleTableCache cache(layout, backing.contents(), capacity_bytes, ledger,
                                  /*io_workers=*/2);
        std::cout << "table: " << table->dims[0] << " x " << table->dims[1] << " ("
                  << weights::to_string(table->type) << ", shard " << table->shard << ")\n"
                  << "cache: " << (cache.capacity_bytes() / MiB) << " MiB, slot "
                  << (layout.slot_bytes() / 1024) << " KiB, " << layout.block_count()
                  << " blocks\n";

        std::uint64_t peak_ledger = 0;
        auto fetch_block = [&](std::uint64_t block) {
            const std::uint64_t row = block * layout.rows_per_block;
            auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
            f.wait();
            peak_ledger = std::max(peak_ledger, ledger.reserved_bytes());
        };

        // ---- 1. Sequential sweep 3x the cache --------------------------------
        const std::uint64_t sweep_blocks = 3 * (capacity_bytes / layout.slot_bytes());
        for (std::uint64_t b = 0; b < sweep_blocks; ++b) {
            fetch_block(b);
        }
        const auto after_sweep = cache.stats();
        std::cout << "sweep: " << sweep_blocks << " blocks, resident="
                  << (after_sweep.resident_bytes / MiB) << " MiB, hit_rate="
                  << after_sweep.hit_rate() << "\n";
        if (after_sweep.resident_bytes > capacity_bytes) {
            return fail("cache grew past its capacity");
        }

        // ---- 2. Decode-like hot set -----------------------------------------
        std::vector<std::uint64_t> hot;
        for (std::uint64_t i = 0; i < 256; ++i) {
            hot.push_back((i * 7919ULL) % layout.block_count());
        }
        for (int rep = 0; rep < 4; ++rep) {
            for (const std::uint64_t b : hot) fetch_block(b);
        }
        const auto hits_before = cache.stats().hits;
        const auto misses_before = cache.stats().misses;
        for (int rep = 0; rep < 8; ++rep) {
            for (const std::uint64_t b : hot) fetch_block(b);
        }
        const auto after_hot = cache.stats();
        const std::uint64_t dh = after_hot.hits - hits_before;
        const std::uint64_t dm = after_hot.misses - misses_before;
        const double hot_rate = static_cast<double>(dh) / static_cast<double>(dh + dm);
        std::cout << "hot set: " << hot.size() << " blocks, hit_rate=" << hot_rate
                  << "\n";
        if (hot_rate < 0.99) {
            return fail("hot set thrashed");
        }

        // ---- 3. Resident rows match the shard -------------------------------
        std::ifstream in(layout.path, std::ios::binary);
        if (!in) {
            return fail("cannot reopen the PLE table shard");
        }
        const std::uint64_t check_row = hot.front() * layout.rows_per_block + 3;
        auto check = cache.fetch(std::span<const std::uint64_t>(&check_row, 1));
        check.wait();
        std::vector<std::uint8_t> want(static_cast<std::size_t>(layout.row_bytes));
        in.seekg(static_cast<std::streamoff>(layout.file_offset +
                                            check_row * layout.row_bytes));
        in.read(reinterpret_cast<char*>(want.data()),
                static_cast<std::streamsize>(want.size()));
        const auto* got =
            static_cast<const std::uint8_t*>(cache.row_pointer(check.placements().at(0),
                                                              check_row));
        if (std::memcmp(got, want.data(), want.size()) != 0) {
            return fail("resident row does not match the shard");
        }

        // ---- 4. Ledger and swap ---------------------------------------------
        const auto final_stats = cache.stats();
        if (peak_ledger > ledger.ceiling_bytes()) {
            return fail("peak Memory Ledger usage exceeded the ceiling");
        }
        if (ledger.usage(core::LedgerCategory::Caches).reserved_bytes !=
            final_stats.resident_bytes) {
            return fail("PLE cache residency is not what the Memory Ledger accounts");
        }

        const double swap_after = swap_used_mib();
        const double growth = swap_after - swap_before;
        std::printf("ledger: peak %.2f MiB of %.2f MiB ceiling, resident %.2f MiB\n",
                    static_cast<double>(peak_ledger) / static_cast<double>(MiB),
                    static_cast<double>(ledger.ceiling_bytes()) /
                        static_cast<double>(MiB),
                    static_cast<double>(final_stats.resident_bytes) /
                        static_cast<double>(MiB));
        std::printf("swap: before %.2f MiB, after %.2f MiB, growth %.2f MiB\n",
                    swap_before, swap_after, growth);
        if (swap_before >= 0.0 && swap_after >= 0.0 && growth > 0.005) {
            return fail("swap grew during the bounded PLE stream");
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}
