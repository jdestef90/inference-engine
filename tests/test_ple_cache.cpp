#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/weights/ple_table.hpp>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace m1infer::core;

constexpr std::uint64_t KiB = 1024;
// MemoryLedger's ceiling is expressed in GiB; 1/8192 GiB is exactly 128 KiB,
// tight enough to overflow with a handful of 16 KiB slots.
constexpr double kLedger128Kib = 1.0 / 8192.0;

// Unique per process so parallel test binaries in different worktrees never
// share a file (the known /tmp fixed-filename flake).
class TempTable {
public:
    TempTable(const char* tag, std::uint64_t rows, std::uint64_t row_bytes,
              std::uint64_t prefix_bytes = 0)
        : path_(std::filesystem::temp_directory_path() /
                ("m1infer_ple_cache_" + std::to_string(::getpid()) + "_" + tag + ".bin")),
          rows_(rows),
          row_bytes_(row_bytes),
          prefix_(prefix_bytes) {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        const std::vector<std::uint8_t> header(static_cast<std::size_t>(prefix_bytes), 0xEE);
        if (!header.empty()) {
            out.write(reinterpret_cast<const char*>(header.data()),
                      static_cast<std::streamsize>(header.size()));
        }
        std::vector<std::uint8_t> row(static_cast<std::size_t>(row_bytes));
        for (std::uint64_t r = 0; r < rows; ++r) {
            for (std::uint64_t i = 0; i < row_bytes; ++i) {
                row[static_cast<std::size_t>(i)] =
                    static_cast<std::uint8_t>((r * 131 + i * 37 + (r >> 8)) & 0xFF);
            }
            out.write(reinterpret_cast<const char*>(row.data()),
                      static_cast<std::streamsize>(row.size()));
        }
    }
    ~TempTable() { std::filesystem::remove(path_); }
    const std::filesystem::path& path() const { return path_; }
    std::uint64_t rows() const { return rows_; }
    std::uint64_t row_bytes() const { return row_bytes_; }
    std::vector<std::uint8_t> row(std::uint64_t r) const {
        std::vector<std::uint8_t> out(static_cast<std::size_t>(row_bytes_));
        std::ifstream in(path_, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(prefix_ + r * row_bytes_));
        in.read(reinterpret_cast<char*>(out.data()),
                static_cast<std::streamsize>(out.size()));
        return out;
    }

private:
    std::filesystem::path path_;
    std::uint64_t rows_;
    std::uint64_t row_bytes_;
    std::uint64_t prefix_;
};

PleTableLayout layout_for(const TempTable& table, std::uint32_t rows_per_block,
                          std::uint64_t file_offset = 0) {
    PleTableLayout layout;
    layout.path = table.path();
    layout.file_offset = file_offset;
    layout.row_bytes = table.row_bytes();
    layout.table_rows = table.rows();
    layout.rows_per_block = rows_per_block;
    return layout;
}

void check_row(const PleTableCache& cache, const PleBlockPlacement& p, std::uint64_t row,
               const TempTable& table) {
    const auto want = table.row(row);
    const auto* got = static_cast<const std::uint8_t*>(cache.row_pointer(p, row));
    REQUIRE(got != nullptr);
    CHECK(std::memcmp(got, want.data(), want.size()) == 0);
}

} // namespace

TEST_SUITE("PleTableLayout") {
    TEST_CASE("block geometry clamps the partial last block") {
        PleTableLayout layout;
        layout.row_bytes = 1000;
        layout.table_rows = 405;
        layout.rows_per_block = 16;
        CHECK(layout.block_count() == 26);
        CHECK(layout.slot_bytes() == page_align(16 * 1000));
        CHECK(layout.block_data_bytes(0) == 16 * 1000);
        CHECK(layout.block_data_bytes(25) == 5 * 1000);
        CHECK(layout.block_file_offset(3) == 3ULL * 16 * 1000);
    }

    TEST_CASE("the cache layout is built from the weights geometry fact") {
        m1infer::weights::PleTableGeometry geometry;
        geometry.path = "/tmp/ple-table.bin";
        geometry.file_offset = 4096;
        geometry.table_rows = 405;
        geometry.row_bytes = 1000;

        const auto layout = PleTableLayout::from_geometry(geometry, 16);
        CHECK(layout.path == geometry.path);
        CHECK(layout.file_offset == 4096);
        CHECK(layout.table_rows == 405);
        CHECK(layout.row_bytes == 1000);
        CHECK(layout.rows_per_block == 16);

        // The backing pool is capped to whole slots, never below one slot.
        const std::uint64_t slot = layout.slot_bytes();
        CHECK(layout.capacity_bytes(1ULL << 40) == layout.block_count() * slot);
        CHECK(layout.capacity_bytes(1) == slot);
    }
}

TEST_SUITE("PleTableCache") {
    TEST_CASE("resident rows match the file at a non-zero tensor offset") {
        const TempTable table("offset", 405, 1024, /*prefix_bytes=*/4096);
        constexpr std::uint64_t kTensorOffset = 4096;
        std::vector<std::uint8_t> backing(4 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16, kTensorOffset), backing.data(),
                            backing.size(), ledger, /*io_workers=*/2);

        const std::uint64_t rows[] = {0, 5, 16, 400, 404};
        auto fetch = cache.fetch(rows);
        fetch.wait();

        REQUIRE(fetch.placements().size() == 3); // blocks 0, 1 and 25 (deduped)
        CHECK(fetch.placements()[0].block == 0);
        CHECK(fetch.placements()[1].block == 1);
        CHECK(fetch.placements()[2].block == 25);
        for (const auto& p : fetch.placements()) {
            const std::uint64_t first = p.first_row;
            const std::uint64_t last =
                std::min<std::uint64_t>(first + 16, table.rows());
            for (std::uint64_t r = first; r < last; ++r) check_row(cache, p, r, table);
        }
        const auto st = cache.stats();
        CHECK(st.misses == 3);
        CHECK(st.hits == 0);
        CHECK(st.resident_bytes == 3 * 16384);
        CHECK(st.stream_jobs == 3);
        CHECK(st.stream_bytes == 2 * 16384 + 5 * 1024); // last block is partial
    }

    TEST_CASE("second fetch of the same rows is all hits") {
        const TempTable table("hits", 128, 1024);
        std::vector<std::uint8_t> backing(4 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        const std::uint64_t rows[] = {0, 17, 33};
        auto first = cache.fetch(rows);
        first.wait();
        const auto after_first = cache.stats();
        REQUIRE(after_first.misses == 3);

        auto second = cache.fetch(rows);
        second.wait();
        const auto st = cache.stats();
        CHECK(st.hits - after_first.hits == 3);
        CHECK(st.misses == after_first.misses);
        CHECK(st.resident_bytes == after_first.resident_bytes);
    }

    TEST_CASE("a sequential scan does not evict hot promoted blocks") {
        const TempTable table("scan", 512 * 16, 1024);
        std::vector<std::uint8_t> backing(8 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        // Promote blocks 0..3 (three touches each -> protected segment).
        for (int rep = 0; rep < 3; ++rep) {
            for (std::uint64_t b = 0; b < 4; ++b) {
                const std::uint64_t row = b * 16;
                auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
                f.wait();
            }
        }
        CHECK(cache.resident_bytes() == 4 * 16384);

        // One-hit-wonder sequential sweep far larger than the cache.
        for (std::uint64_t b = 100; b < 400; ++b) {
            const std::uint64_t row = b * 16;
            auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
            f.wait();
        }
        CHECK(cache.resident_bytes() == cache.capacity_bytes());

        const auto before = cache.stats();
        for (std::uint64_t b = 0; b < 4; ++b) {
            const std::uint64_t row = b * 16;
            auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
            f.wait();
        }
        const auto after = cache.stats();
        CHECK(after.hits - before.hits == 4);
        CHECK(after.misses == before.misses);
    }

    TEST_CASE("ledger accounts resident slots and never exceeds the ceiling") {
        const TempTable table("ledger", 256 * 16, 1024);
        std::vector<std::uint8_t> backing(16 * 16384, 0);
        MemoryLedger ledger(kLedger128Kib); // 128 KiB ceiling
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        std::uint64_t peak = 0;
        for (std::uint64_t b = 0; b < 8; ++b) {
            const std::uint64_t row = b * 16;
            auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
            f.wait();
            peak = std::max(peak, ledger.reserved_bytes());
            CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes ==
                  cache.resident_bytes());
            CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());
        }
        // The pool is larger than the ledger share: the next admission is
        // refused cleanly instead of paging past the ceiling.
        const std::uint64_t ninth = 8 * 16;
        CHECK_THROWS_AS(cache.fetch(std::span<const std::uint64_t>(&ninth, 1)),
                        std::bad_alloc);
        CHECK(ledger.reserved_bytes() == ledger.ceiling_bytes());
        CHECK(cache.resident_bytes() == 8 * 16384);

        // Releasing a slot (memory-pressure trim) lets streaming continue.
        (void)cache.trim(16384);
        auto retry = cache.fetch(std::span<const std::uint64_t>(&ninth, 1));
        retry.wait();
        CHECK(peak == 128 * KiB); // capped by the ceiling, not the 256 KiB pool
        CHECK(cache.resident_bytes() == 8 * 16384);
    }

    TEST_CASE("ledger refusal surfaces as bad_alloc and leaks nothing") {
        const TempTable table("refuse", 64 * 16, 1024);
        std::vector<std::uint8_t> backing(4 * 16384, 0);
        MemoryLedger ledger(kLedger128Kib);
        const std::uint64_t eaten = 120 * KiB;
        ledger.reserve(eaten, LedgerCategory::Weights);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        const std::uint64_t row = 0;
        CHECK_THROWS_AS(cache.fetch(std::span<const std::uint64_t>(&row, 1)),
                        std::bad_alloc);
        CHECK(ledger.reserved_bytes() == page_align(eaten));
        CHECK(cache.resident_bytes() == 0);

        ledger.release(eaten, LedgerCategory::Weights);
        auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
        f.wait();
        CHECK(cache.resident_bytes() == 16384);
    }

    TEST_CASE("completion callback fires from the I/O worker without a CPU wait") {
        const TempTable table("callback", 64 * 16, 1024);
        std::vector<std::uint8_t> backing(2 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        const std::uint64_t row = 32;
        auto fetch = cache.fetch(std::span<const std::uint64_t>(&row, 1));
        std::atomic<int> fired{0};
        fetch.set_on_complete([&]() { fired.fetch_add(1); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (fired.load() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE(fired.load() == 1);
        // The callback runs after the worker's pread: the row is readable.
        check_row(cache, fetch.placements().at(0), row, table);
        fetch.wait(); // CPU sync point before the next fetch

        // Already-resident fetch has no I/O; a late callback still fires once.
        auto hit = cache.fetch(std::span<const std::uint64_t>(&row, 1));
        std::atomic<int> late{0};
        hit.set_on_complete([&]() { late.fetch_add(1); });
        CHECK(late.load() == 1);
        hit.wait();
    }

    TEST_CASE("trim and clear release ledger reservations") {
        const TempTable table("trim", 64 * 16, 1024);
        std::vector<std::uint8_t> backing(8 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);
        for (std::uint64_t b = 0; b < 8; ++b) {
            const std::uint64_t row = b * 16;
            auto f = cache.fetch(std::span<const std::uint64_t>(&row, 1));
            f.wait();
        }
        REQUIRE(ledger.usage(LedgerCategory::Caches).reserved_bytes == 8 * 16384);
        const std::uint64_t evicted = cache.trim(3 * 16384);
        CHECK(evicted >= 3 * 16384);
        CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes ==
              8 * 16384 - evicted);
        cache.clear();
        CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes == 0);
        CHECK(cache.resident_bytes() == 0);
    }

    TEST_CASE("PLE prefill staging buffer is reused, ledger-tracked, and leak-free (#369)") {
        MemoryLedger ledger(1.0);
        {
            PlePrefillStagingBuffer staging(&ledger);
            CHECK(staging.ledger_reserved_bytes() == 0u);
            CHECK(staging.capacity_tokens() == 0u);
            CHECK(staging.allocations() == 0u);

            // First ensure allocates exactly once per buffer (values + rows).
            const auto values = staging.ensure_values(4, 8);
            REQUIRE(values.size() == 32u);
            const auto rows = staging.ensure_rows(4, 4);
            REQUIRE(rows.size() == 16u);
            const std::uint64_t want_4 =
                page_align(4u * 8u * sizeof(std::uint16_t)) +
                page_align(4u * 4u * sizeof(std::uint64_t));
            CHECK(staging.ledger_reserved_bytes() == want_4);
            CHECK(ledger.usage(LedgerCategory::Scratch).reserved_bytes == want_4);
            CHECK(staging.allocations() == 2u);
            CHECK(staging.capacity_tokens() == 4u);
            CHECK(staging.ple_dim() == 8u);
            CHECK(staging.ple_heads() == 4u);

            // Re-ensuring at or below capacity reuses the same storage: this is
            // the zero-per-token-allocation guarantee across chunks.
            const std::uint16_t* values_ptr = staging.values().data();
            const std::uint64_t* rows_ptr = staging.rows().data();
            (void)staging.ensure_values(4, 8);
            (void)staging.ensure_values(2, 8);
            (void)staging.ensure_rows(4, 4);
            (void)staging.ensure_rows(1, 4);
            CHECK(staging.values().data() == values_ptr);
            CHECK(staging.rows().data() == rows_ptr);
            CHECK(staging.allocations() == 2u);
            CHECK(staging.ledger_reserved_bytes() == want_4);

            // Growing reallocates once per buffer and rebalances the ledger
            // (the old reservation is released, not leaked).
            (void)staging.ensure_values(64, 8);
            (void)staging.ensure_rows(64, 4);
            const std::uint64_t want_64 =
                page_align(64u * 8u * sizeof(std::uint16_t)) +
                page_align(64u * 4u * sizeof(std::uint64_t));
            CHECK(staging.allocations() == 4u);
            CHECK(staging.ledger_reserved_bytes() == want_64);
            CHECK(ledger.usage(LedgerCategory::Scratch).reserved_bytes == want_64);
            CHECK(staging.capacity_tokens() == 64u);

            // Disjoint per-token rows can be written from many threads at once
            // (the parallel gather path) and read back exactly.
            constexpr std::uint32_t kThreads = 8;
            constexpr std::uint32_t kDim = 8;
            std::vector<std::thread> writers;
            for (std::uint32_t w = 0; w < kThreads; ++w) {
                writers.emplace_back([&staging, w, kDim]() {
                    for (std::uint32_t t = w; t < 64; t += kThreads) {
                        auto row = staging.row(t);
                        REQUIRE(row.size() == kDim);
                        for (std::uint32_t i = 0; i < kDim; ++i) {
                            row[i] = static_cast<std::uint16_t>(t * 31u + i);
                        }
                    }
                });
            }
            for (auto& th : writers) th.join();
            for (std::uint32_t t = 0; t < 64; ++t) {
                const auto row = staging.row(t);
                for (std::uint32_t i = 0; i < kDim; ++i) {
                    CHECK(row[i] == static_cast<std::uint16_t>(t * 31u + i));
                }
            }
            CHECK_THROWS_AS(staging.row(64), std::out_of_range);

            // Release is idempotent and returns every byte to the ledger.
            staging.release();
            CHECK(staging.ledger_reserved_bytes() == 0u);
            CHECK(ledger.usage(LedgerCategory::Scratch).reserved_bytes == 0u);
            staging.release();
            CHECK(ledger.reserved_bytes() == 0u);
        }
        // Destruction without an explicit release also leaks nothing.
        CHECK(ledger.reserved_bytes() == 0u);
        {
            PlePrefillStagingBuffer staging(&ledger);
            (void)staging.ensure_values(16, 8);
            (void)staging.ensure_rows(16, 4);
            CHECK(ledger.reserved_bytes() > 0u);
        }
        CHECK(ledger.reserved_bytes() == 0u);

        // A null ledger still provides the reused storage, unaccounted.
        PlePrefillStagingBuffer unaccounted(nullptr);
        CHECK(unaccounted.ensure_values(4, 8).size() == 32u);
        CHECK(unaccounted.ledger_reserved_bytes() == 0u);
        unaccounted.release();
        CHECK(unaccounted.capacity_tokens() == 0u);
    }

    TEST_CASE("rejects rows past the table and overlapping fetches") {
        const TempTable table("reject", 64 * 16, 1024);
        std::vector<std::uint8_t> backing(2 * 16384, 0);
        MemoryLedger ledger(1.0);
        PleTableCache cache(layout_for(table, 16), backing.data(), backing.size(), ledger);

        const std::uint64_t bad = table.rows();
        CHECK_THROWS_AS(cache.fetch(std::span<const std::uint64_t>(&bad, 1)),
                        std::out_of_range);

        const std::uint64_t row = 0;
        auto inflight = cache.fetch(std::span<const std::uint64_t>(&row, 1));
        CHECK_THROWS_AS(cache.fetch(std::span<const std::uint64_t>(&row, 1)),
                        std::logic_error);
        inflight.wait();
        auto again = cache.fetch(std::span<const std::uint64_t>(&row, 1));
        again.wait();
    }
}
