// Memory Ledger seam tests (ticket #16, ADR-0006).
//
// Verifies the ledger's public accounting behavior: ceiling enforcement,
// page alignment, per-category tracking, and release semantics.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>

#include <stdexcept>
#include <thread>
#include <vector>

using namespace m1infer::core;

TEST_CASE("default ceiling is 13.5 GiB") {
    MemoryLedger ledger;
    CHECK(ledger.ceiling_gib() == doctest::Approx(13.5));
    CHECK(ledger.ceiling_bytes() == 13.5 * MemoryLedger::kBytesPerGiB);
}

TEST_CASE("ceiling is overridable up to 14.0 GiB") {
    MemoryLedger ledger(14.0);
    CHECK(ledger.ceiling_gib() == doctest::Approx(14.0));
    CHECK(ledger.ceiling_bytes() == 14.0 * MemoryLedger::kBytesPerGiB);
}

TEST_CASE("validated_ceiling_gib rejects values above 14.0 or non-positive") {
    CHECK(MemoryLedger::validated_ceiling_gib(13.5) == doctest::Approx(13.5));
    CHECK(MemoryLedger::validated_ceiling_gib(14.0) == doctest::Approx(14.0));
    CHECK_THROWS_AS(MemoryLedger::validated_ceiling_gib(14.1), std::invalid_argument);
    CHECK_THROWS_AS(MemoryLedger::validated_ceiling_gib(0), std::invalid_argument);
    CHECK_THROWS_AS(MemoryLedger::validated_ceiling_gib(-1.0), std::invalid_argument);
}

TEST_CASE("constructor rejects ceilings above 14.0 GiB") {
    CHECK_THROWS_AS(MemoryLedger(14.5), std::invalid_argument);
    CHECK_NOTHROW(MemoryLedger(13.5));
    CHECK_NOTHROW(MemoryLedger(14.0));
}

TEST_CASE("reserve tracks bytes and counts per category") {
    MemoryLedger ledger;
    const auto reserved = ledger.reserve(1024 * 1024, LedgerCategory::Weights);
    CHECK(reserved == page_align(1024 * 1024));
    CHECK(ledger.reserved_bytes() == reserved);
    CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == reserved);
    CHECK(ledger.usage(LedgerCategory::Weights).reservation_count == 1);
    CHECK(ledger.available_bytes() == ledger.ceiling_bytes() - reserved);
}

TEST_CASE("reserve page-aligns small allocations") {
    MemoryLedger ledger;
    CHECK(ledger.reserve(1, LedgerCategory::Scratch) == kPageSize);
    CHECK(ledger.reserve(kPageSize, LedgerCategory::Scratch) == kPageSize);
    CHECK(ledger.reserve(kPageSize + 1, LedgerCategory::Scratch) == 2 * kPageSize);
}

TEST_CASE("reserve rejects allocations exceeding the ceiling") {
    MemoryLedger ledger(1.0); // 1 GiB ceiling for a fast test
    const std::uint64_t one_gib = MemoryLedger::kBytesPerGiB;
    CHECK_NOTHROW(ledger.reserve(one_gib - kPageSize, LedgerCategory::Weights));
    CHECK_THROWS_AS(ledger.reserve(kPageSize * 2, LedgerCategory::Weights), std::bad_alloc);
    // Failed reservation must not mutate accounting.
    CHECK(ledger.reserved_bytes() == one_gib - kPageSize);
}

TEST_CASE("release returns bytes to the category and total") {
    MemoryLedger ledger;
    const auto a = ledger.reserve(3 * kPageSize, LedgerCategory::PrefixState);
    const auto b = ledger.reserve(2 * kPageSize, LedgerCategory::Caches);
    CHECK(ledger.reserved_bytes() == a + b);

    ledger.release(a, LedgerCategory::PrefixState);
    CHECK(ledger.reserved_bytes() == b);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    CHECK(ledger.usage(LedgerCategory::PrefixState).reservation_count == 0);

    ledger.release(b, LedgerCategory::Caches);
    CHECK(ledger.reserved_bytes() == 0);
    CHECK(ledger.available_bytes() == ledger.ceiling_bytes());
}

TEST_CASE("release of an untracked reservation throws") {
    MemoryLedger ledger;
    ledger.reserve(kPageSize, LedgerCategory::Weights);
    CHECK_THROWS_AS(ledger.release(kPageSize, LedgerCategory::Caches), std::out_of_range);
    CHECK_THROWS_AS(ledger.release(2 * kPageSize, LedgerCategory::Weights), std::out_of_range);
}

TEST_CASE("categories reports all four tracked categories") {
    MemoryLedger ledger;
    const auto cats = ledger.categories();
    REQUIRE(cats.size() == 4);
    CHECK(cats[0] == LedgerCategory::Weights);
    CHECK(cats[1] == LedgerCategory::Caches);
    CHECK(cats[2] == LedgerCategory::Scratch);
    CHECK(cats[3] == LedgerCategory::PrefixState);
}

TEST_CASE("to_string maps categories to ledger vocabulary") {
    CHECK(to_string(LedgerCategory::Weights) == "weights");
    CHECK(to_string(LedgerCategory::Caches) == "caches");
    CHECK(to_string(LedgerCategory::Scratch) == "scratch");
    CHECK(to_string(LedgerCategory::PrefixState) == "prefix_state");
}

TEST_CASE("compute_effective_max_context_tokens clamps to min(model_arch_max, ledger_prefix_capacity)") {
    // 1.75 GiB cap with 2 MiB per 256-token KV page -> 896 pages -> 229,376 tokens.
    const std::uint64_t cap_1_75_gib = (175ULL << 30) / 100ULL;
    const std::uint64_t bytes_per_page = 2ULL * 1024ULL * 1024ULL;
    CHECK(compute_effective_max_context_tokens(262144, cap_1_75_gib, bytes_per_page, 256) ==
          229376);
    // When model_arch_max is smaller than ledger capacity, model_arch_max wins.
    CHECK(compute_effective_max_context_tokens(131072, cap_1_75_gib, bytes_per_page, 256) ==
          131072);
    // When RAM-Resident remaining budget only fits 4 pages -> 1024 tokens.
    CHECK(compute_effective_max_context_tokens(262144, 4ULL * bytes_per_page + 1024,
                                               bytes_per_page, 256) == 1024);
}

TEST_CASE("MemoryLedger proactive soft ceiling clamps and persists (#336)") {
    const auto tmp = std::filesystem::temp_directory_path() / "m1infer_test_headroom_margin.txt";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    {
        MemoryLedger ledger(13.5);
        CHECK(ledger.soft_ceiling_bytes() == ledger.ceiling_bytes());
        CHECK_FALSE(ledger.exceeds_soft_ceiling());

        // Cannot override --max-memory-gib upward.
        ledger.set_soft_ceiling_bytes(20ULL * MemoryLedger::kBytesPerGiB);
        CHECK(ledger.soft_ceiling_bytes() == ledger.ceiling_bytes());

        // Cannot collapse below minimum usable floor (2 GiB).
        ledger.record_host_headroom_margin(100ULL * MemoryLedger::kBytesPerGiB);
        CHECK(ledger.soft_ceiling_bytes() == MemoryLedger::kMinSoftCeilingBytes);

        // Reset and record a normal margin (1.5 GiB).
        ledger.reset_soft_ceiling();
        const std::uint64_t margin = (1536ULL) * 1024ULL * 1024ULL;
        ledger.record_host_headroom_margin(margin);
        CHECK(ledger.observed_headroom_margin_bytes() == page_align(margin));
        CHECK(ledger.soft_ceiling_bytes() == ledger.ceiling_bytes() - page_align(margin));

        // Exceeds soft ceiling detection.
        const auto r = ledger.reserve(ledger.soft_ceiling_bytes() + kPageSize,
                                      LedgerCategory::Caches);
        CHECK(ledger.exceeds_soft_ceiling());
        CHECK(ledger.soft_overage_bytes() == kPageSize);
        ledger.release(r, LedgerCategory::Caches);
        CHECK(ledger.reserved_bytes() == 0);

        CHECK(ledger.save_headroom_margin(tmp));
    }

    // Reload across restart into a smaller ceiling: stays clamped.
    {
        MemoryLedger smaller(10.0);
        CHECK(smaller.load_headroom_margin(tmp));
        const std::uint64_t margin = page_align(1536ULL * 1024ULL * 1024ULL);
        CHECK(smaller.soft_ceiling_bytes() == smaller.ceiling_bytes() - margin);
        CHECK(smaller.soft_ceiling_bytes() <= smaller.ceiling_bytes());
        CHECK(smaller.reserved_bytes() == 0);
    }

    std::filesystem::remove(tmp, ec);
}

TEST_CASE("MemoryLedger reserve and release are thread-safe under concurrent Caches contention") {
    MemoryLedger ledger(2.0);
    constexpr int kThreads = 4;
    constexpr int kIters = 2000;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&ledger, t]() {
            const std::uint64_t sz = (t % 2 == 0) ? 16384ULL : 65536ULL;
            for (int i = 0; i < kIters; ++i) {
                const auto reserved = ledger.reserve(sz, LedgerCategory::Caches);
                ledger.release(reserved, LedgerCategory::Caches);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    CHECK(ledger.reserved_bytes() == 0);
    CHECK(ledger.usage(LedgerCategory::Caches).reserved_bytes == 0);
    CHECK(ledger.usage(LedgerCategory::Caches).reservation_count == 0);
}