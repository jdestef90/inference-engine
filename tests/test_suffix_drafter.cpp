#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/suffix_drafter.hpp>

#include <chrono>
#include <cstdint>
#include <vector>

using m1infer::core::SuffixDrafter;
using m1infer::core::SuffixDrafterConfig;

namespace {

constexpr std::size_t kEightMiB = 8ULL * 1024ULL * 1024ULL;

} // namespace

TEST_CASE("SuffixDrafter stays strictly below 8 MiB host RAM on 16K-32K histories") {
    SuffixDrafterConfig cfg;
    SuffixDrafter drafter(cfg);

    const std::size_t initial_bytes = drafter.memory_bytes();
    CHECK(initial_bytes > 0);
    CHECK(initial_bytes < kEightMiB);

    // Feed 32K tokens (and beyond to exercise sliding-window wrap-around).
    for (std::uint32_t i = 0; i < 40000; ++i) {
        drafter.append(static_cast<std::int32_t>((i * 2654435761u) & 0xFFFFu));
    }
    CHECK(drafter.total_tokens() == 40000);
    CHECK(drafter.memory_bytes() == initial_bytes);
    CHECK(drafter.memory_bytes() < kEightMiB);
}

TEST_CASE("SuffixDrafter falls back to K=0 on unmatched sequences") {
    SuffixDrafter drafter;
    const std::vector<std::int32_t> unique_seq = {10, 20, 30, 40, 50, 60, 70, 80};
    drafter.append(unique_seq);

    const auto drafts = drafter.draft(4);
    CHECK(drafts.empty());

    // Even if we append a new unseen token, still K=0.
    drafter.append(999);
    CHECK(drafter.draft(4).empty());
}

TEST_CASE("SuffixDrafter prefers longest and most-recent suffix match for K=2..4 chains") {
    SuffixDrafterConfig cfg;
    cfg.min_n = 2;
    cfg.max_n = 5;
    cfg.max_k = 4;
    SuffixDrafter drafter(cfg);

    // Earlier shorter 2-gram match [10, 20] -> [100, 101, 102, 103]
    // Later longer 4-gram match [1, 2, 10, 20] -> [200, 201, 202, 203]
    const std::vector<std::int32_t> seq = {
        10, 20, 100, 101, 102, 103,
        77, 88,
        1, 2, 10, 20, 200, 201, 202, 203,
        99,
        1, 2, 10, 20,
    };
    drafter.append(seq);

    const auto drafts = drafter.draft(4);
    REQUIRE(drafts.size() == 4);
    CHECK(drafts[0] == 200);
    CHECK(drafts[1] == 201);
    CHECK(drafts[2] == 202);
    CHECK(drafts[3] == 203);

    // When two equal-length matches exist, prefer the most recent occurrence.
    const std::vector<std::int32_t> recency_seq = {
        5, 6, 7, 11, 12, 13,
        5, 6, 7, 21, 22, 23,
        5, 6, 7,
    };
    drafter.reset();
    drafter.append(recency_seq);
    const auto rec_drafts = drafter.draft(3);
    REQUIRE(rec_drafts.size() == 3);
    CHECK(rec_drafts[0] == 21);
    CHECK(rec_drafts[1] == 22);
    CHECK(rec_drafts[2] == 23);
}

TEST_CASE("SuffixDrafter achieves high acceptance on repeated code-edit sequences") {
    SuffixDrafter drafter;
    const std::vector<std::int32_t> code_block = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
        111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
        121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    };
    // Prompt contains the original block.
    drafter.append(code_block);

    // Simulate generating an edited copy starting with the first 2 tokens.
    drafter.append(code_block[0]);
    drafter.append(code_block[1]);

    std::size_t drafted = 0;
    std::size_t accepted = 0;
    std::size_t cursor = 2;
    std::int32_t draft_buf[4] = {};

    while (cursor < code_block.size()) {
        const std::size_t k = drafter.draft(4, draft_buf);
        drafted += k;
        std::size_t step_accept = 0;
        for (std::size_t i = 0; i < k && cursor + i < code_block.size(); ++i) {
            if (draft_buf[i] == code_block[cursor + i]) {
                ++step_accept;
            } else {
                break;
            }
        }
        accepted += step_accept;
        const std::size_t advance = std::min(step_accept + 1, code_block.size() - cursor);
        for (std::size_t i = 0; i < advance; ++i) {
            drafter.append(code_block[cursor + i]);
        }
        cursor += advance;
    }

    CHECK(drafted > 0);
    const double rate = static_cast<double>(accepted) / static_cast<double>(drafted);
    CHECK(rate >= 0.90);
}

TEST_CASE("SuffixDrafter average CPU lookup latency is under 0.05 ms on 32K history") {
    SuffixDrafter drafter;
    // Build a 32K-token pseudo-code history with repeated motifs.
    for (std::uint32_t i = 0; i < 32768; ++i) {
        const std::int32_t tok = (i % 64 < 16)
                                     ? static_cast<std::int32_t>(i % 64)
                                     : static_cast<std::int32_t>((i * 1103515245u + 12345u) & 0x7FFFu);
        drafter.append(tok);
    }

    constexpr int kIterations = 2000;
    std::int32_t out[4] = {};
    volatile std::size_t sink = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        sink += drafter.draft(4, out);
        drafter.append(static_cast<std::int32_t>(i % 16));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIterations);

    INFO("avg_lookup_ms=" << avg_ms << " memory_bytes=" << drafter.memory_bytes()
                          << " sink=" << sink);
    CHECK(avg_ms < 0.05);
}
