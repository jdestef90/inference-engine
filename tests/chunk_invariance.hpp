#pragma once
// Shared Tier-1 chunk-invariance checks (#108): the same prompt evaluated at
// a small and a large prefill chunk size must produce the same answer. The
// metric is the one the chunk-parity report used: cosine distance of the
// final logits plus identical greedy tokens.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace m1infer::test {

// Acceptance from #108: chunk=1 and chunk=2,048 logits agree within 1e-5.
inline constexpr double kChunkInvarianceCosineTolerance = 1e-5;

// Hybrid-MoE (#180): the GDN state carry is not bit-identical across chunk
// boundaries -- chunk=1 runs the single-token recurrence while a multi-token
// chunk runs the WY matrix-form scan, and #108 already accepts ~1e-3 state
// difference. A near-tied MoE router amplifies that into logits difference, so
// the hybrid-MoE bound is looser than the dense one. Measured on Qwen3.6-35B-A3B
// (chunk 1 vs 256, 64-token prompt): cosine 0.9998935, distance 1.1e-4. A
// router flip at a crafted near-tie costs ~1e-2, an order of magnitude above
// this bound, so a real routing regression still fails it.
inline constexpr double kHybridMoeChunkInvarianceCosineTolerance = 2e-4;

inline double cosine_similarity(const std::vector<float>& a,
                                const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

inline std::int32_t argmax_of(const std::vector<float>& v) {
    return static_cast<std::int32_t>(
        std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

inline double max_abs_diff(const std::vector<float>& a,
                           const std::vector<float>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return m;
}

// Asserts the final logits from the same prompt at chunk=1 and chunk=2048
// agree within the #108 acceptance and pick the same greedy token.
inline void check_logits_chunk_invariant(const std::vector<float>& chunk1,
                                         const std::vector<float>& chunk2048,
                                         const char* label) {
    REQUIRE(chunk1.size() == chunk2048.size());
    const double cos = cosine_similarity(chunk1, chunk2048);
    INFO(label << ": cosine=" << cos << " cosine_distance=" << (1.0 - cos)
               << " max_abs_diff=" << max_abs_diff(chunk1, chunk2048));
    CHECK(1.0 - cos <= kChunkInvarianceCosineTolerance);
    CHECK(argmax_of(chunk1) == argmax_of(chunk2048));
}

} // namespace m1infer::test
