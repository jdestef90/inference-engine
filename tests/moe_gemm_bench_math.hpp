#pragma once

// Pure harness math for the MoE gather-GEMM isolation microbenchmark (#220).
// Kept header-only and Metal-free so it can be unit-tested without a GPU
// (tests/test_moe_gemm_bench_math.cpp) and shared with the on-device bench in
// tests/test_moe_kernels.cpp.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace moe_bench {

// Routed (token, k) pairs: every token selects top_k experts.
inline std::uint64_t pair_count(std::uint32_t tokens, std::uint32_t top_k) {
    return static_cast<std::uint64_t>(tokens) * top_k;
}

// Gather-GEMM tiles the bin stage emits for one expert's routed pairs. Each
// tile covers at most tile_rows (MOE_GEMM_BM) pairs.
inline std::uint32_t expert_tile_count(std::uint32_t pairs, std::uint32_t tile_rows) {
    return (pairs + tile_rows - 1u) / tile_rows;
}

// Total gather-GEMM tiles across every expert.
inline std::uint32_t total_tile_count(const std::vector<std::uint32_t>& per_expert_pairs,
                                     std::uint32_t tile_rows) {
    std::uint32_t total = 0;
    for (const std::uint32_t pairs : per_expert_pairs) {
        total += expert_tile_count(pairs, tile_rows);
    }
    return total;
}

// Dense-projection FLOPs for one GEMM: C[M,N] = A[M,K] * W[N,K]^T.
inline double gemm_flops(std::uint64_t rows, std::uint64_t n, std::uint64_t k) {
    return 2.0 * static_cast<double>(rows) * static_cast<double>(n) *
           static_cast<double>(k);
}

// Gate and up are two GEMMs over the same gathered rows (d_ff x d_model each).
inline double gate_up_flops(std::uint64_t pairs, std::uint64_t d_model,
                            std::uint64_t d_ff) {
    return 2.0 * gemm_flops(pairs, d_ff, d_model);
}

// Down is one GEMM (d_model x d_ff).
inline double down_flops(std::uint64_t pairs, std::uint64_t d_model,
                         std::uint64_t d_ff) {
    return gemm_flops(pairs, d_model, d_ff);
}

// Effective throughput of `flops` in `ms` milliseconds.
inline double tflops(double flops, double ms) {
    if (ms <= 0.0) return 0.0;
    return flops / (ms * 1e-3) / 1e12;
}

// Weight bytes read by moe_gate_up_gemv for one M=1 token: gate + up matrices
// across all `top_k` active experts.
inline double gate_up_weight_bytes(std::uint32_t top_k, std::uint32_t d_ff_exp,
                                   std::size_t row_bytes_k) {
    return 2.0 * static_cast<double>(top_k) * static_cast<double>(d_ff_exp) *
           static_cast<double>(row_bytes_k);
}

// Weight bytes read by moe_down_reduce_gemv for one M=1 token: down matrix
// across all `top_k` active experts.
inline double down_weight_bytes(std::uint32_t top_k, std::uint32_t d_model,
                                std::size_t row_bytes_ff) {
    return static_cast<double>(top_k) * static_cast<double>(d_model) *
           static_cast<double>(row_bytes_ff);
}

// Effective memory bandwidth in decimal GB/s for `bytes` transferred in `ms`.
inline double gb_per_s(double bytes, double ms) {
    if (ms <= 0.0) return 0.0;
    return (bytes / (ms * 1e-3)) / 1e9;
}

// Median of the samples, matching the dense GEMM harness (median_of): an even
// count returns the upper of the two middle samples. Empty -> 0.
inline double median(std::vector<double> samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Signed relative change of `variant` against `baseline`, in percent. Positive
// means the variant is faster (higher throughput).
inline double relative_delta_pct(double baseline, double variant) {
    if (baseline <= 0.0) return 0.0;
    return (variant - baseline) / baseline * 100.0;
}

} // namespace moe_bench
