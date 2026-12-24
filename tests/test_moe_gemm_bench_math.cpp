#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "moe_gemm_bench_math.hpp"

using namespace moe_bench;

TEST_SUITE("MoEGemmBenchMath") {
    TEST_CASE("pair_count multiplies tokens by top_k") {
        CHECK(pair_count(64, 8) == 512);
        CHECK(pair_count(512, 8) == 4096);
        CHECK(pair_count(0, 8) == 0);
        // 32-bit products must not wrap before the 64-bit result.
        CHECK(pair_count(1u << 20, 8) == (std::uint64_t(1) << 23));
    }

    TEST_CASE("expert_tile_count rounds pairs up to whole 128-row tiles") {
        CHECK(expert_tile_count(0, 128) == 0);
        CHECK(expert_tile_count(1, 128) == 1);
        CHECK(expert_tile_count(128, 128) == 1);
        CHECK(expert_tile_count(129, 128) == 2);
        CHECK(expert_tile_count(512, 128) == 4);
    }

    TEST_CASE("total_tile_count sums per-expert tiles") {
        CHECK(total_tile_count({}, 128) == 0);
        CHECK(total_tile_count({512, 512, 512, 512}, 128) == 16);
        // A ragged tail per expert costs a whole tile each.
        CHECK(total_tile_count({1, 1, 1, 1}, 128) == 4);
        CHECK(total_tile_count({256, 0, 129}, 128) == 2 + 0 + 2);
    }

    TEST_CASE("GEMM FLOPs use 2*M*N*K and gate+up counts two projections") {
        CHECK(gemm_flops(4, 8, 16) == 2.0 * 4 * 8 * 16);
        CHECK(gate_up_flops(100, 2048, 512) == 2.0 * (2.0 * 100 * 512 * 2048));
        CHECK(down_flops(100, 2048, 512) == 2.0 * 100 * 2048 * 512);
        // Gate+up and down have the same arithmetic cost for a square-ish pair.
        CHECK(gate_up_flops(100, 2048, 512) == 2.0 * down_flops(100, 2048, 512));
    }

    TEST_CASE("tflops converts FLOPs and milliseconds") {
        // 1 TFLOP in 1 s = 1 TFLOP/s.
        CHECK(tflops(1e12, 1000.0) == doctest::Approx(1.0));
        // 1 TFLOP in 0.5 s = 2 TFLOP/s.
        CHECK(tflops(1e12, 500.0) == doctest::Approx(2.0));
        CHECK(tflops(1e12, 0.0) == 0.0);
        CHECK(tflops(1e12, -1.0) == 0.0);
    }

    TEST_CASE("M=1 GEMV weight bytes and GB/s match gate+up and down footprints") {
        // Qwen3.6-35B-A3B IQ4_XS: 256/8, d_model=2048, d_ff=512.
        // 2048 / 256 = 8 blocks * 136 B = 1088 B per gate/up row.
        // 512 / 256 = 2 blocks * 136 B = 272 B per down row.
        const double gu = gate_up_weight_bytes(8, 512, 1088);
        const double dn = down_weight_bytes(8, 2048, 272);
        CHECK(gu == doctest::Approx(2.0 * 8 * 512 * 1088));
        CHECK(dn == doctest::Approx(8 * 2048 * 272));
        // Gate+up reads exactly 2x the weight bytes of down at the same quant.
        CHECK(gu == doctest::Approx(2.0 * dn));
        // 1e9 bytes in 100 ms = 10 GB/s; non-positive ms guards to 0.
        CHECK(gb_per_s(1e9, 100.0) == doctest::Approx(10.0));
        CHECK(gb_per_s(1e9, 0.0) == 0.0);
        CHECK(gb_per_s(1e9, -5.0) == 0.0);
    }

    TEST_CASE("median matches the dense harness convention") {
        CHECK(median({}) == 0.0);
        CHECK(median({7.0}) == 7.0);
        CHECK(median({3.0, 1.0, 2.0}) == 2.0);
        // Even count returns the upper middle sample, not the mean.
        CHECK(median({1.0, 2.0, 3.0, 4.0}) == 3.0);
    }

    TEST_CASE("relative_delta_pct is signed and guards a zero baseline") {
        CHECK(relative_delta_pct(100.0, 110.0) == doctest::Approx(10.0));
        CHECK(relative_delta_pct(100.0, 90.0) == doctest::Approx(-10.0));
        CHECK(relative_delta_pct(100.0, 100.0) == doctest::Approx(0.0));
        CHECK(relative_delta_pct(0.0, 10.0) == 0.0);
    }
}
