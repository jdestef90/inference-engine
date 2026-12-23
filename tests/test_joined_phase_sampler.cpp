#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/joined_phase_sampler.hpp>

#include <array>
#include <cstdint>

using namespace m1infer::core;

TEST_SUITE("JoinedPhaseSampler") {
    TEST_CASE("each phase owns two fixed sample indices") {
        CHECK(joined_phase_sample_index(JoinedPhase::Moe) == 0);
        CHECK(joined_phase_sample_index(JoinedPhase::Shared) == 2);
        CHECK(joined_phase_sample_index(JoinedPhase::Attn) == 4);
    }

    TEST_CASE("stage names stay inside the moe.L<n>.<stage> convention") {
        CHECK(joined_phase_stage_name(JoinedPhase::Moe, 7) == "moe.L7.joined_moe");
        CHECK(joined_phase_stage_name(JoinedPhase::Shared, 0) == "moe.L0.joined_shared");
        CHECK(joined_phase_stage_name(JoinedPhase::Attn, 40) == "moe.L40.joined_attn");
    }

    TEST_CASE("phase times convert ns deltas to ms and honour the sampled mask") {
        // Moe 1000 -> 3_001_000 ns (3 ms), Shared 4 ms, Attn 0.5 ms.
        const std::array<std::uint64_t, 6> stamps{
            1000u, 3'001'000u, 5'000'000u, 9'000'000u, 20'000'000u, 20'500'000u};
        const JoinedPhaseTimes all =
            joined_phase_times(stamps, 0b111u);
        CHECK(all.moe_ms == doctest::Approx(3.0));
        CHECK(all.shared_ms == doctest::Approx(4.0));
        CHECK(all.attn_ms == doctest::Approx(0.5));
        CHECK(all.total_ms() == doctest::Approx(7.5));

        // Only Moe and Attn were sampled.
        const JoinedPhaseTimes partial = joined_phase_times(stamps, 0b101u);
        CHECK(partial.moe_ms == doctest::Approx(3.0));
        CHECK(partial.shared_ms == doctest::Approx(0.0));
        CHECK(partial.attn_ms == doctest::Approx(0.5));
    }

    TEST_CASE("missing or non-monotonic samples are dropped, not underflowed") {
        const std::array<std::uint64_t, 6> stamps{
            5000u, 1000u, // end before start
            0u, 0u,      // never written
            7u, 9u};
        const JoinedPhaseTimes times = joined_phase_times(stamps, 0b111u);
        CHECK(times.moe_ms == doctest::Approx(0.0));
        CHECK(times.shared_ms == doctest::Approx(0.0));
        CHECK(times.attn_ms == doctest::Approx(2e-6));

        // A short timestamp array must not be read out of bounds.
        const std::array<std::uint64_t, 3> short_stamps{0u, 10u, 20u};
        CHECK(joined_phase_times(short_stamps, 0b111u).moe_ms == doctest::Approx(1e-5));
    }
}
