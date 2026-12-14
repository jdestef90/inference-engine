#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/sampler.hpp>

#include <array>
#include <random>
#include <vector>

using m1infer::core::Sampler;
using m1infer::core::SamplingParams;
using m1infer::metal::TopKCandidate;

TEST_CASE("Sampler deterministic greedy argmax at temperature 0") {
    std::vector<TopKCandidate> cands = {
        {2.5f, 42},
        {3.5f, 17},
        {3.5f, 9},
        {1.0f, 100},
    };
    SamplingParams params;
    params.temperature = 0.0f;

    std::mt19937_64 rng1(123);
    std::mt19937_64 rng2(999);
    auto r1 = Sampler::sample(cands, params, {}, rng1);
    auto r2 = Sampler::sample(cands, params, {}, rng2);

    // Highest logit is 3.5; tie broken by smaller token_id (9 < 17).
    CHECK(r1.token_id == 9);
    CHECK(r2.token_id == 9);
    CHECK_FALSE(r1.is_stop);
}

TEST_CASE("Sampler stop token detection") {
    std::vector<TopKCandidate> cands = {
        {10.0f, 248046},
        {1.0f, 5},
    };
    SamplingParams params;
    params.temperature = 0.0f;
    params.stop_tokens = {248046, 248044};

    std::mt19937_64 rng(0);
    auto r = Sampler::sample(cands, params, {}, rng);
    CHECK(r.token_id == 248046);
    CHECK(r.is_stop);
}

TEST_CASE("Sampler repetition, presence, and frequency penalties") {
    std::vector<TopKCandidate> cands = {
        {5.0f, 10},
        {4.5f, 20},
    };
    std::vector<std::int32_t> recent = {10, 10, 10};
    std::mt19937_64 rng(42);

    SUBCASE("repeat_penalty demotes repeated positive logit") {
        SamplingParams params;
        params.temperature = 0.0f;
        params.repeat_penalty = 1.5f; // 5.0 / 1.5 = 3.33 < 4.5
        auto r = Sampler::sample(cands, params, recent, rng);
        CHECK(r.token_id == 20);
    }

    SUBCASE("presence_penalty and frequency_penalty") {
        SamplingParams params;
        params.temperature = 0.0f;
        params.presence_penalty = 0.3f;
        params.frequency_penalty = 0.2f; // 5.0 - 0.3 - 3*0.2 = 4.1 < 4.5
        auto r = Sampler::sample(cands, params, recent, rng);
        CHECK(r.token_id == 20);
    }
}

TEST_CASE("Sampler top_k, top_p, and min_p filtering") {
    std::vector<TopKCandidate> cands = {
        {10.0f, 1},
        {9.0f, 2},
        {0.0f, 3},
        {-5.0f, 4},
    };

    SUBCASE("top_k = 1 forces top token even with high temperature") {
        SamplingParams params;
        params.temperature = 1.5f;
        params.top_k = 1;
        for (std::uint64_t seed = 0; seed < 10; ++seed) {
            std::mt19937_64 rng(seed);
            auto r = Sampler::sample(cands, params, {}, rng);
            CHECK(r.token_id == 1);
        }
    }

    SUBCASE("min_p = 0.5 eliminates tokens below 0.5 * p_max") {
        // With temp=1.0: exp(10) vs exp(9) => ratio exp(-1)=0.3678 < 0.5, so only token 1 survives!
        SamplingParams params;
        params.temperature = 1.0f;
        params.min_p = 0.5f;
        for (std::uint64_t seed = 0; seed < 10; ++seed) {
            std::mt19937_64 rng(seed);
            auto r = Sampler::sample(cands, params, {}, rng);
            CHECK(r.token_id == 1);
        }
    }

    SUBCASE("top_p = 0.5 keeps only nucleus token 1 (prob ~0.731 > 0.5)") {
        SamplingParams params;
        params.temperature = 1.0f;
        params.top_p = 0.5f;
        for (std::uint64_t seed = 0; seed < 10; ++seed) {
            std::mt19937_64 rng(seed);
            auto r = Sampler::sample(cands, params, {}, rng);
            CHECK(r.token_id == 1);
        }
    }
}
