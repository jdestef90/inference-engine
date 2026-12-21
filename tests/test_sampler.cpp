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

TEST_CASE("top_k_candidates orders by logit then token id and truncates") {
    const std::vector<float> logits = {1.0f, 3.5f, 3.5f, -2.0f, 0.5f};
    const auto cands = m1infer::core::top_k_candidates(logits, 3);
    REQUIRE(cands.size() == 3);
    CHECK(cands[0].token_id == 1); // 3.5, smaller token id wins the tie
    CHECK(cands[1].token_id == 2); // 3.5
    CHECK(cands[2].token_id == 0); // 1.0
    CHECK(cands[0].logit == 3.5f);

    // k larger than the vocabulary keeps every candidate.
    CHECK(m1infer::core::top_k_candidates(logits, 99).size() == logits.size());
}

TEST_CASE("sample_logits matches an explicit top-k conversion") {
    std::vector<float> logits(512);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>((i * 37) % 101) - 50.0f;
    }
    SamplingParams params;
    params.temperature = 0.8f;
    params.top_k = 16;
    params.top_p = 0.9f;

    std::mt19937_64 rng_explicit(7);
    const auto cands = m1infer::core::top_k_candidates(logits);
    const auto expected = Sampler::sample(cands, params, {}, rng_explicit);

    std::mt19937_64 rng_helper(7);
    const auto actual = m1infer::core::sample_logits(logits, params, {}, rng_helper);
    CHECK(actual.token_id == expected.token_id);
    CHECK(actual.is_stop == expected.is_stop);
}
