#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "bench_driver.hpp"

#include <optional>
#include <span>
#include <vector>

using m1infer::cli::BenchDriver;
using m1infer::cli::BenchSampler;
using m1infer::core::SampleResult;
using m1infer::core::SamplingParams;

namespace {

auto fixed_first(std::int32_t token) {
    return [token](std::span<const std::int32_t>) -> std::optional<SampleResult> {
        return SampleResult{token, false};
    };
}

} // namespace

TEST_CASE("BenchDriver runs the shared decode loop through family policy") {
    SamplingParams params;
    params.temperature = 0.0f;
    BenchDriver driver(params, 42, 4);

    int pad_calls = 0;
    int next_calls = 0;
    std::vector<std::uint32_t> positions;
    const auto out = driver.decode(
        std::vector<std::int32_t>{10, 11}, fixed_first(20),
        [&](std::int32_t, std::uint32_t pos, std::span<const std::int32_t>) {
            positions.push_back(pos);
            return SampleResult{static_cast<std::int32_t>(30 + ++next_calls), false};
        },
        [&] { ++pad_calls; });

    CHECK(out.generated == std::vector<std::int32_t>{20, 31, 32, 33});
    CHECK(next_calls == 3);
    CHECK(pad_calls == 1);
    // The decode position continues from the prompt length.
    CHECK(positions == std::vector<std::uint32_t>{2, 3, 4});
}

TEST_CASE("BenchDriver respects stop tokens and is_stop") {
    SUBCASE("a generated stop token ends the loop") {
        SamplingParams params;
        params.temperature = 0.0f;
        params.stop_tokens = {99};
        BenchDriver driver(params, 0, 10);
        int next_calls = 0;
        const auto out = driver.decode(
            std::vector<std::int32_t>{1}, fixed_first(5),
            [&](std::int32_t, std::uint32_t, std::span<const std::int32_t>) {
                ++next_calls;
                return SampleResult{99, false};
            },
            [] {});
        CHECK(out.generated == std::vector<std::int32_t>{5, 99});
        CHECK(next_calls == 1);
    }

    SUBCASE("is_stop on a sampled token ends the loop") {
        SamplingParams params;
        params.temperature = 0.0f;
        BenchDriver driver(params, 0, 10);
        int next_calls = 0;
        const auto out = driver.decode(
            std::vector<std::int32_t>{1}, fixed_first(5),
            [&](std::int32_t, std::uint32_t, std::span<const std::int32_t>) {
                ++next_calls;
                return SampleResult{7, true};
            },
            [] {});
        CHECK(out.generated == std::vector<std::int32_t>{5, 7});
        CHECK(next_calls == 1);
    }
}

TEST_CASE("BenchDriver with zero budget only pads") {
    SamplingParams params;
    BenchDriver driver(params, 0, 0);
    bool first_called = false;
    int pad_calls = 0;
    const auto out = driver.decode(
        std::vector<std::int32_t>{1},
        [&](std::span<const std::int32_t>) -> std::optional<SampleResult> {
            first_called = true;
            return SampleResult{5, false};
        },
        [&](std::int32_t, std::uint32_t, std::span<const std::int32_t>) {
            FAIL("next must not run with a zero budget");
            return SampleResult{};
        },
        [&] { ++pad_calls; });
    CHECK(out.generated.empty());
    CHECK_FALSE(first_called);
    CHECK(pad_calls == 1);
}

TEST_CASE("BenchSampler samples logits and candidates identically") {
    SamplingParams params;
    params.temperature = 0.0f;
    BenchSampler from_logits(params, 7);
    BenchSampler from_candidates(params, 7);
    const std::vector<float> logits = {0.1f, 2.0f, 1.5f};
    const std::vector<m1infer::metal::TopKCandidate> cands = {
        {0.1f, 0}, {2.0f, 1}, {1.5f, 2}};
    CHECK(from_logits.from_logits(logits, {}).token_id ==
          from_candidates.from_candidates(cands, {}).token_id);
    CHECK(from_logits.from_logits(logits, {}).token_id == 1);
}

TEST_CASE("resolve_gemma4moe_spec_config applies CLI > models.json > M1 default precedence") {
    using m1infer::cli::resolve_gemma4moe_spec_config;

    // Conservative M1 default when neither CLI nor models.json sets K.
    const auto dflt = resolve_gemma4moe_spec_config(false, 0, false, 0, false, 0, true, std::nullopt);
    CHECK(dflt.cfg.initial_k == 3u);
    CHECK(dflt.cfg.max_k == 3u);
    CHECK(dflt.cfg.max_allowed_offered == 4u);
    CHECK(dflt.cfg.enabled);
    CHECK(dflt.fixed_k == 0u);

    // models.json spec_k overrides default.
    const auto from_cfg = resolve_gemma4moe_spec_config(false, 0, false, 0, false, 0, true, 4u);
    CHECK(from_cfg.cfg.initial_k == 4u);
    CHECK(from_cfg.cfg.max_k == 4u);
    CHECK(from_cfg.fixed_k == 0u);

    // Explicit CLI --spec-k and --no-adaptive-k pin K and override models.json.
    const auto from_cli = resolve_gemma4moe_spec_config(true, 2u, false, 0, false, 0, false, 4u);
    CHECK(from_cli.cfg.initial_k == 2u);
    CHECK(from_cli.cfg.max_k == 2u);
    CHECK_FALSE(from_cli.cfg.enabled);
    CHECK(from_cli.fixed_k == 2u);

    // Out-of-range K throws.
    CHECK_THROWS_AS(
        resolve_gemma4moe_spec_config(true, 0u, false, 0, false, 0, true, std::nullopt),
        std::invalid_argument);
    CHECK_THROWS_AS(
        resolve_gemma4moe_spec_config(true, 5u, false, 0, false, 0, true, std::nullopt),
        std::invalid_argument);
}

TEST_CASE("classify_bench_draft dispatches .m1pack DFlash2 without assuming GGUF") {
    using m1infer::cli::BenchDraftFormat;
    using m1infer::cli::classify_bench_draft;

    CHECK(classify_bench_draft(/*is_m1pack=*/true, /*is_dflash2=*/true) ==
          BenchDraftFormat::DFlash2);
    CHECK(classify_bench_draft(/*is_m1pack=*/false, /*is_dflash2=*/true) ==
          BenchDraftFormat::DFlash2);
    CHECK(classify_bench_draft(/*is_m1pack=*/false, /*is_dflash2=*/false) ==
          BenchDraftFormat::Gguf);
    CHECK(classify_bench_draft(/*is_m1pack=*/true, /*is_dflash2=*/false) ==
          BenchDraftFormat::UnsupportedM1Pack);
}
