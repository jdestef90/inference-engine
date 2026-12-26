// Decode-only MoE active-expert (top-k / top-p) pruning (ticket #311).
//
// Pure host-side logic: verifies default/off no-op, static top-k, dynamic
// top-p with k_min floor, 2 protected edge layers at both ends, decoupled
// renormalization (preserving k_train-normalized weights), decode-only guard
// (chunk_n != 1 untouched), and invalid/mutually-exclusive config validation.

#include <m1infer/core/moe_topk_pruning.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using m1infer::core::apply_moe_topk_pruning;
using m1infer::core::MoeTopKConfig;
using m1infer::core::RouterTopK;
using m1infer::core::validate_moe_topk_config;

namespace {

RouterTopK make_route() {
    RouterTopK r;
    r.ids = {10, 20, 30, 40, 50, 60, 70, 80};
    // Sums to 1.0 (k_train = 8 normalized weights, descending).
    r.weights = {0.32f, 0.22f, 0.16f, 0.12f, 0.08f, 0.05f, 0.03f, 0.02f};
    return r;
}

} // namespace

TEST_CASE("default config is disabled and lossless no-op") {
    const MoeTopKConfig cfg;
    CHECK(cfg.top_k == 0);
    CHECK(cfg.top_p == 0.0f);
    CHECK(cfg.protect_edge_layers == 2);
    CHECK_FALSE(cfg.enabled());
    CHECK_FALSE(validate_moe_topk_config(cfg).has_value());

    RouterTopK route = make_route();
    const auto orig_ids = route.ids;
    const auto orig_ws = route.weights;

    const std::uint32_t r =
        apply_moe_topk_pruning(route, /*layer=*/10, /*n_layers=*/40, /*k_train=*/8,
                               /*chunk_n=*/1, cfg);
    CHECK(r == 8);
    CHECK(route.ids == orig_ids);
    CHECK(route.weights == orig_ws);
}

TEST_CASE("static top-k prunes decode route with decoupled renormalization") {
    MoeTopKConfig cfg;
    cfg.top_k = 5;
    REQUIRE(cfg.enabled());
    CHECK_FALSE(validate_moe_topk_config(cfg).has_value());

    RouterTopK route = make_route();
    const auto orig_ws = route.weights;

    const std::uint32_t r =
        apply_moe_topk_pruning(route, /*layer=*/10, /*n_layers=*/40, /*k_train=*/8,
                               /*chunk_n=*/1, cfg);
    CHECK(r == 5);
    CHECK(route.ids == std::vector<std::uint32_t>{10, 20, 30, 40, 50});
    REQUIRE(route.weights.size() == 5);

    // Decoupled renormalization: surviving weights are unchanged (NOT rescaled to 1.0).
    float sum = 0.0f;
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(route.weights[i] == doctest::Approx(orig_ws[i]));
        sum += route.weights[i];
    }
    CHECK(sum == doctest::Approx(0.90f));
    CHECK(sum < 0.99f);
}

TEST_CASE("static top-k >= k_train is a no-op") {
    MoeTopKConfig cfg;
    cfg.top_k = 8;
    RouterTopK route = make_route();
    const auto orig_ids = route.ids;
    const auto orig_ws = route.weights;

    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 8);
    CHECK(route.ids == orig_ids);
    CHECK(route.weights == orig_ws);

    cfg.top_k = 12;
    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 8);
    CHECK(route.ids == orig_ids);
    CHECK(route.weights == orig_ws);
}

TEST_CASE("top-p dynamic pruning respects k_min and decoupled renormalization") {
    MoeTopKConfig cfg;
    cfg.top_p = 0.80f;
    cfg.k_min = 4;
    REQUIRE(cfg.enabled());
    CHECK_FALSE(validate_moe_topk_config(cfg).has_value());

    // Cumulative mass of make_route():
    //   1: 0.32, 2: 0.54, 3: 0.70, 4: 0.82 (>= 0.80 and >= k_min=4) -> r = 4.
    RouterTopK route = make_route();
    const auto orig_ws = route.weights;
    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 4);
    CHECK(route.ids == std::vector<std::uint32_t>{10, 20, 30, 40});
    REQUIRE(route.weights.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(route.weights[i] == doctest::Approx(orig_ws[i]));
    }

    // With top_p = 0.50, cumulative mass is met at 2 experts, but k_min = 4 holds floor.
    cfg.top_p = 0.50f;
    route = make_route();
    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 4);
    CHECK(route.ids.size() == 4);

    // With top_p = 0.88, cumulative mass: 4->0.82, 5->0.90 >= 0.88 -> r = 5.
    cfg.top_p = 0.88f;
    route = make_route();
    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 5);
    CHECK(route.ids.size() == 5);
    CHECK(route.weights[4] == doctest::Approx(orig_ws[4]));

    // With top_p = 1.0, all 8 experts are kept.
    cfg.top_p = 1.0f;
    route = make_route();
    CHECK(apply_moe_topk_pruning(route, 10, 40, 8, 1, cfg) == 8);
}

TEST_CASE("2 protected edge layers at both ends keep full k_train") {
    MoeTopKConfig cfg;
    cfg.top_k = 4;
    const std::uint32_t n_layers = 10;

    // Layers 0, 1 (first 2) and 8, 9 (last 2) are protected.
    for (const std::uint32_t layer : {0u, 1u, 8u, 9u}) {
        CHECK(cfg.is_edge_layer(layer, n_layers));
        RouterTopK route = make_route();
        CHECK(apply_moe_topk_pruning(route, layer, n_layers, 8, 1, cfg) == 8);
        CHECK(route.ids.size() == 8);
        CHECK(route.weights.size() == 8);
    }

    // Interior layers 2..7 are pruned.
    for (std::uint32_t layer = 2; layer <= 7; ++layer) {
        CHECK_FALSE(cfg.is_edge_layer(layer, n_layers));
        RouterTopK route = make_route();
        CHECK(apply_moe_topk_pruning(route, layer, n_layers, 8, 1, cfg) == 4);
        CHECK(route.ids.size() == 4);
        CHECK(route.weights.size() == 4);
    }

    // Short stack (n_layers <= 4): every layer is protected (no underflow).
    for (std::uint32_t n = 1; n <= 4; ++n) {
        for (std::uint32_t layer = 0; layer < n; ++layer) {
            CHECK(cfg.is_edge_layer(layer, n));
            RouterTopK route = make_route();
            CHECK(apply_moe_topk_pruning(route, layer, n, 8, 1, cfg) == 8);
        }
    }
}

TEST_CASE("decode-only guard leaves non-decode chunks untouched") {
    MoeTopKConfig cfg;
    cfg.top_k = 4;

    for (const std::uint32_t chunk_n : {0u, 2u, 4u, 64u, 512u}) {
        RouterTopK route = make_route();
        const auto orig_ids = route.ids;
        const auto orig_ws = route.weights;
        CHECK(apply_moe_topk_pruning(route, 10, 40, 8, chunk_n, cfg) == 8);
        CHECK(route.ids == orig_ids);
        CHECK(route.weights == orig_ws);
    }
}

TEST_CASE("boundary and invalid config validation") {
    // Mutually exclusive: both top_k and top_p set.
    {
        MoeTopKConfig cfg;
        cfg.top_k = 4;
        cfg.top_p = 0.85f;
        CHECK(validate_moe_topk_config(cfg).has_value());
    }
    // Invalid top_p values.
    for (const float bad_p : {-0.1f, 1.01f, 2.0f, std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()}) {
        MoeTopKConfig cfg;
        cfg.top_p = bad_p;
        CHECK(validate_moe_topk_config(cfg).has_value());
    }
    // Invalid k_min when top_p is enabled.
    {
        MoeTopKConfig cfg;
        cfg.top_p = 0.85f;
        cfg.k_min = 0;
        CHECK(validate_moe_topk_config(cfg).has_value());
    }
    // Degenerate k_train <= 1 or empty route or zero total weights are safe.
    {
        MoeTopKConfig cfg;
        cfg.top_p = 0.80f;
        RouterTopK empty;
        CHECK(apply_moe_topk_pruning(empty, 10, 40, 8, 1, cfg) == 0);

        RouterTopK one;
        one.ids = {7};
        one.weights = {1.0f};
        CHECK(apply_moe_topk_pruning(one, 10, 40, 1, 1, cfg) == 1);

        RouterTopK zero_w = make_route();
        zero_w.weights.assign(8, 0.0f);
        CHECK(apply_moe_topk_pruning(zero_w, 10, 40, 8, 1, cfg) == 8);
    }
}
