// Zero-copy AneLayerModel execution over AneSharedSurface (ticket #234).
//
// Tests error handling unconditionally and exercises real CoreML/ANE prediction
// over zero-copy AneSharedSurface input/output backings when a compiled or
// packaged Stage 1a model is provided via M1INFER_ANE_STAGE1A_MODEL.

#include <m1infer/metal/ane_layer_model.hpp>
#include <m1infer/metal/ane_shared_surface.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using m1infer::metal::AneLayerModel;
using m1infer::metal::AneNamedSurface;
using m1infer::metal::AneSharedSurface;

TEST_CASE("AneLayerModel rejects empty and missing paths") {
    CHECK_THROWS_AS(AneLayerModel(""), std::invalid_argument);
    CHECK_THROWS_AS(AneLayerModel("/tmp/does-not-exist-ane-stage1a.mlpackage"),
                    std::runtime_error);
}

TEST_CASE("AneLayerModel executes pre_gdn and post_gdn over AneSharedSurface") {
    const char* env_path = std::getenv("M1INFER_ANE_STAGE1A_MODEL");
    if (env_path == nullptr || env_path[0] == '\0') {
        MESSAGE("Skipping live CoreML check: M1INFER_ANE_STAGE1A_MODEL not set");
        return;
    }

    const std::string model_path(env_path);
    constexpr std::size_t M = 64;
    constexpr std::size_t D_MODEL = 2560;
    constexpr std::size_t QKV = 8192;
    constexpr std::size_t GATE = 4096;
    constexpr std::size_t SSM_HEADS = 32;

    AneLayerModel pre(model_path, "pre_gdn");
    AneLayerModel post(model_path, "post_gdn");
    REQUIRE(pre.valid());
    REQUIRE(post.valid());
    CHECK(pre.function_name() == "pre_gdn");
    CHECK(post.function_name() == "post_gdn");

    AneSharedSurface x_norm({1, M, D_MODEL}, 2);
    AneSharedSurface qkv({1, M, QKV}, 2);
    AneSharedSurface gate({1, M, GATE}, 2);
    AneSharedSurface alpha({1, M, SSM_HEADS}, 2);
    AneSharedSurface beta({1, M, SSM_HEADS}, 2);

    // Deterministic non-zero fp16 input (0.015625 = 2^-6 -> 0x2400).
    auto* x_ptr = static_cast<std::uint16_t*>(x_norm.base_address());
    for (std::size_t i = 0; i < M * D_MODEL; ++i) {
        x_ptr[i] = ((i % 2) == 0) ? 0x2400u : 0xA400u;
    }
    std::memset(qkv.base_address(), 0, qkv.size_bytes());
    std::memset(gate.base_address(), 0, gate.size_bytes());
    std::memset(alpha.base_address(), 0, alpha.size_bytes());
    std::memset(beta.base_address(), 0, beta.size_bytes());

    pre.predict({{"x_norm", &x_norm}},
                {{"qkv", &qkv}, {"gate", &gate}, {"alpha", &alpha}, {"beta", &beta}});

    // Confirm outputBacking surface received finite, non-zero fp16 data.
    auto* qkv_ptr = static_cast<const _Float16*>(qkv.base_address());
    bool any_nonzero = false;
    for (std::size_t i = 0; i < M * QKV; ++i) {
        const float v = static_cast<float>(qkv_ptr[i]);
        REQUIRE(std::isfinite(v));
        if (v != 0.0f) {
            any_nonzero = true;
        }
    }
    CHECK(any_nonzero);

    AneSharedSurface x_in({1, M, D_MODEL}, 2);
    AneSharedSurface x_out({1, M, D_MODEL}, 2);
    std::memcpy(x_in.base_address(), x_norm.base_address(), M * D_MODEL * 2);
    std::memset(x_out.base_address(), 0, x_out.size_bytes());

    post.predict({{"gdn_out", &gate}, {"x_in", &x_in}},
                 {{"x_out", &x_out}});

    auto* out_ptr = static_cast<const _Float16*>(x_out.base_address());
    bool out_nonzero = false;
    for (std::size_t i = 0; i < M * D_MODEL; ++i) {
        const float v = static_cast<float>(out_ptr[i]);
        REQUIRE(std::isfinite(v));
        if (v != 0.0f) {
            out_nonzero = true;
        }
    }
    CHECK(out_nonzero);
}
