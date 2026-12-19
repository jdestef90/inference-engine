// BF16 conversion and matmul primitive test (ticket #63): explicit
// round-to-nearest-even conversion and BF16-input / FP32-accumulate matmul
// against independent CPU references. Synthetic data only.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/bf16_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace m1infer::metal;

// Independent round-to-nearest-even reference (bit manipulation, host side).
std::uint16_t cpu_f32_to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return static_cast<std::uint16_t>(bits >> 16); // inf / nan
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

float cpu_bf16_to_f32(std::uint16_t b) {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

struct MetalEnv {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::unique_ptr<ShaderRuntime> runtime;

    MetalEnv() {
        device = MTLCreateSystemDefaultDevice();
        REQUIRE((device != nil));
        queue = [device newCommandQueue];
        REQUIRE((queue != nil));
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        runtime = std::make_unique<ShaderRuntime>((__bridge void*)device, std::move(opts));
    }
};

} // namespace

TEST_CASE("BF16 conversion round-trips and matches round-to-nearest-even reference") {
    MetalEnv env;
    Bf16Kernels bf16((__bridge void*)env.device, *env.runtime);

    std::vector<float> values = {
        0.0f, -0.0f, 1.0f, -1.0f, 1.5f, -2.75f, 3.14159265f, 1e-30f, 1e-40f,
        1e30f, -1e30f, 65504.0f, 1e-8f, 123456.789f, -0.000123f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    // Values exactly representable in BF16 must round-trip bit-exactly.
    std::vector<float> exact = {0.0f, 1.0f, -2.0f, 0.5f, 256.0f, -1.0f / 512.0f};
    values.insert(values.end(), exact.begin(), exact.end());

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 7.0f);
    std::uniform_real_distribution<float> expo(-30.0f, 30.0f);
    for (int i = 0; i < 512; ++i) {
        values.push_back(dist(rng) * std::pow(10.0f, expo(rng)));
    }

    ZeroCopyBuffer src(values.size() * sizeof(float));
    ZeroCopyBuffer mid(values.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer back(values.size() * sizeof(float));
    std::memcpy(src.contents(), values.data(), values.size() * sizeof(float));

    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    bf16.f32_to_bf16((__bridge void*)cb, src.native_buffer(), 0, mid.native_buffer(), 0,
                     static_cast<std::uint32_t>(values.size()));
    bf16.bf16_to_f32((__bridge void*)cb, mid.native_buffer(), 0, back.native_buffer(), 0,
                     static_cast<std::uint32_t>(values.size()));
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

    const auto* got_bf16 = static_cast<const std::uint16_t*>(mid.contents());
    const auto* got_f32 = static_cast<const float*>(back.contents());

    for (std::size_t i = 0; i < values.size(); ++i) {
        const float v = values[i];
        if (std::isnan(v)) {
            CHECK(std::isnan(got_f32[i]));
            continue;
        }
        CHECK(got_bf16[i] == cpu_f32_to_bf16(v));
        CHECK(got_f32[i] == cpu_bf16_to_f32(cpu_f32_to_bf16(v)));

        if (std::isfinite(v)) {
            const float expected_rt = cpu_bf16_to_f32(cpu_f32_to_bf16(v));
            // RNE is within half an ulp: relative error <= 2^-8 for normals.
            const float scale = std::max(std::abs(v), std::numeric_limits<float>::min());
            if (std::abs(v) > 1e-38f) {
                CHECK(std::abs(got_f32[i] - v) / scale <= 0.00390625f + 1e-6f);
            }
            CHECK(std::abs(got_f32[i] - expected_rt) == 0.0f);
        }
    }

    // Exact BF16 values must survive unchanged.
    for (float v : exact) {
        CHECK(cpu_bf16_to_f32(cpu_f32_to_bf16(v)) == v);
    }
}

TEST_CASE("BF16 matmul matches an FP32 reference with offsets") {
    MetalEnv env;
    Bf16Kernels bf16((__bridge void*)env.device, *env.runtime);

    struct Shape {
        std::uint32_t M;
        std::uint32_t N;
        std::uint32_t K;
    };
    const Shape shapes[] = {{7, 5, 33}, {1, 64, 256}, {16, 16, 16}};

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    for (const Shape& shape : shapes) {
        const std::size_t a_elems = static_cast<std::size_t>(shape.M) * shape.K;
        const std::size_t b_elems = static_cast<std::size_t>(shape.K) * shape.N;
        const std::size_t c_elems = static_cast<std::size_t>(shape.M) * shape.N;

        // Pad each buffer so non-zero byte offsets are exercised too.
        const std::size_t a_off = 16;
        const std::size_t b_off = 32;
        const std::size_t c_off = 48;

        ZeroCopyBuffer a_buf(a_off + a_elems * sizeof(std::uint16_t));
        ZeroCopyBuffer b_buf(b_off + b_elems * sizeof(std::uint16_t));
        ZeroCopyBuffer c_buf(c_off + c_elems * sizeof(float));

        std::vector<float> a_f32(a_elems);
        std::vector<float> b_f32(b_elems);
        for (float& v : a_f32) v = dist(rng);
        for (float& v : b_f32) v = dist(rng);

        auto* a_dst = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(a_buf.contents()) + a_off);
        auto* b_dst = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(b_buf.contents()) + b_off);
        for (std::size_t i = 0; i < a_elems; ++i) a_dst[i] = cpu_f32_to_bf16(a_f32[i]);
        for (std::size_t i = 0; i < b_elems; ++i) b_dst[i] = cpu_f32_to_bf16(b_f32[i]);
        std::memset(static_cast<std::uint8_t*>(c_buf.contents()) + c_off, 0, c_elems * sizeof(float));

        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        bf16.matmul((__bridge void*)cb,
                    a_buf.native_buffer(), a_off,
                    b_buf.native_buffer(), b_off,
                    c_buf.native_buffer(), c_off,
                    shape.M, shape.N, shape.K);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

        const auto* c_got = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(c_buf.contents()) + c_off);

        double max_err = 0.0;
        double max_ref = 0.0;
        for (std::uint32_t m = 0; m < shape.M; ++m) {
            for (std::uint32_t n = 0; n < shape.N; ++n) {
                double ref = 0.0;
                for (std::uint32_t k = 0; k < shape.K; ++k) {
                    const float a = cpu_bf16_to_f32(a_dst[static_cast<std::size_t>(m) * shape.K + k]);
                    const float b = cpu_bf16_to_f32(b_dst[static_cast<std::size_t>(k) * shape.N + n]);
                    ref += static_cast<double>(a) * static_cast<double>(b);
                }
                const double got = c_got[static_cast<std::size_t>(m) * shape.N + n];
                max_err = std::max(max_err, std::abs(got - ref));
                max_ref = std::max(max_ref, std::abs(ref));
            }
        }
        CHECK(max_err <= 1e-5 + 1e-5 * max_ref);
    }
}

TEST_CASE("BF16 matmul rejects degenerate shapes") {
    MetalEnv env;
    Bf16Kernels bf16((__bridge void*)env.device, *env.runtime);

    ZeroCopyBuffer buf(64);
    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    CHECK_THROWS_AS(
        bf16.matmul((__bridge void*)cb, buf.native_buffer(), 0, buf.native_buffer(), 0,
                    buf.native_buffer(), 0, 0, 4, 4),
        std::invalid_argument);
    CHECK_THROWS_AS(
        bf16.f32_to_bf16((__bridge void*)cb, nullptr, 0, buf.native_buffer(), 0, 4),
        std::invalid_argument);
}
