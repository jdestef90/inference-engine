// Hyper-Connection kernel test (ticket #63): synthetic 4-stream activations
// against an independent CPU FP32 reference implementing the model math
// established in #70. No model weights, no network.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace m1infer::metal;

std::uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(std::uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

std::vector<std::uint16_t> to_f16(const std::vector<float>& src) {
    std::vector<std::uint16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = f32_to_f16_bits(src[i]);
    }
    return dst;
}

std::vector<float> from_f16(const std::vector<std::uint16_t>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = f16_to_f32(src[i]);
    }
    return dst;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct HcHostWeights {
    std::vector<float> norm;        // [n_streams * d_model]
    std::vector<float> down_inject; // [low_rank + n_streams, n_streams * d_model]
    std::vector<float> up;          // [n_streams * d_model, low_rank]
};

struct CpuHcResult {
    std::vector<float> sublayer_input; // f16-rounded
    std::vector<float> streams;        // f16-rounded
};

// Independent step-by-step FP32 reference for the #70 Hyper-Connection math:
//   xn[s][d]  = grouped_rmsnorm(H)[s][d] * norm[s][d]
//   lo[k]     = silu((down * xn)[k] / S)
//   gate[s][d]= (up * lo)[s][d]
//   mixed[d]  = mean_s xn[s][d] * sigmoid(gate[s][d])
//   inject[s] = (down * xn)[R + s] / S
//   H'[s][d]  = H[s][d] + Y[d] * 2 * sigmoid(inject[s])
CpuHcResult cpu_hyper_connection(const HyperConnectionConfig& cfg,
                                 const HcHostWeights& w,
                                 const std::vector<std::uint16_t>& streams_f16,
                                 const std::vector<std::uint16_t>& sublayer_out_f16) {
    const std::uint32_t S = cfg.n_streams;
    const std::uint32_t D = cfg.d_model;
    const std::uint32_t R = cfg.low_rank;
    const std::size_t h = static_cast<std::size_t>(S) * D;

    auto stream_at = [&](std::uint32_t s, std::uint32_t d) {
        return f16_to_f32(streams_f16[static_cast<std::size_t>(s) * D + d]);
    };

    std::vector<float> xn(h, 0.0f);
    for (std::uint32_t s = 0; s < S; ++s) {
        double ss = 0.0;
        for (std::uint32_t d = 0; d < D; ++d) {
            const float v = stream_at(s, d);
            ss += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + cfg.norm_eps));
        for (std::uint32_t d = 0; d < D; ++d) {
            xn[static_cast<std::size_t>(s) * D + d] =
                stream_at(s, d) * inv * w.norm[static_cast<std::size_t>(s) * D + d];
        }
    }

    const float inv_s = 1.0f / static_cast<float>(S);
    std::vector<float> lo_inject(static_cast<std::size_t>(R) + S, 0.0f);
    for (std::uint32_t j = 0; j < R + S; ++j) {
        double acc = 0.0;
        for (std::size_t i = 0; i < h; ++i) {
            acc += static_cast<double>(w.down_inject[static_cast<std::size_t>(j) * h + i]) * xn[i];
        }
        lo_inject[j] = static_cast<float>(acc);
    }

    std::vector<float> lo(R);
    for (std::uint32_t k = 0; k < R; ++k) lo[k] = silu(lo_inject[k] * inv_s);

    std::vector<float> gate(h);
    for (std::size_t i = 0; i < h; ++i) {
        double acc = 0.0;
        for (std::uint32_t k = 0; k < R; ++k) {
            acc += static_cast<double>(w.up[i * R + k]) * lo[k];
        }
        gate[i] = static_cast<float>(acc);
    }

    CpuHcResult res;
    res.sublayer_input.resize(D);
    for (std::uint32_t d = 0; d < D; ++d) {
        double acc = 0.0;
        for (std::uint32_t s = 0; s < S; ++s) {
            const std::size_t i = static_cast<std::size_t>(s) * D + d;
            acc += static_cast<double>(xn[i]) * sigmoid(gate[i]);
        }
        res.sublayer_input[d] =
            f16_to_f32(f32_to_f16_bits(static_cast<float>(acc) * inv_s));
    }

    res.streams.resize(h);
    for (std::uint32_t s = 0; s < S; ++s) {
        const float coeff = 2.0f * sigmoid(lo_inject[R + s] * inv_s);
        for (std::uint32_t d = 0; d < D; ++d) {
            const std::size_t i = static_cast<std::size_t>(s) * D + d;
            const float y = f16_to_f32(sublayer_out_f16[d]);
            res.streams[i] = f16_to_f32(f32_to_f16_bits(stream_at(s, d) + y * coeff));
        }
    }
    return res;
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

struct HcFixture {
    ZeroCopyBuffer streams;
    ZeroCopyBuffer sublayer_out;
    ZeroCopyBuffer sublayer_input;

    ZeroCopyBuffer norm_buf;
    ZeroCopyBuffer down_buf;
    ZeroCopyBuffer up_buf;

    HyperConnectionWeights weights{};
    HcHostWeights host;
    std::vector<std::uint16_t> streams_init;
    std::vector<std::uint16_t> sublayer_out_f16;
    std::size_t stream_elems = 0;
    std::size_t d_model = 0;

    static HcFixture make_random(const HyperConnectionConfig& cfg, std::mt19937& rng) {
        std::normal_distribution<float> act_dist(0.0f, 0.5f);
        std::normal_distribution<float> w_dist(0.0f, 0.05f);
        std::normal_distribution<float> norm_dist(0.0f, 0.1f);

        HcFixture f;
        const std::size_t stream_elems = cfg.stream_elems();
        const std::size_t d = cfg.d_model;
        const std::size_t r = cfg.low_rank;
        f.stream_elems = stream_elems;
        f.d_model = d;

        std::vector<float> streams_f32(stream_elems);
        std::vector<float> sublayer_out_f32(d);
        for (float& v : streams_f32) v = act_dist(rng);
        for (float& v : sublayer_out_f32) v = act_dist(rng);

        f.host.norm.resize(stream_elems);
        for (float& v : f.host.norm) v = 1.0f + norm_dist(rng);
        f.host.down_inject.resize((r + cfg.n_streams) * stream_elems);
        for (float& v : f.host.down_inject) v = w_dist(rng);
        f.host.up.resize(stream_elems * r);
        for (float& v : f.host.up) v = w_dist(rng);

        f.streams_init = to_f16(streams_f32);
        f.sublayer_out_f16 = to_f16(sublayer_out_f32);

        f.streams = ZeroCopyBuffer(stream_elems * sizeof(std::uint16_t));
        f.sublayer_out = ZeroCopyBuffer(d * sizeof(std::uint16_t));
        f.sublayer_input = ZeroCopyBuffer(d * sizeof(std::uint16_t));
        f.norm_buf = ZeroCopyBuffer(f.host.norm.size() * sizeof(float));
        f.down_buf = ZeroCopyBuffer(f.host.down_inject.size() * sizeof(float));
        f.up_buf = ZeroCopyBuffer(f.host.up.size() * sizeof(float));

        std::memcpy(f.streams.contents(), f.streams_init.data(),
                    f.streams_init.size() * sizeof(std::uint16_t));
        std::memcpy(f.sublayer_out.contents(), f.sublayer_out_f16.data(),
                    f.sublayer_out_f16.size() * sizeof(std::uint16_t));
        std::memset(f.sublayer_input.contents(), 0, f.sublayer_input.size());
        std::memcpy(f.norm_buf.contents(), f.host.norm.data(), f.host.norm.size() * sizeof(float));
        std::memcpy(f.down_buf.contents(), f.host.down_inject.data(),
                    f.host.down_inject.size() * sizeof(float));
        std::memcpy(f.up_buf.contents(), f.host.up.data(), f.host.up.size() * sizeof(float));

        f.weights.norm_weight = f.norm_buf.native_buffer();
        f.weights.down_inject_weight = f.down_buf.native_buffer();
        f.weights.up_weight = f.up_buf.native_buffer();
        return f;
    }

    std::vector<float> read_streams() const {
        std::vector<std::uint16_t> bits(stream_elems);
        std::memcpy(bits.data(), streams.contents(), stream_elems * sizeof(std::uint16_t));
        return from_f16(bits);
    }

    std::vector<float> read_sublayer_input() const {
        std::vector<std::uint16_t> bits(d_model);
        std::memcpy(bits.data(), sublayer_input.contents(), d_model * sizeof(std::uint16_t));
        return from_f16(bits);
    }
};

// F16 outputs make an absolute tolerance meaningless once a stream value is
// large (one ulp at 32 is 0.03), so compare relative to the reference scale.
float max_scaled_err(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float err = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(a[i] - b[i]) / (1.0f + std::abs(b[i])));
    }
    return err;
}

} // namespace

TEST_CASE("Hyper-Connection mix/update matches the CPU reference around attention and FFN") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    struct Shape {
        std::uint32_t d_model;
        std::uint32_t low_rank;
    };
    const Shape shapes[] = {{128, 32}, {2048, 256}};

    for (const Shape& shape : shapes) {
        HyperConnectionConfig cfg;
        cfg.n_streams = 4;
        cfg.d_model = shape.d_model;
        cfg.low_rank = shape.low_rank;
        cfg.norm_eps = 1e-6f;

        std::mt19937 rng(1234u + shape.d_model + shape.low_rank);
        for (int sublayer = 0; sublayer < 2; ++sublayer) {
            HcFixture f = HcFixture::make_random(cfg, rng);
            const auto expected =
                cpu_hyper_connection(cfg, f.host, f.streams_init, f.sublayer_out_f16);

            // Phase 1: mix + norm. Must not modify the residual streams.
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                hc.mix((__bridge void*)cb, cfg, f.weights,
                       f.streams.native_buffer(), f.sublayer_input.native_buffer());
                [cb commit];
                [cb waitUntilCompleted];
                REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
            }
            CHECK(std::memcmp(f.streams.contents(), f.streams_init.data(),
                              f.streams_init.size() * sizeof(std::uint16_t)) == 0);
            const float input_err = max_scaled_err(f.read_sublayer_input(), expected.sublayer_input);
            CHECK(input_err < 2.0e-3f);

            // Phase 2: inject + stream update (in place).
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                hc.update((__bridge void*)cb, cfg, f.weights,
                          f.streams.native_buffer(), f.sublayer_out.native_buffer());
                [cb commit];
                [cb waitUntilCompleted];
                REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
            }
            const float stream_err = max_scaled_err(f.read_streams(), expected.streams);
            CHECK(stream_err < 2.0e-3f);
        }
    }
}

TEST_CASE("Hyper-Connection rejects invalid shapes and null weights") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 64;
    cfg.low_rank = 8;

    ZeroCopyBuffer streams(cfg.stream_elems() * sizeof(std::uint16_t));
    ZeroCopyBuffer input(cfg.d_model * sizeof(std::uint16_t));
    ZeroCopyBuffer out(cfg.d_model * sizeof(std::uint16_t));

    HyperConnectionWeights weights;
    weights.norm_weight = input.native_buffer();
    weights.down_inject_weight = input.native_buffer();
    weights.up_weight = input.native_buffer();

    id<MTLCommandBuffer> cb = [env.queue commandBuffer];

    HyperConnectionConfig bad = cfg;
    bad.n_streams = 0;
    CHECK_THROWS_AS(hc.mix((__bridge void*)cb, bad, weights, streams.native_buffer(), out.native_buffer()),
                    std::invalid_argument);

    bad = cfg;
    bad.d_model = 0;
    CHECK_THROWS_AS(hc.mix((__bridge void*)cb, bad, weights, streams.native_buffer(), out.native_buffer()),
                    std::invalid_argument);

    bad = cfg;
    bad.low_rank = 0;
    CHECK_THROWS_AS(hc.update((__bridge void*)cb, bad, weights, streams.native_buffer(), out.native_buffer()),
                    std::invalid_argument);

    HyperConnectionWeights missing = weights;
    missing.up_weight = nullptr;
    CHECK_THROWS_AS(hc.update((__bridge void*)cb, cfg, missing, streams.native_buffer(), out.native_buffer()),
                    std::invalid_argument);
}
