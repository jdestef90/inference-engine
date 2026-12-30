// Hyper-Connection kernel test (ticket #63): synthetic 4-stream activations
// against an independent CPU FP32 reference implementing the model math
// established in #70. No model weights, no network.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <unistd.h>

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

// Block-quantize a row-major matrix exactly like the Q8_0 file layout: one
// F16 scale per 32 values. `deq` is what a dequantizing kernel reconstructs.
void quantize_q8(const std::vector<float>& src, std::uint32_t rows,
                 std::uint32_t cols, std::vector<std::uint8_t>& bytes,
                 std::vector<float>& deq) {
    const std::size_t nb = cols / 32;
    bytes.assign(rows * nb * 34, 0);
    deq.resize(src.size());
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < nb; ++b) {
            const float* s = src.data() + r * cols + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(s[i]));
            const float d = amax / 127.0f;
            const std::uint16_t dh = f32_to_f16_bits(d);
            const float dq = f16_to_f32(dh);
            std::uint8_t* blk = bytes.data() + (r * nb + b) * 34;
            std::memcpy(blk, &dh, 2);
            auto* qs = reinterpret_cast<std::int8_t*>(blk + 2);
            for (int i = 0; i < 32; ++i) {
                int q = dq == 0.0f ? 0 : static_cast<int>(std::lround(s[i] / dq));
                q = std::clamp(q, -127, 127);
                qs[i] = static_cast<std::int8_t>(q);
                deq[r * cols + b * 32 + i] = dq * static_cast<float>(q);
            }
        }
    }
}

std::vector<std::uint16_t> read_f16(const ZeroCopyBuffer& buf, std::size_t count) {
    std::vector<std::uint16_t> out(count);
    std::memcpy(out.data(), buf.contents(), count * sizeof(std::uint16_t));
    return out;
}

void write_f16(ZeroCopyBuffer& buf, const std::vector<std::uint16_t>& values) {
    std::memcpy(buf.contents(), values.data(), values.size() * sizeof(std::uint16_t));
}

// Index of the first differing element (or size() when the vectors are equal).
std::size_t first_mismatch(const std::vector<std::uint16_t>& a,
                           const std::vector<std::uint16_t>& b) {
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return i;
        }
    }
    return a.size() == b.size() ? a.size() : n;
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

TEST_CASE("Hyper-Connection Q8_0 weights match the FP32 path on the same values") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 2048;
    cfg.low_rank = 256;
    cfg.norm_eps = 1e-6f;

    std::mt19937 rng(99);
    HcFixture f = HcFixture::make_random(cfg, rng);

    std::vector<std::uint8_t> q_down, q_up;
    std::vector<float> deq_down, deq_up;
    quantize_q8(f.host.down_inject, cfg.low_rank + cfg.n_streams, cfg.stream_elems(),
                q_down, deq_down);
    quantize_q8(f.host.up, cfg.stream_elems(), cfg.low_rank, q_up, deq_up);

    ZeroCopyBuffer down_f32(deq_down.size() * sizeof(float));
    ZeroCopyBuffer up_f32(deq_up.size() * sizeof(float));
    std::memcpy(down_f32.contents(), deq_down.data(), deq_down.size() * sizeof(float));
    std::memcpy(up_f32.contents(), deq_up.data(), deq_up.size() * sizeof(float));
    ZeroCopyBuffer down_q8(q_down.size());
    ZeroCopyBuffer up_q8(q_up.size());
    std::memcpy(down_q8.contents(), q_down.data(), q_down.size());
    std::memcpy(up_q8.contents(), q_up.data(), q_up.size());

    HyperConnectionWeights w32 = f.weights;
    w32.down_inject_weight = down_f32.native_buffer();
    w32.up_weight = up_f32.native_buffer();
    HyperConnectionWeights wq8 = f.weights;
    wq8.down_inject_weight = down_q8.native_buffer();
    wq8.up_weight = up_q8.native_buffer();
    wq8.weight_type = HyperConnectionWeightType::Q8_0;

    auto run_mix = [&](const HyperConnectionWeights& w) {
        std::memset(f.sublayer_input.contents(), 0, f.sublayer_input.size());
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        hc.mix((__bridge void*)cb, cfg, w, f.streams.native_buffer(),
               f.sublayer_input.native_buffer());
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<std::uint16_t> out(f.d_model);
        std::memcpy(out.data(), f.sublayer_input.contents(), out.size() * sizeof(std::uint16_t));
        return out;
    };
    auto run_update = [&](const HyperConnectionWeights& w) {
        std::memcpy(f.streams.contents(), f.streams_init.data(),
                    f.streams_init.size() * sizeof(std::uint16_t));
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        hc.update((__bridge void*)cb, cfg, w, f.streams.native_buffer(),
                  f.sublayer_out.native_buffer());
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<std::uint16_t> out(f.stream_elems);
        std::memcpy(out.data(), f.streams.contents(), out.size() * sizeof(std::uint16_t));
        return out;
    };

    // Same values in a different instruction schedule: the F16 outputs may
    // differ by one rounding step, but no more.
    auto max_abs_diff = [](const std::vector<std::uint16_t>& a,
                           const std::vector<std::uint16_t>& b) {
        REQUIRE(a.size() == b.size());
        float m = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i) {
            m = std::max(m, std::abs(f16_to_f32(a[i]) - f16_to_f32(b[i])));
        }
        return m;
    };
    CHECK(max_abs_diff(run_mix(w32), run_mix(wq8)) < 2.0e-3f);
    CHECK(max_abs_diff(run_update(w32), run_update(wq8)) < 2.0e-3f);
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

// The fused stage runs the whole primitive in one threadgroup, with the phases
// separated by threadgroup barriers instead of compute dispatches. Every phase
// keeps the standalone kernels' thread/lane mapping and accumulation order, so
// the outputs must be bit-identical, not merely close. The dispatch counter
// asserts the actual reduction (5 -> 1 for mix, 3 -> 1 for update).
TEST_CASE("Hyper-Connection fused stages are bitwise identical and cut dispatches") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    struct Shape {
        std::uint32_t d_model;
        std::uint32_t low_rank;
    };
    const Shape shapes[] = {{128, 32}, {2048, 256}};

    set_dispatch_counting(true);
    for (const Shape& shape : shapes) {
        HyperConnectionConfig cfg;
        cfg.n_streams = 4;
        cfg.d_model = shape.d_model;
        cfg.low_rank = shape.low_rank;
        cfg.norm_eps = 1e-6f;

        std::mt19937 rng(4242u + shape.d_model + shape.low_rank);
        HcFixture f = HcFixture::make_random(cfg, rng);

        // F32 weights, plus the Q8_0 form of the same values when the shape
        // satisfies the Q8_0 layout constraints (the real model's form).
        std::vector<HyperConnectionWeights> weight_sets{f.weights};
        std::vector<ZeroCopyBuffer> q8_buffers;
        std::vector<std::uint8_t> q_down, q_up;
        std::vector<float> deq_down, deq_up;
        if ((cfg.stream_elems() % 1024u) == 0u && (cfg.low_rank % 32u) == 0u) {
            quantize_q8(f.host.down_inject, cfg.low_rank + cfg.n_streams,
                        cfg.stream_elems(), q_down, deq_down);
            quantize_q8(f.host.up, cfg.stream_elems(), cfg.low_rank, q_up, deq_up);
            q8_buffers.emplace_back(q_down.size());
            std::memcpy(q8_buffers.back().contents(), q_down.data(), q_down.size());
            q8_buffers.emplace_back(q_up.size());
            std::memcpy(q8_buffers.back().contents(), q_up.data(), q_up.size());
            HyperConnectionWeights wq8 = f.weights;
            wq8.down_inject_weight = q8_buffers[0].native_buffer();
            wq8.up_weight = q8_buffers[1].native_buffer();
            wq8.weight_type = HyperConnectionWeightType::Q8_0;
            weight_sets.push_back(wq8);
        }

        for (const HyperConnectionWeights& weights : weight_sets) {
            const char* kind = weights.weight_type == HyperConnectionWeightType::Q8_0 ? "q8" : "f32";
            INFO("shape d=" << shape.d_model << " r=" << shape.low_rank << " weights=" << kind);

            auto commit_wait = [&](id<MTLCommandBuffer> cb) {
                [cb commit];
                [cb waitUntilCompleted];
                REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
            };

            // mix + update_from_mix, the decode sequence.
            write_f16(f.streams, f.streams_init);
            reset_dispatch_counts();
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            hc.mix((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                   f.sublayer_input.native_buffer());
            const std::uint64_t mix_dispatches = dispatch_counts().dispatches;
            commit_wait(cb);
            const auto input_old = read_f16(f.sublayer_input, f.d_model);

            cb = [env.queue commandBuffer];
            hc.update_from_mix((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                               f.sublayer_out.native_buffer());
            const std::uint64_t update_from_mix_dispatches = dispatch_counts().dispatches -
                                                            mix_dispatches;
            commit_wait(cb);
            const auto streams_old = read_f16(f.streams, f.stream_elems);

            write_f16(f.streams, f.streams_init);
            reset_dispatch_counts();
            cb = [env.queue commandBuffer];
            hc.mix_fused((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                         f.sublayer_input.native_buffer());
            const std::uint64_t fused_mix_dispatches = dispatch_counts().dispatches;
            commit_wait(cb);
            const auto input_new = read_f16(f.sublayer_input, f.d_model);

            cb = [env.queue commandBuffer];
            hc.update_from_mix((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                               f.sublayer_out.native_buffer());
            commit_wait(cb);
            const auto streams_new = read_f16(f.streams, f.stream_elems);

            CHECK(mix_dispatches == 5u);
            CHECK(update_from_mix_dispatches == 1u);
            CHECK(fused_mix_dispatches == 3u);
            CHECK(first_mismatch(input_old, input_new) == input_old.size());
            CHECK(first_mismatch(streams_old, streams_new) == streams_old.size());

            // Recomputing update (the prefill path), which redoes the norm and
            // the inject rows instead of reusing the mix.
            write_f16(f.streams, f.streams_init);
            reset_dispatch_counts();
            cb = [env.queue commandBuffer];
            hc.update((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                      f.sublayer_out.native_buffer());
            const std::uint64_t update_dispatches = dispatch_counts().dispatches;
            commit_wait(cb);
            const auto update_old = read_f16(f.streams, f.stream_elems);

            write_f16(f.streams, f.streams_init);
            reset_dispatch_counts();
            cb = [env.queue commandBuffer];
            hc.update_fused((__bridge void*)cb, cfg, weights, f.streams.native_buffer(),
                            f.sublayer_out.native_buffer());
            const std::uint64_t fused_update_dispatches = dispatch_counts().dispatches;
            commit_wait(cb);
            const auto update_new = read_f16(f.streams, f.stream_elems);

            CHECK(update_dispatches == 3u);
            CHECK(fused_update_dispatches == 1u);
            CHECK(first_mismatch(update_old, update_new) == update_old.size());
        }
    }
    set_dispatch_counting(false);
    reset_dispatch_counts();
}

// Batched prefill HC (ticket #289): verifies mix_batch() / update_batch()
// match the per-token reference across M=1, unaligned small M, BM=64->128
// transition, and multi-tile M > 128, for both F32 and Q8_0 weights, while
// cutting dispatches from O(M) to O(ceil(M / tile)).
TEST_CASE("Hyper-Connection batched mix/update matches per-token reference and cuts dispatches") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 2048;
    cfg.low_rank = 256;
    cfg.norm_eps = 1e-6f;

    std::mt19937 rng(289);
    std::normal_distribution<float> act_dist(0.0f, 0.5f);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> norm_dist(0.0f, 0.1f);

    const std::size_t H = cfg.stream_elems();
    const std::size_t D = cfg.d_model;
    const std::size_t R = cfg.low_rank;

    HcHostWeights hw;
    hw.norm.resize(H);
    for (float& v : hw.norm) v = 1.0f + norm_dist(rng);
    hw.down_inject.resize((R + cfg.n_streams) * H);
    for (float& v : hw.down_inject) v = w_dist(rng);
    hw.up.resize(H * R);
    for (float& v : hw.up) v = w_dist(rng);

    ZeroCopyBuffer norm_buf(hw.norm.size() * sizeof(float));
    ZeroCopyBuffer down_f32_buf(hw.down_inject.size() * sizeof(float));
    ZeroCopyBuffer up_f32_buf(hw.up.size() * sizeof(float));
    std::memcpy(norm_buf.contents(), hw.norm.data(), norm_buf.size());
    std::memcpy(down_f32_buf.contents(), hw.down_inject.data(), down_f32_buf.size());
    std::memcpy(up_f32_buf.contents(), hw.up.data(), up_f32_buf.size());

    std::vector<std::uint8_t> q_down, q_up;
    std::vector<float> deq_down, deq_up;
    quantize_q8(hw.down_inject, cfg.low_rank + cfg.n_streams, static_cast<std::uint32_t>(H),
                q_down, deq_down);
    quantize_q8(hw.up, static_cast<std::uint32_t>(H), cfg.low_rank, q_up, deq_up);

    ZeroCopyBuffer down_q8_buf(q_down.size());
    ZeroCopyBuffer up_q8_buf(q_up.size());
    std::memcpy(down_q8_buf.contents(), q_down.data(), q_down.size());
    std::memcpy(up_q8_buf.contents(), q_up.data(), q_up.size());

    HyperConnectionWeights w_f32{};
    w_f32.norm_weight = norm_buf.native_buffer();
    w_f32.down_inject_weight = down_f32_buf.native_buffer();
    w_f32.up_weight = up_f32_buf.native_buffer();
    w_f32.weight_type = HyperConnectionWeightType::F32;

    HyperConnectionWeights w_q8{};
    w_q8.norm_weight = norm_buf.native_buffer();
    w_q8.down_inject_weight = down_q8_buf.native_buffer();
    w_q8.up_weight = up_q8_buf.native_buffer();
    w_q8.weight_type = HyperConnectionWeightType::Q8_0;

    const std::uint32_t batch_sizes[] = {1u, 7u, 65u, 135u};
    const HyperConnectionWeights weight_sets[] = {w_f32, w_q8};

    auto commit_wait = [&](id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
    };

    set_dispatch_counting(true);
    for (const HyperConnectionWeights& weights : weight_sets) {
        const char* kind = weights.weight_type == HyperConnectionWeightType::Q8_0 ? "q8" : "f32";
        for (std::uint32_t M : batch_sizes) {
            INFO("M=" << M << " weights=" << kind);

            std::vector<float> streams_f32(static_cast<std::size_t>(M) * H);
            std::vector<float> sub_out_f32(static_cast<std::size_t>(M) * D);
            for (float& v : streams_f32) v = act_dist(rng);
            for (float& v : sub_out_f32) v = act_dist(rng);
            const auto streams_init = to_f16(streams_f32);
            const auto sub_out_f16 = to_f16(sub_out_f32);

            ZeroCopyBuffer streams_ref(streams_init.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer streams_bat(streams_init.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_out(sub_out_f16.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_in_ref(static_cast<std::size_t>(M) * D * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_in_bat(static_cast<std::size_t>(M) * D * sizeof(std::uint16_t));

            write_f16(streams_ref, streams_init);
            write_f16(streams_bat, streams_init);
            write_f16(sub_out, sub_out_f16);
            std::memset(sub_in_ref.contents(), 0, sub_in_ref.size());
            std::memset(sub_in_bat.contents(), 0, sub_in_bat.size());

            // Unbatched per-token reference
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (std::uint32_t t = 0; t < M; ++t) {
                    hc.mix_fused((__bridge void*)enc, cfg, weights,
                                 streams_ref.native_buffer(), sub_in_ref.native_buffer(),
                                 static_cast<std::size_t>(t) * H * sizeof(std::uint16_t),
                                 static_cast<std::size_t>(t) * D * sizeof(std::uint16_t));
                }
                [enc endEncoding];
                commit_wait(cb);
            }
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (std::uint32_t t = 0; t < M; ++t) {
                    hc.update_fused((__bridge void*)enc, cfg, weights,
                                    streams_ref.native_buffer(), sub_out.native_buffer(),
                                    static_cast<std::size_t>(t) * H * sizeof(std::uint16_t),
                                    static_cast<std::size_t>(t) * D * sizeof(std::uint16_t));
                }
                [enc endEncoding];
                commit_wait(cb);
            }

            // Batched path
            reset_dispatch_counts();
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.mix_batch((__bridge void*)enc, cfg, weights,
                             streams_bat.native_buffer(), sub_in_bat.native_buffer(), M);
                [enc endEncoding];
                commit_wait(cb);
            }
            const std::uint64_t mix_dispatches = dispatch_counts().dispatches;
            // Streams must not be modified by mix_batch.
            CHECK(std::memcmp(streams_bat.contents(), streams_init.data(),
                              streams_init.size() * sizeof(std::uint16_t)) == 0);

            reset_dispatch_counts();
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.update_batch((__bridge void*)enc, cfg, weights,
                                streams_bat.native_buffer(), sub_out.native_buffer(), M);
                [enc endEncoding];
                commit_wait(cb);
            }
            const std::uint64_t update_dispatches = dispatch_counts().dispatches;

            const auto in_ref = from_f16(read_f16(sub_in_ref, static_cast<std::size_t>(M) * D));
            const auto in_bat = from_f16(read_f16(sub_in_bat, static_cast<std::size_t>(M) * D));
            const auto st_ref = from_f16(read_f16(streams_ref, static_cast<std::size_t>(M) * H));
            const auto st_bat = from_f16(read_f16(streams_bat, static_cast<std::size_t>(M) * H));

            CHECK(max_scaled_err(in_bat, in_ref) < 2.0e-3f);
            CHECK(max_scaled_err(st_bat, st_ref) < 2.0e-3f);

            if (M == 1u) {
                CHECK(mix_dispatches == 3u);
                CHECK(update_dispatches == 1u);
            } else {
                const std::uint64_t tiles = (M + 127u) / 128u;
                CHECK(mix_dispatches == 5u * tiles);
                CHECK(update_dispatches == 3u * tiles);
            }
        }
    }
    set_dispatch_counting(false);
    reset_dispatch_counts();
}

TEST_CASE("Hyper-Connection update_from_mix supports M >= 2 with parity and 1 dispatch (#307)") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 2048;
    cfg.low_rank = 256;
    cfg.norm_eps = 1e-6f;

    std::mt19937 rng(307);
    std::normal_distribution<float> act_dist(0.0f, 0.5f);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> norm_dist(0.0f, 0.1f);

    const std::size_t H = cfg.stream_elems();
    const std::size_t D = cfg.d_model;
    const std::size_t R = cfg.low_rank;

    HcHostWeights hw;
    hw.norm.resize(H);
    for (float& v : hw.norm) v = 1.0f + norm_dist(rng);
    hw.down_inject.resize((R + cfg.n_streams) * H);
    for (float& v : hw.down_inject) v = w_dist(rng);
    hw.up.resize(H * R);
    for (float& v : hw.up) v = w_dist(rng);

    ZeroCopyBuffer norm_buf(hw.norm.size() * sizeof(float));
    ZeroCopyBuffer down_f32_buf(hw.down_inject.size() * sizeof(float));
    ZeroCopyBuffer up_f32_buf(hw.up.size() * sizeof(float));
    std::memcpy(norm_buf.contents(), hw.norm.data(), norm_buf.size());
    std::memcpy(down_f32_buf.contents(), hw.down_inject.data(), down_f32_buf.size());
    std::memcpy(up_f32_buf.contents(), hw.up.data(), up_f32_buf.size());

    std::vector<std::uint8_t> q_down, q_up;
    std::vector<float> deq_down, deq_up;
    quantize_q8(hw.down_inject, cfg.low_rank + cfg.n_streams, static_cast<std::uint32_t>(H),
                q_down, deq_down);
    quantize_q8(hw.up, static_cast<std::uint32_t>(H), cfg.low_rank, q_up, deq_up);

    ZeroCopyBuffer down_q8_buf(q_down.size());
    ZeroCopyBuffer up_q8_buf(q_up.size());
    std::memcpy(down_q8_buf.contents(), q_down.data(), q_down.size());
    std::memcpy(up_q8_buf.contents(), q_up.data(), q_up.size());

    HyperConnectionWeights w_f32{};
    w_f32.norm_weight = norm_buf.native_buffer();
    w_f32.down_inject_weight = down_f32_buf.native_buffer();
    w_f32.up_weight = up_f32_buf.native_buffer();
    w_f32.weight_type = HyperConnectionWeightType::F32;

    HyperConnectionWeights w_q8{};
    w_q8.norm_weight = norm_buf.native_buffer();
    w_q8.down_inject_weight = down_q8_buf.native_buffer();
    w_q8.up_weight = up_q8_buf.native_buffer();
    w_q8.weight_type = HyperConnectionWeightType::Q8_0;

    auto commit_wait = [&](id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
    };

    set_dispatch_counting(true);
    const HyperConnectionWeights weight_sets[] = {w_f32, w_q8};
    const std::uint32_t batch_sizes[] = {2u, 3u, 4u};
    for (const HyperConnectionWeights& weights : weight_sets) {
        const char* kind = weights.weight_type == HyperConnectionWeightType::Q8_0 ? "q8" : "f32";
        for (std::uint32_t M : batch_sizes) {
            INFO("M=" << M << " weights=" << kind);

            std::vector<float> streams_f32(static_cast<std::size_t>(M) * H);
            std::vector<float> sub_out_f32(static_cast<std::size_t>(M) * D);
            for (float& v : streams_f32) v = act_dist(rng);
            for (float& v : sub_out_f32) v = act_dist(rng);
            const auto streams_init = to_f16(streams_f32);
            const auto sub_out_f16 = to_f16(sub_out_f32);

            ZeroCopyBuffer streams_seq(streams_init.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer streams_bat(streams_init.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer streams_reuse(streams_init.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_out(sub_out_f16.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_in_seq(static_cast<std::size_t>(M) * D * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_in_bat(static_cast<std::size_t>(M) * D * sizeof(std::uint16_t));
            ZeroCopyBuffer sub_in_reuse(static_cast<std::size_t>(M) * D * sizeof(std::uint16_t));

            write_f16(streams_seq, streams_init);
            write_f16(streams_bat, streams_init);
            write_f16(streams_reuse, streams_init);
            write_f16(sub_out, sub_out_f16);

            // Sequential M = 1 reference
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (std::uint32_t t = 0; t < M; ++t) {
                    hc.mix_fused((__bridge void*)enc, cfg, weights,
                                 streams_seq.native_buffer(), sub_in_seq.native_buffer(),
                                 static_cast<std::size_t>(t) * H * sizeof(std::uint16_t),
                                 static_cast<std::size_t>(t) * D * sizeof(std::uint16_t));
                    hc.update_from_mix((__bridge void*)enc, cfg, weights,
                                       streams_seq.native_buffer(), sub_out.native_buffer(),
                                       static_cast<std::size_t>(t) * H * sizeof(std::uint16_t),
                                       static_cast<std::size_t>(t) * D * sizeof(std::uint16_t));
                }
                [enc endEncoding];
                commit_wait(cb);
            }

            // Batched recomputing update_batch reference
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.mix_batch((__bridge void*)enc, cfg, weights,
                             streams_bat.native_buffer(), sub_in_bat.native_buffer(), M);
                hc.update_batch((__bridge void*)enc, cfg, weights,
                                streams_bat.native_buffer(), sub_out.native_buffer(), M);
                [enc endEncoding];
                commit_wait(cb);
            }

            // Batched mix_batch + update_from_mix (1 dispatch)
            std::uint64_t reuse_dispatches = 0;
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.mix_batch((__bridge void*)enc, cfg, weights,
                             streams_reuse.native_buffer(), sub_in_reuse.native_buffer(), M);
                reset_dispatch_counts();
                hc.update_from_mix((__bridge void*)enc, cfg, weights,
                                   streams_reuse.native_buffer(), sub_out.native_buffer(),
                                   0, 0, M);
                reuse_dispatches = dispatch_counts().dispatches;
                [enc endEncoding];
                commit_wait(cb);
            }

            CHECK(reuse_dispatches == 1u);

            const auto st_seq = from_f16(read_f16(streams_seq, static_cast<std::size_t>(M) * H));
            const auto st_bat = read_f16(streams_bat, static_cast<std::size_t>(M) * H);
            const auto st_reuse = read_f16(streams_reuse, static_cast<std::size_t>(M) * H);
            CHECK(first_mismatch(st_bat, st_reuse) == st_bat.size());
            CHECK(max_scaled_err(from_f16(st_reuse), st_seq) < 2.0e-3f);

            // Mismatched n_tokens must throw.
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.mix_batch((__bridge void*)enc, cfg, weights,
                             streams_reuse.native_buffer(), sub_in_reuse.native_buffer(), M);
                CHECK_THROWS_AS(
                    hc.update_from_mix((__bridge void*)enc, cfg, weights,
                                       streams_reuse.native_buffer(), sub_out.native_buffer(),
                                       0, 0, M + 1u),
                    std::logic_error);
                [enc endEncoding];
                commit_wait(cb);
            }
        }
    }
    set_dispatch_counting(false);
    reset_dispatch_counts();
}

// Dispatch-count reduction is only worth it if the fused stage is not slower.
// Timings are indicative: this host runs other builds, so the case prints the
// load average and never gates.
TEST_CASE("Hyper-Connection fused stage timing [perf]") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 2048;
    cfg.low_rank = 256;
    cfg.norm_eps = 1e-6f;

    std::mt19937 rng(77);
    HcFixture f = HcFixture::make_random(cfg, rng);

    std::vector<std::uint8_t> q_down, q_up;
    std::vector<float> deq_down, deq_up;
    quantize_q8(f.host.down_inject, cfg.low_rank + cfg.n_streams, cfg.stream_elems(),
                q_down, deq_down);
    quantize_q8(f.host.up, cfg.stream_elems(), cfg.low_rank, q_up, deq_up);
    ZeroCopyBuffer down_q8(q_down.size());
    ZeroCopyBuffer up_q8(q_up.size());
    std::memcpy(down_q8.contents(), q_down.data(), q_down.size());
    std::memcpy(up_q8.contents(), q_up.data(), q_up.size());
    HyperConnectionWeights wq8 = f.weights;
    wq8.down_inject_weight = down_q8.native_buffer();
    wq8.up_weight = up_q8.native_buffer();
    wq8.weight_type = HyperConnectionWeightType::Q8_0;

    double loadavg[3] = {0.0, 0.0, 0.0};
    getloadavg(loadavg, 3);
    const bool provisional = loadavg[0] > 0.25 * sysconf(_SC_NPROCESSORS_ONLN);
    std::printf("[HC] host load %.2f %.2f %.2f%s\n", loadavg[0], loadavg[1], loadavg[2],
                provisional ? "  PROVISIONAL (contended host)" : "");

    constexpr int kIters = 20;
    auto gpu_ms = [&](id<MTLCommandBuffer> cb) {
        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3 / kIters;
    };
    auto time_mix = [&](const HyperConnectionWeights& w, bool fused) {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < kIters; ++i) {
            if (fused) {
                hc.mix_fused((__bridge void*)enc, cfg, w, f.streams.native_buffer(),
                             f.sublayer_input.native_buffer());
            } else {
                hc.mix((__bridge void*)enc, cfg, w, f.streams.native_buffer(),
                       f.sublayer_input.native_buffer());
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return gpu_ms(cb);
    };
    auto time_update = [&](const HyperConnectionWeights& w, bool fused) {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < kIters; ++i) {
            if (fused) {
                hc.update_fused((__bridge void*)enc, cfg, w, f.streams.native_buffer(),
                                f.sublayer_out.native_buffer());
            } else {
                hc.update((__bridge void*)enc, cfg, w, f.streams.native_buffer(),
                          f.sublayer_out.native_buffer());
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return gpu_ms(cb);
    };

    std::printf("[HC] %-10s %8s %10s %10s %10s\n", "weights", "stage", "old ms", "fused ms", "change");
    const HyperConnectionWeights sets[] = {f.weights, wq8};
    const char* names[] = {"f32", "q8_0"};
    for (int wi = 0; wi < 2; ++wi) {
        // Warm-up, then three trials each.
        time_mix(sets[wi], false);
        time_mix(sets[wi], true);
        time_update(sets[wi], false);
        time_update(sets[wi], true);
        std::array<double, 3> mix_old{}, mix_new{}, upd_old{}, upd_new{};
        for (int t = 0; t < 3; ++t) {
            mix_old[t] = time_mix(sets[wi], false);
            mix_new[t] = time_mix(sets[wi], true);
            upd_old[t] = time_update(sets[wi], false);
            upd_new[t] = time_update(sets[wi], true);
        }
        auto median = [](std::array<double, 3> v) {
            std::sort(v.begin(), v.end());
            return v[1];
        };
        const double mm = median(mix_old), mn = median(mix_new);
        const double um = median(upd_old), un = median(upd_new);
        std::printf("[HC] %-10s %8s %10.4f %10.4f %9.1f%%\n", names[wi], "mix", mm, mn,
                    100.0 * (mn / mm - 1.0));
        std::printf("[HC] %-10s %8s %10.4f %10.4f %9.1f%%\n", names[wi], "update", um, un,
                    100.0 * (un / um - 1.0));
    }
}

TEST_CASE("Hyper-Connection Q8_0 small-M (2..8) mix_batch and update_from_mix match M=1 bitwise") {
    MetalEnv env;
    HyperConnection hc((__bridge void*)env.device, *env.runtime);

    HyperConnectionConfig cfg;
    cfg.n_streams = 4;
    cfg.d_model = 256;
    cfg.low_rank = 128;
    cfg.norm_eps = 1e-6f;

    std::mt19937 rng(9101u);
    HcFixture f = HcFixture::make_random(cfg, rng);
    std::vector<std::uint8_t> q_down, q_up;
    std::vector<float> deq_down, deq_up;
    quantize_q8(f.host.down_inject, cfg.low_rank + cfg.n_streams, cfg.stream_elems(), q_down, deq_down);
    quantize_q8(f.host.up, cfg.stream_elems(), cfg.low_rank, q_up, deq_up);
    ZeroCopyBuffer down_buf(q_down.size());
    ZeroCopyBuffer up_buf(q_up.size());
    std::memcpy(down_buf.contents(), q_down.data(), q_down.size());
    std::memcpy(up_buf.contents(), q_up.data(), q_up.size());

    HyperConnectionWeights wq8 = f.weights;
    wq8.down_inject_weight = down_buf.native_buffer();
    wq8.up_weight = up_buf.native_buffer();
    wq8.weight_type = HyperConnectionWeightType::Q8_0;

    const std::size_t H = cfg.stream_elems();
    const std::size_t D = cfg.d_model;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (std::uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        std::vector<std::uint16_t> s_init(M * H), sub_out(M * D);
        for (auto& v : s_init) v = f32_to_f16_bits(dist(rng));
        for (auto& v : sub_out) v = f32_to_f16_bits(dist(rng));

        ZeroCopyBuffer s_batch(M * H * sizeof(std::uint16_t));
        ZeroCopyBuffer s_ref(M * H * sizeof(std::uint16_t));
        ZeroCopyBuffer sub_buf(M * D * sizeof(std::uint16_t));
        ZeroCopyBuffer mix_batch_out(M * D * sizeof(std::uint16_t));
        ZeroCopyBuffer mix_ref_out(M * D * sizeof(std::uint16_t));
        std::memcpy(s_batch.contents(), s_init.data(), s_batch.size());
        std::memcpy(s_ref.contents(), s_init.data(), s_ref.size());
        std::memcpy(sub_buf.contents(), sub_out.data(), sub_buf.size());

        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        hc.mix_batch((__bridge void*)cb, cfg, wq8, s_batch.native_buffer(),
                     mix_batch_out.native_buffer(), M);
        hc.update_from_mix((__bridge void*)cb, cfg, wq8, s_batch.native_buffer(),
                           sub_buf.native_buffer(), 0, 0, M);
        for (std::uint32_t t = 0; t < M; ++t) {
            const std::size_t s_off = static_cast<std::size_t>(t) * H * sizeof(std::uint16_t);
            const std::size_t d_off = static_cast<std::size_t>(t) * D * sizeof(std::uint16_t);
            hc.mix_fused((__bridge void*)cb, cfg, wq8, s_ref.native_buffer(),
                         mix_ref_out.native_buffer(), s_off, d_off);
            hc.update_fused((__bridge void*)cb, cfg, wq8, s_ref.native_buffer(),
                            sub_buf.native_buffer(), s_off, d_off);
        }
        [cb commit];
        [cb waitUntilCompleted];

        const auto* mb = static_cast<const std::uint16_t*>(mix_batch_out.contents());
        const auto* mr = static_cast<const std::uint16_t*>(mix_ref_out.contents());
        const auto* sb = static_cast<const std::uint16_t*>(s_batch.contents());
        const auto* sr = static_cast<const std::uint16_t*>(s_ref.contents());
        std::size_t mix_diffs = 0, upd_diffs = 0;
        for (std::size_t i = 0; i < M * D; ++i) {
            if (mb[i] != mr[i]) ++mix_diffs;
        }
        for (std::size_t i = 0; i < M * H; ++i) {
            if (sb[i] != sr[i]) ++upd_diffs;
        }
        INFO("M=" << M << " mix_diffs=" << mix_diffs << " upd_diffs=" << upd_diffs);
        CHECK(mix_diffs == 0);
        CHECK(upd_diffs == 0);
    }
}
