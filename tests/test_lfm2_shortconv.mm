#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/metal/lfm2_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct MetalFixture {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    m1infer::metal::ShaderRuntime runtime;
    m1infer::metal::Lfm2Kernels kernels;

    MetalFixture()
        : device(MTLCreateSystemDefaultDevice()),
          queue(device ? [device newCommandQueue] : nil),
          runtime((__bridge void*)device, make_opts()),
          kernels((__bridge void*)device, runtime) {}

    static m1infer::metal::ShaderLibraryOptions make_opts() {
        m1infer::metal::ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        return opts;
    }
};

void cpu_lfm2_shortconv_ref(const std::vector<float>& in_proj,
                            const std::vector<float>& weight,
                            std::vector<float>& state,
                            std::vector<float>& out,
                            std::uint32_t hidden_size,
                            std::uint32_t n_tokens,
                            std::uint32_t kernel_width) {
    const std::uint32_t hist = kernel_width - 1u;
    out.assign(static_cast<std::size_t>(n_tokens) * hidden_size, 0.0f);

    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * 3u * hidden_size;
        for (std::uint32_t c = 0; c < hidden_size; ++c) {
            const float b = in_proj[base + c];
            const float cg = in_proj[base + hidden_size + c];
            const float xv = in_proj[base + 2u * hidden_size + c];
            const float v = b * xv;

            float acc = 0.0f;
            for (std::uint32_t h = 0; h < hist; ++h) {
                acc += state[static_cast<std::size_t>(h) * hidden_size + c] *
                       weight[static_cast<std::size_t>(c) * kernel_width + h];
            }
            acc += v * weight[static_cast<std::size_t>(c) * kernel_width + hist];
            out[static_cast<std::size_t>(t) * hidden_size + c] = cg * acc;

            for (std::uint32_t h = 0; h + 1u < hist; ++h) {
                state[static_cast<std::size_t>(h) * hidden_size + c] =
                    state[static_cast<std::size_t>(h + 1u) * hidden_size + c];
            }
            if (hist > 0u) {
                state[static_cast<std::size_t>(hist - 1u) * hidden_size + c] = v;
            }
        }
    }
}

std::vector<float> make_random_floats(std::size_t n, std::uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float d = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

id<MTLBuffer> make_buffer(id<MTLDevice> dev, const void* data, std::size_t bytes) {
    if (bytes == 0) {
        bytes = 16;
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (data != nullptr) {
        std::memcpy([buf contents], data, bytes);
    }
    return buf;
}

std::vector<float> run_gpu_f32(MetalFixture& fix,
                               const std::vector<float>& in_proj,
                               const std::vector<float>& weight,
                               id<MTLBuffer> state_buf,
                               std::uint32_t hidden_size,
                               std::uint32_t n_tokens,
                               std::uint32_t kernel_width) {
    id<MTLBuffer> in_buf = make_buffer(fix.device, in_proj.data(), in_proj.size() * sizeof(float));
    id<MTLBuffer> w_buf = make_buffer(fix.device, weight.data(), weight.size() * sizeof(float));
    const std::size_t out_elems = static_cast<std::size_t>(n_tokens) * hidden_size;
    id<MTLBuffer> out_buf = [fix.device newBufferWithLength:out_elems * sizeof(float)
                                                    options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [fix.queue commandBuffer];
    fix.kernels.encode_shortconv((__bridge void*)cb,
                                 (__bridge void*)in_buf, 0,
                                 (__bridge void*)w_buf, 0,
                                 (__bridge void*)state_buf, 0,
                                 (__bridge void*)out_buf, 0,
                                 hidden_size, n_tokens, kernel_width,
                                 /*io_is_f16=*/false);
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(cb.status == MTLCommandBufferStatusCompleted);

    std::vector<float> out(out_elems);
    std::memcpy(out.data(), [out_buf contents], out_elems * sizeof(float));
    return out;
}

std::vector<float> read_state(id<MTLBuffer> state_buf, std::size_t elems) {
    std::vector<float> s(elems);
    std::memcpy(s.data(), [state_buf contents], elems * sizeof(float));
    return s;
}

} // namespace

TEST_SUITE("Lfm2ShortConv") {
    TEST_CASE("conv_state_bytes matches (L_cache - 1) * hidden_size * 4") {
        CHECK(m1infer::metal::Lfm2Kernels::conv_state_bytes(2048u, 3u) == 2u * 2048u * sizeof(float));
        CHECK(m1infer::metal::Lfm2Kernels::conv_state_bytes(137u, 1u) == 0u);
    }

    TEST_CASE("Single-token decode FP32 parity against CPU reference (no SiLU)") {
        MetalFixture fix;
        REQUIRE((fix.device != nil));

        const std::uint32_t H = 313u; // non-multiple of 256
        const std::uint32_t K = 3u;
        const auto in_proj = make_random_floats(3u * H, 101u);
        const auto weight = make_random_floats(static_cast<std::size_t>(H) * K, 102u);
        const auto init_state = make_random_floats(static_cast<std::size_t>(K - 1u) * H, 103u);

        std::vector<float> cpu_state = init_state;
        std::vector<float> cpu_out;
        cpu_lfm2_shortconv_ref(in_proj, weight, cpu_state, cpu_out, H, 1u, K);

        id<MTLBuffer> gpu_state_buf = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        const auto gpu_out = run_gpu_f32(fix, in_proj, weight, gpu_state_buf, H, 1u, K);
        const auto gpu_state = read_state(gpu_state_buf, init_state.size());

        CHECK(max_abs_diff(gpu_out, cpu_out) <= 1e-6f);
        CHECK(max_abs_diff(gpu_state, cpu_state) <= 1e-6f);
    }

    TEST_CASE("Multi-token prefill FP32 parity at LFM2 hidden_size=2048") {
        MetalFixture fix;
        REQUIRE((fix.device != nil));

        const std::uint32_t H = 2048u;
        const std::uint32_t T = 37u;
        const std::uint32_t K = 3u;
        const auto in_proj = make_random_floats(static_cast<std::size_t>(T) * 3u * H, 201u);
        const auto weight = make_random_floats(static_cast<std::size_t>(H) * K, 202u);
        std::vector<float> init_state(static_cast<std::size_t>(K - 1u) * H, 0.0f);

        std::vector<float> cpu_state = init_state;
        std::vector<float> cpu_out;
        cpu_lfm2_shortconv_ref(in_proj, weight, cpu_state, cpu_out, H, T, K);

        id<MTLBuffer> gpu_state_buf = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        const auto gpu_out = run_gpu_f32(fix, in_proj, weight, gpu_state_buf, H, T, K);
        const auto gpu_state = read_state(gpu_state_buf, init_state.size());

        CHECK(max_abs_diff(gpu_out, cpu_out) <= 1e-5f);
        CHECK(max_abs_diff(gpu_state, cpu_state) <= 1e-6f);
    }

    TEST_CASE("Chunk-boundary state continuity: full prefill == arbitrary chunks == token-by-token") {
        MetalFixture fix;
        REQUIRE((fix.device != nil));

        const std::uint32_t H = 259u;
        const std::uint32_t T = 17u;
        const std::uint32_t K = 3u;
        const auto in_proj = make_random_floats(static_cast<std::size_t>(T) * 3u * H, 301u);
        const auto weight = make_random_floats(static_cast<std::size_t>(H) * K, 302u);
        const auto init_state = make_random_floats(static_cast<std::size_t>(K - 1u) * H, 303u);

        // Full chunk
        id<MTLBuffer> s_full = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        const auto out_full = run_gpu_f32(fix, in_proj, weight, s_full, H, T, K);
        const auto state_full = read_state(s_full, init_state.size());

        // Arbitrary chunk sizes summing to T = 17
        const std::vector<std::uint32_t> chunks = {1u, 3u, 7u, 5u, 1u};
        id<MTLBuffer> s_chunk = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        std::vector<float> out_chunk;
        std::uint32_t pos = 0u;
        for (const std::uint32_t len : chunks) {
            const std::size_t start = static_cast<std::size_t>(pos) * 3u * H;
            const std::size_t count = static_cast<std::size_t>(len) * 3u * H;
            std::vector<float> slice(in_proj.begin() + start, in_proj.begin() + start + count);
            const auto y = run_gpu_f32(fix, slice, weight, s_chunk, H, len, K);
            out_chunk.insert(out_chunk.end(), y.begin(), y.end());
            pos += len;
        }
        const auto state_chunk = read_state(s_chunk, init_state.size());

        CHECK(max_abs_diff(out_chunk, out_full) == 0.0f);
        CHECK(max_abs_diff(state_chunk, state_full) == 0.0f);

        // Token-by-token decode
        id<MTLBuffer> s_tok = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        std::vector<float> out_tok;
        for (std::uint32_t t = 0; t < T; ++t) {
            const std::size_t start = static_cast<std::size_t>(t) * 3u * H;
            std::vector<float> slice(in_proj.begin() + start, in_proj.begin() + start + 3u * H);
            const auto y = run_gpu_f32(fix, slice, weight, s_tok, H, 1u, K);
            out_tok.insert(out_tok.end(), y.begin(), y.end());
        }
        const auto state_tok = read_state(s_tok, init_state.size());

        CHECK(max_abs_diff(out_tok, out_full) == 0.0f);
        CHECK(max_abs_diff(state_tok, state_full) == 0.0f);
    }

    TEST_CASE("Rollback / state snapshot restores exact continuation") {
        MetalFixture fix;
        REQUIRE((fix.device != nil));

        const std::uint32_t H = 128u;
        const std::uint32_t K = 3u;
        const auto prefix = make_random_floats(5u * 3u * H, 401u);
        const auto branch_spec = make_random_floats(4u * 3u * H, 402u);
        const auto branch_real = make_random_floats(3u * 3u * H, 403u);
        const auto weight = make_random_floats(static_cast<std::size_t>(H) * K, 404u);
        std::vector<float> init_state(static_cast<std::size_t>(K - 1u) * H, 0.0f);

        // Run prefix and snapshot state
        id<MTLBuffer> s_buf = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        (void)run_gpu_f32(fix, prefix, weight, s_buf, H, 5u, K);
        const auto snapshot = read_state(s_buf, init_state.size());

        // Reference continuation from snapshot without speculative branch
        id<MTLBuffer> s_ref = make_buffer(fix.device, snapshot.data(), snapshot.size() * sizeof(float));
        const auto out_ref = run_gpu_f32(fix, branch_real, weight, s_ref, H, 3u, K);
        const auto state_ref = read_state(s_ref, init_state.size());

        // Pollute s_buf with speculative tokens, then rollback to snapshot
        (void)run_gpu_f32(fix, branch_spec, weight, s_buf, H, 4u, K);
        CHECK(max_abs_diff(read_state(s_buf, init_state.size()), snapshot) > 1e-4f);
        std::memcpy([s_buf contents], snapshot.data(), snapshot.size() * sizeof(float));

        const auto out_restored = run_gpu_f32(fix, branch_real, weight, s_buf, H, 3u, K);
        const auto state_restored = read_state(s_buf, init_state.size());

        CHECK(max_abs_diff(out_restored, out_ref) == 0.0f);
        CHECK(max_abs_diff(state_restored, state_ref) == 0.0f);
    }

    TEST_CASE("F16 I/O path matches CPU FP32 reference within half precision") {
        MetalFixture fix;
        REQUIRE((fix.device != nil));

        const std::uint32_t H = 256u;
        const std::uint32_t T = 9u;
        const std::uint32_t K = 3u;
        const auto in_f32 = make_random_floats(static_cast<std::size_t>(T) * 3u * H, 501u, -1.0f, 1.0f);
        const auto weight = make_random_floats(static_cast<std::size_t>(H) * K, 502u, -1.0f, 1.0f);
        const auto init_state = make_random_floats(static_cast<std::size_t>(K - 1u) * H, 503u, -1.0f, 1.0f);

        std::vector<_Float16> in_f16(in_f32.size());
        std::vector<float> in_rounded(in_f32.size());
        for (std::size_t i = 0; i < in_f32.size(); ++i) {
            in_f16[i] = static_cast<_Float16>(in_f32[i]);
            in_rounded[i] = static_cast<float>(in_f16[i]);
        }

        std::vector<float> cpu_state = init_state;
        std::vector<float> cpu_out;
        cpu_lfm2_shortconv_ref(in_rounded, weight, cpu_state, cpu_out, H, T, K);

        id<MTLBuffer> in_buf = make_buffer(fix.device, in_f16.data(), in_f16.size() * sizeof(_Float16));
        id<MTLBuffer> w_buf = make_buffer(fix.device, weight.data(), weight.size() * sizeof(float));
        id<MTLBuffer> s_buf = make_buffer(fix.device, init_state.data(), init_state.size() * sizeof(float));
        id<MTLBuffer> out_buf = [fix.device newBufferWithLength:static_cast<std::size_t>(T) * H * sizeof(_Float16)
                                                        options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [fix.queue commandBuffer];
        fix.kernels.encode_shortconv((__bridge void*)cb,
                                     (__bridge void*)in_buf, 0,
                                     (__bridge void*)w_buf, 0,
                                     (__bridge void*)s_buf, 0,
                                     (__bridge void*)out_buf, 0,
                                     H, T, K, /*io_is_f16=*/true);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE(cb.status == MTLCommandBufferStatusCompleted);

        std::vector<_Float16> gpu_f16(static_cast<std::size_t>(T) * H);
        std::memcpy(gpu_f16.data(), [out_buf contents], gpu_f16.size() * sizeof(_Float16));
        std::vector<float> gpu_out(gpu_f16.size());
        for (std::size_t i = 0; i < gpu_f16.size(); ++i) {
            gpu_out[i] = static_cast<float>(gpu_f16[i]);
        }

        CHECK(max_abs_diff(gpu_out, cpu_out) <= 5e-3f);
        CHECK(max_abs_diff(read_state(s_buf, init_state.size()), cpu_state) <= 1e-6f);
    }
}
