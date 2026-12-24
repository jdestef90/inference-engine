#import <Metal/Metal.h>

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace m1infer::metal;

constexpr std::uint32_t kGdnChunkSize = 64u;

struct alignas(16) GdnParams {
    std::uint32_t n_k_heads;
    std::uint32_t n_v_heads;
    std::uint32_t d_head;
    std::uint32_t conv_kernel;
    std::uint32_t n_tokens;
    std::uint32_t qkv_dim;
    std::uint32_t inner_size;
    float norm_eps;
    float l2_eps;
    float q_scale;
    std::uint32_t ssm_a_is_log;
    std::uint32_t n_chunks;
    std::uint32_t gate_activation;
    std::uint32_t kv_head_repeat_interleave;
};

std::size_t align_up(std::size_t v, std::size_t align) {
    return (v + align - 1) & ~(align - 1);
}

std::vector<std::uint16_t> to_f16(const std::vector<float>& src) {
    std::vector<std::uint16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __fp16 h = static_cast<__fp16>(src[i]);
        std::uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof(bits));
        dst[i] = bits;
    }
    return dst;
}

struct TimingStats {
    double med = 0.0;
    double mn = 0.0;
};

TimingStats summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    const double med = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    return {med, v.front()};
}

struct Geometry {
    const char* name;
    GatedDeltaNetConfig cfg;
};

struct BenchBuffers {
    ZeroCopyBuffer qkv;
    ZeroCopyBuffer alpha;
    ZeroCopyBuffer beta;
    ZeroCopyBuffer gate;
    ZeroCopyBuffer out;
    ZeroCopyBuffer conv_w;
    ZeroCopyBuffer ssm_a;
    ZeroCopyBuffer ssm_dt;
    ZeroCopyBuffer ssm_norm;
    ZeroCopyBuffer conv_scratch;
    ZeroCopyBuffer wy_scratch;
    std::size_t off_q = 0, off_k = 0, off_u = 0, off_w = 0, off_a = 0, off_gamma = 0, off_gamma_tot = 0;
    std::size_t wy_bytes = 0;
    GatedDeltaNetState state;

    BenchBuffers(const GatedDeltaNetConfig& cfg, std::uint32_t n_tokens, std::mt19937& rng)
        : qkv(static_cast<std::size_t>(n_tokens) * cfg.qkv_dim() * sizeof(std::uint16_t)),
          alpha(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(std::uint16_t)),
          beta(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(std::uint16_t)),
          gate(static_cast<std::size_t>(n_tokens) * cfg.inner_size() * sizeof(std::uint16_t)),
          out(static_cast<std::size_t>(n_tokens) * cfg.inner_size() * sizeof(std::uint16_t)),
          conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel * sizeof(float)),
          ssm_a(static_cast<std::size_t>(cfg.n_v_heads) * sizeof(float)),
          ssm_dt(static_cast<std::size_t>(cfg.n_v_heads) * sizeof(float)),
          ssm_norm(static_cast<std::size_t>(cfg.d_head) * sizeof(float)),
          conv_scratch(static_cast<std::size_t>(n_tokens) * cfg.qkv_dim() * sizeof(float)),
          wy_scratch(16),
          state(cfg) {
        const std::uint32_t n_chunks = (n_tokens + kGdnChunkSize - 1u) / kGdnChunkSize;
        const std::size_t qk_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_k_heads * cfg.d_head * sizeof(float), 256);
        const std::size_t uw_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * cfg.d_head * sizeof(float), 256);
        const std::size_t a_bytes = align_up(static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * kGdnChunkSize * kGdnChunkSize * sizeof(float), 256);
        const std::size_t gamma_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(float), 256);
        const std::size_t gamma_tot_bytes = align_up(static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * sizeof(float), 256);
        off_q = 0;
        off_k = off_q + qk_bytes;
        off_u = off_k + qk_bytes;
        off_w = off_u + uw_bytes;
        off_a = off_w + uw_bytes;
        off_gamma = off_a + a_bytes;
        off_gamma_tot = off_gamma + gamma_bytes;
        wy_bytes = off_gamma_tot + gamma_tot_bytes;
        wy_scratch = ZeroCopyBuffer(wy_bytes);

        std::normal_distribution<float> dist(0.0f, 0.25f);
        std::uniform_real_distribution<float> a_dist(-2.0f, 0.5f);

        auto fill_f16 = [&](ZeroCopyBuffer& buf) {
            const std::size_t n = buf.size() / sizeof(std::uint16_t);
            std::vector<float> tmp(n);
            for (float& x : tmp) x = dist(rng);
            auto h = to_f16(tmp);
            std::memcpy(buf.contents(), h.data(), buf.size());
        };
        auto fill_f32 = [&](ZeroCopyBuffer& buf, float base, float scale, bool use_a) {
            const std::size_t n = buf.size() / sizeof(float);
            auto* dst = static_cast<float*>(buf.contents());
            for (std::size_t i = 0; i < n; ++i) {
                dst[i] = use_a ? a_dist(rng) : (base + scale * dist(rng));
            }
        };

        fill_f16(qkv);
        fill_f16(alpha);
        fill_f16(beta);
        fill_f16(gate);
        std::memset(out.contents(), 0, out.size());
        fill_f32(conv_w, 0.0f, 1.0f, false);
        fill_f32(ssm_a, 0.0f, 1.0f, true);
        fill_f32(ssm_dt, 0.0f, 1.0f, false);
        fill_f32(ssm_norm, 1.0f, 0.1f, false);
    }
};

TimingStats bench_full_forward(id<MTLCommandQueue> queue,
                               GatedDeltaNet& gdn,
                               const GatedDeltaNetConfig& cfg,
                               BenchBuffers& b,
                               std::uint32_t n_tokens,
                               int repeats_per_cb,
                               int trials) {
    auto run_once = [&]() {
        b.state.zero();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (int r = 0; r < repeats_per_cb; ++r) {
            gdn.forward_offset((__bridge void*)cb, cfg,
                               b.qkv.native_buffer(), 0,
                               b.alpha.native_buffer(), 0,
                               b.beta.native_buffer(), 0,
                               b.gate.native_buffer(), 0,
                               b.conv_w.native_buffer(), 0,
                               b.ssm_a.native_buffer(), 0,
                               b.ssm_dt.native_buffer(), 0,
                               b.ssm_norm.native_buffer(), 0,
                               b.state,
                               b.out.native_buffer(), 0,
                               n_tokens,
                               b.wy_scratch.native_buffer(), 0, b.wy_bytes);
        }
        [cb commit];
        [cb waitUntilCompleted];
        double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return gpu_ms / static_cast<double>(repeats_per_cb);
    };

    // Warmup
    (void)run_once();

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(trials));
    for (int t = 0; t < trials; ++t) {
        samples.push_back(run_once());
    }
    return summarize(std::move(samples));
}

TimingStats bench_single_pass(id<MTLCommandQueue> queue,
                         id<MTLComputePipelineState> pso,
                         const GatedDeltaNetConfig& cfg,
                         BenchBuffers& b,
                         std::uint32_t n_tokens,
                         int pass_id,
                         int repeats_per_cb,
                         int trials) {
    const std::uint32_t n_chunks = (n_tokens + kGdnChunkSize - 1u) / kGdnChunkSize;
    GdnParams params{
        cfg.n_k_heads,
        cfg.n_v_heads,
        cfg.d_head,
        cfg.conv_kernel,
        n_tokens,
        cfg.qkv_dim(),
        cfg.inner_size(),
        cfg.norm_eps,
        cfg.l2_eps,
        (cfg.q_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head))) : cfg.q_scale,
        cfg.ssm_a_is_log ? 1u : 0u,
        n_chunks,
        static_cast<std::uint32_t>(cfg.gate_activation),
        cfg.kv_head_repeat_interleave ? 1u : 0u,
    };

    id<MTLBuffer> wy_buf = (__bridge id<MTLBuffer>)b.wy_scratch.native_buffer();

    auto run_once = [&]() {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (int r = 0; r < repeats_per_cb; ++r) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            if (pass_id == 0) {
                [enc setBuffer:(__bridge id<MTLBuffer>)b.qkv.native_buffer() offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.conv_w.native_buffer() offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.state.conv_buffer() offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.conv_scratch.native_buffer() offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                const NSUInteger tg = (params.qkv_dim + 255u) / 256u;
                [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (pass_id == 1) {
                [enc setBuffer:(__bridge id<MTLBuffer>)b.conv_scratch.native_buffer() offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.alpha.native_buffer() offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.beta.native_buffer() offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.ssm_a.native_buffer() offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.ssm_dt.native_buffer() offset:0 atIndex:4];
                [enc setBuffer:wy_buf offset:b.off_q atIndex:5];
                [enc setBuffer:wy_buf offset:b.off_k atIndex:6];
                [enc setBuffer:wy_buf offset:b.off_u atIndex:7];
                [enc setBuffer:wy_buf offset:b.off_w atIndex:8];
                [enc setBuffer:wy_buf offset:b.off_a atIndex:9];
                [enc setBuffer:wy_buf offset:b.off_gamma atIndex:10];
                [enc setBuffer:wy_buf offset:b.off_gamma_tot atIndex:11];
                [enc setBytes:&params length:sizeof(params) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(n_chunks, cfg.n_v_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (pass_id == 2) {
                [enc setBuffer:wy_buf offset:b.off_q atIndex:0];
                [enc setBuffer:wy_buf offset:b.off_k atIndex:1];
                [enc setBuffer:wy_buf offset:b.off_u atIndex:2];
                [enc setBuffer:wy_buf offset:b.off_w atIndex:3];
                [enc setBuffer:wy_buf offset:b.off_a atIndex:4];
                [enc setBuffer:wy_buf offset:b.off_gamma atIndex:5];
                [enc setBuffer:wy_buf offset:b.off_gamma_tot atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.state.ssm_buffer() offset:0 atIndex:7];
                [enc setBytes:&params length:sizeof(params) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, cfg.d_head / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setBuffer:wy_buf offset:b.off_u atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.gate.native_buffer() offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.ssm_norm.native_buffer() offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)b.out.native_buffer() offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 3u) / 4u, cfg.n_v_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        double gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return gpu_ms / static_cast<double>(repeats_per_cb);
    };

    (void)run_once();
    std::vector<double> samples;
    for (int t = 0; t < trials; ++t) {
        samples.push_back(run_once());
    }
    return summarize(std::move(samples));
}

} // namespace

int main() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];

    ShaderLibraryOptions opts;
    opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
    opts.no_shader_cache = true;
    ShaderRuntime runtime((__bridge void*)device, std::move(opts));
    GatedDeltaNet gdn((__bridge void*)device, runtime);

    const char* pso_names[4] = {
        "gdn_conv1d_silu",
        "gdn_chunk_prep",
        "gdn_chunk_scan_wy",
        "gdn_rmsnorm_gate",
    };
    id<MTLComputePipelineState> psos[4];
    std::printf("Device: %s\n", [[device name] UTF8String]);
    for (int i = 0; i < 4; ++i) {
        psos[i] = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline(pso_names[i]);
        std::printf("PSO %-20s maxThreads=%4lu simdWidth=%2lu staticTGMem=%6lu B\n",
                    pso_names[i],
                    static_cast<unsigned long>([psos[i] maxTotalThreadsPerThreadgroup]),
                    static_cast<unsigned long>([psos[i] threadExecutionWidth]),
                    static_cast<unsigned long>([psos[i] staticThreadgroupMemoryLength]));
    }
    std::printf("\n");

    Geometry geometries[3];
    geometries[0].name = "Qwen3.5/3.6 (16K/32V d=128 SiLU wrap)";
    geometries[0].cfg.n_k_heads = 16;
    geometries[0].cfg.n_v_heads = 32;
    geometries[0].cfg.d_head = 128;
    geometries[0].cfg.conv_kernel = 4;
    geometries[0].cfg.gate_activation = GdnGateActivation::Silu;
    geometries[0].cfg.kv_head_repeat_interleave = false;

    geometries[1].name = "Qwen4       (16K/32V d=128 Sigmoid wrap)";
    geometries[1].cfg = geometries[0].cfg;
    geometries[1].cfg.gate_activation = GdnGateActivation::Sigmoid;

    geometries[2].name = "Qwen3-Next  (16K/32V d=128 SiLU interleave)";
    geometries[2].cfg = geometries[0].cfg;
    geometries[2].cfg.kv_head_repeat_interleave = true;

    std::mt19937 rng(12345);

    std::printf("%-44s %8s %9s %9s | %8s %8s %8s %8s\n",
                "Geometry", "n_tokens", "med_ms", "min_ms", "conv1d", "prep", "scan_wy", "rmsnorm");
    std::printf("-------------------------------------------------------------------------------------------------------------\n");

    for (const auto& g : geometries) {
        for (std::uint32_t n_tokens : {1024u, 2048u}) {
            BenchBuffers buf(g.cfg, n_tokens, rng);
            const int reps = (n_tokens == 1024u) ? 4 : 2;
            const int trials = 7;

            const TimingStats full = bench_full_forward(queue, gdn, g.cfg, buf, n_tokens, reps, trials);
            // Seed valid data before per-pass timing
            TimingStats p_ms[4];
            for (int p = 0; p < 4; ++p) {
                p_ms[p] = bench_single_pass(queue, psos[p], g.cfg, buf, n_tokens, p, reps, trials);
            }
            std::printf("%-44s %8u %9.3f %9.3f | %8.3f %8.3f %8.3f %8.3f\n",
                        g.name, n_tokens, full.med, full.mn,
                        p_ms[0].mn, p_ms[1].mn, p_ms[2].mn, p_ms[3].mn);
            std::fflush(stdout);
        }
    }

    return 0;
}
