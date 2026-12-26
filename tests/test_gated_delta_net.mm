#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace m1infer::metal;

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

std::vector<float> from_f16(const std::uint16_t* src, std::size_t n) {
    std::vector<float> dst(n);
    for (std::size_t i = 0; i < n; ++i) {
        __fp16 h;
        std::memcpy(&h, &src[i], sizeof(h));
        dst[i] = static_cast<float>(h);
    }
    return dst;
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float softplus(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float gate_act(float x, GdnGateActivation mode) {
    return (mode == GdnGateActivation::Sigmoid) ? sigmoid(x) : silu(x);
}

struct CpuGdnState {
    std::vector<float> conv_state; // [conv_history_len, qkv_dim]
    std::vector<float> ssm_state;  // [n_v_heads, d_head, d_head]

    explicit CpuGdnState(const GatedDeltaNetConfig& cfg)
        : conv_state(static_cast<std::size_t>(cfg.conv_history_len()) * cfg.qkv_dim(), 0.0f),
          ssm_state(static_cast<std::size_t>(cfg.n_v_heads) * cfg.d_head * cfg.d_head, 0.0f) {}
};

// Independent CPU FP32 step-by-step GatedDeltaNet recurrence reference.
std::vector<float> cpu_gdn_step_by_step(const GatedDeltaNetConfig& cfg,
                                        const std::vector<float>& qkv_f32,
                                        const std::vector<float>& alpha_f32,
                                        const std::vector<float>& beta_f32,
                                        const std::vector<float>& gate_f32,
                                        const std::vector<float>& conv_weight_f32,
                                        const std::vector<float>& ssm_a_f32,
                                        const std::vector<float>& ssm_dt_bias_f32,
                                        const std::vector<float>& ssm_norm_weight_f32,
                                        CpuGdnState& state,
                                        std::uint32_t n_tokens) {
    const std::uint32_t qkv_dim = cfg.qkv_dim();
    const std::uint32_t inner_size = cfg.inner_size();
    const std::uint32_t K = cfg.conv_kernel;
    const std::uint32_t hist = cfg.conv_history_len();
    const float q_scale = (cfg.q_scale == 0.0f)
                              ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head)))
                              : cfg.q_scale;

    std::vector<float> out(static_cast<std::size_t>(n_tokens) * inner_size, 0.0f);
    std::vector<float> conv_x(qkv_dim, 0.0f);

    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const float* cur_qkv = &qkv_f32[static_cast<std::size_t>(t) * qkv_dim];

        // 1. Causal conv1d + SiLU
        for (std::uint32_t c = 0; c < qkv_dim; ++c) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < K; ++k) {
                float val = 0.0f;
                if (k < hist) {
                    // hist - 1 - k steps back in conv_state
                    val = state.conv_state[static_cast<std::size_t>(k) * qkv_dim + c];
                } else {
                    val = cur_qkv[c];
                }
                acc += val * conv_weight_f32[static_cast<std::size_t>(c) * K + k];
            }
            conv_x[c] = silu(acc);
        }

        // Shift conv_state by 1 token
        if (hist > 0) {
            for (std::uint32_t h = 0; h + 1 < hist; ++h) {
                std::memcpy(&state.conv_state[static_cast<std::size_t>(h) * qkv_dim],
                            &state.conv_state[static_cast<std::size_t>(h + 1) * qkv_dim],
                            qkv_dim * sizeof(float));
            }
            std::memcpy(&state.conv_state[static_cast<std::size_t>(hist - 1) * qkv_dim],
                        cur_qkv,
                        qkv_dim * sizeof(float));
        }

        // 2. Per-V-head delta rule recurrence + RMSNorm + SiLU(gate)
        const std::uint32_t k_offset = cfg.n_k_heads * cfg.d_head;
        const std::uint32_t v_offset = 2 * cfg.n_k_heads * cfg.d_head;

        for (std::uint32_t vh = 0; vh < cfg.n_v_heads; ++vh) {
            const std::uint32_t kh = cfg.kv_head_repeat_interleave
                                         ? vh / (cfg.n_v_heads / cfg.n_k_heads)
                                         : vh % cfg.n_k_heads;
            const float* q_raw = &conv_x[kh * cfg.d_head];
            const float* k_raw = &conv_x[k_offset + kh * cfg.d_head];
            const float* v_vec = &conv_x[v_offset + vh * cfg.d_head];

            // L2-norm Q and K
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (std::uint32_t i = 0; i < cfg.d_head; ++i) {
                q_ss += q_raw[i] * q_raw[i];
                k_ss += k_raw[i] * k_raw[i];
            }
            const float q_inv = q_scale / std::sqrt(q_ss + cfg.l2_eps);
            const float k_inv = 1.0f / std::sqrt(k_ss + cfg.l2_eps);

            std::vector<float> q_norm(cfg.d_head);
            std::vector<float> k_norm(cfg.d_head);
            for (std::uint32_t i = 0; i < cfg.d_head; ++i) {
                q_norm[i] = q_raw[i] * q_inv;
                k_norm[i] = k_raw[i] * k_inv;
            }

            const float a_val = alpha_f32[static_cast<std::size_t>(t) * cfg.n_v_heads + vh];
            const float b_val = beta_f32[static_cast<std::size_t>(t) * cfg.n_v_heads + vh];
            const float a_exp = cfg.ssm_a_is_log ? -std::exp(ssm_a_f32[vh]) : ssm_a_f32[vh];
            const float g = a_exp * softplus(a_val + ssm_dt_bias_f32[vh]);
            const float exp_g = std::exp(g);
            const float beta = sigmoid(b_val);

            float* S = &state.ssm_state[static_cast<std::size_t>(vh) * cfg.d_head * cfg.d_head];

            std::vector<float> o_vec(cfg.d_head, 0.0f);
            for (std::uint32_t j = 0; j < cfg.d_head; ++j) {
                float sk = 0.0f;
                for (std::uint32_t i = 0; i < cfg.d_head; ++i) {
                    S[i * cfg.d_head + j] *= exp_g;
                    sk += S[i * cfg.d_head + j] * k_norm[i];
                }
                const float delta = beta * (v_vec[j] - sk);
                float o_j = 0.0f;
                for (std::uint32_t i = 0; i < cfg.d_head; ++i) {
                    const float s_new = S[i * cfg.d_head + j] + k_norm[i] * delta;
                    S[i * cfg.d_head + j] = s_new;
                    o_j += s_new * q_norm[i];
                }
                o_vec[j] = o_j;
            }

            // RMSNorm + SiLU(gate)
            float o_ss = 0.0f;
            for (std::uint32_t j = 0; j < cfg.d_head; ++j) {
                o_ss += o_vec[j] * o_vec[j];
            }
            const float rms_inv = 1.0f / std::sqrt(o_ss / static_cast<float>(cfg.d_head) + cfg.norm_eps);
            const float* g_ptr = &gate_f32[(static_cast<std::size_t>(t) * cfg.n_v_heads + vh) * cfg.d_head];
            float* out_ptr = &out[(static_cast<std::size_t>(t) * cfg.n_v_heads + vh) * cfg.d_head];
            for (std::uint32_t j = 0; j < cfg.d_head; ++j) {
                out_ptr[j] = (o_vec[j] * rms_inv * ssm_norm_weight_f32[j]) * gate_act(g_ptr[j], cfg.gate_activation);
            }
        }
    }
    return out;
}

// GPU stores ssm_state transposed as S^T[vh, j, i]; CPU reference stores S[vh, i, j].
float max_ssm_state_error(const GatedDeltaNetConfig& cfg,
                          const float* gpu_ssm_transposed,
                          const std::vector<float>& cpu_ssm_row_major) {
    float max_err = 0.0f;
    const std::size_t D = cfg.d_head;
    for (std::size_t vh = 0; vh < cfg.n_v_heads; ++vh) {
        const std::size_t base = vh * D * D;
        for (std::size_t i = 0; i < D; ++i) {
            for (std::size_t j = 0; j < D; ++j) {
                max_err = std::max(max_err,
                                   std::abs(gpu_ssm_transposed[base + j * D + i] -
                                            cpu_ssm_row_major[base + i * D + j]));
            }
        }
    }
    return max_err;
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

struct GdnInputs {
    ZeroCopyBuffer qkv_buf;
    ZeroCopyBuffer alpha_buf;
    ZeroCopyBuffer beta_buf;
    ZeroCopyBuffer gate_buf;
    ZeroCopyBuffer out_buf;

    std::vector<float> qkv_f32;
    std::vector<float> alpha_f32;
    std::vector<float> beta_f32;
    std::vector<float> gate_f32;

    static GdnInputs make_random(const GatedDeltaNetConfig& cfg, std::uint32_t n_tokens, std::mt19937& rng) {
        std::normal_distribution<float> dist(0.0f, 0.3f);
        auto fill = [&](std::size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = dist(rng);
            auto h = to_f16(v);
            auto roundtrip = from_f16(h.data(), h.size());
            return std::pair{std::move(h), std::move(roundtrip)};
        };

        auto [qkv_h, qkv_r] = fill(static_cast<std::size_t>(n_tokens) * cfg.qkv_dim());
        auto [alpha_h, alpha_r] = fill(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads);
        auto [beta_h, beta_r] = fill(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads);
        auto [gate_h, gate_r] = fill(static_cast<std::size_t>(n_tokens) * cfg.inner_size());

        GdnInputs inp{
            ZeroCopyBuffer(qkv_h.size() * sizeof(std::uint16_t)),
            ZeroCopyBuffer(alpha_h.size() * sizeof(std::uint16_t)),
            ZeroCopyBuffer(beta_h.size() * sizeof(std::uint16_t)),
            ZeroCopyBuffer(gate_h.size() * sizeof(std::uint16_t)),
            ZeroCopyBuffer(gate_h.size() * sizeof(std::uint16_t)),
            std::move(qkv_r),
            std::move(alpha_r),
            std::move(beta_r),
            std::move(gate_r),
        };
        std::memcpy(inp.qkv_buf.contents(), qkv_h.data(), qkv_h.size() * sizeof(std::uint16_t));
        std::memcpy(inp.alpha_buf.contents(), alpha_h.data(), alpha_h.size() * sizeof(std::uint16_t));
        std::memcpy(inp.beta_buf.contents(), beta_h.data(), beta_h.size() * sizeof(std::uint16_t));
        std::memcpy(inp.gate_buf.contents(), gate_h.data(), gate_h.size() * sizeof(std::uint16_t));
        std::memset(inp.out_buf.contents(), 0, inp.out_buf.size());
        return inp;
    }
};

} // namespace

TEST_CASE("GatedDeltaNet multi-chunk prefill + decode matches CPU FP32 step-by-step recurrence") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 16;
    cfg.n_v_heads = 32;
    cfg.d_head = 128;
    cfg.conv_kernel = 4;

    std::mt19937 rng(777);
    std::normal_distribution<float> w_dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> a_dist(-2.0f, 0.5f);

    std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
    for (float& x : conv_w) x = w_dist(rng);
    std::vector<float> ssm_a(cfg.n_v_heads);
    for (float& x : ssm_a) x = a_dist(rng);
    std::vector<float> ssm_dt_bias(cfg.n_v_heads);
    for (float& x : ssm_dt_bias) x = w_dist(rng);
    std::vector<float> ssm_norm_w(cfg.d_head, 1.0f);
    for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

    ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
    ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
    ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
    ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
    std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
    std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
    std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
    std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

    GatedDeltaNetState gpu_state(cfg);
    CpuGdnState cpu_state(cfg);

    // Run 3 chunks: 17 tokens, 25 tokens, and 1 decode token.
    for (std::uint32_t chunk_len : {17u, 25u, 1u}) {
        auto inp = GdnInputs::make_random(cfg, chunk_len, rng);
        auto expected = cpu_gdn_step_by_step(
            cfg, inp.qkv_f32, inp.alpha_f32, inp.beta_f32, inp.gate_f32,
            conv_w, ssm_a, ssm_dt_bias, ssm_norm_w, cpu_state, chunk_len);

        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        gdn.forward((__bridge void*)cb,
                    cfg,
                    inp.qkv_buf.native_buffer(),
                    inp.alpha_buf.native_buffer(),
                    inp.beta_buf.native_buffer(),
                    inp.gate_buf.native_buffer(),
                    conv_w_buf.native_buffer(),
                    ssm_a_buf.native_buffer(),
                    ssm_dt_buf.native_buffer(),
                    ssm_norm_buf.native_buffer(),
                    gpu_state,
                    inp.out_buf.native_buffer(),
                    chunk_len);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

        auto actual = from_f16(static_cast<const std::uint16_t*>(inp.out_buf.contents()), expected.size());
        float max_err = 0.0f;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
        }
        CHECK(max_err < 3.0e-3f);
    }

    // Verify final FP32 conv_state and ssm_state match CPU FP32 reference.
    float max_conv_err = 0.0f;
    for (std::size_t i = 0; i < cpu_state.conv_state.size(); ++i) {
        max_conv_err = std::max(max_conv_err, std::abs(gpu_state.conv_ptr()[i] - cpu_state.conv_state[i]));
    }
    CHECK(max_conv_err < 1.0e-5f);

    float max_ssm_err = max_ssm_state_error(cfg, gpu_state.ssm_ptr(), cpu_state.ssm_state);
    CHECK(max_ssm_err < 1.0e-4f);
}

TEST_CASE("GatedDeltaNet chunkwise WY prefill across exact, partial, and multi-chunk boundaries") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    for (std::uint32_t d_head : {64u, 128u}) {
        for (bool a_is_log : {true, false}) {
            for (bool repeat_kv_heads : {false, true}) {
                GatedDeltaNetConfig cfg;
                cfg.n_k_heads = 4;
                cfg.n_v_heads = 8;
                cfg.d_head = d_head;
                cfg.conv_kernel = 4;
                cfg.ssm_a_is_log = a_is_log;
                cfg.kv_head_repeat_interleave = repeat_kv_heads;

                std::mt19937 rng(1234 + d_head + (a_is_log ? 1 : 0) + (repeat_kv_heads ? 2 : 0));
                std::normal_distribution<float> w_dist(0.0f, 0.25f);
                std::uniform_real_distribution<float> a_dist(a_is_log ? -2.0f : -1.5f,
                                                             a_is_log ? 0.5f : -0.05f);

                std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
                for (float& x : conv_w) x = w_dist(rng);
                std::vector<float> ssm_a(cfg.n_v_heads);
                for (float& x : ssm_a) x = a_dist(rng);
                std::vector<float> ssm_dt_bias(cfg.n_v_heads);
                for (float& x : ssm_dt_bias) x = w_dist(rng);
                std::vector<float> ssm_norm_w(cfg.d_head);
                for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

                ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
                ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
                ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
                ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
                std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
                std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
                std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
                std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

                GatedDeltaNetState gpu_state(cfg);
                CpuGdnState cpu_state(cfg);

                // Test exact chunk (64), multi-chunk with partial tail (193 = 3*64 + 1),
                // partial chunk (33), and single-token decode (1).
                for (std::uint32_t chunk_len : {64u, 193u, 33u, 1u}) {
                    auto inp = GdnInputs::make_random(cfg, chunk_len, rng);
                    auto expected = cpu_gdn_step_by_step(
                        cfg, inp.qkv_f32, inp.alpha_f32, inp.beta_f32, inp.gate_f32,
                        conv_w, ssm_a, ssm_dt_bias, ssm_norm_w, cpu_state, chunk_len);

                    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                    gdn.forward((__bridge void*)cb,
                                cfg,
                                inp.qkv_buf.native_buffer(),
                                inp.alpha_buf.native_buffer(),
                                inp.beta_buf.native_buffer(),
                                inp.gate_buf.native_buffer(),
                                conv_w_buf.native_buffer(),
                                ssm_a_buf.native_buffer(),
                                ssm_dt_buf.native_buffer(),
                                ssm_norm_buf.native_buffer(),
                                gpu_state,
                                inp.out_buf.native_buffer(),
                                chunk_len);
                    [cb commit];
                    [cb waitUntilCompleted];
                    REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

                    auto actual = from_f16(static_cast<const std::uint16_t*>(inp.out_buf.contents()), expected.size());
                    float max_err = 0.0f;
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
                    }
                    CHECK(max_err < 3.0e-3f);
                }

                float max_conv_err = 0.0f;
                for (std::size_t i = 0; i < cpu_state.conv_state.size(); ++i) {
                    max_conv_err = std::max(max_conv_err, std::abs(gpu_state.conv_ptr()[i] - cpu_state.conv_state[i]));
                }
                CHECK(max_conv_err < 1.0e-5f);

                float max_ssm_err = max_ssm_state_error(cfg, gpu_state.ssm_ptr(), cpu_state.ssm_state);
                CHECK(max_ssm_err < 2.0e-4f);
            }
        }
    }
}

TEST_CASE("GatedDeltaNet FP32 Prefix Checkpoint save/resume branching equivalence") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 16;
    cfg.n_v_heads = 32;
    cfg.d_head = 128;
    cfg.conv_kernel = 4;

    std::mt19937 rng(999);
    std::normal_distribution<float> w_dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> a_dist(-2.0f, 0.5f);

    std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
    for (float& x : conv_w) x = w_dist(rng);
    std::vector<float> ssm_a(cfg.n_v_heads);
    for (float& x : ssm_a) x = a_dist(rng);
    std::vector<float> ssm_dt_bias(cfg.n_v_heads);
    for (float& x : ssm_dt_bias) x = w_dist(rng);
    std::vector<float> ssm_norm_w(cfg.d_head);
    for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

    ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
    ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
    ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
    ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
    std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
    std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
    std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
    std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

    auto run_chunk = [&](GdnInputs& inp, GatedDeltaNetState& st, std::uint32_t n_tok) {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        gdn.forward((__bridge void*)cb,
                    cfg,
                    inp.qkv_buf.native_buffer(),
                    inp.alpha_buf.native_buffer(),
                    inp.beta_buf.native_buffer(),
                    inp.gate_buf.native_buffer(),
                    conv_w_buf.native_buffer(),
                    ssm_a_buf.native_buffer(),
                    ssm_dt_buf.native_buffer(),
                    ssm_norm_buf.native_buffer(),
                    st,
                    inp.out_buf.native_buffer(),
                    n_tok);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
    };

    const std::uint32_t prefix_len = 32;
    const std::uint32_t suffix_a_len = 20;
    const std::uint32_t suffix_b_len = 19;

    auto prefix_inp = GdnInputs::make_random(cfg, prefix_len, rng);
    auto suffix_a_inp = GdnInputs::make_random(cfg, suffix_a_len, rng);
    auto suffix_b_inp = GdnInputs::make_random(cfg, suffix_b_len, rng);
    auto decode_b_inp = GdnInputs::make_random(cfg, 1, rng);

    // 1. Run shared prefix and save FP32 Prefix Checkpoint.
    GatedDeltaNetState state_a(cfg);
    run_chunk(prefix_inp, state_a, prefix_len);
    GatedDeltaNetState checkpoint = state_a.clone();

    // 2. Diverge on Branch A (mutates state_a away from checkpoint).
    run_chunk(suffix_a_inp, state_a, suffix_a_len);

    // 3. Resume Branch B from checkpoint (prefill suffix_b + 1 decode token).
    GatedDeltaNetState state_b_resumed = checkpoint.clone();
    run_chunk(suffix_b_inp, state_b_resumed, suffix_b_len);
    run_chunk(decode_b_inp, state_b_resumed, 1);

    std::vector<std::uint16_t> resumed_decode_out(cfg.inner_size());
    std::memcpy(resumed_decode_out.data(),
                decode_b_inp.out_buf.contents(),
                resumed_decode_out.size() * sizeof(std::uint16_t));

    // 4. Run full Branch B sequence from token zero (fresh state).
    GatedDeltaNetState state_b_full(cfg);
    run_chunk(prefix_inp, state_b_full, prefix_len);
    run_chunk(suffix_b_inp, state_b_full, suffix_b_len);
    std::memset(decode_b_inp.out_buf.contents(), 0, decode_b_inp.out_buf.size());
    run_chunk(decode_b_inp, state_b_full, 1);

    // Verify bit-exact equivalence on output, conv_state, and ssm_state.
    CHECK(std::memcmp(resumed_decode_out.data(),
                      decode_b_inp.out_buf.contents(),
                      resumed_decode_out.size() * sizeof(std::uint16_t)) == 0);
    CHECK(std::memcmp(state_b_resumed.conv_ptr(),
                      state_b_full.conv_ptr(),
                      state_b_full.conv_bytes()) == 0);
    CHECK(std::memcmp(state_b_resumed.ssm_ptr(),
                      state_b_full.ssm_ptr(),
                      state_b_full.ssm_bytes()) == 0);
}

TEST_CASE("GatedDeltaNet multi-chunk Prefix Checkpoint resume and split-vs-contiguous equivalence") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 8;
    cfg.n_v_heads = 16;
    cfg.d_head = 128;
    cfg.conv_kernel = 4;

    std::mt19937 rng(2026);
    std::normal_distribution<float> w_dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> a_dist(-2.0f, 0.5f);

    std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
    for (float& x : conv_w) x = w_dist(rng);
    std::vector<float> ssm_a(cfg.n_v_heads);
    for (float& x : ssm_a) x = a_dist(rng);
    std::vector<float> ssm_dt_bias(cfg.n_v_heads);
    for (float& x : ssm_dt_bias) x = w_dist(rng);
    std::vector<float> ssm_norm_w(cfg.d_head);
    for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

    ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
    ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
    ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
    ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
    std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
    std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
    std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
    std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

    auto run_chunk = [&](GdnInputs& inp, GatedDeltaNetState& st, std::uint32_t n_tok) {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        gdn.forward((__bridge void*)cb,
                    cfg,
                    inp.qkv_buf.native_buffer(),
                    inp.alpha_buf.native_buffer(),
                    inp.beta_buf.native_buffer(),
                    inp.gate_buf.native_buffer(),
                    conv_w_buf.native_buffer(),
                    ssm_a_buf.native_buffer(),
                    ssm_dt_buf.native_buffer(),
                    ssm_norm_buf.native_buffer(),
                    st,
                    inp.out_buf.native_buffer(),
                    n_tok);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
    };

    // Non-chunk-aligned multi-chunk prefix (100 = 64 + 36) + multi-chunk suffix (70 = 64 + 6) + decode (1)
    const std::uint32_t prefix_len = 100;
    const std::uint32_t suffix_a_len = 65;
    const std::uint32_t suffix_b_len = 70;

    auto prefix_inp = GdnInputs::make_random(cfg, prefix_len, rng);
    auto suffix_a_inp = GdnInputs::make_random(cfg, suffix_a_len, rng);
    auto suffix_b_inp = GdnInputs::make_random(cfg, suffix_b_len, rng);
    auto decode_b_inp = GdnInputs::make_random(cfg, 1, rng);

    GatedDeltaNetState state_a(cfg);
    run_chunk(prefix_inp, state_a, prefix_len);
    GatedDeltaNetState checkpoint = state_a.clone();
    run_chunk(suffix_a_inp, state_a, suffix_a_len);

    GatedDeltaNetState state_b_resumed = checkpoint.clone();
    run_chunk(suffix_b_inp, state_b_resumed, suffix_b_len);
    run_chunk(decode_b_inp, state_b_resumed, 1);

    std::vector<std::uint16_t> resumed_decode_out(cfg.inner_size());
    std::memcpy(resumed_decode_out.data(),
                decode_b_inp.out_buf.contents(),
                resumed_decode_out.size() * sizeof(std::uint16_t));

    GatedDeltaNetState state_b_full(cfg);
    run_chunk(prefix_inp, state_b_full, prefix_len);
    run_chunk(suffix_b_inp, state_b_full, suffix_b_len);
    std::memset(decode_b_inp.out_buf.contents(), 0, decode_b_inp.out_buf.size());
    run_chunk(decode_b_inp, state_b_full, 1);

    CHECK(std::memcmp(resumed_decode_out.data(),
                      decode_b_inp.out_buf.contents(),
                      resumed_decode_out.size() * sizeof(std::uint16_t)) == 0);
    CHECK(std::memcmp(state_b_resumed.conv_ptr(),
                      state_b_full.conv_ptr(),
                      state_b_full.conv_bytes()) == 0);
    CHECK(std::memcmp(state_b_resumed.ssm_ptr(),
                      state_b_full.ssm_ptr(),
                      state_b_full.ssm_bytes()) == 0);

    // Also compare split (prefix_len + suffix_b_len) vs single contiguous forward (170 tokens)
    const std::uint32_t total_len = prefix_len + suffix_b_len;
    GdnInputs contig_inp{
        ZeroCopyBuffer(static_cast<std::size_t>(total_len) * cfg.qkv_dim() * sizeof(std::uint16_t)),
        ZeroCopyBuffer(static_cast<std::size_t>(total_len) * cfg.n_v_heads * sizeof(std::uint16_t)),
        ZeroCopyBuffer(static_cast<std::size_t>(total_len) * cfg.n_v_heads * sizeof(std::uint16_t)),
        ZeroCopyBuffer(static_cast<std::size_t>(total_len) * cfg.inner_size() * sizeof(std::uint16_t)),
        ZeroCopyBuffer(static_cast<std::size_t>(total_len) * cfg.inner_size() * sizeof(std::uint16_t)),
        {}, {}, {}, {},
    };
    auto concat_buf = [](ZeroCopyBuffer& dst, const ZeroCopyBuffer& a, std::size_t a_bytes,
                         const ZeroCopyBuffer& b, std::size_t b_bytes) {
        std::memcpy(dst.contents(), a.contents(), a_bytes);
        std::memcpy(static_cast<std::uint8_t*>(dst.contents()) + a_bytes, b.contents(), b_bytes);
    };
    concat_buf(contig_inp.qkv_buf,
               prefix_inp.qkv_buf, static_cast<std::size_t>(prefix_len) * cfg.qkv_dim() * sizeof(std::uint16_t),
               suffix_b_inp.qkv_buf, static_cast<std::size_t>(suffix_b_len) * cfg.qkv_dim() * sizeof(std::uint16_t));
    concat_buf(contig_inp.alpha_buf,
               prefix_inp.alpha_buf, static_cast<std::size_t>(prefix_len) * cfg.n_v_heads * sizeof(std::uint16_t),
               suffix_b_inp.alpha_buf, static_cast<std::size_t>(suffix_b_len) * cfg.n_v_heads * sizeof(std::uint16_t));
    concat_buf(contig_inp.beta_buf,
               prefix_inp.beta_buf, static_cast<std::size_t>(prefix_len) * cfg.n_v_heads * sizeof(std::uint16_t),
               suffix_b_inp.beta_buf, static_cast<std::size_t>(suffix_b_len) * cfg.n_v_heads * sizeof(std::uint16_t));
    concat_buf(contig_inp.gate_buf,
               prefix_inp.gate_buf, static_cast<std::size_t>(prefix_len) * cfg.inner_size() * sizeof(std::uint16_t),
               suffix_b_inp.gate_buf, static_cast<std::size_t>(suffix_b_len) * cfg.inner_size() * sizeof(std::uint16_t));
    std::memset(contig_inp.out_buf.contents(), 0, contig_inp.out_buf.size());

    GatedDeltaNetState state_contig(cfg);
    run_chunk(contig_inp, state_contig, total_len);
    run_chunk(decode_b_inp, state_contig, 1);

    auto out_contig = from_f16(static_cast<const std::uint16_t*>(decode_b_inp.out_buf.contents()), cfg.inner_size());
    auto out_resumed = from_f16(resumed_decode_out.data(), cfg.inner_size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < out_contig.size(); ++i) {
        dot += static_cast<double>(out_contig[i]) * out_resumed[i];
        na += static_cast<double>(out_contig[i]) * out_contig[i];
        nb += static_cast<double>(out_resumed[i]) * out_resumed[i];
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    CHECK(cos_sim >= 0.99999);

    float max_ssm_err = 0.0f;
    for (std::size_t i = 0; i < state_contig.ssm_bytes() / sizeof(float); ++i) {
        max_ssm_err = std::max(max_ssm_err, std::abs(state_contig.ssm_ptr()[i] - state_b_resumed.ssm_ptr()[i]));
    }
    CHECK(max_ssm_err < 1.0e-4f);
}

TEST_CASE("GatedDeltaNet Qwen3.5-4B shape (16K/32V d=128) 256-tok parity and 2048-tok prefill") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 16;
    cfg.n_v_heads = 32;
    cfg.d_head = 128;
    cfg.conv_kernel = 4;

    std::mt19937 rng(4242);
    std::normal_distribution<float> w_dist(0.0f, 0.2f);
    std::uniform_real_distribution<float> a_dist(-2.0f, 0.5f);

    std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
    for (float& x : conv_w) x = w_dist(rng);
    std::vector<float> ssm_a(cfg.n_v_heads);
    for (float& x : ssm_a) x = a_dist(rng);
    std::vector<float> ssm_dt_bias(cfg.n_v_heads);
    for (float& x : ssm_dt_bias) x = w_dist(rng);
    std::vector<float> ssm_norm_w(cfg.d_head);
    for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

    ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
    ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
    ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
    ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
    std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
    std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
    std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
    std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

    // 1. 256-token parity against CPU reference
    {
        const std::uint32_t n_tok = 256;
        auto inp = GdnInputs::make_random(cfg, n_tok, rng);
        CpuGdnState cpu_state(cfg);
        auto expected = cpu_gdn_step_by_step(
            cfg, inp.qkv_f32, inp.alpha_f32, inp.beta_f32, inp.gate_f32,
            conv_w, ssm_a, ssm_dt_bias, ssm_norm_w, cpu_state, n_tok);

        GatedDeltaNetState gpu_state(cfg);
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        gdn.forward((__bridge void*)cb,
                    cfg,
                    inp.qkv_buf.native_buffer(),
                    inp.alpha_buf.native_buffer(),
                    inp.beta_buf.native_buffer(),
                    inp.gate_buf.native_buffer(),
                    conv_w_buf.native_buffer(),
                    ssm_a_buf.native_buffer(),
                    ssm_dt_buf.native_buffer(),
                    ssm_norm_buf.native_buffer(),
                    gpu_state,
                    inp.out_buf.native_buffer(),
                    n_tok);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

        auto actual = from_f16(static_cast<const std::uint16_t*>(inp.out_buf.contents()), expected.size());
        float max_err = 0.0f;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
        }
        CHECK(max_err < 3.0e-3f);

        float max_ssm_err = max_ssm_state_error(cfg, gpu_state.ssm_ptr(), cpu_state.ssm_state);
        CHECK(max_ssm_err < 2.0e-4f);
    }

    // 2. 2048-token prefill timing & finite-output check
    {
        const std::uint32_t n_tok = 2048;
        auto inp = GdnInputs::make_random(cfg, n_tok, rng);
        GatedDeltaNetState gpu_state(cfg);

        // Warmup
        {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            gdn.forward((__bridge void*)cb, cfg,
                        inp.qkv_buf.native_buffer(), inp.alpha_buf.native_buffer(),
                        inp.beta_buf.native_buffer(), inp.gate_buf.native_buffer(),
                        conv_w_buf.native_buffer(), ssm_a_buf.native_buffer(),
                        ssm_dt_buf.native_buffer(), ssm_norm_buf.native_buffer(),
                        gpu_state, inp.out_buf.native_buffer(), n_tok);
            [cb commit];
            [cb waitUntilCompleted];
            REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
        }

        gpu_state.zero();
        const auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        gdn.forward((__bridge void*)cb, cfg,
                    inp.qkv_buf.native_buffer(), inp.alpha_buf.native_buffer(),
                    inp.beta_buf.native_buffer(), inp.gate_buf.native_buffer(),
                    conv_w_buf.native_buffer(), ssm_a_buf.native_buffer(),
                    ssm_dt_buf.native_buffer(), ssm_norm_buf.native_buffer(),
                    gpu_state, inp.out_buf.native_buffer(), n_tok);
        [cb commit];
        [cb waitUntilCompleted];
        const auto t1 = std::chrono::steady_clock::now();
        REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        MESSAGE("GatedDeltaNet 2048-token chunkwise WY prefill (16K/32V d=128): " << ms << " ms");

        auto actual = from_f16(static_cast<const std::uint16_t*>(inp.out_buf.contents()),
                               static_cast<std::size_t>(n_tok) * cfg.inner_size());
        bool all_finite = true;
        for (float v : actual) {
            if (!std::isfinite(v)) {
                all_finite = false;
                break;
            }
        }
        CHECK(all_finite);
    }
}

TEST_CASE("GatedDeltaNet decode parity (M=1..4, multi-step, SiLU and Sigmoid) and latency") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    // Cover both Qwen3.5/3.6 (SiLU) and Qwen4 (Sigmoid) with real 16K/32V d=128 geometry.
    for (GdnGateActivation gate_mode : {GdnGateActivation::Silu, GdnGateActivation::Sigmoid}) {
        GatedDeltaNetConfig cfg;
        cfg.n_k_heads = 16;
        cfg.n_v_heads = 32;
        cfg.d_head = 128;
        cfg.conv_kernel = 4;
        cfg.ssm_a_is_log = false;
        cfg.gate_activation = gate_mode;

        std::mt19937 rng(gate_mode == GdnGateActivation::Silu ? 3504 : 4035);
        std::normal_distribution<float> w_dist(0.0f, 0.25f);
        std::uniform_real_distribution<float> a_dist(-1.5f, -0.05f);

        std::vector<float> conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel);
        for (float& x : conv_w) x = w_dist(rng);
        std::vector<float> ssm_a(cfg.n_v_heads);
        for (float& x : ssm_a) x = a_dist(rng);
        std::vector<float> ssm_dt_bias(cfg.n_v_heads);
        for (float& x : ssm_dt_bias) x = w_dist(rng);
        std::vector<float> ssm_norm_w(cfg.d_head);
        for (float& x : ssm_norm_w) x = 1.0f + 0.1f * w_dist(rng);

        ZeroCopyBuffer conv_w_buf(conv_w.size() * sizeof(float));
        ZeroCopyBuffer ssm_a_buf(ssm_a.size() * sizeof(float));
        ZeroCopyBuffer ssm_dt_buf(ssm_dt_bias.size() * sizeof(float));
        ZeroCopyBuffer ssm_norm_buf(ssm_norm_w.size() * sizeof(float));
        std::memcpy(conv_w_buf.contents(), conv_w.data(), conv_w.size() * sizeof(float));
        std::memcpy(ssm_a_buf.contents(), ssm_a.data(), ssm_a.size() * sizeof(float));
        std::memcpy(ssm_dt_buf.contents(), ssm_dt_bias.data(), ssm_dt_bias.size() * sizeof(float));
        std::memcpy(ssm_norm_buf.contents(), ssm_norm_w.data(), ssm_norm_w.size() * sizeof(float));

        GatedDeltaNetState gpu_state(cfg);
        CpuGdnState cpu_state(cfg);

        // Multi-step single-token decode (16 steps) + small-batch verify (M=2, 3, 4).
        std::vector<std::uint32_t> steps(16, 1u);
        steps.push_back(2u);
        steps.push_back(3u);
        steps.push_back(4u);

        float worst_out_err = 0.0f;
        for (std::uint32_t n_tok : steps) {
            auto inp = GdnInputs::make_random(cfg, n_tok, rng);
            auto expected = cpu_gdn_step_by_step(
                cfg, inp.qkv_f32, inp.alpha_f32, inp.beta_f32, inp.gate_f32,
                conv_w, ssm_a, ssm_dt_bias, ssm_norm_w, cpu_state, n_tok);

            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            gdn.forward((__bridge void*)cb,
                        cfg,
                        inp.qkv_buf.native_buffer(),
                        inp.alpha_buf.native_buffer(),
                        inp.beta_buf.native_buffer(),
                        inp.gate_buf.native_buffer(),
                        conv_w_buf.native_buffer(),
                        ssm_a_buf.native_buffer(),
                        ssm_dt_buf.native_buffer(),
                        ssm_norm_buf.native_buffer(),
                        gpu_state,
                        inp.out_buf.native_buffer(),
                        n_tok);
            [cb commit];
            [cb waitUntilCompleted];
            REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

            auto actual = from_f16(static_cast<const std::uint16_t*>(inp.out_buf.contents()), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                worst_out_err = std::max(worst_out_err, std::abs(actual[i] - expected[i]));
            }
        }
        CHECK(worst_out_err < 2.0e-3f);

        float max_conv_err = 0.0f;
        for (std::size_t i = 0; i < cpu_state.conv_state.size(); ++i) {
            max_conv_err = std::max(max_conv_err, std::abs(gpu_state.conv_ptr()[i] - cpu_state.conv_state[i]));
        }
        CHECK(max_conv_err < 1.0e-5f);

        float max_ssm_err = max_ssm_state_error(cfg, gpu_state.ssm_ptr(), cpu_state.ssm_state);
        CHECK(max_ssm_err < 1.0e-5f);

        // Latency benchmark (single-token decode, 100 iterations in one command buffer).
        if (gate_mode == GdnGateActivation::Silu) {
            auto inp = GdnInputs::make_random(cfg, 1u, rng);
            const int iters = 100;
            // Warmup
            {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                for (int it = 0; it < 10; ++it) {
                    gdn.forward((__bridge void*)cb, cfg,
                                inp.qkv_buf.native_buffer(), inp.alpha_buf.native_buffer(),
                                inp.beta_buf.native_buffer(), inp.gate_buf.native_buffer(),
                                conv_w_buf.native_buffer(), ssm_a_buf.native_buffer(),
                                ssm_dt_buf.native_buffer(), ssm_norm_buf.native_buffer(),
                                gpu_state, inp.out_buf.native_buffer(), 1u);
                }
                [cb commit];
                [cb waitUntilCompleted];
                REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
            }
            const auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            for (int it = 0; it < iters; ++it) {
                gdn.forward((__bridge void*)cb, cfg,
                            inp.qkv_buf.native_buffer(), inp.alpha_buf.native_buffer(),
                            inp.beta_buf.native_buffer(), inp.gate_buf.native_buffer(),
                            conv_w_buf.native_buffer(), ssm_a_buf.native_buffer(),
                            ssm_dt_buf.native_buffer(), ssm_norm_buf.native_buffer(),
                            gpu_state, inp.out_buf.native_buffer(), 1u);
            }
            [cb commit];
            [cb waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();
            REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

            const double ms_per_layer = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            MESSAGE("GatedDeltaNet M=1 decode (16K/32V d=128): " << ms_per_layer << " ms/layer ("
                    << (ms_per_layer * 24.0) << " ms/tok @ 24L, "
                    << (ms_per_layer * 30.0) << " ms/tok @ 30L)");
        }
    }
}
