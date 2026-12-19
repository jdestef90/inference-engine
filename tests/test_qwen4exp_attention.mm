#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/core/qwen4exp_attention.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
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

using m1infer::core::ActivationChunk;
using m1infer::core::LayerWeightsView;
using m1infer::core::Qwen4ExpAttentionOptions;
using m1infer::core::Qwen4ExpConfig;
using m1infer::core::Qwen4ExpFullAttentionLayer;
using m1infer::core::Qwen4ExpKvPages;
using m1infer::core::Qwen4ExpLayerKind;
using m1infer::core::TensorSlice;
using m1infer::metal::DenseKernels;
using m1infer::metal::KvQuantType;
using m1infer::metal::PagedAttention;
using m1infer::metal::QuantType;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;

std::uint16_t f32_to_f16_bits(float x) {
    __fp16 h = static_cast<__fp16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(std::uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

float round_f16(float x) { return f16_bits_to_f32(f32_to_f16_bits(x)); }

std::vector<std::uint16_t> to_f16(const std::vector<float>& src) {
    std::vector<std::uint16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16_bits(src[i]);
    return dst;
}

std::vector<float> from_f16(const void* src, std::size_t n) {
    const auto* p = static_cast<const std::uint16_t*>(src);
    std::vector<float> dst(n);
    for (std::size_t i = 0; i < n; ++i) dst[i] = f16_bits_to_f32(p[i]);
    return dst;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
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

// Small-but-real qwen4exp attention shape: the ticket's 16 Q heads / 2 KV
// heads / head dim 256, with a reduced d_model so the Tier-1 test stays fast.
Qwen4ExpConfig make_test_config() {
    Qwen4ExpConfig cfg;
    cfg.n_layers = 5;
    cfg.d_model = 64;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.full_attention_interval = 4;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_freq_base = 10000.0f;
    cfg.rope_rot_dim = 64;
    // Layer 0 is full attention. Interval arithmetic ((idx+1) % 4 == 0) would
    // instead pick layer 3, so this mask distinguishes the two.
    cfg.recurrent_layers = {0, 1, 1, 1, 1};
    cfg.compress_ratios.assign(cfg.n_layers, 0);
    return cfg;
}

struct GpuTensor {
    ZeroCopyBuffer buf;
    TensorSlice slice;
};

GpuTensor make_gpu_tensor(const std::vector<float>& vals,
                          const std::vector<std::uint64_t>& dims,
                          bool is_f16) {
    GpuTensor t;
    if (is_f16) {
        const auto h = to_f16(vals);
        t.buf = ZeroCopyBuffer(h.size() * sizeof(std::uint16_t));
        std::memcpy(t.buf.contents(), h.data(), h.size() * sizeof(std::uint16_t));
        t.slice.qtype = QuantType::F16;
    } else {
        t.buf = ZeroCopyBuffer(vals.size() * sizeof(float));
        std::memcpy(t.buf.contents(), vals.data(), vals.size() * sizeof(float));
        t.slice.qtype = QuantType::F32;
    }
    t.slice.mtl_buffer = t.buf.native_buffer();
    t.slice.offset = 0;
    for (int i = 0; i < 4; ++i) {
        t.slice.ne[i] = i < static_cast<int>(dims.size()) ? dims[i] : 1;
    }
    return t;
}

// Host-side weights, already rounded to the F16 values the GPU reads.
struct HostWeights {
    std::vector<float> attn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> wq; // [2*q_dim][d_model]
    std::vector<float> wk; // [kv_dim][d_model]
    std::vector<float> wv; // [kv_dim][d_model]
    std::vector<float> wo; // [d_model][q_dim]
};

HostWeights make_host_weights(const Qwen4ExpConfig& cfg, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    auto norm_weight = [&](std::size_t n) {
        std::vector<float> v(n);
        // Non-uniform (per-dim) norm weights so a missing/global QK norm or a
        // per-head vs whole-row mix-up cannot hide behind all-ones weights.
        for (auto& x : v) x = round_f16(0.5f + unit(rng));
        return v;
    };
    auto proj_weight = [&](std::size_t n, std::size_t k) {
        std::vector<float> v(n);
        const float scale = 0.5f / std::sqrt(static_cast<float>(k));
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (auto& x : v) x = round_f16(dist(rng));
        return v;
    };

    HostWeights w;
    w.attn_norm = norm_weight(cfg.d_model);
    w.q_norm = norm_weight(cfg.d_head);
    w.k_norm = norm_weight(cfg.d_head);
    const std::size_t q_dim = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.n_kv_heads) * cfg.d_head;
    w.wq = proj_weight(2 * q_dim * cfg.d_model, cfg.d_model);
    w.wk = proj_weight(kv_dim * cfg.d_model, cfg.d_model);
    w.wv = proj_weight(kv_dim * cfg.d_model, cfg.d_model);
    w.wo = proj_weight(static_cast<std::size_t>(cfg.d_model) * q_dim, q_dim);
    return w;
}

// ---------------------------------------------------------------------------
// Independent CPU FP32 reference (rounded to F16 at every inter-op boundary the
// Metal kernels store through).
// ---------------------------------------------------------------------------

void rmsnorm_rows(std::vector<float>& x,
                  const std::vector<float>& w,
                  std::uint32_t rows,
                  std::uint32_t dim,
                  float eps) {
    for (std::uint32_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (std::uint32_t i = 0; i < dim; ++i) {
            const float v = x[static_cast<std::size_t>(r) * dim + i];
            sum += v * v;
        }
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
        for (std::uint32_t i = 0; i < dim; ++i) {
            const std::size_t idx = static_cast<std::size_t>(r) * dim + i;
            x[idx] = round_f16(x[idx] * inv * w[i]);
        }
    }
}

std::vector<float> matmul_f16(const std::vector<float>& x,
                             std::uint32_t M,
                             std::uint32_t K,
                             const std::vector<float>& w,
                             std::uint32_t N) {
    std::vector<float> y(static_cast<std::size_t>(M) * N);
    for (std::uint32_t m = 0; m < M; ++m) {
        for (std::uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < K; ++k) {
                acc += x[static_cast<std::size_t>(m) * K + k] *
                       w[static_cast<std::size_t>(n) * K + k];
            }
            y[static_cast<std::size_t>(m) * N + n] = round_f16(acc);
        }
    }
    return y;
}

void rope_heads(std::vector<float>& x,
                std::uint32_t M,
                std::uint32_t H,
                std::uint32_t DH,
                std::uint32_t rot_dim,
                std::uint32_t start_pos,
                float freq_base) {
    const std::uint32_t half = rot_dim / 2;
    for (std::uint32_t t = 0; t < M; ++t) {
        for (std::uint32_t h = 0; h < H; ++h) {
            float* row = &x[(static_cast<std::size_t>(t) * H + h) * DH];
            for (std::uint32_t pair = 0; pair < half; ++pair) {
                const float theta = static_cast<float>(start_pos + t) *
                                    std::pow(freq_base, -2.0f * static_cast<float>(pair) /
                                                             static_cast<float>(rot_dim));
                const float c = std::cos(theta);
                const float s = std::sin(theta);
                const float x0 = row[pair];
                const float x1 = row[pair + half];
                row[pair] = round_f16(x0 * c - x1 * s);
                row[pair + half] = round_f16(x0 * s + x1 * c);
            }
        }
    }
}

struct KvCache {
    std::vector<float> k; // [pos][n_kv_heads][d_head]
    std::vector<float> v;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t d_head = 0;
};

std::vector<float> attention_ref(const std::vector<float>& q,
                                 const KvCache& cache,
                                 std::uint32_t M,
                                 std::uint32_t start_pos,
                                 std::uint32_t n_q_heads,
                                 std::uint32_t d_head) {
    const std::uint32_t gqa = n_q_heads / cache.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_head));
    std::vector<float> out(static_cast<std::size_t>(M) * n_q_heads * d_head, 0.0f);

    for (std::uint32_t t = 0; t < M; ++t) {
        const std::uint32_t q_pos = start_pos + t;
        for (std::uint32_t h = 0; h < n_q_heads; ++h) {
            const std::uint32_t kvh = h / gqa;
            const float* qp = &q[(static_cast<std::size_t>(t) * n_q_heads + h) * d_head];
            std::vector<float> scores(q_pos + 1);
            float max_score = -INFINITY;
            for (std::uint32_t kp = 0; kp <= q_pos; ++kp) {
                const float* kp_ptr =
                    &cache.k[(static_cast<std::size_t>(kp) * cache.n_kv_heads + kvh) * d_head];
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < d_head; ++d) dot += qp[d] * kp_ptr[d];
                scores[kp] = dot * scale;
                max_score = std::max(max_score, scores[kp]);
            }
            float denom = 0.0f;
            for (float& s : scores) {
                s = std::exp(s - max_score);
                denom += s;
            }
            float* op = &out[(static_cast<std::size_t>(t) * n_q_heads + h) * d_head];
            for (std::uint32_t kp = 0; kp <= q_pos; ++kp) {
                const float p = scores[kp] / denom;
                const float* vp =
                    &cache.v[(static_cast<std::size_t>(kp) * cache.n_kv_heads + kvh) * d_head];
                for (std::uint32_t d = 0; d < d_head; ++d) op[d] += p * vp[d];
            }
            for (std::uint32_t d = 0; d < d_head; ++d) op[d] = round_f16(op[d]);
        }
    }
    return out;
}

std::vector<float> reference_layer(const Qwen4ExpConfig& cfg,
                                   const HostWeights& w,
                                   std::uint32_t start_pos,
                                   const std::vector<float>& x_in,
                                   KvCache& cache,
                                   bool pre_norm = true,
                                   bool residual = true) {
    const std::uint32_t D = cfg.d_model;
    const std::uint32_t HQ = cfg.n_q_heads;
    const std::uint32_t HKV = cfg.n_kv_heads;
    const std::uint32_t DH = cfg.d_head;
    const std::uint32_t q_dim = HQ * DH;
    const std::uint32_t kv_dim = HKV * DH;
    const std::uint32_t M = static_cast<std::uint32_t>(x_in.size()) / D;

    // The Expert-Streamed trunk feeds an input the Hyper-Connection mixer has
    // already normalized, so the sublayer mode skips this RMSNorm entirely.
    std::vector<float> norm = x_in;
    if (pre_norm) rmsnorm_rows(norm, w.attn_norm, M, D, cfg.rms_norm_eps);

    const auto q_gate = matmul_f16(norm, M, D, w.wq, 2 * q_dim);
    auto k = matmul_f16(norm, M, D, w.wk, kv_dim);
    const auto v = matmul_f16(norm, M, D, w.wv, kv_dim);

    std::vector<float> q(static_cast<std::size_t>(M) * q_dim);
    std::vector<float> gate(static_cast<std::size_t>(M) * q_dim);
    for (std::uint32_t t = 0; t < M; ++t) {
        for (std::uint32_t h = 0; h < HQ; ++h) {
            for (std::uint32_t d = 0; d < DH; ++d) {
                const std::size_t dst = (static_cast<std::size_t>(t) * HQ + h) * DH + d;
                const std::size_t src = static_cast<std::size_t>(t) * (2 * q_dim) +
                                        static_cast<std::size_t>(h) * (2 * DH) + d;
                q[dst] = q_gate[src];
                gate[dst] = q_gate[src + DH];
            }
        }
    }

    rmsnorm_rows(q, w.q_norm, M * HQ, DH, cfg.rms_norm_eps);
    rmsnorm_rows(k, w.k_norm, M * HKV, DH, cfg.rms_norm_eps);

    rope_heads(q, M, HQ, DH, cfg.rope_rot_dim, start_pos, cfg.rope_freq_base);
    rope_heads(k, M, HKV, DH, cfg.rope_rot_dim, start_pos, cfg.rope_freq_base);

    for (std::uint32_t t = 0; t < M; ++t) {
        cache.k.insert(cache.k.end(), k.begin() + static_cast<std::size_t>(t) * kv_dim,
                       k.begin() + static_cast<std::size_t>(t + 1) * kv_dim);
        cache.v.insert(cache.v.end(), v.begin() + static_cast<std::size_t>(t) * kv_dim,
                       v.begin() + static_cast<std::size_t>(t + 1) * kv_dim);
    }

    const auto attn = attention_ref(q, cache, M, start_pos, HQ, DH);

    std::vector<float> gated(attn.size());
    for (std::size_t i = 0; i < attn.size(); ++i) {
        gated[i] = round_f16(attn[i] * (1.0f / (1.0f + std::exp(-gate[i]))));
    }

    const auto proj = matmul_f16(gated, M, q_dim, w.wo, D);
    std::vector<float> out(x_in.size());
    for (std::size_t i = 0; i < x_in.size(); ++i) {
        // The trunk combines the sublayer output through hc_combine, so the
        // sublayer mode returns the projection alone.
        out[i] = residual ? round_f16(x_in[i] + proj[i]) : proj[i];
    }
    return out;
}

std::vector<std::uint32_t> expected_pages(std::uint32_t start_pos,
                                         std::uint32_t n_tokens,
                                         std::uint32_t page_tokens) {
    std::vector<std::uint32_t> pages;
    const std::uint32_t p0 = start_pos / page_tokens;
    const std::uint32_t p1 = (start_pos + n_tokens - 1) / page_tokens;
    for (std::uint32_t p = p0; p <= p1; ++p) pages.push_back(p);
    return pages;
}

void run_parity_case(MetalEnv& env, KvQuantType kv_type, bool exact, float max_abs_tol,
                     bool pre_norm = true, bool residual = true) {
    const Qwen4ExpConfig cfg = make_test_config();
    const std::uint32_t D = cfg.d_model;
    const std::uint32_t HQ = cfg.n_q_heads;
    const std::uint32_t HKV = cfg.n_kv_heads;
    const std::uint32_t DH = cfg.d_head;
    const std::uint32_t q_dim = HQ * DH;
    const std::uint32_t kv_dim = HKV * DH;

    const HostWeights hw = make_host_weights(cfg, 77);

    auto t_attn_norm = make_gpu_tensor(hw.attn_norm, {D}, false);
    auto t_q_norm = make_gpu_tensor(hw.q_norm, {DH}, false);
    auto t_k_norm = make_gpu_tensor(hw.k_norm, {DH}, false);
    auto t_wq = make_gpu_tensor(hw.wq, {D, 2 * q_dim}, true);
    auto t_wk = make_gpu_tensor(hw.wk, {D, kv_dim}, true);
    auto t_wv = make_gpu_tensor(hw.wv, {D, kv_dim}, true);
    auto t_wo = make_gpu_tensor(hw.wo, {q_dim, D}, true);

    LayerWeightsView lw;
    lw.layer_idx = 0;
    lw.is_full_attention = true;
    // The sublayer mode must not require attn_norm: the real Qwen4 layers only
    // have the Hyper-Connection norm, which runs before this unit.
    if (pre_norm) lw.attn_norm = t_attn_norm.slice;
    lw.attn_q = t_wq.slice;
    lw.attn_k = t_wk.slice;
    lw.attn_v = t_wv.slice;
    lw.attn_output = t_wo.slice;
    lw.attn_q_norm = t_q_norm.slice;
    lw.attn_k_norm = t_k_norm.slice;

    constexpr std::uint32_t kPageTokens = 16;
    const std::vector<std::uint32_t> chunk_sizes = {12, 5, 1};
    std::uint32_t total_tokens = 0;
    for (const auto n : chunk_sizes) total_tokens += n;

    const std::uint32_t n_pages = (total_tokens + kPageTokens - 1) / kPageTokens;

    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = kPageTokens;
    opts.kv_type = kv_type;
    opts.pre_norm = pre_norm;
    opts.residual_add = residual;

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);

    const std::size_t page_bytes = PagedAttention::kv_page_bytes(layer.attn_config());
    ZeroCopyBuffer k_pages(static_cast<std::size_t>(n_pages) * page_bytes);
    ZeroCopyBuffer v_pages(static_cast<std::size_t>(n_pages) * page_bytes);
    ZeroCopyBuffer page_table(static_cast<std::size_t>(n_pages) * sizeof(std::uint32_t));
    std::memset(k_pages.contents(), 0, k_pages.size());
    std::memset(v_pages.contents(), 0, v_pages.size());
    {
        // Non-contiguous physical page mapping.
        auto* pt = static_cast<std::uint32_t*>(page_table.contents());
        for (std::uint32_t p = 0; p < n_pages; ++p) pt[p] = n_pages - 1 - p;
    }
    Qwen4ExpKvPages kv;
    kv.k_pages = k_pages.native_buffer();
    kv.v_pages = v_pages.native_buffer();
    kv.page_table = page_table.native_buffer();

    ZeroCopyBuffer hidden(static_cast<std::size_t>(total_tokens) * D * sizeof(std::uint16_t));
    {
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
        std::vector<float> h(static_cast<std::size_t>(total_tokens) * D);
        for (auto& x : h) x = round_f16(dist(rng));
        const auto h16 = to_f16(h);
        std::memcpy(hidden.contents(), h16.data(), h16.size() * sizeof(std::uint16_t));
    }

    KvCache cache;
    cache.n_kv_heads = HKV;
    cache.d_head = DH;

    std::uint32_t pos = 0;
    for (const std::uint32_t n : chunk_sizes) {
        const std::size_t byte_offset =
            static_cast<std::size_t>(pos) * D * sizeof(std::uint16_t);
        ActivationChunk chunk{
            hidden.native_buffer(),
            byte_offset,
            n,
            pos,
            D,
        };

        // Snapshot the layer input before it is updated in place.
        const std::vector<float> x_in =
            from_f16(static_cast<const std::uint8_t*>(hidden.contents()) + byte_offset,
                     static_cast<std::size_t>(n) * D);

        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        void* enc = kernels.begin_compute_encoder((__bridge void*)cb);
        const auto pages = layer.run(enc, chunk, lw, kv);
        kernels.end_compute_encoder(enc);
        [cb commit];
        [cb waitUntilCompleted];
        REQUIRE(([cb status] == MTLCommandBufferStatusCompleted));

        CHECK(pages == expected_pages(pos, n, kPageTokens));

        const auto want = reference_layer(cfg, hw, pos, x_in, cache, pre_norm, residual);

        const auto got = from_f16(
            static_cast<const std::uint8_t*>(hidden.contents()) + byte_offset,
            static_cast<std::size_t>(n) * D);

        CHECK(cosine_similarity(want, got) >= (exact ? 0.9999 : 0.999));
        if (exact) {
            float max_err = 0.0f;
            for (std::size_t i = 0; i < want.size(); ++i) {
                max_err = std::max(max_err, std::abs(got[i] - want[i]));
            }
            INFO("chunk at pos ", pos, " max abs err ", max_err);
            CHECK(max_err < max_abs_tol);
        }
        pos += n;
    }
}

} // namespace

TEST_CASE("qwen4exp full-attention layer matches the CPU reference (F16 KV, 16Q/2KV, d_head 256)") {
    MetalEnv env;
    run_parity_case(env, KvQuantType::F16, /*exact=*/true, /*max_abs_tol=*/5e-4f);
}

TEST_CASE("qwen4exp full-attention layer Q8_0 KV tracks the F16 reference") {
    MetalEnv env;
    run_parity_case(env, KvQuantType::Q8_0, /*exact=*/false, /*max_abs_tol=*/0.0f);
}

TEST_CASE("qwen4exp full-attention sublayer matches the CPU oracle (F16 KV, no pre-norm, no residual)") {
    MetalEnv env;
    // The Expert-Streamed trunk hands the layer an already Hyper-Connection
    // normalized stream and combines the sublayer output itself, exactly like
    // full_attention_step in the CPU tracer.
    run_parity_case(env, KvQuantType::F16, /*exact=*/true, /*max_abs_tol=*/5e-4f,
                    /*pre_norm=*/false, /*residual=*/false);
}

TEST_CASE("qwen4exp full-attention sublayer Q8_0 KV tracks the F16 reference") {
    MetalEnv env;
    run_parity_case(env, KvQuantType::Q8_0, /*exact=*/false, /*max_abs_tol=*/0.0f,
                    /*pre_norm=*/false, /*residual=*/false);
}

TEST_CASE("qwen4exp layer routing comes from attention.recurrent_layers, never the interval") {
    const Qwen4ExpConfig cfg = make_test_config();
    CHECK(m1infer::core::qwen4exp_layer_kind(cfg, 0) == Qwen4ExpLayerKind::FullAttention);
    CHECK(m1infer::core::qwen4exp_layer_kind(cfg, 3) == Qwen4ExpLayerKind::Ssm);
    CHECK(m1infer::core::qwen4exp_layer_kind(cfg, 4) == Qwen4ExpLayerKind::Ssm);
    CHECK_THROWS_AS(m1infer::core::qwen4exp_layer_kind(cfg, 5), std::out_of_range);

    MetalEnv env;
    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, {});

    LayerWeightsView lw;
    lw.layer_idx = 3; // SSM by the mask even though the interval would pick it
    lw.is_full_attention = true;
    ActivationChunk chunk{nullptr, 0, 1, 0, cfg.d_model};
    Qwen4ExpKvPages kv;
    CHECK_THROWS_AS(layer.run(nullptr, chunk, lw, kv), std::runtime_error);
}
