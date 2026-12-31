// BF16 Sparse Attention Indexer tests (ticket #67): indexer score/compression,
// exact top-k selection, dense fallback, and sparse-vs-dense attention parity.
// Tier 1: synthetic data only, no model weights or network.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/core/qwen4exp_attention.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/sparse_indexer.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include "bf16_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <vector>

namespace {

using m1infer::core::ActivationChunk;
using m1infer::core::LayerWeightsView;
using m1infer::core::Qwen4ExpAttentionOptions;
using m1infer::core::Qwen4ExpBf16Matrix;
using m1infer::core::Qwen4ExpConfig;
using m1infer::core::Qwen4ExpFullAttentionLayer;
using m1infer::core::Qwen4ExpIndexerCache;
using m1infer::core::Qwen4ExpIndexerContext;
using m1infer::core::Qwen4ExpIndexerResult;
using m1infer::core::Qwen4ExpIndexerWeights;
using m1infer::core::Qwen4ExpKvPages;
using m1infer::core::TensorSlice;
using m1infer::metal::DenseKernels;
using m1infer::metal::KvQuantType;
using m1infer::metal::PagedAttention;
using m1infer::metal::QuantType;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::SparseIndexer;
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

using m1infer::test::bf16_to_f32;
using m1infer::test::f32_to_bf16;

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

    id<MTLCommandBuffer> command_buffer() { return [queue commandBuffer]; }
};

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(([cb status] == MTLCommandBufferStatusCompleted));
}

// Small-but-real shape: 16 Q / 2 KV heads, head dim 256, reduced d_model.
Qwen4ExpConfig make_test_config(std::uint32_t top_k) {
    Qwen4ExpConfig cfg;
    cfg.n_layers = 4;
    cfg.d_model = 64;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.full_attention_interval = 4;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_freq_base = 10000.0f;
    cfg.rope_rot_dim = 64;
    cfg.indexer_head_count = 4;
    cfg.indexer_key_length = 128;
    cfg.indexer_top_k = top_k;
    // Layers 0 and 1 are full attention with different compression ratios;
    // layers 2 and 3 are SSM.
    cfg.recurrent_layers = {0, 0, 1, 1};
    cfg.compress_ratios = {4, 1, 0, 0};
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

// Raw BF16 weight matrix [rows, cols] in GGUF linear layout.
struct GpuBf16Matrix {
    ZeroCopyBuffer buf;
    Qwen4ExpBf16Matrix view;
};

GpuBf16Matrix make_bf16_matrix(const std::vector<float>& vals,
                              std::uint32_t rows,
                              std::uint32_t cols) {
    REQUIRE(vals.size() == static_cast<std::size_t>(rows) * cols);
    GpuBf16Matrix m;
    m.buf = ZeroCopyBuffer(vals.size() * sizeof(std::uint16_t));
    auto* dst = static_cast<std::uint16_t*>(m.buf.contents());
    for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16(vals[i]);
    m.view.mtl_buffer = m.buf.native_buffer();
    m.view.offset = 0;
    m.view.rows = rows;
    m.view.cols = cols;
    return m;
}

struct HostWeights {
    std::vector<float> attn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> idx_q; // [idx_dim, d_model]
    std::vector<float> idx_k;
    std::vector<float> idx_q_norm; // [D]
    std::vector<float> idx_k_norm;
};

HostWeights make_host_weights(const Qwen4ExpConfig& cfg, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    auto norm_weight = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = round_f16(0.5f + unit(rng));
        return v;
    };
    auto f32_norm_weight = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = 0.5f + unit(rng);
        return v;
    };
    auto proj_weight = [&](std::size_t n, std::size_t k, bool round) {
        std::vector<float> v(n);
        const float scale = 0.5f / std::sqrt(static_cast<float>(k));
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (auto& x : v) x = round ? round_f16(dist(rng)) : dist(rng);
        return v;
    };

    HostWeights w;
    w.attn_norm = norm_weight(cfg.d_model);
    w.q_norm = norm_weight(cfg.d_head);
    w.k_norm = norm_weight(cfg.d_head);
    const std::size_t q_dim = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.n_kv_heads) * cfg.d_head;
    w.wq = proj_weight(2 * q_dim * cfg.d_model, cfg.d_model, true);
    w.wk = proj_weight(kv_dim * cfg.d_model, cfg.d_model, true);
    w.wv = proj_weight(kv_dim * cfg.d_model, cfg.d_model, true);
    w.wo = proj_weight(static_cast<std::size_t>(cfg.d_model) * q_dim, q_dim, true);

    const std::size_t idx_dim =
        static_cast<std::size_t>(cfg.indexer_head_count) * cfg.indexer_key_length;
    w.idx_q = proj_weight(idx_dim * cfg.d_model, cfg.d_model, false);
    // One shared K head of `indexer_key_length`, not one per query head.
    w.idx_k = proj_weight(cfg.indexer_key_length * cfg.d_model, cfg.d_model, false);
    w.idx_q_norm = f32_norm_weight(cfg.indexer_key_length);
    w.idx_k_norm = f32_norm_weight(cfg.indexer_key_length);
    return w;
}

// Everything one layer needs to run, kept alive for the layer's lifetime.
struct LayerPack {
    // Attention tensors
    GpuTensor attn_norm;
    GpuTensor q_norm;
    GpuTensor k_norm;
    GpuTensor wq;
    GpuTensor wk;
    GpuTensor wv;
    GpuTensor wo;
    // Indexer tensors
    GpuBf16Matrix idx_q;
    GpuBf16Matrix idx_k;
    GpuTensor idx_q_norm;
    GpuTensor idx_k_norm;
    ZeroCopyBuffer idx_k_cache; // F16 [capacity, idx_dim]
    Qwen4ExpIndexerWeights indexer_weights;
    Qwen4ExpIndexerCache indexer_cache;
    LayerWeightsView lw;

    std::uint32_t idx_dim = 0;   // Q: heads * key_length
    std::uint32_t idx_k_dim = 0; // K: one shared head (key_length)
    std::uint32_t capacity = 0;
};

LayerPack make_layer_pack(MetalEnv& env, const Qwen4ExpConfig& cfg, std::uint32_t layer_idx,
                          std::uint32_t total_tokens, std::uint32_t seed = 77) {
    (void)env;
    const HostWeights hw = make_host_weights(cfg, seed);
    LayerPack pack;
    pack.attn_norm = make_gpu_tensor(hw.attn_norm, {cfg.d_model}, false);
    pack.q_norm = make_gpu_tensor(hw.q_norm, {cfg.d_head}, false);
    pack.k_norm = make_gpu_tensor(hw.k_norm, {cfg.d_head}, false);
    const std::uint32_t q_dim = cfg.n_q_heads * cfg.d_head;
    const std::uint32_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    pack.wq = make_gpu_tensor(hw.wq, {cfg.d_model, 2u * q_dim}, true);
    pack.wk = make_gpu_tensor(hw.wk, {cfg.d_model, kv_dim}, true);
    pack.wv = make_gpu_tensor(hw.wv, {cfg.d_model, kv_dim}, true);
    pack.wo = make_gpu_tensor(hw.wo, {q_dim, cfg.d_model}, true);

    pack.lw.layer_idx = layer_idx;
    pack.lw.is_full_attention = true;
    pack.lw.attn_norm = pack.attn_norm.slice;
    pack.lw.attn_q = pack.wq.slice;
    pack.lw.attn_k = pack.wk.slice;
    pack.lw.attn_v = pack.wv.slice;
    pack.lw.attn_output = pack.wo.slice;
    pack.lw.attn_q_norm = pack.q_norm.slice;
    pack.lw.attn_k_norm = pack.k_norm.slice;

    pack.idx_dim = cfg.indexer_head_count * cfg.indexer_key_length;
    pack.idx_k_dim = cfg.indexer_key_length;
    pack.idx_q = make_bf16_matrix(hw.idx_q, pack.idx_dim, cfg.d_model);
    pack.idx_k = make_bf16_matrix(hw.idx_k, pack.idx_k_dim, cfg.d_model);
    pack.idx_q_norm = make_gpu_tensor(hw.idx_q_norm, {cfg.indexer_key_length}, false);
    pack.idx_k_norm = make_gpu_tensor(hw.idx_k_norm, {cfg.indexer_key_length}, false);

    pack.indexer_weights.q_proj = pack.idx_q.view;
    pack.indexer_weights.k_proj = pack.idx_k.view;
    pack.indexer_weights.q_norm = pack.idx_q_norm.slice;
    pack.indexer_weights.k_norm = pack.idx_k_norm.slice;

    pack.capacity = total_tokens;
    pack.idx_k_cache =
        ZeroCopyBuffer(static_cast<std::size_t>(total_tokens) * pack.idx_k_dim * sizeof(std::uint16_t));
    std::memset(pack.idx_k_cache.contents(), 0, pack.idx_k_cache.size());
    pack.indexer_cache.k_cache = pack.idx_k_cache.native_buffer();
    pack.indexer_cache.capacity_tokens = total_tokens;
    return pack;
}

struct KvFixture {
    ZeroCopyBuffer k_pages;
    ZeroCopyBuffer v_pages;
    ZeroCopyBuffer page_table;
    Qwen4ExpKvPages kv;
};

KvFixture make_kv(const Qwen4ExpFullAttentionLayer& layer, std::uint32_t n_pages) {
    KvFixture f;
    const std::size_t page_bytes = PagedAttention::kv_page_bytes(layer.attn_config());
    f.k_pages = ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * page_bytes);
    f.v_pages = ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * page_bytes);
    f.page_table = ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * sizeof(std::uint32_t));
    std::memset(f.k_pages.contents(), 0, f.k_pages.size());
    std::memset(f.v_pages.contents(), 0, f.v_pages.size());
    auto* pt = static_cast<std::uint32_t*>(f.page_table.contents());
    for (std::uint32_t p = 0; p < n_pages; ++p) pt[p] = n_pages - 1 - p;
    f.kv.k_pages = f.k_pages.native_buffer();
    f.kv.v_pages = f.v_pages.native_buffer();
    f.kv.page_table = f.page_table.native_buffer();
    return f;
}

std::vector<float> random_hidden(std::uint32_t n_tokens, std::uint32_t d_model, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> h(static_cast<std::size_t>(n_tokens) * d_model);
    for (auto& x : h) x = round_f16(dist(rng));
    return h;
}

// Runs the layer over `chunk_sizes` tokens. With `sparse`, binds the indexer;
// returns the post-layer hidden state and the per-chunk indexer results.
std::vector<float> run_tokens(MetalEnv& env,
                              LayerPack& pack,
                              Qwen4ExpFullAttentionLayer& layer,
                              const std::vector<std::uint32_t>& chunk_sizes,
                              bool sparse,
                              std::vector<Qwen4ExpIndexerResult>* results = nullptr) {
    const std::uint32_t d_model = pack.lw.attn_norm.ne[0] == 0
                                     ? 0
                                     : static_cast<std::uint32_t>(pack.lw.attn_norm.ne[0]);
    std::uint32_t total = 0;
    for (auto n : chunk_sizes) total += n;

    std::vector<float> hidden = random_hidden(total, d_model, 2026);
    const auto h16 = to_f16(hidden);
    ZeroCopyBuffer hidden_buf(h16.size() * sizeof(std::uint16_t));
    std::memcpy(hidden_buf.contents(), h16.data(), h16.size() * sizeof(std::uint16_t));

    const std::uint32_t page_tokens = layer.attn_config().page_tokens;
    const std::uint32_t n_pages = (total + page_tokens - 1) / page_tokens;
    KvFixture kv = make_kv(layer, n_pages);

    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);
    DenseKernels kernels((__bridge void*)env.device, *env.runtime);

    std::uint32_t pos = 0;
    for (const std::uint32_t n : chunk_sizes) {
        ActivationChunk chunk{
            hidden_buf.native_buffer(),
            static_cast<std::size_t>(pos) * d_model * sizeof(std::uint16_t),
            n,
            pos,
            d_model,
        };
        Qwen4ExpIndexerResult result;
        Qwen4ExpIndexerContext ctx;
        ctx.kernel = &indexer;
        ctx.weights = &pack.indexer_weights;
        ctx.cache = &pack.indexer_cache;
        ctx.result = &result;

        id<MTLCommandBuffer> cb = env.command_buffer();
        void* enc = kernels.begin_compute_encoder((__bridge void*)cb);
        if (sparse) {
            layer.run(enc, chunk, pack.lw, kv.kv, ctx);
        } else {
            layer.run(enc, chunk, pack.lw, kv.kv);
        }
        kernels.end_compute_encoder(enc);
        finish(cb);

        if (results != nullptr) results->push_back(result);
        pos += n;
    }

    const auto* out = static_cast<const std::uint16_t*>(hidden_buf.contents());
    std::vector<float> got(hidden.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = f16_bits_to_f32(out[i]);
    return got;
}

std::vector<std::uint32_t> cpu_topk(const std::vector<float>& scores, std::uint32_t n_blocks,
                                   std::uint32_t k) {
    std::vector<std::uint32_t> order(n_blocks);
    for (std::uint32_t i = 0; i < n_blocks; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    const std::uint32_t k_eff = std::min(k, n_blocks);
    order.resize(k_eff);
    return order;
}

} // namespace

// ---------------------------------------------------------------------------
// Sparse gather attention
// ---------------------------------------------------------------------------

TEST_CASE("sparse gather attention reads only the selected blocks") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t P = 8;     // page tokens
    constexpr std::uint32_t HKV = 1;   // shared KV head
    constexpr std::uint32_t HQ = 2;    // query heads (GQA 2:1)
    constexpr std::uint32_t DH = 32;   // one 32-wide block per position
    constexpr std::uint32_t kv_len = 20;
    constexpr std::uint32_t cr = 2;
    constexpr std::uint32_t top_k = 4;
    constexpr std::uint32_t M = 3;
    constexpr std::uint32_t q_start = 8;
    const std::uint32_t n_blocks = (kv_len + cr - 1) / cr;
    const std::uint32_t n_pages = (kv_len + P - 1) / P;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    REQUIRE(top_k < n_blocks);

    std::mt19937 rng(17);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q(static_cast<std::size_t>(M) * HQ * DH);
    for (auto& x : q) x = round_f16(dist(rng));
    const std::size_t page_elems = static_cast<std::size_t>(HKV) * P * DH;
    std::vector<float> k(page_elems * n_pages), v(page_elems * n_pages);
    for (auto& x : k) x = round_f16(dist(rng));
    for (auto& x : v) x = round_f16(dist(rng));

    // Shuffled physical page mapping.
    std::vector<std::uint32_t> pt(n_pages);
    for (std::uint32_t p = 0; p < n_pages; ++p) pt[p] = (p + 1) % n_pages;

    // A proper subset of the causal blocks per query.
    std::vector<std::uint32_t> sel = {
        0, 1, 3, 4,
        1, 2, 5, 6,
        0, 3, 4, 7,
    };

    auto to_buf = [](const std::vector<float>& src) {
        ZeroCopyBuffer buf(src.size() * sizeof(std::uint16_t));
        const auto h = to_f16(src);
        std::memcpy(buf.contents(), h.data(), h.size() * sizeof(std::uint16_t));
        return buf;
    };
    ZeroCopyBuffer q_buf = to_buf(q);
    ZeroCopyBuffer k_buf = to_buf(k);
    ZeroCopyBuffer v_buf = to_buf(v);
    ZeroCopyBuffer pt_buf(n_pages * sizeof(std::uint32_t));
    std::memcpy(pt_buf.contents(), pt.data(), pt.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer sel_buf(sel.size() * sizeof(std::uint32_t));
    std::memcpy(sel_buf.contents(), sel.data(), sel.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer out_buf(static_cast<std::size_t>(M) * HQ * DH * sizeof(std::uint16_t));
    std::memset(out_buf.contents(), 0, out_buf.size());

    id<MTLCommandBuffer> cb = env.command_buffer();
    indexer.encode_gather_attention((__bridge void*)cb,
                                    q_buf.native_buffer(), 0,
                                    k_buf.native_buffer(), v_buf.native_buffer(),
                                    pt_buf.native_buffer(),
                                    sel_buf.native_buffer(), 0,
                                    out_buf.native_buffer(), 0,
                                    q_start, M, kv_len, top_k, cr, top_k,
                                    HQ, HKV, DH, P, scale);
    finish(cb);

    auto kv_at = [&](const std::vector<float>& buf, std::uint32_t pos,
                     std::uint32_t d) {
        const std::uint32_t phys = pt[pos / P];
        return static_cast<double>(buf[(static_cast<std::size_t>(phys) * HKV * P +
                                        pos % P) *
                                           DH +
                                       d]);
    };

    const auto* got = static_cast<const std::uint16_t*>(out_buf.contents());
    for (std::uint32_t m = 0; m < M; ++m) {
        const std::uint32_t q_pos = q_start + m;
        for (std::uint32_t h = 0; h < HQ; ++h) {
            std::vector<std::uint32_t> positions;
            for (std::uint32_t s = 0; s < top_k; ++s) {
                const std::uint32_t b = sel[static_cast<std::size_t>(m) * top_k + s];
                const std::uint32_t begin = b * cr;
                const std::uint32_t end = std::min(begin + cr, std::min(kv_len, q_pos + 1));
                for (std::uint32_t pos = begin; pos < end; ++pos) positions.push_back(pos);
            }
            REQUIRE_FALSE(positions.empty());
            std::vector<double> scores(positions.size());
            double max_score = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < positions.size(); ++i) {
                double acc = 0.0;
                for (std::uint32_t d = 0; d < DH; ++d) {
                    acc += static_cast<double>(
                               q[(static_cast<std::size_t>(m) * HQ + h) * DH + d]) *
                           kv_at(k, positions[i], d);
                }
                scores[i] = acc * scale;
                max_score = std::max(max_score, scores[i]);
            }
            double denom = 0.0;
            for (auto& s : scores) {
                s = std::exp(s - max_score);
                denom += s;
            }
            for (std::uint32_t d = 0; d < DH; ++d) {
                double acc = 0.0;
                for (std::size_t i = 0; i < positions.size(); ++i) {
                    acc += scores[i] / denom * kv_at(v, positions[i], d);
                }
                const float want = round_f16(static_cast<float>(acc));
                const float g =
                    f16_bits_to_f32(got[(static_cast<std::size_t>(m) * HQ + h) * DH + d]);
                CHECK(std::abs(g - want) <= 2e-3f + 2e-3f * std::abs(want));
            }
        }
    }
}


// ---------------------------------------------------------------------------
// Indexer score / compression kernel
// ---------------------------------------------------------------------------

TEST_CASE("indexer scores average compressed KV blocks and mask the future") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t H = 4;
    constexpr std::uint32_t D = 128;
    constexpr std::uint32_t qd = H * D;
    constexpr std::uint32_t kv_len = 23;
    constexpr std::uint32_t q_start = 17;
    constexpr std::uint32_t M = 6;

    std::mt19937 rng(11);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q(static_cast<std::size_t>(M) * qd);
    for (auto& v : q) v = dist(rng);
    // K is a single shared head: [kv_len, D].
    std::vector<float> k(static_cast<std::size_t>(kv_len) * D);
    for (auto& v : k) v = round_f16(dist(rng));

    ZeroCopyBuffer q_buf(q.size() * sizeof(float));
    std::memcpy(q_buf.contents(), q.data(), q.size() * sizeof(float));
    const auto k16 = to_f16(k);
    ZeroCopyBuffer k_buf(k16.size() * sizeof(std::uint16_t));
    std::memcpy(k_buf.contents(), k16.data(), k16.size() * sizeof(std::uint16_t));

    for (const std::uint32_t cr : {4u, 1u}) {
        const std::uint32_t n_blocks = (kv_len + cr - 1) / cr;
        ZeroCopyBuffer scores_buf(static_cast<std::size_t>(M) * n_blocks * sizeof(float));
        std::memset(scores_buf.contents(), 0, scores_buf.size());

        id<MTLCommandBuffer> cb = env.command_buffer();
        indexer.encode_scores((__bridge void*)cb,
                              q_buf.native_buffer(), 0,
                              k_buf.native_buffer(), 0,
                              scores_buf.native_buffer(), 0,
                              M, kv_len, n_blocks, cr, H, D, q_start,
                              1.0f / std::sqrt(static_cast<float>(D)));
        finish(cb);

        const auto* got = static_cast<const float*>(scores_buf.contents());
        for (std::uint32_t m = 0; m < M; ++m) {
            const std::uint32_t q_pos = q_start + m;
            for (std::uint32_t b = 0; b < n_blocks; ++b) {
                const std::uint32_t begin = b * cr;
                float want = -std::numeric_limits<float>::infinity();
                if (begin <= q_pos) {
                    const std::uint32_t end =
                        std::min((b + 1) * cr, std::min(kv_len, q_pos + 1));
                    double acc = 0.0;
                    for (std::uint32_t h = 0; h < H; ++h) {
                        for (std::uint32_t d = 0; d < D; ++d) {
                            double ksum = 0.0;
                            for (std::uint32_t pos = begin; pos < end; ++pos) {
                                ksum += static_cast<double>(f16_bits_to_f32(
                                    k16[static_cast<std::size_t>(pos) * D + d]));
                            }
                            acc += static_cast<double>(
                                       q[(static_cast<std::size_t>(m) * H + h) * D + d]) *
                                   ksum;
                        }
                    }
                    want = static_cast<float>(acc / static_cast<double>(end - begin) /
                                              std::sqrt(static_cast<double>(D)));
                }
                const float g = got[static_cast<std::size_t>(m) * n_blocks + b];
                if (begin > q_pos) {
                    CHECK(std::isinf(g));
                    CHECK(g < 0.0f);
                } else {
                    CHECK(std::abs(g - want) <= 1e-4f + 1e-4f * std::abs(want));
                }
            }
        }
    }
}

TEST_CASE("indexer top-k matches a CPU reference, including ties and masks") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t M = 5;
    constexpr std::uint32_t n_blocks = 40;
    constexpr std::uint32_t top_k = 8;

    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> scores(static_cast<std::size_t>(M) * n_blocks);
    for (auto& s : scores) s = dist(rng);
    // Exact ties must break deterministically by smaller position.
    scores[0 * n_blocks + 3] = scores[0 * n_blocks + 7] = 0.5f;
    scores[1 * n_blocks + 0] = scores[1 * n_blocks + 1] = 3.0f;
    // Masked (non-causal) blocks.
    for (std::uint32_t b = 30; b < n_blocks; ++b) {
        scores[2 * n_blocks + b] = -std::numeric_limits<float>::infinity();
    }

    ZeroCopyBuffer scores_buf(scores.size() * sizeof(float));
    std::memcpy(scores_buf.contents(), scores.data(), scores.size() * sizeof(float));
    ZeroCopyBuffer sel_buf(static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
    std::memset(sel_buf.contents(), 0xFF, sel_buf.size());

    id<MTLCommandBuffer> cb = env.command_buffer();
    indexer.encode_topk((__bridge void*)cb, scores_buf.native_buffer(), 0,
                        sel_buf.native_buffer(), 0, M, n_blocks, top_k);
    finish(cb);

    const auto* sel = static_cast<const std::uint32_t*>(sel_buf.contents());
    for (std::uint32_t m = 0; m < M; ++m) {
        std::vector<float> row(scores.begin() + static_cast<std::size_t>(m) * n_blocks,
                               scores.begin() + static_cast<std::size_t>(m + 1) * n_blocks);
        auto want = cpu_topk(row, n_blocks, top_k);
        std::vector<std::uint32_t> got(sel + static_cast<std::size_t>(m) * top_k,
                                      sel + static_cast<std::size_t>(m + 1) * top_k);
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        CHECK(got == want);

        // Exactly the top-k set: every selected score >= every unselected one.
        std::set<std::uint32_t> selected(got.begin(), got.end());
        float min_selected = std::numeric_limits<float>::infinity();
        float max_unselected = -std::numeric_limits<float>::infinity();
        for (std::uint32_t i = 0; i < n_blocks; ++i) {
            if (selected.count(i)) {
                min_selected = std::min(min_selected, row[i]);
            } else {
                max_unselected = std::max(max_unselected, row[i]);
            }
        }
        CHECK(min_selected >= max_unselected);
    }

    // k >= n_blocks selects everything, in position order.
    ZeroCopyBuffer all_buf(static_cast<std::size_t>(n_blocks) * sizeof(std::uint32_t));
    id<MTLCommandBuffer> cb2 = env.command_buffer();
    indexer.encode_topk((__bridge void*)cb2, scores_buf.native_buffer(), 0,
                        all_buf.native_buffer(), 0, 1, n_blocks, n_blocks + 5);
    finish(cb2);
    const auto* all = static_cast<const std::uint32_t*>(all_buf.contents());
    for (std::uint32_t i = 0; i < n_blocks; ++i) CHECK(all[i] == i);
}

// ---------------------------------------------------------------------------
// Indexer BF16 projections
// ---------------------------------------------------------------------------

TEST_CASE("indexer BF16 Q/K projections and per-head norms match a CPU reference") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);
    DenseKernels kernels((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t M = 3;
    constexpr std::uint32_t d_model = 64;
    constexpr std::uint32_t H = 4;
    constexpr std::uint32_t D = 128;
    constexpr std::uint32_t idx_dim = H * D;
    constexpr std::uint32_t idx_k_dim = D; // one shared K head (MQA)
    constexpr float eps = 1e-6f;

    std::mt19937 rng(5);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<float> x(static_cast<std::size_t>(M) * d_model);
    for (auto& v : x) v = round_f16(dist(rng));
    const auto x16 = to_f16(x);
    ZeroCopyBuffer x_buf(x16.size() * sizeof(std::uint16_t));
    std::memcpy(x_buf.contents(), x16.data(), x16.size() * sizeof(std::uint16_t));

    std::vector<float> wq(static_cast<std::size_t>(idx_dim) * d_model);
    std::vector<float> wk(static_cast<std::size_t>(idx_k_dim) * d_model);
    for (auto& v : wq) v = dist(rng);
    for (auto& v : wk) v = dist(rng);
    auto qm = make_bf16_matrix(wq, idx_dim, d_model);
    auto km = make_bf16_matrix(wk, idx_k_dim, d_model);

    std::vector<float> qn(D), kn(D);
    for (auto& v : qn) v = 0.5f + std::abs(dist(rng));
    for (auto& v : kn) v = 0.5f + std::abs(dist(rng));
    auto qn_t = make_gpu_tensor(qn, {D}, false);
    auto kn_t = make_gpu_tensor(kn, {D}, false);

    ZeroCopyBuffer x_bf16(static_cast<std::size_t>(M) * d_model * sizeof(std::uint16_t));
    ZeroCopyBuffer q_f32(static_cast<std::size_t>(M) * idx_dim * sizeof(float));
    ZeroCopyBuffer k_f32(static_cast<std::size_t>(M) * idx_k_dim * sizeof(float));

    id<MTLCommandBuffer> cb = env.command_buffer();
    indexer.encode_f16_to_bf16((__bridge void*)cb, x_buf.native_buffer(), 0,
                               x_bf16.native_buffer(), 0, M * d_model);
    indexer.encode_matmul_bf16_nt((__bridge void*)cb, x_bf16.native_buffer(), 0,
                                 qm.buf.native_buffer(), 0, q_f32.native_buffer(), 0,
                                 M, idx_dim, d_model);
    indexer.encode_matmul_bf16_nt((__bridge void*)cb, x_bf16.native_buffer(), 0,
                                 km.buf.native_buffer(), 0, k_f32.native_buffer(), 0,
                                 M, idx_k_dim, d_model);
    kernels.encode_rmsnorm((__bridge void*)cb, q_f32.native_buffer(), 0,
                           qn_t.buf.native_buffer(), 0, q_f32.native_buffer(), 0,
                           M * H, D, eps, 0.0f, false, false, false);
    // One K head: normalize M rows, not M * heads.
    kernels.encode_rmsnorm((__bridge void*)cb, k_f32.native_buffer(), 0,
                           kn_t.buf.native_buffer(), 0, k_f32.native_buffer(), 0,
                           M, D, eps, 0.0f, false, false, false);
    finish(cb);

    auto cpu_project = [&](const std::vector<float>& w, const std::vector<float>& norm,
                           const float* gpu, std::uint32_t n_heads) {
        for (std::uint32_t m = 0; m < M; ++m) {
            for (std::uint32_t h = 0; h < n_heads; ++h) {
                std::vector<double> row(D);
                double mean_sq = 0.0;
                for (std::uint32_t d = 0; d < D; ++d) {
                    const std::uint32_t n = h * D + d;
                    double acc = 0.0;
                    for (std::uint32_t k = 0; k < d_model; ++k) {
                        const float xv = bf16_to_f32(f32_to_bf16(f16_bits_to_f32(x16[static_cast<std::size_t>(m) * d_model + k])));
                        const float wv = bf16_to_f32(f32_to_bf16(w[static_cast<std::size_t>(n) * d_model + k]));
                        acc += static_cast<double>(xv) * wv;
                    }
                    row[d] = acc;
                    mean_sq += acc * acc;
                }
                const double inv = 1.0 / std::sqrt(mean_sq / D + eps);
                for (std::uint32_t d = 0; d < D; ++d) {
                    const double want = row[d] * inv * norm[d];
                    const double got =
                        gpu[(static_cast<std::size_t>(m) * n_heads + h) * D + d];
                    CHECK(std::abs(got - want) <= 2e-3 + 2e-3 * std::abs(want));
                }
            }
        }
    };
    cpu_project(wq, qn, static_cast<const float*>(q_f32.contents()), H);
    cpu_project(wk, kn, static_cast<const float*>(k_f32.contents()), 1);
}

TEST_CASE("indexer uses one shared K head at the real 4x128 q / 1x128 k geometry") {
    MetalEnv env;
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/4);
    LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/16);

    // Real model shapes: q_proj [4*128, d_model], k_proj [128, d_model], and the
    // K cache is [capacity, 128] (not [capacity, 4*128]).
    CHECK(pack.idx_q.view.rows == cfg.indexer_head_count * cfg.indexer_key_length);
    CHECK(pack.idx_k.view.rows == cfg.indexer_key_length);
    CHECK(pack.idx_k_dim == cfg.indexer_key_length);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::F16;
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);
    KvFixture kv = make_kv(layer, 2);
    ZeroCopyBuffer hidden(static_cast<std::size_t>(16) * cfg.d_model * sizeof(std::uint16_t));
    ActivationChunk chunk{hidden.native_buffer(), 0, 1, 0, cfg.d_model};

    // A K projection sized like a multi-head K cache is rejected.
    std::vector<float> wrong_vals(static_cast<std::size_t>(cfg.indexer_head_count) *
                                      cfg.indexer_key_length * cfg.d_model,
                                  0.1f);
    auto wrong = make_bf16_matrix(wrong_vals, cfg.indexer_head_count * cfg.indexer_key_length,
                                  cfg.d_model);
    Qwen4ExpIndexerWeights bad_weights = pack.indexer_weights;
    bad_weights.k_proj = wrong.view;
    Qwen4ExpIndexerResult result;
    Qwen4ExpIndexerContext bad_ctx;
    bad_ctx.kernel = &indexer;
    bad_ctx.weights = &bad_weights;
    bad_ctx.cache = &pack.indexer_cache;
    bad_ctx.result = &result;

    id<MTLCommandBuffer> cb = env.command_buffer();
    void* enc = kernels.begin_compute_encoder((__bridge void*)cb);
    CHECK_THROWS_AS(layer.run(enc, chunk, pack.lw, kv.kv, bad_ctx), std::invalid_argument);
    kernels.end_compute_encoder(enc);
}

// ---------------------------------------------------------------------------
// Full layer: dense fallback, sparse parity, per-layer compression ratio
// ---------------------------------------------------------------------------

TEST_CASE("short KV falls back to dense attention with identical output") {
    MetalEnv env;
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/32);
    LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/16);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::F16;
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);

    const std::vector<std::uint32_t> chunks = {8, 5, 3};
    std::vector<Qwen4ExpIndexerResult> results;
    const auto sparse_out = run_tokens(env, pack, layer, chunks, /*sparse=*/true, &results);
    const auto dense_out = run_tokens(env, pack, layer, chunks, /*sparse=*/false);

    REQUIRE(results.size() == chunks.size());
    for (const auto& r : results) {
        CHECK_FALSE(r.used_sparse);
        CHECK(r.indices == nullptr);
    }
    REQUIRE(sparse_out.size() == dense_out.size());
    for (std::size_t i = 0; i < sparse_out.size(); ++i) {
        CHECK(sparse_out[i] == dense_out[i]); // same dense kernel: bit-identical
    }
}

TEST_CASE("kv_len > top_k with n_blocks <= top_k stays on dense attention") {
    MetalEnv env;
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/8);
    LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/24);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::F16;
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);

    const std::vector<std::uint32_t> chunks = {12, 5, 1, 6};
    std::vector<Qwen4ExpIndexerResult> results;
    const auto sparse_out = run_tokens(env, pack, layer, chunks, /*sparse=*/true, &results);
    const auto dense_out = run_tokens(env, pack, layer, chunks, /*sparse=*/false);

    REQUIRE(results.size() == chunks.size());
    for (const auto& r : results) {
        // With compress_ratio=4, n_blocks is {3, 5, 5, 6} <= top_k=8 even
        // though kv_len reaches 24 > top_k, so dense attention must stay active.
        CHECK_FALSE(r.used_sparse);
        CHECK(r.selected == 0);
        CHECK(r.indices == nullptr);
    }

    REQUIRE(sparse_out.size() == dense_out.size());
    for (std::size_t i = 0; i < sparse_out.size(); ++i) {
        CHECK(sparse_out[i] == dense_out[i]);
    }
}

TEST_CASE("sparse indexer threshold switches at n_blocks == top_k vs top_k + 1") {
    MetalEnv env;
    // cr = 4, top_k = 4: boundary is 16 tokens (4 blocks) vs 17 tokens (5 blocks).
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/4);
    LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/20);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::Q8_0;
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);

    // Chunk 0: kv_len=16 -> n_blocks=4 == top_k -> dense.
    // Chunk 1: kv_len=17 -> n_blocks=5 == top_k + 1 -> sparse.
    // Chunk 2: kv_len=20 -> n_blocks=5 == top_k + 1 -> sparse.
    const std::vector<std::uint32_t> chunks = {16, 1, 3};
    std::vector<Qwen4ExpIndexerResult> results;
    (void)run_tokens(env, pack, layer, chunks, /*sparse=*/true, &results);

    REQUIRE(results.size() == 3);
    CHECK(results[0].n_blocks == 4);
    CHECK_FALSE(results[0].used_sparse);
    CHECK(results[0].selected == 0);

    CHECK(results[1].n_blocks == 5);
    CHECK(results[1].used_sparse);
    CHECK(results[1].selected == 4);

    CHECK(results[2].n_blocks == 5);
    CHECK(results[2].used_sparse);
    CHECK(results[2].selected == 4);
}

TEST_CASE("per-layer compression ratio decides block granularity and selection") {
    MetalEnv env;
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/4);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::F16;

    const std::vector<std::uint32_t> chunks = {10, 6};
    const std::uint32_t total = 16;

    for (const std::uint32_t layer_idx : {0u, 1u}) {
        LayerPack pack = make_layer_pack(env, cfg, layer_idx, total);
        Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);
        std::vector<Qwen4ExpIndexerResult> results;
        run_tokens(env, pack, layer, chunks, /*sparse=*/true, &results);

        const std::uint32_t cr = std::max(1u, cfg.compress_ratio(layer_idx));
        std::uint32_t pos = 0;
        for (std::size_t c = 0; c < chunks.size(); ++c) {
            const std::uint32_t kv_len = pos + chunks[c];
            const std::uint32_t expected_blocks = (kv_len + cr - 1) / cr;
            const bool expect_sparse = expected_blocks > cfg.indexer_top_k;
            CHECK(results[c].n_blocks == expected_blocks);
            CHECK(results[c].used_sparse == expect_sparse);
            CHECK(results[c].selected == (expect_sparse ? cfg.indexer_top_k : 0u));
            pos = kv_len;
        }

        // When sparse ran (layer 1, cr=1), the last chunk's selection is readable and in range.
        if (results.back().used_sparse) {
            REQUIRE(results.back().indices != nullptr);
            for (std::uint32_t i = 0; i < results.back().selected; ++i) {
                CHECK(results.back().indices[i] < results.back().n_blocks);
            }
        } else {
            CHECK(results.back().indices == nullptr);
        }
    }
}

TEST_CASE("sparse gather attention Q8_0 matches F16 gather and CPU Q8_0 reference") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t P = 8;     // page tokens
    constexpr std::uint32_t HKV = 1;   // shared KV head
    constexpr std::uint32_t HQ = 2;    // query heads (GQA 2:1)
    constexpr std::uint32_t DH = 64;   // two 32-wide Q8_0 blocks per position
    constexpr std::uint32_t kv_len = 20;
    constexpr std::uint32_t cr = 2;
    constexpr std::uint32_t top_k = 4;
    constexpr std::uint32_t M = 3;
    constexpr std::uint32_t q_start = 8;
    const std::uint32_t n_blocks = (kv_len + cr - 1) / cr;
    const std::uint32_t n_pages = (kv_len + P - 1) / P;
    const std::uint32_t q8_blocks_per_tok = DH / 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    REQUIRE(top_k < n_blocks);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q(static_cast<std::size_t>(M) * HQ * DH);
    for (auto& x : q) x = round_f16(dist(rng));
    const std::size_t page_elems = static_cast<std::size_t>(HKV) * P * DH;
    std::vector<float> k(page_elems * n_pages), v(page_elems * n_pages);
    for (auto& x : k) x = round_f16(dist(rng));
    for (auto& x : v) x = round_f16(dist(rng));

    // Quantize K and V pages into Q8_0 layout (34 bytes per 32 elements) and
    // record the dequantized values for the CPU reference.
    const std::size_t page_q8_bytes = static_cast<std::size_t>(HKV) * P * q8_blocks_per_tok * 34;
    auto pack_q8_0 = [&](const std::vector<float>& src, std::vector<float>& deq_out) {
        ZeroCopyBuffer buf(page_q8_bytes * n_pages);
        auto* dst = static_cast<std::uint8_t*>(buf.contents());
        deq_out.resize(src.size());
        for (std::size_t blk = 0; blk < src.size() / 32; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 32; ++i) {
                amax = std::max(amax, std::abs(src[blk * 32 + i]));
            }
            const float d = amax / 127.0f;
            const std::uint16_t d_bits = f32_to_f16_bits(d);
            const float d_f16 = f16_bits_to_f32(d_bits);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            std::uint8_t* out_blk = dst + blk * 34;
            std::memcpy(out_blk, &d_bits, sizeof(d_bits));
            for (std::size_t i = 0; i < 32; ++i) {
                const int qi = std::clamp(static_cast<int>(std::rint(src[blk * 32 + i] * inv_d)),
                                          -127, 127);
                const auto q_char = static_cast<std::int8_t>(qi);
                std::memcpy(out_blk + 2 + i, &q_char, 1);
                deq_out[blk * 32 + i] = d_f16 * static_cast<float>(q_char);
            }
        }
        return buf;
    };

    std::vector<float> k_deq, v_deq;
    ZeroCopyBuffer k_q8_buf = pack_q8_0(k, k_deq);
    ZeroCopyBuffer v_q8_buf = pack_q8_0(v, v_deq);

    auto to_buf = [](const std::vector<float>& src) {
        ZeroCopyBuffer buf(src.size() * sizeof(std::uint16_t));
        const auto h = to_f16(src);
        std::memcpy(buf.contents(), h.data(), h.size() * sizeof(std::uint16_t));
        return buf;
    };
    ZeroCopyBuffer q_buf = to_buf(q);
    ZeroCopyBuffer k_f16_buf = to_buf(k);
    ZeroCopyBuffer v_f16_buf = to_buf(v);

    std::vector<std::uint32_t> pt(n_pages);
    for (std::uint32_t p = 0; p < n_pages; ++p) pt[p] = (p + 1) % n_pages;
    std::vector<std::uint32_t> sel = {
        0, 1, 3, 4,
        1, 2, 5, 6,
        0, 3, 4, 7,
    };

    ZeroCopyBuffer pt_buf(n_pages * sizeof(std::uint32_t));
    std::memcpy(pt_buf.contents(), pt.data(), pt.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer sel_buf(sel.size() * sizeof(std::uint32_t));
    std::memcpy(sel_buf.contents(), sel.data(), sel.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer out_q8_buf(static_cast<std::size_t>(M) * HQ * DH * sizeof(std::uint16_t));
    ZeroCopyBuffer out_f16_buf(static_cast<std::size_t>(M) * HQ * DH * sizeof(std::uint16_t));
    std::memset(out_q8_buf.contents(), 0, out_q8_buf.size());
    std::memset(out_f16_buf.contents(), 0, out_f16_buf.size());

    id<MTLCommandBuffer> cb = env.command_buffer();
    indexer.encode_gather_attention_q8_0((__bridge void*)cb,
                                         q_buf.native_buffer(), 0,
                                         k_q8_buf.native_buffer(), v_q8_buf.native_buffer(),
                                         pt_buf.native_buffer(),
                                         sel_buf.native_buffer(), 0,
                                         out_q8_buf.native_buffer(), 0,
                                         q_start, M, kv_len, top_k, cr, top_k,
                                         HQ, HKV, DH, P, scale);
    indexer.encode_gather_attention((__bridge void*)cb,
                                    q_buf.native_buffer(), 0,
                                    k_f16_buf.native_buffer(), v_f16_buf.native_buffer(),
                                    pt_buf.native_buffer(),
                                    sel_buf.native_buffer(), 0,
                                    out_f16_buf.native_buffer(), 0,
                                    q_start, M, kv_len, top_k, cr, top_k,
                                    HQ, HKV, DH, P, scale);
    finish(cb);

    auto kv_at = [&](const std::vector<float>& buf, std::uint32_t pos, std::uint32_t d) {
        const std::uint32_t phys = pt[pos / P];
        return static_cast<double>(buf[(static_cast<std::size_t>(phys) * HKV * P + pos % P) *
                                           DH + d]);
    };

    const auto* got_q8_h = static_cast<const std::uint16_t*>(out_q8_buf.contents());
    const auto* got_f16_h = static_cast<const std::uint16_t*>(out_f16_buf.contents());
    std::vector<float> got_q8(static_cast<std::size_t>(M) * HQ * DH);
    std::vector<float> got_f16(static_cast<std::size_t>(M) * HQ * DH);
    for (std::size_t i = 0; i < got_q8.size(); ++i) {
        got_q8[i] = f16_bits_to_f32(got_q8_h[i]);
        got_f16[i] = f16_bits_to_f32(got_f16_h[i]);
    }

    // Q8_0 gather vs F16 gather parity.
    CHECK(cosine_similarity(got_q8, got_f16) >= 0.9999);

    // Exact match against CPU reference over dequantized Q8_0 pages.
    for (std::uint32_t m = 0; m < M; ++m) {
        const std::uint32_t q_pos = q_start + m;
        for (std::uint32_t h = 0; h < HQ; ++h) {
            std::vector<std::uint32_t> positions;
            for (std::uint32_t s = 0; s < top_k; ++s) {
                const std::uint32_t b = sel[static_cast<std::size_t>(m) * top_k + s];
                const std::uint32_t begin = b * cr;
                const std::uint32_t end = std::min(begin + cr, std::min(kv_len, q_pos + 1));
                for (std::uint32_t pos = begin; pos < end; ++pos) positions.push_back(pos);
            }
            REQUIRE_FALSE(positions.empty());
            std::vector<double> scores(positions.size());
            double max_score = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < positions.size(); ++i) {
                double acc = 0.0;
                for (std::uint32_t d = 0; d < DH; ++d) {
                    acc += static_cast<double>(q[(static_cast<std::size_t>(m) * HQ + h) * DH + d]) *
                           kv_at(k_deq, positions[i], d);
                }
                scores[i] = acc * scale;
                max_score = std::max(max_score, scores[i]);
            }
            double denom = 0.0;
            for (auto& s : scores) {
                s = std::exp(s - max_score);
                denom += s;
            }
            for (std::uint32_t d = 0; d < DH; ++d) {
                double acc = 0.0;
                for (std::size_t i = 0; i < positions.size(); ++i) {
                    acc += scores[i] / denom * kv_at(v_deq, positions[i], d);
                }
                const float want = round_f16(static_cast<float>(acc));
                const float g = got_q8[(static_cast<std::size_t>(m) * HQ + h) * DH + d];
                CHECK(std::abs(g - want) <= 2e-3f + 2e-3f * std::abs(want));
            }
        }
    }
}

TEST_CASE("Q8_0 sparse attention falls back below top-k and matches dense Q8_0 and F16 gather above top-k") {
    MetalEnv env;
    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);

    // Below top_k: Q8_0 falls back to dense Q8_0 bit-identically.
    {
        const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/32);
        LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/16);
        Qwen4ExpAttentionOptions opts;
        opts.max_chunk_tokens = 16;
        opts.page_tokens = 8;
        opts.kv_type = KvQuantType::Q8_0;
        Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);

        const std::vector<std::uint32_t> chunks = {8, 5, 3};
        std::vector<Qwen4ExpIndexerResult> results;
        const auto sparse_out = run_tokens(env, pack, layer, chunks, /*sparse=*/true, &results);
        const auto dense_out = run_tokens(env, pack, layer, chunks, /*sparse=*/false);

        REQUIRE(results.size() == chunks.size());
        for (const auto& r : results) {
            CHECK_FALSE(r.used_sparse);
            CHECK(r.indices == nullptr);
        }
        REQUIRE(sparse_out.size() == dense_out.size());
        for (std::size_t i = 0; i < sparse_out.size(); ++i) {
            CHECK(sparse_out[i] == dense_out[i]);
        }
    }

    // kv_len > top_k but n_blocks <= top_k: Q8_0 stays on dense Q8_0 bit-identically.
    {
        const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/8);
        LayerPack pack_q8 = make_layer_pack(env, cfg, 0, /*total_tokens=*/24);
        Qwen4ExpAttentionOptions opts_q8;
        opts_q8.max_chunk_tokens = 16;
        opts_q8.page_tokens = 8;
        opts_q8.kv_type = KvQuantType::Q8_0;
        Qwen4ExpFullAttentionLayer layer_q8(cfg, kernels, paged_attn, opts_q8);

        const std::vector<std::uint32_t> chunks = {12, 5, 1, 6};
        std::vector<Qwen4ExpIndexerResult> results_q8;
        const auto sparse_q8 = run_tokens(env, pack_q8, layer_q8, chunks, /*sparse=*/true, &results_q8);
        const auto dense_q8 = run_tokens(env, pack_q8, layer_q8, chunks, /*sparse=*/false);

        for (const auto& r : results_q8) {
            CHECK_FALSE(r.used_sparse);
            CHECK(r.selected == 0);
            CHECK(r.indices == nullptr);
        }
        REQUIRE(sparse_q8.size() == dense_q8.size());
        for (std::size_t i = 0; i < sparse_q8.size(); ++i) {
            CHECK(sparse_q8[i] == dense_q8[i]);
        }
    }

    // Above top_k with partial block selection: Q8_0 gather matches F16 gather.
    {
        const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/2);
        LayerPack pack_q8 = make_layer_pack(env, cfg, 0, /*total_tokens=*/24);
        LayerPack pack_f16 = make_layer_pack(env, cfg, 0, /*total_tokens=*/24);
        Qwen4ExpAttentionOptions opts_q8;
        opts_q8.max_chunk_tokens = 16;
        opts_q8.page_tokens = 8;
        opts_q8.kv_type = KvQuantType::Q8_0;
        Qwen4ExpFullAttentionLayer layer_q8(cfg, kernels, paged_attn, opts_q8);

        Qwen4ExpAttentionOptions opts_f16 = opts_q8;
        opts_f16.kv_type = KvQuantType::F16;
        Qwen4ExpFullAttentionLayer layer_f16(cfg, kernels, paged_attn, opts_f16);

        const std::vector<std::uint32_t> chunks = {12, 12};
        std::vector<Qwen4ExpIndexerResult> results_q8;
        const auto sparse_q8 = run_tokens(env, pack_q8, layer_q8, chunks, /*sparse=*/true, &results_q8);
        const auto sparse_f16 = run_tokens(env, pack_f16, layer_f16, chunks, /*sparse=*/true);

        for (const auto& r : results_q8) {
            CHECK(r.used_sparse);
            CHECK(r.selected == std::min(cfg.indexer_top_k, r.n_blocks));
        }
        CHECK(cosine_similarity(sparse_q8, sparse_f16) >= 0.999);
    }
}

TEST_CASE("sparse indexer rejects undersized K caches") {
    MetalEnv env;
    const Qwen4ExpConfig cfg = make_test_config(/*top_k=*/4);
    LayerPack pack = make_layer_pack(env, cfg, 0, /*total_tokens=*/16);

    DenseKernels kernels((__bridge void*)env.device, *env.runtime);
    PagedAttention paged_attn((__bridge void*)env.device, *env.runtime);
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);
    Qwen4ExpAttentionOptions opts;
    opts.max_chunk_tokens = 16;
    opts.page_tokens = 8;
    opts.kv_type = KvQuantType::F16;
    Qwen4ExpFullAttentionLayer layer(cfg, kernels, paged_attn, opts);
    KvFixture kv16 = make_kv(layer, 2);
    ZeroCopyBuffer hidden(static_cast<std::size_t>(16) * cfg.d_model * sizeof(std::uint16_t));
    ActivationChunk chunk{hidden.native_buffer(), 0, 1, 0, cfg.d_model};

    Qwen4ExpIndexerResult result;
    Qwen4ExpIndexerContext ctx;
    ctx.kernel = &indexer;
    ctx.weights = &pack.indexer_weights;
    ctx.result = &result;

    Qwen4ExpIndexerCache small = pack.indexer_cache;
    small.capacity_tokens = 0;
    ctx.cache = &small;

    id<MTLCommandBuffer> cb = env.command_buffer();
    void* enc = kernels.begin_compute_encoder((__bridge void*)cb);
    CHECK_THROWS_AS(layer.run(enc, chunk, pack.lw, kv16.kv, ctx), std::invalid_argument);
    kernels.end_compute_encoder(enc);
}

TEST_CASE("sparse gather attention Q8_0 split-K matches single-split") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t P = 8;
    constexpr std::uint32_t HKV = 2;
    constexpr std::uint32_t HQ = 16;
    constexpr std::uint32_t DH = 128;
    constexpr std::uint32_t kv_len = 260;
    constexpr std::uint32_t cr = 4;
    constexpr std::uint32_t n_blocks = (kv_len + cr - 1) / cr;
    constexpr std::uint32_t sel_count = 19; // intentionally non-divisible by 4 and 8
    constexpr std::uint32_t top_k = 32;
    constexpr std::uint32_t q_start = kv_len - 1;
    const std::uint32_t n_pages = (kv_len + P - 1) / P;
    const std::uint32_t q8_blocks_per_tok = DH / 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));

    std::mt19937 rng(291);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q(static_cast<std::size_t>(HQ) * DH);
    for (auto& x : q) x = round_f16(dist(rng));
    const std::size_t page_elems = static_cast<std::size_t>(HKV) * P * DH;
    std::vector<float> k(page_elems * n_pages), v(page_elems * n_pages);
    for (auto& x : k) x = round_f16(dist(rng));
    for (auto& x : v) x = round_f16(dist(rng));

    const std::size_t page_q8_bytes = static_cast<std::size_t>(HKV) * P * q8_blocks_per_tok * 34;
    auto pack_q8_0 = [&](const std::vector<float>& src) {
        ZeroCopyBuffer buf(page_q8_bytes * n_pages);
        auto* dst = static_cast<std::uint8_t*>(buf.contents());
        for (std::size_t blk = 0; blk < src.size() / 32; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 32; ++i) {
                amax = std::max(amax, std::abs(src[blk * 32 + i]));
            }
            const float d = amax / 127.0f;
            const std::uint16_t d_bits = f32_to_f16_bits(d);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            std::uint8_t* out_blk = dst + blk * 34;
            std::memcpy(out_blk, &d_bits, sizeof(d_bits));
            for (std::size_t i = 0; i < 32; ++i) {
                const int qi = std::clamp(static_cast<int>(std::rint(src[blk * 32 + i] * inv_d)),
                                          -127, 127);
                const auto q_char = static_cast<std::int8_t>(qi);
                std::memcpy(out_blk + 2 + i, &q_char, 1);
            }
        }
        return buf;
    };

    ZeroCopyBuffer k_q8 = pack_q8_0(k);
    ZeroCopyBuffer v_q8 = pack_q8_0(v);
    ZeroCopyBuffer q_buf(q.size() * sizeof(std::uint16_t));
    const auto q_h = to_f16(q);
    std::memcpy(q_buf.contents(), q_h.data(), q_h.size() * sizeof(std::uint16_t));

    std::vector<std::uint32_t> pt(n_pages);
    for (std::uint32_t p = 0; p < n_pages; ++p) pt[p] = (p + 3) % n_pages;
    ZeroCopyBuffer pt_buf(pt.size() * sizeof(std::uint32_t));
    std::memcpy(pt_buf.contents(), pt.data(), pt.size() * sizeof(std::uint32_t));

    // Include partial last block and non-monotonic block ids.
    std::vector<std::uint32_t> sel(top_k, 0);
    for (std::uint32_t i = 0; i < sel_count; ++i) {
        sel[i] = (i * 3 + 1) % n_blocks;
    }
    ZeroCopyBuffer sel_buf(sel.size() * sizeof(std::uint32_t));
    std::memcpy(sel_buf.contents(), sel.data(), sel.size() * sizeof(std::uint32_t));

    auto run_with_splits = [&](std::uint32_t sc, std::uint32_t n_splits) {
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(HQ) * DH * sizeof(std::uint16_t));
        std::memset(out_buf.contents(), 0, out_buf.size());
        ZeroCopyBuffer partials(static_cast<std::size_t>(std::max(1u, n_splits)) * HQ *
                                (DH + 2u) * sizeof(float));
        id<MTLCommandBuffer> cb = env.command_buffer();
        indexer.encode_gather_attention_q8_0(
            (__bridge void*)cb,
            q_buf.native_buffer(), 0,
            k_q8.native_buffer(), v_q8.native_buffer(),
            pt_buf.native_buffer(),
            sel_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            q_start, /*n_q_tokens=*/1, kv_len, sc, cr, top_k,
            HQ, HKV, DH, P, scale,
            n_splits > 1 ? partials.native_buffer() : nullptr,
            n_splits);
        finish(cb);
        const auto* h = static_cast<const std::uint16_t*>(out_buf.contents());
        std::vector<float> out(static_cast<std::size_t>(HQ) * DH);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = f16_bits_to_f32(h[i]);
        return out;
    };

    const auto ref = run_with_splits(sel_count, 1);
    for (const std::uint32_t splits : {2u, 4u, 8u}) {
        const auto got = run_with_splits(sel_count, splits);
        CHECK(cosine_similarity(got, ref) >= 0.999999);
        float max_err = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_err = std::max(max_err, std::abs(got[i] - ref[i]));
        }
        CHECK(max_err <= 2e-3f);
    }

    // Edge case: n_splits > sel_count leaves trailing splits empty (m == -INFINITY).
    const auto ref_small = run_with_splits(3, 1);
    const auto got_small = run_with_splits(3, 8);
    CHECK(cosine_similarity(got_small, ref_small) >= 0.999999);
    float max_small_err = 0.0f;
    for (std::size_t i = 0; i < ref_small.size(); ++i) {
        max_small_err = std::max(max_small_err, std::abs(got_small[i] - ref_small[i]));
    }
    CHECK(max_small_err <= 2e-3f);
}

TEST_CASE("si_gather_attention_q8_0 split-K for M=2..8 matches single-split (#344)") {
    constexpr std::uint32_t HQ = 16;
    constexpr std::uint32_t HKV = 2;
    constexpr std::uint32_t DH = 256;
    constexpr std::uint32_t P = 256;
    constexpr std::uint32_t kv_len = 512;
    constexpr std::uint32_t cr = 4;
    constexpr std::uint32_t n_blocks = kv_len / cr;
    constexpr std::uint32_t top_k = 32;
    constexpr std::uint32_t sel_count = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));

    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    std::mt19937 rng(3220u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const std::uint32_t n_pages = (kv_len + P - 1) / P;
    const std::size_t page_elems = static_cast<std::size_t>(P) * HKV * DH;
    std::vector<float> k_f32(n_pages * page_elems), v_f32(n_pages * page_elems);
    for (auto& x : k_f32) x = dist(rng);
    for (auto& x : v_f32) x = dist(rng);
    const std::size_t page_q8_bytes = static_cast<std::size_t>(HKV) * P * (DH / 32) * 34;
    auto pack_q8_0 = [&](const std::vector<float>& src) {
        ZeroCopyBuffer buf(page_q8_bytes * n_pages);
        auto* dst = static_cast<std::uint8_t*>(buf.contents());
        for (std::size_t blk = 0; blk < src.size() / 32; ++blk) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < 32; ++i) {
                amax = std::max(amax, std::abs(src[blk * 32 + i]));
            }
            const float d = amax / 127.0f;
            const std::uint16_t d_bits = f32_to_f16_bits(d);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            std::uint8_t* out_blk = dst + blk * 34;
            std::memcpy(out_blk, &d_bits, sizeof(d_bits));
            for (std::size_t i = 0; i < 32; ++i) {
                const int qi = std::clamp(static_cast<int>(std::rint(src[blk * 32 + i] * inv_d)),
                                          -127, 127);
                const auto q_char = static_cast<std::int8_t>(qi);
                std::memcpy(out_blk + 2 + i, &q_char, 1);
            }
        }
        return buf;
    };
    ZeroCopyBuffer k_q8 = pack_q8_0(k_f32);
    ZeroCopyBuffer v_q8 = pack_q8_0(v_f32);

    std::vector<std::uint32_t> pt(n_pages);
    for (std::uint32_t i = 0; i < n_pages; ++i) pt[i] = i;
    ZeroCopyBuffer pt_buf(pt.size() * sizeof(std::uint32_t));
    std::memcpy(pt_buf.contents(), pt.data(), pt_buf.size());

    const std::size_t q_max_elems = 8u * HQ * DH;
    ZeroCopyBuffer q_buf(q_max_elems * sizeof(std::uint16_t));
    auto* qp = static_cast<std::uint16_t*>(q_buf.contents());
    for (std::size_t i = 0; i < q_max_elems; ++i) qp[i] = f32_to_f16_bits(dist(rng));

    std::vector<std::uint32_t> sel(8u * top_k, 0u);
    for (std::uint32_t r = 0; r < 8u; ++r) {
        for (std::uint32_t j = 0; j < sel_count; ++j) {
            sel[r * top_k + j] = (r + j) % n_blocks;
        }
    }
    ZeroCopyBuffer sel_buf(sel.size() * sizeof(std::uint32_t));
    std::memcpy(sel_buf.contents(), sel.data(), sel_buf.size());

    ZeroCopyBuffer out_ref(q_max_elems * sizeof(std::uint16_t));
    ZeroCopyBuffer out_split(q_max_elems * sizeof(std::uint16_t));
    ZeroCopyBuffer partials(8u * 8u * HQ * (DH + 2u) * sizeof(float));

    for (const std::uint32_t m : {2u, 4u, 5u, 6u, 8u}) {
        CAPTURE(m);
        const std::size_t out_bytes = static_cast<std::size_t>(m) * HQ * DH * sizeof(std::uint16_t);
        std::memset(out_ref.contents(), 0, out_bytes);
        std::memset(out_split.contents(), 0, out_bytes);
        std::memset(partials.contents(), 0xAA, partials.size());

        auto run = [&](void* dst, std::uint32_t splits, void* part) {
            id<MTLCommandBuffer> cb = env.command_buffer();
            indexer.encode_gather_attention_q8_0(
                (__bridge void*)cb,
                q_buf.native_buffer(), 0,
                k_q8.native_buffer(), v_q8.native_buffer(),
                pt_buf.native_buffer(),
                sel_buf.native_buffer(), 0,
                dst, 0,
                kv_len - m, m, kv_len, sel_count, cr, top_k,
                HQ, HKV, DH, P, scale,
                part, splits);
            finish(cb);
        };
        run(out_ref.native_buffer(), 1u, nullptr);
        run(out_split.native_buffer(), 8u, partials.native_buffer());
        const std::size_t out_elems = static_cast<std::size_t>(m) * HQ * DH;
        const auto* r_ptr = static_cast<const std::uint16_t*>(out_ref.contents());
        const auto* s_ptr = static_cast<const std::uint16_t*>(out_split.contents());
        std::vector<float> r_f32(out_elems), s_f32(out_elems);
        for (std::size_t i = 0; i < out_elems; ++i) {
            r_f32[i] = f16_bits_to_f32(r_ptr[i]);
            s_f32[i] = f16_bits_to_f32(s_ptr[i]);
        }
        CHECK(cosine_similarity(s_f32, r_f32) >= 0.99999);
    }
}

TEST_CASE("si_matmul_bf16_nt matches CPU FP32 reference across decode and prefill shapes") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    struct Shape {
        std::uint32_t M;
        std::uint32_t N;
        std::uint32_t K;
    };
    const std::vector<Shape> shapes = {
        {1, 128, 2048},
        {1, 512, 2048},
        {3, 64, 129}, // non-multiple-of-32 K
        {64, 512, 2048}, // aligned prefill tile
        {70, 73, 129},   // unaligned prefill M, N, K
    };

    std::mt19937 rng(292);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    for (const auto& s : shapes) {
        CAPTURE(s.M);
        CAPTURE(s.N);
        CAPTURE(s.K);

        std::vector<float> a_f32(static_cast<std::size_t>(s.M) * s.K);
        std::vector<float> w_f32(static_cast<std::size_t>(s.N) * s.K);
        ZeroCopyBuffer a_buf(a_f32.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer w_buf(w_f32.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer c_buf(static_cast<std::size_t>(s.M) * s.N * sizeof(float));

        auto* a_bf16 = static_cast<std::uint16_t*>(a_buf.contents());
        auto* w_bf16 = static_cast<std::uint16_t*>(w_buf.contents());
        for (std::size_t i = 0; i < a_f32.size(); ++i) {
            a_bf16[i] = f32_to_bf16(dist(rng));
            a_f32[i] = bf16_to_f32(a_bf16[i]);
        }
        for (std::size_t i = 0; i < w_f32.size(); ++i) {
            w_bf16[i] = f32_to_bf16(dist(rng));
            w_f32[i] = bf16_to_f32(w_bf16[i]);
        }

        id<MTLCommandBuffer> cb = env.command_buffer();
        indexer.encode_matmul_bf16_nt((__bridge void*)cb,
                                      a_buf.native_buffer(), 0,
                                      w_buf.native_buffer(), 0,
                                      c_buf.native_buffer(), 0,
                                      s.M, s.N, s.K);
        finish(cb);

        const auto* got = static_cast<const float*>(c_buf.contents());
        float max_err = 0.0f;
        for (std::uint32_t m = 0; m < s.M; ++m) {
            for (std::uint32_t n = 0; n < s.N; ++n) {
                double acc = 0.0;
                for (std::uint32_t k = 0; k < s.K; ++k) {
                    acc += static_cast<double>(a_f32[static_cast<std::size_t>(m) * s.K + k]) *
                           static_cast<double>(w_f32[static_cast<std::size_t>(n) * s.K + k]);
                }
                const float err = std::abs(got[static_cast<std::size_t>(m) * s.N + n] -
                                           static_cast<float>(acc));
                max_err = std::max(max_err, err);
            }
        }
        CHECK(max_err <= 1e-4f);
    }
}

TEST_CASE("si_scores prefill tiled MMA matches CPU reference across causal and tail tiles (#371)") {
    MetalEnv env;
    SparseIndexer indexer((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t H = 4;
    constexpr std::uint32_t D = 128;
    constexpr std::uint32_t qd = H * D;

    struct Case {
        std::uint32_t M;
        std::uint32_t kv_len;
        std::uint32_t q_start;
        std::uint32_t cr;
    };
    const std::vector<Case> cases = {
        {64, 512, 448, 4},   // aligned full + diagonal
        {70, 527, 450, 4},   // unaligned M, kv_len tail, causal + future mask
        {33, 265, 190, 4},   // multiple future-masked tiles + diagonal
        {64, 256, 192, 1},   // cr == 1
    };

    std::mt19937 rng(371);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    for (const auto& c : cases) {
        CAPTURE(c.M);
        CAPTURE(c.kv_len);
        CAPTURE(c.q_start);
        CAPTURE(c.cr);

        const std::uint32_t n_blocks = (c.kv_len + c.cr - 1) / c.cr;
        std::vector<float> q(static_cast<std::size_t>(c.M) * qd);
        for (auto& v : q) v = dist(rng);
        std::vector<float> k(static_cast<std::size_t>(c.kv_len) * D);
        for (auto& v : k) v = round_f16(dist(rng));

        ZeroCopyBuffer q_buf(q.size() * sizeof(float));
        std::memcpy(q_buf.contents(), q.data(), q.size() * sizeof(float));
        const auto k16 = to_f16(k);
        ZeroCopyBuffer k_buf(k16.size() * sizeof(std::uint16_t));
        std::memcpy(k_buf.contents(), k16.data(), k16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer scores_buf(static_cast<std::size_t>(c.M) * n_blocks * sizeof(float));
        std::memset(scores_buf.contents(), 0x7f, scores_buf.size());

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        id<MTLCommandBuffer> cb = env.command_buffer();
        indexer.encode_scores((__bridge void*)cb,
                              q_buf.native_buffer(), 0,
                              k_buf.native_buffer(), 0,
                              scores_buf.native_buffer(), 0,
                              c.M, c.kv_len, n_blocks, c.cr, H, D, c.q_start, scale);
        finish(cb);

        // Precompute factored q_sum and verify every (m, b) cell.
        std::vector<double> qsum(static_cast<std::size_t>(c.M) * D, 0.0);
        for (std::uint32_t m = 0; m < c.M; ++m) {
            for (std::uint32_t h = 0; h < H; ++h) {
                for (std::uint32_t d = 0; d < D; ++d) {
                    qsum[static_cast<std::size_t>(m) * D + d] +=
                        static_cast<double>(q[(static_cast<std::size_t>(m) * H + h) * D + d]);
                }
            }
        }
        const auto* got = static_cast<const float*>(scores_buf.contents());
        for (std::uint32_t m = 0; m < c.M; ++m) {
            const std::uint32_t q_pos = c.q_start + m;
            for (std::uint32_t b = 0; b < n_blocks; ++b) {
                const std::uint32_t begin = b * c.cr;
                const float g = got[static_cast<std::size_t>(m) * n_blocks + b];
                if (begin > q_pos) {
                    CHECK(std::isinf(g));
                    CHECK(g < 0.0f);
                } else {
                    const std::uint32_t end =
                        std::min((b + 1) * c.cr, std::min(c.kv_len, q_pos + 1));
                    double acc = 0.0;
                    for (std::uint32_t d = 0; d < D; ++d) {
                        double ksum = 0.0;
                        for (std::uint32_t pos = begin; pos < end; ++pos) {
                            ksum += static_cast<double>(
                                f16_bits_to_f32(k16[static_cast<std::size_t>(pos) * D + d]));
                        }
                        acc += qsum[static_cast<std::size_t>(m) * D + d] * ksum;
                    }
                    const float want = static_cast<float>(
                        acc * static_cast<double>(scale) / static_cast<double>(end - begin));
                    CHECK(std::abs(g - want) <= 1e-4f + 1e-4f * std::abs(want));
                }
            }
        }
    }
}
