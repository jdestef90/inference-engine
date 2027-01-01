#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/dflash2_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/dflash2_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace m1infer::core;
using namespace m1infer::metal;

namespace {

inline std::uint16_t f32_to_f16(float v) {
    _Float16 h = static_cast<_Float16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_to_f32(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

std::vector<float> make_random_vec(std::size_t n, float scale, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<std::uint16_t> to_f16_vec(const std::vector<float>& src) {
    std::vector<std::uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = f32_to_f16(src[i]);
    return out;
}

DFlash2SyntheticWeights make_synthetic_weights(const DFlash2Config& cfg, bool q4_0 = false) {
    DFlash2SyntheticWeights w;
    w.quantize_q4_0 = q4_0;
    const std::size_t num_taps = cfg.num_taps();
    const std::size_t d = cfg.d_model;
    const std::size_t qd = cfg.q_dim();
    const std::size_t kvd = cfg.kv_dim();
    const std::size_t ff = cfg.d_ff;
    const std::size_t mod_out = static_cast<std::size_t>(cfg.conv_groups) * 2u;

    std::uint32_t seed = 101u;
    w.fc_weight = make_random_vec(d * num_taps * d, 0.05f, seed++);
    w.fc_norm.assign(d, 1.0f);
    w.final_norm.assign(d, 1.0f);

    w.layers.resize(cfg.n_layers);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lw = w.layers[l];
        lw.attn_norm.assign(d, 1.0f);
        lw.ffn_norm.assign(d, 1.0f);
        lw.q_norm.assign(cfg.head_dim, 1.0f);
        lw.k_norm.assign(cfg.head_dim, 1.0f);

        lw.attn_q = make_random_vec(qd * d, 0.05f, seed++);
        lw.attn_k = make_random_vec(kvd * d, 0.05f, seed++);
        lw.attn_v = make_random_vec(kvd * d, 0.05f, seed++);
        lw.attn_o = make_random_vec(d * qd, 0.05f, seed++);

        lw.ffn_gate = make_random_vec(ff * d, 0.05f, seed++);
        lw.ffn_up = make_random_vec(ff * d, 0.05f, seed++);
        lw.ffn_down = make_random_vec(d * ff, 0.05f, seed++);

        auto init_conv = [&](DFlash2ConvWeights& c) {
            c.base_kernel.assign(mod_out, 0.0f);
            for (std::uint32_t g = 0; g < cfg.conv_groups; ++g) {
                c.base_kernel[g * 2u + 0u] = 0.8f;
                c.base_kernel[g * 2u + 1u] = 0.2f;
            }
            c.mod_proj = make_random_vec(mod_out * d, 0.02f, seed++);
        };
        init_conv(lw.pre_attn_conv);
        init_conv(lw.post_attn_conv);
        init_conv(lw.pre_mlp_conv);
        init_conv(lw.post_mlp_conv);
    }

    w.selector_a = make_random_vec(static_cast<std::size_t>(cfg.vocab_size) * cfg.selector_rank, 0.05f, seed++);
    w.selector_b = make_random_vec(static_cast<std::size_t>(cfg.vocab_size) * cfg.selector_rank, 0.05f, seed++);
    w.selector_h = make_random_vec(d * cfg.selector_rank, 0.02f, seed++);
    return w;
}

} // namespace

TEST_CASE("DFlash2 fc projection + RMSNorm over concatenated target taps") {
    constexpr std::uint32_t num_taps = 3;
    constexpr std::uint32_t M = 4;
    constexpr std::uint32_t d_model = 32;
    constexpr float eps = 1e-6f;

    const auto taps_f32 = make_random_vec(num_taps * M * d_model, 0.5f, 11u);
    const auto fc_w_f32 = make_random_vec(d_model * num_taps * d_model, 0.2f, 22u);
    const auto fc_norm_f32 = make_random_vec(d_model, 1.0f, 33u);

    const auto ref = dflash2_fc_and_norm_cpu(taps_f32, fc_w_f32, fc_norm_f32,
                                             num_taps, M, d_model, eps);

    MetalDevice dev;
    ShaderLibraryOptions s_opts;
    s_opts.no_shader_cache = true;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    s_opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    s_opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
#endif
    ShaderRuntime rt(dev.handle(), s_opts);
    DenseKernels dense(dev.handle(), rt);
    DFlash2Kernels dfk(dev.handle(), rt);

    const auto taps_f16 = to_f16_vec(taps_f32);
    const auto fc_w_f16 = to_f16_vec(fc_w_f32);

    ZeroCopyBuffer taps_buf(taps_f16.size() * 2);
    ZeroCopyBuffer concat_buf(M * num_taps * d_model * 2);
    ZeroCopyBuffer w_buf(fc_w_f16.size() * 2);
    ZeroCopyBuffer norm_buf(fc_norm_f32.size() * 4);
    ZeroCopyBuffer out_buf(M * d_model * 2);

    std::memcpy(taps_buf.contents(), taps_f16.data(), taps_f16.size() * 2);
    std::memcpy(w_buf.contents(), fc_w_f16.data(), fc_w_f16.size() * 2);
    std::memcpy(norm_buf.contents(), fc_norm_f32.data(), fc_norm_f32.size() * 4);

    void* cb = dense.new_command_buffer();
    void* enc = dense.begin_compute_encoder(cb);
    dfk.encode_concat_taps_f16(enc, taps_buf.native_buffer(), 0,
                               concat_buf.native_buffer(), 0,
                               num_taps, M, d_model);
    dense.encode_linear(enc, QuantType::F16, w_buf.native_buffer(), 0,
                        concat_buf.native_buffer(), 0,
                        out_buf.native_buffer(), 0,
                        M, d_model, num_taps * d_model, true, true);
    dense.encode_rmsnorm(enc, out_buf.native_buffer(), 0,
                         norm_buf.native_buffer(), 0,
                         out_buf.native_buffer(), 0,
                         M, d_model, eps, 0.0f, true, false, true, true);
    dense.end_compute_encoder(enc);
    dense.commit_and_wait(cb);

    const auto* got_f16 = reinterpret_cast<const std::uint16_t*>(out_buf.contents());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(f16_to_f32(got_f16[i]) - ref[i]));
    }
    CHECK(max_err < 1e-2f);
}

TEST_CASE("DFlash2 SWA KV ring buffer wrap-around past capacity") {
    SwaKvRing ring;
    ring.capacity = 8;
    ring.reset();
    CHECK(ring.len == 0);
    CHECK(ring.write_pos == 0);
    CHECK(ring.ring_start() == 0);

    // Append 5 tokens (no wrap yet).
    CHECK(ring.advance(5) == 0);
    CHECK(ring.len == 5);
    CHECK(ring.write_pos == 5);
    CHECK(ring.ring_start() == 0);
    CHECK(ring.physical_slot(0) == 0);
    CHECK(ring.physical_slot(4) == 4);

    // Append 5 more tokens (wraps around capacity 8: writes to slots 5,6,7,0,1).
    CHECK(ring.advance(5) == 5);
    CHECK(ring.len == 8);
    CHECK(ring.write_pos == 2);
    CHECK(ring.ring_start() == 2);
    // Oldest valid token is at slot 2; newest valid token is at slot 1.
    CHECK(ring.physical_slot(0) == 2);
    CHECK(ring.physical_slot(5) == 7);
    CHECK(ring.physical_slot(6) == 0);
    CHECK(ring.physical_slot(7) == 1);

    // Append another 8 tokens (full lap).
    CHECK(ring.advance(8) == 2);
    CHECK(ring.len == 8);
    CHECK(ring.write_pos == 2);

    // Reset restores clean state.
    ring.reset();
    CHECK(ring.len == 0);
    CHECK(ring.write_pos == 0);
    CHECK(ring.ring_start() == 0);

    // Verify byte accounting formula (6 layers, 512 cap, 2 KVh, 128 head_dim -> 3.0 MiB).
    CHECK(SwaKvRing::total_kv_bytes(6, 512, 2, 128) == 3u * 1024u * 1024u);
}

TEST_CASE("DFlash2 two-tap grouped dynamic causal conv Metal vs CPU parity") {
    constexpr std::uint32_t M = 8;
    constexpr std::uint32_t dim = 64;
    constexpr std::uint32_t groups = 4;

    const auto x_f32 = make_random_vec(M * dim, 1.0f, 44u);
    const auto base_w_f32 = make_random_vec(groups * 2, 0.8f, 55u);
    const auto mod_f32 = make_random_vec(M * groups * 2, 0.3f, 66u);

    const auto ref = dflash2_dynamic_causal_conv2_cpu(x_f32, base_w_f32, mod_f32, M, dim, groups);

    // Verify strict causality for row 0: depends only on tap 0 (k0 * x[0]).
    for (std::uint32_t d = 0; d < dim; ++d) {
        const std::uint32_t g = d / (dim / groups);
        const float k0 = base_w_f32[g * 2u] + mod_f32[g * 2u];
        CHECK(ref[d] == doctest::Approx(k0 * x_f32[d]).epsilon(1e-5f));
    }

    MetalDevice dev;
    ShaderLibraryOptions s_opts;
    s_opts.no_shader_cache = true;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    s_opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    s_opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
#endif
    ShaderRuntime rt(dev.handle(), s_opts);
    DenseKernels dense(dev.handle(), rt);
    DFlash2Kernels dfk(dev.handle(), rt);

    const auto x_f16 = to_f16_vec(x_f32);
    const auto base_f16 = to_f16_vec(base_w_f32);
    const auto mod_f16 = to_f16_vec(mod_f32);

    ZeroCopyBuffer x_buf(x_f16.size() * 2);
    ZeroCopyBuffer b_buf(base_f16.size() * 2);
    ZeroCopyBuffer m_buf(mod_f16.size() * 2);
    ZeroCopyBuffer out_buf(M * dim * 2);

    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * 2);
    std::memcpy(b_buf.contents(), base_f16.data(), base_f16.size() * 2);
    std::memcpy(m_buf.contents(), mod_f16.data(), mod_f16.size() * 2);

    void* cb = dense.new_command_buffer();
    dfk.encode_dynamic_causal_conv2_f16(cb,
                                        x_buf.native_buffer(), 0,
                                        b_buf.native_buffer(), 0,
                                        m_buf.native_buffer(), 0,
                                        out_buf.native_buffer(), 0,
                                        M, dim, groups);
    dense.commit_and_wait(cb);

    const auto* got_f16 = reinterpret_cast<const std::uint16_t*>(out_buf.contents());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(f16_to_f32(got_f16[i]) - ref[i]));
    }
    CHECK(max_err < 5e-3f);
}

TEST_CASE("DFlash2 low-rank pairwise path selector parity and latency (< 0.1 ms for K=7)") {
    constexpr std::uint32_t K = 7;
    constexpr std::uint32_t top_k = 16;
    constexpr std::uint32_t rank = 256;
    constexpr std::uint32_t vocab_size = 64;

    // 1. Hand-constructed sanity test: pairwise bonus overrides unary top-1.
    std::vector<float> a(vocab_size * rank, 0.0f);
    std::vector<float> b(vocab_size * rank, 0.0f);
    // Transition 0 -> 2 gets +5.0; unary top-1 for slot 0 is token 1 with logit 1.0,
    // token 2 has logit 0.5 -> total 0.5 + 5.0 = 5.5 beats 1.0.
    a[0 * rank + 0] = 2.5f;
    b[2 * rank + 0] = 2.0f;
    // Transition 2 -> 5 gets +3.0.
    a[2 * rank + 1] = 1.5f;
    b[5 * rank + 1] = 2.0f;

    std::vector<TopKCandidate> cands(K * top_k, TopKCandidate{-10.0f, 0u});
    for (std::uint32_t s = 0; s < K; ++s) {
        for (std::uint32_t c = 0; c < top_k; ++c) {
            cands[s * top_k + c] = TopKCandidate{0.05f * static_cast<float>(top_k - c), 10u + c};
        }
    }
    cands[0 * top_k + 0] = TopKCandidate{1.0f, 1u};
    cands[0 * top_k + 1] = TopKCandidate{0.5f, 2u};
    cands[1 * top_k + 0] = TopKCandidate{1.0f, 4u};
    cands[1 * top_k + 1] = TopKCandidate{0.2f, 5u};

    const auto sel = dflash2_select_path_cpu(0, cands, K, top_k, rank, a, b, {}, vocab_size);
    REQUIRE(sel.tokens.size() == K);
    CHECK(sel.tokens[0] == 2);
    CHECK(sel.transition_scores[0] == doctest::Approx(5.5f));
    CHECK(sel.tokens[1] == 5);
    CHECK(sel.transition_scores[1] == doctest::Approx(3.2f));

    // 2. Timing check for K=7, top_k=16, rank=256 (best of 50 runs < 0.1 ms).
    const auto ra = make_random_vec(vocab_size * rank, 0.1f, 77u);
    const auto rb = make_random_vec(vocab_size * rank, 0.1f, 88u);
    const auto rg = make_random_vec(K * rank, 0.5f, 99u);

    double best_ms = 1e9;
    for (int iter = 0; iter < 50; ++iter) {
        const auto t0 = std::chrono::steady_clock::now();
        volatile auto r = dflash2_select_path_cpu(0, cands, K, top_k, rank, ra, rb, rg, vocab_size);
        (void)r;
        const auto t1 = std::chrono::steady_clock::now();
        best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    CHECK(best_ms < 0.1);
}

TEST_CASE("DFlash2Runner synthetic end-to-end draft_block, borrowed views, and MemoryLedger") {
    DFlash2Config cfg;
    cfg.block_size = 8; // K up to 7
    cfg.mask_token_id = 1;
    cfg.target_layer_ids = {1, 3};
    cfg.conv_kernel_size = 2;
    cfg.conv_groups = 4;
    cfg.selector_top_k = 16;
    cfg.selector_rank = 32;
    cfg.n_layers = 2;
    cfg.d_model = 64;
    cfg.n_q_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.d_ff = 128;
    cfg.vocab_size = 64;
    cfg.swa_window = 12; // Small window to exercise wrap-around in test

    // Borrowed target embedding & output buffers (FP16).
    const auto embd_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 200u));
    const auto out_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 201u));
    ZeroCopyBuffer target_embd_buf(embd_f16.size() * 2);
    ZeroCopyBuffer target_out_buf(out_f16.size() * 2);
    std::memcpy(target_embd_buf.contents(), embd_f16.data(), embd_f16.size() * 2);
    std::memcpy(target_out_buf.contents(), out_f16.data(), out_f16.size() * 2);

    SharedTargetViews views;
    views.token_embd_buf = target_embd_buf.native_buffer();
    views.token_embd_offset = 0;
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_out_buf.native_buffer();
    views.output_offset = 0;
    views.output_type = QuantType::F16;
    views.vocab_size = cfg.vocab_size;
    views.d_model = cfg.d_model;

    MemoryLedger ledger(1.0);
    const std::uint64_t before_bytes = ledger.reserved_bytes();

    const auto weights = make_synthetic_weights(cfg, false);
    {
        DFlash2RunnerOptions opts;
        opts.no_shader_cache = true;
        DFlash2Runner runner(cfg, weights, views, &ledger, opts);

        CHECK(runner.weights_bytes() > 0u);
        CHECK(runner.kv_ring_bytes() > 0u);
        CHECK(runner.scratch_bytes() > 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == runner.weights_bytes());
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == runner.kv_ring_bytes());
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == runner.scratch_bytes());
        CHECK(ledger.reserved_bytes() == before_bytes + runner.memory_bytes());

        // Populate a HiddenStateTap buffer and draft K=7 tokens.
        HiddenStateTap tap;
        tap.allocate(&ledger, cfg.target_layer_ids, cfg.block_size, cfg.d_model);
        tap.set_captured_tokens(cfg.block_size);
        for (std::size_t t = 0; t < cfg.num_taps(); ++t) {
            auto* dst = tap.mutable_layer_ptr_f16(static_cast<std::uint32_t>(t));
            const auto vals = to_f16_vec(make_random_vec(cfg.block_size * cfg.d_model, 0.3f, 300u + static_cast<std::uint32_t>(t)));
            std::memcpy(dst, vals.data(), vals.size() * 2);
        }

        const auto r1 = runner.draft_block(5, tap, 0, 7);
        REQUIRE(r1.tokens.size() == 7);
        CHECK(r1.unary_top_logits.size() == 7);
        for (const auto tok : r1.tokens) {
            CHECK(tok >= 0);
            CHECK(static_cast<std::uint32_t>(tok) < cfg.vocab_size);
        }
        CHECK(runner.kv_ring_len() == 8u);

        // Second pass wraps around swa_window=12 (8 + 6 = 14 > 12).
        const auto r2 = runner.draft_block(r1.tokens.back(), tap, 8, 5);
        REQUIRE(r2.tokens.size() == 5);
        CHECK(runner.kv_ring_len() == 12u);
        CHECK(runner.kv_ring_write_pos() == 2u);

        // Reset clears ring state.
        runner.reset();
        CHECK(runner.kv_ring_len() == 0u);
        CHECK(runner.kv_ring_write_pos() == 0u);

        tap.release();
    }

    // All MemoryLedger reservations cleanly released on destruction.
    CHECK(ledger.reserved_bytes() == before_bytes);
    CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0u);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0u);
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0u);
}

TEST_CASE("DFlash2Runner synthetic Q4_0 projection path") {
    DFlash2Config cfg;
    cfg.block_size = 6;
    cfg.mask_token_id = 1;
    cfg.target_layer_ids = {0, 1};
    cfg.conv_kernel_size = 2;
    cfg.conv_groups = 2;
    cfg.selector_top_k = 8;
    cfg.selector_rank = 16;
    cfg.n_layers = 1;
    cfg.d_model = 64;
    cfg.n_q_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.d_ff = 64;
    cfg.vocab_size = 32;
    cfg.swa_window = 16;

    const auto embd_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 400u));
    const auto out_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 401u));
    ZeroCopyBuffer target_embd_buf(embd_f16.size() * 2);
    ZeroCopyBuffer target_out_buf(out_f16.size() * 2);
    std::memcpy(target_embd_buf.contents(), embd_f16.data(), embd_f16.size() * 2);
    std::memcpy(target_out_buf.contents(), out_f16.data(), out_f16.size() * 2);

    SharedTargetViews views;
    views.token_embd_buf = target_embd_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_out_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = cfg.vocab_size;
    views.d_model = cfg.d_model;

    MemoryLedger ledger(1.0);
    const auto weights = make_synthetic_weights(cfg, true);
    DFlash2RunnerOptions opts;
    opts.no_shader_cache = true;
    DFlash2Runner runner(cfg, weights, views, &ledger, opts);

    const auto tap_f16 = to_f16_vec(make_random_vec(cfg.num_taps() * 4 * cfg.d_model, 0.25f, 402u));
    const auto res = runner.draft_block(3, tap_f16, 4, 0, 4);
    REQUIRE(res.tokens.size() == 4);
    for (const auto tok : res.tokens) {
        CHECK(tok >= 0);
        CHECK(static_cast<std::uint32_t>(tok) < cfg.vocab_size);
    }
}

TEST_CASE("DFlash2Runner replicates last tap row when tap_tokens < M") {
    DFlash2Config cfg;
    cfg.block_size = 6; // M = 6 for draft_k = 5
    cfg.mask_token_id = 1;
    cfg.target_layer_ids = {0, 1};
    cfg.conv_kernel_size = 2;
    cfg.conv_groups = 2;
    cfg.selector_top_k = 8;
    cfg.selector_rank = 16;
    cfg.n_layers = 1;
    cfg.d_model = 64;
    cfg.n_q_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.d_ff = 64;
    cfg.vocab_size = 32;
    cfg.swa_window = 16;

    const auto embd_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 500u));
    const auto out_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 501u));
    ZeroCopyBuffer target_embd_buf(embd_f16.size() * 2);
    ZeroCopyBuffer target_out_buf(out_f16.size() * 2);
    std::memcpy(target_embd_buf.contents(), embd_f16.data(), embd_f16.size() * 2);
    std::memcpy(target_out_buf.contents(), out_f16.data(), out_f16.size() * 2);

    SharedTargetViews views;
    views.token_embd_buf = target_embd_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_out_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = cfg.vocab_size;
    views.d_model = cfg.d_model;

    constexpr std::uint32_t tap_tokens = 2u;
    constexpr std::uint32_t draft_k = 5u;
    constexpr std::uint32_t M = draft_k + 1u;
    const std::size_t num_taps = cfg.num_taps();

    // Short taps: [num_taps, tap_tokens, d_model]
    const auto short_taps = to_f16_vec(make_random_vec(num_taps * tap_tokens * cfg.d_model, 0.5f, 502u));
    // Manually replicated taps: [num_taps, M, d_model] where rows tap_tokens..M-1 repeat row tap_tokens-1.
    std::vector<std::uint16_t> full_taps(num_taps * M * cfg.d_model, 0u);
    for (std::size_t t = 0; t < num_taps; ++t) {
        for (std::uint32_t m = 0; m < M; ++m) {
            const std::uint32_t src_m = std::min(m, tap_tokens - 1u);
            const std::size_t src_off = (t * tap_tokens + src_m) * cfg.d_model;
            const std::size_t dst_off = (t * M + m) * cfg.d_model;
            std::memcpy(full_taps.data() + dst_off, short_taps.data() + src_off,
                        cfg.d_model * sizeof(std::uint16_t));
        }
    }

    MemoryLedger ledger(1.0);
    const auto weights = make_synthetic_weights(cfg, false);
    DFlash2RunnerOptions opts;
    opts.no_shader_cache = true;
    DFlash2Runner runner(cfg, weights, views, &ledger, opts);

    const auto r_short = runner.draft_block(3, short_taps, tap_tokens, 0, draft_k);
    runner.reset();
    const auto r_full = runner.draft_block(3, full_taps, M, 0, draft_k);

    REQUIRE(r_short.tokens == r_full.tokens);
    REQUIRE(r_short.unary_top_logits.size() == r_full.unary_top_logits.size());
    for (std::size_t i = 0; i < r_short.unary_top_logits.size(); ++i) {
        CHECK(r_short.unary_top_logits[i] == doctest::Approx(r_full.unary_top_logits[i]).epsilon(1e-4f));
    }
}

TEST_CASE("DFlash2Runner ledgers selector codebooks and leaks nothing on throw") {
    DFlash2Config cfg;
    cfg.block_size = 4;
    cfg.mask_token_id = 1;
    cfg.target_layer_ids = {0};
    cfg.conv_kernel_size = 2;
    cfg.conv_groups = 1;
    cfg.selector_top_k = 4;
    cfg.selector_rank = 64;
    cfg.n_layers = 1;
    cfg.d_model = 64;
    cfg.n_q_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.d_ff = 64;
    cfg.vocab_size = 128;
    cfg.swa_window = 16;

    const auto embd_f16 = to_f16_vec(make_random_vec(cfg.vocab_size * cfg.d_model, 0.2f, 600u));
    ZeroCopyBuffer target_buf(embd_f16.size() * 2);
    std::memcpy(target_buf.contents(), embd_f16.data(), embd_f16.size() * 2);

    SharedTargetViews views;
    views.token_embd_buf = target_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = cfg.vocab_size;
    views.d_model = cfg.d_model;

    const auto weights = make_synthetic_weights(cfg, false);
    const std::uint64_t expected_sel_bytes = page_align(
        (weights.selector_a.size() + weights.selector_b.size() + weights.selector_h.size()) *
        sizeof(float));

    // 1. Verify selector codebooks are counted in Weights category.
    MemoryLedger ledger(1.0);
    std::uint64_t total_weights_with_sel = 0;
    {
        DFlash2RunnerOptions opts;
        opts.no_shader_cache = true;
        DFlash2Runner runner(cfg, weights, views, &ledger, opts);
        total_weights_with_sel = runner.weights_bytes();
        CHECK(total_weights_with_sel >= expected_sel_bytes);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == total_weights_with_sel);
    }
    CHECK(ledger.reserved_bytes() == 0u);

    // 2. Verify a tiny ledger ceiling triggers throw with zero leaked bytes.
    const double tiny_gib = static_cast<double>(total_weights_with_sel - kPageSize) /
                            static_cast<double>(MemoryLedger::kBytesPerGiB);
    MemoryLedger tiny_ledger(tiny_gib);
    DFlash2RunnerOptions opts;
    opts.no_shader_cache = true;
    CHECK_THROWS_AS(DFlash2Runner(cfg, weights, views, &tiny_ledger, opts), std::bad_alloc);
    CHECK(tiny_ledger.reserved_bytes() == 0u);
    CHECK(tiny_ledger.reserved_bytes(LedgerCategory::Weights) == 0u);
    CHECK(tiny_ledger.reserved_bytes(LedgerCategory::PrefixState) == 0u);
    CHECK(tiny_ledger.reserved_bytes(LedgerCategory::Scratch) == 0u);
}

TEST_CASE("DFlash2Kernels validates bounds on SWA and Q4_0 GEMV encoders") {
    MetalDevice dev;
    ShaderLibraryOptions s_opts;
    s_opts.no_shader_cache = true;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    s_opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    s_opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
#endif
    ShaderRuntime rt(dev.handle(), s_opts);
    DenseKernels dense(dev.handle(), rt);
    DFlash2Kernels dfk(dev.handle(), rt);

    ZeroCopyBuffer buf(256);
    void* b = buf.native_buffer();
    void* cb = dense.new_command_buffer();

    CHECK_THROWS_AS(dfk.encode_swa_kv_write_f16(cb, b, 0, b, 0, b, 0, b, 0, 4, 32, 0, 0),
                    std::invalid_argument);
    CHECK_THROWS_AS(dfk.encode_swa_gqa_attn_f16(cb, b, 0, b, 0, b, 0, b, 0, 4, 4, 0, 16, 16, 8, 0, 0.25f),
                    std::invalid_argument);
    CHECK_THROWS_AS(dfk.encode_swa_gqa_attn_f16(cb, b, 0, b, 0, b, 0, b, 0, 4, 4, 2, 16, 0, 8, 0, 0.25f),
                    std::invalid_argument);
    CHECK_THROWS_AS(dfk.encode_swa_gqa_attn_f16(cb, b, 0, b, 0, b, 0, b, 0, 4, 4, 2, 16, 16, 3, 0, 0.25f),
                    std::invalid_argument);
    CHECK_THROWS_AS(dfk.encode_gemv_batch_q4_0(cb, b, 0, b, 0, b, 0, 9, 32, 32, false),
                    std::invalid_argument);
}

namespace {

// Minimal GGUF v3 fixture builder for testing exact Gemma-4 DFlash 2 headers.
struct MiniGgufBuilder {
    std::vector<std::uint8_t> buf;

    void append_raw(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    template <typename T>
    void write_pod(T v) {
        append_raw(&v, sizeof(T));
    }
    void write_str(const std::string& s) {
        write_pod<std::uint64_t>(s.size());
        append_raw(s.data(), s.size());
    }
    void write_header(std::uint64_t n_tensors, std::uint64_t n_kv) {
        write_pod<std::uint32_t>(0x46554747u); // "GGUF"
        write_pod<std::uint32_t>(3u);
        write_pod<std::uint64_t>(n_tensors);
        write_pod<std::uint64_t>(n_kv);
    }
    void write_kv_str(const std::string& k, const std::string& v) {
        write_str(k);
        write_pod<std::uint32_t>(8u);
        write_str(v);
    }
    void write_kv_u32(const std::string& k, std::uint32_t v) {
        write_str(k);
        write_pod<std::uint32_t>(4u);
        write_pod<std::uint32_t>(v);
    }
    void write_kv_f32(const std::string& k, float v) {
        write_str(k);
        write_pod<std::uint32_t>(6u);
        write_pod<float>(v);
    }
    void write_kv_i32_array(const std::string& k, const std::vector<std::int32_t>& vals) {
        write_str(k);
        write_pod<std::uint32_t>(9u);
        write_pod<std::uint32_t>(5u); // Int32
        write_pod<std::uint64_t>(vals.size());
        for (const auto v : vals) write_pod<std::int32_t>(v);
    }
    void write_kv_bool_array(const std::string& k, const std::vector<bool>& vals) {
        write_str(k);
        write_pod<std::uint32_t>(9u);
        write_pod<std::uint32_t>(7u); // Bool
        write_pod<std::uint64_t>(vals.size());
        for (const bool v : vals) write_pod<std::uint8_t>(v ? 1u : 0u);
    }
    void write_kv_str_array(const std::string& k, const std::vector<std::string>& vals) {
        write_str(k);
        write_pod<std::uint32_t>(9u);
        write_pod<std::uint32_t>(8u); // String
        write_pod<std::uint64_t>(vals.size());
        for (const auto& v : vals) write_str(v);
    }
    void write_tensor_info(const std::string& name,
                           const std::vector<std::uint64_t>& dims,
                           m1infer::weights::GgmlType type,
                           std::uint64_t offset) {
        write_str(name);
        write_pod<std::uint32_t>(static_cast<std::uint32_t>(dims.size()));
        for (const auto d : dims) write_pod<std::uint64_t>(d);
        write_pod<std::uint32_t>(static_cast<std::uint32_t>(type));
        write_pod<std::uint64_t>(offset);
    }
    void pad_to(std::size_t align) {
        while (buf.size() % align != 0u) buf.push_back(0u);
    }
};

struct TempGgufFixture {
    std::filesystem::path path;
    TempGgufFixture(const std::string& name, const std::vector<std::uint8_t>& bytes)
        : path(std::filesystem::temp_directory_path() / name) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        REQUIRE(out.good());
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
    }
    ~TempGgufFixture() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::vector<std::uint8_t> make_q4_0_bytes(std::size_t n_elem, float val = 0.0f) {
    REQUIRE(n_elem % 32u == 0u);
    const std::size_t n_blocks = n_elem / 32u;
    std::vector<std::uint8_t> out(n_blocks * 18u, 0u);
    const std::uint16_t d = f32_to_f16(val);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        std::memcpy(out.data() + b * 18u, &d, sizeof(d));
    }
    return out;
}

// Writes a compact GGUF v3 mirroring the exact metadata keys, tensor names,
// dimension order, and GGML types of oneiron-dev/gemma-4-26B-A4B-it-dflash2-Q4_0_D2.gguf.
std::vector<std::uint8_t> build_gemma4_dflash2_fixture(
    std::uint32_t d_model = 64u,
    std::uint32_t d_ff = 128u,
    std::uint32_t n_layers = 2u,
    std::uint32_t n_q_heads = 4u,
    std::uint32_t n_kv_heads = 2u,
    std::uint32_t head_dim = 16u,
    std::uint32_t block_size = 8u,
    std::uint32_t conv_group_size = 16u,
    std::uint32_t selector_rank = 16u,
    std::uint32_t vocab_size = 32u,
    const std::string& arch = "dflash") {
    const std::vector<std::int32_t> target_layers = {2, 7, 12};
    const std::uint32_t num_taps = static_cast<std::uint32_t>(target_layers.size());
    const std::uint32_t q_dim = n_q_heads * head_dim;
    const std::uint32_t kv_dim = n_kv_heads * head_dim;
    const std::uint32_t conv_groups = d_model / conv_group_size;
    const std::uint32_t conv_mod_out = 4u * conv_groups;

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        m1infer::weights::GgmlType type;
        std::vector<std::uint8_t> data;
    };
    std::vector<TensorSpec> tensors;
    auto push_q4 = [&](const std::string& name, std::vector<std::uint64_t> dims) {
        std::size_t n = 1;
        for (auto d : dims) n *= static_cast<std::size_t>(d);
        tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::Q4_0, make_q4_0_bytes(n, 0.01f)});
    };
    auto push_f16 = [&](const std::string& name, std::vector<std::uint64_t> dims, float fill = 0.01f) {
        std::size_t n = 1;
        for (auto d : dims) n *= static_cast<std::size_t>(d);
        std::vector<std::uint16_t> h(n, f32_to_f16(fill));
        std::vector<std::uint8_t> raw(n * 2u);
        std::memcpy(raw.data(), h.data(), raw.size());
        tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::F16, std::move(raw)});
    };
    auto push_f32 = [&](const std::string& name, std::vector<std::uint64_t> dims, float fill = 1.0f) {
        std::size_t n = 1;
        for (auto d : dims) n *= static_cast<std::size_t>(d);
        std::vector<float> f(n, fill);
        std::vector<std::uint8_t> raw(n * 4u);
        std::memcpy(raw.data(), f.data(), raw.size());
        tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::F32, std::move(raw)});
    };

    // Global tensors (exact names & dim order from reference header).
    push_f32("enc.output_norm.weight", {d_model}, 1.0f);
    push_q4("fc.weight", {static_cast<std::uint64_t>(num_taps) * d_model, d_model});
    push_f32("output_norm.weight", {d_model}, 1.0f);
    push_f16("selector_hidden.weight", {d_model, selector_rank}, 0.01f);
    push_f16("selector_predecessor.weight", {selector_rank, vocab_size}, 0.01f);
    push_f16("selector_successor.weight", {selector_rank, vocab_size}, 0.01f);

    for (std::uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        push_f32(p + "attn_conv_base", {d_model, 2, 2}, 0.5f);
        push_f16(p + "attn_conv_proj.weight", {d_model, conv_mod_out}, 0.01f);
        push_q4(p + "attn_k.weight", {d_model, kv_dim});
        push_f32(p + "attn_k_norm.weight", {head_dim}, 1.0f);
        push_f32(p + "attn_norm.weight", {d_model}, 1.0f);
        push_q4(p + "attn_output.weight", {q_dim, d_model});
        push_q4(p + "attn_q.weight", {d_model, q_dim});
        push_f32(p + "attn_q_norm.weight", {head_dim}, 1.0f);
        push_q4(p + "attn_v.weight", {d_model, kv_dim});
        push_f32(p + "ffn_conv_base", {d_model, 2, 2}, 0.5f);
        push_f16(p + "ffn_conv_proj.weight", {d_model, conv_mod_out}, 0.01f);
        push_q4(p + "ffn_down.weight", {d_ff, d_model});
        push_q4(p + "ffn_gate.weight", {d_model, d_ff});
        push_f32(p + "ffn_norm.weight", {d_model}, 1.0f);
        push_q4(p + "ffn_up.weight", {d_model, d_ff});
    }

    std::vector<std::string> tokens(vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) tokens[i] = "t" + std::to_string(i);
    std::vector<bool> swa_pattern(n_layers, true);
    if (n_layers > 0u) swa_pattern.back() = false;

    MiniGgufBuilder b;
    b.write_header(tensors.size(), 21u);
    b.write_kv_str("general.architecture", arch);
    b.write_kv_u32("dflash.block_count", n_layers);
    b.write_kv_u32("dflash.embedding_length", d_model);
    b.write_kv_u32("dflash.feed_forward_length", d_ff);
    b.write_kv_u32("dflash.attention.head_count", n_q_heads);
    b.write_kv_u32("dflash.attention.head_count_kv", n_kv_heads);
    b.write_kv_f32("dflash.rope.freq_base", 1000000.0f);
    b.write_kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_u32("dflash.attention.key_length", head_dim);
    b.write_kv_u32("dflash.attention.value_length", head_dim);
    b.write_kv_u32("dflash.block_size", block_size);
    b.write_kv_u32("dflash.conv_kernel_size", 2u);
    b.write_kv_u32("dflash.conv_group_size", conv_group_size);
    b.write_kv_u32("dflash.selector_rank", selector_rank);
    b.write_kv_u32("dflash.selector_top_k", 8u);
    b.write_kv_f32("dflash.final_logit_softcapping", 30.0f);
    b.write_kv_f32("dflash.embedding_scale", std::sqrt(static_cast<float>(d_model)));
    b.write_kv_i32_array("dflash.target_layers", target_layers);
    b.write_kv_u32("dflash.attention.sliding_window", 2048u);
    b.write_kv_bool_array("dflash.attention.sliding_window_pattern", swa_pattern);
    b.write_kv_u32("tokenizer.ggml.mask_token_id", 4u);
    // Note: header kv count is 22 with tokenizer.ggml.tokens!
    // Patch kv_count at offset 16.
    const std::uint64_t kv_count = 22u;
    std::memcpy(b.buf.data() + 16, &kv_count, sizeof(kv_count));
    b.write_kv_str_array("tokenizer.ggml.tokens", tokens);

    std::uint64_t cur_off = 0;
    for (const auto& t : tensors) {
        b.write_tensor_info(t.name, t.dims, t.type, cur_off);
        cur_off += t.data.size();
        cur_off = (cur_off + 31u) / 32u * 32u;
    }
    b.pad_to(32u);
    for (const auto& t : tensors) {
        b.append_raw(t.data.data(), t.data.size());
        while ((b.buf.size() % 32u) != 0u) b.buf.push_back(0u);
    }
    return b.buf;
}

} // namespace

TEST_CASE("DFlash2Config and DFlash2Runner load Gemma-4 dflash GGUF header (Q4_0_D2)") {
    constexpr std::uint32_t d_model = 64u;
    constexpr std::uint32_t d_ff = 128u;
    constexpr std::uint32_t n_layers = 2u;
    constexpr std::uint32_t vocab_size = 32u;
    constexpr std::uint32_t block_size = 8u;

    const auto bytes = build_gemma4_dflash2_fixture(
        d_model, d_ff, n_layers, 4u, 2u, 16u, block_size, 16u, 16u, vocab_size, "dflash");
    TempGgufFixture tmp("m1infer_gemma4_dflash2_fixture.gguf", bytes);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = DFlash2Config::from_weight_pack(pack);

    CHECK(cfg.n_layers == n_layers);
    CHECK(cfg.d_model == d_model);
    CHECK(cfg.d_ff == d_ff);
    CHECK(cfg.n_q_heads == 4u);
    CHECK(cfg.n_kv_heads == 2u);
    CHECK(cfg.head_dim == 16u);
    CHECK(cfg.block_size == block_size);
    CHECK(cfg.mask_token_id == 4u);
    CHECK(cfg.conv_kernel_size == 2u);
    CHECK(cfg.conv_group_size == 16u);
    CHECK(cfg.conv_groups == d_model / 16u);
    CHECK(cfg.selector_rank == 16u);
    CHECK(cfg.selector_top_k == 8u);
    CHECK(cfg.vocab_size == vocab_size);
    CHECK(cfg.target_layer_ids == std::vector<std::uint32_t>{2u, 7u, 12u});
    CHECK(cfg.swa_window == 2048u);
    CHECK(cfg.final_logit_softcapping == doctest::Approx(30.0f));
    CHECK(cfg.embedding_scale == doctest::Approx(std::sqrt(static_cast<float>(d_model))));
    CHECK(cfg.sliding_window_pattern == std::vector<bool>{true, false});

    const auto embd_f16 = to_f16_vec(make_random_vec(vocab_size * d_model, 0.2f, 700u));
    ZeroCopyBuffer target_buf(embd_f16.size() * 2);
    std::memcpy(target_buf.contents(), embd_f16.data(), embd_f16.size() * 2);

    SharedTargetViews views;
    views.token_embd_buf = target_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = vocab_size;
    views.d_model = d_model;

    MemoryLedger ledger(1.0);
    {
        DFlash2RunnerOptions opts;
        opts.no_shader_cache = true;
        DFlash2Runner runner(pack, views, &ledger, opts);
        CHECK(runner.weights_bytes() > 0u);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == runner.weights_bytes());

        const auto tap_f16 = to_f16_vec(make_random_vec(cfg.num_taps() * 4u * d_model, 0.25f, 701u));
        const auto res = runner.draft_block(2, tap_f16, 4u, 0u, 4u);
        REQUIRE(res.tokens.size() == 4u);
        for (const auto tok : res.tokens) {
            CHECK(tok >= 0);
            CHECK(static_cast<std::uint32_t>(tok) < vocab_size);
        }
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("DFlash2 loader rejects wrong architecture, vocab mismatch, d_model mismatch, and bad conv_group_size") {
    // 1. Wrong architecture (gemma4-assistant checkpoint instead of dflash drafter).
    {
        const auto bytes = build_gemma4_dflash2_fixture(
            64u, 128u, 1u, 4u, 2u, 16u, 8u, 16u, 16u, 32u, "gemma4-assistant");
        TempGgufFixture tmp("m1infer_dflash2_wrong_arch.gguf", bytes);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        CHECK_THROWS_WITH_AS(DFlash2Config::from_weight_pack(pack),
                             doctest::Contains("gemma4-assistant"),
                             std::invalid_argument);
    }

    // 2. Vocabulary mismatch against SharedTargetViews.
    {
        const auto bytes = build_gemma4_dflash2_fixture(
            64u, 128u, 1u, 4u, 2u, 16u, 8u, 16u, 16u, 32u, "dflash");
        TempGgufFixture tmp("m1infer_dflash2_bad_vocab.gguf", bytes);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        ZeroCopyBuffer target_buf(32u * 64u * 2u);
        SharedTargetViews views;
        views.token_embd_buf = target_buf.native_buffer();
        views.output_buf = target_buf.native_buffer();
        views.vocab_size = 64u; // mismatch vs 32
        views.d_model = 64u;
        MemoryLedger ledger(1.0);
        DFlash2RunnerOptions opts;
        opts.no_shader_cache = true;
        CHECK_THROWS_WITH_AS(DFlash2Runner(pack, views, &ledger, opts),
                             doctest::Contains("vocab_size"),
                             std::invalid_argument);
        CHECK(ledger.reserved_bytes() == 0u);
    }

    // 3. d_model mismatch against SharedTargetViews.
    {
        const auto bytes = build_gemma4_dflash2_fixture(
            64u, 128u, 1u, 4u, 2u, 16u, 8u, 16u, 16u, 32u, "dflash");
        TempGgufFixture tmp("m1infer_dflash2_bad_dmodel.gguf", bytes);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        ZeroCopyBuffer target_buf(32u * 128u * 2u);
        SharedTargetViews views;
        views.token_embd_buf = target_buf.native_buffer();
        views.output_buf = target_buf.native_buffer();
        views.vocab_size = 32u;
        views.d_model = 128u; // mismatch vs 64
        MemoryLedger ledger(1.0);
        DFlash2RunnerOptions opts;
        opts.no_shader_cache = true;
        CHECK_THROWS_WITH_AS(DFlash2Runner(pack, views, &ledger, opts),
                             doctest::Contains("d_model"),
                             std::invalid_argument);
        CHECK(ledger.reserved_bytes() == 0u);
    }

    // 4. conv_group_size not dividing d_model.
    {
        MiniGgufBuilder b;
        b.write_header(0u, 3u);
        b.write_kv_str("general.architecture", "dflash");
        b.write_kv_u32("dflash.embedding_length", 64u);
        b.write_kv_u32("dflash.conv_group_size", 12u);
        b.pad_to(32u);
        TempGgufFixture bad_tmp("m1infer_dflash2_bad_conv_gs2.gguf", b.buf);
        const auto pack = m1infer::weights::WeightPack::open(bad_tmp.path);
        CHECK_THROWS_WITH_AS(DFlash2Config::from_weight_pack(pack),
                             doctest::Contains("conv_group_size"),
                             std::invalid_argument);
    }
}
