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
    // M > 8 is now chunked across <= 8-row dispatches (#401); K % 32 != 0 still throws.
    CHECK_NOTHROW(dfk.encode_gemv_batch_q4_0(cb, b, 0, b, 0, b, 0, 9, 32, 32, false));
    CHECK_THROWS_AS(dfk.encode_gemv_batch_q4_0(cb, b, 0, b, 0, b, 0, 4, 32, 16, false),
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

namespace {

// Independent FP32 reference for Gemma-4 / HF two-tap grouped dynamic causal conv:
//   base_w:    [2_sites, 2_taps, dim]  (GGUF dims [dim, 2, 2])
//   mod_delta: [M, 2_sites, 2_taps, groups] (GGUF proj output [M, 4 * groups])
//   y[m, d] = k0 * x[m, d] + k1 * (m > 0 ? x[m - 1, d] : 0)
// Strictly clamped at m = 0 (never reads negative row indices).
std::vector<float> ref_gemma4_conv2_f32(
    const std::vector<float>& x,
    const std::vector<float>& base_w,
    const std::vector<float>& mod_delta,
    std::uint32_t M,
    std::uint32_t dim,
    std::uint32_t groups,
    std::uint32_t site) {
    REQUIRE(groups > 0u);
    REQUIRE(dim % groups == 0u);
    const std::uint32_t group_size = dim / groups;
    std::vector<float> out(static_cast<std::size_t>(M) * dim, 0.0f);
    for (std::uint32_t m = 0u; m < M; ++m) {
        const std::size_t mod_row = (static_cast<std::size_t>(m) * 4u + static_cast<std::size_t>(site) * 2u) * groups;
        const std::size_t base_site = static_cast<std::size_t>(site) * 2u * dim;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            const std::uint32_t g = d / group_size;
            const float k0 = base_w[base_site + d] + mod_delta[mod_row + g];
            const float k1 = base_w[base_site + dim + d] + mod_delta[mod_row + groups + g];
            const float x_curr = x[static_cast<std::size_t>(m) * dim + d];
            const float x_prev = (m > 0u) ? x[static_cast<std::size_t>(m - 1u) * dim + d] : 0.0f;
            out[static_cast<std::size_t>(m) * dim + d] = k0 * x_curr + k1 * x_prev;
        }
    }
    return out;
}

// Independent FP32 reference for Gemma-4 CandidateSelector:
//   gate_t[r] = sum_d h_t[d] * H[r, d]
//   S_t(a, b) = U_t(b) + sum_r (A[a, r] * gate_t[r]) * B[b, r]
struct RefSelectorWalk {
    std::vector<std::int32_t> tokens;
    std::vector<float> unary_logits;
    std::vector<float> scores;
};

RefSelectorWalk ref_selector_walk_f32(
    std::int32_t anchor_token,
    const std::vector<TopKCandidate>& cands,
    const std::vector<float>& selector_a,
    const std::vector<float>& selector_b,
    const std::vector<float>& h_states,
    const std::vector<float>& selector_h,
    std::uint32_t K,
    std::uint32_t top_k,
    std::uint32_t d_model,
    std::uint32_t rank,
    std::uint32_t vocab_size) {
    RefSelectorWalk out;
    out.tokens.resize(K);
    out.unary_logits.resize(K);
    out.scores.resize(K);

    std::uint32_t prev_id = static_cast<std::uint32_t>(std::max<std::int32_t>(0, anchor_token));
    std::vector<float> gate(rank, 1.0f);

    for (std::uint32_t s = 0u; s < K; ++s) {
        if (!selector_h.empty() && !h_states.empty()) {
            const std::size_t h_off = static_cast<std::size_t>(s) * d_model;
            for (std::uint32_t r = 0u; r < rank; ++r) {
                double acc = 0.0;
                const std::size_t w_off = static_cast<std::size_t>(r) * d_model;
                for (std::uint32_t d = 0u; d < d_model; ++d) {
                    acc += static_cast<double>(h_states[h_off + d]) *
                           static_cast<double>(selector_h[w_off + d]);
                }
                gate[r] = static_cast<float>(acc);
            }
        } else {
            std::fill(gate.begin(), gate.end(), 1.0f);
        }

        double best_score = -std::numeric_limits<double>::infinity();
        std::uint32_t best_idx = 0u;
        const std::size_t cand_off = static_cast<std::size_t>(s) * top_k;
        const std::size_t a_off = static_cast<std::size_t>(prev_id) * rank;
        for (std::uint32_t c = 0u; c < top_k; ++c) {
            const std::uint32_t cid = cands[cand_off + c].token_id;
            double trans = 0.0;
            if (prev_id < vocab_size && cid < vocab_size) {
                const std::size_t b_off = static_cast<std::size_t>(cid) * rank;
                for (std::uint32_t r = 0u; r < rank; ++r) {
                    const double ga = static_cast<double>(selector_a[a_off + r]) *
                                      static_cast<double>(gate[r]);
                    trans += ga * static_cast<double>(selector_b[b_off + r]);
                }
            }
            const double total = static_cast<double>(cands[cand_off + c].logit) + trans;
            if (total > best_score ||
                (total == best_score && cid < cands[cand_off + best_idx].token_id)) {
                best_score = total;
                best_idx = c;
            }
        }

        out.tokens[s] = static_cast<std::int32_t>(cands[cand_off + best_idx].token_id);
        out.unary_logits[s] = cands[cand_off + best_idx].logit;
        out.scores[s] = static_cast<float>(best_score);
        prev_id = cands[cand_off + best_idx].token_id;
    }
    return out;
}

} // namespace

TEST_CASE("DFlashGroupedConv numerical parity at Gemma-4 geometry (d_model=2816, group_size=16)") {
    // Exact Gemma-4 DFlash 2 drafter conv geometry from #398.
    constexpr std::uint32_t dim = 2816u;
    constexpr std::uint32_t group_size = 16u;
    constexpr std::uint32_t groups = dim / group_size; // 176
    constexpr std::uint32_t mod_out = 4u * groups;     // 704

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

    const auto base_w_f32 = make_random_vec(4u * dim, 0.75f, 4001u);
    const auto base_w_f16 = to_f16_vec(base_w_f32);
    ZeroCopyBuffer base_buf(base_w_f16.size() * sizeof(std::uint16_t));
    std::memcpy(base_buf.contents(), base_w_f16.data(), base_w_f16.size() * sizeof(std::uint16_t));

    // Reference also computed from FP16-rounded inputs to isolate kernel accumulation precision.
    std::vector<float> base_w_q(base_w_f32.size());
    for (std::size_t i = 0; i < base_w_q.size(); ++i) base_w_q[i] = f16_to_f32(base_w_f16[i]);

    for (const std::uint32_t M : {4u, 6u, 8u, 16u}) {
        const auto x_f32 = make_random_vec(static_cast<std::size_t>(M) * dim, 1.0f, 4100u + M);
        const auto mod_f32 = make_random_vec(static_cast<std::size_t>(M) * mod_out, 0.35f, 4200u + M);
        const auto x_f16 = to_f16_vec(x_f32);
        const auto mod_f16 = to_f16_vec(mod_f32);

        std::vector<float> x_q(x_f32.size());
        std::vector<float> mod_q(mod_f32.size());
        for (std::size_t i = 0; i < x_q.size(); ++i) x_q[i] = f16_to_f32(x_f16[i]);
        for (std::size_t i = 0; i < mod_q.size(); ++i) mod_q[i] = f16_to_f32(mod_f16[i]);

        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer mod_buf(mod_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(M) * dim * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(mod_buf.contents(), mod_f16.data(), mod_f16.size() * sizeof(std::uint16_t));

        // 1. Both input (site=0) and output (site=1) dynamic conv corrections.
        for (const std::uint32_t site : {0u, 1u}) {
            const auto ref_f32 = ref_gemma4_conv2_f32(x_f32, base_w_f32, mod_f32, M, dim, groups, site);
            const auto ref_q = ref_gemma4_conv2_f32(x_q, base_w_q, mod_q, M, dim, groups, site);

            void* cb = dense.new_command_buffer();
            dfk.encode_dynamic_causal_conv2_f16(
                cb,
                x_buf.native_buffer(), 0u,
                base_buf.native_buffer(), 0u,
                mod_buf.native_buffer(), 0u,
                out_buf.native_buffer(), 0u,
                M, dim, groups, /*base_per_channel=*/true, site);
            dense.commit_and_wait(cb);

            const auto* got_f16 = reinterpret_cast<const std::uint16_t*>(out_buf.contents());
            float max_err_f32 = 0.0f;
            float max_err_q = 0.0f;
            for (std::size_t i = 0; i < ref_f32.size(); ++i) {
                const float g = f16_to_f32(got_f16[i]);
                max_err_f32 = std::max(max_err_f32, std::fabs(g - ref_f32[i]));
                max_err_q = std::max(max_err_q, std::fabs(g - ref_q[i]));
            }
            CAPTURE(M);
            CAPTURE(site);
            CHECK(max_err_q < 2.5e-3f);
            CHECK(max_err_f32 < 6e-3f);
        }

        // 2. Fused output-side conv (site=1) + FP32 residual add.
        const auto residual_init = make_random_vec(static_cast<std::size_t>(M) * dim, 2.0f, 4300u + M);
        const auto ref_conv_q = ref_gemma4_conv2_f32(x_q, base_w_q, mod_q, M, dim, groups, 1u);
        const auto ref_conv_f32 = ref_gemma4_conv2_f32(x_f32, base_w_f32, mod_f32, M, dim, groups, 1u);

        ZeroCopyBuffer dst_buf(residual_init.size() * sizeof(float));
        std::memcpy(dst_buf.contents(), residual_init.data(), residual_init.size() * sizeof(float));

        void* cb = dense.new_command_buffer();
        dfk.encode_conv2_finish_add_f32(
            cb,
            x_buf.native_buffer(), 0u,
            base_buf.native_buffer(), 0u,
            mod_buf.native_buffer(), 0u,
            dst_buf.native_buffer(), 0u,
            M, dim, groups, /*site=*/1u);
        dense.commit_and_wait(cb);

        const auto* got_f32 = reinterpret_cast<const float*>(dst_buf.contents());
        float max_err_q = 0.0f;
        float max_err_f32 = 0.0f;
        for (std::size_t i = 0; i < residual_init.size(); ++i) {
            max_err_q = std::max(max_err_q, std::fabs(got_f32[i] - (residual_init[i] + ref_conv_q[i])));
            max_err_f32 = std::max(max_err_f32, std::fabs(got_f32[i] - (residual_init[i] + ref_conv_f32[i])));
        }
        CAPTURE(M);
        CHECK(max_err_q < 1e-5f);
        CHECK(max_err_f32 < 6e-3f);
    }
}

TEST_CASE("DFlashGroupedConv strictly clamps block boundary at t = 0 with non-zero prior block") {
    constexpr std::uint32_t dim = 2816u;
    constexpr std::uint32_t group_size = 16u;
    constexpr std::uint32_t groups = dim / group_size; // 176
    constexpr std::uint32_t M = 16u;
    constexpr std::uint32_t mod_out = 4u * groups;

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

    // Two contiguous blocks in one buffer: block 0 has huge non-zero sentinel values
    // immediately preceding block 1's byte offset.
    std::vector<float> two_blocks_x(static_cast<std::size_t>(2u * M) * dim, 0.0f);
    for (std::uint32_t m = 0u; m < M; ++m) {
        for (std::uint32_t d = 0u; d < dim; ++d) {
            two_blocks_x[static_cast<std::size_t>(m) * dim + d] = (d % 2u == 0u) ? 123.5f : -97.25f;
        }
    }
    const auto blk1_x_f32 = make_random_vec(static_cast<std::size_t>(M) * dim, 0.8f, 4401u);
    std::copy(blk1_x_f32.begin(), blk1_x_f32.end(),
              two_blocks_x.begin() + static_cast<std::ptrdiff_t>(M * dim));

    // Deliberately make tap-1 (k1) large so any leakage from block 0 is unmistakable.
    std::vector<float> base_w_f32(4u * dim, 0.0f);
    for (std::uint32_t site = 0u; site < 2u; ++site) {
        const std::size_t base_site = static_cast<std::size_t>(site) * 2u * dim;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            base_w_f32[base_site + d] = 0.5f;         // k0
            base_w_f32[base_site + dim + d] = 1.5f;   // k1 (large)
        }
    }
    std::vector<float> two_blocks_mod(static_cast<std::size_t>(2u * M) * mod_out, 50.0f);
    const auto blk1_mod_f32 = make_random_vec(static_cast<std::size_t>(M) * mod_out, 0.25f, 4402u);
    std::copy(blk1_mod_f32.begin(), blk1_mod_f32.end(),
              two_blocks_mod.begin() + static_cast<std::ptrdiff_t>(M * mod_out));

    const auto x_f16 = to_f16_vec(two_blocks_x);
    const auto base_f16 = to_f16_vec(base_w_f32);
    const auto mod_f16 = to_f16_vec(two_blocks_mod);

    const std::size_t x_blk1_off = static_cast<std::size_t>(M) * dim * sizeof(std::uint16_t);
    const std::size_t mod_blk1_off = static_cast<std::size_t>(M) * mod_out * sizeof(std::uint16_t);
    const std::size_t out_blk1_off = static_cast<std::size_t>(M) * dim * sizeof(std::uint16_t);

    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer base_buf(base_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer mod_buf(mod_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer out_buf(static_cast<std::size_t>(2u * M) * dim * sizeof(std::uint16_t));
    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
    std::memcpy(base_buf.contents(), base_f16.data(), base_f16.size() * sizeof(std::uint16_t));
    std::memcpy(mod_buf.contents(), mod_f16.data(), mod_f16.size() * sizeof(std::uint16_t));

    // Sentinel fill in out_buf for canary check on block 0.
    constexpr std::uint16_t kCanary = 0x3C00u; // 1.0h
    std::vector<std::uint16_t> out_init(static_cast<std::size_t>(2u * M) * dim, kCanary);
    std::memcpy(out_buf.contents(), out_init.data(), out_init.size() * sizeof(std::uint16_t));

    // 1. Dynamic conv2 f16 (both sites).
    for (const std::uint32_t site : {0u, 1u}) {
        void* cb = dense.new_command_buffer();
        dfk.encode_dynamic_causal_conv2_f16(
            cb,
            x_buf.native_buffer(), x_blk1_off,
            base_buf.native_buffer(), 0u,
            mod_buf.native_buffer(), mod_blk1_off,
            out_buf.native_buffer(), out_blk1_off,
            M, dim, groups, /*base_per_channel=*/true, site);
        dense.commit_and_wait(cb);

        const auto* out_ptr = reinterpret_cast<const std::uint16_t*>(out_buf.contents());
        // Block 0 untouched.
        for (std::size_t i = 0; i < static_cast<std::size_t>(M) * dim; ++i) {
            REQUIRE(out_ptr[i] == kCanary);
        }

        // Row m = 0 strictly equals k0 * x[0, d] (zero leakage from block 0's +/-123.5 sentinel).
        const auto* got_blk1 = out_ptr + static_cast<std::size_t>(M) * dim;
        const std::size_t mod_row0 = static_cast<std::size_t>(site) * 2u * groups;
        float max_t0_err = 0.0f;
        float max_tap1_effect = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            const std::uint32_t g = d / group_size;
            const float k0 = f16_to_f32(base_f16[static_cast<std::size_t>(site) * 2u * dim + d]) +
                             f16_to_f32(mod_f16[static_cast<std::size_t>(M) * mod_out + mod_row0 + g]);
            const float x0 = f16_to_f32(x_f16[static_cast<std::size_t>(M) * dim + d]);
            max_t0_err = std::max(max_t0_err, std::fabs(f16_to_f32(got_blk1[d]) - (k0 * x0)));

            // Sanity: row m = 1 MUST use x[0, d] (tap-1 active).
            const std::size_t mod_row1 = static_cast<std::size_t>(M) * mod_out + (4u + site * 2u) * groups;
            const float k0_1 = f16_to_f32(base_f16[static_cast<std::size_t>(site) * 2u * dim + d]) +
                               f16_to_f32(mod_f16[mod_row1 + g]);
            const float x1 = f16_to_f32(x_f16[static_cast<std::size_t>(M + 1u) * dim + d]);
            max_tap1_effect = std::max(max_tap1_effect, std::fabs(f16_to_f32(got_blk1[dim + d]) - (k0_1 * x1)));
        }
        CAPTURE(site);
        CHECK(max_t0_err < 1e-3f);
        CHECK(max_tap1_effect > 0.5f);
    }

    // 2. Fused conv2_finish_add_f32 (site=1) at block 1 offset.
    std::vector<float> dst_two_blocks(static_cast<std::size_t>(2u * M) * dim, -7.0f);
    for (std::size_t i = static_cast<std::size_t>(M) * dim; i < dst_two_blocks.size(); ++i) {
        dst_two_blocks[i] = 1.25f;
    }
    ZeroCopyBuffer dst_buf(dst_two_blocks.size() * sizeof(float));
    std::memcpy(dst_buf.contents(), dst_two_blocks.data(), dst_two_blocks.size() * sizeof(float));
    const std::size_t dst_blk1_off = static_cast<std::size_t>(M) * dim * sizeof(float);

    void* cb = dense.new_command_buffer();
    dfk.encode_conv2_finish_add_f32(
        cb,
        x_buf.native_buffer(), x_blk1_off,
        base_buf.native_buffer(), 0u,
        mod_buf.native_buffer(), mod_blk1_off,
        dst_buf.native_buffer(), dst_blk1_off,
        M, dim, groups, /*site=*/1u);
    dense.commit_and_wait(cb);

    const auto* got_dst = reinterpret_cast<const float*>(dst_buf.contents());
    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * dim; ++i) {
        REQUIRE(got_dst[i] == -7.0f);
    }
    const float* got_dst_blk1 = got_dst + static_cast<std::size_t>(M) * dim;
    float max_t0_err = 0.0f;
    const std::size_t mod_row0_s1 = 2u * groups;
    for (std::uint32_t d = 0u; d < dim; ++d) {
        const std::uint32_t g = d / group_size;
        const float k0 = f16_to_f32(base_f16[2u * dim + d]) +
                         f16_to_f32(mod_f16[static_cast<std::size_t>(M) * mod_out + mod_row0_s1 + g]);
        const float x0 = f16_to_f32(x_f16[static_cast<std::size_t>(M) * dim + d]);
        max_t0_err = std::max(max_t0_err, std::fabs(got_dst_blk1[d] - (1.25f + k0 * x0)));
    }
    CHECK(max_t0_err < 1e-5f);
}

TEST_CASE("DFlash2 CandidateSelector top-K extraction and greedy walk match FP32 reference at Gemma-4 geometry") {
    constexpr std::uint32_t d_model = 2816u;
    constexpr std::uint32_t rank = 256u;
    constexpr std::uint32_t top_k = 16u;
    constexpr std::uint32_t vocab_size = 256u; // Small synthetic vocab with full Gemma-4 rank/d_model/top_k.

    MetalDevice dev;
    ShaderLibraryOptions s_opts;
    s_opts.no_shader_cache = true;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    s_opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    s_opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
#endif
    ShaderRuntime rt(dev.handle(), s_opts);
    DenseKernels dense(dev.handle(), rt);

    const auto sel_a = make_random_vec(static_cast<std::size_t>(vocab_size) * rank, 0.25f, 4501u);
    const auto sel_b = make_random_vec(static_cast<std::size_t>(vocab_size) * rank, 0.25f, 4502u);
    const auto sel_h = make_random_vec(static_cast<std::size_t>(rank) * d_model, 0.04f, 4503u);

    for (const std::uint32_t block_size : {4u, 6u, 8u, 16u}) {
        const std::uint32_t K = block_size - 1u;
        const auto logits = make_random_vec(static_cast<std::size_t>(K) * vocab_size, 5.0f, 4600u + block_size);
        const auto h_states = make_random_vec(static_cast<std::size_t>(K) * d_model, 0.3f, 4700u + block_size);

        // 1. GPU top-K candidate extraction per slot matches exact FP32 sort.
        ZeroCopyBuffer logit_buf(logits.size() * sizeof(float));
        ZeroCopyBuffer cand_buf(static_cast<std::size_t>(K) * top_k * sizeof(TopKCandidate));
        const std::size_t scratch_bytes = DenseKernels::topk_scratch_bytes(vocab_size, top_k);
        ZeroCopyBuffer topk_scratch(std::max<std::size_t>(256u, scratch_bytes));
        std::memcpy(logit_buf.contents(), logits.data(), logits.size() * sizeof(float));

        void* cb = dense.new_command_buffer();
        void* enc = dense.begin_compute_encoder(cb);
        for (std::uint32_t s = 0u; s < K; ++s) {
            dense.encode_topk(enc,
                              logit_buf.native_buffer(), static_cast<std::size_t>(s) * vocab_size * sizeof(float),
                              cand_buf.native_buffer(), static_cast<std::size_t>(s) * top_k * sizeof(TopKCandidate),
                              topk_scratch.native_buffer(), 0u,
                              vocab_size, top_k, false);
        }
        dense.end_compute_encoder(enc);
        dense.commit_and_wait(cb);

        const auto* got_cands_ptr = reinterpret_cast<const TopKCandidate*>(cand_buf.contents());
        std::vector<TopKCandidate> got_cands(got_cands_ptr, got_cands_ptr + static_cast<std::size_t>(K) * top_k);

        for (std::uint32_t s = 0u; s < K; ++s) {
            std::vector<TopKCandidate> ref_row(vocab_size);
            for (std::uint32_t v = 0u; v < vocab_size; ++v) {
                ref_row[v] = TopKCandidate{logits[static_cast<std::size_t>(s) * vocab_size + v], v};
            }
            std::partial_sort(ref_row.begin(), ref_row.begin() + top_k, ref_row.end(),
                              [](const TopKCandidate& a, const TopKCandidate& b) {
                                  return (a.logit > b.logit) || (a.logit == b.logit && a.token_id < b.token_id);
                              });
            for (std::uint32_t c = 0u; c < top_k; ++c) {
                const auto& g = got_cands[static_cast<std::size_t>(s) * top_k + c];
                CAPTURE(block_size);
                CAPTURE(s);
                CAPTURE(c);
                CHECK(g.token_id == ref_row[c].token_id);
                CHECK(g.logit == doctest::Approx(ref_row[c].logit).epsilon(1e-6f));
            }
        }

        // 2. Context gate projection H(h_t) + self-conditioned greedy walk matches independent FP32 reference.
        std::vector<float> ctx_gates(static_cast<std::size_t>(K) * rank, 0.0f);
        for (std::uint32_t s = 0u; s < K; ++s) {
            for (std::uint32_t r = 0u; r < rank; ++r) {
                double acc = 0.0;
                for (std::uint32_t d = 0u; d < d_model; ++d) {
                    acc += static_cast<double>(h_states[static_cast<std::size_t>(s) * d_model + d]) *
                           static_cast<double>(sel_h[static_cast<std::size_t>(r) * d_model + d]);
                }
                ctx_gates[static_cast<std::size_t>(s) * rank + r] = static_cast<float>(acc);
            }
        }

        const std::int32_t anchor = static_cast<std::int32_t>(block_size + 3u);
        const auto ref = ref_selector_walk_f32(
            anchor, got_cands, sel_a, sel_b, h_states, sel_h,
            K, top_k, d_model, rank, vocab_size);
        const auto got = dflash2_select_path_cpu(
            anchor, got_cands, K, top_k, rank, sel_a, sel_b, ctx_gates, vocab_size);

        CAPTURE(block_size);
        REQUIRE(got.tokens == ref.tokens);
        REQUIRE(got.unary_logits.size() == ref.unary_logits.size());
        REQUIRE(got.transition_scores.size() == ref.scores.size());
        for (std::uint32_t s = 0u; s < K; ++s) {
            CHECK(got.unary_logits[s] == doctest::Approx(ref.unary_logits[s]).epsilon(1e-6f));
            CHECK(got.transition_scores[s] == doctest::Approx(ref.scores[s]).epsilon(1e-4f));
        }
    }

    // 3. Multi-slot self-conditioning cascade: slot 0 override must flip slot 1, which flips slot 2.
    {
        constexpr std::uint32_t K = 3u;
        std::vector<float> a(static_cast<std::size_t>(vocab_size) * rank, 0.0f);
        std::vector<float> b(static_cast<std::size_t>(vocab_size) * rank, 0.0f);
        std::vector<float> gates(static_cast<std::size_t>(K) * rank, 1.0f);

        // Anchor 0 -> 2 (+4.0) beats unary top-1 token 1 (logit 1.0 vs 0.5).
        a[0u * rank + 0u] = 2.0f;
        b[2u * rank + 0u] = 2.0f;
        // Under wrong predecessor 1, slot 1 token 10 wins; under true predecessor 2, token 11 (+5.0) wins.
        a[1u * rank + 1u] = 2.0f;
        b[10u * rank + 1u] = 2.0f;
        a[2u * rank + 2u] = 2.5f;
        b[11u * rank + 2u] = 2.0f;
        // Under wrong predecessor 10, slot 2 token 20 wins; under true predecessor 11, token 21 (+6.0) wins.
        a[10u * rank + 3u] = 2.0f;
        b[20u * rank + 3u] = 2.0f;
        a[11u * rank + 4u] = 3.0f;
        b[21u * rank + 4u] = 2.0f;

        std::vector<TopKCandidate> cands(K * top_k, TopKCandidate{-50.0f, 99u});
        cands[0u * top_k + 0u] = TopKCandidate{1.0f, 1u};
        cands[0u * top_k + 1u] = TopKCandidate{0.5f, 2u};
        cands[1u * top_k + 0u] = TopKCandidate{1.0f, 10u};
        cands[1u * top_k + 1u] = TopKCandidate{0.2f, 11u};
        cands[2u * top_k + 0u] = TopKCandidate{1.0f, 20u};
        cands[2u * top_k + 1u] = TopKCandidate{0.1f, 21u};

        const auto ref = ref_selector_walk_f32(
            0, cands, a, b, {}, {}, K, top_k, d_model, rank, vocab_size);
        const auto got = dflash2_select_path_cpu(
            0, cands, K, top_k, rank, a, b, gates, vocab_size);

        REQUIRE(got.tokens == std::vector<std::int32_t>{2, 11, 21});
        REQUIRE(got.tokens == ref.tokens);
        CHECK(got.transition_scores[0] == doctest::Approx(4.5f));
        CHECK(got.transition_scores[1] == doctest::Approx(5.2f));
        CHECK(got.transition_scores[2] == doctest::Approx(6.1f));
    }
}

TEST_CASE("DFlash2Runner Q4_0 drafts blocks with B > 8 and validates set_selector_top_k (#401)") {
    constexpr std::uint32_t d_model = 64u;
    constexpr std::uint32_t d_ff = 128u;
    constexpr std::uint32_t n_layers = 2u;
    constexpr std::uint32_t vocab_size = 32u;
    constexpr std::uint32_t block_size = 10u; // M = 10 > 8 exercises Q4_0 chunking!

    const auto bytes = build_gemma4_dflash2_fixture(
        d_model, d_ff, n_layers, 4u, 2u, 16u, block_size, 16u, 16u, vocab_size, "dflash");
    TempGgufFixture tmp("m1infer_gemma4_dflash2_b10.gguf", bytes);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = DFlash2Config::from_weight_pack(pack);
    REQUIRE(cfg.block_size == block_size);
    REQUIRE(cfg.embedding_scale > 0.0f);
    REQUIRE(cfg.final_logit_softcapping > 0.0f);

    const auto embd_f16 = to_f16_vec(make_random_vec(vocab_size * d_model, 0.2f, 801u));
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
        CHECK(runner.target_views().output_buf == target_buf.native_buffer());
        CHECK_THROWS_AS(runner.set_selector_top_k(0u), std::invalid_argument);
        CHECK_THROWS_AS(runner.set_selector_top_k(cfg.selector_top_k + 1u), std::invalid_argument);
        runner.set_selector_top_k(4u);
        CHECK(runner.config().selector_top_k == 4u);

        const auto tap_f16 = to_f16_vec(make_random_vec(cfg.num_taps() * block_size * d_model, 0.25f, 802u));
        const auto res = runner.draft_block(2, tap_f16, block_size, 0u, block_size - 1u);
        REQUIRE(res.tokens.size() == block_size - 1u);
        for (const auto tok : res.tokens) {
            CHECK(tok >= 0);
            CHECK(static_cast<std::uint32_t>(tok) < vocab_size);
        }
    }
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("DFlash2 honors sliding_window_pattern per layer and defaults empty to SWA") {
    DFlash2Config cfg;
    cfg.swa_window = 16u;
    cfg.sliding_window_pattern = {true, false};

    // SWA layer clamps to cfg.swa_window (16) and advances ring_start past oldest tokens.
    const auto swa_win = compute_dflash2_layer_attn_window(cfg, 0u, 64u, 40u, 0u);
    CHECK(swa_win.is_swa);
    CHECK(swa_win.kv_len == 16u);
    CHECK(swa_win.ring_start == 24u);

    // Non-SWA (full) layer attends past cfg.swa_window up to ring_capacity (64).
    const auto full_win = compute_dflash2_layer_attn_window(cfg, 1u, 64u, 40u, 0u);
    CHECK(!full_win.is_swa);
    CHECK(full_win.kv_len == 40u);
    CHECK(full_win.ring_start == 0u);

    // Out-of-bounds layer index safely defaults to SWA.
    const auto oob_win = compute_dflash2_layer_attn_window(cfg, 2u, 64u, 40u, 0u);
    CHECK(oob_win.is_swa);
    CHECK(oob_win.kv_len == 16u);
    CHECK(oob_win.ring_start == 24u);

    // Wrap-around ring_start math.
    const auto wrap_swa = compute_dflash2_layer_attn_window(cfg, 0u, 64u, 40u, 50u);
    CHECK(wrap_swa.kv_len == 16u);
    CHECK(wrap_swa.ring_start == (50u + 24u) % 64u);

    // Empty sliding_window_pattern preserves uniform SWA behavior.
    cfg.sliding_window_pattern.clear();
    const auto empty_pat = compute_dflash2_layer_attn_window(cfg, 1u, 64u, 40u, 0u);
    CHECK(empty_pat.is_swa);
    CHECK(empty_pat.kv_len == 16u);
    CHECK(empty_pat.ring_start == 24u);

    // End-to-end synthetic draft_block with mixed SWA/full pattern produces valid tokens.
    DFlash2Config run_cfg;
    run_cfg.block_size = 4;
    run_cfg.mask_token_id = 1;
    run_cfg.target_layer_ids = {1, 3};
    run_cfg.conv_kernel_size = 2;
    run_cfg.conv_groups = 4;
    run_cfg.selector_top_k = 8;
    run_cfg.selector_rank = 16;
    run_cfg.n_layers = 2;
    run_cfg.d_model = 64;
    run_cfg.n_q_heads = 4;
    run_cfg.n_kv_heads = 2;
    run_cfg.head_dim = 16;
    run_cfg.d_ff = 128;
    run_cfg.vocab_size = 64;
    run_cfg.swa_window = 16u;
    run_cfg.sliding_window_pattern = {true, false};
    const auto syn = make_synthetic_weights(run_cfg, /*q4_0=*/false);
    const auto embd_f16 = to_f16_vec(make_random_vec(run_cfg.vocab_size * run_cfg.d_model, 0.2f, 911u));
    ZeroCopyBuffer target_buf(embd_f16.size() * 2u);
    std::memcpy(target_buf.contents(), embd_f16.data(), embd_f16.size() * 2u);

    SharedTargetViews views;
    views.token_embd_buf = target_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = run_cfg.vocab_size;
    views.d_model = run_cfg.d_model;

    MemoryLedger ledger(1.0);
    DFlash2RunnerOptions opts;
    opts.no_shader_cache = true;
    DFlash2Runner runner(run_cfg, syn, views, &ledger, opts);
    const auto tap_f16 = to_f16_vec(
        make_random_vec(run_cfg.num_taps() * run_cfg.block_size * run_cfg.d_model, 0.1f, 912u));
    const auto res = runner.draft_block(1, tap_f16, run_cfg.block_size, 0u, run_cfg.max_draft_tokens());
    REQUIRE(res.tokens.size() == run_cfg.max_draft_tokens());
    for (const auto tok : res.tokens) {
        CHECK(tok >= 0);
        CHECK(static_cast<std::uint32_t>(tok) < run_cfg.vocab_size);
    }
}

TEST_CASE("DFlash2Runner rejects transposed selector codebook shapes") {
    constexpr std::uint32_t d_model = 64u;
    constexpr std::uint32_t d_ff = 128u;
    constexpr std::uint32_t n_layers = 1u;
    constexpr std::uint32_t vocab_size = 32u;
    constexpr std::uint32_t block_size = 4u;
    constexpr std::uint32_t rank = 16u;

    const auto make_transposed_fixture = [&](const std::string& target_name,
                                             std::uint64_t ne0,
                                             std::uint64_t ne1) {
        struct TensorSpec {
            std::string name;
            std::vector<std::uint64_t> dims;
            m1infer::weights::GgmlType type;
            std::vector<std::uint8_t> data;
        };
        const std::vector<std::int32_t> target_layers = {2, 7, 12};
        const std::uint32_t q_dim = 4u * 16u;
        const std::uint32_t kv_dim = 2u * 16u;
        const std::uint32_t conv_mod_out = 4u * (d_model / 16u);
        std::vector<TensorSpec> tensors;
        auto push_q4 = [&](const std::string& name, std::vector<std::uint64_t> dims) {
            std::size_t n = 1;
            for (auto d : dims) n *= static_cast<std::size_t>(d);
            tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::Q4_0, make_q4_0_bytes(n, 0.01f)});
        };
        auto push_f16 = [&](const std::string& name, std::vector<std::uint64_t> dims) {
            std::size_t n = 1;
            for (auto d : dims) n *= static_cast<std::size_t>(d);
            std::vector<std::uint8_t> raw(n * 2u, 0u);
            tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::F16, std::move(raw)});
        };
        auto push_f32 = [&](const std::string& name, std::vector<std::uint64_t> dims) {
            std::size_t n = 1;
            for (auto d : dims) n *= static_cast<std::size_t>(d);
            std::vector<std::uint8_t> raw(n * 4u, 0u);
            tensors.push_back({name, std::move(dims), m1infer::weights::GgmlType::F32, std::move(raw)});
        };
        auto sel_dims = [&](const std::string& name, std::uint64_t d0, std::uint64_t d1) {
            return (name == target_name) ? std::vector<std::uint64_t>{ne0, ne1}
                                         : std::vector<std::uint64_t>{d0, d1};
        };

        push_f32("enc.output_norm.weight", {d_model});
        push_q4("fc.weight", {3u * d_model, d_model});
        push_f32("output_norm.weight", {d_model});
        push_f16("selector_hidden.weight", sel_dims("selector_hidden.weight", d_model, rank));
        push_f16("selector_predecessor.weight", sel_dims("selector_predecessor.weight", rank, vocab_size));
        push_f16("selector_successor.weight", sel_dims("selector_successor.weight", rank, vocab_size));
        push_f32("blk.0.attn_conv_base", {d_model, 2, 2});
        push_f16("blk.0.attn_conv_proj.weight", {d_model, conv_mod_out});
        push_q4("blk.0.attn_k.weight", {d_model, kv_dim});
        push_f32("blk.0.attn_k_norm.weight", {16u});
        push_f32("blk.0.attn_norm.weight", {d_model});
        push_q4("blk.0.attn_output.weight", {q_dim, d_model});
        push_q4("blk.0.attn_q.weight", {d_model, q_dim});
        push_f32("blk.0.attn_q_norm.weight", {16u});
        push_q4("blk.0.attn_v.weight", {d_model, kv_dim});
        push_f32("blk.0.ffn_conv_base", {d_model, 2, 2});
        push_f16("blk.0.ffn_conv_proj.weight", {d_model, conv_mod_out});
        push_q4("blk.0.ffn_down.weight", {d_ff, d_model});
        push_q4("blk.0.ffn_gate.weight", {d_model, d_ff});
        push_f32("blk.0.ffn_norm.weight", {d_model});
        push_q4("blk.0.ffn_up.weight", {d_model, d_ff});

        std::vector<std::string> tokens(vocab_size, "t");
        MiniGgufBuilder b;
        b.write_header(tensors.size(), 18u);
        b.write_kv_str("general.architecture", "dflash");
        b.write_kv_u32("dflash.block_count", n_layers);
        b.write_kv_u32("dflash.embedding_length", d_model);
        b.write_kv_u32("dflash.feed_forward_length", d_ff);
        b.write_kv_u32("dflash.attention.head_count", 4u);
        b.write_kv_u32("dflash.attention.head_count_kv", 2u);
        b.write_kv_f32("dflash.rope.freq_base", 1000000.0f);
        b.write_kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
        b.write_kv_u32("dflash.attention.key_length", 16u);
        b.write_kv_u32("dflash.attention.value_length", 16u);
        b.write_kv_u32("dflash.block_size", block_size);
        b.write_kv_u32("dflash.conv_kernel_size", 2u);
        b.write_kv_u32("dflash.conv_group_size", 16u);
        b.write_kv_u32("dflash.selector_rank", rank);
        b.write_kv_u32("dflash.selector_top_k", 8u);
        b.write_kv_i32_array("dflash.target_layers", target_layers);
        b.write_kv_u32("dflash.vocab_size", vocab_size);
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
    };

    const auto embd_f16 = to_f16_vec(make_random_vec(vocab_size * d_model, 0.1f, 920u));
    ZeroCopyBuffer target_buf(embd_f16.size() * 2u);
    std::memcpy(target_buf.contents(), embd_f16.data(), embd_f16.size() * 2u);
    SharedTargetViews views;
    views.token_embd_buf = target_buf.native_buffer();
    views.token_embd_type = QuantType::F16;
    views.output_buf = target_buf.native_buffer();
    views.output_type = QuantType::F16;
    views.vocab_size = vocab_size;
    views.d_model = d_model;

    MemoryLedger ledger(1.0);
    DFlash2RunnerOptions opts;
    opts.no_shader_cache = true;

    // Transposed predecessor [vocab_size, rank] instead of GGML [rank, vocab_size] (same elem count).
    {
        TempGgufFixture tmp("m1infer_dflash2_bad_pred.gguf",
                            make_transposed_fixture("selector_predecessor.weight", vocab_size, rank));
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        CHECK_THROWS_AS((DFlash2Runner(pack, views, &ledger, opts)), std::invalid_argument);
    }
    // Transposed hidden [rank, d_model] instead of GGML [d_model, rank] (same elem count).
    {
        TempGgufFixture tmp("m1infer_dflash2_bad_hidden.gguf",
                            make_transposed_fixture("selector_hidden.weight", rank, d_model));
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        CHECK_THROWS_AS((DFlash2Runner(pack, views, &ledger, opts)), std::invalid_argument);
    }
    CHECK(ledger.reserved_bytes() == 0u);
}
