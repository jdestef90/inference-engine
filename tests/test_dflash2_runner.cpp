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
#include <random>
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
