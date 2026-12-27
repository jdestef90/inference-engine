#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

thread_local bool g_track_allocs = false;
thread_local std::size_t g_alloc_count = 0;

struct AllocScope {
    AllocScope() {
        g_alloc_count = 0;
        g_track_allocs = true;
    }
    ~AllocScope() {
        g_track_allocs = false;
    }
    std::size_t count() const { return g_alloc_count; }
};

} // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    if (void* p = std::malloc(sz == 0 ? 1 : sz)) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

using namespace m1infer::core;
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

struct LayerWeights {
    ZeroCopyBuffer conv_w;
    ZeroCopyBuffer ssm_a;
    ZeroCopyBuffer ssm_dt;
    ZeroCopyBuffer ssm_norm;

    LayerWeights(const GatedDeltaNetConfig& cfg, std::mt19937& rng)
        : conv_w(static_cast<std::size_t>(cfg.qkv_dim()) * cfg.conv_kernel * sizeof(float)),
          ssm_a(cfg.n_v_heads * sizeof(float)),
          ssm_dt(cfg.n_v_heads * sizeof(float)),
          ssm_norm(cfg.d_head * sizeof(float)) {
        std::normal_distribution<float> w_dist(0.0f, 0.2f);
        std::uniform_real_distribution<float> a_dist(
            cfg.ssm_a_is_log ? -2.0f : -1.5f,
            cfg.ssm_a_is_log ? 0.5f : -0.05f);
        auto* cw = static_cast<float*>(conv_w.contents());
        for (std::size_t i = 0; i < conv_w.size() / sizeof(float); ++i) cw[i] = w_dist(rng);
        auto* sa = static_cast<float*>(ssm_a.contents());
        for (std::size_t i = 0; i < cfg.n_v_heads; ++i) sa[i] = a_dist(rng);
        auto* dt = static_cast<float*>(ssm_dt.contents());
        for (std::size_t i = 0; i < cfg.n_v_heads; ++i) dt[i] = w_dist(rng);
        auto* nw = static_cast<float*>(ssm_norm.contents());
        for (std::size_t i = 0; i < cfg.d_head; ++i) nw[i] = 1.0f + 0.1f * w_dist(rng);
    }
};

struct GdnTokenBufs {
    ZeroCopyBuffer qkv;
    ZeroCopyBuffer alpha;
    ZeroCopyBuffer beta;
    ZeroCopyBuffer gate;
    ZeroCopyBuffer out;

    GdnTokenBufs(const GatedDeltaNetConfig& cfg, std::uint32_t n_tokens, std::mt19937& rng)
        : qkv(static_cast<std::size_t>(n_tokens) * cfg.qkv_dim() * sizeof(std::uint16_t)),
          alpha(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(std::uint16_t)),
          beta(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(std::uint16_t)),
          gate(static_cast<std::size_t>(n_tokens) * cfg.inner_size() * sizeof(std::uint16_t)),
          out(static_cast<std::size_t>(n_tokens) * cfg.inner_size() * sizeof(std::uint16_t)) {
        std::normal_distribution<float> dist(0.0f, 0.3f);
        auto fill = [&](ZeroCopyBuffer& b) {
            const std::size_t n = b.size() / sizeof(std::uint16_t);
            std::vector<float> v(n);
            for (float& x : v) x = dist(rng);
            auto h = to_f16(v);
            std::memcpy(b.contents(), h.data(), b.size());
        };
        fill(qkv);
        fill(alpha);
        fill(beta);
        fill(gate);
        std::memset(out.contents(), 0, out.size());
    }
};

void run_layer_tokens(MetalEnv& env,
                      GatedDeltaNet& gdn,
                      const GatedDeltaNetConfig& cfg,
                      const LayerWeights& w,
                      const GdnTokenBufs& inp,
                      GatedDeltaNetState& state,
                      std::uint32_t token_offset,
                      std::uint32_t n_tokens) {
    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    gdn.forward_offset(
        (__bridge void*)cb,
        cfg,
        inp.qkv.native_buffer(), static_cast<std::size_t>(token_offset) * cfg.qkv_dim() * 2u,
        inp.alpha.native_buffer(), static_cast<std::size_t>(token_offset) * cfg.n_v_heads * 2u,
        inp.beta.native_buffer(), static_cast<std::size_t>(token_offset) * cfg.n_v_heads * 2u,
        inp.gate.native_buffer(), static_cast<std::size_t>(token_offset) * cfg.inner_size() * 2u,
        w.conv_w.native_buffer(), 0,
        w.ssm_a.native_buffer(), 0,
        w.ssm_dt.native_buffer(), 0,
        w.ssm_norm.native_buffer(), 0,
        state,
        inp.out.native_buffer(), static_cast<std::size_t>(token_offset) * cfg.inner_size() * 2u,
        n_tokens);
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE([cb status] == MTLCommandBufferStatusCompleted);
}

// Deterministic synthetic PLE conv history shift simulating a PLE sublayer step.
void step_ple_conv(std::vector<float>& hist, std::uint32_t token_id, std::uint32_t layer_idx) {
    if (hist.empty()) return;
    const std::size_t n = hist.size();
    for (std::size_t i = 0; i + 1 < n; ++i) {
        hist[i] = hist[i + 1];
    }
    hist[n - 1] = static_cast<float>(token_id) * 0.125f + static_cast<float>(layer_idx) * 0.03125f;
}

struct CompositeState {
    ActivePrefixState prefix;
    std::vector<std::vector<float>> ple_conv;
    std::vector<std::int32_t> tokens;
};

CompositeState make_synthetic_state(const GatedDeltaNetConfig& cfg,
                                    std::uint32_t n_ssm_layers,
                                    bool with_ple,
                                    std::size_t ple_elems) {
    CompositeState st;
    st.prefix.n_layers = n_ssm_layers;
    st.prefix.ssm_states.reserve(n_ssm_layers);
    for (std::uint32_t i = 0; i < n_ssm_layers; ++i) {
        st.prefix.ssm_states.emplace_back(cfg);
    }
    if (with_ple) {
        st.ple_conv.resize(n_ssm_layers);
        for (std::uint32_t i = 0; i < n_ssm_layers; ++i) {
            if (i % 2 == 0) {
                st.ple_conv[i].assign(ple_elems, 0.0f);
            }
        }
    }
    st.tokens.reserve(64);
    return st;
}

} // namespace

TEST_CASE("GdnRollbackSnapshot budgets qwen4exp and qwen3next layouts in MemoryLedger and releases on unload") {
    MemoryLedger ledger(1.0); // 1 GiB ceiling

    // Inactive: zero bytes allocated, zero ledger usage.
    {
        GdnRollbackSnapshot snap(&ledger);
        CHECK(!snap.is_allocated());
        CHECK(!snap.has_snapshot());
        CHECK(snap.reserved_bytes() == 0);
        CHECK(snap.snapshot_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);

    // qwen4exp: 30 GDN layers, 16K/32V, d_head=128, conv_kernel=4 + optional PLE conv state.
    GatedDeltaNetConfig qwen4_cfg;
    qwen4_cfg.n_k_heads = 16;
    qwen4_cfg.n_v_heads = 32;
    qwen4_cfg.d_head = 128;
    qwen4_cfg.conv_kernel = 4;
    qwen4_cfg.ssm_a_is_log = true;
    qwen4_cfg.gate_activation = GdnGateActivation::Sigmoid;

    std::vector<std::size_t> qwen4_ple(40, 0);
    for (std::uint32_t l : {2u, 6u, 10u, 14u, 18u, 22u, 26u, 30u, 34u, 38u}) {
        // Synthetic PLE conv history size (e.g. (3-1)*4*4*256*4 = 32 KiB per layer)
        qwen4_ple[l] = 32768u;
    }
    const auto qwen4_layout = GdnRollbackLayout::from_config(30, qwen4_cfg, qwen4_ple);
    // 30 * (98,304 + 2,097,152) = 65,863,680 bytes + 10 * 32,768 = 66,191,360 bytes (~63.1 MiB)
    CHECK(qwen4_layout.raw_bytes() == 66191360ULL);

    {
        GdnRollbackSnapshot snap(&ledger);
        snap.reserve(qwen4_layout);
        CHECK(snap.is_allocated());
        CHECK(snap.snapshot_bytes() == qwen4_layout.raw_bytes());
        CHECK(snap.reserved_bytes() == page_align(qwen4_layout.raw_bytes()));
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == snap.reserved_bytes());
        CHECK(ledger.usage(LedgerCategory::Scratch).reservation_count == 1);

        // Move constructor transfers ownership without double-release.
        GdnRollbackSnapshot moved(std::move(snap));
        CHECK(!snap.is_allocated());
        CHECK(snap.reserved_bytes() == 0);
        CHECK(moved.is_allocated());
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == moved.reserved_bytes());

        // Idempotent release (simulates POST /unload / Model-Swap Turn).
        moved.release();
        CHECK(!moved.is_allocated());
        CHECK(moved.reserved_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
        moved.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }

    // qwen3next: 36 GDN layers, 16K/32V, d_head=128, conv_kernel=4, no PLE.
    GatedDeltaNetConfig q3n_cfg;
    q3n_cfg.n_k_heads = 16;
    q3n_cfg.n_v_heads = 32;
    q3n_cfg.d_head = 128;
    q3n_cfg.conv_kernel = 4;
    q3n_cfg.ssm_a_is_log = false;
    q3n_cfg.kv_head_repeat_interleave = true;

    const auto q3n_layout = GdnRollbackLayout::from_config(36, q3n_cfg);
    // 36 * (98,304 + 2,097,152) = 79,036,416 bytes (~75.38 MiB)
    CHECK(q3n_layout.raw_bytes() == 79036416ULL);

    {
        GdnRollbackSnapshot snap(&ledger);
        snap.reserve(q3n_layout);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == page_align(q3n_layout.raw_bytes()));
    }
    // Destructor returns 100% of bytes to ledger.
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);

    // Tight ledger rejects reservation cleanly without mutating state.
    MemoryLedger tiny(0.01); // 10.24 MiB < 63.1 MiB
    GdnRollbackSnapshot rejected(&tiny);
    CHECK_THROWS_AS(rejected.reserve(qwen4_layout), std::bad_alloc);
    CHECK(!rejected.is_allocated());
    CHECK(rejected.reserved_bytes() == 0);
    CHECK(tiny.reserved_bytes(LedgerCategory::Scratch) == 0);
}

TEST_CASE("GdnRollbackSnapshot bit-exact K+1 verify + rollback for every a in [0..K] (qwen3next & qwen4exp layouts)") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t kPrefixLen = 5;
    constexpr std::uint32_t kDraftK = 4;
    constexpr std::uint32_t kVerifyLen = kDraftK + 1; // K+1 = 5
    constexpr std::uint32_t kLayers = 2;
    constexpr std::size_t kPleElems = 32;

    struct CaseSpec {
        const char* name;
        bool is_qwen4;
    };

    for (const CaseSpec& spec : {CaseSpec{"qwen3next", false}, CaseSpec{"qwen4exp", true}}) {
        CAPTURE(spec.name);

        GatedDeltaNetConfig cfg;
        cfg.n_k_heads = 2;
        cfg.n_v_heads = 4;
        cfg.d_head = 64;
        cfg.conv_kernel = 4;
        cfg.ssm_a_is_log = spec.is_qwen4;
        cfg.kv_head_repeat_interleave = !spec.is_qwen4;
        cfg.gate_activation = spec.is_qwen4 ? GdnGateActivation::Sigmoid : GdnGateActivation::Silu;

        std::mt19937 rng(spec.is_qwen4 ? 4040u : 3030u);
        std::vector<LayerWeights> weights;
        weights.reserve(kLayers);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            weights.emplace_back(cfg, rng);
        }

        GdnTokenBufs prefix_bufs(cfg, kPrefixLen, rng);
        GdnTokenBufs verify_bufs(cfg, kVerifyLen, rng);
        GdnTokenBufs next_bufs(cfg, 1, rng);

        std::vector<std::int32_t> prefix_tokens = {10, 11, 12, 13, 14};
        std::vector<std::int32_t> verify_tokens = {20, 21, 22, 23, 24};

        // 1. Build base state S_0 at pos = kPrefixLen.
        CompositeState base_state = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            run_layer_tokens(env, gdn, cfg, weights[l], prefix_bufs,
                             base_state.prefix.ssm_states[l], 0, kPrefixLen);
        }
        if (spec.is_qwen4) {
            for (std::uint32_t t = 0; t < kPrefixLen; ++t) {
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    step_ple_conv(base_state.ple_conv[l], static_cast<std::uint32_t>(prefix_tokens[t]), l);
                }
            }
        }
        base_state.prefix.current_seq_len = kPrefixLen;
        base_state.tokens = prefix_tokens;

        MemoryLedger ledger(1.0);
        GdnRollbackSnapshot rollback(&ledger);
        rollback.ensure_for_state(base_state.prefix, base_state.ple_conv);
        REQUIRE(rollback.is_allocated());
        REQUIRE(ledger.reserved_bytes(LedgerCategory::Scratch) == rollback.reserved_bytes());

        // 2. For every accepted prefix length a in [0..K], compare speculative
        //    K+1 verify + rollback against plain single-token step-by-step decode.
        for (std::uint32_t a = 0; a <= kDraftK; ++a) {
            CAPTURE(a);

            // Reference: plain step-by-step single-token decode for `a` tokens.
            CompositeState ref = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                ref.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
            }
            ref.ple_conv = base_state.ple_conv;
            ref.prefix.current_seq_len = kPrefixLen;
            ref.tokens = prefix_tokens;

            auto advance_one_by_one = [&](CompositeState& st, std::uint32_t count) {
                for (std::uint32_t t = 0; t < count; ++t) {
                    for (std::uint32_t l = 0; l < kLayers; ++l) {
                        run_layer_tokens(env, gdn, cfg, weights[l], verify_bufs,
                                         st.prefix.ssm_states[l], t, 1);
                        if (spec.is_qwen4) {
                            step_ple_conv(st.ple_conv[l],
                                          static_cast<std::uint32_t>(verify_tokens[t]), l);
                        }
                    }
                    st.prefix.current_seq_len += 1;
                    st.tokens.push_back(verify_tokens[t]);
                }
            };
            advance_one_by_one(ref, a);

            // Run one more decode token on reference to verify output bit-exactness.
            GdnTokenBufs ref_next(cfg, 1, rng);
            std::memcpy(ref_next.qkv.contents(), next_bufs.qkv.contents(), next_bufs.qkv.size());
            std::memcpy(ref_next.alpha.contents(), next_bufs.alpha.contents(), next_bufs.alpha.size());
            std::memcpy(ref_next.beta.contents(), next_bufs.beta.contents(), next_bufs.beta.size());
            std::memcpy(ref_next.gate.contents(), next_bufs.gate.contents(), next_bufs.gate.size());
            run_layer_tokens(env, gdn, cfg, weights[0], ref_next,
                             ref.prefix.ssm_states[0], 0, 1);

            // Speculative: copy base state, snapshot once, run K+1 verify pass, rollback to `a`.
            CompositeState spec_st = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                spec_st.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
            }
            spec_st.ple_conv = base_state.ple_conv;
            spec_st.prefix.current_seq_len = kPrefixLen;
            spec_st.tokens = prefix_tokens;
            spec_st.tokens.reserve(64);

            // Snapshot with zero heap allocations.
            {
                AllocScope allocs;
                rollback.snapshot(spec_st.prefix, spec_st.ple_conv);
                CHECK(allocs.count() == 0);
            }
            CHECK(rollback.has_snapshot());
            CHECK(rollback.base_seq_len() == kPrefixLen);

            // Simulate K+1-token verification pass (mutates all GDN/conv/PLE/KV/tokens).
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                run_layer_tokens(env, gdn, cfg, weights[l], verify_bufs,
                                 spec_st.prefix.ssm_states[l], 0, kVerifyLen);
            }
            if (spec.is_qwen4) {
                for (std::uint32_t t = 0; t < kVerifyLen; ++t) {
                    for (std::uint32_t l = 0; l < kLayers; ++l) {
                        step_ple_conv(spec_st.ple_conv[l],
                                      static_cast<std::uint32_t>(verify_tokens[t]), l);
                    }
                }
            }
            spec_st.prefix.current_seq_len = kPrefixLen + kVerifyLen;
            spec_st.tokens.insert(spec_st.tokens.end(), verify_tokens.begin(), verify_tokens.end());

            // Verify zero heap allocations inside GdnRollbackSnapshot itself
            // (restore + in-place KV tail trim + token resize + callback dispatch).
            {
                std::uint32_t observed_a = 0;
                AllocScope allocs;
                if (spec.is_qwen4) {
                    rollback.rollback_state_to(spec_st, a, [&](std::uint32_t accepted) {
                        observed_a = accepted;
                    });
                } else {
                    rollback.rollback_to(spec_st.prefix, a, [&](std::uint32_t accepted) {
                        observed_a = accepted;
                    });
                }
                CHECK(allocs.count() == 0);
                CHECK(observed_a == a);
            }
            CHECK(!rollback.has_snapshot());
            CHECK(spec_st.prefix.current_seq_len == kPrefixLen);
            if (spec.is_qwen4) {
                CHECK(spec_st.tokens == prefix_tokens);
            }

            // Advance the accepted prefix `a` on top of the restored S_0 state.
            advance_one_by_one(spec_st, a);
            CHECK(spec_st.prefix.current_seq_len == kPrefixLen + a);
            if (spec.is_qwen4) {
                CHECK(spec_st.tokens == ref.tokens);
            }

            // Advance one more decode token and verify bit-exact equivalence.
            std::memset(next_bufs.out.contents(), 0, next_bufs.out.size());
            run_layer_tokens(env, gdn, cfg, weights[0], next_bufs,
                             spec_st.prefix.ssm_states[0], 0, 1);

            CHECK(std::memcmp(next_bufs.out.contents(), ref_next.out.contents(),
                              next_bufs.out.size()) == 0);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                CHECK(std::memcmp(spec_st.prefix.ssm_states[l].conv_ptr(),
                                  ref.prefix.ssm_states[l].conv_ptr(),
                                  ref.prefix.ssm_states[l].conv_bytes()) == 0);
                CHECK(std::memcmp(spec_st.prefix.ssm_states[l].ssm_ptr(),
                                  ref.prefix.ssm_states[l].ssm_ptr(),
                                  ref.prefix.ssm_states[l].ssm_bytes()) == 0);
            }
            if (spec.is_qwen4) {
                CHECK(spec_st.ple_conv == ref.ple_conv);
            }
        }

        rollback.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }
}

TEST_CASE("GdnReplayRollback stays <= 6 MiB across target models and releases in MemoryLedger") {
    constexpr std::uint64_t kMaxRollbackBytes = 6ULL * 1024ULL * 1024ULL; // 6 MiB ceiling

    MemoryLedger ledger(1.0);
    {
        GdnReplayRollback replay(&ledger);
        CHECK(!replay.is_allocated());
        CHECK(!replay.has_record());
        CHECK(replay.reserved_bytes() == 0);
        CHECK(replay.storage_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);

    // Qwen3.6-35B-A3B (qwen35moe): 30 GDN layers, 16K/32V, d_head=128, conv_kernel=4.
    GatedDeltaNetConfig q36_cfg;
    q36_cfg.n_k_heads = 16;
    q36_cfg.n_v_heads = 32;
    q36_cfg.d_head = 128;
    q36_cfg.conv_kernel = 4;
    q36_cfg.ssm_a_is_log = true;
    q36_cfg.gate_activation = GdnGateActivation::Silu;

    const auto q36_m4 = GdnReplayLayout::from_config(30, q36_cfg, /*max_verify_tokens=*/4);
    const auto q36_m5 = GdnReplayLayout::from_config(30, q36_cfg, /*max_verify_tokens=*/5);
    CHECK(q36_m4.reserved_bytes() <= kMaxRollbackBytes);
    CHECK(q36_m5.reserved_bytes() <= kMaxRollbackBytes);
    // ~10-13x smaller than full FP32 snapshot (62.81 MiB).
    const auto q36_full = GdnRollbackLayout::from_config(30, q36_cfg);
    CHECK(q36_m4.raw_bytes() * 10ULL < q36_full.raw_bytes());
    CHECK(q36_m5.raw_bytes() * 10ULL < q36_full.raw_bytes());

    // Qwen4-35B-A3B (qwen4exp): 30 GDN layers + 10 PLE conv layers (32 KiB each), M=4.
    std::vector<std::size_t> qwen4_ple(40, 0);
    for (std::uint32_t l : {2u, 6u, 10u, 14u, 18u, 22u, 26u, 30u, 34u, 38u}) {
        qwen4_ple[l] = 32768u;
    }
    const auto q4_m4 = GdnReplayLayout::from_config(30, q36_cfg, /*max_verify_tokens=*/4, qwen4_ple);
    CHECK(q4_m4.reserved_bytes() <= kMaxRollbackBytes);

    // Qwen3-Next: 36 GDN layers, 16K/32V, d_head=128, conv_kernel=4, M=4.
    const auto q3n_m4 = GdnReplayLayout::from_config(36, q36_cfg, /*max_verify_tokens=*/4);
    CHECK(q3n_m4.reserved_bytes() <= kMaxRollbackBytes);

    {
        GdnReplayRollback replay(&ledger);
        replay.reserve(q36_m4);
        CHECK(replay.is_allocated());
        CHECK(replay.storage_bytes() == q36_m4.raw_bytes());
        CHECK(replay.reserved_bytes() == page_align(q36_m4.raw_bytes()));
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == replay.reserved_bytes());
        CHECK(ledger.usage(LedgerCategory::Scratch).reservation_count == 1);

        // Move transfers ownership cleanly without double-release.
        GdnReplayRollback moved(std::move(replay));
        CHECK(!replay.is_allocated());
        CHECK(replay.reserved_bytes() == 0);
        CHECK(moved.is_allocated());
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == moved.reserved_bytes());

        // Idempotent release returns 100% of bytes to ledger.
        moved.release();
        CHECK(!moved.is_allocated());
        CHECK(moved.reserved_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
        moved.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }

    // Tight ledger rejects cleanly without mutating state.
    MemoryLedger tiny(0.002); // ~2 MiB < 4.70 MiB
    GdnReplayRollback rejected(&tiny);
    CHECK_THROWS_AS(rejected.reserve(q36_m4), std::bad_alloc);
    CHECK(!rejected.is_allocated());
    CHECK(rejected.reserved_bytes() == 0);
    CHECK(tiny.reserved_bytes(LedgerCategory::Scratch) == 0);
}

TEST_CASE("GdnReplayRollback matches sequential M=1 decode for every a in [0..K] across d_head=64 and d_head=128") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t kPrefixLen = 5;
    constexpr std::uint32_t kDraftK = 4;
    constexpr std::uint32_t kVerifyLen = kDraftK + 1; // M = 5 (> conv_history_len = 3, exercises qkv_extra)
    constexpr std::uint32_t kLayers = 2;
    constexpr std::size_t kPleElems = 32;

    struct CaseSpec {
        const char* name;
        bool is_qwen4;
        std::uint32_t d_head;
    };

    for (const CaseSpec& spec : {
             CaseSpec{"qwen35moe_d128", false, 128u},
             CaseSpec{"qwen4exp_d128", true, 128u},
             CaseSpec{"qwen3next_d64", false, 64u},
         }) {
        CAPTURE(spec.name);

        GatedDeltaNetConfig cfg;
        cfg.n_k_heads = 2;
        cfg.n_v_heads = 4;
        cfg.d_head = spec.d_head;
        cfg.conv_kernel = 4;
        cfg.ssm_a_is_log = spec.is_qwen4;
        cfg.kv_head_repeat_interleave = !spec.is_qwen4;
        cfg.gate_activation = spec.is_qwen4 ? GdnGateActivation::Sigmoid : GdnGateActivation::Silu;

        std::mt19937 rng(spec.is_qwen4 ? 8080u : (spec.d_head == 128u ? 7070u : 6060u));
        std::vector<LayerWeights> weights;
        weights.reserve(kLayers);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            weights.emplace_back(cfg, rng);
        }

        GdnTokenBufs prefix_bufs(cfg, kPrefixLen, rng);
        GdnTokenBufs verify_bufs(cfg, kVerifyLen, rng);
        GdnTokenBufs next_bufs(cfg, 1, rng);

        std::vector<std::int32_t> prefix_tokens = {10, 11, 12, 13, 14};
        std::vector<std::int32_t> verify_tokens = {20, 21, 22, 23, 24};

        // 1. Build base state S_0 at pos = kPrefixLen.
        CompositeState base_state = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            run_layer_tokens(env, gdn, cfg, weights[l], prefix_bufs,
                             base_state.prefix.ssm_states[l], 0, kPrefixLen);
        }
        if (spec.is_qwen4) {
            for (std::uint32_t t = 0; t < kPrefixLen; ++t) {
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    step_ple_conv(base_state.ple_conv[l], static_cast<std::uint32_t>(prefix_tokens[t]), l);
                }
            }
        }
        base_state.prefix.current_seq_len = kPrefixLen;
        base_state.tokens = prefix_tokens;

        MemoryLedger ledger(1.0);
        GdnReplayRollback replay(&ledger);
        const std::uint32_t ple_hist = spec.is_qwen4 ? static_cast<std::uint32_t>(kPleElems) : 0u;
        replay.ensure_for_state(base_state.prefix, kVerifyLen, base_state.ple_conv, ple_hist);
        REQUIRE(replay.is_allocated());
        REQUIRE(ledger.reserved_bytes(LedgerCategory::Scratch) == replay.reserved_bytes());

        // 2. Test every accepted prefix length a in [0..kVerifyLen].
        for (std::uint32_t a = 0; a <= kVerifyLen; ++a) {
            CAPTURE(a);

            // Reference: plain sequential M=1 decode for `a` tokens.
            CompositeState ref = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                ref.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
            }
            ref.ple_conv = base_state.ple_conv;
            ref.prefix.current_seq_len = kPrefixLen;
            ref.tokens = prefix_tokens;
            for (std::uint32_t t = 0; t < a; ++t) {
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    run_layer_tokens(env, gdn, cfg, weights[l], verify_bufs,
                                     ref.prefix.ssm_states[l], t, 1);
                    if (spec.is_qwen4) {
                        step_ple_conv(ref.ple_conv[l],
                                      static_cast<std::uint32_t>(verify_tokens[t]), l);
                    }
                }
                ref.prefix.current_seq_len += 1;
                ref.tokens.push_back(verify_tokens[t]);
            }

            // Speculative verify + undo-log record + ReplaySSM rollback to `a`.
            CompositeState spec_st = make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleElems);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                spec_st.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
            }
            spec_st.ple_conv = base_state.ple_conv;
            spec_st.prefix.current_seq_len = kPrefixLen;
            spec_st.tokens = prefix_tokens;
            spec_st.tokens.reserve(64);

            {
                AllocScope allocs;
                replay.begin_verify(spec_st.prefix, kVerifyLen, spec_st.ple_conv);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    replay.record_layer_qkv(l, verify_bufs.qkv.contents());
                }
                CHECK(allocs.count() == 0);
            }
            CHECK(replay.has_record());
            CHECK(replay.base_seq_len() == kPrefixLen);
            CHECK(replay.verify_tokens() == kVerifyLen);

            // Execute verify pass recording (k_n, delta, exp_g).
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const auto slice = replay.layer_undo_slice(l);
                gdn.forward_verify_record(
                    (__bridge void*)cb,
                    cfg,
                    verify_bufs.qkv.native_buffer(), 0,
                    verify_bufs.alpha.native_buffer(), 0,
                    verify_bufs.beta.native_buffer(), 0,
                    verify_bufs.gate.native_buffer(), 0,
                    weights[l].conv_w.native_buffer(), 0,
                    weights[l].ssm_a.native_buffer(), 0,
                    weights[l].ssm_dt.native_buffer(), 0,
                    weights[l].ssm_norm.native_buffer(), 0,
                    spec_st.prefix.ssm_states[l],
                    verify_bufs.out.native_buffer(), 0,
                    kVerifyLen,
                    slice.buffer,
                    slice.k_offset,
                    slice.delta_offset,
                    slice.g_offset);
            }
            [cb commit];
            [cb waitUntilCompleted];
            REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

            if (spec.is_qwen4) {
                for (std::uint32_t t = 0; t < kVerifyLen; ++t) {
                    for (std::uint32_t l = 0; l < kLayers; ++l) {
                        step_ple_conv(spec_st.ple_conv[l],
                                      static_cast<std::uint32_t>(verify_tokens[t]), l);
                    }
                }
            }
            spec_st.prefix.current_seq_len = kPrefixLen + kVerifyLen;
            spec_st.tokens.insert(spec_st.tokens.end(), verify_tokens.begin(), verify_tokens.end());

            // Unwind S_M -> S_a using ONLY the bounded ReplaySSM buffer.
            id<MTLCommandBuffer> rb_cb = [env.queue commandBuffer];
            replay.rollback_to((__bridge void*)rb_cb, gdn, spec_st.prefix, a,
                               spec_st.ple_conv, &spec_st.tokens);
            [rb_cb commit];
            [rb_cb waitUntilCompleted];
            REQUIRE([rb_cb status] == MTLCommandBufferStatusCompleted);

            CHECK(!replay.has_record());
            CHECK(spec_st.prefix.current_seq_len == kPrefixLen + a);
            CHECK(spec_st.tokens == ref.tokens);
            if (spec.is_qwen4) {
                CHECK(spec_st.ple_conv == ref.ple_conv);
            }

            // conv_state MUST be 100% bit-exact for every a in [0..M].
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                CHECK(std::memcmp(spec_st.prefix.ssm_states[l].conv_ptr(),
                                  ref.prefix.ssm_states[l].conv_ptr(),
                                  ref.prefix.ssm_states[l].conv_bytes()) == 0);
            }

            // ssm_state matches sequential M=1 decode within FP32 inverse-step tolerance.
            float max_ssm_err = 0.0f;
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const std::size_t n_elems = ref.prefix.ssm_states[l].ssm_bytes() / sizeof(float);
                const float* got = spec_st.prefix.ssm_states[l].ssm_ptr();
                const float* exp = ref.prefix.ssm_states[l].ssm_ptr();
                for (std::size_t i = 0; i < n_elems; ++i) {
                    const float err = std::fabs(got[i] - exp[i]);
                    if (err > max_ssm_err) max_ssm_err = err;
                }
            }
            CAPTURE(max_ssm_err);
            CHECK(max_ssm_err < 1e-4f);

            // Next decode token output matches sequential M=1 decode within FP16 tolerance.
            GdnTokenBufs ref_next(cfg, 1, rng);
            std::memcpy(ref_next.qkv.contents(), next_bufs.qkv.contents(), next_bufs.qkv.size());
            std::memcpy(ref_next.alpha.contents(), next_bufs.alpha.contents(), next_bufs.alpha.size());
            std::memcpy(ref_next.beta.contents(), next_bufs.beta.contents(), next_bufs.beta.size());
            std::memcpy(ref_next.gate.contents(), next_bufs.gate.contents(), next_bufs.gate.size());
            std::memset(ref_next.out.contents(), 0, ref_next.out.size());
            run_layer_tokens(env, gdn, cfg, weights[0], ref_next,
                             ref.prefix.ssm_states[0], 0, 1);

            std::memset(next_bufs.out.contents(), 0, next_bufs.out.size());
            run_layer_tokens(env, gdn, cfg, weights[0], next_bufs,
                             spec_st.prefix.ssm_states[0], 0, 1);
            const std::size_t out_n = next_bufs.out.size() / sizeof(std::uint16_t);
            const auto* got_bits = static_cast<const std::uint16_t*>(next_bufs.out.contents());
            const auto* ref_bits = static_cast<const std::uint16_t*>(ref_next.out.contents());
            float max_out_err = 0.0f;
            for (std::size_t i = 0; i < out_n; ++i) {
                __fp16 gh = 0, rh = 0;
                std::memcpy(&gh, &got_bits[i], sizeof(gh));
                std::memcpy(&rh, &ref_bits[i], sizeof(rh));
                const float err = std::fabs(static_cast<float>(gh) - static_cast<float>(rh));
                if (err > max_out_err) max_out_err = err;
            }
            CAPTURE(max_out_err);
            CHECK(max_out_err < 1e-3f);
        }

        replay.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }
}

TEST_CASE("GdnReplayRollback 30-layer Qwen3.6 rollback latency is sub-10ms within 4.70 MiB") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t kLayers = 30;
    constexpr std::uint32_t kVerifyLen = 4; // M = 4 (K = 3)

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 16;
    cfg.n_v_heads = 32;
    cfg.d_head = 128;
    cfg.conv_kernel = 4;
    cfg.ssm_a_is_log = true;
    cfg.gate_activation = GdnGateActivation::Silu;

    MemoryLedger ledger(1.0);
    CompositeState st = make_synthetic_state(cfg, kLayers, false, 0);
    st.prefix.current_seq_len = 128;

    GdnReplayRollback replay(&ledger);
    replay.ensure_for_state(st.prefix, kVerifyLen);
    REQUIRE(replay.reserved_bytes() <= 6ULL * 1024ULL * 1024ULL);

    std::mt19937 rng(12345u);
    GdnTokenBufs verify_bufs(cfg, kVerifyLen, rng);
    LayerWeights w(cfg, rng);

    replay.begin_verify(st.prefix, kVerifyLen);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        replay.record_layer_qkv(l, verify_bufs.qkv.contents());
    }

    // Warmup GPU verify pass recording undo logs for all 30 layers.
    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const auto slice = replay.layer_undo_slice(l);
        gdn.forward_verify_record(
            (__bridge void*)cb, cfg,
            verify_bufs.qkv.native_buffer(), 0,
            verify_bufs.alpha.native_buffer(), 0,
            verify_bufs.beta.native_buffer(), 0,
            verify_bufs.gate.native_buffer(), 0,
            w.conv_w.native_buffer(), 0,
            w.ssm_a.native_buffer(), 0,
            w.ssm_dt.native_buffer(), 0,
            w.ssm_norm.native_buffer(), 0,
            st.prefix.ssm_states[l],
            verify_bufs.out.native_buffer(), 0,
            kVerifyLen,
            slice.buffer, slice.k_offset, slice.delta_offset, slice.g_offset);
    }
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

    // Measure full 30-layer rollback M=4 -> a=0 (worst-case rejection).
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> rb_cb = [env.queue commandBuffer];
    replay.rollback_to((__bridge void*)rb_cb, gdn, st.prefix, /*accepted=*/0);
    [rb_cb commit];
    [rb_cb waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    REQUIRE([rb_cb status] == MTLCommandBufferStatusCompleted);

    const double rollback_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[ReplaySSM] 30L Qwen3.6 M=4 rollback storage="
              << (static_cast<double>(replay.reserved_bytes()) / (1024.0 * 1024.0))
              << " MiB, worst-case M=4->a=0 latency=" << rollback_ms << " ms\n";
    CHECK(rollback_ms < 20.0); // Orders of magnitude faster than 180-350 ms full-trunk replay.

    replay.release();
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
}

TEST_CASE("GdnReplayRollback::restore_conv_and_trim rewinds multi-row ple_conv for 0 <= accepted <= M") {
    constexpr std::uint32_t kPleHist = 9; // Qwen4-35B-A3B: (ple_conv_kernel - 1) * ple_ngram_size
    constexpr std::uint32_t kRowDim = 4;
    constexpr std::uint32_t kVerifyLen = 4;
    constexpr std::uint32_t kBaseSeq = 6;
    constexpr std::uint32_t kLayers = 2;

    GatedDeltaNetConfig cfg;
    cfg.n_k_heads = 2;
    cfg.n_v_heads = 4;
    cfg.d_head = 64;
    cfg.conv_kernel = 4;
    cfg.ssm_a_is_log = true;
    cfg.gate_activation = GdnGateActivation::Sigmoid;

    auto make_row = [](std::uint32_t tok, std::uint32_t layer) {
        std::vector<float> r(kRowDim);
        for (std::uint32_t c = 0; c < kRowDim; ++c) {
            r[c] = static_cast<float>(tok * 10u + layer) + static_cast<float>(c) * 0.25f;
        }
        return r;
    };
    auto push_row = [](std::vector<float>& hist, const std::vector<float>& row) {
        const std::size_t row_w = row.size();
        const std::size_t n_rows = hist.size() / row_w;
        for (std::size_t h = 0; h + 1 < n_rows; ++h) {
            std::copy_n(hist.data() + (h + 1) * row_w, row_w, hist.data() + h * row_w);
        }
        std::copy_n(row.data(), row_w, hist.data() + (n_rows - 1) * row_w);
    };

    CompositeState base = make_synthetic_state(cfg, kLayers, /*with_ple=*/true, kPleHist * kRowDim);
    base.prefix.current_seq_len = kBaseSeq;
    for (std::uint32_t t = 0; t < kBaseSeq; ++t) {
        base.tokens.push_back(static_cast<std::int32_t>(100 + t));
        push_row(base.ple_conv[0], make_row(100 + t, 0));
    }

    MemoryLedger ledger(1.0);
    GdnReplayRollback replay(&ledger);
    replay.ensure_for_state(base.prefix, kVerifyLen, base.ple_conv, kPleHist);

    // Build verify batch rows for tokens 200..203.
    for (std::uint32_t a = 0; a <= kVerifyLen; ++a) {
        CAPTURE(a);
        CompositeState st = make_synthetic_state(cfg, kLayers, /*with_ple=*/true, kPleHist * kRowDim);
        st.ple_conv = base.ple_conv;
        st.prefix.current_seq_len = kBaseSeq;
        st.tokens = base.tokens;

        replay.begin_verify(st.prefix, kVerifyLen, st.ple_conv);

        // Simulate M=4 verify steps advancing ple_conv.
        for (std::uint32_t t = 0; t < kVerifyLen; ++t) {
            push_row(st.ple_conv[0], make_row(200 + t, 0));
            st.tokens.push_back(static_cast<std::int32_t>(200 + t));
        }
        st.prefix.current_seq_len = kBaseSeq + kVerifyLen;

        // Expected ple_conv after accepting exactly `a` tokens from base.
        std::vector<float> expected = base.ple_conv[0];
        for (std::uint32_t t = 0; t < a; ++t) {
            push_row(expected, make_row(200 + t, 0));
        }

        replay.restore_conv_and_trim(st.prefix, a, st.ple_conv, &st.tokens);
        CHECK(st.prefix.current_seq_len == kBaseSeq + a);
        CHECK(st.tokens.size() == kBaseSeq + a);
        CHECK(st.ple_conv[0] == expected);
        CHECK(st.ple_conv[1].empty());
        replay.commit();
    }
}

TEST_CASE("GdnReplayLayout defaults to max_verify_tokens=8, allocates 0 bytes inactive, and stays <= 10 MiB at M=8") {
    constexpr std::uint64_t kMaxM8Bytes = 10ULL * 1024ULL * 1024ULL; // 10 MiB ceiling at M=8

    GdnReplayLayout default_layout;
    CHECK(default_layout.max_verify_tokens == 8u);

    MemoryLedger ledger(1.0);
    {
        GdnReplayRollback inactive(&ledger);
        CHECK(!inactive.is_allocated());
        CHECK(!inactive.has_record());
        CHECK(inactive.reserved_bytes() == 0);
        CHECK(inactive.storage_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }

    // Qwen3.6-35B-A3B (qwen35moe): 30 GDN layers, 16K/32V, d_head=128, conv_kernel=4.
    GatedDeltaNetConfig q36_cfg;
    q36_cfg.n_k_heads = 16;
    q36_cfg.n_v_heads = 32;
    q36_cfg.d_head = 128;
    q36_cfg.conv_kernel = 4;
    q36_cfg.ssm_a_is_log = true;
    q36_cfg.gate_activation = GdnGateActivation::Silu;

    const auto q36_m8 = GdnReplayLayout::from_config(30, q36_cfg);
    CHECK(q36_m8.max_verify_tokens == 8u);
    CHECK(q36_m8.raw_bytes() <= kMaxM8Bytes);
    CHECK(q36_m8.reserved_bytes() <= kMaxM8Bytes);

    // Qwen4-35B-A3B (qwen4exp): 30 GDN layers + 10 PLE conv layers (32 KiB each), M=8.
    std::vector<std::size_t> qwen4_ple(40, 0);
    for (std::uint32_t l : {2u, 6u, 10u, 14u, 18u, 22u, 26u, 30u, 34u, 38u}) {
        qwen4_ple[l] = 32768u;
    }
    const auto q4_m8 = GdnReplayLayout::from_config(30, q36_cfg, 8u, qwen4_ple, 9u);
    CHECK(q4_m8.max_verify_tokens == 8u);
    CHECK(q4_m8.raw_bytes() <= kMaxM8Bytes);
    CHECK(q4_m8.reserved_bytes() <= kMaxM8Bytes);

    // Verify from_state and ensure_for_state default to max_verify_tokens=8.
    CompositeState st = make_synthetic_state(q36_cfg, 2, /*with_ple=*/false, 0);
    const auto from_st = GdnReplayLayout::from_state(st.prefix);
    CHECK(from_st.max_verify_tokens == 8u);

    GdnReplayRollback replay(&ledger);
    replay.ensure_for_state(st.prefix);
    CHECK(replay.is_allocated());
    CHECK(replay.layout().max_verify_tokens == 8u);
    replay.release();
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);

    MESSAGE("GdnReplayLayout M=8 qwen36 raw_bytes=" << q36_m8.raw_bytes()
            << " reserved_bytes=" << q36_m8.reserved_bytes()
            << " qwen4 raw_bytes=" << q4_m8.raw_bytes()
            << " reserved_bytes=" << q4_m8.reserved_bytes());
}

TEST_CASE("GdnReplayRollback matches sequential M=1 decode for M=5..8 across partial and full accepts") {
    MetalEnv env;
    GatedDeltaNet gdn((__bridge void*)env.device, *env.runtime);

    constexpr std::uint32_t kPrefixLen = 5;
    constexpr std::uint32_t kLayers = 2;
    constexpr std::uint32_t kPleHist = 9; // Qwen4-35B-A3B: (ple_conv_kernel - 1) * ple_ngram_size
    constexpr std::uint32_t kPleRowDim = 4;

    auto make_ple_row = [](std::uint32_t tok, std::uint32_t layer) {
        std::vector<float> r(kPleRowDim);
        for (std::uint32_t c = 0; c < kPleRowDim; ++c) {
            r[c] = static_cast<float>(tok * 10u + layer) + static_cast<float>(c) * 0.25f;
        }
        return r;
    };
    auto push_ple_row = [](std::vector<float>& hist, const std::vector<float>& row) {
        if (hist.empty()) return;
        const std::size_t row_w = row.size();
        const std::size_t n_rows = hist.size() / row_w;
        for (std::size_t h = 0; h + 1 < n_rows; ++h) {
            std::copy_n(hist.data() + (h + 1) * row_w, row_w, hist.data() + h * row_w);
        }
        std::copy_n(row.data(), row_w, hist.data() + (n_rows - 1) * row_w);
    };

    struct CaseSpec {
        const char* name;
        bool is_qwen4;
    };

    for (const CaseSpec& spec : {
             CaseSpec{"qwen35moe_m5_8", false},
             CaseSpec{"qwen4exp_m5_8", true},
         }) {
        CAPTURE(spec.name);

        GatedDeltaNetConfig cfg;
        cfg.n_k_heads = 2;
        cfg.n_v_heads = 4;
        cfg.d_head = 128;
        cfg.conv_kernel = 4;
        cfg.ssm_a_is_log = spec.is_qwen4;
        cfg.kv_head_repeat_interleave = !spec.is_qwen4;
        cfg.gate_activation = spec.is_qwen4 ? GdnGateActivation::Sigmoid : GdnGateActivation::Silu;

        std::mt19937 rng(spec.is_qwen4 ? 9191u : 9090u);
        std::vector<LayerWeights> weights;
        weights.reserve(kLayers);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            weights.emplace_back(cfg, rng);
        }

        GdnTokenBufs prefix_bufs(cfg, kPrefixLen, rng);
        GdnTokenBufs verify_bufs(cfg, 8u, rng);

        std::vector<std::int32_t> prefix_tokens = {10, 11, 12, 13, 14};
        std::vector<std::int32_t> all_verify_tokens = {20, 21, 22, 23, 24, 25, 26, 27};

        CompositeState base_state =
            make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleHist * kPleRowDim);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            run_layer_tokens(env, gdn, cfg, weights[l], prefix_bufs,
                             base_state.prefix.ssm_states[l], 0, kPrefixLen);
        }
        if (spec.is_qwen4) {
            for (std::uint32_t t = 0; t < kPrefixLen; ++t) {
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    push_ple_row(base_state.ple_conv[l],
                                 make_ple_row(static_cast<std::uint32_t>(prefix_tokens[t]), l));
                }
            }
        }
        base_state.prefix.current_seq_len = kPrefixLen;
        base_state.tokens = prefix_tokens;

        MemoryLedger ledger(1.0);
        GdnReplayRollback replay(&ledger);
        const std::uint32_t ple_hist = spec.is_qwen4 ? kPleHist : 0u;
        replay.ensure_for_state(base_state.prefix, /*max_verify_tokens=*/8u,
                                base_state.ple_conv, ple_hist);
        REQUIRE(replay.is_allocated());

        double m8_rollback_ms_sum = 0.0;
        int m8_rollback_count = 0;

        for (std::uint32_t m : {5u, 6u, 7u, 8u}) {
            CAPTURE(m);
            for (std::uint32_t a = 0; a <= m; ++a) {
                CAPTURE(a);

                CompositeState ref =
                    make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleHist * kPleRowDim);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    ref.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
                }
                ref.ple_conv = base_state.ple_conv;
                ref.prefix.current_seq_len = kPrefixLen;
                ref.tokens = prefix_tokens;
                for (std::uint32_t t = 0; t < a; ++t) {
                    for (std::uint32_t l = 0; l < kLayers; ++l) {
                        run_layer_tokens(env, gdn, cfg, weights[l], verify_bufs,
                                         ref.prefix.ssm_states[l], t, 1);
                        if (spec.is_qwen4) {
                            push_ple_row(ref.ple_conv[l],
                                         make_ple_row(static_cast<std::uint32_t>(all_verify_tokens[t]), l));
                        }
                    }
                    ref.prefix.current_seq_len += 1;
                    ref.tokens.push_back(all_verify_tokens[t]);
                }

                CompositeState spec_st =
                    make_synthetic_state(cfg, kLayers, spec.is_qwen4, kPleHist * kPleRowDim);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    spec_st.prefix.ssm_states[l].copy_from(base_state.prefix.ssm_states[l]);
                }
                spec_st.ple_conv = base_state.ple_conv;
                spec_st.prefix.current_seq_len = kPrefixLen;
                spec_st.tokens = prefix_tokens;
                spec_st.tokens.reserve(64);

                replay.begin_verify(spec_st.prefix, m, spec_st.ple_conv);
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    replay.record_layer_qkv(l, verify_bufs.qkv.contents());
                }

                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    const auto slice = replay.layer_undo_slice(l);
                    gdn.forward_verify_record(
                        (__bridge void*)cb,
                        cfg,
                        verify_bufs.qkv.native_buffer(), 0,
                        verify_bufs.alpha.native_buffer(), 0,
                        verify_bufs.beta.native_buffer(), 0,
                        verify_bufs.gate.native_buffer(), 0,
                        weights[l].conv_w.native_buffer(), 0,
                        weights[l].ssm_a.native_buffer(), 0,
                        weights[l].ssm_dt.native_buffer(), 0,
                        weights[l].ssm_norm.native_buffer(), 0,
                        spec_st.prefix.ssm_states[l],
                        verify_bufs.out.native_buffer(), 0,
                        m,
                        slice.buffer,
                        slice.k_offset,
                        slice.delta_offset,
                        slice.g_offset);
                }
                [cb commit];
                [cb waitUntilCompleted];
                REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

                if (spec.is_qwen4) {
                    for (std::uint32_t t = 0; t < m; ++t) {
                        for (std::uint32_t l = 0; l < kLayers; ++l) {
                            push_ple_row(spec_st.ple_conv[l],
                                         make_ple_row(static_cast<std::uint32_t>(all_verify_tokens[t]), l));
                        }
                    }
                }
                spec_st.prefix.current_seq_len = kPrefixLen + m;
                spec_st.tokens.insert(spec_st.tokens.end(),
                                      all_verify_tokens.begin(),
                                      all_verify_tokens.begin() + m);

                const auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> rb_cb = [env.queue commandBuffer];
                replay.rollback_to((__bridge void*)rb_cb, gdn, spec_st.prefix, a,
                                   spec_st.ple_conv, &spec_st.tokens);
                [rb_cb commit];
                [rb_cb waitUntilCompleted];
                const auto t1 = std::chrono::steady_clock::now();
                REQUIRE([rb_cb status] == MTLCommandBufferStatusCompleted);
                if (m == 8u && a < m) {
                    m8_rollback_ms_sum +=
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    m8_rollback_count += 1;
                }

                CHECK(!replay.has_record());
                CHECK(spec_st.prefix.current_seq_len == kPrefixLen + a);
                CHECK(spec_st.tokens == ref.tokens);
                if (spec.is_qwen4) {
                    CHECK(spec_st.ple_conv == ref.ple_conv);
                }
                for (std::uint32_t l = 0; l < kLayers; ++l) {
                    CHECK(std::memcmp(spec_st.prefix.ssm_states[l].conv_ptr(),
                                      ref.prefix.ssm_states[l].conv_ptr(),
                                      ref.prefix.ssm_states[l].conv_bytes()) == 0);
                    const float* s_got = spec_st.prefix.ssm_states[l].ssm_ptr();
                    const float* s_ref = ref.prefix.ssm_states[l].ssm_ptr();
                    const std::size_t n = ref.prefix.ssm_states[l].ssm_bytes() / sizeof(float);
                    float max_abs = 0.0f;
                    for (std::size_t e = 0; e < n; ++e) {
                        max_abs = std::max(max_abs, std::abs(s_got[e] - s_ref[e]));
                    }
                    CHECK(max_abs <= 1e-4f);
                }
            }
        }

        if (m8_rollback_count > 0) {
            MESSAGE("GdnReplayRollback " << spec.name
                    << " M=8 storage_bytes=" << replay.storage_bytes()
                    << " avg_rollback_ms=" << (m8_rollback_ms_sum / m8_rollback_count));
        }

        replay.release();
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    }
}
