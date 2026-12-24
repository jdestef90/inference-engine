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
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
