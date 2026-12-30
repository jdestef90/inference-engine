#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

// Independent CPU FP32 causal/SWA GQA reference operating on F16-quantized Q/K/V
// (matching the F16 inter-layer activation boundary).
std::vector<float> cpu_attention_ref(const std::vector<float>& q_f32,
                                     const std::vector<float>& k_f32,
                                     const std::vector<float>& v_f32,
                                     const PagedAttentionConfig& cfg,
                                     std::uint32_t q_start_pos,
                                     std::uint32_t n_q_tokens,
                                     std::uint32_t kv_len) {
    const std::uint32_t gqa = cfg.n_q_heads / cfg.n_kv_heads;
    const float scale = (cfg.attn_scale == 0.0f)
                            ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head)))
                            : cfg.attn_scale;
    std::vector<float> out(static_cast<std::size_t>(n_q_tokens) * cfg.n_q_heads * cfg.d_head, 0.0f);

    for (std::uint32_t qi = 0; qi < n_q_tokens; ++qi) {
        const std::uint32_t q_pos = q_start_pos + qi;
        for (std::uint32_t qh = 0; qh < cfg.n_q_heads; ++qh) {
            const std::uint32_t kvh = qh / gqa;
            const float* q_ptr = &q_f32[(qi * cfg.n_q_heads + qh) * cfg.d_head];

            std::uint32_t k_begin = 0;
            if (cfg.window_size > 0 && q_pos + 1 > cfg.window_size) {
                k_begin = q_pos + 1 - cfg.window_size;
            }
            const std::uint32_t k_end = std::min(kv_len, q_pos + 1);

            float m = -std::numeric_limits<float>::infinity();
            std::vector<float> scores(k_end - k_begin, 0.0f);
            for (std::uint32_t kp = k_begin; kp < k_end; ++kp) {
                const float* k_ptr = &k_f32[(kp * cfg.n_kv_heads + kvh) * cfg.d_head];
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < cfg.d_head; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                const float s = dot * scale;
                scores[kp - k_begin] = s;
                m = std::max(m, s);
            }

            float l = 0.0f;
            for (float& s : scores) {
                s = std::exp(s - m);
                l += s;
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

            float* o_ptr = &out[(qi * cfg.n_q_heads + qh) * cfg.d_head];
            for (std::uint32_t kp = k_begin; kp < k_end; ++kp) {
                const float p = scores[kp - k_begin] * inv_l;
                const float* v_ptr = &v_f32[(kp * cfg.n_kv_heads + kvh) * cfg.d_head];
                for (std::uint32_t d = 0; d < cfg.d_head; ++d) {
                    o_ptr[d] += p * v_ptr[d];
                }
            }
        }
    }
    return out;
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

void run_paged_attention_case(MetalEnv& env,
                              const PagedAttentionConfig& cfg,
                              std::uint32_t kv_len,
                              std::uint32_t q_start_pos,
                              std::uint32_t n_q_tokens,
                              const std::vector<std::uint32_t>& page_table,
                              float max_abs_tol,
                              std::uint32_t seed) {
    PagedAttention pa((__bridge void*)env.device, *env.runtime);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> k_f32(static_cast<std::size_t>(kv_len) * cfg.n_kv_heads * cfg.d_head);
    std::vector<float> v_f32(static_cast<std::size_t>(kv_len) * cfg.n_kv_heads * cfg.d_head);
    std::vector<float> q_f32(static_cast<std::size_t>(n_q_tokens) * cfg.n_q_heads * cfg.d_head);
    for (float& x : k_f32) x = dist(rng);
    for (float& x : v_f32) x = dist(rng);
    for (float& x : q_f32) x = dist(rng);

    auto k_f16_vec = to_f16(k_f32);
    auto v_f16_vec = to_f16(v_f32);
    auto q_f16_vec = to_f16(q_f32);

    // Round-trip through F16 so CPU reference sees the exact same F16 inputs.
    auto k_ref_in = from_f16(k_f16_vec.data(), k_f16_vec.size());
    auto v_ref_in = from_f16(v_f16_vec.data(), v_f16_vec.size());
    auto q_ref_in = from_f16(q_f16_vec.data(), q_f16_vec.size());
    auto expected = cpu_attention_ref(q_ref_in, k_ref_in, v_ref_in, cfg, q_start_pos, n_q_tokens, kv_len);

    ZeroCopyBuffer k_in_buf(k_f16_vec.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer v_in_buf(v_f16_vec.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer q_in_buf(q_f16_vec.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer out_buf(q_f16_vec.size() * sizeof(std::uint16_t));
    std::memcpy(k_in_buf.contents(), k_f16_vec.data(), k_f16_vec.size() * sizeof(std::uint16_t));
    std::memcpy(v_in_buf.contents(), v_f16_vec.data(), v_f16_vec.size() * sizeof(std::uint16_t));
    std::memcpy(q_in_buf.contents(), q_f16_vec.data(), q_f16_vec.size() * sizeof(std::uint16_t));
    std::memset(out_buf.contents(), 0, out_buf.size());

    const std::uint32_t n_phys_pages =
        *std::max_element(page_table.begin(), page_table.end()) + 1;
    const std::size_t page_bytes = PagedAttention::kv_page_bytes(cfg);
    ZeroCopyBuffer k_pages_buf(n_phys_pages * page_bytes);
    ZeroCopyBuffer v_pages_buf(n_phys_pages * page_bytes);
    ZeroCopyBuffer pt_buf(page_table.size() * sizeof(std::uint32_t));
    std::memset(k_pages_buf.contents(), 0, k_pages_buf.size());
    std::memset(v_pages_buf.contents(), 0, v_pages_buf.size());
    std::memcpy(pt_buf.contents(), page_table.data(), page_table.size() * sizeof(std::uint32_t));

    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    pa.append_kv((__bridge void*)cb,
                 cfg,
                 k_in_buf.native_buffer(),
                 v_in_buf.native_buffer(),
                 k_pages_buf.native_buffer(),
                 v_pages_buf.native_buffer(),
                 pt_buf.native_buffer(),
                 0,
                 kv_len);
    pa.forward((__bridge void*)cb,
               cfg,
               q_in_buf.native_buffer(),
               k_pages_buf.native_buffer(),
               v_pages_buf.native_buffer(),
               pt_buf.native_buffer(),
               out_buf.native_buffer(),
               q_start_pos,
               n_q_tokens,
               kv_len);
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE([cb status] == MTLCommandBufferStatusCompleted);

    auto actual = from_f16(static_cast<const std::uint16_t*>(out_buf.contents()), expected.size());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        max_err = std::max(max_err, std::abs(actual[i] - expected[i]));
    }
    CHECK(max_err < max_abs_tol);
}

} // namespace

TEST_CASE("PagedAttention Q8_0 prefill across non-contiguous 256-token pages (16Q/4KV, d=256)") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 4;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    // 300 tokens -> 2 logical pages, mapped non-contiguously to physical pages 2 and 0.
    run_paged_attention_case(env, cfg, /*kv_len=*/300, /*q_start_pos=*/0, /*n_q_tokens=*/300, {2, 0}, 1.5e-2f, 42);
}

TEST_CASE("PagedAttention Q8_0 single-token decode (16Q/2KV, d=256)") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    // 521 tokens across 3 non-contiguous pages {3, 0, 1}, decode at pos 520.
    run_paged_attention_case(env, cfg, /*kv_len=*/521, /*q_start_pos=*/520, /*n_q_tokens=*/1, {3, 0, 1}, 1.5e-2f, 101);
}

TEST_CASE("PagedAttention Q8_0 d=512 prefill and decode (16Q/1KV)") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.d_head = 512;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    // Prefill 270 tokens across {1, 0}
    run_paged_attention_case(env, cfg, /*kv_len=*/270, /*q_start_pos=*/0, /*n_q_tokens=*/270, {1, 0}, 1.5e-2f, 202);
    // Decode 1 token at pos 269
    run_paged_attention_case(env, cfg, /*kv_len=*/270, /*q_start_pos=*/269, /*n_q_tokens=*/1, {1, 0}, 1.5e-2f, 203);
}

TEST_CASE("PagedAttention Q8_0 sliding-window attention (16Q/8KV, d=256, window=128)") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 8;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.window_size = 128;
    cfg.kv_type = KvQuantType::Q8_0;

    run_paged_attention_case(env, cfg, /*kv_len=*/300, /*q_start_pos=*/100, /*n_q_tokens=*/200, {1, 2}, 1.5e-2f, 303);
}

TEST_CASE("PagedAttention opt-in F16 KV diagnostic path (16Q/4KV d=256 & 16Q/1KV d=512)") {
    MetalEnv env;
    {
        PagedAttentionConfig cfg;
        cfg.n_q_heads = 16;
        cfg.n_kv_heads = 4;
        cfg.d_head = 256;
        cfg.page_tokens = 256;
        cfg.kv_type = KvQuantType::F16;
        run_paged_attention_case(env, cfg, /*kv_len=*/300, /*q_start_pos=*/0, /*n_q_tokens=*/300, {2, 0}, 2.0e-3f, 404);
    }
    {
        PagedAttentionConfig cfg;
        cfg.n_q_heads = 16;
        cfg.n_kv_heads = 1;
        cfg.d_head = 512;
        cfg.page_tokens = 256;
        cfg.kv_type = KvQuantType::F16;
        run_paged_attention_case(env, cfg, /*kv_len=*/270, /*q_start_pos=*/269, /*n_q_tokens=*/1, {1, 0}, 2.0e-3f, 405);
    }
}

TEST_CASE("PagedAttention F16/Q8_0 d=512 16Q/2KV prefill and decode (Gemma-4-26B-A4B global layers)") {
    MetalEnv env;
    for (KvQuantType qt : {KvQuantType::F16, KvQuantType::Q8_0}) {
        const float tol = (qt == KvQuantType::Q8_0) ? 1.5e-2f : 2.0e-3f;
        PagedAttentionConfig cfg;
        cfg.n_q_heads = 16;
        cfg.n_kv_heads = 2;
        cfg.d_head = 512;
        cfg.page_tokens = 256;
        cfg.kv_type = qt;
        run_paged_attention_case(env, cfg, /*kv_len=*/270, /*q_start_pos=*/0, /*n_q_tokens=*/270, {1, 0}, tol, 606);
        run_paged_attention_case(env, cfg, /*kv_len=*/270, /*q_start_pos=*/269, /*n_q_tokens=*/1, {1, 0}, tol, 607);
    }
}

TEST_CASE("PagedAttention small non-tile-multiple prefill and odd d_head=96 (Q8_0 and F16)") {
    MetalEnv env;
    for (KvQuantType qt : {KvQuantType::Q8_0, KvQuantType::F16}) {
        const float tol = (qt == KvQuantType::Q8_0) ? 1.5e-2f : 2.0e-3f;
        PagedAttentionConfig cfg;
        cfg.n_q_heads = 8;
        cfg.n_kv_heads = 2;
        cfg.d_head = 96;
        cfg.page_tokens = 64;
        cfg.window_size = 48;
        cfg.kv_type = qt;
        // 7 query tokens starting at pos 100 across 2 pages (non-contiguous {2, 0, 1}).
        run_paged_attention_case(env, cfg, /*kv_len=*/107, /*q_start_pos=*/100, /*n_q_tokens=*/7, {2, 0, 1}, tol, 505);
    }
}

TEST_CASE("PagedAttention Q8_0 decode split-K matches the single-pass kernel") {
    // Decode splits the KV range across threadgroups and merges the online
    // softmax partials; the result must track the single-pass kernel. The
    // tolerance matches the Q8_0 decode case above (F16 output rounding).
    MetalEnv env;
    PagedAttention pa((__bridge void*)env.device, *env.runtime);
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    const std::uint32_t kv_len = 1024;
    const std::uint32_t n_pages = (kv_len + 255) / 256;
    const std::size_t page_bytes = PagedAttention::kv_page_bytes(cfg);
    ZeroCopyBuffer k_pages(n_pages * page_bytes);
    ZeroCopyBuffer v_pages(n_pages * page_bytes);
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto h = [](float x) {
        __fp16 t = static_cast<__fp16>(x);
        std::uint16_t u;
        std::memcpy(&u, &t, 2);
        return u;
    };
    auto* kp = static_cast<std::uint16_t*>(k_pages.contents());
    auto* vp = static_cast<std::uint16_t*>(v_pages.contents());
    for (std::size_t i = 0; i < k_pages.size() / 2; ++i) kp[i] = h(dist(rng));
    for (std::size_t i = 0; i < v_pages.size() / 2; ++i) vp[i] = h(dist(rng));
    ZeroCopyBuffer pt(n_pages * sizeof(std::uint32_t));
    auto* ptp = static_cast<std::uint32_t*>(pt.contents());
    for (std::uint32_t i = 0; i < n_pages; ++i) ptp[i] = i;
    ZeroCopyBuffer q(16 * 256 * sizeof(std::uint16_t));
    auto* qp = static_cast<std::uint16_t*>(q.contents());
    for (std::size_t i = 0; i < 16 * 256; ++i) qp[i] = h(dist(rng));
    ZeroCopyBuffer out(16 * 256 * sizeof(std::uint16_t));
    ZeroCopyBuffer out_ref(16 * 256 * sizeof(std::uint16_t));

    for (const std::uint32_t n_splits : {2u, 4u, 8u, 16u}) {
        ZeroCopyBuffer partials(std::size_t(n_splits) * 16 * 258 * sizeof(float));
        auto run = [&](void* dst, std::uint32_t splits, void* part) {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            pa.forward_offset((__bridge void*)cb, cfg, q.native_buffer(), 0,
                              k_pages.native_buffer(), v_pages.native_buffer(),
                              pt.native_buffer(), dst, 0, kv_len - 1, 1, kv_len, false, part,
                              splits);
            [cb commit];
            [cb waitUntilCompleted];
        };
        run(out_ref.native_buffer(), 1, nullptr);
        run(out.native_buffer(), n_splits, partials.native_buffer());
        auto* a = static_cast<const std::uint16_t*>(out.contents());
        auto* r = static_cast<const std::uint16_t*>(out_ref.contents());
        float max_err = 0.0f;
        for (std::size_t i = 0; i < 16 * 256; ++i) {
            __fp16 ha, hr;
            std::memcpy(&ha, &a[i], 2);
            std::memcpy(&hr, &r[i], 2);
            max_err = std::max(max_err, std::abs(static_cast<float>(ha) - static_cast<float>(hr)));
        }
        CHECK(max_err < 1.5e-2f);
    }
}

TEST_CASE("PagedAttention recommended_decode_splits selects split-K only for eligible Q8_0 decode") {
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    // Default env (unset or > 1) enables split-K for eff_kv >= 64 (min(eff_kv / 32, 8)).
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 63u, false) == 1u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 64u, false) == 2u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 255u, false) == 7u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 256u, false) == 8u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 4608u, false) == 8u);
    // Multi-token (M <= 8) splits; M > 8, force_tiled, and F16 KV stay single-pass.
    CHECK(PagedAttention::recommended_decode_splits(cfg, 2u, 4608u, false) == 8u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 9u, 4608u, false) == 1u);
    CHECK(PagedAttention::recommended_decode_splits(cfg, 1u, 4608u, true) == 1u);
    PagedAttentionConfig f16_cfg = cfg;
    f16_cfg.kv_type = KvQuantType::F16;
    CHECK(PagedAttention::recommended_decode_splits(f16_cfg, 1u, 4608u, false) == 1u);
    // Sliding window smaller than threshold stays single-pass; medium/large windows split.
    PagedAttentionConfig small_swa = cfg;
    small_swa.window_size = 32;
    CHECK(PagedAttention::recommended_decode_splits(small_swa, 1u, 1024u, false) == 1u);
    PagedAttentionConfig med_swa = cfg;
    med_swa.window_size = 128;
    CHECK(PagedAttention::recommended_decode_splits(med_swa, 1u, 1024u, false) == 4u);
    PagedAttentionConfig large_swa = cfg;
    large_swa.window_size = 1024;
    CHECK(PagedAttention::recommended_decode_splits(large_swa, 1u, 1024u, false) == 8u);
}

TEST_CASE("PagedAttention forward_offset_split_auto matches single-pass across short, long, and heterogeneous layers") {
    MetalEnv env;
    PagedAttention pa((__bridge void*)env.device, *env.runtime);

    auto fill_q8_pages = [](ZeroCopyBuffer& buf, std::mt19937& rng) {
        std::uniform_real_distribution<float> scale_dist(0.01f, 0.05f);
        std::uniform_int_distribution<int> q_dist(-127, 127);
        auto* bytes = static_cast<std::uint8_t*>(buf.contents());
        const std::size_t n_blocks = buf.size() / 34u;
        for (std::size_t b = 0; b < n_blocks; ++b) {
            __fp16 s = static_cast<__fp16>(scale_dist(rng));
            std::memcpy(bytes + b * 34u, &s, 2u);
            for (std::size_t i = 0; i < 32u; ++i) {
                bytes[b * 34u + 2u + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q_dist(rng)));
            }
        }
    };

    auto check_case = [&](const PagedAttentionConfig& cfg, std::uint32_t kv_len, std::uint32_t seed) {
        const std::uint32_t n_pages = (kv_len + cfg.page_tokens - 1u) / cfg.page_tokens;
        const std::size_t page_bytes = PagedAttention::kv_page_bytes(cfg);
        ZeroCopyBuffer k_pages(n_pages * page_bytes);
        ZeroCopyBuffer v_pages(n_pages * page_bytes);
        std::mt19937 rng(seed);
        fill_q8_pages(k_pages, rng);
        fill_q8_pages(v_pages, rng);
        ZeroCopyBuffer pt(n_pages * sizeof(std::uint32_t));
        auto* ptp = static_cast<std::uint32_t*>(pt.contents());
        for (std::uint32_t i = 0; i < n_pages; ++i) ptp[i] = i;

        std::normal_distribution<float> q_dist(0.0f, 0.5f);
        const std::size_t q_elems = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
        ZeroCopyBuffer q(q_elems * sizeof(std::uint16_t));
        auto* qp = static_cast<std::uint16_t*>(q.contents());
        for (std::size_t i = 0; i < q_elems; ++i) {
            __fp16 h = static_cast<__fp16>(q_dist(rng));
            std::memcpy(&qp[i], &h, 2u);
        }

        ZeroCopyBuffer out_ref(q_elems * sizeof(std::uint16_t));
        ZeroCopyBuffer out_auto(q_elems * sizeof(std::uint16_t));

        {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            pa.forward_offset((__bridge void*)cb, cfg, q.native_buffer(), 0,
                              k_pages.native_buffer(), v_pages.native_buffer(),
                              pt.native_buffer(), out_ref.native_buffer(), 0,
                              kv_len - 1u, 1u, kv_len, false, nullptr, 1u);
            [cb commit];
            [cb waitUntilCompleted];
        }
        {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            pa.forward_offset_split_auto((__bridge void*)cb, cfg, q.native_buffer(), 0,
                                         k_pages.native_buffer(), v_pages.native_buffer(),
                                         pt.native_buffer(), out_auto.native_buffer(), 0,
                                         kv_len - 1u, 1u, kv_len, false);
            [cb commit];
            [cb waitUntilCompleted];
        }

        auto* a = static_cast<const std::uint16_t*>(out_auto.contents());
        auto* r = static_cast<const std::uint16_t*>(out_ref.contents());
        float max_err = 0.0f;
        for (std::size_t i = 0; i < q_elems; ++i) {
            __fp16 ha, hr;
            std::memcpy(&ha, &a[i], 2u);
            std::memcpy(&hr, &r[i], 2u);
            max_err = std::max(max_err, std::abs(static_cast<float>(ha) - static_cast<float>(hr)));
        }
        CHECK(max_err < 1.5e-2f);
    };

    // Short context (stays single-pass).
    PagedAttentionConfig qwen_cfg{16, 2, 256, 256, 0, 0.0f, KvQuantType::Q8_0, 0};
    check_case(qwen_cfg, 128u, 11u);
    // Long contexts matching acceptance bars (2K and 4.6K).
    check_case(qwen_cfg, 2048u, 13u);
    check_case(qwen_cfg, 4608u, 17u);
    // Heterogeneous Gemma4-like layers sharing the same PagedAttention instance:
    // SWA d_head=256 followed by global d_head=512 (triggers lazy buffer growth).
    PagedAttentionConfig swa_cfg{16, 2, 256, 256, 1024, 1.0f, KvQuantType::Q8_0, 0};
    PagedAttentionConfig global_cfg{16, 2, 512, 256, 0, 1.0f, KvQuantType::Q8_0, 0};
    check_case(swa_cfg, 2048u, 19u);
    check_case(global_cfg, 2048u, 23u);
}

TEST_CASE("PagedAttention multi-token Q8_0 KV reuse and split-K match M=1 sequential (#344)") {
    MetalEnv env;
    PagedAttention pa((__bridge void*)env.device, *env.runtime);

    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 2;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.kv_type = KvQuantType::Q8_0;

    constexpr std::uint32_t kv_len = 512;
    const std::uint32_t n_pages = (kv_len + cfg.page_tokens - 1u) / cfg.page_tokens;
    const std::size_t page_bytes = PagedAttention::kv_page_bytes(cfg);
    ZeroCopyBuffer k_pages(n_pages * page_bytes);
    ZeroCopyBuffer v_pages(n_pages * page_bytes);
    std::mt19937 rng(322u);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.05f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    auto fill_q8 = [&](ZeroCopyBuffer& buf) {
        auto* bytes = static_cast<std::uint8_t*>(buf.contents());
        for (std::size_t b = 0; b < buf.size() / 34u; ++b) {
            __fp16 s = static_cast<__fp16>(scale_dist(rng));
            std::memcpy(bytes + b * 34u, &s, 2u);
            for (std::size_t i = 0; i < 32u; ++i) {
                bytes[b * 34u + 2u + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q_dist(rng)));
            }
        }
    };
    fill_q8(k_pages);
    fill_q8(v_pages);

    ZeroCopyBuffer pt(n_pages * sizeof(std::uint32_t));
    auto* ptp = static_cast<std::uint32_t*>(pt.contents());
    for (std::uint32_t i = 0; i < n_pages; ++i) ptp[i] = i;

    std::normal_distribution<float> qf_dist(0.0f, 0.5f);
    const std::size_t q_max_elems = 8u * cfg.n_q_heads * cfg.d_head;
    ZeroCopyBuffer q(q_max_elems * sizeof(std::uint16_t));
    auto* qp = static_cast<std::uint16_t*>(q.contents());
    for (std::size_t i = 0; i < q_max_elems; ++i) {
        __fp16 h = static_cast<__fp16>(qf_dist(rng));
        std::memcpy(&qp[i], &h, 2u);
    }
    ZeroCopyBuffer out_ref(q_max_elems * sizeof(std::uint16_t));
    ZeroCopyBuffer out_multi(q_max_elems * sizeof(std::uint16_t));
    ZeroCopyBuffer out_split(q_max_elems * sizeof(std::uint16_t));
    ZeroCopyBuffer partials(8u * 8u * cfg.n_q_heads * (cfg.d_head + 2u) * sizeof(float));

    auto cosine_f16 = [](const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            __fp16 ha, hb;
            std::memcpy(&ha, &a[i], 2);
            std::memcpy(&hb, &b[i], 2);
            const double va = static_cast<double>(ha);
            const double vb = static_cast<double>(hb);
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    };

    for (const std::uint32_t win : {0u, 128u}) {
        PagedAttentionConfig wcfg = cfg;
        wcfg.window_size = win;
        CAPTURE(win);
        for (const std::uint32_t m : {2u, 4u, 5u, 6u, 8u}) {
            CAPTURE(m);
            const std::uint32_t expected_splits = (win == 0u) ? 8u : 4u;
            CHECK(PagedAttention::recommended_decode_splits(wcfg, m, kv_len, false) == expected_splits);
            const std::size_t row_elems = std::size_t(wcfg.n_q_heads) * wcfg.d_head;
            const std::size_t row_bytes = row_elems * sizeof(std::uint16_t);
            const std::size_t out_elems = std::size_t(m) * row_elems;
            const std::size_t out_bytes = out_elems * sizeof(std::uint16_t);
            std::memset(out_ref.contents(), 0, out_bytes);
            std::memset(out_multi.contents(), 0, out_bytes);
            std::memset(out_split.contents(), 0, out_bytes);
            std::memset(partials.contents(), 0xAA, partials.size());

            // Sequential M=1 reference.
            for (std::uint32_t t = 0; t < m; ++t) {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                pa.forward_offset((__bridge void*)cb, wcfg,
                                  q.native_buffer(), std::size_t(t) * row_bytes,
                                  k_pages.native_buffer(), v_pages.native_buffer(),
                                  pt.native_buffer(), out_ref.native_buffer(),
                                  std::size_t(t) * row_bytes,
                                  kv_len - m + t, 1u, kv_len,
                                  /*force_tiled=*/false, nullptr, 1u);
                [cb commit];
                [cb waitUntilCompleted];
            }

            auto run = [&](void* dst, std::uint32_t splits, void* part) {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                pa.forward_offset((__bridge void*)cb, wcfg, q.native_buffer(), 0,
                                  k_pages.native_buffer(), v_pages.native_buffer(),
                                  pt.native_buffer(), dst, 0, kv_len - m, m, kv_len,
                                  /*force_tiled=*/false, part, splits);
                [cb commit];
                [cb waitUntilCompleted];
            };
            run(out_multi.native_buffer(), 1u, nullptr);
            run(out_split.native_buffer(), 8u, partials.native_buffer());
            CHECK(cosine_f16(static_cast<const std::uint16_t*>(out_ref.contents()),
                             static_cast<const std::uint16_t*>(out_multi.contents()),
                             out_elems) >= 0.9999);
            CHECK(cosine_f16(static_cast<const std::uint16_t*>(out_ref.contents()),
                             static_cast<const std::uint16_t*>(out_split.contents()),
                             out_elems) >= 0.9999);
        }
    }
}

TEST_CASE("PagedAttention Q4_0 KV pages: footprint, multi-Q, and split-K parity (#346)") {
    MetalEnv env;
    PagedAttention pa((__bridge void*)env.device, *env.runtime);

    PagedAttentionConfig q8_cfg;
    q8_cfg.n_q_heads = 8;
    q8_cfg.n_kv_heads = 2;
    q8_cfg.d_head = 128;
    q8_cfg.page_tokens = 256;
    q8_cfg.kv_type = KvQuantType::Q8_0;

    PagedAttentionConfig q4_cfg = q8_cfg;
    q4_cfg.kv_type = KvQuantType::Q4_0;

    const std::size_t q8_bytes = PagedAttention::kv_page_bytes(q8_cfg);
    const std::size_t q4_bytes = PagedAttention::kv_page_bytes(q4_cfg);
    CHECK(q4_bytes * 34u == q8_bytes * 18u); // exact 47.06% reduction

    const std::uint32_t kv_len = 320;
    const std::uint32_t n_pages = 2;
    std::mt19937 rng(34601u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const std::size_t kv_elems = static_cast<std::size_t>(kv_len) * q4_cfg.n_kv_heads * q4_cfg.d_head;
    ZeroCopyBuffer k_in(kv_elems * 2u), v_in(kv_elems * 2u);
    auto* kh = static_cast<__fp16*>(k_in.contents());
    auto* vh = static_cast<__fp16*>(v_in.contents());
    for (std::size_t i = 0; i < kv_elems; ++i) {
        kh[i] = static_cast<__fp16>(nd(rng));
        vh[i] = static_cast<__fp16>(nd(rng));
    }

    ZeroCopyBuffer k_pages_q4(n_pages * q4_bytes), v_pages_q4(n_pages * q4_bytes);
    ZeroCopyBuffer k_pages_f16(n_pages * PagedAttention::kv_page_bytes(
        PagedAttentionConfig{8, 2, 128, 256, 0, 0.0f, KvQuantType::F16}));
    ZeroCopyBuffer v_pages_f16(k_pages_f16.size());
    ZeroCopyBuffer pt(n_pages * sizeof(std::uint32_t));
    static_cast<std::uint32_t*>(pt.contents())[0] = 1u;
    static_cast<std::uint32_t*>(pt.contents())[1] = 0u;

    PagedAttentionConfig f16_cfg = q4_cfg;
    f16_cfg.kv_type = KvQuantType::F16;

    {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        pa.append_kv((__bridge void*)cb, q4_cfg, k_in.native_buffer(), v_in.native_buffer(),
                     k_pages_q4.native_buffer(), v_pages_q4.native_buffer(),
                     pt.native_buffer(), 0u, kv_len);
        pa.append_kv((__bridge void*)cb, f16_cfg, k_in.native_buffer(), v_in.native_buffer(),
                     k_pages_f16.native_buffer(), v_pages_f16.native_buffer(),
                     pt.native_buffer(), 0u, kv_len);
        [cb commit];
        [cb waitUntilCompleted];
    }

    auto cosine_f16 = [](const std::uint16_t* a, const std::uint16_t* b, std::size_t n) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            __fp16 ha, hb;
            std::memcpy(&ha, &a[i], 2);
            std::memcpy(&hb, &b[i], 2);
            const double fa = static_cast<double>(ha);
            const double fb = static_cast<double>(hb);
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };

    for (std::uint32_t m : {1u, 4u, 8u}) {
        const std::size_t q_elems = static_cast<std::size_t>(m) * q4_cfg.n_q_heads * q4_cfg.d_head;
        ZeroCopyBuffer q(q_elems * 2u), out_f16(q_elems * 2u), out_q4(q_elems * 2u), out_split(q_elems * 2u);
        auto* qh = static_cast<__fp16*>(q.contents());
        for (std::size_t i = 0; i < q_elems; ++i) qh[i] = static_cast<__fp16>(nd(rng));
        ZeroCopyBuffer partials(static_cast<std::size_t>(m) * 8u * q4_cfg.n_q_heads * (q4_cfg.d_head + 2u) * sizeof(float));

        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        pa.forward_offset((__bridge void*)cb, f16_cfg, q.native_buffer(), 0,
                          k_pages_f16.native_buffer(), v_pages_f16.native_buffer(),
                          pt.native_buffer(), out_f16.native_buffer(), 0, kv_len - m, m, kv_len);
        pa.forward_offset((__bridge void*)cb, q4_cfg, q.native_buffer(), 0,
                          k_pages_q4.native_buffer(), v_pages_q4.native_buffer(),
                          pt.native_buffer(), out_q4.native_buffer(), 0, kv_len - m, m, kv_len);
        pa.forward_offset((__bridge void*)cb, q4_cfg, q.native_buffer(), 0,
                          k_pages_q4.native_buffer(), v_pages_q4.native_buffer(),
                          pt.native_buffer(), out_split.native_buffer(), 0, kv_len - m, m, kv_len,
                          false, partials.native_buffer(), 8u);
        [cb commit];
        [cb waitUntilCompleted];

        const double cos_vs_f16 = cosine_f16(static_cast<const std::uint16_t*>(out_f16.contents()),
                                             static_cast<const std::uint16_t*>(out_q4.contents()), q_elems);
        const double cos_split = cosine_f16(static_cast<const std::uint16_t*>(out_q4.contents()),
                                            static_cast<const std::uint16_t*>(out_split.contents()), q_elems);
        INFO("M=" << m << " cos_vs_f16=" << cos_vs_f16 << " cos_split=" << cos_split);
        CHECK(cos_vs_f16 >= 0.98);
        CHECK(cos_split >= 0.9999);
    }
}




