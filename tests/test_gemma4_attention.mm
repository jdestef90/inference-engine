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

// Reference for one query position with Gemma4 semantics (attn_scale from cfg,
// SWA window = last `window_size` keys including self).
std::vector<float> ref_one_query(const std::vector<float>& q,
                                 const std::vector<float>& k_all,
                                 const std::vector<float>& v_all,
                                 const PagedAttentionConfig& cfg,
                                 std::uint32_t q_pos) {
    const std::uint32_t gqa = cfg.n_q_heads / cfg.n_kv_heads;
    std::vector<float> out(static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head, 0.0f);
    std::uint32_t k_begin = 0;
    if (cfg.window_size > 0 && q_pos + 1 > cfg.window_size) {
        k_begin = q_pos + 1 - cfg.window_size;
    }
    const std::uint32_t k_end = q_pos + 1;
    for (std::uint32_t qh = 0; qh < cfg.n_q_heads; ++qh) {
        const std::uint32_t kvh = qh / gqa;
        const float* qp = &q[qh * cfg.d_head];
        float m = -std::numeric_limits<float>::infinity();
        std::vector<float> scores(k_end - k_begin, 0.0f);
        for (std::uint32_t kp = k_begin; kp < k_end; ++kp) {
            const float* kptr = &k_all[(static_cast<std::size_t>(kp) * cfg.n_kv_heads + kvh) * cfg.d_head];
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < cfg.d_head; ++d) dot += qp[d] * kptr[d];
            scores[kp - k_begin] = dot * cfg.attn_scale;
            m = std::max(m, scores[kp - k_begin]);
        }
        float l = 0.0f;
        for (float& s : scores) {
            s = std::exp(s - m);
            l += s;
        }
        float* op = &out[qh * cfg.d_head];
        for (std::uint32_t kp = k_begin; kp < k_end; ++kp) {
            const float w = scores[kp - k_begin] / l;
            const float* vptr = &v_all[(static_cast<std::size_t>(kp) * cfg.n_kv_heads + kvh) * cfg.d_head];
            for (std::uint32_t d = 0; d < cfg.d_head; ++d) op[d] += w * vptr[d];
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
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        runtime = std::make_unique<ShaderRuntime>((__bridge void*)device, std::move(opts));
    }
};

void run_case(MetalEnv& env, const PagedAttentionConfig& cfg, std::uint32_t n_tokens,
              std::uint32_t q_pos, double tol) {
    const std::uint32_t page_tokens = cfg.page_tokens;
    const std::uint32_t n_pages = (n_tokens + page_tokens - 1) / page_tokens;
    std::mt19937 rng(4242 + q_pos);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> k_all(static_cast<std::size_t>(n_tokens) * cfg.n_kv_heads * cfg.d_head);
    std::vector<float> v_all(k_all.size());
    std::vector<float> q_all(static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);
    for (auto& x : q_all) x = dist(rng);
    // Round through F16 like the kernel inputs.
    k_all = from_f16(to_f16(k_all).data(), k_all.size());
    v_all = from_f16(to_f16(v_all).data(), v_all.size());
    q_all = from_f16(to_f16(q_all).data(), q_all.size());

    const std::size_t page_bytes = cfg.page_stride_bytes > 0
                                       ? cfg.page_stride_bytes
                                       : PagedAttention::kv_page_bytes(cfg);
    ZeroCopyBuffer k_pages(n_pages * page_bytes), v_pages(n_pages * page_bytes);
    ZeroCopyBuffer page_table(n_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(page_table.contents());
    for (std::uint32_t i = 0; i < n_pages; ++i) pt[i] = (i * 7 + 3) % n_pages; // non-contiguous
    // Ensure a permutation (distinct physical pages).
    for (std::uint32_t i = 0; i < n_pages; ++i) pt[i] = n_pages - 1 - i;

    ZeroCopyBuffer k_in(k_all.size() * 2), v_in(v_all.size() * 2), q_buf(q_all.size() * 2);
    std::memcpy(k_in.contents(), to_f16(k_all).data(), k_all.size() * 2);
    std::memcpy(v_in.contents(), to_f16(v_all).data(), v_all.size() * 2);
    std::memcpy(q_buf.contents(), to_f16(q_all).data(), q_all.size() * 2);
    ZeroCopyBuffer out_buf(q_all.size() * 2);

    PagedAttention attn((__bridge void*)env.device, *env.runtime);
    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    attn.append_kv((__bridge void*)cb, cfg, k_in.native_buffer(), v_in.native_buffer(),
                   k_pages.native_buffer(), v_pages.native_buffer(),
                   page_table.native_buffer(), 0, n_tokens);
    attn.forward((__bridge void*)cb, cfg, q_buf.native_buffer(), k_pages.native_buffer(),
                 v_pages.native_buffer(), page_table.native_buffer(),
                 out_buf.native_buffer(), q_pos, 1, q_pos + 1);
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(([cb status] == MTLCommandBufferStatusCompleted));

    const std::vector<float> got = from_f16(
        reinterpret_cast<const std::uint16_t*>(out_buf.contents()), q_all.size());
    const std::vector<float> want = ref_one_query(q_all, k_all, v_all, cfg, q_pos);
    double max_err = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::abs(got[i] - want[i])));
    }
    CHECK(max_err < tol);
}

void run_prefill_case(MetalEnv& env, const PagedAttentionConfig& cfg, std::uint32_t kv_len,
                      std::uint32_t q_start_pos, std::uint32_t n_q_tokens, double tol) {
    const std::uint32_t page_tokens = cfg.page_tokens;
    const std::uint32_t n_pages = (kv_len + page_tokens - 1) / page_tokens;
    std::mt19937 rng(5151 + q_start_pos + n_q_tokens);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> k_all(static_cast<std::size_t>(kv_len) * cfg.n_kv_heads * cfg.d_head);
    std::vector<float> v_all(k_all.size());
    std::vector<float> q_all(static_cast<std::size_t>(n_q_tokens) * cfg.n_q_heads * cfg.d_head);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);
    for (auto& x : q_all) x = dist(rng);
    k_all = from_f16(to_f16(k_all).data(), k_all.size());
    v_all = from_f16(to_f16(v_all).data(), v_all.size());
    q_all = from_f16(to_f16(q_all).data(), q_all.size());

    const std::size_t page_bytes = cfg.page_stride_bytes > 0
                                       ? cfg.page_stride_bytes
                                       : PagedAttention::kv_page_bytes(cfg);
    ZeroCopyBuffer k_pages(n_pages * page_bytes), v_pages(n_pages * page_bytes);
    ZeroCopyBuffer page_table(n_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(page_table.contents());
    for (std::uint32_t i = 0; i < n_pages; ++i) pt[i] = n_pages - 1 - i;

    ZeroCopyBuffer k_in(k_all.size() * 2), v_in(v_all.size() * 2), q_buf(q_all.size() * 2);
    std::memcpy(k_in.contents(), to_f16(k_all).data(), k_all.size() * 2);
    std::memcpy(v_in.contents(), to_f16(v_all).data(), v_all.size() * 2);
    std::memcpy(q_buf.contents(), to_f16(q_all).data(), q_all.size() * 2);
    ZeroCopyBuffer out_buf(q_all.size() * 2);

    PagedAttention attn((__bridge void*)env.device, *env.runtime);
    id<MTLCommandBuffer> cb = [env.queue commandBuffer];
    attn.append_kv((__bridge void*)cb, cfg, k_in.native_buffer(), v_in.native_buffer(),
                   k_pages.native_buffer(), v_pages.native_buffer(),
                   page_table.native_buffer(), 0, kv_len);
    attn.forward((__bridge void*)cb, cfg, q_buf.native_buffer(), k_pages.native_buffer(),
                 v_pages.native_buffer(), page_table.native_buffer(),
                 out_buf.native_buffer(), q_start_pos, n_q_tokens, kv_len);
    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(([cb status] == MTLCommandBufferStatusCompleted));

    const std::vector<float> got = from_f16(
        reinterpret_cast<const std::uint16_t*>(out_buf.contents()), q_all.size());
    double max_err = 0.0;
    const std::size_t q_row_elems = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
    for (std::uint32_t qi = 0; qi < n_q_tokens; ++qi) {
        std::vector<float> q_slice(q_all.begin() + qi * q_row_elems,
                                   q_all.begin() + (qi + 1) * q_row_elems);
        const std::vector<float> want = ref_one_query(q_slice, k_all, v_all, cfg, q_start_pos + qi);
        for (std::size_t i = 0; i < q_row_elems; ++i) {
            max_err = std::max(max_err, static_cast<double>(std::abs(got[qi * q_row_elems + i] - want[i])));
        }
    }
    CHECK(max_err < tol);
}

} // namespace

TEST_CASE("Gemma4 SWA-1024 paged FlashAttention wraps the window beyond 1024 tokens") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 8;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.window_size = 1024;
    cfg.attn_scale = 1.0f;
    cfg.kv_type = KvQuantType::Q8_0;
    // Query just past the window edge, and deep past it (multiple pages in).
    run_case(env, cfg, 1200, 1100, 0.02);
    run_case(env, cfg, 1600, 1599, 0.02);
    // Before the window fills, behavior is plain causal.
    run_case(env, cfg, 300, 299, 0.02);
}

TEST_CASE("Gemma4 global attention d=512 1KV with padded uniform page stride") {
    MetalEnv env;
    PagedAttentionConfig swa;
    swa.n_q_heads = 16;
    swa.n_kv_heads = 8;
    swa.d_head = 256;
    swa.page_tokens = 256;
    swa.window_size = 1024;
    swa.attn_scale = 1.0f;
    swa.kv_type = KvQuantType::Q8_0;
    const std::size_t uniform_stride = PagedAttention::kv_page_bytes(swa);

    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.d_head = 512;
    cfg.page_tokens = 256;
    cfg.window_size = 0;
    cfg.attn_scale = 1.0f;
    cfg.kv_type = KvQuantType::Q8_0;
    cfg.page_stride_bytes = static_cast<std::uint32_t>(uniform_stride);
    run_case(env, cfg, 600, 599, 0.02);
}

TEST_CASE("Gemma4 SWA F16 KV toggle matches reference tightly") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 8;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.window_size = 1024;
    cfg.attn_scale = 1.0f;
    cfg.kv_type = KvQuantType::F16;
    run_case(env, cfg, 1300, 1299, 0.002);
}

TEST_CASE("Gemma4 SWA-1024 prefill (Q8_0 and F16) wraps window across pages with non-zero q_start_pos") {
    MetalEnv env;
    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 8;
    cfg.d_head = 256;
    cfg.page_tokens = 256;
    cfg.window_size = 1024;
    cfg.attn_scale = 1.0f;
    cfg.kv_type = KvQuantType::Q8_0;
    // Prefill 96 tokens starting at pos 1050 (spans window edge & multiple pages).
    run_prefill_case(env, cfg, /*kv_len=*/1146, /*q_start_pos=*/1050, /*n_q_tokens=*/96, 0.02);

    cfg.kv_type = KvQuantType::F16;
    run_prefill_case(env, cfg, /*kv_len=*/1146, /*q_start_pos=*/1050, /*n_q_tokens=*/96, 0.002);
}

TEST_CASE("Gemma4 global d=512 1KV prefill with padded uniform page stride (Q8_0 and F16)") {
    MetalEnv env;
    PagedAttentionConfig swa;
    swa.n_q_heads = 16;
    swa.n_kv_heads = 8;
    swa.d_head = 256;
    swa.page_tokens = 256;
    swa.window_size = 1024;
    swa.attn_scale = 1.0f;
    swa.kv_type = KvQuantType::Q8_0;
    const std::size_t uniform_q8 = PagedAttention::kv_page_bytes(swa);

    PagedAttentionConfig cfg;
    cfg.n_q_heads = 16;
    cfg.n_kv_heads = 1;
    cfg.d_head = 512;
    cfg.page_tokens = 256;
    cfg.window_size = 0;
    cfg.attn_scale = 1.0f;
    cfg.kv_type = KvQuantType::Q8_0;
    cfg.page_stride_bytes = static_cast<std::uint32_t>(uniform_q8);
    run_prefill_case(env, cfg, /*kv_len=*/300, /*q_start_pos=*/0, /*n_q_tokens=*/300, 0.02);

    swa.kv_type = KvQuantType::F16;
    cfg.kv_type = KvQuantType::F16;
    cfg.page_stride_bytes = static_cast<std::uint32_t>(PagedAttention::kv_page_bytes(swa));
    run_prefill_case(env, cfg, /*kv_len=*/300, /*q_start_pos=*/50, /*n_q_tokens=*/250, 0.002);
}
