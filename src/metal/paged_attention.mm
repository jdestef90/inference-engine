#import <Metal/Metal.h>

#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct alignas(16) FaParams {
    std::uint32_t n_q_heads;
    std::uint32_t n_kv_heads;
    std::uint32_t d_head;
    std::uint32_t page_tokens;
    std::uint32_t window_size;
    std::uint32_t q_start_pos;
    std::uint32_t n_q_tokens;
    std::uint32_t kv_len;
    std::uint32_t page_stride_override;
    float attn_scale;
    std::uint32_t n_splits;
};

struct alignas(16) CombineParams {
    std::uint32_t n_q_heads;
    std::uint32_t d_head;
    std::uint32_t n_splits;
};

void validate_config(const PagedAttentionConfig& cfg) {
    if (cfg.n_kv_heads == 0 || cfg.n_q_heads == 0 || (cfg.n_q_heads % cfg.n_kv_heads) != 0) {
        throw std::invalid_argument("PagedAttention: n_q_heads must be a positive multiple of n_kv_heads");
    }
    if (cfg.d_head == 0 || (cfg.d_head % 32) != 0 || cfg.d_head > 512) {
        throw std::invalid_argument("PagedAttention: d_head must be a positive multiple of 32 <= 512");
    }
    if (cfg.page_tokens == 0) {
        throw std::invalid_argument("PagedAttention: page_tokens must be > 0");
    }
}

FaParams make_params(const PagedAttentionConfig& cfg,
                     std::uint32_t q_start_pos,
                     std::uint32_t n_q_tokens,
                     std::uint32_t kv_len,
                     std::uint32_t n_splits = 1) {
    float scale = cfg.attn_scale;
    if (scale == 0.0f) {
        scale = 1.0f / std::sqrt(static_cast<float>(cfg.d_head));
    }
    std::uint32_t stride_override = 0;
    if (cfg.page_stride_bytes > 0) {
        // Kernel index units: bytes for Q8_0/Q4_0 (uchar), elements for F16.
        stride_override = (cfg.kv_type == KvQuantType::Q8_0 || cfg.kv_type == KvQuantType::Q4_0)
                              ? cfg.page_stride_bytes
                              : cfg.page_stride_bytes / 2u;
    }
    return FaParams{
        cfg.n_q_heads,
        cfg.n_kv_heads,
        cfg.d_head,
        cfg.page_tokens,
        cfg.window_size,
        q_start_pos,
        n_q_tokens,
        kv_len,
        stride_override,
        scale,
        n_splits,
    };
}

} // namespace

struct PagedAttention::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> append_q8_0 = nil;
    id<MTLComputePipelineState> append_q4_0 = nil;
    id<MTLComputePipelineState> append_f16 = nil;
    id<MTLComputePipelineState> fwd_q8_0 = nil;
    id<MTLComputePipelineState> fwd_q8_0_multi_q = nil;
    id<MTLComputePipelineState> fwd_q4_0 = nil;
    id<MTLComputePipelineState> fwd_q4_0_multi_q = nil;
    id<MTLComputePipelineState> fwd_f16 = nil;
    id<MTLComputePipelineState> combine_q8_0 = nil;
    id<MTLComputePipelineState> prefill_q8_0 = nil;
    id<MTLComputePipelineState> prefill_f16 = nil;
    id<MTLBuffer> split_partials = nil;
    std::size_t split_partials_bytes = 0;
};

PagedAttention::PagedAttention(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("PagedAttention: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->append_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_append_kv_q8_0");
    impl_->append_q4_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_append_kv_q4_0");
    impl_->append_f16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_append_kv_f16");
    impl_->fwd_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_paged_q8_0");
    impl_->fwd_q8_0_multi_q = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_paged_q8_0_multi_q");
    impl_->fwd_q4_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_paged_q4_0");
    impl_->fwd_q4_0_multi_q = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_paged_q4_0_multi_q");
    impl_->fwd_f16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_paged_f16");
    impl_->combine_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_combine_q8_0");
    impl_->prefill_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_prefill_q8_0");
    impl_->prefill_f16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("fa_prefill_f16");
}

PagedAttention::~PagedAttention() = default;

std::size_t PagedAttention::kv_page_bytes(const PagedAttentionConfig& cfg) {
    validate_config(cfg);
    if (cfg.kv_type == KvQuantType::Q8_0) {
        const std::size_t n_blocks = cfg.d_head / 32;
        return static_cast<std::size_t>(cfg.n_kv_heads) * cfg.page_tokens * n_blocks * 34;
    }
    if (cfg.kv_type == KvQuantType::Q4_0) {
        const std::size_t n_blocks = cfg.d_head / 32;
        return static_cast<std::size_t>(cfg.n_kv_heads) * cfg.page_tokens * n_blocks * 18;
    }
    return static_cast<std::size_t>(cfg.n_kv_heads) * cfg.page_tokens * cfg.d_head * sizeof(std::uint16_t);
}

void PagedAttention::append_kv(void* cmd_buf,
                               const PagedAttentionConfig& cfg,
                               void* k_in_f16,
                               void* v_in_f16,
                               void* k_pages_buf,
                               void* v_pages_buf,
                               void* page_table_buf,
                               std::uint32_t start_pos,
                               std::uint32_t n_tokens) {
    append_kv_offset(cmd_buf, cfg, k_in_f16, 0, v_in_f16, 0,
                     k_pages_buf, v_pages_buf, page_table_buf, start_pos, n_tokens);
}

void PagedAttention::append_kv_offset(void* cmd_buf,
                                      const PagedAttentionConfig& cfg,
                                      void* k_in_f16, std::size_t k_in_offset,
                                      void* v_in_f16, std::size_t v_in_offset,
                                      void* k_pages_buf,
                                      void* v_pages_buf,
                                      void* page_table_buf,
                                      std::uint32_t start_pos,
                                      std::uint32_t n_tokens) {
    if (n_tokens == 0) {
        return;
    }
    validate_config(cfg);
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    id<MTLComputePipelineState> pso = nil;
    if (cfg.kv_type == KvQuantType::Q8_0) {
        pso = impl_->append_q8_0;
    } else if (cfg.kv_type == KvQuantType::Q4_0) {
        pso = impl_->append_q4_0;
    } else {
        pso = impl_->append_f16;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_in_f16 offset:k_in_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_in_f16 offset:v_in_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_pages_buf offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_pages_buf offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)page_table_buf offset:0 atIndex:4];
    FaParams params = make_params(cfg, start_pos, n_tokens, start_pos + n_tokens);
    [enc setBytes:&params length:sizeof(params) atIndex:5];

    if (cfg.kv_type == KvQuantType::Q8_0) {
        // One SIMD-group (32 threads) per Q8_0 block of 32 elements.
        const NSUInteger n_blocks = cfg.d_head / 32;
        MTLSize tg_count = MTLSizeMake(n_blocks, cfg.n_kv_heads, n_tokens);
        MTLSize tg_size = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
    } else {
        MTLSize tg_count = MTLSizeMake(cfg.d_head / 32, cfg.n_kv_heads, n_tokens);
        MTLSize tg_size = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
    }
}

void PagedAttention::forward(void* cmd_buf,
                             const PagedAttentionConfig& cfg,
                             void* q_in_f16,
                             void* k_pages_buf,
                             void* v_pages_buf,
                             void* page_table_buf,
                             void* out_f16,
                             std::uint32_t q_start_pos,
                             std::uint32_t n_q_tokens,
                             std::uint32_t kv_len) {
    forward_offset(cmd_buf, cfg, q_in_f16, 0, k_pages_buf, v_pages_buf,
                   page_table_buf, out_f16, 0, q_start_pos, n_q_tokens, kv_len);
}

void PagedAttention::forward_offset(void* cmd_buf,
                                    const PagedAttentionConfig& cfg,
                                    void* q_in_f16, std::size_t q_in_offset,
                                    void* k_pages_buf,
                                    void* v_pages_buf,
                                    void* page_table_buf,
                                    void* out_f16, std::size_t out_offset,
                                    std::uint32_t q_start_pos,
                                    std::uint32_t n_q_tokens,
                                    std::uint32_t kv_len,
                                    bool force_tiled,
                                    void* split_partials,
                                    std::uint32_t n_splits) {
    if (n_q_tokens == 0) {
        return;
    }
    validate_config(cfg);
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    // The scalar fa_paged kernel handles one query row per simdgroup and is
    // independent of how many rows share a threadgroup, so it is bit-identical
    // per row to a single-token decode. Small M (MTP verification, short
    // chunks) must take it to keep greedy identity with decode_step; the tiled
    // prefill kernel (BR=32) has a different reduction order and cannot be made
    // bit-identical without matching the scalar row reduction exactly, which
    // would give up the tiling it exists for.
    //
    // Measured (16Q/2KV, d=256, Q8_0, wall time around one command buffer):
    // the scalar decode kernel is ~1.0 ms at kv_len=256, ~4.8 ms at 1024 and
    // ~8.6 ms at 2048 - it is latency-bound, not throughput-bound, and the
    // cost is flat in the number of head threadgroups. forward_offset therefore
    // splits the KV range across threadgroups for M == 1 (see n_splits below);
    // a 8-way split measured ~0.9 ms at kv_len=1024.
    // force_tiled (prefill) keeps per-row results independent of chunk size:
    // the tiled kernel's per-row reduction follows the global key-tile grid,
    // so the same row is bit-identical whether it ran alone or in a big chunk.
    const bool is_q8 = (cfg.kv_type == KvQuantType::Q8_0);
    const bool is_q4 = (cfg.kv_type == KvQuantType::Q4_0);
    const bool is_quant = is_q8 || is_q4;
    const bool use_tiled_prefill = !is_q4 && (force_tiled || (n_q_tokens > 8u));
    const bool use_multi_q =
        !use_tiled_prefill && is_quant &&
        n_q_tokens >= 2u && n_q_tokens <= 8u;
    // Split-K applies to both single-token decode and multi-token verify (M=1..8)
    // with Q8_0/Q4_0 KV and a partials buffer sized for n_q_tokens * n_splits * n_q_heads * (d_head + 2).
    const bool use_split =
        !use_tiled_prefill && is_quant &&
        n_q_tokens >= 1u && n_q_tokens <= 8u &&
        n_splits > 1u && split_partials != nullptr;
    id<MTLComputePipelineState> pso = nil;
    if (use_tiled_prefill) {
        pso = is_q8 ? impl_->prefill_q8_0 : impl_->prefill_f16;
    } else if (use_multi_q) {
        pso = is_q4 ? impl_->fwd_q4_0_multi_q : impl_->fwd_q8_0_multi_q;
    } else {
        pso = is_q4 ? impl_->fwd_q4_0 : (is_q8 ? impl_->fwd_q8_0 : impl_->fwd_f16);
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)q_in_f16 offset:q_in_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_pages_buf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_pages_buf offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)page_table_buf offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:4];
    FaParams params = make_params(cfg, q_start_pos, n_q_tokens, kv_len,
                                  use_split ? n_splits : 1u);
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    if (pso == impl_->fwd_q8_0 || pso == impl_->fwd_q8_0_multi_q ||
        pso == impl_->fwd_q4_0 || pso == impl_->fwd_q4_0_multi_q) {
        // The scalar/multi-Q Q8_0 kernels declare the split partials at index 6
        // even when n_splits == 1; bind a valid buffer either way.
        void* partials = use_split ? split_partials : out_f16;
        [enc setBuffer:(__bridge id<MTLBuffer>)partials offset:use_split ? 0 : out_offset
                atIndex:6];
    }

    if (use_tiled_prefill) {
        constexpr NSUInteger kPrefillBr = 32;
        const NSUInteger n_q_tiles = (n_q_tokens + kPrefillBr - 1) / kPrefillBr;
        MTLSize tg_count = MTLSizeMake(n_q_tiles, cfg.n_q_heads, 1);
        MTLSize tg_size = MTLSizeMake(256, 1, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
    } else {
        const NSUInteger sg_per_tg =
            use_multi_q ? n_q_tokens : ((n_q_tokens >= 4) ? 4 : n_q_tokens);
        const NSUInteger n_q_tiles =
            use_multi_q ? 1 : (n_q_tokens + sg_per_tg - 1) / sg_per_tg;
        MTLSize tg_count = MTLSizeMake(n_q_tiles, cfg.n_q_heads, use_split ? n_splits : 1);
        MTLSize tg_size = MTLSizeMake(32, sg_per_tg, 1);
        [enc dispatchThreadgroups:tg_count threadsPerThreadgroup:tg_size];
        if (use_split) {
            // The combine reads every split's partials: order the two
            // dispatches with an explicit buffer barrier.
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            CombineParams cp{cfg.n_q_heads, cfg.d_head, n_splits};
            [enc setComputePipelineState:impl_->combine_q8_0];
            [enc setBuffer:(__bridge id<MTLBuffer>)split_partials offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            MTLSize combine_count = MTLSizeMake(cfg.n_q_heads, n_q_tokens, 1);
            MTLSize combine_size = MTLSizeMake(cfg.d_head, 1, 1);
            [enc dispatchThreadgroups:combine_count threadsPerThreadgroup:combine_size];
        }
    }
}

std::uint32_t PagedAttention::recommended_decode_splits(const PagedAttentionConfig& cfg,
                                                        std::uint32_t n_q_tokens,
                                                        std::uint32_t kv_len,
                                                        bool force_tiled) {
    if (force_tiled ||
        (cfg.kv_type != KvQuantType::Q8_0 && cfg.kv_type != KvQuantType::Q4_0) ||
        n_q_tokens == 0u || n_q_tokens > 8u) {
        return 1u;
    }
    const std::uint32_t eff_kv =
        (cfg.window_size > 0u) ? std::min(kv_len, cfg.window_size) : kv_len;
    if (eff_kv < 64u) {
        return 1u;
    }
    std::uint32_t max_splits = 8u;
    const char* env = std::getenv("M1INFER_ATTN_SPLITS");
    if (!env) {
        env = std::getenv("M1INFER_Q4_ATTN_SPLITS");
    }
    if (env) {
        max_splits = static_cast<std::uint32_t>(std::max(1, std::atoi(env)));
    }
    if (max_splits <= 1u) {
        return 1u;
    }
    const std::uint32_t auto_splits = std::max<std::uint32_t>(2u, eff_kv / 32u);
    return std::min<std::uint32_t>({max_splits, auto_splits, 8u});
}

void PagedAttention::forward_offset_split_auto(void* cmd_buf,
                                               const PagedAttentionConfig& cfg,
                                               void* q_in_f16, std::size_t q_in_offset,
                                               void* k_pages_buf,
                                               void* v_pages_buf,
                                               void* page_table_buf,
                                               void* out_f16, std::size_t out_offset,
                                               std::uint32_t q_start_pos,
                                               std::uint32_t n_q_tokens,
                                               std::uint32_t kv_len,
                                               bool force_tiled) {
    const std::uint32_t n_splits =
        recommended_decode_splits(cfg, n_q_tokens, kv_len, force_tiled);
    void* partials = nullptr;
    if (n_splits > 1u) {
        const std::size_t need = static_cast<std::size_t>(n_q_tokens) * n_splits *
                                 cfg.n_q_heads * (cfg.d_head + 2u) * sizeof(float);
        if (impl_->split_partials == nil || impl_->split_partials_bytes < need) {
            impl_->split_partials =
                [impl_->device newBufferWithLength:need options:MTLResourceStorageModeShared];
            impl_->split_partials_bytes = need;
        }
        partials = (__bridge void*)impl_->split_partials;
    }
    forward_offset(cmd_buf, cfg, q_in_f16, q_in_offset, k_pages_buf, v_pages_buf, page_table_buf,
                   out_f16, out_offset, q_start_pos, n_q_tokens, kv_len, force_tiled, partials,
                   n_splits);
}

} // namespace m1infer::metal
