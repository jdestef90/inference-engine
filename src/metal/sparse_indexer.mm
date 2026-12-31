#import <Metal/Metal.h>

#include <m1infer/metal/sparse_indexer.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct si_CvtParams {
    std::uint32_t count;
};

struct si_MatmulParams {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
};

struct si_ScoreParams {
    std::uint32_t n_q_tokens;
    std::uint32_t kv_len;
    std::uint32_t n_blocks;
    std::uint32_t compress_ratio;
    std::uint32_t n_heads;
    std::uint32_t d_head;
    std::uint32_t q_start_pos;
    float scale;
};

struct si_TopKParams {
    std::uint32_t n_q_tokens;
    std::uint32_t n_blocks;
    std::uint32_t top_k;
    std::uint32_t k_eff;
};

struct si_GatherParams {
    std::uint32_t n_q_heads;
    std::uint32_t n_kv_heads;
    std::uint32_t d_head;
    std::uint32_t page_tokens;
    std::uint32_t q_start_pos;
    std::uint32_t n_q_tokens;
    std::uint32_t kv_len;
    std::uint32_t sel_count;
    std::uint32_t compress_ratio;
    std::uint32_t top_k;
    float attn_scale;
    std::uint32_t n_splits;
};

struct si_GatherCombineParams {
    std::uint32_t n_q_heads;
    std::uint32_t d_head;
    std::uint32_t n_splits;
};

constexpr NSUInteger kThreads = 256;

NSUInteger group_count(NSUInteger total, NSUInteger tg) {
    return (total + tg - 1) / tg;
}

void encode_gather_attention_impl(const char* op_name,
                                  id<MTLComputePipelineState> pipeline,
                                  id<MTLComputePipelineState> combine_pipeline,
                                  void* cmd_buf,
                                  const void* q_f16,
                                  std::size_t q_offset,
                                  const void* k_pages,
                                  const void* v_pages,
                                  const void* page_table,
                                  const void* selection_u32,
                                  std::size_t selection_offset,
                                  void* out_f16,
                                  std::size_t out_offset,
                                  std::uint32_t q_start_pos,
                                  std::uint32_t n_q_tokens,
                                  std::uint32_t kv_len,
                                  std::uint32_t sel_count,
                                  std::uint32_t compress_ratio,
                                  std::uint32_t top_k,
                                  std::uint32_t n_q_heads,
                                  std::uint32_t n_kv_heads,
                                  std::uint32_t d_head,
                                  std::uint32_t page_tokens,
                                  float attn_scale,
                                  void* split_partials,
                                  std::uint32_t n_splits) {
    if (q_f16 == nullptr || k_pages == nullptr || v_pages == nullptr ||
        page_table == nullptr || selection_u32 == nullptr || out_f16 == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": buffers cannot be null");
    }
    if (n_q_tokens == 0 || kv_len == 0 || sel_count == 0 || compress_ratio == 0 ||
        top_k == 0 || n_q_heads == 0 || n_kv_heads == 0 || d_head == 0 || page_tokens == 0) {
        throw std::invalid_argument(std::string(op_name) + ": dimensions must be > 0");
    }
    if (d_head % 32 != 0 || d_head > 512) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": d_head must be a multiple of 32 <= 512");
    }
    if (n_q_heads % n_kv_heads != 0) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": n_q_heads must be a multiple of n_kv_heads");
    }
    const bool use_split = (combine_pipeline != nil) &&
                           n_q_tokens >= 1u && n_q_tokens <= 8u &&
                           n_splits > 1u && split_partials != nullptr;
    const std::uint32_t eff_splits = use_split ? n_splits : 1u;
    const si_GatherParams params{n_q_heads, n_kv_heads, d_head, page_tokens, q_start_pos,
                                 n_q_tokens, kv_len, sel_count, compress_ratio, top_k,
                                 attn_scale, eff_splits};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_f16) offset:q_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_pages) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(v_pages) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(page_table) offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(selection_u32) offset:selection_offset atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    if (combine_pipeline != nil) {
        void* partials = use_split ? split_partials : out_f16;
        [enc setBuffer:(__bridge id<MTLBuffer>)partials offset:use_split ? 0 : out_offset
                atIndex:7];
    }

    const NSUInteger sg_per_tg = (n_q_tokens >= 4) ? 4 : n_q_tokens;
    const NSUInteger n_q_tiles = (n_q_tokens + sg_per_tg - 1) / sg_per_tg;
    [enc dispatchThreadgroups:MTLSizeMake(n_q_tiles, n_q_heads, eff_splits)
        threadsPerThreadgroup:MTLSizeMake(32, sg_per_tg, 1)];
    if (use_split) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const si_GatherCombineParams cp{n_q_heads, d_head, eff_splits};
        [enc setComputePipelineState:combine_pipeline];
        [enc setBuffer:(__bridge id<MTLBuffer>)split_partials offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_q_heads, n_q_tokens, 1)
            threadsPerThreadgroup:MTLSizeMake(d_head, 1, 1)];
    }
}

} // namespace

struct SparseIndexer::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> cvt_f16_to_bf16 = nil;
    id<MTLComputePipelineState> cvt_f32_to_f16 = nil;
    id<MTLComputePipelineState> matmul_bf16_nt = nil;
    id<MTLComputePipelineState> matmul_bf16_nt_prefill = nil;
    id<MTLComputePipelineState> scores = nil;
    id<MTLComputePipelineState> scores_small = nil;
    id<MTLComputePipelineState> topk = nil;
    id<MTLComputePipelineState> gather = nil;
    id<MTLComputePipelineState> gather_q8_0 = nil;
    id<MTLComputePipelineState> gather_q8_0_gqa = nil;
    id<MTLComputePipelineState> gather_q8_0_gqa8_d256_mma = nil;
    id<MTLComputePipelineState> gather_q4_0 = nil;
    id<MTLComputePipelineState> gather_combine = nil;
};

SparseIndexer::SparseIndexer(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("SparseIndexer: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->cvt_f16_to_bf16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_cvt_f16_to_bf16");
    impl_->cvt_f32_to_f16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_cvt_f32_to_f16");
    impl_->matmul_bf16_nt = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_matmul_bf16_nt");
    impl_->matmul_bf16_nt_prefill = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_matmul_bf16_nt_prefill");
    impl_->scores = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_scores");
    impl_->scores_small = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_scores_small");
    impl_->topk = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_topk");
    impl_->gather = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_attention");
    impl_->gather_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_attention_q8_0");
    impl_->gather_q8_0_gqa = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_attention_q8_0_gqa");
    impl_->gather_q8_0_gqa8_d256_mma = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_attention_q8_0_gqa8_d256_mma");
    impl_->gather_q4_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_attention_q4_0");
    impl_->gather_combine = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("si_gather_combine");
}

SparseIndexer::~SparseIndexer() = default;

void SparseIndexer::encode_f16_to_bf16(void* cmd_buf,
                                      const void* src_f16,
                                      std::size_t src_offset,
                                      void* dst_bf16,
                                      std::size_t dst_offset,
                                      std::uint32_t count) {
    if (src_f16 == nullptr || dst_bf16 == nullptr) {
        throw std::invalid_argument("SparseIndexer::encode_f16_to_bf16: buffers cannot be null");
    }
    if (count == 0) {
        return;
    }
    const si_CvtParams params{count};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->cvt_f16_to_bf16];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(src_f16) offset:src_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_bf16 offset:dst_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(group_count(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void SparseIndexer::encode_f32_to_f16(void* cmd_buf,
                                     const void* src_f32,
                                     std::size_t src_offset,
                                     void* dst_f16,
                                     std::size_t dst_offset,
                                     std::uint32_t count) {
    if (src_f32 == nullptr || dst_f16 == nullptr) {
        throw std::invalid_argument("SparseIndexer::encode_f32_to_f16: buffers cannot be null");
    }
    if (count == 0) {
        return;
    }
    const si_CvtParams params{count};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->cvt_f32_to_f16];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(src_f32) offset:src_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_f16 offset:dst_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(group_count(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void SparseIndexer::encode_matmul_bf16_nt(void* cmd_buf,
                                         const void* a_bf16,
                                         std::size_t a_offset,
                                         const void* w_bf16,
                                         std::size_t w_offset,
                                         void* c_f32,
                                         std::size_t c_offset,
                                         std::uint32_t M,
                                         std::uint32_t N,
                                         std::uint32_t K) {
    if (a_bf16 == nullptr || w_bf16 == nullptr || c_f32 == nullptr) {
        throw std::invalid_argument("SparseIndexer::encode_matmul_bf16_nt: buffers cannot be null");
    }
    if (M == 0 || N == 0 || K == 0) {
        throw std::invalid_argument("SparseIndexer::encode_matmul_bf16_nt: M, N and K must be > 0");
    }
    const si_MatmulParams params{M, N, K};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (M > 8u && N >= 16u) {
        [enc setComputePipelineState:impl_->matmul_bf16_nt_prefill];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(a_bf16) offset:a_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w_bf16) offset:w_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_f32 offset:c_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(group_count(N, 64u), group_count(M, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return;
    }
    [enc setComputePipelineState:impl_->matmul_bf16_nt];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(a_bf16) offset:a_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w_bf16) offset:w_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)c_f32 offset:c_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    const NSUInteger total = static_cast<NSUInteger>(M) * N;
    const NSUInteger sg_per_tg = (total <= 64) ? 1 : ((total <= 128) ? 2 : 4);
    [enc dispatchThreadgroups:MTLSizeMake(group_count(total, sg_per_tg), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, sg_per_tg, 1)];
}

void SparseIndexer::encode_scores(void* cmd_buf,
                                  const void* q_f32,
                                  std::size_t q_offset,
                                  const void* k_cache_f16,
                                  std::size_t k_offset,
                                  void* scores_f32,
                                  std::size_t scores_offset,
                                  std::uint32_t n_q_tokens,
                                  std::uint32_t kv_len,
                                  std::uint32_t n_blocks,
                                  std::uint32_t compress_ratio,
                                  std::uint32_t n_heads,
                                  std::uint32_t d_head,
                                  std::uint32_t q_start_pos,
                                  float scale) {
    if (q_f32 == nullptr || k_cache_f16 == nullptr || scores_f32 == nullptr) {
        throw std::invalid_argument("SparseIndexer::encode_scores: buffers cannot be null");
    }
    if (n_q_tokens == 0 || kv_len == 0 || n_blocks == 0 || compress_ratio == 0 ||
        n_heads == 0 || d_head == 0) {
        throw std::invalid_argument("SparseIndexer::encode_scores: dimensions must be > 0");
    }
    if (n_blocks != (kv_len + compress_ratio - 1) / compress_ratio) {
        throw std::invalid_argument(
            "SparseIndexer::encode_scores: n_blocks must be ceil(kv_len / compress_ratio)");
    }
    const si_ScoreParams params{n_q_tokens, kv_len, n_blocks, compress_ratio,
                                n_heads, d_head, q_start_pos, scale};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (n_q_tokens <= 8u) {
        [enc setComputePipelineState:impl_->scores_small];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_f32) offset:q_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_cache_f16) offset:k_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scores_f32 offset:scores_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger block_groups = group_count(n_blocks, 4u);
        const NSUInteger query_tiles = group_count(n_q_tokens, 8u);
        [enc dispatchThreadgroups:MTLSizeMake(block_groups, query_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    [enc setComputePipelineState:impl_->scores];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_f32) offset:q_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_cache_f16) offset:k_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scores_f32 offset:scores_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    const NSUInteger block_tiles = group_count(n_blocks, 64u);
    const NSUInteger query_tiles = group_count(n_q_tokens, 64u);
    [enc dispatchThreadgroups:MTLSizeMake(block_tiles, query_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void SparseIndexer::encode_topk(void* cmd_buf,
                                const void* scores_f32,
                                std::size_t scores_offset,
                                void* selection_u32,
                                std::size_t selection_offset,
                                std::uint32_t n_q_tokens,
                                std::uint32_t n_blocks,
                                std::uint32_t top_k) {
    if (scores_f32 == nullptr || selection_u32 == nullptr) {
        throw std::invalid_argument("SparseIndexer::encode_topk: buffers cannot be null");
    }
    if (n_q_tokens == 0 || n_blocks == 0 || top_k == 0) {
        throw std::invalid_argument("SparseIndexer::encode_topk: dimensions must be > 0");
    }
    const std::uint32_t k_eff = std::min(top_k, n_blocks);
    const si_TopKParams params{n_q_tokens, n_blocks, top_k, k_eff};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->topk];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(scores_f32) offset:scores_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)selection_u32 offset:selection_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_q_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void SparseIndexer::encode_gather_attention(void* cmd_buf,
                                            const void* q_f16,
                                            std::size_t q_offset,
                                            const void* k_pages,
                                            const void* v_pages,
                                            const void* page_table,
                                            const void* selection_u32,
                                            std::size_t selection_offset,
                                            void* out_f16,
                                            std::size_t out_offset,
                                            std::uint32_t q_start_pos,
                                            std::uint32_t n_q_tokens,
                                            std::uint32_t kv_len,
                                            std::uint32_t sel_count,
                                            std::uint32_t compress_ratio,
                                            std::uint32_t top_k,
                                            std::uint32_t n_q_heads,
                                            std::uint32_t n_kv_heads,
                                            std::uint32_t d_head,
                                            std::uint32_t page_tokens,
                                            float attn_scale) {
    encode_gather_attention_impl("SparseIndexer::encode_gather_attention",
                                 impl_->gather,
                                 nil,
                                 cmd_buf, q_f16, q_offset, k_pages, v_pages, page_table,
                                 selection_u32, selection_offset, out_f16, out_offset,
                                 q_start_pos, n_q_tokens, kv_len, sel_count, compress_ratio,
                                 top_k, n_q_heads, n_kv_heads, d_head, page_tokens, attn_scale,
                                 nullptr, 1);
}

void SparseIndexer::encode_gather_attention_q8_0(void* cmd_buf,
                                                 const void* q_f16,
                                                 std::size_t q_offset,
                                                 const void* k_pages,
                                                 const void* v_pages,
                                                 const void* page_table,
                                                 const void* selection_u32,
                                                 std::size_t selection_offset,
                                                 void* out_f16,
                                                 std::size_t out_offset,
                                                 std::uint32_t q_start_pos,
                                                 std::uint32_t n_q_tokens,
                                                 std::uint32_t kv_len,
                                                 std::uint32_t sel_count,
                                                 std::uint32_t compress_ratio,
                                                 std::uint32_t top_k,
                                                 std::uint32_t n_q_heads,
                                                 std::uint32_t n_kv_heads,
                                                 std::uint32_t d_head,
                                                 std::uint32_t page_tokens,
                                                 float attn_scale,
                                                 void* split_partials,
                                                 std::uint32_t n_splits) {
    const std::uint32_t gqa = (n_kv_heads > 0u) ? (n_q_heads / n_kv_heads) : 0u;
    if (n_splits <= 1u && n_kv_heads > 0u && (n_q_heads % n_kv_heads) == 0u &&
        gqa == 8u && d_head == 256u && compress_ratio > 0u && compress_ratio <= 8u &&
        q_f16 != nullptr && k_pages != nullptr && v_pages != nullptr &&
        page_table != nullptr && selection_u32 != nullptr && out_f16 != nullptr &&
        n_q_tokens > 0u && kv_len > 0u && sel_count > 0u && top_k > 0u && page_tokens > 0u) {
        const si_GatherParams params{n_q_heads, n_kv_heads, d_head, page_tokens, q_start_pos,
                                     n_q_tokens, kv_len, sel_count, compress_ratio, top_k,
                                     attn_scale, 1u};
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->gather_q8_0_gqa8_d256_mma];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_f16) offset:q_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_pages) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(v_pages) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(page_table) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(selection_u32) offset:selection_offset atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_q_tokens, n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return;
    }
    if (n_splits <= 1u && n_kv_heads > 0u && (n_q_heads % n_kv_heads) == 0u &&
        gqa >= 2u && gqa <= 8u && d_head > 0u && d_head <= 256u && (d_head % 32u) == 0u &&
        compress_ratio > 0u && compress_ratio <= 16u &&
        q_f16 != nullptr && k_pages != nullptr && v_pages != nullptr &&
        page_table != nullptr && selection_u32 != nullptr && out_f16 != nullptr &&
        n_q_tokens > 0u && kv_len > 0u && sel_count > 0u && top_k > 0u && page_tokens > 0u) {
        const si_GatherParams params{n_q_heads, n_kv_heads, d_head, page_tokens, q_start_pos,
                                     n_q_tokens, kv_len, sel_count, compress_ratio, top_k,
                                     attn_scale, 1u};
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->gather_q8_0_gqa];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_f16) offset:q_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_pages) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(v_pages) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(page_table) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(selection_u32) offset:selection_offset atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_q_tokens, n_kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, gqa, 1)];
        return;
    }
    encode_gather_attention_impl("SparseIndexer::encode_gather_attention_q8_0",
                                 impl_->gather_q8_0,
                                 impl_->gather_combine,
                                 cmd_buf, q_f16, q_offset, k_pages, v_pages, page_table,
                                 selection_u32, selection_offset, out_f16, out_offset,
                                 q_start_pos, n_q_tokens, kv_len, sel_count, compress_ratio,
                                 top_k, n_q_heads, n_kv_heads, d_head, page_tokens, attn_scale,
                                 split_partials, n_splits);
}

void SparseIndexer::encode_gather_attention_q4_0(void* cmd_buf,
                                                 const void* q_f16,
                                                 std::size_t q_offset,
                                                 const void* k_pages,
                                                 const void* v_pages,
                                                 const void* page_table,
                                                 const void* selection_u32,
                                                 std::size_t selection_offset,
                                                 void* out_f16,
                                                 std::size_t out_offset,
                                                 std::uint32_t q_start_pos,
                                                 std::uint32_t n_q_tokens,
                                                 std::uint32_t kv_len,
                                                 std::uint32_t sel_count,
                                                 std::uint32_t compress_ratio,
                                                 std::uint32_t top_k,
                                                 std::uint32_t n_q_heads,
                                                 std::uint32_t n_kv_heads,
                                                 std::uint32_t d_head,
                                                 std::uint32_t page_tokens,
                                                 float attn_scale,
                                                 void* split_partials,
                                                 std::uint32_t n_splits) {
    encode_gather_attention_impl("SparseIndexer::encode_gather_attention_q4_0",
                                 impl_->gather_q4_0,
                                 impl_->gather_combine,
                                 cmd_buf, q_f16, q_offset, k_pages, v_pages, page_table,
                                 selection_u32, selection_offset, out_f16, out_offset,
                                 q_start_pos, n_q_tokens, kv_len, sel_count, compress_ratio,
                                 top_k, n_q_heads, n_kv_heads, d_head, page_tokens, attn_scale,
                                 split_partials, n_splits);
}

} // namespace m1infer::metal
