#include <m1infer/metal/dflash2_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct DFlash2ConcatTapsParams {
    std::uint32_t num_taps;
    std::uint32_t M;
    std::uint32_t d_model;
    std::uint32_t src_stride_tokens;
};

struct DFlash2DynamicConv2Params {
    std::uint32_t M;
    std::uint32_t dim;
    std::uint32_t groups;
    std::uint32_t group_size;
    std::uint32_t base_per_channel;
    std::uint32_t site;
};

struct DFlash2SwaWriteParams {
    std::uint32_t M;
    std::uint32_t kv_dim;
    std::uint32_t swa_window;
    std::uint32_t write_pos;
};

struct DFlash2SwaAttnParams {
    std::uint32_t M;
    std::uint32_t n_q_heads;
    std::uint32_t n_kv_heads;
    std::uint32_t head_dim;
    std::uint32_t swa_window;
    std::uint32_t kv_len;
    std::uint32_t ring_start;
    float scale;
    std::uint32_t is_causal;
};

struct DFlash2GemvQ40Params {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
    std::uint32_t add_to_y;
};

// Accepts either an id<MTLComputeCommandEncoder> (shared encoder) or an
// id<MTLCommandBuffer> (creates & ends a transient encoder).
id<MTLComputeCommandEncoder> acquire_encoder(void* encoder_or_cb, bool& owns_encoder) {
    id obj = (__bridge id)encoder_or_cb;
    if ([obj conformsToProtocol:@protocol(MTLComputeCommandEncoder)]) {
        owns_encoder = false;
        return (id<MTLComputeCommandEncoder>)obj;
    }
    if ([obj conformsToProtocol:@protocol(MTLCommandBuffer)]) {
        owns_encoder = true;
        return [(id<MTLCommandBuffer>)obj computeCommandEncoder];
    }
    throw std::invalid_argument("DFlash2Kernels: expected MTLCommandBuffer or MTLComputeCommandEncoder");
}

void finish_encoder(id<MTLComputeCommandEncoder> enc, bool owns_encoder) {
    if (owns_encoder) {
        [enc endEncoding];
    }
}

std::uint32_t next_pow2_clamped(std::uint32_t v, std::uint32_t lo, std::uint32_t hi) {
    std::uint32_t p = lo;
    while (p < v && p < hi) {
        p <<= 1u;
    }
    return std::min(p, hi);
}

} // namespace

struct DFlash2Kernels::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> concat_taps = nil;
    id<MTLComputePipelineState> dynamic_conv2 = nil;
    id<MTLComputePipelineState> swa_kv_write = nil;
    id<MTLComputePipelineState> swa_gqa_attn = nil;
    id<MTLComputePipelineState> gemv_batch_q4_0 = nil;
    id<MTLComputePipelineState> add_f16_to_f32 = nil;
    id<MTLComputePipelineState> conv2_finish_add_f32 = nil;

    Impl(void* dev, ShaderRuntime& rt) {
        device = (__bridge id<MTLDevice>)dev;
        concat_taps = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_concat_taps_f16");
        dynamic_conv2 = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_dynamic_causal_conv2_f16");
        swa_kv_write = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_swa_kv_write_f16");
        swa_gqa_attn = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_swa_gqa_attn_f16");
        gemv_batch_q4_0 = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_gemv_batch_q4_0");
        add_f16_to_f32 = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_add_f16_to_f32");
        conv2_finish_add_f32 = (__bridge id<MTLComputePipelineState>)rt.compute_pipeline("dflash2_conv2_finish_add_f32");
    }
};

DFlash2Kernels::DFlash2Kernels(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>(device, runtime)) {}

DFlash2Kernels::~DFlash2Kernels() = default;

void DFlash2Kernels::encode_concat_taps_f16(void* encoder_or_cb,
                                            const void* taps_buf, std::size_t taps_offset,
                                            void* out_buf, std::size_t out_offset,
                                            std::uint32_t num_taps,
                                            std::uint32_t M,
                                            std::uint32_t d_model,
                                            std::uint32_t src_stride_tokens) {
    const std::uint32_t total = M * num_taps * d_model;
    if (total == 0u) return;

    const std::uint32_t stride = (src_stride_tokens > 0u) ? src_stride_tokens : M;
    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    DFlash2ConcatTapsParams p{num_taps, M, d_model, stride};
    [enc setComputePipelineState:impl_->concat_taps];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(taps_buf) offset:taps_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:out_offset atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    const NSUInteger tg = std::min<NSUInteger>(256, impl_->concat_taps.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_dynamic_causal_conv2_f16(void* encoder_or_cb,
                                                     const void* x_buf, std::size_t x_offset,
                                                     const void* base_w_buf, std::size_t base_w_offset,
                                                     const void* mod_delta_buf, std::size_t mod_delta_offset,
                                                     void* out_buf, std::size_t out_offset,
                                                     std::uint32_t M,
                                                     std::uint32_t dim,
                                                     std::uint32_t groups,
                                                     bool base_per_channel,
                                                     std::uint32_t site) {
    const std::uint32_t total = M * dim;
    if (total == 0u) return;
    if (groups == 0u || dim % groups != 0u) {
        throw std::invalid_argument("dflash2_dynamic_causal_conv2_f16: dim must be divisible by groups");
    }

    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    DFlash2DynamicConv2Params p{M, dim, groups, dim / groups, base_per_channel ? 1u : 0u, site};
    [enc setComputePipelineState:impl_->dynamic_conv2];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x_buf) offset:x_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(base_w_buf) offset:base_w_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(mod_delta_buf) offset:mod_delta_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:out_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    const NSUInteger tg = std::min<NSUInteger>(256, impl_->dynamic_conv2.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_swa_kv_write_f16(void* encoder_or_cb,
                                             const void* k_in_buf, std::size_t k_in_offset,
                                             const void* v_in_buf, std::size_t v_in_offset,
                                             void* k_ring_buf, std::size_t k_ring_offset,
                                             void* v_ring_buf, std::size_t v_ring_offset,
                                             std::uint32_t M,
                                             std::uint32_t kv_dim,
                                             std::uint32_t swa_window,
                                             std::uint32_t write_pos) {
    if (swa_window == 0u) {
        throw std::invalid_argument("dflash2_swa_kv_write_f16: swa_window must be > 0");
    }
    const std::uint32_t total = M * kv_dim;
    if (total == 0u) return;

    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    DFlash2SwaWriteParams p{M, kv_dim, swa_window, write_pos};
    [enc setComputePipelineState:impl_->swa_kv_write];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_in_buf) offset:k_in_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(v_in_buf) offset:v_in_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)k_ring_buf offset:k_ring_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)v_ring_buf offset:v_ring_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    const NSUInteger tg = std::min<NSUInteger>(256, impl_->swa_kv_write.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_swa_gqa_attn_f16(void* encoder_or_cb,
                                             const void* q_buf, std::size_t q_offset,
                                             const void* k_ring_buf, std::size_t k_ring_offset,
                                             const void* v_ring_buf, std::size_t v_ring_offset,
                                             void* out_buf, std::size_t out_offset,
                                             std::uint32_t M,
                                             std::uint32_t n_q_heads,
                                             std::uint32_t n_kv_heads,
                                             std::uint32_t head_dim,
                                             std::uint32_t swa_window,
                                             std::uint32_t kv_len,
                                             std::uint32_t ring_start,
                                             float scale,
                                             bool is_causal) {
    if (n_kv_heads == 0u) {
        throw std::invalid_argument("dflash2_swa_gqa_attn_f16: n_kv_heads must be > 0");
    }
    if (swa_window == 0u) {
        throw std::invalid_argument("dflash2_swa_gqa_attn_f16: swa_window must be > 0");
    }
    if (kv_len < M) {
        throw std::invalid_argument("dflash2_swa_gqa_attn_f16: kv_len must be >= M");
    }
    if (M == 0u || n_q_heads == 0u || head_dim == 0u) return;

    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    DFlash2SwaAttnParams p{M, n_q_heads, n_kv_heads, head_dim, swa_window, kv_len, ring_start, scale, is_causal ? 1u : 0u};
    [enc setComputePipelineState:impl_->swa_gqa_attn];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(q_buf) offset:q_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(k_ring_buf) offset:k_ring_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(v_ring_buf) offset:v_ring_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:out_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    const std::uint32_t tg_x = next_pow2_clamped(head_dim, 32u, 256u);
    [enc dispatchThreadgroups:MTLSizeMake(M, n_q_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_gemv_batch_q4_0(void* encoder_or_cb,
                                            const void* w_buf, std::size_t w_offset,
                                            const void* x_buf, std::size_t x_offset,
                                            void* y_buf, std::size_t y_offset,
                                            std::uint32_t M,
                                            std::uint32_t N,
                                            std::uint32_t K,
                                            bool add_to_y) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (K % 32u != 0u) {
        throw std::invalid_argument("dflash2_gemv_batch_q4_0: K must be a multiple of 32");
    }

    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    [enc setComputePipelineState:impl_->gemv_batch_q4_0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w_buf) offset:w_offset atIndex:0];
    constexpr std::uint32_t kRowsPerTG = 16u;
    constexpr std::uint32_t kThreadsPerTG = 128u;
    constexpr std::uint32_t kMaxChunkM = 8u;
    const MTLSize grid = MTLSizeMake((N + kRowsPerTG - 1u) / kRowsPerTG, 1, 1);
    const MTLSize tg = MTLSizeMake(kThreadsPerTG, 1, 1);
    for (std::uint32_t m0 = 0u; m0 < M; m0 += kMaxChunkM) {
        const std::uint32_t chunk_m = std::min(kMaxChunkM, M - m0);
        const std::size_t chunk_x_off =
            x_offset + static_cast<std::size_t>(m0) * K * sizeof(std::uint16_t);
        const std::size_t chunk_y_off =
            y_offset + static_cast<std::size_t>(m0) * N * sizeof(std::uint16_t);
        DFlash2GemvQ40Params p{chunk_m, N, K, add_to_y ? 1u : 0u};
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x_buf) offset:chunk_x_off atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)y_buf offset:chunk_y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_conv2_finish_add_f32(void* encoder_or_cb,
                                                 const void* x_buf, std::size_t x_offset,
                                                 const void* base_w_buf, std::size_t base_w_offset,
                                                 const void* mod_delta_buf, std::size_t mod_delta_offset,
                                                 void* dst_f32_buf, std::size_t dst_f32_offset,
                                                 std::uint32_t M,
                                                 std::uint32_t dim,
                                                 std::uint32_t groups,
                                                 std::uint32_t site) {
    const std::uint32_t total = M * dim;
    if (total == 0u) return;
    if (groups == 0u || dim % groups != 0u) {
        throw std::invalid_argument("dflash2_conv2_finish_add_f32: dim must be divisible by groups");
    }
    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    DFlash2DynamicConv2Params p{M, dim, groups, dim / groups, 1u, site};
    [enc setComputePipelineState:impl_->conv2_finish_add_f32];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x_buf) offset:x_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(base_w_buf) offset:base_w_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(mod_delta_buf) offset:mod_delta_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_f32_buf offset:dst_f32_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    const NSUInteger tg = std::min<NSUInteger>(256, impl_->conv2_finish_add_f32.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    finish_encoder(enc, owns);
}

void DFlash2Kernels::encode_add_f16_to_f32(void* encoder_or_cb,
                                            void* dst_f32_buf, std::size_t dst_f32_offset,
                                            const void* src_f16_buf, std::size_t src_f16_offset,
                                            std::uint32_t count) {
    if (count == 0u) return;
    bool owns = false;
    id<MTLComputeCommandEncoder> enc = acquire_encoder(encoder_or_cb, owns);
    [enc setComputePipelineState:impl_->add_f16_to_f32];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_f32_buf offset:dst_f32_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(src_f16_buf) offset:src_f16_offset atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    const NSUInteger tg = std::min<NSUInteger>(256, impl_->add_f16_to_f32.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    finish_encoder(enc, owns);
}

} // namespace m1infer::metal
