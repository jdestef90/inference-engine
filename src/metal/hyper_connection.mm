#import <Metal/Metal.h>

#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include "scoped_encoder.hpp"

#include <cstdint>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct alignas(16) HcParams {
    std::uint32_t n_streams;
    std::uint32_t d_model;
    std::uint32_t low_rank;
    float norm_eps;
};

std::size_t align_up(std::size_t v, std::size_t align) {
    return (v + align - 1) & ~(align - 1);
}

void validate(const HyperConnectionConfig& cfg, const HyperConnectionWeights& weights) {
    if (cfg.n_streams == 0) {
        throw std::invalid_argument("HyperConnection: n_streams must be > 0");
    }
    if (cfg.d_model == 0) {
        throw std::invalid_argument("HyperConnection: d_model must be > 0");
    }
    if (cfg.low_rank == 0) {
        throw std::invalid_argument("HyperConnection: low_rank must be > 0");
    }
    if (weights.norm_weight == nullptr || weights.down_weight == nullptr ||
        weights.up_weight == nullptr || weights.width == nullptr || weights.depth == nullptr) {
        throw std::invalid_argument("HyperConnection: weight buffers cannot be null");
    }
}

HcParams make_params(const HyperConnectionConfig& cfg) {
    return HcParams{cfg.n_streams, cfg.d_model, cfg.low_rank, cfg.norm_eps};
}

} // namespace

struct HyperConnection::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> mix_norm_f16 = nil;
    id<MTLComputePipelineState> mix_norm_f32 = nil;
    id<MTLComputePipelineState> down = nil;
    id<MTLComputePipelineState> up_update = nil;

    // xn [d_model] floats followed by r [low_rank] floats.
    ZeroCopyBuffer scratch{16};
    std::size_t scratch_bytes = 16;
    std::size_t r_offset = 0;

    void ensure_scratch(std::size_t d_model, std::size_t low_rank) {
        const std::size_t r_off = align_up(d_model * sizeof(float), 16);
        const std::size_t needed = r_off + low_rank * sizeof(float);
        if (needed > scratch_bytes) {
            scratch = ZeroCopyBuffer(needed);
            scratch_bytes = scratch.size();
        }
        r_offset = r_off;
    }
};

HyperConnection::HyperConnection(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("HyperConnection: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->mix_norm_f16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix_norm_f16");
    impl_->mix_norm_f32 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix_norm_f32");
    impl_->down = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_down");
    impl_->up_update = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_update");
}

HyperConnection::~HyperConnection() = default;

void HyperConnection::mix(void* cmd_buf,
                          const HyperConnectionConfig& cfg,
                          const HyperConnectionWeights& weights,
                          const void* streams_f16,
                          void* sublayer_input_f16) {
    validate(cfg, weights);
    const HcParams params = make_params(cfg);

    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->mix_norm_f16];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(streams_f16) offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.width) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void HyperConnection::update(void* cmd_buf,
                             const HyperConnectionConfig& cfg,
                             const HyperConnectionWeights& weights,
                             void* streams_f16,
                             const void* sublayer_out_f16) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.d_model, cfg.low_rank);
    const HcParams params = make_params(cfg);

    // 1. norm(mix(streams)) -> xn (FP32 scratch)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->mix_norm_f32];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.width) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. r = down * xn
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->down];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->r_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 64;
        const NSUInteger groups = (cfg.low_rank + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    // 3. streams += depth * sublayer_out + up * r (in place)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->up_update];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->r_offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.depth) offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        const NSUInteger tg = 256;
        const NSUInteger total = cfg.stream_elems();
        const NSUInteger groups = (total + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

} // namespace m1infer::metal
