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
    if (weights.norm_weight == nullptr || weights.down_inject_weight == nullptr ||
        weights.up_weight == nullptr) {
        throw std::invalid_argument("HyperConnection: weight buffers cannot be null");
    }
}

HcParams make_params(const HyperConnectionConfig& cfg) {
    return HcParams{cfg.n_streams, cfg.d_model, cfg.low_rank, cfg.norm_eps};
}

} // namespace

struct HyperConnection::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> norm_streams = nil;
    id<MTLComputePipelineState> down = nil;
    id<MTLComputePipelineState> silu_scale = nil;
    id<MTLComputePipelineState> up = nil;
    id<MTLComputePipelineState> mix = nil;
    id<MTLComputePipelineState> update = nil;

    // xn [n_streams * d_model] F32, gate [n_streams * d_model] F32,
    // lo_inject [low_rank + n_streams] F32.
    ZeroCopyBuffer scratch{16};
    std::size_t scratch_bytes = 16;
    std::size_t gate_offset = 0;
    std::size_t lo_offset = 0;

    void ensure_scratch(std::uint32_t n_streams, std::uint32_t d_model,
                       std::uint32_t low_rank) {
        const std::size_t xn_bytes = static_cast<std::size_t>(n_streams) * d_model * sizeof(float);
        const std::size_t gate_off = align_up(xn_bytes, 16);
        const std::size_t lo_off =
            align_up(gate_off + xn_bytes, 16);
        const std::size_t needed =
            lo_off + (static_cast<std::size_t>(low_rank) + n_streams) * sizeof(float);
        if (needed > scratch_bytes) {
            scratch = ZeroCopyBuffer(needed);
            scratch_bytes = scratch.size();
        }
        gate_offset = gate_off;
        lo_offset = lo_off;
    }
};

HyperConnection::HyperConnection(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("HyperConnection: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->norm_streams = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_norm_streams");
    impl_->down = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_down");
    impl_->silu_scale = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_silu_scale");
    impl_->up = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up");
    impl_->mix = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix");
    impl_->update = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update");
}

HyperConnection::~HyperConnection() = default;

void HyperConnection::mix(void* cmd_buf,
                          const HyperConnectionConfig& cfg,
                          const HyperConnectionWeights& weights,
                          const void* streams_f16,
                          void* sublayer_input_f16,
                          std::size_t streams_offset,
                          std::size_t sublayer_input_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    const HcParams params = make_params(cfg);
    const NSUInteger stream_elems = cfg.stream_elems();
    ZeroCopyBuffer& scratch = impl_->scratch;

    // 1. xn = grouped RMSNorm(streams) * norm
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->norm_streams];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(streams_f16) offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. lo_inject = down * xn
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->down];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 64;
        const NSUInteger rows = cfg.low_rank + cfg.n_streams;
        [enc dispatchThreadgroups:MTLSizeMake((rows + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    // 3. lo = silu(lo_inject / n_streams)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->silu_scale];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:0];
        [enc setBytes:&params length:sizeof(params) atIndex:1];
        const NSUInteger tg = 256;
        [enc dispatchThreadgroups:MTLSizeMake((cfg.low_rank + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    // 4. gate = up * lo
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->up];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->gate_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 256;
        [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    // 5. mixed = mean_s xn * sigmoid(gate)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->mix];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->gate_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:sublayer_input_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 256;
        [enc dispatchThreadgroups:MTLSizeMake((cfg.d_model + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void HyperConnection::update(void* cmd_buf,
                             const HyperConnectionConfig& cfg,
                             const HyperConnectionWeights& weights,
                             void* streams_f16,
                             const void* sublayer_out_f16,
                             std::size_t streams_offset,
                             std::size_t sublayer_out_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    const HcParams params = make_params(cfg);
    const NSUInteger stream_elems = cfg.stream_elems();
    ZeroCopyBuffer& scratch = impl_->scratch;

    // 1. xn = grouped RMSNorm(streams) * norm
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->norm_streams];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. lo_inject = down * xn (only the inject rows are consumed here)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->down];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 64;
        const NSUInteger rows = cfg.low_rank + cfg.n_streams;
        [enc dispatchThreadgroups:MTLSizeMake((rows + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    // 3. streams[s][d] += sublayer_out[d] * (2 * sigmoid(inject[s]))
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->update];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 256;
        [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

} // namespace m1infer::metal
