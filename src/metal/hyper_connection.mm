#import <Metal/Metal.h>

#include <m1infer/metal/dispatch_counters.hpp>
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
    if ((cfg.n_streams * cfg.d_model) % 32u != 0u) {
        throw std::invalid_argument(
            "HyperConnection: n_streams * d_model must be a multiple of 32");
    }
    if (weights.weight_type == HyperConnectionWeightType::Q8_0 &&
        ((cfg.n_streams * cfg.d_model) % (32u * 32u) != 0u || cfg.low_rank % 32u != 0u)) {
        throw std::invalid_argument(
            "HyperConnection: Q8_0 weights need stream_elems a multiple of 1024 and "
            "low_rank a multiple of 32");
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
    id<MTLComputePipelineState> down_q8_0 = nil;
    id<MTLComputePipelineState> silu_scale = nil;
    id<MTLComputePipelineState> up = nil;
    id<MTLComputePipelineState> up_q8_0 = nil;
    id<MTLComputePipelineState> mix = nil;
    id<MTLComputePipelineState> update = nil;
    id<MTLComputePipelineState> up_mix = nil;
    id<MTLComputePipelineState> up_mix_q8_0 = nil;
    id<MTLComputePipelineState> update_fused = nil;
    id<MTLComputePipelineState> update_fused_q8_0 = nil;

    // Limits shared with the fused kernels in shaders/hyper_connection.metal.
    static constexpr std::uint32_t kFusedThreads = 1024;
    static constexpr std::uint32_t kMaxFusedStreams = 4;
    static constexpr std::uint32_t kMaxFusedLowRank = 2048;

    // xn [n_streams * d_model] F32, gate [n_streams * d_model] F32,
    // lo_inject [low_rank + n_streams] F32.
    ZeroCopyBuffer scratch{16};
    std::size_t scratch_bytes = 16;
    std::size_t gate_offset = 0;
    std::size_t lo_offset = 0;

    // Set by mix()/mix_fused(), consumed by update_from_mix(): the normalized
    // input and lo_inject are still in `scratch` and the residual streams have
    // not been touched since, so update() can skip its norm + down dispatches.
    bool mix_pending = false;
    HyperConnectionConfig pending_cfg{};
    HyperConnectionWeights pending_weights{};
    const void* pending_streams = nullptr;
    std::size_t pending_streams_offset = 0;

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

    // The fused kernels only cover the geometry the shaders were written for
    // (1024-thread threadgroups, four streams, low_rank within the staged
    // array); anything else keeps the multi-dispatch path.
    bool can_fuse(const HyperConnectionConfig& cfg,
                  const id<MTLComputePipelineState>& pipeline) const {
        return pipeline != nil && cfg.n_streams <= kMaxFusedStreams &&
               cfg.low_rank <= kMaxFusedLowRank &&
               pipeline.maxTotalThreadsPerThreadgroup >= kFusedThreads;
    }

    void encode_mix(void* cmd, const HyperConnectionConfig& cfg,
                    const HyperConnectionWeights& weights, const void* streams_f16,
                    void* sublayer_input_f16, std::size_t streams_offset,
                    std::size_t sublayer_input_offset, bool fused) {
        const HcParams params = make_params(cfg);
        const NSUInteger stream_elems = cfg.stream_elems();
        const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;

        // 1. xn = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:norm_streams];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(streams_f16) offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. lo_inject = down * xn
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? down_q8_0 : down];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 32;
            const NSUInteger rows = cfg.low_rank + cfg.n_streams;
            // Each row is walked by one SIMD group (32 lanes).
            const NSUInteger threads = rows * 32u;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((threads + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }

        // 3. The mix tail: silu -> up -> mix, either fused into one wide
        //    kernel or as the three standalone dispatches.
        if (fused && can_fuse(cfg, q8 ? up_mix_q8_0 : up_mix)) {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:(q8 ? up_mix_q8_0 : up_mix)];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:weights.up_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:sublayer_input_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            // One threadgroup per 256 channels, 1024 threads each.
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.d_model + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kFusedThreads, 1, 1)];
            return;
        }

        // 3a. lo = silu(lo_inject / n_streams)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:silu_scale];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBytes:&params length:sizeof(params) atIndex:1];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.low_rank + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }

        // 3b. gate = up * lo
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? up_q8_0 : up];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:weights.up_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:gate_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }

        // 3c. mixed = mean_s xn * sigmoid(gate)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:mix];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:gate_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:sublayer_input_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.d_model + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }

    void encode_update(void* cmd, const HyperConnectionConfig& cfg,
                       const HyperConnectionWeights& weights, void* streams_f16,
                       const void* sublayer_out_f16, std::size_t streams_offset,
                       std::size_t sublayer_out_offset, bool fused) {
        const HcParams params = make_params(cfg);
        const NSUInteger stream_elems = cfg.stream_elems();
        const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;

        if (fused && can_fuse(cfg, q8 ? update_fused_q8_0 : update_fused)) {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:(q8 ? update_fused_q8_0 : update_fused)];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kFusedThreads, 1, 1)];
            return;
        }

        // 1. xn = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:norm_streams];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. lo_inject = down * xn (only the inject rows are consumed here)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? down_q8_0 : down];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 32;
            const NSUInteger rows = cfg.low_rank + cfg.n_streams;
            // Each row is walked by one SIMD group (32 lanes).
            const NSUInteger threads = rows * 32u;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((threads + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }

        // 3. streams[s][d] += sublayer_out[d] * (2 * sigmoid(inject[s]))
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:update];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }

    void mark_mix_pending(const HyperConnectionConfig& cfg,
                          const HyperConnectionWeights& weights,
                          const void* streams_f16, std::size_t streams_offset) {
        mix_pending = true;
        pending_cfg = cfg;
        pending_weights = weights;
        pending_streams = streams_f16;
        pending_streams_offset = streams_offset;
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
    impl_->down_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_down_q8_0");
    impl_->silu_scale = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_silu_scale");
    impl_->up = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up");
    impl_->up_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_q8_0");
    impl_->mix = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix");
    impl_->update = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update");
    impl_->up_mix = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_mix");
    impl_->up_mix_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_mix_q8_0");
    impl_->update_fused =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update_fused");
    impl_->update_fused_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update_fused_q8_0");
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
    impl_->encode_mix(cmd_buf, cfg, weights, streams_f16, sublayer_input_f16, streams_offset,
                      sublayer_input_offset, /*fused=*/false);
    impl_->mark_mix_pending(cfg, weights, streams_f16, streams_offset);
}

void HyperConnection::mix_fused(void* cmd_buf,
                                const HyperConnectionConfig& cfg,
                                const HyperConnectionWeights& weights,
                                const void* streams_f16,
                                void* sublayer_input_f16,
                                std::size_t streams_offset,
                                std::size_t sublayer_input_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->encode_mix(cmd_buf, cfg, weights, streams_f16, sublayer_input_f16, streams_offset,
                      sublayer_input_offset, /*fused=*/true);
    impl_->mark_mix_pending(cfg, weights, streams_f16, streams_offset);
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
    impl_->mix_pending = false;
    impl_->encode_update(cmd_buf, cfg, weights, streams_f16, sublayer_out_f16, streams_offset,
                         sublayer_out_offset, /*fused=*/false);
}

void HyperConnection::update_fused(void* cmd_buf,
                                   const HyperConnectionConfig& cfg,
                                   const HyperConnectionWeights& weights,
                                   void* streams_f16,
                                   const void* sublayer_out_f16,
                                   std::size_t streams_offset,
                                   std::size_t sublayer_out_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->mix_pending = false;
    impl_->encode_update(cmd_buf, cfg, weights, streams_f16, sublayer_out_f16, streams_offset,
                         sublayer_out_offset, /*fused=*/true);
}

void HyperConnection::update_from_mix(void* cmd_buf,
                                      const HyperConnectionConfig& cfg,
                                      const HyperConnectionWeights& weights,
                                      void* streams_f16,
                                      const void* sublayer_out_f16,
                                      std::size_t streams_offset,
                                      std::size_t sublayer_out_offset) {
    validate(cfg, weights);
    if (!impl_->mix_pending || impl_->pending_streams != streams_f16 ||
        impl_->pending_streams_offset != streams_offset ||
        impl_->pending_cfg.n_streams != cfg.n_streams ||
        impl_->pending_cfg.d_model != cfg.d_model ||
        impl_->pending_cfg.low_rank != cfg.low_rank ||
        impl_->pending_weights.down_inject_weight != weights.down_inject_weight ||
        impl_->pending_weights.down_inject_weight_offset != weights.down_inject_weight_offset) {
        throw std::logic_error(
            "HyperConnection: update_from_mix requires an immediately preceding mix "
            "on the same streams");
    }
    impl_->mix_pending = false;
    const HcParams params = make_params(cfg);
    const NSUInteger stream_elems = cfg.stream_elems();
    ZeroCopyBuffer& scratch = impl_->scratch;

    // streams[s][d] += sublayer_out[d] * (2 * sigmoid(lo_inject[R + s] / S)).
    // lo_inject comes from the preceding mix(); the streams are unchanged since.
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->update];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 256;
        count_dispatch();
        [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

} // namespace m1infer::metal
