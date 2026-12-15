#import <Metal/Metal.h>

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct alignas(16) GdnParams {
    std::uint32_t n_k_heads;
    std::uint32_t n_v_heads;
    std::uint32_t d_head;
    std::uint32_t conv_kernel;
    std::uint32_t n_tokens;
    std::uint32_t qkv_dim;
    std::uint32_t inner_size;
    float norm_eps;
    float l2_eps;
    float q_scale;
    std::uint32_t ssm_a_is_log;
};

void validate_config(const GatedDeltaNetConfig& cfg) {
    if (cfg.n_k_heads == 0 || cfg.n_v_heads == 0 || (cfg.n_v_heads % cfg.n_k_heads) != 0) {
        throw std::invalid_argument("GatedDeltaNet: n_v_heads must be a positive multiple of n_k_heads");
    }
    if (cfg.d_head == 0 || cfg.d_head > 128 || (cfg.d_head % 32) != 0) {
        throw std::invalid_argument("GatedDeltaNet: d_head must be a positive multiple of 32 <= 128");
    }
    if (cfg.conv_kernel == 0) {
        throw std::invalid_argument("GatedDeltaNet: conv_kernel must be > 0");
    }
}

} // namespace

GatedDeltaNetState::GatedDeltaNetState(const GatedDeltaNetConfig& cfg)
    : cfg_(cfg),
      conv_bytes_((validate_config(cfg),
                   static_cast<std::size_t>(cfg.conv_history_len()) * cfg.qkv_dim() * sizeof(float))),
      ssm_bytes_(static_cast<std::size_t>(cfg.n_v_heads) * cfg.d_head * cfg.d_head * sizeof(float)),
      conv_state_(conv_bytes_ > 0 ? conv_bytes_ : 16),
      ssm_state_(ssm_bytes_) {
    zero();
}

void GatedDeltaNetState::zero() {
    if (conv_state_.valid() && conv_bytes_ > 0) {
        std::memset(conv_state_.contents(), 0, conv_bytes_);
    }
    if (ssm_state_.valid() && ssm_bytes_ > 0) {
        std::memset(ssm_state_.contents(), 0, ssm_bytes_);
    }
}

void GatedDeltaNetState::copy_from(const GatedDeltaNetState& src) {
    if (conv_bytes_ != src.conv_bytes_ || ssm_bytes_ != src.ssm_bytes_) {
        throw std::invalid_argument("GatedDeltaNetState::copy_from: state shape mismatch");
    }
    if (conv_bytes_ > 0) {
        std::memcpy(conv_state_.contents(), src.conv_state_.contents(), conv_bytes_);
    }
    if (ssm_bytes_ > 0) {
        std::memcpy(ssm_state_.contents(), src.ssm_state_.contents(), ssm_bytes_);
    }
}

GatedDeltaNetState GatedDeltaNetState::clone() const {
    GatedDeltaNetState out(cfg_);
    out.copy_from(*this);
    return out;
}

struct GatedDeltaNet::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> conv1d_pso = nil;
    id<MTLComputePipelineState> scan_pso = nil;
    ZeroCopyBuffer conv_scratch{16};
    std::size_t conv_scratch_bytes = 16;

    void ensure_scratch(std::size_t needed_bytes) {
        if (needed_bytes > conv_scratch_bytes) {
            conv_scratch = ZeroCopyBuffer(needed_bytes);
            conv_scratch_bytes = conv_scratch.size();
        }
    }
};

GatedDeltaNet::GatedDeltaNet(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("GatedDeltaNet: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->conv1d_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_conv1d_silu");
    impl_->scan_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_chunk_scan");
}

GatedDeltaNet::~GatedDeltaNet() = default;

void GatedDeltaNet::forward(void* cmd_buf,
                            const GatedDeltaNetConfig& cfg,
                            void* qkv_f16,
                            void* alpha_f16,
                            void* beta_f16,
                            void* gate_f16,
                            void* conv_weight_f32,
                            void* ssm_a_f32,
                            void* ssm_dt_bias_f32,
                            void* ssm_norm_weight_f32,
                            GatedDeltaNetState& state,
                            void* out_f16,
                            std::uint32_t n_tokens) {
    forward_offset(cmd_buf, cfg,
                   qkv_f16, 0, alpha_f16, 0, beta_f16, 0, gate_f16, 0,
                   conv_weight_f32, 0, ssm_a_f32, 0, ssm_dt_bias_f32, 0,
                   ssm_norm_weight_f32, 0, state, out_f16, 0, n_tokens);
}

void GatedDeltaNet::forward_offset(void* cmd_buf,
                                   const GatedDeltaNetConfig& cfg,
                                   void* qkv_f16, std::size_t qkv_offset,
                                   void* alpha_f16, std::size_t alpha_offset,
                                   void* beta_f16, std::size_t beta_offset,
                                   void* gate_f16, std::size_t gate_offset,
                                   const void* conv_weight_f32, std::size_t conv_weight_offset,
                                   const void* ssm_a_f32, std::size_t ssm_a_offset,
                                   const void* ssm_dt_bias_f32, std::size_t ssm_dt_bias_offset,
                                   const void* ssm_norm_weight_f32, std::size_t ssm_norm_offset,
                                   GatedDeltaNetState& state,
                                   void* out_f16, std::size_t out_offset,
                                   std::uint32_t n_tokens) {
    if (n_tokens == 0) {
        return;
    }
    validate_config(cfg);

    const std::uint32_t qkv_dim = cfg.qkv_dim();
    const std::uint32_t inner_size = cfg.inner_size();
    const float q_scale = (cfg.q_scale == 0.0f)
                              ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head)))
                              : cfg.q_scale;

    const std::size_t scratch_bytes = static_cast<std::size_t>(n_tokens) * qkv_dim * sizeof(float);
    impl_->ensure_scratch(scratch_bytes);

    GdnParams params{
        cfg.n_k_heads,
        cfg.n_v_heads,
        cfg.d_head,
        cfg.conv_kernel,
        n_tokens,
        qkv_dim,
        inner_size,
        cfg.norm_eps,
        cfg.l2_eps,
        q_scale,
        cfg.ssm_a_is_log ? 1u : 0u,
    };

    // Pass 1: causal conv1d + SiLU + conv_state update
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->conv1d_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)qkv_f16 offset:qkv_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(conv_weight_f32) offset:conv_weight_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.conv_buffer() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->conv_scratch.native_buffer() offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        const NSUInteger threads_per_tg = 256;
        const NSUInteger tg_count = (qkv_dim + threads_per_tg - 1) / threads_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tg_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
    }

    // Pass 2: fused chunkwise GatedDeltaNet scan + RMSNorm + SiLU(gate)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->scan_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)impl_->conv_scratch.native_buffer() offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)alpha_f16 offset:alpha_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)beta_f16 offset:beta_offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)gate_f16 offset:gate_offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_a_f32) offset:ssm_a_offset atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_dt_bias_f32) offset:ssm_dt_bias_offset atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_norm_weight_f32) offset:ssm_norm_offset atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.ssm_buffer() offset:0 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];

        // One threadgroup per V head, 512 threads (4 threads per d_head=128 column).
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
}

} // namespace m1infer::metal
