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
    std::uint32_t n_chunks;
    std::uint32_t gate_activation;
    std::uint32_t kv_head_repeat_interleave;
};

constexpr std::uint32_t kGdnChunkSize = 64u;

std::size_t align_up(std::size_t v, std::size_t align) {
    return (v + align - 1) & ~(align - 1);
}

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
    id<MTLComputePipelineState> decode_coalesced_pso = nil;
    id<MTLComputePipelineState> decode_record_pso = nil;
    id<MTLComputePipelineState> rollback_inverse_pso = nil;
    id<MTLComputePipelineState> copy_qkv_extra_pso = nil;
    id<MTLComputePipelineState> scan_pso = nil;
    id<MTLComputePipelineState> prep_pso = nil;
    id<MTLComputePipelineState> wy_scan_pso = nil;
    id<MTLComputePipelineState> rmsnorm_gate_pso = nil;
    ZeroCopyBuffer conv_scratch{16};
    std::size_t conv_scratch_bytes = 16;
    ZeroCopyBuffer o_scratch{16};
    std::size_t o_scratch_bytes = 16;

    void ensure_scratch(std::size_t needed_bytes) {
        if (needed_bytes > conv_scratch_bytes) {
            conv_scratch = ZeroCopyBuffer(needed_bytes);
            conv_scratch_bytes = conv_scratch.size();
        }
    }

    void ensure_o_scratch(std::size_t needed_bytes) {
        if (needed_bytes > o_scratch_bytes) {
            o_scratch = ZeroCopyBuffer(needed_bytes);
            o_scratch_bytes = o_scratch.size();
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
    impl_->decode_coalesced_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_decode_coalesced");
    impl_->decode_record_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_decode_coalesced_record");
    impl_->rollback_inverse_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_rollback_inverse");
    impl_->copy_qkv_extra_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_copy_qkv_extra");
    impl_->scan_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_chunk_scan");
    impl_->prep_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_chunk_prep");
    impl_->wy_scan_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_chunk_scan_wy");
    impl_->rmsnorm_gate_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gdn_rmsnorm_gate");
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

std::size_t GatedDeltaNet::conv_scratch_bytes(const GatedDeltaNetConfig& cfg,
                                             std::uint32_t n_tokens) {
    return static_cast<std::size_t>(n_tokens) * cfg.qkv_dim() * sizeof(float);
}

std::size_t GatedDeltaNet::wy_scratch_bytes(const GatedDeltaNetConfig& cfg,
                                           std::uint32_t n_tokens) {
    const std::uint32_t n_chunks = (n_tokens + kGdnChunkSize - 1u) / kGdnChunkSize;
    const std::size_t qk_bytes = align_up(
        static_cast<std::size_t>(n_tokens) * cfg.n_k_heads * cfg.d_head * sizeof(float), 256);
    const std::size_t uw_bytes = align_up(
        static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * cfg.d_head * sizeof(float), 256);
    const std::size_t a_bytes = align_up(
        static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * kGdnChunkSize * kGdnChunkSize * sizeof(float), 256);
    const std::size_t gamma_bytes = align_up(
        static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(float), 256);
    const std::size_t gamma_tot_bytes = align_up(
        static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * sizeof(float), 256);
    return qk_bytes * 2u + uw_bytes * 2u + a_bytes + gamma_bytes + gamma_tot_bytes;
}

std::size_t GatedDeltaNet::owned_conv_scratch_bytes() const {
    return impl_->conv_scratch_bytes;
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
                                   std::uint32_t n_tokens,
                                   void* wy_scratch_buf,
                                   std::size_t wy_scratch_offset,
                                   std::size_t wy_scratch_capacity,
                                   void* conv_scratch_buf,
                                   std::size_t conv_scratch_offset,
                                   std::size_t conv_scratch_capacity) {
    if (n_tokens == 0) {
        return;
    }
    validate_config(cfg);

    const std::uint32_t qkv_dim = cfg.qkv_dim();
    const std::uint32_t inner_size = cfg.inner_size();
    const std::uint32_t n_chunks = (n_tokens + kGdnChunkSize - 1u) / kGdnChunkSize;
    const float q_scale = (cfg.q_scale == 0.0f)
                              ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head)))
                              : cfg.q_scale;

    const std::size_t scratch_bytes = conv_scratch_bytes(cfg, n_tokens);
    id<MTLBuffer> conv_buf = nil;
    std::size_t conv_base = 0;
    if (conv_scratch_buf != nullptr && conv_scratch_capacity >= conv_scratch_offset + scratch_bytes) {
        conv_buf = (__bridge id<MTLBuffer>)conv_scratch_buf;
        conv_base = conv_scratch_offset;
    } else {
        impl_->ensure_scratch(scratch_bytes);
        conv_buf = (__bridge id<MTLBuffer>)impl_->conv_scratch.native_buffer();
        conv_base = 0;
    }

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
        n_chunks,
        static_cast<std::uint32_t>(cfg.gate_activation),
        cfg.kv_head_repeat_interleave ? 1u : 0u,
    };

    // Pass 1: causal conv1d + SiLU + conv_state update
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->conv1d_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)qkv_f16 offset:qkv_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(conv_weight_f32) offset:conv_weight_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.conv_buffer() offset:0 atIndex:2];
        [enc setBuffer:conv_buf offset:conv_base atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        const NSUInteger threads_per_tg = 256;
        const NSUInteger tg_count = (qkv_dim + threads_per_tg - 1) / threads_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tg_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        se.barrier_if_concurrent();
    }

    if (n_tokens <= 4u) {
        // Decode & small-batch speculative verify (M = 1..4): transposed coalesced
        // zero-barrier recurrence keeps ls[4] in registers across all tokens and
        // fuses state read -> update -> writeback into a single pass.
        const std::size_t o_bytes = static_cast<std::size_t>(n_tokens) * inner_size * sizeof(float);
        impl_->ensure_o_scratch(o_bytes);
        id<MTLBuffer> o_buf = (__bridge id<MTLBuffer>)impl_->o_scratch.native_buffer();

        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->decode_coalesced_pso];
            [enc setBuffer:conv_buf offset:conv_base atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)alpha_f16 offset:alpha_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)beta_f16 offset:beta_offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_a_f32) offset:ssm_a_offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_dt_bias_f32) offset:ssm_dt_bias_offset atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)state.ssm_buffer() offset:0 atIndex:5];
            [enc setBuffer:o_buf offset:0 atIndex:6];
            [enc setBytes:&params length:sizeof(params) atIndex:7];

            // 4 simdgroups (128 threads) per TG, 1 simdgroup per (vh, j).
            constexpr NSUInteger kSgsPerTg = 4;
            const NSUInteger j_tiles = (cfg.d_head + kSgsPerTg - 1) / kSgsPerTg;
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, j_tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * kSgsPerTg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // RMSNorm + gate activation -> out_f16
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->rmsnorm_gate_pso];
            [enc setBuffer:o_buf offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)gate_f16 offset:gate_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_norm_weight_f32) offset:ssm_norm_offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 3u) / 4u, cfg.n_v_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // Prefill (n_tokens > 1): chunkwise parallel WY matrix-form scan (CHUNK_SIZE = 64).
    const std::size_t qk_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_k_heads * cfg.d_head * sizeof(float), 256);
    const std::size_t uw_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * cfg.d_head * sizeof(float), 256);
    const std::size_t a_bytes = align_up(static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * kGdnChunkSize * kGdnChunkSize * sizeof(float), 256);
    const std::size_t gamma_bytes = align_up(static_cast<std::size_t>(n_tokens) * cfg.n_v_heads * sizeof(float), 256);
    const std::size_t gamma_tot_bytes = align_up(static_cast<std::size_t>(n_chunks) * cfg.n_v_heads * sizeof(float), 256);

    const std::size_t off_q = 0;
    const std::size_t off_k = off_q + qk_bytes;
    const std::size_t off_u = off_k + qk_bytes;
    const std::size_t off_w = off_u + uw_bytes;
    const std::size_t off_a = off_w + uw_bytes;
    const std::size_t off_gamma = off_a + a_bytes;
    const std::size_t off_gamma_tot = off_gamma + gamma_bytes;
    const std::size_t wy_bytes = off_gamma_tot + gamma_tot_bytes;

    id<MTLBuffer> wy_buf = nil;
    std::size_t wy_base = 0;
    ZeroCopyBuffer wy_owned;
    if (wy_scratch_buf != nullptr && wy_scratch_capacity >= wy_scratch_offset + wy_bytes) {
        wy_buf = (__bridge id<MTLBuffer>)wy_scratch_buf;
        wy_base = wy_scratch_offset;
    } else {
        wy_owned = ZeroCopyBuffer(wy_bytes);
        wy_buf = (__bridge id<MTLBuffer>)wy_owned.native_buffer();
        wy_base = 0;
    }

    // Pass 2: intra-chunk WY preparation (100% parallel across n_chunks * n_v_heads)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->prep_pso];
        [enc setBuffer:conv_buf offset:conv_base atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)alpha_f16 offset:alpha_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)beta_f16 offset:beta_offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_a_f32) offset:ssm_a_offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_dt_bias_f32) offset:ssm_dt_bias_offset atIndex:4];
        [enc setBuffer:wy_buf offset:wy_base + off_q atIndex:5];
        [enc setBuffer:wy_buf offset:wy_base + off_k atIndex:6];
        [enc setBuffer:wy_buf offset:wy_base + off_u atIndex:7];
        [enc setBuffer:wy_buf offset:wy_base + off_w atIndex:8];
        [enc setBuffer:wy_buf offset:wy_base + off_a atIndex:9];
        [enc setBuffer:wy_buf offset:wy_base + off_gamma atIndex:10];
        [enc setBuffer:wy_buf offset:wy_base + off_gamma_tot atIndex:11];
        [enc setBytes:&params length:sizeof(params) atIndex:12];

        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, cfg.n_v_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        se.barrier_if_concurrent();
    }

    // Pass 3: inter-chunk FP32 state carry + output (n_v_heads * (d_head / 32) TGs)
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->wy_scan_pso];
        [enc setBuffer:wy_buf offset:wy_base + off_q atIndex:0];
        [enc setBuffer:wy_buf offset:wy_base + off_k atIndex:1];
        [enc setBuffer:wy_buf offset:wy_base + off_u atIndex:2];
        [enc setBuffer:wy_buf offset:wy_base + off_w atIndex:3];
        [enc setBuffer:wy_buf offset:wy_base + off_a atIndex:4];
        [enc setBuffer:wy_buf offset:wy_base + off_gamma atIndex:5];
        [enc setBuffer:wy_buf offset:wy_base + off_gamma_tot atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.ssm_buffer() offset:0 atIndex:7];
        [enc setBytes:&params length:sizeof(params) atIndex:8];

        const NSUInteger n_d_tiles = cfg.d_head / 32u;
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, n_d_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        se.barrier_if_concurrent();
    }

    // Pass 4: RMSNorm + SiLU(gate) -> out_f16
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->rmsnorm_gate_pso];
        [enc setBuffer:wy_buf offset:wy_base + off_u atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)gate_f16 offset:gate_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_norm_weight_f32) offset:ssm_norm_offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 3u) / 4u, cfg.n_v_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void GatedDeltaNet::forward_verify_record(void* cmd_buf,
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
                                          std::uint32_t n_tokens,
                                          void* undo_log_buf,
                                          std::size_t k_log_offset,
                                          std::size_t delta_log_offset,
                                          std::size_t g_log_offset,
                                          void* conv_scratch_buf,
                                          std::size_t conv_scratch_offset,
                                          std::size_t conv_scratch_capacity,
                                          void* qkv_extra_buf,
                                          std::size_t qkv_extra_offset) {
    if (n_tokens == 0) {
        return;
    }
    validate_config(cfg);
    if (undo_log_buf == nullptr) {
        throw std::invalid_argument("GatedDeltaNet::forward_verify_record: undo_log_buf cannot be null");
    }

    const std::uint32_t qkv_dim = cfg.qkv_dim();
    const std::uint32_t inner_size = cfg.inner_size();
    const float q_scale = (cfg.q_scale == 0.0f)
                              ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head)))
                              : cfg.q_scale;

    const std::size_t scratch_bytes = conv_scratch_bytes(cfg, n_tokens);
    id<MTLBuffer> conv_buf = nil;
    std::size_t conv_base = 0;
    if (conv_scratch_buf != nullptr && conv_scratch_capacity >= conv_scratch_offset + scratch_bytes) {
        conv_buf = (__bridge id<MTLBuffer>)conv_scratch_buf;
        conv_base = conv_scratch_offset;
    } else {
        impl_->ensure_scratch(scratch_bytes);
        conv_buf = (__bridge id<MTLBuffer>)impl_->conv_scratch.native_buffer();
        conv_base = 0;
    }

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
        1u,
        static_cast<std::uint32_t>(cfg.gate_activation),
        cfg.kv_head_repeat_interleave ? 1u : 0u,
    };

    // Optional Pass 0: capture oldest `max(0, n_tokens - (conv_kernel - 1))`
    // FP16 qkv rows for ReplaySSM conv_state reconstruction without breaking
    // the active compute encoder / joined command buffer.
    const std::uint32_t conv_hist = cfg.conv_kernel > 0 ? (cfg.conv_kernel - 1u) : 0u;
    if (qkv_extra_buf != nullptr && n_tokens > conv_hist) {
        const std::uint32_t extra_elems = (n_tokens - conv_hist) * qkv_dim;
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->copy_qkv_extra_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)qkv_f16 offset:qkv_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)qkv_extra_buf offset:qkv_extra_offset atIndex:1];
        [enc setBytes:&extra_elems length:sizeof(extra_elems) atIndex:2];
        const NSUInteger threads_per_tg = 256;
        const NSUInteger tg_count = (extra_elems + threads_per_tg - 1u) / threads_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tg_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        se.barrier_if_concurrent();
    }

    // Pass 1: causal conv1d + SiLU + conv_state update
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->conv1d_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)qkv_f16 offset:qkv_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(conv_weight_f32) offset:conv_weight_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.conv_buffer() offset:0 atIndex:2];
        [enc setBuffer:conv_buf offset:conv_base atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        const NSUInteger threads_per_tg = 256;
        const NSUInteger tg_count = (qkv_dim + threads_per_tg - 1) / threads_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tg_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        se.barrier_if_concurrent();
    }

    // Pass 2: coalesced recurrence + undo log capture (k_n, delta, exp_g)
    const std::size_t o_bytes = static_cast<std::size_t>(n_tokens) * inner_size * sizeof(float);
    impl_->ensure_o_scratch(o_bytes);
    id<MTLBuffer> o_buf = (__bridge id<MTLBuffer>)impl_->o_scratch.native_buffer();
    id<MTLBuffer> undo_buf = (__bridge id<MTLBuffer>)undo_log_buf;

    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->decode_record_pso];
        [enc setBuffer:conv_buf offset:conv_base atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)alpha_f16 offset:alpha_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)beta_f16 offset:beta_offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_a_f32) offset:ssm_a_offset atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_dt_bias_f32) offset:ssm_dt_bias_offset atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.ssm_buffer() offset:0 atIndex:5];
        [enc setBuffer:o_buf offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc setBuffer:undo_buf offset:k_log_offset atIndex:8];
        [enc setBuffer:undo_buf offset:delta_log_offset atIndex:9];
        [enc setBuffer:undo_buf offset:g_log_offset atIndex:10];

        constexpr NSUInteger kSgsPerTg = 4;
        const NSUInteger j_tiles = (cfg.d_head + kSgsPerTg - 1) / kSgsPerTg;
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, j_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(32 * kSgsPerTg, 1, 1)];
        se.barrier_if_concurrent();
    }

    // Pass 3: RMSNorm + gate activation -> out_f16
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->rmsnorm_gate_pso];
        [enc setBuffer:o_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)gate_f16 offset:gate_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(ssm_norm_weight_f32) offset:ssm_norm_offset atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_f16 offset:out_offset atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 3u) / 4u, cfg.n_v_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void GatedDeltaNet::rollback_inverse(void* cmd_buf,
                                     const GatedDeltaNetConfig& cfg,
                                     GatedDeltaNetState& state,
                                     void* undo_log_buf,
                                     std::size_t k_log_offset,
                                     std::size_t delta_log_offset,
                                     std::size_t g_log_offset,
                                     std::uint32_t n_verify,
                                     std::uint32_t accepted) {
    if (accepted >= n_verify || n_verify == 0) {
        return;
    }
    validate_config(cfg);
    if (undo_log_buf == nullptr) {
        throw std::invalid_argument("GatedDeltaNet::rollback_inverse: undo_log_buf cannot be null");
    }

    GdnParams params{
        cfg.n_k_heads,
        cfg.n_v_heads,
        cfg.d_head,
        cfg.conv_kernel,
        n_verify,
        cfg.qkv_dim(),
        cfg.inner_size(),
        cfg.norm_eps,
        cfg.l2_eps,
        (cfg.q_scale == 0.0f) ? (1.0f / std::sqrt(static_cast<float>(cfg.d_head))) : cfg.q_scale,
        cfg.ssm_a_is_log ? 1u : 0u,
        1u,
        static_cast<std::uint32_t>(cfg.gate_activation),
        cfg.kv_head_repeat_interleave ? 1u : 0u,
    };

    id<MTLBuffer> undo_buf = (__bridge id<MTLBuffer>)undo_log_buf;
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->rollback_inverse_pso];
    [enc setBuffer:undo_buf offset:k_log_offset atIndex:0];
    [enc setBuffer:undo_buf offset:delta_log_offset atIndex:1];
    [enc setBuffer:undo_buf offset:g_log_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)state.ssm_buffer() offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc setBytes:&accepted length:sizeof(accepted) atIndex:5];

    constexpr NSUInteger kSgsPerTg = 4;
    const NSUInteger j_tiles = (cfg.d_head + kSgsPerTg - 1) / kSgsPerTg;
    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_v_heads, j_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * kSgsPerTg, 1, 1)];
}

} // namespace m1infer::metal
