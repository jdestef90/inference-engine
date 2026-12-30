#import <Metal/Metal.h>

#include <m1infer/metal/ple.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct alignas(16) PleRowParams {
    std::uint32_t n_tokens;
    std::uint32_t n_heads;
    std::uint32_t ngram_size;
    std::uint32_t heads_per_ngram;
    std::uint32_t eos_token_id;
    std::uint32_t table_rows;
};

struct alignas(16) PleGatherParams {
    std::uint32_t n_tokens;
    std::uint32_t n_heads;
    std::uint32_t embd_per_head;
};

struct alignas(16) PleNormParams {
    std::uint32_t n_tokens;
    std::uint32_t n_embd;
    std::uint32_t n_streams;
    float eps;
};

struct alignas(16) PleMatvecParams {
    std::uint32_t n_tokens;
    std::uint32_t n_in;
    std::uint32_t n_out;
    std::uint32_t weight_type;
};

struct alignas(16) PleConvParams {
    std::uint32_t n_tokens;
    std::uint32_t hc_dim;
    std::uint32_t conv_kernel;
    std::uint32_t dilation;
    std::uint32_t history;
    std::uint32_t weight_type;
};

struct alignas(16) PleAddParams {
    std::uint32_t count;
};

void validate(const PleConfig& cfg) {
    if (cfg.n_heads == 0 || cfg.embd_per_head == 0 || cfg.n_streams == 0) {
        throw std::invalid_argument("PLE: n_heads, embd_per_head and n_streams must be > 0");
    }
    if (cfg.ngram_size < 2 || cfg.heads_per_ngram == 0 ||
        cfg.n_heads > (cfg.ngram_size - 1) * cfg.heads_per_ngram) {
        throw std::invalid_argument(
            "PLE: n_heads must fit (ngram_size - 1) * heads_per_ngram");
    }
    if (cfg.conv_kernel == 0) {
        throw std::invalid_argument("PLE: conv_kernel must be > 0");
    }
    if (cfg.table_rows == 0) {
        throw std::invalid_argument("PLE: table_rows must be > 0");
    }
}

std::uint32_t ceil_div(std::uint32_t n, std::uint32_t d) {
    return (n + d - 1) / d;
}

} // namespace

PleConvState::PleConvState() = default;

PleConvState::PleConvState(const PleConfig& cfg) : cfg_(cfg) {
    const std::size_t rows = cfg.conv_history();
    bytes_ = rows * cfg.hc_dim() * sizeof(float);
    if (bytes_ > 0) {
        state_ = ZeroCopyBuffer(bytes_);
        std::memset(state_.contents(), 0, bytes_);
    }
}

void PleConvState::zero() {
    if (bytes_ > 0 && state_.valid()) {
        std::memset(state_.contents(), 0, bytes_);
    }
}

void PleConvState::copy_from(const PleConvState& src) {
    if (bytes_ != src.bytes_) {
        throw std::invalid_argument("PleConvState::copy_from: state shape mismatch");
    }
    if (bytes_ > 0) {
        std::memcpy(state_.contents(), src.state_.contents(), bytes_);
    }
}

PleConvState PleConvState::clone() const {
    PleConvState out;
    out.cfg_ = cfg_;
    out.bytes_ = bytes_;
    if (bytes_ > 0) {
        out.state_ = ZeroCopyBuffer(bytes_);
        std::memcpy(out.state_.contents(), state_.contents(), bytes_);
    }
    return out;
}

struct Ple::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> rows_pso = nil;
    id<MTLComputePipelineState> gather_f32_pso = nil;
    id<MTLComputePipelineState> gather_f16_pso = nil;
    id<MTLComputePipelineState> gather_iq4_nl_pso = nil;
    id<MTLComputePipelineState> matvec_pso = nil;
    id<MTLComputePipelineState> matvec_small_m_pso = nil;
    id<MTLComputePipelineState> gemm_pso = nil;
    id<MTLComputePipelineState> gate_pso = nil;
    id<MTLComputePipelineState> gated_norm_pso = nil;
    id<MTLComputePipelineState> conv1d_pso = nil;
    id<MTLComputePipelineState> conv_state_pso = nil;
    id<MTLComputePipelineState> residual_add_pso = nil;
};

Ple::Ple(void* device, ShaderRuntime& runtime) : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("PLE: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->queue = [impl_->device newCommandQueue];
    if (impl_->queue == nil) {
        throw std::runtime_error("PLE: failed to create Metal command queue");
    }
    impl_->rows_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_rows");
    impl_->gather_f32_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gather_f32");
    impl_->gather_f16_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gather_f16");
    impl_->gather_iq4_nl_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gather_iq4_nl");
    impl_->matvec_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_matvec");
    impl_->matvec_small_m_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_matvec_small_m");
    impl_->gemm_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gemm");
    impl_->gate_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gate");
    impl_->gated_norm_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_gated_norm");
    impl_->conv1d_pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_conv1d");
    impl_->conv_state_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_conv_state");
    impl_->residual_add_pso =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("ple_residual_add");
}

Ple::~Ple() = default;

void* Ple::new_command_buffer() {
    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    if (cmd == nil) {
        throw std::runtime_error("PLE: commandBuffer returned nil");
    }
    return (__bridge_retained void*)cmd;
}

void Ple::commit_and_wait(void* command_buffer) {
    if (command_buffer == nullptr) {
        return;
    }
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)command_buffer;
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        std::string msg = "PLE: Metal command buffer failed";
        if (cmd.error != nil) {
            msg += ": ";
            msg += cmd.error.localizedDescription.UTF8String;
        }
        throw std::runtime_error(msg);
    }
}

void Ple::encode_rows(void* cmd_buf,
                      const void* tokens, std::size_t tokens_offset,
                      const void* multipliers, std::size_t multipliers_offset,
                      const void* head_offsets, std::size_t head_offsets_offset,
                      const void* head_vocab, std::size_t head_vocab_offset,
                      void* rows_out, std::size_t rows_offset,
                      const PleConfig& cfg,
                      std::uint32_t n_tokens) {
    validate(cfg);
    // The gather kernels index rows by embd_per_head, so the embedding width
    // must be a whole number of 32-value quant blocks.
    if ((cfg.embd_per_head % 32) != 0) {
        throw std::invalid_argument("PLE: embd_per_head must be a multiple of 32");
    }
    if (n_tokens == 0) {
        return;
    }
    PleRowParams params{
        n_tokens, cfg.n_heads, cfg.ngram_size, cfg.heads_per_ngram,
        cfg.eos_token_id, cfg.table_rows,
    };
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->rows_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(tokens) offset:tokens_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(multipliers) offset:multipliers_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(head_offsets) offset:head_offsets_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(head_vocab) offset:head_vocab_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)rows_out offset:rows_offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];

    const std::uint32_t total = cfg.n_heads * n_tokens;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total, 256u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Ple::encode_gather(void* cmd_buf,
                        PleTableType table_type,
                        const void* table, std::size_t table_offset,
                        const void* rows, std::size_t rows_offset,
                        void* out, std::size_t out_offset,
                        const PleConfig& cfg,
                        std::uint32_t n_tokens) {
    validate(cfg);
    if ((cfg.embd_per_head % 32) != 0) {
        throw std::invalid_argument("PLE: embd_per_head must be a multiple of 32");
    }
    if (n_tokens == 0) {
        return;
    }
    PleGatherParams params{n_tokens, cfg.n_heads, cfg.embd_per_head};
    id<MTLComputePipelineState> pso = nil;
    switch (table_type) {
        case PleTableType::F32: pso = impl_->gather_f32_pso; break;
        case PleTableType::F16: pso = impl_->gather_f16_pso; break;
        case PleTableType::IQ4_NL: pso = impl_->gather_iq4_nl_pso; break;
    }
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(table) offset:table_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(rows) offset:rows_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    const std::uint32_t total = n_tokens * cfg.n_heads * cfg.embd_per_head;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total, 256u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Ple::encode_matvec(void* cmd_buf,
                        PleWeightType weight_type,
                        const void* w, std::size_t w_offset,
                        const void* x, std::size_t x_offset,
                        void* y, std::size_t y_offset,
                        std::uint32_t n_in,
                        std::uint32_t n_out,
                        std::uint32_t n_tokens) {
    if (n_in == 0 || n_out == 0 || n_tokens == 0) {
        return;
    }
    PleMatvecParams params{n_tokens, n_in, n_out, static_cast<std::uint32_t>(weight_type)};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (n_tokens > 8u) {
        [enc setComputePipelineState:impl_->gemm_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w) offset:w_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x) offset:x_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:y_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_out, 64u), ceil_div(n_tokens, 64u), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (n_tokens > 1u) {
        [enc setComputePipelineState:impl_->matvec_small_m_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w) offset:w_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x) offset:x_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)y offset:y_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_out, 4u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:impl_->matvec_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w) offset:w_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x) offset:x_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:y_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(n_out, 4u), n_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Ple::encode_gate(void* cmd_buf,
                      const void* key, std::size_t key_offset,
                      const void* x, std::size_t x_offset,
                      const void* norm_key, std::size_t norm_key_offset,
                      const void* norm_query, std::size_t norm_query_offset,
                      void* gate, std::size_t gate_offset,
                      const PleConfig& cfg,
                      std::uint32_t n_tokens) {
    validate(cfg);
    if (n_tokens == 0) {
        return;
    }
    PleNormParams params{n_tokens, cfg.stream_width(), cfg.n_streams, cfg.norm_eps};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->gate_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(key) offset:key_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x) offset:x_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(norm_key) offset:norm_key_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(norm_query) offset:norm_query_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:gate_offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];

    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams * n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Ple::encode_gated_norm(void* cmd_buf,
                            const void* value, std::size_t value_offset,
                            const void* gate, std::size_t gate_offset,
                            const void* norm_conv, std::size_t norm_conv_offset,
                            void* gated, std::size_t gated_offset,
                            void* conv_in, std::size_t conv_in_offset,
                            const PleConfig& cfg,
                            std::uint32_t n_tokens) {
    validate(cfg);
    if (n_tokens == 0) {
        return;
    }
    PleNormParams params{n_tokens, cfg.stream_width(), cfg.n_streams, cfg.norm_eps};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->gated_norm_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(value) offset:value_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(gate) offset:gate_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(norm_conv) offset:norm_conv_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)gated offset:gated_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_in offset:conv_in_offset atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:5];

    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams * n_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Ple::encode_conv1d(void* cmd_buf,
                        const void* in, std::size_t in_offset,
                        PleWeightType weight_type,
                        const void* w, std::size_t w_offset,
                        PleConvState& state,
                        void* out, std::size_t out_offset,
                        const PleConfig& cfg,
                        std::uint32_t n_tokens) {
    validate(cfg);
    if (n_tokens == 0) {
        return;
    }
    if (state.bytes() <
        static_cast<std::size_t>(cfg.conv_history()) * cfg.hc_dim() * sizeof(float)) {
        throw std::invalid_argument("PLE: conv state is smaller than the conv history");
    }
    PleConvParams params{
        n_tokens,          cfg.hc_dim(),      cfg.conv_kernel,
        cfg.ngram_size,    cfg.conv_history(), static_cast<std::uint32_t>(weight_type),
    };
    const std::uint32_t total = cfg.hc_dim() * n_tokens;
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->conv1d_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(in) offset:in_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w) offset:w_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.buffer() offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)out offset:out_offset atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total, 256u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (params.history > 0) {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->conv_state_pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(in) offset:in_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)state.buffer() offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void Ple::encode_residual_add(void* cmd_buf,
                              void* x, std::size_t x_offset,
                              const void* gated, std::size_t gated_offset,
                              const void* conv, std::size_t conv_offset,
                              std::uint32_t count) {
    if (count == 0) {
        return;
    }
    PleAddParams params{count};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->residual_add_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:x_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(gated) offset:gated_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(conv) offset:conv_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(count, 256u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace m1infer::metal
