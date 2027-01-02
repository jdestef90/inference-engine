#include <m1infer/metal/lfm2_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>

#include "scoped_encoder.hpp"

#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct Lfm2ShortConvParams {
    std::uint32_t hidden_size;
    std::uint32_t kernel_width;
    std::uint32_t n_tokens;
    std::uint32_t flags;
};

} // namespace

struct Lfm2Kernels::Impl {
    id<MTLComputePipelineState> shortconv = nil;
};

Lfm2Kernels::Lfm2Kernels(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("Lfm2Kernels: device must not be null");
    }
    impl_->shortconv =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("lfm2_shortconv");
    if (impl_->shortconv == nil) {
        throw std::runtime_error("Lfm2Kernels: failed to load pipeline 'lfm2_shortconv'");
    }
}

Lfm2Kernels::~Lfm2Kernels() = default;

std::size_t Lfm2Kernels::conv_state_bytes(std::uint32_t hidden_size,
                                          std::uint32_t kernel_width) {
    if (kernel_width == 0u || kernel_width > kMaxKernelWidth) {
        throw std::invalid_argument("Lfm2Kernels::conv_state_bytes: kernel_width must be in [1, 8]");
    }
    return static_cast<std::size_t>(kernel_width - 1u) *
           static_cast<std::size_t>(hidden_size) * sizeof(float);
}

void Lfm2Kernels::encode_shortconv(void* encoder_or_cb,
                                   const void* in_proj_buf,
                                   std::size_t in_proj_offset,
                                   const void* conv_weight_buf,
                                   std::size_t conv_weight_offset,
                                   void* conv_state_buf,
                                   std::size_t conv_state_offset,
                                   void* out_buf,
                                   std::size_t out_offset,
                                   std::uint32_t hidden_size,
                                   std::uint32_t n_tokens,
                                   std::uint32_t kernel_width,
                                   bool io_is_f16) {
    if (encoder_or_cb == nullptr || in_proj_buf == nullptr || conv_weight_buf == nullptr ||
        conv_state_buf == nullptr || out_buf == nullptr) {
        throw std::invalid_argument("Lfm2Kernels::encode_shortconv: null buffer/encoder");
    }
    if (kernel_width == 0u || kernel_width > kMaxKernelWidth) {
        throw std::invalid_argument("Lfm2Kernels::encode_shortconv: kernel_width must be in [1, 8]");
    }
    if (hidden_size == 0u || n_tokens == 0u) {
        return;
    }

    const Lfm2ShortConvParams params{
        .hidden_size = hidden_size,
        .kernel_width = kernel_width,
        .n_tokens = n_tokens,
        .flags = io_is_f16 ? 1u : 0u,
    };

    detail::ScopedComputeEncoder scoped(encoder_or_cb);
    id<MTLComputeCommandEncoder> enc = scoped.enc;
    [enc setComputePipelineState:impl_->shortconv];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(in_proj_buf)
            offset:in_proj_offset
           atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(conv_weight_buf)
            offset:conv_weight_offset
           atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)conv_state_buf
            offset:conv_state_offset
           atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out_buf
            offset:out_offset
           atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];

    const NSUInteger max_tg = std::min<NSUInteger>(impl_->shortconv.maxTotalThreadsPerThreadgroup, 256u);
    const NSUInteger tg = std::min<NSUInteger>(hidden_size, max_tg);
    [enc dispatchThreads:MTLSizeMake(hidden_size, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

} // namespace m1infer::metal
