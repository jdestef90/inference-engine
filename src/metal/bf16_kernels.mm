#import <Metal/Metal.h>

#include <m1infer/metal/bf16_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#include <cstdint>
#include <stdexcept>

namespace m1infer::metal {

namespace {

struct bf16_Params {
    std::uint32_t count;
};

struct bf16_MatmulParams {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
};

constexpr NSUInteger kBf16Threads = 256;

NSUInteger group_count(NSUInteger total, NSUInteger tg) {
    return (total + tg - 1) / tg;
}

} // namespace

struct Bf16Kernels::Impl {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> to_bf16 = nil;
    id<MTLComputePipelineState> to_f32 = nil;
    id<MTLComputePipelineState> matmul = nil;
};

Bf16Kernels::Bf16Kernels(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("Bf16Kernels: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->to_bf16 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("bf16_cvt_f32_to_bf16");
    impl_->to_f32 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("bf16_cvt_bf16_to_f32");
    impl_->matmul = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("bf16_matmul");
}

Bf16Kernels::~Bf16Kernels() = default;

void Bf16Kernels::f32_to_bf16(void* cmd_buf,
                              const void* src_f32,
                              std::size_t src_offset,
                              void* dst_bf16,
                              std::size_t dst_offset,
                              std::uint32_t count) {
    if (src_f32 == nullptr || dst_bf16 == nullptr) {
        throw std::invalid_argument("Bf16Kernels::f32_to_bf16: buffers cannot be null");
    }
    if (count == 0) {
        return;
    }
    const bf16_Params params{count};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->to_bf16];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(src_f32) offset:src_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_bf16 offset:dst_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(group_count(count, kBf16Threads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kBf16Threads, 1, 1)];
}

void Bf16Kernels::bf16_to_f32(void* cmd_buf,
                              const void* src_bf16,
                              std::size_t src_offset,
                              void* dst_f32,
                              std::size_t dst_offset,
                              std::uint32_t count) {
    if (src_bf16 == nullptr || dst_f32 == nullptr) {
        throw std::invalid_argument("Bf16Kernels::bf16_to_f32: buffers cannot be null");
    }
    if (count == 0) {
        return;
    }
    const bf16_Params params{count};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->to_f32];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(src_bf16) offset:src_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst_f32 offset:dst_offset atIndex:1];
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(group_count(count, kBf16Threads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kBf16Threads, 1, 1)];
}

void Bf16Kernels::matmul(void* cmd_buf,
                        const void* a_bf16,
                        std::size_t a_offset,
                        const void* b_bf16,
                        std::size_t b_offset,
                        void* c_f32,
                        std::size_t c_offset,
                        std::uint32_t M,
                        std::uint32_t N,
                        std::uint32_t K) {
    if (a_bf16 == nullptr || b_bf16 == nullptr || c_f32 == nullptr) {
        throw std::invalid_argument("Bf16Kernels::matmul: buffers cannot be null");
    }
    if (M == 0 || N == 0 || K == 0) {
        throw std::invalid_argument("Bf16Kernels::matmul: M, N and K must be > 0");
    }
    const bf16_MatmulParams params{M, N, K};
    detail::ScopedComputeEncoder se(cmd_buf);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:impl_->matmul];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(a_bf16) offset:a_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(b_bf16) offset:b_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)c_f32 offset:c_offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    const NSUInteger total = static_cast<NSUInteger>(M) * N;
    [enc dispatchThreadgroups:MTLSizeMake(group_count(total, kBf16Threads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kBf16Threads, 1, 1)];
}

} // namespace m1infer::metal
