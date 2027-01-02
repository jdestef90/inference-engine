#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#import <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace m1infer::metal {

namespace {

// Dispatch attribution (ticket #121): see dispatch_counters.hpp. Relaxed
// atomics are enough - the counters are only read after a command buffer
// completed, which already orders the GPU submission.
std::atomic<bool> g_dispatch_counting{false};
std::atomic<std::uint64_t> g_dispatch_waits{0};
std::atomic<std::uint64_t> g_dispatch_encoders{0};
std::atomic<std::uint64_t> g_dispatch_dispatches{0};

inline void count_wait() {
    if (g_dispatch_counting.load(std::memory_order_relaxed)) {
        g_dispatch_waits.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void count_encoder() {
    if (g_dispatch_counting.load(std::memory_order_relaxed)) {
        g_dispatch_encoders.fetch_add(1, std::memory_order_relaxed);
    }
}

struct GemvParams {
    std::uint32_t N;
    std::uint32_t K;
    std::uint32_t flags;
};

// Pipeline cache key for a specialized GEMM: format plus the function
// constants (K, N, layout flags) baked into it (#118).
struct GemmPsoKey {
    std::uint8_t quant;
    std::uint32_t K;
    std::uint32_t N;
    std::uint32_t flags;
    std::uint32_t bm;
    bool operator==(const GemmPsoKey& o) const {
        return quant == o.quant && K == o.K && N == o.N && flags == o.flags && bm == o.bm;
    }
};

struct GemmPsoKeyHash {
    std::size_t operator()(const GemmPsoKey& k) const noexcept {
        std::size_t h = k.quant;
        h = h * 1000003u + k.K;
        h = h * 1000003u + k.N;
        h = h * 1000003u + k.flags;
        h = h * 1000003u + k.bm;
        return h;
    }
};

struct GemmParams {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
    std::uint32_t flags;
};

struct RmsNormParams {
    std::uint32_t rows;
    std::uint32_t dim;
    float eps;
    float weight_offset;
    std::uint32_t flags;
};

struct RopeParams {
    std::uint32_t num_tokens;
    std::uint32_t num_heads;
    std::uint32_t head_dim;
    std::uint32_t rot_dim;
    std::uint32_t pos_offset;
    float freq_base;
    float freq_scale;
    std::uint32_t freq_dim;
    std::uint32_t flags;
};

struct ElementwiseParams {
    std::uint32_t count;
    float scale;
    std::uint32_t flags;
};

struct EmbedParams {
    std::uint32_t n_tokens;
    std::uint32_t n_embd;
    std::uint32_t flags;
};

struct RowScaleParams {
    std::uint32_t count;
    std::uint32_t dim;
    std::uint32_t flags;
};

struct DeinterleaveParams {
    std::uint32_t n_tokens;
    std::uint32_t n_heads;
    std::uint32_t d_head;
    std::uint32_t flags;
};

// Must match GemvMultiParams in shaders/15_gemv_batch.metal: same fields, same
// order, all 32-bit. The static_asserts below pin the layout the shader reads.
struct RmsNormGemvParams {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
    float eps;
    float weight_offset;
    float residual_scale;
    std::uint32_t flags;
};
static_assert(sizeof(RmsNormGemvParams) == 28, "RmsNormGemvParams layout drifted from shader");

struct GemvMultiParams {
    std::uint32_t K;
    std::uint32_t flags;
    std::uint32_t n_proj;
    std::uint32_t proj_n[4];
    std::uint32_t proj_start[4];
};
static_assert(sizeof(GemvMultiParams) == 44, "GemvMultiParams layout drifted from the shader");
static_assert(offsetof(GemvMultiParams, K) == 0);
static_assert(offsetof(GemvMultiParams, flags) == 4);
static_assert(offsetof(GemvMultiParams, n_proj) == 8);
static_assert(offsetof(GemvMultiParams, proj_n) == 12);
static_assert(offsetof(GemvMultiParams, proj_start) == 28);

struct TopKParams {
    std::uint32_t vocab_size;
    std::uint32_t k;
    std::uint32_t num_groups;
    std::uint32_t logits_are_f16;
};

constexpr std::uint32_t kTopKMaxGroups = 64;

constexpr std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) {
    return (a + b - 1u) / b;
}

// Single shared QuantType -> shader-name suffix mapping backed by
// quant_type_suffix() in dense_kernels.hpp. Per-op entry points compose the
// prefix; embed_lookup additionally rejects IQ4_NL/IQ3_S, which have no shader.
const char* quant_suffix(QuantType t) {
    const char* s = quant_type_suffix(t);
    if (s == nullptr || s[0] == '\0') {
        throw std::invalid_argument("unknown QuantType in quant_suffix");
    }
    return s;
}

std::string gemv_kernel_name(QuantType t) { return "gemv_" + std::string(quant_suffix(t)); }

std::string gemv_batch_kernel_name(QuantType t) { return "gemv_batch_" + std::string(quant_suffix(t)); }

std::string mul_mv_mma_kernel_name(QuantType t) { return "kernel_mul_mv_mma_" + std::string(quant_suffix(t)); }

std::string gemm_kernel_name(QuantType t) { return "gemm_" + std::string(quant_suffix(t)); }

std::string embed_kernel_name(QuantType t) {
    if (t == QuantType::IQ3_S) {
        throw std::invalid_argument("unsupported QuantType in embed_kernel_name");
    }
    return "embed_lookup_" + std::string(quant_suffix(t));
}

} // namespace

void set_dispatch_counting(bool enabled) {
    g_dispatch_counting.store(enabled, std::memory_order_relaxed);
}

bool dispatch_counting_enabled() {
    return g_dispatch_counting.load(std::memory_order_relaxed);
}

void count_dispatch() {
    if (g_dispatch_counting.load(std::memory_order_relaxed)) {
        g_dispatch_dispatches.fetch_add(1, std::memory_order_relaxed);
    }
}

DispatchCounts dispatch_counts() {
    return DispatchCounts{g_dispatch_waits.load(std::memory_order_relaxed),
                          g_dispatch_encoders.load(std::memory_order_relaxed),
                          g_dispatch_dispatches.load(std::memory_order_relaxed)};
}

void reset_dispatch_counts() {
    g_dispatch_waits.store(0, std::memory_order_relaxed);
    g_dispatch_encoders.store(0, std::memory_order_relaxed);
    g_dispatch_dispatches.store(0, std::memory_order_relaxed);
}

MetalDevice::MetalDevice() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        throw std::runtime_error("MTLCreateSystemDefaultDevice() returned nil");
    }
    device_ = (__bridge_retained void*)dev;
}

MetalDevice::~MetalDevice() {
    if (device_ != nullptr) {
        id<MTLDevice> dev = (__bridge_transfer id<MTLDevice>)device_;
        (void)dev;
        device_ = nullptr;
    }
}

MetalDevice::MetalDevice(MetalDevice&& other) noexcept : device_(other.device_) {
    other.device_ = nullptr;
}

MetalDevice& MetalDevice::operator=(MetalDevice&& other) noexcept {
    if (this != &other) {
        if (device_ != nullptr) {
            id<MTLDevice> dev = (__bridge_transfer id<MTLDevice>)device_;
            (void)dev;
        }
        device_ = other.device_;
        other.device_ = nullptr;
    }
    return *this;
}

struct DenseKernels::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    ShaderRuntime& runtime;
    // Hot decode paths dispatch the same few pipelines thousands of times per
    // token; resolve each per-format pipeline once instead of rebuilding its
    // std::string name and hashing it on every dispatch.
    id<MTLComputePipelineState> gemv_pso[kQuantTypeCount] = {};
    id<MTLComputePipelineState> gemv_batch_pso[kQuantTypeCount] = {};
    id<MTLComputePipelineState> mul_mv_mma_pso[kQuantTypeCount] = {};
    std::unordered_map<GemmPsoKey, id<MTLComputePipelineState>, GemmPsoKeyHash> gemm_pso;
    id<MTLComputePipelineState> gemv_multi_pso[kQuantTypeCount] = {};

    Impl(id<MTLDevice> d, ShaderRuntime& rt)
        : device(d)
        , queue([d newCommandQueue])
        , runtime(rt) {
        if (device == nil || queue == nil) {
            throw std::runtime_error("DenseKernels: failed to create MTLCommandQueue");
        }
    }

    id<MTLComputePipelineState> pso(const char* name) {
        return (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline(name);
    }

    id<MTLComputePipelineState> gemv(QuantType t) {
        auto& slot = gemv_pso[static_cast<unsigned>(t)];
        if (slot == nil) slot = pso(gemv_kernel_name(t).c_str());
        return slot;
    }
    id<MTLComputePipelineState> gemv_batch(QuantType t) {
        auto& slot = gemv_batch_pso[static_cast<unsigned>(t)];
        if (slot == nil) slot = pso(gemv_batch_kernel_name(t).c_str());
        return slot;
    }
    id<MTLComputePipelineState> mul_mv_mma(QuantType t) {
        auto& slot = mul_mv_mma_pso[static_cast<unsigned>(t)];
        if (slot == nil) slot = pso(mul_mv_mma_kernel_name(t).c_str());
        return slot;
    }
    id<MTLComputePipelineState> gemm(QuantType t, std::uint32_t K, std::uint32_t N,
                                    std::uint32_t flags, std::uint32_t bm) {
        const GemmPsoKey key{static_cast<std::uint8_t>(t), K, N, flags, bm};
        auto it = gemm_pso.find(key);
        if (it != gemm_pso.end()) return it->second;
        const FunctionConstant constants[] = {{0u, K}, {1u, N}, {2u, flags}, {3u, bm}};
        auto* pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline(
            gemm_kernel_name(t), constants);
        gemm_pso.emplace(key, pso);
        return pso;
    }
    id<MTLComputePipelineState> gemm_half_mma(QuantType t, std::uint32_t K, std::uint32_t N,
                                              std::uint32_t flags) {
        // Use bm=0 in GemmPsoKey to distinguish half-MMA pipelines from default (bm=64/128).
        const GemmPsoKey key{static_cast<std::uint8_t>(t), K, N, flags, 0u};
        auto it = gemm_pso.find(key);
        if (it != gemm_pso.end()) return it->second;
        const FunctionConstant constants[] = {{0u, K}, {1u, N}, {2u, flags}};
        auto* pso = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline(
            gemm_kernel_name(t) + "_half_mma", constants);
        gemm_pso.emplace(key, pso);
        return pso;
    }
    id<MTLComputePipelineState> gemv_multi(QuantType t) {
        auto& slot = gemv_multi_pso[static_cast<unsigned>(t)];
        if (slot == nil) slot = pso(("gemv_multi_" + std::string(quant_suffix(t))).c_str());
        return slot;
    }
};

DenseKernels::DenseKernels(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>((__bridge id<MTLDevice>)device, runtime)) {}

DenseKernels::~DenseKernels() = default;

void* DenseKernels::new_command_buffer() {
    id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
    if (cmd == nil) {
        throw std::runtime_error("DenseKernels: commandBuffer returned nil");
    }
    return (__bridge_retained void*)cmd;
}

void DenseKernels::commit_and_wait(void* command_buffer) {
    (void)commit_and_wait_gpu_ms(command_buffer);
}

std::vector<std::uint8_t> DenseKernels::readback(void* command_buffer,
                                                const void* src_buffer,
                                                std::size_t src_offset,
                                                std::size_t bytes) {
    id<MTLBuffer> src = (__bridge id<MTLBuffer>)const_cast<void*>(src_buffer);
    if (src == nil || bytes == 0) {
        return {};
    }
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)command_buffer;
    if (cmd == nil) {
        throw std::runtime_error("DenseKernels::readback: nil command buffer");
    }
    id<MTLBuffer> dst = [impl_->device newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
    if (dst == nil) {
        throw std::bad_alloc();
    }
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:src
            sourceOffset:src_offset
                toBuffer:dst
       destinationOffset:0
                    size:bytes];
    [blit endEncoding];
    count_wait();
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        throw std::runtime_error("DenseKernels::readback: Metal blit failed");
    }
    std::vector<std::uint8_t> out(bytes);
    std::memcpy(out.data(), [dst contents], bytes);
    return out;
}

double DenseKernels::commit_and_wait_gpu_ms(void* command_buffer) {
    if (command_buffer == nullptr) {
        return 0.0;
    }
    count_wait();
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)command_buffer;
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        std::string msg = "Metal command buffer failed";
        if (cmd.error != nil) {
            msg += ": ";
            msg += cmd.error.localizedDescription.UTF8String;
        }
        throw std::runtime_error(msg);
    }
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
}

void DenseKernels::commit_async(void* command_buffer) {
    if (command_buffer == nullptr) {
        return;
    }
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    [cmd commit];
}

void DenseKernels::wait_completed(void* command_buffer) {
    (void)wait_completed_gpu_ms(command_buffer);
}

double DenseKernels::wait_completed_gpu_ms(void* command_buffer) {
    if (command_buffer == nullptr) {
        return 0.0;
    }
    count_wait();
    id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)command_buffer;
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        std::string msg = "Metal command buffer failed";
        if (cmd.error != nil) {
            msg += ": ";
            msg += cmd.error.localizedDescription.UTF8String;
        }
        throw std::runtime_error(msg);
    }
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
}

void DenseKernels::release_command_buffer(void* command_buffer) {
    if (command_buffer != nullptr) {
        id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)command_buffer;
        (void)cmd;
    }
}

void* DenseKernels::begin_compute_encoder(void* command_buffer) {
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    count_encoder();
    return (__bridge_retained void*)enc;
}

void* DenseKernels::begin_concurrent_compute_encoder(void* command_buffer) {
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLComputeCommandEncoder> enc =
        [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    count_encoder();
    return (__bridge_retained void*)enc;
}

void DenseKernels::end_compute_encoder(void* encoder) {
    if (encoder != nullptr) {
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)encoder;
        [enc endEncoding];
    }
}

// Per-encoder GPU timestamps (ticket #221): see dense_kernels.hpp.
bool DenseKernels::supports_gpu_timestamps() const {
    id<MTLDevice> dev = impl_->device;
    if (dev == nil ||
        ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        return false;
    }
    for (id<MTLCounterSet> set in dev.counterSets) {
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            return true;
        }
    }
    return false;
}

void* DenseKernels::new_timestamp_sample_buffer(std::uint32_t sample_count) {
    if (sample_count == 0 || !supports_gpu_timestamps()) {
        return nullptr;
    }
    id<MTLCounterSet> timestamp_set = nil;
    for (id<MTLCounterSet> set in impl_->device.counterSets) {
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            timestamp_set = set;
            break;
        }
    }
    if (timestamp_set == nil) {
        return nullptr;
    }
    MTLCounterSampleBufferDescriptor* desc = [MTLCounterSampleBufferDescriptor new];
    desc.counterSet = timestamp_set;
    desc.sampleCount = sample_count;
    desc.storageMode = MTLStorageModeShared;
    NSError* error = nil;
    id<MTLCounterSampleBuffer> buffer =
        [impl_->device newCounterSampleBufferWithDescriptor:desc error:&error];
    return (__bridge_retained void*)buffer;
}

void DenseKernels::release_timestamp_sample_buffer(void* sample_buffer) {
    if (sample_buffer != nullptr) {
        id<MTLCounterSampleBuffer> buffer =
            (__bridge_transfer id<MTLCounterSampleBuffer>)sample_buffer;
        (void)buffer;
    }
}

void* DenseKernels::begin_sampled_compute_encoder(void* command_buffer, void* sample_buffer,
                                                 std::uint32_t start_index,
                                                 std::uint32_t end_index) {
    if (sample_buffer == nullptr ||
        (start_index == kNoSampleIndex && end_index == kNoSampleIndex)) {
        return begin_compute_encoder(command_buffer);
    }
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLCounterSampleBuffer> samples = (__bridge id<MTLCounterSampleBuffer>)sample_buffer;
    MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.sampleBufferAttachments[0].sampleBuffer = samples;
    desc.sampleBufferAttachments[0].startOfEncoderSampleIndex =
        start_index == kNoSampleIndex ? MTLCounterDontSample : start_index;
    desc.sampleBufferAttachments[0].endOfEncoderSampleIndex =
        end_index == kNoSampleIndex ? MTLCounterDontSample : end_index;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:desc];
    count_encoder();
    return (__bridge_retained void*)enc;
}

void* DenseKernels::begin_sampled_concurrent_compute_encoder(void* command_buffer,
                                                             void* sample_buffer,
                                                             std::uint32_t start_index,
                                                             std::uint32_t end_index) {
    if (sample_buffer == nullptr ||
        (start_index == kNoSampleIndex && end_index == kNoSampleIndex)) {
        return begin_concurrent_compute_encoder(command_buffer);
    }
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLCounterSampleBuffer> samples = (__bridge id<MTLCounterSampleBuffer>)sample_buffer;
    MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType = MTLDispatchTypeConcurrent;
    desc.sampleBufferAttachments[0].sampleBuffer = samples;
    desc.sampleBufferAttachments[0].startOfEncoderSampleIndex =
        start_index == kNoSampleIndex ? MTLCounterDontSample : start_index;
    desc.sampleBufferAttachments[0].endOfEncoderSampleIndex =
        end_index == kNoSampleIndex ? MTLCounterDontSample : end_index;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:desc];
    count_encoder();
    return (__bridge_retained void*)enc;
}

std::vector<std::uint64_t> DenseKernels::resolve_timestamp_sample_buffer(
    void* sample_buffer, std::uint32_t sample_count) {
    std::vector<std::uint64_t> out(sample_count, 0);
    if (sample_buffer == nullptr || sample_count == 0) {
        return out;
    }
    id<MTLCounterSampleBuffer> samples = (__bridge id<MTLCounterSampleBuffer>)sample_buffer;
    NSData* data = [samples resolveCounterRange:NSMakeRange(0, sample_count)];
    if (data.length < static_cast<NSUInteger>(sample_count * sizeof(MTLCounterResultTimestamp))) {
        return out;
    }
    const auto* timestamps =
        static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    for (std::uint32_t i = 0; i < sample_count; ++i) {
        out[i] = timestamps[i].timestamp;
    }
    return out;
}

void* DenseKernels::new_fence() {
    id<MTLFence> fence = [impl_->device newFence];
    return (__bridge_retained void*)fence;
}

void DenseKernels::release_fence(void* fence) {
    if (fence != nullptr) {
        id<MTLFence> f = (__bridge_transfer id<MTLFence>)fence;
        (void)f;
    }
}

void DenseKernels::update_fence(void* encoder, void* fence) {
    if (encoder == nullptr || fence == nullptr) {
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc updateFence:(__bridge id<MTLFence>)fence];
}

void DenseKernels::wait_fence(void* encoder, void* fence) {
    if (encoder == nullptr || fence == nullptr) {
        return;
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc waitForFence:(__bridge id<MTLFence>)fence];
}

void DenseKernels::encode_gemv(void* command_buffer,
                               QuantType wtype,
                               const void* w_buf,
                               std::size_t w_offset,
                               const void* x_buf,
                               std::size_t x_offset,
                               void* y_buf,
                               std::size_t y_offset,
                               std::uint32_t N,
                               std::uint32_t K,
                               bool x_is_f16,
                               bool y_is_f16) {
    if (N == 0 || K == 0) {
        return;
    }
    id<MTLBuffer> w = (__bridge id<MTLBuffer>)const_cast<void*>(w_buf);
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

    id<MTLComputePipelineState> pso = impl_->gemv(wtype);
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w offset:w_offset atIndex:0];
    [enc setBuffer:x offset:x_offset atIndex:1];
    [enc setBuffer:y offset:y_offset atIndex:2];

    GemvParams params{
        N,
        K,
        (x_is_f16 ? 1u : 0u) | (y_is_f16 ? 2u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    // 4 simdgroups * 4 rows/simdgroup = 16 rows per threadgroup (128 threads),
    // except Q4_K / Q5_K / Q6_K / IQ4_XS which use 2 simdgroups * 4 rows/simdgroup = 8 rows (64 threads).
    const bool use_64 = (wtype == QuantType::Q4_K || wtype == QuantType::Q5_K ||
                         wtype == QuantType::Q6_K || wtype == QuantType::IQ4_XS);
    const std::uint32_t kRowsPerTG = use_64 ? 8u : 16u;
    const std::uint32_t num_tgs = ceil_div(N, kRowsPerTG);
    const std::uint32_t threads_per_tg = use_64 ? 64u : 128u;
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_gemm_mma_peak(void* command_buffer,
                                        void* out_buf,
                                        std::uint32_t iters,
                                        std::uint32_t n_threadgroups) {
    if (iters == 0 || n_threadgroups == 0) {
        return;
    }
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
    id<MTLComputePipelineState> pso = impl_->pso("gemm_mma_peak");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc setBytes:&iters length:sizeof(iters) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_threadgroups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void DenseKernels::encode_gemm(void* command_buffer,
                               QuantType wtype,
                               const void* w_buf,
                               std::size_t w_offset,
                               const void* a_buf,
                               std::size_t a_offset,
                               void* c_buf,
                               std::size_t c_offset,
                               std::uint32_t M,
                               std::uint32_t N,
                               std::uint32_t K,
                               bool a_is_f16,
                               bool c_is_f16,
                               bool half_mma) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    id<MTLBuffer> w = (__bridge id<MTLBuffer>)const_cast<void*>(w_buf);
    id<MTLBuffer> a = (__bridge id<MTLBuffer>)const_cast<void*>(a_buf);
    id<MTLBuffer> c = (__bridge id<MTLBuffer>)c_buf;

    // Use the 64x32x32 half-MMA kernel (#298, 6 KiB smem -> 4 TGs/core on M1)
    // when explicitly requested, or for wide prefill GEMMs (M > 64) with FP16
    // activations and non-FP32 weights.
    const bool half_mma_path =
        half_mma || (M > 64u && a_is_f16 && wtype != QuantType::F32);
    const std::uint32_t flags = (a_is_f16 ? 1u : 0u) | (c_is_f16 ? 2u : 0u);
    // Small-M keeps the 64-row tile (the 128-row tile doubles the wasted rows at
    // M=8); prefill-sized M uses the wider tile to amortize weight dequant.
    const std::uint32_t bm = (M <= 64u) ? 64u : 128u;
    id<MTLComputePipelineState> pso =
        half_mma_path ? impl_->gemm_half_mma(wtype, K, N, flags) : impl_->gemm(wtype, K, N, flags, bm);
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w offset:w_offset atIndex:0];
    [enc setBuffer:a offset:a_offset atIndex:1];
    [enc setBuffer:c offset:c_offset atIndex:2];

    GemmParams params{
        M,
        N,
        K,
        flags,
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    const std::uint32_t kTileN = half_mma_path ? 32u : 64u;
    // The 64x32x32 half-MMA kernel uses 8 simdgroups (256 threads) and 6 KiB
    // aliased shared memory (#298); the default 128-row tile runs 16
    // simdgroups (512 threads).
    const std::uint32_t kTileM = half_mma_path ? 64u : bm;
    const std::uint32_t threads = half_mma_path ? 256u : 4u * bm;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, kTileN), ceil_div(M, kTileM), 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_gemv_batch(void* command_buffer,
                                     QuantType wtype,
                                     const void* w_buf,
                                     std::size_t w_offset,
                                     const void* x_buf,
                                     std::size_t x_offset,
                                     void* y_buf,
                                     std::size_t y_offset,
                                     std::uint32_t M,
                                     std::uint32_t N,
                                     std::uint32_t K,
                                     bool x_is_f16,
                                     bool y_is_f16,
                                     bool add_to_y) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    if (M > 16u) {
        encode_gemm(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset, y_buf, y_offset,
                    M, N, K, x_is_f16, y_is_f16);
        return;
    }
    if (M > 8u) {
        if (wtype != QuantType::IQ4_NL && wtype != QuantType::IQ3_S &&
            wtype != QuantType::Q5_0 && wtype != QuantType::Q4_0) {
            encode_mul_mv_mma(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset,
                              y_buf, y_offset, M, N, K, x_is_f16, y_is_f16, add_to_y);
        } else {
            encode_gemm(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset,
                        y_buf, y_offset, M, N, K, x_is_f16, y_is_f16);
        }
        return;
    }
    id<MTLBuffer> w = (__bridge id<MTLBuffer>)const_cast<void*>(w_buf);
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

    id<MTLComputePipelineState> pso = nil;
    if (wtype == QuantType::Q4_K) {
        pso = (M == 1u) ? impl_->pso("gemv_batch_q4_k_m1")
                        : impl_->gemv_batch(wtype);
    } else if (wtype == QuantType::Q5_K) {
        pso = (M == 1u) ? impl_->pso("gemv_batch_q5_k_m1")
            : (M <= 5u) ? impl_->pso("gemv_batch_q5_k_m5")
                        : impl_->gemv_batch(wtype);
    } else if (wtype == QuantType::Q6_K) {
        pso = (M == 1u) ? impl_->pso("gemv_batch_q6_k_m1")
            : (M <= 5u) ? impl_->pso("gemv_batch_q6_k_m5")
                        : impl_->gemv_batch(wtype);
    } else if (wtype == QuantType::Q8_0) {
        pso = (M == 1u) ? impl_->pso("gemv_batch_q8_0_m1")
            : (M <= 4u) ? impl_->pso("gemv_batch_q8_0_m4")
            : (M == 5u) ? impl_->pso("gemv_batch_q8_0_m5")
            : (M == 6u) ? impl_->pso("gemv_batch_q8_0_m6")
                        : impl_->gemv_batch(wtype);
    } else {
        pso = impl_->gemv_batch(wtype);
    }
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w offset:w_offset atIndex:0];
    [enc setBuffer:x offset:x_offset atIndex:1];
    [enc setBuffer:y offset:y_offset atIndex:2];

    GemmParams params{
        M,
        N,
        K,
        (x_is_f16 ? 1u : 0u) | (y_is_f16 ? 2u : 0u) | (add_to_y ? 4u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    // Rows per threadgroup for formats whose batch kernel maps 4 rows onto
    // each simdgroup (4 simdgroups * 4 rows = 16 rows, 128 threads). Q4_K uses
    // that mapping at M == 1 and M > 5; for the verification range M = 2..5 it
    // runs one row per simdgroup because the 4-row mapping cannot amortize
    // across tokens (#194). M = 6..8 keep the 4-row mapping: at M = 8 the
    // 1-row codegen does not stay bit-identical to M = 1, and the bit-exact
    // Q4_K uses the 4-row mapping at M == 1 and M > 5; for M = 2..5 it runs
    // 1 row per simdgroup (#194). IQ4_XS/Q5_K/Q6_K/Q8_0 use 4-row at M == 1
    // and 1 row per simdgroup for M = 2..8 (#301).
    // Keep in sync with the R mappings in shaders/15_gemv_batch.metal; the
    // shader and this dispatch cannot share a constant across languages.
    const bool r4 = (M == 1u && wtype == QuantType::IQ4_XS) ||
        ((M == 1u || M > 5u) && wtype == QuantType::Q4_K) ||
        (M == 1u && (wtype == QuantType::Q5_K || wtype == QuantType::Q6_K)) ||
        (wtype == QuantType::Q8_0);
    const bool r2 = false;
    // M=1 K-quant kernels and M=1 IQ4_XS run two simdgroups (8 rows, 64 threads);
    // the others run four simdgroups (16 rows for R=4, 8 rows for R=2, 4 rows otherwise).
    const bool use_nsg2 = (M == 1u && (wtype == QuantType::IQ4_XS ||
        wtype == QuantType::Q4_K || wtype == QuantType::Q5_K ||
        wtype == QuantType::Q6_K));
    const std::uint32_t kRowsPerTG =
        use_nsg2 ? 8u : (r4 ? 16u : (r2 ? 8u : 4u));
    const std::uint32_t kThreadsPerTG =
        use_nsg2 ? 64u : 128u;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, kRowsPerTG), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreadsPerTG, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_mul_mv_mma(void* command_buffer,
                                     QuantType wtype,
                                     const void* w_buf,
                                     std::size_t w_offset,
                                     const void* x_buf,
                                     std::size_t x_offset,
                                     void* y_buf,
                                     std::size_t y_offset,
                                     std::uint32_t M,
                                     std::uint32_t N,
                                     std::uint32_t K,
                                     bool x_is_f16,
                                     bool y_is_f16,
                                     bool add_to_y) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    id<MTLBuffer> w = (__bridge id<MTLBuffer>)const_cast<void*>(w_buf);
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

    id<MTLComputePipelineState> pso = impl_->mul_mv_mma(wtype);
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w offset:w_offset atIndex:0];
    [enc setBuffer:x offset:x_offset atIndex:1];
    [enc setBuffer:y offset:y_offset atIndex:2];

    GemmParams params{
        M,
        N,
        K,
        (x_is_f16 ? 1u : 0u) | (y_is_f16 ? 2u : 0u) | (add_to_y ? 4u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    // 4 simdgroups per threadgroup, 8 output rows per simdgroup = 32 rows/TG,
    // zero shared memory.
    constexpr std::uint32_t kRowsPerTG = 32u;
    constexpr std::uint32_t kThreadsPerTG = 128u;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, kRowsPerTG), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreadsPerTG, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_linear(void* command_buffer,
                                 QuantType wtype,
                                 const void* w_buf,
                                 std::size_t w_offset,
                                 const void* x_buf,
                                 std::size_t x_offset,
                                 void* y_buf,
                                 std::size_t y_offset,
                                 std::uint32_t M,
                                 std::uint32_t N,
                                 std::uint32_t K,
                                 bool x_is_f16,
                                 bool y_is_f16,
                                 bool force_gemm) {
    // M=1..8 share the batch kernel with MTP verification: a row is computed
    // by the same code for any M <= 8, so a verified row is bit-identical to
    // the same row decoded one token at a time. M=9..16 route through the
    // zero-smem kernel_mul_mv_mma_* kernels inside encode_gemv_batch.
    //
    // force_gemm (prefill only) keeps a chunk's arithmetic independent of its
    // size: the tiled GEMM computes every row in the same K order regardless
    // of M, so chunk=1 and chunk=2048 produce identical rows. Decode and MTP
    // verification never set it.
    if (M <= 16u && !force_gemm) {
        encode_gemv_batch(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset,
                          y_buf, y_offset, M, N, K, x_is_f16, y_is_f16);
    } else {
        encode_gemm(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset, y_buf, y_offset,
                    M, N, K, x_is_f16, y_is_f16);
    }
}

void DenseKernels::encode_linear_add(void* command_buffer,
                                     QuantType wtype,
                                     const void* w_buf,
                                     std::size_t w_offset,
                                     const void* x_buf,
                                     std::size_t x_offset,
                                     void* y_buf,
                                     std::size_t y_offset,
                                     void* tmp_buf,
                                     std::size_t tmp_offset,
                                     std::uint32_t M,
                                     std::uint32_t N,
                                     std::uint32_t K,
                                     bool x_is_f16,
                                     bool y_is_f16,
                                     bool force_gemm) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    const bool fused_supported =
        wtype == QuantType::Q8_0 || wtype == QuantType::Q4_K ||
        wtype == QuantType::Q5_K || wtype == QuantType::Q6_K;
    if (M <= 16u && !force_gemm && fused_supported) {
        encode_gemv_batch(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset,
                          y_buf, y_offset, M, N, K, x_is_f16, y_is_f16, /*add_to_y=*/true);
        return;
    }
    encode_linear(command_buffer, wtype, w_buf, w_offset, x_buf, x_offset,
                  tmp_buf, tmp_offset, M, N, K, x_is_f16, y_is_f16, force_gemm);
    encode_barrier_if_concurrent(command_buffer);
    encode_residual_add(command_buffer, y_buf, y_offset, tmp_buf, tmp_offset,
                        y_buf, y_offset, M * N, 1.0f, y_is_f16);
}

void DenseKernels::encode_linear_multi(void* command_buffer,
                                      const void* x_buf,
                                      std::size_t x_offset,
                                      std::uint32_t M,
                                      std::uint32_t K,
                                      const LinearProjectionSpec* projections,
                                      std::uint32_t n_projections,
                                      bool x_is_f16,
                                      bool y_is_f16) {
    if (n_projections == 0 || K == 0) {
        return;
    }
    // Only the M == 1 decode path has a fused kernel; everything else keeps
    // the exact single-projection dispatch sequence.
    const QuantType qt0 = projections[0].wtype;
    const bool fuseable_type =
        qt0 == QuantType::Q8_0 || qt0 == QuantType::IQ4_XS ||
        qt0 == QuantType::Q4_K || qt0 == QuantType::Q5_K ||
        qt0 == QuantType::Q6_K || qt0 == QuantType::IQ4_NL;
    bool same_type = fuseable_type;
    for (std::uint32_t p = 1; p < n_projections; ++p) {
        if (projections[p].wtype != projections[0].wtype) same_type = false;
    }
    if (M != 1u || n_projections == 1u || n_projections > 4u || !same_type) {
        for (std::uint32_t p = 0; p < n_projections; ++p) {
            const auto& pr = projections[p];
            encode_linear(command_buffer, pr.wtype, pr.w_buf, pr.w_offset, x_buf, x_offset,
                          pr.y_buf, pr.y_offset, M, pr.N, K, x_is_f16, y_is_f16);
        }
        return;
    }

    const QuantType wtype = projections[0].wtype;
    const std::uint32_t rows_per_block = (wtype == QuantType::Q8_0) ? 4u : 1u;

    GemvMultiParams params{};
    params.K = K;
    params.flags = (x_is_f16 ? 1u : 0u) | (y_is_f16 ? 2u : 0u);
    params.n_proj = n_projections;
    std::uint32_t blocks_before = 0;
    for (std::uint32_t p = 0; p < 4u; ++p) {
        if (p < n_projections) {
            const auto& pr = projections[p];
            params.proj_n[p] = pr.N;
            params.proj_start[p] = blocks_before;
            blocks_before += ceil_div(pr.N, rows_per_block);
        } else {
            params.proj_n[p] = 0;
            params.proj_start[p] = blocks_before;
        }
    }
    if (blocks_before == 0) {
        return;
    }

    id<MTLComputePipelineState> pso = impl_->gemv_multi(wtype);
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];

    id<MTLBuffer> w_dummy = (__bridge id<MTLBuffer>)const_cast<void*>(projections[0].w_buf);
    id<MTLBuffer> y_dummy = (__bridge id<MTLBuffer>)projections[0].y_buf;
    for (std::uint32_t p = 0; p < 4u; ++p) {
        if (p < n_projections) {
            id<MTLBuffer> w = (__bridge id<MTLBuffer>)const_cast<void*>(projections[p].w_buf);
            id<MTLBuffer> y = (__bridge id<MTLBuffer>)projections[p].y_buf;
            [enc setBuffer:w offset:projections[p].w_offset atIndex:p];
            [enc setBuffer:y offset:projections[p].y_offset atIndex:5u + p];
        } else {
            [enc setBuffer:w_dummy offset:projections[0].w_offset atIndex:p];
            [enc setBuffer:y_dummy offset:projections[0].y_offset atIndex:5u + p];
        }
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    [enc setBuffer:x offset:x_offset atIndex:4u];
    [enc setBytes:&params length:sizeof(params) atIndex:9u];

    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(blocks_before, 4u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_rmsnorm(void* command_buffer,
                                  const void* x_buf,
                                  std::size_t x_offset,
                                  const void* weight_buf,
                                  std::size_t weight_offset_bytes,
                                  void* out_buf,
                                  std::size_t out_offset,
                                  std::uint32_t rows,
                                  std::uint32_t dim,
                                  float eps,
                                  float weight_offset,
                                  bool x_is_f16,
                                  bool weight_is_f16,
                                  bool out_is_f16,
                                  bool has_weight) {
    if (rows == 0 || dim == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> w = has_weight ? (__bridge id<MTLBuffer>)const_cast<void*>(weight_buf) : x;
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("rmsnorm_f32");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:w offset:weight_offset_bytes atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    RmsNormParams params{
        rows,
        dim,
        eps,
        weight_offset,
        (x_is_f16 ? 1u : 0u) | (weight_is_f16 ? 2u : 0u) | (out_is_f16 ? 4u : 0u) |
            (has_weight ? 0u : 8u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    count_dispatch();
}

void DenseKernels::encode_rmsnorm_mul(void* command_buffer,
                                      const void* x_buf,
                                      std::size_t x_offset,
                                      const void* weight_buf,
                                      std::size_t weight_offset_bytes,
                                      const void* mul_buf,
                                      std::size_t mul_offset,
                                      void* out_buf,
                                      std::size_t out_offset,
                                      std::uint32_t rows,
                                      std::uint32_t dim,
                                      float eps,
                                      float weight_offset,
                                      bool x_is_f16,
                                      bool weight_is_f16,
                                      bool mul_is_f16,
                                      bool out_is_f16,
                                      bool has_weight,
                                      bool sigmoid_mul) {
    if (rows == 0 || dim == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> w = has_weight ? (__bridge id<MTLBuffer>)const_cast<void*>(weight_buf) : x;
    id<MTLBuffer> m = (__bridge id<MTLBuffer>)const_cast<void*>(mul_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("rmsnorm_mul_f32");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:w offset:weight_offset_bytes atIndex:1];
    [enc setBuffer:m offset:mul_offset atIndex:2];
    [enc setBuffer:out offset:out_offset atIndex:3];

    RmsNormParams params{
        rows,
        dim,
        eps,
        weight_offset,
        (x_is_f16 ? 1u : 0u) | (weight_is_f16 ? 2u : 0u) | (out_is_f16 ? 4u : 0u) |
            (has_weight ? 0u : 8u) | (mul_is_f16 ? 16u : 0u) | (sigmoid_mul ? 32u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:4];

    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool DenseKernels::supports_rmsnorm_linear(QuantType wtype) {
    switch (wtype) {
        case QuantType::Q8_0:
        case QuantType::Q4_K:
        case QuantType::Q5_K:
        case QuantType::Q6_K:
        case QuantType::IQ4_XS:
        case QuantType::IQ4_NL:
        case QuantType::Q4_0:
            return true;
        default:
            return false;
    }
}

void DenseKernels::encode_rmsnorm_linear(void* command_buffer,
                                         QuantType wtype,
                                         const void* W_buf,
                                         std::size_t W_offset,
                                         const void* x_buf,
                                         std::size_t x_offset,
                                         const void* norm_w_buf,
                                         std::size_t norm_w_offset,
                                         const void* res_buf,
                                         std::size_t res_offset,
                                         void* y_buf,
                                         std::size_t y_offset,
                                         std::uint32_t M,
                                         std::uint32_t N,
                                         std::uint32_t K,
                                         float eps,
                                         float weight_offset,
                                         float residual_scale,
                                         bool x_is_f16,
                                         bool norm_w_is_f16,
                                         bool res_is_f16,
                                         bool y_is_f16,
                                         bool has_norm_weight,
                                         bool has_residual) {
    if (M == 0 || N == 0 || K == 0) {
        return;
    }
    if (M > 8u) {
        throw std::invalid_argument("DenseKernels::encode_rmsnorm_linear: requires M <= 8");
    }
    if (!supports_rmsnorm_linear(wtype)) {
        throw std::invalid_argument("DenseKernels::encode_rmsnorm_linear: unsupported QuantType");
    }
    id<MTLBuffer> W = (__bridge id<MTLBuffer>)const_cast<void*>(W_buf);
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> nw = has_norm_weight ? (__bridge id<MTLBuffer>)const_cast<void*>(norm_w_buf) : x;
    id<MTLBuffer> res = has_residual ? (__bridge id<MTLBuffer>)const_cast<void*>(res_buf) : x;
    id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

    const std::string kname = "gemv_rmsnorm_" + std::string(quant_suffix(wtype));
    id<MTLComputePipelineState> pso = impl_->pso(kname.c_str());
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:W offset:W_offset atIndex:0];
    [enc setBuffer:x offset:x_offset atIndex:1];
    [enc setBuffer:nw offset:has_norm_weight ? norm_w_offset : 0 atIndex:2];
    [enc setBuffer:res offset:has_residual ? res_offset : 0 atIndex:3];
    [enc setBuffer:y offset:y_offset atIndex:4];

    const RmsNormGemvParams params{
        M,
        N,
        K,
        eps,
        weight_offset,
        residual_scale,
        (x_is_f16 ? 1u : 0u) | (norm_w_is_f16 ? 2u : 0u) | (res_is_f16 ? 4u : 0u) |
            (y_is_f16 ? 8u : 0u) | (has_norm_weight ? 16u : 0u) | (has_residual ? 32u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    const bool m1_fast = (M == 1u && K <= 4096u);
    const bool use_nsg2 = m1_fast && (wtype == QuantType::Q4_K || wtype == QuantType::Q5_K ||
                                      wtype == QuantType::Q6_K || wtype == QuantType::IQ4_XS);
    const std::uint32_t rows_per_tg = m1_fast ? (use_nsg2 ? 8u : 16u) : 4u;
    const std::uint32_t threads_per_tg = use_nsg2 ? 64u : 128u;
    MTLSize tg = MTLSizeMake(threads_per_tg, 1, 1);
    MTLSize grid = MTLSizeMake(ceil_div(N, rows_per_tg), 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    count_dispatch();
}

void DenseKernels::encode_rope(void* command_buffer,
                               const void* x_buf,
                               std::size_t x_offset,
                               void* out_buf,
                               std::size_t out_offset,
                               const void* positions_buf,
                               std::size_t positions_offset,
                               std::uint32_t num_tokens,
                               std::uint32_t num_heads,
                               std::uint32_t head_dim,
                               std::uint32_t rot_dim,
                               std::uint32_t pos_offset,
                               float freq_base,
                               float freq_scale,
                               bool is_neox,
                               bool io_is_f16,
                               std::uint32_t freq_dim,
                               const void* freq_factors_buf,
                               std::size_t freq_factors_offset) {
    const std::uint32_t total_pairs = num_tokens * num_heads * (head_dim / 2u);
    if (total_pairs == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;
    id<MTLBuffer> pos = (__bridge id<MTLBuffer>)const_cast<void*>(positions_buf);

    id<MTLComputePipelineState> pso = impl_->pso("rope_f32");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:out offset:out_offset atIndex:1];
    if (pos != nil) {
        [enc setBuffer:pos offset:positions_offset atIndex:2];
    } else {
        [enc setBuffer:x offset:0 atIndex:2]; // dummy non-nil binding; unused when flag bit 2 == 0
    }
    id<MTLBuffer> freq_factors = (__bridge id<MTLBuffer>)const_cast<void*>(freq_factors_buf);
    if (freq_factors != nil) {
        [enc setBuffer:freq_factors offset:freq_factors_offset atIndex:4];
    } else {
        [enc setBuffer:x offset:0 atIndex:4]; // dummy non-nil binding; unused when flag bit 3 == 0
    }

    RopeParams params{
        num_tokens,
        num_heads,
        head_dim,
        rot_dim,
        pos_offset,
        freq_base,
        freq_scale,
        freq_dim,
        (is_neox ? 1u : 0u) | (io_is_f16 ? 2u : 0u) | (pos != nil ? 4u : 0u) |
            (freq_factors != nil ? 8u : 0u),
    };
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total_pairs, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

static void encode_elementwise(void* command_buffer,
                               id<MTLComputePipelineState> pso,
                               const void* a_buf,
                               std::size_t a_offset,
                               const void* b_buf,
                               std::size_t b_offset,
                               void* out_buf,
                               std::size_t out_offset,
                               std::uint32_t count,
                               float scale,
                               bool io_is_f16,
                               bool b_is_f32 = false) {
    if (count == 0) {
        return;
    }
    id<MTLBuffer> a = (__bridge id<MTLBuffer>)const_cast<void*>(a_buf);
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)const_cast<void*>(b_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:a offset:a_offset atIndex:0];
    [enc setBuffer:b offset:b_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    ElementwiseParams params{count, scale,
                             (io_is_f16 ? 1u : 0u) | (b_is_f32 ? 2u : 0u)};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void DenseKernels::encode_swiglu(void* command_buffer,
                                 const void* gate_buf,
                                 std::size_t gate_offset,
                                 const void* up_buf,
                                 std::size_t up_offset,
                                 void* out_buf,
                                 std::size_t out_offset,
                                 std::uint32_t count,
                                 bool io_is_f16) {
    encode_elementwise(command_buffer,
                       impl_->pso("swiglu_op"),
                       gate_buf, gate_offset, up_buf, up_offset,
                       out_buf, out_offset, count, 1.0f, io_is_f16);
}

void DenseKernels::encode_geglu(void* command_buffer,
                                const void* gate_buf,
                                std::size_t gate_offset,
                                const void* up_buf,
                                std::size_t up_offset,
                                void* out_buf,
                                std::size_t out_offset,
                                std::uint32_t count,
                                bool io_is_f16) {
    encode_elementwise(command_buffer,
                       impl_->pso("geglu_op"),
                       gate_buf, gate_offset, up_buf, up_offset,
                       out_buf, out_offset, count, 1.0f, io_is_f16);
}

void DenseKernels::encode_barrier(void* command_buffer) {
    if (command_buffer == nullptr) {
        return;
    }
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc != nil) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void DenseKernels::encode_barrier_if_concurrent(void* command_buffer) {
    if (command_buffer == nullptr) {
        return;
    }
    id obj = (__bridge id)command_buffer;
    if ([obj conformsToProtocol:@protocol(MTLComputeCommandEncoder)]) {
        id<MTLComputeCommandEncoder> enc = static_cast<id<MTLComputeCommandEncoder>>(obj);
        if (enc != nil && enc.dispatchType == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
}

void DenseKernels::encode_softcap(void* command_buffer,
                                  void* x_buf,
                                  std::size_t x_offset,
                                  std::uint32_t count,
                                  float cap,
                                  bool io_is_f16) {
    encode_elementwise(command_buffer,
                       impl_->pso("softcap_op"),
                       x_buf, x_offset, x_buf, x_offset,
                       x_buf, x_offset, count, cap, io_is_f16);
}

void DenseKernels::encode_residual_add(void* command_buffer,
                                       const void* a_buf,
                                       std::size_t a_offset,
                                       const void* b_buf,
                                       std::size_t b_offset,
                                       void* out_buf,
                                       std::size_t out_offset,
                                       std::uint32_t count,
                                       float scale,
                                       bool io_is_f16,
                                       bool b_is_f32) {
    encode_elementwise(command_buffer,
                       impl_->pso("residual_add_op"),
                       a_buf, a_offset, b_buf, b_offset,
                       out_buf, out_offset, count, scale, io_is_f16, b_is_f32);
}

std::size_t DenseKernels::topk_scratch_bytes(std::uint32_t vocab_size, std::uint32_t k) {
    if (vocab_size == 0 || k == 0) {
        return 0;
    }
    const std::uint32_t clamped_k = std::min<std::uint32_t>(k, 256u);
    const std::uint32_t groups = std::min<std::uint32_t>(kTopKMaxGroups, ceil_div(vocab_size, 256u));
    return static_cast<std::size_t>(groups) * clamped_k * sizeof(TopKCandidate);
}

void DenseKernels::encode_extract_top1_token(void* command_buffer,
                                             const void* candidates_buf,
                                             std::size_t candidates_offset,
                                             void* out_token_ids_buf,
                                             std::size_t out_offset) {
    id<MTLBuffer> cands = (__bridge id<MTLBuffer>)const_cast<void*>(candidates_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_token_ids_buf;
    id<MTLComputePipelineState> pso = impl_->pso("extract_top1_token");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:cands offset:candidates_offset atIndex:0];
    [enc setBuffer:out offset:out_offset atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void DenseKernels::encode_topk(void* command_buffer,
                               const void* logits_buf,
                               std::size_t logits_offset,
                               void* out_candidates_buf,
                               std::size_t out_offset,
                               void* scratch_buf,
                               std::size_t scratch_offset,
                               std::uint32_t vocab_size,
                               std::uint32_t k,
                               bool logits_are_f16) {
    if (vocab_size == 0 || k == 0) {
        return;
    }
    if (k > 256u) {
        throw std::invalid_argument("encode_topk: k must be <= 256");
    }

    const std::uint32_t num_groups = std::min<std::uint32_t>(
        kTopKMaxGroups, ceil_div(vocab_size, 256u));

    id<MTLBuffer> logits = (__bridge id<MTLBuffer>)const_cast<void*>(logits_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_candidates_buf;
    id<MTLBuffer> scratch = (__bridge id<MTLBuffer>)scratch_buf;

    TopKParams params{vocab_size, k, num_groups, logits_are_f16 ? 1u : 0u};

    if (num_groups == 1u) {
        detail::ScopedComputeEncoder se(command_buffer);
        id<MTLComputeCommandEncoder> enc1 = se.enc;
        id<MTLComputePipelineState> pso1 = impl_->pso("topk_pass1");
        [enc1 setComputePipelineState:pso1];
        [enc1 setBuffer:logits offset:logits_offset atIndex:0];
        [enc1 setBuffer:out offset:out_offset atIndex:1];
        [enc1 setBytes:&params length:sizeof(params) atIndex:2];
        [enc1 dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    {
        detail::ScopedComputeEncoder se(command_buffer);
        id<MTLComputeCommandEncoder> enc = se.enc;
        id<MTLComputePipelineState> pso1 = impl_->pso("topk_pass1");
        [enc setComputePipelineState:pso1];
        [enc setBuffer:logits offset:logits_offset atIndex:0];
        [enc setBuffer:scratch offset:scratch_offset atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        se.barrier_if_concurrent();

        id<MTLComputePipelineState> pso2 = impl_->pso("topk_pass2");
        [enc setComputePipelineState:pso2];
        [enc setBuffer:scratch offset:scratch_offset atIndex:0];
        [enc setBuffer:out offset:out_offset atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void DenseKernels::encode_embed_lookup(void* command_buffer,
                                       QuantType wtype,
                                       const void* embd_buf,
                                       std::size_t embd_offset,
                                       const void* token_ids_buf,
                                       std::size_t token_ids_offset,
                                       void* out_buf,
                                       std::size_t out_offset,
                                       std::uint32_t n_tokens,
                                       std::uint32_t n_embd,
                                       bool out_is_f16) {
    const std::uint32_t total = n_tokens * n_embd;
    if (total == 0) {
        return;
    }
    id<MTLBuffer> embd = (__bridge id<MTLBuffer>)const_cast<void*>(embd_buf);
    id<MTLBuffer> ids = (__bridge id<MTLBuffer>)const_cast<void*>(token_ids_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso(embed_kernel_name(wtype).c_str());
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:embd offset:embd_offset atIndex:0];
    [enc setBuffer:ids offset:token_ids_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    EmbedParams params{n_tokens, n_embd, out_is_f16 ? 1u : 0u};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void DenseKernels::encode_deinterleave_q_gate(void* command_buffer,
                                              const void* q_gate_buf,
                                              std::size_t q_gate_offset,
                                              void* q_out_buf,
                                              std::size_t q_out_offset,
                                              void* gate_out_buf,
                                              std::size_t gate_out_offset,
                                              std::uint32_t n_tokens,
                                              std::uint32_t n_heads,
                                              std::uint32_t d_head,
                                              bool io_is_f16) {
    const std::uint32_t total = n_tokens * n_heads * d_head;
    if (total == 0) {
        return;
    }
    id<MTLBuffer> q_gate = (__bridge id<MTLBuffer>)const_cast<void*>(q_gate_buf);
    id<MTLBuffer> q_out = (__bridge id<MTLBuffer>)q_out_buf;
    id<MTLBuffer> gate_out = (__bridge id<MTLBuffer>)gate_out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("deinterleave_q_gate_op");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:q_gate offset:q_gate_offset atIndex:0];
    [enc setBuffer:q_out offset:q_out_offset atIndex:1];
    [enc setBuffer:gate_out offset:gate_out_offset atIndex:2];

    DeinterleaveParams params{n_tokens, n_heads, d_head, io_is_f16 ? 1u : 0u};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(total, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void DenseKernels::encode_sigmoid_mul(void* command_buffer,
                                      const void* x_buf,
                                      std::size_t x_offset,
                                      const void* gate_buf,
                                      std::size_t gate_offset,
                                      void* out_buf,
                                      std::size_t out_offset,
                                      std::uint32_t count,
                                      bool io_is_f16) {
    if (count == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> gate = (__bridge id<MTLBuffer>)const_cast<void*>(gate_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("sigmoid_mul_op");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:gate offset:gate_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    ElementwiseParams params{count, 1.0f, io_is_f16 ? 1u : 0u};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void DenseKernels::encode_row_sigmoid_scale_mul(void* command_buffer,
                                                const void* x_buf,
                                                std::size_t x_offset,
                                                const void* scales_buf,
                                                std::size_t scales_offset,
                                                void* out_buf,
                                                std::size_t out_offset,
                                                std::uint32_t rows,
                                                std::uint32_t dim,
                                                bool io_is_f16) {
    const std::uint32_t count = rows * dim;
    if (count == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> s = (__bridge id<MTLBuffer>)const_cast<void*>(scales_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("row_sigmoid_scale_mul_op");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:s offset:scales_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    RowScaleParams params{count, dim, io_is_f16 ? 1u : 0u};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

void DenseKernels::encode_bias_add(void* command_buffer,
                                   const void* x_buf,
                                   std::size_t x_offset,
                                   const void* bias_buf,
                                   std::size_t bias_offset,
                                   void* out_buf,
                                   std::size_t out_offset,
                                   std::uint32_t rows,
                                   std::uint32_t dim,
                                   bool io_is_f16,
                                   bool bias_is_f16) {
    const std::uint32_t count = rows * dim;
    if (count == 0) {
        return;
    }
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)const_cast<void*>(bias_buf);
    id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

    id<MTLComputePipelineState> pso = impl_->pso("bias_add_op");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    [enc setComputePipelineState:pso];
    [enc setBuffer:x offset:x_offset atIndex:0];
    [enc setBuffer:b offset:bias_offset atIndex:1];
    [enc setBuffer:out offset:out_offset atIndex:2];

    const std::uint32_t flags = (io_is_f16 ? 1u : 0u) | (bias_is_f16 ? 2u : 0u);
    RowScaleParams params{count, dim, flags};
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    constexpr std::uint32_t kThreads = 256;
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(count, kThreads), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
}

} // namespace m1infer::metal
