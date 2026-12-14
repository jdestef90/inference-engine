#include "metal_ctx.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <unordered_map>

namespace proto {

MetalBuffer::~MetalBuffer() { release(); }

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : impl(other.impl), contents(other.contents), length(other.length) {
    other.impl = nullptr;
    other.contents = nullptr;
    other.length = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        impl = other.impl;
        contents = other.contents;
        length = other.length;
        other.impl = nullptr;
        other.contents = nullptr;
        other.length = 0;
    }
    return *this;
}

void MetalBuffer::release() {
    if (impl) {
        CFRelease(impl);
        impl = nullptr;
    }
    contents = nullptr;
    length = 0;
}

MetalEvent::~MetalEvent() { release(); }

MetalEvent::MetalEvent(MetalEvent&& other) noexcept : impl(other.impl) {
    other.impl = nullptr;
}

MetalEvent& MetalEvent::operator=(MetalEvent&& other) noexcept {
    if (this != &other) {
        release();
        impl = other.impl;
        other.impl = nullptr;
    }
    return *this;
}

void MetalEvent::signal_from_cpu(uint64_t value) {
    if (!impl) return;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)impl;
    ev.signaledValue = value;
}

uint64_t MetalEvent::signaled_value() const {
    if (!impl) return 0;
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)impl;
    return ev.signaledValue;
}

void MetalEvent::release() {
    if (impl) {
        CFRelease(impl);
        impl = nullptr;
    }
}

MetalCmdBuf::~MetalCmdBuf() { release(); }

MetalCmdBuf::MetalCmdBuf(MetalCmdBuf&& other) noexcept : impl(other.impl) {
    other.impl = nullptr;
}

MetalCmdBuf& MetalCmdBuf::operator=(MetalCmdBuf&& other) noexcept {
    if (this != &other) {
        release();
        impl = other.impl;
        other.impl = nullptr;
    }
    return *this;
}

void MetalCmdBuf::encode_wait_event(const MetalEvent& ev, uint64_t value) {
    if (!impl || !ev.impl) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)impl;
    id<MTLSharedEvent> sev = (__bridge id<MTLSharedEvent>)ev.impl;
    [cb encodeWaitForEvent:sev value:value];
}

void MetalCmdBuf::encode_signal_event(const MetalEvent& ev, uint64_t value) {
    if (!impl || !ev.impl) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)impl;
    id<MTLSharedEvent> sev = (__bridge id<MTLSharedEvent>)ev.impl;
    [cb encodeSignalEvent:sev value:value];
}

void MetalCmdBuf::commit() {
    if (!impl) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)impl;
    [cb commit];
}

void MetalCmdBuf::wait_until_completed() {
    if (!impl) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)impl;
    [cb waitUntilCompleted];
}

double MetalCmdBuf::gpu_elapsed_ms() const {
    if (!impl) return 0.0;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)impl;
    CFTimeInterval s = cb.GPUStartTime;
    CFTimeInterval e = cb.GPUEndTime;
    if (e <= s) return 0.0;
    return (e - s) * 1000.0;
}

void MetalCmdBuf::release() {
    if (impl) {
        CFRelease(impl);
        impl = nullptr;
    }
}

struct MetalCtx::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
};

MetalCtx::MetalCtx() : impl_(std::make_unique<Impl>()) {}
MetalCtx::~MetalCtx() = default;

bool MetalCtx::init(std::string& err) {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        err = "MTLCreateSystemDefaultDevice returned nil";
        return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) {
        err = "Failed to create MTLCommandQueue";
        return false;
    }
    return true;
}

std::string MetalCtx::device_name() const {
    if (!impl_->device) return "none";
    return std::string([impl_->device.name UTF8String]);
}

double MetalCtx::recommended_max_working_set_mib() const {
    if (!impl_->device) return 0.0;
    return static_cast<double>(impl_->device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0);
}

double MetalCtx::current_allocated_mib() const {
    if (!impl_->device) return 0.0;
    return static_cast<double>(impl_->device.currentAllocatedSize) / (1024.0 * 1024.0);
}

bool MetalCtx::compile_kernels(const std::string& metal_path,
                               const std::vector<std::string>& kernel_names,
                               const std::string& archive_path,
                               bool load_from_archive,
                               double& out_ms,
                               std::string& err) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        NSError* nsErr = nil;

        NSString* pathStr = [NSString stringWithUTF8String:metal_path.c_str()];
        NSString* src = [NSString stringWithContentsOfFile:pathStr
                                                  encoding:NSUTF8StringEncoding
                                                     error:&nsErr];
        if (!src) {
            err = std::string("Failed to read metal file: ") +
                  (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }

        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&nsErr];
        if (!lib) {
            err = std::string("Metal compile failed: ") +
                  (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
            return false;
        }
        impl_->library = lib;
        impl_->pipelines.clear();

        id<MTLBinaryArchive> archive = nil;
        NSURL* archiveURL = nil;
        if (!archive_path.empty()) {
            archiveURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
            MTLBinaryArchiveDescriptor* archDesc = [[MTLBinaryArchiveDescriptor alloc] init];
            archDesc.url = load_from_archive ? archiveURL : nil;
            archive = [impl_->device newBinaryArchiveWithDescriptor:archDesc error:&nsErr];
            if (!archive) {
                err = std::string("MTLBinaryArchive init failed: ") +
                      (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
                return false;
            }
        }

        for (const auto& kname : kernel_names) {
            NSString* fnName = [NSString stringWithUTF8String:kname.c_str()];
            id<MTLFunction> fn = [lib newFunctionWithName:fnName];
            if (!fn) {
                err = "Missing Metal function: " + kname;
                return false;
            }
            MTLComputePipelineDescriptor* pipeDesc = [[MTLComputePipelineDescriptor alloc] init];
            pipeDesc.computeFunction = fn;
            if (archive && load_from_archive) {
                pipeDesc.binaryArchives = @[archive];
            } else if (archive && !load_from_archive) {
                if (![archive addComputePipelineFunctionsWithDescriptor:pipeDesc error:&nsErr]) {
                    err = std::string("Archive add failed for ") + kname + ": " +
                          (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
                    return false;
                }
            }
            id<MTLComputePipelineState> pso =
                [impl_->device newComputePipelineStateWithDescriptor:pipeDesc
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&nsErr];
            if (!pso) {
                err = std::string("Pipeline creation failed for ") + kname + ": " +
                      (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
                return false;
            }
            impl_->pipelines[kname] = pso;
        }

        if (archive && !load_from_archive && archiveURL) {
            if (![archive serializeToURL:archiveURL error:&nsErr]) {
                err = std::string("Archive serialize failed: ") +
                      (nsErr ? [nsErr.localizedDescription UTF8String] : "unknown");
                return false;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }
}

MetalBuffer MetalCtx::create_nocopy_buffer(void* aligned_ptr, size_t aligned_bytes) {
    MetalBuffer buf;
    if (!aligned_ptr || aligned_bytes == 0) return buf;
    id<MTLBuffer> mb = [impl_->device newBufferWithBytesNoCopy:aligned_ptr
                                                        length:aligned_bytes
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
    if (!mb) return buf;
    buf.impl = (void*)CFBridgingRetain(mb);
    buf.contents = mb.contents;
    buf.length = mb.length;
    return buf;
}

MetalBuffer MetalCtx::create_shared_buffer(size_t bytes) {
    MetalBuffer buf;
    if (bytes == 0) return buf;
    id<MTLBuffer> mb = [impl_->device newBufferWithLength:bytes
                                                  options:MTLResourceStorageModeShared];
    if (!mb) return buf;
    buf.impl = (void*)CFBridgingRetain(mb);
    buf.contents = mb.contents;
    buf.length = mb.length;
    return buf;
}

MetalEvent MetalCtx::create_event() {
    MetalEvent ev;
    id<MTLSharedEvent> sev = [impl_->device newSharedEvent];
    if (sev) {
        ev.impl = (void*)CFBridgingRetain(sev);
    }
    return ev;
}

MetalCmdBuf MetalCtx::begin_cmd() {
    MetalCmdBuf cb;
    id<MTLCommandBuffer> mcb = [impl_->queue commandBuffer];
    if (mcb) {
        cb.impl = (void*)CFBridgingRetain(mcb);
    }
    return cb;
}

bool MetalCtx::dispatch(MetalCmdBuf& cmd,
                        const std::string& kernel_name,
                        const std::vector<BufferBinding>& buffers,
                        const std::vector<BytesBinding>& bytes_bindings,
                        Dim3 grid_threadgroups,
                        Dim3 threads_per_tg,
                        std::string& err) {
    auto it = impl_->pipelines.find(kernel_name);
    if (it == impl_->pipelines.end()) {
        err = "Unknown kernel: " + kernel_name;
        return false;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd.impl;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
        err = "Failed to create compute encoder";
        return false;
    }
    [enc setComputePipelineState:it->second];
    for (const auto& b : buffers) {
        if (!b.buf || !b.buf->impl) {
            [enc endEncoding];
            err = "Null buffer bound at index " + std::to_string(b.index);
            return false;
        }
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf->impl;
        [enc setBuffer:mb offset:b.offset atIndex:b.index];
    }
    for (const auto& bb : bytes_bindings) {
        [enc setBytes:bb.data length:bb.size atIndex:bb.index];
    }
    MTLSize grid = MTLSizeMake(grid_threadgroups.x, grid_threadgroups.y, grid_threadgroups.z);
    MTLSize tg = MTLSizeMake(threads_per_tg.x, threads_per_tg.y, threads_per_tg.z);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return true;
}

} // namespace proto
