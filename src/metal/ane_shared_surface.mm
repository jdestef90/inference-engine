#include <m1infer/metal/ane_shared_surface.hpp>

#include <CoreML/CoreML.h>
#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>
#include <Metal/Metal.h>

#import <Foundation/Foundation.h>

#include <numeric>
#include <stdexcept>
#include <utility>

namespace m1infer::metal {

struct AneSharedSurface::Impl {
    CVPixelBufferRef pixel_buffer = nullptr;
    id<MTLBuffer> buffer = nil;
    MLMultiArray* multi_array = nil;
    std::vector<std::size_t> shape;
    std::size_t size = 0;
};

AneSharedSurface::AneSharedSurface(std::vector<std::size_t> shape, std::size_t element_bytes)
    : impl_(std::make_unique<Impl>()) {
    if (shape.empty() || element_bytes == 0) {
        throw std::invalid_argument("AneSharedSurface: shape and element size are required");
    }
    const std::size_t elements =
        std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    if (elements == 0 || elements > static_cast<std::size_t>(UINT32_MAX)) {
        throw std::invalid_argument("AneSharedSurface: unsupported element count");
    }
    // CoreML requires the pixel buffer width to equal the last tensor
    // dimension; the remaining dimensions fold into the height.
    const std::size_t width = shape.back();
    const std::size_t height = elements / width;
    OSType format = 0;
    if (element_bytes == 2) {
        format = kCVPixelFormatType_OneComponent16Half;
    } else {
        // The ANE computes in FP16 and MLMultiArray's IOSurface initializer
        // only accepts the half-float single-component pixel format here.
        throw std::invalid_argument("AneSharedSurface: only 2-byte (fp16) elements are supported");
    }

    @autoreleasepool {
        NSDictionary* attrs = @{
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
            (id)kCVPixelBufferMetalCompatibilityKey : @YES,
        };
        CVReturn cv = CVPixelBufferCreate(kCFAllocatorDefault,
                                         static_cast<size_t>(width),
                                         static_cast<size_t>(height), format,
                                         (__bridge CFDictionaryRef)attrs,
                                         &impl_->pixel_buffer);
        if (cv != kCVReturnSuccess || impl_->pixel_buffer == nullptr) {
            throw std::runtime_error("AneSharedSurface: CVPixelBufferCreate failed");
        }

        NSMutableArray<NSNumber*>* ns_shape = [NSMutableArray arrayWithCapacity:shape.size()];
        for (const std::size_t d : shape) {
            [ns_shape addObject:@(d)];
        }
        impl_->multi_array =
            [[MLMultiArray alloc] initWithPixelBuffer:impl_->pixel_buffer shape:ns_shape];
        if (impl_->multi_array == nil) {
            CVPixelBufferRelease(impl_->pixel_buffer);
            impl_->pixel_buffer = nullptr;
            throw std::runtime_error("AneSharedSurface: MLMultiArray initWithPixelBuffer failed");
        }

        IOSurfaceRef surface = CVPixelBufferGetIOSurface(impl_->pixel_buffer);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (surface == nullptr || device == nil) {
            impl_->multi_array = nil;
            CVPixelBufferRelease(impl_->pixel_buffer);
            impl_->pixel_buffer = nullptr;
            throw std::runtime_error("AneSharedSurface: no IOSurface or Metal device");
        }
        // IOSurfaceGetBaseAddress is valid without locking, and the allocation
        // size is page-aligned as newBufferWithBytesNoCopy requires.
        void* base = IOSurfaceGetBaseAddress(surface);
        const std::size_t bytes = IOSurfaceGetAllocSize(surface);
        impl_->buffer = [device newBufferWithBytesNoCopy:base
                                                 length:bytes
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (impl_->buffer == nil) {
            impl_->multi_array = nil;
            CVPixelBufferRelease(impl_->pixel_buffer);
            impl_->pixel_buffer = nullptr;
            throw std::runtime_error("AneSharedSurface: newBufferWithBytesNoCopy failed");
        }
        impl_->shape = std::move(shape);
        impl_->size = bytes;
    }
}

AneSharedSurface::~AneSharedSurface() {
    release();
}

AneSharedSurface::AneSharedSurface(AneSharedSurface&& other) noexcept
    : impl_(std::move(other.impl_)) {
    other.impl_ = std::make_unique<Impl>();
}

AneSharedSurface& AneSharedSurface::operator=(AneSharedSurface&& other) noexcept {
    if (this != &other) {
        release();
        impl_ = std::move(other.impl_);
        other.impl_ = std::make_unique<Impl>();
    }
    return *this;
}

void* AneSharedSurface::metal_buffer() const {
    return impl_ ? (__bridge void*)impl_->buffer : nullptr;
}

void* AneSharedSurface::multi_array() const {
    return impl_ ? (__bridge void*)impl_->multi_array : nullptr;
}

void* AneSharedSurface::base_address() const {
    if (!impl_ || impl_->pixel_buffer == nullptr) {
        return nullptr;
    }
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(impl_->pixel_buffer);
    return surface != nullptr ? IOSurfaceGetBaseAddress(surface) : nullptr;
}

std::size_t AneSharedSurface::size_bytes() const {
    return impl_ ? impl_->size : 0;
}

const std::vector<std::size_t>& AneSharedSurface::shape() const {
    return impl_->shape;
}

bool AneSharedSurface::valid() const {
    return impl_ && impl_->pixel_buffer != nullptr && impl_->buffer != nil &&
           impl_->multi_array != nil;
}

void AneSharedSurface::release() {
    if (!impl_) {
        return;
    }
    @autoreleasepool {
        impl_->buffer = nil;
        impl_->multi_array = nil;
        if (impl_->pixel_buffer != nullptr) {
            CVPixelBufferRelease(impl_->pixel_buffer);
            impl_->pixel_buffer = nullptr;
        }
    }
    impl_->size = 0;
    impl_->shape.clear();
}

} // namespace m1infer::metal
