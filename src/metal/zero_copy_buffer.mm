#include <m1infer/metal/zero_copy_buffer.hpp>

#include <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <unistd.h>

#import <Foundation/Foundation.h>

namespace m1infer::metal {

namespace {

// Page-aligned size for vm_allocate (M1 macOS pages are 16 KiB).
std::size_t align_up_pages(std::size_t bytes) {
    const std::size_t page_size = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    return (bytes + page_size - 1) / page_size * page_size;
}

} // namespace

std::uint64_t max_buffer_length(const void* device) {
    id<MTLDevice> dev = device != nullptr ? (__bridge id<MTLDevice>)device
                                          : MTLCreateSystemDefaultDevice();
    return dev == nil ? 0 : static_cast<std::uint64_t>(dev.maxBufferLength);
}

struct ZeroCopyBuffer::Impl {
    void* address = nullptr;
    std::size_t size = 0;
    id<MTLBuffer> buffer = nil;
};

ZeroCopyBuffer::ZeroCopyBuffer() = default;

ZeroCopyBuffer::~ZeroCopyBuffer() {
    release();
}

ZeroCopyBuffer::ZeroCopyBuffer(ZeroCopyBuffer&& other) noexcept
    : impl_(std::move(other.impl_)) {
    other.impl_ = std::make_unique<Impl>();
}

ZeroCopyBuffer& ZeroCopyBuffer::operator=(ZeroCopyBuffer&& other) noexcept {
    if (this != &other) {
        release();
        impl_ = std::move(other.impl_);
        other.impl_ = std::make_unique<Impl>();
    }
    return *this;
}

ZeroCopyBuffer::ZeroCopyBuffer(std::size_t bytes)
    : impl_(std::make_unique<Impl>()) {
    if (bytes == 0) {
        throw std::bad_alloc();
    }

    const std::size_t aligned = align_up_pages(bytes);

    // vm_allocate-backed pages so phys_footprint drops immediately on
    // vm_deallocate (prototype #9 reclamation invariant, ADR-0006).
    vm_address_t address = 0;
    kern_return_t kr = vm_allocate(mach_task_self(), &address, aligned, VM_FLAGS_ANYWHERE);
    if (kr != KERN_SUCCESS) {
        throw std::bad_alloc();
    }
    impl_->address = reinterpret_cast<void*>(address);
    impl_->size = aligned;

    // Zero-copy shared-storage MTLBuffer over the vm_allocate pages.
    // The no-op deallocator keeps ownership with us: vm_deallocate on
    // release() reclaims phys_footprint synchronously.
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            vm_deallocate(mach_task_self(), address, aligned);
            impl_->address = nullptr;
            impl_->size = 0;
            throw std::runtime_error("MTLCreateSystemDefaultDevice returned nil");
        }
        impl_->buffer = [device newBufferWithBytesNoCopy:impl_->address
                                                  length:impl_->size
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (impl_->buffer == nil) {
            vm_deallocate(mach_task_self(), address, aligned);
            impl_->address = nullptr;
            impl_->size = 0;
            throw std::runtime_error("newBufferWithBytesNoCopy failed");
        }
    }
}

void* ZeroCopyBuffer::contents() const {
    return impl_ ? impl_->address : nullptr;
}

std::size_t ZeroCopyBuffer::size() const {
    return impl_ ? impl_->size : 0;
}

bool ZeroCopyBuffer::valid() const {
    return impl_ && impl_->address != nullptr && impl_->buffer != nil;
}

void* ZeroCopyBuffer::native_buffer() const {
    // Bridge id<MTLBuffer> to an opaque void* handle (no ownership transfer).
    return impl_ ? (__bridge void*)impl_->buffer : nullptr;
}

void ZeroCopyBuffer::release() {
    if (!impl_) {
        return;
    }
    @autoreleasepool {
        impl_->buffer = nil;
    }
    if (impl_->address != nullptr) {
        vm_deallocate(mach_task_self(),
                      reinterpret_cast<vm_address_t>(impl_->address),
                      impl_->size);
        impl_->address = nullptr;
        impl_->size = 0;
    }
}

struct ScratchHeap::Impl {
    id<MTLHeap> heap = nil;
    id<MTLBuffer> buffer = nil;
    std::size_t size = 0;
    std::size_t heap_size = 0;
};

ScratchHeap::ScratchHeap() = default;

ScratchHeap::~ScratchHeap() {
    release();
}

ScratchHeap::ScratchHeap(ScratchHeap&& other) noexcept
    : impl_(std::move(other.impl_)) {
    other.impl_ = std::make_unique<Impl>();
}

ScratchHeap& ScratchHeap::operator=(ScratchHeap&& other) noexcept {
    if (this != &other) {
        release();
        impl_ = std::move(other.impl_);
        other.impl_ = std::make_unique<Impl>();
    }
    return *this;
}

ScratchHeap::ScratchHeap(std::size_t bytes, const void* device)
    : impl_(std::make_unique<Impl>()) {
    if (bytes == 0) {
        throw std::bad_alloc();
    }
    const std::size_t aligned = align_up_pages(bytes);
    @autoreleasepool {
        id<MTLDevice> dev = device != nullptr ? (__bridge id<MTLDevice>)device
                                              : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            throw std::runtime_error("MTLCreateSystemDefaultDevice returned nil");
        }
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        const MTLSizeAndAlign sa = [dev heapBufferSizeAndAlignWithLength:aligned options:opts];
        const std::size_t req_heap_size =
            align_up_pages(std::max<std::size_t>(aligned, sa.size));

        MTLHeapDescriptor* desc = [[MTLHeapDescriptor alloc] init];
        desc.size = req_heap_size;
        desc.storageMode = MTLStorageModeShared;
        desc.type = MTLHeapTypeAutomatic;
        // Metal defaults heap-allocated resources to MTLHazardTrackingModeUntracked
        // (unlike device buffers). Serial compute encoders on the same command
        // buffer (e.g., PLE sublayer) rely on automatic read-after-write hazards
        // across this shared scratch buffer.
        desc.hazardTrackingMode = MTLHazardTrackingModeTracked;

        impl_->heap = [dev newHeapWithDescriptor:desc];
        if (impl_->heap == nil) {
            throw std::bad_alloc();
        }
        impl_->buffer = [impl_->heap newBufferWithLength:aligned options:opts];
        if (impl_->buffer == nil) {
            impl_->heap = nil;
            throw std::bad_alloc();
        }
        impl_->size = aligned;
        impl_->heap_size = static_cast<std::size_t>(impl_->heap.size);
    }
}

void* ScratchHeap::contents() const {
    return (impl_ && impl_->buffer != nil) ? [impl_->buffer contents] : nullptr;
}

std::size_t ScratchHeap::size() const {
    return impl_ ? impl_->size : 0;
}

std::size_t ScratchHeap::heap_size() const {
    return impl_ ? impl_->heap_size : 0;
}

bool ScratchHeap::valid() const {
    return impl_ && impl_->heap != nil && impl_->buffer != nil;
}

void* ScratchHeap::native_buffer() const {
    return impl_ ? (__bridge void*)impl_->buffer : nullptr;
}

void* ScratchHeap::native_heap() const {
    return impl_ ? (__bridge void*)impl_->heap : nullptr;
}

void ScratchHeap::release() {
    if (!impl_) {
        return;
    }
    @autoreleasepool {
        impl_->buffer = nil;
        impl_->heap = nil;
    }
    impl_->size = 0;
    impl_->heap_size = 0;
}

} // namespace m1infer::metal