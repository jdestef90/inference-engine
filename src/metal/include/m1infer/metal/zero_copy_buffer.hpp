#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace m1infer::metal {

// Maximum length of a single MTLBuffer on `device` (id<MTLDevice>;
// nullptr queries the system default device). Single-buffer pools (e.g.
// the Expert Cache) must stay under this limit.
std::uint64_t max_buffer_length(const void* device);

// Page-aligned, zero-copy MTLResourceStorageModeShared buffer backed by
// vm_allocate/vm_deallocate (ADR-0006, prototype #9 reclamation invariant).
//
// Large zero-copy Metal pools MUST be backed by vm_allocate rather than
// posix_memalign/free so synchronous clean-unload and Model-Swap Turns drop
// phys_footprint immediately instead of deferring OS reclamation.
//
// The MTLBuffer is created with newBufferWithBytesNoCopy: so the GPU reads
// the vm_allocate pages directly (no copy into Metal-managed storage).
class ZeroCopyBuffer {
public:
    ZeroCopyBuffer();
    ~ZeroCopyBuffer();

    // Move-only.
    ZeroCopyBuffer(const ZeroCopyBuffer&) = delete;
    ZeroCopyBuffer& operator=(const ZeroCopyBuffer&) = delete;
    ZeroCopyBuffer(ZeroCopyBuffer&& other) noexcept;
    ZeroCopyBuffer& operator=(ZeroCopyBuffer&& other) noexcept;

    // Allocates `bytes` (rounded up to a 16 KiB page multiple) via
    // vm_allocate and wraps it in a shared-storage MTLBuffer with a
    // no-op deallocator (we own the lifetime).
    // Throws std::bad_alloc if vm_allocate or buffer creation fails.
    explicit ZeroCopyBuffer(std::size_t bytes);

    void* contents() const;
    std::size_t size() const;
    bool valid() const;

    // MTLBuffer as an opaque handle (id<MTLBuffer>).
    void* native_buffer() const;

    // Explicitly releases the vm_allocate region and the MTLBuffer.
    // Idempotent. After release(), valid() == false.
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Layer-aliased activation scratch backed by a single MTLStorageModeShared
// MTLHeap (ADR-0004). Exposes a single MTLBuffer spanning the heap so
// layer-aliased byte offsets work uniformly across all Metal kernels.
class ScratchHeap {
public:
    ScratchHeap();
    ~ScratchHeap();

    ScratchHeap(const ScratchHeap&) = delete;
    ScratchHeap& operator=(const ScratchHeap&) = delete;
    ScratchHeap(ScratchHeap&& other) noexcept;
    ScratchHeap& operator=(ScratchHeap&& other) noexcept;

    explicit ScratchHeap(std::size_t bytes, const void* device = nullptr);

    void* contents() const;
    std::size_t size() const;
    std::size_t heap_size() const;
    bool valid() const;

    // Opaque handles (id<MTLBuffer> and id<MTLHeap>).
    void* native_buffer() const;
    void* native_heap() const;

    // Explicitly releases the MTLBuffer and MTLHeap. Idempotent.
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal