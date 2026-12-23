#pragma once

#include <cstddef>
#include <memory>
#include <vector>

namespace m1infer::metal {

// Zero-copy handoff buffer shared by Metal and CoreML/ANE (ticket #214).
//
// Backed by a CVPixelBuffer (IOSurface). The same pages are exposed as an
// MTLBuffer for Metal kernels and as an MLMultiArray for CoreML model I/O, so
// neither side copies: the GPU writes the activation, the ANE reads it in
// place, and the result is read back without a blit. Elements are fp16 (the
// ANE's compute precision); the MLMultiArray pixel-buffer initializer only
// accepts the half-float single-component format.
class AneSharedSurface {
public:
    explicit AneSharedSurface(std::vector<std::size_t> shape, std::size_t element_bytes = 2);
    ~AneSharedSurface();

    // Move-only.
    AneSharedSurface(const AneSharedSurface&) = delete;
    AneSharedSurface& operator=(const AneSharedSurface&) = delete;
    AneSharedSurface(AneSharedSurface&& other) noexcept;
    AneSharedSurface& operator=(AneSharedSurface&& other) noexcept;

    // Opaque handles: id<MTLBuffer> and MLMultiArray* (no ownership transfer).
    void* metal_buffer() const;
    void* multi_array() const;

    // CPU-visible base address of the shared allocation.
    void* base_address() const;
    std::size_t size_bytes() const;
    const std::vector<std::size_t>& shape() const;

    bool valid() const;
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
