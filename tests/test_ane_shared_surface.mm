// Zero-copy IOSurface handoff between Metal and CoreML/ANE (ticket #214).
//
// The handoff buffer must expose the same pages as an MTLBuffer (GPU) and an
// MLMultiArray (CoreML/ANE). This test writes through one view and reads
// through the other in both directions, which can only pass if there is no
// copy between them.

#include <m1infer/metal/ane_shared_surface.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

using m1infer::metal::AneSharedSurface;

TEST_CASE("fp16 surface aliases one allocation between Metal and CoreML") {
    AneSharedSurface surface(std::vector<std::size_t>{1, 16, 8}, 2);
    REQUIRE(surface.valid());
    REQUIRE(surface.base_address() != nullptr);
    CHECK(surface.shape() == std::vector<std::size_t>{1, 16, 8});
    CHECK(surface.size_bytes() >= 128 * 2);

    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)surface.metal_buffer();
    MLMultiArray* array = (__bridge MLMultiArray*)surface.multi_array();
    const bool has_buffer = buffer != nil;
    const bool has_array = array != nil;
    REQUIRE(has_buffer);
    REQUIRE(has_array);
    REQUIRE(array.dataType == MLMultiArrayDataTypeFloat16);

    auto* gpu = static_cast<std::uint16_t*>(buffer.contents);
    auto* ane = static_cast<std::uint16_t*>(array.dataPointer);
    // MLMultiArray may be strided; the default stride for a contiguous shape
    // is row-major, so the first 128 halfs are contiguous.
    CHECK(array.strides[2].longValue == 1);

    for (std::size_t i = 0; i < 128; ++i) {
        gpu[i] = static_cast<std::uint16_t>(i * 7 + 1);
    }
    for (std::size_t i = 0; i < 128; ++i) {
        CHECK(ane[i] == static_cast<std::uint16_t>(i * 7 + 1));
    }

    ane[3] = 0x7BFF; // fp16 max
    CHECK(gpu[3] == 0x7BFF);
}

TEST_CASE("surface rejects non-fp16 elements, bad shapes") {
    CHECK_THROWS_AS(AneSharedSurface(std::vector<std::size_t>{4, 8}, 4), std::invalid_argument);
    CHECK_THROWS_AS(AneSharedSurface(std::vector<std::size_t>{}, 2), std::invalid_argument);
    CHECK_THROWS_AS(AneSharedSurface(std::vector<std::size_t>{4, 0}, 2), std::invalid_argument);
}

TEST_CASE("surface is move-only and release is idempotent") {
    AneSharedSurface a(std::vector<std::size_t>{8}, 2);
    REQUIRE(a.valid());
    AneSharedSurface b(std::move(a));
    CHECK_FALSE(a.valid());
    CHECK(b.valid());
    b.release();
    CHECK_FALSE(b.valid());
    b.release();
}
