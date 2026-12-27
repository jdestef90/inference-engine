// ZeroCopyBuffer reclamation invariant test (ticket #16, ADR-0006).
//
// Verifies the prototype #9 finding: large zero-copy Metal pools backed by
// vm_allocate/vm_deallocate reclaim phys_footprint immediately on release
// (instead of deferring OS reclamation), with 0.00 MiB swap growth.
//
// The test is a .mm file because ZeroCopyBuffer wraps an MTLBuffer.

#import <Metal/Metal.h>

#include <m1infer/metal/zero_copy_buffer.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr std::uint64_t kDeltaTolerance = 8ULL * 1024 * 1024;

std::uint64_t baseline_tolerance(std::size_t touched_bytes) {
#if defined(__SANITIZE_ADDRESS__)
    return kDeltaTolerance + (touched_bytes / 8) + (8ULL * 1024 * 1024);
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    return kDeltaTolerance + (touched_bytes / 8) + (8ULL * 1024 * 1024);
#else
    (void)touched_bytes;
    return kDeltaTolerance;
#endif
#else
    (void)touched_bytes;
    return kDeltaTolerance;
#endif
}

// Current process phys_footprint in bytes (task_vm_info.phys_footprint).
std::uint64_t phys_footprint_bytes() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 reinterpret_cast<int*>(&info), &count);
    CHECK(kr == KERN_SUCCESS);
    return static_cast<std::uint64_t>(info.phys_footprint);
}

// System-wide swap usage in bytes (sysctl vm.swapusage).
std::uint64_t swap_used_bytes() {
    struct xsw_usage xsu;
    size_t len = sizeof(xsu);
    int mib[2] = {CTL_VM, VM_SWAPUSAGE};
    if (sysctl(mib, 2, &xsu, &len, nullptr, 0) != 0) {
        CHECK(false);
        return 0;
    }
    return static_cast<std::uint64_t>(xsu.xsu_used);
}

} // namespace

TEST_CASE("ZeroCopyBuffer reclaims phys_footprint immediately on release") {
    // Allocate a large buffer (256 MiB) to make the phys_footprint delta obvious.
    const std::size_t size = 256ULL * 1024 * 1024;
    
    std::uint64_t baseline_footprint = phys_footprint_bytes();
    std::uint64_t allocated_footprint = 0;
    
    {
        m1infer::metal::ZeroCopyBuffer buffer(size);
        
        // Touch the buffer to ensure it's committed.
        std::memset(buffer.contents(), 0xAB, size);
        
        allocated_footprint = phys_footprint_bytes();
        
        // The footprint must have grown by at least the buffer size.
        CHECK(allocated_footprint >= baseline_footprint + size);
    }
    
    // After release, phys_footprint must drop immediately back near baseline
    // (rather than deferring OS reclamation).
    std::uint64_t released_footprint = phys_footprint_bytes();
    
    CHECK(released_footprint < allocated_footprint);
    CHECK(allocated_footprint - released_footprint >= size - kDeltaTolerance);
    CHECK(released_footprint <= baseline_footprint + baseline_tolerance(size));
}

// [perf]: the 0.00 MiB swap-growth invariant is measured system-wide, so any
// other process swapping on a shared machine can fail it. It is only
// registered under -DM1INFER_PERF_TESTS=ON (ctest label `perf`).
TEST_CASE("ZeroCopyBuffer allocation keeps system swap flat [perf]") {
    const std::size_t size = 256ULL * 1024 * 1024;
    const std::uint64_t baseline_swap = swap_used_bytes();
    
    {
        m1infer::metal::ZeroCopyBuffer buffer(size);
        std::memset(buffer.contents(), 0xAB, size);
        // Swap must not grow while the pool is resident.
        CHECK(swap_used_bytes() <= baseline_swap);
    }
    
    // ...nor after it is released.
    CHECK(swap_used_bytes() <= baseline_swap);
}

TEST_CASE("ZeroCopyBuffer supports multiple concurrent allocations") {
    const std::size_t size = 64ULL * 1024 * 1024;
    
    std::uint64_t baseline_footprint = phys_footprint_bytes();
    std::uint64_t allocated_footprint = 0;
    
    {
        m1infer::metal::ZeroCopyBuffer buf1(size);
        m1infer::metal::ZeroCopyBuffer buf2(size);
        m1infer::metal::ZeroCopyBuffer buf3(size);
        
        std::memset(buf1.contents(), 0x01, size);
        std::memset(buf2.contents(), 0x02, size);
        std::memset(buf3.contents(), 0x03, size);
        
        allocated_footprint = phys_footprint_bytes();
        CHECK(allocated_footprint >= baseline_footprint + (3 * size));
    }
    
    std::uint64_t released_footprint = phys_footprint_bytes();
    CHECK(released_footprint < allocated_footprint);
    CHECK(allocated_footprint - released_footprint >= (3 * size) - kDeltaTolerance);
    CHECK(released_footprint <= baseline_footprint + baseline_tolerance(3 * size));
}

TEST_CASE("ScratchHeap backs activation scratch with a single MTLHeap and releases cleanly") {
    const std::size_t size = 1024ULL * 1024; // 1 MiB
    m1infer::metal::ScratchHeap heap(size);
    CHECK(heap.valid());
    CHECK(heap.size() >= size);
    CHECK(heap.heap_size() >= heap.size());
    CHECK(heap.native_heap() != nullptr);
    CHECK(heap.native_buffer() != nullptr);
    CHECK(heap.contents() != nullptr);

    auto* bytes = static_cast<std::uint8_t*>(heap.contents());
    bytes[0] = 0x5Au;
    bytes[size - 1] = 0xA5u;
    CHECK(bytes[0] == 0x5Au);
    CHECK(bytes[size - 1] == 0xA5u);

    id<MTLHeap> mtl_heap = (__bridge id<MTLHeap>)heap.native_heap();
    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>)heap.native_buffer();
    CHECK(mtl_heap.hazardTrackingMode == MTLHazardTrackingModeTracked);
    CHECK(mtl_buf.hazardTrackingMode == MTLHazardTrackingModeTracked);

    heap.release();
    CHECK_FALSE(heap.valid());
    CHECK(heap.native_heap() == nullptr);
    CHECK(heap.native_buffer() == nullptr);
    CHECK(heap.contents() == nullptr);
    CHECK(heap.size() == 0);
}
