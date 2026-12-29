#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/platform/memory_pressure.hpp>

#include <dispatch/dispatch.h>

namespace {

using m1infer::core::MemoryPressureLevel;
using m1infer::platform::memory_pressure_level;

} // namespace

TEST_CASE("platform: dispatch memory-pressure bitmask maps to exactly one level") {
    CHECK(memory_pressure_level(DISPATCH_MEMORYPRESSURE_NORMAL) == MemoryPressureLevel::Normal);
    CHECK(memory_pressure_level(DISPATCH_MEMORYPRESSURE_WARN) == MemoryPressureLevel::Warn);
    CHECK(memory_pressure_level(DISPATCH_MEMORYPRESSURE_CRITICAL) == MemoryPressureLevel::Critical);
    // Critical wins over Warn when bits overlap; no bits is Normal.
    CHECK(memory_pressure_level(DISPATCH_MEMORYPRESSURE_WARN |
                                DISPATCH_MEMORYPRESSURE_CRITICAL) ==
          MemoryPressureLevel::Critical);
    CHECK(memory_pressure_level(0) == MemoryPressureLevel::Normal);
}

TEST_CASE("platform: Darwin listener starts idempotently and stops idempotently") {
    auto listener = m1infer::platform::make_darwin_memory_pressure_listener();
    REQUIRE(listener);
    int calls = 0;
    auto sink = [&calls](MemoryPressureLevel) { ++calls; };
    CHECK(listener->start(sink));
    CHECK(listener->start(sink)); // already started: no second source
    listener->stop();
    listener->stop(); // already stopped: no-op
    CHECK(calls == 0); // no real OS pressure was generated
}

TEST_CASE("platform: sample_darwin_host_memory returns valid host/process telemetry (#336)") {
    const auto sample = m1infer::platform::sample_darwin_host_memory();
    CHECK(sample.valid);
    CHECK(sample.host_total_bytes > 0);
    CHECK(sample.phys_footprint_bytes > 0);
    CHECK(sample.host_free_bytes > 0);
    CHECK(sample.host_free_bytes <= sample.host_total_bytes);
}
