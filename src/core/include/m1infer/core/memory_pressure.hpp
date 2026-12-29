#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace m1infer::core {

// Live memory-pressure level from the OS, in escalation order (ADR-0006).
enum class MemoryPressureLevel { Normal, Warn, Critical };

// Point-in-time host/process memory snapshot used for proactive swap and
// footprint auto-trim (#336) before macOS emits MEMORYPRESSURE_WARN.
struct HostMemorySample {
    bool valid = false;
    std::uint64_t swap_used_bytes = 0;      // vm.swapusage xsu_used
    std::uint64_t swap_total_bytes = 0;     // vm.swapusage xsu_total
    std::uint64_t phys_footprint_bytes = 0; // process TASK_VM_INFO phys_footprint
    std::uint64_t host_total_bytes = 0;     // hw.memsize
    std::uint64_t host_free_bytes = 0;      // free + inactive + purgeable estimate
};

// Port for a live memory-pressure source. The Darwin adapter lives in
// m1infer::platform (ADR-0009); tests inject a fake to drive the ladder.
class MemoryPressureListener {
public:
    using Sink = std::function<void(MemoryPressureLevel)>;

    virtual ~MemoryPressureListener() = default;

    // Starts delivering levels to `sink`; idempotent. Returns false when the
    // platform source is unavailable.
    virtual bool start(Sink sink) = 0;
    // Stops delivery and releases the source; idempotent.
    virtual void stop() = 0;
    // Optional proactive telemetry sample; returns invalid sample if unsupported.
    virtual HostMemorySample sample() const { return {}; }
};

} // namespace m1infer::core
