#pragma once

#include <functional>
#include <memory>

namespace m1infer::core {

// Live memory-pressure level from the OS, in escalation order (ADR-0006).
enum class MemoryPressureLevel { Normal, Warn, Critical };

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
};

} // namespace m1infer::core
