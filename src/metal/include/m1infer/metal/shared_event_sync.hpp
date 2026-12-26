#pragma once

#include <cstdint>
#include <memory>

namespace m1infer::metal {

// CPU<->GPU synchronization point for NVMe expert streaming (ADR-0004).
// Worker threads finish pread()s into shared buffers, then signal the
// MTLSharedEvent; command buffers encode a wait on that value so the GPU
// only dispatches experts after the streaming batch has landed.
class SharedEventSync {
public:
    explicit SharedEventSync(void* device);
    ~SharedEventSync();
    SharedEventSync(const SharedEventSync&) = delete;
    SharedEventSync& operator=(const SharedEventSync&) = delete;

    // Reserves and returns the next monotonically increasing signal value.
    std::uint64_t next_value();
    // Signals (CPU side) that streaming work for `value` is complete.
    void signal(std::uint64_t value);
    // Encodes [MTLCommandBuffer encodeSignalEvent:value:] on `command_buffer`.
    void encode_signal(void* command_buffer, std::uint64_t value);
    // Encodes [MTLCommandBuffer waitForEvent:value:] on `command_buffer`.
    void encode_wait(void* command_buffer, std::uint64_t value);
    std::uint64_t signalled_value() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::uint64_t next_value_ = 0;
};

} // namespace m1infer::metal
