// Darwin memory-pressure listener (ADR-0006 pressure valve, ADR-0009): a
// DISPATCH_SOURCE_TYPE_MEMORYPRESSURE source behind the core port. This is a
// platform OS facility, not Metal; the file is Objective-C++ because dispatch
// event handlers are blocks. It is the only place the dispatch bitmask is
// mapped to MemoryPressureLevel.

#include <m1infer/platform/memory_pressure.hpp>

#include <dispatch/dispatch.h>

#include <memory>

namespace m1infer::platform {
namespace {

class DarwinMemoryPressureListener final : public core::MemoryPressureListener {
public:
    ~DarwinMemoryPressureListener() override { stop(); }

    bool start(Sink sink) override {
        if (source_) return true; // idempotent
        if (!sink) return false;
        dispatch_source_t source = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
                DISPATCH_MEMORYPRESSURE_CRITICAL,
            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (!source) return false;
        dispatch_source_set_event_handler(source, ^{
            const unsigned long data = dispatch_source_get_data(source);
            sink(memory_pressure_level(data));
        });
        dispatch_resume(source);
        // +1 transfer to the opaque handle; stop() takes ownership back with
        // __bridge_transfer (ARC forbids explicit dispatch_retain/release).
        source_ = (__bridge_retained void*)source;
        return true;
    }

    void stop() override {
        if (!source_) return;
        dispatch_source_t source = (__bridge_transfer dispatch_source_t)source_;
        source_ = nullptr;
        dispatch_source_cancel(source);
        // ARC releases the source at scope exit, balancing the retained handle.
    }

private:
    void* source_ = nullptr;
};

} // namespace

core::MemoryPressureLevel memory_pressure_level(unsigned long data) {
    if ((data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0) return core::MemoryPressureLevel::Critical;
    if ((data & DISPATCH_MEMORYPRESSURE_WARN) != 0) return core::MemoryPressureLevel::Warn;
    return core::MemoryPressureLevel::Normal;
}

std::unique_ptr<core::MemoryPressureListener> make_darwin_memory_pressure_listener() {
    return std::make_unique<DarwinMemoryPressureListener>();
}

} // namespace m1infer::platform
