// Live macOS memory-pressure listener (ADR-0006): a
// DISPATCH_SOURCE_TYPE_MEMORYPRESSURE source reporting Normal/Warn/Critical
// to a C callback. Kept in Objective-C++ because dispatch event handlers are
// blocks; the context is heap-owned and freed by the source cancel handler.
// Lives in the metal library per ADR-0005 (finding #5): no .mm outside it.

#include <m1infer/metal/memory_pressure.hpp>

#include <dispatch/dispatch.h>

#include <cstdint>
#include <cstdlib>

namespace m1infer::metal {
namespace {

struct PressureContext {
    void (*callback)(int level, void* ctx) = nullptr; // 0 normal, 1 warn, 2 critical
    void* user_ctx = nullptr;
};

} // namespace

void* install_memory_pressure_listener(void (*callback)(int level, void* ctx), void* user_ctx) {
    if (!callback) return nullptr;
    auto* ctx = new PressureContext{callback, user_ctx};
    dispatch_source_t source = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL,
        dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    if (!source) {
        delete ctx;
        return nullptr;
    }
    dispatch_source_set_event_handler(source, ^{
        const unsigned long data = dispatch_source_get_data(source);
        int level = 0;
        if ((data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0) {
            level = 2;
        } else if ((data & DISPATCH_MEMORYPRESSURE_WARN) != 0) {
            level = 1;
        } else if ((data & DISPATCH_MEMORYPRESSURE_NORMAL) != 0) {
            level = 0;
        }
        callback(level, user_ctx);
    });
    dispatch_source_set_cancel_handler(source, ^{
        delete ctx;
    });
    dispatch_resume(source);
    // +1 transfer to the opaque handle; cancel_memory_pressure_listener
    // takes ownership back with __bridge_transfer (ARC forbids explicit
    // dispatch_retain/dispatch_release).
    return (__bridge_retained void*)source;
}

void cancel_memory_pressure_listener(void* raw_source) {
    if (!raw_source) return;
    dispatch_source_t source = (__bridge_transfer dispatch_source_t)raw_source;
    dispatch_source_cancel(source);
    // ARC releases the source at scope exit, balancing the retained handle.
}

} // namespace m1infer::metal
