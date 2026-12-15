#pragma once

namespace m1infer::metal {

// Live macOS memory-pressure listener (ADR-0005 ObjC++ isolation, ADR-0006
// ladder): a DISPATCH_SOURCE_TYPE_MEMORYPRESSURE source reporting
// Normal(0)/Warn(1)/Critical(2) to a C callback. The implementation lives
// in memory_pressure.mm inside the metal library (the only place .mm and
// -fobjc-arc are allowed); callers link m1infer::metal and see only this
// C++ API. Returns an opaque owning handle (dispatch source), or nullptr
// when installation fails.
void* install_memory_pressure_listener(void (*callback)(int level, void* ctx), void* user_ctx);
void cancel_memory_pressure_listener(void* source);

} // namespace m1infer::metal
