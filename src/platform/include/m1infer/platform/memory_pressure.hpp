#pragma once

#include <m1infer/core/memory_pressure.hpp>

#include <memory>

namespace m1infer::platform {

// The single mapping from a DISPATCH_MEMORYPRESSURE bitmask to a level:
// Critical wins over Warn, and no bits means Normal.
core::MemoryPressureLevel memory_pressure_level(unsigned long dispatch_data);

// Darwin dispatch-source adapter for the core port (ADR-0008). Never null;
// start() reports whether the source could be created.
std::unique_ptr<core::MemoryPressureListener> make_darwin_memory_pressure_listener();

} // namespace m1infer::platform
