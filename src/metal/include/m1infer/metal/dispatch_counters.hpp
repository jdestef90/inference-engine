#pragma once

#include <cstdint>

namespace m1infer::metal {

// Process-wide dispatch counters for stage attribution (ticket #121).
//
// DenseKernels bumps these on every command-buffer wait and every compute
// encoder it opens. They are off by default, so a normal run pays only one
// relaxed flag load per event; the stage profiler turns them on when
// M1INFER_STAGE_PROFILE is set and snapshots them around each decode token.
struct DispatchCounts {
    std::uint64_t waits = 0;
    std::uint64_t encoders = 0;
};

void set_dispatch_counting(bool enabled);
bool dispatch_counting_enabled();

// Totals since the last reset_dispatch_counts().
DispatchCounts dispatch_counts();
void reset_dispatch_counts();

} // namespace m1infer::metal
