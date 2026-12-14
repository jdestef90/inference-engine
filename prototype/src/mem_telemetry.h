#pragma once

namespace proto {

double phys_footprint_mib();
double swap_used_mib();
int free_memory_pct();

struct MemSnapshot {
    double footprint_mib = 0.0;
    double swap_mib = 0.0;
    int free_pct = 0;
};

inline MemSnapshot capture_mem() {
    return MemSnapshot{phys_footprint_mib(), swap_used_mib(), free_memory_pct()};
}

} // namespace proto
