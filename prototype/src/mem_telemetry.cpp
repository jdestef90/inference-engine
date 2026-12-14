#include "mem_telemetry.h"

#include <mach/mach.h>
#include <mach/task_info.h>
#include <sys/sysctl.h>
#include <sys/types.h>

namespace proto {

double phys_footprint_mib() {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 reinterpret_cast<task_info_t>(&vm_info), &count);
    if (kr != KERN_SUCCESS) return -1.0;
    return static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
}

double swap_used_mib() {
    struct xsw_usage xsw{};
    size_t len = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &len, nullptr, 0) != 0) return -1.0;
    return static_cast<double>(xsw.xsu_used) / (1024.0 * 1024.0);
}

int free_memory_pct() {
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&stat), &count) != KERN_SUCCESS) {
        return -1;
    }
    uint64_t free_pages = stat.free_count + stat.inactive_count + stat.speculative_count;
    uint64_t total_pages = free_pages + stat.active_count + stat.wire_count + stat.compressor_page_count;
    if (total_pages == 0) return -1;
    return static_cast<int>((free_pages * 100ULL) / total_pages);
}

} // namespace proto
