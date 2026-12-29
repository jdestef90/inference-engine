// Darwin memory-pressure listener (ADR-0006 pressure valve, ADR-0009): a
// DISPATCH_SOURCE_TYPE_MEMORYPRESSURE source behind the core port. This is a
// platform OS facility, not Metal; the file is Objective-C++ because dispatch
// event handlers are blocks. It is the only place the dispatch bitmask is
// mapped to MemoryPressureLevel.

#include <m1infer/platform/memory_pressure.hpp>

#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>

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

    core::HostMemorySample sample() const override {
        return sample_darwin_host_memory();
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

core::HostMemorySample sample_darwin_host_memory() {
    core::HostMemorySample out;

    struct xsw_usage xsu{};
    size_t xsu_len = sizeof(xsu);
    if (sysctlbyname("vm.swapusage", &xsu, &xsu_len, nullptr, 0) == 0) {
        out.swap_used_bytes = xsu.xsu_used;
        out.swap_total_bytes = xsu.xsu_total;
        out.valid = true;
    }

    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        out.phys_footprint_bytes = vm_info.phys_footprint;
        out.valid = true;
    }

    std::uint64_t memsize = 0;
    size_t mem_len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &mem_len, nullptr, 0) == 0) {
        out.host_total_bytes = memsize;
    }

    vm_size_t page_size = 0;
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t host_count = HOST_VM_INFO64_COUNT;
    if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat),
                          &host_count) == KERN_SUCCESS) {
        const std::uint64_t avail_pages =
            static_cast<std::uint64_t>(vm_stat.free_count) +
            static_cast<std::uint64_t>(vm_stat.inactive_count) +
            static_cast<std::uint64_t>(vm_stat.purgeable_count);
        out.host_free_bytes = avail_pages * static_cast<std::uint64_t>(page_size);
        out.valid = true;
    }
    return out;
}

std::unique_ptr<core::MemoryPressureListener> make_darwin_memory_pressure_listener() {
    return std::make_unique<DarwinMemoryPressureListener>();
}

} // namespace m1infer::platform
