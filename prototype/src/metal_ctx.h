#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace proto {

struct Dim3 {
    uint32_t x = 1, y = 1, z = 1;
};

struct MetalBuffer {
    void* impl = nullptr; // retained id<MTLBuffer>
    void* contents = nullptr;
    size_t length = 0;

    MetalBuffer() = default;
    ~MetalBuffer();
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    void release();
    bool valid() const { return impl != nullptr; }
};

struct MetalEvent {
    void* impl = nullptr; // retained id<MTLSharedEvent>

    MetalEvent() = default;
    ~MetalEvent();
    MetalEvent(const MetalEvent&) = delete;
    MetalEvent& operator=(const MetalEvent&) = delete;
    MetalEvent(MetalEvent&& other) noexcept;
    MetalEvent& operator=(MetalEvent&& other) noexcept;

    void signal_from_cpu(uint64_t value);
    uint64_t signaled_value() const;
    void release();
};

struct BufferBinding {
    uint32_t index = 0;
    const MetalBuffer* buf = nullptr;
    size_t offset = 0;
};

struct BytesBinding {
    uint32_t index = 0;
    const void* data = nullptr;
    size_t size = 0;
};

struct MetalCmdBuf {
    void* impl = nullptr; // retained id<MTLCommandBuffer>

    MetalCmdBuf() = default;
    ~MetalCmdBuf();
    MetalCmdBuf(const MetalCmdBuf&) = delete;
    MetalCmdBuf& operator=(const MetalCmdBuf&) = delete;
    MetalCmdBuf(MetalCmdBuf&& other) noexcept;
    MetalCmdBuf& operator=(MetalCmdBuf&& other) noexcept;

    void encode_wait_event(const MetalEvent& ev, uint64_t value);
    void encode_signal_event(const MetalEvent& ev, uint64_t value);
    void commit();
    void wait_until_completed();
    double gpu_elapsed_ms() const;
    void release();
};

class MetalCtx {
public:
    MetalCtx();
    ~MetalCtx();

    bool init(std::string& err);
    std::string device_name() const;
    double recommended_max_working_set_mib() const;
    double current_allocated_mib() const;

    bool compile_kernels(const std::string& metal_path,
                         const std::vector<std::string>& kernel_names,
                         const std::string& archive_path,
                         bool load_from_archive,
                         double& out_ms,
                         std::string& err);

    MetalBuffer create_nocopy_buffer(void* aligned_ptr, size_t aligned_bytes);
    MetalBuffer create_shared_buffer(size_t bytes);
    MetalEvent create_event();
    MetalCmdBuf begin_cmd();

    bool dispatch(MetalCmdBuf& cmd,
                  const std::string& kernel_name,
                  const std::vector<BufferBinding>& buffers,
                  const std::vector<BytesBinding>& bytes_bindings,
                  Dim3 grid_threadgroups,
                  Dim3 threads_per_tg,
                  std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace proto
