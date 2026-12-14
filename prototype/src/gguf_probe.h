#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace proto {

constexpr size_t kPageAlign = 16384; // 16 KiB Apple Silicon page

inline size_t align_up_16k(size_t n) {
    return (n + kPageAlign - 1) & ~(kPageAlign - 1);
}

struct AlignedBuf {
    void* ptr = nullptr;
    size_t size = 0;       // logical requested size
    size_t aligned = 0;    // 16 KiB-aligned allocation size

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n);
    ~AlignedBuf();

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& other) noexcept;
    AlignedBuf& operator=(AlignedBuf&& other) noexcept;

    void allocate(size_t n);
    void release();
    uint8_t* bytes() { return static_cast<uint8_t*>(ptr); }
    const uint8_t* bytes() const { return static_cast<const uint8_t*>(ptr); }
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t rel_offset = 0;
    uint64_t abs_offset = 0;
    uint64_t byte_size = 0;
};

struct GgufFile {
    std::string path;
    uint32_t version = 0;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    uint32_t alignment = 32;
    std::string architecture;
    std::vector<GgufTensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;

    const GgufTensorInfo* find(const std::string& name) const;
};

uint64_t ggml_tensor_bytes(uint32_t ggml_type, const std::vector<uint64_t>& dims);
bool parse_gguf(const std::string& path, GgufFile& out, std::string& err);

int open_nocache(const std::string& path, bool write_mode = false);
bool pread_exact(int fd, void* dst, size_t len, uint64_t offset);
bool pwrite_exact(int fd, const void* src, size_t len, uint64_t offset);

struct ReadSlice {
    uint64_t file_offset = 0;
    size_t len = 0;
    void* dst = nullptr;
};

bool pread_slices_parallel(int fd, const std::vector<ReadSlice>& slices, int num_threads = 4);

} // namespace proto
