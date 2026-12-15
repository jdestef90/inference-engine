#pragma once

#include <cstddef>
#include <cstdint>

namespace m1infer::weights {

// Standard xxHash64 (XXH64) implementation for .m1pack header and index
// table integrity verification.
std::uint64_t xxhash64(const void* data, std::size_t len, std::uint64_t seed = 0);

// Streaming XXH64 hasher producing identical digests to xxhash64().
class XxHash64 {
public:
    explicit XxHash64(std::uint64_t seed = 0);

    void update(const void* data, std::size_t len);
    std::uint64_t digest() const;

private:
    std::uint64_t seed_ = 0;
    std::uint64_t total_len_ = 0;
    std::uint64_t v1_ = 0;
    std::uint64_t v2_ = 0;
    std::uint64_t v3_ = 0;
    std::uint64_t v4_ = 0;
    std::uint8_t mem_[32]{};
    std::size_t mem_size_ = 0;
};

} // namespace m1infer::weights
