#pragma once

#include <cstddef>
#include <cstdint>

namespace m1infer::weights {

// Standard xxHash64 (XXH64) implementation for .m1pack header and index
// table integrity verification.
std::uint64_t xxhash64(const void* data, std::size_t len, std::uint64_t seed = 0);

} // namespace m1infer::weights
