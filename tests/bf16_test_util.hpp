#pragma once

// Shared host-side BF16 reference conversions for Tier-1 tests. BF16 is carried
// as raw 16-bit words (round-to-nearest-even through F32, specials preserved).

#include <cstdint>
#include <cstring>

namespace m1infer::test {

inline std::uint16_t f32_to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return static_cast<std::uint16_t>(bits >> 16);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

} // namespace m1infer::test
