#include <m1infer/weights/xxhash64.hpp>

#include <bit>
#include <cstring>

namespace m1infer::weights {

namespace {

constexpr std::uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t kPrime3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

std::uint64_t read_u64_le(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

std::uint32_t read_u32_le(const std::uint8_t* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

std::uint64_t round(std::uint64_t acc, std::uint64_t input) {
    acc += input * kPrime2;
    acc = std::rotl(acc, 31);
    acc *= kPrime1;
    return acc;
}

std::uint64_t merge_round(std::uint64_t acc, std::uint64_t val) {
    val = round(0, val);
    acc ^= val;
    acc = acc * kPrime1 + kPrime4;
    return acc;
}

std::uint64_t avalanche(std::uint64_t h) {
    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

} // namespace

std::uint64_t xxhash64(const void* data, std::size_t len, std::uint64_t seed) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    const std::uint8_t* const end = p + len;

    std::uint64_t h = 0;
    if (len >= 32) {
        const std::uint8_t* const limit = end - 32;
        std::uint64_t v1 = seed + kPrime1 + kPrime2;
        std::uint64_t v2 = seed + kPrime2;
        std::uint64_t v3 = seed + 0;
        std::uint64_t v4 = seed - kPrime1;

        do {
            v1 = round(v1, read_u64_le(p + 0));
            v2 = round(v2, read_u64_le(p + 8));
            v3 = round(v3, read_u64_le(p + 16));
            v4 = round(v4, read_u64_le(p + 24));
            p += 32;
        } while (p <= limit);

        h = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
        h = merge_round(h, v1);
        h = merge_round(h, v2);
        h = merge_round(h, v3);
        h = merge_round(h, v4);
    } else {
        h = seed + kPrime5;
    }

    h += static_cast<std::uint64_t>(len);

    while (p + 8 <= end) {
        const std::uint64_t k1 = round(0, read_u64_le(p));
        h ^= k1;
        h = std::rotl(h, 27) * kPrime1 + kPrime4;
        p += 8;
    }

    if (p + 4 <= end) {
        h ^= static_cast<std::uint64_t>(read_u32_le(p)) * kPrime1;
        h = std::rotl(h, 23) * kPrime2 + kPrime3;
        p += 4;
    }

    while (p < end) {
        h ^= static_cast<std::uint64_t>(*p) * kPrime5;
        h = std::rotl(h, 11) * kPrime1;
        ++p;
    }

    return avalanche(h);
}

} // namespace m1infer::weights
