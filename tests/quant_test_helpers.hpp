#pragma once

#include <m1infer/metal/dense_kernels.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace m1infer::test {

using metal::QuantType;

inline std::uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_to_f32(std::uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

// --- CPU Reference Quant Block Structs & Dequantizers (02-quant-and-arch-math.md) ---

#pragma pack(push, 1)
struct RefBlockQ4_0 {
    std::uint16_t d;
    std::uint8_t qs[16];
};
static_assert(sizeof(RefBlockQ4_0) == metal::quant_block_bytes(QuantType::Q4_0));

struct RefBlockQ5_0 {
    std::uint16_t d;
    std::uint8_t qh[4];
    std::uint8_t qs[16];
};
static_assert(sizeof(RefBlockQ5_0) == metal::quant_block_bytes(QuantType::Q5_0));

struct RefBlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};
static_assert(sizeof(RefBlockQ8_0) == metal::quant_block_bytes(QuantType::Q8_0));

struct RefBlockQ4_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockQ4_K) == metal::quant_block_bytes(QuantType::Q4_K));

struct RefBlockQ5_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockQ5_K) == metal::quant_block_bytes(QuantType::Q5_K));

struct RefBlockQ6_K {
    std::uint8_t ql[128];
    std::uint8_t qh[64];
    std::int8_t scales[16];
    std::uint16_t d;
};
static_assert(sizeof(RefBlockQ6_K) == metal::quant_block_bytes(QuantType::Q6_K));

struct RefBlockIQ4_XS {
    std::uint16_t d;
    std::uint16_t scales_h;
    std::uint8_t scales_l[4];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockIQ4_XS) == metal::quant_block_bytes(QuantType::IQ4_XS));

struct RefBlockIQ4_NL {
    std::uint16_t d;
    std::uint8_t qs[16];
};
static_assert(sizeof(RefBlockIQ4_NL) == metal::quant_block_bytes(QuantType::IQ4_NL));

struct RefBlockIQ3_S {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t signs[32];
    std::uint8_t scales[4];
};
static_assert(sizeof(RefBlockIQ3_S) == metal::quant_block_bytes(QuantType::IQ3_S));
#pragma pack(pop)

inline constexpr std::uint32_t kIQ3SGrid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

inline constexpr std::int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline void unpack_k_scale_min(int j, const std::uint8_t* scales,
                               std::uint8_t& sc, std::uint8_t& mn) {
    if (j < 4) {
        sc = scales[j] & 63;
        mn = scales[j + 4] & 63;
    } else {
        sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

struct QuantizedData {
    std::vector<std::uint8_t> bytes;
    std::vector<float> ref_f32;
};

struct RandomQuantParams {
    float f_scale = 0.25f;
    float d_min = 0.01f;
    float d_max = 0.08f;
    float d_sub_scale = 0.25f;   // Scale factor for Q6_K/IQ4_XS/IQ3_S
    float d_iq4_nl_scale = 1.0f; // Scale factor for IQ4_NL
    int q6_scale_min = -127;
    int q6_scale_max = 127;
};

inline QuantizedData make_random_quant(QuantType t,
                                       std::uint32_t N,
                                       std::uint32_t K,
                                       std::uint32_t seed,
                                       const RandomQuantParams& params = {}) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> f_dist(-params.f_scale, params.f_scale);
    std::uniform_real_distribution<float> d_dist(params.d_min, params.d_max);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> q6_s_dist(params.q6_scale_min, params.q6_scale_max);

    QuantizedData out;
    const std::size_t elems = static_cast<std::size_t>(N) * K;
    out.ref_f32.resize(elems);

    switch (t) {
        case QuantType::F32: {
            out.bytes.resize(elems * sizeof(float));
            auto* dst = reinterpret_cast<float*>(out.bytes.data());
            for (std::size_t i = 0; i < elems; ++i) {
                dst[i] = f_dist(rng);
                out.ref_f32[i] = dst[i];
            }
            break;
        }
        case QuantType::F16: {
            out.bytes.resize(elems * sizeof(std::uint16_t));
            auto* dst = reinterpret_cast<std::uint16_t*>(out.bytes.data());
            for (std::size_t i = 0; i < elems; ++i) {
                dst[i] = f32_to_f16(f_dist(rng));
                out.ref_f32[i] = f16_to_f32(dst[i]);
            }
            break;
        }
        case QuantType::Q4_0: {
            const std::size_t nb = elems / 32;
            out.bytes.resize(nb * sizeof(RefBlockQ4_0));
            auto* blocks = reinterpret_cast<RefBlockQ4_0*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng));
                for (int i = 0; i < 16; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                const float d = f16_to_f32(blocks[b].d);
                for (int l = 0; l < 16; ++l) {
                    const std::uint8_t q = blocks[b].qs[l];
                    const int q0 = static_cast<int>(q & 0x0Fu) - 8;
                    const int q1 = static_cast<int>(q >> 4) - 8;
                    out.ref_f32[b * 32 + l] = d * static_cast<float>(q0);
                    out.ref_f32[b * 32 + 16 + l] = d * static_cast<float>(q1);
                }
            }
            break;
        }
        case QuantType::Q5_0: {
            const std::size_t nb = elems / 32;
            out.bytes.resize(nb * sizeof(RefBlockQ5_0));
            auto* blocks = reinterpret_cast<RefBlockQ5_0*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng));
                for (int i = 0; i < 4; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 16; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                const float d = f16_to_f32(blocks[b].d);
                const std::uint32_t qh =
                    static_cast<std::uint32_t>(blocks[b].qh[0]) |
                    (static_cast<std::uint32_t>(blocks[b].qh[1]) << 8u) |
                    (static_cast<std::uint32_t>(blocks[b].qh[2]) << 16u) |
                    (static_cast<std::uint32_t>(blocks[b].qh[3]) << 24u);
                for (int l = 0; l < 16; ++l) {
                    const std::uint8_t q = blocks[b].qs[l];
                    const int xh0 = static_cast<int>((qh >> l) & 1u) << 4;
                    const int xh1 = static_cast<int>((qh >> (l + 16)) & 1u) << 4;
                    const int q0 = static_cast<int>((q & 0x0Fu) | xh0) - 16;
                    const int q1 = static_cast<int>((q >> 4) | xh1) - 16;
                    out.ref_f32[b * 32 + l] = d * static_cast<float>(q0);
                    out.ref_f32[b * 32 + 16 + l] = d * static_cast<float>(q1);
                }
            }
            break;
        }
        case QuantType::Q8_0: {
            const std::size_t nb = elems / 32;
            out.bytes.resize(nb * sizeof(RefBlockQ8_0));
            auto* blocks = reinterpret_cast<RefBlockQ8_0*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng));
                const float d = f16_to_f32(blocks[b].d);
                for (int i = 0; i < 32; ++i) {
                    blocks[b].qs[i] = static_cast<std::int8_t>(i8_dist(rng));
                    out.ref_f32[b * 32 + i] = d * static_cast<float>(blocks[b].qs[i]);
                }
            }
            break;
        }
        case QuantType::Q4_K: {
            const std::size_t nb = elems / 256;
            out.bytes.resize(nb * sizeof(RefBlockQ4_K));
            auto* blocks = reinterpret_cast<RefBlockQ4_K*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng));
                blocks[b].dmin = f32_to_f16(d_dist(rng) * 0.5f);
                for (int i = 0; i < 12; ++i) blocks[b].scales[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 128; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));

                const float d = f16_to_f32(blocks[b].d);
                const float dmin = f16_to_f32(blocks[b].dmin);
                for (int k = 0; k < 4; ++k) {
                    std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    unpack_k_scale_min(2 * k, blocks[b].scales, sc0, m0);
                    unpack_k_scale_min(2 * k + 1, blocks[b].scales, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        const std::uint8_t q = blocks[b].qs[32 * k + l];
                        out.ref_f32[b * 256 + 64 * k + l] = d0 * static_cast<float>(q & 0x0F) - min0;
                        out.ref_f32[b * 256 + 64 * k + 32 + l] = d1 * static_cast<float>(q >> 4) - min1;
                    }
                }
            }
            break;
        }
        case QuantType::Q5_K: {
            const std::size_t nb = elems / 256;
            out.bytes.resize(nb * sizeof(RefBlockQ5_K));
            auto* blocks = reinterpret_cast<RefBlockQ5_K*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng));
                blocks[b].dmin = f32_to_f16(d_dist(rng) * 0.5f);
                for (int i = 0; i < 12; ++i) blocks[b].scales[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 32; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 128; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));

                const float d = f16_to_f32(blocks[b].d);
                const float dmin = f16_to_f32(blocks[b].dmin);
                for (int k = 0; k < 4; ++k) {
                    std::uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    unpack_k_scale_min(2 * k, blocks[b].scales, sc0, m0);
                    unpack_k_scale_min(2 * k + 1, blocks[b].scales, sc1, m1);
                    const float d0 = d * sc0, min0 = dmin * m0;
                    const float d1 = d * sc1, min1 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        const std::uint8_t q = blocks[b].qs[32 * k + l];
                        const std::uint8_t hm = blocks[b].qh[l];
                        const int q0 = (q & 0x0F) | (((hm >> (2 * k)) & 1) << 4);
                        const int q1 = (q >> 4) | (((hm >> (2 * k + 1)) & 1) << 4);
                        out.ref_f32[b * 256 + 64 * k + l] = d0 * static_cast<float>(q0) - min0;
                        out.ref_f32[b * 256 + 64 * k + 32 + l] = d1 * static_cast<float>(q1) - min1;
                    }
                }
            }
            break;
        }
        case QuantType::Q6_K: {
            const std::size_t nb = elems / 256;
            out.bytes.resize(nb * sizeof(RefBlockQ6_K));
            auto* blocks = reinterpret_cast<RefBlockQ6_K*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng) * params.d_sub_scale);
                for (int i = 0; i < 128; ++i) blocks[b].ql[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 64; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 16; ++i) blocks[b].scales[i] = static_cast<std::int8_t>(q6_s_dist(rng));

                const float d = f16_to_f32(blocks[b].d);
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const std::uint8_t* ql = blocks[b].ql + 64 * half_idx;
                    const std::uint8_t* qh = blocks[b].qh + 32 * half_idx;
                    const std::int8_t* sc = blocks[b].scales + 8 * half_idx;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const std::size_t base = b * 256 + static_cast<std::size_t>(half_idx) * 128 + l;
                        out.ref_f32[base + 0] = d * sc[is + 0] * q1;
                        out.ref_f32[base + 32] = d * sc[is + 2] * q2;
                        out.ref_f32[base + 64] = d * sc[is + 4] * q3;
                        out.ref_f32[base + 96] = d * sc[is + 6] * q4;
                    }
                }
            }
            break;
        }
        case QuantType::IQ4_XS: {
            const std::size_t nb = elems / 256;
            out.bytes.resize(nb * sizeof(RefBlockIQ4_XS));
            auto* blocks = reinterpret_cast<RefBlockIQ4_XS*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng) * params.d_sub_scale);
                blocks[b].scales_h = static_cast<std::uint16_t>(byte_dist(rng) | (byte_dist(rng) << 8));
                for (int i = 0; i < 4; ++i) blocks[b].scales_l[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 128; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));

                const float d = f16_to_f32(blocks[b].d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int low4 = (blocks[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                    const int high2 = (blocks[b].scales_h >> (2 * ib)) & 0x03;
                    const int ls = (low4 | (high2 << 4)) - 32;
                    const float dl = d * static_cast<float>(ls);
                    for (int l = 0; l < 16; ++l) {
                        const std::uint8_t q = blocks[b].qs[16 * ib + l];
                        out.ref_f32[b * 256 + 32 * ib + l] = dl * static_cast<float>(kIQ4NLValues[q & 0x0F]);
                        out.ref_f32[b * 256 + 32 * ib + 16 + l] = dl * static_cast<float>(kIQ4NLValues[q >> 4]);
                    }
                }
            }
            break;
        }
        case QuantType::IQ4_NL: {
            const std::size_t nb = elems / 32;
            out.bytes.resize(nb * sizeof(RefBlockIQ4_NL));
            auto* blocks = reinterpret_cast<RefBlockIQ4_NL*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng) * params.d_iq4_nl_scale);
                for (int i = 0; i < 16; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                const float d = f16_to_f32(blocks[b].d);
                for (int l = 0; l < 16; ++l) {
                    const std::uint8_t q = blocks[b].qs[l];
                    out.ref_f32[b * 32 + l] = d * static_cast<float>(kIQ4NLValues[q & 0x0F]);
                    out.ref_f32[b * 32 + 16 + l] = d * static_cast<float>(kIQ4NLValues[q >> 4]);
                }
            }
            break;
        }
        case QuantType::IQ3_S: {
            const std::size_t nb = elems / 256;
            out.bytes.resize(nb * sizeof(RefBlockIQ3_S));
            auto* blocks = reinterpret_cast<RefBlockIQ3_S*>(out.bytes.data());
            for (std::size_t b = 0; b < nb; ++b) {
                blocks[b].d = f32_to_f16(d_dist(rng) * params.d_sub_scale);
                for (int i = 0; i < 64; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 8; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 32; ++i) blocks[b].signs[i] = static_cast<std::uint8_t>(byte_dist(rng));
                for (int i = 0; i < 4; ++i) blocks[b].scales[i] = static_cast<std::uint8_t>(byte_dist(rng));

                const float d = f16_to_f32(blocks[b].d);
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t s_byte = blocks[b].scales[ib / 2];
                    const int s4 = (ib % 2 == 0) ? (s_byte & 0x0F) : (s_byte >> 4);
                    const float db = d * static_cast<float>(1 + 2 * s4);
                    const std::uint8_t qh_byte = blocks[b].qh[ib];
                    for (int l = 0; l < 4; ++l) {
                        const std::uint32_t idx1 =
                            blocks[b].qs[ib * 8 + 2 * l + 0] |
                            ((static_cast<std::uint32_t>(qh_byte) << (8 - 2 * l)) & 256u);
                        const std::uint32_t idx2 =
                            blocks[b].qs[ib * 8 + 2 * l + 1] |
                            ((static_cast<std::uint32_t>(qh_byte) << (7 - 2 * l)) & 256u);
                        const std::uint32_t g1 = kIQ3SGrid[idx1];
                        const std::uint32_t g2 = kIQ3SGrid[idx2];
                        const std::uint8_t sign = blocks[b].signs[ib * 4 + l];
                        for (int j = 0; j < 4; ++j) {
                            const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                            const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                            const float sg1 = (sign & (1u << j)) ? -1.0f : 1.0f;
                            const float sg2 = (sign & (16u << j)) ? -1.0f : 1.0f;
                            out.ref_f32[b * 256 + ib * 32 + l * 8 + j] = db * m1 * sg1;
                            out.ref_f32[b * 256 + ib * 32 + l * 8 + 4 + j] = db * m2 * sg2;
                        }
                    }
                }
            }
            break;
        }
    }
    return out;
}

} // namespace m1infer::test
