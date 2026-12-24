#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "moe_gemm_bench_math.hpp"

namespace {

using m1infer::metal::DenseKernels;
using m1infer::metal::MetalDevice;
using m1infer::metal::MoEActivation;
using m1infer::metal::MoEExpertSlot;
using m1infer::metal::MoEKernels;
using m1infer::metal::QuantType;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;

// Independent IEEE-754 F16 <-> F32 helpers
inline float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        return static_cast<std::uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// 1-minute load average, the quiet-host signal the Tier-2 suite uses (#94).
double load_average_1m() {
    double avg = 0.0;
    return getloadavg(&avg, 1) == 1 ? avg : 0.0;
}

#pragma pack(push, 1)
struct RefBlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};
static_assert(sizeof(RefBlockQ8_0) == 34);

struct RefBlockQ4_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockQ4_K) == 144);

struct RefBlockQ5_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockQ5_K) == 176);

struct RefBlockQ6_K {
    std::uint8_t ql[128];
    std::uint8_t qh[64];
    std::int8_t scales[16];
    std::uint16_t d;
};
static_assert(sizeof(RefBlockQ6_K) == 210);

struct RefBlockIQ4_XS {
    std::uint16_t d;
    std::uint16_t scales_h;
    std::uint8_t scales_l[4];
    std::uint8_t qs[128];
};
static_assert(sizeof(RefBlockIQ4_XS) == 136);

struct RefBlockIQ4_NL {
    std::uint16_t d;
    std::uint8_t qs[16];
};
static_assert(sizeof(RefBlockIQ4_NL) == 18);

struct RefBlockIQ3_S {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t signs[32];
    std::uint8_t scales[4];
};
static_assert(sizeof(RefBlockIQ3_S) == 110);
#pragma pack(pop)

constexpr std::uint32_t kIQ3SGrid[512] = {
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

inline void unpack_k_scale_min(int j, const std::uint8_t* scales, std::uint8_t& sc, std::uint8_t& mn) {
    if (j < 4) {
        sc = scales[j] & 63;
        mn = scales[j + 4] & 63;
    } else {
        sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

constexpr std::int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct QuantMatrix {
    std::vector<std::uint8_t> bytes;
    std::vector<float> ref_f32;
};

std::size_t quant_row_bytes(QuantType t, std::uint32_t K) {
    switch (t) {
        case QuantType::F32: return static_cast<std::size_t>(K) * 4u;
        case QuantType::F16: return static_cast<std::size_t>(K) * 2u;
        case QuantType::Q8_0: return (K / 32u) * 34u;
        case QuantType::Q4_K: return (K / 256u) * 144u;
        case QuantType::Q5_K: return (K / 256u) * 176u;
        case QuantType::Q6_K: return (K / 256u) * 210u;
        case QuantType::IQ4_XS: return (K / 256u) * 136u;
        case QuantType::IQ4_NL: return (K / 32u) * 18u;
        case QuantType::IQ3_S: return (K / 256u) * 110u;
    }
    return 0;
}

QuantMatrix make_random_quant_matrix(QuantType t, std::uint32_t N, std::uint32_t K, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> f_dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> d_dist(0.0002f, 0.001f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const std::size_t elems = static_cast<std::size_t>(N) * K;
    QuantMatrix out;
    out.ref_f32.resize(elems);

    if (t == QuantType::F32) {
        out.bytes.resize(elems * sizeof(float));
        auto* dst = reinterpret_cast<float*>(out.bytes.data());
        for (std::size_t i = 0; i < elems; ++i) {
            dst[i] = f_dist(rng);
            out.ref_f32[i] = dst[i];
        }
    } else if (t == QuantType::F16) {
        out.bytes.resize(elems * sizeof(std::uint16_t));
        auto* dst = reinterpret_cast<std::uint16_t*>(out.bytes.data());
        for (std::size_t i = 0; i < elems; ++i) {
            dst[i] = f32_to_f16(f_dist(rng));
            out.ref_f32[i] = f16_to_f32(dst[i]);
        }
    } else if (t == QuantType::Q8_0) {
        const std::size_t nb = elems / 32;
        out.bytes.resize(nb * sizeof(RefBlockQ8_0));
        auto* blocks = reinterpret_cast<RefBlockQ8_0*>(out.bytes.data());
        std::uniform_int_distribution<int> q_dist(-127, 127);
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng));
            const float d = f16_to_f32(blocks[b].d);
            for (int i = 0; i < 32; ++i) {
                blocks[b].qs[i] = static_cast<std::int8_t>(q_dist(rng));
                out.ref_f32[b * 32 + i] = d * static_cast<float>(blocks[b].qs[i]);
            }
        }
    } else if (t == QuantType::Q4_K) {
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
            for (int il = 0; il < 4; ++il) {
                std::uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_k_scale_min(il * 2 + 0, blocks[b].scales, sc0, mn0);
                unpack_k_scale_min(il * 2 + 1, blocks[b].scales, sc1, mn1);
                const float dl0 = d * sc0, dm0 = dmin * mn0;
                const float dl1 = d * sc1, dm1 = dmin * mn1;
                for (int l = 0; l < 32; ++l) {
                    const std::uint8_t q = blocks[b].qs[il * 32 + l];
                    out.ref_f32[b * 256 + il * 64 + l] = dl0 * static_cast<float>(q & 0x0F) - dm0;
                    out.ref_f32[b * 256 + il * 64 + 32 + l] = dl1 * static_cast<float>(q >> 4) - dm1;
                }
            }
        }
    } else if (t == QuantType::Q5_K) {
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
            for (int il = 0; il < 4; ++il) {
                std::uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
                unpack_k_scale_min(il * 2 + 0, blocks[b].scales, sc0, mn0);
                unpack_k_scale_min(il * 2 + 1, blocks[b].scales, sc1, mn1);
                const float dl0 = d * sc0, dm0 = dmin * mn0;
                const float dl1 = d * sc1, dm1 = dmin * mn1;
                const std::uint8_t hm1 = static_cast<std::uint8_t>(1u << (il * 2));
                const std::uint8_t hm2 = static_cast<std::uint8_t>(1u << (il * 2 + 1));
                for (int l = 0; l < 32; ++l) {
                    const std::uint8_t q = blocks[b].qs[il * 32 + l];
                    const std::uint8_t qh = blocks[b].qh[l];
                    const int q0 = (q & 0x0F) + ((qh & hm1) ? 16 : 0);
                    const int q1 = (q >> 4) + ((qh & hm2) ? 16 : 0);
                    out.ref_f32[b * 256 + il * 64 + l] = dl0 * static_cast<float>(q0) - dm0;
                    out.ref_f32[b * 256 + il * 64 + 32 + l] = dl1 * static_cast<float>(q1) - dm1;
                }
            }
        }
    } else if (t == QuantType::Q6_K) {
        const std::size_t nb = elems / 256;
        out.bytes.resize(nb * sizeof(RefBlockQ6_K));
        auto* blocks = reinterpret_cast<RefBlockQ6_K*>(out.bytes.data());
        std::uniform_int_distribution<int> s_dist(-32, 31);
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng));
            for (int i = 0; i < 128; ++i) blocks[b].ql[i] = static_cast<std::uint8_t>(byte_dist(rng));
            for (int i = 0; i < 64; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
            for (int i = 0; i < 16; ++i) blocks[b].scales[i] = static_cast<std::int8_t>(s_dist(rng));
            const float d = f16_to_f32(blocks[b].d);
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const std::uint8_t* ql = blocks[b].ql + half_idx * 64;
                const std::uint8_t* qh = blocks[b].qh + half_idx * 32;
                const std::int8_t* sc = blocks[b].scales + half_idx * 8;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    const std::size_t base = b * 256 + static_cast<std::size_t>(half_idx) * 128 + l;
                    out.ref_f32[base + 0] = d * sc[is + 0] * q1;
                    out.ref_f32[base + 32] = d * sc[is + 2] * q2;
                    out.ref_f32[base + 64] = d * sc[is + 4] * q3;
                    out.ref_f32[base + 96] = d * sc[is + 6] * q4;
                }
            }
        }
    } else if (t == QuantType::IQ4_XS) {
        const std::size_t nb = elems / 256;
        out.bytes.resize(nb * sizeof(RefBlockIQ4_XS));
        auto* blocks = reinterpret_cast<RefBlockIQ4_XS*>(out.bytes.data());
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng));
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
    } else if (t == QuantType::IQ4_NL) {
        const std::size_t nb = elems / 32;
        out.bytes.resize(nb * sizeof(RefBlockIQ4_NL));
        auto* blocks = reinterpret_cast<RefBlockIQ4_NL*>(out.bytes.data());
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng) * 4.0f);
            for (int i = 0; i < 16; ++i) blocks[b].qs[i] = static_cast<std::uint8_t>(byte_dist(rng));
            const float d = f16_to_f32(blocks[b].d);
            for (int l = 0; l < 16; ++l) {
                const std::uint8_t q = blocks[b].qs[l];
                out.ref_f32[b * 32 + l] = d * static_cast<float>(kIQ4NLValues[q & 0x0F]);
                out.ref_f32[b * 32 + 16 + l] = d * static_cast<float>(kIQ4NLValues[q >> 4]);
            }
        }
    } else if (t == QuantType::IQ3_S) {
        const std::size_t nb = elems / 256;
        out.bytes.resize(nb * sizeof(RefBlockIQ3_S));
        auto* blocks = reinterpret_cast<RefBlockIQ3_S*>(out.bytes.data());
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng) * 4.0f);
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
                    const std::uint32_t idx1 = blocks[b].qs[ib * 8 + 2 * l + 0] | ((static_cast<std::uint32_t>(qh_byte) << (8 - 2 * l)) & 256u);
                    const std::uint32_t idx2 = blocks[b].qs[ib * 8 + 2 * l + 1] | ((static_cast<std::uint32_t>(qh_byte) << (7 - 2 * l)) & 256u);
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
    }
    return out;
}

struct TestEnv {
    MetalDevice device;
    ShaderRuntime runtime;
    DenseKernels dense;
    MoEKernels moe;

    TestEnv()
        : device(),
          runtime(device.handle(), make_opts()),
          dense(device.handle(), runtime),
          moe(device.handle(), runtime) {}

    static ShaderLibraryOptions make_opts() {
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        return opts;
    }
};

void run_moe_case_impl(TestEnv& env,
                       QuantType wtype,
                       QuantType down_wtype,
                       MoEActivation act,
                       bool use_down_scale,
                       std::uint32_t num_tokens,
                       std::uint32_t num_experts,
                       std::uint32_t top_k,
                       std::uint32_t d_model,
                       std::uint32_t d_ff_exp,
                       std::uint32_t seed,
                       bool use_shared_encoder = false,
                       bool identical_rows = false,
                       std::vector<float>* out_f32 = nullptr,
                       std::vector<float>* ref_f32 = nullptr,
                       bool out_f16 = true,
                       int bench_iters = 0) {
    INFO("wtype=" << static_cast<int>(wtype)
         << " act=" << static_cast<int>(act)
         << " tokens=" << num_tokens
         << " experts=" << num_experts
         << " top_k=" << top_k);

    const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wtype, d_model);
    const std::size_t up_bytes = gate_bytes;
    const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(down_wtype, d_ff_exp);
    const std::size_t gate_offset = 0;
    const std::size_t up_offset = gate_bytes;
    const std::size_t down_offset = gate_bytes + up_bytes;
    const std::size_t slot_stride = ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

    // Split experts across Expert Cache (pool 0) and Prefill Staging Ring (pool 1)
    const std::uint32_t cache_slots = (num_experts + 1u) / 2u;
    const std::uint32_t ring_slots = num_experts - cache_slots;
    std::vector<MoEExpertSlot> slot_table(num_experts);
    for (std::uint32_t e = 0; e < num_experts; ++e) {
        if (e % 2 == 0) {
            slot_table[e] = {0u, (cache_slots - 1u) - (e / 2u)};
        } else {
            slot_table[e] = {1u, (ring_slots - 1u) - (e / 2u)};
        }
    }

    ZeroCopyBuffer expert_cache_buf(std::max<std::size_t>(1, cache_slots) * slot_stride);
    ZeroCopyBuffer staging_ring_buf(std::max<std::size_t>(1, ring_slots) * slot_stride);
    ZeroCopyBuffer slot_table_buf(num_experts * sizeof(MoEExpertSlot));
    std::memcpy(slot_table_buf.contents(), slot_table.data(), num_experts * sizeof(MoEExpertSlot));

    std::vector<std::vector<float>> w_gate_ref(num_experts);
    std::vector<std::vector<float>> w_up_ref(num_experts);
    std::vector<std::vector<float>> w_down_ref(num_experts);

    for (std::uint32_t e = 0; e < num_experts; ++e) {
        auto mg = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + e * 3u + 0u);
        auto mu = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + e * 3u + 1u);
        auto md = make_random_quant_matrix(down_wtype, d_model, d_ff_exp, seed + e * 3u + 2u);
        w_gate_ref[e] = std::move(mg.ref_f32);
        w_up_ref[e] = std::move(mu.ref_f32);
        w_down_ref[e] = std::move(md.ref_f32);

        std::uint8_t* pool_base = (slot_table[e].pool_id == 0u)
            ? static_cast<std::uint8_t*>(expert_cache_buf.contents())
            : static_cast<std::uint8_t*>(staging_ring_buf.contents());
        std::uint8_t* slot_ptr = pool_base + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
        std::memcpy(slot_ptr + gate_offset, mg.bytes.data(), mg.bytes.size());
        std::memcpy(slot_ptr + up_offset, mu.bytes.data(), mu.bytes.size());
        std::memcpy(slot_ptr + down_offset, md.bytes.data(), md.bytes.size());
    }

    std::mt19937 rng(seed + 999u);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);

    std::vector<float> down_scale(num_experts, 1.0f);
    if (use_down_scale) {
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            down_scale[e] = scale_dist(rng);
        }
    }
    ZeroCopyBuffer down_scale_buf(num_experts * sizeof(float));
    std::memcpy(down_scale_buf.contents(), down_scale.data(), num_experts * sizeof(float));

    std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(num_tokens) * d_model);
    std::vector<float> x_f32(static_cast<std::size_t>(num_tokens) * d_model);
    for (std::size_t i = 0; i < x_f32.size(); ++i) {
        x_f16[i] = f32_to_f16(x_dist(rng));
        x_f32[i] = f16_to_f32(x_f16[i]);
    }

    std::vector<std::uint32_t> topk_ids(static_cast<std::size_t>(num_tokens) * top_k);
    std::vector<float> topk_weights(static_cast<std::size_t>(num_tokens) * top_k);
    std::vector<std::uint32_t> perm(num_experts);
    for (std::uint32_t e = 0; e < num_experts; ++e) perm[e] = e;
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        float wsum = 0.0f;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            topk_ids[t * top_k + k] = perm[k];
            const float w = scale_dist(rng);
            topk_weights[t * top_k + k] = w;
            wsum += w;
        }
        for (std::uint32_t k = 0; k < top_k; ++k) {
            topk_weights[t * top_k + k] /= wsum;
        }
    }
    if (identical_rows) {
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                topk_ids[t * top_k + k] = k;
                topk_weights[t * top_k + k] = 1.0f / static_cast<float>(top_k);
            }
            std::copy_n(x_f16.begin(), d_model, x_f16.begin() + t * d_model);
            std::copy_n(x_f32.begin(), d_model, x_f32.begin() + t * d_model);
        }
    }

    // CPU FP32 reference (Accelerate cblas_sgemv per active expert)
    std::vector<float> out_ref(static_cast<std::size_t>(num_tokens) * d_model, 0.0f);
    std::vector<float> gate_buf(d_ff_exp);
    std::vector<float> up_buf(d_ff_exp);
    std::vector<float> hidden(d_ff_exp);
    std::vector<float> down_buf(d_model);
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
        const float* xt = x_f32.data() + static_cast<std::size_t>(t) * d_model;
        float* ot = out_ref.data() + static_cast<std::size_t>(t) * d_model;
        for (std::uint32_t k = 0; k < top_k; ++k) {
            const std::uint32_t e = topk_ids[t * top_k + k];
            const float rw = topk_weights[t * top_k + k] * (use_down_scale ? down_scale[e] : 1.0f);
            cblas_sgemv(CblasRowMajor, CblasNoTrans,
                        static_cast<int>(d_ff_exp), static_cast<int>(d_model),
                        1.0f, w_gate_ref[e].data(), static_cast<int>(d_model),
                        xt, 1, 0.0f, gate_buf.data(), 1);
            cblas_sgemv(CblasRowMajor, CblasNoTrans,
                        static_cast<int>(d_ff_exp), static_cast<int>(d_model),
                        1.0f, w_up_ref[e].data(), static_cast<int>(d_model),
                        xt, 1, 0.0f, up_buf.data(), 1);
            for (std::uint32_t j = 0; j < d_ff_exp; ++j) {
                const float act_g = (act == MoEActivation::SwiGLU)
                    ? silu_f32(gate_buf[j])
                    : gelu_tanh_f32(gate_buf[j]);
                hidden[j] = act_g * up_buf[j];
            }
            cblas_sgemv(CblasRowMajor, CblasNoTrans,
                        static_cast<int>(d_model), static_cast<int>(d_ff_exp),
                        rw, w_down_ref[e].data(), static_cast<int>(d_ff_exp),
                        hidden.data(), 1, 1.0f, ot, 1);
        }
    }

    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer w_buf(topk_weights.size() * sizeof(float));
    ZeroCopyBuffer out_buf(out_ref.size() * (out_f16 ? sizeof(std::uint16_t) : sizeof(float)));
    const std::size_t sbytes = MoEKernels::scratch_bytes(num_tokens, num_experts, top_k, d_model, d_ff_exp);
    ZeroCopyBuffer scratch_buf(std::max<std::size_t>(sbytes, 256u));

    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
    std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
    std::memcpy(w_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));

    auto encode_once = [&]() {
        void* cmd = env.dense.new_command_buffer();
        void* enc = use_shared_encoder ? env.dense.begin_compute_encoder(cmd) : nullptr;
        env.moe.encode_moe_forward(
            use_shared_encoder ? enc : cmd, wtype, down_wtype, act,
            expert_cache_buf.native_buffer(), 0,
            staging_ring_buf.native_buffer(), 0,
            slot_table_buf.native_buffer(), 0,
            slot_stride, gate_offset, up_offset, down_offset,
            use_down_scale ? down_scale_buf.native_buffer() : nullptr, 0,
            x_buf.native_buffer(), 0,
            ids_buf.native_buffer(), 0,
            w_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            scratch_buf.native_buffer(), 0,
            num_tokens, num_experts, top_k, d_model, d_ff_exp,
            true, out_f16);
        if (use_shared_encoder) {
            env.dense.end_compute_encoder(enc);
        }
        return cmd;
    };
    env.dense.commit_and_wait(encode_once());

    const auto read_out = [&](std::size_t i) {
        if (out_f16) {
            return f16_to_f32(static_cast<const std::uint16_t*>(out_buf.contents())[i]);
        }
        return static_cast<const float*>(out_buf.contents())[i];
    };
    for (std::size_t i = 0; i < out_ref.size(); ++i) {
        const float got = read_out(i);
        const float tol = 2e-2f + 3e-3f * std::abs(out_ref[i]);
        CHECK(std::abs(got - out_ref[i]) <= tol);
    }
    if (out_f32 != nullptr) {
        out_f32->resize(out_ref.size());
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            (*out_f32)[i] = read_out(i);
        }
    }
    if (ref_f32 != nullptr) {
        *ref_f32 = out_ref;
    }

    if (bench_iters > 0) {
        // Dense-projection FLOPs: gate + up + down each multiply a pair of
        // rows by a d_model x d_ff_exp matrix, so 6 * pairs * d_model * d_ff.
        const double pairs = static_cast<double>(num_tokens) * top_k;
        const double flops = 6.0 * pairs * d_model * d_ff_exp;
        for (int w = 0; w < 2; ++w) {
            env.dense.commit_and_wait(encode_once());
        }
        std::vector<double> tflops;
        for (int t = 0; t < bench_iters; ++t) {
            const double load = load_average_1m();
            const double gpu_ms = env.dense.commit_and_wait_gpu_ms(encode_once());
            REQUIRE(gpu_ms > 0.0);
            const double v = flops / (gpu_ms * 1e-3) / 1e12;
            tflops.push_back(v);
            std::cout << "[MOE GEMM] tokens=" << num_tokens << " experts=" << num_experts
                      << " top_k=" << top_k << " d_model=" << d_model << " d_ff=" << d_ff_exp
                      << " wtype=" << static_cast<int>(wtype) << " trial=" << t
                      << " TFLOP/s=" << v << " load1m=" << load << "\n";
        }
        std::sort(tflops.begin(), tflops.end());
        std::cout << "[MOE GEMM] median=" << tflops[tflops.size() / 2] << " TFLOP/s min="
                  << tflops.front() << " max=" << tflops.back() << "\n";
    }
}

// Isolated MoE gather-GEMM microbenchmark (#220). Weights stay resident and
// the routing scratch (sorted_pairs, tile_info, indirect args) is primed once
// by a full forward, so the timed windows contain only the gather-GEMM
// dispatches - no expert I/O, no binning, no token reduction. The gate/up A/B
// alternates the production kernel with the fused-A variant in one process.
void run_moe_gemm_isolation_bench(TestEnv& env,
                                  QuantType wtype,
                                  QuantType down_wtype,
                                  MoEActivation act,
                                  std::uint32_t tokens,
                                  std::uint32_t experts,
                                  std::uint32_t top_k,
                                  std::uint32_t d_model,
                                  std::uint32_t d_ff_exp,
                                  std::uint32_t seed,
                                  int iters,
                                  int trials) {
    const std::uint64_t pairs = moe_bench::pair_count(tokens, top_k);
    const std::size_t gate_bytes =
        static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wtype, d_model);
    const std::size_t up_bytes = gate_bytes;
    const std::size_t down_bytes =
        static_cast<std::size_t>(d_model) * quant_row_bytes(down_wtype, d_ff_exp);
    const std::size_t gate_offset = 0;
    const std::size_t up_offset = gate_bytes;
    const std::size_t down_offset = gate_bytes + up_bytes;
    const std::size_t slot_stride =
        ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

    // Every expert resident in the Expert Cache (pool 0): no streaming.
    std::vector<MoEExpertSlot> slot_table(experts);
    for (std::uint32_t e = 0; e < experts; ++e) slot_table[e] = {0u, e};
    ZeroCopyBuffer expert_cache_buf(static_cast<std::size_t>(experts) * slot_stride);
    ZeroCopyBuffer slot_table_buf(experts * sizeof(MoEExpertSlot));
    std::memcpy(slot_table_buf.contents(), slot_table.data(),
                experts * sizeof(MoEExpertSlot));
    for (std::uint32_t e = 0; e < experts; ++e) {
        auto mg = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + e * 3u + 0u);
        auto mu = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + e * 3u + 1u);
        auto md = make_random_quant_matrix(down_wtype, d_model, d_ff_exp, seed + e * 3u + 2u);
        auto* slot = static_cast<std::uint8_t*>(expert_cache_buf.contents()) +
                     static_cast<std::size_t>(e) * slot_stride;
        std::memcpy(slot + gate_offset, mg.bytes.data(), mg.bytes.size());
        std::memcpy(slot + up_offset, mu.bytes.data(), mu.bytes.size());
        std::memcpy(slot + down_offset, md.bytes.data(), md.bytes.size());
    }

    std::mt19937 rng(seed + 7u);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(tokens) * d_model);
    for (std::size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = f32_to_f16(x_dist(rng));

    // Round-robin routing keeps each expert's pair count even, so the tile
    // count is exactly pairs / MOE_GEMM_BM per expert bucket.
    std::vector<std::uint32_t> topk_ids(pairs);
    std::vector<float> topk_weights(pairs, 1.0f / static_cast<float>(top_k));
    std::vector<std::uint32_t> per_expert_pairs(experts, 0u);
    for (std::uint64_t q = 0; q < pairs; ++q) {
        const std::uint32_t e = static_cast<std::uint32_t>(q % experts);
        topk_ids[q] = e;
        ++per_expert_pairs[e];
    }
    const std::uint32_t tiles =
        moe_bench::total_tile_count(per_expert_pairs, 128u);

    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
    ZeroCopyBuffer w_buf(topk_weights.size() * sizeof(float));
    ZeroCopyBuffer down_scale_buf(experts * sizeof(float));
    ZeroCopyBuffer out_buf(static_cast<std::size_t>(tokens) * d_model * sizeof(std::uint16_t));
    ZeroCopyBuffer h_buf(pairs * d_ff_exp * sizeof(float));
    ZeroCopyBuffer y_buf(pairs * d_model * sizeof(float));
    const std::size_t sbytes =
        MoEKernels::scratch_bytes(tokens, experts, top_k, d_model, d_ff_exp);
    ZeroCopyBuffer scratch_buf(std::max<std::size_t>(sbytes, 256u));

    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
    std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
    std::memcpy(w_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
    {
        std::vector<float> scales(experts, 1.0f);
        std::memcpy(down_scale_buf.contents(), scales.data(), scales.size() * sizeof(float));
    }

    // Prime the routing scratch once with the full production forward.
    {
        void* cmd = env.dense.new_command_buffer();
        env.moe.encode_moe_forward(
            cmd, wtype, down_wtype, act,
            expert_cache_buf.native_buffer(), 0, nullptr, 0,
            slot_table_buf.native_buffer(), 0, slot_stride,
            gate_offset, up_offset, down_offset,
            down_scale_buf.native_buffer(), 0,
            x_buf.native_buffer(), 0, ids_buf.native_buffer(), 0,
            w_buf.native_buffer(), 0, out_buf.native_buffer(), 0,
            scratch_buf.native_buffer(), 0,
            tokens, experts, top_k, d_model, d_ff_exp, true, true,
            nullptr, 0, true);
        env.dense.commit_and_wait(cmd);
    }

    auto encode_kernel = [&](MoEKernels::GemmBenchKernel kernel, int n) {
        void* cmd = env.dense.new_command_buffer();
        for (int i = 0; i < n; ++i) {
            env.moe.encode_moe_gemm_bench(
                cmd, kernel, wtype, down_wtype, act,
                expert_cache_buf.native_buffer(), 0, nullptr, 0,
                slot_table_buf.native_buffer(), 0, slot_stride,
                gate_offset, up_offset, down_offset,
                down_scale_buf.native_buffer(), 0,
                x_buf.native_buffer(), 0,
                w_buf.native_buffer(), 0,
                h_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                scratch_buf.native_buffer(), 0,
                tokens, experts, top_k, d_model, d_ff_exp, true);
        }
        return cmd;
    };

    // Pipeline warm-up for every kernel under test.
    env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::GateUpBaseline, 2));
    env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::GateUpFusedAStage, 2));
    env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::Down, 2));

    // A/B correctness: both gate/up variants compute the same tile in the same
    // order, so h_out must be bit-identical.
    const std::size_t h_elems = pairs * d_ff_exp;
    std::vector<float> h_base(h_elems);
    std::vector<float> h_fused(h_elems);
    env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::GateUpBaseline, 1));
    std::memcpy(h_base.data(), h_buf.contents(), h_elems * sizeof(float));
    env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::GateUpFusedAStage, 1));
    std::memcpy(h_fused.data(), h_buf.contents(), h_elems * sizeof(float));
    float h_max_abs = 0.0f;
    for (std::size_t i = 0; i < h_elems; ++i) {
        h_max_abs = std::max(h_max_abs, std::abs(h_fused[i] - h_base[i]));
    }

    const double gate_up_flops =
        moe_bench::gate_up_flops(pairs, d_model, d_ff_exp);
    const double down_flops = moe_bench::down_flops(pairs, d_model, d_ff_exp);

    // Alternate the variants trial by trial so both see the same host state.
    std::vector<double> base_tf, fused_tf, down_tf;
    double max_load = 0.0;
    int contended = 0;
    // Default 2.0 (the #94 quiet ceiling). M1INFER_QUIET_LOAD_MAX lets a
    // contended shared host still record samples, which are then labelled
    // PROVISIONAL instead of INVALID - never silently dropped.
    const double kQuietLoadMax = [] {
        const char* s = std::getenv("M1INFER_QUIET_LOAD_MAX");
        return s != nullptr ? std::atof(s) : 2.0;
    }();
    for (int t = 0; t < trials; ++t) {
        const bool fused_first = (t % 2) != 0;
        for (int slot = 0; slot < 2; ++slot) {
            const bool fused = fused_first ? (slot == 0) : (slot == 1);
            const double load = load_average_1m();
            max_load = std::max(max_load, load);
            const double ms = env.dense.commit_and_wait_gpu_ms(encode_kernel(
                fused ? MoEKernels::GemmBenchKernel::GateUpFusedAStage
                      : MoEKernels::GemmBenchKernel::GateUpBaseline,
                iters));
            REQUIRE(ms > 0.0);
            if (load > kQuietLoadMax) {
                ++contended;
                continue;
            }
            (fused ? fused_tf : base_tf).push_back(
                moe_bench::tflops(gate_up_flops * iters, ms));
        }
        const double load = load_average_1m();
        max_load = std::max(max_load, load);
        const double ms = env.dense.commit_and_wait_gpu_ms(
            encode_kernel(MoEKernels::GemmBenchKernel::Down, iters));
        REQUIRE(ms > 0.0);
        if (load > kQuietLoadMax) {
            ++contended;
        } else {
            down_tf.push_back(moe_bench::tflops(down_flops * iters, ms));
        }
    }

    const double base_med = moe_bench::median(base_tf);
    const double fused_med = moe_bench::median(fused_tf);
    const double down_med = moe_bench::median(down_tf);
    const double delta = moe_bench::relative_delta_pct(base_med, fused_med);
    const char* status = (contended == 0) ? "OK"
        : ((base_tf.empty() || fused_tf.empty()) ? "INVALID" : "PROVISIONAL");
    std::cout << "[MOE GEMM ISO] tokens=" << tokens << " experts=" << experts
              << " top_k=" << top_k << " d_model=" << d_model << " d_ff=" << d_ff_exp
              << " pairs=" << pairs << " tiles=" << tiles
              << " iters=" << iters << " trials=" << trials
              << " load=" << max_load << " " << status << "\n"
              << "       gate_up baseline   median=" << base_med << " TFLOP/s"
              << " (n=" << base_tf.size() << ")\n"
              << "       gate_up fused_A    median=" << fused_med << " TFLOP/s"
              << " (n=" << fused_tf.size() << ")\n"
              << "       gate_up A/B delta  " << delta << " %"
              << " (h_max_abs=" << h_max_abs << ")\n"
              << "       down               median=" << down_med << " TFLOP/s"
              << " (n=" << down_tf.size() << ")\n";
    CHECK(h_max_abs == 0.0f);
    CHECK((base_tf.empty() || base_med > 0.0));
    CHECK((fused_tf.empty() || fused_med > 0.0));
    CHECK((down_tf.empty() || down_med > 0.0));
}

const char* quant_name(QuantType t) {
    switch (t) {
        case QuantType::F32: return "F32";
        case QuantType::F16: return "F16";
        case QuantType::Q8_0: return "Q8_0";
        case QuantType::Q4_K: return "Q4_K";
        case QuantType::Q5_K: return "Q5_K";
        case QuantType::Q6_K: return "Q6_K";
        case QuantType::IQ4_XS: return "IQ4_XS";
        case QuantType::IQ4_NL: return "IQ4_NL";
        case QuantType::IQ3_S: return "IQ3_S";
    }
    return "UNKNOWN";
}

// Isolated M=1 decode GEMV microbenchmark (#226): measures GPU-timestamped
// latency and effective weight bandwidth (GB/s) for `moe_gate_up_gemv` and
// `moe_down_reduce_gemv` separately using rotating disjoint expert sets so
// weights stream from DRAM rather than staying warm in L2/SLC.
void run_moe_gemv_isolation_bench(TestEnv& env,
                                  QuantType wtype,
                                  QuantType down_wtype,
                                  MoEActivation act,
                                  std::uint32_t experts,
                                  std::uint32_t top_k,
                                  std::uint32_t d_model,
                                  std::uint32_t d_ff_exp,
                                  std::uint32_t seed,
                                  int iters,
                                  int trials) {
    const std::size_t gu_row_bytes = quant_row_bytes(wtype, d_model);
    const std::size_t dn_row_bytes = quant_row_bytes(down_wtype, d_ff_exp);
    const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * gu_row_bytes;
    const std::size_t up_bytes = gate_bytes;
    const std::size_t down_bytes = static_cast<std::size_t>(d_model) * dn_row_bytes;
    const std::size_t gate_offset = 0;
    const std::size_t up_offset = (gate_bytes + 255u) & ~std::size_t(255u);
    const std::size_t down_offset = (up_offset + up_bytes + 255u) & ~std::size_t(255u);
    const std::size_t slot_stride = (down_offset + down_bytes + 255u) & ~std::size_t(255u);

    // Keep enough distinct slots to exceed M1's ~12 MiB L2/SLC while staying
    // comfortably within the 16 GiB unified memory budget.
    const std::uint32_t num_slots =
        std::min<std::uint32_t>(experts, static_cast<std::uint32_t>(std::max<std::size_t>(
                                             top_k * static_cast<std::uint32_t>(iters),
                                             (192u * 1024u * 1024u) / std::max<std::size_t>(slot_stride, 1u))));
    const std::uint32_t effective_slots = std::max<std::uint32_t>(std::min(experts, num_slots), top_k);

    ZeroCopyBuffer expert_cache_buf(static_cast<std::size_t>(effective_slots) * slot_stride);
    ZeroCopyBuffer slot_table_buf(static_cast<std::size_t>(experts) * sizeof(MoEExpertSlot));
    auto* slot_table = static_cast<MoEExpertSlot*>(slot_table_buf.contents());
    for (std::uint32_t e = 0; e < experts; ++e) {
        slot_table[e] = {0u, e % effective_slots};
    }

    for (std::uint32_t s = 0; s < effective_slots; ++s) {
        auto mg = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + s * 3u + 0u);
        auto mu = make_random_quant_matrix(wtype, d_ff_exp, d_model, seed + s * 3u + 1u);
        auto md = make_random_quant_matrix(down_wtype, d_model, d_ff_exp, seed + s * 3u + 2u);
        auto* slot = static_cast<std::uint8_t*>(expert_cache_buf.contents()) +
                     static_cast<std::size_t>(s) * slot_stride;
        std::memcpy(slot + gate_offset, mg.bytes.data(), mg.bytes.size());
        std::memcpy(slot + up_offset, mu.bytes.data(), mu.bytes.size());
        std::memcpy(slot + down_offset, md.bytes.data(), md.bytes.size());
    }

    std::mt19937 rng(seed + 11u);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::vector<std::uint16_t> x_f16(d_model);
    for (std::uint32_t i = 0; i < d_model; ++i) x_f16[i] = f32_to_f16(x_dist(rng));

    // Pre-build `iters` distinct topk_ids buffers rotating through experts so
    // back-to-back dispatches inside a window read cold slots from DRAM.
    std::vector<ZeroCopyBuffer> ids_bufs;
    ids_bufs.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        ids_bufs.emplace_back(static_cast<std::size_t>(top_k) * sizeof(std::uint32_t));
        auto* ids = static_cast<std::uint32_t*>(ids_bufs.back().contents());
        for (std::uint32_t k = 0; k < top_k; ++k) {
            ids[k] = (static_cast<std::uint32_t>(i) * top_k + k) % experts;
        }
    }

    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
    ZeroCopyBuffer w_buf(static_cast<std::size_t>(top_k) * sizeof(float));
    ZeroCopyBuffer down_scale_buf(static_cast<std::size_t>(experts) * sizeof(float));
    ZeroCopyBuffer h_buf(static_cast<std::size_t>(top_k) * d_ff_exp * sizeof(float));
    ZeroCopyBuffer out_buf(static_cast<std::size_t>(d_model) * sizeof(std::uint16_t));
    ZeroCopyBuffer out_ref_buf(static_cast<std::size_t>(d_model) * sizeof(std::uint16_t));
    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
    {
        std::vector<float> weights(top_k, 1.0f / static_cast<float>(top_k));
        std::memcpy(w_buf.contents(), weights.data(), weights.size() * sizeof(float));
        std::vector<float> scales(experts, 1.0f);
        std::memcpy(down_scale_buf.contents(), scales.data(), scales.size() * sizeof(float));
    }

    // Correctness check: bench sequence must match production encode_moe_forward
    // bit-for-bit on M=1.
    {
        void* cmd_ref = env.dense.new_command_buffer();
        env.moe.encode_moe_forward(
            cmd_ref, wtype, down_wtype, act,
            expert_cache_buf.native_buffer(), 0, nullptr, 0,
            slot_table_buf.native_buffer(), 0, slot_stride,
            gate_offset, up_offset, down_offset,
            down_scale_buf.native_buffer(), 0,
            x_buf.native_buffer(), 0,
            ids_bufs[0].native_buffer(), 0,
            w_buf.native_buffer(), 0,
            out_ref_buf.native_buffer(), 0,
            h_buf.native_buffer(), 0,
            1u, experts, top_k, d_model, d_ff_exp, true, true);
        env.dense.commit_and_wait(cmd_ref);

        void* cmd_bench = env.dense.new_command_buffer();
        env.moe.encode_moe_gemv_bench(
            cmd_bench, MoEKernels::GemvBenchKernel::GateUp, wtype, down_wtype, act,
            expert_cache_buf.native_buffer(), 0, nullptr, 0,
            slot_table_buf.native_buffer(), 0, slot_stride,
            gate_offset, up_offset, down_offset,
            down_scale_buf.native_buffer(), 0,
            x_buf.native_buffer(), 0,
            ids_bufs[0].native_buffer(), 0,
            w_buf.native_buffer(), 0,
            h_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            experts, top_k, d_model, d_ff_exp, true, true);
        env.moe.encode_moe_gemv_bench(
            cmd_bench, MoEKernels::GemvBenchKernel::DownReduce, wtype, down_wtype, act,
            expert_cache_buf.native_buffer(), 0, nullptr, 0,
            slot_table_buf.native_buffer(), 0, slot_stride,
            gate_offset, up_offset, down_offset,
            down_scale_buf.native_buffer(), 0,
            x_buf.native_buffer(), 0,
            ids_bufs[0].native_buffer(), 0,
            w_buf.native_buffer(), 0,
            h_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            experts, top_k, d_model, d_ff_exp, true, true);
        env.dense.commit_and_wait(cmd_bench);

        REQUIRE(std::memcmp(out_ref_buf.contents(), out_buf.contents(),
                            static_cast<std::size_t>(d_model) * sizeof(std::uint16_t)) == 0);
    }

    auto encode_gemv = [&](MoEKernels::GemvBenchKernel kernel, int n) {
        void* cmd = env.dense.new_command_buffer();
        for (int i = 0; i < n; ++i) {
            env.moe.encode_moe_gemv_bench(
                cmd, kernel, wtype, down_wtype, act,
                expert_cache_buf.native_buffer(), 0, nullptr, 0,
                slot_table_buf.native_buffer(), 0, slot_stride,
                gate_offset, up_offset, down_offset,
                down_scale_buf.native_buffer(), 0,
                x_buf.native_buffer(), 0,
                ids_bufs[static_cast<std::size_t>(i % iters)].native_buffer(), 0,
                w_buf.native_buffer(), 0,
                h_buf.native_buffer(), 0,
                out_buf.native_buffer(), 0,
                experts, top_k, d_model, d_ff_exp, true, true);
        }
        return cmd;
    };

    // Warm-up both kernels.
    env.dense.commit_and_wait(encode_gemv(MoEKernels::GemvBenchKernel::GateUp, 2));
    env.dense.commit_and_wait(encode_gemv(MoEKernels::GemvBenchKernel::DownReduce, 2));

    const double gu_bytes = moe_bench::gate_up_weight_bytes(top_k, d_ff_exp, gu_row_bytes);
    const double dn_bytes = moe_bench::down_weight_bytes(top_k, d_model, dn_row_bytes);

    std::vector<double> gu_ms, dn_ms, gu_gbs, dn_gbs;
    double max_load = 0.0;
    int contended = 0;
    const double kQuietLoadMax = [] {
        const char* s = std::getenv("M1INFER_QUIET_LOAD_MAX");
        return s != nullptr ? std::atof(s) : 2.0;
    }();

    for (int t = 0; t < trials; ++t) {
        const double load_gu = load_average_1m();
        max_load = std::max(max_load, load_gu);
        const double ms_gu = env.dense.commit_and_wait_gpu_ms(
            encode_gemv(MoEKernels::GemvBenchKernel::GateUp, iters));
        REQUIRE(ms_gu > 0.0);
        if (load_gu > kQuietLoadMax) {
            ++contended;
        } else {
            gu_ms.push_back(ms_gu / iters);
            gu_gbs.push_back(moe_bench::gb_per_s(gu_bytes * iters, ms_gu));
        }

        const double load_dn = load_average_1m();
        max_load = std::max(max_load, load_dn);
        const double ms_dn = env.dense.commit_and_wait_gpu_ms(
            encode_gemv(MoEKernels::GemvBenchKernel::DownReduce, iters));
        REQUIRE(ms_dn > 0.0);
        if (load_dn > kQuietLoadMax) {
            ++contended;
        } else {
            dn_ms.push_back(ms_dn / iters);
            dn_gbs.push_back(moe_bench::gb_per_s(dn_bytes * iters, ms_dn));
        }
    }

    const double gu_ms_med = moe_bench::median(gu_ms);
    const double dn_ms_med = moe_bench::median(dn_ms);
    const double gu_gbs_med = moe_bench::median(gu_gbs);
    const double dn_gbs_med = moe_bench::median(dn_gbs);
    const double comb_ms = gu_ms_med + dn_ms_med;
    const double comb_gbs = moe_bench::gb_per_s(gu_bytes + dn_bytes, comb_ms);
    const char* status = (contended == 0) ? "OK"
        : ((gu_ms.empty() || dn_ms.empty()) ? "INVALID" : "contended");

    std::cout << "[MOE GEMV ISO] shape=" << experts << "/" << top_k
              << " d_model=" << d_model << " d_ff=" << d_ff_exp
              << " gu=" << quant_name(wtype) << " dn=" << quant_name(down_wtype)
              << " slots=" << effective_slots
              << " iters=" << iters << " trials=" << trials
              << " load=" << max_load << " " << status << "\n"
              << "       gate_up     " << gu_bytes / 1e6 << " MB  median=" << gu_ms_med
              << " ms  bw=" << gu_gbs_med << " GB/s (n=" << gu_gbs.size() << ")\n"
              << "       down_reduce " << dn_bytes / 1e6 << " MB  median=" << dn_ms_med
              << " ms  bw=" << dn_gbs_med << " GB/s (n=" << dn_gbs.size() << ")\n"
              << "       combined    " << (gu_bytes + dn_bytes) / 1e6 << " MB  median=" << comb_ms
              << " ms  bw=" << comb_gbs << " GB/s\n";
    CHECK((gu_gbs.empty() || gu_gbs_med > 0.0));
    CHECK((dn_gbs.empty() || dn_gbs_med > 0.0));
}

void run_moe_case(TestEnv& env,
                  QuantType wtype,
                  MoEActivation act,
                  bool use_down_scale,
                  std::uint32_t num_tokens,
                  std::uint32_t num_experts,
                  std::uint32_t top_k,
                  std::uint32_t d_model,
                  std::uint32_t d_ff_exp,
                  std::uint32_t seed) {
    run_moe_case_impl(env, wtype, wtype, act, use_down_scale, num_tokens, num_experts, top_k,
                      d_model, d_ff_exp, seed);
}

// Independent CPU reference for the router: full softmax, top-k by
// probability (ties to the smaller expert id), optional renormalization.
struct RouterRef {
    std::vector<std::uint32_t> ids;
    std::vector<float> weights;
};

RouterRef router_reference(const std::vector<float>& logits, std::uint32_t top_k,
                           bool renormalize) {
    const std::uint32_t n = static_cast<std::uint32_t>(logits.size());
    float max_logit = logits[0];
    for (float v : logits) max_logit = std::max(max_logit, v);
    std::vector<double> probs(n);
    double sum = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i] - max_logit));
        sum += probs[i];
    }
    std::vector<std::uint32_t> order(n);
    for (std::uint32_t i = 0; i < n; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                          return probs[a] != probs[b] ? probs[a] > probs[b] : a < b;
                      });
    RouterRef out;
    out.ids.assign(order.begin(), order.begin() + top_k);
    out.weights.resize(top_k);
    double topk_sum = 0.0;
    for (std::uint32_t k = 0; k < top_k; ++k) {
        out.weights[k] = static_cast<float>(probs[out.ids[k]] / sum);
        topk_sum += out.weights[k];
    }
    if (renormalize && topk_sum > 0.0) {
        for (float& w : out.weights) w = static_cast<float>(w / topk_sum);
    }
    return out;
}

void run_router_finalize_case(TestEnv& env, std::uint32_t num_experts, std::uint32_t top_k,
                              bool renormalize, std::uint32_t forced_miss_k,
                              std::uint32_t seed) {
    INFO("experts=" << num_experts << " top_k=" << top_k
                    << " renormalize=" << renormalize << " forced_miss_k=" << forced_miss_k);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits(num_experts);
    for (float& v : logits) v = dist(rng);

    const auto ref = router_reference(logits, top_k, renormalize);
    std::vector<MoEExpertSlot> slot_table(num_experts);
    for (std::uint32_t e = 0; e < num_experts; ++e) {
        slot_table[e] = {e % 2u, e};
    }
    const bool expect_miss = forced_miss_k < top_k;
    if (expect_miss) {
        slot_table[ref.ids[forced_miss_k]] = {0xFFFFFFFFu, 0u};
    }

    ZeroCopyBuffer logits_buf(logits.size() * sizeof(float));
    ZeroCopyBuffer candidates_buf(256u * sizeof(m1infer::metal::TopKCandidate));
    ZeroCopyBuffer scratch_buf(
        std::max<std::size_t>(DenseKernels::topk_scratch_bytes(num_experts, top_k), 256u));
    ZeroCopyBuffer slot_buf(slot_table.size() * sizeof(MoEExpertSlot));
    ZeroCopyBuffer ids_buf(top_k * sizeof(std::uint32_t));
    ZeroCopyBuffer weights_buf(top_k * sizeof(float));
    ZeroCopyBuffer resolved_buf(top_k * sizeof(MoEExpertSlot));
    ZeroCopyBuffer miss_buf(sizeof(std::uint32_t));

    std::memcpy(logits_buf.contents(), logits.data(), logits.size() * sizeof(float));
    std::memcpy(slot_buf.contents(), slot_table.data(), slot_table.size() * sizeof(MoEExpertSlot));

    void* cmd = env.dense.new_command_buffer();
    env.dense.encode_topk(cmd, logits_buf.native_buffer(), 0, candidates_buf.native_buffer(), 0,
                          scratch_buf.native_buffer(), 0, num_experts, top_k, false);
    env.moe.encode_router_finalize(
        cmd, candidates_buf.native_buffer(), 0, logits_buf.native_buffer(), 0,
        slot_buf.native_buffer(), 0, ids_buf.native_buffer(), 0, weights_buf.native_buffer(), 0,
        resolved_buf.native_buffer(), 0, miss_buf.native_buffer(), 0, num_experts, top_k,
        renormalize);
    env.dense.commit_and_wait(cmd);

    const auto* ids = static_cast<const std::uint32_t*>(ids_buf.contents());
    const auto* weights = static_cast<const float*>(weights_buf.contents());
    const auto* resolved = static_cast<const MoEExpertSlot*>(resolved_buf.contents());
    const auto miss = *static_cast<const std::uint32_t*>(miss_buf.contents());

    for (std::uint32_t k = 0; k < top_k; ++k) {
        CHECK(ids[k] == ref.ids[k]);
        CHECK(weights[k] == doctest::Approx(ref.weights[k]).epsilon(1e-5));
        CHECK(resolved[k].pool_id == slot_table[ids[k]].pool_id);
        CHECK(resolved[k].slot_index == slot_table[ids[k]].slot_index);
    }
    CHECK(miss == (expect_miss ? 1u : 0u));
}

} // namespace

TEST_SUITE("MoEKernels") {
    TEST_CASE("Single-token decode SwiGLU and GeGLU with Expert Cache + Staging Ring indirection") {
        TestEnv env;
        run_moe_case(env, QuantType::F32, MoEActivation::SwiGLU, false, 1, 16, 4, 256, 256, 101);
        run_moe_case(env, QuantType::IQ4_XS, MoEActivation::SwiGLU, false, 1, 16, 4, 256, 256, 202);
        run_moe_case(env, QuantType::IQ4_XS, MoEActivation::GeGLU, true, 1, 16, 4, 256, 256, 303);
    }

    TEST_CASE("Prefill (including 2,048-token chunks) SwiGLU and GeGLU with Expert Cache + Staging Ring indirection") {
        TestEnv env;
        run_moe_case(env, QuantType::IQ4_XS, MoEActivation::SwiGLU, false, 37, 16, 4, 256, 256, 404);
        run_moe_case(env, QuantType::IQ4_XS, MoEActivation::SwiGLU, false, 2048, 256, 8, 256, 256, 505);
        run_moe_case(env, QuantType::IQ4_XS, MoEActivation::GeGLU, true, 2048, 128, 8, 256, 256, 606);
        // Multi-QK_K-block prefill (d_model and d_ff both 512 = 2 blocks): the
        // tile loader's 256-block indexing (k0 >> 8 / ib_sub) is only exercised
        // across more than one block here. Qwen3.6's real experts are IQ4_XS.
        const QuantType multi_block[] = {
            QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ3_S
        };
        for (QuantType qt : multi_block) {
            run_moe_case(env, qt, MoEActivation::SwiGLU, false, 37, 16, 4, 512, 512,
                         1500 + static_cast<std::uint32_t>(qt));
        }
    }

    TEST_CASE("Mixed gate/down quants (Gemma-4-26B-A4B IQ3_S gate_up + IQ4_NL down) decode & prefill") {
        TestEnv env;
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          1, 16, 4, 256, 256, 909);
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          37, 128, 8, 256, 256, 1010);
        run_moe_case_impl(env, QuantType::IQ4_NL, QuantType::Q8_0, MoEActivation::GeGLU, true,
                          37, 16, 4, 256, 256, 1111);
    }

    TEST_CASE("All 9 weight formats (F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ3_S) in decode & prefill") {
        TestEnv env;
        const QuantType all_types[] = {
            QuantType::F32, QuantType::F16, QuantType::Q8_0,
            QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S
        };
        for (QuantType qt : all_types) {
            run_moe_case(env, qt, MoEActivation::SwiGLU, false, 1, 8, 4, 256, 256, 700 + static_cast<std::uint32_t>(qt));
            run_moe_case(env, qt, MoEActivation::GeGLU, true, 37, 8, 4, 256, 256, 800 + static_cast<std::uint32_t>(qt));
        }
    }

    TEST_CASE("Shared compute encoder reuse in decode and prefill") {
        TestEnv env;
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::IQ4_XS, MoEActivation::SwiGLU, false,
                          1, 16, 4, 256, 256, 1201, /*use_shared_encoder=*/true);
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          37, 16, 4, 256, 256, 1202, /*use_shared_encoder=*/true);
    }

    TEST_CASE("GPU router finalize: top-k ids/weights match CPU softmax and slots resolve with a miss flag") {
        TestEnv env;
        // All-hit: every routed expert is resident.
        run_router_finalize_case(env, 16, 4, true, 16, 501);
        run_router_finalize_case(env, 256, 8, true, 256, 502);
        // Forced miss: the first expert is routed but not resident.
        run_router_finalize_case(env, 16, 4, true, 0, 503);
        // Non-renormalized weights still match the full softmax.
        run_router_finalize_case(env, 16, 4, false, 16, 504);
    }

    TEST_CASE("Decode multi-block GEMV (2048x768) and non-multiple-of-4 row tail across quantized formats") {
        TestEnv env;
        // Non-multiple-of-4 row tails (nr < 4) for both gate_up and down GEMVs:
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::F16, MoEActivation::SwiGLU, false,
                          1, 8, 4, 256, 259, 1301);
        run_moe_case_impl(env, QuantType::F16, QuantType::IQ4_XS, MoEActivation::GeGLU, true,
                          1, 8, 4, 259, 256, 1302);

        // Multi-block decode (d_model=2048 -> 8 QK_K blocks / 64 QK8_0 blocks, d_ff_exp=768 -> 3 QK_K blocks / 24 QK8_0 blocks):
        const QuantType qtypes[] = {
            QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S
        };
        for (QuantType qt : qtypes) {
            run_moe_case(env, qt, MoEActivation::SwiGLU, false, 1, 16, 8, 2048, 768,
                         1400 + static_cast<std::uint32_t>(qt));
        }
    }

    TEST_CASE("Gemma-4-26B-A4B real geometry: IQ3_S gate_up + IQ4_NL down, 128 experts, top_k 8") {
        TestEnv env;
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          1, 128, 8, 2816, 704, 2301);
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          37, 128, 8, 2816, 704, 2302);
    }

    TEST_CASE("MoE decode GEMV agrees with prefill gather-GEMM on identical rows") {
        // One token through the fused decode GEMV vs. the same token repeated
        // through the prefill gather-GEMM: identical rows must produce
        // identical columns, and the two paths must agree to F16 precision.
        TestEnv env;
        // 1 ULP of IEEE-754 binary16 at magnitude |v| (10 mantissa bits; subnormal floor 2^-24).
        const auto f16_ulp = [](float v) {
            const float mag = std::abs(v);
            if (mag < 6.103515625e-5f) {
                return 5.960464477539063e-8f;
            }
            return std::ldexp(1.0f, std::ilogb(mag) - 10);
        };
        const auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b,
                                     std::size_t stride, std::size_t rows_a,
                                     std::size_t rows_b) {
            float m = 0.0f;
            for (std::size_t r = 0; r < rows_b; ++r) {
                for (std::size_t i = 0; i < stride; ++i) {
                    m = std::max(m, std::abs(b[r * stride + i] - a[(r % rows_a) * stride + i]));
                }
            }
            return m;
        };
        const auto within_f16_tol = [&](const std::vector<float>& a, const std::vector<float>& b,
                                        std::size_t stride, std::size_t rows_a,
                                        std::size_t rows_b, float& max_excess) {
            max_excess = 0.0f;
            for (std::size_t r = 0; r < rows_b; ++r) {
                for (std::size_t i = 0; i < stride; ++i) {
                    const float av = a[(r % rows_a) * stride + i];
                    const float bv = b[r * stride + i];
                    const float diff = std::abs(bv - av);
                    // Allow up to 1 F16 ULP for reduction-order rounding (e.g. IQ3_S
                    // 0.015625 at magnitude [16, 32)) with a 1e-2 absolute floor.
                    const float tol = std::max(1e-2f, f16_ulp(std::max(std::abs(av), std::abs(bv))));
                    if (diff > tol) {
                        max_excess = std::max(max_excess, diff - tol);
                    }
                }
            }
            return max_excess == 0.0f;
        };
        for (const bool real_geom : {false, true}) {
            const std::uint32_t d_model = real_geom ? 2816u : 256u;
            const std::uint32_t d_ff = real_geom ? 704u : 256u;
            const std::uint32_t experts = real_geom ? 128u : 8u;
            const std::uint32_t top_k = real_geom ? 8u : 4u;
            const QuantType wt = real_geom ? QuantType::IQ3_S : QuantType::F32;
            const QuantType dt = real_geom ? QuantType::IQ4_NL : QuantType::F32;
            const std::uint32_t seed = real_geom ? 5102u : 5101u;
            std::vector<float> single;
            std::vector<float> batch;
            run_moe_case_impl(env, wt, dt, MoEActivation::GeGLU, true, 1, experts, top_k,
                              d_model, d_ff, seed, false, true, &single);
            run_moe_case_impl(env, wt, dt, MoEActivation::GeGLU, true, 16, experts, top_k,
                              d_model, d_ff, seed, false, true, &batch);
            const float self = max_abs_diff(batch, batch, d_model, 1, 16);
            const float cross = max_abs_diff(single, batch, d_model, 1, 16);
            float cross_excess = 0.0f;
            const bool cross_ok = within_f16_tol(single, batch, d_model, 1, 16, cross_excess);
            INFO("real_geom=" << real_geom << " self=" << self << " cross=" << cross
                              << " cross_excess=" << cross_excess);
            CHECK(self == 0.0f);
            CHECK(cross_ok);
        }
    }

    TEST_CASE("MoE GeGLU F32 weights match the CPU reference tightly in decode and prefill") {
        TestEnv env;
        for (const std::uint32_t tokens : {1u, 37u}) {
            std::vector<float> out;
            std::vector<float> ref;
            run_moe_case_impl(env, QuantType::F32, QuantType::F32, MoEActivation::GeGLU, true,
                              tokens, 8, 4, 256, 256, 5200u + tokens, false, true, &out, &ref,
                              /*out_f16=*/false);
            float max_abs = 0.0f;
            float max_rel = 0.0f;
            float mag = 0.0f;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, std::abs(out[i] - ref[i]));
                max_rel = std::max(max_rel, std::abs(out[i] - ref[i]) / (std::abs(ref[i]) + 1e-3f));
                mag = std::max(mag, std::abs(ref[i]));
            }
            INFO("tokens=" << tokens << " max_abs=" << max_abs << " max_rel=" << max_rel
                           << " mag=" << mag);
            CHECK(max_rel < 1e-3f);
        }
    }

    TEST_CASE("MoE prefill partial wave split with skipped expert id sums to full dispatch") {
        TestEnv env;
        const std::uint32_t tokens = 37, n_experts = 16, top_k = 4, d_model = 256, d_ff = 256;
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff) * d_model * sizeof(float);
        const std::size_t stride = gate_bytes * 3;
        ZeroCopyBuffer cache(n_experts * stride);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> wdist(-0.05f, 0.05f);
        auto* cp = static_cast<float*>(cache.contents());
        for (std::size_t i = 0; i < n_experts * stride / sizeof(float); ++i) cp[i] = wdist(rng);

        ZeroCopyBuffer x(tokens * d_model * sizeof(float));
        auto* xp = static_cast<float*>(x.contents());
        for (std::size_t i = 0; i < tokens * d_model; ++i) xp[i] = wdist(rng) * 10.0f;

        std::vector<std::uint32_t> full_ids(tokens * top_k);
        std::vector<std::uint32_t> w0_ids(tokens * top_k, 0xffffffffu);
        std::vector<std::uint32_t> w1_ids(tokens * top_k, 0xffffffffu);
        std::vector<float> ws(tokens * top_k);
        for (std::uint32_t t = 0; t < tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t e = (t * 3 + k * 5) % n_experts;
                const std::size_t idx = static_cast<std::size_t>(t) * top_k + k;
                full_ids[idx] = e;
                ws[idx] = 0.25f;
                if (e < 10) w0_ids[idx] = e;
                else w1_ids[idx] = e;
            }
        }
        std::vector<MoEExpertSlot> slots(n_experts);
        for (std::uint32_t e = 0; e < n_experts; ++e) slots[e] = {0u, e};

        ZeroCopyBuffer slot_buf(slots.size() * sizeof(MoEExpertSlot));
        std::memcpy(slot_buf.contents(), slots.data(), slots.size() * sizeof(MoEExpertSlot));
        ZeroCopyBuffer w_buf(ws.size() * sizeof(float));
        std::memcpy(w_buf.contents(), ws.data(), ws.size() * sizeof(float));
        const std::size_t scratch_sz = MoEKernels::scratch_bytes(tokens, n_experts, top_k, d_model, d_ff);
        ZeroCopyBuffer scratch(scratch_sz);

        auto run_with_ids = [&](const std::vector<std::uint32_t>& ids) {
            ZeroCopyBuffer id_buf(ids.size() * sizeof(std::uint32_t));
            std::memcpy(id_buf.contents(), ids.data(), ids.size() * sizeof(std::uint32_t));
            ZeroCopyBuffer out_buf(tokens * d_model * sizeof(float));
            // Poison scratch y_off so skipping works even on garbage memory.
            std::memset(scratch.contents(), 0x7f, scratch_sz);
            void* cmd = env.dense.new_command_buffer();
            env.moe.encode_moe_forward(
                cmd, QuantType::F32, QuantType::F32, MoEActivation::SwiGLU,
                cache.native_buffer(), 0, nullptr, 0, slot_buf.native_buffer(), 0, stride, 0,
                gate_bytes, gate_bytes * 2, nullptr, 0, x.native_buffer(), 0, id_buf.native_buffer(),
                0, w_buf.native_buffer(), 0, out_buf.native_buffer(), 0, scratch.native_buffer(), 0,
                tokens, n_experts, top_k, d_model, d_ff, false, false);
            env.dense.commit_and_wait(cmd);
            std::vector<float> res(tokens * d_model);
            std::memcpy(res.data(), out_buf.contents(), res.size() * sizeof(float));
            return res;
        };

        const auto full = run_with_ids(full_ids);
        const auto w0 = run_with_ids(w0_ids);
        const auto w1 = run_with_ids(w1_ids);
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < full.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(full[i] - (w0[i] + w1[i])));
        }
        INFO("partial wave split max_abs=" << max_abs);
        CHECK(max_abs < 1e-5f);
    }

    TEST_CASE("MoE gather-GEMM prefill throughput microbenchmark [perf]") {
        // Real expert geometry, 2048-token chunk, median of 3 GPU-timestamped
        // trials per model. The host load is printed with every trial; a run
        // above the 2.0 quiet ceiling is PROVISIONAL, not a gate.
        TestEnv env;
        // MOE_BENCH_TOKENS / MOE_BENCH_EXPERTS shrink the shape for a quick
        // local check; the recorded numbers use the defaults.
        const auto env_u32 = [](const char* name, std::uint32_t fallback) {
            const char* v = std::getenv(name);
            return v ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : fallback;
        };
        const std::uint32_t tokens = env_u32("MOE_BENCH_TOKENS", 2048);
        const std::uint32_t experts = env_u32("MOE_BENCH_EXPERTS", 128);
        // Down is IQ4_NL because d_ff_exp=704 is not a multiple of QK_K; the
        // gate/up quants are the real Qwen3.6 (IQ4_XS) and Gemma-4-26B (IQ3_S).
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::IQ4_NL, MoEActivation::SwiGLU, false,
                          tokens, experts, 8, 2816, 704, 6201, false, false, nullptr, nullptr, true, 3);
        run_moe_case_impl(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU, true,
                          tokens, experts, 8, 2816, 704, 6202, false, false, nullptr, nullptr, true, 3);
    }

    TEST_CASE("MoE gather-GEMM isolation microbenchmark and gate+up A-staging A/B [perf]") {
        // #220: time only the gather-GEMM kernels on synthetic tile/pair data
        // with resident weights, then re-judge the gate+up A-staging fusion.
        // The end-to-end run was expert-I/O-bound and could not resolve the
        // kernel; here the GEMM is the whole timed region.
        TestEnv env;
        // 1/8/16/32 are the decode regime (M=1 is one routed pair per expert):
        // the 64-row M tile then does 64x the matrix work per real pair, which
        // is where the decode gather-GEMM efficiency is decided (#208).
        const std::uint32_t shapes[] = {1u, 8u, 16u, 32u, 64u, 128u, 256u, 512u};
        std::uint32_t seed = 7300u;
        for (const std::uint32_t tokens : shapes) {
            INFO("tokens=" << tokens);
            run_moe_gemm_isolation_bench(env, QuantType::IQ4_XS, QuantType::IQ4_NL,
                                         MoEActivation::SwiGLU, tokens, 8u, 8u, 2048u, 512u,
                                         seed++, /*iters=*/8, /*trials=*/5);
        }
    }

    TEST_CASE("MoE M=1 decode GEMV isolation microbenchmark [perf]") {
        // #226: measure the actual M=1 decode MoE GEMV kernels (gate_up and
        // down_reduce separately) across IQ4_XS, IQ4_NL, IQ3_S, and Q8_0 at
        // real MoE shapes (256/8, 512/10, and Gemma-4-26B's 128/8 mixed quant).
        TestEnv env;
        const QuantType qtypes[] = {
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S, QuantType::Q8_0
        };
        std::uint32_t seed = 8100u;
        // Qwen3.6-35B-A3B / Qwen4-35B-A3B shape: 256 experts, top_k 8, 2048x512.
        for (QuantType qt : qtypes) {
            INFO("shape=256/8 quant=" << quant_name(qt));
            run_moe_gemv_isolation_bench(env, qt, qt, MoEActivation::SwiGLU,
                                         256u, 8u, 2048u, 512u, seed++,
                                         /*iters=*/8, /*trials=*/5);
        }
        // Qwen3-Next-80B-A3B shape: 512 experts, top_k 10, 2048x512.
        for (QuantType qt : qtypes) {
            INFO("shape=512/10 quant=" << quant_name(qt));
            run_moe_gemv_isolation_bench(env, qt, qt, MoEActivation::SwiGLU,
                                         512u, 10u, 2048u, 512u, seed++,
                                         /*iters=*/8, /*trials=*/5);
        }
        // Gemma-4-26B-A4B real shape: 128 experts, top_k 8, 2816x704, IQ3_S gate_up + IQ4_NL down.
        INFO("shape=128/8 quant=IQ3_S/IQ4_NL");
        run_moe_gemv_isolation_bench(env, QuantType::IQ3_S, QuantType::IQ4_NL, MoEActivation::GeGLU,
                                     128u, 8u, 2816u, 704u, seed++,
                                     /*iters=*/8, /*trials=*/5);
    }
}
