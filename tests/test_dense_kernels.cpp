#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using m1infer::metal::DenseKernels;
using m1infer::metal::MetalDevice;
using m1infer::metal::QuantType;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;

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

struct TestEnv {
    MetalDevice device;
    ShaderRuntime runtime;
    DenseKernels kernels;

    TestEnv()
        : device()
        , runtime(device.handle(), make_opts())
        , kernels(device.handle(), runtime) {}

    static ShaderLibraryOptions make_opts() {
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        return opts;
    }
};

std::vector<float> make_random_f32(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (auto& v : out) {
        v = dist(rng);
    }
    return out;
}

// --- CPU Reference Quant Block Structs & Dequantizers (02-quant-and-arch-math.md) ---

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

constexpr std::int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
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

struct QuantizedData {
    std::vector<std::uint8_t> bytes;
    std::vector<float> ref_f32;
};

QuantizedData make_random_quant(QuantType t, std::uint32_t N, std::uint32_t K, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.01f, 0.08f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-127, 127);

    QuantizedData out;
    const std::size_t elems = static_cast<std::size_t>(N) * K;
    out.ref_f32.resize(elems);

    if (t == QuantType::Q8_0) {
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
    } else if (t == QuantType::Q6_K) {
        const std::size_t nb = elems / 256;
        out.bytes.resize(nb * sizeof(RefBlockQ6_K));
        auto* blocks = reinterpret_cast<RefBlockQ6_K*>(out.bytes.data());
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng) * 0.25f);
            for (int i = 0; i < 128; ++i) blocks[b].ql[i] = static_cast<std::uint8_t>(byte_dist(rng));
            for (int i = 0; i < 64; ++i) blocks[b].qh[i] = static_cast<std::uint8_t>(byte_dist(rng));
            for (int i = 0; i < 16; ++i) blocks[b].scales[i] = static_cast<std::int8_t>(i8_dist(rng));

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
    } else if (t == QuantType::IQ4_XS) {
        const std::size_t nb = elems / 256;
        out.bytes.resize(nb * sizeof(RefBlockIQ4_XS));
        auto* blocks = reinterpret_cast<RefBlockIQ4_XS*>(out.bytes.data());
        for (std::size_t b = 0; b < nb; ++b) {
            blocks[b].d = f32_to_f16(d_dist(rng) * 0.25f);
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
            blocks[b].d = f32_to_f16(d_dist(rng));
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
            blocks[b].d = f32_to_f16(d_dist(rng) * 0.25f);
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

// Tier-1 reference for the half-MMA Q8_0 GEMM (#116). It mirrors ggml's
// rounding instead of doing an FP32 cblas_sgemm over the full-precision
// dequantized weights:
//   - Q8_0 weights are dequantized to half: half(float(d) * float(qs)),
//   - activations are already half,
//   - each half x half product is exact in FP32, and
//   - products are accumulated in FP32 walking K in ascending order.
// An FP32 reference would reject the correct arithmetic: the half rounding of
// the weight operands is the arithmetic under test, not an error to average
// away.
std::vector<float> gemm_q8_0_half_ref(const QuantizedData& qdata,
                                     const std::vector<std::uint16_t>& a_f16,
                                     std::uint32_t M, std::uint32_t N, std::uint32_t K) {
    std::vector<std::uint16_t> w_half(static_cast<std::size_t>(N) * K);
    const auto* blocks = reinterpret_cast<const RefBlockQ8_0*>(qdata.bytes.data());
    const std::size_t nb = static_cast<std::size_t>(N) * K / 32;
    for (std::size_t b = 0; b < nb; ++b) {
        const float d = f16_to_f32(blocks[b].d);
        for (int i = 0; i < 32; ++i) {
            w_half[b * 32 + i] = f32_to_f16(d * static_cast<float>(blocks[b].qs[i]));
        }
    }

    std::vector<float> c(static_cast<std::size_t>(M) * N, 0.0f);
    for (std::uint32_t m = 0; m < M; ++m) {
        for (std::uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < K; ++k) {
                const float ha = f16_to_f32(a_f16[static_cast<std::size_t>(m) * K + k]);
                const float hw = f16_to_f32(w_half[static_cast<std::size_t>(n) * K + k]);
                acc += ha * hw;
            }
            c[static_cast<std::size_t>(m) * N + n] = acc;
        }
    }
    return c;
}

} // namespace

namespace {

struct TrialSummary {
    double min = 0.0;
    double median = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double stddev = 0.0;
    double cv = 0.0;
    int kept = 0;
    int rejected = 0;
};

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Robust summary of per-trial bandwidth samples.
//
// Methodology: each trial encodes `iters` GEMV launches in one command buffer
// and divides (weight bytes * iters) by the GPU execution time reported by the
// driver (GPUEndTime - GPUStartTime), so CPU encode/scheduling time cannot leak
// into the number. Trials are interleaved across quant formats so a transient
// hiccup is spread over all of them instead of penalising one.
//
// A slow outlier (host scheduling, thermal dip, a concurrent build) is dropped
// with a median/MAD filter so one descheduled trial cannot flake the gate.
// Host contention is one-sided: it can only lower the measured bandwidth, never
// raise it, so the maximum kept sample is the best estimate of what the kernel
// achieves when it owns the memory bus, and that is the gate. median/min/CV are
// printed alongside it so contention stays visible instead of being hidden.
TrialSummary summarize_trials(const std::vector<double>& samples) {
    TrialSummary s;
    if (samples.empty()) return s;
    const double med = median_of(samples);
    std::vector<double> deviations;
    deviations.reserve(samples.size());
    for (double v : samples) deviations.push_back(std::abs(v - med));
    const double mad = median_of(deviations);
    // 1.4826 * MAD ~= sigma for normal data; keep samples within 3 sigma of
    // the median (drop slow outliers only, never fast ones).
    const double cutoff = med - 3.0 * 1.4826 * std::max(mad, 1e-9);
    std::vector<double> kept;
    kept.reserve(samples.size());
    for (double v : samples) {
        if (v >= cutoff) kept.push_back(v);
    }
    if (kept.empty()) kept = samples;

    s.min = *std::min_element(kept.begin(), kept.end());
    s.max = *std::max_element(kept.begin(), kept.end());
    s.median = median_of(kept);
    double sum = 0.0;
    for (double v : kept) sum += v;
    s.mean = sum / static_cast<double>(kept.size());
    double var = 0.0;
    for (double v : kept) var += (v - s.mean) * (v - s.mean);
    s.stddev = kept.size() > 1 ? std::sqrt(var / static_cast<double>(kept.size() - 1)) : 0.0;
    s.cv = s.mean > 0.0 ? s.stddev / s.mean : 0.0;
    s.kept = static_cast<int>(kept.size());
    s.rejected = static_cast<int>(samples.size()) - s.kept;
    return s;
}

void print_trial_summary(const std::string& label, const TrialSummary& s) {
    std::cout << "[GEMV BW] " << label
              << " median=" << s.median << " GB/s"
              << " min=" << s.min
              << " max=" << s.max
              << " mean=" << s.mean
              << " sd=" << s.stddev
              << " cv=" << (s.cv * 100.0) << "%"
              << " trials=" << s.kept << "/" << (s.kept + s.rejected)
              << "\n";
}

// Plain min/median/max/mean/CV over already-validated samples. Unlike
// summarize_trials() this never drops an outlier: the GEMM microbench
// validates a trial by host load before it is recorded (#115), so a sample
// that reaches here is meant to be reported, and median-of-3 is too small a
// set for a MAD filter to be meaningful.
struct SampleSummary {
    double min = 0.0;
    double median = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double cv = 0.0;
};

SampleSummary summarize_samples(const std::vector<double>& samples) {
    SampleSummary s;
    if (samples.empty()) return s;
    s.min = *std::min_element(samples.begin(), samples.end());
    s.max = *std::max_element(samples.begin(), samples.end());
    s.median = median_of(samples);
    double sum = 0.0;
    for (double v : samples) sum += v;
    s.mean = sum / static_cast<double>(samples.size());
    double var = 0.0;
    for (double v : samples) var += (v - s.mean) * (v - s.mean);
    const double sd = samples.size() > 1
        ? std::sqrt(var / static_cast<double>(samples.size() - 1))
        : 0.0;
    s.cv = s.mean > 0.0 ? sd / s.mean : 0.0;
    return s;
}

// 1-minute load average, the same quiet-host signal the Tier-2 suite uses
// (#94). Returns 0.0 if the platform cannot report it.
double load_average_1m() {
    double avg = 0.0;
    return getloadavg(&avg, 1) == 1 ? avg : 0.0;
}

const char* quant_type_name(QuantType t) {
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
    return "?";
}

// Raw [N, K] weight bytes for every supported format, including the
// unquantized F16/F32 ones that make_random_quant() does not cover.
std::vector<std::uint8_t> make_bench_weight(QuantType t, std::uint32_t N,
                                            std::uint32_t K, std::uint32_t seed) {
    const std::size_t elems = static_cast<std::size_t>(N) * K;
    if (t == QuantType::F32) {
        const auto w = make_random_f32(elems, seed, 0.5f);
        std::vector<std::uint8_t> bytes(w.size() * sizeof(float));
        std::memcpy(bytes.data(), w.data(), bytes.size());
        return bytes;
    }
    if (t == QuantType::F16) {
        const auto w = make_random_f32(elems, seed, 0.5f);
        std::vector<std::uint16_t> h(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) h[i] = f32_to_f16(w[i]);
        std::vector<std::uint8_t> bytes(h.size() * sizeof(std::uint16_t));
        std::memcpy(bytes.data(), h.data(), bytes.size());
        return bytes;
    }
    return make_random_quant(t, N, K, seed).bytes;
}

} // namespace

TEST_SUITE("DenseKernels") {
    TEST_CASE("GEMV F32 and F16 match Accelerate cblas_sgemv across aligned and edge shapes") {
        TestEnv env;

        struct Shape {
            std::uint32_t N;
            std::uint32_t K;
        };
        const Shape shapes[] = {
            {1, 1},
            {7, 13},
            {64, 128},
            {256, 512},
            {1025, 319},
            {2560, 2560},
        };

        for (const auto& s : shapes) {
            const auto w_f32 = make_random_f32(static_cast<std::size_t>(s.N) * s.K, 100 + s.N, 0.5f);
            const auto x_f32 = make_random_f32(s.K, 200 + s.K, 1.0f);

            // CPU Accelerate reference: y = W * x
            std::vector<float> y_ref(s.N, 0.0f);
            cblas_sgemv(CblasRowMajor, CblasNoTrans,
                        static_cast<int>(s.N), static_cast<int>(s.K),
                        1.0f, w_f32.data(), static_cast<int>(s.K),
                        x_f32.data(), 1, 0.0f, y_ref.data(), 1);

            // F32 weights, F32 input -> F32 output
            {
                ZeroCopyBuffer w_buf(w_f32.size() * sizeof(float));
                ZeroCopyBuffer x_buf(x_f32.size() * sizeof(float));
                ZeroCopyBuffer y_buf(s.N * sizeof(float));
                std::memcpy(w_buf.contents(), w_f32.data(), w_f32.size() * sizeof(float));
                std::memcpy(x_buf.contents(), x_f32.data(), x_f32.size() * sizeof(float));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv(cmd, QuantType::F32,
                                        w_buf.native_buffer(), 0,
                                        x_buf.native_buffer(), 0,
                                        y_buf.native_buffer(), 0,
                                        s.N, s.K,
                                        /*x_is_f16=*/false, /*y_is_f16=*/false);
                env.kernels.commit_and_wait(cmd);

                const float* y_gpu = static_cast<const float*>(y_buf.contents());
                for (std::uint32_t i = 0; i < s.N; ++i) {
                    const float tol = 1e-3f + 1e-4f * std::abs(y_ref[i]);
                    CHECK(std::abs(y_gpu[i] - y_ref[i]) <= tol);
                }
            }

            // F16 weights, F16 input -> F16 output
            {
                std::vector<std::uint16_t> w_f16(w_f32.size());
                std::vector<std::uint16_t> x_f16(x_f32.size());
                std::vector<float> w_f16_f32(w_f32.size());
                std::vector<float> x_f16_f32(x_f32.size());
                for (std::size_t i = 0; i < w_f32.size(); ++i) {
                    w_f16[i] = f32_to_f16(w_f32[i]);
                    w_f16_f32[i] = f16_to_f32(w_f16[i]);
                }
                for (std::size_t i = 0; i < x_f32.size(); ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }

                std::vector<float> y_f16_ref(s.N, 0.0f);
                cblas_sgemv(CblasRowMajor, CblasNoTrans,
                            static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, w_f16_f32.data(), static_cast<int>(s.K),
                            x_f16_f32.data(), 1, 0.0f, y_f16_ref.data(), 1);

                ZeroCopyBuffer w_buf(w_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer y_buf(s.N * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), w_f16.data(), w_f16.size() * sizeof(std::uint16_t));
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv(cmd, QuantType::F16,
                                        w_buf.native_buffer(), 0,
                                        x_buf.native_buffer(), 0,
                                        y_buf.native_buffer(), 0,
                                        s.N, s.K,
                                        /*x_is_f16=*/true, /*y_is_f16=*/true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* y_gpu = static_cast<const std::uint16_t*>(y_buf.contents());
                for (std::uint32_t i = 0; i < s.N; ++i) {
                    const float got = f16_to_f32(y_gpu[i]);
                    const float tol = 1e-2f + 2e-3f * std::abs(y_f16_ref[i]);
                    CHECK(std::abs(got - y_f16_ref[i]) <= tol);
                }
            }
        }
    }

    TEST_CASE("GEMV quantized formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) match CPU FP32 reference") {
        TestEnv env;

        struct Case {
            QuantType qtype;
            const char* name;
        };
        const Case cases[] = {
            {QuantType::Q8_0, "Q8_0"},
            {QuantType::Q4_K, "Q4_K"},
            {QuantType::Q5_K, "Q5_K"},
            {QuantType::Q6_K, "Q6_K"},
            {QuantType::IQ4_XS, "IQ4_XS"},
            {QuantType::IQ4_NL, "IQ4_NL"},
            {QuantType::IQ3_S, "IQ3_S"},
        };
        struct Shape {
            std::uint32_t N;
            std::uint32_t K;
        };
        const Shape shapes[] = {
            {1, 256},
            {7, 512},
            {65, 1024},
            {256, 2560},
        };

        for (const auto& c : cases) {
            INFO("QuantType: " << c.name);
            for (const auto& s : shapes) {
                INFO("Shape N=" << s.N << " K=" << s.K);
                const auto qdata = make_random_quant(c.qtype, s.N, s.K, 300 + static_cast<int>(c.qtype) * 17 + s.N);
                const auto x_f32 = make_random_f32(s.K, 400 + s.K, 1.0f);
                std::vector<std::uint16_t> x_f16(s.K);
                std::vector<float> x_f16_f32(s.K);
                for (std::uint32_t i = 0; i < s.K; ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }

                std::vector<float> y_ref(s.N, 0.0f);
                cblas_sgemv(CblasRowMajor, CblasNoTrans,
                            static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, qdata.ref_f32.data(), static_cast<int>(s.K),
                            x_f16_f32.data(), 1, 0.0f, y_ref.data(), 1);

                ZeroCopyBuffer w_buf(qdata.bytes.size());
                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer y_buf(s.N * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv(cmd, c.qtype,
                                        w_buf.native_buffer(), 0,
                                        x_buf.native_buffer(), 0,
                                        y_buf.native_buffer(), 0,
                                        s.N, s.K,
                                        /*x_is_f16=*/true, /*y_is_f16=*/true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* y_gpu = static_cast<const std::uint16_t*>(y_buf.contents());
                for (std::uint32_t i = 0; i < s.N; ++i) {
                    const float got = f16_to_f32(y_gpu[i]);
                    const float tol = 2e-2f + 2e-3f * std::abs(y_ref[i]);
                    CHECK(std::abs(got - y_ref[i]) <= tol);
                }
            }
        }
    }

    // [perf]: hardware threshold (>= 50 GB/s), only registered under
    // -DM1INFER_PERF_TESTS=ON because a warm/contended M1 can dip below it.
    // Measured on a 16 GiB M1: ~53-59 GB/s idle, ~41-46 GB/s under load.
    TEST_CASE("GEMV decode bandwidth microbenchmark on M1 unified memory [perf]") {
        TestEnv env;
        const std::uint32_t N = 15360;
        const std::uint32_t K = 4096;
        const int iters = 64;      // ~35-40 ms per timed window at ~50 GB/s
        const int trials = 15;     // per format, interleaved across formats
        const int warmup_passes = 3;

        struct Entry {
            QuantType qt;
            std::size_t weight_bytes;
            ZeroCopyBuffer w;
            ZeroCopyBuffer x;
            ZeroCopyBuffer y;
        };

        std::vector<Entry> entries;
        for (QuantType qt : {QuantType::Q4_K, QuantType::Q8_0, QuantType::IQ4_XS}) {
            const auto qdata = make_random_quant(qt, N, K, 777 + static_cast<int>(qt));
            Entry e{qt,
                    qdata.bytes.size(),
                    ZeroCopyBuffer(qdata.bytes.size()),
                    ZeroCopyBuffer(K * sizeof(std::uint16_t)),
                    ZeroCopyBuffer(static_cast<std::size_t>(iters) * N * sizeof(std::uint16_t))};
            std::memcpy(e.w.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memset(e.x.contents(), 0, e.x.size());
            std::memset(e.y.contents(), 0, e.y.size());
            entries.push_back(std::move(e));
        }

        auto encode_window = [&](Entry& e) {
            void* cmd = env.kernels.new_command_buffer();
            for (int i = 0; i < iters; ++i) {
                env.kernels.encode_gemv(cmd, e.qt, e.w.native_buffer(), 0,
                                        e.x.native_buffer(), 0, e.y.native_buffer(),
                                        static_cast<std::size_t>(i) * N * sizeof(std::uint16_t),
                                        N, K, true, true);
            }
            return cmd;
        };

        // Warm up pipeline creation and GPU clock ramp for every format.
        for (int w = 0; w < warmup_passes; ++w) {
            for (auto& e : entries) {
                env.kernels.commit_and_wait(encode_window(e));
            }
        }

        // Interleave trials across formats so a transient hiccup is spread over
        // all three instead of penalising whichever happened to run first.
        std::vector<std::vector<double>> samples(entries.size());
        for (int t = 0; t < trials; ++t) {
            for (std::size_t i = 0; i < entries.size(); ++i) {
                Entry& e = entries[i];
                // GPU timestamps (GPUEndTime - GPUStartTime) measure the
                // kernel's own execution time, so CPU-side scheduling from a
                // busy host does not leak into the bandwidth number.
                const double gpu_ms = env.kernels.commit_and_wait_gpu_ms(encode_window(e));
                REQUIRE(gpu_ms > 0.0);
                const double sec = gpu_ms * 1e-3;
                const double bytes = static_cast<double>(e.weight_bytes) * iters;
                samples[i].push_back((bytes / sec) / 1e9);
            }
        }

        for (std::size_t i = 0; i < entries.size(); ++i) {
            const TrialSummary s = summarize_trials(samples[i]);
            print_trial_summary("type=" + std::to_string(static_cast<int>(entries[i].qt)) +
                                    " (" + std::to_string(N) + "x" + std::to_string(K) + ")",
                                s);
#ifdef NDEBUG
            // Peak-bandwidth gate (50 GB/s floor against the ~68.25 GB/s host
            // ceiling): on a shared M1 host the CPU and GPU contend for the
            // same memory bus, so the median can dip while the kernel is
            // unchanged. Contention only lowers samples, so the best kept
            // window measures what the kernel achieves when it has the bus;
            // median/min/CV above expose the contention. Do not lower the
            // floor to make a contended run pass.
            CHECK(s.max >= 50.0);
#else
            CHECK(s.max > 0.0);
#endif
        }
    }

    // Print-only diagnostic: the microbench above measures the dedicated
    // `encode_gemv` kernel, but decode (and the LM head) dispatch through
    // `encode_linear`, i.e. the small-batch kernel at M = 1. Measuring that
    // path here is what made the #160 gap visible: Q4_K sat at ~34 GB/s while
    // the dedicated kernel read ~60 GB/s on the same weights. No gate - it is
    // a report, and the M=5-vs-GEMM cliff case gates the batch behaviour.
    //
    // The sweep covers M = 1 (decode) and M = 4/5 (MTP verification) because
    // the batch kernels map rows onto simdgroups differently per M and per
    // format (R=4 rows/simdgroup is M=1-only for Q5_K/Q6_K/Q8_0), so a
    // per-token weight-bandwidth number at M > 1 is what a verify round
    // actually pays (#54).
    TEST_CASE("Decode linear small-M bandwidth diagnostic [perf]") {
        TestEnv env;
        // Two shapes: the microbench shape and a Qwen3.5-4B layer shape
        // (ffn_gate: N=9216, K=2560). The second exists because the real
        // decode gap lives at the model's own K, not at K=4096.
        struct Shape {
            std::uint32_t N;
            std::uint32_t K;
        };
        const Shape shapes[] = {{15360, 4096}, {9216, 2560}};
        const int iters = 32;
        const int trials = 5;
        // M=1..8 is the whole small-batch range encode_gemv_batch serves, so
        // the sweep shows where weight reuse stops paying (#194).
        const std::uint32_t max_m = 8;

        struct Entry {
            QuantType qt;
            std::size_t weight_bytes;
            ZeroCopyBuffer w;
            ZeroCopyBuffer x;
            ZeroCopyBuffer y;
        };

        // Merging every dispatch of a window into one compute encoder was
        // measured at the same bandwidth as the per-dispatch encoder path
        // (e.g. Q5_K M=1: 46.93 vs 46.93 GB/s), so the encoder boundary is
        // not a cost and the sweep only measures the normal path.
        for (const Shape& shape : shapes) {
            const std::uint32_t N = shape.N;
            const std::uint32_t K = shape.K;
            std::vector<Entry> entries;
            for (QuantType qt : {QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
                                 QuantType::Q8_0, QuantType::IQ4_XS}) {
                const auto qdata = make_random_quant(qt, N, K, 909 + static_cast<int>(qt));
                Entry e{qt,
                        qdata.bytes.size(),
                        ZeroCopyBuffer(qdata.bytes.size()),
                        ZeroCopyBuffer(max_m * K * sizeof(std::uint16_t)),
                        ZeroCopyBuffer(static_cast<std::size_t>(iters) * max_m * N *
                                       sizeof(std::uint16_t))};
                std::memcpy(e.w.contents(), qdata.bytes.data(), qdata.bytes.size());
                std::memset(e.x.contents(), 0, e.x.size());
                std::memset(e.y.contents(), 0, e.y.size());
                entries.push_back(std::move(e));
            }

            auto encode_window = [&](Entry& e, std::uint32_t M) {
                void* cmd = env.kernels.new_command_buffer();
                for (int i = 0; i < iters; ++i) {
                    env.kernels.encode_linear(
                        cmd, e.qt, e.w.native_buffer(), 0,
                        e.x.native_buffer(), 0, e.y.native_buffer(),
                        static_cast<std::size_t>(i) * M * N * sizeof(std::uint16_t),
                        M, N, K, true, true);
                }
                return cmd;
            };

            for (std::uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 8u}) {
                for (int w = 0; w < 2; ++w) {
                    for (auto& e : entries) {
                        env.kernels.commit_and_wait(encode_window(e, M));
                    }
                }

                std::vector<std::vector<double>> samples(entries.size());
                for (int t = 0; t < trials; ++t) {
                    for (std::size_t i = 0; i < entries.size(); ++i) {
                        Entry& e = entries[i];
                        const double gpu_ms =
                            env.kernels.commit_and_wait_gpu_ms(encode_window(e, M));
                        REQUIRE(gpu_ms > 0.0);
                        const double bytes = static_cast<double>(e.weight_bytes) * iters;
                        samples[i].push_back((bytes / (gpu_ms * 1e-3)) / 1e9);
                    }
                }

                for (std::size_t i = 0; i < entries.size(); ++i) {
                    const TrialSummary s = summarize_trials(samples[i]);
                    print_trial_summary(
                        "decode M=" + std::to_string(M) + " type=" +
                            std::to_string(static_cast<int>(entries[i].qt)) +
                            " (" + std::to_string(N) + "x" + std::to_string(K) + ")",
                        s);
                    CHECK(s.max > 0.0);
                }
            }
        }
    }

    TEST_CASE("readback blits scratch into host-visible staging with offsets") {
        TestEnv env;
        const std::size_t n = 256;
        ZeroCopyBuffer buf(n * sizeof(float));
        auto* p = static_cast<float*>(buf.contents());
        for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<float>(i) * 0.5f - 3.0f;

        void* cmd = env.kernels.new_command_buffer();
        const auto full = env.kernels.readback(cmd, buf.native_buffer(), 0,
                                               n * sizeof(float));
        REQUIRE(full.size() == n * sizeof(float));
        const auto* q = reinterpret_cast<const float*>(full.data());
        for (std::size_t i = 0; i < n; ++i) CHECK(q[i] == p[i]);

        void* cmd2 = env.kernels.new_command_buffer();
        const auto slice = env.kernels.readback(cmd2, buf.native_buffer(),
                                               16 * sizeof(float), 32 * sizeof(float));
        REQUIRE(slice.size() == 32 * sizeof(float));
        const auto* q2 = reinterpret_cast<const float*>(slice.data());
        for (std::size_t i = 0; i < 32; ++i) CHECK(q2[i] == p[16 + i]);
    }

    TEST_CASE("Small-batch GEMV (M = 2..8) all 9 formats match Accelerate cblas_sgemm") {
        TestEnv env;

        struct Shape {
            std::uint32_t M;
            std::uint32_t N;
            std::uint32_t K;
        };

        // F32 and F16 across M = 2..8 and aligned/edge N, K
        // Every M in 2..8, plus aligned and ragged N/K.
        const Shape f_shapes[] = {
            {2, 1, 1},
            {3, 7, 13},
            {4, 33, 129},
            {5, 65, 257},
            {6, 17, 64},
            {7, 5, 31},
            {8, 128, 512},
        };
        for (const auto& s : f_shapes) {
            INFO("F32/F16 batch shape M=" << s.M << " N=" << s.N << " K=" << s.K);
            const auto w_f32 = make_random_f32(static_cast<std::size_t>(s.N) * s.K, 5100 + s.N, 0.5f);
            const auto x_f32 = make_random_f32(static_cast<std::size_t>(s.M) * s.K, 5200 + s.M, 0.5f);
            std::vector<float> y_ref(static_cast<std::size_t>(s.M) * s.N, 0.0f);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                        1.0f, x_f32.data(), static_cast<int>(s.K),
                        w_f32.data(), static_cast<int>(s.K),
                        0.0f, y_ref.data(), static_cast<int>(s.N));

            // F32
            {
                ZeroCopyBuffer w_buf(w_f32.size() * sizeof(float));
                ZeroCopyBuffer x_buf(x_f32.size() * sizeof(float));
                ZeroCopyBuffer y_buf(y_ref.size() * sizeof(float));
                std::memcpy(w_buf.contents(), w_f32.data(), w_f32.size() * sizeof(float));
                std::memcpy(x_buf.contents(), x_f32.data(), x_f32.size() * sizeof(float));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv_batch(cmd, QuantType::F32,
                                              w_buf.native_buffer(), 0,
                                              x_buf.native_buffer(), 0,
                                              y_buf.native_buffer(), 0,
                                              s.M, s.N, s.K, false, false);
                env.kernels.commit_and_wait(cmd);

                const float* y_gpu = static_cast<const float*>(y_buf.contents());
                for (std::size_t i = 0; i < y_ref.size(); ++i) {
                    const float tol = 1e-3f + 1e-4f * std::abs(y_ref[i]);
                    CHECK(std::abs(y_gpu[i] - y_ref[i]) <= tol);
                }
            }

            // F16
            {
                std::vector<std::uint16_t> w_f16(w_f32.size()), x_f16(x_f32.size());
                std::vector<float> w_f16_f32(w_f32.size()), x_f16_f32(x_f32.size());
                for (std::size_t i = 0; i < w_f32.size(); ++i) {
                    w_f16[i] = f32_to_f16(w_f32[i]);
                    w_f16_f32[i] = f16_to_f32(w_f16[i]);
                }
                for (std::size_t i = 0; i < x_f32.size(); ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }
                std::vector<float> y_f16_ref(y_ref.size(), 0.0f);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, x_f16_f32.data(), static_cast<int>(s.K),
                            w_f16_f32.data(), static_cast<int>(s.K),
                            0.0f, y_f16_ref.data(), static_cast<int>(s.N));

                ZeroCopyBuffer w_buf(w_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer y_buf(y_f16_ref.size() * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), w_f16.data(), w_f16.size() * sizeof(std::uint16_t));
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv_batch(cmd, QuantType::F16,
                                              w_buf.native_buffer(), 0,
                                              x_buf.native_buffer(), 0,
                                              y_buf.native_buffer(), 0,
                                              s.M, s.N, s.K, true, true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* y_gpu = static_cast<const std::uint16_t*>(y_buf.contents());
                for (std::size_t i = 0; i < y_f16_ref.size(); ++i) {
                    const float got = f16_to_f32(y_gpu[i]);
                    const float tol = 1e-2f + 2e-3f * std::abs(y_f16_ref[i]);
                    CHECK(std::abs(got - y_f16_ref[i]) <= tol);
                }
            }
        }

        // All 7 quantized formats across M = 2, 5, 8
        const QuantType qtypes[] = {
            QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S
        };
        // Every M in 2..8; K stays a multiple of QK_K for the K-quants.
        const Shape q_shapes[] = {
            {2, 1, 256},
            {3, 33, 512},
            {4, 7, 256},
            {5, 17, 512},
            {6, 65, 256},
            {7, 3, 512},
            {8, 129, 512},
        };
        for (QuantType qt : qtypes) {
            INFO("Batch GEMV QuantType=" << static_cast<int>(qt));
            for (const auto& s : q_shapes) {
                INFO("Shape M=" << s.M << " N=" << s.N << " K=" << s.K);
                const auto qdata = make_random_quant(qt, s.N, s.K, 6000 + static_cast<int>(qt) * 37 + s.M);
                const auto x_f32 = make_random_f32(static_cast<std::size_t>(s.M) * s.K, 6500 + s.M, 0.5f);
                std::vector<std::uint16_t> x_f16(x_f32.size());
                std::vector<float> x_f16_f32(x_f32.size());
                for (std::size_t i = 0; i < x_f32.size(); ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }

                std::vector<float> y_ref(static_cast<std::size_t>(s.M) * s.N, 0.0f);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, x_f16_f32.data(), static_cast<int>(s.K),
                            qdata.ref_f32.data(), static_cast<int>(s.K),
                            0.0f, y_ref.data(), static_cast<int>(s.N));

                ZeroCopyBuffer w_buf(qdata.bytes.size());
                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer y_buf(y_ref.size() * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv_batch(cmd, qt,
                                              w_buf.native_buffer(), 0,
                                              x_buf.native_buffer(), 0,
                                              y_buf.native_buffer(), 0,
                                              s.M, s.N, s.K, true, true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* y_gpu = static_cast<const std::uint16_t*>(y_buf.contents());
                for (std::size_t i = 0; i < y_ref.size(); ++i) {
                    const float got = f16_to_f32(y_gpu[i]);
                    const float tol = 2e-2f + 2e-3f * std::abs(y_ref[i]);
                    CHECK(std::abs(got - y_ref[i]) <= tol);
                }
            }
        }
    }

    TEST_CASE("Small-M linear is bit-identical per row to M=1") {
        // MTP greedy verification is only exact if a batched row reproduces
        // decode_step bit-for-bit. These are the formats Gemma-4-12b uses.
        TestEnv env;
        const QuantType qtypes[] = {QuantType::Q8_0, QuantType::Q4_K,
                                    QuantType::Q5_K, QuantType::Q6_K,
                                    QuantType::IQ4_XS, QuantType::IQ4_NL,
                                    QuantType::IQ3_S};
        struct Shape { std::uint32_t N; std::uint32_t K; bool y_f16; };
        const Shape shapes[] = {
            {1, 256, true},     // N smaller than one R=4 simdgroup
            {16, 512, true},    // exactly one R=4 threadgroup
            {17, 512, false},   // one row past a full R=4 threadgroup
            {37, 512, true},
            {63, 3840, true},   // N not a multiple of 4*R
            {65, 512, true},
            {128, 3840, true},  // Gemma layer projection width
            {64, 15360, true},  // Gemma-4-12b FFN down projection K width
            {256, 3840, false}, // LM head writes F32 logits
        };
        // M spans the small-batch range: 2..5 (MTP verify K=1..4) and 8
        // (largest accumulator set). The IQ4_XS 4-row tile indexes its
        // accumulators by M literal, so the bounds matter.
        for (std::uint32_t M : {2u, 3u, 4u, 5u, 8u}) {
            for (QuantType qt : qtypes) {
                for (const auto& s : shapes) {
                    INFO("QuantType=" << static_cast<int>(qt) << " N=" << s.N
                                      << " K=" << s.K << " y_f16=" << s.y_f16
                                      << " M=" << M);
                    const auto qdata = make_random_quant(qt, s.N, s.K, 7100 + static_cast<int>(qt));
                    const auto x_f32 = make_random_f32(static_cast<std::size_t>(M) * s.K, 7200, 0.5f);
                    std::vector<std::uint16_t> x_f16(x_f32.size());
                    for (std::size_t i = 0; i < x_f32.size(); ++i) x_f16[i] = f32_to_f16(x_f32[i]);

                    const std::size_t y_elem = s.y_f16 ? sizeof(std::uint16_t) : sizeof(float);
                    ZeroCopyBuffer w_buf(qdata.bytes.size());
                    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                    ZeroCopyBuffer y_batch(static_cast<std::size_t>(M) * s.N * y_elem);
                    ZeroCopyBuffer y_rows(static_cast<std::size_t>(M) * s.N * y_elem);
                    std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
                    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                    void* cmd = env.kernels.new_command_buffer();
                    env.kernels.encode_linear(cmd, qt, w_buf.native_buffer(), 0,
                                              x_buf.native_buffer(), 0,
                                              y_batch.native_buffer(), 0,
                                              M, s.N, s.K, true, s.y_f16);
                    for (std::uint32_t r = 0; r < M; ++r) {
                        env.kernels.encode_linear(cmd, qt, w_buf.native_buffer(), 0,
                                                  x_buf.native_buffer(),
                                                  static_cast<std::size_t>(r) * s.K * sizeof(std::uint16_t),
                                                  y_rows.native_buffer(),
                                                  static_cast<std::size_t>(r) * s.N * y_elem,
                                                  1, s.N, s.K, true, s.y_f16);
                    }
                    env.kernels.commit_and_wait(cmd);

                    std::size_t mismatches = 0;
                    float max_diff = 0.0f;
                    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * s.N; ++i) {
                        float a, b;
                        if (s.y_f16) {
                            a = f16_to_f32(static_cast<const std::uint16_t*>(y_batch.contents())[i]);
                            b = f16_to_f32(static_cast<const std::uint16_t*>(y_rows.contents())[i]);
                        } else {
                            a = static_cast<const float*>(y_batch.contents())[i];
                            b = static_cast<const float*>(y_rows.contents())[i];
                        }
                        if (a != b) ++mismatches;
                        max_diff = std::max(max_diff, std::abs(a - b));
                    }
                    INFO("mismatches=" << mismatches << " max_diff=" << max_diff);
                    CHECK(mismatches == 0);
                }
            }
        }
    }

    TEST_CASE("Same-input multi-projection GEMV matches separate projections") {
        // gate+up (and Q/K/V) fusion: encode_linear_multi must compute the
        // same result as encoding each projection on its own. The fused
        // kernel only exists for M == 1 and Q8_0/IQ4_XS, which is the decode
        // path of the dense and MoE runners.
        TestEnv env;
        const QuantType qtypes[] = {QuantType::Q8_0, QuantType::IQ4_XS};
        struct Shape { std::uint32_t N0; std::uint32_t N1; std::uint32_t K; };
        const Shape shapes[] = {
            {64, 64, 512},       // aligned, one full projection each
            {37, 53, 512},       // neither N is a multiple of R
            {2112, 2112, 2816},  // Gemma-4-26B dense FFN gate/up
            {2816, 640, 2816},   // Gemma-4-26B attention QKV-ish
        };
        for (QuantType qt : qtypes) {
            for (const auto& s : shapes) {
                INFO("QuantType=" << static_cast<int>(qt) << " N0=" << s.N0
                                  << " N1=" << s.N1 << " K=" << s.K);
                const auto q0 = make_random_quant(qt, s.N0, s.K, 8100 + static_cast<int>(qt));
                const auto q1 = make_random_quant(qt, s.N1, s.K, 8200 + static_cast<int>(qt));
                const auto x_f32 = make_random_f32(s.K, 8300, 0.5f);
                std::vector<std::uint16_t> x_f16(x_f32.size());
                for (std::size_t i = 0; i < x_f32.size(); ++i) x_f16[i] = f32_to_f16(x_f32[i]);

                ZeroCopyBuffer w0(q0.bytes.size());
                ZeroCopyBuffer w1(q1.bytes.size());
                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer y_fused0(static_cast<std::size_t>(s.N0) * sizeof(std::uint16_t));
                ZeroCopyBuffer y_fused1(static_cast<std::size_t>(s.N1) * sizeof(std::uint16_t));
                ZeroCopyBuffer y_sep0(static_cast<std::size_t>(s.N0) * sizeof(std::uint16_t));
                ZeroCopyBuffer y_sep1(static_cast<std::size_t>(s.N1) * sizeof(std::uint16_t));
                std::memcpy(w0.contents(), q0.bytes.data(), q0.bytes.size());
                std::memcpy(w1.contents(), q1.bytes.data(), q1.bytes.size());
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                const DenseKernels::LinearProjectionSpec specs[2] = {
                    {qt, w0.native_buffer(), 0, y_fused0.native_buffer(), 0, s.N0},
                    {qt, w1.native_buffer(), 0, y_fused1.native_buffer(), 0, s.N1},
                };
                env.kernels.encode_linear_multi(cmd, x_buf.native_buffer(), 0, 1, s.K,
                                               specs, 2, true, true);
                env.kernels.encode_linear(cmd, qt, w0.native_buffer(), 0, x_buf.native_buffer(),
                                          0, y_sep0.native_buffer(), 0, 1, s.N0, s.K, true, true);
                env.kernels.encode_linear(cmd, qt, w1.native_buffer(), 0, x_buf.native_buffer(),
                                          0, y_sep1.native_buffer(), 0, 1, s.N1, s.K, true, true);
                env.kernels.commit_and_wait(cmd);

                const auto* f0 = static_cast<const std::uint16_t*>(y_fused0.contents());
                const auto* f1 = static_cast<const std::uint16_t*>(y_fused1.contents());
                const auto* s0 = static_cast<const std::uint16_t*>(y_sep0.contents());
                const auto* s1 = static_cast<const std::uint16_t*>(y_sep1.contents());
                float max_diff = 0.0f;
                for (std::uint32_t i = 0; i < s.N0; ++i) {
                    max_diff = std::max(max_diff, std::abs(f16_to_f32(f0[i]) - f16_to_f32(s0[i])));
                }
                for (std::uint32_t i = 0; i < s.N1; ++i) {
                    max_diff = std::max(max_diff, std::abs(f16_to_f32(f1[i]) - f16_to_f32(s1[i])));
                }
                INFO("max_diff=" << max_diff);
                CHECK(max_diff <= 2e-2f);
            }
        }
    }

    TEST_CASE("Small-batch GEMV M sweep diagnostic (M=1..8)") {
        // Print-only: shows how cost grows with M so the marginal cost per
        // extra token (MAC + x loads) can be compared with the first token
        // (weight streaming). No gate here.
        TestEnv env;
        const std::uint32_t N = 15360;
        const std::uint32_t K = 4096;
        const int iters = 10;
        const auto qdata = make_random_quant(QuantType::Q4_K, N, K, 4242);
        ZeroCopyBuffer w_buf(qdata.bytes.size());
        ZeroCopyBuffer x_buf(static_cast<std::size_t>(8) * K * sizeof(std::uint16_t));
        ZeroCopyBuffer y_buf(static_cast<std::size_t>(8) * N * sizeof(std::uint16_t));
        std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
        std::memset(x_buf.contents(), 0, x_buf.size());
        std::memset(y_buf.contents(), 0, y_buf.size());
        double prev_ms = 0.0;
        for (std::uint32_t m = 1; m <= 8; ++m) {
            void* cmd = env.kernels.new_command_buffer();
            for (int i = 0; i < iters; ++i) {
                env.kernels.encode_linear(cmd, QuantType::Q4_K,
                                          w_buf.native_buffer(), 0,
                                          x_buf.native_buffer(), 0,
                                          y_buf.native_buffer(), 0,
                                          m, N, K, true, true);
            }
            env.kernels.commit_and_wait(cmd);
            const auto t = std::chrono::steady_clock::now();
            {
                void* cmd2 = env.kernels.new_command_buffer();
                for (int i = 0; i < iters; ++i) {
                    env.kernels.encode_linear(cmd2, QuantType::Q4_K,
                                              w_buf.native_buffer(), 0,
                                              x_buf.native_buffer(), 0,
                                              y_buf.native_buffer(), 0,
                                              m, N, K, true, true);
                }
                env.kernels.commit_and_wait(cmd2);
            }
            const double ms = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - t).count() * 1e3 / iters;
            std::cout << "[GEMV M SWEEP] M=" << m << " " << ms << " ms"
                      << " marginal=" << (m == 1 ? ms : ms - prev_ms) << " ms\n";
            prev_ms = ms;
        }
        CHECK(prev_ms > 0.0);
    }

    // [perf]: the small-batch M=5 GEMV must stay on the batch path instead of
    // falling off the tiled-GEMM cliff. Only registered under
    // -DM1INFER_PERF_TESTS=ON.
    //
    // History (#54, #160, #164): this gate used to assert
    // `M=5 latency < 3.5 x M=1 latency`. That ratio was a proxy for "M=5
    // reuses each streamed weight across five rows", but its denominator is
    // M=1, so every M=1 win raises it even when M=5 gets faster. #160 took the
    // decode M=1 Q4_K GEMV from ~34 to ~55 GB/s while M=5 stayed at ~3.2 ms,
    // moving the ratio to 3.6-4.6x and flaking the 3.5x gate. The ratio can no
    // longer tell a regression from an improvement.
    //
    // What we actually want is that M=5 takes the small-batch kernel, not the
    // GEMM. So this gate compares M=5 batch against the *GEMM path measured in
    // the same run* (ratio < 0.8). It never looks at M=1, and it is
    // host-speed-independent: both sides run back-to-back on the same GPU, so
    // contention scales them together instead of flipping the verdict.
    //
    // Quiet-host medians (GPU timestamps, median of 5, load ~1.7-2.0, M1
    // 16 GiB, N=15360 K=4096), M=5 batch / M=5 GEMM:
    //   Q4_K    3.1 ms / 7.0 ms = 0.45   (M=1 0.66 ms; 11.5 GB/s effective)
    //   Q5_K    3.0 ms / 7.0 ms = 0.44   (M=1 0.92 ms; 14.2 GB/s effective)
    //   Q6_K    3.8 ms / 6.9 ms = 0.55   (M=1 0.92 ms; 13.8 GB/s effective)
    //   Q8_0    2.8 ms / 6.2 ms = 0.46   (M=1 1.10 ms; 23.3 GB/s effective)
    //   IQ4_XS  2.1 ms / 6.8 ms = 0.31   (M=1 0.92 ms; 15.8 GB/s effective)
    // The worst quiet ratio is Q6_K at 0.55, so 0.8 keeps ~1.4x margin. A 1.5x
    // regression of the worst format reaches 0.83 and fails; falling back to
    // GEMM lands at ~1.0 and fails every format. Under a deliberate 4-way
    // concurrent run of this binary the worst ratio was 0.63, still under 0.8.
    //
    // Verified it can fail: temporarily routing the M=5 window through
    // `encode_gemm` (i.e. `force_gemm=true`) makes every ratio ~1.0 and this
    // case fails on all five CHECKs (see #164).
    TEST_CASE("Small-batch GEMV M=5 stays off the GEMM cliff across formats [perf]") {
        TestEnv env;
        const std::uint32_t N = 15360;
        const std::uint32_t K = 4096;
        const std::uint32_t M = 5;
        const int iters = 10;
        const int trials = 5;
        // M=5 batch must be at least 20% faster than the tiled GEMM at the
        // same shape. See the margin table above before changing this.
        constexpr double kMaxM5OverGemm = 0.8;
        const double load = load_average_1m();
        std::cout << "[GEMV BATCH] load1m=" << load
                  << (load > 2.0 ? " CONTENDED (PROVISIONAL)" : "") << "\n";
        for (QuantType qt : {QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
                             QuantType::Q8_0, QuantType::IQ4_XS}) {
            const auto qdata = make_random_quant(qt, N, K, 888);
            ZeroCopyBuffer w_buf(qdata.bytes.size());
            ZeroCopyBuffer x_buf(static_cast<std::size_t>(M) * K * sizeof(std::uint16_t));
            ZeroCopyBuffer y_buf(static_cast<std::size_t>(M) * N * sizeof(std::uint16_t));
            std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memset(x_buf.contents(), 0, x_buf.size());
            std::memset(y_buf.contents(), 0, y_buf.size());
            auto window = [&](std::uint32_t m, bool gemm) {
                void* cmd = env.kernels.new_command_buffer();
                for (int i = 0; i < iters; ++i) {
                    if (gemm) {
                        env.kernels.encode_gemm(cmd, qt, w_buf.native_buffer(), 0,
                                                x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                                m, N, K, true, true);
                    } else {
                        env.kernels.encode_linear(cmd, qt, w_buf.native_buffer(), 0,
                                                  x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                                  m, N, K, true, true);
                    }
                }
                return cmd;
            };
            for (int w = 0; w < 2; ++w) {
                env.kernels.commit_and_wait(window(1, false));
                env.kernels.commit_and_wait(window(M, false));
                env.kernels.commit_and_wait(window(M, true));
            }
            std::vector<double> m1, m5, gemm;
            for (int t = 0; t < trials; ++t) {
                m1.push_back(env.kernels.commit_and_wait_gpu_ms(window(1, false)) / iters);
                m5.push_back(env.kernels.commit_and_wait_gpu_ms(window(M, false)) / iters);
                gemm.push_back(env.kernels.commit_and_wait_gpu_ms(window(M, true)) / iters);
            }
            const double a = median_of(m1), b = median_of(m5), c = median_of(gemm);
            const double cliff = b / c;
            std::cout << "[GEMV BATCH] " << quant_type_name(qt)
                      << " M=1: " << a << " ms, M=5 batch: " << b
                      << " ms (" << (b / a) << "x M=1), M=5 GEMM: " << c
                      << " ms (" << cliff << "x GEMM, "
                      << (static_cast<double>(qdata.bytes.size()) / (b * 1e-3) / 1e9)
                      << " GB/s effective)\n";
            CHECK(a > 0.0);
            CHECK(b > 0.0);
            CHECK(c > 0.0);
            CHECK(cliff < kMaxM5OverGemm);
        }
    }

    TEST_CASE("GEMM all dense formats (F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) match Accelerate cblas_sgemm") {
        TestEnv env;

        struct GemmShape {
            std::uint32_t M;
            std::uint32_t N;
            std::uint32_t K;
        };

        // Test F32 & F16 on edge + aligned shapes
        const GemmShape f_shapes[] = {
            {1, 1, 1},
            {7, 13, 19},
            {32, 64, 128},
            {65, 129, 257},
        };
        for (const auto& s : f_shapes) {
            const auto w_f32 = make_random_f32(static_cast<std::size_t>(s.N) * s.K, 1000 + s.N, 0.5f);
            const auto a_f32 = make_random_f32(static_cast<std::size_t>(s.M) * s.K, 2000 + s.M, 0.5f);
            std::vector<float> c_ref(static_cast<std::size_t>(s.M) * s.N, 0.0f);
            // C = A * W^T
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                        1.0f, a_f32.data(), static_cast<int>(s.K),
                        w_f32.data(), static_cast<int>(s.K),
                        0.0f, c_ref.data(), static_cast<int>(s.N));

            // F32
            {
                ZeroCopyBuffer w_buf(w_f32.size() * sizeof(float));
                ZeroCopyBuffer a_buf(a_f32.size() * sizeof(float));
                ZeroCopyBuffer c_buf(c_ref.size() * sizeof(float));
                std::memcpy(w_buf.contents(), w_f32.data(), w_f32.size() * sizeof(float));
                std::memcpy(a_buf.contents(), a_f32.data(), a_f32.size() * sizeof(float));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemm(cmd, QuantType::F32,
                                        w_buf.native_buffer(), 0,
                                        a_buf.native_buffer(), 0,
                                        c_buf.native_buffer(), 0,
                                        s.M, s.N, s.K, false, false);
                env.kernels.commit_and_wait(cmd);

                const float* c_gpu = static_cast<const float*>(c_buf.contents());
                for (std::size_t i = 0; i < c_ref.size(); ++i) {
                    const float tol = 1e-3f + 1e-4f * std::abs(c_ref[i]);
                    CHECK(std::abs(c_gpu[i] - c_ref[i]) <= tol);
                }
            }

            // F16
            {
                std::vector<std::uint16_t> w_f16(w_f32.size()), a_f16(a_f32.size());
                std::vector<float> w_f16_f32(w_f32.size()), a_f16_f32(a_f32.size());
                for (std::size_t i = 0; i < w_f32.size(); ++i) {
                    w_f16[i] = f32_to_f16(w_f32[i]);
                    w_f16_f32[i] = f16_to_f32(w_f16[i]);
                }
                for (std::size_t i = 0; i < a_f32.size(); ++i) {
                    a_f16[i] = f32_to_f16(a_f32[i]);
                    a_f16_f32[i] = f16_to_f32(a_f16[i]);
                }
                std::vector<float> c_f16_ref(c_ref.size(), 0.0f);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, a_f16_f32.data(), static_cast<int>(s.K),
                            w_f16_f32.data(), static_cast<int>(s.K),
                            0.0f, c_f16_ref.data(), static_cast<int>(s.N));

                ZeroCopyBuffer w_buf(w_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer a_buf(a_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer c_buf(c_f16_ref.size() * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), w_f16.data(), w_f16.size() * sizeof(std::uint16_t));
                std::memcpy(a_buf.contents(), a_f16.data(), a_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemm(cmd, QuantType::F16,
                                        w_buf.native_buffer(), 0,
                                        a_buf.native_buffer(), 0,
                                        c_buf.native_buffer(), 0,
                                        s.M, s.N, s.K, true, true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* c_gpu = static_cast<const std::uint16_t*>(c_buf.contents());
                for (std::size_t i = 0; i < c_f16_ref.size(); ++i) {
                    const float got = f16_to_f32(c_gpu[i]);
                    const float tol = 1e-2f + 2e-3f * std::abs(c_f16_ref[i]);
                    CHECK(std::abs(got - c_f16_ref[i]) <= tol);
                }
            }
        }

        // Test quantized GEMM formats
        const QuantType qtypes[] = {
            QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S
        };
        const GemmShape q_shapes[] = {
            {1, 17, 256},
            {19, 65, 512},
            {64, 128, 512},
            {67, 131, 512},
        };
        for (QuantType qt : qtypes) {
            INFO("GEMM QuantType=" << static_cast<int>(qt));
            for (const auto& s : q_shapes) {
                INFO("Shape M=" << s.M << " N=" << s.N << " K=" << s.K);
                const auto qdata = make_random_quant(qt, s.N, s.K, 3000 + static_cast<int>(qt) * 31 + s.M);
                const auto a_f32 = make_random_f32(static_cast<std::size_t>(s.M) * s.K, 4000 + s.M, 0.5f);
                std::vector<std::uint16_t> a_f16(a_f32.size());
                std::vector<float> a_f16_f32(a_f32.size());
                for (std::size_t i = 0; i < a_f32.size(); ++i) {
                    a_f16[i] = f32_to_f16(a_f32[i]);
                    a_f16_f32[i] = f16_to_f32(a_f16[i]);
                }

                std::vector<float> c_ref(static_cast<std::size_t>(s.M) * s.N, 0.0f);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(s.M), static_cast<int>(s.N), static_cast<int>(s.K),
                            1.0f, a_f16_f32.data(), static_cast<int>(s.K),
                            qdata.ref_f32.data(), static_cast<int>(s.K),
                            0.0f, c_ref.data(), static_cast<int>(s.N));

                ZeroCopyBuffer w_buf(qdata.bytes.size());
                ZeroCopyBuffer a_buf(a_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer c_buf(c_ref.size() * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
                std::memcpy(a_buf.contents(), a_f16.data(), a_f16.size() * sizeof(std::uint16_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemm(cmd, qt,
                                        w_buf.native_buffer(), 0,
                                        a_buf.native_buffer(), 0,
                                        c_buf.native_buffer(), 0,
                                        s.M, s.N, s.K, true, true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* c_gpu = static_cast<const std::uint16_t*>(c_buf.contents());
                for (std::size_t i = 0; i < c_ref.size(); ++i) {
                    const float got = f16_to_f32(c_gpu[i]);
                    const float tol = 2e-2f + 2e-3f * std::abs(c_ref[i]);
                    CHECK(std::abs(got - c_ref[i]) <= tol);
                }
            }
        }
    }

    // Tier-1 parity for the flagged half-MMA Q8_0 path (#116). The reference
    // mirrors ggml rounding (half operands, FP32 accumulate over K) instead of
    // cblas_sgemm over full-precision dequantized weights, so it accepts the
    // half-rounded arithmetic the kernel is supposed to perform.
    TEST_CASE("GEMM Q8_0 half-MMA flag matches ggml-mirroring reference across aligned and unaligned shapes") {
        TestEnv env;

        struct GemmShape {
            std::uint32_t M;
            std::uint32_t N;
            std::uint32_t K;
        };
        const GemmShape shapes[] = {
            {1, 17, 256},
            {19, 65, 512},
            {64, 128, 512},
            {67, 131, 512},
            {128, 192, 1024},
        };

        for (const auto& s : shapes) {
            INFO("Shape M=" << s.M << " N=" << s.N << " K=" << s.K);
            const auto qdata = make_random_quant(QuantType::Q8_0, s.N, s.K,
                                                 6000 + static_cast<int>(s.M));
            const auto a_f32 = make_random_f32(static_cast<std::size_t>(s.M) * s.K,
                                               7000 + s.M, 0.5f);
            std::vector<std::uint16_t> a_f16(a_f32.size());
            for (std::size_t i = 0; i < a_f32.size(); ++i) {
                a_f16[i] = f32_to_f16(a_f32[i]);
            }

            const auto c_ref = gemm_q8_0_half_ref(qdata, a_f16, s.M, s.N, s.K);

            ZeroCopyBuffer w_buf(qdata.bytes.size());
            ZeroCopyBuffer a_buf(a_f16.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer c_buf(c_ref.size() * sizeof(std::uint16_t));
            std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memcpy(a_buf.contents(), a_f16.data(), a_f16.size() * sizeof(std::uint16_t));

            void* cmd = env.kernels.new_command_buffer();
            env.kernels.encode_gemm(cmd, QuantType::Q8_0,
                                    w_buf.native_buffer(), 0,
                                    a_buf.native_buffer(), 0,
                                    c_buf.native_buffer(), 0,
                                    s.M, s.N, s.K, true, true, /*half_mma=*/true);
            env.kernels.commit_and_wait(cmd);

            const std::uint16_t* c_gpu = static_cast<const std::uint16_t*>(c_buf.contents());
            for (std::size_t i = 0; i < c_ref.size(); ++i) {
                const float got = f16_to_f32(c_gpu[i]);
                const float tol = 1e-2f + 2e-3f * std::abs(c_ref[i]);
                CHECK(std::abs(got - c_ref[i]) <= tol);
            }
        }

        // The flag must not assume a half output: one shape with an FP32
        // accumulator buffer exercises the shared epilogue's float store.
        {
            const std::uint32_t M = 33, N = 71, K = 512;
            const auto qdata = make_random_quant(QuantType::Q8_0, N, K, 8000);
            const auto a_f32 = make_random_f32(static_cast<std::size_t>(M) * K, 8001, 0.5f);
            std::vector<std::uint16_t> a_f16(a_f32.size());
            for (std::size_t i = 0; i < a_f32.size(); ++i) a_f16[i] = f32_to_f16(a_f32[i]);
            const auto c_ref = gemm_q8_0_half_ref(qdata, a_f16, M, N, K);

            ZeroCopyBuffer w_buf(qdata.bytes.size());
            ZeroCopyBuffer a_buf(a_f16.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer c_buf(c_ref.size() * sizeof(float));
            std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memcpy(a_buf.contents(), a_f16.data(), a_f16.size() * sizeof(std::uint16_t));

            void* cmd = env.kernels.new_command_buffer();
            env.kernels.encode_gemm(cmd, QuantType::Q8_0,
                                    w_buf.native_buffer(), 0,
                                    a_buf.native_buffer(), 0,
                                    c_buf.native_buffer(), 0,
                                    M, N, K, true, false, /*half_mma=*/true);
            env.kernels.commit_and_wait(cmd);

            const float* c_gpu = static_cast<const float*>(c_buf.contents());
            for (std::size_t i = 0; i < c_ref.size(); ++i) {
                const float tol = 1e-2f + 2e-3f * std::abs(c_ref[i]);
                CHECK(std::abs(c_gpu[i] - c_ref[i]) <= tol);
            }
        }
    }

    // Hardware-throughput microbenchmark, not a correctness gate: tagged
    // [perf] so it runs only with -DM1INFER_PERF_TESTS=ON (#79). It reports
    // TFLOP/s and effective weight bandwidth for every supported format at
    // the #115 prefill shape and at a small-M shape; median-of-3 with
    // min/median/max/CV, and a contended host marks the row invalid instead
    // of reporting a number that measures the load, not the kernel.
    TEST_CASE("GEMM prefill throughput microbenchmark across all formats [perf]") {
        TestEnv env;

        struct Shape {
            std::uint32_t M;
            std::uint32_t N;
            std::uint32_t K;
            const char* label;
        };
        // M=2048, N=K=4096 is the prefill-shaped problem from #115; M=8 is the
        // small-M boundary where the same GEMM kernel still runs (MTP verify /
        // decode batch) and weight bandwidth rather than compute dominates.
        const Shape shapes[] = {
            {2048, 4096, 4096, "prefill"},
            {8, 4096, 4096, "small-M"},
        };
        const QuantType qtypes[] = {
            QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S,
            QuantType::Q8_0, QuantType::F16, QuantType::F32,
        };
        constexpr int kTrials = 3;             // median-of-3
        constexpr double kQuietLoadMax = 2.0;  // same 1-min load ceiling as the Tier-2 suite (#94)

        for (const Shape& s : shapes) {
            INFO("Shape M=" << s.M << " N=" << s.N << " K=" << s.K);
            // Keep each timed window ~10-100 ms: one prefill pass is already
            // large, while M=8 needs repetition to get past the dispatch tail.
            const int iters = s.M >= 1024 ? 1 : 32;

            ZeroCopyBuffer a_buf(static_cast<std::size_t>(s.M) * s.K * sizeof(std::uint16_t));
            ZeroCopyBuffer c_buf(static_cast<std::size_t>(s.M) * s.N * sizeof(std::uint16_t));
            std::memset(a_buf.contents(), 0, a_buf.size());
            std::memset(c_buf.contents(), 0, c_buf.size());

            auto encode_window = [&](QuantType qt, ZeroCopyBuffer& w, int n) {
                void* cmd = env.kernels.new_command_buffer();
                for (int it = 0; it < n; ++it) {
                    env.kernels.encode_gemm(cmd, qt, w.native_buffer(), 0,
                                            a_buf.native_buffer(), 0,
                                            c_buf.native_buffer(), 0,
                                            s.M, s.N, s.K, true, true);
                }
                return cmd;
            };

            for (QuantType qt : qtypes) {
                const auto wbytes = make_bench_weight(qt, s.N, s.K,
                                                     9000 + static_cast<std::uint32_t>(qt));
                REQUIRE(!wbytes.empty());
                ZeroCopyBuffer w_buf(wbytes.size());
                std::memcpy(w_buf.contents(), wbytes.data(), wbytes.size());

                // Warm up pipeline creation and the GPU clock for this format.
                env.kernels.commit_and_wait(encode_window(qt, w_buf, iters));

                std::vector<double> tflops_samples;
                std::vector<double> bw_samples;
                std::vector<double> load_samples;
                int contended = 0;
                for (int t = 0; t < kTrials; ++t) {
                    const double load = load_average_1m();
                    // GPU timestamps, so CPU-side scheduling from a busy host
                    // does not leak into the measurement.
                    const double gpu_ms = env.kernels.commit_and_wait_gpu_ms(
                        encode_window(qt, w_buf, iters));
                    REQUIRE(gpu_ms > 0.0);
                    load_samples.push_back(load);
                    if (load > kQuietLoadMax) {
                        // Host contention only lowers throughput; a contended
                        // trial is not a measurement of the kernel.
                        ++contended;
                        continue;
                    }
                    const double sec = gpu_ms * 1e-3;
                    const double flops = 2.0 * s.M * s.N * s.K * iters;
                    tflops_samples.push_back((flops / sec) / 1e12);
                    bw_samples.push_back(
                        (static_cast<double>(wbytes.size()) * iters / sec) / 1e9);
                }

                const auto tf = summarize_samples(tflops_samples);
                const auto bw = summarize_samples(bw_samples);
                const auto ld = summarize_samples(load_samples);
                const char* status = (contended == 0)
                    ? "OK"
                    : (tflops_samples.empty() ? "INVALID" : "PROVISIONAL");
                std::cout << "[GEMM] " << s.label
                          << " M=" << s.M << " N=" << s.N << " K=" << s.K
                          << " format=" << quant_type_name(qt)
                          << " weight_MiB=" << (static_cast<double>(wbytes.size()) / (1024.0 * 1024.0))
                          << " load=" << ld.max
                          << " trials=" << tflops_samples.size() << "/" << kTrials
                          << " " << status << "\n"
                          << "       TFLOP/s  min=" << tf.min << " median=" << tf.median
                          << " max=" << tf.max << " cv=" << (tf.cv * 100.0) << "%\n"
                          << "       wGB/s    min=" << bw.min << " median=" << bw.median
                          << " max=" << bw.max << " cv=" << (bw.cv * 100.0) << "%\n";
                // No throughput floor here: #115 records the before-table and
                // later tickets are judged against it. A contended host is
                // marked invalid rather than failed.
                CHECK((tflops_samples.empty() || tf.median > 0.0));
            }
        }
    }

    // Diagnostic for the prefill GEMM ceiling (#53): the bare
    // simdgroup_float8x8 accumulation loop with no staging, shared-memory
    // traffic or barriers. If it lands near the real GEMM's TFLOP/s, the matrix
    // unit is the wall; if it is much higher, the code around the MMA is.
    TEST_CASE("GEMM raw simdgroup MMA issue rate [perf]") {
        TestEnv env;

        constexpr std::uint32_t kIters = 4096;        // 8 MMAs per iteration
        constexpr std::uint32_t kThreadgroups = 1024; // same grid as the M=2048 GEMM
        constexpr std::uint32_t kSimdgroups = 16;     // 512 threads
        constexpr int kTrials = 3;
        constexpr double kQuietLoadMax = 2.0;

        ZeroCopyBuffer out(static_cast<std::size_t>(kSimdgroups) * 64u * sizeof(float));
        std::memset(out.contents(), 0, out.size());

        auto encode_window = [&]() {
            void* cmd = env.kernels.new_command_buffer();
            env.kernels.encode_gemm_mma_peak(cmd, out.native_buffer(), kIters, kThreadgroups);
            return cmd;
        };

        env.kernels.commit_and_wait(encode_window());

        std::vector<double> tflops_samples;
        std::vector<double> load_samples;
        for (int t = 0; t < kTrials; ++t) {
            const double load = load_average_1m();
            const double gpu_ms = env.kernels.commit_and_wait_gpu_ms(encode_window());
            REQUIRE(gpu_ms > 0.0);
            load_samples.push_back(load);
            const double macs = static_cast<double>(kThreadgroups) * kSimdgroups *
                                kIters * 8.0 * 512.0;
            tflops_samples.push_back((2.0 * macs / (gpu_ms * 1e-3)) / 1e12);
        }

        const auto tf = summarize_samples(tflops_samples);
        const auto ld = summarize_samples(load_samples);
        // Informational, not a gate: the absolute rate depends on host state,
        // so a contended run is marked rather than failed.
        const char* status = (ld.max > kQuietLoadMax) ? "PROVISIONAL" : "OK";
        std::cout << "[GEMM raw MMA] threadgroups=" << kThreadgroups
                  << " simdgroups=" << kSimdgroups << " iters=" << kIters
                  << " load=" << ld.max << " " << status << "\n"
                  << "       TFLOP/s  min=" << tf.min << " median=" << tf.median
                  << " max=" << tf.max << " cv=" << (tf.cv * 100.0) << "%\n";
        CHECK(tf.median > 0.0);
    }

    // #116 measurement: the flagged half-MMA Q8_0 path against the default
    // Q8_0 kernel at the same #115 shapes and statistics (median-of-3 GPU
    // timestamps, quiet-host check, PROVISIONAL/INVALID on contention). The
    // result is recorded in docs/benchmarks/gemm-throughput.md.
    TEST_CASE("GEMM Q8_0 half-MMA throughput vs default path [perf]") {
        TestEnv env;

        struct Shape {
            std::uint32_t M;
            std::uint32_t N;
            std::uint32_t K;
            const char* label;
        };
        const Shape shapes[] = {
            {2048, 4096, 4096, "prefill"},
            {8, 4096, 4096, "small-M"},
        };
        constexpr int kTrials = 3;
        constexpr double kQuietLoadMax = 2.0;

        for (const Shape& s : shapes) {
            INFO("Shape M=" << s.M << " N=" << s.N << " K=" << s.K);
            const int iters = s.M >= 1024 ? 1 : 32;

            ZeroCopyBuffer a_buf(static_cast<std::size_t>(s.M) * s.K * sizeof(std::uint16_t));
            ZeroCopyBuffer c_buf(static_cast<std::size_t>(s.M) * s.N * sizeof(std::uint16_t));
            std::memset(a_buf.contents(), 0, a_buf.size());
            std::memset(c_buf.contents(), 0, c_buf.size());

            const auto wbytes = make_bench_weight(QuantType::Q8_0, s.N, s.K, 9100);
            REQUIRE(!wbytes.empty());
            ZeroCopyBuffer w_buf(wbytes.size());
            std::memcpy(w_buf.contents(), wbytes.data(), wbytes.size());

            auto encode_window = [&](bool half_mma, int n) {
                void* cmd = env.kernels.new_command_buffer();
                for (int it = 0; it < n; ++it) {
                    env.kernels.encode_gemm(cmd, QuantType::Q8_0, w_buf.native_buffer(), 0,
                                            a_buf.native_buffer(), 0,
                                            c_buf.native_buffer(), 0,
                                            s.M, s.N, s.K, true, true, half_mma);
                }
                return cmd;
            };

            for (const bool half_mma : {false, true}) {
                env.kernels.commit_and_wait(encode_window(half_mma, iters));

                std::vector<double> tflops_samples;
                std::vector<double> load_samples;
                int contended = 0;
                for (int t = 0; t < kTrials; ++t) {
                    const double load = load_average_1m();
                    const double gpu_ms = env.kernels.commit_and_wait_gpu_ms(
                        encode_window(half_mma, iters));
                    REQUIRE(gpu_ms > 0.0);
                    load_samples.push_back(load);
                    if (load > kQuietLoadMax) {
                        ++contended;
                        continue;
                    }
                    const double sec = gpu_ms * 1e-3;
                    const double flops = 2.0 * s.M * s.N * s.K * iters;
                    tflops_samples.push_back((flops / sec) / 1e12);
                }

                const auto tf = summarize_samples(tflops_samples);
                const auto ld = summarize_samples(load_samples);
                const char* status = (contended == 0)
                    ? "OK"
                    : (tflops_samples.empty() ? "INVALID" : "PROVISIONAL");
                std::cout << "[GEMM Q8_0 half-MMA] " << s.label
                          << " M=" << s.M << " N=" << s.N << " K=" << s.K
                          << " path=" << (half_mma ? "half_mma" : "default")
                          << " load=" << ld.max
                          << " trials=" << tflops_samples.size() << "/" << kTrials
                          << " " << status << "\n"
                          << "       TFLOP/s  min=" << tf.min << " median=" << tf.median
                          << " max=" << tf.max << " cv=" << (tf.cv * 100.0) << "%\n";
                CHECK((tflops_samples.empty() || tf.median > 0.0));
            }
        }
    }

    TEST_CASE("GEMM microbench statistics report min/median/max and coefficient of variation") {
        {
            const auto s = summarize_samples({});
            CHECK(s.min == 0.0);
            CHECK(s.median == 0.0);
            CHECK(s.max == 0.0);
            CHECK(s.cv == 0.0);
        }
        {
            // Median-of-3: the middle sample is the median, spread is visible.
            const auto s = summarize_samples({1.0, 2.0, 3.0});
            CHECK(s.min == 1.0);
            CHECK(s.median == 2.0);
            CHECK(s.max == 3.0);
            CHECK(s.mean == doctest::Approx(2.0));
            CHECK(s.cv == doctest::Approx(0.5)); // sample sd 1.0 / mean 2.0
        }
        {
            // Even count: median is the mean of the middle two.
            const auto s = summarize_samples({4.0, 1.0, 3.0, 2.0});
            CHECK(s.min == 1.0);
            CHECK(s.median == doctest::Approx(2.5));
            CHECK(s.max == 4.0);
            CHECK(s.mean == doctest::Approx(2.5));
        }
        {
            const auto s = summarize_samples({7.5});
            CHECK(s.min == 7.5);
            CHECK(s.median == 7.5);
            CHECK(s.max == 7.5);
            CHECK(s.cv == 0.0);
        }
    }

    TEST_CASE("Core transformer ops (RMSNorm, RoPE, SwiGLU, GeGLU, ResidualAdd) match CPU FP32 reference") {
        TestEnv env;

        // 1. RMSNorm: standard, (1 + weight), and per-head Q/K norm
        {
            struct RmsCase {
                std::uint32_t rows;
                std::uint32_t dim;
                float weight_offset;
            };
            const RmsCase rms_cases[] = {
                {1, 13, 0.0f},
                {7, 319, 1.0f},
                {5 * 16, 256, 0.0f}, // per-head Q/K norm
                {4, 2560, 1.0f},     // Gemma4-style (1 + weight)
            };
            for (const auto& rc : rms_cases) {
                const float eps = 1e-6f;
                const auto x_f32 = make_random_f32(static_cast<std::size_t>(rc.rows) * rc.dim, 5001 + rc.dim, 2.0f);
                const auto w_f32 = make_random_f32(rc.dim, 5100 + rc.dim, 0.5f);
                std::vector<std::uint16_t> x_f16(x_f32.size());
                std::vector<float> x_f16_f32(x_f32.size());
                for (std::size_t i = 0; i < x_f32.size(); ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }

                std::vector<float> out_ref(x_f32.size());
                for (std::uint32_t r = 0; r < rc.rows; ++r) {
                    const float* row = x_f16_f32.data() + static_cast<std::size_t>(r) * rc.dim;
                    double ss = 0.0;
                    for (std::uint32_t i = 0; i < rc.dim; ++i) {
                        ss += static_cast<double>(row[i]) * row[i];
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / rc.dim) + eps);
                    for (std::uint32_t i = 0; i < rc.dim; ++i) {
                        out_ref[static_cast<std::size_t>(r) * rc.dim + i] =
                            row[i] * inv_rms * (w_f32[i] + rc.weight_offset);
                    }
                }

                ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                ZeroCopyBuffer w_buf(w_f32.size() * sizeof(float));
                ZeroCopyBuffer out_buf(x_f16.size() * sizeof(std::uint16_t));
                std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
                std::memcpy(w_buf.contents(), w_f32.data(), w_f32.size() * sizeof(float));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_rmsnorm(cmd, x_buf.native_buffer(), 0,
                                           w_buf.native_buffer(), 0,
                                           out_buf.native_buffer(), 0,
                                           rc.rows, rc.dim, eps, rc.weight_offset,
                                           true, false, true);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* out_gpu = static_cast<const std::uint16_t*>(out_buf.contents());
                for (std::size_t i = 0; i < out_ref.size(); ++i) {
                    const float got = f16_to_f32(out_gpu[i]);
                    const float tol = 5e-3f + 2e-3f * std::abs(out_ref[i]);
                    CHECK(std::abs(got - out_ref[i]) <= tol);
                }
            }
        }

        // 2. RoPE: NeoX vs Standard, partial rotary, explicit positions vs pos_offset
        {
            struct RopeCase {
                std::uint32_t tokens;
                std::uint32_t heads;
                std::uint32_t head_dim;
                std::uint32_t rot_dim;
                bool is_neox;
                bool use_pos_buf;
                float freq_base;
                // Gemma global layers: proportional RoPE over the full head
                // with the GGUF rope_freqs factors dividing each pair's theta.
                bool use_freq_factors = false;
            };
            const RopeCase rope_cases[] = {
                {4, 16, 256, 64, true, false, 10000000.0f},  // Qwen3.5 partial M-RoPE style
                {3, 8, 128, 128, false, true, 10000.0f},     // Standard interleaved + positions_buf
                {2, 4, 256, 256, true, true, 1000000.0f},    // Gemma4 NeoX full
                {2, 4, 512, 512, true, false, 1000000.0f, true}, // Gemma4 global proportional
            };
            for (const auto& rc : rope_cases) {
                const std::size_t total = static_cast<std::size_t>(rc.tokens) * rc.heads * rc.head_dim;
                const auto x_f32 = make_random_f32(total, 6001 + rc.rot_dim, 1.5f);
                std::vector<std::uint16_t> x_f16(total);
                std::vector<float> x_f16_f32(total);
                for (std::size_t i = 0; i < total; ++i) {
                    x_f16[i] = f32_to_f16(x_f32[i]);
                    x_f16_f32[i] = f16_to_f32(x_f16[i]);
                }

                std::vector<std::uint32_t> positions(rc.tokens);
                const std::uint32_t pos_offset = 42;
                for (std::uint32_t t = 0; t < rc.tokens; ++t) {
                    positions[t] = rc.use_pos_buf ? (t * 13u + 7u) : (pos_offset + t);
                }

                // GGUF rope_freqs: 1.0 over the rotated prefix, a huge factor
                // for the pairs llama.cpp leaves effectively unrotated.
                std::vector<float> freq_factors(rc.head_dim / 2, 1.0f);
                if (rc.use_freq_factors) {
                    for (std::uint32_t i = rc.rot_dim / 4; i < freq_factors.size(); ++i) {
                        freq_factors[i] = 1e30f;
                    }
                }
                std::vector<float> out_ref = x_f16_f32;
                const float freq_scale = 1.0f;
                for (std::uint32_t t = 0; t < rc.tokens; ++t) {
                    const float pos = static_cast<float>(positions[t]) * freq_scale;
                    for (std::uint32_t h = 0; h < rc.heads; ++h) {
                        const std::size_t base = (static_cast<std::size_t>(t) * rc.heads + h) * rc.head_dim;
                        for (std::uint32_t i = 0; i < rc.rot_dim / 2; ++i) {
                            const float theta =
                                pos * std::pow(rc.freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rc.rot_dim)) /
                                freq_factors[i];
                            const float c = std::cos(theta);
                            const float s = std::sin(theta);
                            const std::uint32_t idx0 = rc.is_neox ? i : (2u * i);
                            const std::uint32_t idx1 = rc.is_neox ? (i + rc.rot_dim / 2) : (2u * i + 1u);
                            const float x0 = x_f16_f32[base + idx0];
                            const float x1 = x_f16_f32[base + idx1];
                            out_ref[base + idx0] = x0 * c - x1 * s;
                            out_ref[base + idx1] = x0 * s + x1 * c;
                        }
                    }
                }

                ZeroCopyBuffer x_buf(total * sizeof(std::uint16_t));
                ZeroCopyBuffer out_buf(total * sizeof(std::uint16_t));
                ZeroCopyBuffer pos_buf(positions.size() * sizeof(std::uint32_t));
                ZeroCopyBuffer freq_buf(freq_factors.size() * sizeof(float));
                std::memcpy(x_buf.contents(), x_f16.data(), total * sizeof(std::uint16_t));
                std::memcpy(pos_buf.contents(), positions.data(), positions.size() * sizeof(std::uint32_t));
                std::memcpy(freq_buf.contents(), freq_factors.data(), freq_factors.size() * sizeof(float));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_rope(cmd, x_buf.native_buffer(), 0,
                                        out_buf.native_buffer(), 0,
                                        rc.use_pos_buf ? pos_buf.native_buffer() : nullptr, 0,
                                        rc.tokens, rc.heads, rc.head_dim, rc.rot_dim,
                                        pos_offset, rc.freq_base, freq_scale,
                                        rc.is_neox, true,
                                        rc.use_freq_factors ? rc.head_dim : 0,
                                        rc.use_freq_factors ? freq_buf.native_buffer() : nullptr, 0);
                env.kernels.commit_and_wait(cmd);

                const std::uint16_t* out_gpu = static_cast<const std::uint16_t*>(out_buf.contents());
                for (std::size_t i = 0; i < total; ++i) {
                    const float got = f16_to_f32(out_gpu[i]);
                    const float tol = 5e-3f + 2e-3f * std::abs(out_ref[i]);
                    CHECK(std::abs(got - out_ref[i]) <= tol);
                }
            }
        }

        // 3. SwiGLU, GeGLU, ResidualAdd
        {
            for (std::uint32_t count : {1u, 13u, 9216u}) {
                const auto a_f32 = make_random_f32(count, 7001 + count, 2.0f);
                const auto b_f32 = make_random_f32(count, 7101 + count, 2.0f);
                std::vector<std::uint16_t> a_f16(count), b_f16(count);
                std::vector<float> a_ref(count), b_ref(count);
                for (std::uint32_t i = 0; i < count; ++i) {
                    a_f16[i] = f32_to_f16(a_f32[i]);
                    b_f16[i] = f32_to_f16(b_f32[i]);
                    a_ref[i] = f16_to_f32(a_f16[i]);
                    b_ref[i] = f16_to_f32(b_f16[i]);
                }

                ZeroCopyBuffer a_buf(count * sizeof(std::uint16_t));
                ZeroCopyBuffer b_buf(count * sizeof(std::uint16_t));
                ZeroCopyBuffer out_buf(count * sizeof(std::uint16_t));
                std::memcpy(a_buf.contents(), a_f16.data(), count * sizeof(std::uint16_t));
                std::memcpy(b_buf.contents(), b_f16.data(), count * sizeof(std::uint16_t));

                // SwiGLU
                {
                    void* cmd = env.kernels.new_command_buffer();
                    env.kernels.encode_swiglu(cmd, a_buf.native_buffer(), 0,
                                              b_buf.native_buffer(), 0,
                                              out_buf.native_buffer(), 0, count, true);
                    env.kernels.commit_and_wait(cmd);

                    const std::uint16_t* out_gpu = static_cast<const std::uint16_t*>(out_buf.contents());
                    for (std::uint32_t i = 0; i < count; ++i) {
                        const float silu = a_ref[i] / (1.0f + std::exp(-a_ref[i]));
                        const float ref = silu * b_ref[i];
                        const float got = f16_to_f32(out_gpu[i]);
                        CHECK(std::abs(got - ref) <= (5e-3f + 2e-3f * std::abs(ref)));
                    }
                }

                // GeGLU
                {
                    void* cmd = env.kernels.new_command_buffer();
                    env.kernels.encode_geglu(cmd, a_buf.native_buffer(), 0,
                                             b_buf.native_buffer(), 0,
                                             out_buf.native_buffer(), 0, count, true);
                    env.kernels.commit_and_wait(cmd);

                    const std::uint16_t* out_gpu = static_cast<const std::uint16_t*>(out_buf.contents());
                    constexpr float kSqrt2OverPi = 0.7978845608f;
                    for (std::uint32_t i = 0; i < count; ++i) {
                        const float x = a_ref[i];
                        const float gelu = 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
                        const float ref = gelu * b_ref[i];
                        const float got = f16_to_f32(out_gpu[i]);
                        CHECK(std::abs(got - ref) <= (5e-3f + 2e-3f * std::abs(ref)));
                    }
                }

                // ResidualAdd (scale = 0.75f)
                {
                    const float scale = 0.75f;
                    void* cmd = env.kernels.new_command_buffer();
                    env.kernels.encode_residual_add(cmd, a_buf.native_buffer(), 0,
                                                    b_buf.native_buffer(), 0,
                                                    out_buf.native_buffer(), 0, count, scale, true);
                    env.kernels.commit_and_wait(cmd);

                    const std::uint16_t* out_gpu = static_cast<const std::uint16_t*>(out_buf.contents());
                    for (std::uint32_t i = 0; i < count; ++i) {
                        const float ref = a_ref[i] + scale * b_ref[i];
                        const float got = f16_to_f32(out_gpu[i]);
                        CHECK(std::abs(got - ref) <= (5e-3f + 2e-3f * std::abs(ref)));
                    }
                }
            }
        }
    }

    TEST_CASE("GPU top-k pre-filter returns exact top-k (<= 256) matching CPU sort up to 262K vocab") {
        TestEnv env;

        struct TopKCase {
            std::uint32_t vocab_size;
            std::uint32_t k;
            bool f16_logits;
        };
        const TopKCase cases[] = {
            {17, 1, false},
            {300, 40, false},
            {151936, 256, false},
            {262144, 256, false},
            {262144, 64, true},
        };

        for (const auto& tc : cases) {
            INFO("vocab=" << tc.vocab_size << " k=" << tc.k << " f16=" << tc.f16_logits);
            auto logits_f32 = make_random_f32(tc.vocab_size, 8000 + tc.vocab_size + tc.k, 10.0f);
            // Inject an explicit tie near the top to verify deterministic tie-breaking
            if (tc.vocab_size >= 100) {
                logits_f32[42] = 12.5f;
                logits_f32[99] = 12.5f;
            }

            std::vector<m1infer::metal::TopKCandidate> ref(tc.vocab_size);
            ZeroCopyBuffer logits_buf(tc.vocab_size * (tc.f16_logits ? sizeof(std::uint16_t) : sizeof(float)));
            if (tc.f16_logits) {
                auto* dst = static_cast<std::uint16_t*>(logits_buf.contents());
                for (std::uint32_t i = 0; i < tc.vocab_size; ++i) {
                    dst[i] = f32_to_f16(logits_f32[i]);
                    ref[i] = {f16_to_f32(dst[i]), i};
                }
            } else {
                std::memcpy(logits_buf.contents(), logits_f32.data(), tc.vocab_size * sizeof(float));
                for (std::uint32_t i = 0; i < tc.vocab_size; ++i) {
                    ref[i] = {logits_f32[i], i};
                }
            }

            std::partial_sort(ref.begin(), ref.begin() + tc.k, ref.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.logit != b.logit) return a.logit > b.logit;
                                  return a.token_id < b.token_id;
                              });

            const std::size_t scratch_sz = std::max<std::size_t>(
                DenseKernels::topk_scratch_bytes(tc.vocab_size, tc.k), 16);
            ZeroCopyBuffer scratch_buf(scratch_sz);
            ZeroCopyBuffer out_buf(tc.k * sizeof(m1infer::metal::TopKCandidate));

            void* cmd = env.kernels.new_command_buffer();
            env.kernels.encode_topk(cmd, logits_buf.native_buffer(), 0,
                                    out_buf.native_buffer(), 0,
                                    scratch_buf.native_buffer(), 0,
                                    tc.vocab_size, tc.k, tc.f16_logits);
            env.kernels.commit_and_wait(cmd);

            const auto* got = static_cast<const m1infer::metal::TopKCandidate*>(out_buf.contents());
            for (std::uint32_t i = 0; i < tc.k; ++i) {
                CHECK(got[i].token_id == ref[i].token_id);
                CHECK(got[i].logit == doctest::Approx(ref[i].logit).epsilon(1e-6));
            }
        }
    }
}

TEST_CASE("Embed lookup, deinterleave_q_gate, and sigmoid_mul ops") {
    TestEnv env;

    SUBCASE("encode_embed_lookup quantized types") {
        const std::uint32_t vocab = 16;
        const std::uint32_t dim = 256;
        for (QuantType qt : {QuantType::Q6_K, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::IQ4_XS}) {
            const auto qdata = make_random_quant(qt, vocab, dim, 901 + static_cast<int>(qt));
            const std::vector<std::uint32_t> ids = {3, 0, 15, 7};
            ZeroCopyBuffer embd_buf(qdata.bytes.size());
            ZeroCopyBuffer ids_buf(ids.size() * sizeof(std::uint32_t));
            ZeroCopyBuffer out_buf(ids.size() * dim * sizeof(std::uint16_t));
            std::memcpy(embd_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memcpy(ids_buf.contents(), ids.data(), ids.size() * sizeof(std::uint32_t));

            void* cmd = env.kernels.new_command_buffer();
            env.kernels.encode_embed_lookup(cmd, qt,
                                            embd_buf.native_buffer(), 0,
                                            ids_buf.native_buffer(), 0,
                                            out_buf.native_buffer(), 0,
                                            static_cast<std::uint32_t>(ids.size()), dim, true);
            env.kernels.commit_and_wait(cmd);

            const auto* out_f16 = static_cast<const std::uint16_t*>(out_buf.contents());
            for (std::size_t t = 0; t < ids.size(); ++t) {
                for (std::uint32_t j = 0; j < dim; ++j) {
                    const float got = f16_to_f32(out_f16[t * dim + j]);
                    const float ref = qdata.ref_f32[ids[t] * dim + j];
                    CHECK(std::abs(got - ref) <= 1e-2f + 1e-2f * std::abs(ref));
                }
            }
        }
    }

    SUBCASE("encode_deinterleave_q_gate and encode_sigmoid_mul") {
        const std::uint32_t n_tokens = 3;
        const std::uint32_t n_heads = 4;
        const std::uint32_t d_head = 64;
        const std::uint32_t total = n_tokens * n_heads * d_head;

        const auto src_f32 = make_random_f32(total * 2, 1234, 2.0f);
        std::vector<std::uint16_t> src_f16(total * 2);
        for (std::size_t i = 0; i < src_f32.size(); ++i) {
            src_f16[i] = f32_to_f16(src_f32[i]);
        }

        ZeroCopyBuffer src_buf(src_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer q_buf(total * sizeof(std::uint16_t));
        ZeroCopyBuffer gate_buf(total * sizeof(std::uint16_t));
        ZeroCopyBuffer out_buf(total * sizeof(std::uint16_t));
        std::memcpy(src_buf.contents(), src_f16.data(), src_f16.size() * sizeof(std::uint16_t));

        void* cmd = env.kernels.new_command_buffer();
        env.kernels.encode_deinterleave_q_gate(cmd,
                                               src_buf.native_buffer(), 0,
                                               q_buf.native_buffer(), 0,
                                               gate_buf.native_buffer(), 0,
                                               n_tokens, n_heads, d_head, true);
        env.kernels.encode_sigmoid_mul(cmd,
                                       q_buf.native_buffer(), 0,
                                       gate_buf.native_buffer(), 0,
                                       out_buf.native_buffer(), 0,
                                       total, true);
        env.kernels.commit_and_wait(cmd);

        const auto* q_got = static_cast<const std::uint16_t*>(q_buf.contents());
        const auto* gate_got = static_cast<const std::uint16_t*>(gate_buf.contents());
        const auto* out_got = static_cast<const std::uint16_t*>(out_buf.contents());

        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            for (std::uint32_t h = 0; h < n_heads; ++h) {
                for (std::uint32_t d = 0; d < d_head; ++d) {
                    const std::uint32_t dst_idx = (t * n_heads + h) * d_head + d;
                    const std::uint32_t q_src_idx = (t * n_heads + h) * (2 * d_head) + d;
                    const std::uint32_t g_src_idx = q_src_idx + d_head;
                    const float ref_q = f16_to_f32(src_f16[q_src_idx]);
                    const float ref_g = f16_to_f32(src_f16[g_src_idx]);
                    const float ref_out = ref_q / (1.0f + std::exp(-ref_g));
                    CHECK(f16_to_f32(q_got[dst_idx]) == doctest::Approx(ref_q).epsilon(1e-3));
                    CHECK(f16_to_f32(gate_got[dst_idx]) == doctest::Approx(ref_g).epsilon(1e-3));
                    CHECK(std::abs(f16_to_f32(out_got[dst_idx]) - ref_out) <= 5e-3f);
                }
            }
        }
    }
}
