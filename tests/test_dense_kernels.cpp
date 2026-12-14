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
#include <cstring>
#include <iostream>
#include <random>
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
#pragma pack(pop)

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
    }
    return out;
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

    TEST_CASE("GEMV decode bandwidth microbenchmark on M1 unified memory") {
        TestEnv env;
        const std::uint32_t N = 15360;
        const std::uint32_t K = 4096;
        const int iters = 30;

        for (QuantType qt : {QuantType::Q4_K, QuantType::Q8_0, QuantType::IQ4_XS}) {
            const auto qdata = make_random_quant(qt, N, K, 777 + static_cast<int>(qt));
            ZeroCopyBuffer w_buf(qdata.bytes.size());
            ZeroCopyBuffer x_buf(K * sizeof(std::uint16_t));
            ZeroCopyBuffer y_buf(static_cast<std::size_t>(iters) * N * sizeof(std::uint16_t));
            std::memcpy(w_buf.contents(), qdata.bytes.data(), qdata.bytes.size());
            std::memset(x_buf.contents(), 0, x_buf.size());
            std::memset(y_buf.contents(), 0, y_buf.size());

            // Warmup
            {
                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_gemv(cmd, qt, w_buf.native_buffer(), 0,
                                        x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                        N, K, true, true);
                env.kernels.commit_and_wait(cmd);
            }

            const auto t0 = std::chrono::steady_clock::now();
            void* cmd = env.kernels.new_command_buffer();
            for (int i = 0; i < iters; ++i) {
                env.kernels.encode_gemv(cmd, qt, w_buf.native_buffer(), 0,
                                        x_buf.native_buffer(), 0, y_buf.native_buffer(),
                                        static_cast<std::size_t>(i) * N * sizeof(std::uint16_t),
                                        N, K, true, true);
            }
            env.kernels.commit_and_wait(cmd);
            const auto t1 = std::chrono::steady_clock::now();

            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double bytes = static_cast<double>(qdata.bytes.size()) * iters;
            const double gbps = (bytes / sec) / 1e9;
            std::cout << "[GEMV BW] type=" << static_cast<int>(qt)
                      << " (" << N << "x" << K << ") -> " << gbps << " GB/s\n";
#ifdef NDEBUG
            CHECK(gbps >= 15.0);
#else
            CHECK(gbps > 0.0);
#endif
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
            QuantType::Q8_0, QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K, QuantType::IQ4_XS
        };
        const GemmShape q_shapes[] = {
            {1, 17, 256},
            {19, 65, 512},
            {64, 128, 512},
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
            };
            const RopeCase rope_cases[] = {
                {4, 16, 256, 64, true, false, 10000000.0f},  // Qwen3.5 partial M-RoPE style
                {3, 8, 128, 128, false, true, 10000.0f},     // Standard interleaved + positions_buf
                {2, 4, 256, 256, true, true, 1000000.0f},    // Gemma4 NeoX full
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

                std::vector<float> out_ref = x_f16_f32;
                const float freq_scale = 1.0f;
                for (std::uint32_t t = 0; t < rc.tokens; ++t) {
                    const float pos = static_cast<float>(positions[t]) * freq_scale;
                    for (std::uint32_t h = 0; h < rc.heads; ++h) {
                        const std::size_t base = (static_cast<std::size_t>(t) * rc.heads + h) * rc.head_dim;
                        for (std::uint32_t i = 0; i < rc.rot_dim / 2; ++i) {
                            const float theta = pos * std::pow(rc.freq_base, -2.0f * static_cast<float>(i) / static_cast<float>(rc.rot_dim));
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
                std::memcpy(x_buf.contents(), x_f16.data(), total * sizeof(std::uint16_t));
                std::memcpy(pos_buf.contents(), positions.data(), positions.size() * sizeof(std::uint32_t));

                void* cmd = env.kernels.new_command_buffer();
                env.kernels.encode_rope(cmd, x_buf.native_buffer(), 0,
                                        out_buf.native_buffer(), 0,
                                        rc.use_pos_buf ? pos_buf.native_buffer() : nullptr, 0,
                                        rc.tokens, rc.heads, rc.head_dim, rc.rot_dim,
                                        pos_offset, rc.freq_base, freq_scale,
                                        rc.is_neox, true);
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
