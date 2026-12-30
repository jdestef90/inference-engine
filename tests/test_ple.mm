#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Metal/Metal.h>

#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/ple.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

using namespace m1infer::metal;

inline std::uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_to_f32(std::uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float v = 0.0f;
    std::memcpy(&v, &wide, sizeof(v));
    return v;
}

std::vector<float> random_f32(std::size_t n, std::uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (auto& v : out) v = dist(rng);
    return out;
}

ZeroCopyBuffer make_buffer(const void* data, std::size_t bytes) {
    ZeroCopyBuffer buf(bytes);
    std::memcpy(buf.contents(), data, bytes);
    return buf;
}

template <typename T>
ZeroCopyBuffer make_buffer(const std::vector<T>& v) {
    return make_buffer(v.data(), v.size() * sizeof(T));
}

std::vector<float> read_f32(const ZeroCopyBuffer& buf, std::size_t n) {
    std::vector<float> out(n);
    std::memcpy(out.data(), buf.contents(), n * sizeof(float));
    return out;
}

std::vector<std::uint32_t> read_u32(const ZeroCopyBuffer& buf, std::size_t n) {
    std::vector<std::uint32_t> out(n);
    std::memcpy(out.data(), buf.contents(), n * sizeof(std::uint32_t));
    return out;
}

struct TestEnv {
    MetalDevice device;
    ShaderRuntime runtime;
    Ple ple;
    id<MTLCommandQueue> queue = nil;

    TestEnv()
        : device()
        , runtime(device.handle(), make_opts())
        , ple(device.handle(), runtime) {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device.handle();
        queue = [dev newCommandQueue];
    }

    ~TestEnv() = default;

    static ShaderLibraryOptions make_opts() {
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        return opts;
    }

    void run(const std::function<void(void*)>& encode) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encode((__bridge void*)cb);
        [cb commit];
        [cb waitUntilCompleted];
    }
};

PleConfig make_config(std::uint32_t n_heads = 4,
                      std::uint32_t heads_per_ngram = 2,
                      std::uint32_t ngram_size = 3,
                      std::uint32_t embd_per_head = 32,
                      std::uint32_t n_streams = 2,
                      std::uint32_t conv_kernel = 4,
                      std::uint32_t eos = 99,
                      std::uint32_t table_rows = 512) {
    PleConfig cfg;
    cfg.n_heads = n_heads;
    cfg.heads_per_ngram = heads_per_ngram;
    cfg.ngram_size = ngram_size;
    cfg.embd_per_head = embd_per_head;
    cfg.n_streams = n_streams;
    cfg.conv_kernel = conv_kernel;
    cfg.eos_token_id = eos;
    cfg.table_rows = table_rows;
    cfg.norm_eps = 1e-6f;
    return cfg;
}

// Independent scalar reference for the n-gram hash, written directly from the
// documented formula with unsigned 64-bit wrapping arithmetic.
std::uint32_t ref_row(const std::vector<std::uint32_t>& tokens,
                      std::uint64_t t,
                      std::uint32_t h,
                      std::uint32_t heads_per_ngram,
                      std::uint32_t ngram_size,
                      std::uint32_t eos,
                      const std::vector<std::uint64_t>& mult,
                      const std::vector<std::uint64_t>& offsets,
                      const std::vector<std::uint64_t>& vocab,
                      std::uint32_t table_rows) {
    const std::uint32_t order = 2u + h / heads_per_ngram;
    (void)ngram_size;
    std::uint64_t mixed = 0;
    bool cut = false;
    for (std::uint32_t j = 0; j < order; ++j) {
        std::uint32_t tok = eos;
        if (j == 0) {
            tok = tokens[t];
        } else if (!cut) {
            const long pos = static_cast<long>(t) - static_cast<long>(j);
            if (pos < 0) {
                cut = true;
            } else if (tokens[static_cast<std::size_t>(pos)] == eos) {
                cut = true;
            } else {
                tok = tokens[static_cast<std::size_t>(pos)];
            }
            if (cut) tok = eos;
        }
        mixed ^= static_cast<std::uint64_t>(tok) * mult[j];
    }
    const std::uint64_t row = mixed % vocab[h] + offsets[h];
    const std::uint64_t clamped = std::min(row, static_cast<std::uint64_t>(table_rows - 1));
    return static_cast<std::uint32_t>(clamped);
}

TEST_CASE("PleConfig derives embedding, stream and conv dimensions") {
    const PleConfig cfg = make_config(16, 8, 3, 128, 4, 4);
    CHECK(cfg.n_embd() == 2048u);
    CHECK(cfg.hc_dim() == 8192u);
    CHECK(cfg.conv_history() == 9u);
}

TEST_CASE("PLE row hashing uses per-head offsets, vocabularies and the EOS cut") {
    TestEnv env;
    const PleConfig cfg = make_config();
    const std::vector<std::uint32_t> tokens = {1, 2, 3, 4, 99, 5};
    const std::vector<std::uint64_t> mult = {3, 5, 7};
    const std::vector<std::uint64_t> offsets = {0, 100, 200, 300};
    const std::vector<std::uint64_t> vocab = {100, 150, 50, 80};

    auto tokens_buf = make_buffer(tokens);
    auto mult_buf = make_buffer(mult);
    auto offsets_buf = make_buffer(offsets);
    auto vocab_buf = make_buffer(vocab);
    ZeroCopyBuffer rows_buf(cfg.n_heads * tokens.size() * sizeof(std::uint32_t));

    env.run([&](void* cb) {
        env.ple.encode_rows(cb, tokens_buf.native_buffer(), 0,
                            mult_buf.native_buffer(), 0,
                            offsets_buf.native_buffer(), 0,
                            vocab_buf.native_buffer(), 0,
                            rows_buf.native_buffer(), 0,
                            cfg, static_cast<std::uint32_t>(tokens.size()));
    });

    const auto rows = read_u32(rows_buf, cfg.n_heads * tokens.size());
    for (std::uint32_t h = 0; h < cfg.n_heads; ++h) {
        for (std::uint32_t t = 0; t < tokens.size(); ++t) {
            CAPTURE(h);
            CAPTURE(t);
            CHECK(rows[h * tokens.size() + t] ==
                  ref_row(tokens, t, h, cfg.heads_per_ngram, cfg.ngram_size,
                          cfg.eos_token_id, mult, offsets, vocab, cfg.table_rows));
        }
    }

    // Hand-worked literals (XOR mixing, not addition).
    CHECK(rows[0 * 6 + 0] == 92u);   // 1*3 ^ 99*5 = 492 -> 492 % 100
    CHECK(rows[0 * 6 + 1] == 3u);    // 2*3 ^ 1*5 = 3
    CHECK(rows[2 * 6 + 0] == 207u);  // 1*3 ^ 99*5 ^ 99*7 = 857 -> 857 % 50 + 200
    CHECK(rows[0 * 6 + 4] == 17u);   // 99*3 ^ 4*5 = 317 -> 317 % 100
    CHECK(rows[0 * 6 + 5] == 80u);   // 5*3 ^ 99*5 = 480 -> 480 % 100
}

TEST_CASE("PLE row hashing wraps in unsigned 64-bit and clamps to the table") {
    TestEnv env;
    PleConfig cfg = make_config(2, 2, 2, 32, 1, 4, 99, 7);
    const std::vector<std::uint32_t> tokens = {123456, 7, 9};
    const std::vector<std::uint64_t> mult = {0xFFFFFFFFFFFFFFFFull,
                                             0x8000000000000000ull};
    const std::vector<std::uint64_t> offsets = {5, 6};
    const std::vector<std::uint64_t> vocab = {1000, 1000};

    auto tokens_buf = make_buffer(tokens);
    auto mult_buf = make_buffer(mult);
    auto offsets_buf = make_buffer(offsets);
    auto vocab_buf = make_buffer(vocab);
    ZeroCopyBuffer rows_buf(cfg.n_heads * tokens.size() * sizeof(std::uint32_t));

    env.run([&](void* cb) {
        env.ple.encode_rows(cb, tokens_buf.native_buffer(), 0,
                            mult_buf.native_buffer(), 0,
                            offsets_buf.native_buffer(), 0,
                            vocab_buf.native_buffer(), 0,
                            rows_buf.native_buffer(), 0,
                            cfg, static_cast<std::uint32_t>(tokens.size()));
    });

    const auto rows = read_u32(rows_buf, cfg.n_heads * tokens.size());
    for (std::uint32_t h = 0; h < cfg.n_heads; ++h) {
        for (std::uint32_t t = 0; t < tokens.size(); ++t) {
            const auto expected = ref_row(tokens, t, h, cfg.heads_per_ngram,
                                          cfg.ngram_size, cfg.eos_token_id, mult,
                                          offsets, vocab, cfg.table_rows);
            CHECK(rows[h * tokens.size() + t] == expected);
            CHECK(rows[h * tokens.size() + t] < cfg.table_rows);
        }
    }
    // Offsets beyond the tiny table are clamped, never gathered out of bounds.
    CHECK(rows[1 * tokens.size() + 0] == 6u);
}

TEST_CASE("PLE gather reads the hashed rows into head-major embedding order") {
    TestEnv env;
    const PleConfig cfg = make_config(4, 2, 3, 32, 1, 4, 99, 16);
    const std::uint32_t n_tokens = 3;
    const std::uint32_t n_embd = cfg.n_embd();
    const auto table = random_f32(static_cast<std::size_t>(cfg.table_rows) * cfg.embd_per_head,
                                 7, 2.0f);
    const std::vector<std::uint32_t> rows = {
        3, 0, 15, // head 0
        9, 9, 1,  // head 1
        15, 2, 8, // head 2
        0, 14, 5, // head 3
    };

    auto table_buf = make_buffer(table);
    auto rows_buf = make_buffer(rows);
    ZeroCopyBuffer out_buf(static_cast<std::size_t>(n_embd) * n_tokens * sizeof(float));

    env.run([&](void* cb) {
        env.ple.encode_gather(cb, PleTableType::F32,
                              table_buf.native_buffer(), 0,
                              rows_buf.native_buffer(), 0,
                              out_buf.native_buffer(), 0, cfg, n_tokens);
    });

    const auto out = read_f32(out_buf, static_cast<std::size_t>(n_embd) * n_tokens);
    for (std::uint32_t h = 0; h < cfg.n_heads; ++h) {
        for (std::uint32_t e = 0; e < cfg.embd_per_head; ++e) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                const std::uint32_t d = h * cfg.embd_per_head + e;
                CHECK(out[d * n_tokens + t] ==
                      table[static_cast<std::size_t>(rows[h * n_tokens + t]) *
                                cfg.embd_per_head + e]);
            }
        }
    }
}

TEST_CASE("PLE gather dequantizes F16 and IQ4_NL table rows") {
    TestEnv env;
    const PleConfig cfg = make_config(1, 1, 2, 32, 1, 4, 99, 4);
    const std::uint32_t n_tokens = 2;
    const std::vector<std::uint32_t> rows = {2, 0};

    // F16 table.
    {
        const auto table = random_f32(static_cast<std::size_t>(cfg.table_rows) * 32, 11, 1.5f);
        std::vector<std::uint16_t> table_f16(table.size());
        for (std::size_t i = 0; i < table.size(); ++i) table_f16[i] = f32_to_f16(table[i]);
        auto table_buf = make_buffer(table_f16);
        auto rows_buf = make_buffer(rows);
        ZeroCopyBuffer out_buf(32 * n_tokens * sizeof(float));
        env.run([&](void* cb) {
            env.ple.encode_gather(cb, PleTableType::F16,
                                  table_buf.native_buffer(), 0,
                                  rows_buf.native_buffer(), 0,
                                  out_buf.native_buffer(), 0, cfg, n_tokens);
        });
        const auto out = read_f32(out_buf, 32 * n_tokens);
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            for (std::uint32_t e = 0; e < 32; ++e) {
                CHECK(out[e * n_tokens + t] ==
                      f16_to_f32(table_f16[static_cast<std::size_t>(rows[t]) * 32 + e]));
            }
        }
    }

    // IQ4_NL table: one 32-value block per row (18 bytes).
    {
        struct Block {
            std::uint16_t d;
            std::uint8_t qs[16];
        };
        static constexpr std::int8_t kValues[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113,
        };
        std::vector<Block> blocks(cfg.table_rows);
        std::mt19937 rng(13);
        for (auto& b : blocks) {
            b.d = f32_to_f16(0.25f);
            for (auto& q : b.qs) q = static_cast<std::uint8_t>(rng() & 0xFFu);
        }
        auto table_buf = make_buffer(blocks);
        auto rows_buf = make_buffer(rows);
        ZeroCopyBuffer out_buf(32 * n_tokens * sizeof(float));
        env.run([&](void* cb) {
            env.ple.encode_gather(cb, PleTableType::IQ4_NL,
                                  table_buf.native_buffer(), 0,
                                  rows_buf.native_buffer(), 0,
                                  out_buf.native_buffer(), 0, cfg, n_tokens);
        });
        const auto out = read_f32(out_buf, 32 * n_tokens);
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            const Block& b = blocks[rows[t]];
            for (std::uint32_t e = 0; e < 32; ++e) {
                const std::uint32_t q =
                    (e < 16) ? (b.qs[e] & 0x0Fu) : (b.qs[e - 16] >> 4);
                CHECK(out[e * n_tokens + t] ==
                      doctest::Approx(f16_to_f32(b.d) * static_cast<float>(kValues[q])));
            }
        }
    }
}

TEST_CASE("PLE matvec matches a scalar reference for F32, F16 and BF16 weights") {
    TestEnv env;
    const std::uint32_t n_in = 40;
    const std::uint32_t n_out = 5;
    const std::uint32_t n_tokens = 3;
    const auto x = random_f32(static_cast<std::size_t>(n_in) * n_tokens, 21);
    const auto w = random_f32(static_cast<std::size_t>(n_out) * n_in, 22);
    auto x_buf = make_buffer(x);
    ZeroCopyBuffer y_buf(static_cast<std::size_t>(n_out) * n_tokens * sizeof(float));

    auto reference = [&](const std::vector<float>& w_eff) {
        std::vector<float> y(static_cast<std::size_t>(n_out) * n_tokens, 0.0f);
        for (std::uint32_t o = 0; o < n_out; ++o) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                float acc = 0.0f;
                for (std::uint32_t i = 0; i < n_in; ++i) {
                    acc += w_eff[static_cast<std::size_t>(o) * n_in + i] *
                           x[static_cast<std::size_t>(i) * n_tokens + t];
                }
                y[static_cast<std::size_t>(o) * n_tokens + t] = acc;
            }
        }
        return y;
    };

    SUBCASE("F32") {
        auto w_buf = make_buffer(w);
        env.run([&](void* cb) {
            env.ple.encode_matvec(cb, PleWeightType::F32, w_buf.native_buffer(), 0,
                                  x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                  n_in, n_out, n_tokens);
        });
        const auto got = read_f32(y_buf, static_cast<std::size_t>(n_out) * n_tokens);
        const auto want = reference(w);
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-6));
        }
    }

    SUBCASE("F16") {
        std::vector<std::uint16_t> w_f16(w.size());
        std::vector<float> w_eff(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {
            w_f16[i] = f32_to_f16(w[i]);
            w_eff[i] = f16_to_f32(w_f16[i]);
        }
        auto w_buf = make_buffer(w_f16);
        env.run([&](void* cb) {
            env.ple.encode_matvec(cb, PleWeightType::F16, w_buf.native_buffer(), 0,
                                  x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                  n_in, n_out, n_tokens);
        });
        const auto got = read_f32(y_buf, static_cast<std::size_t>(n_out) * n_tokens);
        const auto want = reference(w_eff);
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-5));
        }
    }

    SUBCASE("BF16") {
        std::vector<std::uint16_t> w_bf(w.size());
        std::vector<float> w_eff(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {
            w_bf[i] = f32_to_bf16_bits(w[i]);
            w_eff[i] = bf16_bits_to_f32(w_bf[i]);
        }
        auto w_buf = make_buffer(w_bf);
        env.run([&](void* cb) {
            env.ple.encode_matvec(cb, PleWeightType::BF16, w_buf.native_buffer(), 0,
                                  x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                  n_in, n_out, n_tokens);
        });
        const auto got = read_f32(y_buf, static_cast<std::size_t>(n_out) * n_tokens);
        const auto want = reference(w_eff);
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-4));
        }
    }
}

TEST_CASE("PLE tiled GEMM matches scalar reference across tile boundaries and weight types") {
    TestEnv env;
    REQUIRE_NOTHROW(env.runtime.compute_pipeline("ple_gemm"));

    struct Shape {
        std::uint32_t n_in;
        std::uint32_t n_out;
        std::uint32_t n_tokens;
    };
    const std::vector<Shape> shapes = {
        {1, 1, 2},      // minimal M > 1
        {40, 5, 3},     // small non-multiple
        {64, 64, 64},   // exact tile multiple (kPleBatchTokens)
        {133, 131, 67}, // non-multiple across all 3 tile axes (BM=64, BN=64, BK=32)
    };

    auto reference = [](const std::vector<float>& w_eff, const std::vector<float>& x,
                        std::uint32_t n_in, std::uint32_t n_out, std::uint32_t n_tokens) {
        std::vector<float> y(static_cast<std::size_t>(n_out) * n_tokens, 0.0f);
        for (std::uint32_t o = 0; o < n_out; ++o) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                float acc = 0.0f;
                for (std::uint32_t i = 0; i < n_in; ++i) {
                    acc += w_eff[static_cast<std::size_t>(o) * n_in + i] *
                           x[static_cast<std::size_t>(i) * n_tokens + t];
                }
                y[static_cast<std::size_t>(o) * n_tokens + t] = acc;
            }
        }
        return y;
    };

    for (const Shape& s : shapes) {
        CAPTURE(s.n_in);
        CAPTURE(s.n_out);
        CAPTURE(s.n_tokens);
        const auto x = random_f32(static_cast<std::size_t>(s.n_in) * s.n_tokens,
                                  100u + s.n_in + s.n_tokens, 0.5f);
        const auto w = random_f32(static_cast<std::size_t>(s.n_out) * s.n_in,
                                  200u + s.n_out + s.n_in, 0.5f);
        auto x_buf = make_buffer(x);
        ZeroCopyBuffer y_buf(static_cast<std::size_t>(s.n_out) * s.n_tokens * sizeof(float));

        // F32
        {
            auto w_buf = make_buffer(w);
            env.run([&](void* cb) {
                env.ple.encode_matvec(cb, PleWeightType::F32, w_buf.native_buffer(), 0,
                                      x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                      s.n_in, s.n_out, s.n_tokens);
            });
            const auto got = read_f32(y_buf, static_cast<std::size_t>(s.n_out) * s.n_tokens);
            const auto want = reference(w, x, s.n_in, s.n_out, s.n_tokens);
            for (std::size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-5));
            }
        }

        // F16
        {
            std::vector<std::uint16_t> w_f16(w.size());
            std::vector<float> w_eff(w.size());
            for (std::size_t i = 0; i < w.size(); ++i) {
                w_f16[i] = f32_to_f16(w[i]);
                w_eff[i] = f16_to_f32(w_f16[i]);
            }
            auto w_buf = make_buffer(w_f16);
            env.run([&](void* cb) {
                env.ple.encode_matvec(cb, PleWeightType::F16, w_buf.native_buffer(), 0,
                                      x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                      s.n_in, s.n_out, s.n_tokens);
            });
            const auto got = read_f32(y_buf, static_cast<std::size_t>(s.n_out) * s.n_tokens);
            const auto want = reference(w_eff, x, s.n_in, s.n_out, s.n_tokens);
            for (std::size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-5));
            }
        }

        // BF16
        {
            std::vector<std::uint16_t> w_bf(w.size());
            std::vector<float> w_eff(w.size());
            for (std::size_t i = 0; i < w.size(); ++i) {
                w_bf[i] = f32_to_bf16_bits(w[i]);
                w_eff[i] = bf16_bits_to_f32(w_bf[i]);
            }
            auto w_buf = make_buffer(w_bf);
            env.run([&](void* cb) {
                env.ple.encode_matvec(cb, PleWeightType::BF16, w_buf.native_buffer(), 0,
                                      x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                                      s.n_in, s.n_out, s.n_tokens);
            });
            const auto got = read_f32(y_buf, static_cast<std::size_t>(s.n_out) * s.n_tokens);
            const auto want = reference(w_eff, x, s.n_in, s.n_out, s.n_tokens);
            for (std::size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-4));
            }
        }
    }
}

TEST_CASE("PLE gate matches a per-stream RMSNorm dot reference") {
    TestEnv env;
    const PleConfig cfg = make_config(2, 2, 2, 32, 2, 4, 99, 8);
    const std::uint32_t n_tokens = 2;
    const std::uint32_t n_embd = cfg.n_embd();
    const std::uint32_t hc = cfg.hc_dim();
    const auto key = random_f32(static_cast<std::size_t>(hc) * n_tokens, 31);
    const auto hidden = random_f32(static_cast<std::size_t>(hc) * n_tokens, 32);
    const auto norm_key = random_f32(hc, 33, 0.5f);
    const auto norm_query = random_f32(hc, 34, 0.5f);

    auto key_buf = make_buffer(key);
    auto hidden_buf = make_buffer(hidden);
    auto nk_buf = make_buffer(norm_key);
    auto nq_buf = make_buffer(norm_query);
    ZeroCopyBuffer gate_buf(static_cast<std::size_t>(cfg.n_streams) * n_tokens * sizeof(float));

    env.run([&](void* cb) {
        env.ple.encode_gate(cb, key_buf.native_buffer(), 0, hidden_buf.native_buffer(), 0,
                            nk_buf.native_buffer(), 0, nq_buf.native_buffer(), 0,
                            gate_buf.native_buffer(), 0, cfg, n_tokens);
    });

    const auto gate = read_f32(gate_buf, static_cast<std::size_t>(cfg.n_streams) * n_tokens);
    for (std::uint32_t s = 0; s < cfg.n_streams; ++s) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            float sk = 0.0f, sq = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float k = key[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t];
                const float q = hidden[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t];
                sk += k * k;
                sq += q * q;
            }
            const float invk = 1.0f / std::sqrt(sk / n_embd + cfg.norm_eps);
            const float invq = 1.0f / std::sqrt(sq / n_embd + cfg.norm_eps);
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float k = key[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t] *
                                invk * norm_key[s * n_embd + d];
                const float q = hidden[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t] *
                                invq * norm_query[s * n_embd + d];
                dot += k * q;
            }
            const float sval = dot / std::sqrt(static_cast<float>(n_embd));
            const float mag = std::sqrt(std::max(std::abs(sval), 1e-6f));
            const float sign = sval < 0.0f ? -1.0f : 1.0f;
            const float want = 1.0f / (1.0f + std::exp(-sign * mag));
            CHECK(gate[s * n_tokens + t] == doctest::Approx(want).epsilon(1e-5));
        }
    }
}

TEST_CASE("PLE gated value broadcast and per-stream norm match the reference") {
    TestEnv env;
    const PleConfig cfg = make_config(2, 2, 2, 32, 2, 4, 99, 8);
    const std::uint32_t n_tokens = 2;
    const std::uint32_t n_embd = cfg.n_embd();
    const std::uint32_t hc = cfg.hc_dim();
    const auto value = random_f32(static_cast<std::size_t>(n_embd) * n_tokens, 41);
    const auto gate = random_f32(cfg.n_streams * n_tokens, 42);
    const auto norm_conv = random_f32(hc, 43, 0.5f);

    auto value_buf = make_buffer(value);
    auto gate_buf = make_buffer(gate);
    auto nc_buf = make_buffer(norm_conv);
    ZeroCopyBuffer gated_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));
    ZeroCopyBuffer conv_in_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));

    env.run([&](void* cb) {
        env.ple.encode_gated_norm(cb, value_buf.native_buffer(), 0, gate_buf.native_buffer(), 0,
                                  nc_buf.native_buffer(), 0, gated_buf.native_buffer(), 0,
                                  conv_in_buf.native_buffer(), 0, cfg, n_tokens);
    });

    const auto gated = read_f32(gated_buf, static_cast<std::size_t>(hc) * n_tokens);
    const auto conv_in = read_f32(conv_in_buf, static_cast<std::size_t>(hc) * n_tokens);
    for (std::uint32_t s = 0; s < cfg.n_streams; ++s) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            float ss = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float gv = value[static_cast<std::size_t>(d) * n_tokens + t] *
                                 gate[s * n_tokens + t];
                // Token-major: [token][stream][channel], so the conv and the
                // residual add consume the same layout as the stream buffer.
                const std::size_t idx = static_cast<std::size_t>(t) * hc + s * n_embd + d;
                CHECK(gated[idx] == doctest::Approx(gv));
                ss += gv * gv;
            }
            const float inv = 1.0f / std::sqrt(ss / n_embd + cfg.norm_eps);
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const std::size_t idx = static_cast<std::size_t>(t) * hc + s * n_embd + d;
                CHECK(conv_in[idx] ==
                      doctest::Approx(gated[idx] * inv * norm_conv[s * n_embd + d]).epsilon(1e-5));
            }
        }
    }
}

TEST_CASE("PLE dilated causal conv1d carries history across chunks for F16 and F32 weights") {
    TestEnv env;
    const PleConfig cfg = make_config(1, 1, 3, 32, 1, 4, 99, 4);
    const std::uint32_t hc = cfg.hc_dim();
    const std::uint32_t total_tokens = 5;
    const auto full = random_f32(static_cast<std::size_t>(hc) * total_tokens, 51);

    std::vector<float> w_exact(static_cast<std::size_t>(cfg.conv_kernel) * hc);
    for (std::size_t i = 0; i < w_exact.size(); ++i) {
        w_exact[i] = 0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);
    }
    std::vector<std::uint16_t> w_f16(w_exact.size());
    std::vector<float> w_rounded(w_exact.size());
    for (std::size_t i = 0; i < w_exact.size(); ++i) {
        w_f16[i] = f32_to_f16(w_exact[i]);
        w_rounded[i] = f16_to_f32(w_f16[i]);
    }

    auto reference = [&](const std::vector<float>& w, const std::vector<float>& x,
                         std::uint32_t n_tokens, const std::vector<float>& history) {
        std::vector<float> y(static_cast<std::size_t>(hc) * n_tokens);
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            for (std::uint32_t c = 0; c < hc; ++c) {
                float acc = 0.0f;
                for (std::uint32_t k = 0; k < cfg.conv_kernel; ++k) {
                    const int back = static_cast<int>((cfg.conv_kernel - 1 - k) * cfg.ngram_size);
                    const int pos = static_cast<int>(t) - back;
                    float v = 0.0f;
                    if (pos < 0) {
                        const int hi = static_cast<int>(history.size() / hc) + pos;
                        if (hi >= 0) v = history[static_cast<std::size_t>(hi) * hc + c];
                    } else {
                        v = x[static_cast<std::size_t>(pos) * hc + c];
                    }
                    acc += w[k * hc + c] * v;
                }
                y[static_cast<std::size_t>(t) * hc + c] = acc / (1.0f + std::exp(-acc));
            }
        }
        return y;
    };

    auto run_all = [&](PleWeightType type, const ZeroCopyBuffer& w_buf,
                       const std::vector<float>& w_ref) {
        // Single shot over all tokens with an empty history.
        {
            PleConvState state(cfg);
            auto x_buf = make_buffer(full);
            ZeroCopyBuffer y_buf(static_cast<std::size_t>(hc) * total_tokens * sizeof(float));
            env.run([&](void* cb) {
                env.ple.encode_conv1d(cb, x_buf.native_buffer(), 0, type, w_buf.native_buffer(), 0,
                                      state, y_buf.native_buffer(), 0, cfg, total_tokens);
            });
            const auto got = read_f32(y_buf, static_cast<std::size_t>(hc) * total_tokens);
            const auto want = reference(w_ref, full, total_tokens, {});
            for (std::size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-5));
            }
        }

        // Chunked: 2 + 3 tokens with a persistent history.
        {
            PleConvState state(cfg);
            std::vector<float> history(cfg.conv_history() * hc, 0.0f);
            std::vector<float> all;
            for (const std::uint32_t chunk : {2u, 3u}) {
                const std::vector<float> x(full.begin() + static_cast<long>(all.size()),
                                          full.begin() + static_cast<long>(all.size() + chunk * hc));
                auto x_buf = make_buffer(x);
                ZeroCopyBuffer y_buf(static_cast<std::size_t>(hc) * chunk * sizeof(float));
                env.run([&](void* cb) {
                    env.ple.encode_conv1d(cb, x_buf.native_buffer(), 0, type,
                                          w_buf.native_buffer(), 0, state, y_buf.native_buffer(), 0,
                                          cfg, chunk);
                });
                const auto want = reference(w_ref, x, chunk, history);
                const auto got = read_f32(y_buf, static_cast<std::size_t>(hc) * chunk);
                for (std::size_t i = 0; i < got.size(); ++i) {
                    CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-5));
                }
                all.insert(all.end(), x.begin(), x.end());
                // Advance the independent reference history.
                std::vector<float> combined = history;
                combined.insert(combined.end(), x.begin(), x.end());
                const std::size_t keep = static_cast<std::size_t>(cfg.conv_history()) * hc;
                history.assign(combined.end() - static_cast<long>(keep), combined.end());
            }
        }
    };

    run_all(PleWeightType::F16, make_buffer(w_f16), w_rounded);
    run_all(PleWeightType::F32, make_buffer(w_exact), w_exact);
}

TEST_CASE("PLE residual add accumulates gated value and conv output") {
    TestEnv env;
    const std::uint32_t count = 37;
    auto x = random_f32(count, 61);
    const auto gated = random_f32(count, 62);
    const auto conv = random_f32(count, 63);
    const auto x_orig = x;
    auto x_buf = make_buffer(x);
    auto gated_buf = make_buffer(gated);
    auto conv_buf = make_buffer(conv);
    env.run([&](void* cb) {
        env.ple.encode_residual_add(cb, x_buf.native_buffer(), 0, gated_buf.native_buffer(), 0,
                                    conv_buf.native_buffer(), 0, count);
    });
    x = read_f32(x_buf, count);
    for (std::uint32_t i = 0; i < count; ++i) {
        CHECK(x[i] == doctest::Approx(x_orig[i] + gated[i] + conv[i]));
    }
}

TEST_CASE("PLE full sublayer path matches a CPU reference") {
    TestEnv env;
    const PleConfig cfg = make_config(4, 2, 3, 32, 2, 4, 99, 64);
    const std::uint32_t n_tokens = 3;
    const std::uint32_t n_embd = cfg.n_embd();
    const std::uint32_t hc = cfg.hc_dim();

    const std::vector<std::uint32_t> tokens = {5, 7, 99};
    const std::vector<std::uint64_t> mult = {11, 13, 17};
    const std::vector<std::uint64_t> offsets = {0, 10, 20, 30};
    const std::vector<std::uint64_t> vocab = {10, 20, 30, 34};

    const auto table = random_f32(static_cast<std::size_t>(cfg.table_rows) * cfg.embd_per_head,
                                 71, 1.0f);
    const auto key_w = random_f32(static_cast<std::size_t>(hc) * n_embd, 72, 0.2f);
    const auto value_w = random_f32(static_cast<std::size_t>(n_embd) * n_embd, 73, 0.2f);
    const auto norm_key = random_f32(hc, 74, 0.5f);
    const auto norm_query = random_f32(hc, 75, 0.5f);
    const auto norm_conv = random_f32(hc, 76, 0.5f);
    std::vector<std::uint16_t> conv_w_f16(static_cast<std::size_t>(cfg.conv_kernel) * hc);
    std::vector<float> conv_w(conv_w_f16.size());
    for (std::size_t i = 0; i < conv_w.size(); ++i) {
        conv_w[i] = 0.05f * static_cast<float>(static_cast<int>(i % 5) - 2);
        conv_w_f16[i] = f32_to_f16(conv_w[i]);
        conv_w[i] = f16_to_f32(conv_w_f16[i]);
    }
    const auto x0 = random_f32(static_cast<std::size_t>(hc) * n_tokens, 77);

    auto tokens_buf = make_buffer(tokens);
    auto mult_buf = make_buffer(mult);
    auto offsets_buf = make_buffer(offsets);
    auto vocab_buf = make_buffer(vocab);
    auto table_buf = make_buffer(table);
    auto key_w_buf = make_buffer(key_w);
    auto value_w_buf = make_buffer(value_w);
    auto norm_key_buf = make_buffer(norm_key);
    auto norm_query_buf = make_buffer(norm_query);
    auto norm_conv_buf = make_buffer(norm_conv);
    auto conv_w_buf = make_buffer(conv_w_f16);
    auto x_buf = make_buffer(x0);

    ZeroCopyBuffer rows_buf(cfg.n_heads * n_tokens * sizeof(std::uint32_t));
    ZeroCopyBuffer embd_buf(static_cast<std::size_t>(n_embd) * n_tokens * sizeof(float));
    ZeroCopyBuffer key_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));
    ZeroCopyBuffer value_buf(static_cast<std::size_t>(n_embd) * n_tokens * sizeof(float));
    ZeroCopyBuffer gate_buf(static_cast<std::size_t>(cfg.n_streams) * n_tokens * sizeof(float));
    ZeroCopyBuffer gated_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));
    ZeroCopyBuffer conv_in_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));
    ZeroCopyBuffer conv_buf(static_cast<std::size_t>(hc) * n_tokens * sizeof(float));
    PleConvState state(cfg);

    void* cb = env.ple.new_command_buffer();
    env.ple.encode_rows(cb, tokens_buf.native_buffer(), 0, mult_buf.native_buffer(), 0,
                        offsets_buf.native_buffer(), 0, vocab_buf.native_buffer(), 0,
                        rows_buf.native_buffer(), 0, cfg, n_tokens);
    env.ple.encode_gather(cb, PleTableType::F32, table_buf.native_buffer(), 0,
                          rows_buf.native_buffer(), 0, embd_buf.native_buffer(), 0,
                          cfg, n_tokens);
    env.ple.encode_matvec(cb, PleWeightType::F32, key_w_buf.native_buffer(), 0,
                          embd_buf.native_buffer(), 0, key_buf.native_buffer(), 0,
                          n_embd, hc, n_tokens);
    env.ple.encode_matvec(cb, PleWeightType::F32, value_w_buf.native_buffer(), 0,
                          embd_buf.native_buffer(), 0, value_buf.native_buffer(), 0,
                          n_embd, n_embd, n_tokens);
    env.ple.encode_gate(cb, key_buf.native_buffer(), 0, x_buf.native_buffer(), 0,
                        norm_key_buf.native_buffer(), 0, norm_query_buf.native_buffer(), 0,
                        gate_buf.native_buffer(), 0, cfg, n_tokens);
    env.ple.encode_gated_norm(cb, value_buf.native_buffer(), 0, gate_buf.native_buffer(), 0,
                              norm_conv_buf.native_buffer(), 0, gated_buf.native_buffer(), 0,
                              conv_in_buf.native_buffer(), 0, cfg, n_tokens);
    env.ple.encode_conv1d(cb, conv_in_buf.native_buffer(), 0, PleWeightType::F16,
                          conv_w_buf.native_buffer(), 0, state, conv_buf.native_buffer(), 0,
                          cfg, n_tokens);
    env.ple.encode_residual_add(cb, x_buf.native_buffer(), 0, gated_buf.native_buffer(), 0,
                                conv_buf.native_buffer(), 0, hc * n_tokens);
    env.ple.commit_and_wait(cb);

    // ---- Independent CPU reference of the whole sublayer ----
    std::vector<std::uint32_t> ref_rows(cfg.n_heads * n_tokens);
    for (std::uint32_t h = 0; h < cfg.n_heads; ++h) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            ref_rows[h * n_tokens + t] =
                ref_row(tokens, t, h, cfg.heads_per_ngram, cfg.ngram_size,
                        cfg.eos_token_id, mult, offsets, vocab, cfg.table_rows);
        }
    }
    std::vector<float> ref_embd(static_cast<std::size_t>(n_embd) * n_tokens, 0.0f);
    for (std::uint32_t h = 0; h < cfg.n_heads; ++h) {
        for (std::uint32_t e = 0; e < cfg.embd_per_head; ++e) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                ref_embd[static_cast<std::size_t>(h * cfg.embd_per_head + e) * n_tokens + t] =
                    table[static_cast<std::size_t>(ref_rows[h * n_tokens + t]) *
                              cfg.embd_per_head + e];
            }
        }
    }
    auto ref_matvec = [&](const std::vector<float>& w, const std::vector<float>& x,
                         std::uint32_t n_in, std::uint32_t n_out) {
        std::vector<float> y(static_cast<std::size_t>(n_out) * n_tokens, 0.0f);
        for (std::uint32_t o = 0; o < n_out; ++o) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                float acc = 0.0f;
                for (std::uint32_t i = 0; i < n_in; ++i) {
                    acc += w[static_cast<std::size_t>(o) * n_in + i] *
                           x[static_cast<std::size_t>(i) * n_tokens + t];
                }
                y[static_cast<std::size_t>(o) * n_tokens + t] = acc;
            }
        }
        return y;
    };
    const auto ref_key = ref_matvec(key_w, ref_embd, n_embd, hc);
    const auto ref_value = ref_matvec(value_w, ref_embd, n_embd, n_embd);

    std::vector<float> ref_gate(static_cast<std::size_t>(cfg.n_streams) * n_tokens);
    for (std::uint32_t s = 0; s < cfg.n_streams; ++s) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            float sk = 0.0f, sq = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float k = ref_key[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t];
                const float q = x0[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t];
                sk += k * k;
                sq += q * q;
            }
            const float invk = 1.0f / std::sqrt(sk / n_embd + cfg.norm_eps);
            const float invq = 1.0f / std::sqrt(sq / n_embd + cfg.norm_eps);
            float dot = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float k = ref_key[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t] *
                                invk * norm_key[s * n_embd + d];
                const float q = x0[static_cast<std::size_t>(s * n_embd + d) * n_tokens + t] *
                                invq * norm_query[s * n_embd + d];
                dot += k * q;
            }
            const float sval = dot / std::sqrt(static_cast<float>(n_embd));
            const float mag = std::sqrt(std::max(std::abs(sval), 1e-6f));
            const float sign = sval < 0.0f ? -1.0f : 1.0f;
            ref_gate[s * n_tokens + t] = 1.0f / (1.0f + std::exp(-sign * mag));
        }
    }

    std::vector<float> ref_gated(static_cast<std::size_t>(hc) * n_tokens);
    std::vector<float> ref_conv_in(static_cast<std::size_t>(hc) * n_tokens);
    for (std::uint32_t s = 0; s < cfg.n_streams; ++s) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            float ss = 0.0f;
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const float gv = ref_value[static_cast<std::size_t>(d) * n_tokens + t] *
                                 ref_gate[s * n_tokens + t];
                const std::size_t idx = static_cast<std::size_t>(t) * hc + s * n_embd + d;
                ref_gated[idx] = gv;
                ss += gv * gv;
            }
            const float inv = 1.0f / std::sqrt(ss / n_embd + cfg.norm_eps);
            for (std::uint32_t d = 0; d < n_embd; ++d) {
                const std::size_t idx = static_cast<std::size_t>(t) * hc + s * n_embd + d;
                ref_conv_in[idx] = ref_gated[idx] * inv * norm_conv[s * n_embd + d];
            }
        }
    }

    std::vector<float> ref_x = x0;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        for (std::uint32_t c = 0; c < hc; ++c) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < cfg.conv_kernel; ++k) {
                const int back = static_cast<int>((cfg.conv_kernel - 1 - k) * cfg.ngram_size);
                const int pos = static_cast<int>(t) - back;
                if (pos >= 0) {
                    acc += conv_w[k * hc + c] *
                           ref_conv_in[static_cast<std::size_t>(pos) * hc + c];
                }
            }
            const float conv = acc / (1.0f + std::exp(-acc));
            ref_x[static_cast<std::size_t>(t) * hc + c] +=
                ref_gated[static_cast<std::size_t>(t) * hc + c] + conv;
        }
    }

    const auto got = read_f32(x_buf, static_cast<std::size_t>(hc) * n_tokens);
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(got[i] == doctest::Approx(ref_x[i]).epsilon(1e-5));
    }
}

TEST_CASE("PLE batched sublayer matches the host reference across chunk boundaries") {
    TestEnv env;
    // Stream width (32) differs from the embedding width (64), the general
    // case the Qwen4 runner relies on.
    PleConfig cfg = make_config(2, 2, 3, 32, 2, 4, 99, 16);
    cfg.stream_dim = 32;
    const std::uint32_t hc = cfg.n_streams;
    const std::uint32_t sw = cfg.stream_width();
    const std::uint32_t hc_dim = cfg.hc_dim();
    const std::uint32_t ple_dim = cfg.n_embd();
    const std::uint32_t total_tokens = 5;
    const float eps = cfg.norm_eps;

    const auto key_w = random_f32(static_cast<std::size_t>(hc_dim) * ple_dim, 81, 0.2f);
    const auto value_w = random_f32(static_cast<std::size_t>(sw) * ple_dim, 82, 0.2f);
    const auto norm_key = random_f32(hc_dim, 83, 0.5f);
    const auto norm_query = random_f32(hc_dim, 84, 0.5f);
    const auto norm_conv = random_f32(hc_dim, 85, 0.5f);
    const auto conv_w = random_f32(static_cast<std::size_t>(cfg.conv_kernel) * hc_dim, 86, 0.2f);
    const auto emb = random_f32(static_cast<std::size_t>(ple_dim) * total_tokens, 87);
    const auto streams0 = random_f32(static_cast<std::size_t>(hc_dim) * total_tokens, 88);

    auto key_w_buf = make_buffer(key_w);
    auto value_w_buf = make_buffer(value_w);
    auto norm_key_buf = make_buffer(norm_key);
    auto norm_query_buf = make_buffer(norm_query);
    auto norm_conv_buf = make_buffer(norm_conv);
    auto conv_w_buf = make_buffer(conv_w);

    // Independent host reference of one chunk, mirroring the runner's math.
    auto reference = [&](std::uint32_t t0, std::uint32_t b, std::vector<float>& streams,
                         std::vector<float>& history) {
        auto matvec = [](const std::vector<float>& w, std::uint32_t rows,
                         std::uint32_t cols, const std::vector<float>& x) {
            std::vector<float> y(rows, 0.0f);
            for (std::uint32_t o = 0; o < rows; ++o) {
                double acc = 0.0;
                for (std::uint32_t i = 0; i < cols; ++i) {
                    acc += static_cast<double>(w[static_cast<std::size_t>(o) * cols + i]) *
                           static_cast<double>(x[i]);
                }
                y[o] = static_cast<float>(acc);
            }
            return y;
        };
        std::vector<float> conv_rows(static_cast<std::size_t>(b) * hc_dim);
        // The gate reads the chunk-start streams for every token: the residual
        // add is a separate, later dispatch over the whole chunk.
        const std::vector<float> streams_in = streams;
        auto norm = [](const std::vector<float>& x, const std::vector<float>& w,
                       std::uint32_t n_streams, std::uint32_t width, float eps) {
            std::vector<float> y(x.size());
            for (std::uint32_t s = 0; s < n_streams; ++s) {
                double ss = 0.0;
                for (std::uint32_t i = 0; i < width; ++i) {
                    const float v = x[s * width + i];
                    ss += static_cast<double>(v) * v;
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(ss / width + eps));
                for (std::uint32_t i = 0; i < width; ++i) {
                    y[s * width + i] = x[s * width + i] * inv * w[s * width + i];
                }
            }
            return y;
        };
        for (std::uint32_t t = 0; t < b; ++t) {
            const std::vector<float> e(emb.begin() + static_cast<long>((t0 + t) * ple_dim),
                                       emb.begin() + static_cast<long>((t0 + t + 1) * ple_dim));
            const std::vector<float> stream_row(
                streams_in.begin() + static_cast<long>((t0 + t) * hc_dim),
                streams_in.begin() + static_cast<long>((t0 + t + 1) * hc_dim));
            const auto key = norm(matvec(key_w, hc_dim, ple_dim, e), norm_key, hc, sw, eps);
            const auto query = norm(stream_row, norm_query, hc, sw, eps);
            const auto value = matvec(value_w, sw, ple_dim, e);
            std::vector<float> gated(hc_dim);
            for (std::uint32_t s = 0; s < hc; ++s) {
                double acc = 0.0;
                for (std::uint32_t i = 0; i < sw; ++i) {
                    acc += static_cast<double>(key[s * sw + i]) * query[s * sw + i];
                }
                const float sc = static_cast<float>(acc) / std::sqrt(static_cast<float>(sw));
                const float mag = std::sqrt(std::max(std::abs(sc), 1e-6f));
                const float gate = 1.0f / (1.0f + std::exp(-(sc < 0.0f ? -1.0f : 1.0f) * mag));
                for (std::uint32_t i = 0; i < sw; ++i) gated[s * sw + i] = value[i] * gate;
            }
            const auto normalized = norm(gated, norm_conv, hc, sw, eps);
            std::copy(normalized.begin(), normalized.end(),
                      conv_rows.begin() + static_cast<long>(t * hc_dim));
            for (std::uint32_t c = 0; c < hc_dim; ++c) {
                float acc = 0.0f;
                for (std::uint32_t k = 0; k < cfg.conv_kernel; ++k) {
                    const int back = static_cast<int>((cfg.conv_kernel - 1 - k) * cfg.ngram_size);
                    const int pos = static_cast<int>(t) - back;
                    float v = 0.0f;
                    if (pos < 0) {
                        const int hi = static_cast<int>(history.size() / hc_dim) + pos;
                        if (hi >= 0) v = history[static_cast<std::size_t>(hi) * hc_dim + c];
                    } else {
                        v = conv_rows[static_cast<std::size_t>(pos) * hc_dim + c];
                    }
                    acc += conv_w[k * hc_dim + c] * v;
                }
                streams[static_cast<std::size_t>(t0 + t) * hc_dim + c] +=
                    gated[c] + acc / (1.0f + std::exp(-acc));
            }
        }
        std::vector<float> combined = history;
        combined.insert(combined.end(), conv_rows.begin(), conv_rows.end());
        const std::size_t keep = static_cast<std::size_t>(cfg.conv_history()) * hc_dim;
        history.assign(combined.end() - static_cast<long>(keep), combined.end());
    };

    std::vector<float> streams_ref = streams0;
    std::vector<float> history_ref(cfg.conv_history() * hc_dim, 0.0f);
    PleConvState state(cfg);

    std::uint32_t t0 = 0;
    for (const std::uint32_t b : {2u, 3u}) {
        ZeroCopyBuffer emb_buf(static_cast<std::size_t>(ple_dim) * b * sizeof(float));
        ZeroCopyBuffer hidden_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));
        ZeroCopyBuffer key_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));
        ZeroCopyBuffer value_buf(static_cast<std::size_t>(sw) * b * sizeof(float));
        ZeroCopyBuffer gate_buf(static_cast<std::size_t>(hc) * b * sizeof(float));
        ZeroCopyBuffer gated_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));
        ZeroCopyBuffer conv_in_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));
        ZeroCopyBuffer conv_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));
        ZeroCopyBuffer streams_buf(static_cast<std::size_t>(hc_dim) * b * sizeof(float));

        auto* emb_dev = static_cast<float*>(emb_buf.contents());
        auto* hidden_dev = static_cast<float*>(hidden_buf.contents());
        auto* streams_dev = static_cast<float*>(streams_buf.contents());
        for (std::uint32_t t = 0; t < b; ++t) {
            for (std::uint32_t i = 0; i < ple_dim; ++i) {
                emb_dev[i * b + t] = emb[static_cast<std::size_t>((t0 + t) * ple_dim + i)];
            }
            for (std::uint32_t c = 0; c < hc_dim; ++c) {
                hidden_dev[c * b + t] =
                    streams_ref[static_cast<std::size_t>((t0 + t) * hc_dim + c)];
                streams_dev[static_cast<std::size_t>(t) * hc_dim + c] =
                    streams_ref[static_cast<std::size_t>((t0 + t) * hc_dim + c)];
            }
        }

        void* cb = env.ple.new_command_buffer();
        env.ple.encode_matvec(cb, PleWeightType::F32, key_w_buf.native_buffer(), 0,
                              emb_buf.native_buffer(), 0, key_buf.native_buffer(), 0,
                              ple_dim, hc_dim, b);
        env.ple.encode_matvec(cb, PleWeightType::F32, value_w_buf.native_buffer(), 0,
                              emb_buf.native_buffer(), 0, value_buf.native_buffer(), 0,
                              ple_dim, sw, b);
        env.ple.encode_gate(cb, key_buf.native_buffer(), 0, hidden_buf.native_buffer(), 0,
                            norm_key_buf.native_buffer(), 0, norm_query_buf.native_buffer(), 0,
                            gate_buf.native_buffer(), 0, cfg, b);
        env.ple.encode_gated_norm(cb, value_buf.native_buffer(), 0, gate_buf.native_buffer(), 0,
                                  norm_conv_buf.native_buffer(), 0, gated_buf.native_buffer(), 0,
                                  conv_in_buf.native_buffer(), 0, cfg, b);
        env.ple.encode_conv1d(cb, conv_in_buf.native_buffer(), 0, PleWeightType::F32,
                              conv_w_buf.native_buffer(), 0, state, conv_buf.native_buffer(), 0,
                              cfg, b);
        env.ple.encode_residual_add(cb, streams_buf.native_buffer(), 0,
                                    gated_buf.native_buffer(), 0, conv_buf.native_buffer(), 0,
                                    hc_dim * b);
        env.ple.commit_and_wait(cb);

        reference(t0, b, streams_ref, history_ref);
        const auto got = read_f32(streams_buf, static_cast<std::size_t>(hc_dim) * b);
        for (std::size_t i = 0; i < got.size(); ++i) {
            CAPTURE(t0);
            CAPTURE(i);
            CHECK(got[i] ==
                  doctest::Approx(streams_ref[static_cast<std::size_t>(t0) * hc_dim + i])
                      .epsilon(1e-4));
        }
        t0 += b;
    }

    // The device history matches the reference history after both chunks.
    const float* got_history = state.ptr();
    for (std::size_t i = 0; i < history_ref.size(); ++i) {
        CHECK(got_history[i] == doctest::Approx(history_ref[i]).epsilon(1e-5));
    }
}

TEST_CASE("PLE rejects structurally invalid configs") {
    TestEnv env;
    PleConfig cfg = make_config();
    cfg.embd_per_head = 33;
    auto tokens_buf = make_buffer(std::vector<std::uint32_t>{1});
    auto u64_buf = make_buffer(std::vector<std::uint64_t>(cfg.ngram_size, 1));
    auto rows_buf = make_buffer(std::vector<std::uint32_t>(cfg.n_heads));
    env.run([&](void* cb) {
        CHECK_THROWS_AS(env.ple.encode_rows(cb, tokens_buf.native_buffer(), 0,
                                            u64_buf.native_buffer(), 0,
                                            u64_buf.native_buffer(), 0,
                                            u64_buf.native_buffer(), 0,
                                            rows_buf.native_buffer(), 0, cfg, 1),
                        std::invalid_argument);
    });
}

TEST_CASE("PLE matvec_small_m (M=2..8) is bitwise identical to M=1 across F32/F16/BF16") {
    TestEnv env;
    struct Shape { std::uint32_t n_in; std::uint32_t n_out; };
    const Shape shapes[] = {
        {256u, 37u}, // 128-aligned tiled threadgroup sX fast path + tail rows
        {36u, 19u},  // 4-aligned fallback
        {13u, 9u},   // scalar fallback
    };
    for (const Shape& s : shapes) {
        const auto w = random_f32(static_cast<std::size_t>(s.n_out) * s.n_in, 8100u + s.n_in, 0.5f);
        std::vector<std::uint16_t> w_f16(w.size()), w_bf16(w.size());
        for (std::size_t i = 0; i < w.size(); ++i) {
            w_f16[i] = f32_to_f16(w[i]);
            w_bf16[i] = f32_to_bf16_bits(w[i]);
        }
        auto w_f32_buf = make_buffer(w);
        auto w_f16_buf = make_buffer(w_f16);
        auto w_bf16_buf = make_buffer(w_bf16);

        for (std::uint32_t M : {2u, 4u, 5u, 6u, 8u}) {
            const auto x = random_f32(static_cast<std::size_t>(s.n_in) * M, 8200u + M, 0.5f);
            auto x_buf = make_buffer(x);
            ZeroCopyBuffer y_batch(static_cast<std::size_t>(s.n_out) * M * sizeof(float));
            ZeroCopyBuffer x_col(static_cast<std::size_t>(s.n_in) * sizeof(float));
            ZeroCopyBuffer y_col(static_cast<std::size_t>(s.n_out) * sizeof(float));

            for (PleWeightType wt : {PleWeightType::F32, PleWeightType::F16, PleWeightType::BF16}) {
                const void* wptr = (wt == PleWeightType::F32) ? w_f32_buf.native_buffer()
                                 : (wt == PleWeightType::F16) ? w_f16_buf.native_buffer()
                                                              : w_bf16_buf.native_buffer();
                env.run([&](void* cb) {
                    env.ple.encode_matvec(cb, wt, wptr, 0, x_buf.native_buffer(), 0,
                                          y_batch.native_buffer(), 0, s.n_in, s.n_out, M);
                });
                const auto got = read_f32(y_batch, static_cast<std::size_t>(s.n_out) * M);
                std::size_t diffs = 0;
                for (std::uint32_t t = 0; t < M; ++t) {
                    auto* xc = static_cast<float*>(x_col.contents());
                    for (std::uint32_t i = 0; i < s.n_in; ++i) {
                        xc[i] = x[static_cast<std::size_t>(i) * M + t];
                    }
                    env.run([&](void* cb) {
                        env.ple.encode_matvec(cb, wt, wptr, 0, x_col.native_buffer(), 0,
                                              y_col.native_buffer(), 0, s.n_in, s.n_out, 1u);
                    });
                    const auto ref = read_f32(y_col, s.n_out);
                    for (std::uint32_t o = 0; o < s.n_out; ++o) {
                        if (got[static_cast<std::size_t>(o) * M + t] != ref[o]) ++diffs;
                    }
                }
                INFO("n_in=" << s.n_in << " M=" << M << " wt=" << static_cast<int>(wt));
                CHECK(diffs == 0);
            }
        }
    }
}

} // namespace
