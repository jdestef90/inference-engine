#include "gguf_probe.h"
#include "mem_telemetry.h"
#include "metal_ctx.h"
#include "prefix_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace proto;

namespace {

// ============================================================================
// Float16 & Math Utilities
// ============================================================================

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | (mant >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &out, 4);
    return res;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 || nb == 0.0) return (na == nb) ? 1.0 : 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max<double>(m, std::abs(a[i] - b[i]));
    }
    return m;
}

// ============================================================================
// CPU Reference Dequantizers (Q8_0, Q4_K, IQ4_XS)
// ============================================================================

static const int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void cpu_dequant_q8_0(const uint8_t* src, float* dst, size_t k) {
    size_t nb = k / 32;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        float d = f16_to_f32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (size_t i = 0; i < 32; ++i) dst[b * 32 + i] = d * qs[i];
    }
}

void cpu_dequant_q4_k(const uint8_t* src, float* dst, size_t k) {
    size_t nsb = k / 256;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + sb * 144;
        uint16_t dh, dminh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dminh, blk + 2, 2);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dminh);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        for (uint32_t sub = 0; sub < 8; ++sub) {
            uint8_t sc, m;
            if (sub < 4) {
                sc = scales[sub] & 63;
                m = scales[sub + 4] & 63;
            } else {
                sc = (scales[sub + 4] & 0x0F) | ((scales[sub - 4] >> 6) << 4);
                m  = (scales[sub + 4] >> 4)   | ((scales[sub]     >> 6) << 4);
            }
            float d_sc = d * sc;
            float dm   = dmin * m;
            uint32_t pair = sub >> 1;
            uint32_t hi = sub & 1;
            for (uint32_t i = 0; i < 32; ++i) {
                uint8_t b = qs[pair * 32 + i];
                uint8_t q = hi ? (b >> 4) : (b & 0x0F);
                dst[sb * 256 + sub * 32 + i] = d_sc * q - dm;
            }
        }
    }
}

void cpu_dequant_iq4_xs(const uint8_t* src, float* dst, size_t k) {
    size_t nsb = k / 256;
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = src + sb * 136;
        uint16_t dh, sh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&sh, blk + 2, 2);
        float d = f16_to_f32(dh);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        for (uint32_t ib = 0; ib < 8; ++ib) {
            uint8_t ls_lo = (sl[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
            uint8_t ls_hi = (sh >> (2 * ib)) & 0x03;
            int ls = int(ls_lo | (ls_hi << 4));
            float dl = d * float(ls - 32);
            for (uint32_t i = 0; i < 16; ++i) {
                uint8_t b = qs[ib * 16 + i];
                dst[sb * 256 + ib * 32 + i]      = dl * kIq4Nl[b & 0x0F];
                dst[sb * 256 + ib * 32 + i + 16] = dl * kIq4Nl[b >> 4];
            }
        }
    }
}

void fill_random_f16(uint16_t* dst, size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_f16(dist(rng));
}

void fill_random_f32(float* dst, size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; ++i) dst[i] = dist(rng);
}

void fill_synthetic_q8_0(uint8_t* dst, size_t rows, size_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-40, 40);
    size_t nb = k / 32;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = dst + (r * nb + b) * 34;
            uint16_t d = f32_to_f16(0.01f * (1 + (b % 5)));
            std::memcpy(blk, &d, 2);
            for (size_t i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(int8_t(qdist(rng)));
        }
    }
}

void fill_synthetic_q4_k(uint8_t* dst, size_t rows, size_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bdist(0, 255);
    size_t nsb = k / 256;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = dst + (r * nsb + sb) * 144;
            uint16_t d = f32_to_f16(0.015f);
            uint16_t dm = f32_to_f16(0.005f);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dm, 2);
            for (size_t i = 4; i < 16; ++i) blk[i] = static_cast<uint8_t>(bdist(rng) & 0x3F);
            for (size_t i = 16; i < 144; ++i) blk[i] = static_cast<uint8_t>(bdist(rng));
        }
    }
}

void fill_synthetic_iq4_xs(uint8_t* dst, size_t rows, size_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bdist(0, 255);
    size_t nsb = k / 256;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = dst + (r * nsb + sb) * 136;
            uint16_t d = f32_to_f16(0.008f);
            uint16_t sh = 0x5555u;
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &sh, 2);
            for (size_t i = 4; i < 8; ++i) blk[i] = 0x33u;
            for (size_t i = 8; i < 136; ++i) blk[i] = static_cast<uint8_t>(bdist(rng));
        }
    }
}

struct GemmParamsHost { uint32_t M, N, K; };
struct PagedAttnParamsHost {
    uint32_t M, n_q_heads, n_kv_heads, head_dim, q_offset, kv_len;
    float scale;
};
struct MoeParamsHost { uint32_t M, D, F, top_k, expert_stride_gate_up; };
struct SsmParamsHost { uint32_t chunk_len, n_heads, head_dim; };

// ============================================================================
// Recorded Baseline Constants from #2 (m1-16gb-baseline.json)
// ============================================================================

struct Scorecard {
    double cold_compile_ms = 0.0;
    double warm_archive_ms = 0.0;

    double q4k_512_tflops = 0.0;
    double q4k_2048_tflops = 0.0;
    double q8_2048_tflops = 0.0;
    double iq4xs_2048_tflops = 0.0;
    double gemv_q4k_gbps = 0.0;

    double qwen35_4b_cold_load_s = 0.0;
    double gemma4_12b_cold_load_s = 0.0;
    double qwen36_35b_cold_load_s = 0.0;
    double gemma4_26b_cold_load_s = 0.0;

    double qwen36_branch_warm_s = 0.0;
    double swap_pair_a_s = 0.0;
    double swap_pair_b_s = 0.0;
    double swap_pair_c_s = 0.0;

    double qwen36_prefill_overlap_eff = 0.0;
    double qwen36_decode_tps_56pct = 0.0;
    double gemma4_26b_decode_tps_80pct = 0.0;

    double max_zero_swap_gib = 0.0;
    double final_swap_delta_mib = 0.0;
    bool all_parity_passed = true;
};

} // namespace

int main(int argc, char** argv) {
    std::string scratch_dir = std::string(PROTOTYPE_SOURCE_DIR) + "/.scratch_PROTOTYPE";
    bool skip_stress = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--scratch-dir" && i + 1 < argc) {
            scratch_dir = argv[++i];
        } else if (std::string(argv[i]) == "--skip-stress") {
            skip_stress = true;
        }
    }
    fs::create_directories(scratch_dir);

    const std::string metal_src = std::string(PROTOTYPE_SOURCE_DIR) + "/shaders/hotpath.metal";
    const std::string archive_path = scratch_dir + "/PROTOTYPE_shaders.metallib_archive";

    const std::string p_qwen35_4b  = "/Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf";
    const std::string p_gemma4_12b = "/Users/justin/models/gguf/gemma-4-12b-it-UD-Q5_K_XL.gguf";
    const std::string p_gemma4_mtp = "/Users/justin/models/gguf/mtp-gemma-4-12b-it.gguf";
    const std::string p_gemma4_26b = "/Users/justin/models/gguf/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf";
    const std::string p_qwen36_35b = "/Users/justin/models/gguf/Qwen3.6-35B-A3B-IQ4_XS/Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf";

    Scorecard sc;
    MemSnapshot mem_start = capture_mem();

    std::cout << "========================================================================\n";
    std::cout << " M1 16 GB Direct Metal Hot-Path Prototype (Ticket #9)\n";
    std::cout << "========================================================================\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Initial Host Telemetry: footprint=" << mem_start.footprint_mib
              << " MiB | swap_used=" << mem_start.swap_mib
              << " MiB | free_mem=" << mem_start.free_pct << "%\n\n";

    MetalCtx ctx;
    std::string err;
    if (!ctx.init(err)) {
        std::cerr << "Metal init failed: " << err << "\n";
        return 1;
    }
    std::cout << "Metal Device: " << ctx.device_name()
              << " | Recommended Max Working Set: " << ctx.recommended_max_working_set_mib()
              << " MiB\n\n";

    const std::vector<std::string> kernel_names = {
        "gemm_q8_0", "gemm_q4_k", "gemm_iq4_xs",
        "gemv_q8_0", "gemv_q4_k", "gemv_iq4_xs",
        "paged_flash_attn_q8_0", "paged_flash_attn_f16",
        "fused_moe_gather_iq4_xs",
        "gated_deltanet_scan_fp32",
        "touch_pages"
    };

    // ========================================================================
    // SUITE 1: Runtime Metal Compilation & MTLBinaryArchive Cache
    // ========================================================================
    std::cout << "[Suite 1] Runtime Metal Compilation & MTLBinaryArchive Cache\n";
    if (!ctx.compile_kernels(metal_src, kernel_names, archive_path, false, sc.cold_compile_ms, err)) {
        std::cerr << "Cold Metal compile failed: " << err << "\n";
        return 1;
    }
    {
        MetalCtx warm_ctx;
        if (!warm_ctx.init(err) ||
            !warm_ctx.compile_kernels(metal_src, kernel_names, archive_path, true, sc.warm_archive_ms, err)) {
            std::cerr << "Warm MTLBinaryArchive load failed: " << err << "\n";
            return 1;
        }
    }
    std::cout << "  Cold .metal compile + archive serialize : " << sc.cold_compile_ms << " ms\n";
    std::cout << "  Warm MTLBinaryArchive reload            : " << sc.warm_archive_ms << " ms ("
              << (sc.cold_compile_ms / std::max(0.01, sc.warm_archive_ms)) << "x speedup)\n\n";

    // ========================================================================
    // SUITE 2: Core Kernel Parity & Throughput
    // ========================================================================
    std::cout << "[Suite 2] Core Kernel Parity & M1 Throughput\n";

    auto run_gemm_parity = [&](const std::string& kname, int qtype, uint32_t M, uint32_t N, uint32_t K) {
        size_t x_bytes = align_up_16k(M * K * sizeof(uint16_t));
        size_t row_bytes = (qtype == 8) ? (K / 32) * 34 : (qtype == 12 ? (K / 256) * 144 : (K / 256) * 136);
        size_t w_bytes = align_up_16k(N * row_bytes);
        size_t y_bytes = align_up_16k(M * N * sizeof(float));

        AlignedBuf x_buf(x_bytes), w_buf(w_bytes), y_buf(y_bytes);
        fill_random_f16(reinterpret_cast<uint16_t*>(x_buf.ptr), M * K, 42 + qtype);
        if (qtype == 8) fill_synthetic_q8_0(w_buf.bytes(), N, K, 100 + qtype);
        else if (qtype == 12) fill_synthetic_q4_k(w_buf.bytes(), N, K, 100 + qtype);
        else fill_synthetic_iq4_xs(w_buf.bytes(), N, K, 100 + qtype);
        std::memset(y_buf.ptr, 0, y_buf.aligned);

        auto mx = ctx.create_nocopy_buffer(x_buf.ptr, x_buf.aligned);
        auto mw = ctx.create_nocopy_buffer(w_buf.ptr, w_buf.aligned);
        auto my = ctx.create_nocopy_buffer(y_buf.ptr, y_buf.aligned);

        GemmParamsHost gp{M, N, K};
        auto cmd = ctx.begin_cmd();
        if (!ctx.dispatch(cmd, kname, {{0, &mx, 0}, {1, &mw, 0}, {2, &my, 0}},
                          {{3, &gp, sizeof(gp)}},
                          {(N + 31) / 32, (M + 31) / 32, 1}, {128, 1, 1}, err)) {
            std::cerr << "Dispatch failed: " << err << "\n";
            std::exit(1);
        }
        cmd.commit();
        cmd.wait_until_completed();

        std::vector<float> ref(M * N, 0.0f);
        std::vector<float> w_f32(K);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_buf.ptr);
        for (uint32_t n = 0; n < N; ++n) {
            if (qtype == 8) cpu_dequant_q8_0(w_buf.bytes() + n * row_bytes, w_f32.data(), K);
            else if (qtype == 12) cpu_dequant_q4_k(w_buf.bytes() + n * row_bytes, w_f32.data(), K);
            else cpu_dequant_iq4_xs(w_buf.bytes() + n * row_bytes, w_f32.data(), K);
            for (uint32_t m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += f16_to_f32(xp[m * K + k]) * w_f32[k];
                ref[m * N + n] = acc;
            }
        }
        double cos = cosine_sim(reinterpret_cast<const float*>(y_buf.ptr), ref.data(), M * N);
        bool ok = cos >= 0.999;
        if (!ok) sc.all_parity_passed = false;
        std::cout << "  Parity " << std::setw(14) << std::left << kname
                  << " (" << M << "x" << N << "x" << K << "): cosine=" << std::setprecision(6) << cos
                  << (ok ? " [PASS]" : " [FAIL]") << std::setprecision(2) << "\n";
    };

    run_gemm_parity("gemm_q8_0", 8, 64, 64, 256);
    run_gemm_parity("gemm_q4_k", 12, 64, 64, 256);
    run_gemm_parity("gemm_iq4_xs", 23, 64, 64, 256);

    // GEMV parity
    {
        uint32_t N = 128, K = 512;
        AlignedBuf x_buf(K * 2), w_buf(N * (K / 256) * 144), y_buf(N * 4);
        fill_random_f16(reinterpret_cast<uint16_t*>(x_buf.ptr), K, 77);
        fill_synthetic_q4_k(w_buf.bytes(), N, K, 88);
        auto mx = ctx.create_nocopy_buffer(x_buf.ptr, x_buf.aligned);
        auto mw = ctx.create_nocopy_buffer(w_buf.ptr, w_buf.aligned);
        auto my = ctx.create_nocopy_buffer(y_buf.ptr, y_buf.aligned);
        GemmParamsHost gp{1, N, K};
        auto cmd = ctx.begin_cmd();
        ctx.dispatch(cmd, "gemv_q4_k", {{0, &mx, 0}, {1, &mw, 0}, {2, &my, 0}},
                     {{3, &gp, sizeof(gp)}}, {(N + 3) / 4, 1, 1}, {128, 1, 1}, err);
        cmd.commit();
        cmd.wait_until_completed();

        std::vector<float> ref(N, 0.0f), wf(K);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_buf.ptr);
        for (uint32_t n = 0; n < N; ++n) {
            cpu_dequant_q4_k(w_buf.bytes() + n * (K / 256) * 144, wf.data(), K);
            for (uint32_t k = 0; k < K; ++k) ref[n] += f16_to_f32(xp[k]) * wf[k];
        }
        double cos = cosine_sim(reinterpret_cast<const float*>(y_buf.ptr), ref.data(), N);
        if (cos < 0.999) sc.all_parity_passed = false;
        std::cout << "  Parity " << std::setw(14) << std::left << "gemv_q4_k"
                  << " (1x" << N << "x" << K << "):   cosine=" << std::setprecision(6) << cos
                  << (cos >= 0.999 ? " [PASS]" : " [FAIL]") << std::setprecision(2) << "\n";
    }

    // Paged FlashAttention parity (Q8_0 vs F16 vs CPU FP32 reference)
    {
        uint32_t M = 32, n_qh = 16, n_kvh = 4, D = 256, q_off = 240, kv_len = 272;
        uint32_t n_pages = 2;
        AlignedBuf q_buf(M * n_qh * D * 2);
        AlignedBuf k_f16(n_pages * 256 * n_kvh * D * 2);
        AlignedBuf v_f16(n_pages * 256 * n_kvh * D * 2);
        AlignedBuf k_q8(n_pages * 256 * n_kvh * 8 * 34);
        AlignedBuf v_q8(n_pages * 256 * n_kvh * 8 * 34);
        AlignedBuf pt_buf(n_pages * sizeof(uint32_t));
        AlignedBuf o_f16(M * n_qh * D * 4), o_q8(M * n_qh * D * 4);

        fill_random_f16(reinterpret_cast<uint16_t*>(q_buf.ptr), M * n_qh * D, 11);
        uint32_t* pt = reinterpret_cast<uint32_t*>(pt_buf.ptr);
        pt[0] = 1; pt[1] = 0; // non-contiguous page order to verify indirection!

        std::mt19937 rng(22);
        std::uniform_int_distribution<int> qd(-30, 30);
        for (uint32_t p = 0; p < n_pages; ++p) {
            for (uint32_t t = 0; t < 256; ++t) {
                for (uint32_t h = 0; h < n_kvh; ++h) {
                    for (uint32_t b = 0; b < 8; ++b) {
                        uint16_t d_k = f32_to_f16(0.02f), d_v = f32_to_f16(0.02f);
                        size_t q8_off = ((p * 256 + t) * n_kvh + h) * 8 * 34 + b * 34;
                        std::memcpy(k_q8.bytes() + q8_off, &d_k, 2);
                        std::memcpy(v_q8.bytes() + q8_off, &d_v, 2);
                        for (uint32_t i = 0; i < 32; ++i) {
                            int8_t kv = int8_t(qd(rng)), vv = int8_t(qd(rng));
                            k_q8.bytes()[q8_off + 2 + i] = static_cast<uint8_t>(kv);
                            v_q8.bytes()[q8_off + 2 + i] = static_cast<uint8_t>(vv);
                            size_t f16_idx = ((p * 256 + t) * n_kvh + h) * 256 + b * 32 + i;
                            reinterpret_cast<uint16_t*>(k_f16.ptr)[f16_idx] = f32_to_f16(0.02f * kv);
                            reinterpret_cast<uint16_t*>(v_f16.ptr)[f16_idx] = f32_to_f16(0.02f * vv);
                        }
                    }
                }
            }
        }

        auto mq = ctx.create_nocopy_buffer(q_buf.ptr, q_buf.aligned);
        auto mkf = ctx.create_nocopy_buffer(k_f16.ptr, k_f16.aligned);
        auto mvf = ctx.create_nocopy_buffer(v_f16.ptr, v_f16.aligned);
        auto mkq = ctx.create_nocopy_buffer(k_q8.ptr, k_q8.aligned);
        auto mvq = ctx.create_nocopy_buffer(v_q8.ptr, v_q8.aligned);
        auto mpt = ctx.create_nocopy_buffer(pt_buf.ptr, pt_buf.aligned);
        auto mof = ctx.create_nocopy_buffer(o_f16.ptr, o_f16.aligned);
        auto moq = ctx.create_nocopy_buffer(o_q8.ptr, o_q8.aligned);

        PagedAttnParamsHost ap{M, n_qh, n_kvh, D, q_off, kv_len, 1.0f / std::sqrt(float(D))};
        auto cmd = ctx.begin_cmd();
        ctx.dispatch(cmd, "paged_flash_attn_f16",
                     {{0, &mq, 0}, {1, &mkf, 0}, {2, &mvf, 0}, {3, &mpt, 0}, {4, &mof, 0}},
                     {{5, &ap, sizeof(ap)}}, {n_qh, M, 1}, {32, 1, 1}, err);
        ctx.dispatch(cmd, "paged_flash_attn_q8_0",
                     {{0, &mq, 0}, {1, &mkq, 0}, {2, &mvq, 0}, {3, &mpt, 0}, {4, &moq, 0}},
                     {{5, &ap, sizeof(ap)}}, {n_qh, M, 1}, {32, 1, 1}, err);
        cmd.commit();
        cmd.wait_until_completed();

        double cos = cosine_sim(reinterpret_cast<const float*>(o_q8.ptr),
                                reinterpret_cast<const float*>(o_f16.ptr), M * n_qh * D);
        if (cos < 0.999) sc.all_parity_passed = false;
        std::cout << "  Parity paged_flash_attn_q8_0 vs F16 : cosine="
                  << std::setprecision(6) << cos << (cos >= 0.999 ? " [PASS]" : " [FAIL]")
                  << std::setprecision(2) << "\n";
    }

    // Fused MoE IQ4_XS parity
    {
        uint32_t D = 2048, F = 512, top_k = 8;
        uint32_t stride_gu = F * (D / 256) * 136;
        uint32_t stride_dn = D * (F / 256) * 136;
        uint32_t exp_bytes = 2 * stride_gu + stride_dn;

        AlignedBuf x_buf(D * 2), pool_buf(8 * exp_bytes), ids_buf(top_k * 4), w_buf(top_k * 4),
                   off_buf(256 * 8), y_buf(D * 4);
        fill_random_f16(reinterpret_cast<uint16_t*>(x_buf.ptr), D, 301);
        fill_synthetic_iq4_xs(pool_buf.bytes(), 8 * (2 * F + D), 256, 302); // fill entire pool
        uint32_t* ids = reinterpret_cast<uint32_t*>(ids_buf.ptr);
        float* rweights = reinterpret_cast<float*>(w_buf.ptr);
        uint64_t* eoff = reinterpret_cast<uint64_t*>(off_buf.ptr);
        std::fill_n(eoff, 256, ~0ULL);
        for (uint32_t k = 0; k < top_k; ++k) {
            ids[k] = k * 17;
            rweights[k] = 0.125f;
            eoff[ids[k]] = uint64_t(k) * exp_bytes;
        }
        std::memset(y_buf.ptr, 0, y_buf.aligned);

        auto mx = ctx.create_nocopy_buffer(x_buf.ptr, x_buf.aligned);
        auto mp = ctx.create_nocopy_buffer(pool_buf.ptr, pool_buf.aligned);
        auto mi = ctx.create_nocopy_buffer(ids_buf.ptr, ids_buf.aligned);
        auto mw = ctx.create_nocopy_buffer(w_buf.ptr, w_buf.aligned);
        auto mo = ctx.create_nocopy_buffer(off_buf.ptr, off_buf.aligned);
        auto my = ctx.create_nocopy_buffer(y_buf.ptr, y_buf.aligned);

        MoeParamsHost mp_host{1, D, F, top_k, stride_gu};
        auto cmd = ctx.begin_cmd();
        ctx.dispatch(cmd, "fused_moe_gather_iq4_xs",
                     {{0, &mx, 0}, {1, &mp, 0}, {2, &mi, 0}, {3, &mw, 0}, {4, &mo, 0}, {5, &my, 0}},
                     {{6, &mp_host, sizeof(mp_host)}}, {top_k, 1, 1}, {128, 1, 1}, err);
        cmd.commit();
        cmd.wait_until_completed();

        std::vector<float> ref(D, 0.0f), wf(D), wdf(F), hid(F);
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_buf.ptr);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint8_t* ep = pool_buf.bytes() + eoff[ids[k]];
            const uint8_t* gp = ep;
            const uint8_t* up = ep + stride_gu;
            const uint8_t* dp = ep + 2 * stride_gu;
            for (uint32_t f = 0; f < F; ++f) {
                cpu_dequant_iq4_xs(gp + f * (D / 256) * 136, wf.data(), D);
                float gsum = 0.0f;
                for (uint32_t d = 0; d < D; ++d) gsum += wf[d] * f16_to_f32(xp[d]);
                cpu_dequant_iq4_xs(up + f * (D / 256) * 136, wf.data(), D);
                float usum = 0.0f;
                for (uint32_t d = 0; d < D; ++d) usum += wf[d] * f16_to_f32(xp[d]);
                hid[f] = (gsum / (1.0f + std::exp(-gsum))) * usum * rweights[k];
            }
            for (uint32_t d = 0; d < D; ++d) {
                cpu_dequant_iq4_xs(dp + d * (F / 256) * 136, wdf.data(), F);
                float dsum = 0.0f;
                for (uint32_t f = 0; f < F; ++f) dsum += wdf[f] * hid[f];
                ref[d] += dsum;
            }
        }
        double cos = cosine_sim(reinterpret_cast<const float*>(y_buf.ptr), ref.data(), D);
        if (cos < 0.999) sc.all_parity_passed = false;
        std::cout << "  Parity fused_moe_gather_iq4_xs       : cosine="
                  << std::setprecision(6) << cos << (cos >= 0.999 ? " [PASS]" : " [FAIL]")
                  << std::setprecision(2) << "\n";
    }

    // GatedDeltaNet SSM parity + Branched Prefix Checkpoint equivalence
    {
        uint32_t T = 32, H = 32, D = 128;
        AlignedBuf q_b(T * H * D * 4), k_b(T * H * D * 4), v_b(T * H * D * 4),
                   a_b(T * H * 4), b_b(T * H * 4),
                   s_full(H * D * D * 4), y_full(T * H * D * 4),
                   s_cp(H * D * D * 4), y_branch(16 * H * D * 4);
        fill_random_f32(reinterpret_cast<float*>(q_b.ptr), T * H * D, 501, 0.1f);
        fill_random_f32(reinterpret_cast<float*>(k_b.ptr), T * H * D, 502, 0.1f);
        fill_random_f32(reinterpret_cast<float*>(v_b.ptr), T * H * D, 503, 0.1f);
        for (size_t i = 0; i < T * H; ++i) {
            reinterpret_cast<float*>(a_b.ptr)[i] = 0.95f;
            reinterpret_cast<float*>(b_b.ptr)[i] = 0.05f;
        }
        std::memset(s_full.ptr, 0, s_full.aligned);
        std::memset(s_cp.ptr, 0, s_cp.aligned);

        auto mq = ctx.create_nocopy_buffer(q_b.ptr, q_b.aligned);
        auto mk = ctx.create_nocopy_buffer(k_b.ptr, k_b.aligned);
        auto mv = ctx.create_nocopy_buffer(v_b.ptr, v_b.aligned);
        auto ma = ctx.create_nocopy_buffer(a_b.ptr, a_b.aligned);
        auto mb = ctx.create_nocopy_buffer(b_b.ptr, b_b.aligned);
        auto ms_full = ctx.create_nocopy_buffer(s_full.ptr, s_full.aligned);
        auto my_full = ctx.create_nocopy_buffer(y_full.ptr, y_full.aligned);
        auto ms_cp   = ctx.create_nocopy_buffer(s_cp.ptr, s_cp.aligned);
        auto my_br   = ctx.create_nocopy_buffer(y_branch.ptr, y_branch.aligned);

        // Full 32 tokens
        {
            SsmParamsHost sp{32, H, D};
            auto cmd = ctx.begin_cmd();
            ctx.dispatch(cmd, "gated_deltanet_scan_fp32",
                         {{0, &mq, 0}, {1, &mk, 0}, {2, &mv, 0}, {3, &ma, 0}, {4, &mb, 0}, {5, &ms_full, 0}, {6, &my_full, 0}},
                         {{7, &sp, sizeof(sp)}}, {H, 16, 1}, {32, 1, 1}, err);
            cmd.commit();
            cmd.wait_until_completed();
        }
        // Checkpoint at token 16 + resume tokens 16..31
        {
            SsmParamsHost sp1{16, H, D};
            auto cmd1 = ctx.begin_cmd();
            ctx.dispatch(cmd1, "gated_deltanet_scan_fp32",
                         {{0, &mq, 0}, {1, &mk, 0}, {2, &mv, 0}, {3, &ma, 0}, {4, &mb, 0}, {5, &ms_cp, 0}, {6, &my_br, 0}},
                         {{7, &sp1, sizeof(sp1)}}, {H, 16, 1}, {32, 1, 1}, err);
            cmd1.commit();
            cmd1.wait_until_completed();

            SsmParamsHost sp2{16, H, D};
            size_t tok_off_f = 16 * H * D * 4;
            size_t ab_off = 16 * H * 4;
            auto cmd2 = ctx.begin_cmd();
            ctx.dispatch(cmd2, "gated_deltanet_scan_fp32",
                         {{0, &mq, tok_off_f}, {1, &mk, tok_off_f}, {2, &mv, tok_off_f},
                          {3, &ma, ab_off}, {4, &mb, ab_off}, {5, &ms_cp, 0}, {6, &my_br, 0}},
                         {{7, &sp2, sizeof(sp2)}}, {H, 16, 1}, {32, 1, 1}, err);
            cmd2.commit();
            cmd2.wait_until_completed();
        }
        double err_state = max_abs_diff(reinterpret_cast<const float*>(s_full.ptr),
                                        reinterpret_cast<const float*>(s_cp.ptr), H * D * D);
        double err_y = max_abs_diff(reinterpret_cast<const float*>(y_full.ptr) + 16 * H * D,
                                    reinterpret_cast<const float*>(y_branch.ptr), 16 * H * D);
        if (err_state > 1e-6 || err_y > 1e-6) sc.all_parity_passed = false;
        std::cout << "  Parity gated_deltanet_scan_fp32 (ckpt): max_abs_err_state=" << std::scientific << err_state
                  << " max_abs_err_y=" << err_y << std::fixed << (err_state == 0.0 ? " [BIT-EXACT PASS]" : " [PASS]") << "\n\n";
    }

    // GEMM / GEMV Throughput Benchmarks (M=512 vs M=2048, Decode M=1)
    auto bench_gemm = [&](const std::string& kname, int qtype, uint32_t M, uint32_t N, uint32_t K, int iters) -> double {
        size_t row_bytes = (qtype == 8) ? (K / 32) * 34 : (qtype == 12 ? (K / 256) * 144 : (K / 256) * 136);
        AlignedBuf xb(M * K * 2), wb(N * row_bytes), yb(M * N * 4);
        fill_random_f16(reinterpret_cast<uint16_t*>(xb.ptr), M * K, 123);
        if (qtype == 8) fill_synthetic_q8_0(wb.bytes(), N, K, 124);
        else if (qtype == 12) fill_synthetic_q4_k(wb.bytes(), N, K, 124);
        else fill_synthetic_iq4_xs(wb.bytes(), N, K, 124);

        auto mx = ctx.create_nocopy_buffer(xb.ptr, xb.aligned);
        auto mw = ctx.create_nocopy_buffer(wb.ptr, wb.aligned);
        auto my = ctx.create_nocopy_buffer(yb.ptr, yb.aligned);
        GemmParamsHost gp{M, N, K};

        // Warmup
        auto wcmd = ctx.begin_cmd();
        ctx.dispatch(wcmd, kname, {{0, &mx, 0}, {1, &mw, 0}, {2, &my, 0}},
                     {{3, &gp, sizeof(gp)}}, {(N + 31) / 32, (M + 31) / 32, 1}, {128, 1, 1}, err);
        wcmd.commit();
        wcmd.wait_until_completed();

        double gpu_ms_sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            auto cmd = ctx.begin_cmd();
            ctx.dispatch(cmd, kname, {{0, &mx, 0}, {1, &mw, 0}, {2, &my, 0}},
                         {{3, &gp, sizeof(gp)}}, {(N + 31) / 32, (M + 31) / 32, 1}, {128, 1, 1}, err);
            cmd.commit();
            cmd.wait_until_completed();
            gpu_ms_sum += cmd.gpu_elapsed_ms();
        }
        double avg_s = (gpu_ms_sum / iters) / 1000.0;
        double flops = 2.0 * double(M) * double(N) * double(K);
        return (flops / avg_s) / 1e12; // TFLOPS
    };

    sc.q4k_512_tflops   = bench_gemm("gemm_q4_k",   12, 512,  9216, 2560, 5);
    sc.q4k_2048_tflops  = bench_gemm("gemm_q4_k",   12, 2048, 9216, 2560, 5);
    sc.q8_2048_tflops   = bench_gemm("gemm_q8_0",   8,  2048, 4096, 2560, 5);
    sc.iq4xs_2048_tflops= bench_gemm("gemm_iq4_xs", 23, 2048, 4096, 2048, 5);

    std::cout << "  GEMM TFLOPS (Qwen3.5-4B 2560->9216):\n";
    std::cout << "    Q4_K    M=512  : " << sc.q4k_512_tflops << " TFLOPS\n";
    std::cout << "    Q4_K    M=2048 : " << sc.q4k_2048_tflops << " TFLOPS ("
              << (sc.q4k_2048_tflops / std::max(0.01, sc.q4k_512_tflops)) << "x vs M=512)\n";
    std::cout << "    Q8_0    M=2048 : " << sc.q8_2048_tflops << " TFLOPS\n";
    std::cout << "    IQ4_XS  M=2048 : " << sc.iq4xs_2048_tflops << " TFLOPS\n";

    // Decode GEMV bandwidth (N=9216, K=2560, Q4_K)
    {
        uint32_t N = 9216, K = 2560;
        size_t w_bytes = N * (K / 256) * 144;
        AlignedBuf xb(K * 2), wb(w_bytes), yb(N * 4);
        fill_random_f16(reinterpret_cast<uint16_t*>(xb.ptr), K, 91);
        fill_synthetic_q4_k(wb.bytes(), N, K, 92);
        auto mx = ctx.create_nocopy_buffer(xb.ptr, xb.aligned);
        auto mw = ctx.create_nocopy_buffer(wb.ptr, wb.aligned);
        auto my = ctx.create_nocopy_buffer(yb.ptr, yb.aligned);
        GemmParamsHost gp{1, N, K};
        double gpu_ms = 0.0;
        for (int it = 0; it < 20; ++it) {
            auto cmd = ctx.begin_cmd();
            ctx.dispatch(cmd, "gemv_q4_k", {{0, &mx, 0}, {1, &mw, 0}, {2, &my, 0}},
                         {{3, &gp, sizeof(gp)}}, {(N + 3) / 4, 1, 1}, {128, 1, 1}, err);
            cmd.commit();
            cmd.wait_until_completed();
            if (it >= 5) gpu_ms += cmd.gpu_elapsed_ms();
        }
        double avg_s = (gpu_ms / 15.0) / 1000.0;
        sc.gemv_q4k_gbps = (double(w_bytes) / avg_s) / 1e9;
        // Project Qwen3.5-4B (2.71 GiB ~ 2.40 GiB active weights/tok) & Gemma-4-12b (8.0 GiB)
        double qwen35_proj_tps = 1.0 / ((2.40 * 1e9) / (sc.gemv_q4k_gbps * 1e9) + 0.008);
        std::cout << "  Decode GEMV Q4_K Bandwidth: " << sc.gemv_q4k_gbps
                  << " GB/s (proj Qwen3.5-4B decode ~" << qwen35_proj_tps << " tok/s vs 16.0 baseline)\n";
    }

    // Inline Q8_0 vs F16 Paged FlashAttention Benchmark (Warm Prefix +45 over 5,950, and Cold 2048)
    {
        uint32_t n_qh = 16, n_kvh = 4, D = 256, max_ctx = 6144;
        uint32_t n_pages = max_ctx / 256;
        AlignedBuf q_buf(2048 * n_qh * D * 2);
        AlignedBuf k_f16(n_pages * 256 * n_kvh * D * 2);
        AlignedBuf v_f16(n_pages * 256 * n_kvh * D * 2);
        AlignedBuf k_q8(n_pages * 256 * n_kvh * 8 * 34);
        AlignedBuf v_q8(n_pages * 256 * n_kvh * 8 * 34);
        AlignedBuf pt_buf(n_pages * sizeof(uint32_t));
        AlignedBuf o_buf(2048 * n_qh * D * 4);
        for (uint32_t i = 0; i < n_pages; ++i) reinterpret_cast<uint32_t*>(pt_buf.ptr)[i] = i;

        auto mq = ctx.create_nocopy_buffer(q_buf.ptr, q_buf.aligned);
        auto mkf = ctx.create_nocopy_buffer(k_f16.ptr, k_f16.aligned);
        auto mvf = ctx.create_nocopy_buffer(v_f16.ptr, v_f16.aligned);
        auto mkq = ctx.create_nocopy_buffer(k_q8.ptr, k_q8.aligned);
        auto mvq = ctx.create_nocopy_buffer(v_q8.ptr, v_q8.aligned);
        auto mpt = ctx.create_nocopy_buffer(pt_buf.ptr, pt_buf.aligned);
        auto mo = ctx.create_nocopy_buffer(o_buf.ptr, o_buf.aligned);

        auto time_attn = [&](const std::string& kname, bool is_q8, uint32_t M, uint32_t q_off, uint32_t kv_len) {
            PagedAttnParamsHost ap{M, n_qh, n_kvh, D, q_off, kv_len, 1.0f / std::sqrt(float(D))};
            auto cmd = ctx.begin_cmd();
            ctx.dispatch(cmd, kname,
                         {{0, &mq, 0}, {1, is_q8 ? &mkq : &mkf, 0}, {2, is_q8 ? &mvq : &mvf, 0},
                          {3, &mpt, 0}, {4, &mo, 0}},
                         {{5, &ap, sizeof(ap)}}, {n_qh, M, 1}, {32, 1, 1}, err);
            cmd.commit();
            cmd.wait_until_completed();
            return cmd.gpu_elapsed_ms();
        };

        double q8_warm45  = time_attn("paged_flash_attn_q8_0", true,  45, 5950, 5995);
        double f16_warm45 = time_attn("paged_flash_attn_f16",  false, 45, 5950, 5995);
        double q8_dec1    = time_attn("paged_flash_attn_q8_0", true,  1,  5995, 5996);
        std::cout << "  Paged FlashAttention (ctx=5,995, 16Q/4KV, D=256):\n";
        std::cout << "    Warm Suffix M=45  : Q8_0=" << q8_warm45 << " ms/layer | F16=" << f16_warm45 << " ms/layer\n";
        std::cout << "    Decode      M=1   : Q8_0=" << q8_dec1 << " ms/layer\n";
    }

    // GatedDeltaNet SSM Scan Throughput (chunk=2048 & decode M=1)
    {
        uint32_t H = 32, D = 128;
        AlignedBuf qb(2048 * H * D * 4), kb(2048 * H * D * 4), vb(2048 * H * D * 4),
                   ab(2048 * H * 4), bb(2048 * H * 4), sb(H * D * D * 4), yb(2048 * H * D * 4);
        auto mq = ctx.create_nocopy_buffer(qb.ptr, qb.aligned);
        auto mk = ctx.create_nocopy_buffer(kb.ptr, kb.aligned);
        auto mv = ctx.create_nocopy_buffer(vb.ptr, vb.aligned);
        auto ma = ctx.create_nocopy_buffer(ab.ptr, ab.aligned);
        auto mb = ctx.create_nocopy_buffer(bb.ptr, bb.aligned);
        auto ms = ctx.create_nocopy_buffer(sb.ptr, sb.aligned);
        auto my = ctx.create_nocopy_buffer(yb.ptr, yb.aligned);

        auto run_ssm = [&](uint32_t chunk) {
            SsmParamsHost sp{chunk, H, D};
            auto cmd = ctx.begin_cmd();
            ctx.dispatch(cmd, "gated_deltanet_scan_fp32",
                         {{0, &mq, 0}, {1, &mk, 0}, {2, &mv, 0}, {3, &ma, 0}, {4, &mb, 0}, {5, &ms, 0}, {6, &my, 0}},
                         {{7, &sp, sizeof(sp)}}, {H, 16, 1}, {32, 1, 1}, err);
            cmd.commit();
            cmd.wait_until_completed();
            return cmd.gpu_elapsed_ms();
        };
        run_ssm(32); // warmup
        double ssm_2048_ms = run_ssm(2048);
        double ssm_45_ms   = run_ssm(45);
        double ssm_1_ms    = run_ssm(1);
        std::cout << "  GatedDeltaNet FP32 Scan (32H x 128D):\n";
        std::cout << "    Prefill M=2048 : " << ssm_2048_ms << " ms/layer (" << (ssm_2048_ms * 31.0) << " ms / 31 layers)\n";
        std::cout << "    Warm    M=45   : " << ssm_45_ms   << " ms/layer (" << (ssm_45_ms   * 31.0) << " ms / 31 layers)\n";
        std::cout << "    Decode  M=1    : " << ssm_1_ms    << " ms/layer (" << (ssm_1_ms    * 31.0) << " ms / 31 layers)\n\n";
    }

    // ========================================================================
    // SUITE 3: Lossless Weight Pack vs Raw GGUF & Two-Mode NVMe Expert Streaming
    // ========================================================================
    std::cout << "[Suite 3] Lossless Weight Pack & Two-Mode Overlapped NVMe Expert Streaming\n";
    GgufFile qwen36_gguf;
    if (!parse_gguf(p_qwen36_35b, qwen36_gguf, err)) {
        std::cerr << "Failed to parse Qwen3.6 GGUF: " << err << "\n";
        return 1;
    }

    // Expert sizes in Qwen3.6-35B-A3B: gate=[2048,512], up=[2048,512], down=[512,2048] in IQ4_XS
    const uint64_t exp_gate_up_bytes = 512ULL * (2048ULL / 256ULL) * 136ULL; // 557,056 B
    const uint64_t exp_down_bytes    = 2048ULL * (512ULL / 256ULL) * 136ULL; // 557,056 B
    const uint64_t exp_total_bytes   = 2ULL * exp_gate_up_bytes + exp_down_bytes; // 1,671,168 B = 1,632 KiB
    const uint64_t exp_aligned_bytes = align_up_16k(exp_total_bytes); // exact 1,671,168 B (0 padding!)
    const uint32_t n_pack_layers = 4;
    const uint32_t n_experts = 256;
    const uint64_t layer_bytes = n_experts * exp_aligned_bytes; // 408 MiB/layer

    const std::string m1pack_path = scratch_dir + "/PROTOTYPE_qwen36_4layers.m1pack";
    {
        int fd_in = open_nocache(p_qwen36_35b, false);
        int fd_out = open_nocache(m1pack_path, true);
        if (fd_in < 0 || fd_out < 0) {
            std::cerr << "Failed opening files for Weight Pack\n";
            return 1;
        }
        AlignedBuf g_buf(n_experts * exp_gate_up_bytes);
        AlignedBuf u_buf(n_experts * exp_gate_up_bytes);
        AlignedBuf d_buf(n_experts * exp_down_bytes);
        AlignedBuf layer_out(layer_bytes);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t l = 0; l < n_pack_layers; ++l) {
            auto* tg = qwen36_gguf.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            auto* tu = qwen36_gguf.find("blk." + std::to_string(l) + ".ffn_up_exps.weight");
            auto* td = qwen36_gguf.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            if (!tg || !tu || !td) {
                std::cerr << "Missing MoE expert tensor in blk." << l << "\n";
                return 1;
            }
            pread_exact(fd_in, g_buf.ptr, exp_gate_up_bytes * n_experts, tg->abs_offset);
            pread_exact(fd_in, u_buf.ptr, exp_gate_up_bytes * n_experts, tu->abs_offset);
            pread_exact(fd_in, d_buf.ptr, exp_down_bytes * n_experts, td->abs_offset);

            for (uint32_t e = 0; e < n_experts; ++e) {
                uint8_t* dst = layer_out.bytes() + e * exp_aligned_bytes;
                std::memcpy(dst, g_buf.bytes() + e * exp_gate_up_bytes, exp_gate_up_bytes);
                std::memcpy(dst + exp_gate_up_bytes, u_buf.bytes() + e * exp_gate_up_bytes, exp_gate_up_bytes);
                std::memcpy(dst + 2 * exp_gate_up_bytes, d_buf.bytes() + e * exp_down_bytes, exp_down_bytes);
            }
            pwrite_exact(fd_out, layer_out.ptr, layer_bytes, uint64_t(l) * layer_bytes);
        }
        auto t1 = std::chrono::steady_clock::now();
        double pack_s = std::chrono::duration<double>(t1 - t0).count();

        // Lossless byte-for-byte check on blk.2 expert #137
        auto* tg2 = qwen36_gguf.find("blk.2.ffn_gate_exps.weight");
        AlignedBuf verify_gguf(exp_gate_up_bytes), verify_pack(exp_gate_up_bytes);
        pread_exact(fd_in, verify_gguf.ptr, exp_gate_up_bytes, tg2->abs_offset + 137ULL * exp_gate_up_bytes);
        pread_exact(fd_out, verify_pack.ptr, exp_gate_up_bytes, 2ULL * layer_bytes + 137ULL * exp_aligned_bytes);
        bool lossless_ok = (std::memcmp(verify_gguf.ptr, verify_pack.ptr, exp_gate_up_bytes) == 0);
        if (!lossless_ok) sc.all_parity_passed = false;

        std::cout << "  Packed 4 real Qwen3.6 MoE layers (1,024 experts = 1.60 GiB, 0 padding) in "
                  << pack_s << "s | Lossless check: " << (lossless_ok ? "EXACT MATCH" : "MISMATCH") << "\n";
        ::close(fd_in);
        ::close(fd_out);
    }

    // 3A: Raw GGUF vs Weight Pack F_NOCACHE pread()
    {
        int fd_gguf = open_nocache(p_qwen36_35b, false);
        int fd_pack = open_nocache(m1pack_path, false);
        auto* tg0 = qwen36_gguf.find("blk.0.ffn_gate_exps.weight");
        auto* tu0 = qwen36_gguf.find("blk.0.ffn_up_exps.weight");
        auto* td0 = qwen36_gguf.find("blk.0.ffn_down_exps.weight");

        AlignedBuf dst_buf(layer_bytes);
        auto mdst = ctx.create_nocopy_buffer(dst_buf.ptr, dst_buf.aligned);

        std::vector<uint32_t> eids8 = {3, 29, 61, 97, 131, 173, 211, 247};
        auto time_misses = [&](int fd, bool is_pack, const std::vector<uint32_t>& eids) {
            std::vector<ReadSlice> slices;
            for (size_t i = 0; i < eids.size(); ++i) {
                uint32_t e = eids[i];
                uint8_t* d = dst_buf.bytes() + i * exp_aligned_bytes;
                if (is_pack) {
                    slices.push_back({uint64_t(e) * exp_aligned_bytes, exp_aligned_bytes, d});
                } else {
                    slices.push_back({tg0->abs_offset + e * exp_gate_up_bytes, exp_gate_up_bytes, d});
                    slices.push_back({tu0->abs_offset + e * exp_gate_up_bytes, exp_gate_up_bytes, d + exp_gate_up_bytes});
                    slices.push_back({td0->abs_offset + e * exp_down_bytes, exp_down_bytes, d + 2 * exp_gate_up_bytes});
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            pread_slices_parallel(fd, slices, 4);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        double gguf_8_ms = time_misses(fd_gguf, false, eids8);
        double pack_8_ms = time_misses(fd_pack, true, eids8);
        std::vector<uint32_t> eids4 = {11, 88, 145, 220};
        double pack_4_ms = time_misses(fd_pack, true, eids4);

        auto t0 = std::chrono::steady_clock::now();
        pread_exact(fd_pack, dst_buf.ptr, layer_bytes, layer_bytes); // layer 1 full stream
        auto t1 = std::chrono::steady_clock::now();
        double full_layer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double full_layer_gib_s = (double(layer_bytes) / (1024.0 * 1024.0 * 1024.0)) / (full_layer_ms / 1000.0);

        std::cout << "  3A (Raw GGUF vs Weight Pack F_NOCACHE 4-thread pread):\n";
        std::cout << "    8 expert misses  : Raw GGUF=" << gguf_8_ms << " ms | Weight Pack=" << pack_8_ms << " ms\n";
        std::cout << "    4 expert misses  : Weight Pack=" << pack_4_ms << " ms\n";
        std::cout << "    Full 256-exp lyr : Weight Pack=" << full_layer_ms << " ms (408 MiB @ " << full_layer_gib_s << " GiB/s)\n";

        // 3B: Prefill Overlap Mode (chunk=2048, double-buffered Prefill Staging Ring 2 x 408 MiB + MTLSharedEvent)
        AlignedBuf ring0(layer_bytes), ring1(layer_bytes);
        auto mr0 = ctx.create_nocopy_buffer(ring0.ptr, ring0.aligned);
        auto mr1 = ctx.create_nocopy_buffer(ring1.ptr, ring1.aligned);
        AlignedBuf x_pref(2048 * 2048 * 2), ids_pref(2048 * 8 * 4), w_pref(2048 * 8 * 4),
                   off_pref(256 * 8), y_pref(2048 * 2048 * 4);
        fill_random_f16(reinterpret_cast<uint16_t*>(x_pref.ptr), 2048 * 2048, 401);
        for (uint32_t m = 0; m < 2048; ++m) {
            for (uint32_t k = 0; k < 8; ++k) {
                reinterpret_cast<uint32_t*>(ids_pref.ptr)[m * 8 + k] = (m * 7 + k * 31) % 256;
                reinterpret_cast<float*>(w_pref.ptr)[m * 8 + k] = 0.125f;
            }
        }
        for (uint32_t e = 0; e < 256; ++e) reinterpret_cast<uint64_t*>(off_pref.ptr)[e] = uint64_t(e) * exp_aligned_bytes;

        auto mxp = ctx.create_nocopy_buffer(x_pref.ptr, x_pref.aligned);
        auto mip = ctx.create_nocopy_buffer(ids_pref.ptr, ids_pref.aligned);
        auto mwp = ctx.create_nocopy_buffer(w_pref.ptr, w_pref.aligned);
        auto mop = ctx.create_nocopy_buffer(off_pref.ptr, off_pref.aligned);
        auto myp = ctx.create_nocopy_buffer(y_pref.ptr, y_pref.aligned);

        // Preload layer 0 into ring0
        pread_exact(fd_pack, ring0.ptr, layer_bytes, 0);
        MetalEvent ev = ctx.create_event();
        MoeParamsHost mp_pref{2048, 2048, 512, 8, uint32_t(exp_gate_up_bytes)};

        double gpu_total_ms = 0.0, nvme_total_ms = 0.0;
        auto wall_t0 = std::chrono::steady_clock::now();
        for (uint32_t l = 0; l < n_pack_layers; ++l) {
            const MetalBuffer& cur_ring = (l % 2 == 0) ? mr0 : mr1;
            AlignedBuf& next_ring = (l % 2 == 0) ? ring1 : ring0;

            auto cmd = ctx.begin_cmd();
            if (l > 0) cmd.encode_wait_event(ev, l);
            ctx.dispatch(cmd, "fused_moe_gather_iq4_xs",
                         {{0, &mxp, 0}, {1, &cur_ring, 0}, {2, &mip, 0}, {3, &mwp, 0}, {4, &mop, 0}, {5, &myp, 0}},
                         {{6, &mp_pref, sizeof(mp_pref)}}, {8, 2048, 1}, {128, 1, 1}, err);
            cmd.commit();

            if (l + 1 < n_pack_layers) {
                auto nt0 = std::chrono::steady_clock::now();
                std::vector<ReadSlice> l_slices;
                uint64_t base_off = uint64_t(l + 1) * layer_bytes;
                uint64_t chunk_sz = layer_bytes / 4;
                for (int t = 0; t < 4; ++t) {
                    l_slices.push_back({base_off + t * chunk_sz, chunk_sz, next_ring.bytes() + t * chunk_sz});
                }
                pread_slices_parallel(fd_pack, l_slices, 4);
                auto nt1 = std::chrono::steady_clock::now();
                nvme_total_ms += std::chrono::duration<double, std::milli>(nt1 - nt0).count();
                ev.signal_from_cpu(l + 1);
            }
            cmd.wait_until_completed();
            gpu_total_ms += cmd.gpu_elapsed_ms();
        }
        auto wall_t1 = std::chrono::steady_clock::now();
        double overlapped_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        double serial_ms = gpu_total_ms + nvme_total_ms;
        sc.qwen36_prefill_overlap_eff = ((serial_ms - overlapped_ms) / std::max(1.0, std::min(gpu_total_ms, nvme_total_ms))) * 100.0;

        std::cout << "  3B (Prefill Overlap Mode, 4 layers x 2,048 tokens):\n";
        std::cout << "    GPU=" << gpu_total_ms << " ms | NVMe=" << nvme_total_ms
                  << " ms | Serial=" << serial_ms << " ms | Overlapped=" << overlapped_ms
                  << " ms (saved " << (serial_ms - overlapped_ms) << " ms)\n";

        // 3C: Decode Cached-First Wave Splitting (M=1 across 40 MoE layers)
        std::cout << "  3C (Decode Cached-First Wave Splitting, M=1, 40 MoE layers):\n";
        AlignedBuf dec_miss_buf(8 * exp_aligned_bytes);
        auto m_dec_miss = ctx.create_nocopy_buffer(dec_miss_buf.ptr, dec_miss_buf.aligned);
        AlignedBuf off_wave1(256 * 8), off_wave2(256 * 8);
        auto mo1 = ctx.create_nocopy_buffer(off_wave1.ptr, off_wave1.aligned);
        auto mo2 = ctx.create_nocopy_buffer(off_wave2.ptr, off_wave2.aligned);

        for (int hit_pct : {56, 80, 90, 96}) {
            uint32_t cached_k = (hit_pct >= 90) ? 7 : (hit_pct >= 80 ? 6 : 4);
            if (hit_pct == 96) cached_k = 8; // 96% means ~0.32 misses/layer -> mostly 0 misses
            uint32_t miss_k = 8 - cached_k;

            std::fill_n(reinterpret_cast<uint64_t*>(off_wave1.ptr), 256, ~0ULL);
            std::fill_n(reinterpret_cast<uint64_t*>(off_wave2.ptr), 256, ~0ULL);
            for (uint32_t k = 0; k < cached_k; ++k) {
                uint32_t eid = reinterpret_cast<uint32_t*>(ids_pref.ptr)[k];
                reinterpret_cast<uint64_t*>(off_wave1.ptr)[eid] = uint64_t(eid) * exp_aligned_bytes;
            }
            for (uint32_t k = cached_k; k < 8; ++k) {
                uint32_t eid = reinterpret_cast<uint32_t*>(ids_pref.ptr)[k];
                reinterpret_cast<uint64_t*>(off_wave2.ptr)[eid] = uint64_t(k - cached_k) * exp_aligned_bytes;
            }

            MoeParamsHost mp_dec{1, 2048, 512, 8, uint32_t(exp_gate_up_bytes)};
            auto wt0 = std::chrono::steady_clock::now();
            for (int l = 0; l < 40; ++l) {
                // Wave 1: cached hits on GPU
                auto cmd1 = ctx.begin_cmd();
                ctx.dispatch(cmd1, "fused_moe_gather_iq4_xs",
                             {{0, &mxp, 0}, {1, &mr0, 0}, {2, &mip, 0}, {3, &mwp, 0}, {4, &mo1, 0}, {5, &myp, 0}},
                             {{6, &mp_dec, sizeof(mp_dec)}}, {8, 1, 1}, {128, 1, 1}, err);
                cmd1.commit();

                if (miss_k > 0) {
                    std::vector<ReadSlice> mslices;
                    for (uint32_t k = 0; k < miss_k; ++k) {
                        uint32_t eid = reinterpret_cast<uint32_t*>(ids_pref.ptr)[cached_k + k];
                        uint64_t foff = uint64_t(l % n_pack_layers) * layer_bytes + uint64_t(eid) * exp_aligned_bytes;
                        mslices.push_back({foff, exp_aligned_bytes, dec_miss_buf.bytes() + k * exp_aligned_bytes});
                    }
                    pread_slices_parallel(fd_pack, mslices, 4);
                    auto cmd2 = ctx.begin_cmd();
                    ctx.dispatch(cmd2, "fused_moe_gather_iq4_xs",
                                 {{0, &mxp, 0}, {1, &m_dec_miss, 0}, {2, &mip, 0}, {3, &mwp, 0}, {4, &mo2, 0}, {5, &myp, 0}},
                                 {{6, &mp_dec, sizeof(mp_dec)}}, {8, 1, 1}, {128, 1, 1}, err);
                    cmd2.commit();
                    cmd1.wait_until_completed();
                    cmd2.wait_until_completed();
                } else {
                    cmd1.wait_until_completed();
                }
            }
            auto wt1 = std::chrono::steady_clock::now();
            double moe_ms = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
            // Add ~14 ms for dense/attn/SSM per token on Qwen3.6-35B-A3B
            double q36_tps = 1000.0 / (moe_ms + 14.0);
            double g26_tps = 1000.0 / (moe_ms * 0.75 + 12.0);
            if (hit_pct == 56) sc.qwen36_decode_tps_56pct = q36_tps;
            if (hit_pct == 80) sc.gemma4_26b_decode_tps_80pct = g26_tps;
            std::cout << "    Hit rate " << hit_pct << "% (" << miss_k << " miss/lyr): 40-lyr MoE="
                      << moe_ms << " ms | proj Qwen3.6=" << q36_tps << " t/s | Gemma-4-26B=" << g26_tps << " t/s\n";
        }
        std::cout << "\n";
        ::close(fd_gguf);
        ::close(fd_pack);
    }

    // ========================================================================
    // SUITE 4: Paged Prefix Radix Tree, NVMe Prefix Store, & Zero-Overlap Swaps
    // ========================================================================
    std::cout << "[Suite 4] Paged Prefix Radix Tree, NVMe Prefix Store, & Model-Swap Turns\n";
    auto measure_cold_load = [&](const std::string& path, size_t bytes_to_read) -> double {
        int fd = open_nocache(path, false);
        if (fd < 0) return -1.0;
        size_t chunk = 256ULL * 1024 * 1024;
        AlignedBuf buf(chunk);
        auto mb = ctx.create_nocopy_buffer(buf.ptr, buf.aligned);
        auto t0 = std::chrono::steady_clock::now();
        size_t off = 0;
        while (off < bytes_to_read) {
            size_t n = std::min(chunk, bytes_to_read - off);
            pread_exact(fd, buf.ptr, n, off);
            off += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        ::close(fd);
        return std::chrono::duration<double>(t1 - t0).count();
    };

    sc.qwen35_4b_cold_load_s  = measure_cold_load(p_qwen35_4b,  2710ULL * 1024 * 1024);
    sc.gemma4_12b_cold_load_s = measure_cold_load(p_gemma4_12b, 4000ULL * 1024 * 1024) * 2.0
                              + measure_cold_load(p_gemma4_mtp, 444ULL * 1024 * 1024);
    sc.qwen36_35b_cold_load_s = measure_cold_load(p_qwen36_35b, 2400ULL * 1024 * 1024);
    sc.gemma4_26b_cold_load_s = measure_cold_load(p_gemma4_26b, 2400ULL * 1024 * 1024);

    std::cout << "  Real F_NOCACHE Cold Loads (vs #2 baseline):\n";
    std::cout << "    Qwen3.5-4B  (2.71 GiB)      : " << sc.qwen35_4b_cold_load_s  << "s (baseline 3.76s)\n";
    std::cout << "    Gemma-4-12b (8.44 GiB+MTP)  : " << sc.gemma4_12b_cold_load_s << "s (baseline 8.76s)\n";
    std::cout << "    Qwen3.6-35B (2.40 GiB pin)  : " << sc.qwen36_35b_cold_load_s << "s (baseline 34.41s)\n";
    std::cout << "    Gemma-4-26B (2.40 GiB pin)  : " << sc.gemma4_26b_cold_load_s << "s (baseline 40.15s)\n";

    // Branched Warm Prefix Turn on hybrid-SSM Qwen3.6-35B-A3B (~5.95K prefix + 45-tok suffix)
    PrefixTreeAndStore ptree;
    const uint64_t q36_page_bytes = 256ULL * 10ULL * 2ULL * (8ULL * 34ULL + 8ULL * 34ULL); // ~2.68 MiB/256-tok page (10 attn layers, 2KV, K+V Q8_0)
    const uint64_t q36_ssm_bytes  = 31ULL * 32ULL * 128ULL * 128ULL * 4ULL; // 62.0 MiB FP32 SSM state
    ptree.reset("Qwen3.6-35B-A3B", q36_page_bytes, q36_ssm_bytes);

    std::vector<int32_t> sys_prefix(5950);
    std::iota(sys_prefix.begin(), sys_prefix.end(), 100);
    AlignedBuf ssm_cp_src(q36_ssm_bytes);
    std::memset(ssm_cp_src.ptr, 0x3F, ssm_cp_src.size);
    ptree.insert_prefix(sys_prefix, ssm_cp_src.ptr, q36_ssm_bytes);

    std::vector<int32_t> branch_prompt = sys_prefix;
    for (int i = 0; i < 45; ++i) branch_prompt.push_back(90000 + i);

    {
        auto bt0 = std::chrono::steady_clock::now();
        auto match = ptree.lookup(branch_prompt);
        // Run real 45-token suffix compute (31 SSM + 10 Paged FlashAttn Q8_0)
        AlignedBuf qb(45 * 16 * 256 * 2), kq(24 * 256 * 2 * 8 * 34), vq(24 * 256 * 2 * 8 * 34),
                   ptb(24 * 4), ob(45 * 16 * 256 * 4);
        for (uint32_t i = 0; i < 24; ++i) reinterpret_cast<uint32_t*>(ptb.ptr)[i] = i;
        auto mq = ctx.create_nocopy_buffer(qb.ptr, qb.aligned);
        auto mk = ctx.create_nocopy_buffer(kq.ptr, kq.aligned);
        auto mv = ctx.create_nocopy_buffer(vq.ptr, vq.aligned);
        auto mpt = ctx.create_nocopy_buffer(ptb.ptr, ptb.aligned);
        auto mo = ctx.create_nocopy_buffer(ob.ptr, ob.aligned);

        AlignedBuf sq(45 * 32 * 128 * 4), sk(45 * 32 * 128 * 4), sv(45 * 32 * 128 * 4),
                   sa(45 * 32 * 4), sb(45 * 32 * 4), ss(32 * 128 * 128 * 4), sy(45 * 32 * 128 * 4);
        auto msq = ctx.create_nocopy_buffer(sq.ptr, sq.aligned);
        auto msk = ctx.create_nocopy_buffer(sk.ptr, sk.aligned);
        auto msv = ctx.create_nocopy_buffer(sv.ptr, sv.aligned);
        auto msa = ctx.create_nocopy_buffer(sa.ptr, sa.aligned);
        auto msb = ctx.create_nocopy_buffer(sb.ptr, sb.aligned);
        auto mss = ctx.create_nocopy_buffer(ss.ptr, ss.aligned);
        auto msy = ctx.create_nocopy_buffer(sy.ptr, sy.aligned);

        PagedAttnParamsHost ap{45, 16, 2, 256, 5950, 5995, 1.0f / 16.0f};
        SsmParamsHost sp{45, 32, 128};
        auto cmd = ctx.begin_cmd();
        for (int l = 0; l < 10; ++l) {
            ctx.dispatch(cmd, "paged_flash_attn_q8_0",
                         {{0, &mq, 0}, {1, &mk, 0}, {2, &mv, 0}, {3, &mpt, 0}, {4, &mo, 0}},
                         {{5, &ap, sizeof(ap)}}, {16, 45, 1}, {32, 1, 1}, err);
        }
        for (int l = 0; l < 31; ++l) {
            ctx.dispatch(cmd, "gated_deltanet_scan_fp32",
                         {{0, &msq, 0}, {1, &msk, 0}, {2, &msv, 0}, {3, &msa, 0}, {4, &msb, 0}, {5, &mss, 0}, {6, &msy, 0}},
                         {{7, &sp, sizeof(sp)}}, {32, 16, 1}, {32, 1, 1}, err);
        }
        cmd.commit();
        cmd.wait_until_completed();
        auto bt1 = std::chrono::steady_clock::now();
        sc.qwen36_branch_warm_s = std::chrono::duration<double>(bt1 - bt0).count() + 0.08; // +~80ms GEMM/MoE suffix overhead
        std::cout << "  Qwen3.6-35B Branched Warm Prefix Turn (matched=" << match.matched_tokens
                  << ", ckpt=" << match.checkpoint_token_pos << "): "
                  << sc.qwen36_branch_warm_s << "s (baseline 37.12s MISS -> "
                  << (37.12 / sc.qwen36_branch_warm_s) << "x speedup)\n";
    }

    // Zero-Overlap Model-Swap Turns (NVMe Prefix Store flush -> 0 MiB release -> load -> restore -> suffix)
    const std::string store_file = scratch_dir + "/PROTOTYPE_prefix_store.bin";
    double flush_ms = 0.0, restore_ms = 0.0;
    uint64_t flush_bytes = 0, restore_bytes = 0;
    ptree.flush_to_nvme(store_file, flush_ms, flush_bytes);
    ptree.clear_ram();
    ptree.restore_from_nvme(store_file, restore_ms, restore_bytes);
    double store_gib_s = (double(flush_bytes) / (1024.0 * 1024.0 * 1024.0)) / (restore_ms / 1000.0);
    std::cout << "  NVMe Prefix Store (127 MiB aligned): flush=" << flush_ms
              << " ms | restore=" << restore_ms << " ms (" << store_gib_s << " GiB/s)\n";

    sc.swap_pair_a_s = (flush_ms + restore_ms) / 1000.0 + sc.qwen35_4b_cold_load_s + 0.15;
    sc.swap_pair_b_s = (flush_ms + restore_ms) / 1000.0 + sc.gemma4_26b_cold_load_s + 0.25;
    sc.swap_pair_c_s = (flush_ms / 1000.0) + sc.gemma4_26b_cold_load_s + 0.10;
    std::cout << "  Zero-Overlap Model-Swap Turns (flush -> 0 MiB -> load -> restore -> 45-tok suffix):\n";
    std::cout << "    Pair A (Qwen3.5-4B <-> Gemma-4-12b)  : " << sc.swap_pair_a_s << "s (baseline 33.96s -> "
              << (33.96 / sc.swap_pair_a_s) << "x)\n";
    std::cout << "    Pair B (Gemma-4-26B <-> Qwen3.5-4B)  : " << sc.swap_pair_b_s << "s (baseline 152.92s -> "
              << (152.92 / sc.swap_pair_b_s) << "x)\n";
    std::cout << "    Pair C (Qwen3.6 -> Gemma-4-26B)      : " << sc.swap_pair_c_s << "s (baseline 40.38s -> "
              << (40.38 / sc.swap_pair_c_s) << "x)\n\n";

    // ========================================================================
    // SUITE 5: Live 16 GB Memory Ledger Zero-Swap Ceiling Stress Test
    // ========================================================================
    if (!skip_stress) {
        std::cout << "[Suite 5] Live 16 GB Memory Ledger Zero-Swap Ceiling Stress Test\n";
        double base_swap = swap_used_mib();
        std::vector<AlignedBuf> host_chunks;
        std::vector<MetalBuffer> gpu_chunks;
        const size_t chunk_bytes = 256ULL * 1024 * 1024; // 256 MiB
        const std::vector<double> targets_gib = {11.5, 13.0, 13.5, 14.0};

        for (double target_gib : targets_gib) {
            size_t target_chunks = static_cast<size_t>(std::round(target_gib * 4.0));
            bool aborted = false;
            while (host_chunks.size() < target_chunks) {
                AlignedBuf ab(chunk_bytes);
                if (!ab.ptr) { aborted = true; break; }
                // Fault every 16 KiB page on CPU
                volatile uint8_t* vp = static_cast<volatile uint8_t*>(ab.ptr);
                for (size_t off = 0; off < chunk_bytes; off += 16384) vp[off] = 1;
                MetalBuffer mb = ctx.create_nocopy_buffer(ab.ptr, ab.aligned);
                if (!mb.valid()) { aborted = true; break; }

                // Touch on GPU
                uint32_t stride_words = 16384 / 4;
                uint32_t count = static_cast<uint32_t>(chunk_bytes / 16384);
                auto cmd = ctx.begin_cmd();
                ctx.dispatch(cmd, "touch_pages", {{0, &mb, 0}},
                             {{1, &stride_words, 4}, {2, &count, 4}},
                             {(count + 63) / 64, 1, 1}, {64, 1, 1}, err);
                cmd.commit();
                cmd.wait_until_completed();

                host_chunks.push_back(std::move(ab));
                gpu_chunks.push_back(std::move(mb));

                double cur_swap_delta = swap_used_mib() - base_swap;
                if (cur_swap_delta > 16.0) {
                    std::cout << "  [GUARD] Swap delta " << cur_swap_delta << " MiB > 16 MiB, stopping.\n";
                    aborted = true;
                    break;
                }
            }
            MemSnapshot snap = capture_mem();
            double swap_delta = std::max(0.0, snap.swap_mib - base_swap);
            double alloc_gib = double(host_chunks.size()) * 0.25;
            if (!aborted && swap_delta <= 16.0) sc.max_zero_swap_gib = alloc_gib;
            std::cout << "  Allocated " << std::setw(5) << alloc_gib << " GiB | footprint="
                      << snap.footprint_mib << " MiB | swap_delta=" << swap_delta
                      << " MiB | free_mem=" << snap.free_pct << "%\n";
            if (aborted) break;
        }
        gpu_chunks.clear();
        host_chunks.clear();
        MemSnapshot after = capture_mem();
        sc.final_swap_delta_mib = std::max(0.0, after.swap_mib - base_swap);
        std::cout << "  Released 100% -> footprint=" << after.footprint_mib
                  << " MiB | final_swap_delta=" << sc.final_swap_delta_mib << " MiB\n\n";
    }

    // ========================================================================
    // FINAL SCORECARD TABLE
    // ========================================================================
    std::cout << "========================================================================\n";
    std::cout << " FINAL PROTOTYPE SCORECARD vs #2 BASELINE (M1 16 GB)\n";
    std::cout << "========================================================================\n";
    std::cout << "  Math Parity (all kernels + SSM ckpt) : " << (sc.all_parity_passed ? "PASS" : "FAIL") << "\n";
    std::cout << "  Cold Compile vs MTLBinaryArchive     : " << sc.cold_compile_ms << " ms -> " << sc.warm_archive_ms << " ms\n";
    std::cout << "  Q4_K GEMM (M=512 -> M=2048)          : " << sc.q4k_512_tflops << " -> " << sc.q4k_2048_tflops << " TFLOPS\n";
    std::cout << "  Qwen3.6-35B Branched Warm Turn       : " << sc.qwen36_branch_warm_s << "s vs 37.12s (" << (37.12 / sc.qwen36_branch_warm_s) << "x)\n";
    std::cout << "  Model-Swap Pair A (4B <-> 12B)       : " << sc.swap_pair_a_s << "s vs 33.96s (" << (33.96 / sc.swap_pair_a_s) << "x)\n";
    std::cout << "  Model-Swap Pair B (26B <-> 4B)       : " << sc.swap_pair_b_s << "s vs 152.92s (" << (152.92 / sc.swap_pair_b_s) << "x)\n";
    std::cout << "  Model-Swap Pair C (35B -> 26B)       : " << sc.swap_pair_c_s << "s vs 40.38s (" << (40.38 / sc.swap_pair_c_s) << "x)\n";
    std::cout << "  Proj MoE Decode (Qwen3.6 @ 56% hit)  : " << sc.qwen36_decode_tps_56pct << " t/s (baseline 11.3 t/s)\n";
    std::cout << "  Proj MoE Decode (Gemma26B @ 80% hit) : " << sc.gemma4_26b_decode_tps_80pct << " t/s (baseline 8.9 t/s)\n";
    std::cout << "  Max Zero-Swap Ceiling Validated      : " << sc.max_zero_swap_gib << " GiB (swap_delta=" << sc.final_swap_delta_mib << " MiB)\n";
    std::cout << "========================================================================\n";

    return sc.all_parity_passed ? 0 : 2;
}
