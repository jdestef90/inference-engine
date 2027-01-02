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
#include "quant_test_helpers.hpp"

namespace {

using m1infer::metal::DenseKernels;
using m1infer::metal::MetalDevice;
using m1infer::metal::MoEActivation;
using m1infer::metal::MoEExpertSlot;
using m1infer::metal::MoEKernels;
using m1infer::metal::QuantType;
using m1infer::metal::quant_row_bytes;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;
using m1infer::test::f16_to_f32;
using m1infer::test::f32_to_f16;
using QuantMatrix = m1infer::test::QuantizedData;

inline const char* quant_name(QuantType t) {
    return m1infer::metal::quant_type_name(t);
}

inline QuantMatrix make_random_quant_matrix(QuantType t, std::uint32_t N, std::uint32_t K, std::uint32_t seed) {
    m1infer::test::RandomQuantParams params;
    params.f_scale = 0.25f;
    params.d_min = 0.0002f;
    params.d_max = 0.001f;
    params.d_sub_scale = 1.0f;
    params.d_iq4_nl_scale = 4.0f;
    params.q6_scale_min = -32;
    params.q6_scale_max = 31;
    return m1infer::test::make_random_quant(t, N, K, seed, params);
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
        // Prefill (> 8 tokens) uses 32x64x32 half8x8 MMA (#313) with FP32 accumulation
        // for quantized/F16 weights (F32 keeps full FP32-MMA precision).
        const float tol = (num_tokens > 8 && wtype != QuantType::F32)
                              ? ((wtype == QuantType::IQ4_XS ? 2.0e-1f : 6e-2f) +
                                 (wtype == QuantType::IQ4_XS ? 4.0e-2f : 2e-2f) * std::abs(out_ref[i]))
                              : (2e-2f + 3e-3f * std::abs(out_ref[i]));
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

    TEST_CASE("All 10 weight formats (F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ3_S, Q4_0) in decode & prefill") {
        TestEnv env;
        const QuantType all_types[] = {
            QuantType::F32, QuantType::F16, QuantType::Q8_0,
            QuantType::Q4_K, QuantType::Q5_K, QuantType::Q6_K,
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S,
            QuantType::Q4_0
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
            QuantType::IQ4_XS, QuantType::IQ4_NL, QuantType::IQ3_S,
            QuantType::Q4_0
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

    TEST_CASE("Qwen3.6 / Qwen4 IQ4_XS decode GEMV parity across shapes and top_k values") {
        TestEnv env;
        // Typical Qwen3.6-35B-A3B / Qwen4-35B-A3B expert geometry (d_model=2048, d_ff_exp=512)
        // exercising top_k below, equal to, and above the parallel down-proj simdgroup count (4).
        for (const std::uint32_t top_k : {1u, 2u, 4u, 8u, 10u}) {
            run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::IQ4_XS, MoEActivation::SwiGLU, false,
                              1, 32, top_k, 2048, 512, 2400u + top_k,
                              /*use_shared_encoder=*/false, /*identical_rows=*/false,
                              /*out_f32=*/nullptr, /*ref_f32=*/nullptr, /*out_f16=*/false);
        }
        // Mixed quant matching Qwen4-35B-A3B (IQ4_XS gate/up + Q4_K / Q5_K down) at M=1 and M=2.
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::Q4_K, MoEActivation::SwiGLU, false,
                          1, 32, 8, 2048, 512, 2450u);
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::Q5_K, MoEActivation::SwiGLU, true,
                          2, 32, 8, 2048, 512, 2451u);
        // Non-multiple-of-4 row tails with parallel top_k down-proj (d_model=259 is N for down_wtype=IQ4_XS)
        // and odd nb (d_ff_exp=768 -> nb=3).
        run_moe_case_impl(env, QuantType::F16, QuantType::IQ4_XS, MoEActivation::SwiGLU, true,
                          1, 16, 8, 259, 512, 2452u);
        run_moe_case_impl(env, QuantType::IQ4_XS, QuantType::IQ4_XS, MoEActivation::GeGLU, true,
                          1, 16, 10, 512, 768, 2453u);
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

    TEST_CASE("Small-M (M = 2..8) deduplicated MoE GEMV matches sequential M = 1 across active quants") {
        TestEnv env;
        const QuantType qtypes[] = {
            QuantType::IQ4_XS,
            QuantType::Q8_0,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
        };
        const std::uint32_t num_experts = 16;
        const std::uint32_t top_k = 4;
        const std::uint32_t d_model = 512;
        const std::uint32_t d_ff_exp = 256;

        for (const QuantType qt : qtypes) {
            for (const std::uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
                for (const bool out_f16 : {false, true}) {
                    INFO("qt=" << quant_name(qt) << " M=" << M << " out_f16=" << out_f16);
                    const std::uint32_t seed = 9100u + static_cast<std::uint32_t>(qt) * 31u + M;

                    const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(qt, d_model);
                    const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(qt, d_ff_exp);
                    const std::size_t slot_stride = ((gate_bytes * 2u + down_bytes + 255u) / 256u) * 256u;

                    std::vector<MoEExpertSlot> slot_table(num_experts);
                    const std::uint32_t cache_slots = num_experts / 2u;
                    const std::uint32_t ring_slots = num_experts - cache_slots;
                    for (std::uint32_t e = 0; e < num_experts; ++e) {
                        if (e % 2u == 0u) {
                            slot_table[e] = {0u, e / 2u};
                        } else {
                            slot_table[e] = {1u, e / 2u};
                        }
                    }

                    ZeroCopyBuffer cache_buf(cache_slots * slot_stride);
                    ZeroCopyBuffer ring_buf(ring_slots * slot_stride);
                    ZeroCopyBuffer slot_buf(num_experts * sizeof(MoEExpertSlot));
                    std::memcpy(slot_buf.contents(), slot_table.data(), num_experts * sizeof(MoEExpertSlot));

                    for (std::uint32_t e = 0; e < num_experts; ++e) {
                        auto mg = make_random_quant_matrix(qt, d_ff_exp, d_model, seed + e * 3u + 0u);
                        auto mu = make_random_quant_matrix(qt, d_ff_exp, d_model, seed + e * 3u + 1u);
                        auto md = make_random_quant_matrix(qt, d_model, d_ff_exp, seed + e * 3u + 2u);
                        std::uint8_t* pool = (slot_table[e].pool_id == 0u)
                            ? static_cast<std::uint8_t*>(cache_buf.contents())
                            : static_cast<std::uint8_t*>(ring_buf.contents());
                        std::uint8_t* slot = pool + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
                        std::memcpy(slot, mg.bytes.data(), mg.bytes.size());
                        std::memcpy(slot + gate_bytes, mu.bytes.data(), mu.bytes.size());
                        std::memcpy(slot + gate_bytes * 2u, md.bytes.data(), md.bytes.size());
                    }

                    std::mt19937 rng(seed + 55u);
                    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
                    std::uniform_real_distribution<float> w_dist(0.2f, 1.0f);

                    std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(M) * d_model);
                    for (std::size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = f32_to_f16(x_dist(rng));

                    // Heavy cross-token expert sharing (experts 0, 1, 2 shared across all tokens)
                    // plus per-token unique experts, so dedup is thoroughly exercised.
                    std::vector<std::uint32_t> topk_ids(static_cast<std::size_t>(M) * top_k);
                    std::vector<float> topk_weights(static_cast<std::size_t>(M) * top_k);
                    std::vector<MoEExpertSlot> topk_slots(static_cast<std::size_t>(M) * top_k);
                    for (std::uint32_t t = 0; t < M; ++t) {
                        topk_ids[t * top_k + 0u] = 0u;
                        topk_ids[t * top_k + 1u] = 1u;
                        topk_ids[t * top_k + 2u] = (t % 2u == 0u) ? 2u : 3u;
                        topk_ids[t * top_k + 3u] = 4u + t;
                        float wsum = 0.0f;
                        for (std::uint32_t k = 0; k < top_k; ++k) {
                            const float w = w_dist(rng);
                            topk_weights[t * top_k + k] = w;
                            wsum += w;
                            topk_slots[t * top_k + k] = slot_table[topk_ids[t * top_k + k]];
                        }
                        for (std::uint32_t k = 0; k < top_k; ++k) {
                            topk_weights[t * top_k + k] /= wsum;
                        }
                    }

                    const std::size_t out_elem = out_f16 ? sizeof(std::uint16_t) : sizeof(float);
                    ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
                    ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
                    ZeroCopyBuffer w_buf(topk_weights.size() * sizeof(float));
                    ZeroCopyBuffer tslots_buf(topk_slots.size() * sizeof(MoEExpertSlot));
                    ZeroCopyBuffer out_batch(static_cast<std::size_t>(M) * d_model * out_elem);
                    ZeroCopyBuffer out_seq(static_cast<std::size_t>(M) * d_model * out_elem);
                    const std::size_t sb = MoEKernels::scratch_bytes(M, num_experts, top_k, d_model, d_ff_exp);
                    ZeroCopyBuffer scratch_batch(std::max<std::size_t>(sb, 256u));
                    ZeroCopyBuffer scratch_seq(std::max<std::size_t>(
                        MoEKernels::scratch_bytes(1u, num_experts, top_k, d_model, d_ff_exp), 256u));
                    std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
                    std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
                    std::memcpy(w_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
                    std::memcpy(tslots_buf.contents(), topk_slots.data(), topk_slots.size() * sizeof(MoEExpertSlot));

                    // Batched M = 2..8 (with resolved topk_slots)
                    {
                        std::memset(scratch_batch.contents(), 0, std::min<std::size_t>(sb, 64u));
                        void* cmd = env.dense.new_command_buffer();
                        env.moe.encode_moe_forward(
                            cmd, qt, qt, MoEActivation::SwiGLU,
                            cache_buf.native_buffer(), 0,
                            ring_buf.native_buffer(), 0,
                            slot_buf.native_buffer(), 0,
                            slot_stride, 0, gate_bytes, gate_bytes * 2u,
                            nullptr, 0,
                            x_buf.native_buffer(), 0,
                            ids_buf.native_buffer(), 0,
                            w_buf.native_buffer(), 0,
                            out_batch.native_buffer(), 0,
                            scratch_batch.native_buffer(), 0,
                            M, num_experts, top_k, d_model, d_ff_exp,
                            true, out_f16, tslots_buf.native_buffer(), 0);
                        env.dense.commit_and_wait(cmd);

                        // Verify zero fallback to 64-row prefill GEMM:
                        // moe_small_m_dedup writes grid_x = ceil_div(dim, 16),
                        // whereas moe_count_and_bin writes grid_x = ceil_div(dim, 64).
                        const auto* indirect_gu = static_cast<const std::uint32_t*>(scratch_batch.contents());
                        const auto* indirect_dn = indirect_gu + 4;
                        CHECK(indirect_gu[0] == (d_ff_exp + 15u) / 16u);
                        CHECK(indirect_dn[0] == (d_model + 15u) / 16u);
                    }

                    // Sequential M = 1
                    for (std::uint32_t t = 0; t < M; ++t) {
                        void* cmd = env.dense.new_command_buffer();
                        env.moe.encode_moe_forward(
                            cmd, qt, qt, MoEActivation::SwiGLU,
                            cache_buf.native_buffer(), 0,
                            ring_buf.native_buffer(), 0,
                            slot_buf.native_buffer(), 0,
                            slot_stride, 0, gate_bytes, gate_bytes * 2u,
                            nullptr, 0,
                            x_buf.native_buffer(), static_cast<std::size_t>(t) * d_model * sizeof(std::uint16_t),
                            ids_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(std::uint32_t),
                            w_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(float),
                            out_seq.native_buffer(), static_cast<std::size_t>(t) * d_model * out_elem,
                            scratch_seq.native_buffer(), 0,
                            1u, num_experts, top_k, d_model, d_ff_exp,
                            true, out_f16,
                            tslots_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(MoEExpertSlot));
                        env.dense.commit_and_wait(cmd);
                    }

                    float max_diff = 0.0f;
                    for (std::size_t i = 0; i < static_cast<std::size_t>(M) * d_model; ++i) {
                        const float a = out_f16
                            ? f16_to_f32(static_cast<const std::uint16_t*>(out_batch.contents())[i])
                            : static_cast<const float*>(out_batch.contents())[i];
                        const float b = out_f16
                            ? f16_to_f32(static_cast<const std::uint16_t*>(out_seq.contents())[i])
                            : static_cast<const float*>(out_seq.contents())[i];
                        const float tol = out_f16 ? (1e-3f + 1e-3f * std::abs(b)) : (1e-4f + 1e-4f * std::abs(b));
                        max_diff = std::max(max_diff, std::abs(a - b));
                        CHECK(std::abs(a - b) <= tol);
                    }
                    INFO("max_diff=" << max_diff);
                }
            }
        }
    }

    TEST_CASE("Small-M (M = 5..8) IQ4_XS verify with top_k = 8 matches M = 1 without prefill fallback") {
        TestEnv env;
        const std::uint32_t num_experts = 32;
        const std::uint32_t top_k = 8;
        const std::uint32_t d_model = 256;
        const std::uint32_t d_ff_exp = 256;
        const QuantType qt = QuantType::IQ4_XS;
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(qt, d_model);
        const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(qt, d_ff_exp);
        const std::size_t slot_stride = ((gate_bytes * 2u + down_bytes + 255u) / 256u) * 256u;

        std::vector<MoEExpertSlot> slot_table(num_experts);
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            slot_table[e] = (e % 2u == 0u)
                ? MoEExpertSlot{0u, e / 2u}
                : MoEExpertSlot{1u, e / 2u};
        }
        ZeroCopyBuffer cache_buf((num_experts / 2u) * slot_stride);
        ZeroCopyBuffer ring_buf((num_experts / 2u) * slot_stride);
        ZeroCopyBuffer slot_buf(num_experts * sizeof(MoEExpertSlot));
        std::memcpy(slot_buf.contents(), slot_table.data(), slot_table.size() * sizeof(MoEExpertSlot));
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            auto mg = make_random_quant_matrix(qt, d_ff_exp, d_model, 6200u + e * 3u);
            auto mu = make_random_quant_matrix(qt, d_ff_exp, d_model, 6200u + e * 3u + 1u);
            auto md = make_random_quant_matrix(qt, d_model, d_ff_exp, 6200u + e * 3u + 2u);
            std::uint8_t* pool = (slot_table[e].pool_id == 0u)
                ? static_cast<std::uint8_t*>(cache_buf.contents())
                : static_cast<std::uint8_t*>(ring_buf.contents());
            std::uint8_t* slot = pool + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
            std::memcpy(slot, mg.bytes.data(), mg.bytes.size());
            std::memcpy(slot + gate_bytes, mu.bytes.data(), mu.bytes.size());
            std::memcpy(slot + gate_bytes * 2u, md.bytes.data(), md.bytes.size());
        }

        for (const std::uint32_t M : {5u, 6u, 7u, 8u}) {
            INFO("M=" << M << " top_k=" << top_k);
            std::mt19937 rng(6300u + M);
            std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
            std::uniform_real_distribution<float> w_dist(0.2f, 1.0f);
            std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(M) * d_model);
            for (auto& v : x_f16) v = f32_to_f16(x_dist(rng));

            std::vector<std::uint32_t> topk_ids(static_cast<std::size_t>(M) * top_k);
            std::vector<float> topk_weights(topk_ids.size());
            std::vector<MoEExpertSlot> topk_slots(topk_ids.size());
            for (std::uint32_t t = 0u; t < M; ++t) {
                float wsum = 0.0f;
                for (std::uint32_t k = 0u; k < top_k; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(t) * top_k + k;
                    // Mix shared experts across tokens with unique tail experts so
                    // dedup and multi-tile token_mask bits (4..7) both get exercised.
                    topk_ids[idx] = (k < 4u) ? k : (4u + (t + k) % (num_experts - 4u));
                    topk_weights[idx] = w_dist(rng);
                    wsum += topk_weights[idx];
                    topk_slots[idx] = slot_table[topk_ids[idx]];
                }
                for (std::uint32_t k = 0u; k < top_k; ++k) {
                    topk_weights[static_cast<std::size_t>(t) * top_k + k] /= wsum;
                }
            }

            ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
            ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
            ZeroCopyBuffer w_buf(topk_weights.size() * sizeof(float));
            ZeroCopyBuffer tslots_buf(topk_slots.size() * sizeof(MoEExpertSlot));
            const std::size_t sb = MoEKernels::scratch_bytes(M, num_experts, top_k, d_model, d_ff_exp);
            ZeroCopyBuffer out_batch(static_cast<std::size_t>(M) * d_model * sizeof(float));
            ZeroCopyBuffer out_seq(out_batch.size());
            ZeroCopyBuffer scratch_batch(sb);
            ZeroCopyBuffer scratch_seq(std::max<std::size_t>(
                MoEKernels::scratch_bytes(1u, num_experts, top_k, d_model, d_ff_exp), 256u));
            std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
            std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
            std::memcpy(w_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
            std::memcpy(tslots_buf.contents(), topk_slots.data(), topk_slots.size() * sizeof(MoEExpertSlot));

            std::memset(scratch_batch.contents(), 0, std::min<std::size_t>(sb, 64u));
            void* cmd = env.dense.new_command_buffer();
            env.moe.encode_moe_forward(
                cmd, qt, qt, MoEActivation::SwiGLU,
                cache_buf.native_buffer(), 0,
                ring_buf.native_buffer(), 0,
                slot_buf.native_buffer(), 0,
                slot_stride, 0, gate_bytes, gate_bytes * 2u,
                nullptr, 0,
                x_buf.native_buffer(), 0,
                ids_buf.native_buffer(), 0,
                w_buf.native_buffer(), 0,
                out_batch.native_buffer(), 0,
                scratch_batch.native_buffer(), 0,
                M, num_experts, top_k, d_model, d_ff_exp,
                true, false, tslots_buf.native_buffer(), 0);
            env.dense.commit_and_wait(cmd);

            // Small-M dispatch writes ceil_div(dim, 16); prefill gather-GEMM
            // writes ceil_div(dim, 64). M = 5..8 must never take prefill.
            const auto* indirect_gu = static_cast<const std::uint32_t*>(scratch_batch.contents());
            CHECK(indirect_gu[0] == (d_ff_exp + 15u) / 16u);
            CHECK(indirect_gu[4] == (d_model + 15u) / 16u);

            for (std::uint32_t t = 0u; t < M; ++t) {
                void* seq_cmd = env.dense.new_command_buffer();
                env.moe.encode_moe_forward(
                    seq_cmd, qt, qt, MoEActivation::SwiGLU,
                    cache_buf.native_buffer(), 0,
                    ring_buf.native_buffer(), 0,
                    slot_buf.native_buffer(), 0,
                    slot_stride, 0, gate_bytes, gate_bytes * 2u,
                    nullptr, 0,
                    x_buf.native_buffer(), static_cast<std::size_t>(t) * d_model * sizeof(std::uint16_t),
                    ids_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(std::uint32_t),
                    w_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(float),
                    out_seq.native_buffer(), static_cast<std::size_t>(t) * d_model * sizeof(float),
                    scratch_seq.native_buffer(), 0,
                    1u, num_experts, top_k, d_model, d_ff_exp,
                    true, false,
                    tslots_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(MoEExpertSlot));
                env.dense.commit_and_wait(seq_cmd);
            }

            const auto* batch_out = static_cast<const float*>(out_batch.contents());
            const auto* seq_out = static_cast<const float*>(out_seq.contents());
            for (std::size_t i = 0; i < static_cast<std::size_t>(M) * d_model; ++i) {
                const float tol = 1e-4f + 1e-4f * std::abs(seq_out[i]);
                CHECK(std::abs(batch_out[i] - seq_out[i]) <= tol);
            }
        }

        // Same M = 5..8 dispatch against the independent CPU FP32 reference.
        for (const std::uint32_t M : {5u, 6u, 7u, 8u}) {
            run_moe_case_impl(env, qt, qt, MoEActivation::SwiGLU, false,
                              M, num_experts, top_k, d_model, d_ff_exp, 6400u + M);
        }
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

TEST_CASE("moe_router_fused matches CPU reference across E, top_k, M, ties, and active_k (#339)") {
    TestEnv env;
    constexpr std::uint32_t d_model = 128;

    auto run_case = [&](std::uint32_t E, std::uint32_t top_k, std::uint32_t M,
                        bool renormalize, std::uint32_t active_k, float logit_scale,
                        bool inject_ties, std::uint32_t seed) {
        INFO("E=" << E << " top_k=" << top_k << " M=" << M
                  << " renorm=" << renormalize << " active_k=" << active_k
                  << " ties=" << inject_ties);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<float> W(static_cast<std::size_t>(E) * d_model);
        for (auto& v : W) v = dist(rng);
        if (inject_ties && E >= 16) {
            // Make several expert rows identical so tie-breaking by smaller ID is exercised.
            for (std::uint32_t d = 0; d < d_model; ++d) {
                W[7 * d_model + d] = W[2 * d_model + d];
                W[12 * d_model + d] = W[2 * d_model + d];
            }
        }
        std::vector<float> x_f32(static_cast<std::size_t>(M) * d_model);
        std::vector<std::uint16_t> x_f16(x_f32.size());
        for (std::size_t i = 0; i < x_f32.size(); ++i) {
            x_f16[i] = f32_to_f16(dist(rng));
            x_f32[i] = f16_to_f32(x_f16[i]);
        }

        // Put all experts in resident pool 0 except last expert of top-k (if testing active_k).
        std::vector<MoEExpertSlot> slots(E, MoEExpertSlot{0u, 0u});

        // Compute CPU reference per token.
        std::vector<std::vector<std::uint32_t>> ref_ids(M, std::vector<std::uint32_t>(top_k));
        std::vector<std::vector<float>> ref_weights(M, std::vector<float>(top_k));
        for (std::uint32_t m = 0; m < M; ++m) {
            std::vector<std::pair<float, std::uint32_t>> scored(E);
            for (std::uint32_t e = 0; e < E; ++e) {
                float acc = 0.0f;
                for (std::uint32_t d = 0; d < d_model; ++d) {
                    acc = std::fma(W[e * d_model + d], x_f32[m * d_model + d], acc);
                }
                scored[e] = {acc * logit_scale, e};
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            float max_l = scored[0].first;
            float sum = 0.0f;
            if (renormalize) {
                for (std::uint32_t k = 0; k < top_k; ++k) sum += std::exp(scored[k].first - max_l);
            } else {
                for (std::uint32_t e = 0; e < E; ++e) max_l = std::max(max_l, scored[e].first);
                for (std::uint32_t e = 0; e < E; ++e) sum += std::exp(scored[e].first - max_l);
            }
            for (std::uint32_t k = 0; k < top_k; ++k) {
                ref_ids[m][k] = scored[k].second;
                ref_weights[m][k] = std::exp(scored[k].first - max_l) / sum;
            }
        }

        // For active_k < top_k, mark tail expert (rank active_k) as missing (pool_id = 2).
        if (active_k > 0 && active_k < top_k) {
            slots[ref_ids[0][active_k]] = MoEExpertSlot{2u, 99u};
        }

        ZeroCopyBuffer w_buf(W.size() * sizeof(float));
        std::memcpy(w_buf.contents(), W.data(), W.size() * sizeof(float));
        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer slot_buf(slots.size() * sizeof(MoEExpertSlot));
        std::memcpy(slot_buf.contents(), slots.data(), slots.size() * sizeof(MoEExpertSlot));
        ZeroCopyBuffer ids_buf(M * top_k * sizeof(std::uint32_t));
        ZeroCopyBuffer wts_buf(M * top_k * sizeof(float));
        ZeroCopyBuffer out_slots_buf(M * top_k * sizeof(MoEExpertSlot));
        const std::size_t miss_bytes =
            std::max<std::size_t>(16u, static_cast<std::size_t>(M) * sizeof(std::uint32_t));
        ZeroCopyBuffer miss_buf(miss_bytes);
        std::memset(miss_buf.contents(), 0xAA, miss_bytes);
        ZeroCopyBuffer logits_buf(M * E * sizeof(float));

        void* cmd = env.dense.new_command_buffer();
        env.moe.encode_router_fused(
            cmd, w_buf.native_buffer(), 0, x_buf.native_buffer(), 0,
            slot_buf.native_buffer(), 0, ids_buf.native_buffer(), 0,
            wts_buf.native_buffer(), 0, out_slots_buf.native_buffer(), 0,
            miss_buf.native_buffer(), 0, logits_buf.native_buffer(), 0,
            M, E, d_model, top_k, renormalize, active_k,
            /*x_is_f16=*/true, /*w_is_f16=*/false, logit_scale);
        env.dense.commit_and_wait(cmd);

        const auto* got_ids = static_cast<const std::uint32_t*>(ids_buf.contents());
        const auto* got_wts = static_cast<const float*>(wts_buf.contents());
        const auto* got_miss = static_cast<const std::uint32_t*>(miss_buf.contents());

        for (std::uint32_t m = 0; m < M; ++m) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                CHECK(got_ids[m * top_k + k] == ref_ids[m][k]);
                CHECK(got_wts[m * top_k + k] == doctest::Approx(ref_weights[m][k]).epsilon(1e-4f));
            }
        }
        // Tail pruned expert beyond active_k must NOT trigger miss_flag (#274).
        for (std::uint32_t m = 0; m < M; ++m) {
            CHECK(got_miss[m] == 0u);
        }
    };

    for (std::uint32_t E : {128u, 256u, 512u}) {
        for (std::uint32_t top_k : {4u, 5u, 8u, 10u}) {
            for (std::uint32_t M : {1u, 4u, 8u}) {
                run_case(E, top_k, M, /*renormalize=*/true, /*active_k=*/0u, 1.0f, false,
                         E * 100u + top_k * 10u + M);
            }
        }
    }
    // Tie breaking, non-renormalized full softmax, scaled logits, and active_k isolation.
    run_case(128u, 8u, 1u, /*renormalize=*/true, /*active_k=*/0u, 1.0f, /*inject_ties=*/true, 777u);
    run_case(256u, 8u, 4u, /*renormalize=*/false, /*active_k=*/0u, 0.25f, /*inject_ties=*/true, 888u);
    run_case(512u, 10u, 1u, /*renormalize=*/true, /*active_k=*/6u, 1.0f, /*inject_ties=*/false, 999u);
}

TEST_CASE("IQ4_NL SoA resident + AoS staging-ring parity across M in {1,2,4,8} and boundary dims (#351)") {
    TestEnv env;

    auto aos_to_soa = [](const std::vector<std::uint8_t>& aos, std::uint32_t N, std::uint32_t K) {
        const std::size_t num_blocks = static_cast<std::size_t>(N) * (K / 32u);
        REQUIRE(aos.size() == num_blocks * 18u);
        std::vector<std::uint8_t> soa(aos.size());
        std::uint8_t* dst_qs = soa.data();
        std::uint8_t* dst_d = soa.data() + num_blocks * 16u;
        for (std::size_t i = 0; i < num_blocks; ++i) {
            std::memcpy(dst_d + i * 2u, aos.data() + i * 18u, 2u);
            std::memcpy(dst_qs + i * 16u, aos.data() + i * 18u + 2u, 16u);
        }
        return soa;
    };

    auto run_iq4_nl_case = [&](std::uint32_t num_tokens,
                               std::uint32_t num_experts,
                               std::uint32_t top_k,
                               std::uint32_t d_model,
                               std::uint32_t d_ff_exp,
                               bool cache_is_soa,
                               bool use_down_scale,
                               bool out_f16,
                               std::uint32_t seed) {
        INFO("M=" << num_tokens << " d_model=" << d_model << " d_ff_exp=" << d_ff_exp
             << " cache_is_soa=" << cache_is_soa << " out_f16=" << out_f16);
        const QuantType wt = QuantType::IQ4_NL;
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wt, d_model);
        const std::size_t up_bytes = gate_bytes;
        const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(wt, d_ff_exp);
        const std::size_t gate_off = 0;
        const std::size_t up_off = gate_bytes;
        const std::size_t down_off = gate_bytes + up_bytes;
        const std::size_t slot_stride = ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

        // Mixed hit (pool 0) + staging-ring (pool 1) placement.
        const std::uint32_t cache_slots = (num_experts + 1u) / 2u;
        const std::uint32_t ring_slots = num_experts - cache_slots;
        std::vector<MoEExpertSlot> slot_table(num_experts);
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            if (e % 2u == 0u) {
                slot_table[e] = {0u, e / 2u};
            } else {
                slot_table[e] = {1u, e / 2u};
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
            auto mg = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 0u);
            auto mu = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 1u);
            auto md = make_random_quant_matrix(wt, d_model, d_ff_exp, seed + e * 3u + 2u);
            w_gate_ref[e] = std::move(mg.ref_f32);
            w_up_ref[e] = std::move(mu.ref_f32);
            w_down_ref[e] = std::move(md.ref_f32);

            const bool is_resident = (slot_table[e].pool_id == 0u);
            std::uint8_t* pool_base = is_resident
                ? static_cast<std::uint8_t*>(expert_cache_buf.contents())
                : static_cast<std::uint8_t*>(staging_ring_buf.contents());
            std::uint8_t* slot_ptr = pool_base + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
            if (is_resident && cache_is_soa) {
                const auto sg = aos_to_soa(mg.bytes, d_ff_exp, d_model);
                const auto su = aos_to_soa(mu.bytes, d_ff_exp, d_model);
                const auto sd = aos_to_soa(md.bytes, d_model, d_ff_exp);
                std::memcpy(slot_ptr + gate_off, sg.data(), sg.size());
                std::memcpy(slot_ptr + up_off, su.data(), su.size());
                std::memcpy(slot_ptr + down_off, sd.data(), sd.size());
            } else {
                std::memcpy(slot_ptr + gate_off, mg.bytes.data(), mg.bytes.size());
                std::memcpy(slot_ptr + up_off, mu.bytes.data(), mu.bytes.size());
                std::memcpy(slot_ptr + down_off, md.bytes.data(), md.bytes.size());
            }
        }

        std::mt19937 rng(seed + 4242u);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);

        std::vector<float> down_scale(num_experts, 1.0f);
        if (use_down_scale) {
            for (std::uint32_t e = 0; e < num_experts; ++e) down_scale[e] = scale_dist(rng);
        }
        ZeroCopyBuffer down_scale_buf(num_experts * sizeof(float));
        std::memcpy(down_scale_buf.contents(), down_scale.data(), num_experts * sizeof(float));

        std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(num_tokens) * d_model);
        std::vector<float> x_f32(static_cast<std::size_t>(num_tokens) * d_model);
        for (std::size_t i = 0; i < x_f32.size(); ++i) {
            x_f16[i] = f32_to_f16(x_dist(rng));
            x_f32[i] = f16_to_f32(x_f16[i]);
        }

        // Force shared experts across tokens in small-M batches so deduplication is exercised.
        std::vector<std::uint32_t> topk_ids(static_cast<std::size_t>(num_tokens) * top_k);
        std::vector<float> topk_weights(static_cast<std::size_t>(num_tokens) * top_k);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            float wsum = 0.0f;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t eid = (t / 2u + k) % num_experts;
                topk_ids[t * top_k + k] = eid;
                const float w = scale_dist(rng);
                topk_weights[t * top_k + k] = w;
                wsum += w;
            }
            for (std::uint32_t k = 0; k < top_k; ++k) topk_weights[t * top_k + k] /= wsum;
        }

        std::vector<float> ref(static_cast<std::size_t>(num_tokens) * d_model, 0.0f);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t e = topk_ids[t * top_k + k];
                const float rw = topk_weights[t * top_k + k] * (use_down_scale ? down_scale[e] : 1.0f);
                std::vector<float> h(d_ff_exp);
                for (std::uint32_t r = 0; r < d_ff_exp; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (std::uint32_t c = 0; c < d_model; ++c) {
                        const float xv = x_f32[t * d_model + c];
                        g += w_gate_ref[e][r * d_model + c] * xv;
                        u += w_up_ref[e][r * d_model + c] * xv;
                    }
                    h[r] = silu_f32(g) * u;
                }
                for (std::uint32_t r = 0; r < d_model; ++r) {
                    float acc = 0.0f;
                    for (std::uint32_t c = 0; c < d_ff_exp; ++c) {
                        acc += w_down_ref[e][r * d_ff_exp + c] * h[c];
                    }
                    ref[t * d_model + r] += rw * acc;
                }
            }
        }

        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
        std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
        ZeroCopyBuffer wts_buf(topk_weights.size() * sizeof(float));
        std::memcpy(wts_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(num_tokens) * d_model * (out_f16 ? 2u : 4u));
        const std::size_t scratch_sz = MoEKernels::scratch_bytes(num_tokens, num_experts, top_k, d_model, d_ff_exp);
        ZeroCopyBuffer scratch_buf(std::max<std::size_t>(16u, scratch_sz));

        void* cmd = env.dense.new_command_buffer();
        env.moe.encode_moe_forward(
            cmd, wt, wt, MoEActivation::SwiGLU,
            expert_cache_buf.native_buffer(), 0,
            staging_ring_buf.native_buffer(), 0,
            slot_table_buf.native_buffer(), 0,
            slot_stride, gate_off, up_off, down_off,
            use_down_scale ? down_scale_buf.native_buffer() : nullptr, 0,
            x_buf.native_buffer(), 0,
            ids_buf.native_buffer(), 0,
            wts_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            scratch_buf.native_buffer(), 0,
            num_tokens, num_experts, top_k, d_model, d_ff_exp,
            /*x_is_f16=*/true, out_f16, nullptr, 0, false, cache_is_soa);
        env.dense.commit_and_wait(cmd);

        double dot = 0.0, n_a = 0.0, n_b = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const float got = out_f16
                ? f16_to_f32(static_cast<const std::uint16_t*>(out_buf.contents())[i])
                : static_cast<const float*>(out_buf.contents())[i];
            dot += static_cast<double>(got) * ref[i];
            n_a += static_cast<double>(got) * got;
            n_b += static_cast<double>(ref[i]) * ref[i];
        }
        const double cos_sim = (n_a > 0.0 && n_b > 0.0) ? dot / std::sqrt(n_a * n_b) : 0.0;
        CHECK(cos_sim >= 0.9999);
    };

    // Mixed SoA (pool 0) + AoS (pool 1) across M in {1, 2, 4, 8}
    for (std::uint32_t M : {1u, 2u, 4u, 8u}) {
        run_iq4_nl_case(M, 8u, 4u, 256u, 128u, /*cache_is_soa=*/true,  /*scale=*/true,  /*f16=*/true,  35100u + M);
        run_iq4_nl_case(M, 8u, 4u, 256u, 128u, /*cache_is_soa=*/false, /*scale=*/false, /*f16=*/false, 35200u + M);
    }
    // Boundary dimensions: small/odd block counts (nb = 1, 2, 3, 5) across all M.
    for (std::uint32_t M : {1u, 2u, 4u, 8u}) {
        run_iq4_nl_case(M, 6u, 3u, 32u, 64u,  /*cache_is_soa=*/true,  /*scale=*/true,  /*f16=*/false, 35300u + M);
        run_iq4_nl_case(M, 6u, 3u, 96u, 160u, /*cache_is_soa=*/true,  /*scale=*/false, /*f16=*/true,  35400u + M);
    }
}

TEST_CASE("IQ4_XS SoA resident + AoS staging-ring parity across M in {1,2,4,8} and boundary dims (#352)") {
    TestEnv env;

    auto aos_to_soa = [](const std::vector<std::uint8_t>& aos, std::uint32_t N, std::uint32_t K) {
        constexpr std::size_t kBlock = 136u;
        constexpr std::size_t kHdr = 8u;
        constexpr std::size_t kQs = 128u;
        const std::size_t num_blocks = static_cast<std::size_t>(N) * (K / 256u);
        REQUIRE(aos.size() == num_blocks * kBlock);
        std::vector<std::uint8_t> soa(aos.size());
        std::uint8_t* dst_qs = soa.data();
        std::uint8_t* dst_hdr = soa.data() + num_blocks * kQs;
        for (std::size_t i = 0; i < num_blocks; ++i) {
            std::memcpy(dst_hdr + i * kHdr, aos.data() + i * kBlock, kHdr);
            std::memcpy(dst_qs + i * kQs, aos.data() + i * kBlock + kHdr, kQs);
        }
        return soa;
    };

    auto run_iq4_xs_case = [&](std::uint32_t num_tokens,
                               std::uint32_t num_experts,
                               std::uint32_t top_k,
                               std::uint32_t d_model,
                               std::uint32_t d_ff_exp,
                               bool cache_is_soa,
                               bool use_down_scale,
                               bool out_f16,
                               std::uint32_t seed) {
        INFO("M=" << num_tokens << " d_model=" << d_model << " d_ff_exp=" << d_ff_exp
             << " cache_is_soa=" << cache_is_soa << " out_f16=" << out_f16);
        const QuantType wt = QuantType::IQ4_XS;
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wt, d_model);
        const std::size_t up_bytes = gate_bytes;
        const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(wt, d_ff_exp);
        const std::size_t gate_off = 0;
        const std::size_t up_off = gate_bytes;
        const std::size_t down_off = gate_bytes + up_bytes;
        const std::size_t slot_stride = ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

        // Mixed hit (pool 0) + staging-ring (pool 1) placement.
        const std::uint32_t cache_slots = (num_experts + 1u) / 2u;
        const std::uint32_t ring_slots = num_experts - cache_slots;
        std::vector<MoEExpertSlot> slot_table(num_experts);
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            if (e % 2u == 0u) {
                slot_table[e] = {0u, e / 2u};
            } else {
                slot_table[e] = {1u, e / 2u};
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
            auto mg = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 0u);
            auto mu = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 1u);
            auto md = make_random_quant_matrix(wt, d_model, d_ff_exp, seed + e * 3u + 2u);
            w_gate_ref[e] = std::move(mg.ref_f32);
            w_up_ref[e] = std::move(mu.ref_f32);
            w_down_ref[e] = std::move(md.ref_f32);

            const bool is_resident = (slot_table[e].pool_id == 0u);
            std::uint8_t* pool_base = is_resident
                ? static_cast<std::uint8_t*>(expert_cache_buf.contents())
                : static_cast<std::uint8_t*>(staging_ring_buf.contents());
            std::uint8_t* slot_ptr = pool_base + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
            if (is_resident && cache_is_soa) {
                const auto sg = aos_to_soa(mg.bytes, d_ff_exp, d_model);
                const auto su = aos_to_soa(mu.bytes, d_ff_exp, d_model);
                const auto sd = aos_to_soa(md.bytes, d_model, d_ff_exp);
                std::memcpy(slot_ptr + gate_off, sg.data(), sg.size());
                std::memcpy(slot_ptr + up_off, su.data(), su.size());
                std::memcpy(slot_ptr + down_off, sd.data(), sd.size());
            } else {
                std::memcpy(slot_ptr + gate_off, mg.bytes.data(), mg.bytes.size());
                std::memcpy(slot_ptr + up_off, mu.bytes.data(), mu.bytes.size());
                std::memcpy(slot_ptr + down_off, md.bytes.data(), md.bytes.size());
            }
        }

        std::mt19937 rng(seed + 4242u);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);

        std::vector<float> down_scale(num_experts, 1.0f);
        if (use_down_scale) {
            for (std::uint32_t e = 0; e < num_experts; ++e) down_scale[e] = scale_dist(rng);
        }
        ZeroCopyBuffer down_scale_buf(num_experts * sizeof(float));
        std::memcpy(down_scale_buf.contents(), down_scale.data(), num_experts * sizeof(float));

        std::vector<float> x_f32(static_cast<std::size_t>(num_tokens) * d_model);
        std::vector<std::uint16_t> x_f16(x_f32.size());
        for (std::size_t i = 0; i < x_f32.size(); ++i) {
            x_f16[i] = f32_to_f16(x_dist(rng));
            x_f32[i] = f16_to_f32(x_f16[i]);
        }

        std::vector<std::uint32_t> topk_ids(static_cast<std::size_t>(num_tokens) * top_k);
        std::vector<float> topk_weights(static_cast<std::size_t>(num_tokens) * top_k);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            float wsum = 0.0f;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t eid = (t / 2u + k) % num_experts;
                topk_ids[t * top_k + k] = eid;
                const float w = scale_dist(rng);
                topk_weights[t * top_k + k] = w;
                wsum += w;
            }
            for (std::uint32_t k = 0; k < top_k; ++k) topk_weights[t * top_k + k] /= wsum;
        }

        std::vector<float> ref(static_cast<std::size_t>(num_tokens) * d_model, 0.0f);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t e = topk_ids[t * top_k + k];
                const float rw = topk_weights[t * top_k + k] * (use_down_scale ? down_scale[e] : 1.0f);
                std::vector<float> h(d_ff_exp);
                for (std::uint32_t r = 0; r < d_ff_exp; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (std::uint32_t c = 0; c < d_model; ++c) {
                        const float xv = x_f32[t * d_model + c];
                        g += w_gate_ref[e][r * d_model + c] * xv;
                        u += w_up_ref[e][r * d_model + c] * xv;
                    }
                    h[r] = silu_f32(g) * u;
                }
                for (std::uint32_t r = 0; r < d_model; ++r) {
                    float acc = 0.0f;
                    for (std::uint32_t c = 0; c < d_ff_exp; ++c) {
                        acc += w_down_ref[e][r * d_ff_exp + c] * h[c];
                    }
                    ref[t * d_model + r] += rw * acc;
                }
            }
        }

        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
        std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
        ZeroCopyBuffer wts_buf(topk_weights.size() * sizeof(float));
        std::memcpy(wts_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(num_tokens) * d_model * (out_f16 ? 2u : 4u));
        const std::size_t scratch_sz = MoEKernels::scratch_bytes(num_tokens, num_experts, top_k, d_model, d_ff_exp);
        ZeroCopyBuffer scratch_buf(std::max<std::size_t>(16u, scratch_sz));

        void* cmd = env.dense.new_command_buffer();
        env.moe.encode_moe_forward(
            cmd, wt, wt, MoEActivation::SwiGLU,
            expert_cache_buf.native_buffer(), 0,
            staging_ring_buf.native_buffer(), 0,
            slot_table_buf.native_buffer(), 0,
            slot_stride, gate_off, up_off, down_off,
            use_down_scale ? down_scale_buf.native_buffer() : nullptr, 0,
            x_buf.native_buffer(), 0,
            ids_buf.native_buffer(), 0,
            wts_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            scratch_buf.native_buffer(), 0,
            num_tokens, num_experts, top_k, d_model, d_ff_exp,
            /*x_is_f16=*/true, out_f16, nullptr, 0, false, cache_is_soa);
        env.dense.commit_and_wait(cmd);

        double dot = 0.0, n_a = 0.0, n_b = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const float got = out_f16
                ? f16_to_f32(static_cast<const std::uint16_t*>(out_buf.contents())[i])
                : static_cast<const float*>(out_buf.contents())[i];
            dot += static_cast<double>(got) * ref[i];
            n_a += static_cast<double>(got) * got;
            n_b += static_cast<double>(ref[i]) * ref[i];
        }
        const double cos_sim = (n_a > 0.0 && n_b > 0.0) ? dot / std::sqrt(n_a * n_b) : 0.0;
        CHECK(cos_sim >= 0.9999);
    };

    // Mixed SoA (pool 0) + AoS (pool 1) across M in {1, 2, 4, 8}
    for (std::uint32_t M : {1u, 2u, 4u, 8u}) {
        run_iq4_xs_case(M, 8u, 4u, 512u, 256u, /*cache_is_soa=*/true,  /*scale=*/true,  /*f16=*/true,  35200u + M);
        run_iq4_xs_case(M, 8u, 4u, 512u, 256u, /*cache_is_soa=*/false, /*scale=*/false, /*f16=*/false, 35300u + M);
    }
    // Boundary dimensions: small/odd super-block counts (nb = 1, 2, 3) across all M.
    for (std::uint32_t M : {1u, 2u, 4u, 8u}) {
        run_iq4_xs_case(M, 6u, 3u, 256u, 512u, /*cache_is_soa=*/true,  /*scale=*/true,  /*f16=*/false, 35400u + M);
        run_iq4_xs_case(M, 6u, 3u, 768u, 256u, /*cache_is_soa=*/true,  /*scale=*/false, /*f16=*/true,  35500u + M);
    }
}

TEST_CASE("IQ4_NL/IQ4_XS prefill gather-GEMM staging_is_soa parity across layout combinations and M (#365)") {
    TestEnv env;

    auto aos_to_soa_iq4_nl = [](const std::vector<std::uint8_t>& aos, std::uint32_t N, std::uint32_t K) {
        const std::size_t num_blocks = static_cast<std::size_t>(N) * (K / 32u);
        REQUIRE(aos.size() == num_blocks * 18u);
        std::vector<std::uint8_t> soa(aos.size());
        std::uint8_t* dst_qs = soa.data();
        std::uint8_t* dst_d = soa.data() + num_blocks * 16u;
        for (std::size_t i = 0; i < num_blocks; ++i) {
            std::memcpy(dst_d + i * 2u, aos.data() + i * 18u, 2u);
            std::memcpy(dst_qs + i * 16u, aos.data() + i * 18u + 2u, 16u);
        }
        return soa;
    };

    auto aos_to_soa_iq4_xs = [](const std::vector<std::uint8_t>& aos, std::uint32_t N, std::uint32_t K) {
        constexpr std::size_t kBlock = 136u;
        constexpr std::size_t kHdr = 8u;
        constexpr std::size_t kQs = 128u;
        const std::size_t num_blocks = static_cast<std::size_t>(N) * (K / 256u);
        REQUIRE(aos.size() == num_blocks * kBlock);
        std::vector<std::uint8_t> soa(aos.size());
        std::uint8_t* dst_qs = soa.data();
        std::uint8_t* dst_hdr = soa.data() + num_blocks * kQs;
        for (std::size_t i = 0; i < num_blocks; ++i) {
            std::memcpy(dst_hdr + i * kHdr, aos.data() + i * kBlock, kHdr);
            std::memcpy(dst_qs + i * kQs, aos.data() + i * kBlock + kHdr, kQs);
        }
        return soa;
    };

    auto run_prefill_case = [&](QuantType wt,
                                std::uint32_t num_tokens,
                                std::uint32_t num_experts,
                                std::uint32_t top_k,
                                std::uint32_t d_model,
                                std::uint32_t d_ff_exp,
                                bool cache_is_soa,
                                bool staging_is_soa,
                                bool use_down_scale,
                                bool out_f16,
                                std::uint32_t seed) {
        INFO("wt=" << static_cast<int>(wt) << " M=" << num_tokens
             << " d_model=" << d_model << " d_ff_exp=" << d_ff_exp
             << " cache_is_soa=" << cache_is_soa << " staging_is_soa=" << staging_is_soa
             << " out_f16=" << out_f16);
        REQUIRE(num_tokens > 8u); // prefill gather-GEMM path, not decode/small-M
        auto aos_to_soa = [&](const std::vector<std::uint8_t>& aos, std::uint32_t N, std::uint32_t K) {
            return wt == QuantType::IQ4_XS ? aos_to_soa_iq4_xs(aos, N, K)
                                           : aos_to_soa_iq4_nl(aos, N, K);
        };
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wt, d_model);
        const std::size_t up_bytes = gate_bytes;
        const std::size_t down_bytes = static_cast<std::size_t>(d_model) * quant_row_bytes(wt, d_ff_exp);
        const std::size_t gate_off = 0;
        const std::size_t up_off = gate_bytes;
        const std::size_t down_off = gate_bytes + up_bytes;
        const std::size_t slot_stride = ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

        const std::uint32_t cache_slots = (num_experts + 1u) / 2u;
        const std::uint32_t ring_slots = num_experts - cache_slots;
        std::vector<MoEExpertSlot> slot_table(num_experts);
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            if (e % 2u == 0u) {
                slot_table[e] = {0u, e / 2u};
            } else {
                slot_table[e] = {1u, e / 2u};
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
            auto mg = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 0u);
            auto mu = make_random_quant_matrix(wt, d_ff_exp, d_model, seed + e * 3u + 1u);
            auto md = make_random_quant_matrix(wt, d_model, d_ff_exp, seed + e * 3u + 2u);
            w_gate_ref[e] = std::move(mg.ref_f32);
            w_up_ref[e] = std::move(mu.ref_f32);
            w_down_ref[e] = std::move(md.ref_f32);

            const bool is_resident = (slot_table[e].pool_id == 0u);
            const bool use_soa = is_resident ? cache_is_soa : staging_is_soa;
            std::uint8_t* pool_base = is_resident
                ? static_cast<std::uint8_t*>(expert_cache_buf.contents())
                : static_cast<std::uint8_t*>(staging_ring_buf.contents());
            std::uint8_t* slot_ptr = pool_base + static_cast<std::size_t>(slot_table[e].slot_index) * slot_stride;
            if (use_soa) {
                const auto sg = aos_to_soa(mg.bytes, d_ff_exp, d_model);
                const auto su = aos_to_soa(mu.bytes, d_ff_exp, d_model);
                const auto sd = aos_to_soa(md.bytes, d_model, d_ff_exp);
                std::memcpy(slot_ptr + gate_off, sg.data(), sg.size());
                std::memcpy(slot_ptr + up_off, su.data(), su.size());
                std::memcpy(slot_ptr + down_off, sd.data(), sd.size());
            } else {
                std::memcpy(slot_ptr + gate_off, mg.bytes.data(), mg.bytes.size());
                std::memcpy(slot_ptr + up_off, mu.bytes.data(), mu.bytes.size());
                std::memcpy(slot_ptr + down_off, md.bytes.data(), md.bytes.size());
            }
        }

        std::mt19937 rng(seed + 4242u);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);

        std::vector<float> down_scale(num_experts, 1.0f);
        if (use_down_scale) {
            for (std::uint32_t e = 0; e < num_experts; ++e) down_scale[e] = scale_dist(rng);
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
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            float wsum = 0.0f;
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t eid = (t / 2u + k) % num_experts;
                topk_ids[t * top_k + k] = eid;
                const float w = scale_dist(rng);
                topk_weights[t * top_k + k] = w;
                wsum += w;
            }
            for (std::uint32_t k = 0; k < top_k; ++k) topk_weights[t * top_k + k] /= wsum;
        }

        std::vector<float> ref(static_cast<std::size_t>(num_tokens) * d_model, 0.0f);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                const std::uint32_t e = topk_ids[t * top_k + k];
                const float rw = topk_weights[t * top_k + k] * (use_down_scale ? down_scale[e] : 1.0f);
                std::vector<float> h(d_ff_exp);
                for (std::uint32_t r = 0; r < d_ff_exp; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (std::uint32_t c = 0; c < d_model; ++c) {
                        const float xv = x_f32[t * d_model + c];
                        g += w_gate_ref[e][r * d_model + c] * xv;
                        u += w_up_ref[e][r * d_model + c] * xv;
                    }
                    h[r] = silu_f32(g) * u;
                }
                for (std::uint32_t r = 0; r < d_model; ++r) {
                    float acc = 0.0f;
                    for (std::uint32_t c = 0; c < d_ff_exp; ++c) {
                        acc += w_down_ref[e][r * d_ff_exp + c] * h[c];
                    }
                    ref[t * d_model + r] += rw * acc;
                }
            }
        }

        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
        std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
        ZeroCopyBuffer wts_buf(topk_weights.size() * sizeof(float));
        std::memcpy(wts_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(num_tokens) * d_model * (out_f16 ? 2u : 4u));
        const std::size_t scratch_sz = MoEKernels::scratch_bytes(num_tokens, num_experts, top_k, d_model, d_ff_exp);
        ZeroCopyBuffer scratch_buf(std::max<std::size_t>(16u, scratch_sz));

        void* cmd = env.dense.new_command_buffer();
        env.moe.encode_moe_forward(
            cmd, wt, wt, MoEActivation::SwiGLU,
            expert_cache_buf.native_buffer(), 0,
            staging_ring_buf.native_buffer(), 0,
            slot_table_buf.native_buffer(), 0,
            slot_stride, gate_off, up_off, down_off,
            use_down_scale ? down_scale_buf.native_buffer() : nullptr, 0,
            x_buf.native_buffer(), 0,
            ids_buf.native_buffer(), 0,
            wts_buf.native_buffer(), 0,
            out_buf.native_buffer(), 0,
            scratch_buf.native_buffer(), 0,
            num_tokens, num_experts, top_k, d_model, d_ff_exp,
            /*x_is_f16=*/true, out_f16, nullptr, 0, false, cache_is_soa,
            false, nullptr, 0, staging_is_soa);
        env.dense.commit_and_wait(cmd);

        double dot = 0.0, n_a = 0.0, n_b = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const float got = out_f16
                ? f16_to_f32(static_cast<const std::uint16_t*>(out_buf.contents())[i])
                : static_cast<const float*>(out_buf.contents())[i];
            dot += static_cast<double>(got) * ref[i];
            n_a += static_cast<double>(got) * got;
            n_b += static_cast<double>(ref[i]) * ref[i];
        }
        const double cos_sim = (n_a > 0.0 && n_b > 0.0) ? dot / std::sqrt(n_a * n_b) : 0.0;
        INFO("cos_sim=" << cos_sim);
        CHECK(cos_sim >= 0.9999);
    };

    const std::uint32_t ms[] = {16u, 33u, 64u, 127u, 256u};
    const bool bools[] = {false, true};
    for (std::uint32_t mi = 0; mi < 5u; ++mi) {
        const std::uint32_t M = ms[mi];
        for (bool cache_soa : bools) {
            for (bool staging_soa : bools) {
                const bool use_scale = (cache_soa != staging_soa);
                const bool out_f16 = staging_soa;
                const std::uint32_t seed_base =
                    36500u + M * 16u + (cache_soa ? 4u : 0u) + (staging_soa ? 2u : 0u);
                run_prefill_case(QuantType::IQ4_NL, M, 8u, 4u, 256u, 128u,
                                 cache_soa, staging_soa, use_scale, out_f16, seed_base);
                run_prefill_case(QuantType::IQ4_XS, M, 8u, 4u, 256u, 256u,
                                 cache_soa, staging_soa, use_scale, out_f16, seed_base + 1u);
            }
        }
    }
    // Unaligned N/K shapes for IQ4_NL (K multiple of 32) and IQ4_XS (K multiple of 256) (#367).
    for (bool cache_soa : bools) {
        const std::uint32_t seed_base = 36700u + (cache_soa ? 16u : 0u);
        run_prefill_case(QuantType::IQ4_NL, 33u, 8u, 4u, 160u, 96u,
                         cache_soa, !cache_soa, true, false, seed_base);
        run_prefill_case(QuantType::IQ4_NL, 65u, 8u, 4u, 288u, 160u,
                         cache_soa, cache_soa, false, true, seed_base + 1u);
        run_prefill_case(QuantType::IQ4_XS, 33u, 8u, 4u, 256u, 256u,
                         cache_soa, !cache_soa, true, false, seed_base + 2u);
        run_prefill_case(QuantType::IQ4_XS, 65u, 8u, 4u, 512u, 256u,
                         cache_soa, cache_soa, false, true, seed_base + 3u);
    }
}

TEST_CASE("MoE Small-M IQ4_NL SoA Qwen4 shape microbenchmark [perf]") {
    TestEnv env;
    const std::uint32_t M = 4u;
    const std::uint32_t num_experts = 256u;
    const std::uint32_t top_k = 8u;
    const std::uint32_t d_model = 2048u;
    const std::uint32_t d_ff_exp = 512u;
    const QuantType wt = QuantType::IQ4_NL;

    const std::size_t gu_row_bytes = quant_row_bytes(wt, d_model);
    const std::size_t dn_row_bytes = quant_row_bytes(wt, d_ff_exp);
    const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * gu_row_bytes;
    const std::size_t down_bytes = static_cast<std::size_t>(d_model) * dn_row_bytes;
    auto align_up_sz = [](std::size_t v, std::size_t a) { return (v + a - 1u) & ~(a - 1u); };
    const std::size_t gate_off = 0u;
    const std::size_t up_off = align_up_sz(gate_off + gate_bytes, 64u);
    const std::size_t down_off = align_up_sz(up_off + gate_bytes, 64u);
    const std::size_t slot_stride = align_up_sz(down_off + down_bytes, 256u);

    const std::uint32_t n_slots = 32u;
    ZeroCopyBuffer cache_buf(static_cast<std::size_t>(n_slots) * slot_stride);
    std::memset(cache_buf.contents(), 0x33, cache_buf.size());
    ZeroCopyBuffer ring_buf(slot_stride);
    ZeroCopyBuffer slot_table(num_experts * sizeof(MoEExpertSlot));
    auto* st = static_cast<MoEExpertSlot*>(slot_table.contents());
    for (std::uint32_t e = 0; e < num_experts; ++e) {
        st[e] = {0u, e % n_slots};
    }

    // Realistic Qwen4 Wave 1 at M=4: ~14 unique cached experts out of 32 slots (mix of 1-tok and 2..4-tok experts).
    std::vector<std::uint32_t> topk_ids = {
        0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 8, 9, 10, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0, 1, 3, 8, 11, 12, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0, 2, 4, 9, 11, 13, 0xFFFFFFFFu, 0xFFFFFFFFu,
    };
    std::vector<float> topk_weights(M * top_k, 0.125f);
    ZeroCopyBuffer x_buf(M * d_model * sizeof(std::uint16_t));
    std::memset(x_buf.contents(), 0x3C, x_buf.size());
    ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
    std::memcpy(ids_buf.contents(), topk_ids.data(), ids_buf.size());
    ZeroCopyBuffer wts_buf(topk_weights.size() * sizeof(float));
    std::memcpy(wts_buf.contents(), topk_weights.data(), wts_buf.size());
    ZeroCopyBuffer out_buf(M * d_model * sizeof(float));
    ZeroCopyBuffer scratch_buf(MoEKernels::scratch_bytes(M, num_experts, top_k, d_model, d_ff_exp));

    auto run_iters = [&](int iters, bool is_soa) {
        void* cmd = env.dense.new_command_buffer();
        void* enc = env.dense.begin_concurrent_compute_encoder(cmd);
        for (int i = 0; i < iters; ++i) {
            if (i > 0) env.dense.encode_barrier(enc);
            env.moe.encode_moe_forward(
                enc, wt, wt, MoEActivation::SwiGLU,
                cache_buf.native_buffer(), 0, ring_buf.native_buffer(), 0,
                slot_table.native_buffer(), 0, slot_stride, gate_off, up_off, down_off,
                nullptr, 0, x_buf.native_buffer(), 0, ids_buf.native_buffer(), 0,
                wts_buf.native_buffer(), 0, out_buf.native_buffer(), 0,
                scratch_buf.native_buffer(), 0, M, num_experts, top_k, d_model, d_ff_exp,
                /*x_is_f16=*/true, /*out_is_f16=*/false, nullptr, 0, false, is_soa);
        }
        env.dense.end_compute_encoder(enc);
        return env.dense.commit_and_wait_gpu_ms(cmd) / iters;
    };

    const double unique_bytes = 14.0 * static_cast<double>(2u * gate_bytes + down_bytes);
    (void)run_iters(2, true);
    const double ms_soa = run_iters(16, true);
    (void)run_iters(2, false);
    const double ms_aos = run_iters(16, false);
    std::cout << "[MOE SMALL-M ISO] M=4 unique=14 IQ4_NL SoA: " << ms_soa << " ms  ("
              << unique_bytes / 1e6 << " MB -> " << unique_bytes / (ms_soa * 1e6) << " GB/s)\n";
    std::cout << "[MOE SMALL-M ISO] M=4 unique=14 IQ4_NL AoS: " << ms_aos << " ms  ("
              << unique_bytes / 1e6 << " MB -> " << unique_bytes / (ms_aos * 1e6) << " GB/s)\n";
    CHECK(ms_soa > 0.0);
    CHECK(ms_aos > 0.0);
}

TEST_CASE("MoE IQ4_NL and IQ4_XS M=1 vs small-M (2..8) and split-wave bitwise parity") {
    TestEnv env;
    const std::uint32_t d_model = 256u;
    const std::uint32_t d_ff_exp = 256u;
    const std::uint32_t num_experts = 16u;
    const std::uint32_t top_k = 8u;
    auto align_up_sz = [](std::size_t v, std::size_t a) { return (v + a - 1u) & ~(a - 1u); };

    for (QuantType wt : {QuantType::IQ4_NL, QuantType::IQ4_XS}) {
        const std::size_t bs = (wt == QuantType::IQ4_NL) ? 18u : 136u;
        const std::size_t qk = (wt == QuantType::IQ4_NL) ? 32u : 256u;
        const std::size_t gate_bytes = static_cast<std::size_t>(d_ff_exp) * (d_model / qk) * bs;
        const std::size_t down_bytes = static_cast<std::size_t>(d_model) * (d_ff_exp / qk) * bs;
        const std::size_t gate_off = 0u;
        const std::size_t up_off = align_up_sz(gate_bytes, 256u);
        const std::size_t down_off = align_up_sz(up_off + gate_bytes, 256u);
        const std::size_t slot_stride = align_up_sz(down_off + down_bytes, 4096u);

        ZeroCopyBuffer cache_buf(static_cast<std::size_t>(num_experts) * slot_stride);
        ZeroCopyBuffer ring_buf(static_cast<std::size_t>(num_experts) * slot_stride);
        std::mt19937 rng(wt == QuantType::IQ4_NL ? 7101u : 7102u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        auto fill_quant_buf = [&](ZeroCopyBuffer& buf) {
            auto* dst = static_cast<std::uint8_t*>(buf.contents());
            for (std::size_t i = 0; i < buf.size(); ++i) {
                dst[i] = static_cast<std::uint8_t>(byte_dist(rng));
            }
            // Clamp all FP16 block scales to small finite values so activations stay well-scaled.
            for (std::uint32_t e = 0; e < num_experts; ++e) {
                std::uint8_t* base = dst + static_cast<std::size_t>(e) * slot_stride;
                auto clamp_scales = [&](std::size_t off, std::uint32_t rows, std::uint32_t cols) {
                    const std::size_t bs = (wt == QuantType::IQ4_NL) ? 18u : 136u;
                    const std::size_t qk = (wt == QuantType::IQ4_NL) ? 32u : 256u;
                    const std::size_t nblk = static_cast<std::size_t>(rows) * (cols / qk);
                    for (std::size_t b = 0; b < nblk; ++b) {
                        const std::uint16_t h = f32_to_f16(0.02f * (static_cast<float>(b % 5u) - 2.0f));
                        std::memcpy(base + off + b * bs, &h, sizeof(h));
                    }
                };
                clamp_scales(gate_off, d_ff_exp, d_model);
                clamp_scales(up_off, d_ff_exp, d_model);
                clamp_scales(down_off, d_model, d_ff_exp);
            }
        };
        fill_quant_buf(cache_buf);
        std::memcpy(ring_buf.contents(), cache_buf.contents(), cache_buf.size());

        ZeroCopyBuffer slot_table(num_experts * sizeof(MoEExpertSlot));
        auto* st = static_cast<MoEExpertSlot*>(slot_table.contents());
        for (std::uint32_t e = 0; e < num_experts; ++e) {
            st[e] = {0u, e};
        }

        const std::uint32_t max_m = 8u;
        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(max_m) * d_model);
        for (auto& v : x_f16) v = f32_to_f16(xdist(rng));
        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(x_buf.contents(), x_f16.data(), x_buf.size());

        std::vector<std::uint32_t> topk_ids(max_m * top_k);
        std::vector<float> topk_wts(max_m * top_k);
        for (std::uint32_t t = 0; t < max_m; ++t) {
            for (std::uint32_t k = 0; k < top_k; ++k) {
                topk_ids[t * top_k + k] = (t * 3u + k) % num_experts;
                topk_wts[t * top_k + k] = 0.05f + 0.02f * static_cast<float>(k);
            }
        }
        ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
        std::memcpy(ids_buf.contents(), topk_ids.data(), ids_buf.size());
        ZeroCopyBuffer wts_buf(topk_wts.size() * sizeof(float));
        std::memcpy(wts_buf.contents(), topk_wts.data(), wts_buf.size());

        ZeroCopyBuffer scratch(MoEKernels::scratch_bytes(max_m, num_experts, top_k, d_model, d_ff_exp));
        ZeroCopyBuffer out_ref(static_cast<std::size_t>(max_m) * d_model * sizeof(float));
        ZeroCopyBuffer out_batch(static_cast<std::size_t>(max_m) * d_model * sizeof(float));

        // 1. Reference: M independent M=1 calls (all-hit).
        {
            void* cmd = env.dense.new_command_buffer();
            for (std::uint32_t t = 0; t < max_m; ++t) {
                env.moe.encode_moe_forward(
                    cmd, wt, wt, MoEActivation::SwiGLU,
                    cache_buf.native_buffer(), 0, ring_buf.native_buffer(), 0,
                    slot_table.native_buffer(), 0, slot_stride, gate_off, up_off, down_off,
                    nullptr, 0,
                    x_buf.native_buffer(), static_cast<std::size_t>(t) * d_model * sizeof(std::uint16_t),
                    ids_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(std::uint32_t),
                    wts_buf.native_buffer(), static_cast<std::size_t>(t) * top_k * sizeof(float),
                    out_ref.native_buffer(), static_cast<std::size_t>(t) * d_model * sizeof(float),
                    scratch.native_buffer(), 0, 1u, num_experts, top_k, d_model, d_ff_exp,
                    /*x_is_f16=*/true, /*out_is_f16=*/false, nullptr, 0, false, /*cache_is_soa=*/false);
            }
            env.dense.commit_and_wait(cmd);
        }

        // 2. Small-M (M = 2, 4, 5, 6, 8) must match M=1 row-for-row bit-identically.
        for (std::uint32_t M : {2u, 4u, 5u, 6u, 8u}) {
            std::memset(out_batch.contents(), 0, out_batch.size());
            void* cmd = env.dense.new_command_buffer();
            env.moe.encode_moe_forward(
                cmd, wt, wt, MoEActivation::SwiGLU,
                cache_buf.native_buffer(), 0, ring_buf.native_buffer(), 0,
                slot_table.native_buffer(), 0, slot_stride, gate_off, up_off, down_off,
                nullptr, 0,
                x_buf.native_buffer(), 0, ids_buf.native_buffer(), 0, wts_buf.native_buffer(), 0,
                out_batch.native_buffer(), 0, scratch.native_buffer(), 0,
                M, num_experts, top_k, d_model, d_ff_exp,
                /*x_is_f16=*/true, /*out_is_f16=*/false, nullptr, 0, false, /*cache_is_soa=*/false);
            env.dense.commit_and_wait(cmd);

            const auto* ref = static_cast<const float*>(out_ref.contents());
            const auto* got = static_cast<const float*>(out_batch.contents());
            std::size_t diffs = 0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(M) * d_model; ++i) {
                if (ref[i] != got[i]) ++diffs;
            }
            INFO("wt=" << static_cast<int>(wt) << " M=" << M << " diffs=" << diffs);
            CHECK(diffs == 0);
        }

        // 3. Split-wave (skip_reduce Wave 1 + reduce_ids_buf Wave 2) at M=1 and M=4
        //    must match all-hit bit-identically.
        for (std::uint32_t M : {1u, 4u}) {
            constexpr std::uint32_t kSkip = 0xFFFFFFFFu;
            std::vector<std::uint32_t> w1_ids(M * top_k, kSkip);
            std::vector<std::uint32_t> w2_ids(M * top_k, kSkip);
            for (std::uint32_t t = 0; t < M; ++t) {
                for (std::uint32_t k = 0; k < top_k; ++k) {
                    const std::uint32_t eid = topk_ids[t * top_k + k];
                    if ((eid & 1u) == 0u) {
                        w1_ids[t * top_k + k] = eid;
                    } else {
                        w2_ids[t * top_k + k] = eid;
                    }
                }
            }
            ZeroCopyBuffer w1_buf(w1_ids.size() * sizeof(std::uint32_t));
            ZeroCopyBuffer w2_buf(w2_ids.size() * sizeof(std::uint32_t));
            std::memcpy(w1_buf.contents(), w1_ids.data(), w1_buf.size());
            std::memcpy(w2_buf.contents(), w2_ids.data(), w2_buf.size());
            std::memset(out_batch.contents(), 0, out_batch.size());

            void* cmd = env.dense.new_command_buffer();
            env.moe.encode_moe_forward(
                cmd, wt, wt, MoEActivation::SwiGLU,
                cache_buf.native_buffer(), 0, ring_buf.native_buffer(), 0,
                slot_table.native_buffer(), 0, slot_stride, gate_off, up_off, down_off,
                nullptr, 0,
                x_buf.native_buffer(), 0, w1_buf.native_buffer(), 0, wts_buf.native_buffer(), 0,
                out_batch.native_buffer(), 0, scratch.native_buffer(), 0,
                M, num_experts, top_k, d_model, d_ff_exp,
                /*x_is_f16=*/true, /*out_is_f16=*/false, nullptr, 0, false,
                /*cache_is_soa=*/false, /*skip_reduce=*/true);
            env.moe.encode_moe_forward(
                cmd, wt, wt, MoEActivation::SwiGLU,
                cache_buf.native_buffer(), 0, ring_buf.native_buffer(), 0,
                slot_table.native_buffer(), 0, slot_stride, gate_off, up_off, down_off,
                nullptr, 0,
                x_buf.native_buffer(), 0, w2_buf.native_buffer(), 0, wts_buf.native_buffer(), 0,
                out_batch.native_buffer(), 0, scratch.native_buffer(), 0,
                M, num_experts, top_k, d_model, d_ff_exp,
                /*x_is_f16=*/true, /*out_is_f16=*/false, nullptr, 0, false,
                /*cache_is_soa=*/false, /*skip_reduce=*/false,
                /*reduce_ids_buf=*/ids_buf.native_buffer(), /*reduce_ids_offset=*/0);
            env.dense.commit_and_wait(cmd);

            const auto* ref = static_cast<const float*>(out_ref.contents());
            const auto* got = static_cast<const float*>(out_batch.contents());
            std::size_t diffs = 0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(M) * d_model; ++i) {
                if (ref[i] != got[i]) ++diffs;
            }
            INFO("split_wave wt=" << static_cast<int>(wt) << " M=" << M << " diffs=" << diffs);
            CHECK(diffs == 0);
        }
    }
}

TEST_CASE("MoE 32h gather-GEMM isolation microbenchmark [perf]") {
    // #367: isolate the production 32x64x32 half-MMA gather-GEMM kernels
    // (moe_gate_up_gemm_32h and moe_down_gemm_32h) across M = 256..4096 with
    // resident weights so barrier/pipelining changes resolve cleanly.
    TestEnv env;
    const std::uint32_t experts = 16u;
    const std::uint32_t top_k = 8u;
    const std::uint32_t d_model = 2048u;
    const std::uint32_t d_ff_exp = 512u;
    const QuantType wtype = QuantType::IQ4_XS;
    const QuantType down_wtype = QuantType::IQ4_NL;
    const MoEActivation act = MoEActivation::SwiGLU;
    const int iters = 3;
    const int trials = 5;

    const std::size_t gate_bytes =
        static_cast<std::size_t>(d_ff_exp) * quant_row_bytes(wtype, d_model);
    const std::size_t up_bytes = gate_bytes;
    const std::size_t down_bytes =
        static_cast<std::size_t>(d_model) * quant_row_bytes(down_wtype, d_ff_exp);
    const std::size_t gate_off = 0;
    const std::size_t up_off = gate_bytes;
    const std::size_t down_off = gate_bytes + up_bytes;
    const std::size_t slot_stride =
        ((gate_bytes + up_bytes + down_bytes + 255u) / 256u) * 256u;

    std::vector<MoEExpertSlot> slot_table(experts);
    for (std::uint32_t e = 0; e < experts; ++e) slot_table[e] = {0u, e};
    ZeroCopyBuffer expert_cache_buf(static_cast<std::size_t>(experts) * slot_stride);
    ZeroCopyBuffer slot_table_buf(experts * sizeof(MoEExpertSlot));
    std::memcpy(slot_table_buf.contents(), slot_table.data(),
                experts * sizeof(MoEExpertSlot));
    for (std::uint32_t e = 0; e < experts; ++e) {
        auto mg = make_random_quant_matrix(wtype, d_ff_exp, d_model, 36700u + e * 3u + 0u);
        auto mu = make_random_quant_matrix(wtype, d_ff_exp, d_model, 36700u + e * 3u + 1u);
        auto md = make_random_quant_matrix(down_wtype, d_model, d_ff_exp, 36700u + e * 3u + 2u);
        auto* slot = static_cast<std::uint8_t*>(expert_cache_buf.contents()) +
                     static_cast<std::size_t>(e) * slot_stride;
        std::memcpy(slot + gate_off, mg.bytes.data(), mg.bytes.size());
        std::memcpy(slot + up_off, mu.bytes.data(), mu.bytes.size());
        std::memcpy(slot + down_off, md.bytes.data(), md.bytes.size());
    }
    ZeroCopyBuffer down_scale_buf(experts * sizeof(float));
    {
        std::vector<float> scales(experts, 1.0f);
        std::memcpy(down_scale_buf.contents(), scales.data(), scales.size() * sizeof(float));
    }

    const double kQuietLoadMax = [] {
        const char* s = std::getenv("M1INFER_QUIET_LOAD_MAX");
        return s != nullptr ? std::atof(s) : 2.0;
    }();

    const std::uint32_t shapes[] = {256u, 512u, 1024u, 2048u, 4096u};
    for (const std::uint32_t tokens : shapes) {
        const std::uint64_t pairs = moe_bench::pair_count(tokens, top_k);
        std::mt19937 rng(36799u + tokens);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        std::vector<std::uint16_t> x_f16(static_cast<std::size_t>(tokens) * d_model);
        for (std::size_t i = 0; i < x_f16.size(); ++i) x_f16[i] = f32_to_f16(x_dist(rng));

        std::vector<std::uint32_t> topk_ids(pairs);
        std::vector<float> topk_weights(pairs, 1.0f / static_cast<float>(top_k));
        std::vector<std::uint32_t> per_expert_pairs(experts, 0u);
        for (std::uint64_t q = 0; q < pairs; ++q) {
            const std::uint32_t e = static_cast<std::uint32_t>(q % experts);
            topk_ids[q] = e;
            ++per_expert_pairs[e];
        }
        const std::uint32_t tiles = moe_bench::total_tile_count(per_expert_pairs, 32u);

        ZeroCopyBuffer x_buf(x_f16.size() * sizeof(std::uint16_t));
        ZeroCopyBuffer ids_buf(topk_ids.size() * sizeof(std::uint32_t));
        ZeroCopyBuffer w_buf(topk_weights.size() * sizeof(float));
        ZeroCopyBuffer out_buf(static_cast<std::size_t>(tokens) * d_model * sizeof(std::uint16_t));
        ZeroCopyBuffer h_buf(pairs * d_ff_exp * sizeof(float));
        ZeroCopyBuffer y_buf(pairs * d_model * sizeof(float));
        const std::size_t sbytes =
            MoEKernels::scratch_bytes(tokens, experts, top_k, d_model, d_ff_exp);
        ZeroCopyBuffer scratch_buf(std::max<std::size_t>(sbytes, 256u));

        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * sizeof(std::uint16_t));
        std::memcpy(ids_buf.contents(), topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
        std::memcpy(w_buf.contents(), topk_weights.data(), topk_weights.size() * sizeof(float));

        // Prime routing scratch.
        {
            void* cmd = env.dense.new_command_buffer();
            env.moe.encode_moe_forward(
                cmd, wtype, down_wtype, act,
                expert_cache_buf.native_buffer(), 0, nullptr, 0,
                slot_table_buf.native_buffer(), 0, slot_stride,
                gate_off, up_off, down_off,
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
                    gate_off, up_off, down_off,
                    down_scale_buf.native_buffer(), 0,
                    x_buf.native_buffer(), 0,
                    w_buf.native_buffer(), 0,
                    h_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                    scratch_buf.native_buffer(), 0,
                    tokens, experts, top_k, d_model, d_ff_exp, true, false);
            }
            return cmd;
        };

        env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::GateUp32h, 1));
        env.dense.commit_and_wait(encode_kernel(MoEKernels::GemmBenchKernel::Down32h, 1));

        const double gu_flops = moe_bench::gate_up_flops(pairs, d_model, d_ff_exp);
        const double dn_flops = moe_bench::down_flops(pairs, d_model, d_ff_exp);

        std::vector<double> gu_ms_v, gu_tf_v, dn_ms_v, dn_tf_v;
        double max_load = 0.0;
        for (int t = 0; t < trials; ++t) {
            const double load1 = load_average_1m();
            max_load = std::max(max_load, load1);
            const double gu_ms = env.dense.commit_and_wait_gpu_ms(
                encode_kernel(MoEKernels::GemmBenchKernel::GateUp32h, iters));
            REQUIRE(gu_ms > 0.0);
            if (load1 <= kQuietLoadMax) {
                gu_ms_v.push_back(gu_ms / iters);
                gu_tf_v.push_back(moe_bench::tflops(gu_flops * iters, gu_ms));
            }
            const double load2 = load_average_1m();
            max_load = std::max(max_load, load2);
            const double dn_ms = env.dense.commit_and_wait_gpu_ms(
                encode_kernel(MoEKernels::GemmBenchKernel::Down32h, iters));
            REQUIRE(dn_ms > 0.0);
            if (load2 <= kQuietLoadMax) {
                dn_ms_v.push_back(dn_ms / iters);
                dn_tf_v.push_back(moe_bench::tflops(dn_flops * iters, dn_ms));
            }
        }
        const double gu_ms_med = moe_bench::median(gu_ms_v);
        const double gu_tf_med = moe_bench::median(gu_tf_v);
        const double dn_ms_med = moe_bench::median(dn_ms_v);
        const double dn_tf_med = moe_bench::median(dn_tf_v);
        std::cout << "[MOE 32H ISO] M=" << tokens << " pairs=" << pairs << " tiles=" << tiles
                  << " load=" << max_load << " "
                  << (gu_ms_v.empty() ? "INVALID" : "OK") << "\n"
                  << "       gate_up_32h  " << gu_ms_med << " ms  " << gu_tf_med << " TFLOP/s (n=" << gu_tf_v.size() << ")\n"
                  << "       down_32h     " << dn_ms_med << " ms  " << dn_tf_med << " TFLOP/s (n=" << dn_tf_v.size() << ")\n";
        CHECK((gu_ms_v.empty() || gu_ms_med > 0.0));
        CHECK((dn_ms_v.empty() || dn_ms_med > 0.0));
    }
}
