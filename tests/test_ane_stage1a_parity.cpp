// Single-layer Qwen3.5-4B ANE vs all-Metal parity test (ticket #234).
//
// Runs ONLY layer 0 (no full-model load or live benchmark):
//   1. Loads blk.0.* directly from the local Qwen3.5-4B GGUF.
//   2. Loads the saved activation fixture tests/fixtures/ane_stage1a_qwen35_l0/x_in.f16.bin.
//   3. Runs Qwen35PrefillRunner::run_layer_stage all-Metal (default off).
//   4. Attaches the Stage 1a fp16 .mlpackage over AneSharedSurface and runs
//      Qwen35PrefillRunner::run_layer_stage again from the same initial SSM state.
//   5. Checks cosine >= 0.999, exact greedy top-1 match, and flag-off bit-exactness.

#include "ane_offline_compile.hpp"
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <memory>
#include <string>
#include <vector>

using namespace m1infer::core;
using namespace m1infer::metal;
using namespace m1infer::weights;

namespace {

std::vector<std::uint16_t> read_f16_bin(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return {};
    }
    const std::streamsize bytes = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint16_t> buf(static_cast<std::size_t>(bytes) / 2);
    in.read(reinterpret_cast<char*>(buf.data()), bytes);
    return buf;
}

float f16_to_f32(std::uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

double cosine_similarity(const std::vector<std::uint16_t>& a,
                         const std::vector<std::uint16_t>& b,
                         std::size_t begin = 0,
                         std::size_t count = 0) {
    const std::size_t n = count == 0 ? a.size() - begin : count;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double va = f16_to_f32(a[begin + i]);
        const double vb = f16_to_f32(b[begin + i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

std::size_t argmax_row(const std::vector<std::uint16_t>& v, std::size_t begin, std::size_t dim) {
    std::size_t best_i = 0;
    float best_v = f16_to_f32(v[begin]);
    for (std::size_t i = 1; i < dim; ++i) {
        const float val = f16_to_f32(v[begin + i]);
        if (val > best_v) {
            best_v = val;
            best_i = i;
        }
    }
    return best_i;
}

struct OwnedTensor {
    std::unique_ptr<ZeroCopyBuffer> buf;
    TensorSlice slice{};
};

OwnedTensor load_tensor(const GgufFile& gguf, const std::string& name) {
    const TensorDescriptor* info = gguf.find_tensor(name);
    REQUIRE_MESSAGE(info != nullptr, "missing tensor: " << name);
    OwnedTensor t;
    t.buf = std::make_unique<ZeroCopyBuffer>(static_cast<std::size_t>(info->byte_size));
    std::ifstream in(gguf.shard_path(info->shard), std::ios::binary);
    REQUIRE(in.good());
    in.seekg(static_cast<std::streamoff>(info->file_offset), std::ios::beg);
    in.read(static_cast<char*>(t.buf->contents()), static_cast<std::streamsize>(info->byte_size));
    REQUIRE(in.good());
    t.slice.mtl_buffer = t.buf->native_buffer();
    t.slice.offset = 0;
    t.slice.qtype = to_metal_quant(info->type);
    for (std::size_t i = 0; i < 4; ++i) {
        t.slice.ne[i] = info->dims[i];
    }
    return t;
}

} // namespace

TEST_CASE("Stage 1a single-layer ANE matches all-Metal reference on saved fixture") {
    const char* env_model = std::getenv("M1INFER_ANE_STAGE1A_MODEL");
    const std::string pkg_path = (env_model && env_model[0] != '\0')
                                     ? std::string(env_model)
                                     : "/tmp/ane-stage1a/qwen35_4b_l0_m64_fp16.mlpackage";
    const char* env_gguf = std::getenv("M1INFER_QWEN35_GGUF");
    const std::string gguf_path = (env_gguf && env_gguf[0] != '\0')
                                      ? std::string(env_gguf)
                                      : "/Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf";
    const std::filesystem::path fix_dir = M1INFER_ANE_STAGE1A_FIXTURE_DIR;

    if (!std::filesystem::exists(pkg_path) || !std::filesystem::exists(gguf_path) ||
        !std::filesystem::exists(fix_dir / "x_in.f16.bin")) {
        MESSAGE("Skipping Stage 1a parity test (missing .mlpackage, GGUF, or fixture)");
        return;
    }

    constexpr std::uint32_t M = 64;
    constexpr std::uint32_t D_MODEL = 2560;
    const auto x_in_fixture = read_f16_bin(fix_dir / "x_in.f16.bin");
    REQUIRE(x_in_fixture.size() == static_cast<std::size_t>(M) * D_MODEL);

    GgufFile gguf = GgufFile::open(gguf_path);
    Qwen35Config cfg = Qwen35Config::from_gguf(gguf);
    cfg.n_layers = 1; // Single-layer check only.

    std::vector<OwnedTensor> owned;
    auto take = [&](const std::string& name) -> TensorSlice {
        owned.push_back(load_tensor(gguf, name));
        return owned.back().slice;
    };

    LayerWeightsView lw;
    lw.layer_idx = 0;
    lw.is_full_attention = false;
    lw.attn_norm = take("blk.0.attn_norm.weight");
    lw.post_attention_norm = take("blk.0.post_attention_norm.weight");
    lw.ffn_gate = take("blk.0.ffn_gate.weight");
    lw.ffn_up = take("blk.0.ffn_up.weight");
    lw.ffn_down = take("blk.0.ffn_down.weight");
    lw.attn_qkv = take("blk.0.attn_qkv.weight");
    lw.attn_gate = take("blk.0.attn_gate.weight");
    lw.ssm_alpha = take("blk.0.ssm_alpha.weight");
    lw.ssm_beta = take("blk.0.ssm_beta.weight");
    lw.ssm_conv1d = take("blk.0.ssm_conv1d.weight");
    lw.ssm_a = take("blk.0.ssm_a");
    lw.ssm_dt_bias = take("blk.0.ssm_dt.bias");
    lw.ssm_norm = take("blk.0.ssm_norm.weight");
    lw.ssm_out = take("blk.0.ssm_out.weight");

    MetalDevice device;
    Qwen35RunnerOptions opts;
    ShaderRuntime shader_runtime(device.handle(), make_shader_options(opts));
    DenseKernels kernels(device.handle(), shader_runtime);
    PagedAttention paged_attn(device.handle(), shader_runtime);
    GatedDeltaNet gdn(device.handle(), shader_runtime);

    Qwen35PrefillRunner runner(cfg, kernels, paged_attn, gdn, M, nullptr, device.handle());

    auto make_state = [&]() {
        ActivePrefixState st;
        st.n_layers = 1;
        st.layer_state_index = {0};
        st.ssm_states.emplace_back(cfg.ssm_config());
        st.ssm_states.back().zero();
        return st;
    };

    const std::size_t x_bytes = x_in_fixture.size() * sizeof(std::uint16_t);
    ZeroCopyBuffer x_buf(x_bytes);

    auto run_once = [&](ActivePrefixState& st) {
        std::memcpy(x_buf.contents(), x_in_fixture.data(), x_bytes);
        ActivationChunk act{x_buf.native_buffer(), 0, M, 0, cfg.d_model, /*prefill_math=*/true};
        void* cmd = kernels.new_command_buffer();
        void* enc = kernels.begin_compute_encoder(cmd);
        runner.set_ane_sync_callbacks({
            [&]() {
                kernels.end_compute_encoder(enc);
                kernels.commit_and_wait(cmd);
                cmd = nullptr;
                enc = nullptr;
            },
            [&]() -> void* {
                cmd = kernels.new_command_buffer();
                enc = kernels.begin_compute_encoder(cmd);
                return enc;
            },
        });
        (void)runner.run_layer_stage(enc, act, lw, st);
        if (enc != nullptr) {
            kernels.end_compute_encoder(enc);
        }
        if (cmd != nullptr) {
            kernels.commit_and_wait(cmd);
        }
        std::vector<std::uint16_t> out(x_in_fixture.size());
        std::memcpy(out.data(), x_buf.contents(), x_bytes);
        return out;
    };

    // 1. All-Metal reference (default off).
    ActivePrefixState metal_state = make_state();
    const auto metal_out = run_once(metal_state);

    // 2. ANE path over AneSharedSurface (compile .mlpackage offline first;
    //    AneLayerModel only loads pre-compiled .mlmodelc bundles).
    std::string compiled_path = pkg_path;
    std::filesystem::path tmp_compiled;
    if (std::filesystem::path(pkg_path).extension() == ".mlpackage") {
        tmp_compiled = std::filesystem::temp_directory_path() /
                       ("m1infer_stage1a_compiled_" + std::to_string(getpid()) + ".mlmodelc");
        (void)m1infer::cli::ane_compile_mlpackage_offline(pkg_path, tmp_compiled);
        compiled_path = tmp_compiled.string();
    }
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            if (!p.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
            }
        }
    } cleanup{tmp_compiled};

    runner.attach_ane_layer(0, M, compiled_path);
    REQUIRE(runner.has_ane_layer(0));
    ActivePrefixState ane_state = make_state();
    const auto ane_out = run_once(ane_state);

    const double overall_cos = cosine_similarity(ane_out, metal_out);
    double min_row_cos = 1.0;
    std::size_t top1_matches = 0;
    for (std::uint32_t r = 0; r < M; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * D_MODEL;
        const double rc = cosine_similarity(ane_out, metal_out, off, D_MODEL);
        min_row_cos = std::min(min_row_cos, rc);
        if (argmax_row(ane_out, off, D_MODEL) == argmax_row(metal_out, off, D_MODEL)) {
            ++top1_matches;
        }
    }
    std::cout << "[stage1a-parity] overall_cos=" << overall_cos
              << " min_row_cos=" << min_row_cos
              << " top1_matches=" << top1_matches << "/" << M << std::endl;

    CHECK(overall_cos >= 0.999);
    CHECK(min_row_cos >= 0.999);
    CHECK(top1_matches == M);

    // 3. Flag-off unchanged check.
    runner.clear_ane_layers();
    CHECK_FALSE(runner.has_ane_layer(0));
    ActivePrefixState metal_state2 = make_state();
    const auto metal_out2 = run_once(metal_state2);
    CHECK(metal_out2 == metal_out);
}
