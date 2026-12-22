// On-demand live verification of the qwen4exp Metal SSM layer against the
// real two-shard Qwen4-35B-A3B GGUF. NOT registered with ctest: it needs the
// 30+ GiB model on disk and a Metal device.
//
//   verify_live_qwen4exp_metal_ssm [model.gguf] [layer]
//
// It binds one real SSM layer's dense weights into Metal buffers, lays every
// routed expert into Expert Cache slots using that layer's own quant layout,
// runs Qwen4ExpSsmLayer once from a zero recurrent state, and compares the
// result with the CPU tracer oracle (reference_ssm_layer) on the same F16
// residual streams.

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/qwen4exp_ssm.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace m1infer::weights;
using m1infer::metal::DenseKernels;
using m1infer::metal::GatedDeltaNet;
using m1infer::metal::GatedDeltaNetState;
using m1infer::metal::HyperConnection;
using m1infer::metal::MetalDevice;
using m1infer::metal::MoEExpertSlot;
using m1infer::metal::MoEKernels;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;

std::uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(std::uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

std::uint32_t align256(std::uint32_t v) { return (v + 255u) & ~255u; }

struct GpuTensor {
    ZeroCopyBuffer buf;
    TensorSlice slice;
};

// Linears are uploaded as F16 (the GEMV path pairs F16 weights with F16
// activations); norms and the GatedDeltaNet scalars stay F32. The CPU oracle
// reads the same source values, so the only difference is F16 weight rounding.
GpuTensor upload_dense(const Qwen4ExpWeights& w, const std::string& name, bool as_f16) {
    const auto* t = w.find(name);
    if (t == nullptr) throw std::runtime_error("missing tensor " + name);
    const auto vals = w.read_f32(name);
    GpuTensor g;
    if (as_f16) {
        g.buf = ZeroCopyBuffer(vals.size() * sizeof(std::uint16_t));
        auto* p = static_cast<std::uint16_t*>(g.buf.contents());
        for (std::size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16(vals[i]);
        g.slice.qtype = m1infer::metal::QuantType::F16;
    } else {
        g.buf = ZeroCopyBuffer(vals.size() * sizeof(float));
        std::memcpy(g.buf.contents(), vals.data(), vals.size() * sizeof(float));
        g.slice.qtype = m1infer::metal::QuantType::F32;
    }
    g.slice.mtl_buffer = g.buf.native_buffer();
    g.slice.offset = 0;
    for (int i = 0; i < 4; ++i) g.slice.ne[i] = i < static_cast<int>(t->n_dims) ? t->dims[i] : 1;
    return g;
}

struct LayerGpu {
    std::vector<GpuTensor> tensors;
    Qwen4ExpSsmLayerWeights lw;
    ZeroCopyBuffer experts;
    ZeroCopyBuffer slot_table;
    Qwen4ExpExpertResidency residency;
    std::uint64_t expert_bytes = 0;

    LayerGpu(const Qwen4ExpWeights& w, std::uint32_t layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        tensors.reserve(32);
        auto up = [&](const std::string& name) -> TensorSlice& {
            tensors.push_back(upload_dense(w, name, /*as_f16=*/false));
            return tensors.back().slice;
        };
        auto up_lin = [&](const std::string& name) -> TensorSlice& {
            tensors.push_back(upload_dense(w, name, /*as_f16=*/true));
            return tensors.back().slice;
        };

        lw.hc_attn.norm_weight = up(p + "hc_attn_norm.weight").mtl_buffer;
        lw.hc_attn.down_inject_weight = up(p + "hc_attn_down_inject.weight").mtl_buffer;
        lw.hc_attn.up_weight = up(p + "hc_attn_up.weight").mtl_buffer;
        lw.hc_ffn.norm_weight = up(p + "hc_ffn_norm.weight").mtl_buffer;
        lw.hc_ffn.down_inject_weight = up(p + "hc_ffn_down_inject.weight").mtl_buffer;
        lw.hc_ffn.up_weight = up(p + "hc_ffn_up.weight").mtl_buffer;

        lw.attn_qkv_gate = up_lin(p + "attn_qkv_gate.weight");
        {
            const auto& cfg = w.config();
            const std::uint32_t qkv_dim =
                (2 * cfg.ssm_group_count + cfg.ssm_time_step_rank) * cfg.ssm_state_size;
            lw.attn_qkv_gate.ne[1] = qkv_dim;
            lw.attn_gate = lw.attn_qkv_gate;
            lw.attn_gate.offset +=
                static_cast<std::size_t>(qkv_dim) * cfg.d_model * sizeof(std::uint16_t);
            lw.attn_gate.ne[1] =
                static_cast<std::uint64_t>(cfg.ssm_time_step_rank) * cfg.ssm_state_size;
        }
        lw.ssm_beta_alpha = up_lin(p + "ssm_beta_alpha.weight");
        {
            const auto& cfg = w.config();
            lw.ssm_beta_alpha.ne[1] = cfg.ssm_time_step_rank;
            lw.ssm_alpha = lw.ssm_beta_alpha;
            lw.ssm_alpha.offset +=
                static_cast<std::size_t>(cfg.ssm_time_step_rank) * cfg.d_model * sizeof(std::uint16_t);
            lw.ssm_alpha.ne[1] = cfg.ssm_time_step_rank;
        }
        lw.ssm_conv1d = up(p + "ssm_conv1d.weight");
        lw.ssm_a = up(p + "ssm_a");
        lw.ssm_dt_bias = up(p + "ssm_dt.bias");
        lw.ssm_norm = up(p + "ssm_norm.weight");
        lw.ssm_out = up_lin(p + "ssm_out.weight");

        lw.router = up_lin(p + "ffn_gate_inp.weight");
        lw.shexp_gate_inp = up_lin(p + "ffn_gate_inp_shexp.weight");
        lw.shexp_gate = up_lin(p + "ffn_gate_shexp.weight");
        lw.shexp_up = up_lin(p + "ffn_up_shexp.weight");
        lw.shexp_down = up_lin(p + "ffn_down_shexp.weight");

        const auto& lay = w.expert_layout(layer);
        lw.expert_layout = lay;
        const std::size_t slot_stride = align256(static_cast<std::uint32_t>(lay.payload_bytes()));
        expert_bytes = static_cast<std::uint64_t>(w.config().n_experts) * slot_stride;
        experts = ZeroCopyBuffer(static_cast<std::size_t>(expert_bytes));
        std::memset(experts.contents(), 0, experts.size());

        const auto* gate_t = w.find(p + "ffn_gate_up_exps.weight");
        const bool fused = gate_t != nullptr;
        if (!fused) gate_t = w.find(p + "ffn_gate_exps.weight");
        const auto* up_t = fused ? gate_t : w.find(p + "ffn_up_exps.weight");
        const auto* down_t = w.find(p + "ffn_down_exps.weight");
        if (gate_t == nullptr || up_t == nullptr || down_t == nullptr) {
            throw std::runtime_error("expert tensors missing");
        }
        const auto gate_raw = w.read_raw(gate_t->name);
        const auto up_raw = fused ? std::vector<std::uint8_t>() : w.read_raw(up_t->name);
        const auto down_raw = w.read_raw(down_t->name);
        const std::uint64_t gate_stride = gate_t->byte_size / w.config().n_experts;
        const std::uint64_t up_stride = up_t->byte_size / w.config().n_experts;
        const std::uint64_t down_stride = down_t->byte_size / w.config().n_experts;
        for (std::uint32_t e = 0; e < w.config().n_experts; ++e) {
            auto* slot = static_cast<std::uint8_t*>(experts.contents()) +
                         static_cast<std::size_t>(e) * slot_stride;
            std::memcpy(slot + lay.gate_offset, gate_raw.data() + e * gate_stride,
                        lay.gate_expert_bytes);
            if (fused) {
                std::memcpy(slot + lay.up_offset,
                            gate_raw.data() + e * gate_stride + lay.gate_expert_bytes,
                            lay.up_expert_bytes);
            } else {
                std::memcpy(slot + lay.up_offset, up_raw.data() + e * up_stride,
                            lay.up_expert_bytes);
            }
            std::memcpy(slot + lay.down_offset, down_raw.data() + e * down_stride,
                        lay.down_expert_bytes);
        }

        std::vector<MoEExpertSlot> table(w.config().n_experts);
        for (std::uint32_t e = 0; e < w.config().n_experts; ++e) table[e] = {0u, e};
        slot_table = ZeroCopyBuffer(table.size() * sizeof(MoEExpertSlot));
        std::memcpy(slot_table.contents(), table.data(), slot_table.size());

        residency.expert_cache = experts.native_buffer();
        residency.expert_cache_offset = 0;
        residency.staging_ring = nullptr;
        residency.staging_ring_offset = 0;
        residency.slot_table = slot_table.native_buffer();
        residency.slot_table_offset = 0;
        residency.slot_stride_bytes = slot_stride;
    }
};

} // namespace

int main(int argc, char** argv) {
    const std::string path =
        (argc > 1)
            ? argv[1]
            : "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
              "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf";
    const std::uint32_t layer = argc > 2 ? static_cast<std::uint32_t>(std::stoul(argv[2])) : 0;
    try {
        const auto gguf = GgufFile::open(path);
        const Qwen4ExpWeights w = Qwen4ExpWeights::bind(gguf);
        const auto& cfg = w.config();
        if (cfg.is_full_attention(layer)) {
            std::cerr << "layer " << layer << " is full attention, not SSM\n";
            return 2;
        }
        std::cout << "arch=" << gguf.architecture() << " layer=" << layer
                  << " d_model=" << cfg.d_model << " experts=" << cfg.n_experts
                  << " top_k=" << cfg.top_k_experts << " hc=" << cfg.hyper_connection_count
                  << "\n";

        MetalDevice device;
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        ShaderRuntime runtime(device.handle(), std::move(opts));
        DenseKernels dense(device.handle(), runtime);
        GatedDeltaNet gdn(device.handle(), runtime);
        MoEKernels moe(device.handle(), runtime);
        HyperConnection hc(device.handle(), runtime);

        std::cout << "uploading layer weights...\n";
        LayerGpu gpu(w, layer);
        std::cout << "expert slots: " << gpu.expert_bytes / (1024 * 1024) << " MiB\n";

        // F16-rounded residual streams, shared by the GPU and the oracle.
        const std::uint32_t H = cfg.hyper_connection_count * cfg.d_model;
        std::vector<float> streams_host(H);
        for (std::uint32_t s = 0; s < cfg.hyper_connection_count; ++s) {
            for (std::uint32_t i = 0; i < cfg.d_model; ++i) {
                streams_host[static_cast<std::size_t>(s) * cfg.d_model + i] =
                    std::sin(static_cast<float>(i + s * 17 + 1)) * 0.2f;
            }
        }
        for (auto& v : streams_host) v = f16_to_f32(f32_to_f16(v));

        ZeroCopyBuffer streams(H * sizeof(std::uint16_t));
        {
            auto* p = static_cast<std::uint16_t*>(streams.contents());
            for (std::uint32_t i = 0; i < H; ++i) p[i] = f32_to_f16(streams_host[i]);
        }

        const auto want = reference_ssm_layer(w, layer, streams_host);

        Qwen4ExpSsmLayer metal_layer(cfg, dense, gdn, moe, hc, {.max_chunk_tokens = 4});
        GatedDeltaNetState state(cfg.ssm_config());
        metal_layer.run(gpu.lw, state, streams.native_buffer(), 1, gpu.residency, 0, 0);

        const auto* got_p = static_cast<const std::uint16_t*>(streams.contents());
        double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
        for (std::uint32_t i = 0; i < H; ++i) {
            const float got = f16_to_f32(got_p[i]);
            const double diff = static_cast<double>(got) - want[i];
            max_abs = std::max(max_abs, std::abs(diff));
            diff_sq += diff * diff;
            dot += static_cast<double>(got) * want[i];
            na += static_cast<double>(got) * got;
            nb += static_cast<double>(want[i]) * want[i];
        }
        const double cosine = dot / (std::sqrt(na * nb) + 1e-12);
        const double rel_l2 = std::sqrt(diff_sq / (nb + 1e-12));
        std::cout << "max_abs_diff=" << max_abs << " rel_l2=" << rel_l2
                  << " cosine=" << cosine << "\n";
        return (cosine > 0.999 && rel_l2 < 5e-2) ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
