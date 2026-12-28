// qwen4exp Metal SSM layer parity against the CPU tracer oracle.
//
// Weight-free: a synthetic GGUF is built in a temp directory, bound by the
// existing CPU runner (the oracle), and the same tensors are uploaded to
// Metal buffers. The Metal layer must reproduce reference_ssm_layer within F16
// tolerance, for two layers whose routed experts use different quant layouts
// (IQ4_XS gate/up + Q4_K down, then Q8_0 gate/up + F16 down).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/qwen4exp_ssm.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#include "qwen4exp_test_model.hpp"

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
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
using m1infer::metal::QuantType;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;
using m1infer::metal::ZeroCopyBuffer;

constexpr std::uint32_t kD = 256;
constexpr std::uint32_t kHc = 4;
constexpr std::uint32_t kLowRank = 32;
constexpr std::uint32_t kNK = 2;
constexpr std::uint32_t kNV = 4;
constexpr std::uint32_t kDH = 32;
constexpr std::uint32_t kQkv = (2 * kNK + kNV) * kDH; // 256
constexpr std::uint32_t kInner = kNV * kDH;            // 128
constexpr std::uint32_t kExperts = 4;
constexpr std::uint32_t kTopK = 2;
constexpr std::uint32_t kExpertFF = 256;
constexpr std::uint32_t kSharedFF = 256;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kStreamElems = kHc * kD; // 1024
constexpr std::uint32_t kVocab = 16;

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

float round_f16(float v) { return f16_to_f32(f32_to_f16(v)); }

std::uint32_t align256(std::uint32_t v) { return (v + 255u) & ~255u; }

// ---- synthetic quantized expert payloads with valid block scales ----------
// The q values are arbitrary but the block scales are kept small so F16
// intermediates never approach saturation: the point is dispatch and layout,
// not quantizer stress.

std::vector<std::uint8_t> make_quant_bytes(GgmlType type, std::uint64_t n_elements,
                                           std::uint32_t seed) {
    std::vector<std::uint8_t> out;
    const std::uint16_t d = f32_to_f16(0.001f);
    const std::uint16_t dmin = f32_to_f16(0.0f);
    if (type == GgmlType::F16) {
        out.resize(n_elements * 2);
        auto* p = reinterpret_cast<std::uint16_t*>(out.data());
        for (std::uint64_t i = 0; i < n_elements; ++i) {
            const float v = (static_cast<float>((i * 37u + seed) % 199u) / 100.0f - 1.0f) * 0.1f;
            p[i] = f32_to_f16(v);
        }
        return out;
    }
    if (type == GgmlType::Q8_0) {
        const std::uint64_t nb = n_elements / 32;
        out.resize(nb * 34);
        for (std::uint64_t b = 0; b < nb; ++b) {
            std::uint8_t* blk = out.data() + b * 34;
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<std::uint8_t>(
                    static_cast<std::int8_t>((static_cast<int>(b * 31 + i * 13 + seed) % 255) - 127));
            }
        }
        return out;
    }
    if (type == GgmlType::IQ4_XS) {
        const std::uint64_t nb = n_elements / 256;
        out.resize(nb * 136);
        for (std::uint64_t b = 0; b < nb; ++b) {
            std::uint8_t* blk = out.data() + b * 136;
            std::memcpy(blk, &d, 2);
            const std::uint16_t scales_h = 0x5555u; // every sub-block's high 2 bits = 1
            std::memcpy(blk + 2, &scales_h, 2);
            for (int i = 0; i < 4; ++i) blk[4 + i] = 0xFFu;
            for (int i = 0; i < 128; ++i) {
                blk[8 + i] = static_cast<std::uint8_t>((i * 29 + b * 11 + seed) & 0xFF);
            }
        }
        return out;
    }
    if (type == GgmlType::Q4_K) {
        const std::uint64_t nb = n_elements / 256;
        out.resize(nb * 144);
        for (std::uint64_t b = 0; b < nb; ++b) {
            std::uint8_t* blk = out.data() + b * 144;
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
            for (int i = 0; i < 12; ++i) blk[4 + i] = 0x01u;
            for (int i = 0; i < 128; ++i) {
                blk[16 + i] = static_cast<std::uint8_t>((i * 17 + b * 7 + seed) & 0xFF);
            }
        }
        return out;
    }
    throw std::runtime_error("make_quant_bytes: unsupported type");
}

q4test::SynTensor make_expert_tensor(std::string name, std::vector<std::uint64_t> dims,
                                    GgmlType type, std::uint32_t seed) {
    q4test::SynTensor t;
    t.name = std::move(name);
    t.dims = std::move(dims);
    t.type = type;
    std::uint64_t elems = 1;
    for (const auto v : t.dims) elems *= v;
    t.data = make_quant_bytes(type, elems, seed);
    return t;
}

// ---- model file -----------------------------------------------------------

void write_metadata(q4test::GgufBuilder& b) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", kLayers);
    b.write_kv_u32("qwen4exp.embedding_length", kD);
    b.write_kv_u32("qwen4exp.attention.head_count", 8);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.write_kv_u32("qwen4exp.attention.key_length", kDH);
    b.write_kv_u32("qwen4exp.full_attention_interval", 0);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.context_length", 1024);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", kDH);
    b.write_kv_u32("qwen4exp.ssm.group_count", kNK);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", kNV);
    b.write_kv_u32("qwen4exp.ssm.inner_size", kInner);
    b.write_kv_u32("qwen4exp.expert_count", kExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", kTopK);
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", kExpertFF);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kSharedFF);
    b.write_kv_u32("qwen4exp.hyper_connection.count", kHc);
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", kLowRank);
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 3);
    b.write_kv_i32_array("qwen4exp.ple.layers", {});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {4});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 1});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});
}

struct ModelFile {
    std::filesystem::path path;
    ~ModelFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

ModelFile write_model(const std::string& stem, const std::vector<q4test::SynTensor>& tensors) {
    ModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    q4test::GgufBuilder meta;
    write_metadata(meta);

    q4test::GgufBuilder b;
    b.write_header(tensors.size(), meta.kv_count);
    b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());

    std::vector<std::uint64_t> offsets;
    std::uint64_t cursor = 0;
    for (const auto& t : tensors) {
        offsets.push_back(cursor);
        cursor += t.data.size();
        cursor = (cursor + 31u) & ~std::uint64_t(31u);
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        b.write_tensor_info(tensors[i].name, tensors[i].dims, tensors[i].type, offsets[i]);
    }
    b.pad_to(32);
    const std::uint64_t data_start = b.buf.size();
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
        b.buf.insert(b.buf.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    std::ofstream file(out.path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(b.buf.data()),
               static_cast<std::streamsize>(b.buf.size()));
    return out;
}

std::vector<q4test::SynTensor> make_model() {
    std::vector<q4test::SynTensor> ts;
    auto dense = [&](const std::string& name, std::vector<std::uint64_t> dims, float scale) {
        ts.push_back(q4test::make_tensor(name, std::move(dims), GgmlType::F32, scale));
    };
    const std::uint32_t H = kStreamElems;
    dense("token_embd.weight", {kD, kVocab}, 0.1f);
    dense("output.weight", {kD, kVocab}, 0.1f);
    dense("output_hc_norm.weight", {H}, 0.1f);
    dense("output_hc_down.weight", {H, kLowRank}, 0.1f);
    dense("output_hc_up.weight", {kLowRank, H}, 0.1f);

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* tag : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + tag + "_";
            dense(h + "norm.weight", {H}, 0.1f);
            dense(h + "down_inject.weight", {H, kLowRank + kHc}, 0.1f);
            dense(h + "up.weight", {kLowRank, H}, 0.1f);
        }
        dense(p + "ffn_gate_inp.weight", {kD, kExperts}, 0.1f);
        dense(p + "ffn_gate_inp_shexp.weight", {kD}, 0.1f);
        // Layer 0: IQ4_XS gate/up + Q4_K down (the real model's common case).
        // Layer 1: Q8_0 gate/up + F16 down (per-layer dispatch, not layer 0's).
        const GgmlType gate_type = l == 0 ? GgmlType::IQ4_XS : GgmlType::Q8_0;
        const GgmlType down_type = l == 0 ? GgmlType::Q4_K : GgmlType::F16;
        ts.push_back(make_expert_tensor(p + "ffn_gate_exps.weight", {kD, kExpertFF, kExperts},
                                        gate_type, 3 + l));
        ts.push_back(make_expert_tensor(p + "ffn_up_exps.weight", {kD, kExpertFF, kExperts},
                                        gate_type, 7 + l));
        ts.push_back(make_expert_tensor(p + "ffn_down_exps.weight", {kExpertFF, kD, kExperts},
                                        down_type, 11 + l));
        dense(p + "ffn_gate_shexp.weight", {kD, kSharedFF}, 0.05f);
        dense(p + "ffn_up_shexp.weight", {kD, kSharedFF}, 0.05f);
        dense(p + "ffn_down_shexp.weight", {kSharedFF, kD}, 0.05f);
        dense(p + "attn_qkv_gate.weight", {kD, kQkv + kInner}, 0.05f);
        dense(p + "ssm_a", {kNV}, 0.1f);
        dense(p + "ssm_beta_alpha.weight", {kD, 2 * kNV}, 0.1f);
        dense(p + "ssm_conv1d.weight", {4, kQkv}, 0.1f);
        dense(p + "ssm_dt.bias", {kNV}, 0.1f);
        dense(p + "ssm_norm.weight", {kDH}, 0.1f);
        dense(p + "ssm_out.weight", {kInner, kD}, 0.05f);
    }
    return ts;
}

// ---- Metal upload helpers -------------------------------------------------

struct GpuTensor {
    ZeroCopyBuffer buf;
    TensorSlice slice;
};

struct MetalEnv {
    MetalDevice device;
    ShaderRuntime runtime;
    DenseKernels dense;
    GatedDeltaNet gdn;
    MoEKernels moe;
    HyperConnection hc;

    MetalEnv()
        : device(),
          runtime(device.handle(), make_opts()),
          dense(device.handle(), runtime),
          gdn(device.handle(), runtime),
          moe(device.handle(), runtime),
          hc(device.handle(), runtime) {}

    static ShaderLibraryOptions make_opts() {
        ShaderLibraryOptions opts;
        opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        return opts;
    }
};

// Dense linears are uploaded as F16 (the GEMV kernel takes F16 weights with
// F16 activations); norms and the GatedDeltaNet scalars stay F32.
GpuTensor upload_dense(const Qwen4ExpWeights& w, const std::string& name, bool as_f16) {
    const auto* t = w.find(name);
    REQUIRE(t != nullptr);
    const auto vals = w.read_f32(name);
    GpuTensor g;
    if (as_f16) {
        g.buf = ZeroCopyBuffer(vals.size() * sizeof(std::uint16_t));
        auto* p = static_cast<std::uint16_t*>(g.buf.contents());
        for (std::size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16(vals[i]);
        g.slice.qtype = QuantType::F16;
    } else {
        g.buf = ZeroCopyBuffer(vals.size() * sizeof(float));
        std::memcpy(g.buf.contents(), vals.data(), vals.size() * sizeof(float));
        g.slice.qtype = QuantType::F32;
    }
    g.slice.mtl_buffer = g.buf.native_buffer();
    g.slice.offset = 0;
    for (int i = 0; i < 4; ++i) {
        g.slice.ne[i] = i < static_cast<int>(t->n_dims) ? t->dims[i] : 1;
    }
    return g;
}

struct LayerGpu {
    std::vector<GpuTensor> tensors;
    Qwen4ExpSsmLayerWeights lw;
    ZeroCopyBuffer experts;
    ZeroCopyBuffer slot_table;
    Qwen4ExpExpertResidency residency;

    LayerGpu(const Qwen4ExpWeights& w, std::uint32_t layer)
        : tensors(), experts(), slot_table() {
        tensors.reserve(32);
        const std::string p = "blk." + std::to_string(layer) + ".";
        auto up = [&](const std::string& name) -> TensorSlice& {
            tensors.push_back(upload_dense(w, name, /*as_f16=*/false));
            return tensors.back().slice;
        };
        auto up_lin = [&](const std::string& name) -> TensorSlice& {
            tensors.push_back(upload_dense(w, name, /*as_f16=*/true));
            return tensors.back().slice;
        };

        // Hyper-Connections (FP32 device buffers).
        lw.hc_attn.norm_weight = up(p + "hc_attn_norm.weight").mtl_buffer;
        lw.hc_attn.down_inject_weight = up(p + "hc_attn_down_inject.weight").mtl_buffer;
        lw.hc_attn.up_weight = up(p + "hc_attn_up.weight").mtl_buffer;
        lw.hc_ffn.norm_weight = up(p + "hc_ffn_norm.weight").mtl_buffer;
        lw.hc_ffn.down_inject_weight = up(p + "hc_ffn_down_inject.weight").mtl_buffer;
        lw.hc_ffn.up_weight = up(p + "hc_ffn_up.weight").mtl_buffer;

        lw.attn_qkv_gate = up_lin(p + "attn_qkv_gate.weight");
        lw.attn_qkv_gate.ne[1] = kQkv;
        lw.attn_gate = lw.attn_qkv_gate;
        lw.attn_gate.offset += static_cast<std::size_t>(kQkv) * kD * sizeof(std::uint16_t);
        lw.attn_gate.ne[1] = kInner;
        lw.ssm_beta_alpha = up_lin(p + "ssm_beta_alpha.weight");
        lw.ssm_beta_alpha.ne[1] = kNV;
        lw.ssm_alpha = lw.ssm_beta_alpha;
        lw.ssm_alpha.offset += static_cast<std::size_t>(kNV) * kD * sizeof(std::uint16_t);
        lw.ssm_alpha.ne[1] = kNV;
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

        // Per-layer expert layout drives the slot geometry, never layer 0's.
        const auto& lay = w.expert_layout(layer);
        lw.expert_layout = lay;
        const std::size_t slot_stride = align256(static_cast<std::uint32_t>(lay.payload_bytes()));
        experts = ZeroCopyBuffer(static_cast<std::size_t>(kExperts) * slot_stride);
        std::memset(experts.contents(), 0, experts.size());

        const auto* gate_t = w.find(p + "ffn_gate_exps.weight");
        const auto* up_t = w.find(p + "ffn_up_exps.weight");
        const auto* down_t = w.find(p + "ffn_down_exps.weight");
        REQUIRE(gate_t != nullptr);
        REQUIRE(up_t != nullptr);
        REQUIRE(down_t != nullptr);
        const auto gate_raw = w.read_raw(p + "ffn_gate_exps.weight");
        const auto up_raw = w.read_raw(p + "ffn_up_exps.weight");
        const auto down_raw = w.read_raw(p + "ffn_down_exps.weight");
        const std::uint64_t gate_stride = gate_t->byte_size / kExperts;
        const std::uint64_t up_stride = up_t->byte_size / kExperts;
        const std::uint64_t down_stride = down_t->byte_size / kExperts;
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            auto* slot = static_cast<std::uint8_t*>(experts.contents()) +
                         static_cast<std::size_t>(e) * slot_stride;
            std::memcpy(slot + lay.gate_offset, gate_raw.data() + e * gate_stride,
                        lay.gate_expert_bytes);
            std::memcpy(slot + lay.up_offset, up_raw.data() + e * up_stride,
                        lay.up_expert_bytes);
            std::memcpy(slot + lay.down_offset, down_raw.data() + e * down_stride,
                        lay.down_expert_bytes);
        }

        std::vector<MoEExpertSlot> table(kExperts);
        for (std::uint32_t e = 0; e < kExperts; ++e) table[e] = {0u, e};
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

std::vector<float> random_streams(std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> v(kStreamElems);
    for (auto& x : v) x = round_f16(dist(rng));
    return v;
}

std::vector<float> read_f16(const ZeroCopyBuffer& buf, std::size_t n) {
    const auto* p = static_cast<const std::uint16_t*>(buf.contents());
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
    return out;
}

// Runs one layer for `n_tokens` and returns the F16-rounded streams after it.
std::vector<float> run_metal(MetalEnv& env, const Qwen4ExpWeights& w, std::uint32_t layer,
                            const std::vector<float>& streams_in, std::uint32_t n_tokens) {
    LayerGpu gpu(w, layer);
    Qwen4ExpSsmLayer metal_layer(w.config(), env.dense, env.gdn, env.moe, env.hc,
                                 {.max_chunk_tokens = 8});
    GatedDeltaNetState state(w.config().ssm_config());

    ZeroCopyBuffer streams(static_cast<std::size_t>(n_tokens) * kStreamElems *
                           sizeof(std::uint16_t));
    {
        auto* p = static_cast<std::uint16_t*>(streams.contents());
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            for (std::uint32_t i = 0; i < kStreamElems; ++i) {
                p[static_cast<std::size_t>(t) * kStreamElems + i] = f32_to_f16(streams_in[i]);
            }
        }
    }

    metal_layer.run(gpu.lw, state, streams.native_buffer(), n_tokens, gpu.residency);
    return read_f16(streams, static_cast<std::size_t>(n_tokens) * kStreamElems);
}

// The layer stores every inter-op boundary as F16, so parity is checked
// against that rounding, not against exact F32.
constexpr float kF16Tolerance = 2e-3f;

void check_streams(const std::vector<float>& got, const std::vector<float>& want,
                   std::uint32_t n = kStreamElems) {
    REQUIRE(got.size() >= n);
    for (std::uint32_t i = 0; i < n; ++i) {
        INFO("stream element ", i);
        CHECK(std::abs(got[i] - want[i]) <= kF16Tolerance);
    }
}

} // namespace

TEST_CASE("qwen4exp Metal SSM layer matches the CPU oracle per layer layout") {
    MetalEnv env;
    const auto tensors = make_model();
    auto file = write_model("m1infer_qwen4exp_ssm_parity", tensors);
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);
    const auto& cfg = runner.config();
    REQUIRE(cfg.n_layers == kLayers);
    CHECK_FALSE(cfg.is_full_attention(0));
    CHECK_FALSE(cfg.is_full_attention(1));

    // Per-layer layouts differ, and the layer dispatches on each layer's own.
    const auto& l0 = runner.weights().expert_layout(0);
    const auto& l1 = runner.weights().expert_layout(1);
    CHECK(l0.gate_type == GgmlType::IQ4_XS);
    CHECK(l0.down_type == GgmlType::Q4_K);
    CHECK(l1.gate_type == GgmlType::Q8_0);
    CHECK(l1.down_type == GgmlType::F16);
    CHECK(l0.gate_expert_bytes != l1.gate_expert_bytes);
    CHECK(l0.down_expert_bytes != l1.down_expert_bytes);

    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        INFO("layer ", layer);
        const auto streams = random_streams(1234 + layer);
        const auto want = reference_ssm_layer(runner.weights(), layer, streams);
        const auto got = run_metal(env, runner.weights(), layer, streams, 1);
        check_streams(got, want);
    }
}

TEST_CASE("shared-expert composition matches the oracle with routed experts zeroed") {
    MetalEnv env;
    auto tensors = make_model();
    for (auto& t : tensors) {
        if (t.name.find("ffn_down_exps.weight") != std::string::npos) {
            std::fill(t.data.begin(), t.data.end(), 0);
        }
    }
    auto file = write_model("m1infer_qwen4exp_ssm_shared", tensors);
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);

    const auto streams = random_streams(77);
    const auto want = reference_ssm_layer(runner.weights(), 0, streams);
    const auto got = run_metal(env, runner.weights(), 0, streams, 1);
    check_streams(got, want);

    // The shared expert actually contributes: the result is not the HC bypass.
    bool differs_from_input = false;
    for (std::uint32_t i = 0; i < kStreamElems; ++i) {
        differs_from_input = differs_from_input || std::abs(want[i] - streams[i]) > 1e-4f;
    }
    CHECK(differs_from_input);
}

TEST_CASE("qwen4exp Metal SSM layer chunk path is causal and matches the oracle's first token") {
    MetalEnv env;
    auto file = write_model("m1infer_qwen4exp_ssm_chunk", make_model());
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);
    const auto streams = random_streams(99);

    const auto want = reference_ssm_layer(runner.weights(), 0, streams);
    const auto got = run_metal(env, runner.weights(), 0, streams, 3);

    // Token 0 of a 3-token chunk sees no future tokens, so it must equal the
    // single-token oracle even though the prefill GDN scan handles the chunk.
    check_streams(got, want, kStreamElems);
}

// The prefill WY scan and the single-token recurrence are two algorithms for
// the same GatedDeltaNet recurrence: they must agree token for token. This is
// weight-free and uses the real head geometry (16 K heads, 32 V heads,
// d_head 128), where the WY path's d_head/8 state blocks are all live.
TEST_CASE("GatedDeltaNet chunked prefill matches token-by-token evaluation") {
    MetalEnv env;
    m1infer::metal::GatedDeltaNetConfig cfg; // real geometry: 16/32 heads, d_head 128
    cfg.ssm_a_is_log = false;
    cfg.gate_activation = m1infer::metal::GdnGateActivation::Sigmoid;

    const std::uint32_t T = 8;
    const std::uint32_t qkv_dim = cfg.qkv_dim();
    const std::uint32_t inner = cfg.inner_size();
    const std::uint32_t nv = cfg.n_v_heads;
    const std::uint32_t dh = cfg.d_head;
    const std::uint32_t K = cfg.conv_kernel;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    ZeroCopyBuffer qkv(static_cast<std::size_t>(T) * qkv_dim * 2);
    ZeroCopyBuffer alpha(static_cast<std::size_t>(T) * nv * 2);
    ZeroCopyBuffer beta(static_cast<std::size_t>(T) * nv * 2);
    ZeroCopyBuffer gate(static_cast<std::size_t>(T) * inner * 2);
    auto fill_f16 = [&](ZeroCopyBuffer& b, std::size_t n) {
        auto* p = static_cast<std::uint16_t*>(b.contents());
        for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    };
    fill_f16(qkv, static_cast<std::size_t>(T) * qkv_dim);
    fill_f16(alpha, static_cast<std::size_t>(T) * nv);
    fill_f16(beta, static_cast<std::size_t>(T) * nv);
    fill_f16(gate, static_cast<std::size_t>(T) * inner);

    ZeroCopyBuffer conv_w(static_cast<std::size_t>(qkv_dim) * K * 4);
    ZeroCopyBuffer ssm_a(static_cast<std::size_t>(nv) * 4);
    ZeroCopyBuffer dt_bias(static_cast<std::size_t>(nv) * 4);
    ZeroCopyBuffer norm_w(static_cast<std::size_t>(dh) * 4);
    auto* cw = static_cast<float*>(conv_w.contents());
    for (std::size_t i = 0; i < static_cast<std::size_t>(qkv_dim) * K; ++i) cw[i] = dist(rng);
    auto* sa = static_cast<float*>(ssm_a.contents());
    for (std::uint32_t i = 0; i < nv; ++i) sa[i] = -dist(rng) * 2.0f;
    auto* db = static_cast<float*>(dt_bias.contents());
    for (std::uint32_t i = 0; i < nv; ++i) db[i] = dist(rng);
    auto* nw = static_cast<float*>(norm_w.contents());
    for (std::uint32_t i = 0; i < dh; ++i) nw[i] = 0.5f + dist(rng);

    ZeroCopyBuffer out_chunk(static_cast<std::size_t>(T) * inner * 2);
    ZeroCopyBuffer out_seq(static_cast<std::size_t>(T) * inner * 2);

    GatedDeltaNetState s_chunk(cfg);
    GatedDeltaNetState s_seq(cfg);

    {
        void* cmd = env.dense.new_command_buffer();
        env.gdn.forward(cmd, cfg, qkv.native_buffer(), alpha.native_buffer(),
                        beta.native_buffer(), gate.native_buffer(), conv_w.native_buffer(),
                        ssm_a.native_buffer(), dt_bias.native_buffer(), norm_w.native_buffer(),
                        s_chunk, out_chunk.native_buffer(), T);
        env.dense.commit_and_wait(cmd);
    }
    for (std::uint32_t t = 0; t < T; ++t) {
        void* cmd = env.dense.new_command_buffer();
        env.gdn.forward_offset(
            cmd, cfg,
            qkv.native_buffer(), static_cast<std::size_t>(t) * qkv_dim * 2,
            alpha.native_buffer(), static_cast<std::size_t>(t) * nv * 2,
            beta.native_buffer(), static_cast<std::size_t>(t) * nv * 2,
            gate.native_buffer(), static_cast<std::size_t>(t) * inner * 2,
            conv_w.native_buffer(), 0, ssm_a.native_buffer(), 0, dt_bias.native_buffer(), 0,
            norm_w.native_buffer(), 0, s_seq, out_seq.native_buffer(),
            static_cast<std::size_t>(t) * inner * 2, 1);
        env.dense.commit_and_wait(cmd);
    }

    const auto chunk = read_f16(out_chunk, static_cast<std::size_t>(T) * inner);
    const auto seq = read_f16(out_seq, static_cast<std::size_t>(T) * inner);
    double dot = 0, na = 0, nb = 0, max_abs = 0;
    for (std::size_t i = 0; i < chunk.size(); ++i) {
        dot += static_cast<double>(chunk[i]) * seq[i];
        na += static_cast<double>(chunk[i]) * chunk[i];
        nb += static_cast<double>(seq[i]) * seq[i];
        max_abs = std::max(max_abs, static_cast<double>(std::abs(chunk[i] - seq[i])));
    }
    INFO("max_abs_diff ", max_abs);
    CHECK(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12) >= 0.9999);
}

// The SSM projection writes qkv and gate as one interleaved [tokens, qkv+inner]
// row. GatedDeltaNet reads them as two contiguous buffers, so a multi-token
// chunk must still equal evaluating the same tokens one at a time (which is
// the only shape where the interleaved and split layouts coincide).
TEST_CASE("qwen4exp Metal SSM layer chunk matches token-by-token over a sequence") {
    MetalEnv env;
    auto file = write_model("m1infer_qwen4exp_ssm_seq", make_model());
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);
    const auto& cfg = runner.config();
    LayerGpu gpu(runner.weights(), 0);
    Qwen4ExpSsmLayer metal_layer(cfg, env.dense, env.gdn, env.moe, env.hc,
                                 {.max_chunk_tokens = 8});

    const std::uint32_t T = 3;
    std::vector<std::vector<float>> in(T);
    for (std::uint32_t t = 0; t < T; ++t) in[t] = random_streams(1000 + t);

    ZeroCopyBuffer chunk(static_cast<std::size_t>(T) * kStreamElems * 2);
    {
        auto* p = static_cast<std::uint16_t*>(chunk.contents());
        for (std::uint32_t t = 0; t < T; ++t) {
            for (std::uint32_t i = 0; i < kStreamElems; ++i) {
                p[static_cast<std::size_t>(t) * kStreamElems + i] = f32_to_f16(in[t][i]);
            }
        }
    }
    GatedDeltaNetState s_chunk(cfg.ssm_config());
    metal_layer.run(gpu.lw, s_chunk, chunk.native_buffer(), T, gpu.residency);
    const auto chunk_out = read_f16(chunk, static_cast<std::size_t>(T) * kStreamElems);

    GatedDeltaNetState s_seq(cfg.ssm_config());
    std::vector<std::vector<float>> seq_out(T);
    for (std::uint32_t t = 0; t < T; ++t) {
        ZeroCopyBuffer one(static_cast<std::size_t>(kStreamElems) * 2);
        auto* p = static_cast<std::uint16_t*>(one.contents());
        for (std::uint32_t i = 0; i < kStreamElems; ++i) p[i] = f32_to_f16(in[t][i]);
        metal_layer.run(gpu.lw, s_seq, one.native_buffer(), 1, gpu.residency);
        seq_out[t] = read_f16(one, kStreamElems);
    }

    for (std::uint32_t t = 0; t < T; ++t) {
        INFO("token ", t);
        check_streams(std::vector<float>(chunk_out.begin() + static_cast<std::ptrdiff_t>(t) * kStreamElems,
                                         chunk_out.begin() + static_cast<std::ptrdiff_t>(t + 1) * kStreamElems),
                      seq_out[t]);
    }
}

TEST_CASE("qwen4exp Metal SSM layer M=2..4 verify passes match sequential M=1 (#307)") {
    MetalEnv env;
    auto file = write_model("m1infer_qwen4exp_ssm_verify_307", make_model());
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);
    const auto& cfg = runner.config();
    LayerGpu gpu(runner.weights(), 0);
    Qwen4ExpSsmLayer metal_layer(cfg, env.dense, env.gdn, env.moe, env.hc,
                                 {.max_chunk_tokens = 8});

    for (std::uint32_t M : {2u, 3u, 4u}) {
        INFO("M=", M);
        std::vector<std::vector<float>> in(M);
        for (std::uint32_t t = 0; t < M; ++t) in[t] = random_streams(3070 + M * 10 + t);

        ZeroCopyBuffer chunk(static_cast<std::size_t>(M) * kStreamElems * 2);
        auto* cp = static_cast<std::uint16_t*>(chunk.contents());
        for (std::uint32_t t = 0; t < M; ++t) {
            for (std::uint32_t i = 0; i < kStreamElems; ++i) {
                cp[static_cast<std::size_t>(t) * kStreamElems + i] = f32_to_f16(in[t][i]);
            }
        }
        GatedDeltaNetState s_batch(cfg.ssm_config());
        metal_layer.run(gpu.lw, s_batch, chunk.native_buffer(), M, gpu.residency);
        const auto batch_out = read_f16(chunk, static_cast<std::size_t>(M) * kStreamElems);

        GatedDeltaNetState s_seq(cfg.ssm_config());
        for (std::uint32_t t = 0; t < M; ++t) {
            ZeroCopyBuffer one(static_cast<std::size_t>(kStreamElems) * 2);
            auto* op = static_cast<std::uint16_t*>(one.contents());
            for (std::uint32_t i = 0; i < kStreamElems; ++i) op[i] = f32_to_f16(in[t][i]);
            metal_layer.run(gpu.lw, s_seq, one.native_buffer(), 1, gpu.residency);
            const auto seq_out = read_f16(one, kStreamElems);
            INFO("token ", t);
            check_streams(
                std::vector<float>(
                    batch_out.begin() + static_cast<std::ptrdiff_t>(t) * kStreamElems,
                    batch_out.begin() + static_cast<std::ptrdiff_t>(t + 1) * kStreamElems),
                seq_out);
        }
    }
}

TEST_CASE("qwen4exp Metal SSM layer M=5..8 verify defers FFN commit (#331)") {
    MetalEnv env;
    auto file = write_model("m1infer_qwen4exp_ssm_defer_331", make_model());
    const auto gguf = GgufFile::open(file.path);
    const Qwen4ExpRunner runner(gguf);
    const auto& cfg = runner.config();
    LayerGpu gpu(runner.weights(), 0);
    Qwen4ExpSsmLayer metal_layer(cfg, env.dense, env.gdn, env.moe, env.hc,
                                 {.max_chunk_tokens = 8});

    for (std::uint32_t M = 1; M <= 8; ++M) {
        INFO("M=", M);
        std::vector<std::vector<float>> in(M);
        for (std::uint32_t t = 0; t < M; ++t) in[t] = random_streams(3310 + M * 10 + t);

        ZeroCopyBuffer chunk(static_cast<std::size_t>(M) * kStreamElems * 2);
        auto* cp = static_cast<std::uint16_t*>(chunk.contents());
        for (std::uint32_t t = 0; t < M; ++t) {
            for (std::uint32_t i = 0; i < kStreamElems; ++i) {
                cp[static_cast<std::size_t>(t) * kStreamElems + i] = f32_to_f16(in[t][i]);
            }
        }

        Qwen4ExpExpertResidency deferred = gpu.residency;
        std::uint32_t defer_calls = 0;
        void* deferred_cmd = nullptr;
        deferred.defer_ffn_commit = [&](void* cmd, std::string_view) {
            ++defer_calls;
            deferred_cmd = cmd;
        };
        GatedDeltaNetState s_batch(cfg.ssm_config());
        metal_layer.run(gpu.lw, s_batch, chunk.native_buffer(), M, deferred);
        CHECK(defer_calls == 1u);
        REQUIRE(deferred_cmd != nullptr);
        env.dense.wait_completed(deferred_cmd);
        const auto batch_out = read_f16(chunk, static_cast<std::size_t>(M) * kStreamElems);

        if (M >= 5u) {
            GatedDeltaNetState s_seq(cfg.ssm_config());
            for (std::uint32_t t = 0; t < M; ++t) {
                ZeroCopyBuffer one(static_cast<std::size_t>(kStreamElems) * 2);
                auto* op = static_cast<std::uint16_t*>(one.contents());
                for (std::uint32_t i = 0; i < kStreamElems; ++i) op[i] = f32_to_f16(in[t][i]);
                metal_layer.run(gpu.lw, s_seq, one.native_buffer(), 1, gpu.residency);
                const auto seq_out = read_f16(one, kStreamElems);
                INFO("token ", t);
                check_streams(
                    std::vector<float>(
                        batch_out.begin() + static_cast<std::ptrdiff_t>(t) * kStreamElems,
                        batch_out.begin() + static_cast<std::ptrdiff_t>(t + 1) * kStreamElems),
                    seq_out);
            }
        }
    }
}

// The batched dense linear (M > 1) selects a different kernel from the
// single-token GEMV. At the real trunk dimensions every row must still match
// the GEMV result for that row.
TEST_CASE("dense linear batched matches per-row at real dimensions") {
    MetalEnv env;
    constexpr std::uint32_t K = 2048;
    constexpr std::uint32_t N = 8192;
    constexpr std::uint32_t M = 8;

    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    ZeroCopyBuffer w(static_cast<std::size_t>(N) * K * 2);
    ZeroCopyBuffer x(static_cast<std::size_t>(M) * K * 2);
    ZeroCopyBuffer y_batch(static_cast<std::size_t>(M) * N * 2);
    ZeroCopyBuffer y_seq(static_cast<std::size_t>(M) * N * 2);
    auto fill = [&](ZeroCopyBuffer& b, std::size_t n) {
        auto* p = static_cast<std::uint16_t*>(b.contents());
        for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    };
    fill(w, static_cast<std::size_t>(N) * K);
    fill(x, static_cast<std::size_t>(M) * K);

    TensorSlice ws;
    ws.mtl_buffer = w.native_buffer();
    ws.offset = 0;
    ws.qtype = QuantType::F16;
    ws.ne[0] = K;
    ws.ne[1] = N;

    {
        void* cmd = env.dense.new_command_buffer();
        env.dense.encode_linear(cmd, ws.qtype, ws.mtl_buffer, ws.offset, x.native_buffer(), 0,
                                y_batch.native_buffer(), 0, M, N, K, true, true);
        env.dense.commit_and_wait(cmd);
    }
    for (std::uint32_t t = 0; t < M; ++t) {
        void* cmd = env.dense.new_command_buffer();
        env.dense.encode_linear(cmd, ws.qtype, ws.mtl_buffer, ws.offset, x.native_buffer(),
                                static_cast<std::size_t>(t) * K * 2, y_seq.native_buffer(),
                                static_cast<std::size_t>(t) * N * 2, 1, N, K, true, true);
        env.dense.commit_and_wait(cmd);
    }
    const auto batch = read_f16(y_batch, static_cast<std::size_t>(M) * N);
    const auto seq = read_f16(y_seq, static_cast<std::size_t>(M) * N);
    double dot = 0, na = 0, nb = 0, max_abs = 0;
    for (std::size_t i = 0; i < batch.size(); ++i) {
        dot += static_cast<double>(batch[i]) * seq[i];
        na += static_cast<double>(batch[i]) * batch[i];
        nb += static_cast<double>(seq[i]) * seq[i];
        max_abs = std::max(max_abs, static_cast<double>(std::abs(batch[i] - seq[i])));
    }
    INFO("max_abs_diff ", max_abs);
    CHECK(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12) >= 0.9999);
}
