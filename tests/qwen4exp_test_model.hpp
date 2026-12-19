#pragma once

// Synthetic qwen4exp model fixture for Prefix State tests: a tiny one-shard
// GGUF with an SSM+PLE layer (layer 0) and a full-attention layer (layer 1).
// Mirrors the fixture in test_qwen4exp_runner.cpp without touching it.

#include <m1infer/weights/gguf.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace q4test {

using namespace m1infer::weights;

class GgufBuilder {
public:
    void write_u32(std::uint32_t v) { append(&v, sizeof(v)); }
    void write_i32(std::int32_t v) { append(&v, sizeof(v)); }
    void write_u64(std::uint64_t v) { append(&v, sizeof(v)); }
    void write_f32(float v) { append(&v, sizeof(v)); }
    void write_u8(std::uint8_t v) { append(&v, sizeof(v)); }

    void write_str(std::string_view s) {
        write_u64(s.size());
        append(s.data(), s.size());
    }

    void write_header(std::uint64_t tensor_count, std::uint64_t kv_count) {
        append("GGUF", 4);
        write_u32(3);
        write_u64(tensor_count);
        write_u64(kv_count);
    }

    void write_kv_string(std::string_view key, std::string_view val) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_str(val);
    }

    void write_kv_u32(std::string_view key, std::uint32_t val) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint32));
        write_u32(val);
    }

    void write_kv_f32(std::string_view key, float val) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Float32));
        write_f32(val);
    }

    void write_kv_i32_array(std::string_view key, const std::vector<std::int32_t>& vals) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Int32));
        write_u64(vals.size());
        for (const auto v : vals) write_i32(v);
    }

    void write_kv_u64_array(std::string_view key, const std::vector<std::uint64_t>& vals) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint64));
        write_u64(vals.size());
        for (const auto v : vals) write_u64(v);
    }

    void write_kv_bool_array(std::string_view key, const std::vector<std::uint8_t>& vals) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Bool));
        write_u64(vals.size());
        for (const auto v : vals) write_u8(v);
    }

    void write_tensor_info(std::string_view name, const std::vector<std::uint64_t>& dims,
                           GgmlType type, std::uint64_t offset) {
        write_str(name);
        write_u32(static_cast<std::uint32_t>(dims.size()));
        for (const auto d : dims) write_u64(d);
        write_u32(static_cast<std::uint32_t>(type));
        write_u64(offset);
    }

    void pad_to(std::size_t alignment) {
        while (buf.size() % alignment != 0) buf.push_back(0);
    }

    std::vector<std::uint8_t> buf;
    std::uint64_t kv_count = 0;

private:
    void append(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
};

inline constexpr std::uint32_t kSynD = 8;
inline constexpr std::uint32_t kSynHc = 4;
inline constexpr std::uint32_t kSynLowRank = 4;
inline constexpr std::uint32_t kSynHeads = 2;
inline constexpr std::uint32_t kSynVHeads = 4;
inline constexpr std::uint32_t kSynHeadDim = 8;
inline constexpr std::uint32_t kSynInner = kSynVHeads * kSynHeadDim;
inline constexpr std::uint32_t kSynQkv = (2 * kSynHeads + kSynVHeads) * kSynHeadDim;
inline constexpr std::uint32_t kSynExperts = 4;
inline constexpr std::uint32_t kSynExpertFF = 32;
inline constexpr std::uint32_t kSynSharedFF = 8;
inline constexpr std::uint32_t kSynLayers = 2;
inline constexpr std::uint32_t kFwdPleHeads = 4;
inline constexpr std::uint32_t kFwdPleEmbd = 8;
inline constexpr std::uint32_t kFwdPleDim = kFwdPleHeads * kFwdPleEmbd;

struct SynTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::vector<std::uint8_t> data;
};

inline float synth_value(std::uint64_t idx, float scale = 0.2f) {
    std::uint32_t h = static_cast<std::uint32_t>(idx * 2654435761u + 0x9e3779b9u);
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return (static_cast<float>(h % 2001u) / 1000.0f - 1.0f) * scale;
}

inline SynTensor make_tensor(std::string name, std::vector<std::uint64_t> dims, GgmlType type,
                             float scale = 0.2f) {
    SynTensor t;
    t.name = std::move(name);
    t.dims = std::move(dims);
    t.type = type;
    std::array<std::uint64_t, 4> d = {1, 1, 1, 1};
    std::uint64_t elems = 1;
    for (std::size_t i = 0; i < t.dims.size(); ++i) {
        d[i] = t.dims[i];
        elems *= t.dims[i];
    }
    const std::uint64_t bytes =
        compute_tensor_bytes(d, static_cast<std::uint32_t>(t.dims.size()), type);
    t.data.resize(bytes);
    if (type == GgmlType::F32) {
        auto* p = reinterpret_cast<float*>(t.data.data());
        for (std::uint64_t i = 0; i < elems; ++i) p[i] = synth_value(i, scale);
    } else if (type == GgmlType::F16) {
        auto* p = reinterpret_cast<std::uint16_t*>(t.data.data());
        for (std::uint64_t i = 0; i < elems; ++i) {
            const __fp16 h = static_cast<__fp16>(synth_value(i, scale));
            std::memcpy(&p[i], &h, sizeof(h));
        }
    } else {
        for (std::uint64_t i = 0; i < bytes; ++i) {
            t.data[i] = static_cast<std::uint8_t>((i * 37u + 11u) & 0xFFu);
        }
    }
    return t;
}

inline void write_forward_metadata(GgufBuilder& b) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 2);
    b.write_kv_u32("qwen4exp.embedding_length", kSynD);
    b.write_kv_u32("qwen4exp.attention.head_count", 4);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.write_kv_u32("qwen4exp.attention.key_length", kSynHeadDim);
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.context_length", 1024);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", kSynHeadDim);
    b.write_kv_u32("qwen4exp.ssm.group_count", kSynHeads);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", kSynVHeads);
    b.write_kv_u32("qwen4exp.ssm.inner_size", kSynInner);
    b.write_kv_u32("qwen4exp.expert_count", kSynExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", 2);
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", kSynExpertFF);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", kSynSharedFF);
    b.write_kv_u32("qwen4exp.hyper_connection.count", kSynHc);
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", kSynLowRank);
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 8);
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", kFwdPleEmbd);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 99);
    b.write_kv_i32_array("qwen4exp.ple.layers", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 4});
}

inline std::vector<SynTensor> make_forward_model() {
    std::vector<SynTensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, GgmlType type = GgmlType::F32) {
        ts.push_back(make_tensor(std::move(name), std::move(dims), type, 0.15f));
    };
    const std::uint32_t H = kSynHc * kSynD;
    add("token_embd.weight", {kSynD, 12});
    add("output.weight", {kSynD, 12});
    add("output_hc_norm.weight", {H});
    add("output_hc_down.weight", {H, kSynLowRank});
    add("output_hc_up.weight", {kSynLowRank, H});
    add("per_layer_token_embd.weight", {kFwdPleEmbd, 80});

    for (std::uint32_t l = 0; l < kSynLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* tag : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + tag + "_";
            add(h + "norm.weight", {H});
            add(h + "down_inject.weight", {H, kSynLowRank + kSynHc});
            add(h + "up.weight", {kSynLowRank, H});
        }
        add(p + "ffn_gate_inp.weight", {kSynD, kSynExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kSynD});
        add(p + "ffn_gate_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
        add(p + "ffn_up_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
        add(p + "ffn_down_exps.weight", {kSynExpertFF, kSynD, kSynExperts});
        add(p + "ffn_gate_shexp.weight", {kSynD, kSynSharedFF});
        add(p + "ffn_up_shexp.weight", {kSynD, kSynSharedFF});
        add(p + "ffn_down_shexp.weight", {kSynSharedFF, kSynD});

        if (l == 0) {
            add(p + "attn_qkv_gate.weight", {kSynD, kSynQkv + kSynInner});
            add(p + "ssm_a", {kSynVHeads});
            add(p + "ssm_beta_alpha.weight", {kSynD, 2 * kSynVHeads});
            add(p + "ssm_conv1d.weight", {4, kSynQkv});
            add(p + "ssm_dt.bias", {kSynVHeads});
            add(p + "ssm_norm.weight", {kSynHeadDim});
            add(p + "ssm_out.weight", {kSynInner, kSynD});
            add(p + "ple_key.weight", {kFwdPleDim, H});
            add(p + "ple_value.weight", {kFwdPleDim, kSynD});
            add(p + "ple_conv1d.weight", {4, H});
            add(p + "ple_norm_query.weight", {H});
            add(p + "ple_norm_key.weight", {H});
            add(p + "ple_norm_conv.weight", {H});
        } else {
            add(p + "attn_q.weight", {kSynD, 2 * 4 * kSynHeadDim});
            add(p + "attn_k.weight", {kSynD, 2 * kSynHeadDim});
            add(p + "attn_v.weight", {kSynD, 2 * kSynHeadDim});
            add(p + "attn_output.weight", {4 * kSynHeadDim, kSynD});
            add(p + "attn_q_norm.weight", {kSynHeadDim});
            add(p + "attn_k_norm.weight", {kSynHeadDim});
            add(p + "indexer.q_proj.weight", {kSynD, 2 * 8});
            add(p + "indexer.k_proj.weight", {kSynD, 8});
            add(p + "indexer.q_norm.weight", {8});
            add(p + "indexer.k_norm.weight", {8});
        }
    }
    return ts;
}

struct SingleModelFile {
    std::filesystem::path path;
    ~SingleModelFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

inline SingleModelFile write_single_model(const std::string& stem,
                                          const std::vector<SynTensor>& tensors) {
    SingleModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    GgufBuilder meta;
    write_forward_metadata(meta);

    GgufBuilder b;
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

} // namespace q4test
