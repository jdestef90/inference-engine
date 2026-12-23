#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen3next_runner.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;
using m1infer::weights::GgufKvType;
using m1infer::weights::GgmlType;

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void append_u32(std::vector<std::uint8_t>& buf, std::uint32_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void append_u64(std::vector<std::uint8_t>& buf, std::uint64_t v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
}
void append_f32(std::vector<std::uint8_t>& buf, float v) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void append_str(std::vector<std::uint8_t>& buf, std::string_view s) {
    append_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
void append_kv_str(std::vector<std::uint8_t>& buf, std::string_view k, std::string_view v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::String));
    append_str(buf, v);
}
void append_kv_u32(std::vector<std::uint8_t>& buf, std::string_view k, std::uint32_t v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Uint32));
    append_u32(buf, v);
}
void append_kv_f32(std::vector<std::uint8_t>& buf, std::string_view k, float v) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Float32));
    append_f32(buf, v);
}

std::uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::vector<std::uint8_t> data;
    std::uint64_t offset = 0;
};

TensorSpec make_f32_tensor(std::string name, std::vector<std::uint64_t> dims, float fill) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = fill;
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
TensorSpec make_f32_random(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = dist(rng);
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}
TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng,
                           float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

constexpr std::uint32_t kDModel = 256;
constexpr std::uint32_t kExpertFF = 256;
constexpr std::uint32_t kSharedFF = 256;
constexpr std::uint32_t kExperts = 8;
constexpr std::uint32_t kTopK = 2;

void add_layer_common(std::vector<TensorSpec>& tensors, std::mt19937& rng, std::uint32_t l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f32_random(p + "ffn_gate_inp.weight", {kDModel, kExperts}, rng, 0.05f));
    tensors.push_back(make_f32_random(p + "ffn_gate_inp_shexp.weight", {kDModel}, rng, 0.02f));
    tensors.push_back(make_f16_tensor(p + "ffn_gate_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_up_shexp.weight", {kDModel, kSharedFF}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_down_shexp.weight", {kSharedFF, kDModel}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_gate_exps.weight", {kDModel, kExpertFF, kExperts}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_up_exps.weight", {kDModel, kExpertFF, kExperts}, rng, 0.04f));
    tensors.push_back(make_f16_tensor(p + "ffn_down_exps.weight", {kExpertFF, kDModel, kExperts}, rng, 0.04f));
}

void write_synthetic_qwen3next_gguf(const std::filesystem::path& path) {
    constexpr std::uint32_t n_q = 4, n_kv = 2, d_head = 128;
    constexpr std::uint32_t ssm_k = 2, ssm_v = 4, ssm_d = 128;
    constexpr std::uint32_t ssm_inner = ssm_v * ssm_d;
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k + ssm_v) * ssm_d;
    constexpr std::uint32_t vocab = 256;
    std::mt19937 rng(777);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {kDModel, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));
    tensors.push_back(make_f16_tensor("output.weight", {kDModel, vocab}, rng, 0.05f));

    // blk.0 GatedDeltaNet: fused ssm_ba replaces ssm_alpha + ssm_beta.
    add_layer_common(tensors, rng, 0);
    tensors.push_back(make_f16_tensor("blk.0.attn_qkv.weight", {kDModel, ssm_qkv}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.attn_gate.weight", {kDModel, ssm_inner}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_a", {ssm_v}, -0.05f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v}, 0.1f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_ba.weight", {kDModel, 2 * ssm_v}, rng, 0.1f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, kDModel}, rng, 0.04f));

    // blk.1 full attention: attn_q carries interleaved Q + gate.
    add_layer_common(tensors, rng, 1);
    tensors.push_back(make_f16_tensor("blk.1.attn_q.weight", {kDModel, n_q * d_head * 2}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_k.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_v.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));

    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, 0); // patched below
    append_kv_str(hdr, "general.architecture", "qwen3next");
    append_kv_u32(hdr, "qwen3next.block_count", 2);
    append_kv_u32(hdr, "qwen3next.context_length", 8192);
    append_kv_u32(hdr, "qwen3next.embedding_length", kDModel);
    append_kv_u32(hdr, "qwen3next.feed_forward_length", kExpertFF);
    append_kv_u32(hdr, "qwen3next.expert_count", kExperts);
    append_kv_u32(hdr, "qwen3next.expert_used_count", kTopK);
    append_kv_u32(hdr, "qwen3next.expert_feed_forward_length", kExpertFF);
    append_kv_u32(hdr, "qwen3next.expert_shared_feed_forward_length", kSharedFF);
    append_kv_u32(hdr, "qwen3next.attention.head_count", n_q);
    append_kv_u32(hdr, "qwen3next.attention.head_count_kv", n_kv);
    append_kv_u32(hdr, "qwen3next.attention.key_length", d_head);
    append_kv_u32(hdr, "qwen3next.attention.value_length", d_head);
    append_kv_f32(hdr, "qwen3next.attention.layer_norm_rms_epsilon", 1e-6f);
    append_kv_u32(hdr, "qwen3next.full_attention_interval", 2);
    append_kv_f32(hdr, "qwen3next.rope.freq_base", 10000000.0f);
    append_kv_u32(hdr, "qwen3next.rope.dimension_count", 64);
    append_kv_u32(hdr, "qwen3next.ssm.conv_kernel", 4);
    append_kv_u32(hdr, "qwen3next.ssm.state_size", ssm_d);
    append_kv_u32(hdr, "qwen3next.ssm.group_count", ssm_k);
    append_kv_u32(hdr, "qwen3next.ssm.time_step_rank", ssm_v);
    append_kv_u32(hdr, "qwen3next.ssm.inner_size", ssm_inner);
    append_kv_u32(hdr, "tokenizer.ggml.eos_token_id", 255);
    const std::uint64_t kv_count = 23;
    std::memcpy(hdr.data() + 16, &kv_count, 8);

    std::uint64_t cur_off = 0;
    for (auto& t : tensors) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t.offset = cur_off;
        cur_off += t.data.size();
        append_str(hdr, t.name);
        append_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) append_u64(hdr, d);
        append_u32(hdr, static_cast<std::uint32_t>(t.type));
        append_u64(hdr, t.offset);
    }
    while (hdr.size() % 32 != 0) hdr.push_back(0);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

} // namespace

TEST_CASE("Qwen3NextConfig parses qwen3next GGUF metadata") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_qwen3next.gguf"};
    write_synthetic_qwen3next_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    CHECK(pack.architecture() == "qwen3next");
    const auto cfg = Qwen3NextConfig::from_weight_pack(pack);
    CHECK(cfg.architecture == "qwen3next");
    CHECK(cfg.is_moe);
    CHECK(cfg.n_layers == 2);
    CHECK(cfg.n_experts == kExperts);
    CHECK(cfg.top_k_experts == kTopK);
    CHECK(cfg.expert_ff == kExpertFF);
    CHECK(cfg.shared_ff == kSharedFF);
    CHECK(cfg.nextn_predict_layers == 0);
    CHECK_FALSE(cfg.is_full_attention(0));
    CHECK(cfg.is_full_attention(1));
    CHECK(cfg.ssm_config().kv_head_repeat_interleave);
}
