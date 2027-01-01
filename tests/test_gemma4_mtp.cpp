#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/weights/gguf.hpp>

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
#include <vector>

namespace {

using m1infer::core::Gemma4AssistantConfig;
using m1infer::core::Gemma4Config;
using m1infer::core::Gemma4PrefixPool;
using m1infer::core::MemoryLedger;
using m1infer::metal::KvQuantType;
using m1infer::weights::GgmlType;
using m1infer::weights::GgufFile;
using m1infer::weights::GgufKvType;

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
void append_kv_u32_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::uint32_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Uint32));
    append_u64(buf, vals.size());
    for (auto v : vals) append_u32(buf, v);
}
void append_kv_bool_array(std::vector<std::uint8_t>& buf, std::string_view k,
                          const std::vector<std::uint8_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Bool));
    append_u64(buf, vals.size());
    buf.insert(buf.end(), vals.begin(), vals.end());
}
void append_kv_str_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::string>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::String));
    append_u64(buf, vals.size());
    for (const auto& s : vals) append_str(buf, s);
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

TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims,
                           std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

TensorSpec make_q4_0_tensor(std::string name, std::vector<std::uint64_t> dims,
                            std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    REQUIRE(n % 32 == 0);
    const std::size_t nb = n / 32;
    std::vector<std::uint8_t> data(nb * 18, 0);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (std::size_t b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = dist(rng);
            amax = std::max(amax, std::abs(vals[i]));
        }
        const float d = amax / 7.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const std::uint16_t d_bits = f32_to_f16(d);
        auto* dst = data.data() + b * 18;
        std::memcpy(dst, &d_bits, 2);
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::clamp(static_cast<int>(std::lround(vals[i] * id)) + 8, 0, 15);
            const int q1 = std::clamp(static_cast<int>(std::lround(vals[i + 16] * id)) + 8, 0, 15);
            dst[2 + i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
    }
    return {std::move(name), std::move(dims), GgmlType::Q4_0, std::move(data), 0};
}

TensorSpec make_draft_matrix(std::string name, std::vector<std::uint64_t> dims,
                             std::mt19937& rng, float scale, GgmlType qtype) {
    if (qtype == GgmlType::Q4_0) {
        return make_q4_0_tensor(std::move(name), std::move(dims), rng, scale);
    }
    return make_f16_tensor(std::move(name), std::move(dims), rng, scale);
}

void write_gguf(const std::filesystem::path& path, std::vector<TensorSpec>& tensors,
                std::vector<std::uint8_t>& kvs, std::uint64_t kv_count) {
    std::vector<std::uint8_t> hdr;
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, 3u);
    append_u64(hdr, tensors.size());
    append_u64(hdr, kv_count);
    hdr.insert(hdr.end(), kvs.begin(), kvs.end());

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
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

// Synthetic gemma4-assistant: 4 layers (3 SWA + 1 global shared-KV), no K/V
// projections, nextn pre/post projections, backbone width = target d_model.
void write_synthetic_assistant_gguf(const std::filesystem::path& path, std::uint32_t seed = 777,
                                    std::int32_t force_predict_token = -1,
                                    GgmlType mat_type = GgmlType::F16) {
    constexpr std::uint32_t d_model = 64;
    constexpr std::uint32_t backbone = 256;
    constexpr std::uint32_t d_ff = 128;
    constexpr std::uint32_t n_q = 4;
    constexpr std::uint32_t vocab = 256;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 1};
    const float wscale = force_predict_token >= 0 ? 0.0f : 0.04f;

    std::mt19937 rng(seed);
    std::vector<TensorSpec> tensors;
    auto embd = make_draft_matrix("token_embd.weight", {d_model, vocab}, rng,
                                  force_predict_token >= 0 ? 0.0f : 0.05f, mat_type);
    auto pre = make_draft_matrix("nextn.pre_projection.weight", {2 * backbone, d_model}, rng,
                                 wscale, mat_type);
    if (force_predict_token >= 0) {
        REQUIRE(mat_type == GgmlType::F16);
        auto* ep = reinterpret_cast<std::uint16_t*>(embd.data.data());
        for (std::uint32_t c = 0; c < d_model; ++c) {
            ep[static_cast<std::size_t>(force_predict_token) * d_model + c] = f32_to_f16(1.0f);
        }
        auto* pp = reinterpret_cast<std::uint16_t*>(pre.data.data());
        for (std::uint32_t row = 0; row < d_model; ++row) {
            for (std::uint32_t col = 0; col < backbone; ++col) {
                pp[static_cast<std::size_t>(row) * (2 * backbone) + col] = f32_to_f16(0.25f);
            }
        }
    }
    tensors.push_back(std::move(embd));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));
    tensors.push_back(std::move(pre));
    tensors.push_back(make_draft_matrix("nextn.post_projection.weight", {d_model, backbone}, rng,
                                        wscale, mat_type));

    for (std::uint32_t l = 0; l < 4; ++l) {
        const bool swa = l < 3;
        const std::uint32_t d_head = swa ? 64u : 128u;
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_draft_matrix(p + "attn_q.weight", {d_model, n_q * d_head}, rng,
                                            wscale, mat_type));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_draft_matrix(p + "attn_output.weight", {n_q * d_head, d_model}, rng,
                                            wscale, mat_type));
        tensors.push_back(make_draft_matrix(p + "ffn_gate.weight", {d_model, d_ff}, rng,
                                            wscale, mat_type));
        tensors.push_back(make_draft_matrix(p + "ffn_up.weight", {d_model, d_ff}, rng,
                                            wscale, mat_type));
        tensors.push_back(make_draft_matrix(p + "ffn_down.weight", {d_ff, d_model}, rng,
                                            wscale, mat_type));
        tensors.push_back(make_f32_tensor(p + "layer_output_scale.weight", {1}, 1.0f));
    }

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
    auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
    auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
    ks("general.architecture", "gemma4-assistant");
    ku("gemma4-assistant.block_count", 4);
    ku("gemma4-assistant.context_length", 8192);
    ku("gemma4-assistant.embedding_length", d_model);
    ku("gemma4-assistant.embedding_length_out", backbone);
    ku("gemma4-assistant.feed_forward_length", d_ff);
    ku("gemma4-assistant.attention.head_count", n_q);
    kf("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    ku("gemma4-assistant.attention.key_length", 128);
    ku("gemma4-assistant.attention.value_length", 128);
    ku("gemma4-assistant.attention.key_length_swa", 64);
    ku("gemma4-assistant.attention.value_length_swa", 64);
    ku("gemma4-assistant.attention.sliding_window", 1024);
    ku("gemma4-assistant.attention.shared_kv_layers", 4);
    ku("gemma4-assistant.nextn_predict_layers", 4);
    ku("gemma4-assistant.embedding_length_per_layer_input", 0);
    append_kv_bool_array(kvs, "gemma4-assistant.attention.sliding_window_pattern", {1, 1, 1, 0});
    ++kv_count;
    append_kv_u32_array(kvs, "gemma4-assistant.attention.head_count_kv", kv_expected);
    ++kv_count;
    kf("gemma4-assistant.rope.freq_base", 1000000.0f);
    kf("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    ku("gemma4-assistant.rope.dimension_count", 128);
    ku("gemma4-assistant.rope.dimension_count_swa", 64);
    ku("tokenizer.ggml.eos_token_id", 106);

    write_gguf(path, tensors, kvs, kv_count);
}

// Synthetic 6-layer gemma4 target (mirrors tests/test_gemma4_runner.cpp):
// 5 SWA (kv=2, d=64) + 1 global (kv=1, d=128, no attn_v), d_model=256.
// structured=true zeroes every projection/FFN matrix: the residual stream
// is then the token embedding itself and the greedy argmax is the last
// input token by a wide margin, so GEMM-vs-GEMV numeric noise cannot flip
// tokens (the identity test exercises verify/rollback, not tie-breaking).
void write_synthetic_gemma4_gguf(const std::filesystem::path& path, std::uint32_t seed = 2026,
                                 bool structured = false,
                                 bool include_tokenizer = false,
                                 bool emit_eos_after_first = false) {
    const float wscale = structured ? 0.0f : 0.04f;
    constexpr std::uint32_t d_model = 256;
    constexpr std::uint32_t d_ff = 512;
    constexpr std::uint32_t n_q = 4;
    constexpr std::uint32_t vocab = 256;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 2, 2, 1};

    std::mt19937 rng(seed);
    std::vector<TensorSpec> tensors;
    auto embd = make_f16_tensor("token_embd.weight", {d_model, vocab}, rng,
                                emit_eos_after_first ? 0.0f : 0.05f);
    if (emit_eos_after_first) {
        // Orthogonal positive embeddings for 'a' (97), '2' (50), EOS (106) so
        // structured target deterministically emits '2' on prefill and then
        // EOS (106) on every subsequent step, triggering mid-round stop_hit.
        auto* ep = reinterpret_cast<std::uint16_t*>(embd.data.data());
        auto set_block = [&](std::uint32_t tok, std::uint32_t block) {
            for (std::uint32_t c = 0; c < 32; ++c) {
                ep[static_cast<std::size_t>(tok) * d_model + block * 32 + c] = f32_to_f16(1.0f);
            }
        };
        set_block(97, 0);   // 'a' -> predicts 50 ('2')
        set_block(98, 0);   // 'b' -> predicts 50 ('2')
        set_block(50, 1);   // '2' -> predicts 106 (EOS)
        set_block(106, 2);  // EOS -> predicts 106 (EOS)
        auto out_w = make_f16_tensor("output.weight", {d_model, vocab}, rng, 0.0f);
        auto* op = reinterpret_cast<std::uint16_t*>(out_w.data.data());
        for (std::uint32_t c = 0; c < 32; ++c) {
            op[static_cast<std::size_t>(50) * d_model + 0 * 32 + c] = f32_to_f16(1.0f);
            op[static_cast<std::size_t>(106) * d_model + 1 * 32 + c] = f32_to_f16(1.0f);
            op[static_cast<std::size_t>(106) * d_model + 2 * 32 + c] = f32_to_f16(1.0f);
        }
        tensors.push_back(std::move(embd));
        tensors.push_back(std::move(out_w));
    } else {
        tensors.push_back(std::move(embd));
    }
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));

    for (std::uint32_t l = 0; l < 6; ++l) {
        const bool swa = l < 5;
        const std::uint32_t d_head = swa ? 64u : 128u;
        const std::uint32_t n_kv = kv_expected[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {d_model, n_q * d_head}, rng, wscale));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {d_model, n_kv * d_head}, rng, wscale));
        tensors.push_back(make_f32_tensor(p + "attn_k_norm.weight", {d_head}, 1.0f));
        if (swa) {
            tensors.push_back(make_f16_tensor(p + "attn_v.weight", {d_model, n_kv * d_head}, rng, wscale));
        }
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, d_model}, rng, wscale));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {d_model, d_ff}, rng, wscale));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {d_model, d_ff}, rng, wscale));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {d_ff, d_model}, rng, wscale));
        tensors.push_back(make_f32_tensor(p + "layer_output_scale.weight", {1}, 1.0f));
    }

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
    auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
    auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
    ks("general.architecture", "gemma4");
    ku("gemma4.block_count", 6);
    ku("gemma4.context_length", 8192);
    ku("gemma4.embedding_length", d_model);
    ku("gemma4.feed_forward_length", d_ff);
    ku("gemma4.attention.head_count", n_q);
    kf("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    ku("gemma4.attention.key_length", 128);
    ku("gemma4.attention.value_length", 128);
    ku("gemma4.attention.key_length_swa", 64);
    ku("gemma4.attention.value_length_swa", 64);
    ku("gemma4.attention.sliding_window", 1024);
    append_kv_bool_array(kvs, "gemma4.attention.sliding_window_pattern", {1, 1, 1, 1, 1, 0});
    ++kv_count;
    append_kv_u32_array(kvs, "gemma4.attention.head_count_kv", kv_expected);
    ++kv_count;
    kf("gemma4.rope.freq_base", 1000000.0f);
    kf("gemma4.rope.freq_base_swa", 10000.0f);
    ku("gemma4.rope.dimension_count", 128);
    ku("gemma4.rope.dimension_count_swa", 64);
    kf("gemma4.final_logit_softcapping", 30.0f);
    ku("gemma4.attention.shared_kv_layers", 0);
    ku("gemma4.embedding_length_per_layer_input", 0);
    ku("tokenizer.ggml.eos_token_id", 106);
    if (include_tokenizer) {
        ks("tokenizer.ggml.model", "gemma4");
        ku("tokenizer.ggml.bos_token_id", 2);
        ku("tokenizer.ggml.padding_token_id", 0);
        ku("tokenizer.ggml.unknown_token_id", 3);
        std::vector<std::string> tokens(vocab);
        for (std::uint32_t i = 0; i < vocab; ++i) {
            if (i >= 33 && i < 127 && i != 106) {
                tokens[i] = std::string(1, static_cast<char>(i));
            } else {
                tokens[i] = "<tok" + std::to_string(i) + ">";
            }
        }
        tokens[0] = "<pad>";
        tokens[1] = "<eos>";
        tokens[2] = "<bos>";
        tokens[3] = "<unk>";
        tokens[32] = "\xE2\x96\x81";
        tokens[106] = "<turn|>";
        append_kv_str_array(kvs, "tokenizer.ggml.tokens", tokens);
        ++kv_count;
        append_kv_str_array(kvs, "tokenizer.ggml.merges", {});
        ++kv_count;
    }

    write_gguf(path, tensors, kvs, kv_count);
}

Gemma4Config make_synthetic_target_config() {
    Gemma4Config cfg;
    cfg.n_layers = 6;
    cfg.d_model = 256;
    cfg.d_ff = 512;
    cfg.n_q_heads = 4;
    cfg.sliding_window_pattern = {true, true, true, true, true, false};
    cfg.n_kv_heads_per_layer = {2, 2, 2, 2, 2, 1};
    cfg.key_length = 128;
    cfg.key_length_swa = 64;
    cfg.value_length = 128;
    cfg.value_length_swa = 64;
    cfg.sliding_window = 1024;
    return cfg;
}

} // namespace

TEST_CASE("Gemma4AssistantConfig parses gemma4-assistant shared-KV metadata") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_assistant.gguf"};
    write_synthetic_assistant_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    const auto cfg = Gemma4AssistantConfig::from_gguf(gguf);
    CHECK(cfg.n_layers == 4);
    CHECK(cfg.d_model == 64);
    CHECK(cfg.backbone_dim == 256);
    CHECK(cfg.d_ff == 128);
    CHECK(cfg.n_q_heads == 4);
    CHECK(cfg.is_swa(0));
    CHECK(cfg.is_swa(2));
    CHECK(!cfg.is_swa(3));
    CHECK(cfg.n_kv_heads(0) == 2);
    CHECK(cfg.n_kv_heads(3) == 1);
    CHECK(cfg.head_dim(0) == 64);
    CHECK(cfg.head_dim(3) == 128);
    CHECK(cfg.shared_kv_layers == 4);
    CHECK(cfg.vocab_size == 256);

    // Draft SWA layers read the target's last SWA layer KV; the draft global
    // layer reads the target's last global layer KV (HF/llama shared-KV rule).
    const auto target = make_synthetic_target_config();
    CHECK(m1infer::core::gemma4_last_swa_layer(target) == 4);
    CHECK(m1infer::core::gemma4_last_global_layer(target) == 5);
    CHECK(cfg.shared_kv_source_layer(0, target) == 4);
    CHECK(cfg.shared_kv_source_layer(2, target) == 4);
    CHECK(cfg.shared_kv_source_layer(3, target) == 5);
}

TEST_CASE("Gemma4 MTP pinned budget is 8.45 GiB and admits main plus draft weights") {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    CHECK(m1infer::core::kGemma4MtpPinnedBudgetBytes ==
          static_cast<std::uint64_t>(8.45 * static_cast<double>(kGiB)));
    // Real pair: ~8.0 GiB target file + 444 MiB draft assistant.
    const std::uint64_t main_weights = 8ULL * kGiB;
    const std::uint64_t draft_weights = 444ULL * 1024 * 1024;
    CHECK(m1infer::core::gemma4_mtp_within_pinned_budget(main_weights, draft_weights));
    CHECK_FALSE(m1infer::core::gemma4_mtp_within_pinned_budget(main_weights + kGiB, draft_weights));
    CHECK_FALSE(m1infer::core::gemma4_mtp_within_pinned_budget(1, 0, 0));
    CHECK(m1infer::core::gemma4_mtp_pinned_bytes(main_weights, draft_weights) ==
          m1infer::core::page_align(main_weights) + m1infer::core::page_align(draft_weights));
}

TEST_CASE("Gemma4 MTP adaptive draft length stays within K<=4 and reacts to acceptance") {
    m1infer::core::AdaptiveDraftController k(
        m1infer::core::AdaptiveSpecConfig::gemma4_mtp_default(
            m1infer::core::kGemma4MtpTunedDraftCap,
            m1infer::core::kGemma4MtpMaxDraftSteps));
    CHECK(k.current_k() == m1infer::core::kGemma4MtpTunedDraftCap);
    // Full acceptance keeps (or grows to) the tuned cap, never above it.
    CHECK(k.observe(/*drafted=*/4, /*accepted=*/4) ==
          m1infer::core::kGemma4MtpTunedDraftCap);
    // Rejection after 1 accepted draft shrinks next round to 2.
    CHECK(k.observe(4, 1) == 2);
    // Immediate rejection shrinks to 1 but never 0.
    CHECK(k.observe(2, 0) == 1);
    // Recovery grows by one per fully-accepted round.
    CHECK(k.observe(1, 1) == 2);
    CHECK(k.observe(2, 2) == 3);
    CHECK(k.observe(3, 3) == m1infer::core::kGemma4MtpTunedDraftCap);
    CHECK(k.observe(4, 4) == m1infer::core::kGemma4MtpTunedDraftCap);
    for (std::uint32_t accepted = 0; accepted <= 4; ++accepted) {
        const std::uint32_t nxt = k.observe(4, accepted);
        CHECK(nxt >= 1);
        CHECK(nxt <= m1infer::core::kGemma4MtpMaxDraftSteps);
    }
    k.reset();
    CHECK(k.current_k() == m1infer::core::kGemma4MtpTunedDraftCap);
    CHECK_THROWS_AS(k.observe(4, 5), std::invalid_argument);
}

TEST_CASE("Gemma4 KV tail rollback truncates in place across a KV Page boundary") {
    const auto cfg = make_synthetic_target_config();
    MemoryLedger ledger(13.5);
    Gemma4PrefixPool pool(cfg, ledger, 4, 0, KvQuantType::Q8_0);
    auto state = pool.create_active_state(1024);

    const auto view = pool.kv_pool_view();
    REQUIRE(view.k_pools.size() == 1);
    REQUIRE(view.v_pools.size() == 1);
    const std::size_t swa_stride = pool.swa_page_stride_bytes();
    const std::size_t global_stride = pool.global_page_stride_bytes();
    const std::size_t row_bytes_swa = 2 * 34;    // d=64 Q8_0
    const std::size_t row_bytes_global = 1 * 136; // d=128 Q8_0: (128/32)*34
    auto base_of = [&](std::size_t l, bool is_k) -> std::uint8_t* {
        if (l < 5) {
            const auto& kv = state.attn_kv[state.layer_state_index[l]];
            return static_cast<std::uint8_t*>(is_k ? kv.k_pages.contents() : kv.v_pages.contents());
        }
        return static_cast<std::uint8_t*>(is_k ? view.k_pools[0] : view.v_pools[0]);
    };
    auto dress = [&](std::uint32_t token) {
        for (std::size_t l = 0; l < 6; ++l) {
            const bool swa = l < 5;
            const auto& kv = state.attn_kv[state.layer_state_index[l]];
            const std::uint32_t phys = state.page_table_data_for(kv)[token / 256];
            const std::uint32_t in_page = token % 256;
            const std::size_t stride = swa ? swa_stride : global_stride;
            const std::size_t row_bytes = swa ? row_bytes_swa : row_bytes_global;
            const std::uint32_t n_heads = swa ? 2u : 1u;
            const std::size_t head_stride = 256 * row_bytes;
            auto* kbase = base_of(l, true);
            auto* vbase = base_of(l, false);
            for (std::uint32_t h = 0; h < n_heads; ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * stride +
                                        static_cast<std::size_t>(h) * head_stride +
                                        static_cast<std::size_t>(in_page) * row_bytes;
                std::memset(kbase + off, static_cast<int>(0xA0 + token), row_bytes);
                std::memset(vbase + off, static_cast<int>(0xB0 + token), row_bytes);
            }
        }
    };
    for (std::uint32_t t = 248; t < 260; ++t) dress(t);
    state.current_seq_len = 260;

    auto row_is = [&](std::size_t layer, bool is_k, std::uint32_t token, std::uint8_t expect) {
        const bool swa = layer < 5;
        const auto& kv = state.attn_kv[state.layer_state_index[layer]];
        const std::uint32_t phys = state.page_table_data_for(kv)[token / 256];
        const std::size_t stride = swa ? swa_stride : global_stride;
        const std::size_t row_bytes = swa ? row_bytes_swa : row_bytes_global;
        const auto* base = base_of(layer, is_k);
        const std::size_t off = static_cast<std::size_t>(phys) * stride +
                                static_cast<std::size_t>(token % 256) * row_bytes;
        for (std::size_t i = 0; i < row_bytes; ++i) {
            if (base[off + i] != expect) return false;
        }
        return true;
    };

    // Roll back from 260 to 253: crosses the page boundary at token 256.
    const auto res = pool.rollback_kv_tail(state, 253);
    CHECK(state.current_seq_len == 253);
    CHECK(res.old_len == 260);
    CHECK(res.new_len == 253);
    CHECK(res.tokens_rolled_back == 7);
    CHECK(res.first_page == 0);
    CHECK(res.last_page == 1);
    for (std::uint32_t t = 253; t < 260; ++t) {
        for (std::size_t l = 0; l < 6; ++l) {
            CHECK(row_is(l, true, t, 0));
            CHECK(row_is(l, false, t, 0));
        }
    }
    // Untouched prefix stays intact on both sides of the boundary.
    CHECK(row_is(0, true, 248, static_cast<std::uint8_t>(0xA0 + 248)));
    CHECK(row_is(5, true, 252, static_cast<std::uint8_t>(0xA0 + 252)));
    CHECK(row_is(5, false, 252, static_cast<std::uint8_t>(0xB0 + 252)));

    // Rollback to an exact page boundary, then reject a forward rollback.
    state.current_seq_len = 258;
    const auto res2 = pool.rollback_kv_tail(state, 256);
    CHECK(res2.tokens_rolled_back == 2);
    CHECK(res2.first_page == 1);
    CHECK(res2.last_page == 1);
    CHECK(state.current_seq_len == 256);
    CHECK_THROWS_AS(pool.rollback_kv_tail(state, 257), std::invalid_argument);
    CHECK_THROWS_AS(pool.rollback_kv_tail(state, 257), std::invalid_argument);
    // No-op rollback is allowed and touches nothing.
    const auto res3 = pool.rollback_kv_tail(state, 256);
    CHECK(res3.tokens_rolled_back == 0);

    pool.release();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Owned-state KV tail rollback truncates without touching the prefix") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_target_rb.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = m1infer::core::RamResidentModelPool::load(gguf, ledger);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    m1infer::core::Gemma4Runner runner(gguf, pool, opts);

    auto state = runner.create_prefix_state(512, KvQuantType::Q8_0);
    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3, 9, 11};
    runner.prefill(prompt, state, 0);
    CHECK(state.current_seq_len == 10);
    const auto saved_len = state.current_seq_len;
    // Append three evaluated tokens, snapshot the prefix byte, roll back.
    const auto& kv0 = state.attn_kv[state.layer_state_index[0]];
    auto* kbase = static_cast<std::uint8_t*>(kv0.k_pages.contents());
    const std::size_t stride = runner.config().uniform_page_stride_bytes(KvQuantType::Q8_0);
    const std::uint8_t before = kbase[0];
    (void)runner.decode_step(3, 10, state);
    (void)runner.decode_step(4, 11, state);
    (void)runner.decode_step(5, 12, state);
    CHECK(state.current_seq_len == 13);
    const auto res = m1infer::core::rollback_gemma4_kv_tail(runner.config(), state, saved_len);
    CHECK(res.tokens_rolled_back == 3);
    CHECK(state.current_seq_len == saved_len);
    CHECK(kbase[0] == before);
    // Rolled-back rows are physically zeroed (head 0, tokens 10..12, layer 0).
    const std::size_t row_bytes = 2 * 34;
    for (std::uint32_t t = 10; t < 13; ++t) {
        for (std::size_t i = 0; i < row_bytes; ++i) {
            CHECK(kbase[t * row_bytes + i] == 0);
        }
    }
    (void)stride;
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("verify_batch row argmax matches sequential decode_step argmax (synthetic)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_verify.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    auto gguf = GgufFile::open(tmp.path);
    MemoryLedger ledger(13.5);
    auto pool = m1infer::core::RamResidentModelPool::load(gguf, ledger);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    m1infer::core::Gemma4Runner runner(gguf, pool, opts);

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3, 9, 11, 13, 250};
    const std::vector<std::int32_t> batch = {250, 204, 146, 110, 24};

    std::vector<std::int32_t> sequential;
    {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        runner.prefill(prompt, st, 0);
        std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
        for (auto tok : batch) {
            const auto cands = runner.decode_step(tok, pos++, st);
            sequential.push_back(static_cast<std::int32_t>(cands[0].token_id));
        }
    }
    std::vector<std::int32_t> batched;
    {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        runner.prefill(prompt, st, 0);
        const auto res = runner.verify_batch(
            batch, st, static_cast<std::uint32_t>(prompt.size()));
        batched = res.row_argmax;
        CHECK(res.row_h_nextn_f16.size() == batch.size());
        for (const auto& row : res.row_h_nextn_f16) CHECK(row.size() == 256);
    }
    INFO("sequential=argmax vs batched mismatch count");
    CHECK(batched == sequential);
    pool.unload();
}

TEST_CASE("Speculative greedy tokens match non-draft greedy bit-for-bit (synthetic)") {
    TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_target.gguf"};
    TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_draft.gguf"};
    write_synthetic_gemma4_gguf(tmp_t.path, 2026, /*structured=*/true);
    write_synthetic_assistant_gguf(tmp_d.path);
    auto gguf_t = GgufFile::open(tmp_t.path);
    auto gguf_d = GgufFile::open(tmp_d.path);
    MemoryLedger ledger(13.5);
    auto pool_t = m1infer::core::RamResidentModelPool::load(gguf_t, ledger);
    auto pool_d = m1infer::core::RamResidentModelPool::load(
        gguf_d, ledger, /*scratch_bytes=*/0);
    // Pinned pair fits the true budget helper and is ledger-accounted.
    CHECK(m1infer::core::gemma4_mtp_within_pinned_budget(pool_t.budget().weights_bytes,
                                                         pool_d.budget().weights_bytes));
    CHECK(ledger.usage(m1infer::core::LedgerCategory::Weights).reserved_bytes >=
          pool_t.budget().weights_bytes + pool_d.budget().weights_bytes);

    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    m1infer::core::Gemma4Runner runner(gguf_t, pool_t, opts);
    m1infer::core::Gemma4AssistantRunner draft(gguf_d, pool_d, runner.target_embedding(),
                                               runner.config());

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3, 9, 11, 13, 250};
    constexpr std::uint32_t kGen = 24;

    // Non-draft greedy reference (own runner; the #27 identity criterion).
    std::vector<std::int32_t> reference;
    {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        const auto logits = runner.eval_logits_f32(prompt, st, 0);
        std::int32_t cur = static_cast<std::int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        reference.push_back(cur);
        std::uint32_t pos = static_cast<std::uint32_t>(prompt.size());
        while (reference.size() < kGen) {
            const auto cands = runner.decode_step(cur, pos++, st);
            REQUIRE(!cands.empty());
            cur = static_cast<std::int32_t>(cands[0].token_id);
            reference.push_back(cur);
        }
    }

    // Speculative greedy: same target, draft-chained rounds + batched verify.
    std::vector<std::int32_t> speculative;
    m1infer::core::SpecDecodeStats stats;
    std::uint64_t chain_buffers_before = 0;
    {
        auto st = runner.create_prefix_state(512, KvQuantType::Q8_0);
        const auto logits = runner.eval_logits_f32(prompt, st, 0);
        std::int32_t first = static_cast<std::int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        speculative.push_back(first);
        m1infer::core::Gemma4MtpSpeculator spec(
            runner, draft,
            [&runner](m1infer::core::ActivePrefixState& s, std::uint32_t new_len) {
                (void)m1infer::core::rollback_gemma4_kv_tail(runner.config(), s, new_len);
            });
        spec.reset(first, static_cast<std::uint32_t>(prompt.size()),
                   runner.last_h_nextn_f16());
        chain_buffers_before = draft.chain_command_buffers();
        while (speculative.size() < kGen) {
            const auto round = spec.step(
                st, static_cast<std::uint32_t>(kGen - speculative.size()));
            REQUIRE(!round.emitted.empty());
            for (auto tok : round.emitted) {
                if (speculative.size() >= kGen) break;
                speculative.push_back(tok);
            }
        }
        stats = spec.stats();
        // Every round is one GPU draft chain (one command buffer) + one
        // batched verify pass; no per-token target decode steps.
        CHECK(draft.chain_command_buffers() - chain_buffers_before == stats.draft_rounds);
        CHECK(draft.chain_cpu_waits() - chain_buffers_before == stats.draft_rounds);
        CHECK(draft.chain_steps_executed() == stats.drafted);
        CHECK(stats.steps < kGen);
        CHECK(stats.emitted == kGen - 1);
        CHECK(stats.drafted <= stats.steps * m1infer::core::kGemma4MtpMaxDraftSteps);
    }

    INFO("drafts offered=" << stats.drafted
                           << " accepted=" << stats.accepted
                           << " rounds=" << stats.steps
                           << " rollbacks=" << stats.rollbacks);
    CHECK(speculative == reference);

    pool_t.unload();
    pool_d.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4MtpSpeculator records draft/verify/rollback timing attribution") {
    // Zero-safe defaults on empty stats.
    m1infer::core::SpecDecodeStats empty;
    CHECK(empty.accept_rate() == 0.0);
    CHECK(empty.offered_per_step() == 0.0);
    CHECK(empty.accepted_per_step() == 0.0);
    CHECK(empty.tokens_per_step() == 0.0);
    CHECK(empty.mean_draft_ms() == 0.0);
    CHECK(empty.mean_verify_ms() == 0.0);

    TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_attr_t.gguf"};
    TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_synth_mtp_attr_d.gguf"};
    write_synthetic_gemma4_gguf(tmp_t.path, 2026, /*structured=*/true);
    write_synthetic_assistant_gguf(tmp_d.path);
    auto gguf_t = GgufFile::open(tmp_t.path);
    auto gguf_d = GgufFile::open(tmp_d.path);
    MemoryLedger ledger(13.5);
    auto pool_t = m1infer::core::RamResidentModelPool::load(gguf_t, ledger);
    auto pool_d = m1infer::core::RamResidentModelPool::load(gguf_d, ledger, /*scratch_bytes=*/0);
    m1infer::core::Gemma4RunnerOptions opts;
    opts.max_chunk_tokens = 64;
    m1infer::core::Gemma4Runner runner(gguf_t, pool_t, opts);
    m1infer::core::Gemma4AssistantRunner draft(gguf_d, pool_d, runner.target_embedding(),
                                               runner.config());

    const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 99, 7, 200, 3};
    auto st = runner.create_prefix_state(256, KvQuantType::Q8_0);
    const auto logits = runner.eval_logits_f32(prompt, st, 0);
    const std::int32_t first = static_cast<std::int32_t>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    m1infer::core::Gemma4MtpSpeculator spec(
        runner, draft,
        [&runner](m1infer::core::ActivePrefixState& s, std::uint32_t new_len) {
            (void)m1infer::core::rollback_gemma4_kv_tail(runner.config(), s, new_len);
        });
    spec.reset(first, static_cast<std::uint32_t>(prompt.size()), runner.last_h_nextn_f16());

    double sum_draft_ms = 0.0;
    double sum_verify_ms = 0.0;
    double sum_rollback_ms = 0.0;
    std::uint32_t remaining = 12;
    while (remaining > 0) {
        const auto round = spec.step(st, remaining);
        CHECK(round.verify_ms > 0.0);
        if (round.offered_drafts > 0) {
            CHECK(round.draft_ms > 0.0);
        } else {
            CHECK(round.draft_ms == 0.0);
        }
        CHECK(round.rollback_ms >= 0.0);
        sum_draft_ms += round.draft_ms;
        sum_verify_ms += round.verify_ms;
        sum_rollback_ms += round.rollback_ms;
        remaining -= std::min<std::uint32_t>(remaining, static_cast<std::uint32_t>(round.emitted.size()));
    }

    const auto& s = spec.stats();
    CHECK(s.steps > 0);
    CHECK(s.draft_rounds > 0);
    CHECK(s.draft_ms == doctest::Approx(sum_draft_ms));
    CHECK(s.verify_ms == doctest::Approx(sum_verify_ms));
    CHECK(s.rollback_ms == doctest::Approx(sum_rollback_ms));
    CHECK(s.mean_draft_ms() == doctest::Approx(s.draft_ms / static_cast<double>(s.draft_rounds)));
    CHECK(s.mean_verify_ms() == doctest::Approx(s.verify_ms / static_cast<double>(s.steps)));
    CHECK(s.offered_per_step() == doctest::Approx(static_cast<double>(s.drafted) / static_cast<double>(s.steps)));
    CHECK(s.accepted_per_step() == doctest::Approx(static_cast<double>(s.accepted) / static_cast<double>(s.steps)));
    CHECK(s.tokens_per_step() == doctest::Approx(static_cast<double>(s.emitted) / static_cast<double>(s.steps)));

    pool_t.unload();
    pool_d.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Serve-path MTP: Cold/Warm Prefix Turn parity and mid-round stop_token KV rollback") {
    using namespace m1infer::server;

    auto make_entry = [](const std::filesystem::path& p, const std::string& id) {
        ModelEntry entry;
        entry.id = id;
        entry.path = p;
        return entry;
    };

    auto run_gen = [](GenerationEngine& eng, const ModelEntry& entry,
                      std::string_view prompt, std::uint32_t max_tok) {
        ResolvedSampling greedy;
        greedy.temperature = 0.0f;
        std::string text;
        std::vector<std::string> pieces;
        GenerationCallbacks cb;
        cb.on_token = [&](std::string_view piece) {
            text.append(piece);
            pieces.emplace_back(piece);
        };
        auto res = eng.generate(entry, prompt, greedy, max_tok, 0, cb);
        return std::tuple{res, text, pieces};
    };

    SUBCASE("Cold Prefill and Warm Prefix Turn match non-draft greedy bit-for-bit") {
        TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_serve_mtp_t.gguf"};
        TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_serve_mtp_d.gguf"};
        write_synthetic_gemma4_gguf(tmp_t.path, 2026, /*structured=*/true,
                                    /*include_tokenizer=*/true, /*emit_eos_after_first=*/false);
        write_synthetic_assistant_gguf(tmp_d.path, 777);

        RealEngineConfig ref_cfg;
        ref_cfg.prefix_store_dir =
            std::filesystem::temp_directory_path() / "m1infer_serve_mtp_ref_ps";
        RealEngineConfig mtp_cfg;
        mtp_cfg.draft_model_path = tmp_d.path;
        mtp_cfg.prefix_store_dir =
            std::filesystem::temp_directory_path() / "m1infer_serve_mtp_ps";

        auto ref_eng = make_unified_engine(ref_cfg);
        auto mtp_eng = make_unified_engine(mtp_cfg);
        const auto entry = make_entry(tmp_t.path, "synth-gemma4");

        // Turn 1: Cold Prefill
        const std::string prompt1 = "hello world";
        const auto [ref1, ref1_text, ref1_pieces] = run_gen(*ref_eng, entry, prompt1, 12);
        const auto [mtp1, mtp1_text, mtp1_pieces] = run_gen(*mtp_eng, entry, prompt1, 12);
        CHECK(mtp1_text == ref1_text);
        CHECK(mtp1_pieces == ref1_pieces);
        CHECK(mtp1.timings.predicted_n == ref1.timings.predicted_n);

        // Turn 2: Warm Prefix Turn reusing Turn 1's cached Prefix State
        const std::string prompt2 = prompt1 + ref1_text + " follow";
        const auto [ref2, ref2_text, ref2_pieces] = run_gen(*ref_eng, entry, prompt2, 12);
        const auto [mtp2, mtp2_text, mtp2_pieces] = run_gen(*mtp_eng, entry, prompt2, 12);
        CHECK(mtp2.timings.cache_n > 0);
        CHECK(mtp2_text == ref2_text);
        CHECK(mtp2_pieces == ref2_pieces);
        CHECK(mtp2.timings.predicted_n == ref2.timings.predicted_n);

        ref_eng->unload();
        mtp_eng->unload();
        std::error_code ec;
        std::filesystem::remove_all(ref_cfg.prefix_store_dir, ec);
        std::filesystem::remove_all(mtp_cfg.prefix_store_dir, ec);
    }

    SUBCASE("Mid-round stop_token rolls back un-emitted KV tail before PrefixCache commit") {
        TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_serve_mtp_stop_t.gguf"};
        TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_serve_mtp_stop_d.gguf"};
        write_synthetic_gemma4_gguf(tmp_t.path, 2026, /*structured=*/true,
                                    /*include_tokenizer=*/true, /*emit_eos_after_first=*/true);
        write_synthetic_assistant_gguf(tmp_d.path, 777, /*force_predict_token=*/106);

        RealEngineConfig ref_cfg;
        ref_cfg.prefix_store_dir =
            std::filesystem::temp_directory_path() / "m1infer_serve_mtp_stop_ref_ps";
        RealEngineConfig mtp_cfg;
        mtp_cfg.draft_model_path = tmp_d.path;
        mtp_cfg.prefix_store_dir =
            std::filesystem::temp_directory_path() / "m1infer_serve_mtp_stop_ps";

        auto ref_eng = make_unified_engine(ref_cfg);
        auto mtp_eng = make_unified_engine(mtp_cfg);
        const auto entry = make_entry(tmp_t.path, "synth-gemma4-stop");

        // Turn 1: prefill predicts '2' (50), then round 1 drafts [106, 106, 106],
        // target accepts all 3 (state.current_seq_len = L+4), and stop_token 106
        // triggers on round.emitted[0] with only 1 generated token (L+1).
        const std::string prompt1 = "aaaa";
        const auto [ref1, ref1_text, ref1_pieces] = run_gen(*ref_eng, entry, prompt1, 12);
        const auto [mtp1, mtp1_text, mtp1_pieces] = run_gen(*mtp_eng, entry, prompt1, 12);
        CHECK(ref1_text == "2");
        CHECK(mtp1_text == ref1_text);
        CHECK(mtp1_pieces == ref1_pieces);
        CHECK(mtp1.stop == StopKind::Stop);

        // Turn 2: Warm Prefix Turn extending Turn 1's committed prefix ("aaaa2b")
        // must reuse Turn 1's clean Prefix State and match non-draft output.
        const std::string prompt2 = prompt1 + ref1_text + "b";
        const auto [ref2, ref2_text, ref2_pieces] = run_gen(*ref_eng, entry, prompt2, 12);
        const auto [mtp2, mtp2_text, mtp2_pieces] = run_gen(*mtp_eng, entry, prompt2, 12);
        CHECK(mtp2.timings.cache_n > 0);
        CHECK(mtp2_text == ref2_text);
        CHECK(mtp2_pieces == ref2_pieces);

        ref_eng->unload();
        mtp_eng->unload();
        std::error_code ec;
        std::filesystem::remove_all(ref_cfg.prefix_store_dir, ec);
        std::filesystem::remove_all(mtp_cfg.prefix_store_dir, ec);
    }
}

TEST_CASE("Q4_0 gemma4-assistant loads, runs forward, and matches non-draft greedy") {
    using namespace m1infer::server;

    // Quant gating: Q4_0 is allowed for gemma4-assistant, rejected for other archs.
    CHECK(m1infer::weights::is_supported_quant_for("gemma4-assistant", GgmlType::Q4_0));
    CHECK_FALSE(m1infer::weights::is_supported_quant_for("gemma4", GgmlType::Q4_0));
    CHECK_FALSE(m1infer::weights::is_supported_quant_for("qwen2", GgmlType::Q4_0));

    // Direct Metal gemv_q4_0 & embed_lookup_q4_0 numerical parity against CPU reference.
    {
        constexpr std::uint32_t N = 37;
        constexpr std::uint32_t K = 128;
        std::mt19937 rng(42);
        auto w = make_q4_0_tensor("w", {K, N}, rng, 0.5f);
        std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
        std::vector<float> x_f32(K);
        std::vector<std::uint16_t> x_f16(K);
        for (std::uint32_t i = 0; i < K; ++i) {
            x_f32[i] = xdist(rng);
            x_f16[i] = f32_to_f16(x_f32[i]);
        }

        // CPU reference dequantization
        const std::uint32_t nb = K / 32;
        std::vector<float> w_deq(static_cast<std::size_t>(N) * K);
        std::vector<float> ref_y(N, 0.0f);
        for (std::uint32_t r = 0; r < N; ++r) {
            for (std::uint32_t b = 0; b < nb; ++b) {
                const auto* blk = w.data.data() + (static_cast<std::size_t>(r) * nb + b) * 18;
                std::uint16_t dbits = 0;
                std::memcpy(&dbits, blk, 2);
                __fp16 dh = 0;
                std::memcpy(&dh, &dbits, 2);
                const float d = static_cast<float>(dh);
                for (std::uint32_t i = 0; i < 16; ++i) {
                    const std::uint8_t qbyte = blk[2 + i];
                    const float w0 = static_cast<float>(static_cast<int>(qbyte & 0x0Fu) - 8) * d;
                    const float w1 = static_cast<float>(static_cast<int>(qbyte >> 4u) - 8) * d;
                    w_deq[static_cast<std::size_t>(r) * K + b * 32 + i] = w0;
                    w_deq[static_cast<std::size_t>(r) * K + b * 32 + i + 16] = w1;
                }
            }
            for (std::uint32_t c = 0; c < K; ++c) {
                ref_y[r] += w_deq[static_cast<std::size_t>(r) * K + c] * x_f32[c];
            }
        }

        m1infer::metal::MetalDevice dev;
        auto sopt = m1infer::core::make_shader_options(m1infer::core::Gemma4AssistantRunnerOptions{});
        m1infer::metal::ShaderRuntime rt(dev.handle(), sopt);
        m1infer::metal::DenseKernels kernels(dev.handle(), rt);

        m1infer::metal::ScratchHeap w_buf(w.data.size(), dev.handle());
        std::memcpy(w_buf.contents(), w.data.data(), w.data.size());
        m1infer::metal::ScratchHeap x_buf(x_f16.size() * 2, dev.handle());
        std::memcpy(x_buf.contents(), x_f16.data(), x_f16.size() * 2);
        m1infer::metal::ScratchHeap y_buf(N * sizeof(float), dev.handle());
        m1infer::metal::ScratchHeap tid_buf(sizeof(std::uint32_t), dev.handle());
        const std::uint32_t row_id = 19u;
        std::memcpy(tid_buf.contents(), &row_id, sizeof(row_id));
        m1infer::metal::ScratchHeap emb_buf(K * sizeof(float), dev.handle());

        void* cmd = kernels.new_command_buffer();
        void* enc = kernels.begin_compute_encoder(cmd);
        kernels.encode_gemv(enc, m1infer::metal::QuantType::Q4_0, w_buf.native_buffer(), 0,
                            x_buf.native_buffer(), 0, y_buf.native_buffer(), 0,
                            N, K, /*x_is_f16=*/true, /*y_is_f16=*/false);
        kernels.encode_embed_lookup(enc, m1infer::metal::QuantType::Q4_0, w_buf.native_buffer(), 0,
                                    tid_buf.native_buffer(), 0, emb_buf.native_buffer(), 0,
                                    1u, K, /*out_is_f16=*/false);
        kernels.end_compute_encoder(enc);
        kernels.commit_and_wait(cmd);

        const auto* y_got = static_cast<const float*>(y_buf.contents());
        float max_gemv_err = 0.0f;
        for (std::uint32_t r = 0; r < N; ++r) {
            max_gemv_err = std::max(max_gemv_err, std::abs(y_got[r] - ref_y[r]));
        }
        CHECK(max_gemv_err < 1e-2f);

        const auto* emb_got = static_cast<const float*>(emb_buf.contents());
        float max_emb_err = 0.0f;
        for (std::uint32_t c = 0; c < K; ++c) {
            max_emb_err = std::max(max_emb_err,
                                   std::abs(emb_got[c] - w_deq[static_cast<std::size_t>(row_id) * K + c]));
        }
        CHECK(max_emb_err < 1e-5f);
    }

    // End-to-end synthetic Q4_0 gemma4-assistant load + draft_chain + serve greedy parity.
    TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_q4_mtp_t.gguf"};
    TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_q4_mtp_d.gguf"};
    write_synthetic_gemma4_gguf(tmp_t.path, 2026, /*structured=*/true,
                                /*include_tokenizer=*/true, /*emit_eos_after_first=*/false);
    write_synthetic_assistant_gguf(tmp_d.path, 777, /*force_predict_token=*/-1, GgmlType::Q4_0);

    RealEngineConfig ref_cfg;
    ref_cfg.prefix_store_dir =
        std::filesystem::temp_directory_path() / "m1infer_q4_mtp_ref_ps";
    RealEngineConfig mtp_cfg;
    mtp_cfg.draft_model_path = tmp_d.path;
    mtp_cfg.prefix_store_dir =
        std::filesystem::temp_directory_path() / "m1infer_q4_mtp_ps";

    auto ref_eng = make_unified_engine(ref_cfg);
    auto mtp_eng = make_unified_engine(mtp_cfg);
    ModelEntry entry;
    entry.id = "synth-gemma4-q4";
    entry.path = tmp_t.path;

    auto run_gen = [](GenerationEngine& eng, const ModelEntry& e,
                      std::string_view prompt, std::uint32_t max_tok) {
        ResolvedSampling greedy;
        greedy.temperature = 0.0f;
        std::string text;
        GenerationCallbacks cb;
        cb.on_token = [&](std::string_view piece) { text.append(piece); };
        auto res = eng.generate(e, prompt, greedy, max_tok, 0, cb);
        return std::pair{res, text};
    };

    const auto [ref_res, ref_text] = run_gen(*ref_eng, entry, "hello world", 12);
    const auto [mtp_res, mtp_text] = run_gen(*mtp_eng, entry, "hello world", 12);
    CHECK(mtp_text == ref_text);
    CHECK(mtp_res.timings.predicted_n == ref_res.timings.predicted_n);

    ref_eng->unload();
    mtp_eng->unload();
    std::error_code ec;
    std::filesystem::remove_all(ref_cfg.prefix_store_dir, ec);
    std::filesystem::remove_all(mtp_cfg.prefix_store_dir, ec);
}
