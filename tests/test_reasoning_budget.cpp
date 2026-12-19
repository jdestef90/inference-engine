#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using m1infer::server::GenerationCallbacks;
using m1infer::server::ModelRegistry;
using m1infer::server::RealEngineConfig;
using m1infer::server::ResolvedSampling;
using m1infer::server::make_unified_engine;
using m1infer::weights::GgmlType;
using m1infer::weights::GgufKvType;

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct TempDir {
    std::filesystem::path path;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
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

TensorSpec make_f32_tensor(std::string name, std::vector<std::uint64_t> dims, float fill_val) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = fill_val;
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}

TensorSpec make_f16_tensor(std::string name, std::vector<std::uint64_t> dims, std::mt19937& rng, float scale) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<std::uint8_t> data(n * 2);
    auto* p = reinterpret_cast<std::uint16_t*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
    return {std::move(name), std::move(dims), GgmlType::F16, std::move(data), 0};
}

void append_vocab_kvs(std::vector<std::uint8_t>& kvs, std::uint64_t& kv_count,
                      std::uint32_t vocab_size, std::string_view tok_model,
                      std::string_view special_close_tok) {
    auto ks = [&](std::string_view k, std::string_view v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::String));
        append_str(kvs, v);
        ++kv_count;
    };
    ks("tokenizer.ggml.model", tok_model);

    // tokens array: 0=<unk>, 1=<bos>, 2=<eos>, 3=special_close_tok, 4=newline,
    // 5..30='a'..'z', 31..vocab-1="tN"
    append_str(kvs, "tokenizer.ggml.tokens");
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::String));
    append_u64(kvs, vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        if (i == 0) append_str(kvs, "<unk>");
        else if (i == 1) append_str(kvs, "<bos>");
        else if (i == 2) append_str(kvs, "<eos>");
        else if (i == 3) append_str(kvs, special_close_tok);
        else if (i == 4) append_str(kvs, tok_model == "gpt2" ? "\xC4\x8A" : "\n");
        else if (i >= 5 && i < 31) append_str(kvs, std::string(1, static_cast<char>('a' + (i - 5))));
        else append_str(kvs, "x" + std::to_string(i));
    }
    ++kv_count;

    // token_type array: 3=control/special for 0..3, 1=normal for >=4
    append_str(kvs, "tokenizer.ggml.token_type");
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Int32));
    append_u64(kvs, vocab_size);
    for (std::uint32_t i = 0; i < vocab_size; ++i) {
        append_u32(kvs, i <= 3 ? 3u : 1u);
    }
    ++kv_count;

    append_str(kvs, "tokenizer.ggml.merges");
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::String));
    append_u64(kvs, 0);
    ++kv_count;
}

void write_gguf_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& kvs,
                     std::uint64_t kv_count, std::vector<TensorSpec>& tensors) {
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
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

void write_synthetic_qwen35_gguf(const std::filesystem::path& path) {
    constexpr std::uint32_t d_model = 256;
    constexpr std::uint32_t d_ff = 512;
    constexpr std::uint32_t n_q_heads = 4;
    constexpr std::uint32_t n_kv_heads = 2;
    constexpr std::uint32_t d_head = 128;
    constexpr std::uint32_t ssm_k_heads = 2;
    constexpr std::uint32_t ssm_v_heads = 4;
    constexpr std::uint32_t ssm_d_head = 128;
    constexpr std::uint32_t ssm_inner = ssm_v_heads * ssm_d_head;
    constexpr std::uint32_t ssm_qkv = (2 * ssm_k_heads + ssm_v_heads) * ssm_d_head;
    constexpr std::uint32_t vocab = 256;

    std::mt19937 rng(2026);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));

    tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.0.post_attention_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.attn_qkv.weight", {d_model, ssm_qkv}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.attn_gate.weight", {d_model, ssm_inner}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_a", {ssm_v_heads}, -0.05f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_dt.bias", {ssm_v_heads}, 0.1f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_alpha.weight", {d_model, ssm_v_heads}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_beta.weight", {d_model, ssm_v_heads}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_conv1d.weight", {4, ssm_qkv}, 0.25f));
    tensors.push_back(make_f32_tensor("blk.0.ssm_norm.weight", {ssm_d_head}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.0.ssm_out.weight", {ssm_inner, d_model}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.0.ffn_down.weight", {d_ff, d_model}, rng, 0.04f));

    tensors.push_back(make_f32_tensor("blk.1.attn_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.post_attention_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.1.attn_q.weight", {d_model, n_q_heads * d_head * 2}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_k.weight", {d_model, n_kv_heads * d_head}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.attn_v.weight", {d_model, n_kv_heads * d_head}, rng, 0.04f));
    tensors.push_back(make_f32_tensor("blk.1.attn_q_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f32_tensor("blk.1.attn_k_norm.weight", {d_head}, 1.0f));
    tensors.push_back(make_f16_tensor("blk.1.attn_output.weight", {n_q_heads * d_head, d_model}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
    tensors.push_back(make_f16_tensor("blk.1.ffn_down.weight", {d_ff, d_model}, rng, 0.04f));

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::String));
        append_str(kvs, v);
        ++kv_count;
    };
    auto ku = [&](std::string_view k, std::uint32_t v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Uint32));
        append_u32(kvs, v);
        ++kv_count;
    };
    auto kf = [&](std::string_view k, float v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Float32));
        append_f32(kvs, v);
        ++kv_count;
    };

    ks("general.architecture", "qwen35");
    ku("qwen35.block_count", 2);
    ku("qwen35.context_length", 2048);
    ku("qwen35.embedding_length", d_model);
    ku("qwen35.feed_forward_length", d_ff);
    ku("qwen35.attention.head_count", n_q_heads);
    ku("qwen35.attention.head_count_kv", n_kv_heads);
    ku("qwen35.attention.key_length", d_head);
    ku("qwen35.attention.value_length", d_head);
    kf("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    ku("qwen35.full_attention_interval", 2);
    kf("qwen35.rope.freq_base", 10000000.0f);
    ku("qwen35.rope.dimension_count", 64);
    ku("qwen35.ssm.conv_kernel", 4);
    ku("qwen35.ssm.state_size", ssm_d_head);
    ku("qwen35.ssm.group_count", ssm_k_heads);
    ku("qwen35.ssm.time_step_rank", ssm_v_heads);
    ku("tokenizer.ggml.eos_token_id", 2);
    append_vocab_kvs(kvs, kv_count, vocab, "gpt2", "</think>");

    write_gguf_file(path, kvs, kv_count, tensors);
}

void write_synthetic_gemma4_gguf(const std::filesystem::path& path) {
    constexpr std::uint32_t d_model = 256;
    constexpr std::uint32_t d_ff = 512;
    constexpr std::uint32_t n_q_heads = 4;
    constexpr std::uint32_t n_kv_heads = 2;
    constexpr std::uint32_t d_head_swa = 64;
    constexpr std::uint32_t d_head_global = 128;
    constexpr std::uint32_t vocab = 256;

    std::mt19937 rng(4042);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, vocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));

    for (std::uint32_t l = 0; l < 2; ++l) {
        const std::uint32_t hd = (l == 0) ? d_head_swa : d_head_global;
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {d_model, n_q_heads * hd}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {d_model, n_kv_heads * hd}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "attn_v.weight", {d_model, n_kv_heads * hd}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {hd}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "attn_k_norm.weight", {hd}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q_heads * hd, d_model}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {d_model, d_ff}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {d_model, d_ff}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {d_ff, d_model}, rng, 0.04f));
    }

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::String));
        append_str(kvs, v);
        ++kv_count;
    };
    auto ku = [&](std::string_view k, std::uint32_t v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Uint32));
        append_u32(kvs, v);
        ++kv_count;
    };
    auto kf = [&](std::string_view k, float v) {
        append_str(kvs, k);
        append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Float32));
        append_f32(kvs, v);
        ++kv_count;
    };

    ks("general.architecture", "gemma4");
    ku("gemma4.block_count", 2);
    ku("gemma4.context_length", 2048);
    ku("gemma4.embedding_length", d_model);
    ku("gemma4.feed_forward_length", d_ff);
    ku("gemma4.attention.head_count", n_q_heads);
    ku("gemma4.attention.head_count_kv", n_kv_heads);
    ku("gemma4.attention.key_length", d_head_global);
    ku("gemma4.attention.key_length_swa", d_head_swa);
    ku("gemma4.attention.value_length", d_head_global);
    ku("gemma4.attention.value_length_swa", d_head_swa);
    ku("gemma4.attention.sliding_window", 512);
    kf("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    kf("gemma4.rope.freq_base", 1000000.0f);
    kf("gemma4.rope.freq_base_swa", 10000.0f);
    ku("gemma4.rope.dimension_count", 128);
    ku("gemma4.rope.dimension_count_swa", 64);
    kf("gemma4.final_logit_softcapping", 30.0f);
    ku("gemma4.attention.shared_kv_layers", 0);
    ku("gemma4.embedding_length_per_layer_input", 0);
    ku("tokenizer.ggml.eos_token_id", 2);

    append_str(kvs, "gemma4.attention.sliding_window_pattern");
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(kvs, static_cast<std::uint32_t>(GgufKvType::Bool));
    append_u64(kvs, 2);
    kvs.push_back(1); // blk.0: SWA
    kvs.push_back(0); // blk.1: Global
    ++kv_count;

    append_vocab_kvs(kvs, kv_count, vocab, "gemma4", "<channel|>");
    write_gguf_file(path, kvs, kv_count, tensors);
}

void verify_closing_tag_injection(const std::filesystem::path& gguf_path,
                                  const std::string& model_id,
                                  const std::string& expected_arch,
                                  const std::string& closing_tag,
                                  int budget_at = 2) {
    TempDir ps_dir{std::filesystem::temp_directory_path() /
                   ("m1infer_ps_" + model_id + "_" + std::to_string(budget_at))};
    auto reg = ModelRegistry::from_json(
        std::string("{\"models\": {\"") + model_id + "\": {\"path\": \"" +
        gguf_path.string() + "\"}}}");
    const auto* entry = reg.find(model_id);
    REQUIRE(entry != nullptr);

    RealEngineConfig ecfg;
    ecfg.no_shader_cache = true;
    ecfg.max_memory_gib = 13.5;
    ecfg.prefix_store_dir = ps_dir.path;
    auto engine = make_unified_engine(ecfg);
    REQUIRE(engine->architecture(*entry) == expected_arch);

    ResolvedSampling greedy;
    greedy.temperature = 0.0f;

    const std::string prompt = "abcdef";
    const std::uint32_t post_tokens = 3;
    const std::uint32_t total_tokens = static_cast<std::uint32_t>(budget_at) + post_tokens;

    // Run 1: generate total_tokens, injecting closing_tag after token #budget_at.
    std::vector<std::string> run1_pieces;
    int seen = 0;
    bool inject_pending = false;
    GenerationCallbacks cbs1;
    cbs1.on_token = [&](std::string_view piece) {
        run1_pieces.emplace_back(piece);
        ++seen;
        if (seen == budget_at) inject_pending = true;
    };
    cbs1.should_inject_reasoning_close = [&]() {
        if (!inject_pending) return false;
        inject_pending = false;
        return true;
    };

    const auto r1 = engine->generate(*entry, prompt, greedy, total_tokens, /*seed=*/0, cbs1);
    REQUIRE(r1.timings.predicted_n == total_tokens);
    REQUIRE(run1_pieces.size() == total_tokens);

    // Run 2 (reference): evaluate prompt + first budget_at tokens + closing_tag directly,
    // then generate post_tokens without injection.
    std::string ref_prompt = prompt;
    for (int i = 0; i < budget_at; ++i) {
        ref_prompt += run1_pieces[static_cast<std::size_t>(i)];
    }
    ref_prompt += closing_tag;
    std::vector<std::string> run2_pieces;
    GenerationCallbacks cbs2;
    cbs2.on_token = [&](std::string_view piece) {
        run2_pieces.emplace_back(piece);
    };

    const auto r2 = engine->generate(*entry, ref_prompt, greedy, post_tokens, /*seed=*/0, cbs2);
    REQUIRE(r2.timings.predicted_n == post_tokens);
    REQUIRE(run2_pieces.size() == post_tokens);

    for (std::uint32_t i = 0; i < post_tokens; ++i) {
        CHECK(run1_pieces[static_cast<std::size_t>(budget_at) + i] == run2_pieces[i]);
    }
}

} // namespace

TEST_CASE("qwen35 decode loop injects </think>\\n into KV Pages and SSM state on budget cut") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_rb_qwen35.gguf"};
    write_synthetic_qwen35_gguf(tmp.path);
    verify_closing_tag_injection(tmp.path, "qwen35-rb", "qwen35", "</think>\n", 2);
    verify_closing_tag_injection(tmp.path, "qwen35-rb", "qwen35", "</think>\n", 1);
}

TEST_CASE("gemma4 decode loop injects <channel|> into KV Pages on budget cut") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_rb_gemma4.gguf"};
    write_synthetic_gemma4_gguf(tmp.path);
    verify_closing_tag_injection(tmp.path, "gemma4-rb", "gemma4", "<channel|>", 2);
    verify_closing_tag_injection(tmp.path, "gemma4-rb", "gemma4", "<channel|>", 1);
}
