#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "quant_test_helpers.hpp"

#include <m1infer/core/dflash2_runner.hpp>
#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace m1infer::core {
struct Gemma4MoeRunnerTestAccess {
    static const float* logits_ptr(const Gemma4MoeRunner& runner) {
        return runner.logits_ptr();
    }
    static const std::vector<std::uint32_t>& verify_routed_ids(
        const Gemma4MoeRunner& runner, std::uint32_t layer) {
        return runner.verify_routed_ids(layer);
    }
};
} // namespace m1infer::core

namespace {

using namespace m1infer::core;
using m1infer::weights::GgmlType;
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
void append_kv_str_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::string>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::String));
    append_u64(buf, vals.size());
    for (const auto& v : vals) append_str(buf, v);
}
void append_kv_i32_array(std::vector<std::uint8_t>& buf, std::string_view k,
                         const std::vector<std::int32_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Int32));
    append_u64(buf, vals.size());
    for (auto v : vals) append_u32(buf, static_cast<std::uint32_t>(v));
}
void append_kv_bool_array(std::vector<std::uint8_t>& buf, std::string_view k,
                          const std::vector<std::uint8_t>& vals) {
    append_str(buf, k);
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Array));
    append_u32(buf, static_cast<std::uint32_t>(GgufKvType::Bool));
    append_u64(buf, vals.size());
    buf.insert(buf.end(), vals.begin(), vals.end());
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
// A router whose expert rows are almost parallel: every expert's logit is
// (1 + e*margin) * dot(x, base), so adjacent experts sit a hair apart and a
// tiny numerical difference in x flips the top-k order. This is what makes a
// chunk-invariance fixture sensitive to the router (#180); fully random rows
// leave a wide margin and never flip.
TensorSpec make_f32_near_tied_router(std::string name, std::vector<std::uint64_t> dims,
                                     std::mt19937& rng, float margin) {
    const std::size_t d = dims[0];
    const std::size_t n = dims[1];
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    std::vector<float> base(d);
    for (float& v : base) v = dist(rng);
    std::vector<std::uint8_t> data(d * n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t e = 0; e < n; ++e) {
        const float scale = 1.0f + margin * static_cast<float>(e);
        for (std::size_t i = 0; i < d; ++i) p[e * d + i] = base[i] * scale;
    }
    return {std::move(name), std::move(dims), GgmlType::F32, std::move(data), 0};
}

TensorSpec make_f32_seq(std::string name, std::vector<std::uint64_t> dims, float base, float step) {
    std::size_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<std::uint8_t> data(n * 4);
    auto* p = reinterpret_cast<float*>(data.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = base + step * static_cast<float>(i % 97);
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
constexpr std::uint32_t kDenseFF = 512;
constexpr std::uint32_t kExpertFF = 128;
constexpr std::uint32_t kExperts = 8;
constexpr std::uint32_t kTopK = 2;
constexpr std::uint32_t kVocab = 256;

// Synthetic 6-layer gemma4 MoE: 5 SWA (kv=2, d=64) + 1 global (kv=1, d=128,
// no attn_v). Experts are fused ffn_gate_up_exps in F16 with ffn_down_exps in
// F32 (mixed quant per expert, as in the real IQ3_S/IQ4_NL 26B file).
void write_synthetic_gemma4moe_gguf(const std::filesystem::path& path,
                                    bool near_tied_router = false,
                                    std::uint32_t n_experts = kExperts,
                                    std::uint32_t top_k = kTopK) {
    constexpr std::uint32_t n_q = 4;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 2, 2, 1};

    std::mt19937 rng(4242);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {kDModel, kVocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));

    for (std::uint32_t l = 0; l < 6; ++l) {
        const bool swa = l < 5;
        const std::uint32_t d_head = swa ? 64u : 128u;
        const std::uint32_t n_kv = kv_expected[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm_1.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm_2.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "pre_ffw_norm_2.weight", {kDModel}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {kDModel, n_q * d_head}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
        tensors.push_back(make_f32_tensor(p + "attn_k_norm.weight", {d_head}, 1.0f));
        if (swa) {
            tensors.push_back(make_f16_tensor(p + "attn_v.weight", {kDModel, n_kv * d_head}, rng, 0.04f));
        }
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
        // Dense (shared) GeGLU branch.
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {kDModel, kDenseFF}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {kDModel, kDenseFF}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {kDenseFF, kDModel}, rng, 0.04f));
        // Router: F32 weights, non-trivial per-dim input scale (~32 in the real file).
        tensors.push_back(near_tied_router
                              ? make_f32_near_tied_router(p + "ffn_gate_inp.weight",
                                                         {kDModel, n_experts}, rng, 2e-4f)
                              : make_f32_random(p + "ffn_gate_inp.weight",
                                                {kDModel, n_experts}, rng, 0.05f));
        tensors.push_back(make_f32_seq(p + "ffn_gate_inp.scale", {kDModel}, 28.0f, 0.05f));
        // Experts: fused gate_up F16, down F32, per-expert down scale != 1.
        tensors.push_back(make_f16_tensor(p + "ffn_gate_up_exps.weight",
                                          {kDModel, 2 * kExpertFF, n_experts}, rng, 0.04f));
        tensors.push_back(make_f32_random(p + "ffn_down_exps.weight",
                                          {kExpertFF, kDModel, n_experts}, rng, 0.04f));
        tensors.push_back(make_f32_seq(p + "ffn_down_exps.scale", {n_experts}, 0.7f, 0.11f));
        tensors.push_back(make_f32_tensor(p + "layer_output_scale.weight", {1}, l == 2 ? 0.5f : 1.0f));
    }

    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
    auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
    auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
    ks("general.architecture", "gemma4");
    ku("gemma4.block_count", 6);
    ku("gemma4.context_length", 8192);
    ku("gemma4.embedding_length", kDModel);
    ku("gemma4.feed_forward_length", kDenseFF);
    ku("gemma4.expert_count", n_experts);
    ku("gemma4.expert_used_count", top_k);
    ku("gemma4.expert_feed_forward_length", kExpertFF);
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
    // Minimal gemma4 tokenizer vocab so serve-engine metadata loads work:
    // specials + metaspace + single letters/digits + unique fillers (256).
    ks("tokenizer.ggml.model", "gemma4");
    ks("tokenizer.chat_template", "{{ content }}");
    ku("tokenizer.ggml.bos_token_id", 2);
    ku("tokenizer.ggml.padding_token_id", 0);
    ku("tokenizer.ggml.unknown_token_id", 3);
    {
        std::vector<std::string> toks = {"<pad>", "<eos>", "<bos>", "\xE2\x96\x81"};
        for (char c = 'a'; c <= 'z'; ++c) toks.push_back(std::string(1, c));
        for (char c = 'A'; c <= 'Z'; ++c) toks.push_back(std::string(1, c));
        for (char c = '0'; c <= '9'; ++c) toks.push_back(std::string(1, c));
        while (toks.size() < kVocab) toks.push_back("f" + std::to_string(toks.size()));
        append_kv_str_array(kvs, "tokenizer.ggml.tokens", toks);
        ++kv_count;
        std::vector<std::int32_t> types(kVocab, 1);
        types[0] = types[1] = types[2] = 3;
        append_kv_i32_array(kvs, "tokenizer.ggml.token_type", types);
        ++kv_count;
        append_kv_str_array(kvs, "tokenizer.ggml.merges", {});
        ++kv_count;
    }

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
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::int32_t argmax_of(const std::vector<float>& v) {
    return static_cast<std::int32_t>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

} // namespace

TEST_CASE("Gemma4Config parses gemma4 MoE fields from GGUF and Weight Pack") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_cfg.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    const auto gguf = m1infer::weights::GgufFile::open(tmp.path);
    const auto cfg = Gemma4Config::from_gguf(gguf);
    CHECK(cfg.is_moe);
    CHECK(cfg.n_layers == 6);
    CHECK(cfg.n_experts == kExperts);
    CHECK(cfg.top_k_experts == kTopK);
    CHECK(cfg.expert_ff == kExpertFF);
    CHECK(cfg.d_ff == kDenseFF);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    CHECK_FALSE(pack.is_m1pack());
    const auto pcfg = Gemma4Config::from_weight_pack(pack);
    CHECK(pcfg.is_moe);
    CHECK(pcfg.n_layers == 6);
    CHECK(pcfg.n_experts == kExperts);
    CHECK(pcfg.top_k_experts == kTopK);
    CHECK(pcfg.expert_ff == kExpertFF);
    CHECK(pcfg.n_kv_heads(5) == 1);
    CHECK(pcfg.is_swa(0));
    CHECK_FALSE(pcfg.is_swa(5));
}

TEST_CASE("ExpertStreamedModelPool loads fused mixed-quant gemma4 experts with per-layer layout") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_pool.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    REQUIRE(pack.expert_count() == kExperts);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t gate_up_bytes = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2;
    const std::uint64_t down_bytes = static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
    const std::uint64_t payload = gate_up_bytes + down_bytes;
    const std::uint64_t slot_expect = (payload + 255u) / 256u * 256u;
    lopts.expert_cache_capacity_bytes_override = 16 * slot_expect;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    CHECK(pool.is_loaded());
    CHECK(pool.slot_stride_bytes() == slot_expect);
    CHECK(pool.budget().staging_slots_per_side == kExperts);

    const auto layout = pool.expert_layout(0);
    CHECK(layout.fused_gate_up);
    CHECK(layout.gate_offset == 0u);
    // Fused gate_up slice splits in half: gate rows first, then up rows.
    CHECK(layout.up_offset == gate_up_bytes / 2);
    CHECK(layout.down_offset == gate_up_bytes);
    CHECK(layout.gate_type == GgmlType::F16);
    CHECK(layout.down_type == GgmlType::F32);
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4MoeRunner synthetic: Mode A/B parity, warm turn, and .m1pack parity") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    std::vector<std::int32_t> tokens(300);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }

    MemoryLedger ledger(13.5);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t slot_bytes = 3ULL * kDModel * kExpertFF * 2ULL; // placeholder capacity calc below
    const std::uint64_t payload = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2 +
                                  static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
    lopts.expert_cache_capacity_bytes_override = 16 * ((payload + 255u) / 256u * 256u);
    (void)slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    REQUIRE(pool.is_loaded());

    Gemma4MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

    // Mode A: one 300-token prefill chunk -> logits.
    auto state_a = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    const auto logits_a = runner->eval_logits_f32(tokens, state_a, 0);
    REQUIRE(logits_a.size() == cfg.vocab_size);
    const auto argmax_a = argmax_of(logits_a);
    // Mode A must not pollute the Expert Cache with the prefill sweep.
    CHECK(pool.expert_cache().resident_count() == 0);

    // Mode B: token-by-token decode over the same tokens must agree on the
    // final top-1 (prefill/decode parity).
    auto state_b = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    std::uint32_t top1_b = 0;
    float top1_logit_b = 0;
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        const auto cands = runner->decode_step(tokens[i], i, state_b);
        if (i + 1 == tokens.size()) {
            top1_b = cands[0].token_id;
            top1_logit_b = cands[0].logit;
        }
    }
    CHECK(static_cast<std::int32_t>(top1_b) == argmax_a);
    // Token-by-token eval (GEMV path) full logits vs chunked prefill (GEMM
    // path): cosine parity as in the dense Gemma4 runner test; the decode
    // top-1 logit must match the token-by-token eval logit closely.
    auto state_tok = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    std::vector<float> logits_tok;
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        logits_tok = runner->eval_logits_f32(std::span<const std::int32_t>(&tokens[i], 1),
                                             state_tok, i);
    }
    // 300-token chunked GEMM vs 300 single-token GEMV steps accumulate
    // differently through MoE layers on random synthetic weights; 0.99 is
    // the dense-runner Q8_0 precedent, with exact argmax equality above.
    CHECK(cosine_similarity(logits_a, logits_tok) >= 0.99);
    CHECK(argmax_of(logits_tok) == argmax_a);
    CHECK(top1_logit_b == doctest::Approx(logits_tok[argmax_a]).epsilon(0.05));
    CHECK(pool.expert_cache().resident_count() > 0);
    CHECK(pool.expert_cache().stats().inserts > 0);

    // Determinism: repeating the decode loop hits the warm cache.
    const std::uint64_t hits_before = pool.expert_cache().stats().hits;
    auto state_b2 = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    std::uint32_t top1_b2 = 0;
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        const auto cands = runner->decode_step(tokens[i], i, state_b2);
        if (i + 1 == tokens.size()) top1_b2 = cands[0].token_id;
    }
    CHECK(top1_b2 == top1_b);
    CHECK(pool.expert_cache().stats().hits > hits_before);

    // Warm Prefix Turn parity: branched suffix vs cold prefill.
    Gemma4PrefixPool prefix_pool(cfg, ledger, 32);
    auto branched = tokens;
    for (std::uint32_t i = 250; i < branched.size(); ++i) {
        branched[i] = static_cast<std::int32_t>(500 + i) % 256;
    }
    branched.resize(280);
    auto warm_state = prefix_pool.create_active_state(4096);
    const auto warm_logits = runner->eval_logits_f32_warm(branched, prefix_pool, warm_state);
    auto cold_state = runner->create_prefix_state(4096);
    const auto cold_logits = runner->eval_logits_f32(branched, cold_state, 0);
    CHECK(cosine_similarity(warm_logits, cold_logits) >= 0.999);
    CHECK(argmax_of(warm_logits) == argmax_of(cold_logits));

    // .m1pack path: repacked weights must reproduce the raw-.gguf logits.
    TempFile packed{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe.m1pack"};
    const auto res = m1infer::weights::pack_gguf_to_m1pack(tmp.path, packed.path);
    CHECK(res.expert_count == kExperts);
    const auto pack2 = m1infer::weights::WeightPack::open(packed.path);
    CHECK(pack2.is_m1pack());
    const auto cfg2 = Gemma4Config::from_weight_pack(pack2);
    CHECK(cfg2.is_moe);
    auto pool2 = ExpertStreamedModelPool::load(pack2, ledger, lopts);
    auto runner2 = std::make_unique<Gemma4MoeRunner>(pool2, cfg2, &ledger, ropts);
    auto state_p = runner2->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    const auto logits_p = runner2->eval_logits_f32(tokens, state_p, 0);
    CHECK(cosine_similarity(logits_a, logits_p) >= 0.9999);
    CHECK(argmax_of(logits_p) == argmax_a);

    prefix_pool.release();
    runner2.reset();
    pool2.unload();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);

    // Chunk invariance (#108) extended to the MoE runner: a multi-token
    // prefill chunk keeps the tiled GEMM/tiled attention path for every M, so
    // the logits are bit-identical across chunk sizes. (A single token is the
    // decode GEMV path by design and is not part of this check.) This runs
    // last so its Expert Cache traffic cannot perturb the checks above.
    {
        const auto pack3 = m1infer::weights::WeightPack::open(tmp.path);
        const auto cfg3 = Gemma4Config::from_weight_pack(pack3);
        auto pool3 = ExpertStreamedModelPool::load(pack3, ledger, lopts);
        Gemma4MoeRunnerOptions ropts3;
        ropts3.max_chunk_tokens = 300;
        ropts3.no_shader_cache = true;
        auto runner3 = std::make_unique<Gemma4MoeRunner>(pool3, cfg3, &ledger, ropts3);
        auto state3 = runner3->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
        const auto logits3 = runner3->eval_logits_f32(tokens, state3, 0);
        const auto argmax3 = argmax_of(logits3);
        for (const std::uint32_t chunk : {128u, 64u, 16u, 8u, 4u, 2u}) {
            runner3->set_max_chunk_tokens(chunk);
            auto st = runner3->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
            const auto lg = runner3->eval_logits_f32(tokens, st, 0);
            float max_diff = 0.0f;
            for (std::size_t i = 0; i < lg.size(); ++i) {
                max_diff = std::max(max_diff, std::abs(lg[i] - logits3[i]));
            }
            INFO("chunk=" << chunk << " max_diff=" << max_diff);
            CHECK(max_diff == 0.0f);
            CHECK(argmax_of(lg) == argmax3);
        }
        runner3.reset();
        pool3.unload();
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4MoeRunner near-tied router: single-token prefill chunks match a large chunk (#180)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_router.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t payload = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2 +
                                  static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
    lopts.expert_cache_capacity_bytes_override = 16 * ((payload + 255u) / 256u * 256u);
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    REQUIRE(pool.is_loaded());

    Gemma4MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 64;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    std::vector<std::int32_t> tokens(64);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 7) % 200);
    }

    runner->set_max_chunk_tokens(64);
    pool.expert_cache().clear();
    auto st_big = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    const auto big = runner->eval_logits_f32(tokens, st_big, 0);
    runner->set_max_chunk_tokens(1);
    pool.expert_cache().clear();
    auto st_small = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    const auto small = runner->eval_logits_f32(tokens, st_small, 0);

    float max_diff = 0.0f;
    for (std::size_t i = 0; i < big.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(big[i] - small[i]));
    }
    INFO("near-tied router: cosine=" << cosine_similarity(small, big)
                                     << " max_abs_diff=" << max_diff);
    CHECK(max_diff == 0.0f);
    CHECK(argmax_of(small) == argmax_of(big));

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}


TEST_CASE("serve: Gemma-4-26B-A4B / -Code same-weight aliases switch in 0 ms with Prefix State retained") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_serve.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    // models.json-style registry: two ids, one weight file.
    auto reg = m1infer::server::ModelRegistry::from_json(
        std::string("{\"models\": {"
                    "\"Gemma-4-26B-A4B\": {\"path\": \"") +
        tmp.path.string() +
        "\"}, \"Gemma-4-26B-A4B-Code\": {\"path\": \"" + tmp.path.string() + "\"}}}");
    const auto* base_entry = reg.find("Gemma-4-26B-A4B");
    const auto* code_entry = reg.find("Gemma-4-26B-A4B-Code");
    REQUIRE(base_entry != nullptr);
    REQUIRE(code_entry != nullptr);
    CHECK(m1infer::server::ModelRegistry::same_weights(*base_entry, *code_entry));

    m1infer::server::RealEngineConfig ecfg;
    ecfg.no_shader_cache = true;
    ecfg.max_memory_gib = 13.5;
    ecfg.prefix_store_dir = std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_ps";
    auto engine = m1infer::server::make_unified_engine(ecfg);
    CHECK(engine->architecture(*base_entry) == "gemma4");

    m1infer::server::ResolvedSampling sampling; // greedy defaults
    m1infer::server::GenerationCallbacks cbs;
    const auto r1 = engine->generate(*base_entry, "aaabbb", sampling, 2, 0, cbs);
    CHECK(r1.swapped);
    CHECK(r1.timings.swap_ms > 0.0);
    CHECK(r1.prompt_tokens > 0);
    const auto st1 = engine->status();
    CHECK(st1.loaded);
    CHECK(st1.model_id == "Gemma-4-26B-A4B");
    CHECK(st1.residency_mode == "Expert-Streamed");
    const std::uint64_t reserved1 = st1.ledger_reserved_bytes;
    CHECK(reserved1 > 0);

    // Alias switch: same weights, 0 ms, no reload, Prefix State retained.
    const auto r2 = engine->generate(*code_entry, "aaabbb", sampling, 2, 0, cbs);
    CHECK_FALSE(r2.swapped);
    CHECK(r2.timings.swap_ms == 0.0);
    CHECK(r2.timings.cache_n == static_cast<std::int64_t>(r1.prompt_tokens));
    const auto st2 = engine->status();
    CHECK(st2.model_id == "Gemma-4-26B-A4B-Code");
    CHECK(st2.ledger_reserved_bytes == reserved1);

    engine->unload();
    CHECK(engine->status().ledger_reserved_bytes == 0);
}

// #123: warm decode is one command buffer for the whole token, so dispatch
// waits stay a small constant instead of one per layer.
TEST_CASE("Gemma4MoeRunner deferred-miss decode: warm decode waits per token") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_wait.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    const std::uint64_t payload = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2 +
                                  static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
    // Enough slots for every expert of every layer, so the counted token is
    // provably all-cache-hit.
    lopts.expert_cache_capacity_bytes_override =
        static_cast<std::uint64_t>(cfg.n_experts) * cfg.n_layers *
        ((payload + 255u) / 256u * 256u);
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Gemma4MoeRunnerOptions ropts;
    ropts.max_chunk_tokens = 300;
    ropts.no_shader_cache = true;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    std::vector<std::int32_t> tokens(64);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(10 + (i * 11) % 200);
    }
    auto state = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
    std::uint32_t pos = 0;
    while (pool.expert_cache().resident_count() < cfg.n_experts * cfg.n_layers &&
           pos < tokens.size()) {
        runner->decode_step(tokens[pos], pos, state);
        ++pos;
    }
    REQUIRE(pool.expert_cache().resident_count() == cfg.n_experts * cfg.n_layers);

    const std::uint32_t fallbacks_before = runner->snapshot().deferred_miss_fallbacks;
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    const auto cands = runner->decode_step(tokens[pos], pos, state);
    const auto counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);

    CHECK(cands[0].token_id < cfg.vocab_size);
    CHECK(counts.waits >= 1);
    CHECK(counts.waits <= 8);
    CHECK(runner->snapshot().deferred_miss_fallbacks == fallbacks_before);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Gemma4MoeRunner decode I/O pipeline is bitwise identical to blocking") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_pipeeq.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes =
        (static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2 +
         static_cast<std::uint64_t>(kExpertFF) * kDModel * 4 + 255u) /
        256u * 256u;
    std::vector<std::int32_t> tokens(16);
    for (std::uint32_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(20 + (i * 13) % 200);
    }

    auto run = [&](bool pipeline, std::uint64_t cache_bytes) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        // The cache is cleared before each token below so every routed expert
        // is a forced miss; a 16-slot cache holds them all, a one-slot cache
        // makes admission contend with an in-flight dispatch (#163).
        lopts.expert_cache_capacity_bytes_override = cache_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Gemma4MoeRunnerOptions ropts;
        ropts.max_chunk_tokens = 300;
        ropts.no_shader_cache = true;
        ropts.deferred_miss_decode = false;
        ropts.pipeline_expert_io = pipeline;
        auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
        auto state = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);
        std::vector<std::vector<m1infer::metal::TopKCandidate>> out;
        std::uint64_t misses = 0;
        for (std::uint32_t i = 0; i < tokens.size(); ++i) {
            pool.expert_cache().clear();
            const auto m0 = pool.expert_cache().stats().misses;
            const auto cands = runner->decode_step(tokens[i], i, state);
            misses += pool.expert_cache().stats().misses - m0;
            out.emplace_back(cands.begin(), cands.end());
        }
        CHECK(misses > 0);
        const auto snap = runner->snapshot();
        CHECK(snap.io_drains > 0);
        CHECK(snap.invariants_ok());
        if (pipeline) {
            // The GPU is the only waiter: every drain happens after the joined
            // command buffer consumed the load event.
            CHECK(snap.io_blocking_drains == 0);
        }
        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
        return out;
    };

    const auto pipelined = run(/*pipeline=*/true, 16 * slot_bytes);
    const auto blocking = run(/*pipeline=*/false, 16 * slot_bytes);
    REQUIRE(pipelined.size() == blocking.size());
    for (std::size_t t = 0; t < pipelined.size(); ++t) {
        REQUIRE(pipelined[t].size() == blocking[t].size());
        for (std::size_t j = 0; j < pipelined[t].size(); ++j) {
            CHECK(pipelined[t][j].token_id == blocking[t][j].token_id);
            CHECK(pipelined[t][j].logit == blocking[t][j].logit);
        }
    }

    // #163: one slot is enough for a dispatch to read while admission runs
    // ahead. Pins must keep the result equal to the roomy-cache decode.
    const auto tiny = run(/*pipeline=*/true, 1 * slot_bytes);
    REQUIRE(tiny.size() == pipelined.size());
    for (std::size_t t = 0; t < tiny.size(); ++t) {
        REQUIRE(tiny[t].size() == pipelined[t].size());
        for (std::size_t j = 0; j < tiny[t].size(); ++j) {
            CHECK(tiny[t][j].token_id == pipelined[t][j].token_id);
            CHECK(tiny[t][j].logit == doctest::Approx(pipelined[t][j].logit).epsilon(0.02));
        }
    }
}

TEST_CASE("Gemma4MoeRunner tracks MTLHeap scratch in MemoryLedger and bounds chunk tokens") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_seam.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);
    auto pack = m1infer::weights::WeightPack::open(tmp.path);
    auto cfg = Gemma4Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    auto pool = ExpertStreamedModelPool::load(pack, ledger);

    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 256;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
    const auto snap = runner->snapshot();
    CHECK(snap.scratch_bytes > 0);
    CHECK(snap.total_scratch_bytes() == snap.scratch_bytes);
    CHECK(snap.ledger.scratch.reserved_bytes >= snap.scratch_bytes);
    CHECK(snap.invariants_ok());
    CHECK(snap.gemma4.has_value());

    CHECK(runner->max_chunk_tokens() == 256);
    runner->set_max_chunk_tokens(128);
    CHECK(runner->max_chunk_tokens() == 128);
    runner->set_max_chunk_tokens(256);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
}
namespace {

GgmlType to_ggml_type_test(m1infer::metal::QuantType qt) {
    switch (qt) {
        case m1infer::metal::QuantType::Q5_K: return GgmlType::Q5_K;
        case m1infer::metal::QuantType::Q6_K: return GgmlType::Q6_K;
        case m1infer::metal::QuantType::IQ4_NL: return GgmlType::IQ4_NL;
        case m1infer::metal::QuantType::IQ4_XS: return GgmlType::IQ4_XS;
        default: throw std::invalid_argument("unsupported test quant type");
    }
}

void write_quant_vs_f16_gemma4moe_pair(const std::filesystem::path& quant_path,
                                        const std::filesystem::path& f16_path,
                                        m1infer::metal::QuantType qt) {
    constexpr std::uint32_t n_q = 4;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 2, 2, 1};
    const GgmlType gt = to_ggml_type_test(qt);

    std::mt19937 rng(7373 + static_cast<std::uint32_t>(qt));
    std::uint32_t qseed = 9100 + static_cast<std::uint32_t>(qt) * 100u;
    std::vector<TensorSpec> quant_tensors;
    std::vector<TensorSpec> f16_tensors;

    auto push_both = [&](TensorSpec t) {
        quant_tensors.push_back(t);
        f16_tensors.push_back(std::move(t));
    };
    auto push_pair = [&](std::string name, std::uint32_t K, std::uint32_t N) {
        m1infer::test::RandomQuantParams params;
        params.d_min = 0.0005f;
        params.d_max = 0.002f;
        params.d_iq4_nl_scale = 0.25f;
        params.q6_scale_min = -4;
        params.q6_scale_max = 4;
        const auto q = m1infer::test::make_random_quant(qt, N, K, qseed++, params);
        std::vector<std::uint8_t> f16_bytes(q.ref_f32.size() * 2u);
        auto* f16_ptr = reinterpret_cast<std::uint16_t*>(f16_bytes.data());
        for (std::size_t i = 0; i < q.ref_f32.size(); ++i) {
            f16_ptr[i] = f32_to_f16(q.ref_f32[i]);
        }
        quant_tensors.push_back({name, {K, N}, gt, q.bytes, 0});
        f16_tensors.push_back({std::move(name), {K, N}, GgmlType::F16, std::move(f16_bytes), 0});
    };

    push_both(make_f16_tensor("token_embd.weight", {kDModel, kVocab}, rng, 0.05f));
    push_both(make_f32_tensor("output_norm.weight", {kDModel}, 1.0f));
    push_pair("output.weight", kDModel, kVocab);

    for (std::uint32_t l = 0; l < 6; ++l) {
        const bool swa = l < 5;
        const std::uint32_t d_head = swa ? 64u : 128u;
        const std::uint32_t n_kv = kv_expected[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        push_both(make_f32_tensor(p + "attn_norm.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "post_attention_norm.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "ffn_norm.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "post_ffw_norm.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "post_ffw_norm_1.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "post_ffw_norm_2.weight", {kDModel}, 1.0f));
        push_both(make_f32_tensor(p + "pre_ffw_norm_2.weight", {kDModel}, 1.0f));
        push_pair(p + "attn_q.weight", kDModel, n_q * d_head);
        push_both(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        push_pair(p + "attn_k.weight", kDModel, n_kv * d_head);
        push_both(make_f32_tensor(p + "attn_k_norm.weight", {d_head}, 1.0f));
        if (swa) {
            push_pair(p + "attn_v.weight", kDModel, n_kv * d_head);
        }
        push_both(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, kDModel}, rng, 0.04f));
        push_pair(p + "ffn_gate.weight", kDModel, kDenseFF);
        push_pair(p + "ffn_up.weight", kDModel, kDenseFF);
        push_both(make_f16_tensor(p + "ffn_down.weight", {kDenseFF, kDModel}, rng, 0.04f));
        push_both(make_f32_random(p + "ffn_gate_inp.weight", {kDModel, kExperts}, rng, 0.05f));
        push_both(make_f32_seq(p + "ffn_gate_inp.scale", {kDModel}, 28.0f, 0.05f));
        push_both(make_f16_tensor(p + "ffn_gate_up_exps.weight",
                                  {kDModel, 2 * kExpertFF, kExperts}, rng, 0.04f));
        push_both(make_f32_random(p + "ffn_down_exps.weight",
                                  {kExpertFF, kDModel, kExperts}, rng, 0.04f));
        push_both(make_f32_seq(p + "ffn_down_exps.scale", {kExperts}, 0.7f, 0.11f));
        push_both(make_f32_tensor(p + "layer_output_scale.weight", {1}, l == 2 ? 0.5f : 1.0f));
    }

    auto write_file = [&](const std::filesystem::path& path, std::vector<TensorSpec>& tensors) {
        std::vector<std::uint8_t> kvs;
        std::uint64_t kv_count = 0;
        auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
        auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
        auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
        ks("general.architecture", "gemma4");
        ku("gemma4.block_count", 6);
        ku("gemma4.context_length", 8192);
        ku("gemma4.embedding_length", kDModel);
        ku("gemma4.feed_forward_length", kDenseFF);
        ku("gemma4.expert_count", kExperts);
        ku("gemma4.expert_used_count", kTopK);
        ku("gemma4.expert_feed_forward_length", kExpertFF);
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
        out.write(reinterpret_cast<const char*>(hdr.data()),
                  static_cast<std::streamsize>(hdr.size()));
        std::vector<std::uint8_t> payload(cur_off, 0);
        for (const auto& t : tensors) {
            std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
        }
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    };

    write_file(quant_path, quant_tensors);
    write_file(f16_path, f16_tensors);
}

} // namespace

TEST_CASE("Gemma4MoeRunner fused RMSNorm linear parity for Q5_K/Q6_K/IQ4_NL/IQ4_XS (#384)") {
    const std::vector<m1infer::metal::QuantType> qtypes = {
        m1infer::metal::QuantType::Q5_K,
        m1infer::metal::QuantType::Q6_K,
        m1infer::metal::QuantType::IQ4_NL,
        m1infer::metal::QuantType::IQ4_XS,
    };
    const std::vector<std::int32_t> tokens = {11, 23, 47, 89, 101, 137, 179, 211};

    for (const auto qt : qtypes) {
        const std::string tag = m1infer::metal::quant_type_name(qt);
        INFO("qtype=" << tag);
        TempFile q_tmp{std::filesystem::temp_directory_path() /
                       ("m1infer_synth_gemma4moe_fused_" + tag + ".gguf")};
        TempFile f_tmp{std::filesystem::temp_directory_path() /
                       ("m1infer_synth_gemma4moe_ref_" + tag + ".gguf")};
        write_quant_vs_f16_gemma4moe_pair(q_tmp.path, f_tmp.path, qt);

        const std::uint64_t payload = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2 +
                                      static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
        const std::uint64_t cap = static_cast<std::uint64_t>(kExperts) * 6u *
                                  ((payload + 255u) / 256u * 256u);

        auto run_decode_and_logits = [&](const std::filesystem::path& path,
                                         std::uint32_t n_tokens) {
            MemoryLedger ledger(13.5);
            const auto pack = m1infer::weights::WeightPack::open(path);
            const auto cfg = Gemma4Config::from_weight_pack(pack);
            ExpertStreamedLoadOptions lopts;
            lopts.expert_cache_capacity_bytes_override = cap;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            Gemma4MoeRunnerOptions ropts;
            ropts.max_chunk_tokens = 16;
            ropts.no_shader_cache = true;
            auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
            auto state = runner->create_prefix_state(4096, m1infer::metal::KvQuantType::F16);

            std::vector<std::uint32_t> top1_ids;
            std::vector<float> final_logits;
            for (std::uint32_t i = 0; i < n_tokens; ++i) {
                const auto cands = runner->decode_step(tokens[i], i, state, 8);
                top1_ids.push_back(cands[0].token_id);
                if (i + 1 == n_tokens) {
                    const float* ptr = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
                    final_logits.assign(ptr, ptr + cfg.vocab_size);
                }
            }
            runner.reset();
            pool.unload();
            CHECK(ledger.reserved_bytes() == 0);
            return std::make_pair(std::move(top1_ids), std::move(final_logits));
        };

        // Single-token decode parity (no multi-step MoE router drift): fused
        // gemv_rmsnorm_<qt> vs exact dequantized F16 unfused decode path.
        const auto [q_t1, q_l1] = run_decode_and_logits(q_tmp.path, 1u);
        const auto [f_t1, f_l1] = run_decode_and_logits(f_tmp.path, 1u);
        const double cos1 = cosine_similarity(q_l1, f_l1);
        MESSAGE("qtype=" << tag << " step1 cosine=" << cos1
                         << " top1_q=" << q_t1[0] << " top1_f=" << f_t1[0]);
        CHECK(cos1 >= 0.9999);
        CHECK(q_t1 == f_t1);
        CHECK(argmax_of(q_l1) == argmax_of(f_l1));

        // Multi-token autoregressive decode (8 tokens) parity check.
        const auto [q_top1, q_logits] =
            run_decode_and_logits(q_tmp.path, static_cast<std::uint32_t>(tokens.size()));
        const auto [f_top1, f_logits] =
            run_decode_and_logits(f_tmp.path, static_cast<std::uint32_t>(tokens.size()));
        const double cos8 = cosine_similarity(q_logits, f_logits);
        MESSAGE("qtype=" << tag << " step8 cosine=" << cos8
                         << " argmax_q=" << argmax_of(q_logits)
                         << " argmax_f=" << argmax_of(f_logits));
        CHECK(cos8 >= 0.99);
        if (qt != m1infer::metal::QuantType::Q6_K) {
            CHECK(argmax_of(q_logits) == argmax_of(f_logits));
        }
    }
}

TEST_CASE("Gemma4MoeRunner medium Mode-B split-wave overlap (T = 12, 32, 63) (#387)") {
    constexpr std::uint32_t kBigExperts = 64;
    constexpr std::uint32_t kBigTopK = 4;
    const std::uint64_t gate_up_bytes = static_cast<std::uint64_t>(kDModel) * 2 * kExpertFF * 2;
    const std::uint64_t down_bytes = static_cast<std::uint64_t>(kExpertFF) * kDModel * 4;
    const std::uint64_t slot_bytes = (gate_up_bytes + down_bytes + 255u) / 256u * 256u;

    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_wave387.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/false, kBigExperts, kBigTopK);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    REQUIRE(cfg.n_experts == kBigExperts);
    REQUIRE(cfg.top_k_experts == kBigTopK);

    auto make_tokens = [](std::uint32_t n, std::uint32_t offset = 0) {
        std::vector<std::int32_t> tokens(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            tokens[i] = static_cast<std::int32_t>(5 + ((i + offset) * 13) % 240);
        }
        return tokens;
    };

    for (const std::uint32_t t : {12u, 32u, 63u}) {
        CAPTURE(t);
        MemoryLedger split_ledger(13.5), ref_ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        // Full capacity for all 6 * 64 = 384 experts so admitted experts stay
        // resident across mixed hit/miss and warm all-hit turns.
        lopts.expert_cache_capacity_bytes_override = 400ULL * slot_bytes;
        auto split_pool = ExpertStreamedModelPool::load(pack, split_ledger, lopts);
        auto ref_pool = ExpertStreamedModelPool::load(pack, ref_ledger, lopts);
        REQUIRE(split_pool.is_loaded());
        REQUIRE(ref_pool.is_loaded());

        Gemma4MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        auto split_runner = std::make_unique<Gemma4MoeRunner>(split_pool, cfg, &split_ledger, ropts);
        auto ref_runner = std::make_unique<Gemma4MoeRunner>(ref_pool, cfg, &ref_ledger, ropts);

        const auto mixed_tokens = make_tokens(t, 37);

        // Warm the reference runner so its eval runs the all-hit single-wave
        // warm-hit collapse path (zero split-wave dispatches).
        {
            auto ref_warm_st = ref_runner->create_prefix_state(1024);
            (void)ref_runner->eval_logits_f32(mixed_tokens, ref_warm_st, 0);
        }
        const std::uint64_t ref_inserts_before = ref_pool.expert_cache().stats().inserts;
        auto ref_st = ref_runner->create_prefix_state(1024);
        const auto ref_logits = ref_runner->eval_logits_f32(mixed_tokens, ref_st, 0);
        CHECK(ref_pool.expert_cache().stats().inserts == ref_inserts_before);
        CHECK(ref_runner->snapshot().mode_b_split_wave_dispatches == 0u);

        // 1. Pre-seed a small subset of experts with a short cold turn (T = 6,
        //    below the split-wave threshold) so mixed_tokens is guaranteed to
        //    have both cached hits and NVMe misses at every T in {12, 32, 63}.
        const auto seed_tokens = make_tokens(6u, 0);
        {
            auto seed_st = split_runner->create_prefix_state(1024);
            (void)split_runner->eval_logits_f32(seed_tokens, seed_st, 0);
        }
        CHECK(split_runner->snapshot().mode_b_split_wave_dispatches == 0u);
        const std::uint64_t inserts_after_seed = split_pool.expert_cache().stats().inserts;
        CHECK(inserts_after_seed > 0u);

        // 2. Mixed hit/miss turn at T = 12, 32, 63: must overlap Wave 1 cached
        //    hits with Wave 2 NVMe misses via MTLSharedEvent, match the all-hit
        //    single-wave reference with cosine >= 0.9999 and exact greedy top-1,
        //    preserving Gemma-4 sandwich-norm semantics.
        auto split_st_mixed = split_runner->create_prefix_state(1024);
        const auto split_mixed = split_runner->eval_logits_f32(mixed_tokens, split_st_mixed, 0);
        CHECK(split_pool.expert_cache().stats().inserts > inserts_after_seed);
        CHECK(split_runner->snapshot().mode_b_split_wave_dispatches > 0u);
        const double cos_mixed = cosine_similarity(split_mixed, ref_logits);
        MESSAGE("T=" << t << " split_dispatches=" << split_runner->snapshot().mode_b_split_wave_dispatches
                     << " cosine=" << cos_mixed
                     << " top1_split=" << argmax_of(split_mixed)
                     << " top1_ref=" << argmax_of(ref_logits));
        CHECK(cos_mixed >= 0.9999);
        CHECK(argmax_of(split_mixed) == argmax_of(ref_logits));

        // 3. Warm all-hit follow-up on the same mixed_tokens: warm-hit collapse,
        //    zero additional split-wave dispatches, zero new inserts.
        const std::uint64_t splits_after_mixed = split_runner->snapshot().mode_b_split_wave_dispatches;
        const std::uint64_t inserts_after_mixed = split_pool.expert_cache().stats().inserts;
        auto split_st_warm = split_runner->create_prefix_state(1024);
        const auto split_warm = split_runner->eval_logits_f32(mixed_tokens, split_st_warm, 0);
        CHECK(split_runner->snapshot().mode_b_split_wave_dispatches == splits_after_mixed);
        CHECK(split_pool.expert_cache().stats().inserts == inserts_after_mixed);
        CHECK(cosine_similarity(split_warm, ref_logits) >= 0.9999);
        CHECK(argmax_of(split_warm) == argmax_of(ref_logits));

        // 4. Abort / error cleanup: throwing on out-of-capacity start_pos must
        //    not leak pending I/O or ledger bytes.
        CHECK_THROWS_AS(split_runner->eval_logits_f32(mixed_tokens, split_st_warm, 1020),
                        std::runtime_error);

        split_runner.reset();
        ref_runner.reset();
        split_pool.unload();
        ref_pool.unload();
        CHECK(split_ledger.reserved_bytes() == 0u);
        CHECK(ref_ledger.reserved_bytes() == 0u);
    }
}

// #394: the batched verify seam must reproduce sequential single-token decode
// bit-for-bit (logits, greedy argmax, top-k, h-nextn), never pollute the
// Expert Cache, and roll rejected tails back cleanly across page / SWA
// boundaries.
TEST_CASE("Gemma4MoeRunner verify_batch matches sequential decode_step bitwise (widths 1..5)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_verify_parity.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    const std::vector<std::int32_t> batch = {66, 77, 88, 99, 111};
    const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());

    for (bool deferred_miss : {false, true}) {
        CAPTURE(deferred_miss);
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        Gemma4MoeRunnerOptions ropts;
        ropts.no_shader_cache = true;
        ropts.max_chunk_tokens = 64;
        ropts.deferred_miss_decode = deferred_miss;
        ropts.pipeline_expert_io = false;
        auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

        // No-behaviour-change guard: an ordinary prefill/decode never touches
        // the verify counters.
        auto state_seq = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
        runner->prefill(prompt, state_seq, 0);
        CHECK(runner->snapshot().verify_command_buffers == 0u);
        CHECK(runner->snapshot().last_verify_union_unique == 0u);

        std::vector<std::vector<float>> seq_logits(batch.size());
        std::vector<std::vector<std::uint16_t>> seq_h(batch.size());
        std::vector<std::vector<m1infer::metal::TopKCandidate>> seq_top(batch.size());
        for (std::uint32_t i = 0; i < batch.size(); ++i) {
            const auto cands = runner->decode_step(batch[i], start_pos + i, state_seq, 4);
            seq_top[i].assign(cands.begin(), cands.end());
            const float* lp = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
            seq_logits[i].assign(lp, lp + cfg.vocab_size);
            seq_h[i] = runner->last_h_nextn_f16();
            CHECK(state_seq.current_seq_len == start_pos + i + 1u);
            CHECK(runner->snapshot().verify_command_buffers == 0u);
            CHECK(runner->snapshot().last_verify_union_unique == 0u);
        }

        for (std::uint32_t m : {1u, 2u, 3u, 4u, 5u}) {
            CAPTURE(m);
            auto state_bat = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, state_bat, 0);
            const auto res = runner->verify_batch(
                std::span<const std::int32_t>(batch.data(), m), state_bat, start_pos);
            REQUIRE(res.row_argmax.size() == m);
            REQUIRE(res.row_h_nextn_f16.size() == m);
            CHECK(state_bat.current_seq_len == start_pos + m);
            const auto vsnap = runner->snapshot();
            CHECK(vsnap.verify_command_buffers > 0u);
            CHECK(vsnap.invariants_ok());
            // Distinct routed experts per layer <= min(rows * top_k, n_experts).
            CHECK(vsnap.last_verify_union_unique > 0u);
            CHECK(vsnap.last_verify_union_unique <=
                  static_cast<std::uint64_t>(cfg.n_layers) *
                      std::min<std::uint32_t>(m * cfg.top_k_experts, cfg.n_experts));

            const auto top = runner->topk_verify_rows(m, 4);
            REQUIRE(top.size() == static_cast<std::size_t>(m) * 4u);
            for (std::uint32_t r = 0; r < m; ++r) {
                const auto logits = runner->verify_logits_row(r);
                REQUIRE(logits.size() == cfg.vocab_size);
                std::size_t diffs = 0;
                float max_diff = 0.0f;
                for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
                    if (logits[v] != seq_logits[r][v]) {
                        ++diffs;
                        max_diff = std::max(max_diff, std::fabs(logits[v] - seq_logits[r][v]));
                    }
                }
                CHECK_MESSAGE(diffs == 0, "m=" << m << " row=" << r
                                               << " deferred_miss=" << deferred_miss
                                               << " diffs=" << diffs
                                               << " max_diff=" << max_diff);
                CHECK(res.row_argmax[r] ==
                      static_cast<std::int32_t>(seq_top[r][0].token_id));
                CHECK(res.row_h_nextn_f16[r] == seq_h[r]);
                for (std::uint32_t j = 0; j < 4; ++j) {
                    CHECK(top[static_cast<std::size_t>(r) * 4u + j].token_id ==
                          seq_top[r][j].token_id);
                    CHECK(top[static_cast<std::size_t>(r) * 4u + j].logit ==
                          seq_top[r][j].logit);
                }
            }
            // last_h_nextn_f16 returns the final verified row.
            CHECK(runner->last_h_nextn_f16() == seq_h[m - 1u]);
        }
        CHECK(runner->target_embedding().ne[0] == cfg.d_model);
        CHECK(runner->target_embedding().ne[1] == cfg.vocab_size);

        runner.reset();
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0u);
    }
}

TEST_CASE("Gemma4MoeRunner verify_batch streams misses without mutating the Expert Cache") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_verify_noadmit.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    // Deliberately tiny cache: a verify batch has many routed misses.
    lopts.expert_cache_capacity_bytes_override = 4ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    ropts.verify_admit_cache = false;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    const std::vector<std::int32_t> batch = {66, 77, 88, 99};
    auto state = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state, 0);
    runner->decode_step(60, static_cast<std::uint32_t>(prompt.size()), state, 1);
    const std::uint32_t verify_pos = static_cast<std::uint32_t>(prompt.size()) + 1u;

    const auto stats_before = pool.expert_cache().stats();
    std::vector<std::uint64_t> resident_before;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg.n_experts; ++e) {
            const auto key = expert_key(l, e);
            if (pool.expert_cache().contains(key)) resident_before.push_back(key);
        }
    }
    REQUIRE(!resident_before.empty());

    const auto res = runner->verify_batch(batch, state, verify_pos);
    REQUIRE(res.row_argmax.size() == batch.size());
    const auto stats_after = pool.expert_cache().stats();
    const std::uint64_t hits_delta = stats_after.hits - stats_before.hits;
    const std::uint64_t misses_delta = stats_after.misses - stats_before.misses;
    CHECK(res.verify_union_unique > 0u);
    CHECK(hits_delta + misses_delta == res.verify_union_unique);
    CHECK(stats_after.inserts == stats_before.inserts);
    CHECK(stats_after.evictions == stats_before.evictions);
    for (const std::uint64_t key : resident_before) {
        CHECK(pool.expert_cache().contains(key));
    }
    CHECK(state.current_seq_len == verify_pos + batch.size());

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("Gemma4MoeRunner verify_batch admits misses into the Expert Cache by default") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_verify_admit.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = true;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    const std::vector<std::int32_t> batch = {66, 77, 88, 99};
    auto state = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state, 0);
    runner->decode_step(60, static_cast<std::uint32_t>(prompt.size()), state, 1);
    const std::uint32_t verify_pos = static_cast<std::uint32_t>(prompt.size()) + 1u;

    const auto stats_before = pool.expert_cache().stats();
    const auto res1 = runner->verify_batch(batch, state, verify_pos);
    REQUIRE(res1.row_argmax.size() == batch.size());
    const auto stats_after1 = pool.expert_cache().stats();
    CHECK(res1.verify_union_unique > 0u);
    CHECK((stats_after1.hits - stats_before.hits) + (stats_after1.misses - stats_before.misses) ==
          res1.verify_union_unique);
    // Repeat at the same position: previously missed experts should now be resident.
    const auto res2 = runner->verify_batch(batch, state, verify_pos);
    REQUIRE(res2.row_argmax == res1.row_argmax);
    const auto stats_after2 = pool.expert_cache().stats();
    CHECK(stats_after2.misses == stats_after1.misses);
    CHECK(stats_after2.hits - stats_after1.hits == res2.verify_union_unique);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("Gemma4MoeRunner verify rollback crosses SWA-1024 and global pages and resumes plain decode") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_verify_rollback.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 32ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 256;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    // Start 4 tokens before the 1024-token page / SWA boundary so the rejected
    // tail spans logical page 3 -> 4 on both SWA ring and global layers.
    std::vector<std::int32_t> prompt(1020);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<std::int32_t>((i * 7u + 13u) % 200u);
    }
    const std::vector<std::int32_t> drafted = {66, 77, 88, 99, 111};
    const std::size_t accepted = 2;
    const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());
    const std::uint32_t accepted_pos = start_pos + static_cast<std::uint32_t>(accepted);
    const std::vector<std::int32_t> continuation = {123, 145, 167, 189};

    // Reference: plain sequential decode never advances past the accepted rows.
    auto ref_state = runner->create_prefix_state(2048, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, ref_state, 0);
    for (std::size_t i = 0; i < accepted; ++i) {
        runner->decode_step(drafted[i], start_pos + static_cast<std::uint32_t>(i), ref_state, 1);
    }
    std::vector<std::vector<float>> ref_logits;
    std::vector<std::int32_t> ref_argmax;
    for (std::uint32_t i = 0; i < continuation.size(); ++i) {
        const auto cands =
            runner->decode_step(continuation[i], accepted_pos + i, ref_state, 1);
        const float* lp = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
        ref_logits.emplace_back(lp, lp + cfg.vocab_size);
        ref_argmax.push_back(static_cast<std::int32_t>(cands[0].token_id));
    }

    // Candidate: speculative verify over the full 5-row block, roll rejected
    // tail back to the accepted prefix, then continue.
    auto state = runner->create_prefix_state(2048, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state, 0);
    const auto verified = runner->verify_batch(drafted, state, start_pos);
    REQUIRE(verified.row_argmax.size() == drafted.size());
    CHECK(state.current_seq_len == start_pos + drafted.size());

    const auto rb = rollback_gemma4_kv_tail(cfg, state, accepted_pos);
    CHECK(rb.old_len == start_pos + drafted.size());
    CHECK(rb.new_len == accepted_pos);
    CHECK(rb.tokens_rolled_back == drafted.size() - accepted);
    CHECK(state.current_seq_len == accepted_pos);

    const auto cont = runner->verify_batch(continuation, state, accepted_pos);
    REQUIRE(cont.row_argmax.size() == continuation.size());
    CHECK(state.current_seq_len == accepted_pos + continuation.size());
    for (std::uint32_t r = 0; r < continuation.size(); ++r) {
        const auto logits = runner->verify_logits_row(r);
        std::size_t diffs = 0;
        float max_diff = 0.0f;
        for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
            if (logits[v] != ref_logits[r][v]) {
                ++diffs;
                max_diff = std::max(max_diff, std::fabs(logits[v] - ref_logits[r][v]));
            }
        }
        CHECK_MESSAGE(diffs == 0, "row=" << r << " diffs=" << diffs
                                         << " max_diff=" << max_diff);
        CHECK(cont.row_argmax[r] == ref_argmax[r]);
    }

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

namespace {

// Synthetic gemma4-assistant matching write_synthetic_gemma4moe_gguf() target
// dimensions: backbone_dim=kDModel, n_q=4, vocab=kVocab, 3 SWA + 1 global
// shared-KV layers (no K/V projections).
void write_synthetic_assistant_for_moe_gguf(const std::filesystem::path& path,
                                            std::uint32_t seed = 909) {
    constexpr std::uint32_t d_model = 32;
    constexpr std::uint32_t backbone = kDModel;
    constexpr std::uint32_t d_ff = 64;
    constexpr std::uint32_t n_q = 4;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 1};

    std::mt19937 rng(seed);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {d_model, kVocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {d_model}, 1.0f));
    tensors.push_back(make_f16_tensor("nextn.pre_projection.weight", {2 * backbone, d_model}, rng, 0.05f));
    tensors.push_back(make_f16_tensor("nextn.post_projection.weight", {d_model, backbone}, rng, 0.05f));
    for (std::uint32_t l = 0; l < 4; ++l) {
        const std::uint32_t d_head = l < 3 ? 64u : 128u;
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {d_model}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {d_model, n_q * d_head}, rng, 0.05f));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, d_model}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {d_model, d_ff}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {d_model, d_ff}, rng, 0.05f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {d_ff, d_model}, rng, 0.05f));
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
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

} // namespace

TEST_CASE("Gemma4MoeRunner exposes target_embedding without duplicating weights and last_h_nextn_f16 (#395)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_embd_395.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path);

    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    MemoryLedger ledger(13.5);
    auto pool = ExpertStreamedModelPool::load(pack, ledger);
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger);

    const auto& embd = runner->target_embedding();
    REQUIRE(embd.mtl_buffer != nullptr);
    CHECK(embd.mtl_buffer == pool.dense_buffer().native_buffer());
    CHECK(embd.ne[0] == cfg.d_model);
    CHECK(embd.ne[1] == cfg.vocab_size);

    auto state = runner->create_prefix_state(64, m1infer::metal::KvQuantType::F16);
    const std::vector<std::int32_t> prompt = {4, 5, 6};
    runner->prefill(prompt, state, 0);
    const auto h = runner->last_h_nextn_f16();
    CHECK(h.size() == cfg.d_model);

    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("serve: Expert-Streamed Gemma-4 MoE + gemma4-assistant pairing, ledger order, oversize fail-fast, and clean swap (#395)") {
    TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_395_t.gguf"};
    TempFile tmp_d_gguf{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_395_d.gguf"};
    TempFile tmp_d_pack{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_395_d.m1pack"};
    write_synthetic_gemma4moe_gguf(tmp_t.path);
    write_synthetic_assistant_for_moe_gguf(tmp_d_gguf.path);
    (void)m1infer::weights::pack_gguf_to_m1pack(tmp_d_gguf.path, tmp_d_pack.path);

    const auto d_pack = m1infer::weights::WeightPack::open(tmp_d_pack.path);
    const auto d_cfg = Gemma4AssistantConfig::from_weight_source(d_pack);
    const std::uint64_t expected_draft_scratch = gemma4_assistant_scratch_bytes(d_cfg);
    std::uint64_t draft_raw_weights = 0;
    for (const auto& t : d_pack.dense_tensors()) {
        draft_raw_weights = ((draft_raw_weights + 31ULL) / 32ULL) * 32ULL + t.byte_size;
    }
    const std::uint64_t expected_draft_weights = page_align(draft_raw_weights);

    const auto ps_dir = std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_395_ps";
    auto cleanup_ps = [&]() {
        std::error_code ec;
        std::filesystem::remove_all(ps_dir, ec);
    };

    SUBCASE("models.json draft_model (GGUF and .m1pack) reserves draft before Expert Cache and unloads to 0") {
        auto reg = m1infer::server::ModelRegistry::from_json(
            std::string("{\"models\": {"
                        "\"plain\": {\"path\": \"") + tmp_t.path.string() + "\"}, "
                        "\"paired-gguf\": {\"path\": \"" + tmp_t.path.string() +
                        "\", \"draft_model\": \"" + tmp_d_gguf.path.string() + "\"}, "
                        "\"paired-pack\": {\"path\": \"" + tmp_t.path.string() +
                        "\", \"draft_model\": \"" + tmp_d_pack.path.string() + "\"}}}");
        const auto* plain = reg.find("plain");
        const auto* paired_gguf = reg.find("paired-gguf");
        const auto* paired_pack = reg.find("paired-pack");
        REQUIRE(plain != nullptr);
        REQUIRE(paired_gguf != nullptr);
        REQUIRE(paired_pack != nullptr);

        m1infer::server::RealEngineConfig ecfg;
        ecfg.no_shader_cache = true;
        ecfg.max_memory_gib = 4.0; // fits target + draft + scratch + Expert Cache
        ecfg.prefix_store_dir = ps_dir;
        auto engine = m1infer::server::make_unified_engine(ecfg);

        m1infer::server::ResolvedSampling sampling;
        m1infer::server::GenerationCallbacks cbs;

        // Baseline: plain MoE target without draft.
        engine->generate(*plain, "aaabbb", sampling, 2, 0, cbs);
        const auto st_plain = engine->status();
        REQUIRE(st_plain.loaded);
        CHECK(st_plain.residency_mode == "Expert-Streamed");
        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0u);

        // Paired with GGUF gemma4-assistant via models.json draft_model.
        engine->generate(*paired_gguf, "aaabbb", sampling, 2, 0, cbs);
        const auto st_gguf = engine->status();
        REQUIRE(st_gguf.loaded);
        CHECK(st_gguf.residency_mode == "Expert-Streamed");
        CHECK(st_gguf.ledger_weights_bytes ==
              st_plain.ledger_weights_bytes + expected_draft_weights);
        CHECK(st_gguf.ledger_scratch_bytes ==
              st_plain.ledger_scratch_bytes + expected_draft_scratch);
        CHECK(st_gguf.ledger_reserved_bytes <= st_gguf.ledger_ceiling_bytes);
        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0u);

        // Paired with .m1pack Weight Pack gemma4-assistant via models.json draft_model.
        engine->generate(*paired_pack, "aaabbb", sampling, 2, 0, cbs);
        const auto st_pack = engine->status();
        REQUIRE(st_pack.loaded);
        CHECK(st_pack.residency_mode == "Expert-Streamed");
        CHECK(st_pack.ledger_weights_bytes ==
              st_plain.ledger_weights_bytes + expected_draft_weights);
        CHECK(st_pack.ledger_scratch_bytes ==
              st_plain.ledger_scratch_bytes + expected_draft_scratch);
        CHECK(st_pack.ledger_reserved_bytes <= st_pack.ledger_ceiling_bytes);

        // Repeated load/unload cycles leak zero bytes and never double-count.
        for (int cycle = 0; cycle < 3; ++cycle) {
            engine->unload();
            CHECK(engine->status().ledger_reserved_bytes == 0u);
            engine->generate(*paired_pack, "aaabbb", sampling, 2, 0, cbs);
            const auto st_c = engine->status();
            CHECK(st_c.ledger_weights_bytes == st_pack.ledger_weights_bytes);
            CHECK(st_c.ledger_scratch_bytes == st_pack.ledger_scratch_bytes);
            CHECK(st_c.ledger_reserved_bytes == st_pack.ledger_reserved_bytes);
        }
        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0u);
        cleanup_ps();
    }

    SUBCASE("serve --draft-model override loads gemma4-assistant and unloads cleanly") {
        auto reg = m1infer::server::ModelRegistry::from_json(
            std::string("{\"models\": {\"target\": {\"path\": \"") + tmp_t.path.string() +
            "\"}, \"target-with-entry-draft\": {\"path\": \"" + tmp_t.path.string() +
            "\", \"draft_model\": \"/nonexistent/entry-draft.gguf\"}}}");
        const auto* entry = reg.find("target");
        const auto* entry_with_draft = reg.find("target-with-entry-draft");
        REQUIRE(entry != nullptr);
        REQUIRE(entry_with_draft != nullptr);

        m1infer::server::RealEngineConfig ecfg;
        ecfg.no_shader_cache = true;
        ecfg.max_memory_gib = 13.5;
        ecfg.draft_model_path = tmp_d_gguf.path;
        ecfg.prefix_store_dir = ps_dir;
        auto engine = m1infer::server::make_unified_engine(ecfg);

        m1infer::server::ResolvedSampling sampling;
        m1infer::server::GenerationCallbacks cbs;
        engine->generate(*entry, "aaabbb", sampling, 2, 0, cbs);
        const auto st = engine->status();
        REQUIRE(st.loaded);
        CHECK(st.residency_mode == "Expert-Streamed");
        CHECK(st.ledger_weights_bytes >= expected_draft_weights);
        CHECK(st.ledger_scratch_bytes >= expected_draft_scratch);
        CHECK(st.ledger_reserved_bytes <= st.ledger_ceiling_bytes);

        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0u);

        // When both are set, cfg.draft_model_path overrides entry.draft_model.
        engine->generate(*entry_with_draft, "aaabbb", sampling, 2, 0, cbs);
        const auto st_override = engine->status();
        REQUIRE(st_override.loaded);
        CHECK(st_override.ledger_weights_bytes == st.ledger_weights_bytes);
        CHECK(st_override.ledger_scratch_bytes == st.ledger_scratch_bytes);

        engine->unload();
        CHECK(engine->status().ledger_reserved_bytes == 0u);
        cleanup_ps();
    }

    SUBCASE("oversize pairing fails fast reporting the fit and leaves ledger at 0") {
        auto reg = m1infer::server::ModelRegistry::from_json(
            std::string("{\"models\": {\"paired\": {\"path\": \"") + tmp_t.path.string() +
            "\", \"draft_model\": \"" + tmp_d_gguf.path.string() + "\"}}}");
        const auto* entry = reg.find("paired");
        REQUIRE(entry != nullptr);

        m1infer::server::RealEngineConfig ecfg;
        ecfg.no_shader_cache = true;
        ecfg.max_memory_gib = 0.001; // ~1 MiB ceiling: cannot fit target + draft
        ecfg.prefix_store_dir = ps_dir;
        auto engine = m1infer::server::make_unified_engine(ecfg);

        m1infer::server::ResolvedSampling sampling;
        m1infer::server::GenerationCallbacks cbs;
        bool threw = false;
        std::string msg;
        try {
            (void)engine->generate(*entry, "aaabbb", sampling, 2, 0, cbs);
        } catch (const std::exception& ex) {
            threw = true;
            msg = ex.what();
        }
        CHECK(threw);
        CHECK(msg.find("does not fit") != std::string::npos);
        CHECK(engine->status().ledger_reserved_bytes == 0u);
        CHECK_FALSE(engine->status().loaded);
        cleanup_ps();
    }
}

TEST_CASE("serve: Gemma-4 MoE + gemma4-assistant speculative loop matches plain greedy, crosses SWA-1024, branches, stops, and falls back on non-greedy (#396)") {
    TempFile tmp_t{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_396_t.gguf"};
    TempFile tmp_d{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_396_d.gguf"};
    write_synthetic_gemma4moe_gguf(tmp_t.path, /*near_tied_router=*/true);
    write_synthetic_assistant_for_moe_gguf(tmp_d.path);

    const auto ps_plain = std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_396_ps_plain";
    const auto ps_spec = std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_396_ps_spec";
    auto cleanup = [&]() {
        std::error_code ec;
        std::filesystem::remove_all(ps_plain, ec);
        std::filesystem::remove_all(ps_spec, ec);
    };
    cleanup();

    auto reg = m1infer::server::ModelRegistry::from_json(
        std::string("{\"models\": {"
                    "\"plain\": {\"path\": \"") + tmp_t.path.string() + "\"}, "
                    "\"spec\": {\"path\": \"" + tmp_t.path.string() +
                    "\", \"draft_model\": \"" + tmp_d.path.string() + "\"}}}");
    const auto* plain_entry = reg.find("plain");
    const auto* spec_entry = reg.find("spec");
    REQUIRE(plain_entry != nullptr);
    REQUIRE(spec_entry != nullptr);

    auto make_engine = [&](const std::filesystem::path& ps_dir,
                           std::optional<m1infer::core::AdaptiveSpecConfig> spec_cfg = std::nullopt) {
        m1infer::server::RealEngineConfig ecfg;
        ecfg.no_shader_cache = true;
        ecfg.max_memory_gib = 8.0;
        ecfg.prefix_store_dir = ps_dir;
        ecfg.spec_config = spec_cfg;
        return m1infer::server::make_unified_engine(ecfg);
    };

    m1infer::core::AdaptiveSpecConfig fixed_k3;
    fixed_k3.initial_k = 3;
    fixed_k3.min_k = 3;
    fixed_k3.max_k = 3;

    auto plain_eng = make_engine(ps_plain);
    auto spec_eng = make_engine(ps_spec, fixed_k3);

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;

    auto run_turn = [&](m1infer::server::GenerationEngine& eng,
                        const m1infer::server::ModelEntry& entry,
                        const std::vector<std::int32_t>& prompt_ids,
                        const m1infer::server::ResolvedSampling& sampling,
                        std::uint32_t max_tokens,
                        std::uint64_t seed = 0,
                        int inject_close_at = -1) {
        std::string text;
        std::vector<std::string> pieces;
        bool injected = false;
        m1infer::server::GenerationCallbacks cbs;
        cbs.pretokenized_prompt = prompt_ids;
        cbs.on_token = [&](std::string_view piece) {
            pieces.emplace_back(piece);
            text.append(piece);
        };
        if (inject_close_at >= 0) {
            cbs.should_inject_reasoning_close = [&]() {
                if (!injected && static_cast<int>(pieces.size()) >= inject_close_at) {
                    injected = true;
                    return true;
                }
                return false;
            };
        }
        auto res = eng.generate(entry, "", sampling, max_tokens, seed, cbs);
        return std::tuple{res, text, pieces};
    };

    // 1. Short prompt greedy exact match (speculative loop actually ran).
    {
        const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66};
        const auto [rp, tp, pp] = run_turn(*plain_eng, *plain_entry, prompt, greedy, 16);
        const auto [rs, ts, ps] = run_turn(*spec_eng, *spec_entry, prompt, greedy, 16);
        CHECK(rs.timings.spec_steps > 0u);
        CHECK(rs.timings.spec_drafted > 0u);
        CHECK(ts == tp);
        CHECK(ps == pp);
        CHECK(rs.stop == rp.stop);
    }

    // 2. Multi-turn branched conversations (Warm Prefix Turn reuse + Prefix Checkpoint restore).
    {
        std::vector<std::int32_t> shared;
        for (int i = 0; i < 64; ++i) shared.push_back(10 + (i * 3) % 100);
        auto turn_a = shared;
        for (int i = 0; i < 16; ++i) turn_a.push_back(110 + i);
        auto turn_b = shared;
        for (int i = 0; i < 16; ++i) turn_b.push_back(140 + i);
        auto turn_a2 = turn_a;
        for (int i = 0; i < 20; ++i) turn_a2.push_back(170 + i);

        const auto [pa, ta, ppa] = run_turn(*plain_eng, *plain_entry, turn_a, greedy, 16);
        const auto [sa, tsa, psa] = run_turn(*spec_eng, *spec_entry, turn_a, greedy, 16);
        CHECK(sa.timings.spec_steps > 0u);
        CHECK(tsa == ta);
        CHECK(psa == ppa);

        const auto [pb, tb, ppb] = run_turn(*plain_eng, *plain_entry, turn_b, greedy, 16);
        const auto [sb, tsb, psb] = run_turn(*spec_eng, *spec_entry, turn_b, greedy, 16);
        CHECK(sb.timings.spec_steps > 0u);
        CHECK(tsb == tb);
        CHECK(psb == ppb);

        const auto [pa2, ta2, ppa2] = run_turn(*plain_eng, *plain_entry, turn_a2, greedy, 16);
        const auto [sa2, tsa2, psa2] = run_turn(*spec_eng, *spec_entry, turn_a2, greedy, 16);
        CHECK(sa2.timings.spec_steps > 0u);
        CHECK(tsa2 == ta2);
        CHECK(psa2 == ppa2);
    }

    // 3. Prompt crossing the 1024-token sliding-window boundary.
    {
        std::vector<std::int32_t> long_prompt(1030);
        for (std::size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<std::int32_t>(10 + (i * 7 + 13) % 200);
        }
        const auto [rp, tp, pp] = run_turn(*plain_eng, *plain_entry, long_prompt, greedy, 12);
        const auto [rs, ts, ps] = run_turn(*spec_eng, *spec_entry, long_prompt, greedy, 12);
        CHECK(rs.timings.spec_steps > 0u);
        CHECK(rs.timings.spec_drafted > 0u);
        CHECK(ts == tp);
        CHECK(ps == pp);
    }

    // 4. Budget-cut rollback mid-round keeps exact emitted prefix and resumes cleanly.
    {
        const std::vector<std::int32_t> prompt = {19, 23, 29, 31, 37, 41};
        const auto [rp, tp, pp] = run_turn(*plain_eng, *plain_entry, prompt, greedy, 16, 0, 4);
        const auto [rs, ts, ps] = run_turn(*spec_eng, *spec_entry, prompt, greedy, 16, 0, 4);
        CHECK(rs.timings.spec_steps > 0u);
        CHECK(ts == tp);
        CHECK(ps == pp);
        CHECK(rs.stop == rp.stop);
    }

    // 5. Non-greedy sampling explicitly falls back to plain decode (no silent argmax).
    {
        const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66};
        m1infer::server::ResolvedSampling non_greedy;
        non_greedy.temperature = 0.8f;
        non_greedy.top_p = 0.9f;
        const auto [rp, tp, pp] = run_turn(*plain_eng, *plain_entry, prompt, non_greedy, 12, 777);
        const auto [rs, ts, ps] = run_turn(*spec_eng, *spec_entry, prompt, non_greedy, 12, 777);
        CHECK(rs.timings.spec_steps == 0u);
        CHECK(rs.timings.spec_drafted == 0u);
        CHECK(ts == tp);
        CHECK(ps == pp);
    }

    plain_eng->unload();
    spec_eng->unload();
    CHECK(plain_eng->status().ledger_reserved_bytes == 0u);
    CHECK(spec_eng->status().ledger_reserved_bytes == 0u);
    cleanup();
}

TEST_CASE("Gemma4MoeRunner HiddenStateTap captures exact layer outputs, rolls back, and reseeds (#399)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_tap_399.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/false);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 64ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66};
    const std::vector<std::int32_t> batch = {77, 88, 99, 111};
    const std::uint32_t verify_pos = static_cast<std::uint32_t>(prompt.size());
    const std::vector<std::uint32_t> target_layers = {0u, 1u};
    constexpr std::uint32_t kMaxTapTokens = 4u;

    // 1. Baseline (tap unset): warm up cache, record verify logits & dispatch counts.
    CHECK(runner->hidden_state_tap() == nullptr);
    {
        auto state_warm = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
        runner->prefill(prompt, state_warm, 0);
        (void)runner->verify_batch(batch, state_warm, verify_pos);
    }
    const std::uint64_t ledger_unset = ledger.reserved_bytes();
    auto state_unset = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state_unset, 0);
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    const auto unset_res = runner->verify_batch(batch, state_unset, verify_pos);
    const auto unset_counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);
    std::vector<float> unset_logits;
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto row = runner->verify_logits_row(r);
        unset_logits.insert(unset_logits.end(), row.begin(), row.end());
    }
    CHECK(ledger.reserved_bytes() == ledger_unset);

    // 2. Ledger-tracked HiddenStateTap + prefill tail capture (prompt len 6 > kMaxTapTokens 4).
    HiddenStateTap tap;
    tap.allocate(&ledger, target_layers, kMaxTapTokens, cfg.d_model);
    CHECK(tap.configured());
    CHECK(tap.needs_reseed());
    CHECK(tap.num_taps() == 2u);
    CHECK(tap.max_tokens() == kMaxTapTokens);
    CHECK(tap.d_model() == cfg.d_model);
    CHECK(tap.total_bytes() == 2u * kMaxTapTokens * cfg.d_model * sizeof(std::uint16_t));
    CHECK(tap.reserved_bytes() >= tap.total_bytes());
    CHECK(tap.tap_index(0u) == 0);
    CHECK(tap.tap_index(1u) == 1);
    CHECK(tap.tap_index(2u) == -1);
    CHECK(ledger.reserved_bytes() == ledger_unset + tap.reserved_bytes());

    runner->set_hidden_state_tap(&tap);
    CHECK(runner->hidden_state_tap() == &tap);

    auto state_tap = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state_tap, 0);
    CHECK(!tap.needs_reseed());
    CHECK(tap.captured_tokens() == kMaxTapTokens);
    CHECK(tap.base_pos() == static_cast<std::uint32_t>(prompt.size()) - kMaxTapTokens);
    CHECK(tap.end_pos() == static_cast<std::uint32_t>(prompt.size()));
    const auto l0_prefill_last = tap.row_f32(0, kMaxTapTokens - 1);
    const auto l1_prefill_last = tap.row_f32(1, kMaxTapTokens - 1);
    bool layers_differ = false;
    for (std::uint32_t d = 0; d < cfg.d_model; ++d) {
        CHECK(std::isfinite(l0_prefill_last[d]));
        CHECK(std::isfinite(l1_prefill_last[d]));
        if (l0_prefill_last[d] != l1_prefill_last[d]) {
            layers_differ = true;
        }
    }
    CHECK(layers_differ);

    // 3. verify_batch captures all 4 rows, leaves logits bit-identical to baseline,
    // and matches sequential decode_step bitwise at both tap layers.
    const auto tap_res = runner->verify_batch(batch, state_tap, verify_pos);
    CHECK(tap_res.row_argmax == unset_res.row_argmax);
    CHECK(tap.captured_tokens() == batch.size());
    CHECK(tap.base_pos() == verify_pos);
    CHECK(tap.end_pos() == verify_pos + static_cast<std::uint32_t>(batch.size()));

    std::vector<float> tap_logits;
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto row = runner->verify_logits_row(r);
        tap_logits.insert(tap_logits.end(), row.begin(), row.end());
    }
    CHECK(tap_logits == unset_logits);

    std::vector<std::vector<std::uint16_t>> verify_l0(batch.size());
    std::vector<std::vector<std::uint16_t>> verify_l1(batch.size());
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto s0 = tap.row_f16(0, r);
        const auto s1 = tap.row_f16(1, r);
        verify_l0[r].assign(s0.begin(), s0.end());
        verify_l1[r].assign(s1.begin(), s1.end());
    }

    auto state_seq = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state_seq, 0);
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        runner->decode_step(batch[r], verify_pos + r, state_seq, 1);
        CHECK(!tap.needs_reseed());
        CHECK(tap.captured_tokens() == 1u);
        CHECK(tap.base_pos() == verify_pos + r);
        CHECK(tap.end_pos() == verify_pos + r + 1u);
        const auto s0 = tap.row_f16(0, 0);
        const auto s1 = tap.row_f16(1, 0);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    // 4. Rollback in lockstep with KV Page truncation discards unaccepted entries.
    runner->verify_batch(batch, state_tap, verify_pos);
    CHECK(tap.captured_tokens() == batch.size());
    // Suppose 2 tokens were accepted -> truncate to verify_pos + 2.
    runner->rollback_hidden_taps(verify_pos + 2u);
    CHECK(!tap.needs_reseed());
    CHECK(tap.captured_tokens() == 2u);
    CHECK(tap.base_pos() == verify_pos);
    CHECK(tap.end_pos() == verify_pos + 2u);
    const auto kept_r0 = tap.row_f16(0, 0);
    const auto kept_r1 = tap.row_f16(0, 1);
    CHECK(std::equal(kept_r0.begin(), kept_r0.end(), verify_l0[0].begin(), verify_l0[0].end()));
    CHECK(std::equal(kept_r1.begin(), kept_r1.end(), verify_l0[1].begin(), verify_l0[1].end()));
    CHECK_THROWS_AS(tap.row_f16(0, 2), std::out_of_range);

    // Rolling back to or before base_pos invalidates the ring and requires re-seed.
    runner->rollback_hidden_taps(verify_pos);
    CHECK(tap.needs_reseed());
    CHECK(tap.captured_tokens() == 0u);

    // 5. Re-seed fallback after Prefix Store restore / turn boundary.
    const bool did_reseed =
        runner->reseed_hidden_taps_if_needed(batch[0], verify_pos, state_tap, 1);
    CHECK(did_reseed);
    CHECK(!tap.needs_reseed());
    CHECK(tap.captured_tokens() == 1u);
    CHECK(tap.base_pos() == verify_pos);
    const auto reseed_l0 = tap.row_f16(0, 0);
    const auto reseed_l1 = tap.row_f16(1, 0);
    CHECK(std::equal(reseed_l0.begin(), reseed_l0.end(), verify_l0[0].begin(), verify_l0[0].end()));
    CHECK(std::equal(reseed_l1.begin(), reseed_l1.end(), verify_l1[0].begin(), verify_l1[0].end()));

    // Calling reseed when already valid is a no-op with zero extra dispatches.
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    CHECK_FALSE(runner->reseed_hidden_taps_if_needed(batch[0], verify_pos, state_tap, 1));
    const auto noop_counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);
    CHECK(noop_counts.dispatches == 0u);

    // Explicit invalidate_hidden_taps() triggers re-seed again.
    runner->invalidate_hidden_taps();
    CHECK(tap.needs_reseed());
    CHECK(runner->reseed_hidden_taps_if_needed(batch[0], verify_pos, state_tap, 1));
    CHECK(!tap.needs_reseed());

    // 6. External buffer via attach_external() reserves zero ledger bytes.
    tap.release();
    CHECK(ledger.reserved_bytes() == ledger_unset);
    m1infer::metal::ZeroCopyBuffer ext_buf(
        HiddenStateTap::required_bytes(target_layers.size(), kMaxTapTokens, cfg.d_model));
    HiddenStateTap ext_tap;
    ext_tap.attach_external(target_layers, kMaxTapTokens, cfg.d_model,
                            ext_buf.native_buffer(),
                            static_cast<std::uint16_t*>(ext_buf.contents()),
                            0, ext_buf.size());
    CHECK(ext_tap.configured());
    CHECK(ext_tap.reserved_bytes() == 0u);
    runner->set_hidden_state_tap(&ext_tap);
    auto state_ext = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state_ext, 0);
    runner->verify_batch(batch, state_ext, verify_pos);
    CHECK(ext_tap.captured_tokens() == batch.size());
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        const auto s0 = ext_tap.row_f16(0, r);
        const auto s1 = ext_tap.row_f16(1, r);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    // 7. Detaching restores exact baseline dispatch/encoder/wait counts.
    runner->set_hidden_state_tap(nullptr);
    auto state_detach = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    runner->prefill(prompt, state_detach, 0);
    m1infer::metal::set_dispatch_counting(true);
    m1infer::metal::reset_dispatch_counts();
    (void)runner->verify_batch(batch, state_detach, verify_pos);
    const auto detach_counts = m1infer::metal::dispatch_counts();
    m1infer::metal::set_dispatch_counting(false);
    CHECK(detach_counts.dispatches == unset_counts.dispatches);
    CHECK(detach_counts.encoders == unset_counts.encoders);
    CHECK(detach_counts.waits == unset_counts.waits);

    // 8. Deferred-miss decode path captures identical taps.
    ropts.deferred_miss_decode = true;
    auto def_runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
    def_runner->set_hidden_state_tap(&ext_tap);
    auto state_def = def_runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
    def_runner->prefill(prompt, state_def, 0);
    for (std::uint32_t r = 0; r < batch.size(); ++r) {
        def_runner->decode_step(batch[r], verify_pos + r, state_def, 1);
        CHECK(!ext_tap.needs_reseed());
        CHECK(ext_tap.captured_tokens() == 1u);
        const auto s0 = ext_tap.row_f16(0, 0);
        const auto s1 = ext_tap.row_f16(1, 0);
        CHECK(std::equal(s0.begin(), s0.end(), verify_l0[r].begin(), verify_l0[r].end()));
        CHECK(std::equal(s1.begin(), s1.end(), verify_l1[r].begin(), verify_l1[r].end()));
    }

    def_runner.reset();
    runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("Gemma4MoeDFlash2TargetAdapter + DFlash2Speculator match plain greedy decode (#401)") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_synth_gemma4moe_df2_401.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/false);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 64ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    auto moe_runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

    // Zero-copy shared target views: draft lm_head borrows target's resident slice.
    const auto& tok_embd = moe_runner->target_embedding();
    const auto& out_w = moe_runner->output_weight_slice();
    SharedTargetViews views;
    views.token_embd_buf = tok_embd.mtl_buffer;
    views.token_embd_offset = tok_embd.offset;
    views.token_embd_type = tok_embd.qtype;
    views.output_buf = out_w.mtl_buffer;
    views.output_offset = out_w.offset;
    views.output_type = out_w.qtype;
    views.vocab_size = cfg.vocab_size;
    views.d_model = cfg.d_model;
    CHECK(views.valid());
    CHECK(views.output_buf == out_w.mtl_buffer);
    CHECK(views.output_offset == out_w.offset);

    // Build synthetic DFlash 2 drafter matching Gemma-4 target geometry.
    const std::uint32_t max_b = 8u;
    DFlash2Config df_cfg;
    df_cfg.block_size = max_b;
    df_cfg.mask_token_id = 0u;
    df_cfg.target_layer_ids = {0u, 1u};
    df_cfg.conv_kernel_size = 2u;
    df_cfg.conv_groups = 1u;
    df_cfg.selector_top_k = std::min<std::uint32_t>(8u, cfg.vocab_size);
    df_cfg.selector_rank = 8u;
    df_cfg.n_layers = 1u;
    df_cfg.d_model = cfg.d_model;
    df_cfg.n_q_heads = cfg.n_q_heads;
    df_cfg.n_kv_heads = cfg.n_kv_heads(0u);
    df_cfg.head_dim = cfg.head_dim(0u);
    df_cfg.d_ff = cfg.d_model * 2u;
    df_cfg.vocab_size = cfg.vocab_size;
    df_cfg.swa_window = 16u; // Small window to exercise wrap-around boundary!
    df_cfg.final_logit_softcapping = cfg.final_logit_softcapping;
    df_cfg.embedding_scale = std::sqrt(static_cast<float>(cfg.d_model));

    DFlash2SyntheticWeights dw;
    const std::size_t dm = df_cfg.d_model;
    const std::size_t ff = df_cfg.d_ff;
    const std::size_t qd = df_cfg.q_dim();
    const std::size_t kd = df_cfg.kv_dim();
    dw.fc_weight.assign(dm * df_cfg.num_taps() * dm, 0.001f);
    dw.fc_norm.assign(dm, 1.0f);
    dw.final_norm.assign(dm, 1.0f);
    dw.layers.resize(df_cfg.n_layers);
    for (auto& lw : dw.layers) {
        lw.attn_norm.assign(dm, 1.0f);
        lw.ffn_norm.assign(dm, 1.0f);
        lw.attn_q.assign(qd * dm, 0.001f);
        lw.attn_k.assign(kd * dm, 0.001f);
        lw.attn_v.assign(kd * dm, 0.001f);
        lw.attn_o.assign(dm * qd, 0.001f);
        lw.ffn_gate.assign(ff * dm, 0.001f);
        lw.ffn_up.assign(ff * dm, 0.001f);
        lw.ffn_down.assign(dm * ff, 0.001f);
        lw.pre_attn_conv.base_kernel = {0.9f, 0.1f};
        lw.pre_attn_conv.mod_proj.assign(2u * dm, 0.0f);
    }

    DFlash2RunnerOptions dopts;
    dopts.no_shader_cache = true;
    auto df_runner = std::make_unique<DFlash2Runner>(df_cfg, dw, views, &ledger, dopts);
    CHECK(df_runner->target_views().output_buf == out_w.mtl_buffer);
    CHECK(df_runner->target_views().output_offset == out_w.offset);

    HiddenStateTap tap;
    tap.allocate(&ledger, df_cfg.target_layer_ids, max_b, cfg.d_model);
    moe_runner->set_hidden_state_tap(&tap);

    const auto run_plain = [&](const std::vector<std::int32_t>& prompt, std::uint32_t gen_n) {
        moe_runner->set_hidden_state_tap(nullptr);
        auto st = moe_runner->create_prefix_state(256u, m1infer::metal::KvQuantType::F16);
        if (prompt.size() > 1) {
            moe_runner->prefill(std::span<const std::int32_t>(prompt.data(), prompt.size() - 1), st, 0);
        }
        std::vector<std::int32_t> out;
        std::int32_t tok = prompt.back();
        std::uint32_t pos = static_cast<std::uint32_t>(prompt.size() - 1);
        for (std::uint32_t i = 0; i < gen_n; ++i) {
            const auto cands = moe_runner->decode_step(tok, pos, st, 1);
            REQUIRE(!cands.empty());
            tok = static_cast<std::int32_t>(cands[0].token_id);
            out.push_back(tok);
            ++pos;
        }
        moe_runner->set_hidden_state_tap(&tap);
        return out;
    };

    const auto run_spec = [&](const std::vector<std::int32_t>& prompt, std::uint32_t gen_n,
                              std::uint32_t block_size, bool force_invalidate_mid) {
        const std::uint32_t max_k = block_size - 1u;
        auto st = moe_runner->create_prefix_state(256u, m1infer::metal::KvQuantType::F16);
        if (prompt.size() > 1) {
            moe_runner->prefill(std::span<const std::int32_t>(prompt.data(), prompt.size() - 1), st, 0);
        }
        const auto first_cands = moe_runner->decode_step(
            prompt.back(), static_cast<std::uint32_t>(prompt.size() - 1), st, 1);
        REQUIRE(!first_cands.empty());
        std::vector<std::int32_t> out;
        out.push_back(static_cast<std::int32_t>(first_cands[0].token_id));

        Gemma4MoeDFlash2TargetAdapter target_adapter(
            *moe_runner, st,
            [](ActivePrefixState& s, std::uint32_t new_len) {
                s.current_seq_len = new_len;
            },
            block_size, &pool.expert_cache());
        DFlash2RunnerAdapter draft_adapter(*df_runner, tap);
        auto acfg = AdaptiveSpecConfig::dflash2_default();
        acfg.initial_k = max_k;
        acfg.max_k = max_k;
        acfg.min_k = max_k;
        acfg.enabled = false;
        SuffixDrafterConfig scfg;
        scfg.max_k = max_k;
        DFlash2Speculator spec(target_adapter, draft_adapter, acfg, scfg);
        spec.reset(prompt, out.back());

        bool did_invalidate = false;
        while (out.size() < gen_n) {
            if (force_invalidate_mid && !did_invalidate && out.size() >= 6u) {
                moe_runner->invalidate_hidden_taps();
                CHECK(tap.needs_reseed());
                // Reseed at the last accepted token position without advancing beyond emitted.
                const std::uint32_t anchor_pos =
                    static_cast<std::uint32_t>(prompt.size() + out.size() - 1u);
                const bool reseeded = moe_runner->reseed_hidden_taps_if_needed(
                    out.back(), anchor_pos, st, 1);
                CHECK(reseeded);
                CHECK(!tap.needs_reseed());
                did_invalidate = true;
            }
            const std::uint32_t rem = static_cast<std::uint32_t>(gen_n - out.size());
            const auto round = spec.step(rem);
            for (const auto t : round.emitted) {
                out.push_back(t);
                if (out.size() >= gen_n) break;
            }
        }
        CHECK(target_adapter.expert_cache_hit_rate() >= 0.0);
        return out;
    };

    // 1. Short prompt at B = 4, 6, 8 (B=6 and B=8 exceed old kMaxVerifyRows=5!).
    const std::vector<std::int32_t> short_prompt = {11, 22, 33, 44, 55, 66};
    const auto plain_short = run_plain(short_prompt, 12u);
    CHECK(run_spec(short_prompt, 12u, 4u, false) == plain_short);
    CHECK(run_spec(short_prompt, 12u, 6u, false) == plain_short);
    CHECK(run_spec(short_prompt, 12u, 8u, false) == plain_short);

    // 2. Wrap-around across SWA KV ring boundary (swa_window = 16) + tap invalidate/reseed.
    std::vector<std::int32_t> boundary_prompt;
    for (int i = 0; i < 24; ++i) boundary_prompt.push_back(10 + (i % 50));
    const auto plain_boundary = run_plain(boundary_prompt, 20u);
    CHECK(run_spec(boundary_prompt, 20u, 8u, false) == plain_boundary);
    CHECK(run_spec(boundary_prompt, 20u, 6u, true) == plain_boundary);

    moe_runner->set_hidden_state_tap(nullptr);
    tap.release();
    df_runner.reset();
    moe_runner.reset();
    pool.unload();
    CHECK(ledger.reserved_bytes() == 0u);
}

TEST_CASE("Gemma4MoeRunner admits only accepted verify-row experts into Expert Cache") {
    TempFile tmp{std::filesystem::temp_directory_path() / "m1infer_gemma4moe_accept_admit.gguf"};
    write_synthetic_gemma4moe_gguf(tmp.path, /*near_tied_router=*/true);
    const auto pack = m1infer::weights::WeightPack::open(tmp.path);
    const auto cfg = Gemma4Config::from_weight_pack(pack);
    const std::uint64_t slot_bytes = 262144ULL;

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.expert_cache_capacity_bytes_override = 64ULL * slot_bytes;
    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);

    Gemma4MoeRunnerOptions ropts;
    ropts.no_shader_cache = true;
    ropts.max_chunk_tokens = 64;
    ropts.deferred_miss_decode = false;
    ropts.pipeline_expert_io = false;
    ropts.verify_admit_cache = false;
    Gemma4MoeRunner runner(pool, cfg, &ledger, ropts);

    auto state = runner.create_prefix_state(64u, m1infer::metal::KvQuantType::F16);
    const std::vector<std::int32_t> tokens = {1, 2, 3, 4};
    (void)runner.verify_batch(tokens, state, 0u);
    const auto rsnap = runner.snapshot();
    REQUIRE(rsnap.gemma4.has_value());
    REQUIRE(rsnap.gemma4->verify_routed_tokens == 4u);

    std::set<std::uint64_t> accepted_keys;
    std::set<std::uint64_t> rejected_only_keys;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& routed = Gemma4MoeRunnerTestAccess::verify_routed_ids(runner, l);
        REQUIRE(routed.size() == 4u * cfg.top_k_experts);
        for (std::uint32_t r = 0; r < 2u; ++r) {
            for (std::uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                accepted_keys.insert(expert_key(l, routed[r * cfg.top_k_experts + k]));
            }
        }
        for (std::uint32_t r = 2u; r < 4u; ++r) {
            for (std::uint32_t k = 0; k < cfg.top_k_experts; ++k) {
                const std::uint64_t key = expert_key(l, routed[r * cfg.top_k_experts + k]);
                if (!accepted_keys.count(key)) {
                    rejected_only_keys.insert(key);
                }
            }
        }
    }
    REQUIRE(!accepted_keys.empty());

    auto& cache = pool.expert_cache();
    for (const std::uint64_t key : accepted_keys) {
        CHECK(!cache.contains(key));
    }

    const std::size_t admitted = runner.admit_accepted_verify_experts(2u);
    CHECK(admitted > 0u);
    for (const std::uint64_t key : accepted_keys) {
        CHECK(cache.contains(key));
    }
    for (const std::uint64_t key : rejected_only_keys) {
        CHECK(!cache.contains(key));
    }
    CHECK(runner.admit_accepted_verify_experts(4u) == 0u);
}

namespace {
struct QuantComboSpec {
    m1infer::metal::QuantType gate_up;
    m1infer::metal::QuantType down;
    GgmlType gate_up_ggml;
    GgmlType down_ggml;
    const char* label;
};

void write_synthetic_quant_gemma4moe_gguf(const std::filesystem::path& path,
                                          const QuantComboSpec& c) {
    using m1infer::metal::QuantType;
    constexpr std::uint32_t kTestD = 256;
    constexpr std::uint32_t kTestFF = 256;
    constexpr std::uint32_t kTestDenseFF = 256;
    constexpr std::uint32_t kTestExperts = 8;
    constexpr std::uint32_t kTestTopK = 4;
    constexpr std::uint32_t kTestVocab = 256;
    constexpr std::uint32_t n_q = 4;
    const std::vector<std::uint32_t> kv_expected = {2, 2, 2, 2, 2, 1};

    auto make_quant_tensor = [&](std::string name, std::vector<std::uint64_t> dims,
                                 QuantType qt, GgmlType gt, std::uint32_t seed) {
        const auto K = static_cast<std::uint32_t>(dims[0]);
        std::uint32_t N = 1;
        for (std::size_t i = 1; i < dims.size(); ++i) N *= static_cast<std::uint32_t>(dims[i]);
        m1infer::test::RandomQuantParams params;
        params.d_min = 0.0005f;
        params.d_max = 0.002f;
        params.d_sub_scale = 0.05f;
        params.d_iq4_nl_scale = 0.1f;
        auto data = m1infer::test::make_random_quant(qt, N, K, seed, params);
        return TensorSpec{std::move(name), std::move(dims), gt, std::move(data.bytes), 0};
    };

    std::mt19937 rng(9911);
    std::vector<TensorSpec> tensors;
    tensors.push_back(make_f16_tensor("token_embd.weight", {kTestD, kTestVocab}, rng, 0.05f));
    tensors.push_back(make_f32_tensor("output_norm.weight", {kTestD}, 1.0f));
    for (std::uint32_t l = 0; l < 6; ++l) {
        const bool swa = (l < 5);
        const std::uint32_t n_kv = kv_expected[l];
        const std::uint32_t d_head = swa ? 64 : 128;
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back(make_f32_tensor(p + "attn_norm.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_attention_norm.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "attn_q_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "attn_k_norm.weight", {d_head}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "ffn_norm.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm_1.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "post_ffw_norm_2.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f32_tensor(p + "pre_ffw_norm_2.weight", {kTestD}, 1.0f));
        tensors.push_back(make_f16_tensor(p + "attn_q.weight", {kTestD, n_q * d_head}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "attn_k.weight", {kTestD, n_kv * d_head}, rng, 0.04f));
        if (swa) {
            tensors.push_back(make_f16_tensor(p + "attn_v.weight", {kTestD, n_kv * d_head}, rng, 0.04f));
        }
        tensors.push_back(make_f16_tensor(p + "attn_output.weight", {n_q * d_head, kTestD}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_gate.weight", {kTestD, kTestDenseFF}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_up.weight", {kTestD, kTestDenseFF}, rng, 0.04f));
        tensors.push_back(make_f16_tensor(p + "ffn_down.weight", {kTestDenseFF, kTestD}, rng, 0.04f));
        tensors.push_back(make_f32_random(p + "ffn_gate_inp.weight", {kTestD, kTestExperts}, rng, 0.05f));
        tensors.push_back(make_f32_seq(p + "ffn_gate_inp.scale", {kTestD}, 28.0f, 0.05f));
        tensors.push_back(make_quant_tensor(p + "ffn_gate_up_exps.weight",
                                            {kTestD, 2 * kTestFF, kTestExperts},
                                            c.gate_up, c.gate_up_ggml, 100u + l * 2u));
        tensors.push_back(make_quant_tensor(p + "ffn_down_exps.weight",
                                            {kTestFF, kTestD, kTestExperts},
                                            c.down, c.down_ggml, 101u + l * 2u));
        tensors.push_back(make_f32_seq(p + "ffn_down_exps.scale", {kTestExperts}, 0.7f, 0.11f));
        tensors.push_back(make_f32_tensor(p + "layer_output_scale.weight", {1}, l == 2 ? 0.5f : 1.0f));
    }
    std::vector<std::uint8_t> kvs;
    std::uint64_t kv_count = 0;
    auto ks = [&](std::string_view k, std::string_view v) { append_kv_str(kvs, k, v); ++kv_count; };
    auto ku = [&](std::string_view k, std::uint32_t v) { append_kv_u32(kvs, k, v); ++kv_count; };
    auto kf = [&](std::string_view k, float v) { append_kv_f32(kvs, k, v); ++kv_count; };
    ks("general.architecture", "gemma4");
    ku("gemma4.block_count", 6);
    ku("gemma4.context_length", 8192);
    ku("gemma4.embedding_length", kTestD);
    ku("gemma4.feed_forward_length", kTestDenseFF);
    ku("gemma4.expert_count", kTestExperts);
    ku("gemma4.expert_used_count", kTestTopK);
    ku("gemma4.expert_feed_forward_length", kTestFF);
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
    out.write(reinterpret_cast<const char*>(hdr.data()),
              static_cast<std::streamsize>(hdr.size()));
    std::vector<std::uint8_t> payload(cur_off, 0);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.data.data(), t.data.size());
    }
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}
} // namespace

TEST_CASE("Gemma4MoeRunner M=1 FP32 split-wave matches all-cached and verify_batch(M=1) bitwise") {
    using m1infer::metal::QuantType;
    const std::vector<QuantComboSpec> combos = {
        {QuantType::IQ3_S, QuantType::IQ4_NL, GgmlType::IQ3_S, GgmlType::IQ4_NL, "IQ3_S_IQ4_NL"},
        {QuantType::IQ4_NL, QuantType::IQ4_NL, GgmlType::IQ4_NL, GgmlType::IQ4_NL, "IQ4_NL_IQ4_NL"},
        {QuantType::IQ4_XS, QuantType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::IQ4_XS, "IQ4_XS_IQ4_XS"},
        {QuantType::IQ4_NL, QuantType::Q8_0, GgmlType::IQ4_NL, GgmlType::Q8_0, "IQ4_NL_Q8_0"},
    };

    for (const auto& c : combos) {
        CAPTURE(c.label);
        TempFile tmp{std::filesystem::temp_directory_path() /
                     (std::string("m1infer_synth_fp32_split_") + c.label + ".gguf")};
        write_synthetic_quant_gemma4moe_gguf(tmp.path, c);

        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        REQUIRE(pack.find_expert(0, 0) != nullptr);
        const auto cfg = Gemma4Config::from_weight_pack(pack);
        const std::uint64_t slot_bytes = 262144ULL;
        const std::vector<std::int32_t> prompt = {11, 22, 33, 44};
        const std::vector<std::int32_t> decode_toks = {55, 66, 77, 88, 99, 111};
        const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());

        // Reference: large cache so every expert is resident (warm-hit collapse)
        // and verify_batch(M=1).
        std::vector<std::vector<float>> ref_logits(decode_toks.size());
        std::vector<std::vector<float>> ver_logits(decode_toks.size());
        {
            MemoryLedger ledger(13.5);
            ExpertStreamedLoadOptions lopts;
            lopts.expert_cache_capacity_bytes_override = 64ULL * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            Gemma4MoeRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 16;
            ropts.pipeline_expert_io = true;
            auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
            auto st = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, st, 0);
            for (std::uint32_t i = 0; i < decode_toks.size(); ++i) {
                (void)runner->decode_step(decode_toks[i], start_pos + i, st, 4);
                const float* lp = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
                ref_logits[i].assign(lp, lp + cfg.vocab_size);
            }
            auto st_v = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, st_v, 0);
            for (std::uint32_t i = 0; i < decode_toks.size(); ++i) {
                const std::int32_t tok = decode_toks[i];
                (void)runner->verify_batch(std::span<const std::int32_t>(&tok, 1), st_v,
                                           start_pos + i);
                const auto row = runner->verify_logits_row(0);
                ver_logits[i].assign(row.begin(), row.end());
            }
            runner.reset();
            pool.unload();
            CHECK(ledger.reserved_bytes() == 0u);
        }

        // Split-wave: small cache (12 slots across 6*8=48 experts) so decode_step
        // continually splits Wave 1 (cached) + Wave 2 (missed) through decode_fp32_split.
        {
            MemoryLedger ledger(13.5);
            ExpertStreamedLoadOptions lopts;
            lopts.expert_cache_capacity_bytes_override = 12ULL * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            Gemma4MoeRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 16;
            ropts.pipeline_expert_io = true;
            auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);
            auto st = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, st, 0);
            for (std::uint32_t i = 0; i < decode_toks.size(); ++i) {
                CAPTURE(i);
                (void)runner->decode_step(decode_toks[i], start_pos + i, st, 4);
                const float* lp = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
                std::size_t diffs_ref = 0;
                std::size_t diffs_ver = 0;
                float max_d_ref = 0.0f;
                float max_d_ver = 0.0f;
                for (std::uint32_t v = 0; v < cfg.vocab_size; ++v) {
                    if (std::memcmp(&lp[v], &ref_logits[i][v], sizeof(float)) != 0) {
                        ++diffs_ref;
                        max_d_ref = std::max(max_d_ref, std::fabs(lp[v] - ref_logits[i][v]));
                    }
                    if (std::memcmp(&lp[v], &ver_logits[i][v], sizeof(float)) != 0) {
                        ++diffs_ver;
                        max_d_ver = std::max(max_d_ver, std::fabs(lp[v] - ver_logits[i][v]));
                    }
                }
                CHECK_MESSAGE(diffs_ref == 0, "vs all-cached diffs=" << diffs_ref
                                              << " max_d=" << max_d_ref);
                CHECK_MESSAGE(diffs_ver == 0, "vs verify_batch(M=1) diffs=" << diffs_ver
                                              << " max_d=" << max_d_ver);
            }
            runner.reset();
            pool.unload();
            CHECK(ledger.reserved_bytes() == 0u);
        }
    }
}

TEST_CASE("Gemma4MoeRunner SoA repack parity for M=1 decode and small-M verify_batch (#438)") {
    using m1infer::metal::QuantType;
    const std::vector<QuantComboSpec> combos = {
        {QuantType::IQ3_S, QuantType::IQ4_NL, GgmlType::IQ3_S, GgmlType::IQ4_NL, "IQ3_S_IQ4_NL"},
        {QuantType::IQ4_NL, QuantType::IQ4_NL, GgmlType::IQ4_NL, GgmlType::IQ4_NL, "IQ4_NL_IQ4_NL"},
        {QuantType::IQ4_XS, QuantType::IQ4_XS, GgmlType::IQ4_XS, GgmlType::IQ4_XS, "IQ4_XS_IQ4_XS"},
    };
    const std::uint64_t slot_bytes = 262144ULL;
    const std::vector<std::int32_t> prompt = {11, 22, 33, 44};
    const std::vector<std::int32_t> decode_toks = {55, 66, 77, 88};
    const std::vector<std::int32_t> verify_toks = {55, 66, 77, 88};
    const std::uint32_t start_pos = static_cast<std::uint32_t>(prompt.size());

    auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
    };
    auto argmax = [](const std::vector<float>& v) {
        return std::max_element(v.begin(), v.end()) - v.begin();
    };

    for (const auto& c : combos) {
        CAPTURE(c.label);
        TempFile tmp{std::filesystem::temp_directory_path() /
                     (std::string("m1infer_synth_soa_parity_438_") + c.label + ".gguf")};
        write_synthetic_quant_gemma4moe_gguf(tmp.path, c);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);
        const auto cfg = Gemma4Config::from_weight_pack(pack);

        auto run_case = [&](bool soa_enabled,
                            std::uint64_t cache_slots,
                            std::vector<std::vector<float>>& decode_out,
                            std::vector<std::vector<float>>& verify_out) {
            MemoryLedger ledger(13.5);
            ExpertStreamedLoadOptions lopts;
            lopts.enable_soa_repack = soa_enabled;
            lopts.expert_cache_capacity_bytes_override = cache_slots * slot_bytes;
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            REQUIRE(pool.soa_repack_enabled() == soa_enabled);
            Gemma4MoeRunnerOptions ropts;
            ropts.no_shader_cache = true;
            ropts.max_chunk_tokens = 16;
            ropts.pipeline_expert_io = true;
            auto runner = std::make_unique<Gemma4MoeRunner>(pool, cfg, &ledger, ropts);

            auto st_d = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, st_d, 0);
            decode_out.resize(decode_toks.size());
            for (std::uint32_t i = 0; i < decode_toks.size(); ++i) {
                (void)runner->decode_step(decode_toks[i], start_pos + i, st_d, 4);
                const float* lp = Gemma4MoeRunnerTestAccess::logits_ptr(*runner);
                decode_out[i].assign(lp, lp + cfg.vocab_size);
            }

            auto st_v = runner->create_prefix_state(256, m1infer::metal::KvQuantType::F16);
            runner->prefill(prompt, st_v, 0);
            (void)runner->verify_batch(verify_toks, st_v, start_pos);
            verify_out.resize(verify_toks.size());
            for (std::uint32_t r = 0; r < verify_toks.size(); ++r) {
                const auto row = runner->verify_logits_row(r);
                verify_out[r].assign(row.begin(), row.end());
            }

            CHECK(pool.expert_cache().stats().inserts > 0);
            runner.reset();
            pool.unload();
            CHECK(ledger.reserved_bytes() == 0u);
        };

        // Small cache forces continual eviction + miss-wave admission (repack
        // on submit_expert_loads) during both M=1 decode and M=4 verify_batch.
        for (const std::uint64_t cache_slots : {64ULL, 12ULL}) {
            CAPTURE(cache_slots);
            std::vector<std::vector<float>> aos_d, soa_d, aos_v, soa_v;
            run_case(/*soa_enabled=*/false, cache_slots, aos_d, aos_v);
            run_case(/*soa_enabled=*/true, cache_slots, soa_d, soa_v);
            for (std::size_t i = 0; i < decode_toks.size(); ++i) {
                CAPTURE(i);
                CHECK(cosine(soa_d[i], aos_d[i]) >= 0.9999);
                CHECK(argmax(soa_d[i]) == argmax(aos_d[i]));
            }
            for (std::size_t r = 0; r < verify_toks.size(); ++r) {
                CAPTURE(r);
                CHECK(cosine(soa_v[r], aos_v[r]) >= 0.9999);
                CHECK(argmax(soa_v[r]) == argmax(aos_v[r]));
            }
        }
    }
}
