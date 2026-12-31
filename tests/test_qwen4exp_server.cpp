#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/metrics.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/weights/gguf.hpp>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace m1infer::weights;

// Metal-compatible geometry: PagedAttention needs a real d_head (multiple of
// 32) with a reduced d_model so the Tier-1 server test stays fast.
constexpr std::uint32_t kD = 64;
constexpr std::uint32_t kHc = 4;
constexpr std::uint32_t kLowRank = 8;
constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kVHeads = 4;
constexpr std::uint32_t kHeadDim = 32;
constexpr std::uint32_t kInner = kVHeads * kHeadDim;               // 128
constexpr std::uint32_t kQkv = (2 * 2 + kVHeads) * kHeadDim;        // 256
constexpr std::uint32_t kExperts = 4;
constexpr std::uint32_t kExpertFF = 64;
constexpr std::uint32_t kSharedFF = 64;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kPleHeads = 4;
constexpr std::uint32_t kPleEmbd = 8;
constexpr std::uint32_t kPleDim = kPleHeads * kPleEmbd; // 32
constexpr std::uint32_t kVocab = 256;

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
    void write_kv_string_array(std::string_view key, const std::vector<std::string>& vals) {
        ++kv_count;
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_u64(vals.size());
        for (const auto& v : vals) write_str(v);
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

struct TempFile {
    std::filesystem::path path;
    TempFile() = default;
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    TempFile(TempFile&& other) noexcept : path(std::move(other.path)) {
        other.path.clear();
    }
    TempFile& operator=(TempFile&& other) noexcept {
        if (this != &other) {
            path = std::move(other.path);
            other.path.clear();
        }
        return *this;
    }
    ~TempFile() {
        if (path.empty()) return;
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct SynTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::vector<std::uint8_t> data;
};

float synth_value(std::uint64_t idx, float scale) {
    std::uint32_t h = static_cast<std::uint32_t>(idx * 2654435761u + 0x9e3779b9u);
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return (static_cast<float>(h % 2001u) / 1000.0f - 1.0f) * scale;
}

SynTensor make_tensor(std::string name, std::vector<std::uint64_t> dims, float scale = 0.2f) {
    SynTensor t;
    t.name = std::move(name);
    t.dims = std::move(dims);
    std::uint64_t elems = 1;
    for (auto d : t.dims) elems *= d;
    t.data.resize(elems * sizeof(float));
    auto* p = reinterpret_cast<float*>(t.data.data());
    for (std::uint64_t i = 0; i < elems; ++i) p[i] = synth_value(i, scale);
    return t;
}

// gpt2 byte alphabet for the tokenizer metadata (all 256 bytes as tokens).
std::string gpt2_byte_to_utf8(std::uint8_t b) {
    std::uint32_t cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
        std::uint32_t offset = 0;
        for (int i = 0; i < b; ++i) {
            if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))) {
                ++offset;
            }
        }
        cp = 256 + offset;
    }
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::vector<std::string> byte_tokens() {
    std::vector<std::string> tokens;
    for (int b = 0; b < 256; ++b) tokens.push_back(gpt2_byte_to_utf8(static_cast<std::uint8_t>(b)));
    return tokens;
}

// Layer 0 is SSM + PLE, layer 1 is full attention.
std::vector<SynTensor> make_forward_model() {
    std::vector<SynTensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims) {
        ts.push_back(make_tensor(std::move(name), std::move(dims), 0.15f));
    };
    const std::uint32_t H = kHc * kD;
    add("token_embd.weight", {kD, kVocab});
    add("output.weight", {kD, kVocab});
    add("output_hc_norm.weight", {H});
    add("output_hc_down.weight", {H, kLowRank});
    add("output_hc_up.weight", {kLowRank, H});
    add("per_layer_token_embd.weight", {kPleEmbd, 80});

    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* tag : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + tag + "_";
            add(h + "norm.weight", {H});
            add(h + "down_inject.weight", {H, kLowRank + kHc});
            add(h + "up.weight", {kLowRank, H});
        }
        add(p + "ffn_gate_inp.weight", {kD, kExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kD});
        add(p + "ffn_gate_exps.weight", {kD, kExpertFF, kExperts});
        add(p + "ffn_up_exps.weight", {kD, kExpertFF, kExperts});
        add(p + "ffn_down_exps.weight", {kExpertFF, kD, kExperts});
        add(p + "ffn_gate_shexp.weight", {kD, kSharedFF});
        add(p + "ffn_up_shexp.weight", {kD, kSharedFF});
        add(p + "ffn_down_shexp.weight", {kSharedFF, kD});

        if (l == 0) {
            add(p + "attn_qkv_gate.weight", {kD, kQkv + kInner});
            add(p + "ssm_a", {kVHeads});
            add(p + "ssm_beta_alpha.weight", {kD, 2 * kVHeads});
            add(p + "ssm_conv1d.weight", {4, kQkv});
            add(p + "ssm_dt.bias", {kVHeads});
            add(p + "ssm_norm.weight", {kHeadDim});
            add(p + "ssm_out.weight", {kInner, kD});
            add(p + "ple_key.weight", {kPleDim, H});
            add(p + "ple_value.weight", {kPleDim, kD});
            add(p + "ple_conv1d.weight", {4, H});
            add(p + "ple_norm_query.weight", {H});
            add(p + "ple_norm_key.weight", {H});
            add(p + "ple_norm_conv.weight", {H});
        } else {
            add(p + "attn_q.weight", {kD, 2 * kHeads * kHeadDim});
            add(p + "attn_k.weight", {kD, 2 * kHeadDim});
            add(p + "attn_v.weight", {kD, 2 * kHeadDim});
            add(p + "attn_output.weight", {kHeads * kHeadDim, kD});
            add(p + "attn_q_norm.weight", {kHeadDim});
            add(p + "attn_k_norm.weight", {kHeadDim});
            add(p + "indexer.q_proj.weight", {kD, 2 * 8});
            add(p + "indexer.k_proj.weight", {kD, 8});
            add(p + "indexer.q_norm.weight", {8});
            add(p + "indexer.k_norm.weight", {8});
        }
    }
    return ts;
}

void write_forward_metadata(GgufBuilder& b) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", kLayers);
    b.write_kv_u32("qwen4exp.embedding_length", kD);
    b.write_kv_u32("qwen4exp.attention.head_count", kHeads);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.write_kv_u32("qwen4exp.attention.key_length", kHeadDim);
    b.write_kv_u32("qwen4exp.full_attention_interval", 2);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.context_length", 1024);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", kHeadDim);
    b.write_kv_u32("qwen4exp.ssm.group_count", 2);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    b.write_kv_u32("qwen4exp.ssm.inner_size", kInner);
    b.write_kv_u32("qwen4exp.expert_count", kExperts);
    b.write_kv_u32("qwen4exp.expert_used_count", 2);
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
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", kPleEmbd);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 0);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 2);
    b.write_kv_i32_array("qwen4exp.ple.layers", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 0});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 4});

    // Tokenizer metadata: the shared byte-BPE vocabulary with the qwen4
    // pre-tokenizer, so dispatch exercises the real tokenizer path.
    b.write_kv_string("tokenizer.ggml.model", "gpt2");
    b.write_kv_string("tokenizer.ggml.pre", "qwen4");
    b.write_kv_string_array("tokenizer.ggml.tokens", byte_tokens());
    b.write_kv_string_array("tokenizer.ggml.merges", {});
    b.write_kv_string("tokenizer.chat_template",
                      "<|im_start|>user\n{{ m.content }}<|im_end|>\n"
                      "<|im_start|>assistant\n");
}

TempFile write_model(const std::string& stem) {
    const auto tensors = make_forward_model();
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

    TempFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    std::ofstream file(out.path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(b.buf.data()),
               static_cast<std::streamsize>(b.buf.size()));
    return out;
}

m1infer::server::ModelEntry make_entry(const std::filesystem::path& path) {
    m1infer::server::ModelEntry entry;
    entry.id = "qwen4exp-test";
    entry.path = path;
    return entry;
}

} // namespace

TEST_CASE("server dispatches qwen4exp through the family traits boundary") {
    auto file = write_model("m1infer_qwen4exp_srv_dispatch");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);

    CHECK(engine->architecture(entry) == "qwen4exp");
    CHECK(engine->chat_template(entry).find("<|im_start|>") != std::string::npos);
    CHECK(engine->max_context_tokens(entry) > 0);
    CHECK(engine->tokenize_prompt(entry, "hello") ==
          std::vector<std::int32_t>{104, 101, 108, 108, 111});
    CHECK(engine->prompt_token_count(entry, "hello") == 5);
    // Unloaded until the first turn / preload (ADR-0006).
    CHECK_FALSE(engine->status().loaded);
}

TEST_CASE("qwen4exp engine generates tokens through the Expert-Streamed runner") {
    auto file = write_model("m1infer_qwen4exp_srv_generate");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    std::vector<std::string> pieces;
    m1infer::server::GenerationCallbacks cbs;
    cbs.on_token = [&](std::string_view p) { pieces.emplace_back(p); };

    const auto r = engine->generate(entry, "hello", greedy, /*max_tokens=*/3, /*seed=*/0, cbs);
    CHECK(r.prompt_tokens == 5);
    CHECK(r.timings.predicted_n == 3);
    CHECK(pieces.size() == 3);
    for (const auto& p : pieces) CHECK(!p.empty());
    CHECK(engine->status().loaded);
    CHECK(engine->status().residency_mode == "Expert-Streamed");
    engine->unload();
    CHECK_FALSE(engine->status().loaded);
}

TEST_CASE("qwen4exp engine owns the bounded PLE cache and unload releases it") {
    auto file = write_model("m1infer_qwen4exp_srv_ple_cache");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);
    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;
    // With adaptive Mode-A (#360), the synthetic 4-expert/top-2 prompt streams
    // through the Prefill Staging Ring without admitting to the Expert Cache;
    // generate 2 tokens so the M=1 decode step runs Mode-B and admits experts.
    (void)engine->generate(entry, "hello", greedy, /*max_tokens=*/2, /*seed=*/0, cbs);

    const auto loaded = engine->status();
    REQUIRE(loaded.loaded);
    CHECK(loaded.has_ple_cache);
    // The served KV is Q8_0, and the sparse indexer now supports inline Q8_0
    // dequantization on the gather-attention kernel.
    CHECK(loaded.has_sparse_indexer);
    CHECK(loaded.sparse_indexer_enabled);
    CHECK(loaded.sparse_indexer_reason.empty());
    CHECK(loaded.ple_cache.capacity_bytes > 0);
    // The gather ran through the cache, so blocks were admitted and the ledger
    // accounts exactly that residency.
    CHECK(loaded.ple_cache.resident_bytes > 0);
    CHECK(loaded.ple_cache.hits + loaded.ple_cache.misses > 0);
    // The Caches partition holds the PLE cache and the Expert Cache slots the
    // routed experts were admitted into.
    CHECK(loaded.ledger_caches_bytes >= loaded.ple_cache.resident_bytes);
    CHECK(loaded.ledger_caches_bytes > loaded.ple_cache.resident_bytes);
    CHECK(loaded.ledger_reserved_bytes ==
          loaded.ledger_weights_bytes + loaded.ledger_caches_bytes +
              loaded.ledger_scratch_bytes + loaded.ledger_prefix_state_bytes);
    CHECK(loaded.ledger_prefix_state_bytes > 0);

    engine->unload();
    CHECK_FALSE(engine->status().loaded);
    CHECK_FALSE(engine->status().has_ple_cache);
    CHECK(engine->resident_model_bytes() == 0);
}

TEST_CASE("qwen4exp engine persists ShaderRuntime and tokenizer metadata across unload") {
    auto file = write_model("m1infer_qwen4exp_srv_persist");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;

    const auto r1 = engine->generate(entry, "hello", greedy, /*max_tokens=*/2, /*seed=*/0, cbs);
    REQUIRE(r1.timings.predicted_n == 2);
    const auto st1 = engine->status();
    REQUIRE(st1.loaded);
    CHECK(st1.ledger_reserved_bytes > 0);
    CHECK(st1.shader_library_compiles == 1);
    CHECK(st1.shader_pipeline_compiles > 0);
    CHECK(st1.tokenizer_parses == 1);

    engine->unload();
    const auto st_unloaded = engine->status();
    CHECK_FALSE(st_unloaded.loaded);
    CHECK(st_unloaded.ledger_reserved_bytes == 0);
    CHECK(st_unloaded.ledger_weights_bytes == 0);
    CHECK(st_unloaded.ledger_caches_bytes == 0);
    CHECK(st_unloaded.ledger_scratch_bytes == 0);
    CHECK(st_unloaded.ledger_prefix_state_bytes == 0);
    CHECK(engine->resident_model_bytes() == 0);

    // Reloading the same model must reuse the compiled MTLLibrary, PSO cache,
    // and parsed tokenizer metadata without recompiling or re-parsing.
    const auto r2 = engine->generate(entry, "hello", greedy, /*max_tokens=*/2, /*seed=*/0, cbs);
    REQUIRE(r2.timings.predicted_n == 2);
    const auto st2 = engine->status();
    REQUIRE(st2.loaded);
    CHECK(st2.ledger_reserved_bytes > 0);
    CHECK(st2.shader_library_compiles == st1.shader_library_compiles);
    CHECK(st2.shader_pipeline_compiles == st1.shader_pipeline_compiles);
    CHECK(st2.tokenizer_parses == st1.tokenizer_parses);

    // Unloading again still releases 100% of ledger-tracked memory.
    engine->unload();
    CHECK_FALSE(engine->status().loaded);
    CHECK(engine->status().ledger_reserved_bytes == 0);
    CHECK(engine->resident_model_bytes() == 0);
}

TEST_CASE("qwen4exp engine owns a Prefix State pool and releases it on unload") {
    auto file = write_model("m1infer_qwen4exp_srv_prefix");
    const auto entry = make_entry(file.path);
    const auto store_dir = std::filesystem::temp_directory_path() /
                           ("m1infer_qwen4exp_srv_prefix_store_" +
                            std::to_string(::getpid()));

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    cfg.prefix_store_dir = store_dir;
    auto engine = m1infer::server::make_unified_engine(cfg);
    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;
    (void)engine->generate(entry, "hello", greedy, /*max_tokens=*/1, /*seed=*/0, cbs);

    const auto loaded = engine->status();
    REQUIRE(loaded.loaded);
    // The pool reserves Prefix State and the warm prefill populated it.
    CHECK(loaded.ledger_prefix_state_bytes > 0);
    CHECK(engine->resident_model_bytes() >= loaded.ledger_prefix_state_bytes);

    // Both hooks operate on the qwen4exp pool (a short prompt has nothing
    // store-eligible, so flush can legitimately be 0, but shed clears it).
    (void)engine->flush_prefix_state_on_shutdown();
    (void)engine->shed_cold_prefix_state();

    engine->unload();
    CHECK_FALSE(engine->status().loaded);
    CHECK(engine->status().ledger_prefix_state_bytes == 0);
    CHECK(engine->resident_model_bytes() == 0);
    std::error_code ec;
    std::filesystem::remove_all(store_dir, ec);
}

TEST_CASE("qwen4exp prefill honors the chunk step-down and aborts between chunks") {
    auto file = write_model("m1infer_qwen4exp_srv_chunks");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);
    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;

    std::vector<std::string> one_chunk;
    m1infer::server::GenerationCallbacks cbs1;
    cbs1.on_token = [&](std::string_view p) { one_chunk.emplace_back(p); };
    (void)engine->generate(entry, "hello", greedy, /*max_tokens=*/3, /*seed=*/0, cbs1);

    // 1-token chunks: the same greedy output as one 2048-token chunk.
    engine->set_prefill_chunk_tokens(1);
    CHECK(engine->prefill_chunk_tokens() == 1);
    std::vector<std::string> stepped;
    m1infer::server::GenerationCallbacks cbs2;
    cbs2.on_token = [&](std::string_view p) { stepped.emplace_back(p); };
    (void)engine->generate(entry, "hello", greedy, /*max_tokens=*/3, /*seed=*/0, cbs2);
    CHECK(stepped == one_chunk);

    // Abort is observed during prefill, before any token is produced.
    m1infer::server::GenerationCallbacks cbs3;
    cbs3.should_abort = [] { return true; };
    const auto aborted =
        engine->generate(entry, "hello", greedy, /*max_tokens=*/3, /*seed=*/0, cbs3);
    CHECK(aborted.stop == m1infer::server::StopKind::Aborted);
    CHECK(aborted.timings.predicted_n == 0);

    engine->set_prefill_chunk_tokens(2048);
}

TEST_CASE("qwen4exp follows the memory-pressure ladder to 503") {
    auto file = write_model("m1infer_qwen4exp_srv_pressure");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);
    m1infer::core::ModelCoordinator coord(engine.get());
    coord.preload(entry);
    // ADR-0011: Expert-Streamed qwen4exp defaults to 4,096-token chunks.
    CHECK(engine->prefill_chunk_tokens() == 4096);

    // Rung 1 sheds cold Prefix State, rung 2 trims the PLE cache, rungs 3-5
    // step the prefill chunk down (4096 -> 2048 -> 1024 -> 512), and rung 6
    // rejects new turns.
    coord.handle_memory_pressure(m1infer::core::MemoryPressureLevel::Critical);
    CHECK(engine->prefill_chunk_tokens() == 512);
    CHECK(coord.pressure_rung() == 6);
    CHECK_FALSE(coord.accepting_turns());
    CHECK(coord.reject_reason() ==
          m1infer::core::ModelCoordinator::RejectReason::MemoryPressure);

    // Relief restores the Expert-Streamed default chunk and accepts turns again.
    coord.handle_memory_pressure(m1infer::core::MemoryPressureLevel::Normal);
    CHECK(engine->prefill_chunk_tokens() == 4096);
    CHECK(coord.accepting_turns());
    CHECK(coord.pressure_rung() == 0);
}

TEST_CASE("qwen4exp reasoning-budget cut injects the close tag into the decode state") {
    auto file = write_model("m1infer_qwen4exp_srv_budget");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    // Keep the Expert Cache buffer bounded for the tiny synthetic model.
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);
    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;

    constexpr int kBudget = 1;
    constexpr std::uint32_t kTotal = 3;
    std::vector<std::string> run1;
    int seen = 0;
    bool pending = false;
    m1infer::server::GenerationCallbacks cbs1;
    cbs1.on_token = [&](std::string_view p) {
        run1.emplace_back(p);
        if (++seen == kBudget) pending = true;
    };
    cbs1.should_inject_reasoning_close = [&]() {
        if (!pending) return false;
        pending = false;
        return true;
    };
    const auto r1 = engine->generate(entry, "hello", greedy, kTotal, 0, cbs1);
    REQUIRE(r1.timings.predicted_n == static_cast<std::int64_t>(kTotal));
    REQUIRE(run1.size() == kTotal);

    // Reference: prompt + first budget tokens + the family close tag, then
    // generate the remaining tokens with no injection.
    std::string ref_prompt = "hello";
    for (int i = 0; i < kBudget; ++i) ref_prompt += run1[static_cast<std::size_t>(i)];
    ref_prompt += "</think>";
    std::vector<std::string> run2;
    m1infer::server::GenerationCallbacks cbs2;
    cbs2.on_token = [&](std::string_view p) { run2.emplace_back(p); };
    const auto r2 = engine->generate(entry, ref_prompt, greedy, kTotal - kBudget, 0, cbs2);
    REQUIRE(r2.timings.predicted_n == static_cast<std::int64_t>(kTotal - kBudget));
    REQUIRE(run2.size() == kTotal - kBudget);
    for (std::uint32_t i = 0; i < kTotal - kBudget; ++i) {
        CHECK(run1[static_cast<std::size_t>(kBudget) + i] == run2[i]);
    }
}

TEST_CASE("qwen4exp server accepts opt-in --moe-top-k / --moe-top-p and enforces mutual exclusion (#355)") {
    auto file = write_model("m1infer_qwen4exp_srv_moe_topk");
    const auto entry = make_entry(file.path);

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;

    // Mutual exclusion is rejected loudly.
    {
        m1infer::server::RealEngineConfig cfg;
        cfg.no_shader_cache = true;
        cfg.max_memory_gib = 3.0;
        cfg.moe_topk.top_k = 1;
        cfg.moe_topk.top_p = 0.5f;
        auto engine = m1infer::server::make_unified_engine(cfg);
        CHECK_THROWS_AS(engine->generate(entry, "hello", greedy, /*max_tokens=*/1, 0, cbs),
                        std::invalid_argument);
    }

    // Opt-in --moe-top-k is accepted on Qwen4-35B-A3B.
    {
        m1infer::server::RealEngineConfig cfg;
        cfg.no_shader_cache = true;
        cfg.max_memory_gib = 3.0;
        cfg.moe_topk.top_k = 1;
        auto engine = m1infer::server::make_unified_engine(cfg);
        const auto r = engine->generate(entry, "hello", greedy, /*max_tokens=*/2, 0, cbs);
        CHECK(r.timings.predicted_n == 2);
        engine->unload();
    }

    // Opt-in --moe-top-p is accepted on Qwen4-35B-A3B.
    {
        m1infer::server::RealEngineConfig cfg;
        cfg.no_shader_cache = true;
        cfg.max_memory_gib = 3.0;
        cfg.moe_topk.top_p = 0.8f;
        auto engine = m1infer::server::make_unified_engine(cfg);
        const auto r = engine->generate(entry, "hello", greedy, /*max_tokens=*/2, 0, cbs);
        CHECK(r.timings.predicted_n == 2);
        engine->unload();
    }
}

TEST_CASE("qwen4exp reuses Prefix State on OpenCode-shaped multi-turn requests with interleaved title turn (#377)") {
    auto file = write_model("m1infer_qwen4exp_srv_opencode_prefix");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig cfg;
    cfg.no_shader_cache = true;
    cfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(cfg);

    m1infer::server::ResolvedSampling greedy;
    greedy.temperature = 0.0f;
    m1infer::server::GenerationCallbacks cbs;

    // Shape matches live-captured OpenCode traffic:
    // 1. Main turn 1: system+tools+user (cold).
    const std::string main_prefix =
        "<|im_start|>system\nYou are an AI agent running in OpenCode.\n"
        "# Tools\nread(path)\n<|im_end|>\n"
        "<|im_start|>user\nRead expert_streamed.hpp and report kModeBMaxTokens.<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const auto r1 = engine->generate(entry, main_prefix, greedy, /*max_tokens=*/2, 0, cbs);
    CHECK(r1.timings.cache_n == 0);
    CHECK(r1.timings.prompt_n == static_cast<std::int64_t>(r1.prompt_tokens));

    // 2. Interleaved OpenCode title-generation request (tools=0, disjoint system prompt).
    const std::string title_prompt =
        "<|im_start|>system\nYou name conversations so the user can find them later.<|im_end|>\n"
        "<|im_start|>user\nHere is the first message of the conversation.<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const auto rt = engine->generate(entry, title_prompt, greedy, /*max_tokens=*/2, 0, cbs);
    CHECK(rt.timings.cache_n == 0);

    // 3. Main turn 2: identical system+tools+user prefix, followed by assistant
    //    reasoning/tool_call + tool result. Must run as a Warm Prefix Turn.
    const std::string turn2_prompt =
        main_prefix +
        "checking file</think><tool_call>read(path=expert_streamed.hpp)</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>constexpr uint32_t kModeBMaxTokens = 64;</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const auto r2 = engine->generate(entry, turn2_prompt, greedy, /*max_tokens=*/2, 0, cbs);
    CHECK(r2.timings.cache_n > 0);
    CHECK(r2.timings.prompt_n < static_cast<std::int64_t>(r2.prompt_tokens));
    CHECK(r2.timings.cache_n + r2.timings.prompt_n ==
          static_cast<std::int64_t>(r2.prompt_tokens));

    // Clean unload leaves zero leaked Memory Ledger bytes.
    engine->unload();
    const auto st = engine->status();
    CHECK(st.ledger_weights_bytes == 0);
    CHECK(st.ledger_caches_bytes == 0);
    CHECK(st.ledger_scratch_bytes == 0);
    CHECK(st.ledger_prefix_state_bytes == 0);
}

TEST_CASE("GET /metrics reports cold + warm prefill/decode telemetry and prom format (#378)") {
    auto file = write_model("m1infer_qwen4exp_srv_metrics");
    const auto entry = make_entry(file.path);

    m1infer::server::RealEngineConfig ecfg;
    ecfg.no_shader_cache = true;
    ecfg.max_memory_gib = 3.0;
    auto engine = m1infer::server::make_unified_engine(ecfg);

    m1infer::server::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.registry.add_entry(entry);

    m1infer::server::HttpServer server(std::move(scfg), std::move(engine));
    REQUIRE(server.start());
    httplib::Client cli("127.0.0.1", server.actual_port());
    cli.set_read_timeout(30);

    // Baseline /metrics before any request.
    auto r0 = cli.Get("/metrics");
    REQUIRE(r0 != nullptr);
    CHECK(r0->status == 200);
    const auto m0 = nlohmann::json::parse(r0->body);
    CHECK(m0["requests_total"] == 0);
    CHECK(m0["requests_completed"] == 0);
    CHECK(m0["in_flight_phase"] == "idle");
    CHECK(m0["cache_reuse_ratio"] == 0.0);
    CHECK(m0.contains("memory_pressure"));
    CHECK(m0["memory_pressure"].contains("rung"));
    CHECK(m0["memory_pressure"].contains("swap_delta_bytes"));

    const std::string prompt_cold =
        "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
        "<|im_start|>user\nFirst turn question.<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const std::string body_cold = nlohmann::json{
        {"model", entry.id},
        {"prompt", prompt_cold},
        {"max_tokens", 2},
        {"temperature", 0.0},
    }.dump();
    auto rc1 = cli.Post("/v1/completions", body_cold, "application/json");
    REQUIRE(rc1 != nullptr);
    REQUIRE(rc1->status == 200);

    const std::string prompt_warm =
        prompt_cold + "ok</think>hi<|im_end|>\n"
        "<|im_start|>user\nSecond turn follow-up.<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    const std::string body_warm = nlohmann::json{
        {"model", entry.id},
        {"prompt", prompt_warm},
        {"max_tokens", 2},
        {"temperature", 0.0},
    }.dump();
    auto rc2 = cli.Post("/v1/completions", body_warm, "application/json");
    REQUIRE(rc2 != nullptr);
    REQUIRE(rc2->status == 200);

    auto r1 = cli.Get("/metrics");
    REQUIRE(r1 != nullptr);
    REQUIRE(r1->status == 200);
    const auto m1 = nlohmann::json::parse(r1->body);

    CHECK(m1["requests_total"] == 2);
    CHECK(m1["requests_completed"] == 2);
    CHECK(m1["requests_errored"] == 0);
    CHECK(m1["requests_cancelled_total"] == 0);
    CHECK(m1["in_flight_phase"] == "idle");
    CHECK(m1["prompt_tokens_total"].get<std::uint64_t>() > 0);
    CHECK(m1["cached_tokens_total"].get<std::uint64_t>() > 0);
    CHECK(m1["completion_tokens_total"].get<std::uint64_t>() == 4);

    const double expected_ratio =
        static_cast<double>(m1["cached_tokens_total"].get<std::uint64_t>()) /
        static_cast<double>(m1["prompt_tokens_total"].get<std::uint64_t>());
    CHECK(m1["cache_reuse_ratio"].get<double>() == doctest::Approx(expected_ratio).epsilon(1e-3));

    CHECK(m1["prefix_cache_misses_total"] == 1);
    CHECK(m1["prefix_cache_hits_total"] == 1);
    CHECK(m1["last_cached_tokens"].get<std::uint64_t>() > 0);
    CHECK(m1["last_prompt_ms"].get<double>() > 0.0);
    CHECK(m1["last_prefill_tps"].get<double>() > 0.0);
    CHECK(m1["last_decode_tokens"] == 2);
    CHECK(m1["last_ttft_ms"].get<double>() > 0.0);

    CHECK(m1["sparse_indexer"]["enabled"] == true);
    CHECK(m1["sparse_indexer_active_turns"] == 2);
    CHECK(m1["last_kv_len"].get<std::uint64_t>() > 0);
    CHECK(m1["max_kv_len"].get<std::uint64_t>() >= m1["last_kv_len"].get<std::uint64_t>());

    CHECK(m1["prefill_tps"]["cold"]["<256"]["count"] == 1);
    CHECK(m1["prefill_tps"]["warm"]["<256"]["count"] == 1);
    CHECK(m1["prefill_tps_by_kv_len"]["le_8192"]["count"] == 2);
    CHECK(m1["ttft_ms"]["samples"] == 2);
    CHECK(m1["ttft_ms"]["p50"].get<double>() > 0.0);

    auto rp = cli.Get("/metrics?format=prom");
    REQUIRE(rp != nullptr);
    CHECK(rp->status == 200);
    CHECK(rp->body.find("m1infer_requests_total 2") != std::string::npos);
    CHECK(rp->body.find("m1infer_prefix_cache_hits_total 1") != std::string::npos);
    CHECK(rp->body.find("m1infer_prefix_cache_misses_total 1") != std::string::npos);

    server.shutdown();
}

TEST_CASE("ServerMetrics tracks in-flight phases, buckets, cancellations, spec ratios, and memory peaks (#378)") {
    m1infer::server::ServerMetrics metrics;

    metrics.on_request_queued(512);
    auto s = metrics.snapshot();
    CHECK(s.requests_total == 1);
    CHECK(s.in_flight_phase == m1infer::server::RequestPhase::Queued);
    CHECK(s.in_flight_prompt_tokens == 512);
    CHECK(s.in_flight_elapsed_ms >= 0.0);

    metrics.set_phase(m1infer::server::RequestPhase::PrefixRestore, 256);
    s = metrics.snapshot();
    CHECK(s.in_flight_phase == m1infer::server::RequestPhase::PrefixRestore);
    CHECK(s.in_flight_cached_tokens == 256);

    m1infer::server::GenerationResult r;
    r.prompt_tokens = 10000;
    r.timings.prompt_n = 5000;
    r.timings.cache_n = 5000;
    r.timings.prompt_ms = 50.0;
    r.timings.predicted_n = 10;
    r.timings.predicted_ms = 100.0;
    r.timings.kv_len = 10010;
    r.timings.prefill_attn_ms = 10.0;
    r.timings.prefill_ssm_ms = 15.0;
    r.timings.prefill_moe_ms = 20.0;
    r.timings.ple_wait_ms = 2.0;
    r.timings.sparse_gather_ms = 3.0;
    r.timings.prefix_restore_ms = 4.0;
    r.timings.sparse_indexer_active = true;
    r.timings.spec_drafted = 8;
    r.timings.spec_accepted = 6;
    r.timings.spec_steps = 2;

    metrics.record_completion(r, /*ttft_ms=*/55.0, /*errored=*/false,
                              /*cancelled=*/false, /*timed_out=*/false, /*preempted=*/false);
    metrics.record_completion(m1infer::server::GenerationResult{}, 0.0,
                              /*errored=*/false, /*cancelled=*/true,
                              /*timed_out=*/true, /*preempted=*/true);
    metrics.record_prefix_eviction(3);
    metrics.update_memory_peaks(1024, 256);
    metrics.update_memory_peaks(512, 512);

    s = metrics.snapshot();
    CHECK(s.in_flight_phase == m1infer::server::RequestPhase::Idle);
    CHECK(s.requests_completed == 1);
    CHECK(s.requests_cancelled_total == 1);
    CHECK(s.requests_timed_out_total == 1);
    CHECK(s.requests_preempted_total == 1);
    CHECK(s.prefill_warm[3].count == 1); // >4096 bucket
    CHECK(s.prefill_kv_gt_8192.count == 1);
    CHECK(s.prefill_kv_gt_8192.tps() == doctest::Approx(100000.0));
    CHECK(s.last_prefill_attn_ms == doctest::Approx(10.0));
    CHECK(s.last_prefill_ssm_ms == doctest::Approx(15.0));
    CHECK(s.last_prefill_moe_ms == doctest::Approx(20.0));
    CHECK(s.last_ple_wait_ms == doctest::Approx(2.0));
    CHECK(s.last_sparse_gather_ms == doctest::Approx(3.0));
    CHECK(s.last_prefix_restore_ms == doctest::Approx(4.0));
    CHECK(s.spec_accept_rate == doctest::Approx(0.75));
    CHECK(s.spec_mean_step_len == doctest::Approx(4.0)); // (6 + 2) / 2
    CHECK(s.prefix_evictions_total == 3);
    CHECK(s.phys_footprint_peak_bytes == 1024);
    CHECK(s.swap_peak_bytes == 512);
}
