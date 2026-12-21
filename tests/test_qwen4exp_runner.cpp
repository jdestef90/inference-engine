#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/ple_table.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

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

    void append_zero_bytes(std::size_t n) { buf.resize(buf.size() + n, 0); }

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
    explicit TempFile(std::string_view name, const std::vector<std::uint8_t>& data) {
        path = std::filesystem::temp_directory_path() / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// Writes a compact but complete qwen4exp metadata set.
GgufBuilder make_qwen4exp(std::vector<std::uint8_t> recurrent = {1, 1, 1, 0, 1},
                          std::vector<std::uint64_t> head_offsets = {0, 100, 250},
                          std::vector<std::uint64_t> head_vocab = {100, 150, 50},
                          std::uint64_t ple_rows = 0,
                          std::vector<std::uint64_t> layer_multipliers = {3, 5, 7}) {
    GgufBuilder b;
    b.write_header(ple_rows > 0 ? 2 : 1, 40);
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 5);
    b.write_kv_u32("qwen4exp.embedding_length", 8);
    b.write_kv_u32("qwen4exp.attention.head_count", 4);
    b.write_kv_u32("qwen4exp.attention.head_count_kv", 2);
    b.write_kv_u32("qwen4exp.attention.key_length", 32);
    b.write_kv_u32("qwen4exp.full_attention_interval", 4);
    b.write_kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    b.write_kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    b.write_kv_u32("qwen4exp.rope.dimension_count", 8);
    b.write_kv_i32_array("qwen4exp.rope.dimension_sections", {2, 2, 2, 2});
    b.write_kv_u32("qwen4exp.context_length", 1024);
    b.write_kv_u32("qwen4exp.ssm.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.ssm.state_size", 8);
    b.write_kv_u32("qwen4exp.ssm.group_count", 2);
    b.write_kv_u32("qwen4exp.ssm.time_step_rank", 4);
    b.write_kv_u32("qwen4exp.ssm.inner_size", 32);
    b.write_kv_u32("qwen4exp.expert_count", 4);
    b.write_kv_u32("qwen4exp.expert_used_count", 2);
    b.write_kv_u32("qwen4exp.expert_feed_forward_length", 16);
    b.write_kv_u32("qwen4exp.expert_shared_feed_forward_length", 16);
    b.write_kv_u32("qwen4exp.hyper_connection.count", 4);
    b.write_kv_u32("qwen4exp.hyper_connection.low_rank", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.head_count", 2);
    b.write_kv_u32("qwen4exp.attention.indexer.key_length", 8);
    b.write_kv_u32("qwen4exp.attention.indexer.top_k", 16);
    b.write_kv_u32("qwen4exp.ple.ngram_size", 3);
    b.write_kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.write_kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("qwen4exp.nextn_predict_layers", 1);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 99);
    b.write_kv_i32_array("qwen4exp.ple.layers", {1});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", head_offsets);
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", head_vocab);
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", layer_multipliers);
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", recurrent);
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0, 0, 4, 0});

    b.write_tensor_info("token_embd.weight", {8, 12}, GgmlType::F32, 0);
    if (ple_rows > 0) {
        b.write_tensor_info("per_layer_token_embd.weight", {8, ple_rows}, GgmlType::F32,
                            8 * 12 * 4);
    }
    b.pad_to(32);
    b.append_zero_bytes(8 * 12 * 4);
    if (ple_rows > 0) {
        b.append_zero_bytes(8 * ple_rows * 4);
    }
    return b;
}

} // namespace

TEST_CASE("Qwen4ExpConfig parses qwen4exp metadata and per-layer routing") {
    GgufBuilder b = make_qwen4exp();
    TempFile tmp("m1infer_qwen4exp_cfg.gguf", b.buf);
    const auto gguf = GgufFile::open(tmp.path);
    const auto cfg = m1infer::core::Qwen4ExpConfig::from_gguf(gguf);

    CHECK(cfg.architecture == "qwen4exp");
    CHECK(cfg.n_layers == 5);
    CHECK(cfg.d_model == 8);
    CHECK(cfg.n_q_heads == 4);
    CHECK(cfg.n_kv_heads == 2);
    CHECK(cfg.d_head == 32);
    CHECK(cfg.n_experts == 4);
    CHECK(cfg.top_k_experts == 2);
    CHECK(cfg.hyper_connection_count == 4);
    CHECK(cfg.hyper_connection_low_rank == 8);
    CHECK(cfg.indexer_top_k == 16);
    CHECK(cfg.vocab_size == 12);
    CHECK(cfg.eos_token_id == 99);
    CHECK(cfg.nextn_predict_layers == 1);
    CHECK(cfg.rope_sections == std::array<std::int32_t, 4>{2, 2, 2, 2});

    CHECK_FALSE(cfg.is_full_attention(0));
    CHECK(cfg.is_full_attention(3));
    CHECK(cfg.full_attention_count() == 1);
    CHECK(cfg.compress_ratio(3) == 4);
    CHECK(cfg.compress_ratio(0) == 0);
    CHECK(cfg.has_ple(1));
    CHECK_FALSE(cfg.has_ple(0));
    CHECK(cfg.ple_table_rows() == 300);

    const auto ssm = cfg.ssm_config();
    CHECK(ssm.n_k_heads == 2);
    CHECK(ssm.n_v_heads == 4);
    CHECK(ssm.d_head == 8);

    const std::uint64_t page_bytes = m1infer::metal::PagedAttention::kv_page_bytes(
        cfg.attn_config(m1infer::metal::KvQuantType::Q8_0));
    CHECK(cfg.kv_bytes_per_page() == 2 * page_bytes);
}

TEST_CASE("Qwen4ExpConfig rejects inconsistent per-layer metadata") {
    SUBCASE("recurrent_layers does not cover every layer") {
        GgufBuilder b = make_qwen4exp({1, 1, 1});
        TempFile tmp("m1infer_qwen4exp_bad_recurrent.gguf", b.buf);
        const auto gguf = GgufFile::open(tmp.path);
        CHECK_THROWS_AS(m1infer::core::Qwen4ExpConfig::from_gguf(gguf), std::runtime_error);
    }

    SUBCASE("PLE head ranges overlap") {
        GgufBuilder b = make_qwen4exp({1, 1, 1, 0, 1}, {0, 50}, {100, 50});
        TempFile tmp("m1infer_qwen4exp_bad_ple.gguf", b.buf);
        const auto gguf = GgufFile::open(tmp.path);
        CHECK_THROWS_AS(m1infer::core::Qwen4ExpConfig::from_gguf(gguf), std::runtime_error);
    }

    // The n-gram hash indexes layer_multipliers[j] for j < ngram_size; a short
    // array would read past its end at inference time.
    SUBCASE("PLE layer multipliers do not cover the n-gram order") {
        GgufBuilder b = make_qwen4exp({1, 1, 1, 0, 1}, {0, 100, 250}, {100, 150, 50}, 0, {3});
        TempFile tmp("m1infer_qwen4exp_bad_multipliers.gguf", b.buf);
        const auto gguf = GgufFile::open(tmp.path);
        CHECK_THROWS_AS(m1infer::core::Qwen4ExpConfig::from_gguf(gguf), std::runtime_error);
    }
}

TEST_CASE("full attention count and KV page bytes exclude the nextn MTP layer") {
    // Layer 3 and the MTP layer 4 are both marked full attention; only the
    // trunk layer is executable, so only it may reserve KV.
    GgufBuilder b = make_qwen4exp({1, 1, 1, 0, 0});
    TempFile tmp("m1infer_qwen4exp_mtp_attn.gguf", b.buf);
    const auto gguf = GgufFile::open(tmp.path);
    const auto cfg = m1infer::core::Qwen4ExpConfig::from_gguf(gguf);

    CHECK(cfg.n_layers == 5);
    CHECK(cfg.trunk_layer_count() == 4);
    CHECK(cfg.is_full_attention(3));
    CHECK(cfg.is_full_attention(4)); // mask still reports it
    CHECK(cfg.full_attention_count() == 1); // but it is not counted/reserved

    const std::uint64_t page_bytes = m1infer::metal::PagedAttention::kv_page_bytes(
        cfg.attn_config(m1infer::metal::KvQuantType::Q8_0));
    CHECK(cfg.kv_bytes_per_page() == 2 * page_bytes);
}

TEST_CASE("PLE table rows come from the tensor shape, not the head vocabulary sum") {
    GgufBuilder b = make_qwen4exp({1, 1, 1, 0, 1}, {0, 100, 250}, {100, 150, 50}, 400);
    TempFile tmp("m1infer_qwen4exp_ple_rows.gguf", b.buf);
    const auto gguf = GgufFile::open(tmp.path);
    const auto cfg = m1infer::core::Qwen4ExpConfig::from_gguf(gguf);

    CHECK(cfg.ple_table_rows() == 300); // head vocabulary sum (padded table is larger)
    CHECK(m1infer::core::ple_table_rows(cfg, gguf) == 400);

    // The weights module is the one owner of the table geometry: tensor shape,
    // row stride, owning shard, offset and type all come from one fact.
    const auto* table = gguf.find_tensor("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    const auto gguf_geometry = m1infer::weights::ple_table_geometry(gguf);
    REQUIRE(gguf_geometry.valid());
    CHECK(gguf_geometry.table_rows == 400);
    CHECK(gguf_geometry.row_bytes == table->byte_size / 400);
    CHECK(gguf_geometry.file_offset == table->file_offset);
    CHECK(gguf_geometry.path == gguf.shard_path(table->shard));
    CHECK(gguf_geometry.type == table->type);

    // The Weight Pack exposes the PLE table as its own region, and the loader
    // still resolves the row count from the extent's tensor shape.
    const auto pack_path = tmp.path.parent_path() / "m1infer_qwen4exp_ple_rows.m1pack";
    (void)pack_gguf_to_m1pack(tmp.path, pack_path);
    {
        const auto pack = WeightPack::open(pack_path);
        CHECK(pack.find_dense_tensor("per_layer_token_embd.weight") == nullptr);
        REQUIRE(pack.find_ple("per_layer_token_embd.weight") != nullptr);
        CHECK(m1infer::core::ple_table_rows(cfg, pack) == 400);
        const auto* extent = pack.find_ple("per_layer_token_embd.weight");
        const auto pack_geometry = m1infer::weights::ple_table_geometry(pack);
        REQUIRE(pack_geometry.valid());
        CHECK(pack_geometry.table_rows == 400);
        CHECK(pack_geometry.row_bytes == extent->payload_size / 400);
        CHECK(pack_geometry.file_offset == extent->file_offset);
        CHECK(pack_geometry.path == pack.shard_path(extent->shard));
        CHECK(pack_geometry.type == extent->type);
    }
    std::filesystem::remove(pack_path);

    const auto pc = m1infer::core::ple_config(cfg, 400);
    CHECK(pc.n_heads == 3);
    CHECK(pc.heads_per_ngram == 2);
    CHECK(pc.ngram_size == 3);
    CHECK(pc.embd_per_head == 8);
    CHECK(pc.n_streams == 4);
    CHECK(pc.conv_kernel == 4);
    CHECK(pc.eos_token_id == 100);
    CHECK(pc.table_rows == 400);
    CHECK(pc.n_embd() == 24);
    CHECK(pc.hc_dim() == 96);
    CHECK(pc.conv_history() == 9);

    // A table smaller than a head range is rejected.
    CHECK_THROWS_AS(m1infer::core::ple_config(cfg, 299), std::runtime_error);
    CHECK_THROWS_AS(m1infer::core::ple_config(cfg, 0), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Synthetic split-GGUF model for tensor binding and SSM-layer parity
// ---------------------------------------------------------------------------

namespace {

using m1infer::core::Qwen4ExpRunner;
using m1infer::core::Qwen4ExpWeights;
using m1infer::core::reference_ssm_layer;

constexpr std::uint32_t kSynD = 8;
constexpr std::uint32_t kSynHc = 4;
constexpr std::uint32_t kSynLowRank = 4;
constexpr std::uint32_t kSynHeads = 2;
constexpr std::uint32_t kSynVHeads = 4;
constexpr std::uint32_t kSynHeadDim = 8;
constexpr std::uint32_t kSynInner = kSynVHeads * kSynHeadDim; // 32
constexpr std::uint32_t kSynQkv = (2 * kSynHeads + kSynVHeads) * kSynHeadDim;
constexpr std::uint32_t kSynExperts = 4;
constexpr std::uint32_t kSynExpertFF = 32;
constexpr std::uint32_t kSynSharedFF = 8;
constexpr std::uint32_t kSynLayers = 2;

struct SynTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type = GgmlType::F32;
    std::vector<std::uint8_t> data;
};

float synth_value(std::uint64_t idx, float scale = 0.2f) {
    std::uint32_t h = static_cast<std::uint32_t>(idx * 2654435761u + 0x9e3779b9u);
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return (static_cast<float>(h % 2001u) / 1000.0f - 1.0f) * scale;
}

SynTensor make_tensor(std::string name, std::vector<std::uint64_t> dims, GgmlType type,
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
        m1infer::weights::compute_tensor_bytes(d, static_cast<std::uint32_t>(t.dims.size()), type);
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

// Builds a complete two-layer qwen4exp model. `mixed_expert_types` gives
// layer 0 IQ4_XS gate/up + Q4_K down and layer 1 Q8_0 gate/up + F16 down.
// `omit` names tensors to leave out for the missing-tensor test.
std::vector<SynTensor> make_synth_model(bool mixed_expert_types,
                                       const std::vector<std::string>& omit = {}) {
    std::vector<SynTensor> ts;
    auto add = [&](std::string name, std::vector<std::uint64_t> dims, GgmlType type,
                   float scale = 0.2f) {
        if (std::find(omit.begin(), omit.end(), name) != omit.end()) return;
        ts.push_back(make_tensor(std::move(name), std::move(dims), type, scale));
    };
    const auto H = kSynHc * kSynD;
    add("token_embd.weight", {kSynD, 12}, GgmlType::F32);
    add("output.weight", {kSynD, 12}, GgmlType::F32);
    add("output_hc_norm.weight", {H}, GgmlType::F32);
    add("output_hc_down.weight", {H, kSynLowRank + kSynHc}, GgmlType::F32);
    add("output_hc_up.weight", {kSynLowRank, H}, GgmlType::F32);

    for (std::uint32_t l = 0; l < kSynLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* tag : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + tag + "_";
            add(h + "norm.weight", {H}, GgmlType::F32);
            add(h + "down_inject.weight", {H, kSynLowRank + kSynHc}, GgmlType::F32);
            add(h + "up.weight", {kSynLowRank, H}, GgmlType::F32);
        }
        add(p + "ffn_gate_inp.weight", {kSynD, kSynExperts}, GgmlType::F32);
        add(p + "ffn_gate_inp_shexp.weight", {kSynD}, GgmlType::F32);
        GgmlType gate_type = GgmlType::F32;
        GgmlType down_type = GgmlType::F32;
        if (mixed_expert_types) {
            gate_type = l == 0 ? GgmlType::IQ4_XS : GgmlType::Q8_0;
            down_type = l == 0 ? GgmlType::Q4_K : GgmlType::F16;
        }
        add(p + "ffn_gate_exps.weight", {kSynD, kSynExpertFF, kSynExperts}, gate_type);
        add(p + "ffn_up_exps.weight", {kSynD, kSynExpertFF, kSynExperts}, gate_type);
        add(p + "ffn_down_exps.weight", {kSynExpertFF, kSynD, kSynExperts}, down_type);
        add(p + "ffn_gate_shexp.weight", {kSynD, kSynSharedFF}, GgmlType::F32);
        add(p + "ffn_up_shexp.weight", {kSynD, kSynSharedFF}, GgmlType::F32);
        add(p + "ffn_down_shexp.weight", {kSynSharedFF, kSynD}, GgmlType::F32);

        add(p + "attn_qkv_gate.weight", {kSynD, kSynQkv + kSynInner}, GgmlType::F32);
        add(p + "ssm_a", {kSynVHeads}, GgmlType::F32);
        add(p + "ssm_beta_alpha.weight", {kSynD, 2 * kSynVHeads}, GgmlType::F32);
        add(p + "ssm_conv1d.weight", {4, kSynQkv}, GgmlType::F32);
        add(p + "ssm_dt.bias", {kSynVHeads}, GgmlType::F32);
        add(p + "ssm_norm.weight", {kSynHeadDim}, GgmlType::F32);
        add(p + "ssm_out.weight", {kSynInner, kSynD}, GgmlType::F32);
    }
    return ts;
}

void write_qwen4exp_synth_metadata(GgufBuilder& b, std::uint64_t total_tensors) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", kSynLayers);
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
    b.write_kv_u32("qwen4exp.embedding_length_per_layer_input", 8);
    b.write_kv_u32("qwen4exp.ple.eos_token_id", 100);
    b.write_kv_u32("qwen4exp.ple.image_token_id", 101);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 99);
    b.write_kv_i32_array("qwen4exp.ple.layers", {});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {4});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers", {1, 1});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios", {0, 0});
    b.write_kv_u32("split.count", 2);
    b.write_kv_u32("split.no", 0);
    b.write_kv_u32("split.tensors.count", static_cast<std::uint32_t>(total_tensors));
}

struct SplitModelFiles {
    std::filesystem::path first;
    std::filesystem::path second;
    ~SplitModelFiles() {
        std::error_code ec;
        std::filesystem::remove(first, ec);
        std::filesystem::remove(second, ec);
    }
};

// Writes a two-shard GGUF: tensors alternate shards so every read path has to
// honor per-tensor shard ownership.
using MetaWriter = std::function<void(GgufBuilder&)>;

SplitModelFiles write_split_model(const std::string& stem, const std::vector<SynTensor>& tensors,
                                  const MetaWriter& meta_writer = {}) {
    SplitModelFiles files;
    const auto dir = std::filesystem::temp_directory_path();
    files.first = dir / (stem + "-00001-of-00002.gguf");
    files.second = dir / (stem + "-00002-of-00002.gguf");

    std::array<std::vector<const SynTensor*>, 2> per_shard;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        per_shard[i % 2].push_back(&tensors[i]);
    }

    for (std::uint32_t s = 0; s < 2; ++s) {
        GgufBuilder b;
        if (s == 0) {
            GgufBuilder meta;
            if (meta_writer) {
                meta_writer(meta);
            } else {
                write_qwen4exp_synth_metadata(meta, tensors.size());
            }
            b.write_header(per_shard[s].size(), meta.kv_count);
            b.buf.insert(b.buf.end(), meta.buf.begin(), meta.buf.end());
        } else {
            b.write_header(per_shard[s].size(), 0);
        }

        std::vector<std::uint64_t> offsets;
        std::uint64_t cursor = 0;
        for (const auto* t : per_shard[s]) {
            offsets.push_back(cursor);
            cursor += t->data.size();
            cursor = (cursor + 31u) & ~std::uint64_t(31u);
        }
        for (std::size_t i = 0; i < per_shard[s].size(); ++i) {
            const auto* t = per_shard[s][i];
            b.write_tensor_info(t->name, t->dims, t->type, offsets[i]);
        }
        b.pad_to(32);
        const std::uint64_t data_start = b.buf.size();
        for (std::size_t i = 0; i < per_shard[s].size(); ++i) {
            while (b.buf.size() - data_start < offsets[i]) b.buf.push_back(0);
            b.buf.insert(b.buf.end(), per_shard[s][i]->data.begin(),
                         per_shard[s][i]->data.end());
        }

        std::ofstream out(s == 0 ? files.first : files.second,
                          std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.buf.data()),
                  static_cast<std::streamsize>(b.buf.size()));
    }
    return files;
}

} // namespace

TEST_CASE("Qwen4ExpWeights binds tensors from both shards of a split GGUF") {
    const auto tensors = make_synth_model(/*mixed_expert_types=*/false);
    auto files = write_split_model("m1infer_qwen4exp_split_bind", tensors);
    const auto gguf = GgufFile::open(files.first);

    REQUIRE(gguf.shard_count() == 2);
    const auto w = Qwen4ExpWeights::bind(gguf);

    // Every tensor is bound, and shard ownership is preserved per tensor.
    std::size_t shard1 = 0;
    for (const auto& t : w.tensors()) {
        CHECK(w.find(t.name) != nullptr);
        if (t.shard == 1) ++shard1;
    }
    CHECK(shard1 > 0);

    // Read a tensor that lives in shard 1 and one from shard 0.
    const auto* down1 = w.find("blk.1.ffn_down_exps.weight");
    REQUIRE(down1 != nullptr);
    const auto down_data = w.read_raw("blk.1.ffn_down_exps.weight");
    CHECK(down_data.size() == down1->byte_size);
    const auto hc = w.read_f32("blk.0.hc_attn_norm.weight");
    CHECK(hc.size() == kSynHc * kSynD);
    for (float v : hc) CHECK(std::isfinite(v));

    // The Weight Pack reader preserves per-tensor shard ownership, so the
    // same dense and expert reads work through it on a split source.
    const auto wp = Qwen4ExpWeights::bind(WeightPack::open(files.first));
    CHECK(wp.read_f32("blk.0.hc_attn_norm.weight") == hc);
    const auto eg = w.read_expert(1, 0);
    const auto ep = wp.read_expert(1, 0);
    CHECK(ep.gate == eg.gate);
    CHECK(ep.up == eg.up);
    CHECK(ep.down == eg.down);
}

TEST_CASE("Qwen4ExpWeights names every missing required tensor") {
    const auto tensors =
        make_synth_model(false, {"blk.0.ssm_out.weight", "blk.1.ffn_down_exps.weight"});
    auto files = write_split_model("m1infer_qwen4exp_split_missing", tensors);
    const auto gguf = GgufFile::open(files.first);

    try {
        (void)Qwen4ExpWeights::bind(gguf);
        FAIL("bind should have thrown");
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        CHECK(msg.find("missing required tensors") != std::string::npos);
        CHECK(msg.find("blk.0.ssm_out.weight") != std::string::npos);
        CHECK(msg.find("blk.1.ffn_down_exps.weight") != std::string::npos);
    }
}

TEST_CASE("Qwen4ExpExpertLayout resolves per layer without assuming layer 0") {
    const auto tensors = make_synth_model(/*mixed_expert_types=*/true);
    auto files = write_split_model("m1infer_qwen4exp_split_layout", tensors);
    const auto gguf = GgufFile::open(files.first);
    const auto w = Qwen4ExpWeights::bind(gguf);

    const auto& l0 = w.expert_layout(0);
    const auto& l1 = w.expert_layout(1);
    CHECK(l0.gate_type == GgmlType::IQ4_XS);
    CHECK(l0.up_type == GgmlType::IQ4_XS);
    CHECK(l0.down_type == GgmlType::Q4_K);
    CHECK(l1.gate_type == GgmlType::Q8_0);
    CHECK(l1.up_type == GgmlType::Q8_0);
    CHECK(l1.down_type == GgmlType::F16);

    CHECK(l0.gate_offset == 0);
    CHECK(l0.up_offset == l0.gate_expert_bytes);
    CHECK(l0.down_offset == l0.gate_expert_bytes + l0.up_expert_bytes);
    CHECK(l0.gate_expert_bytes != l1.gate_expert_bytes);
    CHECK(l0.down_expert_bytes != l1.down_expert_bytes);

    // Per-layer expert slices dequantize to the expected shapes.
    const auto e0 = w.read_expert(0, 3);
    CHECK(e0.gate.size() == kSynD * kSynExpertFF);
    CHECK(e0.up.size() == kSynD * kSynExpertFF);
    CHECK(e0.down.size() == kSynD * kSynExpertFF);
    const auto e1 = w.read_expert(1, 0);
    CHECK(e1.gate.size() == kSynD * kSynExpertFF);
    CHECK(e1.down.size() == kSynD * kSynExpertFF);
}

TEST_CASE("Qwen4ExpRunner SSM layer matches the CPU reference") {
    const auto tensors = make_synth_model(/*mixed_expert_types=*/false);
    auto files = write_split_model("m1infer_qwen4exp_split_layer", tensors);
    const auto gguf = GgufFile::open(files.first);
    const Qwen4ExpRunner runner(gguf);
    const auto& cfg = runner.config();
    REQUIRE(cfg.n_layers == kSynLayers);
    CHECK_FALSE(cfg.is_full_attention(0));

    std::vector<float> hidden(kSynD);
    for (std::uint32_t i = 0; i < kSynD; ++i) hidden[i] = synth_value(i + 17, 0.5f);
    const auto streams = runner.initial_streams(hidden);
    REQUIRE(streams.size() == kSynHc * kSynD);

    const auto got = runner.eval_ssm_layer(0, streams);
    const auto want = reference_ssm_layer(runner.weights(), 0, streams);
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-4));
    }

    // Layer 1 uses the same layout here, so it must also agree.
    const auto got1 = runner.eval_ssm_layer(1, streams);
    const auto want1 = reference_ssm_layer(runner.weights(), 1, streams);
    for (std::size_t i = 0; i < got1.size(); ++i) {
        CHECK(got1[i] == doctest::Approx(want1[i]).epsilon(1e-4));
    }
}

TEST_CASE("shared-expert output is folded into the MoE result exactly as the reference") {
    // The synthetic model has non-zero shared and routed experts; parity on a
    // layer already exercises the composition. Here we isolate it: zeroing
    // the routed down projections must leave exactly the shared-expert term.
    auto tensors = make_synth_model(/*mixed_expert_types=*/false);
    for (auto& t : tensors) {
        if (t.name.find("ffn_down_exps.weight") != std::string::npos) {
            std::fill(t.data.begin(), t.data.end(), 0);
        }
    }
    auto files = write_split_model("m1infer_qwen4exp_split_shared", tensors);
    const auto gguf = GgufFile::open(files.first);
    const Qwen4ExpRunner runner(gguf);
    std::vector<float> hidden(kSynD);
    for (std::uint32_t i = 0; i < kSynD; ++i) hidden[i] = synth_value(i + 5, 0.5f);
    const auto streams = runner.initial_streams(hidden);

    const auto got = runner.eval_ssm_layer(0, streams);
    const auto want = reference_ssm_layer(runner.weights(), 0, streams);
    for (std::size_t i = 0; i < got.size(); ++i) {
        CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-4));
    }
    // The shared expert contributes: the result is not just the HC bypass.
    bool nonzero = false;
    for (float v : got) nonzero = nonzero || std::abs(v) > 1e-6f;
    CHECK(nonzero);
}

// ---------------------------------------------------------------------------
// Full forward: Cold Prefill, Warm Prefix Turn, full attention and PLE
// ---------------------------------------------------------------------------

namespace {

constexpr std::uint32_t kFwdPleHeads = 4; // (ngram 3 - 1) * heads_per_ngram 2
constexpr std::uint32_t kFwdPleEmbd = 8;
constexpr std::uint32_t kFwdPleDim = kFwdPleHeads * kFwdPleEmbd; // 32

void write_forward_metadata(GgufBuilder& b, bool with_nextn = false) {
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", with_nextn ? 3 : 2);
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
    b.write_kv_u32("qwen4exp.nextn_predict_layers", with_nextn ? 1 : 0);
    b.write_kv_u32("tokenizer.ggml.eos_token_id", 99);
    b.write_kv_i32_array("qwen4exp.ple.layers", {0});
    b.write_kv_u64_array("qwen4exp.ple.head_offsets", {0, 16, 32, 48});
    b.write_kv_u64_array("qwen4exp.ple.head_vocab_sizes", {16, 16, 16, 16});
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5, 7});
    b.write_kv_bool_array("qwen4exp.attention.recurrent_layers",
                          with_nextn ? std::vector<std::uint8_t>{1, 0, 0}
                                     : std::vector<std::uint8_t>{1, 0});
    b.write_kv_i32_array("qwen4exp.attention.compress_ratios",
                         with_nextn ? std::vector<std::int32_t>{0, 4, 0}
                                    : std::vector<std::int32_t>{0, 4});
}

struct SingleModelFile {
    std::filesystem::path path;
    ~SingleModelFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// One-shard model with a caller-supplied metadata set (the forward tests do
// not need split-shard coverage, which the existing tests already provide).
SingleModelFile write_single_model(const std::string& stem,
                                   const std::vector<SynTensor>& tensors,
                                   const MetaWriter& meta_writer) {
    SingleModelFile out;
    out.path = std::filesystem::temp_directory_path() / (stem + ".gguf");
    GgufBuilder meta;
    meta_writer(meta);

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

// Layer 0 is an SSM+PLE layer, layer 1 is full attention: the forward covers
// both halves of the hybrid stack. With `with_nextn`, layer 2 is an embedded
// nextn MTP block (its head tensors, plus optional body tensors).
std::vector<SynTensor> make_forward_model(bool with_nextn = false,
                                         bool include_nextn_body = true) {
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

    if (with_nextn) {
        const std::string p = "blk." + std::to_string(kSynLayers) + ".";
        add(p + "nextn.eh_proj.weight", {kSynD, kSynD});
        add(p + "nextn.enorm.weight", {kSynD});
        add(p + "nextn.hnorm.weight", {kSynD});
        add(p + "nextn.hc_head_down.weight", {H, kSynLowRank + kSynHc});
        add(p + "nextn.hc_head_norm.weight", {H});
        add(p + "nextn.hc_head_up.weight", {kSynLowRank, H});
        if (include_nextn_body) {
            add(p + "hc_attn_norm.weight", {H});
            add(p + "ffn_gate_inp.weight", {kSynD, kSynExperts});
            add(p + "ffn_gate_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
            add(p + "ffn_up_exps.weight", {kSynD, kSynExpertFF, kSynExperts});
            add(p + "ffn_down_exps.weight", {kSynExpertFF, kSynD, kSynExperts});
        }
    }
    return ts;
}

} // namespace

TEST_CASE("Qwen4ExpRunner full forward produces finite full-vocabulary logits") {
    const auto tensors = make_forward_model();
    auto files = write_single_model("m1infer_qwen4exp_fwd_basic", tensors, [](GgufBuilder& b) { write_forward_metadata(b); });
    const auto gguf = GgufFile::open(files.path);
    const m1infer::core::Qwen4ExpRunner runner(gguf);
    REQUIRE(runner.config().n_layers == 2);
    CHECK_FALSE(runner.config().is_full_attention(0));
    CHECK(runner.config().is_full_attention(1));

    auto state = runner.create_forward_state(8);
    const std::vector<std::int32_t> tokens = {1, 2, 3};
    const auto logits = runner.eval_logits_f32(tokens, state, 0);
    REQUIRE(logits.size() == runner.config().vocab_size);
    for (float v : logits) CHECK(std::isfinite(v));
    CHECK(state.n_tokens == 3);

    // Deterministic: a fresh state over the same tokens gives the same logits.
    auto state2 = runner.create_forward_state(8);
    const auto again = runner.eval_logits_f32(tokens, state2, 0);
    for (std::size_t i = 0; i < logits.size(); ++i) CHECK(logits[i] == again[i]);
}

TEST_CASE("Weight Pack and source GGUF dispatch to the same qwen4exp runner with comparable logits") {
    const auto tensors = make_forward_model();
    auto files = write_single_model("m1infer_qwen4exp_pack_parity", tensors,
                                    [](GgufBuilder& b) { write_forward_metadata(b); });
    const auto pack_path =
        std::filesystem::temp_directory_path() / "m1infer_qwen4exp_pack_parity.m1pack";
    (void)pack_gguf_to_m1pack(files.path, pack_path);

    const auto gguf = GgufFile::open(files.path);
    const auto pack = WeightPack::open(pack_path);
    const auto raw_pack = WeightPack::open(files.path);

    // Both input forms report the same architecture, so bench dispatches to
    // the same family branch.
    CHECK(pack.architecture() == gguf.architecture());
    CHECK(raw_pack.architecture() == gguf.architecture());

    const auto cfg_g = m1infer::core::Qwen4ExpConfig::from_gguf(gguf);
    const auto cfg_p = m1infer::core::Qwen4ExpConfig::from_weight_pack(pack);
    const auto cfg_r = m1infer::core::Qwen4ExpConfig::from_weight_pack(raw_pack);
    CHECK(cfg_p.n_layers == cfg_g.n_layers);
    CHECK(cfg_p.d_model == cfg_g.d_model);
    CHECK(cfg_p.n_experts == cfg_g.n_experts);
    CHECK(cfg_p.vocab_size == cfg_g.vocab_size);
    CHECK(cfg_p.recurrent_layers == cfg_g.recurrent_layers);
    CHECK(cfg_r.n_layers == cfg_g.n_layers);
    CHECK(cfg_r.d_model == cfg_g.d_model);
    CHECK(cfg_r.n_experts == cfg_g.n_experts);
    CHECK(cfg_r.recurrent_layers == cfg_g.recurrent_layers);

    const auto wg = m1infer::core::Qwen4ExpWeights::bind(gguf);
    const auto wp = m1infer::core::Qwen4ExpWeights::bind(pack);
    const auto wr = m1infer::core::Qwen4ExpWeights::bind(raw_pack);
    CHECK(wp.read_f32("blk.0.hc_attn_norm.weight") ==
          wg.read_f32("blk.0.hc_attn_norm.weight"));
    CHECK(wp.read_rows("per_layer_token_embd.weight", 3, 2) ==
          wg.read_rows("per_layer_token_embd.weight", 3, 2));
    CHECK(wr.read_f32("blk.0.hc_attn_norm.weight") ==
          wg.read_f32("blk.0.hc_attn_norm.weight"));
    CHECK(wr.read_rows("per_layer_token_embd.weight", 3, 2) ==
          wg.read_rows("per_layer_token_embd.weight", 3, 2));
    for (std::uint32_t l = 0; l < cfg_g.trunk_layer_count(); ++l) {
        const auto eg = wg.read_expert(l, 1);
        const auto ep = wp.read_expert(l, 1);
        const auto er = wr.read_expert(l, 1);
        CHECK(ep.gate == eg.gate);
        CHECK(ep.up == eg.up);
        CHECK(ep.down == eg.down);
        CHECK(er.gate == eg.gate);
        CHECK(er.up == eg.up);
        CHECK(er.down == eg.down);
    }

    m1infer::core::Qwen4ExpRunner rg(gguf);
    m1infer::core::Qwen4ExpRunner rp(pack);
    m1infer::core::Qwen4ExpRunner rr(raw_pack);
    auto sg = rg.create_forward_state(8);
    auto sp = rp.create_forward_state(8);
    auto sr = rr.create_forward_state(8);
    const std::vector<std::int32_t> tokens = {1, 2, 3};
    const auto lg = rg.eval_logits_f32(tokens, sg, 0);

    auto check_logits = [&lg](const std::vector<float>& other) {
        REQUIRE(other.size() == lg.size());
        double dot = 0.0, na = 0.0, nb = 0.0;
        std::size_t argmax_g = 0, argmax_o = 0;
        for (std::size_t i = 0; i < lg.size(); ++i) {
            dot += static_cast<double>(lg[i]) * other[i];
            na += static_cast<double>(lg[i]) * lg[i];
            nb += static_cast<double>(other[i]) * other[i];
            if (lg[i] > lg[argmax_g]) argmax_g = i;
            if (other[i] > other[argmax_o]) argmax_o = i;
        }
        const double cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        CHECK(cosine >= 0.9999);
        CHECK(argmax_o == argmax_g);
    };
    check_logits(rp.eval_logits_f32(tokens, sp, 0));
    check_logits(rr.eval_logits_f32(tokens, sr, 0));

    std::filesystem::remove(pack_path);
}

TEST_CASE("Cold Prefill and Warm Prefix Turn produce the same logits") {
    const auto tensors = make_forward_model();
    auto files = write_single_model("m1infer_qwen4exp_fwd_warm", tensors, [](GgufBuilder& b) { write_forward_metadata(b); });
    const auto gguf = GgufFile::open(files.path);
    const m1infer::core::Qwen4ExpRunner runner(gguf);

    const std::vector<std::int32_t> all = {1, 2, 3, 4, 5};
    auto cold_state = runner.create_forward_state(8);
    const auto cold = runner.eval_logits_f32(all, cold_state, 0);

    auto warm_state = runner.create_forward_state(8);
    const std::vector<std::int32_t> prefix = {1, 2};
    (void)runner.eval_logits_f32(prefix, warm_state, 0);
    const std::vector<std::int32_t> rest = {3, 4, 5};
    const auto warm = runner.eval_logits_f32_warm(rest, warm_state);

    REQUIRE(cold.size() == warm.size());
    for (std::size_t i = 0; i < cold.size(); ++i) {
        CHECK(cold[i] == doctest::Approx(warm[i]).epsilon(1e-6));
    }
    CHECK(warm_state.n_tokens == 5);
}

TEST_CASE("full attention and PLE both change the forward output") {
    const auto base_tensors = make_forward_model();
    const std::vector<std::int32_t> tokens = {1, 2, 3, 4};
    auto run = [&](const std::vector<SynTensor>& tensors, const std::string& stem) {
        auto files = write_single_model(stem, tensors, [](GgufBuilder& b) { write_forward_metadata(b); });
        const auto gguf = GgufFile::open(files.path);
        const m1infer::core::Qwen4ExpRunner runner(gguf);
        auto state = runner.create_forward_state(8);
        return runner.eval_logits_f32(tokens, state, 0);
    };
    const auto base = run(base_tensors, "m1infer_qwen4exp_fwd_base");

    auto no_attn_v = base_tensors;
    for (auto& t : no_attn_v) {
        if (t.name == "blk.1.attn_v.weight") std::fill(t.data.begin(), t.data.end(), 0);
    }
    const auto without_attn = run(no_attn_v, "m1infer_qwen4exp_fwd_noattn");

    auto no_ple_value = base_tensors;
    for (auto& t : no_ple_value) {
        if (t.name == "blk.0.ple_value.weight") std::fill(t.data.begin(), t.data.end(), 0);
    }
    const auto without_ple = run(no_ple_value, "m1infer_qwen4exp_fwd_nople");

    bool attn_differs = false, ple_differs = false;
    for (std::size_t i = 0; i < base.size(); ++i) {
        attn_differs = attn_differs || std::abs(base[i] - without_attn[i]) > 1e-6f;
        ple_differs = ple_differs || std::abs(base[i] - without_ple[i]) > 1e-6f;
    }
    CHECK(attn_differs);
    CHECK(ple_differs);
}

TEST_CASE("PLE row reads go through the attached cache with real stats and trim") {
    const auto tensors = make_forward_model();
    auto files = write_single_model("m1infer_qwen4exp_ple_gather", tensors,
                                    [](GgufBuilder& b) { write_forward_metadata(b); });
    const auto gguf = GgufFile::open(files.path);
    m1infer::core::Qwen4ExpRunner runner(gguf);

    const std::vector<std::int32_t> tokens = {1, 2, 3, 4};
    auto cold_state = runner.create_forward_state(8);
    const auto uncached = runner.eval_logits_f32(tokens, cold_state, 0);

    const auto* table = gguf.find_tensor("per_layer_token_embd.weight");
    REQUIRE(table != nullptr);
    m1infer::core::PleTableLayout layout;
    layout.path = gguf.shard_path(table->shard);
    layout.file_offset = table->file_offset;
    layout.table_rows = table->dims[1];
    layout.row_bytes = table->byte_size / table->dims[1];
    layout.rows_per_block = 8;

    const std::uint64_t capacity = layout.slot_bytes() * layout.block_count();
    std::vector<std::uint8_t> backing(static_cast<std::size_t>(capacity), 0);
    m1infer::core::MemoryLedger ledger(1.0);
    m1infer::core::PleTableCache cache(layout, backing.data(), capacity, ledger);

    runner.attach_ple_cache(&cache);
    auto cached_state = runner.create_forward_state(8);
    const auto cached = runner.eval_logits_f32(tokens, cached_state, 0);

    // Same bytes, same dequantizer: the gather source does not change values.
    REQUIRE(cached.size() == uncached.size());
    for (std::size_t i = 0; i < cached.size(); ++i) CHECK(cached[i] == uncached[i]);

    const auto stats = cache.stats();
    CHECK(stats.misses > 0);
    CHECK(stats.resident_bytes > 0);
    CHECK(ledger.usage(m1infer::core::LedgerCategory::Caches).reserved_bytes ==
          stats.resident_bytes);
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());

    // Trim actually releases resident blocks and their ledger reservations.
    const std::uint64_t released = cache.trim(stats.resident_bytes);
    CHECK(released == stats.resident_bytes);
    CHECK(cache.stats().resident_bytes == 0);
    CHECK(ledger.usage(m1infer::core::LedgerCategory::Caches).reserved_bytes == 0);

    runner.attach_ple_cache(nullptr);
}

TEST_CASE("full forward rejects a mismatched start position and overflowing state") {
    const auto tensors = make_forward_model();
    auto files = write_single_model("m1infer_qwen4exp_fwd_errors", tensors, [](GgufBuilder& b) { write_forward_metadata(b); });
    const auto gguf = GgufFile::open(files.path);
    const m1infer::core::Qwen4ExpRunner runner(gguf);

    auto state = runner.create_forward_state(3);
    const std::vector<std::int32_t> tokens = {1, 2};
    CHECK_THROWS_AS(runner.eval_logits_f32(tokens, state, 1), std::invalid_argument);
    CHECK_THROWS_AS(runner.eval_logits_f32_warm(tokens, state), std::invalid_argument);
    (void)runner.eval_logits_f32(tokens, state, 0);
    const std::vector<std::int32_t> more = {3, 4};
    CHECK_THROWS_AS(runner.eval_logits_f32(more, state, 2), std::invalid_argument);
}

TEST_CASE("read_rows matches read_f32 for a dense tensor") {
    const auto tensors = make_synth_model(/*mixed_expert_types=*/false);
    auto files = write_split_model("m1infer_qwen4exp_rows", tensors);
    const auto gguf = GgufFile::open(files.first);
    const auto w = Qwen4ExpWeights::bind(gguf);

    const auto full = w.read_f32("blk.0.attn_qkv_gate.weight");
    const auto rows = w.read_rows("blk.0.attn_qkv_gate.weight", 2, 3);
    REQUIRE(rows.size() == 3 * kSynD);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::uint32_t i = 0; i < kSynD; ++i) {
            CHECK(rows[r * kSynD + i] == full[(r + 2) * kSynD + i]);
        }
    }
    CHECK_THROWS_AS(w.read_rows("blk.0.attn_qkv_gate.weight", 96, 1), std::out_of_range);
}

// ---------------------------------------------------------------------------
// Embedded nextn MTP head: classified and bound, never executed
// ---------------------------------------------------------------------------

TEST_CASE("nextn MTP tensors are classified separately from trunk tensors") {
    auto tensors = make_forward_model(/*with_nextn=*/true, /*include_nextn_body=*/true);
    auto files = write_single_model("m1infer_qwen4exp_fwd_nextn_class", tensors,
                                    [](GgufBuilder& b) { write_forward_metadata(b, true); });
    const auto gguf = GgufFile::open(files.path);
    const auto w = Qwen4ExpWeights::bind(gguf);
    const auto& cfg = w.config();

    CHECK(cfg.n_layers == 3);
    CHECK(cfg.trunk_layer_count() == 2);
    CHECK_FALSE(cfg.is_nextn_layer(1));
    CHECK(cfg.is_nextn_layer(2));

    CHECK(cfg.tensor_role("blk.1.attn_q.weight") == m1infer::core::Qwen4ExpTensorRole::Trunk);
    CHECK(cfg.tensor_role("token_embd.weight") == m1infer::core::Qwen4ExpTensorRole::Trunk);
    CHECK(cfg.tensor_role("blk.2.ffn_gate_exps.weight") ==
          m1infer::core::Qwen4ExpTensorRole::Nextn);
    CHECK(cfg.tensor_role("blk.2.nextn.eh_proj.weight") ==
          m1infer::core::Qwen4ExpTensorRole::Nextn);
    CHECK(cfg.tensor_role("per_layer_token_embd.weight") ==
          m1infer::core::Qwen4ExpTensorRole::PleTable);

    // The nextn tensors are bound (kept for a later speculative-decode ticket)
    // and every one of them is classified as Nextn.
    const auto nextn = w.nextn_tensors();
    CHECK(nextn.size() == 11); // 6 head tensors + 5 body tensors
    for (const auto* t : nextn) {
        REQUIRE(t != nullptr);
        CHECK(t->role == m1infer::core::Qwen4ExpTensorRole::Nextn);
        CHECK(w.find(t->name) == t);
    }

    // The nextn block is skipped by the runtime: no expert layout and no
    // forward state, while trunk dense/expert loading still works.
    CHECK_THROWS_AS(w.expert_layout(2), std::runtime_error);
    const auto hc = w.read_f32("blk.0.hc_attn_norm.weight");
    CHECK(hc.size() == kSynHc * kSynD);
    const auto e = w.read_expert(1, 0);
    CHECK(e.gate.size() == kSynD * kSynExpertFF);

    const m1infer::core::Qwen4ExpRunner runner(gguf);
    const auto state = runner.create_forward_state(4);
    CHECK(state.k_cache[2].empty());
    CHECK(state.ssm[2].conv.empty());
}

TEST_CASE("nextn block body tensors are skipped, not required") {
    // The head is loaded deliberately; the rest of the MTP block is skipped,
    // so a model that only carries the head still binds.
    auto tensors = make_forward_model(/*with_nextn=*/true, /*include_nextn_body=*/false);
    auto files = write_single_model("m1infer_qwen4exp_fwd_nextn_head_only", tensors,
                                    [](GgufBuilder& b) { write_forward_metadata(b, true); });
    const auto gguf = GgufFile::open(files.path);
    const auto w = Qwen4ExpWeights::bind(gguf);
    CHECK(w.nextn_tensors().size() == 6);
}

TEST_CASE("a declared nextn head must be complete") {
    auto tensors = make_forward_model(/*with_nextn=*/true, /*include_nextn_body=*/false);
    tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                [](const SynTensor& t) {
                                    return t.name == "blk.2.nextn.hnorm.weight";
                                }),
                  tensors.end());
    auto files = write_single_model("m1infer_qwen4exp_fwd_nextn_missing", tensors,
                                    [](GgufBuilder& b) { write_forward_metadata(b, true); });
    const auto gguf = GgufFile::open(files.path);
    try {
        (void)Qwen4ExpWeights::bind(gguf);
        FAIL("bind should have thrown");
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        CHECK(msg.find("missing required tensors") != std::string::npos);
        CHECK(msg.find("blk.2.nextn.hnorm.weight") != std::string::npos);
    }
}

TEST_CASE("the nextn MTP head does not change the trunk parity gate") {
    const std::vector<std::int32_t> tokens = {1, 2, 3, 4};
    auto run = [&](const std::vector<SynTensor>& tensors, const std::string& stem,
                   bool with_nextn) {
        auto files = write_single_model(stem, tensors, [with_nextn](GgufBuilder& b) {
            write_forward_metadata(b, with_nextn);
        });
        const auto gguf = GgufFile::open(files.path);
        const m1infer::core::Qwen4ExpRunner runner(gguf);
        auto state = runner.create_forward_state(8);
        return runner.eval_logits_f32(tokens, state, 0);
    };

    const auto base = run(make_forward_model(), "m1infer_qwen4exp_fwd_nextn_base", false);
    auto with_head = make_forward_model(/*with_nextn=*/true, /*include_nextn_body=*/true);
    // Make the skipped head unmistakably different from the trunk weights.
    for (auto& t : with_head) {
        if (t.name.starts_with("blk.2.")) std::fill(t.data.begin(), t.data.end(), 0x7f);
    }
    const auto mtp = run(with_head, "m1infer_qwen4exp_fwd_nextn_head", true);

    REQUIRE(base.size() == mtp.size());
    for (std::size_t i = 0; i < base.size(); ++i) CHECK(base[i] == mtp[i]);
}
