#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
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
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_str(val);
    }

    void write_kv_u32(std::string_view key, std::uint32_t val) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint32));
        write_u32(val);
    }

    void write_kv_f32(std::string_view key, float val) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Float32));
        write_f32(val);
    }

    void write_kv_i32_array(std::string_view key, const std::vector<std::int32_t>& vals) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Int32));
        write_u64(vals.size());
        for (const auto v : vals) write_i32(v);
    }

    void write_kv_u64_array(std::string_view key, const std::vector<std::uint64_t>& vals) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint64));
        write_u64(vals.size());
        for (const auto v : vals) write_u64(v);
    }

    void write_kv_bool_array(std::string_view key, const std::vector<std::uint8_t>& vals) {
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
                          std::uint64_t ple_rows = 0) {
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
    b.write_kv_u64_array("qwen4exp.ple.layer_multipliers", {3, 5});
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
}

TEST_CASE("PLE table rows come from the tensor shape, not the head vocabulary sum") {
    GgufBuilder b = make_qwen4exp({1, 1, 1, 0, 1}, {0, 100, 250}, {100, 150, 50}, 400);
    TempFile tmp("m1infer_qwen4exp_ple_rows.gguf", b.buf);
    const auto gguf = GgufFile::open(tmp.path);
    const auto cfg = m1infer::core::Qwen4ExpConfig::from_gguf(gguf);

    CHECK(cfg.ple_table_rows() == 300); // head vocabulary sum (padded table is larger)
    CHECK(m1infer::core::ple_table_rows(cfg, gguf) == 400);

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
