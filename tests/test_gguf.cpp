#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <cstring>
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

    void write_header(std::uint32_t version, std::uint64_t tensor_count, std::uint64_t kv_count) {
        append("GGUF", 4);
        write_u32(version);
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

    void write_kv_bool(std::string_view key, bool val) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Bool));
        write_u8(val ? 1 : 0);
    }

    void write_kv_str_array(std::string_view key, const std::vector<std::string>& vals) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_u64(vals.size());
        for (const auto& v : vals) {
            write_str(v);
        }
    }

    void write_kv_u64_array(std::string_view key, const std::vector<std::uint64_t>& vals) {
        write_str(key);
        write_u32(static_cast<std::uint32_t>(GgufKvType::Array));
        write_u32(static_cast<std::uint32_t>(GgufKvType::Uint64));
        write_u64(vals.size());
        for (const auto v : vals) {
            write_u64(v);
        }
    }

    void write_tensor_info(std::string_view name,
                           const std::vector<std::uint64_t>& dims,
                           GgmlType type,
                           std::uint64_t offset) {
        write_str(name);
        write_u32(static_cast<std::uint32_t>(dims.size()));
        for (auto d : dims) {
            write_u64(d);
        }
        write_u32(static_cast<std::uint32_t>(type));
        write_u64(offset);
    }

    void pad_to(std::size_t alignment) {
        while (buf.size() % alignment != 0) {
            buf.push_back(0);
        }
    }

    void append_zero_bytes(std::size_t n) {
        buf.resize(buf.size() + n, 0);
    }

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

} // namespace

TEST_CASE("GgufFile parses valid GGUF v3 header, KV metadata, and tensor descriptors") {
    GgufBuilder b;
    b.write_header(3, 2, 5);
    b.write_kv_string("general.architecture", "qwen35");
    b.write_kv_u32("qwen35.block_count", 32);
    b.write_kv_f32("qwen35.rope.freq_base", 10000000.0f);
    b.write_kv_bool("tokenizer.ggml.add_bos_token", false);
    b.write_kv_str_array("tokenizer.ggml.tokens", {"!", "a", "<|im_end|>"});

    // Tensor 0: 64 F32 elements = 256 bytes at offset 0
    b.write_tensor_info("output_norm.weight", {64}, GgmlType::F32, 0);
    // Tensor 1: 64 Q8_0 elements = 2 blocks * 34 bytes = 68 bytes at offset 256
    b.write_tensor_info("blk.0.ssm_out.weight", {32, 2}, GgmlType::Q8_0, 256);

    b.pad_to(32);
    const std::uint64_t expected_data_offset = b.buf.size();
    b.append_zero_bytes(256 + 68);

    TempFile tmp("m1infer_test_valid.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    CHECK(gguf.version() == 3);
    CHECK(gguf.tensor_count() == 2);
    CHECK(gguf.kv_count() == 5);
    CHECK(gguf.alignment() == 32);
    CHECK(gguf.tensor_data_offset() == expected_data_offset);
    CHECK(gguf.architecture() == "qwen35");
    CHECK(gguf.get_u32("qwen35.block_count") == 32);
    CHECK(gguf.get_f32("qwen35.rope.freq_base") == doctest::Approx(10000000.0f));
    CHECK(gguf.get_bool("tokenizer.ggml.add_bos_token") == false);
    CHECK(gguf.get_string_array("tokenizer.ggml.tokens") ==
          std::vector<std::string>{"!", "a", "<|im_end|>"});

    CHECK(gguf.tensors().size() == 2);
    CHECK(gguf.active_tensor_bytes() == 256 + 68);
    CHECK(gguf.skipped_tensor_count() == 0);

    const auto* t0 = gguf.find_tensor("output_norm.weight");
    REQUIRE(t0 != nullptr);
    CHECK(t0->type == GgmlType::F32);
    CHECK(t0->byte_size == 256);
    CHECK(t0->file_offset == expected_data_offset);

    const auto* t1 = gguf.find_tensor("blk.0.ssm_out.weight");
    REQUIRE(t1 != nullptr);
    CHECK(t1->type == GgmlType::Q8_0);
    CHECK(t1->byte_size == 68);
    CHECK(t1->file_offset == expected_data_offset + 256);
}

TEST_CASE("GgufFile rejects malformed files, unsupported arch, and unsupported active quant") {
    SUBCASE("bad magic") {
        std::vector<std::uint8_t> data(32, 0);
        std::memcpy(data.data(), "NOPE", 4);
        TempFile tmp("m1infer_bad_magic.gguf", data);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }

    SUBCASE("unsupported version v2") {
        GgufBuilder b;
        b.write_header(2, 0, 0);
        TempFile tmp("m1infer_bad_ver.gguf", b.buf);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }

    SUBCASE("truncated header") {
        std::vector<std::uint8_t> data = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
        TempFile tmp("m1infer_trunc.gguf", data);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }

    SUBCASE("tensor extends past EOF") {
        GgufBuilder b;
        b.write_header(3, 1, 1);
        b.write_kv_string("general.architecture", "qwen35");
        b.write_tensor_info("output_norm.weight", {64}, GgmlType::F32, 0);
        b.pad_to(32);
        b.append_zero_bytes(128); // needs 256
        TempFile tmp("m1infer_eof.gguf", b.buf);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }

    SUBCASE("unsupported architecture") {
        GgufBuilder b;
        b.write_header(3, 0, 1);
        b.write_kv_string("general.architecture", "llama");
        TempFile tmp("m1infer_bad_arch.gguf", b.buf);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }

    SUBCASE("BF16 on active tensor is rejected") {
        GgufBuilder b;
        b.write_header(3, 1, 1);
        b.write_kv_string("general.architecture", "qwen35");
        b.write_tensor_info("blk.0.ffn_gate_inp.weight", {16}, GgmlType::BF16, 0);
        b.pad_to(32);
        b.append_zero_bytes(32);
        TempFile tmp("m1infer_bad_bf16.gguf", b.buf);
        CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
    }
}

TEST_CASE("GgufFile supports all 8 v1 quant types + F16/F32 and skips qwen35moe blk.40 BF16") {
    GgufBuilder b;
    b.write_header(3, 12, 1);
    b.write_kv_string("general.architecture", "qwen35moe");

    struct Spec {
        const char* name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::uint64_t bytes;
    };
    const std::vector<Spec> specs = {
        {"t_f32", {32}, GgmlType::F32, 128},
        {"t_f16", {32}, GgmlType::F16, 64},
        {"t_q5_0", {32}, GgmlType::Q5_0, 22},
        {"t_q8_0", {32}, GgmlType::Q8_0, 34},
        {"t_q6_k", {256}, GgmlType::Q6_K, 210},
        {"t_q5_k", {256}, GgmlType::Q5_K, 176},
        {"t_q4_k", {256}, GgmlType::Q4_K, 144},
        {"t_iq4_xs", {256}, GgmlType::IQ4_XS, 136},
        {"t_iq4_nl", {32}, GgmlType::IQ4_NL, 18},
        {"t_iq3_s", {256}, GgmlType::IQ3_S, 110},
        // blk.40 BF16 tensors on qwen35moe must be skipped, not rejected:
        {"blk.40.ffn_gate_inp.weight", {16}, GgmlType::BF16, 32},
        {"blk.40.ffn_gate_inp_shexp.weight", {16}, GgmlType::BF16, 32},
    };

    std::uint64_t off = 0;
    std::uint64_t expected_active_bytes = 0;
    for (const auto& s : specs) {
        b.write_tensor_info(s.name, s.dims, s.type, off);
        off += s.bytes;
        if (std::string_view(s.name).rfind("blk.40.", 0) != 0) {
            expected_active_bytes += s.bytes;
        }
    }
    b.pad_to(32);
    b.append_zero_bytes(off);

    TempFile tmp("m1infer_qwen35moe_blk40.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    CHECK(gguf.architecture() == "qwen35moe");
    CHECK(gguf.tensors().size() == 10);
    CHECK(gguf.skipped_tensor_count() == 2);
    CHECK(gguf.active_tensor_bytes() == expected_active_bytes);
    CHECK(gguf.find_tensor("blk.40.ffn_gate_inp.weight") == nullptr);
    CHECK(gguf.find_tensor("t_q5_0") != nullptr);
    CHECK(gguf.find_tensor("t_iq3_s") != nullptr);
}

TEST_CASE("GgufFile accepts qwen4exp BF16 indexer tensors and Uint64 metadata arrays") {
    GgufBuilder b;
    b.write_header(3, 2, 3);
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 41);
    b.write_kv_u64_array("qwen4exp.ple.head_offsets",
                         {0, 10000019, 20000098, 30000201});

    b.write_tensor_info("blk.3.indexer.k_proj.weight", {16}, GgmlType::BF16, 0);
    b.write_tensor_info("per_layer_token_embd.weight", {32}, GgmlType::IQ4_NL, 32);
    b.pad_to(32);
    b.append_zero_bytes(32 + 18);

    TempFile tmp("m1infer_qwen4exp.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    CHECK(gguf.architecture() == "qwen4exp");
    CHECK(gguf.get_u32("qwen4exp.block_count") == 41);
    CHECK(gguf.get_u64_array("qwen4exp.ple.head_offsets") ==
          std::vector<std::uint64_t>{0, 10000019, 20000098, 30000201});
    REQUIRE(gguf.find_tensor("blk.3.indexer.k_proj.weight") != nullptr);
    CHECK(gguf.find_tensor("blk.3.indexer.k_proj.weight")->type == GgmlType::BF16);
    CHECK(gguf.shard_count() == 1);
}

TEST_CASE("GgufFile rejects archived qwen3next architecture") {
    GgufBuilder b;
    b.write_header(3, 1, 2);
    b.write_kv_string("general.architecture", "qwen3next");
    b.write_kv_u32("qwen3next.block_count", 48);
    b.write_tensor_info("token_embd.weight", {256}, GgmlType::IQ4_XS, 0);
    b.pad_to(32);
    b.append_zero_bytes(136);

    TempFile tmp("m1infer_qwen3next.gguf", b.buf);
    CHECK_THROWS_AS(GgufFile::open(tmp.path), GgufError);
}

TEST_CASE("GgufFile aggregates split GGUF shards from the first shard") {
    // Shard 1 of 2: metadata + one F32 tensor.
    GgufBuilder b0;
    b0.write_header(3, 1, 5);
    b0.write_kv_string("general.architecture", "qwen4exp");
    b0.write_kv_u32("split.no", 0);
    b0.write_kv_u32("split.count", 2);
    b0.write_kv_u32("split.tensors.count", 2);
    b0.write_kv_string("split.kind", "test");
    b0.write_tensor_info("token_embd.weight", {64}, GgmlType::F32, 0);
    b0.pad_to(32);
    const std::uint64_t shard0_data = b0.buf.size();
    b0.append_zero_bytes(256);

    // Shard 2 of 2: only split metadata + one Q8_0 tensor.
    GgufBuilder b1;
    b1.write_header(3, 1, 3);
    b1.write_kv_u32("split.no", 1);
    b1.write_kv_u32("split.count", 2);
    b1.write_kv_u32("split.tensors.count", 2);
    b1.write_tensor_info("per_layer_token_embd.weight", {32}, GgmlType::Q8_0, 0);
    b1.pad_to(32);
    const std::uint64_t shard1_data = b1.buf.size();
    b1.append_zero_bytes(34);

    TempFile t0("m1infer_split-00001-of-00002.gguf", b0.buf);
    TempFile t1("m1infer_split-00002-of-00002.gguf", b1.buf);

    GgufFile gguf = GgufFile::open(t0.path);
    CHECK(gguf.shard_count() == 2);
    CHECK(gguf.tensors().size() == 2);

    const auto* a = gguf.find_tensor("token_embd.weight");
    REQUIRE(a != nullptr);
    CHECK(a->shard == 0);
    CHECK(a->file_offset == shard0_data);

    const auto* c = gguf.find_tensor("per_layer_token_embd.weight");
    REQUIRE(c != nullptr);
    CHECK(c->shard == 1);
    CHECK(c->file_offset == shard1_data);
    CHECK(gguf.shard_path(1).filename() == "m1infer_split-00002-of-00002.gguf");
}

TEST_CASE("GgufFile accepts dflash architecture with Q4_0 tensors") {
    GgufBuilder b;
    b.write_header(3, 3, 2);
    b.write_kv_string("general.architecture", "dflash");
    b.write_kv_u32("dflash.block_count", 5);
    b.write_tensor_info("fc.weight", {32, 4}, GgmlType::Q4_0, 0);
    b.write_tensor_info("selector_predecessor.weight", {16, 8}, GgmlType::F16, 4 * 18);
    b.write_tensor_info("enc.output_norm.weight", {32}, GgmlType::F32, 4 * 18 + 16 * 8 * 2);
    b.pad_to(32);
    b.append_zero_bytes(4 * 18 + 16 * 8 * 2 + 32 * 4);

    TempFile tmp("m1infer_dflash_q4_0.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    CHECK(gguf.architecture() == "dflash");
    CHECK(gguf.get_u32("dflash.block_count") == 5);
    REQUIRE(gguf.find_tensor("fc.weight") != nullptr);
    CHECK(gguf.find_tensor("fc.weight")->type == GgmlType::Q4_0);
    CHECK(gguf.find_tensor("fc.weight")->byte_size == 4 * 18);
    REQUIRE(gguf.find_tensor("selector_predecessor.weight") != nullptr);
    CHECK(gguf.find_tensor("selector_predecessor.weight")->type == GgmlType::F16);
    REQUIRE(gguf.find_tensor("enc.output_norm.weight") != nullptr);
    CHECK(gguf.find_tensor("enc.output_norm.weight")->type == GgmlType::F32);
}

TEST_CASE("GgufFile accepts lfm2moe architecture with Q4_0, Q6_K, and F32 tensors") {
    GgufBuilder b;
    b.write_header(3, 3, 2);
    b.write_kv_string("general.architecture", "lfm2moe");
    b.write_kv_u32("lfm2moe.block_count", 40);
    b.write_tensor_info("token_embd.weight", {256, 2}, GgmlType::Q6_K, 0);
    b.write_tensor_info("token_embd_norm.weight", {256}, GgmlType::F32, 2 * 210);
    b.write_tensor_info("blk.0.shortconv.in_proj.weight", {32, 4}, GgmlType::Q4_0,
                        2 * 210 + 256 * 4);
    b.pad_to(32);
    b.append_zero_bytes(2 * 210 + 256 * 4 + 4 * 18);

    TempFile tmp("m1infer_lfm2moe_q4_0.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    CHECK(gguf.architecture() == "lfm2moe");
    CHECK(gguf.get_u32("lfm2moe.block_count") == 40);
    REQUIRE(gguf.find_tensor("token_embd.weight") != nullptr);
    CHECK(gguf.find_tensor("token_embd.weight")->type == GgmlType::Q6_K);
    REQUIRE(gguf.find_tensor("blk.0.shortconv.in_proj.weight") != nullptr);
    CHECK(gguf.find_tensor("blk.0.shortconv.in_proj.weight")->type == GgmlType::Q4_0);
}
