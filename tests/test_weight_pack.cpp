#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/weights/file_io.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>
#include <m1infer/weights/xxhash64.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace m1infer::weights;

class GgufBuilder {
public:
    void write_u32(std::uint32_t v) { append(&v, sizeof(v)); }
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

    void append_pattern(std::size_t n, std::uint8_t seed) {
        for (std::size_t i = 0; i < n; ++i) {
            buf.push_back(static_cast<std::uint8_t>((seed * 131u + i * 17u) & 0xFFu));
        }
    }

    std::vector<std::uint8_t> buf;

private:
    void append(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
};

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(std::string_view name) {
        path = std::filesystem::temp_directory_path() / ("m1infer_test_" + std::string(name));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::uint8_t> read_file_slice(const std::filesystem::path& p,
                                          std::uint64_t offset,
                                          std::size_t size) {
    std::ifstream f(p, std::ios::binary);
    REQUIRE(f.good());
    f.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint8_t> out(size);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size));
    REQUIRE(f.good());
    return out;
}

TEST_CASE("xxhash64 matches standard XXH64 reference vectors") {
    // Official xxHash64 reference test vectors (seed = 0)
    CHECK(xxhash64("", 0, 0) == 0xEF46DB3751D8E999ULL);

    constexpr std::string_view abc = "abc";
    CHECK(xxhash64(abc.data(), abc.size(), 0) == 0x44BC2CF5AD770999ULL);

    // 43-byte input exercising the 32-byte stripe loop + 8-byte + 1-byte tail
    constexpr std::string_view fox = "The quick brown fox jumps over the lazy dog";
    CHECK(xxhash64(fox.data(), fox.size(), 0) == 0x0B242D361FDA71BCULL);
}

TEST_CASE("pack_gguf_to_m1pack and WeightPack::open preserve qwen35moe metadata, 16 KiB alignment, and bit-for-bit parity") {
    TempDir tmp("qwen35moe");
    const auto gguf_path = tmp.path / "qwen35moe.gguf";
    const auto m1pack_path = tmp.path / "qwen35moe.m1pack";

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::uint8_t seed;
        std::uint64_t offset = 0;
        std::uint64_t byte_size = 0;
    };

    std::vector<TensorSpec> specs = {
        {"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
        {"output_norm.weight", {256}, GgmlType::F32, 2},
        {"blk.0.attn_norm.weight", {256}, GgmlType::F32, 3},
        {"blk.0.ffn_gate_inp.weight", {256, 4}, GgmlType::F32, 4},
        {"blk.0.ffn_gate_shexp.weight", {256, 32}, GgmlType::Q8_0, 5},
        {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 6},
        {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 7},
        {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 8},
        {"blk.1.attn_norm.weight", {256}, GgmlType::F32, 9},
        {"blk.1.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 10},
        {"blk.1.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 11},
        {"blk.1.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 12},
        {"blk.40.ffn_gate_inp.weight", {256, 4}, GgmlType::BF16, 13}, // skipped
    };

    std::uint64_t rel_off = 0;
    for (auto& s : specs) {
        std::array<std::uint64_t, 4> d = {1, 1, 1, 1};
        for (std::size_t i = 0; i < s.dims.size(); ++i) d[i] = s.dims[i];
        s.byte_size = compute_tensor_bytes(d, static_cast<std::uint32_t>(s.dims.size()), s.type);
        s.offset = rel_off;
        rel_off = ((rel_off + s.byte_size + 31) / 32) * 32;
    }

    GgufBuilder b;
    b.write_header(3, specs.size(), 5);
    b.write_kv_string("general.architecture", "qwen35moe");
    b.write_kv_u32("qwen35moe.block_count", 3);
    b.write_kv_bool("tokenizer.ggml.add_bos_token", false);
    b.write_kv_string("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");
    b.write_kv_str_array("tokenizer.ggml.tokens", {"!", "\"", "#"});

    for (const auto& s : specs) {
        b.write_tensor_info(s.name, s.dims, s.type, s.offset);
    }
    b.pad_to(32);
    const std::uint64_t data_start = b.buf.size();
    for (const auto& s : specs) {
        b.pad_to(32);
        REQUIRE(b.buf.size() - data_start == s.offset);
        b.append_pattern(static_cast<std::size_t>(s.byte_size), s.seed);
    }

    {
        std::ofstream out(gguf_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.buf.data()), static_cast<std::streamsize>(b.buf.size()));
    }

    const PackResult res = pack_gguf_to_m1pack(gguf_path, m1pack_path, {.verify_after_write = true});
    CHECK(res.architecture == "qwen35moe");
    CHECK(res.layer_count == 2);
    CHECK(res.expert_count == 4);
    CHECK(res.dense_tensor_count == 6);
    CHECK(res.expert_extent_count == 8); // 2 layers * 4 experts

    const WeightPack wp = WeightPack::open(m1pack_path);
    CHECK(wp.is_m1pack() == true);
    CHECK(wp.format_version() == 2);
    CHECK(wp.architecture() == "qwen35moe");
    CHECK(wp.layer_count() == 2);
    CHECK(wp.expert_count() == 4);
    CHECK(wp.dense_region_offset() % kWeightPackPageSize == 0);
    CHECK(wp.dense_region_size() % kWeightPackPageSize == 0);
    CHECK(wp.expert_region_offset() % kWeightPackPageSize == 0);
    CHECK(wp.expert_region_size() % kWeightPackPageSize == 0);

    // Verbatim KV metadata preserved
    CHECK(wp.get_string("general.architecture") == "qwen35moe");
    CHECK(wp.get_u32("qwen35moe.block_count") == 3);
    CHECK(wp.get_bool("tokenizer.ggml.add_bos_token") == false);
    CHECK(wp.get_string("tokenizer.chat_template") == "{% for m in messages %}{{ m.content }}{% endfor %}");
    CHECK(wp.get_string_array("tokenizer.ggml.tokens") == std::vector<std::string>{"!", "\"", "#"});

    // Skipped blk.40 excluded
    CHECK(wp.find_dense_tensor("blk.40.ffn_gate_inp.weight") == nullptr);

    // Dense tensor bit-for-bit parity against source GGUF
    const GgufFile src = GgufFile::open(gguf_path);
    for (const auto& dt : wp.dense_tensors()) {
        const auto* src_t = src.find_tensor(dt.name);
        REQUIRE(src_t != nullptr);
        CHECK(dt.byte_size == src_t->byte_size);
        CHECK(dt.type == src_t->type);
        const auto expected = read_file_slice(gguf_path, src_t->file_offset, static_cast<std::size_t>(src_t->byte_size));
        const auto actual = read_file_slice(m1pack_path, dt.file_offset, static_cast<std::size_t>(dt.byte_size));
        CHECK(actual == expected);
    }

    // Expert extents: 16 KiB aligned, side-by-side gate/up/down, bit-for-bit parity
    for (std::uint32_t layer = 0; layer < 2; ++layer) {
        const auto* gate_t = src.find_tensor("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
        const auto* up_t = src.find_tensor("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
        const auto* down_t = src.find_tensor("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
        REQUIRE(gate_t != nullptr);
        REQUIRE(up_t != nullptr);
        REQUIRE(down_t != nullptr);
        const std::uint64_t g_sz = gate_t->byte_size / 4;
        const std::uint64_t u_sz = up_t->byte_size / 4;
        const std::uint64_t d_sz = down_t->byte_size / 4;

        for (std::uint32_t e = 0; e < 4; ++e) {
            const auto* ext = wp.find_expert(layer, e);
            REQUIRE(ext != nullptr);
            CHECK(ext->file_offset % kWeightPackPageSize == 0);
            CHECK(ext->aligned_size % kWeightPackPageSize == 0);
            CHECK(ext->is_fused_gate_up == false);
            CHECK(ext->gate_size == g_sz);
            CHECK(ext->up_size == u_sz);
            CHECK(ext->down_size == d_sz);

            std::vector<std::uint8_t> buf(static_cast<std::size_t>(ext->aligned_size));
            wp.read_expert(layer, e, buf.data(), buf.size());

            const auto exp_g = read_file_slice(gguf_path, gate_t->file_offset + e * g_sz, static_cast<std::size_t>(g_sz));
            const auto exp_u = read_file_slice(gguf_path, up_t->file_offset + e * u_sz, static_cast<std::size_t>(u_sz));
            const auto exp_d = read_file_slice(gguf_path, down_t->file_offset + e * d_sz, static_cast<std::size_t>(d_sz));

            CHECK(std::vector<std::uint8_t>(buf.begin() + ext->gate_offset, buf.begin() + ext->gate_offset + ext->gate_size) == exp_g);
            CHECK(std::vector<std::uint8_t>(buf.begin() + ext->up_offset, buf.begin() + ext->up_offset + ext->up_size) == exp_u);
            CHECK(std::vector<std::uint8_t>(buf.begin() + ext->down_offset, buf.begin() + ext->down_offset + ext->down_size) == exp_d);
        }
    }
}

TEST_CASE("qwen3next packs shared experts dense and routed experts as expert extents") {
    TempDir tmp("qwen3next_pack");
    const auto gguf_path = tmp.path / "qwen3next.gguf";
    const auto m1pack_path = tmp.path / "qwen3next.m1pack";

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::uint8_t seed;
        std::uint64_t offset = 0;
        std::uint64_t byte_size = 0;
    };

    // One hybrid layer: shared experts (dense) plus 2 routed experts.
    std::vector<TensorSpec> specs = {
        {"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
        {"blk.0.attn_norm.weight", {256}, GgmlType::F32, 2},
        {"blk.0.ffn_gate_inp.weight", {256, 2}, GgmlType::F32, 3},
        {"blk.0.ffn_gate_inp_shexp.weight", {256}, GgmlType::F32, 4},
        {"blk.0.ffn_gate_shexp.weight", {256, 32}, GgmlType::Q8_0, 5},
        {"blk.0.ffn_up_shexp.weight", {256, 32}, GgmlType::Q8_0, 6},
        {"blk.0.ffn_down_shexp.weight", {256, 32}, GgmlType::Q8_0, 7},
        {"blk.0.ffn_gate_exps.weight", {256, 32, 2}, GgmlType::IQ4_XS, 8},
        {"blk.0.ffn_up_exps.weight", {256, 32, 2}, GgmlType::IQ4_XS, 9},
        {"blk.0.ffn_down_exps.weight", {256, 32, 2}, GgmlType::IQ4_XS, 10},
    };

    std::uint64_t rel_off = 0;
    for (auto& s : specs) {
        std::array<std::uint64_t, 4> d = {1, 1, 1, 1};
        for (std::size_t i = 0; i < s.dims.size(); ++i) d[i] = s.dims[i];
        s.byte_size = compute_tensor_bytes(d, static_cast<std::uint32_t>(s.dims.size()), s.type);
        s.offset = rel_off;
        rel_off = ((rel_off + s.byte_size + 31) / 32) * 32;
    }

    GgufBuilder b;
    b.write_header(3, specs.size(), 2);
    b.write_kv_string("general.architecture", "qwen3next");
    b.write_kv_u32("qwen3next.block_count", 1);

    for (const auto& s : specs) {
        b.write_tensor_info(s.name, s.dims, s.type, s.offset);
    }
    b.pad_to(32);
    const std::uint64_t data_start = b.buf.size();
    for (const auto& s : specs) {
        b.pad_to(32);
        REQUIRE(b.buf.size() - data_start == s.offset);
        b.append_pattern(static_cast<std::size_t>(s.byte_size), s.seed);
    }

    {
        std::ofstream out(gguf_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.buf.data()), static_cast<std::streamsize>(b.buf.size()));
    }

    const PackResult res = pack_gguf_to_m1pack(gguf_path, m1pack_path, {.verify_after_write = true});
    CHECK(res.architecture == "qwen3next");
    CHECK(res.layer_count == 1);
    CHECK(res.expert_count == 2);
    CHECK(res.dense_tensor_count == 7);
    CHECK(res.expert_extent_count == 2);
    CHECK(verify_pack_bit_parity(gguf_path, m1pack_path));

    const WeightPack wp = WeightPack::open(m1pack_path);
    CHECK(wp.format_version() == 2);
    CHECK(wp.architecture() == "qwen3next");

    // Shared experts stay in the dense region; only routed experts stream.
    for (const char* name : {"blk.0.ffn_gate_inp_shexp.weight",
                             "blk.0.ffn_gate_shexp.weight",
                             "blk.0.ffn_up_shexp.weight",
                             "blk.0.ffn_down_shexp.weight"}) {
        CHECK(wp.find_dense_tensor(name) != nullptr);
    }
    for (const char* name : {"blk.0.ffn_gate_exps.weight",
                             "blk.0.ffn_up_exps.weight",
                             "blk.0.ffn_down_exps.weight"}) {
        CHECK(wp.find_dense_tensor(name) == nullptr);
    }
    for (std::uint32_t e = 0; e < 2; ++e) {
        CHECK(wp.find_expert(0, e) != nullptr);
    }
}

TEST_CASE("pack_gguf_to_m1pack handles gemma4 fused ffn_gate_up_exps and dense ffn_down_exps.scale") {
    TempDir tmp("gemma4_moe");
    const auto gguf_path = tmp.path / "gemma4.gguf";
    const auto m1pack_path = tmp.path / "gemma4.m1pack";

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::uint8_t seed;
        std::uint64_t offset = 0;
        std::uint64_t byte_size = 0;
    };

    std::vector<TensorSpec> specs = {
        {"token_embd.weight", {256, 4}, GgmlType::Q8_0, 21},
        {"blk.0.ffn_gate_inp.weight", {256, 4}, GgmlType::F32, 22},
        {"blk.0.ffn_down_exps.scale", {4}, GgmlType::F32, 23},
        {"blk.0.ffn_gate_up_exps.weight", {256, 4, 4}, GgmlType::IQ3_S, 24},
        {"blk.0.ffn_down_exps.weight", {256, 2, 4}, GgmlType::IQ4_NL, 25},
    };

    std::uint64_t rel_off = 0;
    for (auto& s : specs) {
        std::array<std::uint64_t, 4> d = {1, 1, 1, 1};
        for (std::size_t i = 0; i < s.dims.size(); ++i) d[i] = s.dims[i];
        s.byte_size = compute_tensor_bytes(d, static_cast<std::uint32_t>(s.dims.size()), s.type);
        s.offset = rel_off;
        rel_off = ((rel_off + s.byte_size + 31) / 32) * 32;
    }

    GgufBuilder b;
    b.write_header(3, specs.size(), 2);
    b.write_kv_string("general.architecture", "gemma4");
    b.write_kv_u32("gemma4.block_count", 1);
    for (const auto& s : specs) b.write_tensor_info(s.name, s.dims, s.type, s.offset);
    b.pad_to(32);
    for (const auto& s : specs) {
        b.pad_to(32);
        b.append_pattern(static_cast<std::size_t>(s.byte_size), s.seed);
    }
    {
        std::ofstream out(gguf_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.buf.data()), static_cast<std::streamsize>(b.buf.size()));
    }

    const PackResult res = pack_gguf_to_m1pack(gguf_path, m1pack_path, {.verify_after_write = true});
    CHECK(res.architecture == "gemma4");
    CHECK(res.layer_count == 1);
    CHECK(res.expert_count == 4);
    CHECK(res.dense_tensor_count == 3); // includes blk.0.ffn_down_exps.scale
    CHECK(res.expert_extent_count == 4);

    const WeightPack wp = WeightPack::open(m1pack_path);
    CHECK(wp.find_dense_tensor("blk.0.ffn_down_exps.scale") != nullptr);

    const GgufFile src = GgufFile::open(gguf_path);
    const auto* gu_t = src.find_tensor("blk.0.ffn_gate_up_exps.weight");
    const auto* d_t = src.find_tensor("blk.0.ffn_down_exps.weight");
    REQUIRE(gu_t != nullptr);
    REQUIRE(d_t != nullptr);
    const std::uint64_t gu_sz = gu_t->byte_size / 4;
    const std::uint64_t d_sz = d_t->byte_size / 4;

    for (std::uint32_t e = 0; e < 4; ++e) {
        const auto* ext = wp.find_expert(0, e);
        REQUIRE(ext != nullptr);
        CHECK(ext->is_fused_gate_up == true);
        CHECK(ext->gate_type == GgmlType::IQ3_S);
        CHECK(ext->down_type == GgmlType::IQ4_NL);
        CHECK(ext->gate_size == gu_sz);
        CHECK(ext->up_size == 0);
        CHECK(ext->down_size == d_sz);
        CHECK(ext->file_offset % kWeightPackPageSize == 0);
        CHECK(ext->aligned_size % kWeightPackPageSize == 0);

        std::vector<std::uint8_t> buf(static_cast<std::size_t>(ext->aligned_size));
        wp.read_expert(0, e, buf.data(), buf.size());
        const auto exp_gu = read_file_slice(gguf_path, gu_t->file_offset + e * gu_sz, static_cast<std::size_t>(gu_sz));
        const auto exp_d = read_file_slice(gguf_path, d_t->file_offset + e * d_sz, static_cast<std::size_t>(d_sz));
        CHECK(std::vector<std::uint8_t>(buf.begin() + ext->gate_offset, buf.begin() + ext->gate_offset + ext->gate_size) == exp_gu);
        CHECK(std::vector<std::uint8_t>(buf.begin() + ext->down_offset, buf.begin() + ext->down_offset + ext->down_size) == exp_d);
    }
}

TEST_CASE("WeightPack::open rejects corrupted header, dense table, expert table, magic, and version") {
    TempDir tmp("corrupt");
    const auto gguf_path = tmp.path / "small.gguf";
    const auto m1pack_path = tmp.path / "small.m1pack";

    const std::uint64_t dense_sz = compute_tensor_bytes({256}, 1, GgmlType::F32);
    const std::uint64_t exp_sz = compute_tensor_bytes({256, 2, 2}, 3, GgmlType::IQ4_XS);
    std::uint64_t off = 0;
    const std::uint64_t off_d = off; off = ((off + dense_sz + 31) / 32) * 32;
    const std::uint64_t off_gu = off; off = ((off + exp_sz + 31) / 32) * 32;
    const std::uint64_t off_dn = off;

    GgufBuilder b;
    b.write_header(3, 3, 1);
    b.write_kv_string("general.architecture", "gemma4");
    b.write_tensor_info("token_embd.weight", {256}, GgmlType::F32, off_d);
    b.write_tensor_info("blk.0.ffn_gate_up_exps.weight", {256, 2, 2}, GgmlType::IQ4_XS, off_gu);
    b.write_tensor_info("blk.0.ffn_down_exps.weight", {256, 2, 2}, GgmlType::IQ4_XS, off_dn);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(dense_sz), 1);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(exp_sz), 2);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(exp_sz), 3);
    {
        std::ofstream out(gguf_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.buf.data()), static_cast<std::streamsize>(b.buf.size()));
    }

    (void)pack_gguf_to_m1pack(gguf_path, m1pack_path);
    const std::vector<std::uint8_t> clean =
        read_file_slice(m1pack_path, 0, static_cast<std::size_t>(std::filesystem::file_size(m1pack_path)));

    auto write_and_expect_throw = [&](std::size_t flip_offset, std::uint8_t xor_mask) {
        std::vector<std::uint8_t> bad = clean;
        bad[flip_offset] ^= xor_mask;
        const auto bad_path = tmp.path / "bad.m1pack";
        {
            std::ofstream out(bad_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bad.data()), static_cast<std::streamsize>(bad.size()));
        }
        CHECK_THROWS_AS(WeightPack::open(bad_path), WeightPackError);
    };

    // Bad magic (offset 0), bad version (offset 4), corrupted header field (offset 56 = layer_count)
    write_and_expect_throw(0, 0x01);
    write_and_expect_throw(4, 0x02);
    write_and_expect_throw(56, 0x01);

    // Corrupted dense table (starts at 2 * 16384 = 32768 since kv_blob fits in 1 page)
    write_and_expect_throw(2 * kWeightPackPageSize, 0x01);
    // Corrupted expert table (starts right after 1 M1PackDenseEntry = 184 bytes)
    write_and_expect_throw(2 * kWeightPackPageSize + 184, 0x01);
}

TEST_CASE("WeightPack::open transparently falls back to raw .gguf files") {
    TempDir tmp("gguf_fallback");
    const auto gguf_path = tmp.path / "raw.gguf";

    const std::uint64_t dense_sz = compute_tensor_bytes({256}, 1, GgmlType::F32);
    const std::uint64_t exp_sz = compute_tensor_bytes({256, 2, 2}, 3, GgmlType::IQ4_XS);
    std::uint64_t off = 0;
    const std::uint64_t off_d = off; off = ((off + dense_sz + 31) / 32) * 32;
    const std::uint64_t off_g = off; off = ((off + exp_sz + 31) / 32) * 32;
    const std::uint64_t off_u = off; off = ((off + exp_sz + 31) / 32) * 32;
    const std::uint64_t off_dn = off;

    GgufBuilder b;
    b.write_header(3, 4, 2);
    b.write_kv_string("general.architecture", "qwen35moe");
    b.write_kv_string("tokenizer.chat_template", "raw-template");
    b.write_tensor_info("token_embd.weight", {256}, GgmlType::F32, off_d);
    b.write_tensor_info("blk.0.ffn_gate_exps.weight", {256, 2, 2}, GgmlType::IQ4_XS, off_g);
    b.write_tensor_info("blk.0.ffn_up_exps.weight", {256, 2, 2}, GgmlType::IQ4_XS, off_u);
    b.write_tensor_info("blk.0.ffn_down_exps.weight", {256, 2, 2}, GgmlType::IQ4_XS, off_dn);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(dense_sz), 31);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(exp_sz), 32);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(exp_sz), 33);
    b.pad_to(32);
    b.append_pattern(static_cast<std::size_t>(exp_sz), 34);
    {
        std::ofstream out(gguf_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.buf.data()), static_cast<std::streamsize>(b.buf.size()));
    }

    const WeightPack wp = WeightPack::open(gguf_path);
    CHECK(wp.is_m1pack() == false);
    CHECK(wp.architecture() == "qwen35moe");
    CHECK(wp.layer_count() == 1);
    CHECK(wp.expert_count() == 2);
    CHECK(wp.get_string("tokenizer.chat_template") == "raw-template");
    CHECK(wp.dense_tensors().size() == 1);

    const GgufFile src = GgufFile::open(gguf_path);
    const auto* dt = wp.find_dense_tensor("token_embd.weight");
    const auto* src_dt = src.find_tensor("token_embd.weight");
    REQUIRE(dt != nullptr);
    REQUIRE(src_dt != nullptr);
    CHECK(read_file_slice(gguf_path, dt->file_offset, static_cast<std::size_t>(dt->byte_size)) ==
          read_file_slice(gguf_path, src_dt->file_offset, static_cast<std::size_t>(src_dt->byte_size)));

    const auto* gate_t = src.find_tensor("blk.0.ffn_gate_exps.weight");
    const auto* up_t = src.find_tensor("blk.0.ffn_up_exps.weight");
    const auto* down_t = src.find_tensor("blk.0.ffn_down_exps.weight");
    const std::uint64_t slice_sz = exp_sz / 2;

    for (std::uint32_t e = 0; e < 2; ++e) {
        const auto* ext = wp.find_expert(0, e);
        REQUIRE(ext != nullptr);
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(ext->payload_size));
        wp.read_expert(0, e, buf.data(), buf.size());
        CHECK(std::vector<std::uint8_t>(buf.begin() + ext->gate_offset, buf.begin() + ext->gate_offset + ext->gate_size) ==
              read_file_slice(gguf_path, gate_t->file_offset + e * slice_sz, static_cast<std::size_t>(slice_sz)));
        CHECK(std::vector<std::uint8_t>(buf.begin() + ext->up_offset, buf.begin() + ext->up_offset + ext->up_size) ==
              read_file_slice(gguf_path, up_t->file_offset + e * slice_sz, static_cast<std::size_t>(slice_sz)));
        CHECK(std::vector<std::uint8_t>(buf.begin() + ext->down_offset, buf.begin() + ext->down_offset + ext->down_size) ==
              read_file_slice(gguf_path, down_t->file_offset + e * slice_sz, static_cast<std::size_t>(slice_sz)));
    }
}

struct ShardTensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    GgmlType type;
    std::uint8_t seed;
    std::uint64_t offset = 0;
    std::uint64_t byte_size = 0;
};

void write_split_shard(const std::filesystem::path& path,
                       std::uint32_t split_no,
                       std::vector<ShardTensorSpec> specs,
                       std::uint32_t total_tensors,
                       bool with_arch,
                       std::string_view arch = "qwen35moe") {
    std::uint64_t rel = 0;
    for (auto& s : specs) {
        std::array<std::uint64_t, 4> d = {1, 1, 1, 1};
        for (std::size_t i = 0; i < s.dims.size(); ++i) d[i] = s.dims[i];
        s.byte_size = compute_tensor_bytes(d, static_cast<std::uint32_t>(s.dims.size()), s.type);
        s.offset = rel;
        rel = ((rel + s.byte_size + 31) / 32) * 32;
    }

    GgufBuilder b;
    b.write_header(3, specs.size(), with_arch ? 7 : 3);
    if (with_arch) {
        b.write_kv_string("general.architecture", arch);
        b.write_kv_u32(std::string(arch) + ".block_count", 1);
        b.write_kv_u32(std::string(arch) + ".expert_count", 4);
        b.write_kv_str_array("tokenizer.ggml.tokens", {"a"});
    }
    b.write_kv_u32("split.no", split_no);
    b.write_kv_u32("split.count", 2);
    b.write_kv_u32("split.tensors.count", total_tensors);
    for (const auto& s : specs) {
        b.write_tensor_info(s.name, s.dims, s.type, s.offset);
    }
    b.pad_to(32);
    const std::uint64_t data_start = b.buf.size();
    for (const auto& s : specs) {
        b.pad_to(32);
        REQUIRE(b.buf.size() - data_start == s.offset);
        b.append_pattern(static_cast<std::size_t>(s.byte_size), s.seed);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.buf.data()),
              static_cast<std::streamsize>(b.buf.size()));
}

TEST_CASE("pack_gguf_to_m1pack reads split-GGUF tensors from their owning shard") {
    TempDir tmp("split_pack");
    const auto shard0_path = tmp.path / "split-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "split-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "split.m1pack";

    write_split_shard(shard0_path, 0,
                {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
                 {"blk.0.ffn_gate_inp.weight", {256}, GgmlType::F32, 2},
                 {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 3},
                 {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 4},
                 {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 5}},
                6, true);
    write_split_shard(shard1_path, 1,
                {{"output_norm.weight", {256}, GgmlType::F32, 9}},
                6, false);

    const PackResult res = pack_gguf_to_m1pack(shard0_path, m1pack_path,
                                               {.verify_after_write = true});
    CHECK(res.dense_tensor_count == 3);
    CHECK(res.expert_extent_count == 4);

    const WeightPack wp = WeightPack::open(m1pack_path);
    const auto* out_norm = wp.find_dense_tensor("output_norm.weight");
    REQUIRE(out_norm != nullptr);

    // The tensor lives in shard 2; packing must have read it from that shard.
    const GgufFile src = GgufFile::open(shard0_path);
    const auto* src_out_norm = src.find_tensor("output_norm.weight");
    REQUIRE(src_out_norm != nullptr);
    CHECK(src_out_norm->shard == 1);
    CHECK(read_file_slice(m1pack_path, out_norm->file_offset,
                          static_cast<std::size_t>(out_norm->byte_size)) ==
          read_file_slice(shard1_path, src_out_norm->file_offset,
                          static_cast<std::size_t>(src_out_norm->byte_size)));
}

TEST_CASE("pack_gguf_to_m1pack streams the PLE table into its own 16 KiB-aligned region") {
    TempDir tmp("ple_region");
    const auto shard0_path = tmp.path / "ple-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "ple-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "ple.m1pack";

    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
                       {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 2},
                       {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 3},
                       {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 4}},
                      6, true, "qwen4exp");
    write_split_shard(shard1_path, 1,
                      {{"output_norm.weight", {256}, GgmlType::F32, 9},
                       {"per_layer_token_embd.weight", {32, 300}, GgmlType::IQ4_NL, 10}},
                      6, false);

    const PackResult res = pack_gguf_to_m1pack(shard0_path, m1pack_path,
                                              {.verify_after_write = true});
    CHECK(res.ple_extent_count == 1);
    CHECK(res.ple_region_size % kWeightPackPageSize == 0);

    const WeightPack wp = WeightPack::open(m1pack_path);
    CHECK(wp.is_m1pack() == true);
    CHECK(wp.format_version() == 2); // PLE extent table + streamed region are v2
    CHECK(wp.ple_region_offset() % kWeightPackPageSize == 0);
    CHECK(wp.ple_region_size() % kWeightPackPageSize == 0);
    CHECK(wp.ple_region_offset() >= wp.expert_region_offset() + wp.expert_region_size());

    // The PLE table is no longer part of the pinned dense region.
    CHECK(wp.find_dense_tensor("per_layer_token_embd.weight") == nullptr);
    CHECK(wp.dense_tensors().size() == 2); // token_embd (shard 0) + output_norm (shard 1)

    const auto* ext = wp.find_ple("per_layer_token_embd.weight");
    REQUIRE(ext != nullptr);
    CHECK(ext->file_offset == wp.ple_region_offset());
    CHECK(ext->file_offset % kWeightPackPageSize == 0);
    CHECK(ext->aligned_size % kWeightPackPageSize == 0);
    CHECK(ext->aligned_size ==
          ((ext->payload_size + kWeightPackPageSize - 1) / kWeightPackPageSize) *
              kWeightPackPageSize);
    CHECK(ext->type == GgmlType::IQ4_NL);
    CHECK(ext->dims[0] == 32);
    CHECK(ext->dims[1] == 300);

    const GgufFile src = GgufFile::open(shard0_path);
    const auto* src_t = src.find_tensor("per_layer_token_embd.weight");
    REQUIRE(src_t != nullptr);
    CHECK(src_t->shard == 1);
    CHECK(ext->payload_size == src_t->byte_size);

    std::vector<std::uint8_t> packed(static_cast<std::size_t>(ext->aligned_size));
    wp.read_ple(ext->name, packed.data(), packed.size());
    const auto expected = read_file_slice(shard1_path, src_t->file_offset,
                                          static_cast<std::size_t>(src_t->byte_size));
    CHECK(std::vector<std::uint8_t>(packed.begin(), packed.begin() + expected.size()) == expected);
    CHECK(std::all_of(packed.begin() + static_cast<std::ptrdiff_t>(expected.size()),
                      packed.end(), [](std::uint8_t v) { return v == 0; }));
}

TEST_CASE("verify_pack_bit_parity confirms PLE extents bit-for-bit") {
    TempDir tmp("verify_ple_parity");
    const auto shard0_path = tmp.path / "verify-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "verify-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "verify.m1pack";

    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
                       {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 2},
                       {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 3},
                       {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 4}},
                      6, true, "qwen4exp");
    write_split_shard(shard1_path, 1,
                      {{"output_norm.weight", {256}, GgmlType::F32, 9},
                       {"per_layer_token_embd.weight", {32, 300}, GgmlType::IQ4_NL, 10}},
                      6, false);
    (void)pack_gguf_to_m1pack(shard0_path, m1pack_path);

    CHECK(verify_pack_bit_parity(shard0_path, m1pack_path));

    const WeightPack wp = WeightPack::open(m1pack_path);
    const auto* ext = wp.find_ple("per_layer_token_embd.weight");
    REQUIRE(ext != nullptr);
    REQUIRE(ext->aligned_size > ext->payload_size);

    auto patch_byte = [&](std::uint64_t offset, std::uint8_t value) {
        std::fstream f(m1pack_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(f.good());
        f.seekp(static_cast<std::streamoff>(offset));
        f.write(reinterpret_cast<const char*>(&value), 1);
        REQUIRE(f.good());
    };

    const std::uint8_t original = read_file_slice(m1pack_path, ext->file_offset, 1)[0];

    // One flipped payload byte must fail the PLE extent check.
    patch_byte(ext->file_offset, static_cast<std::uint8_t>(original ^ 0x5A));
    CHECK_FALSE(verify_pack_bit_parity(shard0_path, m1pack_path));

    // Restoring it brings the pack back to parity.
    patch_byte(ext->file_offset, original);
    CHECK(verify_pack_bit_parity(shard0_path, m1pack_path));

    // The alignment padding inside the extent is part of the PLE region and
    // must stay zero.
    patch_byte(ext->file_offset + ext->payload_size, 0xA5);
    CHECK_FALSE(verify_pack_bit_parity(shard0_path, m1pack_path));
}

void patch_u32(const std::filesystem::path& path, std::uint64_t offset, std::uint32_t value) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(f.good());
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(reinterpret_cast<const char*>(&value), sizeof(value));
    REQUIRE(f.good());
}

std::string open_error(const std::filesystem::path& path) {
    try {
        (void)WeightPack::open(path);
    } catch (const WeightPackError& e) {
        return e.what();
    }
    return {};
}

TEST_CASE("WeightPack::open rejects a pre-v2 pack with a repack error naming its version") {
    TempDir tmp("old_pack_version");
    const auto shard0_path = tmp.path / "old-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "old-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "old.m1pack";

    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1}}, 2, true);
    write_split_shard(shard1_path, 1, {{"output_norm.weight", {256}, GgmlType::F32, 9}}, 2,
                      false);
    (void)pack_gguf_to_m1pack(shard0_path, m1pack_path);

    // Pretend this pack was written before the PLE extent table existed.
    patch_u32(m1pack_path, 4, 1);

    const std::string err = open_error(m1pack_path);
    REQUIRE(!err.empty());
    CHECK(err.find("format_version 1") != std::string::npos);
    CHECK(err.find("expected 2") != std::string::npos);
    CHECK(err.find("m1infer pack") != std::string::npos);
}

TEST_CASE("WeightPack::open rejects a wrong-version header before parsing its tables") {
    TempDir tmp("wrong_version_order");
    const auto shard0_path = tmp.path / "order-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "order-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "order.m1pack";

    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1}}, 2, true);
    write_split_shard(shard1_path, 1, {{"output_norm.weight", {256}, GgmlType::F32, 9}}, 2,
                      false);
    (void)pack_gguf_to_m1pack(shard0_path, m1pack_path);

    // Keep only the 16 KiB header page: any parse past the version check would
    // report a file-size or index-table error instead.
    std::filesystem::resize_file(m1pack_path, kWeightPackPageSize);

    patch_u32(m1pack_path, 4, 1); // older pack
    std::string err = open_error(m1pack_path);
    REQUIRE(!err.empty());
    CHECK(err.find("format_version 1") != std::string::npos);
    CHECK(err.find("file size") == std::string::npos);

    patch_u32(m1pack_path, 4, 0); // never a valid pack version
    err = open_error(m1pack_path);
    REQUIRE(!err.empty());
    CHECK(err.find("format_version 0") != std::string::npos);

    patch_u32(m1pack_path, 4, 3); // newer than this build understands
    err = open_error(m1pack_path);
    REQUIRE(!err.empty());
    CHECK(err.find("format_version 3") != std::string::npos);
    CHECK(err.find("file size") == std::string::npos);
}

TEST_CASE("WeightPack::open falls back to a raw split GGUF with shard-aware tensors") {
    TempDir tmp("raw_split_fallback");
    const auto shard0_path = tmp.path / "raw-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "raw-00002-of-00002.gguf";

    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1}},
                      6, true, "qwen4exp");
    write_split_shard(shard1_path, 1,
                      {{"output_norm.weight", {256}, GgmlType::F32, 9},
                       {"per_layer_token_embd.weight", {32, 300}, GgmlType::IQ4_NL, 10},
                       {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 2},
                       {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 3},
                       {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 4}},
                      6, false);

    const WeightPack wp = WeightPack::open(shard0_path);
    CHECK(wp.is_m1pack() == false);
    CHECK(wp.shard_count() == 2);
    CHECK(wp.shard_path(1) == shard1_path);

    const GgufFile src = GgufFile::open(shard0_path);
    const auto* out_norm = wp.find_dense_tensor("output_norm.weight");
    REQUIRE(out_norm != nullptr);
    CHECK(out_norm->shard == 1);

    // The PLE table is exposed through the PLE extent even without a pack.
    const auto* ple = wp.find_ple("per_layer_token_embd.weight");
    REQUIRE(ple != nullptr);
    CHECK(ple->shard == 1);
    const auto* src_ple = src.find_tensor("per_layer_token_embd.weight");
    REQUIRE(src_ple != nullptr);
    CHECK(ple->file_offset == src_ple->file_offset);
    CHECK(ple->payload_size == src_ple->byte_size);
    std::vector<std::uint8_t> ple_buf(static_cast<std::size_t>(ple->payload_size));
    wp.read_ple(ple->name, ple_buf.data(), ple_buf.size());
    CHECK(ple_buf == read_file_slice(shard1_path, src_ple->file_offset,
                                    static_cast<std::size_t>(src_ple->byte_size)));

    // Expert slices also come from their owning shard in raw fallback mode.
    const auto* gate_t = src.find_tensor("blk.0.ffn_gate_exps.weight");
    REQUIRE(gate_t != nullptr);
    CHECK(gate_t->shard == 1);
    const auto* ext = wp.find_expert(0, 0);
    REQUIRE(ext != nullptr);
    std::vector<std::uint8_t> expert_buf(static_cast<std::size_t>(ext->payload_size));
    wp.read_expert(0, 0, expert_buf.data(), expert_buf.size());
    CHECK(std::vector<std::uint8_t>(expert_buf.begin() + ext->gate_offset,
                                   expert_buf.begin() + ext->gate_offset + ext->gate_size) ==
          read_file_slice(shard1_path, gate_t->file_offset,
                          static_cast<std::size_t>(ext->gate_size)));
}

TEST_CASE("GgufFile and WeightPack expose one tensor descriptor type") {
    using GgufTensor = std::decay_t<decltype(std::declval<const GgufFile&>().tensors()[0])>;
    using PackTensor = std::decay_t<decltype(std::declval<const WeightPack&>().dense_tensors()[0])>;
    static_assert(std::is_same_v<GgufTensor, PackTensor>);
    static_assert(std::is_same_v<GgufTensor, TensorDescriptor>);
}

TEST_CASE("pread_exact_with chunks reads at max_chunk, retries EINTR and short reads") {
    CHECK(kMaxPreadChunkBytes == static_cast<std::uint64_t>(std::numeric_limits<int>::max()));

    constexpr std::uint64_t kBaseOffset = 1000;
    constexpr std::size_t kTotalBytes = 40;
    constexpr std::uint64_t kMaxChunk = 13;

    std::vector<std::uint8_t> source(kTotalBytes);
    for (std::size_t i = 0; i < kTotalBytes; ++i) {
        source[i] = static_cast<std::uint8_t>(i * 7 + 3);
    }

    struct Call {
        off_t offset;
        std::size_t count;
    };
    std::vector<Call> calls;
    std::size_t call_idx = 0;
    std::vector<std::uint8_t> dst(kTotalBytes, 0);

    const bool ok = pread_exact_with(
        [&](void* buf, std::size_t count, off_t offset) -> ssize_t {
            calls.push_back({offset, count});
            const std::size_t step = call_idx++;
            // Simulate EINTR on the second call (retry same offset & count).
            if (step == 1) {
                errno = EINTR;
                return -1;
            }
            // Verify offset is in bounds and count never exceeds max_chunk.
            REQUIRE(count <= kMaxChunk);
            REQUIRE(offset >= static_cast<off_t>(kBaseOffset));
            const std::size_t src_off = static_cast<std::size_t>(offset - static_cast<off_t>(kBaseOffset));
            REQUIRE(src_off + count <= kTotalBytes);
            // Simulate short read on calls 0 and 2.
            const std::size_t deliver = (step == 0) ? 5 : (step == 2) ? 3 : count;
            std::memcpy(buf, source.data() + src_off, deliver);
            return static_cast<ssize_t>(deliver);
        },
        dst.data(), kTotalBytes, kBaseOffset, kMaxChunk);

    REQUIRE(ok);
    CHECK(dst == source);
    // Expected call sequence (offset, count):
    // 0: (1000, 13) -> short read 5
    // 1: (1005, 13) -> EINTR
    // 2: (1005, 13) -> short read 3
    // 3: (1008, 13) -> 13
    // 4: (1021, 13) -> 13
    // 5: (1034,  6) -> 6
    REQUIRE(calls.size() == 6);
    CHECK(calls[0].offset == 1000);
    CHECK(calls[0].count == 13);
    CHECK(calls[1].offset == 1005);
    CHECK(calls[1].count == 13);
    CHECK(calls[2].offset == 1005);
    CHECK(calls[2].count == 13);
    CHECK(calls[3].offset == 1008);
    CHECK(calls[3].count == 13);
    CHECK(calls[4].offset == 1021);
    CHECK(calls[4].count == 13);
    CHECK(calls[5].offset == 1034);
    CHECK(calls[5].count == 6);

    // Unexpected EOF returns false.
    CHECK_FALSE(pread_exact_with(
        [](void*, std::size_t, off_t) -> ssize_t { return 0; },
        dst.data(), 8, 0, 4));

    // Non-EINTR error returns false and preserves errno.
    errno = 0;
    CHECK_FALSE(pread_exact_with(
        [](void*, std::size_t, off_t) -> ssize_t {
            errno = EIO;
            return -1;
        },
        dst.data(), 8, 0, 4));
    CHECK(errno == EIO);
}

TEST_CASE("verify_pack_bit_parity streams multi-chunk PLE extents across 4 MiB boundary") {
    TempDir tmp("verify_ple_stream");
    const auto shard0_path = tmp.path / "verify-stream-00001-of-00002.gguf";
    const auto shard1_path = tmp.path / "verify-stream-00002-of-00002.gguf";
    const auto m1pack_path = tmp.path / "verify-stream.m1pack";

    // IQ4_NL has 18 bytes per 32-element block; 240000 * 18 = 4,320,000 bytes (> 4 MiB).
    write_split_shard(shard0_path, 0,
                      {{"token_embd.weight", {256, 4}, GgmlType::IQ4_XS, 1},
                       {"blk.0.ffn_gate_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 2},
                       {"blk.0.ffn_up_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 3},
                       {"blk.0.ffn_down_exps.weight", {256, 32, 4}, GgmlType::IQ4_XS, 4}},
                      6, true, "qwen4exp");
    write_split_shard(shard1_path, 1,
                      {{"output_norm.weight", {256}, GgmlType::F32, 9},
                       {"per_layer_token_embd.weight", {32, 240000}, GgmlType::IQ4_NL, 10}},
                      6, false);
    (void)pack_gguf_to_m1pack(shard0_path, m1pack_path);

    const WeightPack wp = WeightPack::open(m1pack_path);
    const auto* ext = wp.find_ple("per_layer_token_embd.weight");
    REQUIRE(ext != nullptr);
    REQUIRE(ext->payload_size > 4ULL * 1024 * 1024);
    REQUIRE(ext->aligned_size > ext->payload_size);

    CHECK(verify_pack_bit_parity(shard0_path, m1pack_path));

    auto patch_byte = [&](std::uint64_t offset, std::uint8_t value) {
        std::fstream f(m1pack_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(f.good());
        f.seekp(static_cast<std::streamoff>(offset));
        f.write(reinterpret_cast<const char*>(&value), 1);
        REQUIRE(f.good());
    };

    // Flip a byte in the second 4 MiB chunk.
    const std::uint64_t second_chunk_off = ext->file_offset + 4ULL * 1024 * 1024 + 17;
    const std::uint8_t orig = read_file_slice(m1pack_path, second_chunk_off, 1)[0];
    patch_byte(second_chunk_off, static_cast<std::uint8_t>(orig ^ 0xA5));
    CHECK_FALSE(verify_pack_bit_parity(shard0_path, m1pack_path));

    patch_byte(second_chunk_off, orig);
    CHECK(verify_pack_bit_parity(shard0_path, m1pack_path));

    // Flip a byte in the alignment padding past the second chunk.
    patch_byte(ext->file_offset + ext->payload_size + 7, 0x5A);
    CHECK_FALSE(verify_pack_bit_parity(shard0_path, m1pack_path));
}

TEST_CASE("is_eligible_for_shared_q8 filters norms, biases, routers, and embeddings (#347)") {
    auto make_td = [](const char* name, std::uint32_t n_dims, std::uint64_t ne0,
                      std::uint64_t ne1, GgmlType type, std::uint64_t bytes) {
        TensorDescriptor td;
        td.name = name;
        td.n_dims = n_dims;
        td.dims = {ne0, ne1, 1, 1};
        td.type = type;
        td.byte_size = bytes;
        return td;
    };

    const std::uint64_t big = 512ULL * 1024ULL;
    CHECK(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.weight", 2, 512, 512, GgmlType::F16, big)));
    CHECK(is_eligible_for_shared_q8(
        make_td("blk.0.ffn_gate_shexp.weight", 2, 512, 512, GgmlType::BF16, big)));
    CHECK(is_eligible_for_shared_q8(
        make_td("per_layer_model_proj.weight", 2, 512, 512, GgmlType::BF16, big)));

    // Excluded categories.
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_norm.weight", 2, 512, 512, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.bias", 2, 512, 512, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.ffn_gate_inp.weight", 2, 512, 512, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("token_embd.weight", 2, 512, 512, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.weight", 2, 512, 512, GgmlType::Q8_0, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.weight", 1, 512, 1, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.weight", 2, 500, 512, GgmlType::F16, big)));
    CHECK_FALSE(is_eligible_for_shared_q8(
        make_td("blk.0.attn_q.weight", 2, 512, 512, GgmlType::F16, 1024)));
}

TEST_CASE("quantize_16bit_to_q8_0 cosine >= 0.999 for F16 and BF16 (#347)") {
    constexpr std::size_t n = 4096;
    auto check_type = [&](GgmlType type) {
        std::vector<std::uint16_t> src(n);
        std::vector<float> ref(n);
        for (std::size_t i = 0; i < n; ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.137f) * 0.5f +
                            std::cos(static_cast<float>(i) * 0.031f) * 0.25f;
            if (type == GgmlType::F16) {
                __fp16 h = static_cast<__fp16>(v);
                std::memcpy(&src[i], &h, 2);
                ref[i] = static_cast<float>(h);
            } else {
                std::uint32_t f32_bits = 0;
                std::memcpy(&f32_bits, &v, 4);
                src[i] = static_cast<std::uint16_t>(f32_bits >> 16);
                const std::uint32_t round_bits = static_cast<std::uint32_t>(src[i]) << 16;
                std::memcpy(&ref[i], &round_bits, 4);
            }
        }
        const auto q8 = quantize_16bit_to_q8_0(src.data(), n, type);
        REQUIRE(q8.size() == (n / 32u) * 34u);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t b = 0; b < n / 32u; ++b) {
            __fp16 d_h;
            std::memcpy(&d_h, q8.data() + b * 34u, 2);
            const float d = static_cast<float>(d_h);
            const auto* q = reinterpret_cast<const std::int8_t*>(q8.data() + b * 34u + 2u);
            for (std::size_t i = 0; i < 32u; ++i) {
                const float dq = d * static_cast<float>(q[i]);
                const float r = ref[b * 32u + i];
                dot += static_cast<double>(dq) * static_cast<double>(r);
                na += static_cast<double>(dq) * static_cast<double>(dq);
                nb += static_cast<double>(r) * static_cast<double>(r);
            }
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        CHECK(cos_sim >= 0.999);
    };
    check_type(GgmlType::F16);
    check_type(GgmlType::BF16);
}

TEST_CASE("pack_gguf_to_m1pack opt-in --quantize-shared-q8 round-trip and verify (#347)") {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "m1infer_shared_q8_test";
    std::error_code mk_ec;
    std::filesystem::remove_all(tmp_dir, mk_ec);
    std::filesystem::create_directories(tmp_dir);
    const auto gguf_path = tmp_dir / "model.gguf";
    const auto lossless_path = tmp_dir / "lossless.m1pack";
    const auto q8_path = tmp_dir / "q8.m1pack";

    // Build a minimal GGUF with one eligible F16 tensor, one eligible BF16 tensor,
    // and one norm tensor (must stay F32) + one router tensor (must stay F16).
    const std::uint64_t rows = 512, cols = 256; // 256 KiB each in F16/BF16
    GgufBuilder b;
    b.write_header(3, 4, 2);
    b.write_kv_string("general.architecture", "qwen4exp");
    b.write_kv_u32("qwen4exp.block_count", 1);

    const std::uint64_t sz_big = rows * cols * 2;
    const std::uint64_t sz_norm = cols * 4;
    std::uint64_t off = 0;
    b.write_tensor_info("blk.0.attn_q.weight", {cols, rows}, GgmlType::F16, off);
    off = ((off + sz_big + 31) / 32) * 32;
    b.write_tensor_info("blk.0.ffn_gate_shexp.weight", {cols, rows}, GgmlType::BF16, off);
    off = ((off + sz_big + 31) / 32) * 32;
    b.write_tensor_info("blk.0.attn_norm.weight", {cols}, GgmlType::F32, off);
    off = ((off + sz_norm + 31) / 32) * 32;
    b.write_tensor_info("blk.0.ffn_gate_inp.weight", {cols, rows}, GgmlType::F16, off);
    b.pad_to(32);

    auto append_pattern = [&](std::uint64_t bytes, std::uint8_t seed) {
        for (std::uint64_t i = 0; i < bytes; ++i) {
            b.buf.push_back(static_cast<std::uint8_t>((i * 17u + seed) & 0x7Fu));
        }
        b.pad_to(32);
    };
    append_pattern(sz_big, 3);
    append_pattern(sz_big, 11);
    append_pattern(sz_norm, 23);
    append_pattern(sz_big, 37);
    {
        std::ofstream f(gguf_path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(b.buf.data()),
                static_cast<std::streamsize>(b.buf.size()));
    }

    // Default pack is lossless (ADR-0003).
    const PackResult r_lossless = pack_gguf_to_m1pack(gguf_path, lossless_path);
    CHECK(r_lossless.downcast_tensor_count == 0);
    CHECK(r_lossless.downcast_bytes_saved == 0);
    CHECK(verify_pack_bit_parity(gguf_path, lossless_path));

    // Opt-in Q8_0 pack downcasts only the 2 eligible tensors.
    PackOptions opts;
    opts.verify_after_write = true;
    opts.quantize_shared_q8 = true;
    opts.quantize_shared_min_bytes = 256ULL * 1024ULL;
    const PackResult r_q8 = pack_gguf_to_m1pack(gguf_path, q8_path, opts);
    CHECK(r_q8.downcast_tensor_count == 2);
    CHECK(r_q8.downcast_bytes_saved > 0);
    CHECK(verify_pack_bit_parity(gguf_path, q8_path));

    const WeightPack wp = WeightPack::open(q8_path);
    REQUIRE(wp.find_dense_tensor("blk.0.attn_q.weight") != nullptr);
    CHECK(wp.find_dense_tensor("blk.0.attn_q.weight")->type == GgmlType::Q8_0);
    REQUIRE(wp.find_dense_tensor("blk.0.ffn_gate_shexp.weight") != nullptr);
    CHECK(wp.find_dense_tensor("blk.0.ffn_gate_shexp.weight")->type == GgmlType::Q8_0);
    REQUIRE(wp.find_dense_tensor("blk.0.attn_norm.weight") != nullptr);
    CHECK(wp.find_dense_tensor("blk.0.attn_norm.weight")->type == GgmlType::F32);
    REQUIRE(wp.find_dense_tensor("blk.0.ffn_gate_inp.weight") != nullptr);
    CHECK(wp.find_dense_tensor("blk.0.ffn_gate_inp.weight")->type == GgmlType::F16);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace
