#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/ram_resident_loader.hpp>

#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace m1infer::weights;

class GgufBuilder {
public:
    void write_u32(std::uint32_t v) { append(&v, sizeof(v)); }
    void write_u64(std::uint64_t v) { append(&v, sizeof(v)); }
    void write_str(std::string_view s) {
        write_u64(s.size());
        append(s.data(), s.size());
    }
    void write_header(std::uint32_t version, std::uint64_t tc, std::uint64_t kvc) {
        append("GGUF", 4);
        write_u32(version);
        write_u64(tc);
        write_u64(kvc);
    }
    void write_kv_string(std::string_view k, std::string_view v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(GgufKvType::String));
        write_str(v);
    }
    void write_tensor_info(std::string_view name,
                           const std::vector<std::uint64_t>& dims,
                           GgmlType type,
                           std::uint64_t offset) {
        write_str(name);
        write_u32(static_cast<std::uint32_t>(dims.size()));
        for (auto d : dims) write_u64(d);
        write_u32(static_cast<std::uint32_t>(type));
        write_u64(offset);
    }
    void pad_to(std::size_t alignment) {
        while (buf.size() % alignment != 0) buf.push_back(0);
    }
    void append_bytes(const std::vector<std::uint8_t>& data) {
        buf.insert(buf.end(), data.begin(), data.end());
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
    TempFile(std::string_view name, const std::vector<std::uint8_t>& data) {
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

TEST_CASE("GgufFile and WeightPack are both WeightSource adapters") {
    static_assert(std::is_base_of_v<WeightSource, GgufFile>);
    static_assert(std::is_base_of_v<WeightSource, WeightPack>);
}

TEST_CASE("compute_ram_resident_budget partitions ceiling into weights, scratch, and 100% remaining prefix state") {
    MemoryLedger ledger(13.5);
    const std::uint64_t weights = 2710ULL * 1024 * 1024;
    const std::uint64_t scratch = 512ULL * 1024 * 1024;

    const auto budget = compute_ram_resident_budget(ledger, weights, scratch);
    CHECK(budget.ceiling_bytes == ledger.ceiling_bytes());
    CHECK(budget.weights_bytes == page_align(weights));
    CHECK(budget.scratch_bytes == page_align(scratch));
    CHECK(budget.prefix_state_budget_bytes ==
          ledger.ceiling_bytes() - budget.weights_bytes - budget.scratch_bytes);
}

TEST_CASE("compute_ram_resident_budget rejects models exceeding MemoryLedger ceiling") {
    MemoryLedger ledger(1.0); // 1 GiB
    CHECK_THROWS_AS(
        compute_ram_resident_budget(ledger, 900ULL * 1024 * 1024, 200ULL * 1024 * 1024),
        std::bad_alloc);
}

TEST_CASE("RamResidentModelPool loads GGUF tensors via F_NOCACHE pread into ZeroCopyBuffer and releases 100% on unload") {
    GgufBuilder b;
    b.write_header(3, 2, 1);
    b.write_kv_string("general.architecture", "qwen35");
    b.write_tensor_info("t0", {16}, GgmlType::F32, 0);    // 64 bytes
    b.write_tensor_info("t1", {32}, GgmlType::Q8_0, 64);  // 34 bytes
    b.pad_to(32);

    std::vector<std::uint8_t> t0_data(64);
    for (std::size_t i = 0; i < t0_data.size(); ++i) t0_data[i] = static_cast<std::uint8_t>(i + 1);
    std::vector<std::uint8_t> t1_data(34);
    for (std::size_t i = 0; i < t1_data.size(); ++i) t1_data[i] = static_cast<std::uint8_t>(0xA0 + i);
    b.append_bytes(t0_data);
    b.append_bytes(t1_data);

    TempFile tmp("m1infer_ram_pool_test.gguf", b.buf);
    GgufFile gguf = GgufFile::open(tmp.path);

    MemoryLedger ledger(13.5);
    const std::uint64_t scratch = 1024ULL * 1024; // 1 MiB for unit test
    {
        auto pool = RamResidentModelPool::load(gguf, ledger, scratch);
        CHECK(pool.is_loaded());
        CHECK(pool.buffer().valid());
        CHECK(pool.buffer().size() % kPageSize == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == pool.budget().weights_bytes);
        CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == pool.budget().scratch_bytes);
        CHECK(ledger.reserved_bytes() == pool.resident_bytes());

        const auto* v0 = pool.find_tensor("t0");
        REQUIRE(v0 != nullptr);
        CHECK(std::memcmp(v0->data, t0_data.data(), t0_data.size()) == 0);

        const auto* v1 = pool.find_tensor("t1");
        REQUIRE(v1 != nullptr);
        CHECK(std::memcmp(v1->data, t1_data.data(), t1_data.size()) == 0);

        pool.unload();
        CHECK(!pool.is_loaded());
        CHECK(!pool.buffer().valid());
        CHECK(pool.resident_bytes() == 0);
        CHECK(ledger.reserved_bytes() == 0);
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("RamResidentModelPool loads a Weight Pack with the same tensors as its source GGUF") {
    GgufBuilder b;
    b.write_header(3, 2, 1);
    b.write_kv_string("general.architecture", "qwen35");
    b.write_tensor_info("t0", {16}, GgmlType::F32, 0);
    b.write_tensor_info("t1", {32}, GgmlType::Q8_0, 64);
    b.pad_to(32);

    std::vector<std::uint8_t> t0_data(64);
    for (std::size_t i = 0; i < t0_data.size(); ++i) t0_data[i] = static_cast<std::uint8_t>(i + 1);
    std::vector<std::uint8_t> t1_data(34);
    for (std::size_t i = 0; i < t1_data.size(); ++i) t1_data[i] = static_cast<std::uint8_t>(0xA0 + i);
    b.append_bytes(t0_data);
    b.append_bytes(t1_data);

    TempFile tmp("m1infer_ram_pool_pack_test.gguf", b.buf);
    const auto pack_path =
        tmp.path.parent_path() / "m1infer_ram_pool_pack_test.m1pack";
    (void)pack_gguf_to_m1pack(tmp.path, pack_path);

    const auto gguf = GgufFile::open(tmp.path);
    const auto raw_pack = WeightPack::open(tmp.path);
    const auto m1pack = WeightPack::open(pack_path);

    MemoryLedger ledger(13.5);
    const std::uint64_t scratch = 1024ULL * 1024;
    auto pool_gguf = RamResidentModelPool::load(gguf, ledger, scratch);
    auto pool_raw = RamResidentModelPool::load(raw_pack, ledger, scratch);
    auto pool_pack = RamResidentModelPool::load(m1pack, ledger, scratch);

    for (RamResidentModelPool* pool : {&pool_raw, &pool_pack}) {
        for (const char* name : {"t0", "t1"}) {
            const auto* expected = pool_gguf.find_tensor(name);
            const auto* actual = pool->find_tensor(name);
            REQUIRE(expected != nullptr);
            REQUIRE(actual != nullptr);
            CHECK(actual->descriptor.byte_size == expected->descriptor.byte_size);
            CHECK(actual->descriptor.type == expected->descriptor.type);
            CHECK(std::memcmp(actual->data, expected->data,
                              expected->descriptor.byte_size) == 0);
        }
    }

    pool_pack.unload();
    pool_raw.unload();
    pool_gguf.unload();
    CHECK(ledger.reserved_bytes() == 0);
    std::filesystem::remove(pack_path);
}
