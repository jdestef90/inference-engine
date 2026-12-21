#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace m1infer::weights {

// Thrown on malformed GGUF files, unsupported versions, unsupported
// architectures, or unsupported quantization types on active tensors.
class GgufError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// GGUF metadata value types (GGUF v3 specification).
enum class GgufKvType : std::uint32_t {
    Uint8   = 0,
    Int8    = 1,
    Uint16  = 2,
    Int16   = 3,
    Uint32  = 4,
    Int32   = 5,
    Float32 = 6,
    Bool    = 7,
    String  = 8,
    Array   = 9,
    Uint64  = 10,
    Int64   = 11,
    Float64 = 12,
};

// GGML tensor quantization / element types.
// Locked v1 surface (ADR-0003): F32, F16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL, IQ3_S.
enum class GgmlType : std::uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
};

std::string_view to_string(GgmlType type);
bool is_supported_v1_quant(GgmlType type);
bool is_supported_architecture(std::string_view arch);
// Architecture-aware quant validation: the base v1 formats plus BF16 for
// qwen4exp's Sparse Attention Indexer and per-layer embedding projections.
bool is_supported_quant_for(std::string_view arch, GgmlType type);

// Returns (block_size, type_size_bytes) for known GgmlType values.
// Throws GgufError for unknown types.
std::pair<std::uint64_t, std::uint64_t> ggml_type_layout(GgmlType type);

// Computes exact byte size for a tensor with `dims` and `type`.
// Throws GgufError if element count is not divisible by block_size or overflows.
std::uint64_t compute_tensor_bytes(const std::array<std::uint64_t, 4>& dims,
                                   std::uint32_t n_dims,
                                   GgmlType type);

struct GgufKvValue {
    GgufKvType type = GgufKvType::Uint32;
    GgufKvType array_elem_type = GgufKvType::Uint32;
    std::variant<
        std::uint8_t,
        std::int8_t,
        std::uint16_t,
        std::int16_t,
        std::uint32_t,
        std::int32_t,
        float,
        bool,
        std::string,
        std::uint64_t,
        std::int64_t,
        double,
        std::vector<std::string>,
        std::vector<std::int32_t>,
        std::vector<std::uint32_t>,
        std::vector<std::uint64_t>,
        std::vector<float>,
        std::vector<std::uint8_t>
    > data;
};

// One tensor layout, shared by every weight reader: a raw GGUF tensor is
// offset from the shard's tensor-data region, a Weight Pack dense tensor from
// its dense region, and both resolve to an absolute file_offset in `shard`.
struct TensorDescriptor {
    std::string name;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> dims = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    std::uint64_t region_offset = 0; // Relative to the shard's tensor-data/dense region
    std::uint64_t file_offset = 0;   // Absolute byte offset within shard `shard`
    std::uint64_t byte_size = 0;
    std::uint32_t shard = 0;         // 0-based split-GGUF shard index
    bool is_skipped = false;
};

// The read-only model surface shared by every weight reader. A memory
// strategy (RAM-Resident or Expert-Streamed) loads through this interface, so
// it does not care whether the bytes come from a raw GGUF or a Weight Pack.
// GgufFile and WeightPack are the two adapters.
class WeightSource {
public:
    virtual ~WeightSource() = default;

    virtual const std::filesystem::path& path() const = 0;
    virtual std::uint32_t shard_count() const = 0;
    virtual const std::filesystem::path& shard_path(std::uint32_t shard) const = 0;
    virtual const std::string& architecture() const = 0;

    virtual const std::vector<TensorDescriptor>& dense_tensors() const = 0;
    virtual const TensorDescriptor* find_dense_tensor(std::string_view name) const = 0;

    // Verbatim GGUF KV metadata accessors.
    virtual bool has_kv(std::string_view key) const = 0;
    virtual const GgufKvValue* find_kv(std::string_view key) const = 0;
    virtual std::string get_string(std::string_view key) const = 0;
    virtual std::string get_string_or(std::string_view key, std::string_view fallback) const = 0;
    virtual std::uint32_t get_u32(std::string_view key) const = 0;
    virtual std::int32_t get_i32(std::string_view key) const = 0;
    virtual std::uint64_t get_u64(std::string_view key) const = 0;
    virtual float get_f32(std::string_view key) const = 0;
    virtual bool get_bool(std::string_view key) const = 0;
    virtual bool get_bool_or(std::string_view key, bool fallback) const = 0;
    virtual const std::vector<std::string>& get_string_array(std::string_view key) const = 0;
    virtual const std::vector<std::int32_t>& get_i32_array(std::string_view key) const = 0;
    virtual const std::vector<std::uint32_t>& get_u32_array(std::string_view key) const = 0;
    virtual const std::vector<std::uint64_t>& get_u64_array(std::string_view key) const = 0;
    virtual const std::vector<std::uint8_t>& get_bool_array(std::string_view key) const = 0;
    virtual const std::vector<float>& get_f32_array(std::string_view key) const = 0;
};

class GgufFile : public WeightSource {
public:
    static constexpr std::uint32_t kMagic = 0x46554747u; // "GGUF" LE
    static constexpr std::uint32_t kSupportedVersion = 3;
    static constexpr std::uint64_t kDefaultAlignment = 32;

    // Opens and parses a GGUF v3 file (header, KV metadata, tensor descriptors).
    // If the file is the first shard of a split GGUF (`split.count > 1`), the
    // sibling shards are discovered from the filename and parsed too.
    // Validates architecture, quant types (tolerating skipped blk.40.* in qwen35moe),
    // and tensor file bounds. Throws GgufError on any validation/parse error.
    static GgufFile open(const std::filesystem::path& path);

    const std::filesystem::path& path() const override { return path_; }
    std::uint32_t shard_count() const override {
        return static_cast<std::uint32_t>(shard_paths_.size());
    }
    const std::filesystem::path& shard_path(std::uint32_t shard) const override {
        return shard_paths_.at(shard);
    }
    const std::vector<std::filesystem::path>& shard_paths() const { return shard_paths_; }
    std::uint32_t version() const { return version_; }
    std::uint64_t tensor_count() const { return tensor_count_; }
    std::uint64_t kv_count() const { return kv_count_; }
    std::uint64_t alignment() const { return alignment_; }
    std::uint64_t tensor_data_offset() const { return tensor_data_offset_; }
    std::uint64_t file_size() const { return file_size_; }
    std::uint64_t kv_blob_offset() const { return kv_blob_offset_; }
    std::uint64_t kv_blob_size() const { return kv_blob_size_; }

    const std::unordered_map<std::string, GgufKvValue>& kv() const { return kv_; }

    // Parses a verbatim GGUF v3 KV metadata blob (starting immediately after kv_count).
    static std::unordered_map<std::string, GgufKvValue> parse_kv_blob(
        const std::uint8_t* data,
        std::size_t size,
        std::uint64_t kv_count);

    const std::string& architecture() const override { return architecture_; }
    std::uint64_t active_tensor_bytes() const { return active_tensor_bytes_; }
    std::size_t skipped_tensor_count() const { return skipped_tensors_.size(); }

    const std::vector<TensorDescriptor>& tensors() const { return active_tensors_; }
    const std::vector<TensorDescriptor>& dense_tensors() const override { return active_tensors_; }
    const std::vector<TensorDescriptor>& skipped_tensors() const { return skipped_tensors_; }
    const TensorDescriptor* find_tensor(std::string_view name) const;
    const TensorDescriptor* find_dense_tensor(std::string_view name) const override {
        return find_tensor(name);
    }

    bool has_kv(std::string_view key) const override;
    const GgufKvValue* find_kv(std::string_view key) const override;
    std::string get_string(std::string_view key) const override;
    std::string get_string_or(std::string_view key, std::string_view fallback) const override;
    std::uint32_t get_u32(std::string_view key) const override;
    std::int32_t get_i32(std::string_view key) const override;
    std::uint64_t get_u64(std::string_view key) const override;
    float get_f32(std::string_view key) const override;
    bool get_bool(std::string_view key) const override;
    bool get_bool_or(std::string_view key, bool fallback) const override;
    const std::vector<std::string>& get_string_array(std::string_view key) const override;
    const std::vector<std::int32_t>& get_i32_array(std::string_view key) const override;
    const std::vector<std::uint32_t>& get_u32_array(std::string_view key) const override;
    const std::vector<std::uint64_t>& get_u64_array(std::string_view key) const override;
    const std::vector<std::uint8_t>& get_bool_array(std::string_view key) const override;
    const std::vector<float>& get_f32_array(std::string_view key) const override;

private:
    std::filesystem::path path_;
    std::vector<std::filesystem::path> shard_paths_;
    std::uint32_t version_ = 0;
    std::uint64_t tensor_count_ = 0;
    std::uint64_t kv_count_ = 0;
    std::uint64_t alignment_ = kDefaultAlignment;
    std::uint64_t tensor_data_offset_ = 0;
    std::uint64_t file_size_ = 0;
    std::uint64_t kv_blob_offset_ = 0;
    std::uint64_t kv_blob_size_ = 0;
    std::string architecture_;
    std::uint64_t active_tensor_bytes_ = 0;

    std::unordered_map<std::string, GgufKvValue> kv_;
    std::vector<TensorDescriptor> active_tensors_;
    std::vector<TensorDescriptor> skipped_tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

} // namespace m1infer::weights
