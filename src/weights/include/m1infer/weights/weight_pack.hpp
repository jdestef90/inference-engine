#pragma once

#include <m1infer/weights/gguf.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::weights {

inline constexpr std::uint64_t kWeightPackPageSize = 16384; // 16 KiB Apple Silicon page

class WeightPackError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct DenseTensorDescriptor {
    std::string name;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> dims = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    std::uint64_t region_offset = 0; // Offset relative to dense_region_offset (for .m1pack)
    std::uint64_t file_offset = 0;   // Absolute byte offset in the backing file
    std::uint64_t byte_size = 0;
    std::uint32_t shard = 0;         // Owning shard for raw split-GGUF fallback (0 for .m1pack)
};

// One streamed PLE (per-layer n-gram embedding) extent. The PLE table is kept
// out of the pinned dense region so a miss is a single 16 KiB-aligned pread().
struct PleExtent {
    std::string name;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> dims = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    std::uint64_t file_offset = 0;  // 16 KiB-aligned absolute offset in .m1pack; shard-relative in raw .gguf
    std::uint64_t aligned_size = 0; // 16 KiB-aligned single-pread size in .m1pack
    std::uint64_t payload_size = 0; // Actual tensor byte size
    std::uint32_t shard = 0;        // Owning shard for raw split-GGUF fallback
};

struct ExpertExtent {
    std::uint32_t layer = 0;
    std::uint32_t expert_id = 0;
    std::uint64_t file_offset = 0;   // 16 KiB-aligned in .m1pack (0 for raw .gguf fallback)
    std::uint64_t aligned_size = 0;  // 16 KiB-aligned single-pread size in .m1pack
    std::uint64_t payload_size = 0;  // gate + up + down actual byte size
    std::uint32_t gate_offset = 0;   // Relative to expert buffer start (0)
    std::uint32_t gate_size = 0;     // ffn_gate_exps slice, or fused ffn_gate_up_exps slice
    std::uint32_t up_offset = 0;     // Relative to expert buffer start (0 if fused)
    std::uint32_t up_size = 0;       // ffn_up_exps slice (0 if fused)
    std::uint32_t down_offset = 0;   // Relative to expert buffer start
    std::uint32_t down_size = 0;     // ffn_down_exps slice
    GgmlType gate_type = GgmlType::F32;
    GgmlType up_type = GgmlType::F32;
    GgmlType down_type = GgmlType::F32;
    bool is_fused_gate_up = false;

    // Raw .gguf fallback absolute file offsets for the 2-3 separate slices.
    std::uint64_t raw_gate_file_offset = 0;
    std::uint64_t raw_up_file_offset = 0;
    std::uint64_t raw_down_file_offset = 0;
    std::uint32_t raw_gate_shard = 0;
    std::uint32_t raw_up_shard = 0;
    std::uint32_t raw_down_shard = 0;
};

struct PackOptions {
    bool verify_after_write = false;
};

struct PackResult {
    std::filesystem::path output_path;
    std::string architecture;
    std::uint32_t layer_count = 0;
    std::uint32_t expert_count = 0;
    std::uint64_t dense_tensor_count = 0;
    std::uint64_t expert_extent_count = 0;
    std::uint64_t dense_region_size = 0;
    std::uint64_t expert_region_size = 0;
    std::uint64_t ple_extent_count = 0;
    std::uint64_t ple_region_size = 0;
    std::uint64_t total_file_size = 0;
    std::uint64_t checksum = 0;
};

// Losslessly repacks a GGUF v3 file into a 16 KiB-aligned .m1pack v2 Weight Pack.
// Streams tensor data using a bounded I/O buffer (safe for 20+ GiB models on 16 GiB RAM).
PackResult pack_gguf_to_m1pack(const std::filesystem::path& input_gguf,
                               const std::filesystem::path& output_m1pack,
                               const PackOptions& options = {});

// Re-reads a packed .m1pack against its source GGUF and confirms that every
// dense tensor, expert extent, and PLE extent (payload plus zero alignment
// padding) is bit-for-bit identical. Returns false on any mismatch.
bool verify_pack_bit_parity(const std::filesystem::path& input_gguf,
                            const std::filesystem::path& m1pack);

// Unified Weight Pack reader supporting native .m1pack v2 files and
// automatic transparent fallback to raw .gguf files.
class WeightPack {
public:
    static constexpr std::array<char, 4> kMagic = {'M', '1', 'P', 'K'};
    static constexpr std::uint32_t kFormatVersion = 2;

    static WeightPack open(const std::filesystem::path& path);

    bool is_m1pack() const { return is_m1pack_; }
    const std::filesystem::path& path() const { return path_; }
    const std::string& architecture() const { return architecture_; }
    std::uint32_t format_version() const { return format_version_; }
    std::uint32_t layer_count() const { return layer_count_; }
    std::uint32_t expert_count() const { return expert_count_; }
    std::uint64_t file_size() const { return file_size_; }
    std::uint64_t checksum() const { return checksum_; }

    std::uint64_t dense_region_offset() const { return dense_region_offset_; }
    std::uint64_t dense_region_size() const { return dense_region_size_; }
    std::uint64_t expert_region_offset() const { return expert_region_offset_; }
    std::uint64_t expert_region_size() const { return expert_region_size_; }
    std::uint64_t ple_region_offset() const { return ple_region_offset_; }
    std::uint64_t ple_region_size() const { return ple_region_size_; }

    // Shard files backing this pack. A .m1pack is a single self-contained file;
    // a raw split GGUF keeps one path per shard (index 0 is the opened shard).
    std::uint32_t shard_count() const { return static_cast<std::uint32_t>(shard_paths_.size()); }
    const std::filesystem::path& shard_path(std::uint32_t shard) const {
        return shard_paths_.at(shard);
    }

    const std::vector<DenseTensorDescriptor>& dense_tensors() const { return dense_tensors_; }
    const DenseTensorDescriptor* find_dense_tensor(std::string_view name) const;

    const std::vector<ExpertExtent>& expert_extents() const { return expert_extents_; }
    const ExpertExtent* find_expert(std::uint32_t layer, std::uint32_t expert_id) const;

    const std::vector<PleExtent>& ple_extents() const { return ple_extents_; }
    const PleExtent* find_ple(std::string_view name) const;

    // Reads one PLE extent: 1 aligned pread() on .m1pack, or a pread() from the
    // owning shard on raw split-GGUF fallback. `dst_bytes` must be >=
    // extent.aligned_size (.m1pack) or >= extent.payload_size (.gguf).
    void read_ple(std::string_view name, void* dst, std::size_t dst_bytes) const;

    // Reads a single expert's packed payload (gate, up, down at their respective
    // offsets inside dst). Issues 1 aligned pread() on .m1pack, or 2-3 pread()s
    // on raw .gguf fallback. `dst_bytes` must be >= extent.aligned_size (for
    // .m1pack) or >= extent.payload_size (for .gguf).
    void read_expert(std::uint32_t layer,
                     std::uint32_t expert_id,
                     void* dst,
                     std::size_t dst_bytes) const;

    // Verbatim GGUF KV metadata accessors.
    std::uint64_t kv_count() const { return kv_count_; }
    bool has_kv(std::string_view key) const;
    const GgufKvValue* find_kv(std::string_view key) const;
    std::string get_string(std::string_view key) const;
    std::string get_string_or(std::string_view key, std::string_view fallback) const;
    std::uint32_t get_u32(std::string_view key) const;
    std::int32_t get_i32(std::string_view key) const;
    std::uint64_t get_u64(std::string_view key) const;
    float get_f32(std::string_view key) const;
    bool get_bool(std::string_view key) const;
    bool get_bool_or(std::string_view key, bool fallback) const;
    const std::vector<std::string>& get_string_array(std::string_view key) const;
    const std::vector<std::int32_t>& get_i32_array(std::string_view key) const;
    const std::vector<std::uint32_t>& get_u32_array(std::string_view key) const;
    const std::vector<std::uint64_t>& get_u64_array(std::string_view key) const;
    const std::vector<std::uint8_t>& get_bool_array(std::string_view key) const;
    const std::vector<float>& get_f32_array(std::string_view key) const;

private:
    bool is_m1pack_ = false;
    std::filesystem::path path_;
    std::string architecture_;
    std::uint32_t format_version_ = 0;
    std::uint32_t layer_count_ = 0;
    std::uint32_t expert_count_ = 0;
    std::uint64_t file_size_ = 0;
    std::uint64_t checksum_ = 0;

    std::uint64_t dense_region_offset_ = 0;
    std::uint64_t dense_region_size_ = 0;
    std::uint64_t expert_region_offset_ = 0;
    std::uint64_t expert_region_size_ = 0;
    std::uint64_t ple_region_offset_ = 0;
    std::uint64_t ple_region_size_ = 0;

    std::vector<std::filesystem::path> shard_paths_;

    std::vector<DenseTensorDescriptor> dense_tensors_;
    std::unordered_map<std::string, std::size_t> dense_index_;
    std::vector<ExpertExtent> expert_extents_;
    std::unordered_map<std::uint64_t, std::size_t> expert_index_;
    std::vector<PleExtent> ple_extents_;
    std::unordered_map<std::string, std::size_t> ple_index_;

    std::uint64_t kv_count_ = 0;
    std::unordered_map<std::string, GgufKvValue> kv_;
};

} // namespace m1infer::weights
