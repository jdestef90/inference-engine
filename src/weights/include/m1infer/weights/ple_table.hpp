#pragma once

#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace m1infer::weights {

// The one on-disk description of the streamed PLE n-gram table
// (`per_layer_token_embd.weight`). `path` is the shard that owns the table and
// `file_offset` is the table's absolute byte offset within it, so
// `path`, `file_offset + row * row_bytes` addresses row `row` directly.
//
// `table_rows` is the real tensor row count (the converter pads the table past
// the head-vocabulary sum, so that sum is only a lower bound), and `row_bytes`
// is the on-disk stride of one row (the quantized row size).
struct PleTableGeometry {
    std::filesystem::path path;
    std::uint64_t file_offset = 0;
    std::uint64_t table_rows = 0;
    std::uint64_t row_bytes = 0;
    GgmlType type = GgmlType::F32;

    bool valid() const {
        return !path.empty() && table_rows > 0 && row_bytes > 0;
    }
};

inline constexpr std::string_view kPleTableTensorName = "per_layer_token_embd.weight";

// Resolves the table from a Weight Pack: the streamed PLE extent first, then
// the pinned dense region (the raw split-GGUF fallback). Returns an invalid
// geometry when the model has no PLE table.
PleTableGeometry ple_table_geometry(const WeightPack& pack);

// The same fact from a raw GGUF reader.
PleTableGeometry ple_table_geometry(const GgufFile& gguf);

} // namespace m1infer::weights
