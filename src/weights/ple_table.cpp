#include <m1infer/weights/ple_table.hpp>

#include <array>

namespace m1infer::weights {

namespace {

PleTableGeometry make_geometry(const std::filesystem::path& path,
                               std::uint32_t n_dims,
                               const std::array<std::uint64_t, 4>& dims,
                               GgmlType type,
                               std::uint64_t file_offset,
                               std::uint64_t byte_size) {
    PleTableGeometry out;
    if (n_dims < 2 || dims[1] == 0 || byte_size == 0) {
        return out;
    }
    out.path = path;
    out.file_offset = file_offset;
    out.table_rows = dims[1];
    out.row_bytes = byte_size / dims[1];
    out.type = type;
    return out;
}

} // namespace

PleTableGeometry ple_table_geometry(const WeightPack& pack) {
    if (const auto* ple = pack.find_ple(kPleTableTensorName)) {
        return make_geometry(pack.shard_path(ple->shard), ple->n_dims, ple->dims,
                             ple->type, ple->file_offset, ple->payload_size);
    }
    if (const auto* dense = pack.find_dense_tensor(kPleTableTensorName)) {
        return make_geometry(pack.shard_path(dense->shard), dense->n_dims, dense->dims,
                             dense->type, dense->file_offset, dense->byte_size);
    }
    return {};
}

PleTableGeometry ple_table_geometry(const GgufFile& gguf) {
    if (const auto* tensor = gguf.find_tensor(kPleTableTensorName)) {
        return make_geometry(gguf.shard_path(tensor->shard), tensor->n_dims, tensor->dims,
                             tensor->type, tensor->file_offset, tensor->byte_size);
    }
    return {};
}

} // namespace m1infer::weights
