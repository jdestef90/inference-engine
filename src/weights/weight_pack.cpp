#include <m1infer/weights/file_io.hpp>
#include <m1infer/weights/weight_pack.hpp>
#include <m1infer/weights/xxhash64.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

namespace m1infer::weights {

namespace {

constexpr std::uint64_t kDenseTensorAlignment = 32;
constexpr std::size_t kStreamBufferBytes = 8ULL * 1024 * 1024; // 8 MiB bounded copy buffer
constexpr std::uint32_t kFlagQuantizedSharedQ8 = 1u << 0;      // #347 opt-in Q8_0 downcast

#pragma pack(push, 1)
struct M1PackHeader {
    char magic[4];
    std::uint32_t format_version;
    std::uint32_t flags;
    std::uint32_t reserved0;
    std::uint64_t checksum;
    char architecture[32];
    std::uint32_t layer_count;
    std::uint32_t expert_count;
    std::uint64_t kv_count;
    std::uint64_t kv_blob_offset;
    std::uint64_t kv_blob_size;
    std::uint64_t dense_table_offset;
    std::uint64_t dense_tensor_count;
    std::uint64_t expert_table_offset;
    std::uint64_t expert_extent_count;
    std::uint64_t dense_region_offset;
    std::uint64_t dense_region_size;
    std::uint64_t expert_region_offset;
    std::uint64_t expert_region_size;
    std::uint64_t ple_table_offset;
    std::uint64_t ple_extent_count;
    std::uint64_t ple_region_offset;
    std::uint64_t ple_region_size;
    std::uint64_t file_size;
};

struct M1PackDenseEntry {
    char name[128];
    std::uint32_t n_dims;
    std::uint32_t type;
    std::uint64_t dims[4];
    std::uint64_t region_offset;
    std::uint64_t byte_size;
};

struct M1PackExpertEntry {
    std::uint32_t layer;
    std::uint32_t expert_id;
    std::uint64_t file_offset;
    std::uint64_t aligned_size;
    std::uint64_t payload_size;
    std::uint32_t gate_offset;
    std::uint32_t gate_size;
    std::uint32_t up_offset;
    std::uint32_t up_size;
    std::uint32_t down_offset;
    std::uint32_t down_size;
    std::uint32_t gate_type;
    std::uint32_t up_type;
    std::uint32_t down_type;
    std::uint8_t is_fused_gate_up;
    std::uint8_t reserved[7];
};

struct M1PackPleEntry {
    char name[128];
    std::uint32_t n_dims;
    std::uint32_t type;
    std::uint64_t dims[4];
    std::uint64_t file_offset;   // Absolute, 16 KiB-aligned in .m1pack
    std::uint64_t aligned_size;  // 16 KiB-aligned single-pread size
    std::uint64_t payload_size;  // Actual tensor byte size
};
#pragma pack(pop)

static_assert(sizeof(M1PackHeader) <= kWeightPackPageSize);
static_assert(std::is_trivially_copyable_v<M1PackHeader>);
static_assert(std::is_trivially_copyable_v<M1PackDenseEntry>);
static_assert(std::is_trivially_copyable_v<M1PackExpertEntry>);
static_assert(std::is_trivially_copyable_v<M1PackPleEntry>);

std::uint64_t align_up(std::uint64_t v, std::uint64_t alignment) {
    return ((v + alignment - 1) / alignment) * alignment;
}

std::uint64_t expert_key(std::uint32_t layer, std::uint32_t expert_id) {
    return (static_cast<std::uint64_t>(layer) << 32) | expert_id;
}

// The PLE table is the one huge per-layer n-gram embedding. Keeping the name
// check in one place keeps the streamed region in sync between writer and reader.
constexpr std::string_view kPleTableName = "per_layer_token_embd.weight";

bool is_ple_table_tensor(std::string_view name) {
    return name == kPleTableName;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

// Owns one read-only fd per (possibly split) GGUF shard.
class ShardFdSet {
public:
    explicit ShardFdSet(const GgufFile& src) {
        fds_.reserve(src.shard_count());
        for (std::uint32_t s = 0; s < src.shard_count(); ++s) {
            const int fd = ::open(src.shard_path(s).c_str(), O_RDONLY);
            if (fd < 0) {
                close_all();
                throw WeightPackError("failed to open GGUF shard: " +
                                      src.shard_path(s).string());
            }
            fds_.push_back(fd);
        }
    }
    ~ShardFdSet() { close_all(); }
    ShardFdSet(const ShardFdSet&) = delete;
    ShardFdSet& operator=(const ShardFdSet&) = delete;

    int fd(std::uint32_t shard) const { return fds_.at(shard); }

private:
    void close_all() {
        for (const int fd : fds_) {
            if (fd >= 0) {
                ::close(fd);
            }
        }
        fds_.clear();
    }
    std::vector<int> fds_;
};

void read_exact(int fd, void* dst, std::size_t n_bytes, std::uint64_t offset) {
    if (!::m1infer::weights::pread_exact(fd, dst, n_bytes, offset)) {
        throw WeightPackError("pread() failed or hit unexpected EOF");
    }
}

void write_exact(int fd, const void* src, std::size_t n_bytes) {
    const auto* in = static_cast<const std::uint8_t*>(src);
    std::size_t done = 0;
    while (done < n_bytes) {
        const ssize_t w = ::write(fd, in + done, n_bytes - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw WeightPackError("write() failed");
        }
        done += static_cast<std::size_t>(w);
    }
}

void write_zeros(int fd, std::uint64_t n_bytes, std::vector<std::uint8_t>& scratch) {
    std::fill(scratch.begin(), scratch.end(), 0);
    std::uint64_t remaining = n_bytes;
    while (remaining > 0) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, scratch.size()));
        write_exact(fd, scratch.data(), chunk);
        remaining -= chunk;
    }
}

void copy_file_range(int src_fd,
                     std::uint64_t src_offset,
                     int dst_fd,
                     std::uint64_t n_bytes,
                     std::vector<std::uint8_t>& scratch) {
    std::uint64_t remaining = n_bytes;
    std::uint64_t cur = src_offset;
    while (remaining > 0) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(remaining, scratch.size()));
        read_exact(src_fd, scratch.data(), chunk, cur);
        write_exact(dst_fd, scratch.data(), chunk);
        cur += chunk;
        remaining -= chunk;
    }
}

enum class ExpertTensorKind { None, Gate, Up, Down, GateUp };

struct ParsedBlockName {
    bool is_blk = false;
    std::uint32_t layer = 0;
    ExpertTensorKind expert_kind = ExpertTensorKind::None;
};

ParsedBlockName parse_block_name(std::string_view name) {
    ParsedBlockName res;
    if (!name.starts_with("blk.")) {
        return res;
    }
    const std::size_t dot = name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) {
        return res;
    }
    std::uint32_t layer = 0;
    for (std::size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return res;
        }
        layer = layer * 10u + static_cast<std::uint32_t>(name[i] - '0');
    }
    res.is_blk = true;
    res.layer = layer;
    const std::string_view suffix = name.substr(dot + 1);
    if (suffix == "ffn_gate_exps.weight") {
        res.expert_kind = ExpertTensorKind::Gate;
    } else if (suffix == "ffn_up_exps.weight") {
        res.expert_kind = ExpertTensorKind::Up;
    } else if (suffix == "ffn_down_exps.weight") {
        res.expert_kind = ExpertTensorKind::Down;
    } else if (suffix == "ffn_gate_up_exps.weight") {
        res.expert_kind = ExpertTensorKind::GateUp;
    }
    return res;
}

struct LayerExpertTensors {
    const TensorDescriptor* gate = nullptr;
    const TensorDescriptor* up = nullptr;
    const TensorDescriptor* down = nullptr;
    const TensorDescriptor* gate_up = nullptr;
};

struct ClassifiedTensors {
    std::vector<const TensorDescriptor*> dense_src;
    std::vector<const TensorDescriptor*> ple_src;
    std::map<std::uint32_t, LayerExpertTensors> expert_layers;
    std::uint32_t layer_count = 0;
    std::uint32_t expert_count = 0;
};

ClassifiedTensors classify_gguf_tensors(const GgufFile& src) {
    ClassifiedTensors out;
    std::uint32_t max_layer_seen = 0;
    bool has_blk_tensor = false;

    for (const auto& t : src.tensors()) {
        if (is_ple_table_tensor(t.name)) {
            out.ple_src.push_back(&t);
            continue;
        }
        const ParsedBlockName parsed = parse_block_name(t.name);
        if (parsed.is_blk) {
            has_blk_tensor = true;
            max_layer_seen = std::max(max_layer_seen, parsed.layer);
        }
        switch (parsed.expert_kind) {
        case ExpertTensorKind::None:
            out.dense_src.push_back(&t);
            break;
        case ExpertTensorKind::Gate:
            out.expert_layers[parsed.layer].gate = &t;
            break;
        case ExpertTensorKind::Up:
            out.expert_layers[parsed.layer].up = &t;
            break;
        case ExpertTensorKind::Down:
            out.expert_layers[parsed.layer].down = &t;
            break;
        case ExpertTensorKind::GateUp:
            out.expert_layers[parsed.layer].gate_up = &t;
            break;
        }
    }

    out.layer_count = has_blk_tensor ? (max_layer_seen + 1) : 0;

    for (const auto& [layer, group] : out.expert_layers) {
        const bool is_fused = (group.gate_up != nullptr);
        if (is_fused) {
            if (!group.down || group.gate || group.up) {
                throw WeightPackError("incomplete fused MoE expert tensors in layer " +
                                      std::to_string(layer));
            }
        } else {
            if (!group.gate || !group.up || !group.down) {
                throw WeightPackError("incomplete separate MoE expert tensors in layer " +
                                      std::to_string(layer));
            }
        }
        const TensorDescriptor* primary = is_fused ? group.gate_up : group.gate;
        if (primary->n_dims != 3 || primary->dims[2] == 0) {
            throw WeightPackError("expected 3D expert tensor in layer " + std::to_string(layer));
        }
        const std::uint32_t layer_experts = static_cast<std::uint32_t>(primary->dims[2]);
        if (out.expert_count == 0) {
            out.expert_count = layer_experts;
        } else if (out.expert_count != layer_experts) {
            throw WeightPackError("inconsistent expert_count across layers");
        }
        if (group.down->n_dims != 3 || group.down->dims[2] != out.expert_count ||
            group.down->byte_size % out.expert_count != 0 ||
            primary->byte_size % out.expert_count != 0) {
            throw WeightPackError("invalid expert tensor shape in layer " + std::to_string(layer));
        }
        if (!is_fused && (group.up->n_dims != 3 || group.up->dims[2] != out.expert_count ||
                          group.up->byte_size % out.expert_count != 0)) {
            throw WeightPackError("invalid up expert tensor shape in layer " +
                                  std::to_string(layer));
        }
    }
    return out;
}

std::uint64_t compute_index_checksum(const M1PackHeader& hdr,
                                     const std::vector<M1PackDenseEntry>& dense_entries,
                                     const std::vector<M1PackExpertEntry>& expert_entries,
                                     const std::vector<M1PackPleEntry>& ple_entries) {
    M1PackHeader zero_hdr = hdr;
    zero_hdr.checksum = 0;

    const std::size_t dense_bytes = dense_entries.size() * sizeof(M1PackDenseEntry);
    const std::size_t expert_bytes = expert_entries.size() * sizeof(M1PackExpertEntry);
    const std::size_t ple_bytes = ple_entries.size() * sizeof(M1PackPleEntry);
    std::vector<std::uint8_t> buf(sizeof(M1PackHeader) + dense_bytes + expert_bytes + ple_bytes);
    std::memcpy(buf.data(), &zero_hdr, sizeof(M1PackHeader));
    std::size_t cursor = sizeof(M1PackHeader);
    if (dense_bytes > 0) {
        std::memcpy(buf.data() + cursor, dense_entries.data(), dense_bytes);
        cursor += dense_bytes;
    }
    if (expert_bytes > 0) {
        std::memcpy(buf.data() + cursor, expert_entries.data(), expert_bytes);
        cursor += expert_bytes;
    }
    if (ple_bytes > 0) {
        std::memcpy(buf.data() + cursor, ple_entries.data(), ple_bytes);
    }
    return xxhash64(buf.data(), buf.size(), 0);
}

} // namespace

bool is_eligible_for_shared_q8(const TensorDescriptor& t, std::uint64_t min_bytes) {
    if (t.n_dims != 2) return false;
    if (t.type != GgmlType::F16 && t.type != GgmlType::BF16) return false;
    if (t.dims[0] == 0 || (t.dims[0] % 32ULL) != 0) return false;
    if (t.byte_size < min_bytes) return false;

    const std::string& n = t.name;
    auto has = [&](std::string_view sub) { return n.find(sub) != std::string::npos; };
    if (n.size() >= 5 && n.compare(n.size() - 5, 5, ".bias") == 0) return false;
    if (n == "token_embd.weight") return false;
    if (has("norm") || has("gate_inp") || has("router") || has("_scale") ||
        has(".scale") || has("rope_freqs") || has("conv1d") || has("ssm_a") ||
        has("ssm_dt") || has("exp_probs_b")) {
        return false;
    }
    return true;
}

std::vector<std::uint8_t> quantize_16bit_to_q8_0(const void* src,
                                                 std::size_t n_elements,
                                                 GgmlType src_type) {
    if ((n_elements % 32u) != 0u) {
        throw WeightPackError("quantize_16bit_to_q8_0: element count must be a multiple of 32");
    }
    if (src_type != GgmlType::F16 && src_type != GgmlType::BF16) {
        throw WeightPackError("quantize_16bit_to_q8_0: expected F16 or BF16 source tensor");
    }
    const std::size_t n_blocks = n_elements / 32u;
    std::vector<std::uint8_t> out(n_blocks * 34u, 0);
    const auto* raw = static_cast<const std::uint16_t*>(src);

    auto decode_one = [src_type](std::uint16_t bits) -> float {
        if (src_type == GgmlType::F16) {
            __fp16 h;
            std::memcpy(&h, &bits, 2);
            return static_cast<float>(h);
        }
        const std::uint32_t f32_bits = static_cast<std::uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &f32_bits, 4);
        return f;
    };

    for (std::size_t b = 0; b < n_blocks; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            const float v = decode_one(raw[b * 32u + i]);
            vals[i] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __fp16 d_f16 = static_cast<__fp16>(d);
        std::uint8_t* dst = out.data() + b * 34u;
        std::memcpy(dst, &d_f16, 2);
        auto* q = reinterpret_cast<std::int8_t*>(dst + 2);
        for (std::size_t i = 0; i < 32; ++i) {
            const float scaled = std::round(vals[i] * id);
            q[i] = static_cast<std::int8_t>(std::clamp(scaled, -127.0f, 127.0f));
        }
    }
    return out;
}

PackResult pack_gguf_to_m1pack(const std::filesystem::path& input_gguf,
                               const std::filesystem::path& output_m1pack,
                               const PackOptions& options) {
    const GgufFile src = GgufFile::open(input_gguf);
    const ShardFdSet src_fds(src);

    const ClassifiedTensors classified = classify_gguf_tensors(src);
    const auto& dense_src = classified.dense_src;
    const auto& expert_layers = classified.expert_layers;
    const std::uint32_t layer_count = classified.layer_count;
    const std::uint32_t expert_count = classified.expert_count;

    // Plan layout offsets.
    const std::uint64_t kv_blob_offset = kWeightPackPageSize;
    const std::uint64_t kv_blob_size = src.kv_blob_size();
    const std::uint64_t dense_table_offset = align_up(kv_blob_offset + kv_blob_size,
                                                      kWeightPackPageSize);

    std::vector<M1PackDenseEntry> dense_entries;
    std::vector<bool> dense_downcast;
    dense_entries.reserve(dense_src.size());
    dense_downcast.reserve(dense_src.size());
    std::uint64_t downcast_count = 0;
    std::uint64_t downcast_bytes_saved = 0;
    std::uint64_t dense_cursor = 0;
    for (const TensorDescriptor* t : dense_src) {
        if (t->name.size() >= sizeof(M1PackDenseEntry::name)) {
            throw WeightPackError("tensor name exceeds 127 bytes: " + t->name);
        }
        const bool do_q8 = options.quantize_shared_q8 &&
                           is_eligible_for_shared_q8(*t, options.quantize_shared_min_bytes);
        dense_cursor = align_up(dense_cursor, kDenseTensorAlignment);
        M1PackDenseEntry entry{};
        std::memcpy(entry.name, t->name.data(), t->name.size());
        entry.n_dims = t->n_dims;
        for (std::uint32_t d = 0; d < 4; ++d) {
            entry.dims[d] = t->dims[d];
        }
        entry.region_offset = dense_cursor;
        if (do_q8) {
            const std::uint64_t q8_bytes = (t->dims[0] / 32ULL) * t->dims[1] * 34ULL;
            entry.type = static_cast<std::uint32_t>(GgmlType::Q8_0);
            entry.byte_size = q8_bytes;
            ++downcast_count;
            if (t->byte_size > q8_bytes) {
                downcast_bytes_saved += (t->byte_size - q8_bytes);
            }
        } else {
            entry.type = static_cast<std::uint32_t>(t->type);
            entry.byte_size = t->byte_size;
        }
        dense_entries.push_back(entry);
        dense_downcast.push_back(do_q8);
        dense_cursor += entry.byte_size;
    }
    const std::uint64_t dense_region_size = align_up(dense_cursor, kWeightPackPageSize);

    const std::uint64_t dense_table_bytes = dense_entries.size() * sizeof(M1PackDenseEntry);
    const std::uint64_t expert_table_offset = dense_table_offset + dense_table_bytes;
    const std::uint64_t total_experts =
        static_cast<std::uint64_t>(expert_layers.size()) * expert_count;
    const std::uint64_t expert_table_bytes = total_experts * sizeof(M1PackExpertEntry);
    const std::uint64_t ple_table_offset = expert_table_offset + expert_table_bytes;
    const std::uint64_t ple_table_bytes =
        static_cast<std::uint64_t>(classified.ple_src.size()) * sizeof(M1PackPleEntry);

    const std::uint64_t dense_region_offset =
        align_up(ple_table_offset + ple_table_bytes, kWeightPackPageSize);
    const std::uint64_t expert_region_offset =
        align_up(dense_region_offset + dense_region_size, kWeightPackPageSize);

    std::vector<M1PackExpertEntry> expert_entries;
    expert_entries.reserve(static_cast<std::size_t>(total_experts));
    std::uint64_t expert_cursor = expert_region_offset;

    for (const auto& [layer, group] : expert_layers) {
        const bool is_fused = (group.gate_up != nullptr);
        const std::uint64_t g_sz =
            (is_fused ? group.gate_up->byte_size : group.gate->byte_size) / expert_count;
        const std::uint64_t u_sz = is_fused ? 0 : (group.up->byte_size / expert_count);
        const std::uint64_t d_sz = group.down->byte_size / expert_count;
        const std::uint64_t payload_sz = g_sz + u_sz + d_sz;
        const std::uint64_t aligned_sz = align_up(payload_sz, kWeightPackPageSize);

        for (std::uint32_t e = 0; e < expert_count; ++e) {
            M1PackExpertEntry entry{};
            entry.layer = layer;
            entry.expert_id = e;
            entry.file_offset = expert_cursor;
            entry.aligned_size = aligned_sz;
            entry.payload_size = payload_sz;
            entry.gate_offset = 0;
            entry.gate_size = static_cast<std::uint32_t>(g_sz);
            entry.up_offset = is_fused ? 0 : static_cast<std::uint32_t>(g_sz);
            entry.up_size = static_cast<std::uint32_t>(u_sz);
            entry.down_offset = static_cast<std::uint32_t>(g_sz + u_sz);
            entry.down_size = static_cast<std::uint32_t>(d_sz);
            entry.gate_type = static_cast<std::uint32_t>(
                is_fused ? group.gate_up->type : group.gate->type);
            entry.up_type = static_cast<std::uint32_t>(
                is_fused ? group.gate_up->type : group.up->type);
            entry.down_type = static_cast<std::uint32_t>(group.down->type);
            entry.is_fused_gate_up = is_fused ? 1 : 0;
            expert_entries.push_back(entry);
            expert_cursor += aligned_sz;
        }
    }
    const std::uint64_t expert_region_size = expert_cursor - expert_region_offset;

    // PLE extents follow the expert region, each one 16 KiB aligned.
    const std::uint64_t ple_region_offset = align_up(expert_cursor, kWeightPackPageSize);
    std::vector<M1PackPleEntry> ple_entries;
    ple_entries.reserve(classified.ple_src.size());
    std::uint64_t ple_cursor = ple_region_offset;
    for (const TensorDescriptor* t : classified.ple_src) {
        if (t->name.size() >= sizeof(M1PackPleEntry::name)) {
            throw WeightPackError("tensor name exceeds 127 bytes: " + t->name);
        }
        M1PackPleEntry entry{};
        std::memcpy(entry.name, t->name.data(), t->name.size());
        entry.n_dims = t->n_dims;
        entry.type = static_cast<std::uint32_t>(t->type);
        for (std::uint32_t d = 0; d < 4; ++d) {
            entry.dims[d] = t->dims[d];
        }
        entry.file_offset = ple_cursor;
        entry.aligned_size = align_up(t->byte_size, kWeightPackPageSize);
        entry.payload_size = t->byte_size;
        ple_entries.push_back(entry);
        ple_cursor += entry.aligned_size;
    }
    const std::uint64_t ple_region_size = ple_cursor - ple_region_offset;
    const std::uint64_t total_file_size = ple_cursor;

    M1PackHeader hdr{};
    std::memcpy(hdr.magic, WeightPack::kMagic.data(), 4);
    hdr.format_version = WeightPack::kFormatVersion;
    if (src.architecture().size() >= sizeof(hdr.architecture)) {
        throw WeightPackError("architecture name exceeds 31 bytes");
    }
    std::memcpy(hdr.architecture, src.architecture().data(), src.architecture().size());
    hdr.layer_count = layer_count;
    hdr.expert_count = expert_count;
    hdr.kv_count = src.kv_count();
    hdr.kv_blob_offset = kv_blob_offset;
    hdr.kv_blob_size = kv_blob_size;
    hdr.dense_table_offset = dense_table_offset;
    hdr.dense_tensor_count = dense_entries.size();
    hdr.expert_table_offset = expert_table_offset;
    hdr.expert_extent_count = expert_entries.size();
    hdr.dense_region_offset = dense_region_offset;
    hdr.dense_region_size = dense_region_size;
    hdr.expert_region_offset = expert_region_offset;
    hdr.expert_region_size = expert_region_size;
    hdr.ple_table_offset = ple_table_offset;
    hdr.ple_extent_count = ple_entries.size();
    hdr.ple_region_offset = ple_region_offset;
    hdr.ple_region_size = ple_region_size;
    if (downcast_count > 0) {
        hdr.flags |= kFlagQuantizedSharedQ8;
    }
    hdr.file_size = total_file_size;
    hdr.checksum = compute_index_checksum(hdr, dense_entries, expert_entries, ple_entries);

    if (output_m1pack.has_parent_path()) {
        std::filesystem::create_directories(output_m1pack.parent_path());
    }
    const std::filesystem::path tmp_path =
        output_m1pack.string() + ".tmp-" + std::to_string(::getpid());

    {
        ScopedFd out_fd(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (out_fd.fd < 0) {
            throw WeightPackError("failed to create output .m1pack: " + tmp_path.string());
        }

        std::vector<std::uint8_t> scratch(kStreamBufferBytes, 0);

        // 1. 16 KiB header page.
        write_exact(out_fd.fd, &hdr, sizeof(hdr));
        write_zeros(out_fd.fd, kWeightPackPageSize - sizeof(hdr), scratch);

        // 2. Verbatim GGUF KV blob + padding to dense_table_offset.
        copy_file_range(src_fds.fd(0), src.kv_blob_offset(), out_fd.fd, kv_blob_size, scratch);
        write_zeros(out_fd.fd, dense_table_offset - (kv_blob_offset + kv_blob_size), scratch);

        // 3. Dense tensor table + expert extent table + PLE extent table +
        //    padding to dense_region_offset.
        if (dense_table_bytes > 0) {
            write_exact(out_fd.fd, dense_entries.data(), dense_table_bytes);
        }
        if (expert_table_bytes > 0) {
            write_exact(out_fd.fd, expert_entries.data(), expert_table_bytes);
        }
        if (ple_table_bytes > 0) {
            write_exact(out_fd.fd, ple_entries.data(), ple_table_bytes);
        }
        write_zeros(out_fd.fd, dense_region_offset - (ple_table_offset + ple_table_bytes),
                    scratch);

        // 4. Pinned dense region.
        std::uint64_t written_dense = 0;
        for (std::size_t i = 0; i < dense_src.size(); ++i) {
            const auto& entry = dense_entries[i];
            if (entry.region_offset > written_dense) {
                write_zeros(out_fd.fd, entry.region_offset - written_dense, scratch);
                written_dense = entry.region_offset;
            }
            if (dense_downcast[i]) {
                const TensorDescriptor* t = dense_src[i];
                const std::uint64_t row_elems = t->dims[0];
                const std::uint64_t row_src_bytes = row_elems * 2ULL;
                const std::uint64_t rows = t->dims[1];
                std::vector<std::uint8_t> row_buf(static_cast<std::size_t>(row_src_bytes));
                for (std::uint64_t r = 0; r < rows; ++r) {
                    if (!pread_exact(src_fds.fd(t->shard), row_buf.data(),
                                     static_cast<std::size_t>(row_src_bytes),
                                     t->file_offset + r * row_src_bytes)) {
                        throw WeightPackError("short read while downcasting " + t->name);
                    }
                    const auto q8_row = quantize_16bit_to_q8_0(
                        row_buf.data(), static_cast<std::size_t>(row_elems), t->type);
                    write_exact(out_fd.fd, q8_row.data(), q8_row.size());
                }
            } else {
                copy_file_range(src_fds.fd(dense_src[i]->shard), dense_src[i]->file_offset,
                                out_fd.fd, entry.byte_size, scratch);
            }
            written_dense += entry.byte_size;
        }
        if (dense_region_size > written_dense) {
            write_zeros(out_fd.fd, dense_region_size - written_dense, scratch);
        }

        // 5. Expert extents (16 KiB-aligned, gate/up/down side by side).
        std::size_t ext_idx = 0;
        for (const auto& [layer, group] : expert_layers) {
            (void)layer;
            const bool is_fused = (group.gate_up != nullptr);
            for (std::uint32_t e = 0; e < expert_count; ++e) {
                const auto& ext = expert_entries[ext_idx++];
                const std::uint64_t g_src =
                    (is_fused ? group.gate_up->file_offset : group.gate->file_offset) +
                    static_cast<std::uint64_t>(e) * ext.gate_size;
                copy_file_range(src_fds.fd(is_fused ? group.gate_up->shard : group.gate->shard),
                                g_src, out_fd.fd, ext.gate_size, scratch);

                if (!is_fused) {
                    const std::uint64_t u_src =
                        group.up->file_offset + static_cast<std::uint64_t>(e) * ext.up_size;
                    copy_file_range(src_fds.fd(group.up->shard), u_src, out_fd.fd,
                                    ext.up_size, scratch);
                }

                const std::uint64_t d_src =
                    group.down->file_offset + static_cast<std::uint64_t>(e) * ext.down_size;
                copy_file_range(src_fds.fd(group.down->shard), d_src, out_fd.fd,
                                ext.down_size, scratch);

                if (ext.aligned_size > ext.payload_size) {
                    write_zeros(out_fd.fd, ext.aligned_size - ext.payload_size, scratch);
                }
            }
        }

        // 6. PLE extents (16 KiB-aligned streamed region).
        for (std::size_t i = 0; i < classified.ple_src.size(); ++i) {
            const auto& entry = ple_entries[i];
            const TensorDescriptor* t = classified.ple_src[i];
            copy_file_range(src_fds.fd(t->shard), t->file_offset, out_fd.fd,
                            entry.payload_size, scratch);
            if (entry.aligned_size > entry.payload_size) {
                write_zeros(out_fd.fd, entry.aligned_size - entry.payload_size, scratch);
            }
        }
    }

    std::filesystem::rename(tmp_path, output_m1pack);

    if (options.verify_after_write) {
        (void)WeightPack::open(output_m1pack);
    }

    PackResult result;
    result.output_path = output_m1pack;
    result.architecture = src.architecture();
    result.layer_count = layer_count;
    result.expert_count = expert_count;
    result.dense_tensor_count = dense_entries.size();
    result.expert_extent_count = expert_entries.size();
    result.dense_region_size = dense_region_size;
    result.expert_region_size = expert_region_size;
    result.ple_extent_count = ple_entries.size();
    result.ple_region_size = ple_region_size;
    result.downcast_tensor_count = downcast_count;
    result.downcast_bytes_saved = downcast_bytes_saved;
    result.total_file_size = total_file_size;
    result.checksum = hdr.checksum;
    return result;
}

bool verify_pack_bit_parity(const std::filesystem::path& gguf_path,
                            const std::filesystem::path& m1pack_path) {
    const GgufFile src = GgufFile::open(gguf_path);
    const WeightPack wp = WeightPack::open(m1pack_path);
    if (!wp.is_m1pack()) {
        return false;
    }

    std::vector<int> src_fds;
    src_fds.reserve(src.shard_count());
    for (std::uint32_t s = 0; s < src.shard_count(); ++s) {
        const int fd = ::open(src.shard_path(s).c_str(), O_RDONLY);
        if (fd < 0) {
            for (const int f : src_fds) ::close(f);
            return false;
        }
        src_fds.push_back(fd);
    }
    const int dst_fd = ::open(m1pack_path.c_str(), O_RDONLY);
    if (dst_fd < 0) {
        for (const int f : src_fds) ::close(f);
        return false;
    }
    auto close_src = [&src_fds]() {
        for (const int f : src_fds) ::close(f);
    };
    auto fail = [&]() {
        close_src();
        ::close(dst_fd);
        return false;
    };

    std::vector<std::uint8_t> buf_a;
    std::vector<std::uint8_t> buf_b;
    constexpr std::size_t kChunk = 4ULL * 1024 * 1024;
    buf_a.resize(kChunk);
    buf_b.resize(kChunk);

    for (const auto& dt : wp.dense_tensors()) {
        const auto* st = src.find_tensor(dt.name);
        if (!st) {
            return fail();
        }
        const bool is_q8_downcast =
            dt.type == GgmlType::Q8_0 &&
            (st->type == GgmlType::F16 || st->type == GgmlType::BF16) &&
            is_eligible_for_shared_q8(*st, 0u);
        if (is_q8_downcast) {
            const std::uint64_t row_elems = st->dims[0];
            const std::uint64_t row_src_bytes = row_elems * 2ULL;
            const std::uint64_t row_q8_bytes = (row_elems / 32ULL) * 34ULL;
            const std::uint64_t rows = st->dims[1];
            if (dt.byte_size != row_q8_bytes * rows) {
                return fail();
            }
            std::vector<std::uint8_t> row_src(static_cast<std::size_t>(row_src_bytes));
            std::vector<std::uint8_t> row_dst(static_cast<std::size_t>(row_q8_bytes));
            for (std::uint64_t r = 0; r < rows; ++r) {
                if (!pread_exact(src_fds[st->shard], row_src.data(),
                                 static_cast<std::size_t>(row_src_bytes),
                                 st->file_offset + r * row_src_bytes) ||
                    !pread_exact(dst_fd, row_dst.data(),
                                 static_cast<std::size_t>(row_q8_bytes),
                                 dt.file_offset + r * row_q8_bytes)) {
                    return fail();
                }
                const auto expected = quantize_16bit_to_q8_0(
                    row_src.data(), static_cast<std::size_t>(row_elems), st->type);
                if (std::memcmp(expected.data(), row_dst.data(), expected.size()) != 0) {
                    return fail();
                }
            }
            continue;
        }
        if (st->byte_size != dt.byte_size || st->type != dt.type) {
            return fail();
        }
        std::uint64_t rem = dt.byte_size;
        std::uint64_t off = 0;
        while (rem > 0) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kChunk));
            if (!pread_exact(src_fds[st->shard], buf_a.data(), take, st->file_offset + off) ||
                !pread_exact(dst_fd, buf_b.data(), take, dt.file_offset + off) ||
                std::memcmp(buf_a.data(), buf_b.data(), take) != 0) {
                return fail();
            }
            off += take;
            rem -= take;
        }
    }

    // PLE extents must tile the streamed region exactly, and every byte of an
    // extent (payload plus zero alignment padding) must match the source.
    // Stream in bounded chunks so >10 GiB PLE tables never allocate full copies.
    std::uint64_t ple_cursor = wp.ple_region_offset();
    for (const auto& ple : wp.ple_extents()) {
        const auto* st = src.find_tensor(ple.name);
        if (!st || st->byte_size != ple.payload_size || st->type != ple.type ||
            ple.aligned_size < ple.payload_size ||
            ple.file_offset != ple_cursor ||
            ple.file_offset + ple.aligned_size >
                wp.ple_region_offset() + wp.ple_region_size()) {
            return fail();
        }
        ple_cursor += ple.aligned_size;

        std::uint64_t rem = ple.payload_size;
        std::uint64_t off = 0;
        while (rem > 0) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kChunk));
            if (!pread_exact(src_fds[st->shard], buf_a.data(), take, st->file_offset + off) ||
                !pread_exact(dst_fd, buf_b.data(), take, ple.file_offset + off) ||
                std::memcmp(buf_a.data(), buf_b.data(), take) != 0) {
                return fail();
            }
            off += take;
            rem -= take;
        }

        std::uint64_t pad_rem = ple.aligned_size - ple.payload_size;
        std::uint64_t pad_off = ple.file_offset + ple.payload_size;
        while (pad_rem > 0) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(pad_rem, kChunk));
            if (!pread_exact(dst_fd, buf_b.data(), take, pad_off) ||
                !std::all_of(buf_b.begin(), buf_b.begin() + static_cast<std::ptrdiff_t>(take),
                             [](std::uint8_t v) { return v == 0; })) {
                return fail();
            }
            pad_off += take;
            pad_rem -= take;
        }
    }
    if (ple_cursor != wp.ple_region_offset() + wp.ple_region_size()) {
        return fail();
    }

    for (const auto& ext : wp.expert_extents()) {
        std::vector<std::uint8_t> packed(static_cast<std::size_t>(ext.aligned_size));
        wp.read_expert(ext.layer, ext.expert_id, packed.data(), packed.size());

        const std::string prefix = "blk." + std::to_string(ext.layer) + ".";
        const auto* g_t = src.find_tensor(
            prefix + (ext.is_fused_gate_up ? "ffn_gate_up_exps.weight" : "ffn_gate_exps.weight"));
        const auto* d_t = src.find_tensor(prefix + "ffn_down_exps.weight");
        if (!g_t || !d_t) {
            return fail();
        }
        std::vector<std::uint8_t> raw_g(ext.gate_size);
        if (!pread_exact(src_fds[g_t->shard], raw_g.data(), ext.gate_size,
                         g_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.gate_size) ||
            std::memcmp(packed.data() + ext.gate_offset, raw_g.data(), ext.gate_size) != 0) {
            return fail();
        }
        if (!ext.is_fused_gate_up && ext.up_size > 0) {
            const auto* u_t = src.find_tensor(prefix + "ffn_up_exps.weight");
            std::vector<std::uint8_t> raw_u(ext.up_size);
            if (!u_t ||
                !pread_exact(src_fds[u_t->shard], raw_u.data(), ext.up_size,
                             u_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.up_size) ||
                std::memcmp(packed.data() + ext.up_offset, raw_u.data(), ext.up_size) != 0) {
                return fail();
            }
        }
        std::vector<std::uint8_t> raw_d(ext.down_size);
        if (!pread_exact(src_fds[d_t->shard], raw_d.data(), ext.down_size,
                         d_t->file_offset + static_cast<std::uint64_t>(ext.expert_id) * ext.down_size) ||
            std::memcmp(packed.data() + ext.down_offset, raw_d.data(), ext.down_size) != 0) {
            return fail();
        }
    }

    close_src();
    ::close(dst_fd);
    return true;
}

WeightPack WeightPack::open(const std::filesystem::path& path) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        throw WeightPackError("failed to open weight file: " + path.string());
    }
    struct stat st {};
    if (::fstat(fd.fd, &st) != 0 || st.st_size < 4) {
        throw WeightPackError("invalid weight file: " + path.string());
    }
    const std::uint64_t actual_size = static_cast<std::uint64_t>(st.st_size);

    char magic[4] = {};
    read_exact(fd.fd, magic, 4, 0);

    if (std::memcmp(magic, "GGUF", 4) == 0) {
        const GgufFile src = GgufFile::open(path);
        const ClassifiedTensors classified = classify_gguf_tensors(src);

        WeightPack wp;
        wp.is_m1pack_ = false;
        wp.path_ = path;
        wp.shard_paths_ = src.shard_paths();
        wp.architecture_ = src.architecture();
        wp.format_version_ = 0;
        wp.layer_count_ = classified.layer_count;
        wp.expert_count_ = classified.expert_count;
        wp.file_size_ = src.file_size();
        wp.kv_count_ = src.kv_count();
        wp.kv_ = src.kv();

        wp.dense_tensors_.reserve(classified.dense_src.size());
        for (const TensorDescriptor* t : classified.dense_src) {
            TensorDescriptor d;
            d.name = t->name;
            d.n_dims = t->n_dims;
            d.dims = t->dims;
            d.type = t->type;
            d.region_offset = t->region_offset;
            d.file_offset = t->file_offset;
            d.byte_size = t->byte_size;
            d.shard = t->shard;
            wp.dense_index_.emplace(d.name, wp.dense_tensors_.size());
            wp.dense_tensors_.push_back(std::move(d));
        }

        wp.ple_extents_.reserve(classified.ple_src.size());
        for (const TensorDescriptor* t : classified.ple_src) {
            PleExtent ext;
            ext.name = t->name;
            ext.n_dims = t->n_dims;
            ext.dims = t->dims;
            ext.type = t->type;
            ext.file_offset = t->file_offset;
            ext.aligned_size = align_up(t->byte_size, kWeightPackPageSize);
            ext.payload_size = t->byte_size;
            ext.shard = t->shard;
            wp.ple_index_.emplace(ext.name, wp.ple_extents_.size());
            wp.ple_extents_.push_back(std::move(ext));
        }

        const std::uint32_t n_exp = classified.expert_count;
        wp.expert_extents_.reserve(classified.expert_layers.size() * n_exp);
        for (const auto& [layer, group] : classified.expert_layers) {
            const bool is_fused = (group.gate_up != nullptr);
            const std::uint64_t g_sz =
                (is_fused ? group.gate_up->byte_size : group.gate->byte_size) / n_exp;
            const std::uint64_t u_sz = is_fused ? 0 : (group.up->byte_size / n_exp);
            const std::uint64_t d_sz = group.down->byte_size / n_exp;
            const std::uint64_t payload_sz = g_sz + u_sz + d_sz;

            for (std::uint32_t e = 0; e < n_exp; ++e) {
                ExpertExtent ext;
                ext.layer = layer;
                ext.expert_id = e;
                ext.payload_size = payload_sz;
                ext.aligned_size = align_up(payload_sz, kWeightPackPageSize);
                ext.gate_offset = 0;
                ext.gate_size = static_cast<std::uint32_t>(g_sz);
                ext.up_offset = is_fused ? 0 : static_cast<std::uint32_t>(g_sz);
                ext.up_size = static_cast<std::uint32_t>(u_sz);
                ext.down_offset = static_cast<std::uint32_t>(g_sz + u_sz);
                ext.down_size = static_cast<std::uint32_t>(d_sz);
                ext.gate_type = is_fused ? group.gate_up->type : group.gate->type;
                ext.up_type = is_fused ? group.gate_up->type : group.up->type;
                ext.down_type = group.down->type;
                ext.is_fused_gate_up = is_fused;
                ext.raw_gate_file_offset =
                    (is_fused ? group.gate_up->file_offset : group.gate->file_offset) +
                    static_cast<std::uint64_t>(e) * g_sz;
                ext.raw_up_file_offset = is_fused ? 0 : (group.up->file_offset +
                                                         static_cast<std::uint64_t>(e) * u_sz);
                ext.raw_down_file_offset =
                    group.down->file_offset + static_cast<std::uint64_t>(e) * d_sz;
                ext.raw_gate_shard = is_fused ? group.gate_up->shard : group.gate->shard;
                ext.raw_up_shard = is_fused ? 0 : group.up->shard;
                ext.raw_down_shard = group.down->shard;
                wp.expert_index_.emplace(expert_key(layer, e), wp.expert_extents_.size());
                wp.expert_extents_.push_back(ext);
            }
        }
        return wp;
    }

    if (std::memcmp(magic, kMagic.data(), 4) != 0) {
        throw WeightPackError("unrecognized weight file magic (expected M1PK or GGUF): " +
                              path.string());
    }

    if (actual_size < kWeightPackPageSize) {
        throw WeightPackError(".m1pack file smaller than 16 KiB header: " + path.string());
    }

    M1PackHeader hdr{};
    read_exact(fd.fd, &hdr, sizeof(hdr), 0);

    if (hdr.format_version != kFormatVersion) {
        std::string msg = "unsupported .m1pack format_version " +
                          std::to_string(hdr.format_version) + " (expected " +
                          std::to_string(kFormatVersion) + "); ";
        if (hdr.format_version < kFormatVersion) {
            msg += "repack the model with 'm1infer pack'";
        } else {
            msg += "upgrade m1infer to a build that reads this pack";
        }
        throw WeightPackError(msg);
    }
    if (hdr.file_size != actual_size) {
        throw WeightPackError(".m1pack file size mismatch");
    }
    if (hdr.dense_region_offset % kWeightPackPageSize != 0 ||
        hdr.dense_region_size % kWeightPackPageSize != 0 ||
        hdr.expert_region_offset % kWeightPackPageSize != 0 ||
        hdr.expert_region_size % kWeightPackPageSize != 0 ||
        hdr.ple_region_offset % kWeightPackPageSize != 0 ||
        hdr.ple_region_size % kWeightPackPageSize != 0) {
        throw WeightPackError(".m1pack region offsets/sizes are not 16 KiB aligned");
    }
    if (hdr.kv_blob_offset + hdr.kv_blob_size > actual_size ||
        hdr.dense_region_offset + hdr.dense_region_size > actual_size ||
        hdr.expert_region_offset + hdr.expert_region_size > actual_size ||
        hdr.ple_region_offset + hdr.ple_region_size > actual_size) {
        throw WeightPackError(".m1pack region exceeds file size");
    }

    const std::size_t dense_table_bytes =
        static_cast<std::size_t>(hdr.dense_tensor_count) * sizeof(M1PackDenseEntry);
    const std::size_t expert_table_bytes =
        static_cast<std::size_t>(hdr.expert_extent_count) * sizeof(M1PackExpertEntry);
    const std::size_t ple_table_bytes =
        static_cast<std::size_t>(hdr.ple_extent_count) * sizeof(M1PackPleEntry);
    if (hdr.dense_table_offset + dense_table_bytes > actual_size ||
        hdr.expert_table_offset + expert_table_bytes > actual_size ||
        hdr.ple_table_offset + ple_table_bytes > actual_size) {
        throw WeightPackError(".m1pack index tables exceed file size");
    }

    std::vector<M1PackDenseEntry> dense_entries(static_cast<std::size_t>(hdr.dense_tensor_count));
    if (dense_table_bytes > 0) {
        read_exact(fd.fd, dense_entries.data(), dense_table_bytes, hdr.dense_table_offset);
    }
    std::vector<M1PackExpertEntry> expert_entries(static_cast<std::size_t>(hdr.expert_extent_count));
    if (expert_table_bytes > 0) {
        read_exact(fd.fd, expert_entries.data(), expert_table_bytes, hdr.expert_table_offset);
    }
    std::vector<M1PackPleEntry> ple_entries(static_cast<std::size_t>(hdr.ple_extent_count));
    if (ple_table_bytes > 0) {
        read_exact(fd.fd, ple_entries.data(), ple_table_bytes, hdr.ple_table_offset);
    }

    const std::uint64_t expected_checksum =
        compute_index_checksum(hdr, dense_entries, expert_entries, ple_entries);
    if (expected_checksum != hdr.checksum) {
        throw WeightPackError(".m1pack xxHash64 checksum mismatch");
    }

    WeightPack wp;
    wp.is_m1pack_ = true;
    wp.path_ = path;
    wp.format_version_ = hdr.format_version;
    wp.architecture_ = std::string(hdr.architecture,
                                   ::strnlen(hdr.architecture, sizeof(hdr.architecture)));
    wp.layer_count_ = hdr.layer_count;
    wp.expert_count_ = hdr.expert_count;
    wp.file_size_ = hdr.file_size;
    wp.checksum_ = hdr.checksum;
    wp.dense_region_offset_ = hdr.dense_region_offset;
    wp.dense_region_size_ = hdr.dense_region_size;
    wp.expert_region_offset_ = hdr.expert_region_offset;
    wp.expert_region_size_ = hdr.expert_region_size;
    wp.ple_region_offset_ = hdr.ple_region_offset;
    wp.ple_region_size_ = hdr.ple_region_size;
    wp.shard_paths_.push_back(path);
    wp.kv_count_ = hdr.kv_count;

    if (hdr.kv_blob_size > 0) {
        std::vector<std::uint8_t> kv_blob(static_cast<std::size_t>(hdr.kv_blob_size));
        read_exact(fd.fd, kv_blob.data(), kv_blob.size(), hdr.kv_blob_offset);
        wp.kv_ = GgufFile::parse_kv_blob(kv_blob.data(), kv_blob.size(), hdr.kv_count);
    }

    wp.dense_tensors_.reserve(dense_entries.size());
    for (const auto& e : dense_entries) {
        TensorDescriptor d;
        d.name = std::string(e.name, ::strnlen(e.name, sizeof(e.name)));
        d.n_dims = e.n_dims;
        for (std::uint32_t i = 0; i < 4; ++i) d.dims[i] = e.dims[i];
        d.type = static_cast<GgmlType>(e.type);
        d.region_offset = e.region_offset;
        d.file_offset = hdr.dense_region_offset + e.region_offset;
        d.byte_size = e.byte_size;
        if (d.region_offset + d.byte_size > hdr.dense_region_size) {
            throw WeightPackError("dense tensor out of bounds: " + d.name);
        }
        wp.dense_index_.emplace(d.name, wp.dense_tensors_.size());
        wp.dense_tensors_.push_back(std::move(d));
    }

    wp.expert_extents_.reserve(expert_entries.size());
    for (const auto& e : expert_entries) {
        if (e.file_offset % kWeightPackPageSize != 0 ||
            e.aligned_size % kWeightPackPageSize != 0 ||
            e.file_offset + e.aligned_size > hdr.file_size) {
            throw WeightPackError("expert extent unaligned or out of bounds");
        }
        ExpertExtent ext;
        ext.layer = e.layer;
        ext.expert_id = e.expert_id;
        ext.file_offset = e.file_offset;
        ext.aligned_size = e.aligned_size;
        ext.payload_size = e.payload_size;
        ext.gate_offset = e.gate_offset;
        ext.gate_size = e.gate_size;
        ext.up_offset = e.up_offset;
        ext.up_size = e.up_size;
        ext.down_offset = e.down_offset;
        ext.down_size = e.down_size;
        ext.gate_type = static_cast<GgmlType>(e.gate_type);
        ext.up_type = static_cast<GgmlType>(e.up_type);
        ext.down_type = static_cast<GgmlType>(e.down_type);
        ext.is_fused_gate_up = (e.is_fused_gate_up != 0);
        wp.expert_index_.emplace(expert_key(ext.layer, ext.expert_id),
                                 wp.expert_extents_.size());
        wp.expert_extents_.push_back(ext);
    }

    wp.ple_extents_.reserve(ple_entries.size());
    for (const auto& e : ple_entries) {
        if (e.file_offset % kWeightPackPageSize != 0 ||
            e.aligned_size % kWeightPackPageSize != 0 ||
            e.file_offset + e.aligned_size > hdr.file_size ||
            e.payload_size > e.aligned_size) {
            throw WeightPackError("PLE extent unaligned or out of bounds");
        }
        PleExtent ext;
        ext.name = std::string(e.name, ::strnlen(e.name, sizeof(e.name)));
        ext.n_dims = e.n_dims;
        for (std::uint32_t i = 0; i < 4; ++i) ext.dims[i] = e.dims[i];
        ext.type = static_cast<GgmlType>(e.type);
        ext.file_offset = e.file_offset;
        ext.aligned_size = e.aligned_size;
        ext.payload_size = e.payload_size;
        ext.shard = 0;
        wp.ple_index_.emplace(ext.name, wp.ple_extents_.size());
        wp.ple_extents_.push_back(std::move(ext));
    }

    return wp;
}

const TensorDescriptor* WeightPack::find_dense_tensor(std::string_view name) const {
    const auto it = dense_index_.find(std::string(name));
    return it == dense_index_.end() ? nullptr : &dense_tensors_[it->second];
}

const ExpertExtent* WeightPack::find_expert(std::uint32_t layer, std::uint32_t expert_id) const {
    const auto it = expert_index_.find(expert_key(layer, expert_id));
    return it == expert_index_.end() ? nullptr : &expert_extents_[it->second];
}

void WeightPack::read_expert(std::uint32_t layer,
                             std::uint32_t expert_id,
                             void* dst,
                             std::size_t dst_bytes) const {
    const ExpertExtent* ext = find_expert(layer, expert_id);
    if (!ext) {
        throw WeightPackError("expert extent not found: layer=" + std::to_string(layer) +
                              " expert=" + std::to_string(expert_id));
    }
    ScopedFd fd(::open(path_.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        throw WeightPackError("failed to open weight file for expert read");
    }
    if (is_m1pack_) {
        if (dst_bytes < ext->aligned_size) {
            throw WeightPackError("destination buffer smaller than aligned_size");
        }
        read_exact(fd.fd, dst, static_cast<std::size_t>(ext->aligned_size), ext->file_offset);
    } else {
        if (dst_bytes < ext->payload_size) {
            throw WeightPackError("destination buffer smaller than payload_size");
        }
        auto* out = static_cast<std::uint8_t*>(dst);
        auto read_shard = [&](std::uint32_t shard, void* dst_slice, std::size_t n,
                              std::uint64_t offset) {
            ScopedFd slice_fd(::open(shard_path(shard).c_str(), O_RDONLY));
            if (slice_fd.fd < 0) {
                throw WeightPackError("failed to open GGUF shard for expert read");
            }
            read_exact(slice_fd.fd, dst_slice, n, offset);
        };
        read_shard(ext->raw_gate_shard, out + ext->gate_offset, ext->gate_size,
                   ext->raw_gate_file_offset);
        if (!ext->is_fused_gate_up && ext->up_size > 0) {
            read_shard(ext->raw_up_shard, out + ext->up_offset, ext->up_size,
                       ext->raw_up_file_offset);
        }
        read_shard(ext->raw_down_shard, out + ext->down_offset, ext->down_size,
                   ext->raw_down_file_offset);
    }
}

const PleExtent* WeightPack::find_ple(std::string_view name) const {
    const auto it = ple_index_.find(std::string(name));
    return it == ple_index_.end() ? nullptr : &ple_extents_[it->second];
}

void WeightPack::read_ple(std::string_view name, void* dst, std::size_t dst_bytes) const {
    const PleExtent* ext = find_ple(name);
    if (!ext) {
        throw WeightPackError("PLE extent not found: " + std::string(name));
    }
    if (is_m1pack_) {
        if (dst_bytes < ext->aligned_size) {
            throw WeightPackError("destination buffer smaller than aligned_size");
        }
        ScopedFd fd(::open(path_.c_str(), O_RDONLY));
        if (fd.fd < 0) {
            throw WeightPackError("failed to open weight file for PLE read");
        }
        read_exact(fd.fd, dst, static_cast<std::size_t>(ext->aligned_size), ext->file_offset);
    } else {
        if (dst_bytes < ext->payload_size) {
            throw WeightPackError("destination buffer smaller than payload_size");
        }
        ScopedFd fd(::open(shard_path(ext->shard).c_str(), O_RDONLY));
        if (fd.fd < 0) {
            throw WeightPackError("failed to open GGUF shard for PLE read");
        }
        read_exact(fd.fd, dst, static_cast<std::size_t>(ext->payload_size), ext->file_offset);
    }
}

bool WeightPack::has_kv(std::string_view key) const {
    return kv_.contains(std::string(key));
}

const GgufKvValue* WeightPack::find_kv(std::string_view key) const {
    const auto it = kv_.find(std::string(key));
    return it == kv_.end() ? nullptr : &it->second;
}

std::string WeightPack::get_string(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::string>(&kv->data);
    if (!p) throw WeightPackError("KV key is not string: " + std::string(key));
    return *p;
}

std::string WeightPack::get_string_or(std::string_view key, std::string_view fallback) const {
    const auto* kv = find_kv(key);
    if (!kv) return std::string(fallback);
    const auto* p = std::get_if<std::string>(&kv->data);
    return p ? *p : std::string(fallback);
}

std::uint32_t WeightPack::get_u32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data)) return *p;
    if (const auto* p = std::get_if<std::int32_t>(&kv->data); p && *p >= 0) {
        return static_cast<std::uint32_t>(*p);
    }
    throw WeightPackError("KV key is not uint32: " + std::string(key));
}

std::int32_t WeightPack::get_i32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    if (const auto* p = std::get_if<std::int32_t>(&kv->data)) return *p;
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data);
        p && *p <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return static_cast<std::int32_t>(*p);
    }
    throw WeightPackError("KV key is not int32: " + std::string(key));
}

std::uint64_t WeightPack::get_u64(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    if (const auto* p = std::get_if<std::uint64_t>(&kv->data)) return *p;
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data)) return *p;
    throw WeightPackError("KV key is not uint64: " + std::string(key));
}

float WeightPack::get_f32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    if (const auto* p = std::get_if<float>(&kv->data)) return *p;
    throw WeightPackError("KV key is not float32: " + std::string(key));
}

bool WeightPack::get_bool(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    if (const auto* p = std::get_if<bool>(&kv->data)) return *p;
    throw WeightPackError("KV key is not bool: " + std::string(key));
}

bool WeightPack::get_bool_or(std::string_view key, bool fallback) const {
    const auto* kv = find_kv(key);
    if (!kv) return fallback;
    const auto* p = std::get_if<bool>(&kv->data);
    return p ? *p : fallback;
}

const std::vector<std::string>& WeightPack::get_string_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<std::string>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not string array: " + std::string(key));
    return *p;
}

const std::vector<std::int32_t>& WeightPack::get_i32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<std::int32_t>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not int32 array: " + std::string(key));
    return *p;
}

const std::vector<std::uint32_t>& WeightPack::get_u32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<std::uint32_t>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not uint32 array: " + std::string(key));
    return *p;
}

const std::vector<std::uint64_t>& WeightPack::get_u64_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<std::uint64_t>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not uint64 array: " + std::string(key));
    return *p;
}

const std::vector<std::uint8_t>& WeightPack::get_bool_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<std::uint8_t>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not bool array: " + std::string(key));
    return *p;
}

const std::vector<float>& WeightPack::get_f32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) throw WeightPackError("missing KV key: " + std::string(key));
    const auto* p = std::get_if<std::vector<float>>(&kv->data);
    if (!p) throw WeightPackError("KV key is not float32 array: " + std::string(key));
    return *p;
}

} // namespace m1infer::weights
