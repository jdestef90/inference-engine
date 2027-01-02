#include <m1infer/weights/gguf.hpp>

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace m1infer::weights {

namespace {

constexpr std::uint64_t kMaxStringBytes = 64ULL * 1024 * 1024; // 64 MiB sanity cap
constexpr std::uint64_t kMaxArrayElements = 16ULL * 1024 * 1024;
constexpr std::uint64_t kMaxKvCount = 1024ULL * 1024;
constexpr std::uint64_t kMaxTensorCount = 1024ULL * 1024;

class BufferedFdReader {
public:
    explicit BufferedFdReader(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw GgufError("failed to open GGUF file: " + path.string());
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw GgufError("fstat failed on GGUF file: " + path.string());
        }
        if (st.st_size < 0) {
            ::close(fd_);
            throw GgufError("invalid negative file size: " + path.string());
        }
        file_size_ = static_cast<std::uint64_t>(st.st_size);
        buf_.resize(1024 * 1024);
    }

    ~BufferedFdReader() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    BufferedFdReader(const BufferedFdReader&) = delete;
    BufferedFdReader& operator=(const BufferedFdReader&) = delete;

    std::uint64_t file_size() const { return file_size_; }
    std::uint64_t offset() const { return file_pos_ - (buf_end_ - buf_pos_); }

    void read_bytes(void* dst, std::size_t n) {
        auto* out = static_cast<std::uint8_t*>(dst);
        std::size_t remaining = n;
        while (remaining > 0) {
            if (buf_pos_ == buf_end_) {
                refill();
                if (buf_pos_ == buf_end_) {
                    throw GgufError("unexpected EOF while reading GGUF");
                }
            }
            const std::size_t avail = buf_end_ - buf_pos_;
            const std::size_t take = std::min(avail, remaining);
            std::memcpy(out, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            out += take;
            remaining -= take;
        }
    }

    template <typename T>
    T read_pod() {
        T val{};
        read_bytes(&val, sizeof(T));
        return val;
    }

    std::string read_string() {
        const std::uint64_t len = read_pod<std::uint64_t>();
        if (len > kMaxStringBytes || len > file_size_ - offset()) {
            throw GgufError("invalid GGUF string length");
        }
        std::string s(static_cast<std::size_t>(len), '\0');
        if (len > 0) {
            read_bytes(s.data(), static_cast<std::size_t>(len));
        }
        return s;
    }

private:
    void refill() {
        buf_pos_ = 0;
        buf_end_ = 0;
        const ssize_t n = ::read(fd_, buf_.data(), buf_.size());
        if (n < 0) {
            throw GgufError("read() failed while parsing GGUF");
        }
        buf_end_ = static_cast<std::size_t>(n);
        file_pos_ += buf_end_;
    }

    int fd_ = -1;
    std::uint64_t file_size_ = 0;
    std::uint64_t file_pos_ = 0;
    std::vector<std::uint8_t> buf_;
    std::size_t buf_pos_ = 0;
    std::size_t buf_end_ = 0;
};

class MemoryBlobReader {
public:
    MemoryBlobReader(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {}

    std::uint64_t offset() const { return pos_; }

    void read_bytes(void* dst, std::size_t n) {
        if (n > size_ - pos_) {
            throw GgufError("unexpected EOF while reading GGUF KV blob");
        }
        if (n > 0) {
            std::memcpy(dst, data_ + pos_, n);
            pos_ += n;
        }
    }

    template <typename T>
    T read_pod() {
        T val{};
        read_bytes(&val, sizeof(T));
        return val;
    }

    std::string read_string() {
        const std::uint64_t len = read_pod<std::uint64_t>();
        if (len > kMaxStringBytes || len > size_ - pos_) {
            throw GgufError("invalid GGUF string length in KV blob");
        }
        std::string s(static_cast<std::size_t>(len), '\0');
        if (len > 0) {
            read_bytes(s.data(), static_cast<std::size_t>(len));
        }
        return s;
    }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t pos_ = 0;
};

bool is_valid_kv_type(std::uint32_t raw) {
    return raw <= static_cast<std::uint32_t>(GgufKvType::Float64);
}

bool is_scalar_kv_type(GgufKvType t) {
    return t != GgufKvType::Array;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t alignment) {
    return ((v + alignment - 1) / alignment) * alignment;
}

bool is_power_of_two(std::uint64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

bool is_skipped_tensor(std::string_view arch, std::string_view name) {
    // Qwen3.6-35B-A3B (qwen35moe) embeds an unused blk.40 nextn MTP layer
    // containing two BF16 router tensors; v1 skips blk.40.* rather than
    // adding BF16 kernels (ADR-0003, ARCHITECTURE.md §5).
    if (arch == "qwen35moe" && name.starts_with("blk.40.")) {
        return true;
    }
    return false;
}

template <typename Reader>
GgufKvValue read_kv_value(Reader& reader, GgufKvType type);

template <typename T, typename Reader>
std::vector<T> read_pod_array(Reader& reader, std::uint64_t len) {
    std::vector<T> out;
    out.resize(static_cast<std::size_t>(len));
    if (len > 0) {
        reader.read_bytes(out.data(), static_cast<std::size_t>(len) * sizeof(T));
    }
    return out;
}

template <typename Reader>
void skip_scalar_array(Reader& reader, GgufKvType elem_type, std::uint64_t len) {
    for (std::uint64_t i = 0; i < len; ++i) {
        (void)read_kv_value(reader, elem_type);
    }
}

template <typename Reader>
GgufKvValue read_kv_value(Reader& reader, GgufKvType type) {
    GgufKvValue val;
    val.type = type;
    switch (type) {
    case GgufKvType::Uint8:
        val.data = reader.template read_pod<std::uint8_t>();
        return val;
    case GgufKvType::Int8:
        val.data = reader.template read_pod<std::int8_t>();
        return val;
    case GgufKvType::Uint16:
        val.data = reader.template read_pod<std::uint16_t>();
        return val;
    case GgufKvType::Int16:
        val.data = reader.template read_pod<std::int16_t>();
        return val;
    case GgufKvType::Uint32:
        val.data = reader.template read_pod<std::uint32_t>();
        return val;
    case GgufKvType::Int32:
        val.data = reader.template read_pod<std::int32_t>();
        return val;
    case GgufKvType::Float32:
        val.data = reader.template read_pod<float>();
        return val;
    case GgufKvType::Bool: {
        const std::uint8_t b = reader.template read_pod<std::uint8_t>();
        if (b > 1) {
            throw GgufError("invalid boolean value in GGUF KV");
        }
        val.data = (b != 0);
        return val;
    }
    case GgufKvType::String:
        val.data = reader.read_string();
        return val;
    case GgufKvType::Uint64:
        val.data = reader.template read_pod<std::uint64_t>();
        return val;
    case GgufKvType::Int64:
        val.data = reader.template read_pod<std::int64_t>();
        return val;
    case GgufKvType::Float64:
        val.data = reader.template read_pod<double>();
        return val;
    case GgufKvType::Array: {
        const std::uint32_t raw_elem = reader.template read_pod<std::uint32_t>();
        if (!is_valid_kv_type(raw_elem)) {
            throw GgufError("unknown GGUF array element type");
        }
        const auto elem_type = static_cast<GgufKvType>(raw_elem);
        if (!is_scalar_kv_type(elem_type)) {
            throw GgufError("nested GGUF arrays are not supported");
        }
        const std::uint64_t len = reader.template read_pod<std::uint64_t>();
        if (len > kMaxArrayElements) {
            throw GgufError("GGUF array exceeds maximum element count");
        }
        val.array_elem_type = elem_type;
        switch (elem_type) {
        case GgufKvType::String: {
            std::vector<std::string> arr;
            arr.reserve(static_cast<std::size_t>(len));
            for (std::uint64_t i = 0; i < len; ++i) {
                arr.push_back(reader.read_string());
            }
            val.data = std::move(arr);
            return val;
        }
        case GgufKvType::Int32:
            val.data = read_pod_array<std::int32_t>(reader, len);
            return val;
        case GgufKvType::Uint32:
            val.data = read_pod_array<std::uint32_t>(reader, len);
            return val;
        case GgufKvType::Uint64:
            val.data = read_pod_array<std::uint64_t>(reader, len);
            return val;
        case GgufKvType::Float32:
            val.data = read_pod_array<float>(reader, len);
            return val;
        case GgufKvType::Bool:
        case GgufKvType::Uint8:
            val.data = read_pod_array<std::uint8_t>(reader, len);
            return val;
        default:
            // Preserve presence for other scalar array types (e.g. imatrix).
            skip_scalar_array(reader, elem_type, len);
            val.data = std::vector<std::uint8_t>{};
            return val;
        }
    }
    }
    throw GgufError("unknown GGUF KV type");
}

} // namespace

std::string_view to_string(GgmlType type) {
    switch (type) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::Q4_0: return "Q4_0";
    case GgmlType::Q4_1: return "Q4_1";
    case GgmlType::Q5_0: return "Q5_0";
    case GgmlType::Q5_1: return "Q5_1";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q8_1: return "Q8_1";
    case GgmlType::Q2_K: return "Q2_K";
    case GgmlType::Q3_K: return "Q3_K";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::Q5_K: return "Q5_K";
    case GgmlType::Q6_K: return "Q6_K";
    case GgmlType::Q8_K: return "Q8_K";
    case GgmlType::IQ2_XXS: return "IQ2_XXS";
    case GgmlType::IQ2_XS: return "IQ2_XS";
    case GgmlType::IQ3_XXS: return "IQ3_XXS";
    case GgmlType::IQ1_S: return "IQ1_S";
    case GgmlType::IQ4_NL: return "IQ4_NL";
    case GgmlType::IQ3_S: return "IQ3_S";
    case GgmlType::IQ2_S: return "IQ2_S";
    case GgmlType::IQ4_XS: return "IQ4_XS";
    case GgmlType::BF16: return "BF16";
    }
    return "unknown";
}

bool is_supported_v1_quant(GgmlType type) {
    switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::Q5_0:
    case GgmlType::Q8_0:
    case GgmlType::Q6_K:
    case GgmlType::Q5_K:
    case GgmlType::Q4_K:
    case GgmlType::IQ4_XS:
    case GgmlType::IQ4_NL:
    case GgmlType::IQ3_S:
        return true;
    default:
        return false;
    }
}

bool is_supported_architecture(std::string_view arch) {
    return arch == "qwen2" || arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" ||
           arch == "gemma4" || arch == "gemma4-assistant" ||
           arch == "dflash" || arch == "dflash2" || arch == "lfm2moe";
}

bool is_supported_quant_for(std::string_view arch, GgmlType type) {
    if (is_supported_v1_quant(type)) {
        return true;
    }
    // qwen4exp's Sparse Attention Indexer and PLE projections are BF16.
    if (arch == "qwen4exp" && type == GgmlType::BF16) {
        return true;
    }
    // lfm2moe, gemma4-assistant, and dflash/dflash2 draft models may store linear/expert tensors as Q4_0.
    return (arch == "lfm2moe" || arch == "gemma4-assistant" || arch == "dflash" ||
            arch == "dflash2") &&
           type == GgmlType::Q4_0;
}

std::pair<std::uint64_t, std::uint64_t> ggml_type_layout(GgmlType type) {
    switch (type) {
    case GgmlType::F32:    return {1, 4};
    case GgmlType::F16:    return {1, 2};
    case GgmlType::BF16:   return {1, 2};
    case GgmlType::Q4_0:   return {32, 18};
    case GgmlType::Q4_1:   return {32, 20};
    case GgmlType::Q5_0:   return {32, 22};
    case GgmlType::Q5_1:   return {32, 24};
    case GgmlType::Q8_0:   return {32, 34};
    case GgmlType::Q8_1:   return {32, 36};
    case GgmlType::Q2_K:   return {256, 84};
    case GgmlType::Q3_K:   return {256, 110};
    case GgmlType::Q4_K:   return {256, 144};
    case GgmlType::Q5_K:   return {256, 176};
    case GgmlType::Q6_K:   return {256, 210};
    case GgmlType::Q8_K:   return {256, 292};
    case GgmlType::IQ4_NL: return {32, 18};
    case GgmlType::IQ3_S:  return {256, 110};
    case GgmlType::IQ4_XS: return {256, 136};
    default:
        throw GgufError("unknown or unsupported GgmlType layout");
    }
}

std::uint64_t compute_tensor_bytes(const std::array<std::uint64_t, 4>& dims,
                                   std::uint32_t n_dims,
                                   GgmlType type) {
    if (n_dims == 0 || n_dims > 4) {
        throw GgufError("invalid tensor n_dims");
    }
    std::uint64_t n_elements = 1;
    for (std::uint32_t i = 0; i < n_dims; ++i) {
        if (dims[i] == 0) {
            throw GgufError("tensor dimension cannot be zero");
        }
        if (n_elements > std::numeric_limits<std::uint64_t>::max() / dims[i]) {
            throw GgufError("tensor element count overflow");
        }
        n_elements *= dims[i];
    }
    const auto [block_size, type_size] = ggml_type_layout(type);
    if (n_elements % block_size != 0) {
        throw GgufError("tensor element count not divisible by quant block size");
    }
    const std::uint64_t n_blocks = n_elements / block_size;
    if (n_blocks > std::numeric_limits<std::uint64_t>::max() / type_size) {
        throw GgufError("tensor byte size overflow");
    }
    return n_blocks * type_size;
}

namespace {

std::uint32_t kv_to_u32(const GgufKvValue& kv, std::string_view key) {
    if (const auto* p = std::get_if<std::uint8_t>(&kv.data)) return *p;
    if (const auto* p = std::get_if<std::int8_t>(&kv.data)) {
        if (*p >= 0) return static_cast<std::uint32_t>(*p);
    }
    if (const auto* p = std::get_if<std::uint16_t>(&kv.data)) return *p;
    if (const auto* p = std::get_if<std::int16_t>(&kv.data)) {
        if (*p >= 0) return static_cast<std::uint32_t>(*p);
    }
    if (const auto* p = std::get_if<std::uint32_t>(&kv.data)) return *p;
    if (const auto* p = std::get_if<std::int32_t>(&kv.data)) {
        if (*p >= 0) return static_cast<std::uint32_t>(*p);
    }
    if (const auto* p = std::get_if<std::uint64_t>(&kv.data)) return static_cast<std::uint32_t>(*p);
    if (const auto* p = std::get_if<std::int64_t>(&kv.data)) {
        if (*p >= 0) return static_cast<std::uint32_t>(*p);
    }
    throw GgufError("GGUF KV key is not an integer: " + std::string(key));
}

// Derives shard N's path from the first shard's `...-00001-of-00002.gguf`
// filename, preserving the existing digit width.
std::filesystem::path split_shard_path(const std::filesystem::path& first,
                                       std::uint32_t shard_index) {
    const std::string name = first.filename().string();
    const std::size_t of = name.rfind("-of-");
    if (of == std::string::npos) {
        throw GgufError("split GGUF filename lacks -of- pattern: " + name);
    }
    const std::size_t dash = name.rfind('-', of - 1);
    if (dash == std::string::npos) {
        throw GgufError("split GGUF filename lacks a shard index: " + name);
    }
    const std::string current = name.substr(dash + 1, of - dash - 1);
    std::string next = std::to_string(std::stoul(current) + shard_index);
    if (next.size() < current.size()) {
        next.insert(0, current.size() - next.size(), '0');
    }
    return first.parent_path() / (name.substr(0, dash + 1) + next + name.substr(of));
}

} // namespace

GgufFile GgufFile::open(const std::filesystem::path& path) {
    BufferedFdReader reader(path);

    if (reader.file_size() < 24) {
        throw GgufError("file too small to be a valid GGUF header");
    }

    const std::uint32_t magic = reader.read_pod<std::uint32_t>();
    if (magic != kMagic) {
        throw GgufError("invalid GGUF magic");
    }

    GgufFile file;
    file.path_ = path;
    file.file_size_ = reader.file_size();
    file.version_ = reader.read_pod<std::uint32_t>();
    if (file.version_ != kSupportedVersion) {
        throw GgufError("unsupported GGUF version (expected v3)");
    }

    file.tensor_count_ = reader.read_pod<std::uint64_t>();
    file.kv_count_ = reader.read_pod<std::uint64_t>();
    if (file.tensor_count_ > kMaxTensorCount || file.kv_count_ > kMaxKvCount) {
        throw GgufError("GGUF tensor_count or kv_count exceeds sanity limit");
    }

    file.kv_blob_offset_ = reader.offset();
    for (std::uint64_t i = 0; i < file.kv_count_; ++i) {
        std::string key = reader.read_string();
        const std::uint32_t raw_type = reader.read_pod<std::uint32_t>();
        if (!is_valid_kv_type(raw_type)) {
            throw GgufError("unknown GGUF KV type for key: " + key);
        }
        GgufKvValue val = read_kv_value(reader, static_cast<GgufKvType>(raw_type));
        file.kv_.insert_or_assign(std::move(key), std::move(val));
    }
    file.kv_blob_size_ = reader.offset() - file.kv_blob_offset_;

    if (const auto* align_kv = file.find_kv("general.alignment")) {
        std::uint64_t a = 0;
        if (const auto* u32 = std::get_if<std::uint32_t>(&align_kv->data)) {
            a = *u32;
        } else if (const auto* u64 = std::get_if<std::uint64_t>(&align_kv->data)) {
            a = *u64;
        } else {
            throw GgufError("general.alignment must be uint32 or uint64");
        }
        if (!is_power_of_two(a)) {
            throw GgufError("general.alignment must be a power of two");
        }
        file.alignment_ = a;
    }

    file.architecture_ = file.get_string("general.architecture");
    if (!is_supported_architecture(file.architecture_)) {
        throw GgufError("unsupported model architecture: " + file.architecture_);
    }

    std::uint32_t split_count = 1;
    if (const auto* kv = file.find_kv("split.count")) {
        split_count = kv_to_u32(*kv, "split.count");
    }
    if (split_count > 1) {
        std::uint32_t split_no = 0;
        if (const auto* kv = file.find_kv("split.no")) {
            split_no = kv_to_u32(*kv, "split.no");
        }
        if (split_no != 0) {
            throw GgufError("split GGUF: open the first shard (split.no = 0), got shard " +
                            std::to_string(split_no));
        }
    }
    file.shard_paths_.push_back(path);

    auto parse_shard = [&file](BufferedFdReader& r, std::uint32_t shard,
                               std::uint64_t tensor_count) {
        std::vector<TensorDescriptor> parsed;
        parsed.reserve(static_cast<std::size_t>(tensor_count));
        for (std::uint64_t i = 0; i < tensor_count; ++i) {
            TensorDescriptor desc;
            desc.name = r.read_string();
            desc.n_dims = r.read_pod<std::uint32_t>();
            if (desc.n_dims == 0 || desc.n_dims > 4) {
                throw GgufError("invalid tensor n_dims for: " + desc.name);
            }
            for (std::uint32_t d = 0; d < desc.n_dims; ++d) {
                desc.dims[d] = r.read_pod<std::uint64_t>();
            }
            const std::uint32_t raw_type = r.read_pod<std::uint32_t>();
            desc.type = static_cast<GgmlType>(raw_type);
            desc.region_offset = r.read_pod<std::uint64_t>();
            desc.shard = shard;
            desc.byte_size = compute_tensor_bytes(desc.dims, desc.n_dims, desc.type);
            desc.is_skipped = is_skipped_tensor(file.architecture_, desc.name);

            if (!desc.is_skipped &&
                !is_supported_quant_for(file.architecture_, desc.type)) {
                throw GgufError("unsupported quant type " + std::string(to_string(desc.type)) +
                                " for tensor: " + desc.name);
            }
            parsed.push_back(std::move(desc));
        }

        const std::uint64_t tensor_data_offset = align_up(r.offset(), file.alignment_);
        if (tensor_data_offset > r.file_size()) {
            throw GgufError("GGUF tensor_data_offset exceeds file size");
        }
        if (shard == 0) {
            file.tensor_data_offset_ = tensor_data_offset;
        }

        for (auto& desc : parsed) {
            if (desc.region_offset > r.file_size() - tensor_data_offset) {
                throw GgufError("tensor offset out of bounds: " + desc.name);
            }
            desc.file_offset = tensor_data_offset + desc.region_offset;
            if (desc.byte_size > r.file_size() - desc.file_offset) {
                throw GgufError("tensor data extends past EOF: " + desc.name);
            }

            if (desc.is_skipped) {
                file.skipped_tensors_.push_back(std::move(desc));
            } else {
                if (file.tensor_index_.contains(desc.name)) {
                    throw GgufError("duplicate tensor name: " + desc.name);
                }
                file.active_tensor_bytes_ += desc.byte_size;
                file.tensor_index_.emplace(desc.name, file.active_tensors_.size());
                file.active_tensors_.push_back(std::move(desc));
            }
        }
    };

    parse_shard(reader, 0, file.tensor_count_);

    for (std::uint32_t shard = 1; shard < split_count; ++shard) {
        const std::filesystem::path shard_path = split_shard_path(path, shard);
        BufferedFdReader shard_reader(shard_path);
        if (shard_reader.file_size() < 24 ||
            shard_reader.read_pod<std::uint32_t>() != kMagic) {
            throw GgufError("invalid split GGUF shard: " + shard_path.string());
        }
        if (shard_reader.read_pod<std::uint32_t>() != file.version_) {
            throw GgufError("split GGUF shard version mismatch: " + shard_path.string());
        }
        const std::uint64_t shard_tensors = shard_reader.read_pod<std::uint64_t>();
        const std::uint64_t shard_kv_count = shard_reader.read_pod<std::uint64_t>();
        if (shard_tensors > kMaxTensorCount || shard_kv_count > kMaxKvCount) {
            throw GgufError("split GGUF shard exceeds sanity limits: " + shard_path.string());
        }
        for (std::uint64_t i = 0; i < shard_kv_count; ++i) {
            (void)shard_reader.read_string();
            const std::uint32_t raw_type = shard_reader.read_pod<std::uint32_t>();
            if (!is_valid_kv_type(raw_type)) {
                throw GgufError("unknown GGUF KV type in split shard");
            }
            (void)read_kv_value(shard_reader, static_cast<GgufKvType>(raw_type));
        }
        file.shard_paths_.push_back(shard_path);
        parse_shard(shard_reader, shard, shard_tensors);
    }

    if (const auto* kv = file.find_kv("split.tensors.count")) {
        const std::uint64_t expected = kv_to_u32(*kv, "split.tensors.count");
        if (expected != file.active_tensors_.size() + file.skipped_tensors_.size()) {
            throw GgufError("split GGUF tensor count mismatch");
        }
    }

    return file;
}

std::unordered_map<std::string, GgufKvValue> GgufFile::parse_kv_blob(
    const std::uint8_t* data,
    std::size_t size,
    std::uint64_t kv_count) {
    if (kv_count > kMaxKvCount) {
        throw GgufError("GGUF kv_count exceeds sanity limit");
    }
    MemoryBlobReader reader(data, size);
    std::unordered_map<std::string, GgufKvValue> kv;
    kv.reserve(static_cast<std::size_t>(kv_count));
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key = reader.read_string();
        const std::uint32_t raw_type = reader.read_pod<std::uint32_t>();
        if (!is_valid_kv_type(raw_type)) {
            throw GgufError("unknown GGUF KV type for key: " + key);
        }
        GgufKvValue val = read_kv_value(reader, static_cast<GgufKvType>(raw_type));
        kv.insert_or_assign(std::move(key), std::move(val));
    }
    if (reader.offset() != size) {
        throw GgufError("GGUF KV blob has trailing unparsed bytes");
    }
    return kv;
}

const TensorDescriptor* GgufFile::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &active_tensors_[it->second];
}

bool GgufFile::has_kv(std::string_view key) const {
    return kv_.contains(std::string(key));
}

const GgufKvValue* GgufFile::find_kv(std::string_view key) const {
    const auto it = kv_.find(std::string(key));
    return it == kv_.end() ? nullptr : &it->second;
}

std::string GgufFile::get_string(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::string>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not a string: " + std::string(key));
    }
    return *p;
}

std::string GgufFile::get_string_or(std::string_view key, std::string_view fallback) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        return std::string(fallback);
    }
    const auto* p = std::get_if<std::string>(&kv->data);
    return p ? *p : std::string(fallback);
}

std::uint32_t GgufFile::get_u32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<std::int32_t>(&kv->data); p && *p >= 0) {
        return static_cast<std::uint32_t>(*p);
    }
    throw GgufError("GGUF KV key is not uint32: " + std::string(key));
}

std::int32_t GgufFile::get_i32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    if (const auto* p = std::get_if<std::int32_t>(&kv->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data);
        p && *p <= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        return static_cast<std::int32_t>(*p);
    }
    throw GgufError("GGUF KV key is not int32: " + std::string(key));
}

std::uint64_t GgufFile::get_u64(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    if (const auto* p = std::get_if<std::uint64_t>(&kv->data)) {
        return *p;
    }
    if (const auto* p = std::get_if<std::uint32_t>(&kv->data)) {
        return *p;
    }
    throw GgufError("GGUF KV key is not uint64: " + std::string(key));
}

float GgufFile::get_f32(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    if (const auto* p = std::get_if<float>(&kv->data)) {
        return *p;
    }
    throw GgufError("GGUF KV key is not float32: " + std::string(key));
}

bool GgufFile::get_bool(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    if (const auto* p = std::get_if<bool>(&kv->data)) {
        return *p;
    }
    throw GgufError("GGUF KV key is not bool: " + std::string(key));
}

bool GgufFile::get_bool_or(std::string_view key, bool fallback) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        return fallback;
    }
    const auto* p = std::get_if<bool>(&kv->data);
    return p ? *p : fallback;
}

const std::vector<std::string>& GgufFile::get_string_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<std::string>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not string array: " + std::string(key));
    }
    return *p;
}

const std::vector<std::int32_t>& GgufFile::get_i32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<std::int32_t>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not int32 array: " + std::string(key));
    }
    return *p;
}

const std::vector<std::uint32_t>& GgufFile::get_u32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<std::uint32_t>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not uint32 array: " + std::string(key));
    }
    return *p;
}

const std::vector<std::uint64_t>& GgufFile::get_u64_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<std::uint64_t>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not uint64 array: " + std::string(key));
    }
    return *p;
}

const std::vector<std::uint8_t>& GgufFile::get_bool_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<std::uint8_t>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not bool array: " + std::string(key));
    }
    return *p;
}

const std::vector<float>& GgufFile::get_f32_array(std::string_view key) const {
    const auto* kv = find_kv(key);
    if (!kv) {
        throw GgufError("missing GGUF KV key: " + std::string(key));
    }
    const auto* p = std::get_if<std::vector<float>>(&kv->data);
    if (!p) {
        throw GgufError("GGUF KV key is not float32 array: " + std::string(key));
    }
    return *p;
}

} // namespace m1infer::weights
