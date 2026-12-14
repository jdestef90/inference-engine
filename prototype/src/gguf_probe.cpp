#include "gguf_probe.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace proto {

AlignedBuf::AlignedBuf(size_t n) { allocate(n); }

AlignedBuf::~AlignedBuf() { release(); }

AlignedBuf::AlignedBuf(AlignedBuf&& other) noexcept
    : ptr(other.ptr), size(other.size), aligned(other.aligned) {
    other.ptr = nullptr;
    other.size = 0;
    other.aligned = 0;
}

AlignedBuf& AlignedBuf::operator=(AlignedBuf&& other) noexcept {
    if (this != &other) {
        release();
        ptr = other.ptr;
        size = other.size;
        aligned = other.aligned;
        other.ptr = nullptr;
        other.size = 0;
        other.aligned = 0;
    }
    return *this;
}

void AlignedBuf::allocate(size_t n) {
    release();
    if (n == 0) return;
    aligned = align_up_16k(n);
    if (posix_memalign(&ptr, kPageAlign, aligned) != 0) {
        ptr = nullptr;
        size = 0;
        aligned = 0;
        return;
    }
    size = n;
}

void AlignedBuf::release() {
    if (ptr) {
        std::free(ptr);
        ptr = nullptr;
    }
    size = 0;
    aligned = 0;
}

const GgufTensorInfo* GgufFile::find(const std::string& name) const {
    auto it = by_name.find(name);
    if (it == by_name.end()) return nullptr;
    return &tensors[it->second];
}

static void ggml_type_layout(uint32_t t, uint64_t& block_size, uint64_t& type_size) {
    switch (t) {
        case 0:  block_size = 1;   type_size = 4;   break; // F32
        case 1:  block_size = 1;   type_size = 2;   break; // F16
        case 2:  block_size = 32;  type_size = 18;  break; // Q4_0
        case 3:  block_size = 32;  type_size = 20;  break; // Q4_1
        case 6:  block_size = 32;  type_size = 22;  break; // Q5_0
        case 7:  block_size = 32;  type_size = 24;  break; // Q5_1
        case 8:  block_size = 32;  type_size = 34;  break; // Q8_0
        case 9:  block_size = 32;  type_size = 36;  break; // Q8_1
        case 10: block_size = 256; type_size = 84;  break; // Q2_K
        case 11: block_size = 256; type_size = 110; break; // Q3_K
        case 12: block_size = 256; type_size = 144; break; // Q4_K
        case 13: block_size = 256; type_size = 176; break; // Q5_K
        case 14: block_size = 256; type_size = 210; break; // Q6_K
        case 15: block_size = 256; type_size = 292; break; // Q8_K
        case 16: block_size = 256; type_size = 66;  break; // IQ2_XXS
        case 17: block_size = 256; type_size = 74;  break; // IQ2_XS
        case 18: block_size = 256; type_size = 98;  break; // IQ3_XXS
        case 19: block_size = 256; type_size = 50;  break; // IQ1_S
        case 20: block_size = 32;  type_size = 18;  break; // IQ4_NL
        case 21: block_size = 256; type_size = 110; break; // IQ3_S
        case 22: block_size = 256; type_size = 82;  break; // IQ2_S
        case 23: block_size = 256; type_size = 136; break; // IQ4_XS
        case 29: block_size = 256; type_size = 56;  break; // IQ1_M
        case 30: block_size = 1;   type_size = 2;   break; // BF16
        default: block_size = 1;   type_size = 0;   break;
    }
}

uint64_t ggml_tensor_bytes(uint32_t ggml_type, const std::vector<uint64_t>& dims) {
    if (dims.empty()) return 0;
    uint64_t block_size = 1, type_size = 0;
    ggml_type_layout(ggml_type, block_size, type_size);
    if (type_size == 0) return 0;
    uint64_t rows = 1;
    for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
    uint64_t row_blocks = (dims[0] + block_size - 1) / block_size;
    return rows * row_blocks * type_size;
}

class BufReader {
public:
    BufReader(int fd, uint64_t fsize) : fd_(fd), fsize_(fsize) {}

    bool read_bytes(void* dst, size_t n) {
        if (pos_ + n > fsize_) return false;
        while (n > 0) {
            if (buf_pos_ == buf_len_) {
                if (!refill()) return false;
            }
            size_t avail = buf_len_ - buf_pos_;
            size_t take = std::min(avail, n);
            std::memcpy(dst, buf_.data() + buf_pos_, take);
            buf_pos_ += take;
            pos_ += take;
            dst = static_cast<uint8_t*>(dst) + take;
            n -= take;
        }
        return true;
    }

    template <typename T>
    bool read(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > (1ULL << 28)) return false;
        s.resize(len);
        if (len > 0 && !read_bytes(s.data(), len)) return false;
        return true;
    }

    bool skip(uint64_t n) {
        if (pos_ + n > fsize_) return false;
        size_t avail = buf_len_ - buf_pos_;
        if (n <= avail) {
            buf_pos_ += n;
            pos_ += n;
            return true;
        }
        pos_ += n;
        buf_pos_ = 0;
        buf_len_ = 0;
        return true;
    }

    uint64_t tell() const { return pos_; }

private:
    bool refill() {
        uint64_t rem = fsize_ - pos_;
        size_t to_read = static_cast<size_t>(std::min<uint64_t>(rem, buf_.size()));
        if (to_read == 0) return false;
        ssize_t r = ::pread(fd_, buf_.data(), to_read, static_cast<off_t>(pos_));
        if (r <= 0) return false;
        buf_pos_ = 0;
        buf_len_ = static_cast<size_t>(r);
        return true;
    }

    int fd_;
    uint64_t fsize_;
    uint64_t pos_ = 0;
    std::vector<uint8_t> buf_ = std::vector<uint8_t>(1 << 20);
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
};

static bool skip_gguf_val(BufReader& br, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return br.skip(1);
        case 2: case 3: return br.skip(2);
        case 4: case 5: case 6: return br.skip(4);
        case 10: case 11: case 12: return br.skip(8);
        case 8: {
            uint64_t len = 0;
            if (!br.read(len)) return false;
            return br.skip(len);
        }
        case 9: {
            uint32_t atype = 0;
            uint64_t cnt = 0;
            if (!br.read(atype) || !br.read(cnt)) return false;
            switch (atype) {
                case 0: case 1: case 7: return br.skip(cnt * 1);
                case 2: case 3: return br.skip(cnt * 2);
                case 4: case 5: case 6: return br.skip(cnt * 4);
                case 10: case 11: case 12: return br.skip(cnt * 8);
                default:
                    for (uint64_t i = 0; i < cnt; ++i) {
                        if (!skip_gguf_val(br, atype)) return false;
                    }
                    return true;
            }
        }
        default: return false;
    }
}

bool parse_gguf(const std::string& path, GgufFile& out, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        err = "fstat failed on " + path;
        return false;
    }

    out = GgufFile{};
    out.path = path;
    out.file_size = static_cast<uint64_t>(st.st_size);

    BufReader br(fd, out.file_size);
    char magic[4]{};
    if (!br.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        ::close(fd);
        err = "Invalid GGUF magic in " + path;
        return false;
    }

    uint64_t n_tensors = 0, n_kv = 0;
    if (!br.read(out.version) || !br.read(n_tensors) || !br.read(n_kv)) {
        ::close(fd);
        err = "Truncated GGUF header in " + path;
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!br.read_str(key) || !br.read(vtype)) {
            ::close(fd);
            err = "Truncated GGUF KV in " + path;
            return false;
        }
        if (key == "general.alignment" && vtype == 4) {
            if (!br.read(out.alignment)) { ::close(fd); return false; }
        } else if (key == "general.architecture" && vtype == 8) {
            if (!br.read_str(out.architecture)) { ::close(fd); return false; }
        } else {
            if (!skip_gguf_val(br, vtype)) {
                ::close(fd);
                err = "Failed skipping GGUF KV " + key;
                return false;
            }
        }
    }

    out.tensors.resize(n_tensors);
    out.by_name.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto& ti = out.tensors[i];
        uint32_t ndims = 0;
        if (!br.read_str(ti.name) || !br.read(ndims) || ndims > 8) {
            ::close(fd);
            err = "Bad tensor header in " + path;
            return false;
        }
        ti.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!br.read(ti.dims[d])) { ::close(fd); return false; }
        }
        if (!br.read(ti.ggml_type) || !br.read(ti.rel_offset)) {
            ::close(fd);
            return false;
        }
        ti.byte_size = ggml_tensor_bytes(ti.ggml_type, ti.dims);
        out.by_name[ti.name] = static_cast<size_t>(i);
    }

    uint64_t pos = br.tell();
    uint64_t align = out.alignment ? out.alignment : 32;
    out.data_offset = ((pos + align - 1) / align) * align;
    for (auto& ti : out.tensors) {
        ti.abs_offset = out.data_offset + ti.rel_offset;
    }

    ::close(fd);
    return true;
}

int open_nocache(const std::string& path, bool write_mode) {
    int flags = write_mode ? (O_RDWR | O_CREAT | O_TRUNC) : O_RDONLY;
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd >= 0) {
        fcntl(fd, F_NOCACHE, 1);
    }
    return fd;
}

bool pread_exact(int fd, void* dst, size_t len, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, size_t len, uint64_t offset) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::pwrite(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

bool pread_slices_parallel(int fd, const std::vector<ReadSlice>& slices, int num_threads) {
    if (slices.empty()) return true;
    int threads = std::min<int>(num_threads, static_cast<int>(slices.size()));
    if (threads <= 1) {
        for (const auto& s : slices) {
            if (!pread_exact(fd, s.dst, s.len, s.file_offset)) return false;
        }
        return true;
    }
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            while (ok.load(std::memory_order_relaxed)) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= slices.size()) break;
                const auto& s = slices[i];
                if (!pread_exact(fd, s.dst, s.len, s.file_offset)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    return ok.load();
}

} // namespace proto
