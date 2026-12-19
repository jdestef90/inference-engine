#include <m1infer/core/ram_resident_loader.hpp>

#include <cerrno>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace m1infer::core {

namespace {

std::uint64_t align_up(std::uint64_t v, std::uint64_t alignment) {
    return ((v + alignment - 1) / alignment) * alignment;
}

void pread_exact(int fd, void* dst, std::uint64_t n_bytes, std::uint64_t file_offset) {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::uint64_t done = 0;
    while (done < n_bytes) {
        const std::size_t chunk = static_cast<std::size_t>(
            std::min<std::uint64_t>(n_bytes - done, 256ULL * 1024 * 1024));
        const ssize_t r = ::pread(fd, out + done, chunk,
                                  static_cast<off_t>(file_offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("pread() failed while loading GGUF weights");
        }
        if (r == 0) {
            throw std::runtime_error("unexpected EOF during pread() of GGUF weights");
        }
        done += static_cast<std::uint64_t>(r);
    }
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

// Opens every shard of a (possibly split) GGUF once and keeps the descriptors
// alive for the duration of a weight load.
class ShardFdSet {
public:
    explicit ShardFdSet(const weights::GgufFile& gguf) {
        fds_.reserve(gguf.shard_count());
        for (std::uint32_t s = 0; s < gguf.shard_count(); ++s) {
            open_shard(gguf.shard_path(s));
        }
    }
    explicit ShardFdSet(const weights::WeightPack& pack) {
        fds_.reserve(pack.shard_count());
        for (std::uint32_t s = 0; s < pack.shard_count(); ++s) {
            open_shard(pack.shard_path(s));
        }
    }
    ~ShardFdSet() {
        for (const int fd : fds_) {
            ::close(fd);
        }
    }
    ShardFdSet(const ShardFdSet&) = delete;
    ShardFdSet& operator=(const ShardFdSet&) = delete;

    int fd(std::uint32_t shard) const { return fds_.at(shard); }

private:
    void open_shard(const std::filesystem::path& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("failed to open GGUF shard for weight loading: " +
                                     path.string());
        }
        fds_.push_back(fd);
        if (::fcntl(fd, F_NOCACHE, 1) != 0) {
            throw std::runtime_error("fcntl(F_NOCACHE) failed on GGUF shard");
        }
    }

    std::vector<int> fds_;
};

} // namespace

RamResidentBudget compute_ram_resident_budget(const MemoryLedger& ledger,
                                              std::uint64_t weights_bytes,
                                              std::uint64_t scratch_bytes) {
    const std::uint64_t aligned_weights = page_align(weights_bytes);
    const std::uint64_t aligned_scratch = page_align(scratch_bytes);
    const std::uint64_t available = ledger.available_bytes();

    if (aligned_weights > available || aligned_scratch > available - aligned_weights) {
        throw std::bad_alloc();
    }

    RamResidentBudget budget;
    budget.ceiling_bytes = ledger.ceiling_bytes();
    budget.weights_bytes = aligned_weights;
    budget.scratch_bytes = aligned_scratch;
    budget.prefix_state_budget_bytes = available - aligned_weights - aligned_scratch;
    return budget;
}

RamResidentModelPool::~RamResidentModelPool() {
    unload();
}

RamResidentModelPool::RamResidentModelPool(RamResidentModelPool&& other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)),
      budget_(std::exchange(other.budget_, RamResidentBudget{})),
      buffer_(std::move(other.buffer_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      is_loaded_(std::exchange(other.is_loaded_, false)) {}

RamResidentModelPool& RamResidentModelPool::operator=(RamResidentModelPool&& other) noexcept {
    if (this != &other) {
        unload();
        ledger_ = std::exchange(other.ledger_, nullptr);
        budget_ = std::exchange(other.budget_, RamResidentBudget{});
        buffer_ = std::move(other.buffer_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        is_loaded_ = std::exchange(other.is_loaded_, false);
    }
    return *this;
}

RamResidentModelPool RamResidentModelPool::load(const weights::GgufFile& gguf,
                                                MemoryLedger& ledger,
                                                std::uint64_t scratch_bytes) {
    // Compute packed pool offsets (32-byte aligned per tensor) inside one
    // 16 KiB-aligned ZeroCopyBuffer.
    std::uint64_t pool_cursor = 0;
    std::vector<std::uint64_t> offsets;
    offsets.reserve(gguf.tensors().size());
    for (const auto& t : gguf.tensors()) {
        pool_cursor = align_up(pool_cursor, kTensorPoolAlignment);
        offsets.push_back(pool_cursor);
        pool_cursor += t.byte_size;
    }

    const RamResidentBudget budget =
        compute_ram_resident_budget(ledger, pool_cursor, scratch_bytes);

    bool reserved_weights = false;
    bool reserved_scratch = false;
    try {
        if (budget.weights_bytes > 0) {
            ledger.reserve(budget.weights_bytes, LedgerCategory::Weights);
            reserved_weights = true;
        }
        if (budget.scratch_bytes > 0) {
            ledger.reserve(budget.scratch_bytes, LedgerCategory::Scratch);
            reserved_scratch = true;
        }

        RamResidentModelPool pool;
        pool.ledger_ = &ledger;
        pool.budget_ = budget;
        pool.buffer_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(budget.weights_bytes));

        const ShardFdSet shards(gguf);

        auto* base = static_cast<std::uint8_t*>(pool.buffer_.contents());
        const auto& active = gguf.tensors();
        pool.tensors_.reserve(active.size());
        pool.tensor_index_.reserve(active.size());

        for (std::size_t i = 0; i < active.size(); ++i) {
            const auto& desc = active[i];
            const std::uint64_t buf_off = offsets[i];
            void* dst = base + buf_off;
            if (desc.byte_size > 0) {
                pread_exact(shards.fd(desc.shard), dst, desc.byte_size, desc.file_offset);
            }
            LoadedTensorView view;
            view.descriptor = desc;
            view.buffer_offset = buf_off;
            view.data = dst;
            pool.tensor_index_.emplace(desc.name, pool.tensors_.size());
            pool.tensors_.push_back(std::move(view));
        }

        pool.is_loaded_ = true;
        return pool;
    } catch (...) {
        if (reserved_scratch) {
            ledger.release(budget.scratch_bytes, LedgerCategory::Scratch);
        }
        if (reserved_weights) {
            ledger.release(budget.weights_bytes, LedgerCategory::Weights);
        }
        throw;
    }
}

RamResidentModelPool RamResidentModelPool::load(const weights::WeightPack& pack,
                                                MemoryLedger& ledger,
                                                std::uint64_t scratch_bytes) {
    std::uint64_t pool_cursor = 0;
    std::vector<std::uint64_t> offsets;
    offsets.reserve(pack.dense_tensors().size());
    for (const auto& t : pack.dense_tensors()) {
        pool_cursor = align_up(pool_cursor, kTensorPoolAlignment);
        offsets.push_back(pool_cursor);
        pool_cursor += t.byte_size;
    }

    const RamResidentBudget budget =
        compute_ram_resident_budget(ledger, pool_cursor, scratch_bytes);

    bool reserved_weights = false;
    bool reserved_scratch = false;
    try {
        if (budget.weights_bytes > 0) {
            ledger.reserve(budget.weights_bytes, LedgerCategory::Weights);
            reserved_weights = true;
        }
        if (budget.scratch_bytes > 0) {
            ledger.reserve(budget.scratch_bytes, LedgerCategory::Scratch);
            reserved_scratch = true;
        }

        RamResidentModelPool pool;
        pool.ledger_ = &ledger;
        pool.budget_ = budget;
        pool.buffer_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(budget.weights_bytes));

        const ShardFdSet shards(pack);

        auto* base = static_cast<std::uint8_t*>(pool.buffer_.contents());
        const auto& active = pack.dense_tensors();
        pool.tensors_.reserve(active.size());
        pool.tensor_index_.reserve(active.size());

        for (std::size_t i = 0; i < active.size(); ++i) {
            const auto& desc = active[i];
            const std::uint64_t buf_off = offsets[i];
            void* dst = base + buf_off;
            if (desc.byte_size > 0) {
                pread_exact(shards.fd(desc.shard), dst, desc.byte_size, desc.file_offset);
            }
            LoadedTensorView view;
            view.descriptor.name = desc.name;
            view.descriptor.n_dims = desc.n_dims;
            view.descriptor.dims = desc.dims;
            view.descriptor.type = desc.type;
            view.descriptor.offset = desc.region_offset;
            view.descriptor.file_offset = desc.file_offset;
            view.descriptor.byte_size = desc.byte_size;
            view.descriptor.shard = desc.shard;
            view.buffer_offset = buf_off;
            view.data = dst;
            pool.tensor_index_.emplace(desc.name, pool.tensors_.size());
            pool.tensors_.push_back(std::move(view));
        }

        pool.is_loaded_ = true;
        return pool;
    } catch (...) {
        if (reserved_scratch) {
            ledger.release(budget.scratch_bytes, LedgerCategory::Scratch);
        }
        if (reserved_weights) {
            ledger.release(budget.weights_bytes, LedgerCategory::Weights);
        }
        throw;
    }
}

void RamResidentModelPool::unload() noexcept {
    if (!is_loaded_) {
        return;
    }
    buffer_.release();
    tensors_.clear();
    tensor_index_.clear();
    if (ledger_ != nullptr) {
        if (budget_.scratch_bytes > 0) {
            ledger_->release(budget_.scratch_bytes, LedgerCategory::Scratch);
        }
        if (budget_.weights_bytes > 0) {
            ledger_->release(budget_.weights_bytes, LedgerCategory::Weights);
        }
    }
    ledger_ = nullptr;
    budget_ = RamResidentBudget{};
    is_loaded_ = false;
}

const LoadedTensorView* RamResidentModelPool::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

} // namespace m1infer::core
