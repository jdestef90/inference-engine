#include <m1infer/core/ple_table_cache.hpp>

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/weights/ple_table.hpp>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace m1infer::core {

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

std::uint64_t PleTableLayout::block_count() const {
    if (rows_per_block == 0) {
        return 0;
    }
    return (table_rows + rows_per_block - 1) / rows_per_block;
}

std::uint64_t PleTableLayout::slot_bytes() const {
    return page_align(static_cast<std::uint64_t>(rows_per_block) * row_bytes);
}

std::uint64_t PleTableLayout::block_data_bytes(std::uint64_t block) const {
    const std::uint64_t first_row = block * rows_per_block;
    if (first_row >= table_rows) {
        return 0;
    }
    const std::uint64_t rows = std::min<std::uint64_t>(rows_per_block, table_rows - first_row);
    return rows * row_bytes;
}

std::uint64_t PleTableLayout::block_file_offset(std::uint64_t block) const {
    return file_offset + block * rows_per_block * row_bytes;
}

PleTableLayout PleTableLayout::from_geometry(
    const weights::PleTableGeometry& geometry, std::uint32_t rows_per_block) {
    PleTableLayout out;
    out.path = geometry.path;
    out.file_offset = geometry.file_offset;
    out.row_bytes = geometry.row_bytes;
    out.table_rows = geometry.table_rows;
    out.rows_per_block = rows_per_block;
    return out;
}

std::uint64_t PleTableLayout::capacity_bytes(std::uint64_t max_bytes) const {
    const std::uint64_t slot = slot_bytes();
    if (slot == 0) {
        return 0;
    }
    std::uint64_t capacity = max_bytes;
    if (block_count() < capacity / slot) {
        capacity = block_count() * slot;
    }
    return std::max(capacity, slot);
}

// ---------------------------------------------------------------------------
// PleFetch
// ---------------------------------------------------------------------------

namespace {

// One-fetch-at-a-time gate shared by a PleTableCache and its outstanding
// PleFetch handles.
struct FetchGate {
    std::atomic<bool> in_flight{false};
};

} // namespace

struct PleFetch::Impl {
    std::shared_ptr<FetchGate> gate;
    std::vector<PleBlockPlacement> placements;
    ExpertStreamer::Batch batch;
    bool waited = false;

    void finish() {
        if (!waited) {
            waited = true;
            if (gate) {
                gate->in_flight.store(false, std::memory_order_release);
            }
        }
    }

    ~Impl() {
        if (!waited && batch.valid()) {
            try {
                batch.wait();
            } catch (...) {
                // A destructor must not throw; the I/O error was already
                // surfaced to anyone who waited, and the slots stay valid.
            }
        }
        finish();
    }
};

PleFetch::PleFetch() = default;
PleFetch::PleFetch(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
PleFetch::~PleFetch() = default;
PleFetch::PleFetch(PleFetch&&) noexcept = default;
PleFetch& PleFetch::operator=(PleFetch&&) noexcept = default;

bool PleFetch::valid() const { return impl_ != nullptr; }

const std::vector<PleBlockPlacement>& PleFetch::placements() const {
    static const std::vector<PleBlockPlacement> kEmpty;
    return impl_ ? impl_->placements : kEmpty;
}

void PleFetch::set_on_complete(std::function<void()> callback) {
    if (impl_) {
        impl_->batch.set_on_complete(std::move(callback));
    }
}

void PleFetch::wait() {
    if (!impl_ || impl_->waited) {
        return;
    }
    try {
        impl_->batch.wait();
    } catch (...) {
        impl_->finish();
        throw;
    }
    impl_->finish();
}

// ---------------------------------------------------------------------------
// PleTableCache
// ---------------------------------------------------------------------------

namespace {

struct LedgerHookState {
    MemoryLedger* ledger = nullptr;
    std::uint64_t slot_bytes = 0;
};

} // namespace

struct PleTableCache::Impl {
    PleTableLayout layout;
    std::uint8_t* backing = nullptr;
    std::uint64_t backing_bytes = 0;
    std::uint64_t slot_bytes = 0;
    std::uint32_t capacity_slots = 0;
    std::unique_ptr<ExpertCache> cache;
    std::unique_ptr<ExpertStreamer> streamer;
    std::shared_ptr<FetchGate> gate = std::make_shared<FetchGate>();
};

PleTableCache::PleTableCache(PleTableLayout layout, void* backing,
                             std::uint64_t backing_bytes, MemoryLedger& ledger,
                             std::uint32_t io_workers)
    : impl_(std::make_unique<Impl>()) {
    if (layout.path.empty() || layout.row_bytes == 0 || layout.table_rows == 0 ||
        layout.rows_per_block == 0) {
        throw std::invalid_argument("PleTableCache: incomplete table layout");
    }
    if (backing == nullptr) {
        throw std::invalid_argument("PleTableCache: backing pool is null");
    }
    impl_->layout = std::move(layout);
    impl_->backing = static_cast<std::uint8_t*>(backing);
    impl_->backing_bytes = backing_bytes;
    impl_->slot_bytes = impl_->layout.slot_bytes();
    impl_->capacity_slots =
        static_cast<std::uint32_t>(backing_bytes / impl_->slot_bytes);
    if (impl_->capacity_slots == 0) {
        throw std::invalid_argument("PleTableCache: backing pool smaller than one slot");
    }

    impl_->cache = std::make_unique<ExpertCache>(
        static_cast<std::uint64_t>(impl_->capacity_slots) * impl_->slot_bytes,
        impl_->slot_bytes);
    auto hook_state = std::make_shared<LedgerHookState>();
    hook_state->ledger = &ledger;
    hook_state->slot_bytes = impl_->slot_bytes;
    impl_->cache->set_ledger_hooks(
        [hook_state]() {
            if (hook_state->ledger == nullptr) {
                return true;
            }
            try {
                hook_state->ledger->reserve(page_align(hook_state->slot_bytes),
                                            LedgerCategory::Caches);
                return true;
            } catch (const std::bad_alloc&) {
                return false;
            }
        },
        [hook_state]() {
            if (hook_state->ledger != nullptr) {
                hook_state->ledger->release(page_align(hook_state->slot_bytes),
                                            LedgerCategory::Caches);
            }
        });
    impl_->streamer = std::make_unique<ExpertStreamer>(impl_->layout.path, io_workers);
}

PleTableCache::~PleTableCache() {
    if (impl_ && impl_->cache) {
        impl_->cache->clear(); // releases every ledger reservation via hooks
    }
}

PleFetch PleTableCache::fetch(std::span<const std::uint64_t> rows) {
    bool expected = false;
    if (!impl_->gate->in_flight.compare_exchange_strong(expected, true,
                                                       std::memory_order_acq_rel)) {
        throw std::logic_error(
            "PleTableCache: fetch() while a previous fetch is still outstanding");
    }

    bool mutated = false;
    try {
        // Validate before touching the cache so a bad row cannot leave a
        // half-admitted block behind.
        for (const std::uint64_t row : rows) {
            if (row >= impl_->layout.table_rows) {
                throw std::out_of_range("PleTableCache: row " + std::to_string(row) +
                                        " is past the table");
            }
        }

        std::vector<PleBlockPlacement> placements;
        std::vector<ExpertStreamer::Job> jobs;
        std::unordered_map<std::uint64_t, std::size_t> seen;
        for (const std::uint64_t row : rows) {
            const std::uint64_t block = row / impl_->layout.rows_per_block;
            if (seen.find(block) != seen.end()) {
                continue;
            }
            const std::uint64_t first_row = block * impl_->layout.rows_per_block;
            std::uint32_t slot = 0;
            bool hit = true;
            if (const auto cached = impl_->cache->lookup(block); cached.has_value()) {
                slot = *cached;
            } else {
                hit = false;
                const auto inserted = impl_->cache->insert(block);
                if (!inserted.has_value()) {
                    throw std::bad_alloc();
                }
                slot = *inserted;
                mutated = true;
            }
            seen.emplace(block, placements.size());
            placements.push_back({block, first_row, slot});
            if (!hit) {
                jobs.push_back({impl_->layout.block_file_offset(block),
                                impl_->backing + static_cast<std::uint64_t>(slot) *
                                                      impl_->slot_bytes,
                                static_cast<std::size_t>(
                                    impl_->layout.block_data_bytes(block))});
            }
        }

        auto fetch_impl = std::make_unique<PleFetch::Impl>();
        fetch_impl->gate = impl_->gate;
        fetch_impl->placements = std::move(placements);
        fetch_impl->batch = impl_->streamer->submit(std::move(jobs));
        return PleFetch(std::move(fetch_impl));
    } catch (...) {
        if (mutated) {
            // No data was read for these slots; drop them rather than leave
            // uninitialized rows looking resident.
            impl_->cache->clear();
        }
        impl_->gate->in_flight.store(false, std::memory_order_release);
        throw;
    }
}

PleCacheStats PleTableCache::stats() const {
    PleCacheStats out;
    const auto& cache_stats = impl_->cache->stats();
    out.hits = cache_stats.hits;
    out.misses = cache_stats.misses;
    out.inserts = cache_stats.inserts;
    out.evictions = cache_stats.evictions;
    out.trims = cache_stats.trims;
    out.resident_bytes = impl_->cache->resident_bytes();
    out.capacity_bytes = impl_->cache->capacity_bytes();
    const auto stream = impl_->streamer->stats();
    out.stream_jobs = stream.jobs_completed;
    out.stream_bytes = stream.bytes_completed;
    return out;
}

std::uint64_t PleTableCache::trim(std::uint64_t bytes) {
    return impl_->cache->trim_bytes(bytes);
}

void PleTableCache::clear() { impl_->cache->clear(); }

const PleTableLayout& PleTableCache::layout() const { return impl_->layout; }

void* PleTableCache::backing() const { return impl_->backing; }

std::uint64_t PleTableCache::backing_bytes() const { return impl_->backing_bytes; }

std::uint64_t PleTableCache::capacity_bytes() const {
    return static_cast<std::uint64_t>(impl_->capacity_slots) * impl_->slot_bytes;
}

std::uint64_t PleTableCache::resident_bytes() const {
    return impl_->cache->resident_bytes();
}

const void* PleTableCache::row_pointer(const PleBlockPlacement& placement,
                                       std::uint64_t row) const {
    const std::uint64_t first = placement.first_row;
    const std::uint64_t last =
        std::min<std::uint64_t>(first + impl_->layout.rows_per_block,
                               impl_->layout.table_rows);
    if (row < first || row >= last) {
        throw std::out_of_range("PleTableCache: row does not belong to the placement");
    }
    if (placement.slot >= impl_->capacity_slots) {
        throw std::out_of_range("PleTableCache: placement slot out of range");
    }
    return impl_->backing + static_cast<std::uint64_t>(placement.slot) *
                                impl_->slot_bytes +
           (row - first) * impl_->layout.row_bytes;
}

} // namespace m1infer::core
