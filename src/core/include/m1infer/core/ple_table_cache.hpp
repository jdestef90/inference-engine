#pragma once

#include <m1infer/core/memory_ledger.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace m1infer::weights {
struct PleTableGeometry;
} // namespace m1infer::weights

namespace m1infer::core {

// Slicing policy shared by every PLE consumer: one cache slot targets 16 KiB
// of table rows (a miss is one pread) and the cache holds 128 MiB of them.
inline constexpr std::uint64_t kPleSlotTargetBytes = 16ULL * 1024;
inline constexpr std::uint64_t kPleCacheBytes = 128ULL * 1024 * 1024;

// Where the ~11 GiB PLE n-gram table lives on disk and how it is sliced into
// cache slots. The table is a single tensor inside one (split-GGUF) shard, so
// `path` is that shard's file and `file_offset` is the tensor's absolute byte
// offset within it. `row_bytes` is the on-disk stride of one table row (the
// quantized row size), and `table_rows` comes from the tensor shape.
struct PleTableLayout {
    std::filesystem::path path;
    std::uint64_t file_offset = 0;
    std::uint64_t row_bytes = 0;
    std::uint64_t table_rows = 0;
    std::uint32_t rows_per_block = 0; // rows cached per slot (one pread per slot)

    // Builds the cache layout from the weights module's single PLE geometry
    // fact. `rows_per_block` is cache policy (how many rows one pread serves).
    static PleTableLayout from_geometry(const weights::PleTableGeometry& geometry,
                                        std::uint32_t rows_per_block);

    std::uint64_t block_count() const;
    // Page-aligned slot stride: rows_per_block * row_bytes rounded up to the
    // 16 KiB Memory Ledger page so each resident slot is one ledger unit.
    std::uint64_t slot_bytes() const;
    // Bytes actually read for `block` (the last block is partial).
    std::uint64_t block_data_bytes(std::uint64_t block) const;
    // Absolute file offset of the first row of `block`.
    std::uint64_t block_file_offset(std::uint64_t block) const;
    // Whole-slot backing pool size for a cap of `max_bytes`: never more than
    // the table itself, and never smaller than one slot.
    std::uint64_t capacity_bytes(std::uint64_t max_bytes) const;
};

// Snapshot of the PLE cache for /status. `capacity_bytes` is the bounded
// pool size; `resident_bytes` is what is currently accounted to the Memory
// Ledger; hits/misses are block-granular lookups.
struct PleCacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t inserts = 0;
    std::uint64_t evictions = 0;
    std::uint64_t trims = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t capacity_bytes = 0;
    std::uint64_t stream_jobs = 0;
    std::uint64_t stream_bytes = 0;

    double hit_rate() const {
        const std::uint64_t total = hits + misses;
        return total > 0 ? static_cast<double>(hits) / static_cast<double>(total) : 0.0;
    }
};

// One resident cache block: `slot` holds rows [first_row, first_row + rows).
struct PleBlockPlacement {
    std::uint64_t block = 0;
    std::uint64_t first_row = 0;
    std::uint32_t slot = 0;
};

// Handle for one fetch: the placements plus the in-flight NVMe batch. The
// batch's completion callback is the shared-event seam: encode the GPU wait
// while I/O is still running, then signal the event from the callback, exactly
// like expert streaming. wait() is the CPU sync point and surfaces I/O errors.
class PleFetch {
public:
    PleFetch();
    ~PleFetch();
    PleFetch(const PleFetch&) = delete;
    PleFetch& operator=(const PleFetch&) = delete;
    PleFetch(PleFetch&&) noexcept;
    PleFetch& operator=(PleFetch&&) noexcept;

    bool valid() const;
    const std::vector<PleBlockPlacement>& placements() const;
    void set_on_complete(std::function<void()> callback);
    void wait();

private:
    friend class PleTableCache;
    struct Impl;
    explicit PleFetch(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Bounded, scan-resistant cache over the NVMe PLE table -- the second
// streamed region next to the Expert Cache. Slots are admitted through the
// same SLRU/TinyLFU Expert Cache policy (one-hit scans stay in the small
// probation segment) and read with the same F_NOCACHE pread workers. Every
// resident slot is reserved/released in the Memory Ledger's Caches category,
// so the cache can never grow past the configured ceiling.
//
// `backing` is the caller-owned pool (capacity_bytes of MTLBuffer-visible
// memory, e.g. metal::ZeroCopyBuffer::contents()); the cache tracks residency
// lazily inside it. Not thread-safe: one fetch may be outstanding at a time.
class PleTableCache {
public:
    PleTableCache(PleTableLayout layout, void* backing, std::uint64_t backing_bytes,
                  MemoryLedger& ledger, std::uint32_t io_workers = 2);
    ~PleTableCache();
    PleTableCache(const PleTableCache&) = delete;
    PleTableCache& operator=(const PleTableCache&) = delete;

    // Makes every distinct block referenced by `rows` resident, issuing one
    // async pread per miss. Throws std::out_of_range for a row past the table,
    // std::bad_alloc when the ledger refuses a slot, and std::logic_error when
    // a previous fetch is still outstanding. A failed fetch drops the admitted
    // slots (their I/O never completed) rather than leaving uninitialized rows
    // looking resident.
    PleFetch fetch(std::span<const std::uint64_t> rows);

    PleCacheStats stats() const;
    // Evicts coldest-first (probation, then protected) until `bytes` were
    // released or the cache is empty. Returns the evicted bytes.
    std::uint64_t trim(std::uint64_t bytes);
    void clear();

    const PleTableLayout& layout() const;
    void* backing() const;
    std::uint64_t backing_bytes() const;
    std::uint64_t capacity_bytes() const;
    std::uint64_t resident_bytes() const;

    // Pointer to a resident row inside the backing store. `row` must belong to
    // `placement` and the fetch must have completed.
    const void* row_pointer(const PleBlockPlacement& placement, std::uint64_t row) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::core
