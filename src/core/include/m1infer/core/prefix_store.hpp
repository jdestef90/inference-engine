#pragma once

// INTERNAL SEAM (Spec #410, Ticket #424):
// Low-level 16 KiB-aligned NVMe Prefix Store owned by PrefixState. External
// callers outside src/core/ must coordinate Prefix Store lifecycle through
// <m1infer/core/prefix_state.hpp> (direct inclusion is retained only for
// low-level binary format & xxHash64 corruption recovery tests).

#include <m1infer/core/prefix_cache.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace m1infer::core {

inline constexpr std::size_t kPrefixStoreAlignment = 16384; // 16 KiB
inline constexpr std::uint32_t kPrefixStoreFormatVersion = 1;

enum class PrefixKvQuant : std::uint32_t {
    Q8_0 = 1,
    F16 = 2,
    F32 = 3,
    Q4_0 = 4,
};

struct PrefixStoreScope {
    std::uint64_t model_file_fingerprint = 0;
    std::uint32_t cache_format_version = kPrefixStoreFormatVersion;
    PrefixKvQuant kv_quant = PrefixKvQuant::Q8_0;
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    std::uint32_t num_kv_layers = 0;
    std::uint32_t num_opaque_layers = 0;
    std::uint64_t kv_page_bytes_per_layer = 0;

    bool operator==(const PrefixStoreScope&) const = default;
};

struct PrefixStoreConfig {
    std::filesystem::path store_dir; // empty -> default_store_dir()
    std::uint64_t max_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL; // 16 GiB default
    std::uint32_t min_sync_flush_tokens = 512;
    std::uint32_t min_async_write_tokens = 2048;
    std::size_t async_write_chunk_bytes = 1024ULL * 1024ULL; // 1 MiB
    // Hard RAM cap for queued + in-flight async write-behind payloads. Each
    // payload owns a full copy of a branch's KV pages and checkpoint, so an
    // unbounded queue can duplicate many GiB of Prefix State while the writer
    // is throttled (or paused for expert streaming). Oldest queued payloads
    // are dropped first; a single payload larger than this is never copied.
    std::uint64_t max_async_queue_bytes = 256ULL * 1024ULL * 1024ULL;
    std::uint32_t io_threads = 6;
    bool use_nocache_io = true;
};

struct PrefixStoreSegmentMeta {
    std::uint64_t segment_id = 0;
    PrefixStoreScope scope;
    std::uint32_t token_count = 0;
    std::uint32_t num_pages = 0;
    std::uint64_t token_hash_chain = 0;
    bool has_checkpoint = false;
    CheckpointKind checkpoint_kind = CheckpointKind::TurnTip;
    std::uint64_t branch_id = 0;
    std::uint64_t total_file_size = 0;
    std::uint64_t last_access_seq = 0;
};

struct PrefixStoreStats {
    std::uint64_t total_disk_bytes = 0;
    std::uint64_t max_disk_bytes = 0;
    std::uint32_t segment_count = 0;
    std::uint64_t sync_flushes = 0;
    std::uint64_t async_enqueued = 0;
    std::uint64_t async_completed = 0;
    std::uint64_t async_pauses = 0;
    std::uint64_t async_dropped = 0;
    std::uint64_t async_rejected = 0;
    std::uint64_t restores = 0;
    std::uint64_t corruptions_detected = 0;
    std::uint64_t disk_evictions = 0;
};

// Non-owning view into active KV page pools (one K/V buffer per attention layer).
struct KvPoolView {
    std::vector<void*> k_pools;
    std::vector<void*> v_pools;
    std::uint64_t page_bytes_per_layer = 0;
};

// Self-contained payload for throttled background write-behind.
struct OwnedPrefixPayload {
    PrefixStoreScope scope;
    std::vector<std::int32_t> tokens;
    // Per KV layer, contiguous [num_pages * page_bytes_per_layer] bytes.
    std::vector<std::vector<std::uint8_t>> k_pages;
    std::vector<std::vector<std::uint8_t>> v_pages;
    bool has_checkpoint = false;
    PrefixCheckpointData checkpoint;
    bool is_branch_tip = false;
};

// Persistent, uncompressed, 16 KiB-aligned NVMe Prefix Store (ADR-0002).
class PrefixStore {
public:
    explicit PrefixStore(PrefixStoreConfig cfg = {});
    ~PrefixStore();

    PrefixStore(const PrefixStore&) = delete;
    PrefixStore& operator=(const PrefixStore&) = delete;

    static std::filesystem::path default_store_dir();
    static std::uint64_t compute_model_fingerprint(const std::filesystem::path& model_path);
    static std::vector<std::uint64_t> compute_token_hash_chain(
        std::span<const std::int32_t> tokens);

    const PrefixStoreConfig& config() const { return cfg_; }
    std::filesystem::path segment_path(std::uint64_t segment_id) const;
    std::filesystem::path manifest_path() const;

    // Synchronous flush of KV Pages and optional Prefix Checkpoint.
    // Skips (returns std::nullopt) when tokens.size() < min_sync_flush_tokens.
    std::optional<PrefixStoreSegmentMeta> flush_sync(
        const PrefixStoreScope& scope,
        std::span<const std::int32_t> tokens,
        std::span<const std::uint32_t> physical_page_ids,
        const KvPoolView& kv_pool,
        const PrefixCheckpointData* checkpoint,
        bool is_branch_tip = true);

    // Enqueues an owned payload for throttled async write-behind.
    // Skips (returns false) when tokens.size() < min_async_write_tokens, or
    // when the payload would exceed max_async_queue_bytes (oldest queued
    // payloads are dropped to make room when possible).
    bool enqueue_async_write(OwnedPrefixPayload payload);

    // Cheap pre-copy check: true when a payload of `bytes` could be enqueued
    // without dropping the in-flight write. Callers use this before building
    // an OwnedPrefixPayload so an oversized copy is never allocated.
    bool async_write_fits(std::uint64_t bytes) const;
    void drain_async_writes();

    // Expert-streaming busy signal: async write-behind pauses cleanly while active.
    void set_expert_streaming_busy(bool busy);
    void set_expert_streaming_busy_hook(std::function<bool()> hook);
    bool is_expert_streaming_busy() const;

    // Returns all matching segments in `scope` whose token prefix matches `tokens`,
    // ordered from longest prefix to shortest.
    std::vector<PrefixStoreSegmentMeta> find_best_matches(
        const PrefixStoreScope& scope,
        std::span<const std::int32_t> tokens) const;

    std::optional<PrefixStoreSegmentMeta> find_best_match(
        const PrefixStoreScope& scope,
        std::span<const std::int32_t> tokens) const;

    // Prevents LRU disk eviction of `segment_id` while a restore is pending.
    void pin_segment(std::uint64_t segment_id);
    void unpin_segment(std::uint64_t segment_id);

    struct RestoreResult {
        bool ok = false;
        bool corrupted = false;
        std::vector<std::int32_t> tokens;
        std::optional<PrefixCheckpointData> checkpoint;
    };

    // Restores KV Pages and optional Prefix Checkpoint from `segment_id` into
    // `dst_physical_page_ids` inside `dst_kv_pool`.
    //
    // Integrity contract:
    //  - Always verified: segment magic/version/scope fields, file size, the
    //    header xxHash64, and every slice descriptor's alignment/extent.
    //  - skip_pages == 0 (cold restore): every KV slice is read from disk and
    //    checked against its stored payload xxHash64; checkpoint blobs are
    //    hashed too.
    //  - skip_pages > 0 (warm restore): pages [0, skip_pages) are assumed
    //    already resident and correct in the destination pool. They are NOT
    //    re-read and NOT re-hashed: the stored payload hash covers the whole
    //    slice, so verifying the resident prefix would require reading it back
    //    from disk and defeat the skip. The tail pages [skip_pages, num_pages)
    //    are read but cannot be checked against the full-slice hash either.
    //    Callers must only skip pages they know are valid.
    // On xxHash64 mismatch or missing extent, deletes the corrupt segment,
    // updates the manifest, and returns {ok = false, corrupted = true}.
    RestoreResult restore_segment(
        std::uint64_t segment_id,
        std::span<const std::uint32_t> dst_physical_page_ids,
        const KvPoolView& dst_kv_pool,
        std::uint32_t skip_pages = 0);

    PrefixStoreStats stats() const;

private:
    struct Impl;
    PrefixStoreConfig cfg_;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::core
