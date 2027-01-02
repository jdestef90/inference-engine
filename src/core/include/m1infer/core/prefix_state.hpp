#pragma once

// Unified Prefix State module (Spec #410, Ticket #417; ADR-0002, ADR-0006, ADR-0007).
//
// Encapsulates the paged block radix tree (PrefixCache), 256-token Q8_0 KV Page
// pool, two-tier Prefix Checkpoint table, persistent 16 KiB-aligned NVMe Prefix
// Store, Memory Ledger accounting, and family-specific checkpoint serialization
// behind one small lifecycle interface:
//   - acquire(...)  : LCP lookup + optional PrefixStore restore + admission
//                     check + RAII Lease pin handle
//   - commit(...)   : on Lease — commit tokens, captured checkpoints, and
//                     optional async write-behind
//   - abort(...)    : on Lease — policy-aware AbortBoundary capture + unpin
//   - spill_all(..) : flush 100% of eligible Prefix State to PrefixStore (and
//                     optionally clear RAM for Model-Swap Turns / shedding)
//   - metrics()     : MemoryLedger residency + pool + PrefixStore stats
//
// Page and checkpoint pin counts are governed exclusively by move-only RAII
// Lease handles owned by PrefixState. Family-specific non-trimmable state
// serialization (FP32 SSM, copy-on-write SWA-1024, qwen4exp) plugs in through
// the PrefixCheckpointAdapter seam without altering kPrefixStoreFormatVersion
// or existing on-disk checkpoint record tags.

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/warm_turn.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace m1infer::core {

class PrefixPool;

// ---------------------------------------------------------------------------
// Internal family checkpoint adapter seam
// ---------------------------------------------------------------------------

class PrefixCheckpointAdapter {
public:
    virtual ~PrefixCheckpointAdapter() = default;

    // Governs how mid-chunk / chunk-boundary aborts handle AbortBoundary capture.
    virtual WarmAbortPolicy abort_policy() const noexcept = 0;

    // Whether PrefixStore restores reuse already-resident prefix pages and read
    // only the missing tail (true for SSM / SWA; false for qwen4exp).
    virtual bool restore_reuses_resident_pages() const noexcept { return true; }

    virtual PrefixCheckpointData capture(const void* state,
                                         CheckpointKind kind,
                                         std::uint32_t token_pos,
                                         std::uint64_t branch_id) const = 0;

    virtual void restore(void* state, const PrefixCheckpointData& cp) const = 0;
};

// Lightweight view structs matching the exact binary layouts of existing
// family checkpoint serializers (Qwen35PrefixPool, Gemma4PrefixPool,
// Qwen4ExpPrefixPool) without requiring full model weights.

struct SsmLayerStateView {
    std::uint8_t* conv_ptr = nullptr;
    std::size_t conv_bytes = 0;
    std::uint8_t* ssm_ptr = nullptr;
    std::size_t ssm_bytes = 0;
};

struct SsmCheckpointState {
    std::vector<SsmLayerStateView> layers;
};

struct SwaLayerStateView {
    std::uint8_t* k_base = nullptr;
    std::uint8_t* v_base = nullptr;
    const std::uint32_t* page_table = nullptr;
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    std::uint32_t n_kv_heads = 0;
    std::size_t row_bytes = 0;
    std::size_t page_stride_bytes = 0;
};

struct SwaCheckpointState {
    std::vector<SwaLayerStateView> layers;
};

struct Qwen4ExpLayerStateView {
    std::uint32_t layer_idx = 0;
    std::uint8_t* ssm_conv_ptr = nullptr;
    std::size_t ssm_conv_bytes = 0;
    std::uint8_t* ssm_state_ptr = nullptr;
    std::size_t ssm_state_bytes = 0;
    std::uint8_t* ple_conv_ptr = nullptr;
    std::size_t ple_conv_bytes = 0;
};

struct Qwen4ExpCheckpointState {
    std::vector<Qwen4ExpLayerStateView> layers;
    std::uint8_t* hidden_streams_ptr = nullptr;
    std::size_t hidden_streams_bytes = 0;
};

// Built-in checkpoint adapters preserving existing binary formats:
//  - SSM: per-layer [conv][ssm] blobs (Qwen35PrefixPool layout).
//  - SWA: per-layer [token][head][K row][V row] window blobs (Gemma4PrefixPool layout).
//  - Qwen4Exp: TLV stream in layer_blobs[0] using CheckpointRecordKind tags
//              (SsmConv=0, SsmState=1, PleConv=2, HiddenStreams=3).
std::shared_ptr<PrefixCheckpointAdapter> make_ssm_checkpoint_adapter();
std::shared_ptr<PrefixCheckpointAdapter> make_swa_checkpoint_adapter(
    std::uint32_t sliding_window = 1024);
std::shared_ptr<PrefixCheckpointAdapter> make_qwen4exp_checkpoint_adapter();

// ---------------------------------------------------------------------------
// Configuration and metrics
// ---------------------------------------------------------------------------

struct PrefixStateConfig {
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    std::uint32_t max_pool_pages = 64;
    // 0 derives cap from KV backing + default headroom.
    std::uint64_t max_ram_bytes = 0;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
    PrefixKvQuant store_kv_quant = PrefixKvQuant::Q8_0;

    std::uint32_t kv_layers = 0;
    std::uint32_t opaque_layers = 0;
    std::uint64_t page_bytes_per_layer = 0;

    // Optional explicit per-layer layout; if empty, synthesized from
    // kv_layers / page_bytes_per_layer / opaque_layers.
    std::vector<LayerStateSpec> layers;

    double historical_checkpoint_soft_cap_ratio = 0.40;
    std::uint32_t periodic_checkpoint_interval = 4096;
    std::uint32_t abort_checkpoint_min_new_tokens = 1024;
    WarmAbortPolicy abort_policy = WarmAbortPolicy::PreserveCaptured;
    bool restore_reuses_resident_pages = true;

    // Optional Memory Ledger for PrefixState residency accounting.
    MemoryLedger* ledger = nullptr;
    // Optional persistent NVMe Prefix Store.
    PrefixStore* store = nullptr;
    std::uint64_t model_file_fingerprint = 0;

    // Optional family checkpoint adapter seam.
    std::shared_ptr<PrefixCheckpointAdapter> checkpoint_adapter;

    // Optional observer invoked after PrefixStore spill handling.
    PrefixSpillCallback spill_callback;
    // Optional CoW page copy override; defaults to copying internal K/V pools.
    std::function<void(std::uint32_t, std::uint32_t, std::uint32_t)> cow_page_copy;

    // If true and kv_layers > 0 && page_bytes_per_layer > 0, allocates
    // contiguous ZeroCopyBuffer K/V pools owned by PrefixState.
    bool allocate_kv_backing = true;
};

struct PrefixStateStoreConfig {
    std::filesystem::path store_dir;
    std::uint64_t max_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    // 0 preserves PrefixStoreConfig's default async queue cap.
    std::uint64_t max_async_queue_bytes = 0;
    std::uint64_t model_file_fingerprint = 0;
    std::function<bool()> expert_streaming_busy_hook;
};

struct PrefixStateMetrics {
    PrefixCacheStats cache;
    PrefixPoolSnapshot pool;
    std::uint32_t pinned_pages = 0;
    std::uint64_t kv_backing_ledger_bytes = 0;
    std::uint64_t ledger_prefix_state_bytes = 0;
    std::uint64_t ledger_available_bytes = 0;
    bool has_store = false;
    PrefixStoreStats store;
};

// ---------------------------------------------------------------------------
// Unified PrefixState module
// ---------------------------------------------------------------------------

class PrefixState {
public:
    // Move-only RAII guard pausing PrefixStore async write-behind while MoE
    // expert streaming is active.
    class StreamingBusyGuard {
    public:
        StreamingBusyGuard() = default;
        ~StreamingBusyGuard() noexcept;

        StreamingBusyGuard(const StreamingBusyGuard&) = delete;
        StreamingBusyGuard& operator=(const StreamingBusyGuard&) = delete;

        StreamingBusyGuard(StreamingBusyGuard&& other) noexcept;
        StreamingBusyGuard& operator=(StreamingBusyGuard&& other) noexcept;

        void release() noexcept;

    private:
        friend class PrefixState;
        explicit StreamingBusyGuard(PrefixState* owner) noexcept : owner_(owner) {}
        PrefixState* owner_ = nullptr;
    };

    // Move-only RAII pin handle covering a full turn (prefill + optional decode).
    // Automatically aborts and unpins on scope exit, early return, or exception.
    class Lease {
    public:
        Lease() = default;
        ~Lease() noexcept;

        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;

        bool active() const noexcept { return guard_.active(); }
        explicit operator bool() const noexcept { return active(); }
        bool admitted() const noexcept { return admission_.admitted; }
        bool restored_from_store() const noexcept { return restored_from_store_; }
        double restore_ms() const noexcept { return restore_ms_; }

        std::uint32_t lcp_tokens() const noexcept { return lcp_tokens_; }
        std::uint32_t cache_n() const noexcept { return cache_n_; }
        std::uint32_t start_pos() const noexcept { return guard_.plan().start_pos; }
        bool tail_needs_cow() const noexcept { return tail_needs_cow_; }
        std::uint64_t branch_id() const noexcept { return branch_id_; }
        std::span<const std::uint32_t> page_table() const noexcept {
            return guard_.plan().page_table;
        }
        const PrefixCheckpointData* checkpoint() const noexcept {
            return checkpoint_.get();
        }
        const PrefixAdmissionResult& admission() const noexcept { return admission_; }

        // Dynamically allocates one physical KV page under this lease's pin.
        std::uint32_t allocate_decode_page();

        // Ensures the lease's page table covers `target_seq_len` (clamped to
        // `max_pages`), growing the backing pool and allocating new physical KV
        // pages under this lease's pin. If `page_table_out` is non-null, writes
        // newly allocated physical page IDs into it.
        void ensure_pages(std::uint32_t target_seq_len,
                          std::uint32_t max_pages,
                          std::uint32_t* page_table_out = nullptr);

        // Captures a checkpoint via the configured PrefixCheckpointAdapter and
        // queues it to be committed with this branch.
        void capture_checkpoint(CheckpointKind kind,
                                std::uint32_t token_pos,
                                const void* family_state);

        // Records a pre-built checkpoint to be committed with this branch.
        void record_checkpoint(PrefixCheckpointData checkpoint);

        // Returns whether an AbortBoundary checkpoint should be captured under
        // the configured abort policy and abort_checkpoint_min_new_tokens.
        bool should_capture_abort_checkpoint(std::uint32_t completed_tokens,
                                             bool mid_chunk_abort = false) const noexcept;

        // Commits evaluated tokens and captured checkpoints, releasing all pins.
        // If newly_evaluated_tokens > 0 and a PrefixStore is attached, enqueues
        // a throttled async write-behind job.
        void commit(std::span<const std::int32_t> tokens,
                    std::uint32_t newly_evaluated_tokens = 0);

        // Aborts the active branch write (idempotent), respecting abort policy
        // (PreserveCaptured vs AbortCheckpointOnly) and minimum token threshold.
        void abort(std::span<const std::int32_t> completed_tokens = {},
                   bool mid_chunk_abort = false,
                   const void* abort_family_state = nullptr) noexcept;

    private:
        friend class PrefixState;

        Lease(PrefixState* owner,
              PinnedBranchGuard guard,
              std::uint64_t branch_id,
              PrefixAdmissionResult admission,
              std::uint32_t lcp_tokens,
              std::uint32_t cache_n,
              bool tail_needs_cow,
              std::shared_ptr<const PrefixCheckpointData> checkpoint,
              bool restored_from_store,
              double restore_ms) noexcept;

        void reset_from(Lease&& other) noexcept;

        PrefixState* owner_ = nullptr;
        PinnedBranchGuard guard_;
        std::uint64_t branch_id_ = 0;
        PrefixAdmissionResult admission_{};
        std::uint32_t lcp_tokens_ = 0;
        std::uint32_t cache_n_ = 0;
        bool tail_needs_cow_ = false;
        std::shared_ptr<const PrefixCheckpointData> checkpoint_;
        bool restored_from_store_ = false;
        double restore_ms_ = 0.0;
        std::uint32_t last_checkpoint_pos_ = 0;
        std::vector<PrefixCheckpointData> pending_checkpoints_;
    };

    explicit PrefixState(PrefixStateConfig cfg);
    ~PrefixState() = default;

    // Wraps an existing family PrefixPool (non-owning) so callers coordinate
    // turns, stores, spilling, and metrics exclusively through PrefixState
    // while runners keep their typed PrefixPool interface.
    static std::unique_ptr<PrefixState> wrap(
        PrefixPool* pool,
        MemoryLedger* ledger = nullptr,
        std::shared_ptr<PrefixCheckpointAdapter> adapter = nullptr);

    // Computes a model file fingerprint for PrefixStore scope isolation.
    static std::uint64_t compute_model_fingerprint(const std::filesystem::path& path);

    PrefixState(const PrefixState&) = delete;
    PrefixState& operator=(const PrefixState&) = delete;

    // Acquires a pinned branch lease for `tokens`:
    //   1. Attempts PrefixStore restore if attached and longer than RAM match.
    //   2. Performs strict LCP lookup (snapping to checkpoint for hybrid models).
    //   3. Enforces admission gating and emits structured exhaustion diagnostics.
    //   4. Pins the branch and CoW-copies any shared partial tail page.
    Lease acquire(std::span<const std::int32_t> tokens,
                  std::uint64_t branch_id,
                  std::uint32_t gen_headroom_tokens = 0);

    // Restores a checkpoint into `family_state` via the adapter seam.
    void restore_checkpoint(void* family_state,
                            const PrefixCheckpointData& cp) const;

    // Attaches a checkpoint to an already-committed prefix.
    void add_checkpoint(std::span<const std::int32_t> tokens,
                        PrefixCheckpointData checkpoint);

    // Flushes 100% of eligible resident Prefix State to the attached PrefixStore.
    // If `clear_after` is true, clears the in-memory radix tree & checkpoints
    // afterwards (for Model-Swap Turns and memory-pressure shedding).
    std::size_t spill_all(bool clear_after = false);

    // Clears the in-memory radix tree and checkpoints without flushing to disk.
    void clear();

    // LCP lookup against the active radix tree.
    PrefixLookupResult lookup(std::span<const std::int32_t> tokens);

    // Releases KV backing and MemoryLedger reservations (idempotent), spilling
    // to any attached PrefixStore first.
    void release();

    // Attaches or detaches a persistent PrefixStore.
    void attach_store(PrefixStore* store, std::uint64_t model_file_fingerprint);
    // Opens and owns a persistent PrefixStore using `store_cfg`, attaching it
    // to this PrefixState (or its wrapped PrefixPool).
    void open_store(const PrefixStateStoreConfig& store_cfg);
    // Detaches any attached PrefixStore without destroying it (safe to call
    // prior to teardown after spill_all()).
    void detach_store();
    // Pauses async write-behind while MoE expert streaming is active.
    StreamingBusyGuard pause_async_writes();
    void set_expert_streaming_busy(bool busy);
    PrefixStore* store() const { return store_; }
    PrefixStoreScope store_scope() const;
    // Returns the on-disk size in bytes of the best matching PrefixStore
    // segment for `tokens`, or 0 if no store is attached or no match exists.
    std::uint64_t best_store_match_bytes(std::span<const std::int32_t> tokens) const;

    // KV backing access & dynamic growth.
    KvPoolView kv_pool_view() const;
    std::uint32_t max_pool_pages() const;
    bool grow(std::uint32_t new_max_pool_pages);
    void ensure_capacity(std::uint32_t required_pages);
    std::uint32_t ensure_turn_capacity(std::uint32_t seq_pages,
                                       std::uint32_t restore_extra_pages,
                                       std::uint32_t page_cap = 0);
    // Computes any extra pages needed for a PrefixStore restore matching
    // `tokens` and grows the pool so resident branches stay pinned/reusable.
    std::uint32_t ensure_turn_capacity_for_tokens(std::uint32_t seq_pages,
                                                  std::span<const std::int32_t> tokens,
                                                  std::uint32_t page_cap = 0);

    // Diagnostics & MemoryLedger residency reporting.
    PrefixStateMetrics metrics() const;
    PrefixPoolSnapshot pool_snapshot() const;
    std::uint32_t pinned_page_count() const;
    std::uint32_t page_refcount(std::uint32_t phys_page_id) const;

    const PrefixStateConfig& config() const { return cfg_; }
    WarmAbortPolicy abort_policy() const noexcept;
    bool restore_reuses_resident_pages() const noexcept;

private:
    struct WrapTag {};
    PrefixState(WrapTag,
                PrefixPool* pool,
                MemoryLedger* ledger,
                std::shared_ptr<PrefixCheckpointAdapter> adapter);

    PrefixCache* active_cache() const noexcept;
    std::uint32_t max_pool_pages_impl() const noexcept;
    std::uint32_t restore_extra_pages(std::span<const std::int32_t> tokens) const;
    bool try_restore_from_store(std::span<const std::int32_t> tokens,
                                std::uint64_t branch_id,
                                double* out_restore_ms);
    void maybe_enqueue_async_write_behind(std::span<const std::int32_t> tokens,
                                          std::span<const std::uint32_t> page_table,
                                          const PrefixCheckpointData* checkpoint,
                                          bool is_branch_tip,
                                          std::uint32_t newly_evaluated_tokens);
    void copy_kv_page_default(std::uint32_t src_pid,
                              std::uint32_t dst_pid,
                              std::uint32_t valid_tokens);
    void release_ledger();

    PrefixStateConfig cfg_;
    PrefixPool* external_pool_ = nullptr;
    MemoryLedger* ledger_ = nullptr;
    std::unique_ptr<PrefixStore> owned_store_;
    PrefixStore* store_ = nullptr;
    std::uint64_t model_file_fingerprint_ = 0;
    std::shared_ptr<PrefixCheckpointAdapter> adapter_;
    std::uint32_t max_pool_pages_ = 1;
    std::uint64_t reserved_kv_bytes_ = 0;
    std::vector<std::uint64_t> reserved_chunks_;
    std::vector<metal::ZeroCopyBuffer> k_pools_;
    std::vector<metal::ZeroCopyBuffer> v_pools_;
    std::unique_ptr<PrefixCache> cache_;
};

} // namespace m1infer::core
