#pragma once

// INTERNAL SEAM (Spec #410, Ticket #424):
// Low-level KV Page backing & store adapter base owned by PrefixState / family
// runners inside src/core/. External callers outside src/core/ must coordinate
// Prefix State exclusively through <m1infer/core/prefix_state.hpp>.
//
// One Prefix Pool module over the Prefix Cache.
//
// A family supplies only what is genuinely family-specific through
// PrefixPoolPolicy: the page geometry, how many layers are KV Pages versus
// opaque checkpoints, the Prefix Store quantisation, and the bounded
// checkpoint intervals. Everything else - the Prefix Store adapter
// (flush/restore/async write-behind), the spill callback, ledger-tracked
// growth and release - is implemented once here.
//
// The family adapters (Qwen35PrefixPool, Gemma4PrefixPool,
// Qwen4ExpPrefixPool) add their checkpoint capture/restore and active-state
// binding on top; they do not restate the pool lifecycle.

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace m1infer::core {

// The bounded per-family shape of a Prefix Pool.
struct PrefixPoolPolicy {
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    // KV-backed layers and non-trimmable (opaque checkpoint) layers. These are
    // exactly the layer counts the Prefix Store scope records.
    std::uint32_t kv_layers = 0;
    std::uint32_t opaque_layers = 0;
    PrefixKvQuant store_kv_quant = PrefixKvQuant::Q8_0;

    // Bounded checkpoint policy handed to the Prefix Cache.
    std::uint32_t periodic_checkpoint_interval = 4096;
    std::uint32_t abort_checkpoint_min_new_tokens = 1024;

    // Per-layer layout of the Prefix Cache, built by the family.
    std::vector<LayerStateSpec> layers;

    // When restoring a longer prefix from the Prefix Store, reuse the pages
    // already resident for the matching in-memory prefix and read only the
    // missing tail (qwen35/gemma4). Qwen4 restores into a fresh branch plan.
    bool restore_reuses_resident_pages = true;
};

// Chooses the KV Page capacity for one turn. `seq_pages` is what the incoming
// sequence needs, `resident_pages` is what the radix tree already holds for
// every resident branch, and `restore_extra_pages` is how many pages a Prefix
// Store restore must allocate beyond the resident match. Sizing for the sum
// keeps a returning branch from evicting (and synchronously re-spilling) the
// branches whose pages it is about to reuse. `page_cap` is the model's Prefix
// State page cap (0 = uncapped).
inline std::uint32_t planned_pool_pages(std::uint32_t seq_pages,
                                       std::uint32_t resident_pages,
                                       std::uint32_t restore_extra_pages,
                                       std::uint32_t page_cap) {
    std::uint32_t needed = std::max(seq_pages, resident_pages + restore_extra_pages);
    if (page_cap > 0) {
        needed = std::min(needed, page_cap);
    }
    return needed;
}

// Shared Prefix State pool: KV Page buffers, the Prefix Cache over them, and
// the Prefix Store adapter. Accounted in MemoryLedger under
// LedgerCategory::PrefixState.
class PrefixPool {
public:
    PrefixPool(MemoryLedger* ledger,
               std::uint32_t max_pool_pages,
               metal::KvQuantType kv_type,
               std::uint64_t page_bytes_per_layer,
               std::uint64_t kv_ledger_bytes,
               std::uint64_t max_ram_bytes,
               PrefixPoolPolicy policy,
               PrefixSpillCallback spill_cb);
    virtual ~PrefixPool() = default;

    PrefixPool(const PrefixPool&) = delete;
    PrefixPool& operator=(const PrefixPool&) = delete;

    PrefixCache& cache() { return *cache_; }
    const PrefixCache& cache() const { return *cache_; }
    std::uint32_t max_pool_pages() const { return max_pool_pages_; }
    metal::KvQuantType kv_type() const { return kv_type_; }
    std::uint64_t reserved_ledger_bytes() const { return reserved_bytes_; }

    // Attaches an NVMe Prefix Store for synchronous spill/flush, async
    // write-behind, and cross-restart / post-eviction prefix restore.
    void attach_prefix_store(PrefixStore* store, std::uint64_t model_file_fingerprint);
    PrefixStore* prefix_store() const { return prefix_store_; }
    PrefixStoreScope prefix_store_scope() const;
    KvPoolView kv_pool_view() const;

    // Synchronously flushes all eligible resident prefixes to the store.
    std::size_t flush_to_prefix_store();

    // Attempts to restore a longer matching prefix from the store into the
    // in-memory radix tree.
    bool try_restore_from_prefix_store(std::span<const std::int32_t> tokens,
                                       std::uint64_t branch_id,
                                       double* out_restore_ms = nullptr);

    // Enqueues a throttled async write-behind job when the store's minimum is met.
    void maybe_enqueue_async_write_behind(std::span<const std::int32_t> tokens,
                                          std::span<const std::uint32_t> page_table,
                                          const PrefixCheckpointData* checkpoint,
                                          bool is_branch_tip,
                                          std::uint32_t newly_evaluated_tokens);

    // Grows physical KV page capacity in place without destroying live
    // branches or checkpoints. Returns false when MemoryLedger headroom or
    // buffer allocation cannot satisfy `new_max_pool_pages`.
    virtual bool grow(std::uint32_t new_max_pool_pages);

    // Grows to at least `required_pages`; throws std::bad_alloc when the
    // Memory Ledger cannot satisfy the growth.
    virtual void ensure_capacity(std::uint32_t required_pages);

    // Grows the KV pool so this turn's sequence and any Prefix Store restore
    // fit beside the branches already resident, clamped to `page_cap`
    // (0 = uncapped). Returns the capacity actually available.
    std::uint32_t ensure_turn_capacity(std::uint32_t seq_pages,
                                       std::uint32_t restore_extra_pages,
                                       std::uint32_t page_cap = 0);

    // Releases all KV backing and MemoryLedger reservations (idempotent),
    // flushing to an attached Prefix Store first.
    virtual void release();

protected:
    // One KV-backed layer, in Prefix Store order (0 .. kv_layer_count()-1).
    virtual std::uint32_t kv_layer_count() const;
    virtual std::uint8_t* k_page_data(std::uint32_t kv_index) const;
    virtual std::uint8_t* v_page_data(std::uint32_t kv_index) const;
    virtual std::uint64_t kv_page_bytes_per_layer() const { return page_bytes_per_layer_; }

    // Copy one physical KV page (K and V) for copy-on-write.
    virtual void copy_kv_page(std::uint32_t src_pid,
                              std::uint32_t dst_pid,
                              std::uint32_t valid_tokens) = 0;

    // Family-specific KV backing teardown; the default clears k_pools_/v_pools_.
    virtual void release_kv_backing();

    // Allocates `n_layers` K/V buffers of `pool_bytes_per_kv` each, releasing
    // the ledger reservation and rethrowing if allocation fails.
    void allocate_contiguous_backing(std::uint32_t n_layers,
                                     std::uint64_t pool_bytes_per_kv);

    // Releases every MemoryLedger chunk this pool reserved.
    void release_ledger();

    MemoryLedger* ledger_ = nullptr;
    PrefixPoolPolicy policy_;
    std::uint32_t max_pool_pages_ = 0;
    metal::KvQuantType kv_type_ = metal::KvQuantType::Q8_0;
    std::uint64_t page_bytes_per_layer_ = 0;
    std::uint64_t reserved_bytes_ = 0;
    std::vector<std::uint64_t> reserved_chunks_;
    PrefixStore* prefix_store_ = nullptr;
    std::uint64_t model_file_fingerprint_ = 0;
    PrefixSpillCallback user_spill_cb_;

    std::vector<metal::ZeroCopyBuffer> k_pools_;
    std::vector<metal::ZeroCopyBuffer> v_pools_;
    std::unique_ptr<PrefixCache> cache_;
};

} // namespace m1infer::core
