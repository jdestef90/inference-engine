#pragma once

// INTERNAL SEAM (Spec #410, Ticket #424):
// Family-internal qwen4exp PrefixPool adapter for Qwen4ExpRunner /
// Qwen4ExpMetalRunner inside src/core/. External callers outside src/core/
// must coordinate Prefix State exclusively through
// <m1infer/core/prefix_state.hpp>.

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace m1infer::core {

struct Qwen4ExpMetalState;

// True when `cp` carries the hidden state of its tip token, so a 100% prefix
// hit can run the LM head without re-evaluating anything.
bool checkpoint_has_hidden_streams(const PrefixCheckpointData& cp);

// How a Qwen4 Prefix State pool is sized and checkpointed.
struct Qwen4ExpPrefixPoolConfig {
    std::uint32_t page_tokens = kDefaultKvPageTokens;
    std::uint32_t max_pool_pages = 64;
    // 0 derives a cap from the KV pool size plus headroom.
    std::uint64_t max_ram_bytes = 0;
    // Hard cap on KV Page backing bytes alone (0 = use max_ram_bytes if set,
    // else uncapped). Lets runners keep KV Pages within half of ADR-0006's
    // 1.75 GiB Prefix State cap while leaving the other half for checkpoints.
    std::uint64_t max_kv_bytes = 0;
    std::uint32_t periodic_checkpoint_interval = 4096;
    std::uint32_t abort_checkpoint_min_new_tokens = 1024;
    // Back the Sparse Attention Indexer K cache with KV Pages. Only useful
    // with F16 KV Pages: the sparse gather-attention kernel reads the main KV
    // pages as F16, so a Q8_0 pool would reserve indexer bytes never read.
    bool indexer_k_pages = true;
    // Back the KV Pages with Metal shared buffers (PagedAttention layout) so
    // the Expert-Streamed runner can address them directly.
    bool metal_backed = false;
    // KV Page quantization mode (#346); defaults to Q8_0.
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
};

// Prefix State lifecycle for Qwen4: KV Pages on the full-attention layers,
// Prefix Checkpoints on the recurrent SSM/PLE layers, and (optionally) a
// persistent Prefix Store. Sibling branches share KV Pages copy-on-write; the
// page table is bound into Qwen4ExpRunner::ForwardState, which evaluates into
// those pages instead of a private contiguous KV region.
class Qwen4ExpPrefixPool : public PrefixPool {
public:
    Qwen4ExpPrefixPool(const Qwen4ExpConfig& cfg,
                       Qwen4ExpPrefixPoolConfig pool_cfg,
                       MemoryLedger* ledger = nullptr,
                       PrefixSpillCallback spill_cb = {});
    ~Qwen4ExpPrefixPool();

    Qwen4ExpPrefixPool(const Qwen4ExpPrefixPool&) = delete;
    Qwen4ExpPrefixPool& operator=(const Qwen4ExpPrefixPool&) = delete;

    Qwen4ExpKvPagePool& kv_pages() { return pages_; }
    const Qwen4ExpKvPagePool& kv_pages() const { return pages_; }
    std::uint64_t page_bytes() const { return pages_.page_bytes(); }

    // Maximum KV Page capacity allowed by max_kv_bytes / max_ram_bytes
    // (0 = uncapped).
    std::uint32_t cap_pages() const;

    // Grows the KV Page pool (and the Prefix Cache's physical page budget) to
    // hold at least `required_pages`, preserving live pages and reserving the
    // extra bytes in the Memory Ledger. Throws std::bad_alloc when the ledger
    // cannot satisfy the growth; the pool is unchanged in that case.
    void ensure_capacity(std::uint32_t required_pages) override;
    bool grow(std::uint32_t new_max_pool_pages) override;

    // Snapshots the non-trimmable layer state at `token_pos`: SSM conv/state on
    // recurrent layers and the PLE conv history on PLE layers. Restores
    // exactly and refuses a mismatched checkpoint.
    PrefixCheckpointData capture_checkpoint(const Qwen4ExpRunner::ForwardState& state,
                                            CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            std::uint64_t branch_id) const;
    void restore_checkpoint(Qwen4ExpRunner::ForwardState& state,
                            const PrefixCheckpointData& cp) const;

    // Metal Expert-Streamed state: GatedDeltaNet conv/SSM state on recurrent
    // layers plus the PLE conv history, framed in the same on-disk
    // Prefix Checkpoint format as the CPU overloads.
    PrefixCheckpointData capture_checkpoint(const Qwen4ExpMetalState& state,
                                            CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            std::uint64_t branch_id) const;
    void restore_checkpoint(Qwen4ExpMetalState& state, const PrefixCheckpointData& cp) const;

private:
    std::uint32_t kv_layer_count() const override;
    std::uint8_t* k_page_data(std::uint32_t kv_index) const override;
    std::uint8_t* v_page_data(std::uint32_t kv_index) const override;
    std::uint64_t kv_page_bytes_per_layer() const override;
    void copy_kv_page(std::uint32_t src_pid,
                      std::uint32_t dst_pid,
                      std::uint32_t valid_tokens) override;
    void release_kv_backing() override;

    Qwen4ExpConfig cfg_;
    std::uint32_t n_trunk_ = 0;
    std::uint32_t n_opaque_ = 0;
    std::uint64_t max_ram_bytes_ = 0;
    std::uint64_t max_kv_bytes_ = 0;
    bool metal_backed_ = false;
    Qwen4ExpKvPagePool pages_;
    std::vector<std::uint32_t> kv_layer_ids_;
};

} // namespace m1infer::core
