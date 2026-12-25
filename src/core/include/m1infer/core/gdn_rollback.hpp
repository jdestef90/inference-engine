#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace m1infer::core {

// Layout description for one hybrid GatedDeltaNet model's pre-verify FP32
// snapshot scratch (~60-75 MiB for 30-36 GDN layers + conv1d + optional PLE
// conv history).
struct GdnRollbackLayout {
    std::uint32_t n_ssm_layers = 0;
    std::size_t conv_bytes_per_layer = 0;
    std::size_t ssm_bytes_per_layer = 0;
    // Optional per-layer PLE conv history byte sizes (0 for non-PLE layers).
    // Empty when the model has no PLE sublayers (e.g. qwen3next).
    std::vector<std::size_t> ple_conv_bytes_per_layer;

    // Exact unaligned byte count of one snapshot.
    std::uint64_t raw_bytes() const;

    // Page-aligned byte count reserved in MemoryLedger::Scratch.
    std::uint64_t reserved_bytes() const { return page_align(raw_bytes()); }

    // Builds a layout directly from a GatedDeltaNetConfig (before allocating
    // state), useful for pre-budgeting in the Memory Ledger.
    static GdnRollbackLayout from_config(
        std::uint32_t n_ssm_layers,
        const metal::GatedDeltaNetConfig& ssm_cfg,
        std::vector<std::size_t> ple_conv_bytes = {});

    // Builds a layout from a live ActivePrefixState (+ optional PLE conv state).
    static GdnRollbackLayout from_state(
        const ActivePrefixState& state,
        std::span<const std::vector<float>> ple_conv = {});
};

// Reusable, Memory-Ledger-budgeted speculative-verify rollback seam for hybrid
// GatedDeltaNet models (qwen4exp, qwen3next, and future Qwen3.8-Flash-Next).
//
// Design:
//   * Single pre-allocated FP32 snapshot scratch backed by ZeroCopyBuffer
//     (vm_allocate/vm_deallocate) so POST /unload and Model-Swap Turns reclaim
//     unified memory immediately.
//   * Explicitly accounted in MemoryLedger under LedgerCategory::Scratch.
//     Zero bytes are allocated and zero ledger bytes are reserved until
//     reserve() or ensure_for_state() is called (zero overhead when inactive).
//   * Zero heap allocations during snapshot(), restore(), and rollback_to().
//   * Trims ActivePrefixState::current_seq_len (and optional token window) back
//     to the pre-verify boundary in-place, restoring FP32 GatedDeltaNet recurrent
//     state, conv1d buffers, and optional PLE conv state for any accepted prefix
//     length a in [0..K].
class GdnRollbackSnapshot {
public:
    explicit GdnRollbackSnapshot(MemoryLedger* ledger = nullptr);
    ~GdnRollbackSnapshot();

    GdnRollbackSnapshot(const GdnRollbackSnapshot&) = delete;
    GdnRollbackSnapshot& operator=(const GdnRollbackSnapshot&) = delete;
    GdnRollbackSnapshot(GdnRollbackSnapshot&& other) noexcept;
    GdnRollbackSnapshot& operator=(GdnRollbackSnapshot&& other) noexcept;

    // Allocates (or reuses) the backing ZeroCopyBuffer and reserves its
    // page-aligned byte count in MemoryLedger under LedgerCategory::Scratch.
    // Throws std::bad_alloc if the ledger rejects the reservation, leaving
    // the previous buffer and layout unchanged.
    void reserve(const GdnRollbackLayout& layout);

    // Ensures capacity matches `state` (+ optional `ple_conv`). Reuses the
    // existing buffer with zero allocations when it already fits.
    void ensure_for_state(const ActivePrefixState& state,
                          std::span<const std::vector<float>> ple_conv = {});

    // Releases the backing buffer and returns its reservation to the Memory
    // Ledger. Idempotent. Safe on POST /unload and Model-Swap Turns.
    void release() noexcept;

    bool is_allocated() const noexcept { return buffer_.valid(); }
    bool has_snapshot() const noexcept { return has_snapshot_; }
    std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::uint64_t snapshot_bytes() const noexcept { return snapshot_bytes_; }
    std::uint32_t base_seq_len() const noexcept { return base_seq_len_; }
    const GdnRollbackLayout& layout() const noexcept { return layout_; }

    // Captures one pre-verify FP32 snapshot of all GDN layers' conv1d +
    // ssm_state buffers, optional PLE conv buffers, and state.current_seq_len.
    // Zero heap allocations when already reserved for this layout.
    void snapshot(const ActivePrefixState& state,
                  std::span<const std::vector<float>> ple_conv = {});

    // Restores the pre-verify FP32 state and trims state.current_seq_len back
    // to base_seq_len_ (and if `tokens` is non-null and longer than
    // base_seq_len_, resizes it down without freeing capacity). Leaves the
    // snapshot active until discard() or rollback_to().
    void restore(ActivePrefixState& state,
                 std::span<std::vector<float>> ple_conv = {},
                 std::vector<std::int32_t>* tokens = nullptr) const;

    // Marks the snapshot inactive without releasing the pre-allocated scratch.
    void discard() noexcept { has_snapshot_ = false; }

    // Rolls back a K+1-token verification pass to accepted prefix length
    // `accepted` (0 <= accepted <= K):
    //   * Always restores S_0 and trims the KV tail to base_seq_len_.
    //   * If accepted > 0, invokes advance_fn(accepted) so the caller advances
    //     S_0 -> S_accepted cleanly.
    // Template callable avoids std::function heap allocations.
    template <typename AdvanceFn>
    void rollback_to(ActivePrefixState& state,
                     std::span<std::vector<float>> ple_conv,
                     std::uint32_t accepted,
                     AdvanceFn&& advance_fn,
                     std::vector<std::int32_t>* tokens = nullptr) {
        restore(state, ple_conv, tokens);
        if (accepted > 0) {
            std::forward<AdvanceFn>(advance_fn)(accepted);
        }
        has_snapshot_ = false;
    }

    // Convenience overload for models without PLE conv state (e.g. qwen3next).
    template <typename AdvanceFn>
    void rollback_to(ActivePrefixState& state,
                     std::uint32_t accepted,
                     AdvanceFn&& advance_fn) {
        rollback_to(state, {}, accepted, std::forward<AdvanceFn>(advance_fn), nullptr);
    }

    // Convenience overload for composite runner states exposing `.prefix`,
    // `.ple_conv`, and `.tokens` (e.g. Qwen4ExpMetalState).
    template <typename StateT, typename AdvanceFn>
    void rollback_state_to(StateT& state,
                           std::uint32_t accepted,
                           AdvanceFn&& advance_fn) {
        rollback_to(state.prefix, state.ple_conv, accepted,
                    std::forward<AdvanceFn>(advance_fn), &state.tokens);
    }

    std::uint8_t* raw_data() noexcept {
        return static_cast<std::uint8_t*>(buffer_.contents());
    }
    const std::uint8_t* raw_data() const noexcept {
        return static_cast<const std::uint8_t*>(buffer_.contents());
    }

private:
    void compute_offsets(const GdnRollbackLayout& layout);
    void validate_state(const ActivePrefixState& state,
                        std::span<const std::vector<float>> ple_conv) const;

    MemoryLedger* ledger_ = nullptr;
    metal::ZeroCopyBuffer buffer_;
    GdnRollbackLayout layout_;
    std::vector<std::size_t> ssm_offsets_;
    std::vector<std::size_t> ple_offsets_;
    std::uint64_t reserved_bytes_ = 0;
    std::uint64_t snapshot_bytes_ = 0;
    std::uint32_t base_seq_len_ = 0;
    bool has_snapshot_ = false;
};

} // namespace m1infer::core
