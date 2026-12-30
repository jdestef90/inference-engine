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

// Bounded ReplaySSM-style rollback layout (#303).
//
// Instead of snapshotting 60-75 MiB of FP32 ssm_state matrices, stores:
//   * Pre-verify conv_state anchor in FP16 (exact lossless roundtrip for half qkv_in)
//   * Extra FP16 qkv rows for tokens [0 .. max_verify_tokens - conv_history_len)
//   * Compact per-token FP32 undo log: (k_n, delta, exp_g) for unwinding S_M -> S_a
//   * Optional PLE conv history (tiny: ~320 KiB total on qwen4exp)
//
// Sizes for target geometries:
//   * Qwen3.6-35B-A3B (30L, M=4): 4.70 MiB (13.4x smaller than 62.81 MiB)
//   * Qwen3.6-35B-A3B (30L, M=5): 5.88 MiB (10.7x smaller than 62.81 MiB)
//   * Qwen3.6-35B-A3B (30L, M=8): 9.40 MiB (6.7x smaller than 62.81 MiB)
//   * Qwen4-35B-A3B   (30L + PLE, M=4): 5.01 MiB (12.6x smaller than 63.13 MiB)
//   * Qwen4-35B-A3B   (30L + PLE, M=8): 9.72 MiB (6.5x smaller than 63.13 MiB)
//   * Qwen3-Next      (36L, M=4): 5.64 MiB (13.4x smaller than 75.38 MiB)
struct GdnReplayLayout {
    std::uint32_t n_ssm_layers = 0;
    std::uint32_t n_k_heads = 0;
    std::uint32_t n_v_heads = 0;
    std::uint32_t d_head = 0;
    std::uint32_t conv_kernel = 0;
    std::uint32_t max_verify_tokens = 8; // K + 1 (default K=7 -> M=8)
    std::uint32_t ple_conv_history_len = 0; // rows per non-empty PLE conv buffer
    std::vector<std::size_t> ple_conv_bytes_per_layer;

    std::uint32_t qkv_dim() const noexcept {
        return (2u * n_k_heads + n_v_heads) * d_head;
    }
    std::uint32_t conv_history_len() const noexcept {
        return conv_kernel > 0 ? (conv_kernel - 1u) : 0u;
    }
    std::uint32_t qkv_extra_rows() const noexcept {
        const std::uint32_t h = conv_history_len();
        return max_verify_tokens > h ? (max_verify_tokens - h) : 0u;
    }

    std::size_t conv_anchor_bytes_per_layer() const noexcept {
        return static_cast<std::size_t>(conv_history_len()) * qkv_dim() * sizeof(std::uint16_t);
    }
    std::size_t qkv_extra_bytes_per_layer() const noexcept {
        return static_cast<std::size_t>(qkv_extra_rows()) * qkv_dim() * sizeof(std::uint16_t);
    }
    std::size_t k_bytes_per_token() const noexcept {
        return static_cast<std::size_t>(n_k_heads) * d_head * sizeof(float);
    }
    std::size_t delta_bytes_per_token() const noexcept {
        return static_cast<std::size_t>(n_v_heads) * d_head * sizeof(float);
    }
    std::size_t g_bytes_per_token() const noexcept {
        return static_cast<std::size_t>(n_v_heads) * sizeof(float);
    }
    std::size_t undo_k_bytes_per_layer() const noexcept {
        return static_cast<std::size_t>(max_verify_tokens) * k_bytes_per_token();
    }
    std::size_t undo_delta_bytes_per_layer() const noexcept {
        return static_cast<std::size_t>(max_verify_tokens) * delta_bytes_per_token();
    }
    std::size_t undo_g_bytes_per_layer() const noexcept {
        return static_cast<std::size_t>(max_verify_tokens) * g_bytes_per_token();
    }
    std::size_t undo_bytes_per_layer() const noexcept {
        return undo_k_bytes_per_layer() + undo_delta_bytes_per_layer() + undo_g_bytes_per_layer();
    }

    std::uint64_t raw_bytes() const noexcept;
    std::uint64_t reserved_bytes() const noexcept { return page_align(raw_bytes()); }

    static GdnReplayLayout from_config(
        std::uint32_t n_ssm_layers,
        const metal::GatedDeltaNetConfig& ssm_cfg,
        std::uint32_t max_verify_tokens = 8,
        std::vector<std::size_t> ple_conv_bytes = {},
        std::uint32_t ple_conv_history_len = 0);

    static GdnReplayLayout from_state(
        const ActivePrefixState& state,
        std::uint32_t max_verify_tokens = 8,
        std::span<const std::vector<float>> ple_conv = {},
        std::uint32_t ple_conv_history_len = 0);
};

struct GdnUndoLogSlice {
    void* buffer = nullptr;
    std::size_t k_offset = 0;
    std::size_t delta_offset = 0;
    std::size_t g_offset = 0;
    std::uint32_t max_verify_tokens = 0;
};

struct GdnQkvExtraSlice {
    void* buffer = nullptr;
    std::size_t offset = 0;
    std::size_t bytes = 0;
};

// Reusable, Memory-Ledger-budgeted ReplaySSM-style GDN rollback seam (#303).
// Zero bytes allocated and zero decode overhead when inactive.
class GdnReplayRollback {
public:
    explicit GdnReplayRollback(MemoryLedger* ledger = nullptr);
    ~GdnReplayRollback();

    GdnReplayRollback(const GdnReplayRollback&) = delete;
    GdnReplayRollback& operator=(const GdnReplayRollback&) = delete;
    GdnReplayRollback(GdnReplayRollback&& other) noexcept;
    GdnReplayRollback& operator=(GdnReplayRollback&& other) noexcept;

    void reserve(const GdnReplayLayout& layout);
    void ensure_for_state(const ActivePrefixState& state,
                          std::uint32_t max_verify_tokens = 8,
                          std::span<const std::vector<float>> ple_conv = {},
                          std::uint32_t ple_conv_history_len = 0);
    void release() noexcept;

    bool is_allocated() const noexcept { return buffer_.valid(); }
    bool has_record() const noexcept { return has_record_; }
    std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::uint64_t storage_bytes() const noexcept { return storage_bytes_; }
    std::uint32_t base_seq_len() const noexcept { return base_seq_len_; }
    std::uint32_t verify_tokens() const noexcept { return verify_tokens_; }
    const GdnReplayLayout& layout() const noexcept { return layout_; }

    // Captures exact FP16 conv_state anchors for all SSM layers, optional PLE
    // conv histories, and state.current_seq_len before a verify pass of
    // `n_verify_tokens` (<= layout.max_verify_tokens). Zero heap allocations.
    void begin_verify(const ActivePrefixState& state,
                      std::uint32_t n_verify_tokens,
                      std::span<const std::vector<float>> ple_conv = {});

    // Captures the oldest `max(0, verify_tokens_ - conv_history_len)` FP16 qkv
    // rows for one SSM layer before conv1d mutates conv_state. Zero heap allocs.
    void record_layer_qkv(std::uint32_t layer_idx, const void* qkv_f16_ptr);

    // Returns the Metal buffer + offsets for layer `layer_idx`'s undo log.
    GdnUndoLogSlice layer_undo_slice(std::uint32_t layer_idx) const;

    // Returns the Metal buffer + offset for layer `layer_idx`'s extra FP16 qkv rows.
    GdnQkvExtraSlice layer_qkv_extra_slice(std::uint32_t layer_idx) const;

    // Restores exact conv_state for accepted length `accepted` in [0..verify_tokens_],
    // rewinds optional PLE conv history to base_seq_len_ + accepted, and trims
    // state.current_seq_len (and optional tokens) to base_seq_len_ + accepted.
    void restore_conv_and_trim(ActivePrefixState& state,
                               std::uint32_t accepted,
                               std::span<std::vector<float>> ple_conv = {},
                               std::vector<std::int32_t>* tokens = nullptr) const;

    // Encodes GPU inverse-step unwind (S_M -> S_a) onto `cmd_buf` for all SSM
    // layers when accepted < verify_tokens_, restores exact conv_state for `accepted`,
    // rewinds optional PLE conv history to base_seq_len_ + accepted, trims seq_len/tokens,
    // and clears the active record.
    void rollback_to(void* cmd_buf,
                     metal::GatedDeltaNet& gdn,
                     ActivePrefixState& state,
                     std::uint32_t accepted,
                     std::span<std::vector<float>> ple_conv = {},
                     std::vector<std::int32_t>* tokens = nullptr,
                     bool keep_record = false);

    void commit() noexcept { has_record_ = false; verify_tokens_ = 0; }
    void discard() noexcept { has_record_ = false; verify_tokens_ = 0; }

private:
    void compute_offsets(const GdnReplayLayout& layout);
    void validate_state(const ActivePrefixState& state,
                        std::span<const std::vector<float>> ple_conv) const;

    MemoryLedger* ledger_ = nullptr;
    metal::ZeroCopyBuffer buffer_;
    GdnReplayLayout layout_;
    std::vector<std::size_t> undo_offsets_;
    std::vector<std::size_t> conv_anchor_offsets_;
    std::vector<std::size_t> qkv_extra_offsets_;
    std::vector<std::size_t> ple_offsets_;
    std::uint64_t reserved_bytes_ = 0;
    std::uint64_t storage_bytes_ = 0;
    std::uint32_t base_seq_len_ = 0;
    std::uint32_t verify_tokens_ = 0;
    bool has_record_ = false;
};

} // namespace m1infer::core
