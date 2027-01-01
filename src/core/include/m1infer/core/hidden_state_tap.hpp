#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace m1infer::core {

// Optional target hidden-state tap buffer for DFlash 2 drafting (#321, #399).
// Stores FP16 layer outputs laid out contiguously as:
//   [num_taps, max_tokens, d_model]
// (row-major; tap index follows the order of `target_layer_ids`).
//
// Either caller-supplied (attach_external) or optionally allocated as a
// MemoryLedger-tracked ZeroCopyBuffer (allocate). When unset (nullptr) on a
// runner, there is zero allocation, zero extra Metal dispatch, and identical
// runner output.
class HiddenStateTap {
public:
    HiddenStateTap() = default;
    ~HiddenStateTap();

    HiddenStateTap(const HiddenStateTap&) = delete;
    HiddenStateTap& operator=(const HiddenStateTap&) = delete;
    HiddenStateTap(HiddenStateTap&& other) noexcept;
    HiddenStateTap& operator=(HiddenStateTap&& other) noexcept;

    // Configures and allocates a MemoryLedger-tracked ZeroCopyBuffer under
    // LedgerCategory::Scratch sized for [target_layer_ids.size(), max_tokens, d_model] FP16.
    void allocate(MemoryLedger* ledger, std::span<const std::uint32_t> target_layer_ids,
                  std::uint32_t max_tokens, std::uint32_t d_model);

    // Configures using a caller-supplied FP16 unified-memory buffer (e.g. owned
    // by DFlash2Runner). `byte_capacity` must be >= required_bytes().
    void attach_external(std::span<const std::uint32_t> target_layer_ids,
                         std::uint32_t max_tokens, std::uint32_t d_model,
                         void* mtl_buffer, std::uint16_t* host_ptr,
                         std::size_t byte_offset, std::size_t byte_capacity);

    void release();

    static std::size_t required_bytes(std::size_t num_taps, std::uint32_t max_tokens,
                                      std::uint32_t d_model);

    bool configured() const noexcept { return mtl_buffer_ != nullptr && !layer_ids_.empty(); }
    std::span<const std::uint32_t> layer_ids() const noexcept { return layer_ids_; }
    std::size_t num_taps() const noexcept { return layer_ids_.size(); }
    std::uint32_t max_tokens() const noexcept { return max_tokens_; }
    std::uint32_t d_model() const noexcept { return d_model_; }
    std::uint32_t captured_tokens() const noexcept { return captured_tokens_; }
    std::uint32_t base_pos() const noexcept { return base_pos_; }
    std::uint32_t end_pos() const noexcept { return base_pos_ + captured_tokens_; }
    bool needs_reseed() const noexcept {
        return !configured() || needs_reseed_ || captured_tokens_ == 0u;
    }
    std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t total_bytes() const noexcept {
        return required_bytes(layer_ids_.size(), max_tokens_, d_model_);
    }

    // Returns tap index [0, num_taps()) if `layer_idx` is configured, else -1.
    std::int32_t tap_index(std::uint32_t layer_idx) const noexcept;

    // Backing buffer access for direct GPU consumption (e.g. DFlash2Runner fc).
    void* mtl_buffer() const noexcept { return mtl_buffer_; }
    std::size_t byte_offset() const noexcept { return byte_offset_; }
    std::size_t tap_byte_offset(std::uint32_t tap_idx) const noexcept;

    // Host readback helpers (valid after runner wait completes).
    const std::uint16_t* layer_ptr_f16(std::uint32_t tap_idx) const;
    std::uint16_t* mutable_layer_ptr_f16(std::uint32_t tap_idx);
    std::span<const std::uint16_t> row_f16(std::uint32_t tap_idx, std::uint32_t token_row) const;
    std::vector<float> row_f32(std::uint32_t tap_idx, std::uint32_t token_row) const;

    // Updated by runners at the end of a captured forward pass.
    void set_captured_tokens(std::uint32_t n) noexcept {
        captured_tokens_ = n;
        needs_reseed_ = (n == 0u);
    }

    // Records the contiguous sequence-position range [start_pos, start_pos + count)
    // held by rows [0, count) after a completed forward pass.
    void commit_range(std::uint32_t start_pos, std::uint32_t count) noexcept {
        base_pos_ = start_pos;
        captured_tokens_ = count;
        needs_reseed_ = (count == 0u);
    }

    // Discards unaccepted trailing entries in lockstep with KV Page truncation
    // to `new_seq_len`. If all captured rows were discarded, marks the tap as
    // needing a single-token decode re-seed before drafting resumes.
    void rollback_to(std::uint32_t new_seq_len) noexcept {
        if (!configured() || new_seq_len <= base_pos_) {
            invalidate();
            return;
        }
        if (new_seq_len < base_pos_ + captured_tokens_) {
            captured_tokens_ = new_seq_len - base_pos_;
        }
    }

    // Marks tap history unavailable (e.g. after a Prefix Store restore or turn
    // boundary). Caller should run one single-token decode step to re-seed.
    void invalidate() noexcept {
        base_pos_ = 0u;
        captured_tokens_ = 0u;
        needs_reseed_ = true;
    }

private:
    void set_layer_ids(std::span<const std::uint32_t> target_layer_ids);

    MemoryLedger* ledger_ = nullptr;
    metal::ZeroCopyBuffer owned_buf_;
    std::uint64_t reserved_bytes_ = 0;

    void* mtl_buffer_ = nullptr;
    std::uint16_t* host_ptr_ = nullptr;
    std::size_t byte_offset_ = 0;
    std::uint32_t max_tokens_ = 0;
    std::uint32_t d_model_ = 0;
    std::uint32_t captured_tokens_ = 0;
    std::uint32_t base_pos_ = 0;
    bool needs_reseed_ = false;

    std::vector<std::uint32_t> layer_ids_;
    std::vector<std::int32_t> layer_to_tap_;
};

} // namespace m1infer::core
