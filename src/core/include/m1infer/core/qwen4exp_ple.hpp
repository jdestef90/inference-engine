#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/ple.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace m1infer::core {

// Actual row count of `per_layer_token_embd.weight`, taken from the tensor
// shape rather than the head-vocabulary sum (the converter pads the table, so
// the sum is smaller). Gathers must never run past this count. Falls back to
// Qwen4ExpConfig::ple_table_rows() when the tensor is absent.
std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::GgufFile& gguf);
std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::WeightPack& pack);

// Maps the `qwen4exp.*` PLE metadata onto the Metal PLE kernel config.
// `table_rows` must be the actual tensor row count from the model file.
metal::PleConfig ple_config(const Qwen4ExpConfig& cfg, std::uint64_t table_rows);

// Reused flat staging for one chunk's PLE gather (#369): the per-token table
// row indices (`rows`, [tokens, ple_heads] u64) and the gathered rows
// themselves (`values`, [tokens, ple_dim] FP16). Both buffers are allocated
// once and only grow, so a steady-state prefill performs zero per-token heap
// allocations; every reservation is page-aligned in the Memory Ledger's
// Scratch category and released by `release()`/destruction. `ensure_*` must
// run on the thread that launches a gather before any worker writes: worker
// threads (including the parallel gather and the async PLE worker) then write
// disjoint per-token rows through `row()` without reallocating.
class PlePrefillStagingBuffer {
public:
    explicit PlePrefillStagingBuffer(MemoryLedger* ledger = nullptr);
    ~PlePrefillStagingBuffer();
    PlePrefillStagingBuffer(const PlePrefillStagingBuffer&) = delete;
    PlePrefillStagingBuffer& operator=(const PlePrefillStagingBuffer&) = delete;
    PlePrefillStagingBuffer(PlePrefillStagingBuffer&&) = delete;
    PlePrefillStagingBuffer& operator=(PlePrefillStagingBuffer&&) = delete;

    // Sizes the buffers for `n_tokens` rows, growing (once) only when the
    // current capacity or row width is insufficient. Returns a span over
    // exactly the requested logical extent.
    std::span<std::uint16_t> ensure_values(std::uint32_t n_tokens, std::uint32_t ple_dim);
    std::span<std::uint64_t> ensure_rows(std::uint32_t n_tokens, std::uint32_t ple_heads);

    std::span<std::uint16_t> values() { return values_; }
    std::span<const std::uint16_t> values() const { return values_; }
    std::span<std::uint64_t> rows() { return rows_; }
    std::span<const std::uint64_t> rows() const { return rows_; }

    // One token's gathered FP16 row. Throws std::out_of_range past capacity.
    std::span<std::uint16_t> row(std::uint32_t t);
    std::span<const std::uint16_t> row(std::uint32_t t) const;

    std::uint32_t capacity_tokens() const { return values_capacity_tokens_; }
    std::uint32_t ple_dim() const { return ple_dim_; }
    std::uint32_t ple_heads() const { return ple_heads_; }
    // Grow reallocations across both buffers since construction/last release.
    std::uint64_t allocations() const { return allocations_; }
    // Page-aligned bytes currently reserved in the Memory Ledger (0 when the
    // buffer is unaccounted or empty).
    std::uint64_t ledger_reserved_bytes() const { return values_reserved_ + rows_reserved_; }

    // Frees both buffers and their ledger reservations. Idempotent.
    void release() noexcept;

private:
    MemoryLedger* ledger_ = nullptr;
    std::vector<std::uint16_t> values_;
    std::vector<std::uint64_t> rows_;
    std::uint32_t values_capacity_tokens_ = 0;
    std::uint32_t rows_capacity_tokens_ = 0;
    std::uint32_t ple_dim_ = 0;
    std::uint32_t ple_heads_ = 0;
    std::uint64_t values_reserved_ = 0;
    std::uint64_t rows_reserved_ = 0;
    std::uint64_t allocations_ = 0;
};

} // namespace m1infer::core
