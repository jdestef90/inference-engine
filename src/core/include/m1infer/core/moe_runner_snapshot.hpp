#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/memory_ledger.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace m1infer::core {

// ---------------------------------------------------------------------------
// Unified MoE runner telemetry & Memory Ledger snapshot (#415, #408)
// ---------------------------------------------------------------------------
//
// Pure C++20 value type shared across Expert-Streamed MoE runner families
// (Gemma4MoeRunner, Qwen35MoeRunner, Qwen4ExpMetalRunner) so each runner can
// expose one structured snapshot for the Memory Ledger, Quiet Run profiler,
// and tests without leaking raw Metal handles or dozens of individual getters.

// Per-category Memory Ledger reservation breakdown (ADR-0006).
struct MoeLedgerUsage {
    MemoryLedger::CategoryUsage weights{};
    MemoryLedger::CategoryUsage caches{};
    MemoryLedger::CategoryUsage scratch{};
    MemoryLedger::CategoryUsage prefix_state{};

    constexpr std::uint64_t total_reserved_bytes() const noexcept {
        return weights.reserved_bytes + caches.reserved_bytes +
               scratch.reserved_bytes + prefix_state.reserved_bytes;
    }

    constexpr std::uint64_t total_reservation_count() const noexcept {
        return weights.reservation_count + caches.reservation_count +
               scratch.reservation_count + prefix_state.reservation_count;
    }
};

// Optional family-specific diagnostic sub-fields so #418, #419, and #420 can
// adopt MoeRunnerSnapshot in parallel without modifying this header.
struct Gemma4MoeDiagnostics {
    std::uint32_t verify_routed_tokens = 0;
};

struct Qwen35MoeDiagnostics {
    std::uint64_t replay_rollback_storage_bytes = 0;
};

struct Qwen4ExpDiagnostics {
    std::uint64_t ple_owned_weight_bytes = 0;
    std::uint64_t ssm_owned_scratch_bytes = 0;
    std::uint64_t attn_owned_scratch_bytes = 0;
    std::uint64_t gdn_owned_conv_scratch_bytes = 0;
    std::uint64_t slot_table_gpu_bytes = 0;
    std::uint64_t deferred_router_bytes = 0;
    std::uint64_t ple_prefill_staging_reserved_bytes = 0;
    std::uint64_t ple_prefill_staging_allocations = 0;
    std::uint64_t async_ple_gather_jobs = 0;
    std::uint64_t ple_gather_sync_waits = 0;
    std::size_t hc_buffer_count = 0;
    std::size_t indexer_buffer_count = 0;
    bool all_experts_resident = false;

    constexpr std::uint64_t total_owned_scratch_bytes() const noexcept {
        return ssm_owned_scratch_bytes + attn_owned_scratch_bytes +
               gdn_owned_conv_scratch_bytes;
    }
};

struct MoeRunnerSnapshot {
    // Resident activation/heap scratch reserved by the runner.
    std::uint64_t scratch_bytes = 0;

    // Load-time Memory Ledger partition and live per-category usage.
    ExpertStreamedBudget budget{};
    MoeLedgerUsage ledger{};

    // Expert Cache and async NVMe Expert Streamer counters.
    ExpertCache::Stats expert_cache{};
    ExpertStreamer::Stats expert_streamer{};

    // Expert-I/O pipeline drain bookkeeping (#159).
    std::uint64_t io_drains = 0;
    std::uint64_t io_blocking_drains = 0;

    // Deferred-miss single-command-buffer pass bookkeeping (#123, #350).
    std::uint32_t deferred_miss_passes = 0;
    std::uint32_t deferred_miss_fallbacks = 0;

    // MoE dispatch layout / overlap counters (#363, #364, #373, #387).
    std::uint64_t mode_b_split_wave_dispatches = 0;
    std::uint64_t mode_a_staging_soa_dispatches = 0;
    std::uint64_t mode_a_staging_aos_dispatches = 0;

    // Batched speculative verify counters (#394).
    std::uint64_t verify_command_buffers = 0;
    std::uint64_t last_verify_union_unique = 0;

    // Optional family-specific diagnostic sub-fields.
    std::optional<Gemma4MoeDiagnostics> gemma4{};
    std::optional<Qwen35MoeDiagnostics> qwen35{};
    std::optional<Qwen4ExpDiagnostics> qwen4exp{};

    // Total resident scratch bytes tracked by the runner, including optional
    // Qwen4Exp owned sub-module scratch and PLE prefill staging reservations.
    constexpr std::uint64_t total_scratch_bytes() const noexcept {
        std::uint64_t total = scratch_bytes;
        if (qwen4exp.has_value()) {
            total += qwen4exp->total_owned_scratch_bytes() +
                     qwen4exp->ple_prefill_staging_reserved_bytes;
        }
        return total;
    }

    // Verifies basic monotonic and Memory Ledger ceiling invariants.
    constexpr bool invariants_ok() const noexcept {
        if (io_blocking_drains > io_drains) {
            return false;
        }
        if (deferred_miss_fallbacks > deferred_miss_passes) {
            return false;
        }
        if (budget.ceiling_bytes > 0) {
            if (ledger.total_reserved_bytes() > budget.ceiling_bytes) {
                return false;
            }
            const std::uint64_t partition_bytes =
                budget.pinned_bytes + budget.staging_ring_bytes +
                budget.scratch_bytes + budget.prefix_state_cap_bytes +
                budget.expert_cache_capacity_bytes;
            if (partition_bytes > budget.ceiling_bytes) {
                return false;
            }
        }
        return true;
    }
};

// Populates the Expert-Streamed pool and Memory Ledger sections shared by all
// MoE runner snapshot() implementations. Templated on Pool so this header
// stays pure C++20 and does not pull in Metal/loader headers.
template <typename Pool>
inline void populate_moe_snapshot_common(MoeRunnerSnapshot& snap,
                                         const Pool* pool,
                                         const MemoryLedger* ledger) {
    if (pool != nullptr) {
        snap.budget = pool->budget();
        snap.expert_cache = pool->expert_cache().stats();
        snap.expert_streamer = pool->streamer().stats();
    }
    if (ledger != nullptr) {
        snap.ledger.weights = ledger->usage(LedgerCategory::Weights);
        snap.ledger.caches = ledger->usage(LedgerCategory::Caches);
        snap.ledger.scratch = ledger->usage(LedgerCategory::Scratch);
        snap.ledger.prefix_state = ledger->usage(LedgerCategory::PrefixState);
    }
}

} // namespace m1infer::core
