#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace m1infer::core {

// Pure-CPU, zero-weight-RAM suffix/n-gram lookup drafter (#304).
//
// Maintains a fixed-size sliding window of committed tokens (prompt + accepted
// generated tokens) and a bounded, fixed-capacity 2-way associative hash index
// over n-gram lengths [min_n..max_n]. Total host RAM is strictly bounded (< 8 MiB
// even on 32K+ token histories) with zero heap allocations during append()/draft().
struct SuffixDrafterConfig {
    std::uint32_t min_n = 2;
    std::uint32_t max_n = 5;
    // Default max_k=3 keeps M = K+1 <= 4 on deduplicated small-M MoE GEMV (#301)
    // and within the 4.70 MiB M=4 ReplaySSM budget (#303).
    std::uint32_t max_k = 3;
    // Power-of-two sliding history capacity (default 32768 tokens = 128 KiB).
    std::uint32_t max_history_tokens = 32768;
    // Power-of-two buckets per n-gram order. Each bucket holds 2 recent positions
    // (8 bytes). With 4 orders (2..5) and 65536 buckets: 2.0 MiB + 128 KiB = 2.125 MiB.
    std::uint32_t buckets_per_order = 65536;
};

class SuffixDrafter {
public:
    explicit SuffixDrafter(const SuffixDrafterConfig& cfg = {});

    void reset() noexcept;

    // Appends one committed token (prompt or accepted generation) and updates
    // the n-gram index. Zero heap allocations.
    void append(std::int32_t token) noexcept;
    void append(std::span<const std::int32_t> tokens) noexcept;

    // Proposes up to `max_k` (clamped to config.max_k) linear draft tokens
    // following the longest, most-recent matching suffix in the history window.
    // Returns 0 (K = 0 fallback) when no suffix match exists or no continuation
    // token is available. Zero heap allocations.
    std::size_t draft(std::uint32_t max_k, std::span<std::int32_t> out) const noexcept;

    // Convenience allocating wrapper returning an empty vector on K = 0 fallback.
    std::vector<std::int32_t> draft(std::uint32_t max_k) const;

    // Exact host RAM footprint owned by the history window and n-gram tables.
    std::size_t memory_bytes() const noexcept;

    std::uint64_t total_tokens() const noexcept { return total_seen_; }
    const SuffixDrafterConfig& config() const noexcept { return cfg_; }

private:
    struct Bucket {
        std::uint32_t pos0 = kEmptyPos;
        std::uint32_t pos1 = kEmptyPos;
    };

    static constexpr std::uint32_t kEmptyPos = 0xFFFFFFFFu;

    std::int32_t token_at(std::uint64_t logical_pos) const noexcept;
    std::uint64_t hash_ngram(std::uint64_t end_pos, std::uint32_t n) const noexcept;
    bool ngram_matches(std::uint64_t end_a, std::uint64_t end_b, std::uint32_t n) const noexcept;
    std::uint64_t resolve_pos(std::uint32_t encoded_pos) const noexcept;
    bool is_live_pos(std::uint64_t pos, std::uint32_t n) const noexcept;

    SuffixDrafterConfig cfg_;
    std::uint32_t history_mask_ = 0;
    std::uint32_t bucket_mask_ = 0;
    std::uint32_t n_orders_ = 0;
    std::vector<std::int32_t> history_;
    std::vector<Bucket> tables_;
    std::uint64_t total_seen_ = 0;
};

// Per-round telemetry for Qwen3.6-35B-A3B zero-RAM suffix speculation (#304).
struct SuffixSpecRoundResult {
    std::vector<std::int32_t> emitted;
    std::uint32_t drafted = 0;
    std::uint32_t accepted = 0;
    std::uint32_t k_used = 0;
    bool used_fallback = false;
    bool rolled_back = false;
};

struct SuffixSpecStats {
    std::uint64_t rounds = 0;
    std::uint64_t fallback_rounds = 0;
    std::uint64_t verify_rounds = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t emitted_tokens = 0;
    std::uint64_t rollbacks = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;

    double acceptance_rate() const noexcept {
        return drafted_tokens > 0
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens)
                   : 0.0;
    }
    double tokens_per_round() const noexcept {
        return rounds > 0
                   ? static_cast<double>(emitted_tokens) / static_cast<double>(rounds)
                   : 0.0;
    }
};

// Forward declarations for Qwen35MoeRunner speculative decode helper.
class Qwen35MoeRunner;
struct ActivePrefixState;

// Zero-RAM suffix speculation loop over Qwen35MoeRunner (#304):
//   * Uses SuffixDrafter (< 8 MiB host RAM, < 0.05 ms lookup) for K = 2..4 linear chains.
//   * Cleanly falls back to single-token decode_step() on K = 0 (unmatched steps)
//     with zero extra verify or rollback overhead.
//   * On matched steps, runs batched M = K + 1 forward_verify_batch(..., no_admit=true,
//     record_replay=true) (#301/#302), greedy lazy LM-head verification,
//     admit_accepted_verify_experts(...) (#302), and GdnReplayRollback on rejection (#303).
class Qwen35SuffixSpeculator {
public:
    Qwen35SuffixSpeculator(Qwen35MoeRunner& runner,
                           ActivePrefixState& state,
                           const SuffixDrafterConfig& drafter_cfg = {});

    void reset(std::span<const std::int32_t> prefilled_prefix, std::int32_t pending_token);

    SuffixSpecRoundResult step(std::uint32_t max_new_tokens);

    std::size_t drafter_memory_bytes() const noexcept { return drafter_.memory_bytes(); }
    std::uint32_t position() const noexcept { return pos_; }
    std::int32_t pending_token() const noexcept { return pending_token_; }
    const SuffixSpecStats& stats() const noexcept { return stats_; }
    const SuffixDrafter& drafter() const noexcept { return drafter_; }

private:
    Qwen35MoeRunner& runner_;
    ActivePrefixState& state_;
    SuffixDrafter drafter_;
    std::uint32_t pos_ = 0;
    std::int32_t pending_token_ = 0;
    SuffixSpecStats stats_;
    bool initialized_ = false;
    std::vector<std::int32_t> draft_scratch_;
    std::vector<std::int32_t> batch_scratch_;
};

} // namespace m1infer::core
