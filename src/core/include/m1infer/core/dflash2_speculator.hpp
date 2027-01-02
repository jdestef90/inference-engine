#pragma once

#include <m1infer/core/dflash2_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/spec_policy.hpp>
#include <m1infer/core/suffix_drafter.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <sstream>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

class ExpertCache;
class Gemma4MoeRunner;
class Qwen35MoeRunner;
class Qwen4ExpMetalRunner;
struct ActivePrefixState;
struct Qwen4ExpMetalState;

// Conservative page-aligned scratch estimate for DFlash 2 draft activations +
// selector workspace (M <= 8) + target batched verify LM head buffer when
// carving out MemoryLedger before target compute_expert_streamed_budget(...).
inline constexpr std::uint64_t kDFlash2DefaultScratchBytes = 40ULL * 1024ULL * 1024ULL;

struct DFlash2BudgetEstimate {
    std::uint64_t weights_bytes = 0;
    std::uint64_t swa_kv_ring_bytes = 0;
    std::uint64_t tap_bytes = 0;
    std::uint64_t scratch_bytes = 0;

    std::uint64_t total_bytes() const noexcept {
        return weights_bytes + swa_kv_ring_bytes + tap_bytes + scratch_bytes;
    }
};

// Minimum Expert Cache slots a DFlash 2 companion carve-out must leave on the
// target model. Below this floor, M = K+1 verify batches thrash the Expert Cache
// and decode collapses into NVMe expert misses.
inline constexpr std::uint32_t kDFlash2MinExpertCacheSlots = 32;

// Computes the page-aligned companion-model MemoryLedger footprint for DFlash 2
// (weights + SWA KV ring + hidden-state tap buffer + draft/selector scratch).
DFlash2BudgetEstimate estimate_dflash2_companion_bytes(
    const DFlash2Config& cfg,
    std::uint64_t weights_bytes,
    std::uint64_t scratch_bytes = kDFlash2DefaultScratchBytes) noexcept;

// True when the remaining Expert Cache capacity after the companion carve-out
// cannot hold kDFlash2MinExpertCacheSlots of `slot_bytes` experts.
inline bool dflash2_companion_starves_expert_cache(
    std::uint64_t expert_cache_capacity_bytes,
    std::uint64_t slot_bytes) noexcept {
    if (slot_bytes == 0u) return expert_cache_capacity_bytes == 0u;
    return expert_cache_capacity_bytes / slot_bytes <
           static_cast<std::uint64_t>(kDFlash2MinExpertCacheSlots);
}

// Single-line, log-ready breakdown of the DFlash 2 companion reservation and
// the remaining Expert Cache capacity (MiB) from ExpertStreamedModelPool::load.
// Exact byte counts are included so MemoryLedger accounting is verifiable.
inline std::string format_dflash2_companion_budget(
    const DFlash2BudgetEstimate& estimate,
    std::uint64_t expert_cache_capacity_bytes,
    std::uint64_t slot_bytes = 0u) {
    constexpr double kMib = 1024.0 * 1024.0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "dflash2 companion budget:"
       << " weights=" << estimate.weights_bytes << "B (" << estimate.weights_bytes / kMib << "MiB)"
       << " swa_kv_ring=" << estimate.swa_kv_ring_bytes << "B ("
       << estimate.swa_kv_ring_bytes / kMib << "MiB)"
       << " tap=" << estimate.tap_bytes << "B (" << estimate.tap_bytes / kMib << "MiB)"
       << " scratch=" << estimate.scratch_bytes << "B (" << estimate.scratch_bytes / kMib << "MiB)"
       << " total=" << estimate.total_bytes() << "B (" << estimate.total_bytes() / kMib << "MiB)"
       << " ExpertCache remaining=" << expert_cache_capacity_bytes / kMib << "MiB";
    if (slot_bytes > 0u) {
        os << " (" << expert_cache_capacity_bytes / slot_bytes << " slots)";
    }
    os << " status="
       << (dflash2_companion_starves_expert_cache(expert_cache_capacity_bytes, slot_bytes)
               ? "starved"
               : "ok");
    return os.str();
}

// RAII pre-reservation that carves DFlash 2 companion bytes out of the shared
// MemoryLedger BEFORE compute_expert_streamed_budget(...) runs, mirroring the
// qwen2 draft / gemma4-assistant lifecycle in real_engine.cpp.
// Released either right before DFlash2Runner + HiddenStateTap perform their exact
// reservations (no double-counting) or automatically on error / unload (0 leaks).
class DFlash2CompanionBudgetReservation {
public:
    DFlash2CompanionBudgetReservation() = default;
    ~DFlash2CompanionBudgetReservation() noexcept;

    DFlash2CompanionBudgetReservation(const DFlash2CompanionBudgetReservation&) = delete;
    DFlash2CompanionBudgetReservation& operator=(const DFlash2CompanionBudgetReservation&) = delete;
    DFlash2CompanionBudgetReservation(DFlash2CompanionBudgetReservation&& other) noexcept;
    DFlash2CompanionBudgetReservation& operator=(DFlash2CompanionBudgetReservation&& other) noexcept;

    void reserve(MemoryLedger& ledger, const DFlash2BudgetEstimate& estimate);
    void release() noexcept;

    bool active() const noexcept { return ledger_ != nullptr && total_reserved_bytes() > 0u; }
    std::uint64_t weights_reserved_bytes() const noexcept { return weights_reserved_; }
    std::uint64_t kv_reserved_bytes() const noexcept { return kv_reserved_; }
    std::uint64_t scratch_reserved_bytes() const noexcept { return scratch_reserved_; }
    std::uint64_t total_reserved_bytes() const noexcept {
        return weights_reserved_ + kv_reserved_ + scratch_reserved_;
    }

private:
    MemoryLedger* ledger_ = nullptr;
    std::uint64_t weights_reserved_ = 0;
    std::uint64_t kv_reserved_ = 0;
    std::uint64_t scratch_reserved_ = 0;
};

struct DFlash2SampledDraft {
    std::vector<std::int32_t> tokens;
    // Optional per-slot draft distributions q_s(x); empty means point-mass q(x) = 1[x == d_s].
    std::vector<std::vector<TokenProb>> slot_probs;
};

// Abstract draft-side interface for DFlash2Speculator so coexistence policy and
// rollback can be unit-tested deterministically without a 35B checkpoint.
class DFlash2DraftBackend {
public:
    virtual ~DFlash2DraftBackend() = default;
    virtual std::uint32_t max_draft_tokens() const noexcept = 0;
    virtual std::vector<std::int32_t> draft_block(std::int32_t anchor_token,
                                                  std::uint32_t anchor_pos,
                                                  std::uint32_t draft_k) = 0;
    // Optional sampled draft returning tokens + per-slot draft distributions q_s(x).
    // Default falls back to deterministic draft_block() (point-mass q).
    virtual DFlash2SampledDraft draft_block_sampled(
        std::int32_t anchor_token,
        std::uint32_t anchor_pos,
        std::uint32_t draft_k,
        const SamplingParams& /*sampling*/,
        std::mt19937_64& /*rng*/,
        std::span<const std::int32_t> /*recent_tokens*/) {
        return {draft_block(anchor_token, anchor_pos, draft_k), {}};
    }
    // Notify the draft backend how many leading rows of the latest target HiddenStateTap
    // were accepted (`accepted + 1`) so rejected draft tokens never enter the SWA KV ring.
    virtual void set_pending_tap_tokens(std::uint32_t /*tap_tokens*/) noexcept {}
    virtual double last_draft_gpu_ms() const noexcept { return 0.0; }
    virtual double last_selector_cpu_ms() const noexcept { return 0.0; }
    virtual void reset() noexcept = 0;
};

// Abstract target-side interface matching Qwen35MoeRunner's ReplaySSM verify
// and rollback seam.
class DFlash2TargetBackend {
public:
    virtual ~DFlash2TargetBackend() = default;
    virtual std::uint32_t current_seq_len() const noexcept = 0;
    virtual void set_verify_top_k(std::uint32_t /*top_k*/) noexcept {}
    virtual void forward_verify_batch(std::span<const std::int32_t> tokens,
                                      std::uint32_t start_pos) = 0;
    virtual std::int32_t greedy_at_row(std::uint32_t row) = 0;
    // Optional batched greedy argmax across rows [0..n_rows-1]. Returning empty
    // falls back to lazy per-row greedy_at_row().
    virtual std::vector<std::int32_t> greedy_rows(std::uint32_t /*n_rows*/) { return {}; }
    // Optional batched top-k candidates laid out as [n_rows * top_k] for lossless
    // non-greedy speculative rejection sampling.
    virtual std::vector<metal::TopKCandidate> topk_rows(std::uint32_t /*n_rows*/,
                                                        std::uint32_t /*top_k*/) {
        return {};
    }
    virtual std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                                      bool allow_bg_reload = true) = 0;
    virtual void rollback_replay_to(std::uint32_t accepted_tokens) = 0;
    virtual void commit_replay() = 0;
    virtual std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) = 0;
    virtual std::vector<metal::TopKCandidate> decode_topk_single(std::int32_t /*token*/,
                                                                 std::uint32_t /*pos*/,
                                                                 std::uint32_t /*top_k*/) {
        return {};
    }
    virtual double expert_cache_hit_rate() const noexcept { return -1.0; }
    virtual std::uint64_t last_verify_union_unique() const noexcept { return 0u; }
};

struct DFlash2SpecRoundResult {
    std::vector<std::int32_t> emitted;
    std::uint32_t drafted = 0;
    std::uint32_t accepted = 0;
    std::uint32_t k_used = 0;
    bool used_suffix = false;
    bool used_dflash2 = false;
    bool used_fallback = false;
    bool rolled_back = false;
};

// Per-round telemetry accumulated by DFlash2Speculator.
struct DFlash2SpecStats {
    std::uint64_t rounds = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t emitted_tokens = 0;
    double draft_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double selector_cpu_ms = 0.0;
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

// Coexistence speculator combining:
//   1. SuffixDrafter (0 ms, 0 GPU cost for copy/repetition spans)
//   2. DFlash2Runner (single-CB parallel block-diffusion draft on suffix miss)
//   3. M=1 target decode fallback when AdaptiveDraftController drops to K = 0
//
// Defaults to max_k = 5 (M <= 6 verify batch).
class DFlash2Speculator {
public:
    DFlash2Speculator(DFlash2TargetBackend& target,
                      DFlash2DraftBackend& draft,
                      const AdaptiveSpecConfig& adaptive_cfg = AdaptiveSpecConfig::dflash2_default(),
                      const SuffixDrafterConfig& suffix_cfg = default_suffix_config());

    static SuffixDrafterConfig default_suffix_config() noexcept {
        SuffixDrafterConfig cfg;
        cfg.max_k = 5;
        return cfg;
    }

    // Enables lossless non-greedy speculative rejection sampling (Leviathan et al.)
    // whenever params != nullptr && rng != nullptr && (temperature > 0 or penalties active).
    // Pass nullptr to stay on the zero-overhead greedy argmax path.
    void set_sampling(const SamplingParams* params, std::mt19937_64* rng) noexcept;

    void reset(std::span<const std::int32_t> prefilled_prefix, std::int32_t pending_token);

    DFlash2SpecRoundResult step(std::uint32_t max_new_tokens);

    // Mid-round rollback contract matching SpeculativeRoundAdapter::rollback_to_index.
    // Keeps the first `keep_emitted` tokens (0-based index of the stop/budget-cut
    // token in the most recent round's emitted vector) and cleanly trims/resets
    // target replay, suffix drafter history, and draft KV ring state.
    std::uint32_t rollback_emitted_tail(std::uint32_t keep_emitted);

    std::uint32_t position() const noexcept { return pos_; }
    std::int32_t pending_token() const noexcept { return pending_token_; }
    const SpecDecodeStats& stats() const noexcept { return stats_; }
    const AdaptiveDraftController& adaptive_k() const noexcept { return adaptive_k_; }
    const SuffixDrafter& suffix_drafter() const noexcept { return suffix_drafter_; }

    std::uint64_t suffix_hit_rounds() const noexcept { return suffix_hit_rounds_; }
    std::uint64_t dflash2_rounds() const noexcept { return dflash2_rounds_; }
    std::uint64_t fallback_rounds() const noexcept { return fallback_rounds_; }

    const DFlash2SpecStats& dflash2_stats() const noexcept { return dflash2_stats_; }

private:
    void rebuild_suffix_drafter_to_kept_history(std::size_t kept_len);
    bool use_sampled_verify() const noexcept;

    DFlash2TargetBackend& target_;
    DFlash2DraftBackend& draft_;
    AdaptiveDraftController adaptive_k_;
    SuffixDrafter suffix_drafter_;
    const SamplingParams* sampling_ = nullptr;
    std::mt19937_64* rng_ = nullptr;

    std::uint32_t pos_ = 0;
    std::int32_t pending_token_ = 0;
    bool initialized_ = false;

    SpecDecodeStats stats_;
    std::uint64_t suffix_hit_rounds_ = 0;
    std::uint64_t dflash2_rounds_ = 0;
    std::uint64_t fallback_rounds_ = 0;

    DFlash2SpecStats dflash2_stats_;

    std::vector<std::int32_t> suffix_scratch_;
    std::vector<std::int32_t> batch_scratch_;

    // Committed token history (prefix + accepted emitted tokens + pending) for
    // exact suffix reconstruction on mid-round stop/budget-cut rollback.
    std::vector<std::int32_t> committed_history_;

    // Metadata for mid-round rollback_emitted_tail().
    bool last_round_valid_ = false;
    bool last_round_used_replay_ = false;
    bool replay_pending_commit_ = false;
    std::uint32_t last_round_start_pos_ = 0;
    std::uint32_t last_round_accepted_ = 0;
    std::size_t last_round_history_len_before_ = 0;
    std::vector<std::int32_t> last_round_batch_;
};

// Concrete draft adapter wrapping DFlash2Runner + HiddenStateTap.
class DFlash2RunnerAdapter final : public DFlash2DraftBackend {
public:
    DFlash2RunnerAdapter(DFlash2Runner& runner, const HiddenStateTap& tap) noexcept
        : runner_(runner), tap_(tap) {}

    std::uint32_t max_draft_tokens() const noexcept override {
        return runner_.config().max_draft_tokens();
    }

    std::vector<std::int32_t> draft_block(std::int32_t anchor_token,
                                          std::uint32_t anchor_pos,
                                          std::uint32_t draft_k) override;

    DFlash2SampledDraft draft_block_sampled(
        std::int32_t anchor_token,
        std::uint32_t anchor_pos,
        std::uint32_t draft_k,
        const SamplingParams& sampling,
        std::mt19937_64& rng,
        std::span<const std::int32_t> recent_tokens) override;

    void set_pending_tap_tokens(std::uint32_t tap_tokens) noexcept override {
        pending_tap_tokens_ = tap_tokens;
    }

    double last_draft_gpu_ms() const noexcept override { return last_draft_gpu_ms_; }
    double last_selector_cpu_ms() const noexcept override { return last_selector_cpu_ms_; }

    void reset() noexcept override {
        pending_tap_tokens_ = 0;
        last_draft_gpu_ms_ = 0.0;
        last_selector_cpu_ms_ = 0.0;
        runner_.reset();
    }

private:
    bool run_draft_common(std::int32_t anchor_token,
                          std::uint32_t anchor_pos,
                          std::uint32_t draft_k,
                          const SamplingParams* sampling,
                          std::mt19937_64* rng,
                          std::span<const std::int32_t> recent_tokens,
                          DFlash2DraftResult& out);

    DFlash2Runner& runner_;
    const HiddenStateTap& tap_;
    std::uint32_t pending_tap_tokens_ = 0;
    double last_draft_gpu_ms_ = 0.0;
    double last_selector_cpu_ms_ = 0.0;
};

// Concrete target adapter wrapping Qwen35MoeRunner + ActivePrefixState.
class Qwen35DFlash2TargetAdapter final : public DFlash2TargetBackend {
public:
    Qwen35DFlash2TargetAdapter(Qwen35MoeRunner& runner,
                               ActivePrefixState& state,
                               std::uint32_t max_verify_tokens = 6,
                               const ExpertCache* expert_cache = nullptr) noexcept
        : runner_(runner),
          state_(state),
          max_verify_tokens_(max_verify_tokens),
          expert_cache_(expert_cache) {}

    std::uint32_t current_seq_len() const noexcept override;
    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override;
    std::int32_t greedy_at_row(std::uint32_t row) override;
    std::vector<std::int32_t> greedy_rows(std::uint32_t n_rows) override;
    std::vector<metal::TopKCandidate> topk_rows(std::uint32_t n_rows,
                                                std::uint32_t top_k) override;
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                              bool allow_bg_reload = true) override;
    void rollback_replay_to(std::uint32_t accepted_tokens) override;
    void commit_replay() override;
    std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) override;
    std::vector<metal::TopKCandidate> decode_topk_single(std::int32_t token,
                                                         std::uint32_t pos,
                                                         std::uint32_t top_k) override;
    double expert_cache_hit_rate() const noexcept override;

private:
    Qwen35MoeRunner& runner_;
    ActivePrefixState& state_;
    std::uint32_t max_verify_tokens_ = 6;
    const ExpertCache* expert_cache_ = nullptr;
};

// Concrete target adapter wrapping Qwen4ExpMetalRunner + Qwen4ExpMetalState (#325).
// Reuses Qwen4ExpHybridSpecSession's no_admit + ReplaySSM verify/rollback seam
// and disables the embedded nextn MTP Head on attachment.
class Qwen4ExpDFlash2TargetAdapter final : public DFlash2TargetBackend {
public:
    Qwen4ExpDFlash2TargetAdapter(Qwen4ExpMetalRunner& runner,
                                 Qwen4ExpMetalState& state,
                                 std::uint32_t max_verify_tokens = 6,
                                 const ExpertCache* expert_cache = nullptr) noexcept;

    std::uint32_t current_seq_len() const noexcept override;
    void set_verify_top_k(std::uint32_t top_k) noexcept override {
        verify_top_k_ = std::max<std::uint32_t>(1u, top_k);
    }
    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override;
    std::int32_t greedy_at_row(std::uint32_t row) override;
    std::vector<std::int32_t> greedy_rows(std::uint32_t n_rows) override;
    std::vector<metal::TopKCandidate> topk_rows(std::uint32_t n_rows,
                                                std::uint32_t top_k) override;
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                              bool allow_bg_reload = true) override;
    void rollback_replay_to(std::uint32_t accepted_tokens) override;
    void commit_replay() override;
    std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) override;
    std::vector<metal::TopKCandidate> decode_topk_single(std::int32_t token,
                                                         std::uint32_t pos,
                                                         std::uint32_t top_k) override;
    double expert_cache_hit_rate() const noexcept override;
    std::span<const float> last_batch_logits() const noexcept;

private:
    Qwen4ExpMetalRunner& runner_;
    Qwen4ExpMetalState& state_;
    std::uint32_t max_verify_tokens_ = 6;
    const ExpertCache* expert_cache_ = nullptr;
    std::uint32_t verify_top_k_ = 1;
    std::vector<float> batch_streams_;
    std::vector<float> batch_logits_;
    std::vector<std::int32_t> batch_greedy_;
    std::vector<metal::TopKCandidate> batch_topk_;
    std::uint32_t batch_topk_width_ = 0;
    std::uint32_t last_verify_rows_ = 0;
};

// Concrete target adapter wrapping Gemma4MoeRunner + ActivePrefixState (#401).
// Implements the DFlash2TargetBackend seam over the Spec 1 verify_batch pipeline:
//   - batched verify rows (honoring runner.verify_admit_cache(), default true
//     to match Spec 1's pipelined Mode-B path; #405),
//   - lockstep KV Page truncation + HiddenStateTap rollback,
//   - Expert Cache hit-rate reporting.
class Gemma4MoeDFlash2TargetAdapter final : public DFlash2TargetBackend {
public:
    using RollbackKvFn = std::function<void(ActivePrefixState&, std::uint32_t new_seq_len)>;

    Gemma4MoeDFlash2TargetAdapter(Gemma4MoeRunner& runner,
                                  ActivePrefixState& state,
                                  RollbackKvFn rollback_kv_fn = {},
                                  std::uint32_t max_verify_tokens = 8,
                                  const ExpertCache* expert_cache = nullptr) noexcept;

    std::uint32_t current_seq_len() const noexcept override;
    void forward_verify_batch(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos) override;
    std::int32_t greedy_at_row(std::uint32_t row) override;
    std::vector<std::int32_t> greedy_rows(std::uint32_t n_rows) override;
    std::vector<metal::TopKCandidate> topk_rows(std::uint32_t n_rows,
                                                std::uint32_t top_k) override;
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                              bool allow_bg_reload = true) override;
    void rollback_replay_to(std::uint32_t accepted_tokens) override;
    void commit_replay() override;
    std::int32_t decode_greedy_single(std::int32_t token, std::uint32_t pos) override;
    std::vector<metal::TopKCandidate> decode_topk_single(std::int32_t token,
                                                         std::uint32_t pos,
                                                         std::uint32_t top_k) override;
    double expert_cache_hit_rate() const noexcept override;

    std::uint64_t last_verify_union_unique() const noexcept override {
        return last_verify_union_unique_;
    }

private:
    Gemma4MoeRunner& runner_;
    ActivePrefixState& state_;
    RollbackKvFn rollback_kv_fn_;
    std::uint32_t max_verify_tokens_ = 8;
    const ExpertCache* expert_cache_ = nullptr;
    std::uint32_t last_verify_start_pos_ = 0;
    std::uint32_t last_verify_rows_ = 0;
    std::uint64_t last_verify_union_unique_ = 0;
    std::vector<std::int32_t> last_row_argmax_;
};

} // namespace m1infer::core
