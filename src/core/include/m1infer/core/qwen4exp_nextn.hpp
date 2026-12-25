#pragma once

#include <m1infer/core/qwen4exp_runner.hpp>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

// Candidate input-fusion formulas for blk.<nextn>.nextn.{enorm,hnorm,eh_proj}.
// Confirmed against the real Qwen4-35B-A3B checkpoint by the #240 live harness.
enum class Qwen4ExpNextnInputFormula : std::uint8_t {
    PerStream_EH_GroupedNorm = 0,
    PerStream_HE_GroupedNorm = 1,
    PerStream_EH_GlobalNorm = 2,
    PerStream_HE_GlobalNorm = 3,
    MeanStreams_EH_GroupedNorm = 4,
    MeanStreams_HE_GroupedNorm = 5,
    SumStreams_EH_GroupedNorm = 6,
    SumStreams_HE_GroupedNorm = 7,
    MeanStreams_EH_GlobalNorm = 8,
    MeanStreams_HE_GlobalNorm = 9,
    HcHeadMix_EH = 10,
    HcHeadMix_HE = 11,
};

inline constexpr std::uint32_t kQwen4ExpNextnFormulaCount = 12;

const char* qwen4exp_nextn_formula_name(Qwen4ExpNextnInputFormula formula);

// Per-request KV cache for the single full-attention nextn MTP block.
struct Qwen4ExpNextnState {
    std::vector<float> k_cache; // [max_seq_len, n_kv_heads * d_head]
    std::vector<float> v_cache; // [max_seq_len, n_kv_heads * d_head]
    std::uint32_t n_tokens = 0;

    void allocate(std::uint32_t max_seq_len, std::uint32_t n_kv_heads, std::uint32_t d_head);
    void reset();
};

// Timing breakdown returned by predict_top1_cpu when requested.
struct Qwen4ExpNextnTimings {
    double body_ms = 0.0;
    double lm_head_ms = 0.0;
};

// Isolated CPU executor for Qwen4-35B-A3B's embedded nextn MTP Head.
// Uses the already-bound tensors in `Qwen4ExpWeights` (`blk.<nextn>.nextn.*`,
// optional `blk.<nextn>.{attn,hc,ffn}_*` body, and shared `output.weight`).
// Works with both GgufFile-backed and WeightPack-backed `Qwen4ExpWeights`
// (including `.m1pack` archives) without touching default serving paths.
class Qwen4ExpNextnHead {
public:
    // If `external_output_raw` is non-null, it must point to the raw bytes of
    // `output.weight` (e.g. from ExpertStreamedModelPool::find_tensor) and
    // outlive this object, avoiding a ~418 MiB duplicate allocation on 16 GB M1.
    explicit Qwen4ExpNextnHead(
        const Qwen4ExpWeights& weights,
        Qwen4ExpNextnInputFormula formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
        const std::uint8_t* external_output_raw = nullptr);

    std::uint32_t layer_index() const { return layer_idx_; }
    bool has_body() const { return has_body_; }
    Qwen4ExpNextnInputFormula formula() const { return formula_; }
    void set_formula(Qwen4ExpNextnInputFormula formula) { formula_ = formula; }

    // Projects trunk hidden streams [hc * d_model] and the next token embedding
    // [d_model] through enorm/hnorm/eh_proj into [hc * d_model] nextn input streams.
    std::vector<float> project_input_cpu(std::span<const float> h_streams,
                                         std::span<const float> token_embd) const;

    // Runs project_input_cpu followed by the nextn block body (full attention with
    // interleaved Q+gate + Q/K RMSNorm + partial NeoX RoPE + sigmoid output gate +
    // Hyper-Connections + shared expert + top-k MoE), updating `state` at `pos`.
    // Returns the post-body Hyper-Connection streams [hc * d_model].
    std::vector<float> forward_streams_cpu(std::span<const float> h_streams,
                                           std::span<const float> token_embd,
                                           std::uint32_t pos,
                                           Qwen4ExpNextnState& state) const;

    // Collapses nextn Hyper-Connection streams [hc * d_model] -> [d_model]
    // using nextn.hc_head_{norm,down,up}.
    std::vector<float> mix_head_cpu(std::span<const float> streams) const;

    // Projects [hc * d_model] through mix_head_cpu and shared output.weight.
    std::vector<float> logits_cpu(std::span<const float> streams) const;

    // Convenience: forward_streams_cpu + logits_cpu.
    std::vector<float> forward_logits_cpu(std::span<const float> h_streams,
                                          std::span<const float> token_embd,
                                          std::uint32_t pos,
                                          Qwen4ExpNextnState& state) const;

    // Top-1 argmax helper for draft acceptance measurements (computes full logits
    // via shared output.weight and optionally reports body vs LM head timings).
    std::int32_t predict_top1_cpu(std::span<const float> h_streams,
                                  std::span<const float> token_embd,
                                  std::uint32_t pos,
                                  Qwen4ExpNextnState& state,
                                  std::vector<float>* out_streams = nullptr,
                                  std::vector<float>* out_logits = nullptr,
                                  Qwen4ExpNextnTimings* out_timings = nullptr) const;

    Qwen4ExpNextnState create_state(std::uint32_t max_seq_len) const;

private:
    const Qwen4ExpWeights& weights_;
    Qwen4ExpConfig cfg_;
    std::uint32_t layer_idx_ = 0;
    std::string prefix_;
    bool has_body_ = false;
    Qwen4ExpNextnInputFormula formula_ = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm;

    // Cached head weights (F32).
    std::vector<float> enorm_;
    std::vector<float> hnorm_;
    std::vector<float> eh_proj_; // [d_model, 2 * d_model]
    std::vector<float> hc_head_norm_;
    std::vector<float> hc_head_down_; // [low_rank, hc * d_model]
    std::vector<float> hc_head_up_;   // [hc * d_model, low_rank]

    // Cached dense body weights (empty if !has_body_).
    std::vector<float> hc_attn_norm_;
    std::vector<float> hc_attn_down_;
    std::vector<float> hc_attn_up_;
    std::uint32_t hc_attn_down_out_ = 0;

    std::vector<float> hc_ffn_norm_;
    std::vector<float> hc_ffn_down_;
    std::vector<float> hc_ffn_up_;
    std::uint32_t hc_ffn_down_out_ = 0;

    std::vector<float> wq_, wk_, wv_, wo_;
    std::vector<float> q_norm_, k_norm_;

    std::vector<float> router_;
    std::vector<float> shexp_gate_inp_;
    std::vector<float> shexp_gate_, shexp_up_, shexp_down_;

    // Raw output.weight bytes + geometry for chunked dequant matvec.
    // Either owned_output_raw_ is populated or output_raw_ptr_ borrows external memory.
    std::vector<std::uint8_t> owned_output_raw_;
    const std::uint8_t* output_raw_ptr_ = nullptr;
    weights::GgmlType output_type_ = weights::GgmlType::F32;
    std::uint64_t output_row_bytes_ = 0;

    // Reusable scratch for routed expert loads/dequantization in forward_streams_cpu.
    // Eliminates per-expert mmap/munmap page-fault churn (8 * 19 MiB per blk.40 call).
    mutable std::vector<std::uint8_t> expert_raw_scratch_;
    mutable std::vector<float> expert_gate_scratch_;
    mutable std::vector<float> expert_up_scratch_;
    mutable std::vector<float> expert_down_scratch_;
};

// Independent, deliberately naive scalar FP64-accumulated CPU reference for one
// nextn MTP Head forward step, reading every tensor directly from `weights` with
// no BLAS and no cached weight copies. Used by unit tests and the live parity gate.
std::vector<float> reference_nextn_forward_logits(
    const Qwen4ExpWeights& weights,
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnState& state,
    Qwen4ExpNextnInputFormula formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
    std::vector<float>* out_streams = nullptr);

// Policy for adaptive speculative draft depth K (#240/#241).
// Defaults to K=2 (M=3) per the #240 budget gate, stepping down to K=1 or K=0
// when Expert Cache hit rate drops below 85% or rolling acceptance drops below 60%.
struct AdaptiveSpecConfig {
    std::uint32_t max_k = 2;
    double min_hit_rate_for_k2 = 0.85;
    double min_hit_rate_for_k1 = 0.70;
    double min_accept_for_k2 = 0.60;
    double min_accept_for_k1 = 0.40;
    std::uint32_t warmup_steps = 2;
    std::uint32_t probe_interval = 16;
    double ema_alpha = 0.25;
};

// Lightweight, zero-allocation adaptive draft-length controller.
class AdaptiveDraftController {
public:
    explicit AdaptiveDraftController(const AdaptiveSpecConfig& cfg = {});

    std::uint32_t current_k() const noexcept { return current_k_; }
    double rolling_acceptance() const noexcept { return rolling_accept_; }
    std::uint64_t total_steps() const noexcept { return total_steps_; }
    std::uint64_t total_drafted() const noexcept { return total_drafted_; }
    std::uint64_t total_accepted() const noexcept { return total_accepted_; }
    const AdaptiveSpecConfig& config() const noexcept { return cfg_; }

    void reset() noexcept;

    // Updates rolling acceptance and cache hit-rate policy, returning the draft
    // depth K to use on the next speculative step. Pass cache_hit_rate < 0.0 when
    // no cache delta is available for the step.
    std::uint32_t observe(std::uint32_t drafted,
                          std::uint32_t accepted,
                          double cache_hit_rate) noexcept;

private:
    AdaptiveSpecConfig cfg_;
    std::uint32_t current_k_ = 2;
    double rolling_accept_ = 1.0;
    bool has_accept_sample_ = false;
    std::uint64_t total_steps_ = 0;
    std::uint64_t draft_steps_ = 0;
    std::uint64_t total_drafted_ = 0;
    std::uint64_t total_accepted_ = 0;
    std::uint32_t steps_since_change_ = 0;
};

// Observable statistics for one speculative decode run (#241).
struct SpecDecodeStats {
    std::uint64_t steps = 0;
    std::uint64_t drafted = 0;
    std::uint64_t accepted = 0;
    std::uint64_t emitted = 0;
    std::uint64_t rollbacks = 0;
    std::uint32_t final_k = 0;

    double accept_rate() const noexcept {
        return drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0;
    }
    double tokens_per_step() const noexcept {
        return steps > 0 ? static_cast<double>(emitted) / static_cast<double>(steps) : 0.0;
    }
};

// Pure greedy speculative verify decision (temperature = 0).
// Given drafted tokens d[0..K-1] and target logits rows [K+1, vocab_size]
// where row i predicts the token following batch[i] (batch = [y0, d_0..d_{K-1}]):
//   returns emitted = [d_0..d_{accepted-1}, bonus] and sets `accepted`.
struct GreedyVerifyOutcome {
    std::uint32_t accepted = 0;
    std::int32_t bonus_token = 0;
    std::vector<std::int32_t> emitted;
};

GreedyVerifyOutcome verify_greedy_speculative_logits(
    std::span<const std::int32_t> drafted,
    std::span<const float> batch_logits,
    std::uint32_t vocab_size);

} // namespace m1infer::core
