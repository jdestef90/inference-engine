#pragma once

#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/spec_policy.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

// GPU-chained external gemma4-assistant MTP speculative decoding for
// Gemma-4-12b (ADR-0003/0004, ticket #27). The assistant has no K/V
// projections: every assistant layer cross-attends to the target model's
// shared KV (SWA layers read the target's last SWA layer; the global layer
// reads the target's last global layer), all draft steps use one constant
// RoPE position, and the draft writes no KV of its own — so rollback is a
// pure in-place truncation of the target's active KV Page tail.

// Hard maximum draft length per round (ADR-0004: K <= 4).
inline constexpr std::uint32_t kGemma4MtpMaxDraftSteps = 4;

// Tuned steady-state cap for the adaptive controller. The k-sweep on
// Gemma-4-12b + gemma4-assistant shows acceptance falls from 0.80 at k=3 to
// 0.66 at k=4, so the fourth draft row costs a full verify row without
// paying for itself (k=3 3.84 tok/s, adaptive-to-4 3.69, k=4 3.48).
inline constexpr std::uint32_t kGemma4MtpTunedDraftCap = 3;

// Pinned-weight budget for the RAM-Resident pair: Gemma-4-12b (~8.0 GiB
// pinned) + gemma4-assistant (444 MiB) = 8.45 GiB total.
inline constexpr std::uint64_t kGemma4MtpPinnedBudgetBytes = 9073118412ULL; // 8.45 GiB

// Page-aligned pinned bytes for a target+draft weight pair.
std::uint64_t gemma4_mtp_pinned_bytes(std::uint64_t target_weight_bytes,
                                      std::uint64_t draft_weight_bytes);

// True when the page-aligned pair fits inside `budget_bytes`.
bool gemma4_mtp_within_pinned_budget(std::uint64_t target_weight_bytes,
                                     std::uint64_t draft_weight_bytes,
                                     std::uint64_t budget_bytes = kGemma4MtpPinnedBudgetBytes);

// Last SWA / last global target layer indices (shared-KV sources), or
// UINT32_MAX when the target has no layer of that type.
std::uint32_t gemma4_last_swa_layer(const Gemma4Config& target_cfg);
std::uint32_t gemma4_last_global_layer(const Gemma4Config& target_cfg);

// gemma4-assistant configuration: 4 layers in a 3 SWA + 1 global pattern,
// hidden width 1024, backbone (target hidden) width from
// `embedding_length_out` (3840 for Gemma-4-12b).
struct Gemma4AssistantConfig {
    std::uint32_t n_layers = 4;
    std::uint32_t d_model = 1024;
    std::uint32_t backbone_dim = 3840;
    std::uint32_t d_ff = 8192;
    std::uint32_t n_q_heads = 16;
    std::vector<std::uint32_t> n_kv_heads_per_layer;
    std::vector<bool> sliding_window_pattern;
    std::uint32_t key_length = 512;
    std::uint32_t key_length_swa = 256;
    std::uint32_t value_length = 512;
    std::uint32_t value_length_swa = 256;
    std::uint32_t sliding_window = 1024;
    std::uint32_t rope_dim = 512;
    std::uint32_t rope_dim_swa = 256;
    std::uint32_t global_rope_rot_dim = 512;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_norm_eps = 1e-6f;
    std::uint32_t shared_kv_layers = 4;
    std::uint32_t nextn_predict_layers = 4;
    std::uint32_t vocab_size = 262144;
    std::uint32_t context_length = 262144;
    float final_logit_softcapping = 0.0f;

    static Gemma4AssistantConfig from_weight_source(const weights::WeightSource& source);
    static Gemma4AssistantConfig from_gguf(const weights::GgufFile& gguf);

    bool is_swa(std::uint32_t layer) const {
        if (layer < sliding_window_pattern.size()) {
            return sliding_window_pattern[layer];
        }
        return layer + 1 < n_layers; // 3 SWA + 1 global fallback
    }
    std::uint32_t n_kv_heads(std::uint32_t layer) const {
        if (layer < n_kv_heads_per_layer.size() && n_kv_heads_per_layer[layer] > 0) {
            return n_kv_heads_per_layer[layer];
        }
        return is_swa(layer) ? 8u : 1u;
    }
    std::uint32_t head_dim(std::uint32_t layer) const {
        return is_swa(layer) ? key_length_swa : key_length;
    }
    std::uint32_t window_size(std::uint32_t layer) const {
        return is_swa(layer) ? sliding_window : 0u;
    }
    std::uint32_t rope_rot_dim(std::uint32_t layer) const {
        if (is_swa(layer)) return rope_dim_swa;
        return global_rope_rot_dim > 0 ? global_rope_rot_dim : rope_dim;
    }
    std::uint32_t rope_freq_dim(std::uint32_t layer) const {
        return is_swa(layer) ? rope_dim_swa : rope_dim;
    }
    float rope_base(std::uint32_t layer) const {
        return is_swa(layer) ? rope_freq_base_swa : rope_freq_base;
    }

    // Target layer whose KV this assistant layer cross-attends to.
    std::uint32_t shared_kv_source_layer(std::uint32_t layer,
                                         const Gemma4Config& target_cfg) const {
        return is_swa(layer) ? gemma4_last_swa_layer(target_cfg)
                             : gemma4_last_global_layer(target_cfg);
    }
};

// Page-aligned activation scratch reserved in MemoryLedger::Scratch by
// Gemma4AssistantRunner for the given assistant config. Single source of truth
// used both by pre-Expert-Cache ledger reservation and by the runner itself.
// Note: gemma4-assistant has no K/V projections (it cross-attends to the
// target's shared KV pages), so its own KV page reservation is always 0.
std::uint64_t gemma4_assistant_scratch_bytes(const Gemma4AssistantConfig& cfg);

// Outcome of an in-place KV tail rollback.
struct Gemma4KvTailRollback {
    std::uint32_t old_len = 0;
    std::uint32_t new_len = 0;
    std::uint32_t tokens_rolled_back = 0;
    std::uint32_t first_page = 0;
    std::uint32_t last_page = 0;
};

// Zeroes KV rows [new_len, current_seq_len) of every layer in place (across
// KV Page boundaries) and truncates `state.current_seq_len` to `new_len`.
// `k_bases`/`v_bases` are per-layer CPU pool bases in layer order and must
// use the target config's uniform padded page stride. Throws
// std::invalid_argument when new_len is past the current length.
Gemma4KvTailRollback rollback_gemma4_kv_tail_bases(const Gemma4Config& cfg,
                                                    ActivePrefixState& state,
                                                    std::uint32_t new_len,
                                                    std::span<void* const> k_bases,
                                                    std::span<void* const> v_bases);

struct Gemma4AssistantRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
};
// GPU-chained gemma4-assistant draft runner (ticket #27). One draft_chain()
// call encodes up to K draft steps in a single Metal command buffer: each
// step's top-1 token is extracted on-GPU into the next step's embedding
// lookup and its post-projection hidden feeds the next step, with zero CPU
// round-trips between steps. The draft writes no KV; attention reads the
// target state's shared source layers at a constant RoPE position.
class Gemma4AssistantRunner {
public:
    Gemma4AssistantRunner(const weights::WeightSource& draft_source,
                          const RamResidentModelPool& draft_pool,
                          const TensorSlice& target_embedding,
                          const Gemma4Config& target_cfg,
                          const Gemma4AssistantRunnerOptions& opts = {},
                          MemoryLedger* ledger = nullptr);
    ~Gemma4AssistantRunner();

    Gemma4AssistantRunner(const Gemma4AssistantRunner&) = delete;
    Gemma4AssistantRunner& operator=(const Gemma4AssistantRunner&) = delete;

    const Gemma4AssistantConfig& config() const { return cfg_; }
    std::uint32_t backbone_dim() const { return cfg_.backbone_dim; }
    std::uint64_t chain_command_buffers() const { return chain_buffers_; }
    std::uint64_t chain_steps_executed() const { return chain_steps_; }
    std::uint64_t chain_cpu_waits() const { return chain_waits_; }

    // Runs `steps` chained draft predictions. `first_token` is the last
    // sampled token (its natural target position is `draft_pos`==kv_len);
    // `first_h_f16` is the target h_nextn row for position kv_len-1.
    // Returns the `steps` drafted tokens (predictions for positions
    // kv_len+1 .. kv_len+steps).
    std::vector<std::int32_t> draft_chain(std::int32_t first_token,
                                          std::span<const std::uint16_t> first_h_f16,
                                          std::uint32_t draft_pos,
                                          std::uint32_t kv_len,
                                          const ActivePrefixState& target_state,
                                          std::uint32_t steps);

private:
    struct Layer {
        TensorSlice attn_norm;
        TensorSlice post_attention_norm;
        TensorSlice ffn_norm;
        TensorSlice ffn_post_norm;
        TensorSlice attn_q;
        TensorSlice attn_q_norm;
        TensorSlice attn_output;
        TensorSlice ffn_gate;
        TensorSlice ffn_up;
        TensorSlice ffn_down;
        float layer_output_scale = 1.0f;
        bool has_layer_output_scale = false;
    };

    Gemma4AssistantConfig cfg_;
    Gemma4Config target_cfg_;
    TensorSlice target_embedding_;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;

    std::vector<Layer> layers_;
    TensorSlice pre_proj_;
    TensorSlice post_proj_;
    TensorSlice output_norm_;
    // Global-layer proportional RoPE factors (rope_freqs.weight), if present.
    TensorSlice rope_freqs_;
    TensorSlice lm_head_; // draft token_embd (no separate output.weight)

    MemoryLedger* ledger_ = nullptr;
    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    std::size_t off_xh_ = 0;
    std::size_t off_hidden_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_zero_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_ffn_gate_ = 0;
    std::size_t off_ffn_up_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_topk_scratch_ = 0;
    std::size_t off_topk_out_ = 0;
    std::size_t off_token_ids_ = 0;

    std::uint64_t chain_buffers_ = 0;
    std::uint64_t chain_steps_ = 0;
    std::uint64_t chain_waits_ = 0;
};

struct Gemma4MtpRoundResult {
    std::vector<std::int32_t> emitted; // accepted drafts + corrected/bonus token
    std::uint32_t accepted_drafts = 0;
    std::uint32_t offered_drafts = 0;
    bool bonus_token = false; // all drafts accepted; last emitted is the bonus
    std::uint32_t rolled_back = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
};

// Speculative driver: owns the (last_token, pending_h, seq_len) pairing
// invariant between rounds. seq_len L is the target KV length; last_token
// is the newest sampled token not yet fed to the target; pending_h is the
// target h_nextn row at position L-1.
class Gemma4MtpSpeculator {
public:
    using VerifyFn = std::function<Gemma4VerifyResult(std::span<const std::int32_t>,
                                                      ActivePrefixState&,
                                                      std::uint32_t)>;
    using RollbackFn = std::function<void(ActivePrefixState&, std::uint32_t)>;

    Gemma4MtpSpeculator(Gemma4Runner& target,
                        Gemma4AssistantRunner& draft,
                        RollbackFn rollback_fn,
                        const AdaptiveSpecConfig& k_cfg =
                            AdaptiveSpecConfig::gemma4_mtp_default(kGemma4MtpTunedDraftCap,
                                                                   kGemma4MtpMaxDraftSteps));

    // Shared verify-seam constructor used by both RAM-Resident Gemma4Runner and
    // Expert-Streamed Gemma4MoeRunner targets.
    Gemma4MtpSpeculator(VerifyFn verify_fn,
                        Gemma4AssistantRunner& draft,
                        RollbackFn rollback_fn,
                        const AdaptiveSpecConfig& k_cfg =
                            AdaptiveSpecConfig::gemma4_mtp_default(kGemma4MtpTunedDraftCap,
                                                                   kGemma4MtpMaxDraftSteps));

    void reset(std::int32_t last_token,
               std::uint32_t seq_len,
               std::span<const std::uint16_t> pending_h_f16);

    // One round: GPU draft chain (adaptive K<=4) + single batched verify +
    // in-place rollback of rejected tail KV. Emits at most `emit_limit`.
    Gemma4MtpRoundResult step(ActivePrefixState& state, std::uint32_t emit_limit);

    const SpecDecodeStats& stats() const { return stats_; }
    void set_expert_cache_hit_rates(double hit_rate,
                                    double baseline_hit_rate = -1.0) noexcept {
        stats_.expert_cache_hit_rate = hit_rate;
        stats_.baseline_expert_cache_hit_rate = baseline_hit_rate;
    }
    std::uint32_t current_k() const { return adaptive_.current_k(); }
    // Diagnostic override: pin the draft length (0 restores the adaptive
    // controller). Used by the k-sweep harness; does not change emitted tokens.
    void set_fixed_k(std::uint32_t k) { fixed_k_ = k; }
    std::uint32_t seq_len() const { return seq_len_; }
    std::int32_t last_token() const { return last_token_; }

private:
    VerifyFn verify_fn_;
    Gemma4AssistantRunner& draft_;
    RollbackFn rollback_fn_;
    AdaptiveDraftController adaptive_;
    SpecDecodeStats stats_{};
    std::int32_t last_token_ = 0;
    std::uint32_t seq_len_ = 0;
    std::vector<std::uint16_t> pending_h_;
    std::uint32_t fixed_k_ = 0;
    bool started_ = false;
};

// Owned-buffer variant for standalone states (Gemma4Runner::create_prefix_state).
Gemma4KvTailRollback rollback_gemma4_kv_tail(const Gemma4Config& cfg,
                                              ActivePrefixState& state,
                                              std::uint32_t new_len);

} // namespace m1infer::core
