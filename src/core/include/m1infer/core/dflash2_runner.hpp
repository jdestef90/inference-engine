#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/dflash2_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::core {

// Configuration for DFlash 2 parallel block-diffusion draft models (Ticket #323, Spec #315).
// Matches the metadata keys written by scripts/convert_dflash2_pack.py.
struct DFlash2Config {
    std::uint32_t block_size = 8;        // 1 anchor + up to K = block_size - 1 draft proposals
    std::uint32_t mask_token_id = 248077;
    std::vector<std::uint32_t> target_layer_ids = {1, 6, 11, 16, 22, 27, 32, 37};
    std::uint32_t conv_kernel_size = 2;  // Two-tap grouped dynamic causal conv
    std::uint32_t conv_groups = 1;       // Number of channel groups sharing conv weights (divides d_model)
    std::uint32_t conv_group_size = 0;   // Optional group width from `dflash.conv_group_size` (0 = unset)
    std::uint32_t selector_top_k = 16;   // Unary top-k candidates per draft slot
    std::uint32_t selector_rank = 256;   // Rank of pairwise transition codebooks A, B, H
    std::uint32_t n_layers = 6;
    std::uint32_t d_model = 2048;
    std::uint32_t n_q_heads = 16;
    std::uint32_t n_kv_heads = 2;
    std::uint32_t head_dim = 128;
    std::uint32_t d_ff = 6144;
    std::uint32_t vocab_size = 248320;
    std::uint32_t swa_window = 512;      // Bounded SWA KV ring capacity (256..512 recommended)
    std::vector<bool> sliding_window_pattern; // Per-layer SWA enable flags (empty = uniform SWA)
    bool is_causal = true;               // True for causal draft attn (Qwen4); false for block-bidirectional (Qwen3.6)
    float rms_norm_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    float embedding_scale = 0.0f;        // Optional input embedding scale (Gemma-4: sqrt(d_model); 0 = unscaled)
    float final_logit_softcapping = 0.0f;// Optional final logit softcap (Gemma-4: 30.0; 0 = disabled)
    std::string quantization = "q8_0";

    std::uint32_t max_draft_tokens() const noexcept {
        return block_size > 0 ? (block_size - 1u) : 0u;
    }
    std::size_t num_taps() const noexcept { return target_layer_ids.size(); }
    std::uint32_t q_dim() const noexcept { return n_q_heads * head_dim; }
    std::uint32_t kv_dim() const noexcept { return n_kv_heads * head_dim; }

    // Parses DFlash 2 metadata from a .m1pack produced by scripts/convert_dflash2_pack.py.
    static DFlash2Config from_weight_pack(const weights::WeightPack& pack);
};

// Canonical architecture check for DFlash 2 weight packs / GGUF checkpoints.
inline bool is_dflash2_architecture(std::string_view arch) noexcept {
    return arch == "dflash" || arch == "dflash2";
}

inline bool is_dflash2_weight_pack(const weights::WeightPack& pack) noexcept {
    return is_dflash2_architecture(pack.architecture());
}

// 32-byte aligned dense tensor byte total matching WeightPack / DFlash2 companion budgeting.
inline std::uint64_t dflash2_aligned_weights_bytes(const weights::WeightPack& pack) noexcept {
    std::uint64_t total = 0;
    for (const auto& t : pack.dense_tensors()) {
        total = ((total + 31ULL) / 32ULL) * 32ULL + t.byte_size;
    }
    return total;
}

// Per-layer attention window resolved against `cfg.sliding_window_pattern`.
struct DFlash2LayerAttnWindow {
    std::uint32_t kv_len = 0;
    std::uint32_t ring_start = 0;
    bool is_swa = true;
};

inline DFlash2LayerAttnWindow compute_dflash2_layer_attn_window(
    const DFlash2Config& cfg,
    std::uint32_t layer_idx,
    std::uint32_t ring_capacity,
    std::uint32_t avail_len,
    std::uint32_t avail_ring_start) noexcept {
    const bool layer_is_swa =
        cfg.sliding_window_pattern.empty() ||
        (layer_idx < cfg.sliding_window_pattern.size()
             ? cfg.sliding_window_pattern[layer_idx]
             : true);
    const std::uint32_t capped = std::min(ring_capacity, avail_len);
    const std::uint32_t layer_kv_len =
        layer_is_swa ? std::min(cfg.swa_window, capped) : capped;
    const std::uint32_t drop = capped - layer_kv_len;
    const std::uint32_t layer_ring_start =
        (drop > 0u && ring_capacity > 0u)
            ? ((avail_ring_start + drop) % ring_capacity)
            : avail_ring_start;
    return {layer_kv_len, layer_ring_start, layer_is_swa};
}

// Borrowed raw buffer views from the target model pool (zero duplicate VRAM).
struct SharedTargetViews {
    const void* token_embd_buf = nullptr;
    std::size_t token_embd_offset = 0;
    metal::QuantType token_embd_type = metal::QuantType::Q8_0;

    const void* output_buf = nullptr;
    std::size_t output_offset = 0;
    metal::QuantType output_type = metal::QuantType::Q8_0;

    std::uint32_t vocab_size = 0;
    std::uint32_t d_model = 0;

    bool valid() const noexcept {
        return token_embd_buf != nullptr && output_buf != nullptr &&
               vocab_size > 0 && d_model > 0;
    }
};

struct DFlash2DraftResult {
    std::vector<std::int32_t> tokens;                // K drafted token IDs (positions anchor_pos+1 .. anchor_pos+K)
    std::vector<float> unary_top_logits;             // Selected candidate unary logit per slot
    std::vector<std::vector<TokenProb>> slot_probs;  // Non-empty in sampled (temp > 0) mode: q_s(x) per slot
    double draft_gpu_ms = 0.0;                       // Single-CB GPU time for the draft pass
    double selector_cpu_ms = 0.0;                    // CPU time for 16x16 rank-R transition scoring + walk
};

struct DFlash2RunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t swa_window_override = 0;     // If > 0, overrides cfg.swa_window
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
};

// Bounded circular SWA KV ring buffer geometry & wrap-around index tracking.
// Pure bookkeeping helper so both DFlash2Runner and unit tests share exact math.
struct SwaKvRing {
    std::uint32_t capacity = 512;
    std::uint32_t write_pos = 0; // Next physical slot to write [0, capacity)
    std::uint32_t len = 0;       // Valid tokens currently held [0, capacity]

    void reset() noexcept {
        write_pos = 0;
        len = 0;
    }

    // Physical slot for the oldest valid token currently in the ring.
    std::uint32_t ring_start() const noexcept {
        if (capacity == 0 || len < capacity) return 0u;
        return write_pos;
    }

    // Maps a logical index [0, len) (0 = oldest valid token) to physical slot [0, capacity).
    std::uint32_t physical_slot(std::uint32_t logical_idx) const noexcept {
        return (ring_start() + logical_idx) % capacity;
    }

    // Advances the ring after appending `n_tokens` rows starting at current `write_pos`.
    // Returns the write_pos used for that append.
    std::uint32_t advance(std::uint32_t n_tokens) noexcept {
        const std::uint32_t start = write_pos;
        if (capacity == 0) return 0u;
        write_pos = (write_pos + n_tokens) % capacity;
        const std::uint64_t new_len = static_cast<std::uint64_t>(len) + n_tokens;
        len = static_cast<std::uint32_t>(new_len > capacity ? capacity : new_len);
        return start;
    }

    // Total FP16 bytes for K+V across `n_layers` layers.
    static std::size_t total_kv_bytes(std::uint32_t n_layers,
                                      std::uint32_t capacity,
                                      std::uint32_t n_kv_heads,
                                      std::uint32_t head_dim) noexcept {
        return static_cast<std::size_t>(n_layers) * 2u *
               static_cast<std::size_t>(capacity) *
               static_cast<std::size_t>(n_kv_heads) *
               static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
    }
};

// Dynamic two-tap causal conv weights (per sublayer hook: pre/post attn, pre/post mlp).
struct DFlash2ConvWeights {
    std::vector<float> base_kernel; // [conv_groups * 2]
    std::vector<float> mod_proj;    // [conv_groups * 2, d_model]
};

struct DFlash2SyntheticLayerWeights {
    std::vector<float> attn_norm;  // [d_model]
    std::vector<float> ffn_norm;   // [d_model]
    std::vector<float> q_norm;     // [head_dim] (optional)
    std::vector<float> k_norm;     // [head_dim] (optional)

    std::vector<float> attn_q;     // [q_dim, d_model]
    std::vector<float> attn_k;     // [kv_dim, d_model]
    std::vector<float> attn_v;     // [kv_dim, d_model]
    std::vector<float> attn_o;     // [d_model, q_dim]

    std::vector<float> ffn_gate;   // [d_ff, d_model]
    std::vector<float> ffn_up;     // [d_ff, d_model]
    std::vector<float> ffn_down;   // [d_model, d_ff]

    DFlash2ConvWeights pre_attn_conv;
    DFlash2ConvWeights post_attn_conv;
    DFlash2ConvWeights pre_mlp_conv;
    DFlash2ConvWeights post_mlp_conv;
};

// Offline synthetic weights container for unit tests (zero HF checkpoint download).
struct DFlash2SyntheticWeights {
    std::vector<float> fc_weight;  // [d_model, num_taps * d_model]
    std::vector<float> fc_norm;    // [d_model]
    std::vector<float> final_norm; // [d_model]
    std::vector<DFlash2SyntheticLayerWeights> layers;

    // Low-rank pairwise selector codebooks (optional; if empty, greedy unary top-1).
    std::vector<float> selector_a; // [vocab_size, selector_rank]
    std::vector<float> selector_b; // [vocab_size, selector_rank]
    std::vector<float> selector_h; // [d_model, selector_rank] (optional context gate)

    // When true, dense attn/MLP projections are quantized to Q4_0 / Q8_0 on load.
    bool quantize_q4_0 = false;
};

// ---------------------------------------------------------------------------
// Independent CPU reference helpers (used by unit tests & selector walk)
// ---------------------------------------------------------------------------

// Concatenates `taps` ([num_taps, M, d_model]) into [M, num_taps * d_model],
// applies `fc_weight` ([d_model, num_taps * d_model]), and applies RMSNorm
// with `fc_norm` ([d_model]). Returns [M, d_model] FP32.
std::vector<float> dflash2_fc_and_norm_cpu(
    std::span<const float> taps,
    std::span<const float> fc_weight,
    std::span<const float> fc_norm,
    std::uint32_t num_taps,
    std::uint32_t M,
    std::uint32_t d_model,
    float eps);

// Two-tap grouped dynamic causal convolution (conv_kernel_size = 2).
// x: [M, dim], base_w: [groups, 2], mod_delta: [M, groups, 2].
// Returns [M, dim] FP32.
std::vector<float> dflash2_dynamic_causal_conv2_cpu(
    std::span<const float> x,
    std::span<const float> base_w,
    std::span<const float> mod_delta,
    std::uint32_t M,
    std::uint32_t dim,
    std::uint32_t groups);

// Low-rank pairwise path selector:
// Given per-slot unary top-k candidates (`candidates[slot * top_k + i]`),
// computes bilinear transition score between predecessor token `prev_id` and
// candidate token `cand_id` modulated by optional context gate `ctx_gate`
// (length `rank`, or empty for uniform 1.0 gate):
//   score(prev -> cand) = cand.logit + sum_{r=0}^{R-1} A[prev, r] * gate[r] * B[cand, r]
// Performs a sequential greedy walk over slots [0, K).
struct DFlash2SelectorResult {
    std::vector<std::int32_t> tokens;
    std::vector<float> unary_logits;
    std::vector<float> transition_scores;
};

DFlash2SelectorResult dflash2_select_path_cpu(
    std::int32_t anchor_token,
    std::span<const metal::TopKCandidate> candidates,
    std::uint32_t K,
    std::uint32_t top_k,
    std::uint32_t rank,
    std::span<const float> selector_a, // [vocab_size, rank] (or empty)
    std::span<const float> selector_b, // [vocab_size, rank] (or empty)
    std::span<const float> ctx_gates,  // [K, rank] (or empty)
    std::uint32_t vocab_size);

// ---------------------------------------------------------------------------
// DFlash2Runner
// ---------------------------------------------------------------------------

class DFlash2Runner {
public:
    // Load from a .m1pack produced by scripts/convert_dflash2_pack.py.
    DFlash2Runner(const weights::WeightPack& pack,
                  const SharedTargetViews& target_views,
                  MemoryLedger* ledger,
                  const DFlash2RunnerOptions& opts = {});

    // Construct from offline synthetic weights (unit tests / microbenchmarks).
    DFlash2Runner(const DFlash2Config& cfg,
                  const DFlash2SyntheticWeights& weights,
                  const SharedTargetViews& target_views,
                  MemoryLedger* ledger,
                  const DFlash2RunnerOptions& opts = {});

    ~DFlash2Runner();

    DFlash2Runner(const DFlash2Runner&) = delete;
    DFlash2Runner& operator=(const DFlash2Runner&) = delete;

    const DFlash2Config& config() const noexcept { return cfg_; }
    const SharedTargetViews& target_views() const noexcept { return target_views_; }
    void set_selector_top_k(std::uint32_t k) {
        if (k == 0u || k > max_selector_top_k_) {
            throw std::invalid_argument(
                "DFlash2Runner::set_selector_top_k: k must be in [1, " +
                std::to_string(max_selector_top_k_) + "]");
        }
        cfg_.selector_top_k = k;
    }
    std::uint64_t memory_bytes() const noexcept {
        return weights_reserved_ + selector_reserved_ + kv_reserved_ + scratch_reserved_;
    }
    std::uint64_t weights_bytes() const noexcept {
        return weights_reserved_ + selector_reserved_;
    }
    std::uint64_t kv_ring_bytes() const noexcept { return kv_reserved_; }
    std::uint64_t scratch_bytes() const noexcept { return scratch_reserved_; }
    std::uint32_t kv_ring_len() const noexcept { return kv_ring_.len; }
    std::uint32_t kv_ring_write_pos() const noexcept { return kv_ring_.write_pos; }

    // Clears the SWA KV ring buffer state.
    void reset() noexcept;

    // Executes one parallel block-diffusion draft pass (single Metal CB)
    // followed by the CPU low-rank pairwise path selector.
    // Returns `draft_k` drafted token IDs (1 <= draft_k <= cfg.max_draft_tokens()).
    DFlash2DraftResult draft_block(std::int32_t anchor_token,
                                   const HiddenStateTap& target_taps,
                                   std::uint32_t anchor_pos,
                                   std::uint32_t draft_k);

    // Overload allowing caller to restrict ingestion to the first `tap_tokens` accepted rows
    // (<= target_taps.captured_tokens()) so rejected draft tokens never pollute the SWA ring.
    // When `sampling != nullptr && sampling->temperature > 0 && rng != nullptr`, samples each
    // slot from the pairwise-adjusted draft distribution and populates `out.slot_probs`.
    DFlash2DraftResult draft_block(std::int32_t anchor_token,
                                   const HiddenStateTap& target_taps,
                                   std::uint32_t tap_tokens,
                                   std::uint32_t anchor_pos,
                                   std::uint32_t draft_k,
                                   const SamplingParams* sampling = nullptr,
                                   std::mt19937_64* rng = nullptr,
                                   std::span<const std::int32_t> recent_tokens = {});

    // Overload accepting raw FP16 target taps laid out as [num_taps, tap_tokens, d_model].
    DFlash2DraftResult draft_block(std::int32_t anchor_token,
                                   std::span<const std::uint16_t> target_taps_f16,
                                   std::uint32_t tap_tokens,
                                   std::uint32_t anchor_pos,
                                   std::uint32_t draft_k);

    // Prefill-only fast path for HF DFlash 2 checkpoints: projects target hidden-state taps
    // and writes K/V into the bounded SWA ring without running draft layers, lm_head, or top-k.
    // Falls back to no-op on synthetic/legacy packs that do not use target-hidden K/V injection.
    void ingest_context(const HiddenStateTap& target_taps,
                        std::uint32_t tap_tokens,
                        std::uint32_t start_pos);

private:
    struct TensorRef {
        void* buf = nullptr;
        std::size_t offset = 0;
        metal::QuantType qtype = metal::QuantType::F16;
        bool is_q4_0 = false;
    };

    struct ConvRefs {
        TensorRef base_w;   // [conv_groups, 2] or HF [2_sites, 2_taps, d_model] F16
        TensorRef mod_proj; // [conv_groups * 2, d_model] or HF [4 * n_groups, d_model] F16
        bool base_per_channel = false;
        std::uint32_t site = 0;    // 0 = pre, 1 = post (when base_per_channel is true)
        std::uint32_t mod_out = 0; // actual output width of mod_proj
        std::uint32_t groups = 0;  // actual number of conv groups
    };

    struct LayerRefs {
        TensorRef attn_norm;
        TensorRef ffn_norm;
        TensorRef q_norm;
        TensorRef k_norm;
        TensorRef attn_q;
        TensorRef attn_k;
        TensorRef attn_v;
        TensorRef attn_o;
        TensorRef ffn_gate;
        TensorRef ffn_up;
        TensorRef ffn_down;
        ConvRefs pre_attn_conv;
        ConvRefs post_attn_conv;
        ConvRefs pre_mlp_conv;
        ConvRefs post_mlp_conv;
        std::size_t k_ring_offset = 0;
        std::size_t v_ring_offset = 0;
    };

    void init_runtime(const DFlash2RunnerOptions& opts);
    void allocate_kv_and_scratch();
    void release_resources() noexcept;
    void encode_proj(void* enc, const TensorRef& w, const void* x_buf, std::size_t x_off,
                     void* y_buf, std::size_t y_off,
                     std::uint32_t M, std::uint32_t N, std::uint32_t K,
                     bool x_is_f16 = true, bool y_is_f16 = true);
    void encode_conv2(void* enc, const ConvRefs& conv, const void* x_buf, std::size_t x_off,
                      void* y_buf, std::size_t y_off, std::uint32_t M);
    DFlash2DraftResult draft_block_impl(std::int32_t anchor_token,
                                        const void* taps_buf,
                                        std::size_t taps_offset,
                                        std::uint32_t tap_tokens,
                                        std::uint32_t tap_stride_tokens,
                                        std::uint32_t anchor_pos,
                                        std::uint32_t draft_k,
                                        const SamplingParams* sampling = nullptr,
                                        std::mt19937_64* rng = nullptr,
                                        std::span<const std::int32_t> recent_tokens = {});

    DFlash2Config cfg_;
    SharedTargetViews target_views_;
    MemoryLedger* ledger_ = nullptr;

    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_runtime_;
    metal::ShaderRuntime* runtime_ = nullptr;
    std::unique_ptr<metal::DenseKernels> dense_;
    std::unique_ptr<metal::DFlash2Kernels> df_kernels_;

    metal::ZeroCopyBuffer weights_buf_;
    metal::ZeroCopyBuffer kv_ring_buf_;
    metal::ZeroCopyBuffer scratch_buf_;

    std::uint64_t weights_reserved_ = 0;
    std::uint64_t selector_reserved_ = 0;
    std::uint64_t kv_reserved_ = 0;
    std::uint64_t scratch_reserved_ = 0;

    SwaKvRing kv_ring_;

    // Weight bindings inside weights_buf_.
    TensorRef fc_weight_;
    TensorRef fc_norm_;
    TensorRef final_norm_;
    std::vector<LayerRefs> layers_;

    // CPU-side low-rank selector codebooks stored in FP16 (halves RAM vs FP32; ~255 MiB saved at vocab=248k).
    std::vector<std::uint16_t> selector_a_; // [vocab_size, selector_rank] F16
    std::vector<std::uint16_t> selector_b_; // [vocab_size, selector_rank] F16
    std::vector<std::uint16_t> selector_h_; // [d_model, selector_rank] F16

    std::uint32_t max_conv_mod_out_ = 0; // Max mod_proj output width across loaded layers
    std::uint32_t max_selector_top_k_ = 0; // Capacity allocated for off_topk_cand_
    // Scratch offsets inside scratch_buf_.
    std::size_t off_tokens_ = 0;      // [M] uint32
    std::size_t off_taps_stage_ = 0;  // [num_taps * M * d_model] F16 (used by span overload)
    std::size_t off_taps_concat_ = 0; // [M * num_taps * d_model] F16
    std::size_t off_fc_out_ = 0;      // [M * d_model] F16
    std::size_t off_x_ = 0;           // [M * d_model] F16
    std::size_t off_norm_ = 0;        // [M * d_model] F16
    std::size_t off_conv_mod_ = 0;    // [M * conv_groups * 2] F16
    std::size_t off_conv_out_ = 0;    // [M * d_model] F16
    std::size_t off_q_ = 0;           // [M * q_dim] F16
    std::size_t off_k_ = 0;           // [M * kv_dim] F16
    std::size_t off_v_ = 0;           // [M * kv_dim] F16
    std::size_t off_attn_ = 0;        // [M * q_dim] F16
    std::size_t off_proj_ = 0;        // [M * d_model] F16
    std::size_t off_gate_ = 0;        // [M * d_ff] F16
    std::size_t off_up_ = 0;          // [M * d_ff] F16
    std::size_t off_mlp_act_ = 0;     // [M * d_ff] F16
    std::size_t off_logits_ = 0;      // [K * vocab_size] F32
    std::size_t off_topk_cand_ = 0;   // [K * selector_top_k] TopKCandidate
    std::size_t off_topk_scratch_ = 0;// topk_scratch_bytes(vocab_size, selector_top_k)
};

} // namespace m1infer::core
