#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/ane_bundle.hpp>
#include <m1infer/core/ane_prefill.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

class Qwen35AneExecutor;

struct Qwen35Config {
    std::uint32_t n_layers = 32;
    std::uint32_t d_model = 2560;
    std::uint32_t d_ff = 9216;
    std::uint32_t n_q_heads = 16;
    std::uint32_t n_kv_heads = 4;
    std::uint32_t d_head = 256;
    std::uint32_t full_attention_interval = 4;
    float rms_norm_eps = 1e-6f;
    float rope_freq_base = 10000000.0f;
    std::uint32_t rope_rot_dim = 64;

    // GatedDeltaNet SSM parameters
    std::uint32_t ssm_conv_kernel = 4;
    std::uint32_t ssm_state_size = 128;
    std::uint32_t ssm_group_count = 16;
    std::uint32_t ssm_time_step_rank = 32;

    std::uint32_t vocab_size = 248320;
    std::uint32_t context_length = 262144;
    std::int32_t eos_token_id = 248046;

    // qwen35moe (Expert-Streamed) fields; n_layers counts ACTIVE layers
    // (blk.40 nextn/MTP layers are excluded when nextn_predict_layers > 0).
    std::string architecture = "qwen35";
    bool is_moe = false;
    // Qwen3-Next pre-repeats GDN Q/K to n_v_heads; see GatedDeltaNetConfig.
    bool gdn_kv_head_repeat_interleave = false;
    // Qwen3-Next fuses GDN beta/alpha into one group-interleaved `ssm_ba`
    // projection; qwen35 keeps separate `ssm_alpha`/`ssm_beta` tensors.
    bool uses_fused_ssm_ba = false;
    std::uint32_t n_experts = 0;
    std::uint32_t top_k_experts = 8;
    std::uint32_t expert_ff = 0;
    std::uint32_t shared_ff = 0;
    std::uint32_t nextn_predict_layers = 0;

    static Qwen35Config from_gguf(const weights::GgufFile& gguf);
    static Qwen35Config from_weight_pack(const weights::WeightPack& pack);

    bool is_full_attention(std::uint32_t layer_idx) const {
        return full_attention_interval > 0 && ((layer_idx + 1) % full_attention_interval) == 0;
    }

    metal::GatedDeltaNetConfig ssm_config() const {
        metal::GatedDeltaNetConfig c;
        c.n_k_heads = ssm_group_count;
        c.n_v_heads = ssm_time_step_rank;
        c.d_head = ssm_state_size;
        c.conv_kernel = ssm_conv_kernel;
        c.norm_eps = rms_norm_eps;
        // llama.cpp L2-normalizes GDN Q/K with f_norm_rms_eps
        // (src/models/models.h build_gdn_l2_norm, called from qwen35.cpp), so
        // the kernel's generic 1e-12 default is the wrong epsilon here (#128).
        c.l2_eps = rms_norm_eps;
        c.ssm_a_is_log = false;
        // Qwen3-Next pre-repeats Q/K before the GDN op (notes 02 §2b).
        c.kv_head_repeat_interleave = gdn_kv_head_repeat_interleave;
        return c;
    }

    metal::PagedAttentionConfig attn_config(metal::KvQuantType kv_type) const {
        metal::PagedAttentionConfig c;
        c.n_q_heads = n_q_heads;
        c.n_kv_heads = n_kv_heads;
        c.d_head = d_head;
        c.page_tokens = 256;
        c.window_size = 0;
        c.kv_type = kv_type;
        return c;
    }

    std::uint64_t kv_bytes_per_page(metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const {
        std::uint32_t n_attn = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (is_full_attention(l)) ++n_attn;
        }
        const std::uint64_t page_bytes =
            metal::PagedAttention::kv_page_bytes(attn_config(kv_type));
        return static_cast<std::uint64_t>(n_attn) * 2ULL * page_bytes;
    }
};

struct PrefillStats {
    std::uint32_t tokens_processed = 0;
    double elapsed_ms = 0.0;
    std::uint64_t command_buffers_submitted = 0;
    bool aborted = false;
    double tok_per_sec() const {
        return elapsed_ms > 0.0 ? (static_cast<double>(tokens_processed) * 1000.0 / elapsed_ms) : 0.0;
    }
};

// Concrete Metal PrefillRunner for Qwen3.5 (qwen35) operating over a single
// layer-aliased MTLHeap activation scratch.
class Qwen35PrefillRunner final : public PrefillRunner {
public:
    Qwen35PrefillRunner(const Qwen35Config& cfg,
                        metal::DenseKernels& kernels,
                        metal::PagedAttention& paged_attn,
                        metal::GatedDeltaNet& gdn,
                        std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens,
                        MemoryLedger* ledger = nullptr,
                        const void* device = nullptr);
    ~Qwen35PrefillRunner() override;

    PrefillStageResult run_layer_stage(void* cmd_buf,
                                       const ActivationChunk& activation_chunk,
                                       const LayerWeightsView& layer_weights,
                                       ActivePrefixState& active_prefix_state) override;

    std::uint32_t max_chunk_tokens() const override { return max_chunk_tokens_; }
    void set_max_chunk_tokens(std::uint32_t chunk_tokens) override;

    // Scratch buffer accessors for embedding / output norm / LM head / decode top-k.
    void* hidden_buffer() const { return scratch_.native_buffer(); }
    std::size_t hidden_offset() const { return off_hidden_; }
    void* norm_buffer() const { return scratch_.native_buffer(); }
    std::size_t norm_offset() const { return off_norm_; }
    void* logits_buffer() const { return scratch_.native_buffer(); }
    std::size_t logits_offset() const { return off_logits_; }
    void* topk_scratch_buffer() const { return scratch_.native_buffer(); }
    std::size_t topk_scratch_offset() const { return off_topk_scratch_; }
    void* topk_out_buffer(std::uint32_t /*slot*/) const { return scratch_.native_buffer(); }
    std::size_t topk_out_offset(std::uint32_t slot) const { return off_topk_out_[slot & 1u]; }
    const metal::TopKCandidate* topk_out_ptr(std::uint32_t slot) const {
        return reinterpret_cast<const metal::TopKCandidate*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot & 1u]);
    }
    void* token_ids_buffer() const { return scratch_.native_buffer(); }
    std::size_t token_ids_offset() const { return off_token_ids_; }
    void* token_ids_ptr() const {
        return static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_;
    }
    std::uint64_t scratch_bytes() const { return scratch_.size(); }
    std::uint64_t scratch_reserved_bytes() const { return scratch_reserved_; }
    void* scratch_heap() const { return scratch_.native_heap(); }

    // Stage 2b ANE prefill bundle/layer hook. Default-off: when no ANE layer
    // is attached, run_layer_stage follows the unmodified Metal path.
    struct AneSyncCallbacks {
        std::function<void()> flush_and_wait;
        std::function<void*()> reopen_encoder;
    };
    void attach_ane_layer(std::uint32_t layer_idx,
                          std::uint32_t bucket_tokens,
                          const std::string& model_path);
    // Loads every `compiled: true` layer from a validated ANE Prefill Bundle
    // manifest strictly from pre-compiled `.mlmodelc` paths (never triggers
    // compilation) and accounts for bundle residency in `MemoryLedger` under
    // `LedgerCategory::Weights` and shared surfaces under
    // `LedgerCategory::Scratch`. On any failure (missing files, load error, or
    // insufficient ledger headroom), clears all ANE layers, releases ledger
    // bytes, and returns false (transparent Metal fallback).
    bool load_ane_bundle(const AneBundleManifest& manifest,
                         const std::filesystem::path& bundle_dir,
                         std::string* error_out = nullptr);
    bool has_ane_layer(std::uint32_t layer_idx) const;
    std::uint32_t ane_layer_count() const;
    std::uint64_t ane_bundle_bytes() const;
    std::uint64_t ane_bundle_reserved_bytes() const;
    std::uint64_t ane_surface_reserved_bytes() const;
    void set_ane_sync_callbacks(AneSyncCallbacks callbacks);
    void clear_ane_layers();

private:
    void ensure_wy_scratch(std::uint32_t n_tokens);
    Qwen35Config cfg_;
    metal::DenseKernels& kernels_;
    metal::PagedAttention& paged_attn_;
    metal::GatedDeltaNet& gdn_;
    MemoryLedger* ledger_ = nullptr;
    std::uint32_t max_chunk_tokens_;
    // Scratch was allocated for this many tokens; the current chunk may be
    // stepped down (memory pressure) and restored up to this ceiling.
    std::uint32_t allocated_max_chunk_tokens_;

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    metal::ZeroCopyBuffer wy_scratch_;
    std::uint64_t wy_scratch_reserved_ = 0;
    // Layer-aliased offsets inside scratch_
    std::size_t off_hidden_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_qkv_ = 0;      // aliases with ffn_gate
    std::size_t off_q_ = 0;        // aliases with ffn_up
    std::size_t off_gate_ = 0;     // attn_gate / q_gate
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_alpha_ = 0;
    std::size_t off_beta_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_topk_scratch_ = 0;
    std::size_t off_topk_out_[2] = {0, 0};
    std::size_t off_token_ids_ = 0;

    std::unique_ptr<Qwen35AneExecutor> ane_executor_;
};

struct Qwen35RunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    // ANE heterogeneous prefill prototype (ticket #214). Default-off: only
    // M1INFER_ANE_PREFILL=1 selects it. When enabled, full prefill chunks are
    // sized to a compiled ANE shape bucket; padded tail rows are masked in the
    // ANE graph. See docs/research/2026-12-23-ane-prefill-spike.md.
    AnePrefillConfig ane_prefill = AnePrefillConfig::from_env();
    // Target GPU time budget per unprofiled prefill command buffer (#335).
    // Set prefill_cmd_buf_budget_ms <= 0 (with override == 0) for single-CB.
    double prefill_cmd_buf_budget_ms = kDefaultPrefillCmdBufBudgetMs;
    // Optional hard cap on layers per command buffer (0 = adaptive budget).
    std::uint32_t prefill_max_layers_per_cmd = 0;
};

struct WarmPrefillOptions {
    std::uint64_t branch_id = 1;
    std::uint32_t system_prefix_len = 0;
    // Optional checkpoint right before the generation prompt's trailing
    // thinking open-tag (e.g. `<|im_start|>assistant\n` ahead of `<think>\n`)
    // so stripped-reasoning multi-turn clients reuse prior turns incrementally.
    std::uint32_t pre_think_prefix_len = 0;
    bool capture_turn_tip = true;
    std::function<bool()> should_abort;
};

struct WarmPrefillResult {
    std::uint32_t cache_n = 0;
    std::uint32_t prompt_n = 0;
    double prompt_ms = 0.0;
    double ttft_ms = 0.0;
    double prefix_restore_ms = 0.0;
    bool restored_from_prefix_store = false;
    bool aborted = false;
    std::uint32_t checkpoints_captured = 0;
};

// Shared ZeroCopyBuffer KV Page pool + PrefixCache for Qwen3.5, accounted in
// MemoryLedger under LedgerCategory::PrefixState.
class Qwen35PrefixPool : public PrefixPool {
public:
    Qwen35PrefixPool(const Qwen35Config& cfg,
                     MemoryLedger& ledger,
                     std::uint32_t max_pool_pages,
                     std::uint64_t max_ram_bytes = 0,
                     metal::KvQuantType kv_type = metal::KvQuantType::Q8_0,
                     PrefixSpillCallback spill_cb = {});
    ~Qwen35PrefixPool();

    Qwen35PrefixPool(const Qwen35PrefixPool&) = delete;
    Qwen35PrefixPool& operator=(const Qwen35PrefixPool&) = delete;

    // Creates a lightweight ActivePrefixState bound to this shared KV pool.
    ActivePrefixState create_active_state(std::uint32_t max_seq_len) const;

    // Captures a PrefixCheckpointData snapshot from `state`'s SSM layers.
    PrefixCheckpointData capture_checkpoint(const ActivePrefixState& state,
                                            CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            std::uint64_t branch_id) const;

    // Restores `state`'s SSM layers from a PrefixCheckpointData snapshot.
    void restore_checkpoint(ActivePrefixState& state,
                            const PrefixCheckpointData& cp) const;

private:
    void copy_kv_page(std::uint32_t src_pid,
                      std::uint32_t dst_pid,
                      std::uint32_t valid_tokens) override;

    Qwen35Config cfg_;
    metal::PagedAttentionConfig attn_cfg_{};
};

// End-to-end RAM-Resident Qwen3.5-4B execution engine owning the Metal
// device, ShaderRuntime, kernels, PrefillRunner, and double-buffered decode
// command buffers.
class Qwen35Runner {
public:
    Qwen35Runner(const weights::GgufFile& gguf,
                 const RamResidentModelPool& pool,
                 const Qwen35RunnerOptions& opts = {},
                 MemoryLedger* ledger = nullptr);
    Qwen35Runner(const weights::WeightPack& pack,
                 const RamResidentModelPool& pool,
                 const Qwen35RunnerOptions& opts = {},
                 MemoryLedger* ledger = nullptr);
    ~Qwen35Runner();

    Qwen35Runner(const Qwen35Runner&) = delete;
    Qwen35Runner& operator=(const Qwen35Runner&) = delete;

    const Qwen35Config& config() const { return cfg_; }
    Qwen35PrefillRunner& prefill_runner() { return *prefill_runner_; }
    std::uint64_t scratch_reserved_bytes() const {
        return prefill_runner_->scratch_reserved_bytes();
    }
    bool has_ane_bundle() const { return prefill_runner_->ane_layer_count() > 0; }
    std::uint32_t ane_layer_count() const { return prefill_runner_->ane_layer_count(); }
    std::uint64_t ane_bundle_bytes() const { return prefill_runner_->ane_bundle_bytes(); }
    std::uint64_t ane_bundle_reserved_bytes() const {
        return prefill_runner_->ane_bundle_reserved_bytes();
    }
    std::uint32_t decode_slot() const { return decode_slot_; }
    bool has_pending_decode_cmd(std::uint32_t slot) const {
        return pending_decode_cmd_[slot & 1u] != nullptr;
    }

    // Lifecycle hooks used by the shared Warm Prefix Turn (warm_turn.hpp).
    std::uint32_t vocab_size() const { return cfg_.vocab_size; }
    void run_lm_head_wait(std::uint32_t token_row_idx);
    const float* logits_ptr() const;

    ActivePrefixState create_prefix_state(
        std::uint32_t max_seq_len,
        metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;

    // Runs adaptive chunked Cold Prefill over `tokens` starting at `start_pos`.
    // Splits unprofiled chunks across bounded layer-group command buffers so no
    // submission exceeds the GPU watchdog budget, polling `should_abort` between
    // submissions.
    PrefillStats prefill(std::span<const std::int32_t> tokens,
                         ActivePrefixState& state,
                         std::uint32_t start_pos = 0,
                         bool prefill_math = true,
                         const std::function<bool()>& should_abort = {});

    // Runs a Warm Prefix Turn over `tokens` using `pool`'s Radix Tree and
    // automatic Prefix Checkpoints (SystemBoundary, Periodic 4096, TurnTip, AbortBoundary).
    WarmPrefillResult prefill_warm(std::span<const std::int32_t> tokens,
                                   Qwen35PrefixPool& pool,
                                   ActivePrefixState& state,
                                   const WarmPrefillOptions& opts = {});

    // Single-token double-buffered MTLCommandBuffer decode step.
    // Returns top-k candidates sorted descending by logit.
    std::span<const metal::TopKCandidate> decode_step(
        std::int32_t token_id,
        std::uint32_t pos,
        ActivePrefixState& state,
        std::uint32_t top_k = 256);

    // Evaluates `tokens` and returns full vocab_size FP32 logits for the last token.
    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ActivePrefixState& state,
                                       std::uint32_t start_pos = 0);

    // Warm Prefix Turn variant of eval_logits_f32.
    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Qwen35PrefixPool& pool,
                                            ActivePrefixState& state,
                                            const WarmPrefillOptions& opts = {},
                                            WarmPrefillResult* out_result = nullptr);

private:
    Qwen35Runner(const Qwen35Config& cfg,
                 const RamResidentModelPool& pool,
                 const Qwen35RunnerOptions& opts,
                 MemoryLedger* ledger,
                 std::string ane_model_fingerprint = {});
    void run_lm_head(void* cmd_buf, std::uint32_t token_row_idx);

    Qwen35Config cfg_;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;
    metal::GatedDeltaNet gdn_;

    std::vector<LayerWeightsView> layers_;
    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice output_weight_;

    std::unique_ptr<Qwen35PrefillRunner> prefill_runner_;

    // Double-buffered decode command buffers & top-k output staging (inside ScratchHeap)
    void* pending_decode_cmd_[2] = {nullptr, nullptr};
    std::uint32_t decode_slot_ = 0;

    mutable PrefillCommandBufferBudget prefill_cmd_budget_;
};

} // namespace m1infer::core
