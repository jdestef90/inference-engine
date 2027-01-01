#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp> // WarmPrefillOptions / WarmPrefillResult
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace m1infer::core {

// Gemma-4-12b (gemma4) configuration: 48 layers in a 5:1 pattern of
// sliding-window attention (SWA-1024, 8 KV heads, d=256, RoPE base 1e4)
// and global attention (1 KV head, d=512, RoPE base 1e6 with proportional
// rotation over the first `global_rope_rot_dim` dims, matching llama.cpp's
// rope_freqs factors). Global layers omit attn_v: V is RMS-normed K.
// Attention scale is 1.0 (no 1/sqrt(d)).
struct Gemma4Config {
    std::uint32_t n_layers = 48;
    std::uint32_t d_model = 3840;
    std::uint32_t d_ff = 15360;
    std::uint32_t n_q_heads = 16;
    std::vector<std::uint32_t> n_kv_heads_per_layer;   // empty = derive from pattern
    std::vector<bool> sliding_window_pattern;          // true = SWA layer
    std::uint32_t key_length = 512;                    // global head dim
    std::uint32_t key_length_swa = 256;
    std::uint32_t value_length = 512;
    std::uint32_t value_length_swa = 256;
    std::uint32_t sliding_window = 1024;
    std::uint32_t rope_dim = 512;                      // global RoPE n_rot
    std::uint32_t rope_dim_swa = 256;
    // Rotated dims on global layers. The Metal llama-server path rotates the
    // full global head dim (rope_dim) with frequencies over rope_dim —
    // verified empirically against llama-server logits (the GGUF rope_freqs
    // factor tensor does not mask rotation on that path).
    std::uint32_t global_rope_rot_dim = 512;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;
    std::uint32_t shared_kv_layers = 0;
    std::uint32_t embedding_length_per_layer = 0;
    std::uint32_t vocab_size = 262144;
    std::uint32_t context_length = 262144;
    std::int32_t eos_token_id = 106;

    // gemma4 MoE (Gemma-4-26B-A4B, Expert-Streamed) fields. When is_moe, the
    // dense ffn_* tensors are the shared GeGLU branch and routed experts
    // (ffn_gate_up_exps/ffn_down_exps, expert_ff wide) stream through the
    // Expert Cache / Prefill Staging Ring.
    bool is_moe = false;
    std::uint32_t n_experts = 0;
    std::uint32_t top_k_experts = 0;
    std::uint32_t expert_ff = 0;

    static Gemma4Config from_gguf(const weights::GgufFile& gguf);
    static Gemma4Config from_weight_pack(const weights::WeightPack& pack);

    bool is_swa(std::uint32_t layer) const {
        if (layer < sliding_window_pattern.size()) {
            return sliding_window_pattern[layer];
        }
        return ((layer + 1) % 6) != 0; // 5:1 fallback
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

    // Tight per-layer attention config (attn_scale = 1.0 for Gemma4).
    metal::PagedAttentionConfig attn_config(std::uint32_t layer,
                                            metal::KvQuantType kv_type) const {
        metal::PagedAttentionConfig c;
        c.n_q_heads = n_q_heads;
        c.n_kv_heads = n_kv_heads(layer);
        c.d_head = head_dim(layer);
        c.page_tokens = 256;
        c.window_size = window_size(layer);
        c.attn_scale = 1.0f;
        c.kv_type = kv_type;
        return c;
    }

    // Bounded ring capacity (in 256-token pages) for SWA layers.
    // The +1 slack page ensures a single-page-aligned write never overwrites
    // a live token in [q_pos + 1 - sliding_window, q_pos] and speculative
    // rollback of <= page_tokens keeps the full window intact.
    std::uint32_t swa_ring_pages() const {
        return std::max<std::uint32_t>(
            1u, (sliding_window + kDefaultKvPageTokens - 1u) / kDefaultKvPageTokens + 1u);
    }

    // Tight per-kind page stride (bytes): global layers live in the shared
    // paged KV pool and Prefix Store; SWA layers live in bounded owned ring
    // buffers on ActivePrefixState.
    std::uint32_t global_page_stride_bytes(metal::KvQuantType kv_type) const {
        std::uint32_t best = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (is_swa(l)) continue;
            const auto bytes =
                static_cast<std::uint32_t>(metal::PagedAttention::kv_page_bytes(attn_config(l, kv_type)));
            if (bytes > best) best = bytes;
        }
        return best;
    }

    std::uint32_t swa_page_stride_bytes(metal::KvQuantType kv_type) const {
        std::uint32_t best = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (!is_swa(l)) continue;
            const auto bytes =
                static_cast<std::uint32_t>(metal::PagedAttention::kv_page_bytes(attn_config(l, kv_type)));
            if (bytes > best) best = bytes;
        }
        return best;
    }

    std::uint32_t layer_page_stride_bytes(std::uint32_t layer,
                                          metal::KvQuantType kv_type) const {
        return is_swa(layer) ? swa_page_stride_bytes(kv_type)
                             : global_page_stride_bytes(kv_type);
    }

    // Uniform physical page stride (bytes) across layers: the max tight
    // page size across both SWA and global layers.
    std::uint32_t uniform_page_stride_bytes(metal::KvQuantType kv_type) const {
        std::uint32_t best = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            const auto bytes =
                static_cast<std::uint32_t>(metal::PagedAttention::kv_page_bytes(attn_config(l, kv_type)));
            if (bytes > best) best = bytes;
        }
        return best;
    }

    metal::PagedAttentionConfig padded_attn_config(std::uint32_t layer,
                                                   metal::KvQuantType kv_type) const {
        auto c = attn_config(layer, kv_type);
        c.page_stride_bytes = layer_page_stride_bytes(layer, kv_type);
        return c;
    }

    // Per-page KV growth for the full-context global-attention pool only;
    // SWA-1024 layers live in fixed bounded ring buffers.
    std::uint64_t kv_bytes_per_page(metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const {
        return static_cast<std::uint64_t>(n_global_layers()) * 2ULL *
               global_page_stride_bytes(kv_type);
    }

    std::uint32_t n_swa_layers() const {
        std::uint32_t n = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (is_swa(l)) ++n;
        }
        return n;
    }

    std::uint32_t n_global_layers() const {
        return n_layers - n_swa_layers();
    }
};

// Metal PrefillRunner for Gemma4 over a single layer-aliased activation
// scratch. Implements the full Gemma block: pre-attn RMSNorm, Q/K RMSNorm,
// proportional/standard NeoX RoPE, Q8_0 (or F16) paged FlashAttention with
// SWA-1024 masking and scale 1.0, V = RMS-normed K when attn_v is absent,
// post-attention RMSNorm sandwich, GeGLU dense MLP, post-FFN RMSNorm
// sandwich, and the per-layer output scale.
class Gemma4PrefillRunner final : public PrefillRunner {
public:
    Gemma4PrefillRunner(const Gemma4Config& cfg,
                        metal::DenseKernels& kernels,
                        metal::PagedAttention& paged_attn,
                        std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens,
                        MemoryLedger* ledger = nullptr,
                        const void* device = nullptr,
                        TensorSlice rope_freqs = {});
    ~Gemma4PrefillRunner() override;

    PrefillStageResult run_layer_stage(void* cmd_buf,
                                       const ActivationChunk& activation_chunk,
                                       const LayerWeightsView& layer_weights,
                                       ActivePrefixState& active_prefix_state) override;

    std::uint32_t max_chunk_tokens() const override { return max_chunk_tokens_; }
    void set_max_chunk_tokens(std::uint32_t chunk_tokens) override;

    void* hidden_buffer() const { return scratch_.native_buffer(); }
    std::size_t hidden_offset() const { return off_hidden_; }
    void* norm_buffer() const { return scratch_.native_buffer(); }
    std::size_t norm_offset() const { return off_norm_; }
    void* zero_buffer() const { return scratch_.native_buffer(); }
    std::size_t zero_offset() const { return off_zero_; }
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
    void* verify_logits_buffer() const { return scratch_.native_buffer(); }
    std::size_t verify_logits_offset() const { return off_verify_logits_; }
    void* verify_h_buffer() const { return scratch_.native_buffer(); }
    std::size_t verify_h_offset() const { return off_verify_h_; }
    const std::uint16_t* verify_h_ptr() const {
        return reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_h_);
    }
    void* verify_topk_buffer() const { return scratch_.native_buffer(); }
    std::size_t verify_topk_offset() const { return off_verify_topk_; }
    const metal::TopKCandidate* verify_topk_ptr() const {
        return reinterpret_cast<const metal::TopKCandidate*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_topk_);
    }
    void* token_ids_buffer() const { return scratch_.native_buffer(); }
    std::size_t token_ids_offset() const { return off_token_ids_; }
    void* token_ids_ptr() const {
        return static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_;
    }
    std::uint64_t scratch_bytes() const { return scratch_.size(); }
    std::uint64_t scratch_reserved_bytes() const { return scratch_reserved_; }
    void* scratch_heap() const { return scratch_.native_heap(); }

private:
    Gemma4Config cfg_;
    metal::DenseKernels& kernels_;
    metal::PagedAttention& paged_attn_;
    MemoryLedger* ledger_ = nullptr;
    std::uint32_t allocated_max_chunk_tokens_;
    std::uint32_t max_chunk_tokens_;
    // Global-layer proportional RoPE factors (unused for SWA layers).
    TensorSlice rope_freqs_;

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    std::size_t off_hidden_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_zero_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_ffn_gate_ = 0;
    std::size_t off_ffn_up_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_topk_scratch_ = 0;
    std::size_t off_topk_out_[2] = {0, 0};
    std::size_t off_verify_logits_ = 0;
    std::size_t off_verify_h_ = 0;
    std::size_t off_verify_topk_ = 0;
    std::size_t off_token_ids_ = 0;
};

// Result of one batched verification pass (ticket #27): per-row greedy
// argmax plus each row's post-final-norm hidden state (the MTP h_nextn
// pairing input, F16 rows of d_model).
struct Gemma4VerifyResult {
    std::vector<std::int32_t> row_argmax;
    std::vector<std::vector<std::uint16_t>> row_h_nextn_f16;
    // Sum of unique routed experts across all MoE layers in this verify step (0 for dense).
    std::uint64_t verify_union_unique = 0;
};

struct Gemma4RunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    // Target GPU time budget per unprofiled prefill command buffer (#335).
    // Set prefill_cmd_buf_budget_ms <= 0 (with override == 0) for single-CB.
    double prefill_cmd_buf_budget_ms = kDefaultPrefillCmdBufBudgetMs;
    // Optional hard cap on layers per command buffer (0 = adaptive budget).
    std::uint32_t prefill_max_layers_per_cmd = 0;
};

// Shared ZeroCopyBuffer KV Page pool + PrefixCache for Gemma4, accounted in
// MemoryLedger under LedgerCategory::PrefixState. Only global-attention layers
// occupy the full-context paged pool (tight global_page_stride_bytes);
// SWA layers live in bounded owned ring buffers on ActivePrefixState and are
// snapshotted in Prefix Checkpoints on warm turn anchors/branches.
class Gemma4PrefixPool : public PrefixPool {
public:
    Gemma4PrefixPool(const Gemma4Config& cfg,
                     MemoryLedger& ledger,
                     std::uint32_t max_pool_pages,
                     std::uint64_t max_ram_bytes = 0,
                     metal::KvQuantType kv_type = metal::KvQuantType::Q8_0,
                     PrefixSpillCallback spill_cb = {});
    ~Gemma4PrefixPool();

    Gemma4PrefixPool(const Gemma4PrefixPool&) = delete;
    Gemma4PrefixPool& operator=(const Gemma4PrefixPool&) = delete;

    const Gemma4Config& config() const { return cfg_; }
    std::uint32_t uniform_page_stride_bytes() const {
        return static_cast<std::uint32_t>(page_bytes_per_layer_);
    }
    std::uint32_t global_page_stride_bytes() const {
        return static_cast<std::uint32_t>(page_bytes_per_layer_);
    }
    std::uint32_t swa_page_stride_bytes() const {
        return cfg_.swa_page_stride_bytes(kv_type_);
    }

    ActivePrefixState create_active_state(std::uint32_t max_seq_len) const;

    // SlidingWindowKV Prefix Checkpoint: one blob per SWA layer holding the
    // last min(window, token_pos) tokens of K and V rows.
    PrefixCheckpointData capture_checkpoint(const ActivePrefixState& state,
                                            CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            std::uint64_t branch_id) const;
    void restore_checkpoint(ActivePrefixState& state,
                            const PrefixCheckpointData& cp) const;

    // In-place tail rollback for speculative decoding (ticket #27): zeroes
    // KV rows [new_len, current_seq_len) across KV Page boundaries inside
    // the active state and truncates its length. Defined in gemma4_mtp.cpp.
    struct KvTailRollback {
        std::uint32_t old_len = 0;
        std::uint32_t new_len = 0;
        std::uint32_t tokens_rolled_back = 0;
        std::uint32_t first_page = 0;
        std::uint32_t last_page = 0;
    };
    KvTailRollback rollback_kv_tail(ActivePrefixState& state, std::uint32_t new_len);

private:
    // CPU base pointer for layer l's K (or V) rows in `state` (pool-backed
    // states share this pool's buffers; standalone states own theirs).
    std::uint8_t* layer_base(const ActivePrefixState& state, bool is_k, std::uint32_t layer) const;

    void copy_kv_page(std::uint32_t src_pid,
                      std::uint32_t dst_pid,
                      std::uint32_t valid_tokens) override;

    Gemma4Config cfg_;
    std::vector<metal::PagedAttentionConfig> layer_cfgs_;        // per-layer padded
    std::vector<std::size_t> global_kv_index_;                   // layer -> k_pools_/v_pools_ idx
    std::vector<metal::PagedAttentionConfig> global_layer_cfgs_; // global layers only
};

// End-to-end RAM-Resident Gemma-4-12b execution engine.
class Gemma4Runner {
public:
    Gemma4Runner(const weights::GgufFile& gguf,
                 const RamResidentModelPool& pool,
                 const Gemma4RunnerOptions& opts = {},
                 MemoryLedger* ledger = nullptr);
    Gemma4Runner(const weights::WeightPack& pack,
                 const RamResidentModelPool& pool,
                 const Gemma4RunnerOptions& opts = {},
                 MemoryLedger* ledger = nullptr);
    ~Gemma4Runner();

    Gemma4Runner(const Gemma4Runner&) = delete;
    Gemma4Runner& operator=(const Gemma4Runner&) = delete;

    const Gemma4Config& config() const { return cfg_; }
    Gemma4PrefillRunner& prefill_runner() { return *prefill_runner_; }
    std::uint64_t scratch_reserved_bytes() const {
        return prefill_runner_->scratch_reserved_bytes();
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

    PrefillStats prefill(std::span<const std::int32_t> tokens,
                         ActivePrefixState& state,
                         std::uint32_t start_pos = 0,
                         bool prefill_math = true,
                         const std::function<bool()>& should_abort = {});

    WarmPrefillResult prefill_warm(std::span<const std::int32_t> tokens,
                                   Gemma4PrefixPool& pool,
                                   ActivePrefixState& state,
                                   const WarmPrefillOptions& opts = {});

    std::span<const metal::TopKCandidate> decode_step(
        std::int32_t token_id,
        std::uint32_t pos,
        ActivePrefixState& state,
        std::uint32_t top_k = 256);

    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ActivePrefixState& state,
                                       std::uint32_t start_pos = 0);

    // Single batched verification pass over `tokens` (1..5 rows) starting at
    // `start_pos`: one Metal command buffer evaluates all rows, appends KV,
    // and returns per-row argmax + h_nextn. Used by MTP verification (#27).
    Gemma4VerifyResult verify_batch(std::span<const std::int32_t> tokens,
                                    ActivePrefixState& state,
                                    std::uint32_t start_pos);
    std::uint64_t verify_command_buffers() const { return verify_command_buffers_; }
    std::uint32_t allocated_chunk_tokens() const { return allocated_chunk_tokens_; }

    // Post-final-norm hidden row (F16, d_model) of the last evaluated token
    // from eval_logits_f32*/decode_step/verify_batch — the MTP pairing input.
    std::vector<std::uint16_t> last_h_nextn_f16() const;
    // Target token embedding slice (the assistant embeds tokens with it).
    const TensorSlice& target_embedding() const { return token_embd_; }

    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Gemma4PrefixPool& pool,
                                            ActivePrefixState& state,
                                            const WarmPrefillOptions& opts = {},
                                            WarmPrefillResult* out_result = nullptr);

private:
    Gemma4Runner(const Gemma4Config& cfg,
                 const RamResidentModelPool& pool,
                 const Gemma4RunnerOptions& opts,
                 MemoryLedger* ledger);
    void run_lm_head(void* cmd_buf, std::uint32_t token_row_idx);
    void scale_embeddings(void* enc, std::uint32_t n_tokens);

    Gemma4Config cfg_;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;

    std::vector<LayerWeightsView> layers_;
    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice output_weight_;
    // Gemma global-layer proportional RoPE factors (rope_freqs.weight), if
    // present in the GGUF; SWA layers never use them.
    TensorSlice rope_freqs_;

    std::unique_ptr<Gemma4PrefillRunner> prefill_runner_;

    void* pending_decode_cmd_[2] = {nullptr, nullptr};
    std::uint32_t decode_slot_ = 0;

    std::uint32_t allocated_chunk_tokens_ = 2048;
    std::uint64_t verify_command_buffers_ = 0;
    bool last_h_in_verify_ = false;
    std::uint32_t last_verify_rows_ = 0;

    mutable PrefillCommandBufferBudget prefill_cmd_budget_;
};

} // namespace m1infer::core
