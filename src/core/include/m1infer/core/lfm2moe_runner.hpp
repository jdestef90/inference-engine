#pragma once

#include <m1infer/core/expert_residency.hpp>
#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/moe_runner_snapshot.hpp>
#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp> // PrefillStats / WarmPrefillOptions / WarmPrefillResult
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/lfm2_kernels.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/shared_event_sync.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

struct Lfm2MoeConfig {
    std::string architecture = "lfm2moe";
    std::uint32_t n_layers = 40;
    std::uint32_t d_model = 2048;
    std::uint32_t d_ff = 11776;
    std::uint32_t leading_dense_block_count = 2;

    std::uint32_t n_q_heads = 32;
    std::vector<std::uint32_t> head_count_kv; // length n_layers; >0 => GQA, 0 => short-conv
    std::uint32_t d_head = 64;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000000.0f;

    std::uint32_t conv_l_cache = 3;

    std::uint32_t n_experts = 64;
    std::uint32_t top_k_experts = 4;
    std::uint32_t expert_ff = 1536;
    // 2 = sigmoid + exp_probs_b.bias (default for LFM2.5-24B-A2B)
    std::uint32_t expert_gating_func = 2;

    std::uint32_t vocab_size = 128000;
    std::uint32_t context_length = 131072;
    std::int32_t eos_token_id = 124900;

    static Lfm2MoeConfig from_gguf(const weights::GgufFile& gguf);
    static Lfm2MoeConfig from_weight_pack(const weights::WeightPack& pack);

    bool is_full_attention(std::uint32_t layer_idx) const {
        return layer_idx < head_count_kv.size() && head_count_kv[layer_idx] > 0;
    }

    std::uint32_t kv_heads_for(std::uint32_t layer_idx) const {
        return layer_idx < head_count_kv.size() ? head_count_kv[layer_idx] : 0u;
    }

    bool is_dense_ffn(std::uint32_t layer_idx) const {
        return layer_idx < leading_dense_block_count;
    }

    std::uint32_t num_full_attention_layers() const {
        std::uint32_t count = 0;
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (is_full_attention(l)) ++count;
        }
        return count;
    }

    std::uint32_t num_shortconv_layers() const {
        return n_layers - num_full_attention_layers();
    }

    std::uint32_t uniform_kv_heads() const {
        for (std::uint32_t l = 0; l < n_layers; ++l) {
            if (is_full_attention(l)) return head_count_kv[l];
        }
        return 0u;
    }

    metal::PagedAttentionConfig attn_config(metal::KvQuantType kv_type) const {
        metal::PagedAttentionConfig c;
        c.n_q_heads = n_q_heads;
        c.n_kv_heads = uniform_kv_heads();
        c.d_head = d_head;
        c.page_tokens = kDefaultKvPageTokens;
        c.window_size = 0;
        c.kv_type = kv_type;
        return c;
    }

    std::uint64_t kv_bytes_per_page(metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const {
        const std::uint32_t n_attn = num_full_attention_layers();
        if (n_attn == 0) return 0;
        const std::uint64_t page_bytes =
            metal::PagedAttention::kv_page_bytes(attn_config(kv_type));
        return static_cast<std::uint64_t>(n_attn) * 2ULL * page_bytes;
    }

    std::size_t conv_state_bytes_per_layer() const {
        return metal::Lfm2Kernels::conv_state_bytes(d_model, conv_l_cache);
    }

    std::size_t total_conv_state_bytes() const {
        return static_cast<std::size_t>(num_shortconv_layers()) * conv_state_bytes_per_layer();
    }
};

// PrefixPool specialization for LFM2.5 hybrid models: paged KV buffers for the
// GQA layers (10 layers on LFM2.5-24B-A2B) + rolling FP32 conv_state blobs for
// the short-conv layers (30 layers * 2 * 2048 * 4 B = 480 KiB).
class Lfm2MoePrefixPool final : public PrefixPool {
public:
    Lfm2MoePrefixPool(const Lfm2MoeConfig& cfg,
                      MemoryLedger& ledger,
                      std::uint32_t max_pool_pages,
                      std::uint64_t max_ram_bytes = 0,
                      metal::KvQuantType kv_type = metal::KvQuantType::Q8_0,
                      PrefixSpillCallback spill_cb = {});
    ~Lfm2MoePrefixPool() override;

    const Lfm2MoeConfig& config() const { return cfg_; }
    std::uint32_t num_attn_layers() const { return num_attn_layers_; }
    std::uint32_t num_conv_layers() const { return num_conv_layers_; }

    ActivePrefixState bind_active_state(std::uint32_t max_seq_len) const;
    ActivePrefixState create_active_state(std::uint32_t max_seq_len) const {
        return bind_active_state(max_seq_len);
    }

    PrefixCheckpointData capture_checkpoint(const ActivePrefixState& state,
                                            CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            std::uint64_t branch_id) const;
    void restore_checkpoint(ActivePrefixState& state, const PrefixCheckpointData& cp) const;

protected:
    void copy_kv_page(std::uint32_t src_pid,
                      std::uint32_t dst_pid,
                      std::uint32_t valid_tokens) override;

private:
    Lfm2MoeConfig cfg_;
    std::uint32_t num_attn_layers_ = 0;
    std::uint32_t num_conv_layers_ = 0;
    metal::PagedAttentionConfig attn_cfg_{};
};

struct Lfm2MoeRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
};

// Native Expert-Streamed LFM2.5-24B-A2B (`lfm2moe`) runner:
//   - 30 double-gated short-conv layers (no SiLU, L_cache = 3, rolling FP32 conv_state)
//   - 10 paged GQA layers (per-head Q/K RMSNorm, RoPE theta=1e7)
//   - 2 leading dense SwiGLU FFNs + 38 MoE SwiGLU FFNs (sigmoid + exp_probs_b.bias top-4)
//   - Tied Q6_K token_embd.weight / output.weight and token_embd_norm.weight
class Lfm2MoeRunner {
public:
    Lfm2MoeRunner(const ExpertStreamedModelPool& pool,
                  const Lfm2MoeConfig& cfg,
                  MemoryLedger* ledger,
                  const Lfm2MoeRunnerOptions& opts = {});
    ~Lfm2MoeRunner();

    Lfm2MoeRunner(const Lfm2MoeRunner&) = delete;
    Lfm2MoeRunner& operator=(const Lfm2MoeRunner&) = delete;

    const Lfm2MoeConfig& config() const { return cfg_; }
    std::uint32_t max_chunk_tokens() const { return max_chunk_tokens_; }
    void set_max_chunk_tokens(std::uint32_t chunk_tokens);

    MoeRunnerSnapshot snapshot() const;

    ActivePrefixState create_prefix_state(
        std::uint32_t max_seq_len,
        metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;

    PrefillStats prefill(std::span<const std::int32_t> tokens,
                         ActivePrefixState& state,
                         std::uint32_t start_pos = 0);

    WarmPrefillResult prefill_warm(std::span<const std::int32_t> tokens,
                                   Lfm2MoePrefixPool& pool,
                                   ActivePrefixState& state,
                                   const WarmPrefillOptions& opts = {});

    std::span<const metal::TopKCandidate> decode_step(std::int32_t token_id,
                                                      std::uint32_t pos,
                                                      ActivePrefixState& state,
                                                      std::uint32_t top_k = 256);

    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ActivePrefixState& state,
                                       std::uint32_t start_pos = 0);

    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Lfm2MoePrefixPool& pool,
                                            ActivePrefixState& state,
                                            const WarmPrefillOptions& opts = {},
                                            WarmPrefillResult* out_result = nullptr);

private:
    friend struct WarmLmHeadAccess;

    std::uint32_t vocab_size() const { return cfg_.vocab_size; }
    void encode_lm_head(void* enc, std::uint32_t token_row_idx);
    void run_lm_head_wait(std::uint32_t token_row_idx);
    const float* logits_ptr() const;

    struct LayerView {
        std::uint32_t layer_idx = 0;
        bool is_full_attention = false;
        bool is_dense_ffn = false;

        TensorSlice attn_norm;
        TensorSlice ffn_norm;

        // Short-conv (!is_full_attention)
        TensorSlice shortconv_in_proj;
        TensorSlice shortconv_conv;
        TensorSlice shortconv_out_proj;

        // GQA (is_full_attention)
        TensorSlice attn_q;
        TensorSlice attn_k;
        TensorSlice attn_v;
        TensorSlice attn_q_norm;
        TensorSlice attn_k_norm;
        TensorSlice attn_output;

        // Dense FFN (is_dense_ffn)
        TensorSlice ffn_gate;
        TensorSlice ffn_up;
        TensorSlice ffn_down;

        // MoE FFN (!is_dense_ffn)
        TensorSlice router;      // ffn_gate_inp.weight [d_model, n_experts] F32
        TensorSlice router_bias; // exp_probs_b.bias [n_experts] F32 (optional)
        bool has_router_bias = false;
        std::vector<float> router_bias_host;
        ExpertLayerLayout expert_layout;
    };

    // Runs one token chunk through embed + all layers, optionally fusing the
    // final LM head and top-k into the last open command buffer. Returns the
    // number of command buffers committed.
    std::uint32_t run_chunk(std::uint32_t chunk_tokens,
                            std::uint32_t start_pos,
                            ActivePrefixState& state,
                            bool prefill_math,
                            bool run_lm_head = false,
                            std::uint32_t lm_head_row = 0,
                            std::uint32_t top_k = 0,
                            std::uint32_t topk_slot = 0);
    void route_sigmoid_topk_host(const LayerView& lw,
                                 std::uint32_t chunk_tokens,
                                 std::uint32_t* out_ids,
                                 float* out_weights) const;
    void submit_and_wait_expert_loads(std::uint32_t layer,
                                      const std::vector<ExpertMissLoad>& loads,
                                      std::uint32_t ring_side);

    Lfm2MoeConfig cfg_;
    const ExpertStreamedModelPool* pool_ = nullptr;
    MemoryLedger* ledger_ = nullptr;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;
    metal::Lfm2Kernels lfm2_kernels_;
    metal::MoEKernels moe_kernels_;
    metal::SharedEventSync shared_event_;
    ExpertResidency residency_;

    std::vector<LayerView> layers_;
    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice output_weight_;

    std::uint32_t max_chunk_tokens_ = kDefaultPrefillChunkTokens;
    std::uint32_t allocated_max_chunk_tokens_ = kDefaultPrefillChunkTokens;
    std::uint32_t decode_slot_ = 0;

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    std::size_t off_hidden_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_in_proj_ = 0;
    std::size_t off_conv_out_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_ffn_gate_ = 0;
    std::size_t off_ffn_up_ = 0;
    std::size_t off_tmp_ = 0;
    std::size_t off_router_logits_ = 0;
    std::size_t off_topk_ids_ = 0;
    std::size_t off_topk_weights_ = 0;
    std::size_t off_slot_table_ = 0;
    std::size_t off_moe_out_ = 0;
    std::size_t off_moe_scratch_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_topk_scratch_ = 0;
    std::size_t off_topk_out_[2] = {0, 0};
    std::size_t off_token_ids_ = 0;
};

} // namespace m1infer::core
