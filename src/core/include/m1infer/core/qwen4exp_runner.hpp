#pragma once

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

// Architecture metadata for `qwen4exp` (Qwen4-35B-A3B): a 41-layer hybrid
// (30 GatedDeltaNet SSM + 11 full-attention layers), 256-expert MoE with a
// shared expert, 4-stream Hyper-Connections, a BF16 Sparse Attention Indexer
// on full-attention layers, an NVMe-streamed per-layer n-gram embedding (PLE)
// table, and one embedded `nextn` MTP head.
struct Qwen4ExpConfig {
    std::string architecture = "qwen4exp";
    std::uint32_t n_layers = 41;
    std::uint32_t d_model = 2048;

    // Full attention
    std::uint32_t n_q_heads = 16;
    std::uint32_t n_kv_heads = 2;
    std::uint32_t d_head = 256;
    std::uint32_t full_attention_interval = 4;
    float rms_norm_eps = 1e-6f;
    float rope_freq_base = 10000000.0f;
    std::uint32_t rope_rot_dim = 64;
    std::array<std::int32_t, 4> rope_sections = {11, 11, 10, 0};

    // GatedDeltaNet SSM
    std::uint32_t ssm_conv_kernel = 4;
    std::uint32_t ssm_state_size = 128;
    std::uint32_t ssm_group_count = 16;
    std::uint32_t ssm_time_step_rank = 32;
    std::uint32_t ssm_inner_size = 4096;

    // MoE
    std::uint32_t n_experts = 256;
    std::uint32_t top_k_experts = 8;
    std::uint32_t expert_ff = 512;
    std::uint32_t shared_ff = 512;

    // Hyper-Connections
    std::uint32_t hyper_connection_count = 4;
    std::uint32_t hyper_connection_low_rank = 256;

    // Sparse Attention Indexer (full-attention layers)
    std::uint32_t indexer_head_count = 4;
    std::uint32_t indexer_key_length = 128;
    std::uint32_t indexer_top_k = 2048;

    // Per-layer n-gram embedding (PLE)
    std::uint32_t ple_ngram_size = 3;
    std::uint32_t ple_heads_per_ngram = 8;
    std::uint32_t ple_conv_kernel = 4;
    std::uint32_t ple_embd_per_layer = 128;
    std::uint32_t ple_eos_token_id = 0;
    std::uint32_t ple_image_token_id = 0;
    std::vector<std::int32_t> ple_layers;
    std::vector<std::uint64_t> ple_head_offsets;
    std::vector<std::uint64_t> ple_head_vocab_sizes;
    std::vector<std::uint64_t> ple_layer_multipliers;

    // Per-layer routing
    std::vector<std::uint8_t> recurrent_layers; // 1 = SSM, 0 = full attention
    std::vector<std::int32_t> compress_ratios;   // indexer compression per layer

    std::uint32_t vocab_size = 248320;
    std::uint32_t context_length = 1048576;
    std::int32_t eos_token_id = 248046;
    std::uint32_t nextn_predict_layers = 1;

    static Qwen4ExpConfig from_gguf(const weights::GgufFile& gguf);
    static Qwen4ExpConfig from_weight_pack(const weights::WeightPack& pack);

    bool is_full_attention(std::uint32_t layer_idx) const;
    std::uint32_t full_attention_count() const;
    std::uint32_t compress_ratio(std::uint32_t layer_idx) const;
    bool has_ple(std::uint32_t layer_idx) const;
    std::uint64_t ple_table_rows() const;

    metal::GatedDeltaNetConfig ssm_config() const;
    metal::PagedAttentionConfig attn_config(metal::KvQuantType kv_type) const;
    std::uint64_t kv_bytes_per_page() const;
};

// One tensor bound from the (possibly split) GGUF. `shard` and `file_offset`
// are kept exactly as the reader reports them, so reads always go to the
// owning shard and the shards are never merged into one logical file.
struct Qwen4ExpTensorRef {
    std::string name;
    std::uint32_t shard = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t byte_size = 0;
    std::uint32_t n_dims = 0;
    std::array<std::uint64_t, 4> dims = {1, 1, 1, 1};
    weights::GgmlType type = weights::GgmlType::F32;

    std::uint64_t element_count() const;
};

// Per-layer expert slot layout resolved from that layer's own gate/up/down
// tensors. Layers in this model differ (blk.40 uses different quant types),
// so nothing assumes layer 0's types or offsets.
struct Qwen4ExpExpertLayout {
    std::uint32_t gate_offset = 0;
    std::uint32_t up_offset = 0;
    std::uint32_t down_offset = 0;
    std::uint64_t gate_expert_bytes = 0;
    std::uint64_t up_expert_bytes = 0;
    std::uint64_t down_expert_bytes = 0;
    weights::GgmlType gate_type = weights::GgmlType::F32;
    weights::GgmlType up_type = weights::GgmlType::F32;
    weights::GgmlType down_type = weights::GgmlType::F32;
    bool fused_gate_up = false;

    std::uint64_t payload_bytes() const {
        return gate_expert_bytes + up_expert_bytes + down_expert_bytes;
    }
};

struct Qwen4ExpExpertWeights {
    std::vector<float> gate; // [expert_ff, d_model]
    std::vector<float> up;   // [expert_ff, d_model]
    std::vector<float> down; // [d_model, expert_ff]
};

// Tensor binding for Qwen4-35B-A3B over a split GGUF. Required-tensor
// validation collects every missing name before throwing, so bring-up
// failures are diagnosable in one pass.
class Qwen4ExpWeights {
public:
    static Qwen4ExpWeights bind(const weights::GgufFile& gguf);

    const weights::GgufFile& gguf() const { return gguf_; }
    const Qwen4ExpConfig& config() const { return config_; }

    const Qwen4ExpTensorRef* find(std::string_view name) const;
    const std::vector<Qwen4ExpTensorRef>& tensors() const { return tensors_; }
    const Qwen4ExpExpertLayout& expert_layout(std::uint32_t layer) const;

    // Raw bytes of one tensor, read from its owning shard.
    std::vector<std::uint8_t> read_raw(std::string_view name) const;
    // Dequantized FP32 values of one dense tensor.
    std::vector<float> read_f32(std::string_view name) const;
    // One routed expert's gate/up/down slices, dequantized to FP32.
    Qwen4ExpExpertWeights read_expert(std::uint32_t layer, std::uint32_t expert_id) const;

private:
    weights::GgufFile gguf_;
    Qwen4ExpConfig config_;
    std::vector<Qwen4ExpTensorRef> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    std::vector<Qwen4ExpExpertLayout> expert_layouts_;
};

// Dequantizes `n_elements` values of `type` from `src` into `dst`.
void dequantize_to_f32(weights::GgmlType type, const std::uint8_t* src, float* dst,
                       std::uint64_t n_elements);

// Executes one SSM layer end-to-end on the CPU from bound split-GGUF weights:
// Hyper-Connections around GatedDeltaNet, then Hyper-Connections around the
// routed 256-expert MoE plus the shared expert. `streams` holds
// hyper_connection.count residual streams of width d_model.
class Qwen4ExpRunner {
public:
    explicit Qwen4ExpRunner(const weights::GgufFile& gguf);

    const Qwen4ExpConfig& config() const { return weights_.config(); }
    const Qwen4ExpWeights& weights() const { return weights_; }

    // Replicates one d_model hidden state into every residual stream.
    std::vector<float> initial_streams(std::span<const float> hidden) const;

    std::vector<float> eval_ssm_layer(std::uint32_t layer, std::span<const float> streams) const;

private:
    Qwen4ExpWeights weights_;
};

// Independent, deliberately naive CPU reference for one SSM layer, derived
// from the same bound weights. Used by the parity test and the live verifier.
std::vector<float> reference_ssm_layer(const Qwen4ExpWeights& w, std::uint32_t layer,
                                      std::span<const float> streams);

} // namespace m1infer::core
