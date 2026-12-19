#pragma once

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <array>
#include <cstdint>
#include <string>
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

} // namespace m1infer::core
