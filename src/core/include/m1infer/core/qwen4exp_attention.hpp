#pragma once

#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace m1infer::core {

// Which compute path a qwen4exp layer takes. Always derived from the per-layer
// recurrent mask (`attention.recurrent_layers`), never from a hard-coded
// interval; `full_attention_interval` is only the config's fallback when the
// mask is absent.
enum class Qwen4ExpLayerKind : std::uint8_t {
    Ssm,
    FullAttention,
};

// Classifies `layer_idx` from the per-layer recurrent mask. Throws
// std::out_of_range when `layer_idx >= cfg.n_layers`.
Qwen4ExpLayerKind qwen4exp_layer_kind(const Qwen4ExpConfig& cfg, std::uint32_t layer_idx);

struct Qwen4ExpAttentionOptions {
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    std::uint32_t page_tokens = 256;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
};

// KV page views for one full-attention layer. Prefix State owns the storage
// (see the KV Pages / SSM Prefix Checkpoints ticket); this layer only reads and
// appends through them.
struct Qwen4ExpKvPages {
    void* k_pages = nullptr;
    void* v_pages = nullptr;
    void* page_table = nullptr;
};

// Executes the dense full-attention half of one qwen4exp layer:
//
//   pre-attention RMSNorm
//     -> Q(+gate) / K / V projections
//     -> deinterleave Q and gate
//     -> per-head Q RMSNorm, per-head K RMSNorm
//     -> partial NeoX RoPE
//     -> KV append + PagedAttention (causal, dense)
//     -> sigmoid gate
//     -> output projection
//     -> residual add (in place on the hidden state)
//
// The Sparse Attention Indexer is deliberately not applied here: this is the
// dense path, and the indexer is layered on top later.
class Qwen4ExpFullAttentionLayer {
public:
    Qwen4ExpFullAttentionLayer(const Qwen4ExpConfig& cfg,
                               metal::DenseKernels& kernels,
                               metal::PagedAttention& paged_attn,
                               const Qwen4ExpAttentionOptions& opts = {});
    ~Qwen4ExpFullAttentionLayer();

    Qwen4ExpFullAttentionLayer(const Qwen4ExpFullAttentionLayer&) = delete;
    Qwen4ExpFullAttentionLayer& operator=(const Qwen4ExpFullAttentionLayer&) = delete;

    const metal::PagedAttentionConfig& attn_config() const { return attn_cfg_; }
    std::uint32_t max_chunk_tokens() const { return max_chunk_tokens_; }

    // Runs one full-attention layer over `chunk` (in place on its hidden
    // buffer) and returns the KV pages written. `cmd_buf` is an
    // id<MTLComputeCommandEncoder>. Throws std::runtime_error when
    // `weights.layer_idx` is routed to the SSM path by the recurrent mask, and
    // std::invalid_argument for out-of-range chunks or mismatched tensor
    // shapes.
    std::vector<std::uint32_t> run(void* cmd_buf,
                                  const ActivationChunk& chunk,
                                  const LayerWeightsView& weights,
                                  const Qwen4ExpKvPages& kv);

private:
    Qwen4ExpConfig cfg_;
    metal::DenseKernels& kernels_;
    metal::PagedAttention& paged_attn_;
    metal::PagedAttentionConfig attn_cfg_{};
    std::uint32_t max_chunk_tokens_;

    metal::ZeroCopyBuffer scratch_;
    std::size_t off_norm_ = 0;
    std::size_t off_q_gate_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_gate_ = 0;
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_proj_ = 0;
};

} // namespace m1infer::core
