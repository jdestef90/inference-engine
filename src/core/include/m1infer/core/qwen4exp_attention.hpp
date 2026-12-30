#pragma once

#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/sparse_indexer.hpp>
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

// Whether the sparse attention indexer supports the given KV cache format.
inline bool supports_sparse_indexer_kv(metal::KvQuantType kv_type) {
    return kv_type == metal::KvQuantType::F16 ||
           kv_type == metal::KvQuantType::Q8_0 ||
           kv_type == metal::KvQuantType::Q4_0;
}

// Classifies `layer_idx` from the per-layer recurrent mask. Throws
// std::out_of_range when `layer_idx >= cfg.n_layers`.
Qwen4ExpLayerKind qwen4exp_layer_kind(const Qwen4ExpConfig& cfg, std::uint32_t layer_idx);

struct Qwen4ExpAttentionOptions {
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    std::uint32_t page_tokens = 256;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;

    // Standalone-layer contract (both true): normalize the input with
    // `attn_norm.weight` and add the projected output back onto the hidden
    // state. The Expert-Streamed trunk feeds an already Hyper-Connection
    // normalized stream and combines the sublayer output through hc_combine,
    // so it sets both to false. In sublayer mode `attn_norm` is not required.
    bool pre_norm = true;
    bool residual_add = true;

    // Optional caller-owned ledger-tracked scratch buffer (e.g. a shared
    // ScratchHeap). When non-null, the layer allocates no internal scratch_;
    // `external_scratch_bytes` must be >= required_scratch_bytes().
    void* external_scratch = nullptr;
    std::size_t external_scratch_offset = 0;
    std::size_t external_scratch_bytes = 0;
};

// KV page views for one full-attention layer. Prefix State owns the storage
// (see the KV Pages / SSM Prefix Checkpoints ticket); this layer only reads and
// appends through them.
struct Qwen4ExpKvPages {
    void* k_pages = nullptr;
    void* v_pages = nullptr;
    void* page_table = nullptr;
};

// A BF16 weight matrix in the GGUF linear layout: `rows` output rows of
// `cols` contiguous inputs, stored as raw BF16 16-bit words. BF16 is converted
// explicitly at kernel boundaries; it is never punned as F16.
struct Qwen4ExpBf16Matrix {
    const void* mtl_buffer = nullptr;
    std::size_t offset = 0;
    std::uint32_t rows = 0; // output dim (N)
    std::uint32_t cols = 0; // input dim (K)

    bool valid() const { return mtl_buffer != nullptr && rows > 0 && cols > 0; }
};

// Sparse Attention Indexer weights for one full-attention layer. The Q
// projection maps the pre-attention normalized hidden state to
// `indexer_head_count * indexer_key_length` values (one per query head); the K
// projection maps it to a single shared `indexer_key_length` K head (MQA). The
// norms are F32 [indexer_key_length].
struct Qwen4ExpIndexerWeights {
    Qwen4ExpBf16Matrix q_proj;
    Qwen4ExpBf16Matrix k_proj;
    TensorSlice q_norm;
    TensorSlice k_norm;
};

// Indexer K cache: F16 [capacity_tokens, indexer_key_length] (one shared K
// head), indexed by absolute KV position. Prefix State owns the storage
// (ticket #71); this layer only appends to it.
struct Qwen4ExpIndexerCache {
    void* k_cache = nullptr;
    std::uint32_t capacity_tokens = 0;
};

// Observable outcome of a sparse full-attention run. `indices` points at
// host-visible selection storage owned by the layer and is valid only after
// the command buffer completes; it is [chunk.n_tokens, stride] (stride =
// indexer_top_k), with `selected` valid block ids per query.
struct Qwen4ExpIndexerResult {
    bool used_sparse = false;
    std::uint32_t n_blocks = 0;
    std::uint32_t selected = 0;
    std::uint32_t stride = 0;
    const std::uint32_t* indices = nullptr;
};

// Optional Sparse Attention Indexer binding for one layer run. When it is null
// (or its cache/weights are unset) the layer runs dense PagedAttention exactly
// as before.
struct Qwen4ExpIndexerContext {
    metal::SparseIndexer* kernel = nullptr;
    const Qwen4ExpIndexerWeights* weights = nullptr;
    const Qwen4ExpIndexerCache* cache = nullptr;
    Qwen4ExpIndexerResult* result = nullptr;
};

// Executes the full-attention half of one qwen4exp layer:
//
//   [pre-attention RMSNorm]                       (pre_norm)
//     -> Q(+gate) / K / V projections
//     -> deinterleave Q and gate
//     -> per-head Q RMSNorm, per-head K RMSNorm
//     -> partial NeoX RoPE
//     -> KV append + PagedAttention (causal, dense)
//     -> sigmoid gate
//     -> output projection
//     -> [residual add in place]                  (residual_add)
//
// By default both bracketed steps run: the layer owns its pre-attention norm
// and residual. With `pre_norm = false` the caller supplies an already
// normalized stream (the Expert-Streamed trunk's Hyper-Connection mixer) and
// `attn_norm` is not required; with `residual_add = false` the hidden state is
// overwritten with the projected sublayer output so the trunk can apply
// hc_combine itself.
//
// With an indexer context bound, the attention step is replaced by
// compressed-block top-k selection + sparse gather attention (see the
// overload below); without one the layer is exactly the dense path.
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
    // Bytes required in an external shared scratch buffer.
    static std::size_t required_scratch_bytes(const Qwen4ExpConfig& cfg,
                                              std::uint32_t max_chunk_tokens);
    // Bytes of internal scratch owned by this layer (0 when using external scratch).
    std::size_t owned_scratch_bytes() const { return owned_scratch_bytes_; }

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

    // Same as run(), but when `indexer` is supplied the layer computes the
    // Sparse Attention Indexer selection over compressed KV blocks (honoring
    // this layer's `compress_ratio`) and runs sparse gather attention instead
    // of the dense forward. It falls back to the dense path unchanged when the
    // KV length is at or below the indexer's top-k. Both F16 and Q8_0 KV are
    // supported on the sparse path.
    std::vector<std::uint32_t> run(void* cmd_buf,
                                  const ActivationChunk& chunk,
                                  const LayerWeightsView& weights,
                                  const Qwen4ExpKvPages& kv,
                                  const Qwen4ExpIndexerContext& indexer);

private:
    std::vector<std::uint32_t> run_impl(void* cmd_buf,
                                       const ActivationChunk& chunk,
                                       const LayerWeightsView& weights,
                                       const Qwen4ExpKvPages& kv,
                                       const Qwen4ExpIndexerContext* indexer);

    Qwen4ExpConfig cfg_;
    metal::DenseKernels& kernels_;
    metal::PagedAttention& paged_attn_;
    metal::PagedAttentionConfig attn_cfg_{};
    std::uint32_t max_chunk_tokens_;
    bool pre_norm_ = true;
    bool residual_add_ = true;

    metal::ZeroCopyBuffer scratch_;
    void* scratch_buf_ = nullptr;
    std::size_t scratch_base_ = 0;
    std::size_t owned_scratch_bytes_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_q_gate_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_gate_ = 0;
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_proj_ = 0;

    // Indexer scratch: BF16 copy of the normalized input, indexer Q/K in F32,
    // and per-run score/selection storage (sized on first use).
    std::size_t off_idx_bf16_ = 0;
    std::size_t off_idx_q_ = 0;
    std::size_t off_idx_k_ = 0;
    metal::ZeroCopyBuffer idx_scores_;
    metal::ZeroCopyBuffer idx_selection_;
    // Split-K partials for the scalar decode attention kernel (M == 1):
    // n_splits * n_q_heads * (d_head + 2) floats, allocated on first use.
    metal::ZeroCopyBuffer split_partials_;
};

} // namespace m1infer::core
