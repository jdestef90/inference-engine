#pragma once

#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/ple_table.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

class Qwen4ExpPrefixPool;
class PleTableCache;

// Where a bound qwen4exp tensor belongs. The embedded nextn MTP head is
// recognized and kept bound, but the trunk forward never executes it:
// speculative decoding through that head is deferred.
enum class Qwen4ExpTensorRole : std::uint8_t {
    Trunk,    // dense/attention/SSM/MoE/HC/PLE-projection tensor of an executable layer
    Nextn,    // tensor of an embedded nextn MTP block (head or body)
    PleTable, // the streamed per-layer n-gram embedding table
};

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

    // Executable trunk layers: block_count minus the embedded nextn MTP blocks.
    std::uint32_t trunk_layer_count() const;
    // True for the embedded nextn MTP block(s), which are bound but never run.
    bool is_nextn_layer(std::uint32_t layer_idx) const;
    // Classifies one GGUF tensor name as trunk, nextn, or the PLE table.
    Qwen4ExpTensorRole tensor_role(std::string_view name) const;

    metal::GatedDeltaNetConfig ssm_config() const;
    metal::PagedAttentionConfig attn_config(metal::KvQuantType kv_type) const;
    std::uint64_t kv_bytes_per_page(metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;
    // Total per-page Prefix State footprint including Sparse Attention Indexer F16 K pages.
    std::uint64_t prefix_page_bytes(metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;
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
    Qwen4ExpTensorRole role = Qwen4ExpTensorRole::Trunk;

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
    // Binds from a GGUF file (the original reader path).
    static Qwen4ExpWeights bind(const weights::GgufFile& gguf);
    // Binds from a Weight Pack reader, which transparently covers .m1pack and
    // raw (split) GGUF. Dense tensors and PLE extents are read directly from
    // their descriptors; routed experts go through WeightPack::read_expert.
    static Qwen4ExpWeights bind(const weights::WeightPack& pack);

    const weights::GgufFile& gguf() const { return gguf_; }
    const weights::WeightPack* pack() const { return pack_ ? &*pack_ : nullptr; }
    const Qwen4ExpConfig& config() const { return config_; }

    const Qwen4ExpTensorRef* find(std::string_view name) const;
    const std::vector<Qwen4ExpTensorRef>& tensors() const { return tensors_; }
    // The PLE table's on-disk geometry, resolved once from the weights module
    // at bind time. Invalid when the model has no PLE table.
    const weights::PleTableGeometry& ple_table() const { return ple_table_; }
    // Bound tensors of the embedded nextn MTP head and its block body. They
    // are classified and kept for a later speculative-decode ticket, but no
    // runtime path loads or executes them.
    std::vector<const Qwen4ExpTensorRef*> nextn_tensors() const;
    const Qwen4ExpExpertLayout& expert_layout(std::uint32_t layer) const;

    // Raw bytes of one tensor, read from its owning shard.
    std::vector<std::uint8_t> read_raw(std::string_view name) const;
    // Dequantized FP32 values of one dense tensor.
    std::vector<float> read_f32(std::string_view name) const;
    // Dequantized FP32 values of `n_rows` consecutive rows starting at `row0`.
    // A row is one index along the tensor's second dimension, so the huge token
    // embedding and PLE tables are read a few rows at a time instead of whole.
    std::vector<float> read_rows(std::string_view name, std::uint64_t row0,
                                 std::uint64_t n_rows) const;
    // Raw (still-quantized) bytes of `n_rows` consecutive PLE table rows
    // starting at `row0`, written into caller storage of at least
    // `n_rows * ple_table().row_bytes` bytes (#369: the flattened prefill
    // gather dequantizes straight into its reused staging buffer instead of
    // allocating a decoded vector per row). Throws std::out_of_range past
    // the table.
    void read_ple_rows_raw(std::uint64_t row0, std::uint64_t n_rows, std::uint8_t* dst) const;
    // One routed expert's gate/up/down slices, dequantized to FP32.
    Qwen4ExpExpertWeights read_expert(std::uint32_t layer, std::uint32_t expert_id) const;

private:
    weights::GgufFile gguf_;
    std::optional<weights::WeightPack> pack_;
    Qwen4ExpConfig config_;
    std::vector<Qwen4ExpTensorRef> tensors_;
    std::unordered_map<std::string, std::size_t> index_;
    std::vector<Qwen4ExpExpertLayout> expert_layouts_;
    weights::PleTableGeometry ple_table_;
};

// Dequantizes `n_elements` values of `type` from `src` into `dst`.
void dequantize_to_f32(weights::GgmlType type, const std::uint8_t* src, float* dst,
                       std::uint64_t n_elements);

// Q8_0 KV row layout used by the Prefix State pool (ADR-0002): blocks of 32
// values, each an F16 scale followed by 32 int8 quants (34 bytes). A trailing
// partial block is padded to 32.
inline constexpr std::uint32_t kQ8BlockElements = 32;
std::uint64_t q8_0_row_bytes(std::uint32_t n_elements);
void q8_0_quantize_row(const float* src, std::uint8_t* dst, std::uint32_t n_elements);
void q8_0_dequantize_row(const std::uint8_t* src, float* dst, std::uint32_t n_elements);

// KV Page backing shared by every branch of a Prefix State tree. One K and one
// V buffer per layer (empty on SSM layers), stored as Q8_0 rows; physical page
// `p` occupies page_bytes() at `p * page_bytes()`. A branch addresses it
// through ForwardState::page_table, so sibling branches share pages
// copy-on-write instead of copying KV.
struct Qwen4ExpKvPagePool {
    std::uint32_t page_tokens = 0;
    std::uint32_t kv_dim = 0;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
    // Host-backed pages, used by the CPU runner. Empty on Metal-backed pools.
    std::vector<std::vector<std::uint8_t>> k; // per layer
    std::vector<std::vector<std::uint8_t>> v; // per layer
    // Metal-backed pages (PagedAttention layout), used when the Expert-Streamed
    // runner owns the prefix pool. The Prefix Cache treats a page as opaque
    // bytes either way, so CoW and Prefix Store spill/restore are layout-blind.
    std::vector<metal::ZeroCopyBuffer> k_metal; // per layer
    std::vector<metal::ZeroCopyBuffer> v_metal; // per layer
    // Sparse Attention Indexer K pages: F16 [page_tokens, indexer_head_dim]
    // per page, one shared head per full-attention layer. 0 disables them.
    std::uint32_t indexer_head_dim = 0;
    std::vector<metal::ZeroCopyBuffer> indexer_k_metal; // per layer
    std::vector<std::vector<std::uint8_t>> indexer_k;   // per layer (host)

    std::uint64_t row_bytes() const {
        return (kv_type == metal::KvQuantType::Q4_0)
                   ? ((static_cast<std::uint64_t>(kv_dim) / 32ULL) * 18ULL)
                   : q8_0_row_bytes(kv_dim);
    }
    std::uint64_t page_bytes() const {
        return static_cast<std::uint64_t>(page_tokens) * row_bytes();
    }
    std::uint64_t indexer_row_bytes() const {
        return static_cast<std::uint64_t>(indexer_head_dim) * sizeof(std::uint16_t);
    }
    std::uint64_t indexer_page_bytes() const {
        return static_cast<std::uint64_t>(page_tokens) * indexer_row_bytes();
    }

    std::uint8_t* indexer_k_data(std::uint32_t layer) {
        if (layer < indexer_k_metal.size() && indexer_k_metal[layer].valid()) {
            return static_cast<std::uint8_t*>(indexer_k_metal[layer].contents());
        }
        return layer < indexer_k.size() ? indexer_k[layer].data() : nullptr;
    }
    const std::uint8_t* indexer_k_data(std::uint32_t layer) const {
        if (layer < indexer_k_metal.size() && indexer_k_metal[layer].valid()) {
            return static_cast<const std::uint8_t*>(indexer_k_metal[layer].contents());
        }
        return layer < indexer_k.size() ? indexer_k[layer].data() : nullptr;
    }
    void* indexer_k_mtl(std::uint32_t layer) {
        return layer < indexer_k_metal.size() && indexer_k_metal[layer].valid()
                   ? indexer_k_metal[layer].native_buffer()
                   : nullptr;
    }

    bool metal_backed(std::uint32_t layer) const {
        return layer < k_metal.size() && k_metal[layer].valid();
    }
    std::uint8_t* k_data(std::uint32_t layer) {
        if (metal_backed(layer)) {
            return static_cast<std::uint8_t*>(k_metal[layer].contents());
        }
        return layer < k.size() ? k[layer].data() : nullptr;
    }
    std::uint8_t* v_data(std::uint32_t layer) {
        if (metal_backed(layer)) {
            return static_cast<std::uint8_t*>(v_metal[layer].contents());
        }
        return layer < v.size() ? v[layer].data() : nullptr;
    }
    const std::uint8_t* k_data(std::uint32_t layer) const {
        if (metal_backed(layer)) {
            return static_cast<const std::uint8_t*>(k_metal[layer].contents());
        }
        return layer < k.size() ? k[layer].data() : nullptr;
    }
    const std::uint8_t* v_data(std::uint32_t layer) const {
        if (metal_backed(layer)) {
            return static_cast<const std::uint8_t*>(v_metal[layer].contents());
        }
        return layer < v.size() ? v[layer].data() : nullptr;
    }
    void* k_mtl(std::uint32_t layer) {
        return metal_backed(layer) ? k_metal[layer].native_buffer() : nullptr;
    }
    void* v_mtl(std::uint32_t layer) {
        return metal_backed(layer) ? v_metal[layer].native_buffer() : nullptr;
    }
};

// Options for a Warm Prefix Turn through a Prefix State pool.
struct Qwen4ExpWarmOptions {
    std::uint64_t branch_id = 1;
    std::uint32_t system_prefix_len = 0;
    // Optional checkpoint right before the generation prompt's trailing
    // thinking open-tag (e.g. `<|im_start|>assistant\n` ahead of `<think>\n`)
    // so stripped-reasoning multi-turn clients reuse prior turns incrementally.
    std::uint32_t pre_think_prefix_len = 0;
    // Tokens evaluated per chunk (the coordinator's prefill chunk size).
    std::uint32_t chunk_tokens = 64;
    bool capture_turn_tip = true;
    std::function<bool()> should_abort;
};

struct Qwen4ExpWarmResult {
    std::uint32_t cache_n = 0;   // reused prefix tokens
    std::uint32_t prompt_n = 0;  // tokens actually evaluated
    std::uint32_t checkpoints_captured = 0;
    bool aborted = false;
    bool restored_from_prefix_store = false;
    double prefix_restore_ms = 0.0;
    // Full-vocabulary logits of the last evaluated token (empty on abort).
    std::vector<float> logits;
};

// Executes one SSM layer end-to-end on the CPU from bound split-GGUF weights:
// Hyper-Connections around GatedDeltaNet, then Hyper-Connections around the
// routed 256-expert MoE plus the shared expert. `streams` holds
// hyper_connection.count residual streams of width d_model.
class Qwen4ExpRunner {
public:
    explicit Qwen4ExpRunner(const weights::GgufFile& gguf);
    explicit Qwen4ExpRunner(const weights::WeightPack& pack);

    const Qwen4ExpConfig& config() const { return weights_.config(); }
    const Qwen4ExpWeights& weights() const { return weights_; }

    // Routes PLE table row reads through `cache` (the bounded, ledger-accounted
    // NVMe stream). When null (the default) rows are read directly from the
    // model file, which stays byte-identical to the uncached path. The cache
    // must outlive the runner and describe the same table geometry.
    void attach_ple_cache(PleTableCache* cache) { ple_cache_ = cache; }
    PleTableCache* ple_cache() const { return ple_cache_; }

    // Replicates one d_model hidden state into every residual stream.
    std::vector<float> initial_streams(std::span<const float> hidden) const;

    std::vector<float> eval_ssm_layer(std::uint32_t layer, std::span<const float> streams) const;

    // Full-sequence evaluation state: KV for every full-attention layer, the
    // recurrent conv/SSM state of every SSM layer, the PLE conv history and the
    // tokens already ingested (the PLE n-gram window reads them). It survives
    // between calls, so a second call on the same state is a Warm Prefix Turn.
    struct ForwardState {
        std::uint32_t max_tokens = 0;
        std::uint32_t n_tokens = 0;
        // Round K/V through F16 on append, as F16 KV Pages do. Off keeps
        // the exact F32 values.
        bool kv_f16 = false;
        std::vector<std::int32_t> tokens;
        // When set, full-attention KV lives in the shared page pool and
        // `page_table` (logical page -> physical page) addresses it; otherwise
        // it lives in the contiguous per-layer k_cache/v_cache below.
        Qwen4ExpKvPagePool* kv_pages = nullptr;
        std::vector<std::uint32_t> page_table;
        // One entry per layer; only full-attention layers use k/v and only SSM
        // layers use conv/ssm. Each is laid out for that layer's own shape.
        std::vector<std::vector<float>> k_cache;
        std::vector<std::vector<float>> v_cache;
        struct SsmState {
            std::vector<float> conv;  // [(conv_kernel-1) * qkv_dim]
            std::vector<float> state; // [n_v_heads, d_head, d_head]
        };
        std::vector<SsmState> ssm;
        std::vector<std::vector<float>> ple_conv; // [(conv_kernel-1)*ngram, hc*d]
        // Hyper-Connection streams of the last evaluated token. A Prefix
        // Checkpoint carries them so a 100% hit can run the LM head without
        // re-evaluating the tip token.
        std::vector<float> last_streams; // [hc*d]
        void reset();
    };

    ForwardState create_forward_state(std::uint32_t max_tokens) const;

    // Runs the trunk (every layer except the embedded nextn block) over
    // `tokens`, starting at `start_pos`, and returns full-vocabulary FP32 logits
    // for the last token. `state` must already hold exactly `start_pos` tokens:
    // an empty state is a Cold Prefill, a populated one continues it (a Warm
    // Prefix Turn reuses the KV Pages and SSM state). Throws
    // std::invalid_argument when the state and start_pos disagree.
    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ForwardState& state,
                                       std::uint32_t start_pos = 0) const;

    // Warm Prefix Turn variant: same as eval_logits_f32 with start_pos taken
    // from the state, and requires a non-empty prefix.
    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            ForwardState& state) const;

    // Branched Warm Prefix Turn: reuses the longest common prefix from `pool`
    // (restoring the SSM/PLE checkpoint and sharing KV Pages), evaluates only
    // the suffix, and commits the result with structural checkpoints. On abort
    // the completed KV Pages and an abort-boundary checkpoint are preserved.
    Qwen4ExpWarmResult prefill_warm(std::span<const std::int32_t> tokens,
                                    Qwen4ExpPrefixPool& pool,
                                    ForwardState& state,
                                    const Qwen4ExpWarmOptions& opts = {}) const;

    // prefill_warm + returns its last-token logits (empty when aborted).
    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Qwen4ExpPrefixPool& pool,
                                            ForwardState& state,
                                            const Qwen4ExpWarmOptions& opts = {},
                                            Qwen4ExpWarmResult* out_result = nullptr) const;

private:
    Qwen4ExpWeights weights_;

    // Large gathered tables kept as raw quant bytes across calls: the token
    // embedding and the LM head are read once instead of per token.
    mutable std::vector<std::uint8_t> token_embd_raw_;
    mutable std::vector<std::uint8_t> output_raw_;
    mutable std::uint32_t output_n_vocab_ = 0;
    mutable std::uint32_t output_n_embd_ = 0;

    const std::vector<std::uint8_t>& token_embd_raw() const;
    const std::vector<std::uint8_t>& output_raw() const;

    // Gathers `rows.size()` PLE table rows into `out` (row-major). Reads go
    // through the attached PleTableCache when present, otherwise straight from
    // the model file.
    void gather_ple_rows(std::span<const std::uint64_t> rows, std::uint32_t row_elems,
                         std::vector<float>& out) const;

    // Final Hyper-Connection mixer plus the LM head over one token's residual
    // streams.
    std::vector<float> logits_from_streams(std::span<const float> streams) const;

    PleTableCache* ple_cache_ = nullptr;
};

// Independent, deliberately naive CPU reference for one SSM layer, derived
// from the same bound weights. Used by the parity test and the live verifier.
std::vector<float> reference_ssm_layer(const Qwen4ExpWeights& w, std::uint32_t layer,
                                      std::span<const float> streams);

} // namespace m1infer::core
