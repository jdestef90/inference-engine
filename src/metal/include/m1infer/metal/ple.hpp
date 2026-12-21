#pragma once

#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// Element type of the resident PLE n-gram table (`per_layer_token_embd.weight`).
enum class PleTableType : std::uint8_t {
    F32 = 0,
    F16 = 1,
    IQ4_NL = 2,
};

// Element type of the small PLE projection weights.
enum class PleWeightType : std::uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
};

// Shape/parameter set for one PLE sublayer of `qwen4exp`.
//
// The table has one row per (head, hashed n-gram) and `embd_per_head` columns.
// Head `h` covers the n-gram order `2 + h / heads_per_ngram`, so a model with
// `ngram_size = 3` and `heads_per_ngram = 8` has 16 heads (bigrams then
// trigrams). `table_rows` is the *actual* tensor row count (the vocabulary sum
// can be smaller because the table is padded), and every lookup is clamped to
// it.
struct PleConfig {
    std::uint32_t n_heads = 0;
    std::uint32_t heads_per_ngram = 0;
    std::uint32_t ngram_size = 0;
    std::uint32_t embd_per_head = 0;
    std::uint32_t n_streams = 1;
    std::uint32_t conv_kernel = 0;
    std::uint32_t eos_token_id = 0;
    std::uint32_t table_rows = 0;
    float norm_eps = 1e-6f;
    // Width of one Hyper-Connection stream. The gate and gated-norm reduce over
    // this width, while the gather/projection use `n_embd()`. Zero means the
    // embedding width (the historical single-width behaviour).
    std::uint32_t stream_dim = 0;

    std::uint32_t n_embd() const { return n_heads * embd_per_head; }
    std::uint32_t stream_width() const { return stream_dim != 0 ? stream_dim : n_embd(); }
    std::uint32_t hc_dim() const { return n_streams * stream_width(); }
    // Tokens of conv history a chunk needs: (K - 1) * dilation.
    std::uint32_t conv_history() const {
        return conv_kernel > 0 ? (conv_kernel - 1) * ngram_size : 0;
    }
};

// Per-sequence conv history for one PLE layer: the last `conv_history()`
// rows of the normalized gated value, oldest first. Kept in FP32.
class PleConvState {
public:
    PleConvState();
    explicit PleConvState(const PleConfig& cfg);

    PleConvState(PleConvState&&) noexcept = default;
    PleConvState& operator=(PleConvState&&) noexcept = default;
    PleConvState(const PleConvState&) = delete;
    PleConvState& operator=(const PleConvState&) = delete;

    void zero();
    void copy_from(const PleConvState& src);
    PleConvState clone() const;

    const PleConfig& config() const { return cfg_; }
    void* buffer() const { return state_.native_buffer(); }
    float* ptr() const { return static_cast<float*>(state_.contents()); }
    std::size_t bytes() const { return bytes_; }

private:
    PleConfig cfg_;
    std::size_t bytes_ = 0;
    ZeroCopyBuffer state_;
};

// Metal kernels for the qwen4exp per-layer n-gram embedding (PLE) path:
// n-gram hashing, table gather, gated query/value projection, per-stream RMS
// norms, and the dilated depthwise causal conv1d. The table is resident (no
// NVMe streaming in this layer; see the Expert-Streamed PLE cache).
//
// All encode_* methods operate on opaque id<MTLBuffer> handles with byte
// offsets, like the rest of the Metal dispatch wrappers, so a whole layer can
// be batched into one command buffer.
class Ple {
public:
    explicit Ple(void* device, ShaderRuntime& runtime);
    ~Ple();

    Ple(const Ple&) = delete;
    Ple& operator=(const Ple&) = delete;

    // Creates a retained id<MTLCommandBuffer> (opaque handle).
    // Must be passed to commit_and_wait().
    void* new_command_buffer();
    void commit_and_wait(void* command_buffer);

    // Computes the hashed table row for every (head, token), head-major:
    //   rows[h * n_tokens + t]
    //
    //   tokens:        [n_tokens] u32
    //   multipliers:   [ngram_size] u64
    //   head_offsets:  [n_heads] u64
    //   head_vocab:    [n_heads] u64
    //   rows_out:      [n_heads * n_tokens] u32
    void encode_rows(void* cmd_buf,
                     const void* tokens, std::size_t tokens_offset,
                     const void* multipliers, std::size_t multipliers_offset,
                     const void* head_offsets, std::size_t head_offsets_offset,
                     const void* head_vocab, std::size_t head_vocab_offset,
                     void* rows_out, std::size_t rows_offset,
                     const PleConfig& cfg,
                     std::uint32_t n_tokens);

    // Gathers the hashed rows into the embedding matrix
    //   out[(h * embd_per_head + e) * n_tokens + t] = table[rows[h,t], e]
    //
    //   table:  [table_rows, embd_per_head] in `table_type`
    //   rows:   [n_heads * n_tokens] u32 (head-major, from encode_rows)
    //   out:    [n_embd, n_tokens] FP32
    void encode_gather(void* cmd_buf,
                       PleTableType table_type,
                       const void* table, std::size_t table_offset,
                       const void* rows, std::size_t rows_offset,
                       void* out, std::size_t out_offset,
                       const PleConfig& cfg,
                       std::uint32_t n_tokens);

    // y[o, t] = sum_i w[o, i] * x[i, t] for the projection weights.
    //
    //   w: [n_out, n_in] in `weight_type`
    //   x: [n_in, n_tokens] FP32
    //   y: [n_out, n_tokens] FP32
    void encode_matvec(void* cmd_buf,
                       PleWeightType weight_type,
                       const void* w, std::size_t w_offset,
                       const void* x, std::size_t x_offset,
                       void* y, std::size_t y_offset,
                       std::uint32_t n_in,
                       std::uint32_t n_out,
                       std::uint32_t n_tokens);

    // Computes the per-stream gate from the projected key and the HC residual:
    //   key   = per-stream RMSNorm(key)   * norm_key
    //   query = per-stream RMSNorm(x)     * norm_query
    //   s     = dot(key, query) / sqrt(n_embd)
    //   gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
    //
    //   key:        [hc_dim, n_tokens] FP32
    //   x:          [hc_dim, n_tokens] FP32
    //   norm_key:   [hc_dim] FP32
    //   norm_query: [hc_dim] FP32
    //   gate:       [n_streams, n_tokens] FP32
    void encode_gate(void* cmd_buf,
                     const void* key, std::size_t key_offset,
                     const void* x, std::size_t x_offset,
                     const void* norm_key, std::size_t norm_key_offset,
                     const void* norm_query, std::size_t norm_query_offset,
                     void* gate, std::size_t gate_offset,
                     const PleConfig& cfg,
                     std::uint32_t n_tokens);

    // Broadcasts the value over streams, scales by the gate, then normalizes:
    //   gated[t, s, d] = value[d, t] * gate[s, t]
    //   conv_in[t, s, d] = RMSNorm(gated[t, s, :]) * norm_conv[s, d]
    //
    // The outputs are token-major ([n_tokens][n_streams][stream_width]), the
    // same layout as the Hyper-Connection stream and conv buffers.
    //
    //   value:     [stream_width, n_tokens] FP32
    //   gate:      [n_streams, n_tokens] FP32
    //   norm_conv: [hc_dim] FP32
    //   gated:     [n_tokens * hc_dim] FP32 (may alias none of the inputs)
    //   conv_in:   [n_tokens * hc_dim] FP32
    void encode_gated_norm(void* cmd_buf,
                           const void* value, std::size_t value_offset,
                           const void* gate, std::size_t gate_offset,
                           const void* norm_conv, std::size_t norm_conv_offset,
                           void* gated, std::size_t gated_offset,
                           void* conv_in, std::size_t conv_in_offset,
                           const PleConfig& cfg,
                           std::uint32_t n_tokens);

    // Dilated depthwise causal conv1d + SiLU:
    //   out[t, c] = silu(sum_k w[k, c] * in[t - (K-1-k) * dilation, c])
    // Positions before the chunk come from `state` (oldest first); the state is
    // advanced to the last `conv_history()` rows of `in` afterwards.
    //
    //   in:    [n_tokens, hc_dim] FP32
    //   w:     [conv_kernel, hc_dim] in `weight_type`
    //   out:   [n_tokens, hc_dim] FP32
    void encode_conv1d(void* cmd_buf,
                       const void* in, std::size_t in_offset,
                       PleWeightType weight_type,
                       const void* w, std::size_t w_offset,
                       PleConvState& state,
                       void* out, std::size_t out_offset,
                       const PleConfig& cfg,
                       std::uint32_t n_tokens);

    // x[i] += gated[i] + conv[i] (FP32, count = hc_dim * n_tokens).
    void encode_residual_add(void* cmd_buf,
                             void* x, std::size_t x_offset,
                             const void* gated, std::size_t gated_offset,
                             const void* conv, std::size_t conv_offset,
                             std::uint32_t count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
