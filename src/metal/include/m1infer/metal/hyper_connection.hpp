#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// 4-stream Hyper-Connection (`qwen4exp.hyper_connection.count` /
// `qwen4exp.hyper_connection.low_rank`).
//
// The residual stream is `n_streams` parallel copies of width `d_model`.
// Around a sublayer the primitive (the model math established in #70):
//   1. grouped RMSNorm over d_model per stream, times the per-stream gamma,
//   2. a low-rank SiLU branch and a sigmoid gate produce the mixed input,
//   3. the residual update adds the sublayer output scaled by
//      `2 * sigmoid(inject[s])`.
// The same primitive serves both the attention and the FFN sublayer; each
// supplies its own weights.
struct HyperConnectionConfig {
    std::uint32_t n_streams = 4;
    std::uint32_t d_model = 2048;
    std::uint32_t low_rank = 256;
    float norm_eps = 1e-6f;

    std::uint32_t stream_elems() const { return n_streams * d_model; }
};

// Element type of the `down_inject` / `up` weight buffers. Q8_0 keeps the
// weights in their native quantized form (32 values per 34-byte block: an F16
// scale followed by 32 int8 quants) and dequantizes in the kernel. The values
// are identical to dequantizing on the host, so results are unchanged; only
// the 4x smaller streamed footprint differs. `norm_weight` is always FP32.
enum class HyperConnectionWeightType { F32, Q8_0 };

// Per-sublayer Hyper-Connection weights (device buffers):
//   norm_weight         [n_streams * d_model]        (gamma [d_model, n_streams])
//   down_inject_weight  [low_rank + n_streams, n_streams * d_model]  row-major
//   up_weight           [n_streams * d_model, low_rank]             row-major
// `down_inject` rows [0, low_rank) feed the SiLU gate branch; rows
// [low_rank, low_rank + n_streams) are the per-stream residual inject.
// With Q8_0 the two matrices use the same row-major layout in blocks of 32
// values, so each row starts at a 34-byte block boundary.
struct HyperConnectionWeights {
    const void* norm_weight = nullptr;
    const void* down_inject_weight = nullptr;
    const void* up_weight = nullptr;
    HyperConnectionWeightType weight_type = HyperConnectionWeightType::F32;
    std::size_t norm_weight_offset = 0;
    std::size_t down_inject_weight_offset = 0;
    std::size_t up_weight_offset = 0;
};

// Fused M1 Metal Hyper-Connection mixing (half-precision streams).
class HyperConnection {
public:
    HyperConnection(void* device, ShaderRuntime& runtime);
    ~HyperConnection();

    HyperConnection(const HyperConnection&) = delete;
    HyperConnection& operator=(const HyperConnection&) = delete;

    // Phase 1, before the sublayer: computes the mixed sublayer input
    //   sublayer_input[d] = mean_s xn[s][d] * sigmoid(up * silu(down * xn))[s][d]
    // from `streams_f16` ([n_streams, d_model]) into `sublayer_input_f16`
    // ([d_model]). The streams are not modified.
    // `streams_offset` / `sublayer_input_offset` are byte offsets into the
    // respective buffers, so a caller can address one token inside a
    // [n_tokens, n_streams * d_model] residual buffer without an extra copy.
    void mix(void* cmd_buf,
             const HyperConnectionConfig& cfg,
             const HyperConnectionWeights& weights,
             const void* streams_f16,
             void* sublayer_input_f16,
             std::size_t streams_offset = 0,
             std::size_t sublayer_input_offset = 0);

    // Same result as mix(), with the silu -> up -> mix tail fused into one wide
    // kernel: three compute dispatches instead of five. Every phase keeps its
    // accumulation order, so the output is bitwise identical. The fused tail
    // covers n_streams <= 4 and low_rank <= 2048; outside that geometry it
    // falls back to the multi-kernel path transparently. (Fusing the whole
    // primitive into one threadgroup was measured 8x slower: one GPU core
    // cannot saturate weight bandwidth.)
    void mix_fused(void* cmd_buf,
                   const HyperConnectionConfig& cfg,
                   const HyperConnectionWeights& weights,
                   const void* streams_f16,
                   void* sublayer_input_f16,
                   std::size_t streams_offset = 0,
                   std::size_t sublayer_input_offset = 0);

    // Phase 2, after the sublayer: recomputes the normalized input and injects
    // the sublayer output into every stream in place:
    //   streams[s][d] += sublayer_out[d] * (2 * sigmoid(inject[s]))
    // `sublayer_out_f16` is [d_model].
    void update(void* cmd_buf,
                const HyperConnectionConfig& cfg,
                const HyperConnectionWeights& weights,
                void* streams_f16,
                const void* sublayer_out_f16,
                std::size_t streams_offset = 0,
                std::size_t sublayer_out_offset = 0);

    // Same result as update(), computed by one fused kernel (one compute
    // dispatch instead of three). The kernel runs a single 1024-thread
    // threadgroup with barrier-separated phases and keeps each phase's
    // accumulation order, so the output is bitwise identical. It covers
    // n_streams <= 4 and low_rank <= 2048; outside that geometry, or on a GPU
    // whose pipeline cannot run 1024 threads, it falls back to update().
    void update_fused(void* cmd_buf,
                      const HyperConnectionConfig& cfg,
                      const HyperConnectionWeights& weights,
                      void* streams_f16,
                      const void* sublayer_out_f16,
                      std::size_t streams_offset = 0,
                      std::size_t sublayer_out_offset = 0);

    // Same result as update(), but reuses the normalized input and low-rank
    // inject computed by the immediately preceding mix()/mix_fused()/mix_batch()
    // on this connection.
    // Valid only when the streams buffer (and offset) and n_tokens are unchanged
    // since that mix (and n_tokens <= kMaxBatchTile, so scratch still holds the
    // full tile). Throws if no matching mix is pending. The arithmetic is
    // identical to update()/update_batch(): the same values are read, not
    // recomputed.
    static constexpr std::uint32_t kMaxBatchTile = 128;

    void update_from_mix(void* cmd_buf,
                         const HyperConnectionConfig& cfg,
                         const HyperConnectionWeights& weights,
                         void* streams_f16,
                         const void* sublayer_out_f16,
                         std::size_t streams_offset = 0,
                         std::size_t sublayer_out_offset = 0,
                         std::uint32_t n_tokens = 1);

    // Batched Phase 1 for prefill (`n_tokens >= 1`): computes the mixed sublayer
    // input for `n_tokens` contiguous tokens:
    //   streams_f16        [n_tokens, n_streams * d_model]
    //   sublayer_input_f16 [n_tokens, d_model]
    // For n_tokens == 1 delegates to mix_fused(). For n_tokens > 1 tiles in
    // bounded scratch and routes `down` / `up` through tiled GEMM (Q8_0 or F32).
    void mix_batch(void* cmd_buf,
                   const HyperConnectionConfig& cfg,
                   const HyperConnectionWeights& weights,
                   const void* streams_f16,
                   void* sublayer_input_f16,
                   std::uint32_t n_tokens,
                   std::size_t streams_offset = 0,
                   std::size_t sublayer_input_offset = 0);

    // Batched Phase 2 for prefill (`n_tokens >= 1`): recomputes the normalized
    // input and injects `sublayer_out_f16` into `streams_f16` in place for
    // `n_tokens` contiguous tokens. For n_tokens == 1 delegates to
    // update_fused(). For n_tokens > 1 tiles in bounded scratch and routes
    // `down` through tiled GEMM (Q8_0 or F32).
    void update_batch(void* cmd_buf,
                      const HyperConnectionConfig& cfg,
                      const HyperConnectionWeights& weights,
                      void* streams_f16,
                      const void* sublayer_out_f16,
                      std::uint32_t n_tokens,
                      std::size_t streams_offset = 0,
                      std::size_t sublayer_out_offset = 0);

    // Optional Memory Ledger hooks tracking `scratch` buffer growth/release.
    // Replacing or clearing hooks releases any previously accounted bytes
    // through the old release hook first.
    void set_ledger_hooks(std::function<void(std::size_t)> on_reserve,
                          std::function<void(std::size_t)> on_release);
    std::size_t scratch_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
