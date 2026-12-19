#pragma once

#include <cstddef>
#include <cstdint>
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

// Per-sublayer FP32 Hyper-Connection weights (device buffers):
//   norm_weight         [n_streams * d_model]        (gamma [d_model, n_streams])
//   down_inject_weight  [low_rank + n_streams, n_streams * d_model]  row-major
//   up_weight           [n_streams * d_model, low_rank]             row-major
// `down_inject` rows [0, low_rank) feed the SiLU gate branch; rows
// [low_rank, low_rank + n_streams) are the per-stream residual inject.
struct HyperConnectionWeights {
    const void* norm_weight = nullptr;
    const void* down_inject_weight = nullptr;
    const void* up_weight = nullptr;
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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
