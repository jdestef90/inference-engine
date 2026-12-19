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
// Around a sublayer the primitive:
//   1. mixes the streams into one sublayer input (width connection),
//   2. RMS-normalizes it and applies the sublayer's norm weight,
//   3. injects a low-rank (down -> up) correction back into every stream,
//   4. adds the sublayer output scaled by the per-stream depth connection.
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
//   norm_weight [d_model]
//   down_weight [low_rank, d_model]  row-major
//   up_weight   [n_streams * d_model, low_rank]  row-major
//   width       [n_streams]
//   depth       [n_streams]
struct HyperConnectionWeights {
    const void* norm_weight = nullptr;
    const void* down_weight = nullptr;
    const void* up_weight = nullptr;
    const void* width = nullptr;
    const void* depth = nullptr;
};

// Fused M1 Metal Hyper-Connection mixing (half-precision streams).
class HyperConnection {
public:
    HyperConnection(void* device, ShaderRuntime& runtime);
    ~HyperConnection();

    HyperConnection(const HyperConnection&) = delete;
    HyperConnection& operator=(const HyperConnection&) = delete;

    // Phase 1, before the sublayer: mixes `streams_f16` ([n_streams, d_model])
    // into `sublayer_input_f16` ([d_model]). The streams are not modified.
    void mix(void* cmd_buf,
             const HyperConnectionConfig& cfg,
             const HyperConnectionWeights& weights,
             const void* streams_f16,
             void* sublayer_input_f16);

    // Phase 2, after the sublayer: recomputes the normalized input, applies the
    // low-rank injection and updates the streams in place:
    //   streams[s][d] += depth[s] * sublayer_out[d] + up(down(norm(mix(streams))))[s][d]
    // `sublayer_out_f16` is [d_model].
    void update(void* cmd_buf,
                const HyperConnectionConfig& cfg,
                const HyperConnectionWeights& weights,
                void* streams_f16,
                const void* sublayer_out_f16);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
