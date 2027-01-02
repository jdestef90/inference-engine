#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// Dispatch wrapper for LFM2 / LFM2.5 architecture-specific Metal kernels.
// Currently provides the double-gated causal depthwise short convolution
// (no SiLU, L_cache = 3 by default) with in-place rolling state updates.
class Lfm2Kernels {
public:
    static constexpr std::uint32_t kDefaultKernelWidth = 3u;
    static constexpr std::uint32_t kMaxKernelWidth = 8u;

    Lfm2Kernels(void* device, ShaderRuntime& runtime);
    ~Lfm2Kernels();

    Lfm2Kernels(const Lfm2Kernels&) = delete;
    Lfm2Kernels& operator=(const Lfm2Kernels&) = delete;

    // Bytes required for one layer's rolling FP32 conv state buffer:
    // (kernel_width - 1) * hidden_size * sizeof(float).
    static std::size_t conv_state_bytes(std::uint32_t hidden_size,
                                        std::uint32_t kernel_width = kDefaultKernelWidth);

    // Executes LFM2 double-gated causal short-conv:
    //   B, C, x_v = split(in_proj_out)   // [n_tokens, 3 * hidden_size]
    //   v         = B * x_v
    //   conv_out  = causal_conv1d(v, conv_weight, conv_state)  // no SiLU
    //   out       = C * conv_out         // [n_tokens, hidden_size]
    // Updates `conv_state` ([kernel_width - 1, hidden_size] FP32) in place.
    // `conv_weight` is [hidden_size, kernel_width] FP32 (row-major, oldest tap at k=0).
    // `encoder_or_cb` may be either an id<MTLCommandBuffer> or an active
    // id<MTLComputeCommandEncoder>.
    void encode_shortconv(void* encoder_or_cb,
                          const void* in_proj_buf,
                          std::size_t in_proj_offset,
                          const void* conv_weight_buf,
                          std::size_t conv_weight_offset,
                          void* conv_state_buf,
                          std::size_t conv_state_offset,
                          void* out_buf,
                          std::size_t out_offset,
                          std::uint32_t hidden_size,
                          std::uint32_t n_tokens,
                          std::uint32_t kernel_width = kDefaultKernelWidth,
                          bool io_is_f16 = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
