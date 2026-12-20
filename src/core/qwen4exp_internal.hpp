// Internal helpers shared by the qwen4exp runner, SSM layer and
// full-attention layer. Not installed and not part of the public core API.
#pragma once

#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace m1infer::core {

constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

// Quantized linear over F16 activations: y = W * x with W stored [N, K].
inline void encode_linear(metal::DenseKernels& kernels,
                          void* cmd,
                          const TensorSlice& w,
                          const void* x_buf,
                          std::size_t x_offset,
                          void* y_buf,
                          std::size_t y_offset,
                          std::uint32_t M,
                          bool y_is_f16 = true,
                          std::string_view context = "qwen4exp") {
    if (w.mtl_buffer == nullptr) {
        throw std::runtime_error(std::string(context) + ": missing required tensor");
    }
    kernels.encode_linear(cmd, w.qtype, w.mtl_buffer, w.offset, x_buf, x_offset, y_buf,
                          y_offset, M, static_cast<std::uint32_t>(w.ne[1]),
                          static_cast<std::uint32_t>(w.ne[0]), /*x_is_f16=*/true, y_is_f16);
}

} // namespace m1infer::core
