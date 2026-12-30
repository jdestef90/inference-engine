#pragma once

// Helpers every family runner needs: 256-byte scratch alignment, tensor
// binding from a weight pool, quantized linear encoding and shader-library
// options. One definition shared by the five families instead of a verbatim
// copy per runner.

#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

namespace m1infer::core {

inline constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

// The pinned-dense weight buffer of a model pool: Ram-Resident pools expose
// buffer(), Expert-Streamed pools dense_buffer().
template <typename Pool>
const auto& runner_pool_buffer(const Pool& pool) {
    if constexpr (requires { pool.dense_buffer(); }) {
        return pool.dense_buffer();
    } else {
        return pool.buffer();
    }
}

template <typename Pool>
TensorSlice require_tensor(const Pool& pool,
                           std::string_view name,
                           std::string_view owner = "Runner") {
    const auto* tv = pool.find_tensor(name);
    if (tv == nullptr) {
        throw std::runtime_error(std::string(owner) + ": missing required tensor '" +
                                 std::string(name) + "'");
    }
    TensorSlice s;
    s.mtl_buffer = runner_pool_buffer(pool).native_buffer();
    s.offset = tv->buffer_offset;
    s.qtype = to_metal_quant(tv->descriptor.type, owner);
    for (int i = 0; i < 4; ++i) {
        s.ne[i] = tv->descriptor.dims[i];
    }
    return s;
}

template <typename Pool>
bool has_tensor(const Pool& pool, std::string_view name) {
    return pool.find_tensor(name) != nullptr;
}

inline void encode_linear(metal::DenseKernels& kernels,
                          void* cmd_buf,
                          const TensorSlice& w,
                          const void* x_buf,
                          std::size_t x_offset,
                          void* y_buf,
                          std::size_t y_offset,
                          std::uint32_t M,
                          bool x_is_f16 = true,
                          bool y_is_f16 = true,
                          bool force_gemm = false) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_linear(cmd_buf, w.qtype, w.mtl_buffer, w.offset, x_buf, x_offset, y_buf,
                          y_offset, M, N, K, x_is_f16, y_is_f16, force_gemm);
}

inline void encode_linear_add(metal::DenseKernels& kernels,
                              void* cmd_buf,
                              const TensorSlice& w,
                              const void* x_buf,
                              std::size_t x_offset,
                              void* y_buf,
                              std::size_t y_offset,
                              void* tmp_buf,
                              std::size_t tmp_offset,
                              std::uint32_t M,
                              bool x_is_f16 = true,
                              bool y_is_f16 = true,
                              bool force_gemm = false) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_linear_add(cmd_buf, w.qtype, w.mtl_buffer, w.offset, x_buf, x_offset, y_buf,
                              y_offset, tmp_buf, tmp_offset, M, N, K, x_is_f16, y_is_f16,
                              force_gemm);
}

// Fuse several projections that read the same x into one dispatch (M == 1
// decode only; the kernel falls back to sequential dispatches otherwise).
// force_gemm keeps a prefill chunk on the tiled GEMM for every M, so a
// prompt's arithmetic does not depend on how it was split (#108).
inline void encode_linear_multi(metal::DenseKernels& kernels,
                                void* cmd_buf,
                                const TensorSlice* w,
                                const std::size_t* y_offsets,
                                std::uint32_t n,
                                void* y_buf,
                                const void* x_buf,
                                std::size_t x_offset,
                                std::uint32_t M,
                                bool x_is_f16 = true,
                                bool y_is_f16 = true,
                                bool force_gemm = false) {
    if (force_gemm) {
        for (std::uint32_t i = 0; i < n; ++i) {
            encode_linear(kernels, cmd_buf, w[i], x_buf, x_offset, y_buf, y_offsets[i], M,
                          x_is_f16, y_is_f16, true);
        }
        return;
    }
    metal::DenseKernels::LinearProjectionSpec specs[4]{};
    for (std::uint32_t i = 0; i < n; ++i) {
        specs[i] = {w[i].qtype, w[i].mtl_buffer, w[i].offset, y_buf, y_offsets[i],
                    static_cast<std::uint32_t>(w[i].ne[1])};
    }
    kernels.encode_linear_multi(cmd_buf, x_buf, x_offset, M,
                                static_cast<std::uint32_t>(w[0].ne[0]), specs, n, x_is_f16,
                                y_is_f16);
}

inline bool can_fuse_rmsnorm_linear(const TensorSlice* w,
                                    std::uint32_t n,
                                    std::uint32_t M,
                                    bool force_gemm = false) {
    if (force_gemm || M == 0u || M > 8u || n == 0u) {
        return false;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        // Measured on M1: fused RMSNorm+GEMV only matches/beats unfused
        // encode_rmsnorm + encode_linear when the projection is Q8_0, fits
        // in the threadgroup SRAM staging buffer (M * K <= 4096), and is not
        // a huge vocab head (N <= 32768). K-quants (Q6_K/Q4_K/Q5_K/IQ4_XS)
        // and wide/multi-token projections stay on the faster 55-60 GB/s
        // unfused path.
        if (w[i].qtype != metal::QuantType::Q8_0) {
            return false;
        }
        if (w[i].ne[1] > 32768u || static_cast<std::uint64_t>(M) * w[i].ne[0] > 4096ULL) {
            return false;
        }
    }
    return true;
}

inline void encode_rmsnorm_linear(metal::DenseKernels& kernels,
                                  void* cmd_buf,
                                  const TensorSlice& w,
                                  const void* x_buf,
                                  std::size_t x_offset,
                                  const TensorSlice& norm_w,
                                  const void* res_buf,
                                  std::size_t res_offset,
                                  void* y_buf,
                                  std::size_t y_offset,
                                  std::uint32_t M,
                                  float eps,
                                  float weight_offset = 0.0f,
                                  float residual_scale = 1.0f,
                                  bool x_is_f16 = true,
                                  bool norm_w_is_f16 = false,
                                  bool res_is_f16 = true,
                                  bool y_is_f16 = true,
                                  bool has_norm_weight = true,
                                  bool has_residual = false) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_rmsnorm_linear(cmd_buf, w.qtype, w.mtl_buffer, w.offset, x_buf, x_offset,
                                  norm_w.mtl_buffer, norm_w.offset, res_buf, res_offset,
                                  y_buf, y_offset, M, N, K, eps, weight_offset, residual_scale,
                                  x_is_f16, norm_w_is_f16, res_is_f16, y_is_f16,
                                  has_norm_weight, has_residual);
}

// Runner options all carry a shader directory and the cache toggle.
template <typename Options>
metal::ShaderLibraryOptions make_shader_options(const Options& opts) {
    metal::ShaderLibraryOptions slo;
    slo.shader_dir = opts.shader_dir;
    slo.no_shader_cache = opts.no_shader_cache;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    if (slo.shader_dir.empty()) {
        slo.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        slo.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
    }
#endif
    return slo;
}

} // namespace m1infer::core
