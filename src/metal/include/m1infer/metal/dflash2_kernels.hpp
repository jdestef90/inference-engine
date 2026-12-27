#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// Dispatch wrapper for DFlash 2 drafting kernels (shaders/dflash2.metal).
// Supports encoding into an open command buffer or compute encoder.
class DFlash2Kernels {
public:
    DFlash2Kernels(void* device, ShaderRuntime& runtime);
    ~DFlash2Kernels();

    DFlash2Kernels(const DFlash2Kernels&) = delete;
    DFlash2Kernels& operator=(const DFlash2Kernels&) = delete;

    // Packs [num_taps, M, d_model] FP16 into [M, num_taps * d_model] FP16.
    void encode_concat_taps_f16(void* encoder_or_cb,
                                const void* taps_buf, std::size_t taps_offset,
                                void* out_buf, std::size_t out_offset,
                                std::uint32_t num_taps,
                                std::uint32_t M,
                                std::uint32_t d_model,
                                std::uint32_t src_stride_tokens = 0u);

    // Two-tap grouped dynamic causal convolution (conv_kernel_size = 2).
    // x, out: [M, dim] FP16
    // base_w: [groups, 2] FP16
    // mod_delta: [M, groups, 2] FP16
    void encode_dynamic_causal_conv2_f16(void* encoder_or_cb,
                                         const void* x_buf, std::size_t x_offset,
                                         const void* base_w_buf, std::size_t base_w_offset,
                                         const void* mod_delta_buf, std::size_t mod_delta_offset,
                                         void* out_buf, std::size_t out_offset,
                                         std::uint32_t M,
                                         std::uint32_t dim,
                                         std::uint32_t groups,
                                         bool base_per_channel = false,
                                         std::uint32_t site = 0u);

    // Writes M rows of K and V into bounded circular SWA KV ring buffers.
    void encode_swa_kv_write_f16(void* encoder_or_cb,
                                 const void* k_in_buf, std::size_t k_in_offset,
                                 const void* v_in_buf, std::size_t v_in_offset,
                                 void* k_ring_buf, std::size_t k_ring_offset,
                                 void* v_ring_buf, std::size_t v_ring_offset,
                                 std::uint32_t M,
                                 std::uint32_t kv_dim,
                                 std::uint32_t swa_window,
                                 std::uint32_t write_pos);

    // Causal GQA attention over bounded SWA KV ring buffer.
    void encode_swa_gqa_attn_f16(void* encoder_or_cb,
                                 const void* q_buf, std::size_t q_offset,
                                 const void* k_ring_buf, std::size_t k_ring_offset,
                                 const void* v_ring_buf, std::size_t v_ring_offset,
                                 void* out_buf, std::size_t out_offset,
                                 std::uint32_t M,
                                 std::uint32_t n_q_heads,
                                 std::uint32_t n_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t swa_window,
                                 std::uint32_t kv_len,
                                 std::uint32_t ring_start,
                                 float scale,
                                 bool is_causal = true);

    // Small-batch Q4_0 GEMV: Y[M, N] = X[M, K] * W[N, K]^T (M <= 8).
    void encode_gemv_batch_q4_0(void* encoder_or_cb,
                                const void* w_buf, std::size_t w_offset,
                                const void* x_buf, std::size_t x_offset,
                                void* y_buf, std::size_t y_offset,
                                std::uint32_t M,
                                std::uint32_t N,
                                std::uint32_t K,
                                bool add_to_y = false);

    // Fused output-side dynamic causal conv (site=1) + residual add straight into FP32 dst_f32.
    void encode_conv2_finish_add_f32(void* encoder_or_cb,
                                     const void* x_buf, std::size_t x_offset,
                                     const void* base_w_buf, std::size_t base_w_offset,
                                     const void* mod_delta_buf, std::size_t mod_delta_offset,
                                     void* dst_f32_buf, std::size_t dst_f32_offset,
                                     std::uint32_t M,
                                     std::uint32_t dim,
                                     std::uint32_t groups,
                                     std::uint32_t site = 1u);

    // Residual add: dst_f32[i] += float(src_f16[i]).
    void encode_add_f16_to_f32(void* encoder_or_cb,
                               void* dst_f32_buf, std::size_t dst_f32_offset,
                               const void* src_f16_buf, std::size_t src_f16_offset,
                               std::uint32_t count);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
