#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// Explicit BF16 boundary primitives (ticket #63).
//
// BF16 tensors are stored as raw 16-bit words; conversion is always requested
// explicitly (round-to-nearest-even) so no path silently type-puns a BF16
// tensor as F16. Matmul consumes BF16 inputs and accumulates in FP32.
class Bf16Kernels {
public:
    Bf16Kernels(void* device, ShaderRuntime& runtime);
    ~Bf16Kernels();

    Bf16Kernels(const Bf16Kernels&) = delete;
    Bf16Kernels& operator=(const Bf16Kernels&) = delete;

    // out_bf16[i] = round_to_nearest_even(src_f32[i])
    void f32_to_bf16(void* cmd_buf,
                     const void* src_f32,
                     std::size_t src_offset,
                     void* dst_bf16,
                     std::size_t dst_offset,
                     std::uint32_t count);

    // out_f32[i] = exact widen(src_bf16[i])
    void bf16_to_f32(void* cmd_buf,
                     const void* src_bf16,
                     std::size_t src_offset,
                     void* dst_f32,
                     std::size_t dst_offset,
                     std::uint32_t count);

    // C[M, N] (FP32) = A[M, K] (BF16) * B[K, N] (BF16), FP32 accumulation.
    void matmul(void* cmd_buf,
                const void* a_bf16,
                std::size_t a_offset,
                const void* b_bf16,
                std::size_t b_offset,
                void* c_f32,
                std::size_t c_offset,
                std::uint32_t M,
                std::uint32_t N,
                std::uint32_t K);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
