#pragma once

#include <m1infer/metal/dense_kernels.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

enum class MoEActivation : std::uint8_t {
    SwiGLU = 0, // silu(gate) * up     (qwen35moe)
    GeGLU = 1,  // gelu_tanh(gate) * up (gemma4)
};

// Slot-indirection entry for a routed expert in either the Expert Cache
// (pool_id = 0) or the Prefill Staging Ring (pool_id = 1).
struct MoEExpertSlot {
    std::uint32_t pool_id;    // 0 = Expert Cache, 1 = Prefill Staging Ring
    std::uint32_t slot_index; // slot index within the selected pool
};
static_assert(sizeof(MoEExpertSlot) == 8, "MoEExpertSlot must be 8 bytes");

// Dispatch wrapper for the Fused MoE Top-k Gather-GEMM kernel (ADR-0004).
// Reads expert weights directly from Expert Cache and Prefill Staging Ring
// slots via slot_table indirection, replacing MUL_MAT_ID's 3-kernel sequence.
class MoEKernels {
public:
    MoEKernels(void* device, ShaderRuntime& runtime);
    ~MoEKernels();

    MoEKernels(const MoEKernels&) = delete;
    MoEKernels& operator=(const MoEKernels&) = delete;

    // Returns minimum scratch buffer size in bytes required for encode_moe_forward.
    static std::size_t scratch_bytes(std::uint32_t num_tokens,
                                     std::uint32_t num_experts,
                                     std::uint32_t top_k,
                                     std::uint32_t d_model,
                                     std::uint32_t d_ff_exp);

    // `wtype` is the gate/up quant; `down_wtype` is the down-projection
    // quant (they differ in e.g. Gemma-4-26B-A4B IQ3_S gate_up + IQ4_NL down).
    void encode_moe_forward(void* command_buffer,
                            QuantType wtype,
                            QuantType down_wtype,
                            MoEActivation activation,
                            const void* expert_cache_buf,
                            std::size_t expert_cache_offset,
                            const void* staging_ring_buf,
                            std::size_t staging_ring_offset,
                            const void* slot_table_buf,
                            std::size_t slot_table_offset,
                            std::size_t slot_stride_bytes,
                            std::size_t gate_offset_in_slot,
                            std::size_t up_offset_in_slot,
                            std::size_t down_offset_in_slot,
                            const void* down_scale_buf,
                            std::size_t down_scale_offset,
                            const void* x_buf,
                            std::size_t x_offset,
                            const void* topk_ids_buf,
                            std::size_t topk_ids_offset,
                            const void* topk_weights_buf,
                            std::size_t topk_weights_offset,
                            void* out_buf,
                            std::size_t out_offset,
                            void* scratch_buf,
                            std::size_t scratch_offset,
                            std::uint32_t num_tokens,
                            std::uint32_t num_experts,
                            std::uint32_t top_k,
                            std::uint32_t d_model,
                            std::uint32_t d_ff_exp,
                            bool x_is_f16 = true,
                            bool out_is_f16 = true);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
