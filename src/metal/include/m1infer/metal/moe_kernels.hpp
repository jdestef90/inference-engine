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
// (pool_id = 0) or the Prefill Staging Ring (pool_id = 1). A pool_id > 1
// marks a non-resident expert, which the GPU router finalize reports as a
// miss instead of dispatching an invalid read.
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

    // GPU router finalize: consumes `candidates` (top-k selected from the
    // router logits by the top-k shader), writes expert ids and softmax
    // weights, resolves each routed expert to its slot-table row offset into
    // `topk_slots`, and writes 1 to `miss_flag` when any routed expert is not
    // resident (slot table pool_id > 1). All of it runs on the GPU, so a
    // fully cache-hit layer needs no router-logits readback.
    void encode_router_finalize(void* command_buffer,
                                const void* candidates_buf,
                                std::size_t candidates_offset,
                                const void* logits_buf,
                                std::size_t logits_offset,
                                const void* slot_table_buf,
                                std::size_t slot_table_offset,
                                void* topk_ids_buf,
                                std::size_t topk_ids_offset,
                                void* topk_weights_buf,
                                std::size_t topk_weights_offset,
                                void* topk_slots_buf,
                                std::size_t topk_slots_offset,
                                void* miss_flag_buf,
                                std::size_t miss_flag_offset,
                                std::uint32_t num_experts,
                                std::uint32_t top_k,
                                bool renormalize,
                                std::uint32_t active_k = 0u);

    // Single-dispatch fused MoE router (#339): computes router logits
    // (W * x * logit_scale), deterministic top-k selection (ties broken by
    // smaller expert ID), softmax/renormalization, and optional slot-table
    // resolution + per-token miss_flag[0..num_tokens-1] for E <= 512,
    // top_k <= 16, M = 1..8.
    void encode_router_fused(void* command_buffer,
                             const void* router_w_buf,
                             std::size_t router_w_offset,
                             const void* x_buf,
                             std::size_t x_offset,
                             const void* slot_table_buf,
                             std::size_t slot_table_offset,
                             void* topk_ids_buf,
                             std::size_t topk_ids_offset,
                             void* topk_weights_buf,
                             std::size_t topk_weights_offset,
                             void* topk_slots_buf,
                             std::size_t topk_slots_offset,
                             void* miss_flag_buf,
                             std::size_t miss_flag_offset,
                             void* out_logits_buf,
                             std::size_t out_logits_offset,
                             std::uint32_t num_tokens,
                             std::uint32_t num_experts,
                             std::uint32_t d_model,
                             std::uint32_t top_k,
                             bool renormalize = true,
                             std::uint32_t active_k = 0u,
                             bool x_is_f16 = true,
                             bool w_is_f16 = false,
                             float logit_scale = 1.0f);

    // Experimental gather-GEMM isolation benchmark selector (#220).
    enum class GemmBenchKernel : std::uint8_t {
        GateUpBaseline = 0,   // production moe_gate_up_gemm (two K loops)
        GateUpFusedAStage = 1, // moe_gate_up_gemm_fused_a (one gathered A stage)
        Down = 2,             // production moe_down_gemm
        GateUp32h = 3,        // 32x64x32 half-MMA moe_gate_up_gemm_32h (#367)
        Down32h = 4,          // 32x64x32 half-MMA moe_down_gemm_32h (#367)
    };

    // Isolation benchmark selector for the M=1 decode MoE GEMV kernels (#226).
    enum class GemvBenchKernel : std::uint8_t {
        GateUp = 0,     // production moe_gate_up_gemv
        DownReduce = 1, // production moe_down_reduce_gemv
    };

    // Encodes only the selected M=1 decode MoE GEMV kernel with the exact same
    // buffer bindings, params, and dispatch geometry as encode_moe_forward's
    // decode branch, so gate_up and down_reduce can be GPU-timestamped in
    // isolation (#226).
    void encode_moe_gemv_bench(void* command_buffer,
                               GemvBenchKernel kernel,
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
                               void* h_buf,
                               std::size_t h_offset,
                               void* out_buf,
                               std::size_t out_offset,
                               std::uint32_t num_experts,
                               std::uint32_t top_k,
                               std::uint32_t d_model,
                               std::uint32_t d_ff_exp,
                               bool x_is_f16 = true,
                               bool out_is_f16 = true,
                               const void* topk_slots_buf = nullptr,
                               std::size_t topk_slots_offset = 0,
                               bool cache_is_soa = false);

    // Experimental entry point (#220): encodes only the gather-GEMM dispatch
    // selected by `kernel`, against routing scratch (sorted_pairs, tile_info,
    // indirect args) already populated by a prior encode_moe_forward on the
    // same scratch buffer. Expert binning and the token reduction stay out of
    // the timed region, so this times the GEMM alone. `h_buf` is the gate/up
    // output and the down input; `y_buf` is the down output. Weights must be
    // resident (no streaming) for the duration.
    void encode_moe_gemm_bench(void* command_buffer,
                               GemmBenchKernel kernel,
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
                               const void* topk_weights_buf,
                               std::size_t topk_weights_offset,
                               void* h_buf,
                               std::size_t h_offset,
                               void* y_buf,
                               std::size_t y_offset,
                               void* scratch_buf,
                               std::size_t scratch_offset,
                               std::uint32_t num_tokens,
                               std::uint32_t num_experts,
                               std::uint32_t top_k,
                               std::uint32_t d_model,
                               std::uint32_t d_ff_exp,
                               bool x_is_f16 = true,
                               bool cache_is_soa = false);

    // `wtype` is the gate/up quant; `down_wtype` is the down-projection
    // quant (they differ in e.g. Gemma-4-26B-A4B IQ3_S gate_up + IQ4_NL down).
    // `topk_slots_buf`, when non-null, holds GPU-resolved slot-table entries
    // per routed expert (from encode_router_finalize) and is used instead of
    // indexing `slot_table_buf` by `topk_ids_buf`.
    // `force_prefill` keeps a one-token prefill chunk on the gather-GEMM path
    // instead of the decode GEMV, so a prompt's arithmetic does not depend on
    // how it was split (#180). Decode never sets it.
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
                            bool out_is_f16 = true,
                            const void* topk_slots_buf = nullptr,
                            std::size_t topk_slots_offset = 0,
                            bool force_prefill = false,
                            bool cache_is_soa = false,
                            bool skip_reduce = false,
                            const void* reduce_ids_buf = nullptr,
                            std::size_t reduce_ids_offset = 0,
                            // Prefill gather-GEMM only (#365): Prefill Staging
                            // Ring (pool_id=1) slots are in coalesced SoA layout,
                            // independent of `cache_is_soa` for Expert Cache
                            // (pool_id=0) slots. Default false (AoS staging).
                            bool staging_is_soa = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
