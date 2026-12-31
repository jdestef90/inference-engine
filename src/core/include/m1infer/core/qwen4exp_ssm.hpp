#pragma once

#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace m1infer::core {

struct Qwen4ExpSsmLayerOptions {
    // Tokens per run; scratch is sized for this once at construction.
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    // Optional caller-owned ledger-tracked scratch buffer (e.g. a shared
    // ScratchHeap). When non-null, the layer allocates no internal scratch
    // buffers; `external_scratch_bytes` must be >= required_scratch_bytes().
    void* external_scratch = nullptr;
    void* external_scratch_contents = nullptr;
    std::size_t external_scratch_offset = 0;
    std::size_t external_scratch_bytes = 0;
};

// One SSM layer's resident Metal weight views. Every slice points into a
// Metal buffer; the dense slices keep their GGUF orientation
// (ne[0] = input width, ne[1] = output rows).
struct Qwen4ExpSsmLayerWeights {
    // Hyper-Connection around attention and around the FFN (FP32 weights).
    metal::HyperConnectionWeights hc_attn;
    metal::HyperConnectionWeights hc_ffn;

    // GatedDeltaNet projections.
    TensorSlice attn_qkv_gate;  // [d_model, qkv_dim + inner]
    // The gate rows of attn_qkv_gate, addressed as their own [d_model, inner]
    // matrix so the projection can land in a contiguous [n_tokens, inner]
    // buffer instead of interleaving gate with qkv per token row.
    TensorSlice attn_gate;
    TensorSlice ssm_beta_alpha; // [d_model, 2 * n_v_heads] (beta first, then alpha)
    // The alpha rows of ssm_beta_alpha, addressed as their own [d_model, n_v]
    // matrix so beta and alpha each land in a contiguous [n_tokens, n_v] buffer.
    TensorSlice ssm_alpha;
    TensorSlice ssm_conv1d;     // [qkv_dim, conv_kernel] F32
    TensorSlice ssm_a;         // [n_v_heads] F32
    TensorSlice ssm_dt_bias;    // [n_v_heads] F32
    TensorSlice ssm_norm;      // [d_head] F32
    TensorSlice ssm_out;       // [inner, d_model]

    // 256-expert routed MoE plus the shared expert.
    TensorSlice router;        // [d_model, n_experts]
    TensorSlice shexp_gate_inp; // [d_model]
    TensorSlice shexp_gate;     // [d_model, shared_ff]
    TensorSlice shexp_up;       // [d_model, shared_ff]
    TensorSlice shexp_down;     // [shared_ff, d_model]
    // Resolved from this layer's own tensors: never assume layer 0's types.
    Qwen4ExpExpertLayout expert_layout;
};

// Where this layer's routed experts currently live. The runner fills the slot
// table (one entry per expert) before the layer is encoded; the layer itself
// only reads it through MoE slot indirection.
struct Qwen4ExpExpertResidency {
    const void* expert_cache = nullptr;
    std::size_t expert_cache_offset = 0;
    const void* staging_ring = nullptr;
    std::size_t staging_ring_offset = 0;
    const void* slot_table = nullptr;
    std::size_t slot_table_offset = 0;
    std::size_t slot_stride_bytes = 0;
    // Optional per-expert down-projection scale (null when unweighted).
    const void* down_scale = nullptr;
    std::size_t down_scale_offset = 0;
    // True when Expert Cache slots are repacked in-RAM into SoA layout (#351/#352).
    bool cache_is_soa = false;
    // True when Prefill Staging Ring (pool_id=1) slots are repacked in-RAM
    // into coalesced SoA layout on background I/O workers (#365/#366).
    bool staging_is_soa = false;

    // Expert-streaming seam. `prepare_experts` is called once the CPU routing
    // stage has produced this layer's routed expert ids (with duplicates): the
    // runner resolves each into the slot table, admitting misses into the
    // Expert Cache or the Prefill Staging Ring and starting NVMe loads.
    // `wait_experts` blocks until those loads land and must be called after the
    // shared-expert work is encoded/committed but before the MoE dispatch, so
    // the I/O overlaps with shared-expert GPU execution. Either may be empty
    // when the caller keeps every expert resident.
    std::function<void(std::span<const std::uint32_t>)> prepare_experts;
    std::function<void()> wait_experts;

    // Optional deferred-commit seam for single-token decode. When set, the
    // layer commits its FFN command buffer asynchronously and hands it (with
    // its profiler stage name) to this callback instead of waiting on it. The
    // caller must reap it after a later wait on the same command queue. This
    // removes one CPU<->GPU round trip per layer; the math is unchanged.
    std::function<void(void*, std::string_view)> defer_ffn_commit;

    // Optional ReplaySSM undo-log recording slices for speculative verify (#308).
    // When `replay_undo.buffer != nullptr`, the SSM layer invokes
    // `GatedDeltaNet::forward_verify_record` instead of `forward_offset`.
    GdnUndoLogSlice replay_undo;
    GdnQkvExtraSlice replay_qkv_extra;

    // Optional decode-only MoE active-expert pruning (#274/#355).
    // When null or disabled, all k_train experts run (lossless default).
    const MoeTopKConfig* moe_topk = nullptr;
    std::uint32_t n_layers = 0u;

    // Optional async GPU-event I/O overlap and inter-layer command-buffer
    // joining seams (decode & small-M verify M <= 8). When provided:
    //   - `take_joined_cmd()` hands back any uncommitted Phase-2 command buffer
    //     from layer l-1 so layer l's Phase 1 appends into the same CB.
    //   - `set_joined_cmd(cmd)` stores layer l's uncommitted Phase-2 CB so
    //     layer l+1's Phase 1 can append into it.
    //   - `pending_io_event()` returns 0 when all routed experts hit in cache,
    //     or the MTLSharedEvent value signaled by the I/O worker after NVMe
    //     pread + background SoA repacking completes.
    //   - `encode_io_wait(cmd, ev)` encodes a GPU-side wait on `ev` without
    //     blocking the CPU.
    //   - `is_expert_missed(eid)` returns true iff `eid` is being streamed in
    //     the current layer's async I/O batch (enabling Wave 1 hit overlap on M=1).
    std::function<void(void*&, void*&)> take_joined_cmd_enc;
    std::function<void(void*, void*)> set_joined_cmd_enc;
    std::function<std::uint64_t()> pending_io_event;
    std::function<void(void*, std::uint64_t)> encode_io_wait;
    std::function<std::uint64_t(void*)> encode_wave_signal;
    std::function<void(void*, std::uint64_t)> encode_wave_wait;
    std::function<bool(std::uint32_t)> is_expert_missed;
    std::function<void()> on_split_wave_dispatch;
};

// Executes one qwen4exp SSM layer on Metal, reusing the existing kernels:
//
//   Hyper-Connection mix (attn)
//     -> GatedDeltaNet projection + recurrence
//     -> SSM output projection
//     -> Hyper-Connection update (attn)
//     -> Hyper-Connection mix (ffn)
//     -> router (CPU top-k, the documented final stage)
//     -> shared expert
//     -> routed MoE gather-GEMM
//     -> Hyper-Connection update (ffn)
//
// The residual streams are F16 [n_tokens, n_streams * d_model] and are updated
// in place. The CPU tracer remains the oracle: this layer composes the same
// kernels the Attention layer does and adds no new kernel.
class Qwen4ExpSsmLayer {
public:
    Qwen4ExpSsmLayer(const Qwen4ExpConfig& cfg,
                     metal::DenseKernels& kernels,
                     metal::GatedDeltaNet& gdn,
                     metal::MoEKernels& moe,
                     metal::HyperConnection& hc,
                     const Qwen4ExpSsmLayerOptions& opts = {});
    ~Qwen4ExpSsmLayer();

    Qwen4ExpSsmLayer(const Qwen4ExpSsmLayer&) = delete;
    Qwen4ExpSsmLayer& operator=(const Qwen4ExpSsmLayer&) = delete;

    std::uint32_t max_chunk_tokens() const;
    // Bytes required in an external shared scratch buffer (includes GDN conv + WY
    // scratch and MoE scratch, aliased across Phase 1 and Phase 2).
    static std::size_t required_scratch_bytes(const Qwen4ExpConfig& cfg,
                                              std::uint32_t max_chunk_tokens);
    // Bytes of internal scratch owned by this layer (0 when using external scratch).
    std::size_t owned_scratch_bytes() const;

    // Runs the layer over `n_tokens` tokens in place on `streams_f16`.
    // `ssm_state` carries the strict FP32 conv/recurrent state across calls,
    // exactly like GatedDeltaNetState. The routed experts referenced by the
    // slot table must already be resident in `residency`.
    void run(const Qwen4ExpSsmLayerWeights& weights,
             metal::GatedDeltaNetState& ssm_state,
             void* streams_f16,
             std::uint32_t n_tokens,
             const Qwen4ExpExpertResidency& residency,
             std::uint32_t layer = 0,
             std::uint32_t start_pos = 0);

    // True when `n_tokens` and `router_qtype` satisfy the fused GPU router
    // constraints required for single-submission deferred-miss chaining (#350).
    bool can_fuse_router(std::uint32_t n_tokens, metal::QuantType router_qtype) const;

    // Encodes this SSM layer into caller-owned command buffer `cmd` using the
    // persistent GPU slot table (`residency.slot_table`) and fused GPU router,
    // with no commit or host wait (#350). `miss_flag_buf` receives per-token
    // miss flags [0..n_tokens-1] (1 when any expert k < active_k is absent).
    void encode_deferred_miss(void* cmd,
                              const Qwen4ExpSsmLayerWeights& weights,
                              metal::GatedDeltaNetState& ssm_state,
                              void* streams_f16,
                              std::uint32_t n_tokens,
                              const Qwen4ExpExpertResidency& residency,
                              void* topk_ids_buf,
                              std::size_t topk_ids_offset,
                              void* topk_weights_buf,
                              std::size_t topk_weights_offset,
                              void* topk_slots_buf,
                              std::size_t topk_slots_offset,
                              void* miss_flag_buf,
                              std::size_t miss_flag_offset,
                              std::uint32_t active_k = 0u,
                              bool is_open_encoder = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::core
