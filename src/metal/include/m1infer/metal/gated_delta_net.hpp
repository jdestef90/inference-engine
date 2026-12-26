#pragma once

#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// Activation applied to the output gate after RMSNorm. Qwen3.5 uses SiLU;
// Qwen4's tracer (and reference graph) uses sigmoid on the same GDN recurrence.
enum class GdnGateActivation : std::uint32_t {
    Silu = 0,
    Sigmoid = 1,
};

struct GatedDeltaNetConfig {
    std::uint32_t n_k_heads = 16;
    std::uint32_t n_v_heads = 32;
    std::uint32_t d_head = 128;
    std::uint32_t conv_kernel = 4;
    float norm_eps = 1e-6f;
    float l2_eps = 1e-12f;
    float q_scale = 0.0f; // 0.0f = 1.0f / sqrt(d_head)
    bool ssm_a_is_log = true; // true: a_exp = -exp(ssm_a); false: a_exp = ssm_a (GGUF)
    GdnGateActivation gate_activation = GdnGateActivation::Silu;
    // Qwen3-Next repeats Q/K up to n_v_heads before the GDN op, so the
    // effective v->k mapping is vh / (n_v_heads / n_k_heads) rather than the
    // modulo mapping used by Qwen3.5/Qwen4. Default false keeps those exact.
    bool kv_head_repeat_interleave = false;

    std::uint32_t qkv_dim() const {
        return (2 * n_k_heads + n_v_heads) * d_head;
    }
    std::uint32_t inner_size() const {
        return n_v_heads * d_head;
    }
    std::uint32_t conv_history_len() const {
        return conv_kernel > 0 ? (conv_kernel - 1) : 0;
    }
};

// Strict FP32 recurrent + conv1d state for GatedDeltaNet (ADR-0002, ADR-0004).
// Supports exact Prefix Checkpoint save/restore at arbitrary chunk boundaries.
class GatedDeltaNetState {
public:
    explicit GatedDeltaNetState(const GatedDeltaNetConfig& cfg);

    GatedDeltaNetState(GatedDeltaNetState&&) noexcept = default;
    GatedDeltaNetState& operator=(GatedDeltaNetState&&) noexcept = default;
    GatedDeltaNetState(const GatedDeltaNetState&) = delete;
    GatedDeltaNetState& operator=(const GatedDeltaNetState&) = delete;

    void zero();
    void copy_from(const GatedDeltaNetState& src);
    GatedDeltaNetState clone() const;

    const GatedDeltaNetConfig& config() const { return cfg_; }
    void* conv_buffer() const { return conv_state_.native_buffer(); }
    void* ssm_buffer() const { return ssm_state_.native_buffer(); }
    float* conv_ptr() const { return static_cast<float*>(conv_state_.contents()); }
    float* ssm_ptr() const { return static_cast<float*>(ssm_state_.contents()); }
    std::size_t conv_bytes() const { return conv_bytes_; }
    std::size_t ssm_bytes() const { return ssm_bytes_; }

private:
    GatedDeltaNetConfig cfg_;
    std::size_t conv_bytes_ = 0;
    std::size_t ssm_bytes_ = 0;
    ZeroCopyBuffer conv_state_;
    ZeroCopyBuffer ssm_state_;
};

// Fused chunkwise GatedDeltaNet hybrid-SSM scan for M1 GPU (ADR-0004).
// Processes both multi-token prefill chunks and single-token decode steps,
// maintaining strict FP32 recurrent/conv1d state.
class GatedDeltaNet {
public:
    explicit GatedDeltaNet(void* device, ShaderRuntime& runtime);
    ~GatedDeltaNet();

    GatedDeltaNet(const GatedDeltaNet&) = delete;
    GatedDeltaNet& operator=(const GatedDeltaNet&) = delete;

    // Encodes causal conv1d+SiLU + Q/K L2-norm + chunkwise delta-rule recurrence
    // + RMSNorm + SiLU(gate) output onto `cmd_buf` (id<MTLCommandBuffer>).
    //
    // Shapes:
    //   qkv_f16:            [n_tokens, qkv_dim] (half)
    //   alpha_f16:          [n_tokens, n_v_heads] (half)
    //   beta_f16:           [n_tokens, n_v_heads] (half)
    //   gate_f16:           [n_tokens, inner_size] (half)
    //   conv_weight_f32:    [qkv_dim, conv_kernel] (float)
    //   ssm_a_f32:          [n_v_heads] (float)
    //   ssm_dt_bias_f32:    [n_v_heads] (float)
    //   ssm_norm_weight_f32:[d_head] (float)
    //   out_f16:            [n_tokens, inner_size] (half)
    void forward(void* cmd_buf,
                 const GatedDeltaNetConfig& cfg,
                 void* qkv_f16,
                 void* alpha_f16,
                 void* beta_f16,
                 void* gate_f16,
                 void* conv_weight_f32,
                 void* ssm_a_f32,
                 void* ssm_dt_bias_f32,
                 void* ssm_norm_weight_f32,
                 GatedDeltaNetState& state,
                 void* out_f16,
                 std::uint32_t n_tokens);

    // Size helpers for callers supplying external scratch buffers.
    static std::size_t conv_scratch_bytes(const GatedDeltaNetConfig& cfg,
                                          std::uint32_t n_tokens);
    static std::size_t wy_scratch_bytes(const GatedDeltaNetConfig& cfg,
                                        std::uint32_t n_tokens);

    // Current size of the internal fallback conv scratch buffer (stays 16 bytes
    // when callers supply external conv scratch).
    std::size_t owned_conv_scratch_bytes() const;

    void forward_offset(void* cmd_buf,
                        const GatedDeltaNetConfig& cfg,
                        void* qkv_f16, std::size_t qkv_offset,
                        void* alpha_f16, std::size_t alpha_offset,
                        void* beta_f16, std::size_t beta_offset,
                        void* gate_f16, std::size_t gate_offset,
                        const void* conv_weight_f32, std::size_t conv_weight_offset,
                        const void* ssm_a_f32, std::size_t ssm_a_offset,
                        const void* ssm_dt_bias_f32, std::size_t ssm_dt_bias_offset,
                        const void* ssm_norm_weight_f32, std::size_t ssm_norm_offset,
                        GatedDeltaNetState& state,
                        void* out_f16, std::size_t out_offset,
                        std::uint32_t n_tokens,
                        void* wy_scratch_buf = nullptr,
                        std::size_t wy_scratch_offset = 0,
                        std::size_t wy_scratch_capacity = 0,
                        void* conv_scratch_buf = nullptr,
                        std::size_t conv_scratch_offset = 0,
                        std::size_t conv_scratch_capacity = 0);

    // Speculative-verify forward pass that additionally records compact
    // per-token (k_n, delta, exp_g) undo logs for ReplaySSM-style rollback.
    // Keeps normal forward()/forward_offset() completely untouched (zero cost
    // when speculative decoding is inactive).
    void forward_verify_record(void* cmd_buf,
                               const GatedDeltaNetConfig& cfg,
                               void* qkv_f16, std::size_t qkv_offset,
                               void* alpha_f16, std::size_t alpha_offset,
                               void* beta_f16, std::size_t beta_offset,
                               void* gate_f16, std::size_t gate_offset,
                               const void* conv_weight_f32, std::size_t conv_weight_offset,
                               const void* ssm_a_f32, std::size_t ssm_a_offset,
                               const void* ssm_dt_bias_f32, std::size_t ssm_dt_bias_offset,
                               const void* ssm_norm_weight_f32, std::size_t ssm_norm_offset,
                               GatedDeltaNetState& state,
                               void* out_f16, std::size_t out_offset,
                               std::uint32_t n_tokens,
                               void* undo_log_buf,
                               std::size_t k_log_offset,
                               std::size_t delta_log_offset,
                               std::size_t g_log_offset,
                               void* conv_scratch_buf = nullptr,
                               std::size_t conv_scratch_offset = 0,
                               std::size_t conv_scratch_capacity = 0,
                               void* qkv_extra_buf = nullptr,
                               std::size_t qkv_extra_offset = 0);

    // Unwinds `state.ssm_buffer()` from `n_verify` back to `accepted`
    // (0 <= accepted <= n_verify) in a single coalesced pass using the undo
    // log recorded by forward_verify_record().
    void rollback_inverse(void* cmd_buf,
                          const GatedDeltaNetConfig& cfg,
                          GatedDeltaNetState& state,
                          void* undo_log_buf,
                          std::size_t k_log_offset,
                          std::size_t delta_log_offset,
                          std::size_t g_log_offset,
                          std::uint32_t n_verify,
                          std::uint32_t accepted);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
