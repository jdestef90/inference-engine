#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace m1infer::metal {

class ShaderRuntime;

enum class QuantType : std::uint8_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_K = 3,
    Q5_K = 4,
    Q6_K = 5,
    IQ4_XS = 6,
    IQ4_NL = 7,
    IQ3_S = 8,
    Q5_0 = 9,
    Q4_0 = 10,
};

// Number of QuantType values. Per-format pipeline tables index by the raw
// enum value, so size them with this instead of a literal.
inline constexpr std::uint32_t kQuantTypeCount = 11;
static_assert(static_cast<std::uint32_t>(QuantType::Q4_0) + 1u == kQuantTypeCount,
              "kQuantTypeCount must cover every QuantType");

// Single source of truth for QuantType display name, shader suffix, and block
// geometry across kernels, core helpers, and tests.
struct QuantTypeInfo {
    const char* name;          // Display name, e.g. "Q5_0"
    const char* suffix;        // Lowercase shader suffix, e.g. "q5_0"
    std::uint32_t block_size;  // Elements per block (1 for F32/F16)
    std::uint32_t block_bytes; // Bytes per block
};

constexpr QuantTypeInfo quant_type_info(QuantType t) {
    switch (t) {
        case QuantType::F32:    return {"F32", "f32", 1u, 4u};
        case QuantType::F16:    return {"F16", "f16", 1u, 2u};
        case QuantType::Q8_0:   return {"Q8_0", "q8_0", 32u, 34u};
        case QuantType::Q4_K:   return {"Q4_K", "q4_k", 256u, 144u};
        case QuantType::Q5_K:   return {"Q5_K", "q5_k", 256u, 176u};
        case QuantType::Q6_K:   return {"Q6_K", "q6_k", 256u, 210u};
        case QuantType::IQ4_XS: return {"IQ4_XS", "iq4_xs", 256u, 136u};
        case QuantType::IQ4_NL: return {"IQ4_NL", "iq4_nl", 32u, 18u};
        case QuantType::IQ3_S:  return {"IQ3_S", "iq3_s", 256u, 110u};
        case QuantType::Q5_0:   return {"Q5_0", "q5_0", 32u, 22u};
        case QuantType::Q4_0:   return {"Q4_0", "q4_0", 32u, 18u};
    }
    return {"UNKNOWN", "", 0u, 0u};
}

constexpr const char* quant_type_name(QuantType t) {
    return quant_type_info(t).name;
}

constexpr const char* quant_type_suffix(QuantType t) {
    return quant_type_info(t).suffix;
}

constexpr std::uint32_t quant_block_size(QuantType t) {
    return quant_type_info(t).block_size;
}

constexpr std::uint32_t quant_block_bytes(QuantType t) {
    return quant_type_info(t).block_bytes;
}

constexpr std::size_t quant_row_bytes(QuantType t, std::uint32_t K) {
    const auto info = quant_type_info(t);
    if (info.block_size == 0u) return 0u;
    return (static_cast<std::size_t>(K) / info.block_size) * info.block_bytes;
}

struct TopKCandidate {
    float logit;
    std::uint32_t token_id;
};
static_assert(sizeof(TopKCandidate) == 8, "TopKCandidate must be 8 bytes");

// RAII wrapper around id<MTLDevice> so pure C++20 callers (and tests)
// can acquire the default M1 Metal device without Objective-C++.
class MetalDevice {
public:
    MetalDevice();
    ~MetalDevice();

    MetalDevice(const MetalDevice&) = delete;
    MetalDevice& operator=(const MetalDevice&) = delete;
    MetalDevice(MetalDevice&& other) noexcept;
    MetalDevice& operator=(MetalDevice&& other) noexcept;

    void* handle() const noexcept { return device_; }

private:
    void* device_ = nullptr;
};

// Dispatch wrapper for dense quantized Metal GEMM/GEMV and core transformer
// kernels (RMSNorm, RoPE, SwiGLU, GeGLU, residual add, GPU top-k pre-filter).
//
// All encode_* methods accept an opaque id<MTLCommandBuffer> (from
// new_command_buffer()) and opaque id<MTLBuffer> handles (e.g., from
// ZeroCopyBuffer::native_buffer()) with byte offsets, allowing callers to
// batch an entire transformer layer into one command buffer.
class DenseKernels {
public:
    DenseKernels(void* device, ShaderRuntime& runtime);
    ~DenseKernels();

    DenseKernels(const DenseKernels&) = delete;
    DenseKernels& operator=(const DenseKernels&) = delete;

    // Creates a retained id<MTLCommandBuffer> (opaque handle).
    // Must be passed to commit_and_wait(), commit_async(), or release_command_buffer().
    void* new_command_buffer();
    void commit_and_wait(void* command_buffer);
    void commit_async(void* command_buffer);
    void wait_completed(void* command_buffer);
    void release_command_buffer(void* command_buffer);

    // Same as commit_and_wait()/wait_completed(), but return the command
    // buffer's own GPU execution time in milliseconds (GPUEndTime -
    // GPUStartTime) for stage attribution. Returns 0 when the buffer is null.
    double commit_and_wait_gpu_ms(void* command_buffer);
    double wait_completed_gpu_ms(void* command_buffer);

    // Optional shared compute encoder for batching all layer dispatches
    // without per-op encoder barriers.
    void* begin_compute_encoder(void* command_buffer);
    // Concurrent compute encoder (MTLDispatchTypeConcurrent). Callers MUST
    // emit encode_barrier() between dependent dispatches (RAW/WAR/WAW hazards).
    void* begin_concurrent_compute_encoder(void* command_buffer);
    void end_compute_encoder(void* encoder);

    // Per-encoder GPU timestamps (ticket #221). This GPU samples counter
    // sample buffers only at compute-pass boundaries (MTLCounterSamplingPoint-
    // AtStageBoundary), never per dispatch, so a phase is one compute encoder
    // carrying a timestamp at its start and end. Everything here is inert
    // (null or no-op) when the device lacks the timestamp counter set or
    // stage-boundary sampling.
    static constexpr std::uint32_t kNoSampleIndex = ~std::uint32_t{0};

    bool supports_gpu_timestamps() const;

    // Creates a retained timestamp sample buffer for `sample_count` samples.
    // Returns nullptr when unsupported. Pass it back to
    // release_timestamp_sample_buffer() (or keep it for the process lifetime).
    void* new_timestamp_sample_buffer(std::uint32_t sample_count);
    void release_timestamp_sample_buffer(void* sample_buffer);

    // Like begin_compute_encoder(), but the pass writes a timestamp to
    // `sample_buffer` at its start (start_index) and end (end_index). Pass
    // kNoSampleIndex to skip either. Falls back to begin_compute_encoder()
    // when sample_buffer is null.
    void* begin_sampled_compute_encoder(void* command_buffer, void* sample_buffer,
                                        std::uint32_t start_index, std::uint32_t end_index);
    void* begin_sampled_concurrent_compute_encoder(void* command_buffer, void* sample_buffer,
                                                   std::uint32_t start_index,
                                                   std::uint32_t end_index);

    // Resolves `sample_count` timestamps (nanoseconds on the GPU clock) after
    // the command buffer completed. Entries the GPU did not write are 0.
    std::vector<std::uint64_t> resolve_timestamp_sample_buffer(void* sample_buffer,
                                                              std::uint32_t sample_count);

    // Cross-encoder ordering for sampled phase passes: a fence updated at the
    // end of one compute pass and waited at the start of the next orders their
    // aliased memory traffic without an extra command buffer.
    void* new_fence();
    void release_fence(void* fence);
    void update_fence(void* encoder, void* fence);
    void wait_fence(void* encoder, void* fence);

    // Vectorized decode GEMV: y = W * x, where W is [N, K] row-major in `wtype`,
    // x is [K] (F16 if x_is_f16, else F32), y is [N] (F16 if y_is_f16, else F32).
    void encode_gemv(void* command_buffer,
                     QuantType wtype,
                     const void* w_buf,
                     std::size_t w_offset,
                     const void* x_buf,
                     std::size_t x_offset,
                     void* y_buf,
                     std::size_t y_offset,
                     std::uint32_t N,
                     std::uint32_t K,
                     bool x_is_f16 = true,
                     bool y_is_f16 = true);

    // Weight-reusing small-batch GEMV: Y = X * W^T, where W is [N, K] row-major
    // in `wtype`, X is [M, K] row-major, Y is [M, N] row-major (1 <= M <= 16).
    // M=1..8 run gemv_batch_* (keeping every row bit-identical to M=1);
    // M=9..16 run the zero-smem kernel_mul_mv_mma_* kernels for supported types.
    void encode_gemv_batch(void* command_buffer,
                           QuantType wtype,
                           const void* w_buf,
                           std::size_t w_offset,
                           const void* x_buf,
                           std::size_t x_offset,
                           void* y_buf,
                           std::size_t y_offset,
                           std::uint32_t M,
                           std::uint32_t N,
                           std::uint32_t K,
                           bool x_is_f16 = true,
                           bool y_is_f16 = true,
                           bool add_to_y = false);

    // Zero-shared-memory simdgroup_matrix MMA kernel for small batch widths
    // (2 <= M <= 16): Y = X * W^T (or Y += X * W^T when add_to_y is true).
    // Supports Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F32, and F16.
    void encode_mul_mv_mma(void* command_buffer,
                           QuantType wtype,
                           const void* w_buf,
                           std::size_t w_offset,
                           const void* x_buf,
                           std::size_t x_offset,
                           void* y_buf,
                           std::size_t y_offset,
                           std::uint32_t M,
                           std::uint32_t N,
                           std::uint32_t K,
                           bool x_is_f16 = true,
                           bool y_is_f16 = true,
                           bool add_to_y = false);

    // One projection of a same-input multi-GEMV batch.
    struct LinearProjectionSpec {
        QuantType wtype;
        const void* w_buf;
        std::size_t w_offset;
        void* y_buf;
        std::size_t y_offset;
        std::uint32_t N;
    };

    // Same-input multi-projection GEMV: for each projection p,
    // Y_p = W_p * x with W_p [N_p, K] and the same x [K]. Fuses the
    // dispatches into one launch so they share the x reads and the
    // dispatch/tail overhead. Only the M == 1 decode path is fused; other
    // shapes (or mixed weight types) fall back to sequential encode_linear.
    // Every projection must use the same wtype in `projections`.
    void encode_linear_multi(void* command_buffer,
                             const void* x_buf,
                             std::size_t x_offset,
                             std::uint32_t M,
                             std::uint32_t K,
                             const LinearProjectionSpec* projections,
                             std::uint32_t n_projections,
                             bool x_is_f16 = true,
                             bool y_is_f16 = true);

    // Tiled prefill GEMM: C = A * W^T, where A is [M, K] row-major,
    // W is [N, K] row-major in `wtype`, C is [M, N] row-major.
    //
    // The default kernel uses a 128x64x32 tile with software-pipelined K
    // staging and function-constant specialization of K, N, the layout flags
    // and the M tile; the host keeps a 64-row M tile for M <= 64 so small-M
    // occupancy is unchanged (#118).
    //
    // half_mma selects the experimental half-operand MMA path for Q8_0
    // (#116): activations and dequantized weights are staged as half and
    // multiplied on the half matrix unit with FP32 accumulation in ascending
    // K order. It is ignored for every other format, and the default (false)
    // keeps the original kernel. The flag stays until the new path wins on
    // both throughput and parity.
    // Perf diagnostic only (#53): dispatches the bare simdgroup_float8x8
    // accumulation loop (no staging) so a benchmark can measure the
    // matrix-unit issue rate in isolation.
    void encode_gemm_mma_peak(void* command_buffer,
                              void* out_buf,
                              std::uint32_t iters,
                              std::uint32_t n_threadgroups);

    void encode_gemm(void* command_buffer,
                     QuantType wtype,
                     const void* w_buf,
                     std::size_t w_offset,
                     const void* a_buf,
                     std::size_t a_offset,
                     void* c_buf,
                     std::size_t c_offset,
                     std::uint32_t M,
                     std::uint32_t N,
                     std::uint32_t K,
                     bool a_is_f16 = true,
                     bool c_is_f16 = true,
                     bool half_mma = false);

    // Unified linear dispatch: 1 <= M <= 16 -> encode_gemv_batch (M=1..8 keep
    // bit-identical GEMV; M=9..16 use zero-smem kernel_mul_mv_mma), M > 16 ->
    // encode_gemm. force_gemm runs the tiled GEMM for any M (including M<=16)
    // so a prefill chunk's arithmetic does not depend on its size.
    void encode_linear(void* command_buffer,
                       QuantType wtype,
                       const void* w_buf,
                       std::size_t w_offset,
                       const void* x_buf,
                       std::size_t x_offset,
                       void* y_buf,
                       std::size_t y_offset,
                       std::uint32_t M,
                       std::uint32_t N,
                       std::uint32_t K,
                       bool x_is_f16 = true,
                       bool y_is_f16 = true,
                       bool force_gemm = false);

    // Fused linear + residual accumulate: y = y + W * x (in-place on y).
    // Uses the fused add epilogue (flags bit 2) on active quant types
    // (Q8_0, Q4_K, Q5_K, Q6_K) for M <= 16 && !force_gemm; falls back to
    // encode_linear(tmp) + barrier + encode_residual_add(y, tmp, y) otherwise.
    void encode_linear_add(void* command_buffer,
                           QuantType wtype,
                           const void* w_buf,
                           std::size_t w_offset,
                           const void* x_buf,
                           std::size_t x_offset,
                           void* y_buf,
                           std::size_t y_offset,
                           void* tmp_buf,
                           std::size_t tmp_offset,
                           std::uint32_t M,
                           std::uint32_t N,
                           std::uint32_t K,
                           bool x_is_f16 = true,
                           bool y_is_f16 = true,
                           bool force_gemm = false);

    // FP32-precision RMSNorm over [rows, dim]:
    // out[r, i] = (x[r, i] * rsqrt(mean(x[r, :]^2) + eps)) * (weight[i] + weight_offset)
    // Handles standard RMSNorm (weight_offset = 0.0f), Gemma4 (1 + weight)
    // (weight_offset = 1.0f), and per-head Q/K norm (rows = num_tokens * num_heads, dim = head_dim).
    void encode_rmsnorm(void* command_buffer,
                        const void* x_buf,
                        std::size_t x_offset,
                        const void* weight_buf,
                        std::size_t weight_offset_bytes,
                        void* out_buf,
                        std::size_t out_offset,
                        std::uint32_t rows,
                        std::uint32_t dim,
                        float eps,
                        float weight_offset = 0.0f,
                        bool x_is_f16 = true,
                        bool weight_is_f16 = false,
                        bool out_is_f16 = true,
                        bool has_weight = true);

    // Fused RMSNorm + elementwise multiply (or sigmoid gate multiply):
    // out[r, i] = (x[r, i] * rsqrt(mean(x[r, :]^2) + eps)) * (weight[i] + weight_offset) * g
    // where g = sigmoid(mul[r, i]) if sigmoid_mul else mul[r, i].
    void encode_rmsnorm_mul(void* command_buffer,
                            const void* x_buf,
                            std::size_t x_offset,
                            const void* weight_buf,
                            std::size_t weight_offset_bytes,
                            const void* mul_buf,
                            std::size_t mul_offset,
                            void* out_buf,
                            std::size_t out_offset,
                            std::uint32_t rows,
                            std::uint32_t dim,
                            float eps,
                            float weight_offset = 0.0f,
                            bool x_is_f16 = true,
                            bool weight_is_f16 = false,
                            bool mul_is_f16 = true,
                            bool out_is_f16 = true,
                            bool has_weight = true,
                            bool sigmoid_mul = false);

    // True if `wtype` has a fused [residual_add +] RMSNorm + linear kernel (#338)
    // for M = 1..8 (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL).
    static bool supports_rmsnorm_linear(QuantType wtype);

    // Fused [residual_add +] RMSNorm + small-M (1..8) quantized linear projection (#338).
    // Computes: y = norm(x + residual_scale * res) * W^T
    void encode_rmsnorm_linear(void* command_buffer,
                               QuantType wtype,
                               const void* W_buf,
                               std::size_t W_offset,
                               const void* x_buf,
                               std::size_t x_offset,
                               const void* norm_w_buf,
                               std::size_t norm_w_offset,
                               const void* res_buf,
                               std::size_t res_offset,
                               void* y_buf,
                               std::size_t y_offset,
                               std::uint32_t M,
                               std::uint32_t N,
                               std::uint32_t K,
                               float eps,
                               float weight_offset = 0.0f,
                               float residual_scale = 1.0f,
                               bool x_is_f16 = true,
                               bool norm_w_is_f16 = false,
                               bool res_is_f16 = true,
                               bool y_is_f16 = true,
                               bool has_norm_weight = true,
                               bool has_residual = false);

    // Encodes a GPU blit of `bytes` from `src_buffer` at `src_offset` into a
    // fresh host-visible staging buffer on `command_buffer`, then commits and
    // waits it and returns the copied bytes. Must be encoded into the SAME
    // command buffer as the producing work: MTLHeap aliasing is resolved per
    // command buffer, so a separate blit buffer can map the address to a
    // different alias and read stale data. Consumes `command_buffer`.
    std::vector<std::uint8_t> readback(void* command_buffer, const void* src_buffer,
                                      std::size_t src_offset, std::size_t bytes);

    // FP32-precision RoPE over [num_tokens, num_heads, head_dim] (in-place or out-of-place):
    // Supports standard interleaved (is_neox = false) and NeoX split-half (is_neox = true),
    // partial rotary (rot_dim <= head_dim), and per-token positions buffer (or pos_offset + tok_idx
    // when positions_buf == nullptr).
    void encode_rope(void* command_buffer,
                     const void* x_buf,
                     std::size_t x_offset,
                     void* out_buf,
                     std::size_t out_offset,
                     const void* positions_buf,
                     std::size_t positions_offset,
                     std::uint32_t num_tokens,
                     std::uint32_t num_heads,
                     std::uint32_t head_dim,
                     std::uint32_t rot_dim,
                     std::uint32_t pos_offset,
                     float freq_base,
                     float freq_scale = 1.0f,
                     bool is_neox = true,
                     bool io_is_f16 = true,
                     std::uint32_t freq_dim = 0,
                     const void* freq_factors_buf = nullptr,
                     std::size_t freq_factors_offset = 0);

    // SwiGLU: out[i] = silu(gate[i]) * up[i] (FP32 internal math).
    void encode_swiglu(void* command_buffer,
                       const void* gate_buf,
                       std::size_t gate_offset,
                       const void* up_buf,
                       std::size_t up_offset,
                       void* out_buf,
                       std::size_t out_offset,
                       std::uint32_t count,
                       bool io_is_f16 = true);

    // GeGLU: out[i] = gelu_tanh(gate[i]) * up[i] (FP32 internal math).
    void encode_geglu(void* command_buffer,
                      const void* gate_buf,
                      std::size_t gate_offset,
                      const void* up_buf,
                      std::size_t up_offset,
                      void* out_buf,
                      std::size_t out_offset,
                      std::uint32_t count,
                      bool io_is_f16 = true);

    // Execution/memory barrier between dependent dispatches in the same
    // compute encoder (e.g. an in-place elementwise op reading a buffer a
    // preceding dispatch just wrote).
    void encode_barrier(void* command_buffer);
    // Like encode_barrier(), but a no-op unless `command_buffer` is an
    // already-open MTLDispatchTypeConcurrent compute encoder.
    void encode_barrier_if_concurrent(void* command_buffer);

    // Final-logit softcapping (Gemma): out[i] = cap * tanh(x[i] / cap), in place.
    void encode_softcap(void* command_buffer,
                        void* x_buf,
                        std::size_t x_offset,
                        std::uint32_t count,
                        float cap,
                        bool io_is_f16 = false);

    // Residual add: out[i] = a[i] + scale * b[i] (FP32 internal math).
    // When `b_is_f32` is true with `io_is_f16` true, `b` is read as FP32 while
    // `a` and `out` remain FP16 (single rounding when draining FP32 accumulators).
    void encode_residual_add(void* command_buffer,
                             const void* a_buf,
                             std::size_t a_offset,
                             const void* b_buf,
                             std::size_t b_offset,
                             void* out_buf,
                             std::size_t out_offset,
                             std::uint32_t count,
                             float scale = 1.0f,
                             bool io_is_f16 = true,
                             bool b_is_f32 = false);

    // Embedding lookup: dequantizes rows `token_ids[0..n_tokens)` from `embd_buf`
    // ([vocab_size, n_embd] row-major in `wtype`) into `out_buf` ([n_tokens, n_embd]).
    void encode_embed_lookup(void* command_buffer,
                             QuantType wtype,
                             const void* embd_buf,
                             std::size_t embd_offset,
                             const void* token_ids_buf,
                             std::size_t token_ids_offset,
                             void* out_buf,
                             std::size_t out_offset,
                             std::uint32_t n_tokens,
                             std::uint32_t n_embd,
                             bool out_is_f16 = true);

    // Splits interleaved [n_tokens, n_heads, 2 * d_head] (Q, gate) into
    // q_out [n_tokens, n_heads, d_head] and gate_out [n_tokens, n_heads, d_head].
    void encode_deinterleave_q_gate(void* command_buffer,
                                    const void* q_gate_buf,
                                    std::size_t q_gate_offset,
                                    void* q_out_buf,
                                    std::size_t q_out_offset,
                                    void* gate_out_buf,
                                    std::size_t gate_out_offset,
                                    std::uint32_t n_tokens,
                                    std::uint32_t n_heads,
                                    std::uint32_t d_head,
                                    bool io_is_f16 = true);

    // Sigmoid gating multiply: out[i] = x[i] * sigmoid(gate[i]) (FP32 internal math).
    void encode_sigmoid_mul(void* command_buffer,
                            const void* x_buf,
                            std::size_t x_offset,
                            const void* gate_buf,
                            std::size_t gate_offset,
                            void* out_buf,
                            std::size_t out_offset,
                            std::uint32_t count,
                            bool io_is_f16 = true);

    // Per-row sigmoid scale: out[row, i] = x[row, i] * sigmoid(scales[row]),
    // where scales is FP32 [rows]. Used for the qwen35moe shared-expert gate.
    void encode_row_sigmoid_scale_mul(void* command_buffer,
                                      const void* x_buf,
                                      std::size_t x_offset,
                                      const void* scales_buf,
                                      std::size_t scales_offset,
                                      void* out_buf,
                                      std::size_t out_offset,
                                      std::uint32_t rows,
                                      std::uint32_t dim,
                                      bool io_is_f16 = true);

    // Per-column bias add: out[row, i] = x[row, i] + bias[i], where bias is [dim]
    // (F16 if bias_is_f16, else F32). Used for architectures with Q/K/V biases (qwen2).
    void encode_bias_add(void* command_buffer,
                         const void* x_buf,
                         std::size_t x_offset,
                         const void* bias_buf,
                         std::size_t bias_offset,
                         void* out_buf,
                         std::size_t out_offset,
                         std::uint32_t rows,
                         std::uint32_t dim,
                         bool io_is_f16 = true,
                         bool bias_is_f16 = false);

    // GPU top-k pre-filter: selects exact top-k (1 <= k <= 256) candidates
    // sorted descending by logit (ties broken by smaller token_id).
    // Returns at most k * 8 <= 2048 bytes in out_candidates_buf.
    // scratch_buf must have at least topk_scratch_bytes(vocab_size, k) bytes.
    static std::size_t topk_scratch_bytes(std::uint32_t vocab_size, std::uint32_t k);

    // Copies candidates[0].token_id (the GPU top-1) into `out_token_ids_buf`
    // so a chained consumer (e.g. the next MTP draft step's embedding lookup)
    // reads it on-GPU with no CPU round-trip (ticket #27).
    void encode_extract_top1_token(void* command_buffer,
                                   const void* candidates_buf,
                                   std::size_t candidates_offset,
                                   void* out_token_ids_buf,
                                   std::size_t out_offset);

    void encode_topk(void* command_buffer,
                     const void* logits_buf,
                     std::size_t logits_offset,
                     void* out_candidates_buf,
                     std::size_t out_offset,
                     void* scratch_buf,
                     std::size_t scratch_offset,
                     std::uint32_t vocab_size,
                     std::uint32_t k,
                     bool logits_are_f16 = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
