#include <m1infer/core/qwen4exp_attention.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace m1infer::core {

namespace {

constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

std::string tensor_shape(const TensorSlice& t) {
    return "[" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + "]";
}

void require_tensor_2d(const TensorSlice& t,
                       std::uint64_t ne0,
                       std::uint64_t ne1,
                       std::string_view name) {
    if (t.mtl_buffer == nullptr) {
        throw std::runtime_error("Qwen4ExpFullAttentionLayer: missing required tensor '" +
                                 std::string(name) + "'");
    }
    if (t.ne[0] != ne0 || t.ne[1] != ne1) {
        throw std::runtime_error(
            "Qwen4ExpFullAttentionLayer: tensor '" + std::string(name) + "' has shape " +
            tensor_shape(t) + ", expected [" + std::to_string(ne0) + ", " +
            std::to_string(ne1) + "]");
    }
}

void require_tensor_1d(const TensorSlice& t, std::uint64_t ne0, std::string_view name) {
    if (t.mtl_buffer == nullptr) {
        throw std::runtime_error("Qwen4ExpFullAttentionLayer: missing required tensor '" +
                                 std::string(name) + "'");
    }
    if (t.ne[0] != ne0) {
        throw std::runtime_error("Qwen4ExpFullAttentionLayer: tensor '" + std::string(name) +
                                 "' has length " + std::to_string(t.ne[0]) + ", expected " +
                                 std::to_string(ne0));
    }
}

// Quantized linear over F16 activations: y = W * x with W stored [N, K].
void encode_linear(metal::DenseKernels& kernels,
                   void* cmd_buf,
                   const TensorSlice& w,
                   void* x_buf,
                   std::size_t x_offset,
                   void* y_buf,
                   std::size_t y_offset,
                   std::uint32_t M) {
    kernels.encode_linear(cmd_buf, w.qtype, w.mtl_buffer, w.offset,
                          x_buf, x_offset,
                          y_buf, y_offset,
                          M,
                          static_cast<std::uint32_t>(w.ne[1]),
                          static_cast<std::uint32_t>(w.ne[0]),
                          /*x_is_f16=*/true, /*y_is_f16=*/true);
}

} // namespace

Qwen4ExpLayerKind qwen4exp_layer_kind(const Qwen4ExpConfig& cfg, std::uint32_t layer_idx) {
    if (layer_idx >= cfg.n_layers) {
        throw std::out_of_range("Qwen4ExpFullAttentionLayer: layer " +
                                std::to_string(layer_idx) + " is outside [0, " +
                                std::to_string(cfg.n_layers) + ")");
    }
    return cfg.is_full_attention(layer_idx) ? Qwen4ExpLayerKind::FullAttention
                                            : Qwen4ExpLayerKind::Ssm;
}

Qwen4ExpFullAttentionLayer::Qwen4ExpFullAttentionLayer(const Qwen4ExpConfig& cfg,
                                                       metal::DenseKernels& kernels,
                                                       metal::PagedAttention& paged_attn,
                                                       const Qwen4ExpAttentionOptions& opts)
    : cfg_(cfg)
    , kernels_(kernels)
    , paged_attn_(paged_attn)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)) {
    if (opts.page_tokens == 0) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: page_tokens must be > 0");
    }
    if (cfg_.d_model == 0 || cfg_.n_q_heads == 0 || cfg_.n_kv_heads == 0 ||
        cfg_.d_head == 0) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: d_model, head counts and d_head must be non-zero");
    }
    if (cfg_.n_q_heads % cfg_.n_kv_heads != 0) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: head_count must be a multiple of head_count_kv");
    }
    if (cfg_.rope_rot_dim > cfg_.d_head || (cfg_.rope_rot_dim % 2) != 0) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: rope.dimension_count must be even and <= head dim");
    }

    attn_cfg_ = cfg_.attn_config(opts.kv_type);
    attn_cfg_.page_tokens = opts.page_tokens;

    const std::size_t M = max_chunk_tokens_;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_dim = static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;

    std::size_t cur = 0;
    off_norm_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_q_gate_ = cur;
    cur = align256(cur + M * 2u * q_dim * f16);
    off_q_ = cur;
    cur = align256(cur + M * q_dim * f16);
    off_gate_ = cur;
    cur = align256(cur + M * q_dim * f16);
    off_k_ = cur;
    cur = align256(cur + M * kv_dim * f16);
    off_v_ = cur;
    cur = align256(cur + M * kv_dim * f16);
    off_attn_out_ = cur;
    cur = align256(cur + M * q_dim * f16);
    off_proj_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    scratch_ = metal::ZeroCopyBuffer(cur);
}

Qwen4ExpFullAttentionLayer::~Qwen4ExpFullAttentionLayer() = default;

std::vector<std::uint32_t> Qwen4ExpFullAttentionLayer::run(
    void* cmd_buf,
    const ActivationChunk& chunk,
    const LayerWeightsView& weights,
    const Qwen4ExpKvPages& kv) {
    if (qwen4exp_layer_kind(cfg_, weights.layer_idx) != Qwen4ExpLayerKind::FullAttention) {
        throw std::runtime_error(
            "Qwen4ExpFullAttentionLayer: layer " + std::to_string(weights.layer_idx) +
            " is routed to the SSM path by attention.recurrent_layers");
    }
    if (chunk.n_tokens == 0) {
        return {};
    }
    if (chunk.n_tokens > max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: chunk has " + std::to_string(chunk.n_tokens) +
            " tokens, max_chunk_tokens is " + std::to_string(max_chunk_tokens_));
    }
    if (chunk.d_model != cfg_.d_model || chunk.mtl_buffer == nullptr) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: activation chunk does not match the model");
    }
    if (cmd_buf == nullptr || kv.k_pages == nullptr || kv.v_pages == nullptr ||
        kv.page_table == nullptr) {
        throw std::invalid_argument(
            "Qwen4ExpFullAttentionLayer: command encoder and KV page views must be non-null");
    }

    const std::uint32_t M = chunk.n_tokens;
    const std::uint32_t q_dim = cfg_.n_q_heads * cfg_.d_head;
    const std::uint32_t kv_dim = cfg_.n_kv_heads * cfg_.d_head;

    require_tensor_1d(weights.attn_norm, cfg_.d_model, "attn_norm.weight");
    require_tensor_2d(weights.attn_q, cfg_.d_model, 2u * q_dim, "attn_q.weight");
    require_tensor_2d(weights.attn_k, cfg_.d_model, kv_dim, "attn_k.weight");
    require_tensor_2d(weights.attn_v, cfg_.d_model, kv_dim, "attn_v.weight");
    require_tensor_2d(weights.attn_output, q_dim, cfg_.d_model, "attn_output.weight");
    require_tensor_1d(weights.attn_q_norm, cfg_.d_head, "attn_q_norm.weight");
    require_tensor_1d(weights.attn_k_norm, cfg_.d_head, "attn_k_norm.weight");

    void* sb = scratch_.native_buffer();
    void* x_buf = chunk.mtl_buffer;
    const std::size_t x_off = chunk.offset;

    // 1. Pre-attention RMSNorm.
    kernels_.encode_rmsnorm(cmd_buf,
                            x_buf, x_off,
                            weights.attn_norm.mtl_buffer, weights.attn_norm.offset,
                            sb, off_norm_,
                            M, cfg_.d_model, cfg_.rms_norm_eps,
                            /*weight_offset=*/0.0f,
                            /*x_is_f16=*/true, /*weight_is_f16=*/false,
                            /*out_is_f16=*/true);

    // 2. Q(+gate) / K / V projections.
    encode_linear(kernels_, cmd_buf, weights.attn_q, sb, off_norm_, sb, off_q_gate_, M);
    encode_linear(kernels_, cmd_buf, weights.attn_k, sb, off_norm_, sb, off_k_, M);
    encode_linear(kernels_, cmd_buf, weights.attn_v, sb, off_norm_, sb, off_v_, M);

    // 3. Split the interleaved per-head [q, gate] rows.
    kernels_.encode_deinterleave_q_gate(cmd_buf,
                                       sb, off_q_gate_,
                                       sb, off_q_,
                                       sb, off_gate_,
                                       M, cfg_.n_q_heads, cfg_.d_head,
                                       /*io_is_f16=*/true);

    // 4. Per-head Q and K RMSNorm.
    kernels_.encode_rmsnorm(cmd_buf,
                            sb, off_q_,
                            weights.attn_q_norm.mtl_buffer, weights.attn_q_norm.offset,
                            sb, off_q_,
                            M * cfg_.n_q_heads, cfg_.d_head, cfg_.rms_norm_eps,
                            /*weight_offset=*/0.0f,
                            /*x_is_f16=*/true, /*weight_is_f16=*/false,
                            /*out_is_f16=*/true);
    kernels_.encode_rmsnorm(cmd_buf,
                            sb, off_k_,
                            weights.attn_k_norm.mtl_buffer, weights.attn_k_norm.offset,
                            sb, off_k_,
                            M * cfg_.n_kv_heads, cfg_.d_head, cfg_.rms_norm_eps,
                            /*weight_offset=*/0.0f,
                            /*x_is_f16=*/true, /*weight_is_f16=*/false,
                            /*out_is_f16=*/true);

    // 5. Partial NeoX RoPE.
    kernels_.encode_rope(cmd_buf,
                         sb, off_q_, sb, off_q_,
                         nullptr, 0,
                         M, cfg_.n_q_heads, cfg_.d_head, cfg_.rope_rot_dim,
                         chunk.start_pos, cfg_.rope_freq_base, 1.0f,
                         /*is_neox=*/true, /*io_is_f16=*/true);
    kernels_.encode_rope(cmd_buf,
                         sb, off_k_, sb, off_k_,
                         nullptr, 0,
                         M, cfg_.n_kv_heads, cfg_.d_head, cfg_.rope_rot_dim,
                         chunk.start_pos, cfg_.rope_freq_base, 1.0f,
                         /*is_neox=*/true, /*io_is_f16=*/true);

    // 6. KV append + dense PagedAttention (causal).
    paged_attn_.append_kv_offset(cmd_buf, attn_cfg_,
                                 sb, off_k_,
                                 sb, off_v_,
                                 kv.k_pages, kv.v_pages, kv.page_table,
                                 chunk.start_pos, M);

    const std::uint32_t kv_len = chunk.start_pos + M;
    paged_attn_.forward_offset(cmd_buf, attn_cfg_,
                              sb, off_q_,
                              kv.k_pages, kv.v_pages, kv.page_table,
                              sb, off_attn_out_,
                              chunk.start_pos, M, kv_len);

    // 7. Sigmoid gate, output projection, residual.
    kernels_.encode_sigmoid_mul(cmd_buf,
                                sb, off_attn_out_,
                                sb, off_gate_,
                                sb, off_attn_out_,
                                M * q_dim,
                                /*io_is_f16=*/true);

    encode_linear(kernels_, cmd_buf, weights.attn_output,
                  sb, off_attn_out_, sb, off_proj_, M);

    kernels_.encode_residual_add(cmd_buf,
                                 x_buf, x_off,
                                 sb, off_proj_,
                                 x_buf, x_off,
                                 M * cfg_.d_model, 1.0f,
                                 /*io_is_f16=*/true);

    std::vector<std::uint32_t> written_pages;
    const std::uint32_t p0 = chunk.start_pos / attn_cfg_.page_tokens;
    const std::uint32_t p1 = (kv_len - 1u) / attn_cfg_.page_tokens;
    for (std::uint32_t p = p0; p <= p1; ++p) {
        written_pages.push_back(p);
    }
    return written_pages;
}

} // namespace m1infer::core
