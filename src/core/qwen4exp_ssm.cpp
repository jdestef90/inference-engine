#include <m1infer/core/qwen4exp_ssm.hpp>

#include "qwen4exp_internal.hpp"

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/stage_profiler.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace m1infer::core {

struct Qwen4ExpSsmLayer::Impl {
    Qwen4ExpConfig cfg;
    metal::DenseKernels* kernels = nullptr;
    metal::GatedDeltaNet* gdn = nullptr;
    metal::MoEKernels* moe = nullptr;
    metal::HyperConnection* hc = nullptr;
    std::uint32_t max_chunk_tokens = 0;

    metal::GatedDeltaNetConfig gdn_cfg;
    metal::HyperConnectionConfig hc_cfg;

    std::uint32_t n_streams = 0;
    std::uint32_t d = 0;
    std::uint32_t n_k_heads = 0;
    std::uint32_t n_v_heads = 0;
    std::uint32_t d_head = 0;
    std::uint32_t qkv_dim = 0;
    std::uint32_t inner = 0;
    std::uint32_t n_experts = 0;
    std::uint32_t top_k = 0;
    std::uint32_t expert_ff = 0;
    std::uint32_t shared_ff = 0;

    metal::ZeroCopyBuffer scratch{16};
    metal::ZeroCopyBuffer wy_scratch{16};
    std::size_t off_x_attn = 0;
    std::size_t off_qkv_gate = 0;
    std::size_t off_beta_alpha = 0;
    std::size_t off_gdn_out = 0;
    std::size_t off_attn_proj = 0;
    std::size_t off_x_ffn = 0;
    std::size_t off_router = 0;
    std::size_t off_shexp_scalar = 0;
    std::size_t off_shexp_gate = 0;
    std::size_t off_shexp_up = 0;
    std::size_t off_shared_out = 0;
    std::size_t off_moe_out = 0;
    std::size_t off_topk_ids = 0;
    std::size_t off_topk_weights = 0;
    std::size_t off_moe_scratch = 0;

    void* gpu() { return scratch.native_buffer(); }
    std::uint8_t* host() { return static_cast<std::uint8_t*>(scratch.contents()); }

    void plan_scratch() {
        const std::uint32_t M = max_chunk_tokens;
        const std::size_t f16 = sizeof(std::uint16_t);
        const std::size_t f32 = sizeof(float);
        std::size_t cur = 0;
        auto take = [&](std::size_t n) {
            const std::size_t at = cur;
            cur = align256(cur + n);
            return at;
        };
        off_x_attn = take(static_cast<std::size_t>(M) * d * f16);
        off_qkv_gate = take(static_cast<std::size_t>(M) * (qkv_dim + inner) * f16);
        off_beta_alpha = take(static_cast<std::size_t>(M) * 2u * n_v_heads * f16);
        off_gdn_out = take(static_cast<std::size_t>(M) * inner * f16);
        off_attn_proj = take(static_cast<std::size_t>(M) * d * f16);
        off_x_ffn = take(static_cast<std::size_t>(M) * d * f16);
        off_router = take(static_cast<std::size_t>(M) * n_experts * f32);
        off_shexp_scalar = take(static_cast<std::size_t>(M) * f32);
        off_shexp_gate = take(static_cast<std::size_t>(M) * shared_ff * f16);
        off_shexp_up = take(static_cast<std::size_t>(M) * shared_ff * f16);
        off_shared_out = take(static_cast<std::size_t>(M) * d * f16);
        off_moe_out = take(static_cast<std::size_t>(M) * d * f16);
        off_topk_ids = take(static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
        off_topk_weights = take(static_cast<std::size_t>(M) * top_k * f32);
        off_moe_scratch = take(metal::MoEKernels::scratch_bytes(M, n_experts, top_k, d, expert_ff));
        scratch = metal::ZeroCopyBuffer(std::max<std::size_t>(cur, 256));

        // GatedDeltaNet's prefill scan borrows a WY matrix scratch. It must
        // outlive the command buffer, so the layer owns it across the run.
        const std::uint32_t n_chunks = (M + 63u) / 64u;
        const std::size_t qk = align256(static_cast<std::size_t>(M) * n_k_heads * d_head * f32);
        const std::size_t uw = align256(static_cast<std::size_t>(M) * n_v_heads * d_head * f32);
        const std::size_t a = align256(static_cast<std::size_t>(n_chunks) * n_v_heads * 64u * 64u * f32);
        const std::size_t gamma = align256(static_cast<std::size_t>(M) * n_v_heads * f32);
        const std::size_t gamma_tot = align256(static_cast<std::size_t>(n_chunks) * n_v_heads * f32);
        const std::size_t wy_bytes = qk * 2 + uw * 2 + a + gamma + gamma_tot;
        wy_scratch = metal::ZeroCopyBuffer(std::max<std::size_t>(wy_bytes, 256));
    }
};

Qwen4ExpSsmLayer::Qwen4ExpSsmLayer(const Qwen4ExpConfig& cfg,
                                   metal::DenseKernels& kernels,
                                   metal::GatedDeltaNet& gdn,
                                   metal::MoEKernels& moe,
                                   metal::HyperConnection& hc,
                                   const Qwen4ExpSsmLayerOptions& opts)
    : impl_(std::make_unique<Impl>()) {
    Impl& s = *impl_;
    s.cfg = cfg;
    s.kernels = &kernels;
    s.gdn = &gdn;
    s.moe = &moe;
    s.hc = &hc;
    s.max_chunk_tokens = std::max<std::uint32_t>(1, opts.max_chunk_tokens);

    s.n_streams = cfg.hyper_connection_count;
    s.d = cfg.d_model;
    s.n_k_heads = cfg.ssm_group_count;
    s.n_v_heads = cfg.ssm_time_step_rank;
    s.d_head = cfg.ssm_state_size;
    s.qkv_dim = (2 * s.n_k_heads + s.n_v_heads) * s.d_head;
    s.inner = s.n_v_heads * s.d_head;
    s.n_experts = cfg.n_experts;
    s.top_k = cfg.top_k_experts;
    s.expert_ff = cfg.expert_ff;
    s.shared_ff = cfg.shared_ff;

    if (s.n_streams == 0 || s.d == 0 || s.n_experts == 0 || s.top_k == 0 ||
        s.top_k > s.n_experts) {
        throw std::invalid_argument("Qwen4ExpSsmLayer: invalid model geometry");
    }

    s.gdn_cfg = cfg.ssm_config();
    s.hc_cfg.n_streams = s.n_streams;
    s.hc_cfg.d_model = s.d;
    s.hc_cfg.low_rank = cfg.hyper_connection_low_rank;
    s.hc_cfg.norm_eps = cfg.rms_norm_eps;
    s.plan_scratch();
}

Qwen4ExpSsmLayer::~Qwen4ExpSsmLayer() = default;

std::uint32_t Qwen4ExpSsmLayer::max_chunk_tokens() const {
    return impl_->max_chunk_tokens;
}

void Qwen4ExpSsmLayer::run(const Qwen4ExpSsmLayerWeights& weights,
                           metal::GatedDeltaNetState& ssm_state,
                           void* streams_f16,
                           std::uint32_t n_tokens,
                           const Qwen4ExpExpertResidency& residency,
                           std::uint32_t layer,
                           std::uint32_t start_pos) {
    Impl& s = *impl_;
    if (n_tokens == 0) return;
    if (n_tokens > s.max_chunk_tokens) {
        throw std::invalid_argument("Qwen4ExpSsmLayer: chunk exceeds max_chunk_tokens");
    }
    if (streams_f16 == nullptr) {
        throw std::invalid_argument("Qwen4ExpSsmLayer: streams buffer is null");
    }
    if (weights.expert_layout.up_type != weights.expert_layout.gate_type) {
        throw std::runtime_error(
            "Qwen4ExpSsmLayer: the MoE kernel needs one quant type for gate and up");
    }
    if (residency.expert_cache == nullptr || residency.slot_table == nullptr ||
        residency.slot_stride_bytes == 0) {
        throw std::invalid_argument("Qwen4ExpSsmLayer: expert residency is not bound");
    }

    const std::uint32_t M = n_tokens;
    const std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t H = static_cast<std::size_t>(s.n_streams) * s.d;
    void* sb = s.gpu();
    auto* streams = static_cast<std::uint8_t*>(streams_f16);

    // Two command buffers per layer (the CPU router top-k reads GPU output, so
    // that is the one hard boundary). Inside each, every dependency boundary is
    // an encode_barrier() in one shared compute encoder instead of a committed
    // command buffer: on M1 each commit/wait round trip cost ~1-2 ms, and a
    // decode step used to pay for ~13 of them per layer.
    StageProfiler& prof = StageProfiler::instance();
    const std::string mode = M == 1 ? "decode." : "prefill.";

    void* cmd = s.kernels->new_command_buffer();
    void* enc = s.kernels->begin_compute_encoder(cmd);
    auto barrier = [&](const char* stage) {
        if (prof.enabled()) prof.lap(mode + "ssm." + stage + "_encode");
        s.kernels->encode_barrier(enc);
    };
    if (prof.enabled()) prof.start();

    // ----- Phase 1: HC(attn) -> GDN -> HC update -> HC(ffn) -> router -----
    for (std::uint32_t t = 0; t < M; ++t) {
        const std::size_t tok = static_cast<std::size_t>(t);
        s.hc->mix_fused(enc, s.hc_cfg, weights.hc_attn, streams, sb,
                        tok * H * f16, s.off_x_attn + tok * s.d * f16);
    }
    barrier("hc_mix_attn");

    const TensorSlice ssm_projs[4] = {weights.attn_qkv_gate, weights.attn_gate,
                                      weights.ssm_beta_alpha, weights.ssm_alpha};
    const std::size_t ssm_y[4] = {
        s.off_qkv_gate,
        s.off_qkv_gate + static_cast<std::size_t>(M) * s.qkv_dim * f16,
        s.off_beta_alpha,
        s.off_beta_alpha + static_cast<std::size_t>(M) * s.n_v_heads * f16};
    // One dispatch for the four same-input projections on decode (the fused
    // kernel); prefill falls back to the sequential GEMVs unchanged.
    encode_linear_multi(*s.kernels, enc, ssm_projs, ssm_y, 4, sb, sb, s.off_x_attn, M);
    barrier("qkv_proj");

    s.gdn->forward_offset(
        enc, s.gdn_cfg,
        sb, s.off_qkv_gate,
        sb, s.off_beta_alpha + static_cast<std::size_t>(M) * s.n_v_heads * f16, // alpha
        sb, s.off_beta_alpha,                                              // beta
        sb, s.off_qkv_gate + static_cast<std::size_t>(M) * s.qkv_dim * f16,    // gate
        weights.ssm_conv1d.mtl_buffer, weights.ssm_conv1d.offset,
        weights.ssm_a.mtl_buffer, weights.ssm_a.offset,
        weights.ssm_dt_bias.mtl_buffer, weights.ssm_dt_bias.offset,
        weights.ssm_norm.mtl_buffer, weights.ssm_norm.offset,
        ssm_state, sb, s.off_gdn_out, M,
        s.wy_scratch.native_buffer(), 0, s.wy_scratch.size());
    barrier("gdn");

    encode_linear(*s.kernels, enc, weights.ssm_out, sb, s.off_gdn_out, sb, s.off_attn_proj, M);
    barrier("out_proj");

    // For one token the streams are unchanged since the mix above, so the
    // update reuses its normalized input and inject instead of recomputing them.
    for (std::uint32_t t = 0; t < M; ++t) {
        const std::size_t tok = static_cast<std::size_t>(t);
        if (M == 1) {
            s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_attn, streams, sb,
                                  tok * H * f16, s.off_attn_proj + tok * s.d * f16);
        } else {
            s.hc->update_fused(enc, s.hc_cfg, weights.hc_attn, streams, sb,
                               tok * H * f16, s.off_attn_proj + tok * s.d * f16);
        }
    }
    barrier("hc_update_attn");

    for (std::uint32_t t = 0; t < M; ++t) {
        const std::size_t tok = static_cast<std::size_t>(t);
        s.hc->mix_fused(enc, s.hc_cfg, weights.hc_ffn, streams, sb,
                        tok * H * f16, s.off_x_ffn + tok * s.d * f16);
    }
    barrier("hc_mix_ffn");

    encode_linear(*s.kernels, enc, weights.router, sb, s.off_x_ffn, sb, s.off_router, M,
                  /*x_is_f16=*/true, /*y_is_f16=*/false);
    encode_linear(*s.kernels, enc, weights.shexp_gate_inp, sb, s.off_x_ffn, sb,
                  s.off_shexp_scalar, M, /*x_is_f16=*/true, /*y_is_f16=*/false);
    if (prof.enabled()) prof.lap(mode + "ssm.router_encode");
    s.kernels->end_compute_encoder(enc);
    if (prof.enabled()) {
        prof.lap_gpu(mode + "ssm.attn_gpu", s.kernels->commit_and_wait_gpu_ms(cmd));
    } else {
        s.kernels->commit_and_wait(cmd);
    }

    // CPU final routing stage (ADR-0004): the GPU produced the logits.
    if (prof.enabled()) prof.start();
    auto* host = s.host();
    const auto* router_logits = reinterpret_cast<const float*>(host + s.off_router);
    auto* ids = reinterpret_cast<std::uint32_t*>(host + s.off_topk_ids);
    auto* ws = reinterpret_cast<float*>(host + s.off_topk_weights);
    for (std::uint32_t t = 0; t < M; ++t) {
        const auto topk = compute_router_topk(
            std::span<const float>(router_logits + static_cast<std::size_t>(t) * s.n_experts,
                                   s.n_experts),
            s.top_k, /*renormalize=*/true);
        for (std::uint32_t k = 0; k < s.top_k; ++k) {
            ids[static_cast<std::size_t>(t) * s.top_k + k] = topk.ids[k];
            ws[static_cast<std::size_t>(t) * s.top_k + k] = topk.weights[k];
        }
    }
    if (prof.enabled()) prof.lap(mode + "ssm.router_topk");
    if (prof.wants_dump("router") || prof.wants_dump("router_ids") ||
        prof.wants_dump("router_weights")) {
        for (std::uint32_t t = 0; t < M; ++t) {
            const std::size_t row = static_cast<std::size_t>(t);
            prof.dump_router(
                stage_tag(1, start_pos + t, layer),
                std::span<const float>(router_logits + row * s.n_experts, s.n_experts),
                std::span<const std::uint32_t>(ids + row * s.top_k, s.top_k),
                std::span<const float>(ws + row * s.top_k, s.top_k));
        }
    }

    // Resolve this layer's routed experts while the shared expert runs: the
    // runner fills the slot table and starts NVMe loads now, and we wait only
    // just before the MoE dispatch below.
    if (residency.prepare_experts) {
        if (prof.enabled()) prof.start();
        std::vector<std::uint32_t> routed;
        routed.reserve(static_cast<std::size_t>(M) * s.top_k);
        for (std::uint32_t t = 0; t < M; ++t) {
            for (std::uint32_t k = 0; k < s.top_k; ++k) {
                routed.push_back(ids[static_cast<std::size_t>(t) * s.top_k + k]);
            }
        }
        residency.prepare_experts(std::span<const std::uint32_t>(routed));
        if (prof.enabled()) prof.lap(mode + "ssm.expert_prepare");
    }

    // ----- Phase 2: shared expert + routed MoE -> HC update(ffn) -----
    cmd = s.kernels->new_command_buffer();
    enc = s.kernels->begin_compute_encoder(cmd);

    const TensorSlice shexp_projs[2] = {weights.shexp_gate, weights.shexp_up};
    const std::size_t shexp_y[2] = {s.off_shexp_gate, s.off_shexp_up};
    encode_linear_multi(*s.kernels, enc, shexp_projs, shexp_y, 2, sb, sb, s.off_x_ffn, M);
    barrier("shexp_gate_up");

    s.kernels->encode_swiglu(enc, sb, s.off_shexp_gate, sb, s.off_shexp_up, sb,
                            s.off_shexp_gate, M * s.shared_ff, /*io_is_f16=*/true);
    barrier("shexp_swiglu");

    encode_linear(*s.kernels, enc, weights.shexp_down, sb, s.off_shexp_gate, sb,
                  s.off_shared_out, M);
    barrier("shexp_down");

    s.kernels->encode_row_sigmoid_scale_mul(enc, sb, s.off_shared_out, sb, s.off_shexp_scalar,
                                           sb, s.off_shared_out, M, s.d, /*io_is_f16=*/true);
    barrier("shexp_scale");

    if (residency.wait_experts) {
        if (prof.enabled()) prof.start();
        residency.wait_experts();
        if (prof.enabled()) prof.lap(mode + "ssm.io_wait");
    }
    s.moe->encode_moe_forward(
        enc, to_metal_quant(weights.expert_layout.gate_type),
        to_metal_quant(weights.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        residency.expert_cache, residency.expert_cache_offset, residency.staging_ring,
        residency.staging_ring_offset, residency.slot_table, residency.slot_table_offset,
        residency.slot_stride_bytes, weights.expert_layout.gate_offset,
        weights.expert_layout.up_offset, weights.expert_layout.down_offset,
        residency.down_scale, residency.down_scale_offset, sb, s.off_x_ffn, sb,
        s.off_topk_ids, sb, s.off_topk_weights, sb, s.off_moe_out, sb, s.off_moe_scratch, M,
        s.n_experts, s.top_k, s.d, s.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/true);
    barrier("moe");

    s.kernels->encode_residual_add(enc, sb, s.off_moe_out, sb, s.off_shared_out, sb,
                                  s.off_moe_out, M * s.d, 1.0f, /*io_is_f16=*/true);
    barrier("residual");

    for (std::uint32_t t = 0; t < M; ++t) {
        const std::size_t tok = static_cast<std::size_t>(t);
        if (M == 1) {
            s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_ffn, streams, sb,
                                  tok * H * f16, s.off_moe_out + tok * s.d * f16);
        } else {
            s.hc->update_fused(enc, s.hc_cfg, weights.hc_ffn, streams, sb,
                               tok * H * f16, s.off_moe_out + tok * s.d * f16);
        }
    }
    if (prof.enabled()) prof.lap(mode + "ssm.hc_update_ffn_encode");
    s.kernels->end_compute_encoder(enc);
    if (M <= 4 && residency.defer_ffn_commit) {
        // Decode & small-batch speculative verify (M <= 4): commit without waiting
        // and hand the buffer to the caller, which reaps it once a later command
        // buffer on the same queue has completed. One CPU<->GPU round trip saved per layer.
        s.kernels->commit_async(cmd);
        residency.defer_ffn_commit(cmd, mode + "ssm.moe_gpu");
    } else if (prof.enabled()) {
        prof.lap_gpu(mode + "ssm.moe_gpu", s.kernels->commit_and_wait_gpu_ms(cmd));
    } else {
        s.kernels->commit_and_wait(cmd);
    }
}

} // namespace m1infer::core
