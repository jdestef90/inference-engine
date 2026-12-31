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

    metal::ZeroCopyBuffer owned_scratch{16};
    void* scratch_buf = nullptr;
    void* scratch_contents = nullptr;
    std::size_t scratch_base = 0;
    std::size_t owned_bytes = 0;
    std::size_t conv_scratch_bytes = 0;
    std::size_t wy_scratch_bytes = 0;

    std::size_t off_x_attn = 0;
    std::size_t off_qkv_gate = 0;
    std::size_t off_beta_alpha = 0;
    std::size_t off_gdn_out = 0;
    std::size_t off_attn_proj = 0;
    std::size_t off_conv_scratch = 0;
    std::size_t off_wy_scratch = 0;
    std::size_t off_x_ffn = 0;
    std::size_t off_router = 0;
    std::size_t off_shexp_scalar = 0;
    std::size_t off_shexp_gate = 0;
    std::size_t off_shexp_up = 0;
    std::size_t off_shared_out = 0;
    std::size_t off_moe_out = 0;
    std::size_t off_moe_miss_out = 0;
    std::size_t off_topk_ids = 0;
    std::size_t off_topk_weights = 0;
    std::size_t off_wave1_ids = 0;
    std::size_t off_wave1_weights = 0;
    std::size_t off_wave2_ids = 0;
    std::size_t off_wave2_weights = 0;
    std::size_t off_moe_scratch = 0;

    void* gpu() { return scratch_buf; }
    std::uint8_t* host() {
        return static_cast<std::uint8_t*>(scratch_contents) + scratch_base;
    }

    struct ScratchLayout {
        std::size_t off_x_ffn = 0;
        std::size_t off_shexp_scalar = 0;
        std::size_t off_topk_ids = 0;
        std::size_t off_topk_weights = 0;
        std::size_t off_x_attn = 0;
        std::size_t off_qkv_gate = 0;
        std::size_t off_beta_alpha = 0;
        std::size_t off_gdn_out = 0;
        std::size_t off_attn_proj = 0;
        std::size_t off_router = 0;
        std::size_t off_conv_scratch = 0;
        std::size_t off_wy_scratch = 0;
        std::size_t conv_bytes = 0;
        std::size_t wy_bytes = 0;
        std::size_t off_shexp_gate = 0;
        std::size_t off_shexp_up = 0;
        std::size_t off_shared_out = 0;
        std::size_t off_moe_out = 0;
        std::size_t off_moe_miss_out = 0;
        std::size_t off_wave1_ids = 0;
        std::size_t off_wave1_weights = 0;
        std::size_t off_wave2_ids = 0;
        std::size_t off_wave2_weights = 0;
        std::size_t off_moe_scratch = 0;
        std::size_t total_bytes = 0;
    };

    static ScratchLayout compute_layout(const Qwen4ExpConfig& c, std::uint32_t max_tokens) {
        const std::uint32_t M = std::max<std::uint32_t>(1, max_tokens);
        const std::uint32_t d = c.d_model;
        const std::uint32_t n_k = c.ssm_group_count;
        const std::uint32_t n_v = c.ssm_time_step_rank;
        const std::uint32_t d_h = c.ssm_state_size;
        const std::uint32_t qkv_dim = (2u * n_k + n_v) * d_h;
        const std::uint32_t inner = n_v * d_h;
        const std::uint32_t n_experts = c.n_experts;
        const std::uint32_t top_k = c.top_k_experts;
        const std::uint32_t expert_ff = c.expert_ff;
        const std::uint32_t shared_ff = c.shared_ff;
        const std::size_t f16 = sizeof(std::uint16_t);
        const std::size_t f32 = sizeof(float);
        const metal::GatedDeltaNetConfig gcfg = c.ssm_config();

        ScratchLayout l;
        // Persistent across Phase 1 and Phase 2 (which are separated by commit_and_wait).
        std::size_t cur = 0;
        auto take = [&](std::size_t& cptr, std::size_t n) {
            const std::size_t at = cptr;
            cptr = align256(cptr + n);
            return at;
        };
        l.off_x_ffn = take(cur, static_cast<std::size_t>(M) * d * f16);
        l.off_shexp_scalar = take(cur, static_cast<std::size_t>(M) * f32);
        l.off_topk_ids = take(cur, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
        l.off_topk_weights = take(cur, static_cast<std::size_t>(M) * top_k * f32);
        const std::size_t phase_base = cur;

        // Phase 1 arena: HC(attn) -> qkv_proj -> GDN (conv + WY) -> out_proj -> router.
        std::size_t p1 = phase_base;
        l.off_x_attn = take(p1, static_cast<std::size_t>(M) * d * f16);
        l.off_qkv_gate = take(p1, static_cast<std::size_t>(M) * (qkv_dim + inner) * f16);
        l.off_beta_alpha = take(p1, static_cast<std::size_t>(M) * 2u * n_v * f16);
        l.off_gdn_out = take(p1, static_cast<std::size_t>(M) * inner * f16);
        l.off_attn_proj = take(p1, static_cast<std::size_t>(M) * d * f16);
        l.off_router = take(p1, static_cast<std::size_t>(M) * n_experts * f32);
        l.conv_bytes = metal::GatedDeltaNet::conv_scratch_bytes(gcfg, M);
        l.wy_bytes = metal::GatedDeltaNet::wy_scratch_bytes(gcfg, M);
        l.off_conv_scratch = take(p1, l.conv_bytes);
        l.off_wy_scratch = take(p1, l.wy_bytes);

        // Phase 2 arena (aliases Phase 1): shared expert + routed MoE.
        std::size_t p2 = phase_base;
        l.off_shexp_gate = take(p2, static_cast<std::size_t>(M) * shared_ff * f16);
        l.off_shexp_up = take(p2, static_cast<std::size_t>(M) * shared_ff * f16);
        l.off_shared_out = take(p2, static_cast<std::size_t>(M) * d * f16);
        l.off_moe_out = take(p2, static_cast<std::size_t>(M) * d * f32);
        l.off_moe_miss_out = take(p2, static_cast<std::size_t>(M) * d * f32);
        l.off_wave1_ids = take(p2, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
        l.off_wave1_weights = take(p2, static_cast<std::size_t>(M) * top_k * f32);
        l.off_wave2_ids = take(p2, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
        l.off_wave2_weights = take(p2, static_cast<std::size_t>(M) * top_k * f32);
        l.off_moe_scratch = take(
            p2, metal::MoEKernels::scratch_bytes(M, n_experts, top_k, d, expert_ff));

        l.total_bytes = std::max<std::size_t>(std::max(p1, p2), 256);
        return l;
    }

    void plan_scratch(const Qwen4ExpSsmLayerOptions& opts) {
        const ScratchLayout l = compute_layout(cfg, max_chunk_tokens);
        if (opts.external_scratch != nullptr) {
            if (opts.external_scratch_contents == nullptr) {
                throw std::invalid_argument(
                    "Qwen4ExpSsmLayer: external_scratch_contents is required");
            }
            if (opts.external_scratch_bytes < l.total_bytes) {
                throw std::invalid_argument(
                    "Qwen4ExpSsmLayer: external_scratch_bytes is smaller than required");
            }
            scratch_buf = opts.external_scratch;
            scratch_contents = opts.external_scratch_contents;
            scratch_base = opts.external_scratch_offset;
            owned_bytes = 0;
        } else {
            owned_scratch = metal::ZeroCopyBuffer(l.total_bytes);
            scratch_buf = owned_scratch.native_buffer();
            scratch_contents = owned_scratch.contents();
            scratch_base = 0;
            owned_bytes = owned_scratch.size();
        }
        const std::size_t b = scratch_base;
        off_x_ffn = b + l.off_x_ffn;
        off_shexp_scalar = b + l.off_shexp_scalar;
        off_topk_ids = b + l.off_topk_ids;
        off_topk_weights = b + l.off_topk_weights;
        off_x_attn = b + l.off_x_attn;
        off_qkv_gate = b + l.off_qkv_gate;
        off_beta_alpha = b + l.off_beta_alpha;
        off_gdn_out = b + l.off_gdn_out;
        off_attn_proj = b + l.off_attn_proj;
        off_router = b + l.off_router;
        off_conv_scratch = b + l.off_conv_scratch;
        off_wy_scratch = b + l.off_wy_scratch;
        conv_scratch_bytes = l.conv_bytes;
        wy_scratch_bytes = l.wy_bytes;
        off_shexp_gate = b + l.off_shexp_gate;
        off_shexp_up = b + l.off_shexp_up;
        off_shared_out = b + l.off_shared_out;
        off_moe_out = b + l.off_moe_out;
        off_moe_miss_out = b + l.off_moe_miss_out;
        off_wave1_ids = b + l.off_wave1_ids;
        off_wave1_weights = b + l.off_wave1_weights;
        off_wave2_ids = b + l.off_wave2_ids;
        off_wave2_weights = b + l.off_wave2_weights;
        off_moe_scratch = b + l.off_moe_scratch;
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
    s.plan_scratch(opts);
}

Qwen4ExpSsmLayer::~Qwen4ExpSsmLayer() = default;

std::uint32_t Qwen4ExpSsmLayer::max_chunk_tokens() const {
    return impl_->max_chunk_tokens;
}

std::size_t Qwen4ExpSsmLayer::required_scratch_bytes(const Qwen4ExpConfig& cfg,
                                                     std::uint32_t max_chunk_tokens) {
    return Impl::compute_layout(cfg, max_chunk_tokens).total_bytes;
}

std::size_t Qwen4ExpSsmLayer::owned_scratch_bytes() const {
    return impl_->owned_bytes;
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
    void* sb = s.gpu();
    auto* streams = static_cast<std::uint8_t*>(streams_f16);

    // Two command buffers per layer (the CPU router top-k reads GPU output, so
    // that is the one hard boundary). Inside each, every dependency boundary is
    // an encode_barrier() in one shared compute encoder instead of a committed
    // command buffer: on M1 each commit/wait round trip cost ~1-2 ms, and a
    // decode step used to pay for ~13 of them per layer.
    StageProfiler& prof = StageProfiler::instance();
    const std::string mode = M == 1 ? "decode." : "prefill.";

    void* cmd = nullptr;
    void* enc = nullptr;
    if (M <= 8 && residency.take_joined_cmd_enc) {
        residency.take_joined_cmd_enc(cmd, enc);
    }
    if (cmd != nullptr && enc != nullptr) {
        s.kernels->encode_barrier(enc);
    } else {
        if (cmd == nullptr) cmd = s.kernels->new_command_buffer();
        enc = M > 8u ? s.kernels->begin_compute_encoder(cmd)
                     : s.kernels->begin_concurrent_compute_encoder(cmd);
    }
    auto barrier = [&](const char* stage) {
        if (prof.enabled()) prof.lap(mode + "ssm." + stage + "_encode");
        s.kernels->encode_barrier(enc);
    };
    if (prof.enabled()) prof.start();

    // ----- Phase 1: HC(attn) -> GDN -> HC update -> HC(ffn) -> router -----
    s.hc->mix_batch(enc, s.hc_cfg, weights.hc_attn, streams, sb, M, 0, s.off_x_attn);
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

    if (residency.replay_undo.buffer != nullptr) {
        s.gdn->forward_verify_record(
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
            residency.replay_undo.buffer,
            residency.replay_undo.k_offset,
            residency.replay_undo.delta_offset,
            residency.replay_undo.g_offset,
            sb, s.off_conv_scratch, s.conv_scratch_bytes,
            residency.replay_qkv_extra.buffer,
            residency.replay_qkv_extra.offset);
    } else {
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
            sb, s.off_wy_scratch, s.off_wy_scratch + s.wy_scratch_bytes,
            sb, s.off_conv_scratch, s.off_conv_scratch + s.conv_scratch_bytes);
    }
    barrier("gdn");

    encode_linear(*s.kernels, enc, weights.ssm_out, sb, s.off_gdn_out, sb, s.off_attn_proj, M);
    barrier("out_proj");

    // For a single tile (M <= kMaxBatchTile, including decode and speculative
    // verify M = 2..4) the streams are unchanged since the mix above, so the
    // update reuses its normalized input and inject instead of recomputing them.
    if (M <= metal::HyperConnection::kMaxBatchTile) {
        s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_attn, streams, sb, 0, s.off_attn_proj, M);
    } else {
        s.hc->update_batch(enc, s.hc_cfg, weights.hc_attn, streams, sb, M, 0, s.off_attn_proj);
    }
    barrier("hc_update_attn");

    s.hc->mix_batch(enc, s.hc_cfg, weights.hc_ffn, streams, sb, M, 0, s.off_x_ffn);
    barrier("hc_mix_ffn");

    const bool can_fuse_router =
        s.n_experts <= 512u && s.top_k <= 16u && M <= 8u &&
        (weights.router.qtype == metal::QuantType::F32 ||
         weights.router.qtype == metal::QuantType::F16);
    auto* host = static_cast<std::uint8_t*>(s.scratch_contents);
    const auto* router_logits = reinterpret_cast<const float*>(host + s.off_router);
    auto* ids = reinterpret_cast<std::uint32_t*>(host + s.off_topk_ids);
    auto* ws = reinterpret_cast<float*>(host + s.off_topk_weights);
    if (can_fuse_router) {
        encode_linear(*s.kernels, enc, weights.shexp_gate_inp, sb, s.off_x_ffn, sb,
                      s.off_shexp_scalar, M, /*x_is_f16=*/true, /*y_is_f16=*/false);
        const bool want_router_dump =
            prof.wants_dump("router") || prof.wants_dump("router_ids") ||
            prof.wants_dump("router_weights");
        s.moe->encode_router_fused(
            enc, weights.router.mtl_buffer, weights.router.offset, sb, s.off_x_ffn,
            /*slot_table_buf=*/nullptr, 0, sb, s.off_topk_ids, sb, s.off_topk_weights,
            /*topk_slots_buf=*/nullptr, 0, /*miss_flag_buf=*/nullptr, 0,
            want_router_dump ? sb : nullptr, want_router_dump ? s.off_router : 0,
            M, s.n_experts, s.d, s.top_k, /*renormalize=*/true, /*active_k=*/0u,
            /*x_is_f16=*/true,
            /*w_is_f16=*/weights.router.qtype == metal::QuantType::F16, /*logit_scale=*/1.0f);
        if (prof.enabled()) prof.lap(mode + "ssm.router_encode");
        s.kernels->end_compute_encoder(enc);
    } else {
        encode_linear(*s.kernels, enc, weights.router, sb, s.off_x_ffn, sb, s.off_router, M,
                      /*x_is_f16=*/true, /*y_is_f16=*/false);
        encode_linear(*s.kernels, enc, weights.shexp_gate_inp, sb, s.off_x_ffn, sb,
                      s.off_shexp_scalar, M, /*x_is_f16=*/true, /*y_is_f16=*/false);
        if (prof.enabled()) prof.lap(mode + "ssm.router_encode");
        s.kernels->end_compute_encoder(enc);
    }
    if (prof.enabled()) {
        prof.lap_gpu(mode + "ssm.attn_gpu", s.kernels->commit_and_wait_gpu_ms(cmd));
    } else {
        s.kernels->commit_and_wait(cmd);
    }

    // CPU final routing stage (ADR-0004) when fused GPU router did not run.
    if (!can_fuse_router) {
        if (prof.enabled()) prof.start();
        for (std::uint32_t t = 0; t < M; ++t) {
            compute_router_topk_into(
                std::span<const float>(router_logits + static_cast<std::size_t>(t) * s.n_experts,
                                       s.n_experts),
                s.top_k, /*renormalize=*/true,
                ids + static_cast<std::size_t>(t) * s.top_k,
                ws + static_cast<std::size_t>(t) * s.top_k);
        }
        if (prof.enabled()) prof.lap(mode + "ssm.router_topk");
    }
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

    // Decode-only Decoupled Renormalization pruning (#274/#355).
    std::uint32_t layer_k = s.top_k;
    if (M == 1u && residency.moe_topk != nullptr && residency.moe_topk->enabled()) {
        RouterTopK route;
        route.ids.assign(ids, ids + s.top_k);
        route.weights.assign(ws, ws + s.top_k);
        layer_k = apply_moe_topk_pruning(route, layer, residency.n_layers, s.top_k, M,
                                         *residency.moe_topk);
        for (std::uint32_t k = 0; k < layer_k; ++k) {
            ids[k] = route.ids[k];
            ws[k] = route.weights[k];
        }
    }

    // Resolve this layer's routed experts while the shared expert runs: the
    // runner fills the slot table and starts NVMe loads now, and we wait only
    // just before the MoE dispatch below.
    if (residency.prepare_experts) {
        if (prof.enabled()) prof.start();
        std::vector<std::uint32_t> routed;
        routed.reserve(static_cast<std::size_t>(M) * layer_k);
        for (std::uint32_t t = 0; t < M; ++t) {
            for (std::uint32_t k = 0; k < layer_k; ++k) {
                routed.push_back(ids[static_cast<std::size_t>(t) * s.top_k + k]);
            }
        }
        residency.prepare_experts(std::span<const std::uint32_t>(routed));
        if (prof.enabled()) prof.lap(mode + "ssm.expert_prepare");
    }

    // ----- Phase 2: shared expert + routed MoE -> HC update(ffn) -----
    const TensorSlice shexp_projs[2] = {weights.shexp_gate, weights.shexp_up};
    const std::size_t shexp_y[2] = {s.off_shexp_gate, s.off_shexp_up};
    const std::uint64_t io_ev =
        residency.pending_io_event ? residency.pending_io_event() : 0u;
    const bool can_join = M <= 8 && static_cast<bool>(residency.set_joined_cmd_enc);
    const bool use_async_overlap =
        residency.encode_io_wait && residency.encode_wave_signal && residency.encode_wave_wait;

    if (use_async_overlap && io_ev != 0u) {
        // Async NVMe I/O + background SoA repack is in flight on `io_ev` (Mode-B:
        // decode, small-M verify M <= 8, and medium Mode-B turns M >= 9 below the
        // adaptive Mode-A cutoff, #364).
        // Wave 1 (cmd1): launch shared expert + cached routed experts immediately
        // on GPU while NVMe I/O + SoA repack run in parallel.
        bool split_waves = false;
        if (residency.is_expert_missed) {
            // Both M == 1 and M = 2..8 mask skipped slots with kSkipExpert while
            // keeping original k_idx positions so M=1 and small-M reduction order match.
            constexpr std::uint32_t kSkipExpert = 0xFFFFFFFFu;
            auto* w1_ids = reinterpret_cast<std::uint32_t*>(host + s.off_wave1_ids);
            auto* w2_ids = reinterpret_cast<std::uint32_t*>(host + s.off_wave2_ids);
            std::uint32_t n_cached = 0;
            std::uint32_t n_missed = 0;
            for (std::uint32_t t = 0; t < M; ++t) {
                for (std::uint32_t k = 0; k < layer_k; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(t) * s.top_k + k;
                    const std::size_t widx = static_cast<std::size_t>(t) * layer_k + k;
                    const std::uint32_t eid = ids[idx];
                    if (residency.is_expert_missed(eid)) {
                        w1_ids[widx] = kSkipExpert;
                        w2_ids[widx] = eid;
                        ++n_missed;
                    } else {
                        w1_ids[widx] = eid;
                        w2_ids[widx] = kSkipExpert;
                        ++n_cached;
                    }
                }
            }
            split_waves = (n_cached > 0u && n_missed > 0u);
        }

        void* cmd1 = s.kernels->new_command_buffer();
        enc = s.kernels->begin_concurrent_compute_encoder(cmd1);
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
        if (split_waves) {
            if (residency.on_split_wave_dispatch) {
                residency.on_split_wave_dispatch();
            }
            barrier("shexp_scale");
            s.moe->encode_moe_forward(
                enc, to_metal_quant(weights.expert_layout.gate_type),
                to_metal_quant(weights.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                residency.expert_cache, residency.expert_cache_offset, residency.staging_ring,
                residency.staging_ring_offset, residency.slot_table, residency.slot_table_offset,
                residency.slot_stride_bytes, weights.expert_layout.gate_offset,
                weights.expert_layout.up_offset, weights.expert_layout.down_offset,
                residency.down_scale, residency.down_scale_offset, sb, s.off_x_ffn, sb,
                s.off_wave1_ids, sb, s.off_topk_weights,
                sb, s.off_moe_out, sb, s.off_moe_scratch,
                M, s.n_experts, layer_k, s.d, s.expert_ff,
                /*x_is_f16=*/true, /*out_is_f16=*/false,
                /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0, /*force_prefill=*/false,
                residency.cache_is_soa, /*skip_reduce=*/true);
        }
        s.kernels->end_compute_encoder(enc);
        const std::uint64_t w1_ev = residency.encode_wave_signal(cmd1);
        s.kernels->commit_async(cmd1);
        if (residency.defer_ffn_commit) {
            residency.defer_ffn_commit(cmd1, mode + "ssm.wave1_gpu");
        } else {
            s.kernels->release_command_buffer(cmd1);
        }

        // Wave 2 (cmd2): GPU waits on both `io_ev` (NVMe + SoA repack) and `w1_ev`
        // (Wave 1 scratch completion), executes missed experts + residual + HC update,
        // and stays open so layer l+1 appends its Phase 1 directly into cmd2.
        void* cmd2 = s.kernels->new_command_buffer();
        residency.encode_io_wait(cmd2, io_ev);
        residency.encode_wave_wait(cmd2, w1_ev);
        enc = s.kernels->begin_concurrent_compute_encoder(cmd2);
        if (split_waves) {
            s.moe->encode_moe_forward(
                enc, to_metal_quant(weights.expert_layout.gate_type),
                to_metal_quant(weights.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                residency.expert_cache, residency.expert_cache_offset, residency.staging_ring,
                residency.staging_ring_offset, residency.slot_table, residency.slot_table_offset,
                residency.slot_stride_bytes, weights.expert_layout.gate_offset,
                weights.expert_layout.up_offset, weights.expert_layout.down_offset,
                residency.down_scale, residency.down_scale_offset, sb, s.off_x_ffn, sb,
                s.off_wave2_ids, sb, s.off_topk_weights,
                sb, s.off_moe_miss_out, sb, s.off_moe_scratch, M, s.n_experts,
                layer_k, s.d, s.expert_ff, /*x_is_f16=*/true,
                /*out_is_f16=*/false, /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0,
                /*force_prefill=*/false, residency.cache_is_soa, /*skip_reduce=*/false,
                /*reduce_ids_buf=*/sb, /*reduce_ids_offset=*/s.off_topk_ids);
            barrier("moe_wave2");
            // Wave 1 and Wave 2 wrote disjoint pairs into scratch y_off and Wave 2's
            // moe_reduce_tokens reduced all pairs in the exact same order as all-hit.
            s.kernels->encode_residual_add(enc, sb, s.off_shared_out, sb, s.off_moe_miss_out, sb,
                                          s.off_moe_out, M * s.d, 1.0f, /*io_is_f16=*/true,
                                          /*b_is_f32=*/true);
            barrier("residual");
        } else {
            s.moe->encode_moe_forward(
                enc, to_metal_quant(weights.expert_layout.gate_type),
                to_metal_quant(weights.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                residency.expert_cache, residency.expert_cache_offset, residency.staging_ring,
                residency.staging_ring_offset, residency.slot_table, residency.slot_table_offset,
                residency.slot_stride_bytes, weights.expert_layout.gate_offset,
                weights.expert_layout.up_offset, weights.expert_layout.down_offset,
                residency.down_scale, residency.down_scale_offset, sb, s.off_x_ffn, sb,
                s.off_topk_ids, sb, s.off_topk_weights, sb, s.off_moe_miss_out, sb, s.off_moe_scratch, M,
                s.n_experts, layer_k, s.d, s.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/false,
                /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0, /*force_prefill=*/false,
                residency.cache_is_soa);
            barrier("moe");
            s.kernels->encode_residual_add(enc, sb, s.off_shared_out, sb, s.off_moe_miss_out, sb,
                                          s.off_moe_out, M * s.d, 1.0f, /*io_is_f16=*/true,
                                          /*b_is_f32=*/true);
            barrier("residual");
        }

        if (M <= metal::HyperConnection::kMaxBatchTile) {
            s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_ffn, streams, sb, 0, s.off_moe_out, M);
        } else {
            s.hc->update_batch(enc, s.hc_cfg, weights.hc_ffn, streams, sb, M, 0, s.off_moe_out);
        }
        if (prof.enabled()) prof.lap(mode + "ssm.hc_update_ffn_encode");
        if (can_join) {
            residency.set_joined_cmd_enc(cmd2, enc);
        } else {
            s.kernels->end_compute_encoder(enc);
            if (prof.enabled()) {
                prof.lap_gpu(mode + "ssm.wave2_gpu", s.kernels->commit_and_wait_gpu_ms(cmd2));
            } else {
                s.kernels->commit_and_wait(cmd2);
            }
        }
        return;
    }

    cmd = s.kernels->new_command_buffer();
    // Prefill MoE uses dispatchThreadgroupsWithIndirectBuffer; use a serial
    // compute encoder so Metal orders indirect-arg writes before dispatch (#370).
    enc = M > 8u ? s.kernels->begin_compute_encoder(cmd)
                 : s.kernels->begin_concurrent_compute_encoder(cmd);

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
        s.off_topk_ids, sb, s.off_topk_weights, sb, s.off_moe_miss_out, sb, s.off_moe_scratch, M,
        s.n_experts, layer_k, s.d, s.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/false,
        /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0, /*force_prefill=*/false,
        residency.cache_is_soa, /*skip_reduce=*/false, /*reduce_ids_buf=*/nullptr,
        /*reduce_ids_offset=*/0, residency.staging_is_soa);
    barrier("moe");

    s.kernels->encode_residual_add(enc, sb, s.off_shared_out, sb, s.off_moe_miss_out, sb,
                                  s.off_moe_out, M * s.d, 1.0f, /*io_is_f16=*/true,
                                  /*b_is_f32=*/true);
    barrier("residual");

    if (M <= metal::HyperConnection::kMaxBatchTile) {
        s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_ffn, streams, sb, 0, s.off_moe_out, M);
    } else {
        s.hc->update_batch(enc, s.hc_cfg, weights.hc_ffn, streams, sb, M, 0, s.off_moe_out);
    }
    if (prof.enabled()) prof.lap(mode + "ssm.hc_update_ffn_encode");
    if (use_async_overlap && can_join) {
        // All-hit Phase 2: leave `cmd` and `enc` open so layer l+1 appends its Phase 1
        // directly into the same compute encoder with a free in-encoder barrier.
        residency.set_joined_cmd_enc(cmd, enc);
    } else {
        s.kernels->end_compute_encoder(enc);
        if (M <= 8 && residency.defer_ffn_commit) {
            // Decode & small-batch speculative verify (M <= 8): commit without waiting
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
}

bool Qwen4ExpSsmLayer::can_fuse_router(std::uint32_t n_tokens,
                                       metal::QuantType router_qtype) const {
    const Impl& s = *impl_;
    return s.n_experts <= 512u && s.top_k <= 16u && n_tokens >= 1u && n_tokens <= 8u &&
           (router_qtype == metal::QuantType::F32 || router_qtype == metal::QuantType::F16);
}

void Qwen4ExpSsmLayer::encode_deferred_miss(void* cmd,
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
                                           std::uint32_t active_k,
                                           bool is_open_encoder) {
    Impl& s = *impl_;
    if (n_tokens == 0) return;
    if (cmd == nullptr) {
        throw std::invalid_argument("Qwen4ExpSsmLayer::encode_deferred_miss: cmd is null");
    }
    if (n_tokens > s.max_chunk_tokens) {
        throw std::invalid_argument(
            "Qwen4ExpSsmLayer::encode_deferred_miss: chunk exceeds max_chunk_tokens");
    }
    if (!can_fuse_router(n_tokens, weights.router.qtype)) {
        throw std::invalid_argument(
            "Qwen4ExpSsmLayer::encode_deferred_miss: ineligible for fused GPU router");
    }
    if (streams_f16 == nullptr) {
        throw std::invalid_argument(
            "Qwen4ExpSsmLayer::encode_deferred_miss: streams buffer is null");
    }
    if (weights.expert_layout.up_type != weights.expert_layout.gate_type) {
        throw std::runtime_error(
            "Qwen4ExpSsmLayer::encode_deferred_miss: gate and up quant types differ");
    }
    if (residency.expert_cache == nullptr || residency.slot_table == nullptr ||
        residency.slot_stride_bytes == 0) {
        throw std::invalid_argument(
            "Qwen4ExpSsmLayer::encode_deferred_miss: expert residency is not bound");
    }

    const std::uint32_t M = n_tokens;
    const std::size_t f16 = sizeof(std::uint16_t);
    void* sb = s.gpu();
    auto* streams = static_cast<std::uint8_t*>(streams_f16);

    // Single concurrent compute encoder across Phase 1, fused GPU router, and Phase 2.
    void* enc = is_open_encoder ? cmd : s.kernels->begin_concurrent_compute_encoder(cmd);
    s.hc->mix_batch(enc, s.hc_cfg, weights.hc_attn, streams, sb, M, 0, s.off_x_attn);
    s.kernels->encode_barrier(enc);

    const TensorSlice ssm_projs[4] = {weights.attn_qkv_gate, weights.attn_gate,
                                      weights.ssm_beta_alpha, weights.ssm_alpha};
    const std::size_t ssm_y[4] = {
        s.off_qkv_gate,
        s.off_qkv_gate + static_cast<std::size_t>(M) * s.qkv_dim * f16,
        s.off_beta_alpha,
        s.off_beta_alpha + static_cast<std::size_t>(M) * s.n_v_heads * f16};
    encode_linear_multi(*s.kernels, enc, ssm_projs, ssm_y, 4, sb, sb, s.off_x_attn, M);
    s.kernels->encode_barrier(enc);

    if (residency.replay_undo.buffer != nullptr) {
        s.gdn->forward_verify_record(
            enc, s.gdn_cfg,
            sb, s.off_qkv_gate,
            sb, s.off_beta_alpha + static_cast<std::size_t>(M) * s.n_v_heads * f16,
            sb, s.off_beta_alpha,
            sb, s.off_qkv_gate + static_cast<std::size_t>(M) * s.qkv_dim * f16,
            weights.ssm_conv1d.mtl_buffer, weights.ssm_conv1d.offset,
            weights.ssm_a.mtl_buffer, weights.ssm_a.offset,
            weights.ssm_dt_bias.mtl_buffer, weights.ssm_dt_bias.offset,
            weights.ssm_norm.mtl_buffer, weights.ssm_norm.offset,
            ssm_state, sb, s.off_gdn_out, M,
            residency.replay_undo.buffer,
            residency.replay_undo.k_offset,
            residency.replay_undo.delta_offset,
            residency.replay_undo.g_offset,
            sb, s.off_conv_scratch, s.conv_scratch_bytes,
            residency.replay_qkv_extra.buffer,
            residency.replay_qkv_extra.offset);
    } else {
        s.gdn->forward_offset(
            enc, s.gdn_cfg,
            sb, s.off_qkv_gate,
            sb, s.off_beta_alpha + static_cast<std::size_t>(M) * s.n_v_heads * f16,
            sb, s.off_beta_alpha,
            sb, s.off_qkv_gate + static_cast<std::size_t>(M) * s.qkv_dim * f16,
            weights.ssm_conv1d.mtl_buffer, weights.ssm_conv1d.offset,
            weights.ssm_a.mtl_buffer, weights.ssm_a.offset,
            weights.ssm_dt_bias.mtl_buffer, weights.ssm_dt_bias.offset,
            weights.ssm_norm.mtl_buffer, weights.ssm_norm.offset,
            ssm_state, sb, s.off_gdn_out, M,
            sb, s.off_wy_scratch, s.off_wy_scratch + s.wy_scratch_bytes,
            sb, s.off_conv_scratch, s.off_conv_scratch + s.conv_scratch_bytes);
    }
    s.kernels->encode_barrier(enc);

    encode_linear(*s.kernels, enc, weights.ssm_out, sb, s.off_gdn_out, sb, s.off_attn_proj, M);
    s.kernels->encode_barrier(enc);

    if (M <= metal::HyperConnection::kMaxBatchTile) {
        s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_attn, streams, sb, 0, s.off_attn_proj, M);
    } else {
        s.hc->update_batch(enc, s.hc_cfg, weights.hc_attn, streams, sb, M, 0, s.off_attn_proj);
    }
    s.kernels->encode_barrier(enc);

    s.hc->mix_batch(enc, s.hc_cfg, weights.hc_ffn, streams, sb, M, 0, s.off_x_ffn);
    s.kernels->encode_barrier(enc);

    encode_linear(*s.kernels, enc, weights.shexp_gate_inp, sb, s.off_x_ffn, sb,
                  s.off_shexp_scalar, M, /*x_is_f16=*/true, /*y_is_f16=*/false);
    // Fused GPU router inside the same concurrent encoder: resolves topk_slots
    // against persistent slot_table and sets miss_flag[0..M-1].
    s.moe->encode_router_fused(
        enc, weights.router.mtl_buffer, weights.router.offset, sb, s.off_x_ffn,
        residency.slot_table, residency.slot_table_offset,
        topk_ids_buf, topk_ids_offset,
        topk_weights_buf, topk_weights_offset,
        topk_slots_buf, topk_slots_offset,
        miss_flag_buf, miss_flag_offset,
        /*out_logits_buf=*/nullptr, 0,
        M, s.n_experts, s.d, s.top_k, /*renormalize=*/true, active_k,
        /*x_is_f16=*/true,
        /*w_is_f16=*/weights.router.qtype == metal::QuantType::F16,
        /*logit_scale=*/1.0f);
    s.kernels->encode_barrier(enc);

    // Phase 2: shared expert + routed MoE (via GPU-resolved topk_slots) -> HC update(ffn).
    const TensorSlice shexp_projs[2] = {weights.shexp_gate, weights.shexp_up};
    const std::size_t shexp_y[2] = {s.off_shexp_gate, s.off_shexp_up};
    encode_linear_multi(*s.kernels, enc, shexp_projs, shexp_y, 2, sb, sb, s.off_x_ffn, M);
    s.kernels->encode_barrier(enc);

    s.kernels->encode_swiglu(enc, sb, s.off_shexp_gate, sb, s.off_shexp_up, sb,
                            s.off_shexp_gate, M * s.shared_ff, /*io_is_f16=*/true);
    s.kernels->encode_barrier(enc);

    encode_linear(*s.kernels, enc, weights.shexp_down, sb, s.off_shexp_gate, sb,
                  s.off_shared_out, M);
    s.kernels->encode_barrier(enc);

    s.kernels->encode_row_sigmoid_scale_mul(enc, sb, s.off_shared_out, sb, s.off_shexp_scalar,
                                           sb, s.off_shared_out, M, s.d, /*io_is_f16=*/true);
    s.kernels->encode_barrier(enc);

    const std::uint32_t fwd_k =
        (M == 1u && active_k > 0u && active_k < s.top_k) ? active_k : s.top_k;
    s.moe->encode_moe_forward(
        enc, to_metal_quant(weights.expert_layout.gate_type),
        to_metal_quant(weights.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        residency.expert_cache, residency.expert_cache_offset, residency.staging_ring,
        residency.staging_ring_offset, residency.slot_table, residency.slot_table_offset,
        residency.slot_stride_bytes, weights.expert_layout.gate_offset,
        weights.expert_layout.up_offset, weights.expert_layout.down_offset,
        residency.down_scale, residency.down_scale_offset, sb, s.off_x_ffn,
        topk_ids_buf, topk_ids_offset, topk_weights_buf, topk_weights_offset,
        sb, s.off_moe_out, sb, s.off_moe_scratch, M,
        s.n_experts, fwd_k, s.d, s.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/true,
        topk_slots_buf, topk_slots_offset, /*force_prefill=*/false, residency.cache_is_soa);
    s.kernels->encode_barrier(enc);

    s.kernels->encode_residual_add(enc, sb, s.off_moe_out, sb, s.off_shared_out, sb,
                                  s.off_moe_out, M * s.d, 1.0f, /*io_is_f16=*/true);
    s.kernels->encode_barrier(enc);

    if (M <= metal::HyperConnection::kMaxBatchTile) {
        s.hc->update_from_mix(enc, s.hc_cfg, weights.hc_ffn, streams, sb, 0, s.off_moe_out, M);
    } else {
        s.hc->update_batch(enc, s.hc_cfg, weights.hc_ffn, streams, sb, M, 0, s.off_moe_out);
    }
    if (!is_open_encoder) {
        s.kernels->end_compute_encoder(enc);
    }
}

} // namespace m1infer::core
