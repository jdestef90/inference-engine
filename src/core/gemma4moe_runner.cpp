#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/core/warm_turn.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace m1infer::core {

namespace {

// Slot-table pool id for a routed expert that is not resident. The GPU
// router finalize turns it into a miss flag instead of an invalid dispatch.
constexpr std::uint32_t kMoEInvalidPool = 0xFFFFFFFFu;
constexpr std::size_t kNoTopkSlots = static_cast<std::size_t>(-1);

struct TapGuard {
    bool& flag;
    ~TapGuard() { flag = false; }
};

} // namespace

Gemma4MoeRunner::Gemma4MoeRunner(const ExpertStreamedModelPool& pool, const Gemma4Config& cfg,
                                 MemoryLedger* ledger, const Gemma4MoeRunnerOptions& opts)
    : cfg_(cfg)
    , pool_(&pool)
    , ledger_(ledger)
    , owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts)))
    , shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                 : *owned_shader_runtime_)
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , moe_kernels_(device_.handle(), shader_runtime_)
    , shared_event_(device_.handle())
    , residency_(pool_->expert_cache(), pool_->elastic_staging())
    , phase_sampler_(kernels_)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)) {
    deferred_miss_decode_ = opts.deferred_miss_decode;
    min_miss_free_tokens_ = opts.min_miss_free_tokens;
    pipeline_expert_io_ = opts.pipeline_expert_io;
    verify_admit_cache_ = opts.verify_admit_cache;
    if (!cfg_.is_moe) {
        throw std::runtime_error("Gemma4MoeRunner: config is not gemma4 MoE");
    }
    if (pool.expert_count() != cfg_.n_experts) {
        throw std::runtime_error("Gemma4MoeRunner: expert count mismatch with weight pack");
    }

    token_embd_ = require_tensor(pool, "token_embd.weight");
    output_norm_ = require_tensor(pool, "output_norm.weight");
    output_weight_ = pool.find_tensor("output.weight") != nullptr
                         ? require_tensor(pool, "output.weight")
                         : token_embd_;
    if (pool.find_tensor("rope_freqs.weight") != nullptr) {
        rope_freqs_ = require_tensor(pool, "rope_freqs.weight");
    }

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(pool, p + "post_attention_norm.weight");
        lw.ffn_norm = require_tensor(pool, p + "ffn_norm.weight");
        lw.post_ffw_norm = require_tensor(pool, p + "post_ffw_norm.weight");
        lw.post_ffw_norm_1 = require_tensor(pool, p + "post_ffw_norm_1.weight");
        lw.post_ffw_norm_2 = require_tensor(pool, p + "post_ffw_norm_2.weight");
        lw.pre_ffw_norm_2 = require_tensor(pool, p + "pre_ffw_norm_2.weight");
        lw.attn_q = require_tensor(pool, p + "attn_q.weight");
        lw.attn_k = require_tensor(pool, p + "attn_k.weight");
        lw.attn_q_norm = require_tensor(pool, p + "attn_q_norm.weight");
        lw.attn_k_norm = require_tensor(pool, p + "attn_k_norm.weight");
        lw.attn_output = require_tensor(pool, p + "attn_output.weight");
        if (has_tensor(pool, p + "attn_v.weight")) {
            lw.attn_v = require_tensor(pool, p + "attn_v.weight");
            lw.has_attn_v = true;
        }
        lw.ffn_gate = require_tensor(pool, p + "ffn_gate.weight");
        lw.ffn_up = require_tensor(pool, p + "ffn_up.weight");
        lw.ffn_down = require_tensor(pool, p + "ffn_down.weight");
        lw.router = require_tensor(pool, p + "ffn_gate_inp.weight");
        lw.router_scale = require_tensor(pool, p + "ffn_gate_inp.scale");
        if (has_tensor(pool, p + "ffn_down_exps.scale")) {
            lw.down_scale = require_tensor(pool, p + "ffn_down_exps.scale");
            lw.has_down_scale = true;
        }
        if (has_tensor(pool, p + "layer_output_scale.weight")) {
            const auto* tv = pool.find_tensor(p + "layer_output_scale.weight");
            const auto* base = static_cast<const std::uint8_t*>(pool.dense_buffer().contents()) +
                               tv->buffer_offset;
            if (tv->descriptor.type == weights::GgmlType::F32) {
                lw.layer_output_scale = *reinterpret_cast<const float*>(base);
            } else if (tv->descriptor.type == weights::GgmlType::F16) {
                lw.layer_output_scale =
                    static_cast<float>(*reinterpret_cast<const __fp16*>(base));
            } else {
                lw.layer_output_scale = 1.0f;
            }
            lw.has_layer_output_scale = true;
        }
        lw.expert_layout = pool.expert_layout(l);
    }

    // Scratch layout for the allocated chunk ceiling.
    const std::size_t M = allocated_max_chunk_tokens_;
    const std::size_t f16 = 2;
    const std::size_t q_cols = static_cast<std::size_t>(cfg_.n_q_heads) *
                               std::max(cfg_.key_length, cfg_.key_length_swa);
    std::size_t kv_cols = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        kv_cols = std::max(kv_cols,
                           static_cast<std::size_t>(cfg_.n_kv_heads(l)) * cfg_.head_dim(l));
    }
    const std::size_t zero_cols = std::max<std::size_t>(
        {cfg_.d_model, kv_cols, static_cast<std::size_t>(cfg_.n_experts) * 2u});

    std::size_t cur = 0;
    off_hidden_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_zero_ = cur; cur = align256(cur + M * zero_cols * f16);
    off_q_ = cur; cur = align256(cur + M * q_cols * f16);
    off_k_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_v_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_attn_out_ = cur; cur = align256(cur + M * q_cols * f16);
    off_ffn_gate_ = cur; cur = align256(cur + M * cfg_.d_ff * f16);
    off_ffn_up_ = cur; cur = align256(cur + M * cfg_.d_ff * f16);
    off_shared_out_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_moe_in_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_moe_out_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_moe_out2_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_router_logits_ = cur; cur = align256(cur + M * cfg_.n_experts * sizeof(float));
    off_router_candidates_ = cur;
    cur = align256(cur + 256u * sizeof(metal::TopKCandidate));
    off_topk_ids_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_topk_weights_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(float));
    off_topk_slots_ = cur;
    cur = align256(cur + M * cfg_.top_k_experts * sizeof(metal::MoEExpertSlot));
    off_miss_flag_ = cur; cur = align256(cur + 16u);
    off_wave_ids_ = cur; cur = align256(cur + cfg_.top_k_experts * sizeof(std::uint32_t));
    off_wave_weights_ = cur; cur = align256(cur + cfg_.top_k_experts * sizeof(float));
    off_prefill_wave_ids_ = cur;
    cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_prefill_wave2_ids_ = cur;
    cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_slot_table_ = cur;
    // Ping-pong: layer l+1 prepares its table while layer l's deferred MoE
    // encoder may still be reading the other one.
    cur = align256(cur + 2u * cfg_.n_experts * sizeof(metal::MoEExpertSlot));
    // Disjoint Wave-2 slot table for medium Mode-B split-wave overlap (#387).
    off_wave2_slot_table_ = cur;
    cur = align256(cur + cfg_.n_experts * sizeof(metal::MoEExpertSlot));
    // Deferred-miss decode (#123): per-layer table, id/weight row and flag.
    off_layer_slot_tables_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.n_layers) * cfg_.n_experts *
                             sizeof(metal::MoEExpertSlot));
    off_layer_topk_ids_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.n_layers) * cfg_.top_k_experts *
                             sizeof(std::uint32_t));
    off_layer_topk_weights_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.n_layers) * cfg_.top_k_experts *
                             sizeof(float));
    off_layer_miss_flags_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.n_layers) * 16u);
    const std::size_t moe_scratch =
        metal::MoEKernels::scratch_bytes(static_cast<std::uint32_t>(M), cfg_.n_experts,
                                         cfg_.top_k_experts, cfg_.d_model, cfg_.expert_ff);
    off_moe_scratch_ = cur; cur = align256(cur + std::max<std::size_t>(moe_scratch, 256));
    off_logits_ = cur; cur = align256(cur + static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    off_topk_scratch_ = cur;
    cur = align256(cur + std::max<std::size_t>(
                             metal::DenseKernels::topk_scratch_bytes(cfg_.vocab_size, 256), 256));
    const std::size_t topk_bytes = 256u * sizeof(metal::TopKCandidate);
    off_topk_out_[0] = cur;
    cur = align256(cur + topk_bytes);
    off_topk_out_[1] = cur;
    cur = align256(cur + topk_bytes);
    // Verify-only scratch (ticket #394): per-row post-final-norm h rows,
    // FP32 logits and top-k candidates (one row of 256 candidates per row).
    off_verify_logits_ = cur;
    cur = align256(cur + static_cast<std::size_t>(kMaxVerifyRows) * cfg_.vocab_size *
                             sizeof(float));
    off_verify_h_ = cur;
    cur = align256(cur + static_cast<std::size_t>(kMaxVerifyRows) * cfg_.d_model *
                             sizeof(std::uint16_t));
    off_verify_topk_ = cur;
    cur = align256(cur + static_cast<std::size_t>(kMaxVerifyRows) * 256u *
                             sizeof(metal::TopKCandidate));
    off_token_ids_ = cur; cur = align256(cur + M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device_.handle());
    std::memset(static_cast<std::uint8_t*>(scratch_.contents()) + off_zero_, 0,
                M * zero_cols * f16);
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
}

Gemma4MoeRunner::~Gemma4MoeRunner() {
    // An in-flight expert batch holds a callback into this runner and targets
    // the staging ring: it must finish before the scratch/event go away.
    try {
        drain_pending_io();
    } catch (...) {
    }
    scratch_.release();
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

void Gemma4MoeRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    if (chunk_tokens == 0 || chunk_tokens > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Gemma4MoeRunner::set_max_chunk_tokens: must be in [1, allocated_max_chunk_tokens]");
    }
    max_chunk_tokens_ = chunk_tokens;
}

MoeRunnerSnapshot Gemma4MoeRunner::snapshot() const {
    MoeRunnerSnapshot snap;
    snap.scratch_bytes = scratch_reserved_;
    populate_moe_snapshot_common(snap, pool_, ledger_);
    snap.io_drains = io_drains_;
    snap.io_blocking_drains = io_blocking_drains_;
    snap.deferred_miss_passes = deferred_miss_passes_;
    snap.deferred_miss_fallbacks = deferred_miss_fallbacks_;
    snap.mode_b_split_wave_dispatches = mode_b_split_wave_dispatches_;
    snap.verify_command_buffers = verify_command_buffers_;
    snap.last_verify_union_unique = last_verify_union_unique_;
    snap.gemma4 = Gemma4MoeDiagnostics{
        .verify_routed_tokens = verify_routed_tokens_,
    };
    return snap;
}

ActivePrefixState Gemma4MoeRunner::create_prefix_state(std::uint32_t max_seq_len,
                                                         metal::KvQuantType kv_type) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = 256;
    st.kv_type = kv_type;
    st.attn_cfg = cfg_.padded_attn_config(0, kv_type);
    st.max_pages = (max_seq_len + st.page_tokens - 1u) / st.page_tokens;
    if (st.max_pages == 0) {
        st.max_pages = 1;
    }
    st.page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) {
        pt[p] = p;
    }
    const std::uint32_t ring_pages = cfg_.swa_ring_pages();
    const std::size_t swa_pool_bytes =
        static_cast<std::size_t>(ring_pages) * cfg_.swa_page_stride_bytes(kv_type);
    const std::size_t global_pool_bytes =
        static_cast<std::size_t>(st.max_pages) * cfg_.global_page_stride_bytes(kv_type);
    if (cfg_.n_swa_layers() > 0) {
        st.swa_page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
        auto* swa_pt = static_cast<std::uint32_t*>(st.swa_page_table_buf.contents());
        for (std::uint32_t p = 0; p < st.max_pages; ++p) {
            swa_pt[p] = p % ring_pages;
        }
    }
    st.layer_state_index.resize(cfg_.n_layers);
    st.layer_is_full_attention.assign(cfg_.n_layers, true);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        st.layer_state_index[l] = st.attn_kv.size();
        ActivePrefixState::AttentionLayerKv kv;
        kv.layer_idx = l;
        if (cfg_.is_swa(l)) {
            kv.is_swa_ring = true;
            kv.ring_pages = ring_pages;
            kv.k_pages = metal::ZeroCopyBuffer(swa_pool_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(swa_pool_bytes);
        } else {
            kv.k_pages = metal::ZeroCopyBuffer(global_pool_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(global_pool_bytes);
        }
        st.attn_kv.push_back(std::move(kv));
    }
    return st;
}

void Gemma4MoeRunner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    last_h_in_verify_ = false;
    last_hidden_row_ = token_row_idx;
    const std::size_t row_off =
        off_hidden_ + static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    if (can_fuse_rmsnorm_linear(&output_weight_, 1u, 1u, /*force_gemm=*/false)) {
        encode_rmsnorm_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), row_off,
                              output_norm_, nullptr, 0, scratch_.native_buffer(), off_logits_, 1u,
                              cfg_.rms_norm_eps, 0.0f, 1.0f, true, false, true, false, true, false);
    } else {
        kernels_.encode_rmsnorm(cmd_buf, scratch_.native_buffer(), row_off, output_norm_.mtl_buffer,
                                output_norm_.offset, scratch_.native_buffer(), off_norm_, 1,
                                cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true);
        encode_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), off_norm_,
                      scratch_.native_buffer(), off_logits_, 1, true, false);
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels_.encode_barrier(cmd_buf);
        kernels_.encode_softcap(cmd_buf, scratch_.native_buffer(), off_logits_, cfg_.vocab_size,
                                cfg_.final_logit_softcapping, false);
    }
}

// Batched verification LM head (1..5 rows): writes the post-final-norm
// h_nextn rows into verify scratch, projects all rows to FP32 logits, applies
// softcap, and snapshots each row's greedy top-1 candidate. The fused /
// unfused choice mirrors run_lm_head() so each verify row's logits are
// bit-identical to the same token decoded alone.
void Gemma4MoeRunner::run_verify_lm_head(void* cmd_buf, std::uint32_t rows) {
    void* sb = scratch_.native_buffer();
    if (can_fuse_rmsnorm_linear(&output_weight_, 1u, rows, /*force_gemm=*/false)) {
        encode_rmsnorm_linear(kernels_, cmd_buf, output_weight_, sb, off_hidden_, output_norm_,
                              nullptr, 0, sb, off_verify_logits_, rows, cfg_.rms_norm_eps, 0.0f,
                              1.0f, true, false, true, false, true, false);
        // Also materialize the post-final-norm F16 rows for MTP pairing.
        kernels_.encode_rmsnorm(cmd_buf, sb, off_hidden_, output_norm_.mtl_buffer,
                                output_norm_.offset, sb, off_verify_h_, rows, cfg_.d_model,
                                cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    } else {
        kernels_.encode_rmsnorm(cmd_buf, sb, off_hidden_, output_norm_.mtl_buffer,
                                output_norm_.offset, sb, off_verify_h_, rows, cfg_.d_model,
                                cfg_.rms_norm_eps, 0.0f, true, false, true, true);
        encode_linear(kernels_, cmd_buf, output_weight_, sb, off_verify_h_, sb, off_verify_logits_,
                      rows, true, false);
    }
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels_.encode_barrier(cmd_buf);
        kernels_.encode_softcap(cmd_buf, sb, off_verify_logits_,
                                rows * cfg_.vocab_size, cfg_.final_logit_softcapping, false);
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::size_t row_logits =
            off_verify_logits_ + static_cast<std::size_t>(r) * cfg_.vocab_size * sizeof(float);
        const std::size_t row_topk =
            off_verify_topk_ + static_cast<std::size_t>(r) * 256u * sizeof(metal::TopKCandidate);
        kernels_.encode_topk(cmd_buf, sb, row_logits, sb, row_topk, sb, off_topk_scratch_,
                             cfg_.vocab_size, 1u, false);
    }
}

// Attention phase: leaves attn_out (post-attention residual) in the hidden
// buffer, mirroring Gemma4PrefillRunner steps 1-6.
void Gemma4MoeRunner::run_attn_phase(void* cmd_buf, const LayerView& lw, ActivePrefixState& state,
                                     const ActivationChunk& act) {
    const std::uint32_t M = act.n_tokens;
    const std::uint32_t layer = lw.layer_idx;
    const bool prefill_math = act.prefill_math;
    const std::uint32_t d_head = cfg_.head_dim(layer);
    const std::uint32_t n_kv = cfg_.n_kv_heads(layer);
    void* sb = scratch_.native_buffer();
    void* x_buf = act.mtl_buffer;
    const std::size_t x_off = act.offset;

    auto rms = [&](const void* x, std::size_t xoff, const TensorSlice& w, void* out,
                   std::size_t ooff, std::uint32_t rows, std::uint32_t dim, bool has_weight) {
        kernels_.encode_rmsnorm(cmd_buf, x, xoff, w.mtl_buffer, w.offset, out, ooff, rows, dim,
                                cfg_.rms_norm_eps, 0.0f, true, false, true, has_weight);
    };

    // 1. Pre-attention RMSNorm (Gemma sandwich: 1 + w, GGUF-baked into norm weights)
    // + 2. Q/K/V projections (V = pre-norm K on global layers without attn_v).
    const std::uint32_t kv_count = M * n_kv * d_head;
    const TensorSlice qkv_ws[3] = {lw.attn_q, lw.attn_k, lw.attn_v};
    const std::size_t qkv_ys[3] = {off_q_, off_k_, off_v_};
    const std::uint32_t n_qkv = lw.has_attn_v ? 3u : 2u;
    if (M == 1u && can_fuse_rmsnorm_linear(qkv_ws, n_qkv, M, prefill_math)) {
        for (std::uint32_t i = 0; i < n_qkv; ++i) {
            encode_rmsnorm_linear(kernels_, cmd_buf, qkv_ws[i], x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, qkv_ys[i], M, cfg_.rms_norm_eps);
        }
        kernels_.encode_barrier_if_concurrent(cmd_buf);
    } else {
        kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                                sb, off_norm_, M, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false,
                                true, true);
        encode_linear_multi(kernels_, cmd_buf, qkv_ws, qkv_ys, n_qkv, sb, sb, off_norm_, M, true,
                            true, prefill_math);
    }
    if (!lw.has_attn_v) {
        kernels_.encode_residual_add(cmd_buf, sb, off_zero_, sb, off_k_, sb, off_v_, kv_count,
                                     1.0f, true);
    }

    // 3. Per-head Q/K RMSNorm (1 + w); V RMSNorm without weights.
    kernels_.encode_rmsnorm(cmd_buf, sb, off_q_, lw.attn_q_norm.mtl_buffer,
                            lw.attn_q_norm.offset, sb, off_q_, M * cfg_.n_q_heads, d_head,
                            cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    kernels_.encode_rmsnorm(cmd_buf, sb, off_k_, lw.attn_k_norm.mtl_buffer,
                            lw.attn_k_norm.offset, sb, off_k_, M * n_kv, d_head,
                            cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    rms(sb, off_v_, lw.attn_v, sb, off_v_, M * n_kv, d_head, false);

    // 4. RoPE (per-layer SWA/global dims and bases; global layers apply the
    //    GGUF proportional-rope frequency factors).
    const std::uint32_t rot_dim = cfg_.rope_rot_dim(layer);
    const std::uint32_t freq_dim = cfg_.rope_freq_dim(layer);
    const bool global_layer = !cfg_.is_swa(layer);
    const void* freq_buf = (global_layer && rope_freqs_.mtl_buffer != nullptr)
                               ? rope_freqs_.mtl_buffer
                               : nullptr;
    const std::size_t freq_off = freq_buf != nullptr ? rope_freqs_.offset : 0;
    kernels_.encode_rope(cmd_buf, sb, off_q_, sb, off_q_, nullptr, 0, M, cfg_.n_q_heads, d_head,
                         rot_dim, act.start_pos, cfg_.rope_base(layer), 1.0f, true, true, freq_dim,
                         freq_buf, freq_off);
    kernels_.encode_rope(cmd_buf, sb, off_k_, sb, off_k_, nullptr, 0, M, n_kv, d_head, rot_dim,
                         act.start_pos, cfg_.rope_base(layer), 1.0f, true, true, freq_dim,
                         freq_buf, freq_off);

    // 5. Paged FlashAttention (scale 1.0, SWA-1024 on sliding layers).
    const auto attn_cfg = cfg_.padded_attn_config(layer, state.kv_type);
    const std::size_t kv_idx = state.layer_state_index[layer];
    auto& kv = state.attn_kv[kv_idx];
    void* pt_buf = state.page_table_for(kv);
    const std::uint32_t kv_len = act.start_pos + M;
    if (kv.is_swa_ring) {
        const std::size_t q_row_bytes =
            static_cast<std::size_t>(cfg_.n_q_heads) * d_head * sizeof(std::uint16_t);
        const std::size_t kv_row_bytes =
            static_cast<std::size_t>(n_kv) * d_head * sizeof(std::uint16_t);
        // Keep each SWA ring write inside a single logical page so a chunk
        // crossing a page boundary never overwrites live window tokens.
        for (std::uint32_t off = 0; off < M;) {
            const std::uint32_t sub_start = act.start_pos + off;
            const std::uint32_t page_rem =
                attn_cfg.page_tokens - (sub_start % attn_cfg.page_tokens);
            const std::uint32_t sub_m = std::min(page_rem, M - off);
            const std::uint32_t sub_kv_len = sub_start + sub_m;
            paged_attn_.append_kv_offset(cmd_buf, attn_cfg,
                                         sb, off_k_ + off * kv_row_bytes,
                                         sb, off_v_ + off * kv_row_bytes,
                                         kv.k_buf(), kv.v_buf(), pt_buf,
                                         sub_start, sub_m);
            paged_attn_.forward_offset_split_auto(cmd_buf, attn_cfg,
                                                  sb, off_q_ + off * q_row_bytes,
                                                  kv.k_buf(), kv.v_buf(), pt_buf,
                                                  sb, off_attn_out_ + off * q_row_bytes,
                                                  sub_start, sub_m, sub_kv_len, prefill_math);
            off += sub_m;
        }
    } else {
        paged_attn_.append_kv_offset(cmd_buf, attn_cfg, sb, off_k_, sb, off_v_, kv.k_buf(), kv.v_buf(),
                                     pt_buf, act.start_pos, M);
        paged_attn_.forward_offset_split_auto(cmd_buf, attn_cfg, sb, off_q_, kv.k_buf(), kv.v_buf(),
                                              pt_buf, sb, off_attn_out_,
                                              act.start_pos, M, kv_len, prefill_math);
    }

    // 6. Output projection + post-attention sandwich RMSNorm + residual.
    encode_linear(kernels_, cmd_buf, lw.attn_output, sb, off_attn_out_, sb, off_norm_, M, true,
                  true, prefill_math);
    kernels_.encode_rmsnorm(cmd_buf, sb, off_norm_, lw.post_attention_norm.mtl_buffer,
                            lw.post_attention_norm.offset, sb, off_norm_, M, cfg_.d_model,
                            cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    kernels_.encode_residual_add(cmd_buf, x_buf, x_off, sb, off_norm_, x_buf, x_off,
                                 M * cfg_.d_model, 1.0f, true);
}

// Dense (shared) GeGLU branch on attn_out (hidden): ffn_norm -> GeGLU ->
// post_ffw_norm_1, written to off_shared_out_.
void Gemma4MoeRunner::run_dense_branch(void* cmd_buf, const LayerView& lw, std::uint32_t tokens,
                                       bool prefill_math) {
    void* sb = scratch_.native_buffer();
    const TensorSlice ws[2] = {lw.ffn_gate, lw.ffn_up};
    const std::size_t ys[2] = {off_ffn_gate_, off_ffn_up_};
    if (tokens == 1u && can_fuse_rmsnorm_linear(ws, 2u, tokens, prefill_math)) {
        for (std::uint32_t i = 0; i < 2u; ++i) {
            encode_rmsnorm_linear(kernels_, cmd_buf, ws[i], sb, off_hidden_, lw.ffn_norm,
                                  nullptr, 0, sb, ys[i], tokens, cfg_.rms_norm_eps);
        }
        kernels_.encode_barrier_if_concurrent(cmd_buf);
    } else {
        kernels_.encode_rmsnorm(cmd_buf, sb, off_hidden_, lw.ffn_norm.mtl_buffer, lw.ffn_norm.offset,
                                sb, off_norm_, tokens, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true,
                                false, true, true);
        encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, tokens, true, true,
                            prefill_math);
    }
    kernels_.encode_geglu(cmd_buf, sb, off_ffn_gate_, sb, off_ffn_up_, sb, off_ffn_gate_,
                          tokens * cfg_.d_ff, true);
    encode_linear(kernels_, cmd_buf, lw.ffn_down, sb, off_ffn_gate_, sb, off_shared_out_, tokens,
                  true, true, prefill_math);
    kernels_.encode_rmsnorm(cmd_buf, sb, off_shared_out_, lw.post_ffw_norm_1.mtl_buffer,
                            lw.post_ffw_norm_1.offset, sb, off_shared_out_, tokens, cfg_.d_model,
                            cfg_.rms_norm_eps, 0.0f, true, false, true, true);
}

void Gemma4MoeRunner::build_slot_table_from_cache(std::uint32_t layer, std::size_t table_off) {
    auto* table = reinterpret_cast<metal::MoEExpertSlot*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + table_off);
    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
        if (const auto slot = residency_.peek_slot(layer, e); slot.has_value()) {
            table[e] = {0u, *slot};
        } else {
            table[e] = {kMoEInvalidPool, 0u};
        }
    }
}

bool Gemma4MoeRunner::all_experts_resident() const {
    // Decode asks this every token: the cache cannot hold all experts unless it
    // has at least that many slots, so reject in O(1) before the full scan.
    if (static_cast<std::uint64_t>(residency_.resident_count()) <
        static_cast<std::uint64_t>(cfg_.n_layers) * cfg_.n_experts) {
        return false;
    }
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (!residency_.contains(l, e)) {
                return false;
            }
        }
    }
    return true;
}

Gemma4MoeRunner::RouterBuffers Gemma4MoeRunner::classic_router_buffers(
    std::uint32_t layer) const {
    RouterBuffers rb;
    rb.slot_table = off_slot_table_ + (static_cast<std::size_t>(layer) & 1u) * cfg_.n_experts *
                                         sizeof(metal::MoEExpertSlot);
    rb.topk_ids = off_topk_ids_;
    rb.topk_weights = off_topk_weights_;
    rb.topk_slots = off_topk_slots_;
    rb.miss_flag = off_miss_flag_;
    return rb;
}

Gemma4MoeRunner::RouterBuffers Gemma4MoeRunner::deferred_router_buffers(
    std::uint32_t layer) const {
    RouterBuffers rb;
    rb.slot_table = off_layer_slot_tables_ + static_cast<std::size_t>(layer) * cfg_.n_experts *
                                              sizeof(metal::MoEExpertSlot);
    rb.topk_ids = off_layer_topk_ids_ +
                  static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(std::uint32_t);
    rb.topk_weights = off_layer_topk_weights_ +
                      static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(float);
    rb.topk_slots = off_topk_slots_;
    rb.miss_flag = off_layer_miss_flags_ + static_cast<std::size_t>(layer) * 16u;
    return rb;
}

ExpertStreamer::Batch Gemma4MoeRunner::submit_expert_loads(
    std::uint32_t layer, const std::vector<ExpertLoadItem>& items, std::uint32_t ring_side,
    std::function<void(bool)> on_complete) {
    std::vector<ExpertStreamer::Job> jobs;
    std::vector<std::uint32_t> soa_cache_slots;
    const bool repack_cache = pool_->soa_repack_enabled();
    const auto& pack = pool_->weight_pack();
    const std::uint64_t side_base = active_ring_side_offset(ring_side);
    auto* cache_base = static_cast<std::uint8_t*>(pool_->expert_cache_buffer().contents());
    auto* ring_base = static_cast<std::uint8_t*>(pool_->staging_ring_buffer().contents());
    for (const auto& item : items) {
        const auto* ext = pack.find_expert(layer, item.expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Gemma4MoeRunner: expert extent not found");
        }
        const std::uint32_t mapped_slot =
            item.pool_id == 0 ? item.slot_index : map_staging_slot(ring_side, item.slot_index);
        std::uint8_t* dst = item.pool_id == 0
                                ? cache_base + static_cast<std::uint64_t>(mapped_slot) *
                                                   pool_->slot_stride_bytes()
                                : ring_base + side_base +
                                      static_cast<std::uint64_t>(mapped_slot) *
                                          pool_->slot_stride_bytes();
        auto expert_jobs = expert_stream_jobs(*ext, pack.is_m1pack(), dst);
        jobs.insert(jobs.end(), expert_jobs.begin(), expert_jobs.end());
        if (repack_cache && item.pool_id == 0u) {
            soa_cache_slots.push_back(mapped_slot);
        }
    }
    if (soa_cache_slots.empty() && !on_complete) {
        return pool_->streamer().submit(std::move(jobs));
    }
    // Repack admitted IQ4_NL/IQ4_XS Expert Cache slots to SoA on the finishing
    // I/O worker before signalling the event the GPU waits on (#438).
    // On error, skip repack or capture exception, still invoke on_complete so
    // any encoded command buffer cannot hang, and rethrow so wait() surfaces it.
    return pool_->streamer().submit(
        std::move(jobs), false,
        [this, layer, slots = std::move(soa_cache_slots),
         cb = std::move(on_complete)](bool ok) mutable {
            std::exception_ptr repack_error;
            if (ok) {
                try {
                    for (const std::uint32_t slot : slots) {
                        (void)pool_->repack_expert_slot_soa(layer, slot);
                    }
                } catch (...) {
                    repack_error = std::current_exception();
                }
            }
            if (cb) {
                cb(ok);
            }
            if (repack_error) {
                std::rethrow_exception(repack_error);
            }
        });
}

void Gemma4MoeRunner::drain_pending_io() {
    if (!pending_io_) {
        return;
    }
    pending_io_ = false;
    ++io_drains_;
    if (!pending_io_batch_.done()) {
        ++io_blocking_drains_;
    }
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
    pending_io_batch_.wait();
    prof.lap("moe.io_wait");
}

Gemma4MoeRunner::ModeAPrefetch Gemma4MoeRunner::maybe_prefetch(std::uint32_t layer,
                                                                 std::uint32_t side) {
    ModeAPrefetch pf;
    pf.layer = layer;
    pf.side = side;
    const std::uint32_t slots_per_side = active_staging_slots_per_side();
    const auto plan = residency_.plan_whole_layer_prefetch(layer, cfg_.n_experts, slots_per_side);
    if (!plan.has_value()) {
        pf.ring_slot_of.assign(cfg_.n_experts, -1);
        return pf; // too many misses: caller falls back to per-wave loads
    }
    pf.ring_slot_of = plan->ring_slot_of;
    std::vector<ExpertLoadItem> items;
    items.reserve(plan->experts_to_stream.size());
    for (std::size_t i = 0; i < plan->experts_to_stream.size(); ++i) {
        items.push_back({plan->experts_to_stream[i], 1u, plan->ring_slots[i]});
    }
    pf.event_value = shared_event_.next_value();
    // Finding #2: signal the shared event from the worker on I/O
    // completion (after any SoA cache repack); the GPU wait is encoded later,
    // while this batch may still be in flight -- never batch.wait() before encoding.
    pf.batch = submit_expert_loads(
        layer, items, side, [this, ev = pf.event_value](bool) { shared_event_.signal(ev); });
    pf.active = true;
    return pf;
}

void Gemma4MoeRunner::run_chunk(std::uint32_t chunk_n, std::uint32_t start_pos,
                                ActivePrefixState& state, bool flush_tail,
                                bool prefill_math) {
    void* sb = scratch_.native_buffer();
    // Verification always takes the per-layer Mode-A routed-union path below;
    // never let it flip the regular chunk-size Mode-A heuristic.
    const bool mode_a = !verify_mode_ && chunk_n >= kModeBMaxTokens;
    // Ensure elastic staging slots are borrowed for every entry point that
    // invokes run_chunk (decode_step, prefill).
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        elastic_staging_ = residency_.borrow_staging(
            mode_a ? pool_->budget().staging_slots_per_side
                   : std::min({chunk_n * cfg_.top_k_experts, cfg_.n_experts,
                               pool_->budget().staging_slots_per_side}),
            /*double_buffered=*/mode_a);
    }
    struct ElasticReset {
        ExpertResidency::StagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    pipeline_warm_cb_ = !mode_a && (!verify_mode_ || verify_admit_cache_);
    pending_warm_cmd_ = nullptr;
    pending_warm_enc_ = nullptr;
    phase_sampler_.forget();
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
    struct PipelineGuard {
        Gemma4MoeRunner& self;
        bool active = true;
        ~PipelineGuard() {
            if (!active) return;
            self.pipeline_warm_cb_ = false;
            if (self.pending_warm_cmd_ != nullptr) {
                void* cmd = self.pending_warm_cmd_;
                self.pending_warm_cmd_ = nullptr;
                if (self.pending_warm_enc_ != nullptr) {
                    self.kernels_.end_compute_encoder(self.pending_warm_enc_);
                    self.pending_warm_enc_ = nullptr;
                    self.phase_sampler_.forget();
                }
                self.kernels_.commit_and_wait(cmd);
                self.pending_dispatch_scope_.reset();
            }
            self.drain_pending_io();
        }
    } guard{*this};

    // Embedding lookup (scaled by sqrt(d_model), Gemma-style) into hidden.
    {
        void* cmd = kernels_.new_command_buffer();
        void* enc = kernels_.begin_compute_encoder(cmd);
        kernels_.encode_embed_lookup(enc, token_embd_.qtype, token_embd_.mtl_buffer,
                                     token_embd_.offset, sb, off_token_ids_, sb, off_hidden_,
                                     chunk_n, cfg_.d_model, true);
        kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_hidden_, sb, off_hidden_,
                                     chunk_n * cfg_.d_model,
                                     std::sqrt(static_cast<float>(cfg_.d_model)), true);
        kernels_.end_compute_encoder(enc);
        kernels_.commit_and_wait(cmd);
        if (verify_mode_) {
            ++verify_command_buffers_;
        }
    }
    // A multi-token prefill chunk keeps the tiled GEMM/tiled attention path for
    // every M so its arithmetic does not depend on how the prompt was split
    // (#108). A single token is the decode path and keeps the GEMV kernels.
    ActivationChunk act{sb, off_hidden_, chunk_n, start_pos, cfg_.d_model, prefill_math};
    cur_prefetch_ = mode_a ? maybe_prefetch(0, 0) : ModeAPrefetch{};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        void* pass_cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        act = run_layer_stage(pass_cmd, act, l, state).updated_activations;
    }
    cur_prefetch_ = {};
    pipeline_warm_cb_ = false;
    if (flush_tail && pending_warm_cmd_ != nullptr) {
        void* cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
            phase_sampler_.forget();
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(cmd));
        pending_dispatch_scope_.reset();
        prof.dump("hidden", stage_tag(chunk_n, start_pos, cfg_.n_layers - 1u),
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                  chunk_n * cfg_.d_model, /*src_is_f16=*/true);
    }
    last_hidden_rows_ = chunk_n;
    last_hidden_row_ = chunk_n > 0 ? chunk_n - 1u : 0u;
    guard.active = false;
}

PrefillStageResult Gemma4MoeRunner::run_layer_stage(void* cmd_buf, const ActivationChunk& act,
                                                    std::uint32_t l, ActivePrefixState& state) {
    const std::uint32_t chunk_n = act.n_tokens;
    void* sb = scratch_.native_buffer();
    const std::size_t slot_off = off_slot_table_ +
        (static_cast<std::size_t>(l) & 1u) * cfg_.n_experts * sizeof(metal::MoEExpertSlot);
    const bool mode_a = !verify_mode_ && chunk_n >= kModeBMaxTokens;
    const std::uint32_t slots_per_side = active_staging_slots_per_side();

    StageProfiler& prof = StageProfiler::instance();
    const std::string layer_tag =
        prof.diagnosing() ? stage_tag(chunk_n, act.start_pos, l) : std::string();
    auto dump_hidden = [&](const std::string& tag) {
        prof.dump("hidden", tag,
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                  chunk_n * cfg_.d_model, /*src_is_f16=*/true);
    };
    auto dump_ffn_out = [&](const std::string& tag) {
        prof.dump("ffn_out", tag,
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_moe_out_,
                  chunk_n * cfg_.d_model, /*src_is_f16=*/true);
    };

    auto* slot_table_ptr =
        reinterpret_cast<metal::MoEExpertSlot*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                slot_off);
    auto build_slot_table = [&](const std::unordered_map<std::uint32_t, ExpertPlacement>& by_expert,
                                std::uint32_t ring_side = 0u) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            slot_table_ptr[e] = {kMoEInvalidPool, 0u};
        }
        for (const auto& [e, p] : by_expert) {
            const std::uint32_t mapped =
                p.pool_id == 0 ? p.slot_index : map_staging_slot(ring_side, p.slot_index);
            slot_table_ptr[e] = {p.pool_id, mapped};
        }
    };
    // Warm decode: index every resident expert so GPU-resolved routes can read
    // their row offsets without the host knowing which experts were routed.
    auto build_slot_table_from_cache = [&]() {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (const auto slot = residency_.peek_slot(l, e); slot.has_value()) {
                slot_table_ptr[e] = {0u, *slot};
            } else {
                slot_table_ptr[e] = {kMoEInvalidPool, 0u};
            }
        }
    };
    // Router logits are scaled by 1/sqrt(d_model) on GPU before softmax;
    // top-k weights renormalize to sum 1 (llama.cpp gemma4 norm_w=true).
    auto compute_routes = [&]() {
        std::vector<RouterTopK> routes;
        routes.reserve(chunk_n);
        const auto* logits = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_logits_);
        for (std::uint32_t t = 0; t < chunk_n; ++t) {
            const auto* row = logits + static_cast<std::size_t>(t) * cfg_.n_experts;
            routes.push_back(compute_router_topk(
                std::span<const float>(row, cfg_.n_experts), cfg_.top_k_experts,
                /*renormalize=*/true));
        }
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_ids_);
        auto* ws = reinterpret_cast<float*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                            off_topk_weights_);
        for (std::uint32_t t = 0; t < chunk_n; ++t) {
            for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                ids[static_cast<std::size_t>(t) * cfg_.top_k_experts + k] = routes[t].ids[k];
                ws[static_cast<std::size_t>(t) * cfg_.top_k_experts + k] = routes[t].weights[k];
            }
        }
        return routes;
    };
    auto encode_moe = [&](void* cmd, const LayerView& lw, std::uint32_t token_begin,
                          std::uint32_t token_count, std::uint32_t topk, std::size_t ids_off,
                          std::size_t weights_off, std::size_t moe_out_off,
                          std::uint32_t ring_side, std::size_t slots_off = kNoTopkSlots,
                          bool skip_reduce = false, std::size_t reduce_ids_off = kNoTopkSlots,
                          std::size_t slot_table_override = kNoTopkSlots) {
        const std::size_t eff_slot_off =
            slot_table_override == kNoTopkSlots ? slot_off : slot_table_override;
        moe_kernels_.encode_moe_forward(
            cmd, to_metal_quant(lw.expert_layout.gate_type),
            to_metal_quant(lw.expert_layout.down_type), metal::MoEActivation::GeGLU,
            pool_->expert_cache_buffer().native_buffer(), 0,
            pool_->staging_ring_buffer().native_buffer(),
            active_ring_side_offset(ring_side), sb,
            eff_slot_off, pool_->slot_stride_bytes(), lw.expert_layout.gate_offset,
            lw.expert_layout.up_offset, lw.expert_layout.down_offset,
            lw.has_down_scale ? pool_->dense_buffer().native_buffer() : nullptr,
            lw.has_down_scale ? lw.down_scale.offset : 0, sb,
            off_moe_in_ + static_cast<std::size_t>(token_begin) * cfg_.d_model * sizeof(std::uint16_t),
            sb, ids_off, sb, weights_off, sb, moe_out_off, sb, off_moe_scratch_, token_count,
            cfg_.n_experts, topk, cfg_.d_model, cfg_.expert_ff, true, true,
            slots_off == kNoTopkSlots ? nullptr : sb,
            slots_off == kNoTopkSlots ? 0 : slots_off, act.prefill_math,
            pool_->soa_repack_enabled(), skip_reduce,
            reduce_ids_off == kNoTopkSlots ? nullptr : sb,
            reduce_ids_off == kNoTopkSlots ? 0 : reduce_ids_off);
    };
    // Combine shared + MoE outputs: moe_out = post_ffw_norm(shared + moe),
    // hidden += moe_out, then per-layer output scale.
    auto finish_ffn = [&](void* cmd, const LayerView& lw, bool add_moe_out, bool add_moe_out2) {
        const std::uint32_t count = chunk_n * cfg_.d_model;
        // moe_out holds the cached wave when add_moe_out; moe_out2 holds the
        // streamed miss wave. Combine into moe_out without reading stale data.
        if (add_moe_out2 && add_moe_out) {
            kernels_.encode_residual_add(cmd, sb, off_moe_out_, sb, off_moe_out2_, sb, off_moe_out_,
                                         count, 1.0f, true);
        } else if (add_moe_out2) {
            kernels_.encode_residual_add(cmd, sb, off_zero_, sb, off_moe_out2_, sb, off_moe_out_,
                                         count, 1.0f, true);
        }
        if (add_moe_out || add_moe_out2) {
            // MoE branch sandwich norm before combining with the shared branch.
            kernels_.encode_rmsnorm(cmd, sb, off_moe_out_, lw.post_ffw_norm_2.mtl_buffer,
                                    lw.post_ffw_norm_2.offset, sb, off_moe_out_, chunk_n,
                                    cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true,
                                    true);
            kernels_.encode_residual_add(cmd, sb, off_shared_out_, sb, off_moe_out_, sb,
                                         off_moe_out_, count, 1.0f, true);
        } else {
            kernels_.encode_residual_add(cmd, sb, off_zero_, sb, off_shared_out_, sb, off_moe_out_,
                                         count, 1.0f, true);
        }
        kernels_.encode_rmsnorm(cmd, sb, off_moe_out_, lw.post_ffw_norm.mtl_buffer,
                                lw.post_ffw_norm.offset, sb, off_moe_out_, chunk_n, cfg_.d_model,
                                cfg_.rms_norm_eps, 0.0f, true, false, true, true);
        kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_moe_out_, sb, off_hidden_,
                                     count, 1.0f, true);
        if (lw.has_layer_output_scale) {
            kernels_.encode_residual_add(cmd, sb, off_zero_, sb, off_hidden_, sb, off_hidden_,
                                         count, lw.layer_output_scale, true);
        }
        encode_hidden_tap_copy(cmd, l, chunk_n);
    };

    ModeAPrefetch& cur_prefetch = cur_prefetch_;
    if (cur_prefetch.active && cur_prefetch.layer != l) {
        cur_prefetch = {};
    }

    // Decode (one token) and small-M verification keep the router on the GPU;
    // the full slot table is indexed by expert id, so the host does not need
    // the routed ids first. A one-token *prefill* chunk takes the host router
    // instead, so routing is the same function of the same logits for every
    // chunk size (#180).
    const bool router_fusable =
        cfg_.n_experts <= 512u && cfg_.top_k_experts <= 16u && chunk_n <= 8u &&
        (layers_[l].router.qtype == metal::QuantType::F32 ||
         layers_[l].router.qtype == metal::QuantType::F16);
    const bool gpu_router = !mode_a && !act.prefill_math &&
                            (chunk_n == 1u || (chunk_n <= 8u && router_fusable));
    if (gpu_router && !optimistic_layer_) {
        build_slot_table_from_cache();
    }
    const RouterBuffers rb =
        optimistic_layer_ ? deferred_router_buffers(l) : classic_router_buffers(l);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.d_model));
    {
        const auto& lw = layers_[l];
        // The deferred MoE encoder and this layer's attention share one
        // encoder when pipelining decode: an explicit in-encoder memory
        // barrier orders every aliased RAW/WAR/WAW between them. A barrier
        // encoded in a *separate* encoder does not order these dispatches.
        auto encode_attn_math = [&](void* enc) {
            run_attn_phase(enc, lw, state, act);
        };
        auto encode_post_attn = [&](void* enc) {
            run_dense_branch(enc, lw, chunk_n, act.prefill_math);
            // Router input: rmsnorm(attn_out) * gate_inp_scale (weight_offset 0);
            // moe_in: pre_ffw_norm_2(attn_out) (hidden still holds attn_out).
            kernels_.encode_rmsnorm(enc, sb, off_hidden_, lw.router_scale.mtl_buffer,
                                    lw.router_scale.offset, sb, off_norm_, chunk_n, cfg_.d_model,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true, true);
            const bool can_fuse_router =
                gpu_router && cfg_.n_experts <= 512u && cfg_.top_k_experts <= 16u && chunk_n <= 8u &&
                (lw.router.qtype == metal::QuantType::F32 ||
                 lw.router.qtype == metal::QuantType::F16);
            if (can_fuse_router) {
                moe_kernels_.encode_router_fused(
                    enc, lw.router.mtl_buffer, lw.router.offset, sb, off_norm_, sb, rb.slot_table,
                    sb, rb.topk_ids, sb, rb.topk_weights, sb, rb.topk_slots, sb, rb.miss_flag,
                    /*out_logits_buf=*/sb, /*out_logits_offset=*/off_router_logits_,
                    chunk_n, cfg_.n_experts, cfg_.d_model, cfg_.top_k_experts,
                    /*renormalize=*/true, /*active_k=*/0u, /*x_is_f16=*/true,
                    /*w_is_f16=*/lw.router.qtype == metal::QuantType::F16, inv_sqrt_d);
            } else {
                encode_linear(kernels_, enc, lw.router, sb, off_norm_, sb, off_router_logits_,
                              chunk_n, true, false, act.prefill_math);
                kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_router_logits_, sb,
                                             off_router_logits_, chunk_n * cfg_.n_experts,
                                             inv_sqrt_d, false);
                if (gpu_router) {
                    // Router top-k and expert row-offset resolution stay on the
                    // GPU, so a fully cache-hit layer never reads router logits
                    // back to the host.
                    kernels_.encode_barrier(enc);
                    kernels_.encode_topk(enc, sb, off_router_logits_, sb, off_router_candidates_, sb,
                                         off_topk_scratch_, cfg_.n_experts, cfg_.top_k_experts, false);
                    moe_kernels_.encode_router_finalize(
                        enc, sb, off_router_candidates_, sb, off_router_logits_, sb, rb.slot_table,
                        sb, rb.topk_ids, sb, rb.topk_weights, sb, rb.topk_slots, sb, rb.miss_flag,
                        cfg_.n_experts, cfg_.top_k_experts, /*renormalize=*/true);
                }
            }
            kernels_.encode_rmsnorm(enc, sb, off_hidden_, lw.pre_ffw_norm_2.mtl_buffer,
                                    lw.pre_ffw_norm_2.offset, sb, off_moe_in_, chunk_n,
                                    cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true,
                                    true);
        };
        auto encode_attn_phase = [&](void* enc) {
            encode_attn_math(enc);
            encode_post_attn(enc);
        };
        if (optimistic_layer_) {
            // Deferred-miss decode (#123): the caller owns one command buffer
            // for the whole token; each layer is one encoder in it.
            void* enc = kernels_.begin_compute_encoder(cmd_buf);
            encode_attn_phase(enc);
            encode_moe(enc, lw, 0, 1, cfg_.top_k_experts, rb.topk_ids, rb.topk_weights,
                       off_moe_out_, 0, rb.topk_slots);
            finish_ffn(enc, lw, true, false);
            kernels_.end_compute_encoder(enc);
            PrefillStageResult result;
            result.updated_activations = act;
            return result;
        }
        void* cmd = nullptr;
        bool joined = false;
        if (cmd_buf != nullptr &&
            (pending_warm_enc_ != nullptr || phase_sampler_.sampling())) {
            void* enc = pending_warm_enc_;
            pending_warm_enc_ = nullptr;
            if (enc == nullptr) {
                // Sampled join (#221): the MoE phase was closed after its
                // timestamped pass, so reopen on the same command buffer.
                enc = phase_sampler_.begin(cmd_buf, JoinedPhase::Attn, /*sample=*/true);
            }
            kernels_.encode_barrier(enc);
            encode_attn_math(enc);
            if (phase_sampler_.sampling()) {
                enc = phase_sampler_.next(cmd_buf, JoinedPhase::Shared);
            }
            encode_post_attn(enc);
            if (phase_sampler_.sampling()) {
                phase_sampler_.close();
            } else {
                kernels_.end_compute_encoder(enc);
                phase_sampler_.forget();
            }
            cmd = cmd_buf;
            joined = true;
        } else {
            if (cmd_buf != nullptr) {
                kernels_.commit_async(cmd_buf);
            }
            cmd = kernels_.new_command_buffer();
            void* enc = kernels_.begin_compute_encoder(cmd);
            encode_attn_phase(enc);
            kernels_.end_compute_encoder(enc);
        }
        ModeAPrefetch next_prefetch;
        double attn_gpu_ms = 0.0;
        double joined_wall_ms = 0.0;
        if (mode_a) {
            if (cmd_buf != nullptr) {
                prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                             kernels_.wait_completed_gpu_ms(cmd_buf));
                if (l > 0) {
                    dump_hidden(stage_tag(chunk_n, act.start_pos, l - 1));
                }
            }
            kernels_.commit_async(cmd);
            if (l + 1 < cfg_.n_layers) {
                next_prefetch = maybe_prefetch(l + 1, cur_prefetch.side ^ 1u);
            }
            attn_gpu_ms = kernels_.wait_completed_gpu_ms(cmd);
        } else {
            if (joined) {
                const auto wall_begin = std::chrono::steady_clock::now();
                attn_gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                joined_wall_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              wall_begin)
                        .count();
            } else {
                if (cmd_buf != nullptr) {
                    prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                                 kernels_.wait_completed_gpu_ms(cmd_buf));
                    if (l > 0) {
                        dump_hidden(stage_tag(chunk_n, act.start_pos, l - 1));
                    }
                }
                attn_gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
            }
        }
        if (joined && phase_sampler_.sampling()) {
            // The joined wait is the opaque bucket the backlog calls `.attn`;
            // under sampling it is the total that the phases decompose.
            prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred", attn_gpu_ms);
            phase_sampler_.report(l - 1, l, attn_gpu_ms, joined_wall_ms);
        } else {
            prof.lap_gpu("moe.L" + std::to_string(l) + ".attn", attn_gpu_ms);
        }
        // Any command buffer inherited from the previous layer has completed
        // by here, so its slots are free.
        pending_dispatch_scope_.reset();

        std::vector<RouterTopK> routes;
        if (gpu_router) {
            // The GPU already selected the experts and resolved their row
            // offsets. Only the k ids/weights come back, to drive the host-side
            // Expert Cache admission policy (the same lookups as before); the
            // full router-logits row is never read back or sorted on the CPU.
            const auto* gid = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_ids_);
            const auto* gw = reinterpret_cast<const float*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_weights_);
            routes.resize(chunk_n);
            for (std::uint32_t t = 0; t < chunk_n; ++t) {
                routes[t].ids.assign(gid + static_cast<std::size_t>(t) * cfg_.top_k_experts,
                                     gid + static_cast<std::size_t>(t + 1) * cfg_.top_k_experts);
                routes[t].weights.assign(gw + static_cast<std::size_t>(t) * cfg_.top_k_experts,
                                         gw + static_cast<std::size_t>(t + 1) * cfg_.top_k_experts);
            }
            prof.lap("moe.router_readback");
        } else {
            routes = compute_routes();
            prof.lap("moe.router");
        }
        prof.dump("router", layer_tag,
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_logits_,
                  chunk_n * cfg_.n_experts, /*src_is_f16=*/false);

        if (verify_mode_) {
            if (!joined) {
                ++verify_command_buffers_; // attention + router command buffer
            }
            if (l < verify_routed_ids_.size()) {
                auto& dst = verify_routed_ids_[l];
                dst.resize(static_cast<std::size_t>(chunk_n) * cfg_.top_k_experts);
                for (std::uint32_t t = 0; t < chunk_n; ++t) {
                    const std::size_t base = static_cast<std::size_t>(t) * cfg_.top_k_experts;
                    const auto& ids = routes[t].ids;
                    const std::size_t copy_n =
                        std::min<std::size_t>(ids.size(), cfg_.top_k_experts);
                    for (std::size_t k = 0; k < copy_n; ++k) {
                        dst[base + k] = ids[k];
                    }
                }
            }
            std::unordered_set<std::uint32_t> seen;
            for (const auto& r : routes) {
                for (const std::uint32_t e : r.ids) {
                    seen.insert(e);
                }
            }
            verify_union_accum_ += seen.size();
        }

        if (verify_mode_ && !verify_admit_cache_) {
            // Read-only verify path: stream each layer's union once through the
            // Prefill Staging Ring (never admitting into / evicting from the
            // Expert Cache), then run every row through one small-M MoE pass.
            const auto router_is_cached = [&](std::uint32_t e) {
                return residency_.peek_slot(l, e).has_value();
            };

            auto encode_verify_wave = [&](std::uint32_t w0, std::uint32_t w1,
                                          const std::vector<std::uint32_t>& wave_distinct,
                                          bool last_wave) {
                LayerPlacementRequest req;
                req.layer = l;
                req.routed_experts = wave_distinct;
                req.mode = PlacementMode::ModeBVerify;
                req.verify_policy = VerifyAdmissionPolicy::ReadOnlyNoAdmit;
                req.ring_slots = slots_per_side;
                req.allow_admission = false;
                req.deduplicate = false;
                req.admit_misses_to_cache = false;
                req.record_stats = true;
                LayerPlacementScope placement_scope;
                try {
                    placement_scope = residency_.place_layer(req);
                } catch (const std::invalid_argument&) {
                    throw std::runtime_error(
                        "Gemma4MoeRunner::verify_batch: routed expert union exceeds "
                        "staging ring capacity");
                }
                std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                by_expert.reserve(placement_scope.placements.size());
                for (const auto& p : placement_scope.placements) {
                    by_expert[p.expert_id] = {p.expert_id, p.pool_id, p.slot_index};
                }
                std::vector<ExpertLoadItem> miss_items;
                miss_items.reserve(placement_scope.misses.size());
                for (const auto& m : placement_scope.misses) {
                    miss_items.push_back({m.expert_id, m.pool_id, m.slot_index});
                }
                build_slot_table(by_expert, 0u);
                void* cmd2 = kernels_.new_command_buffer();
                ++verify_command_buffers_;
                ExpertStreamer::Batch batch;
                bool submitted = false;
                if (!miss_items.empty()) {
                    drain_pending_io();
                    const std::uint64_t ev = shared_event_.next_value();
                    batch = submit_expert_loads(
                        l, miss_items, 0u, [this, ev](bool) { shared_event_.signal(ev); });
                    submitted = true;
                    shared_event_.encode_wait(cmd2, ev);
                }
                try {
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    encode_moe(
                        enc2, layers_[l], w0, w1 - w0, cfg_.top_k_experts,
                        off_topk_ids_ +
                            static_cast<std::size_t>(w0) * cfg_.top_k_experts * sizeof(std::uint32_t),
                        off_topk_weights_ +
                            static_cast<std::size_t>(w0) * cfg_.top_k_experts * sizeof(float),
                        off_moe_out_ +
                            static_cast<std::size_t>(w0) * cfg_.d_model * sizeof(std::uint16_t),
                        0u, kNoTopkSlots);
                    if (last_wave) {
                        finish_ffn(enc2, layers_[l], true, false);
                    }
                    kernels_.end_compute_encoder(enc2);
                    kernels_.commit_async(cmd2);
                } catch (...) {
                    if (submitted) {
                        try {
                            batch.wait();
                        } catch (...) {
                        }
                    }
                    throw;
                }
                if (submitted) {
                    try {
                        batch.wait();
                    } catch (...) {
                        kernels_.wait_completed(cmd2);
                        throw;
                    }
                }
                kernels_.wait_completed(cmd2);
            };

            // Split rows into waves only when a wave's missing-expert union
            // would not fit the staging ring; otherwise all K+1 rows run in
            // one batched Mode-A pass with each shared expert loaded once.
            std::uint32_t row_begin = 0;
            while (row_begin < chunk_n) {
                std::uint32_t row_end = row_begin;
                std::unordered_set<std::uint32_t> wave_seen;
                std::unordered_set<std::uint32_t> wave_missing;
                while (row_end < chunk_n) {
                    auto trial_seen = wave_seen;
                    auto trial_missing = wave_missing;
                    for (const std::uint32_t e : routes[row_end].ids) {
                        if (trial_seen.insert(e).second && !router_is_cached(e)) {
                            trial_missing.insert(e);
                        }
                    }
                    if (trial_missing.size() > slots_per_side) {
                        if (row_end == row_begin) {
                            throw std::runtime_error(
                                "Gemma4MoeRunner::verify_batch: routed expert union exceeds "
                                "staging ring capacity");
                        }
                        break;
                    }
                    wave_seen = std::move(trial_seen);
                    wave_missing = std::move(trial_missing);
                    ++row_end;
                }
                std::vector<std::uint32_t> wave_distinct(wave_seen.begin(), wave_seen.end());
                std::sort(wave_distinct.begin(), wave_distinct.end());
                encode_verify_wave(row_begin, row_end, wave_distinct, row_end == chunk_n);
                row_begin = row_end;
            }
            PrefillStageResult result;
            result.updated_activations = act;
            return result;
        }

        if (mode_a) {
            if (cur_prefetch.active) {
                // I/O may still be in flight; the worker signals
                // cur_prefetch.event_value on completion (maybe_prefetch).
                std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                    // Slot-table scan only: peek_slot() keeps LRU/frequency and the
                    // hit/miss counters untouched. Nothing is dispatched yet, so
                    // there is nothing to pin (#222).
                    if (const auto slot = residency_.peek_slot(l, e); slot.has_value()) {
                        by_expert[e] = {e, 0u, *slot};
                    } else {
                        by_expert[e] = {e, 1u,
                                        static_cast<std::uint32_t>(cur_prefetch.ring_slot_of[e])};
                    }
                }
                build_slot_table(by_expert, cur_prefetch.side);
                void* cmd2 = kernels_.new_command_buffer();
                shared_event_.encode_wait(cmd2, cur_prefetch.event_value);
                void* enc2 = kernels_.begin_compute_encoder(cmd2);
                encode_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                           off_topk_weights_, off_moe_out_, cur_prefetch.side);
                finish_ffn(enc2, lw, true, false);
                kernels_.end_compute_encoder(enc2);
                kernels_.commit_async(cmd2);
                prof.start();
                try {
                    cur_prefetch.batch.wait();
                } catch (...) {
                    kernels_.wait_completed(cmd2);
                    throw;
                }
                prof.lap("moe.io_wait");
                prof.lap_gpu("moe.L" + std::to_string(l) + ".prefetch",
                             kernels_.wait_completed_gpu_ms(cmd2));
                dump_hidden(layer_tag);
            } else {
                // Wave fallback: split tokens so each wave's ring misses fit.
                std::vector<std::pair<std::uint32_t, std::uint32_t>> waves;
                std::uint32_t wave_begin = 0;
                std::unordered_set<std::uint32_t> wave_misses;
                for (std::uint32_t t = 0; t < chunk_n; ++t) {
                    std::unordered_set<std::uint32_t> add;
                    for (const std::uint32_t e : routes[t].ids) {
                        if (!residency_.contains(l, e)) {
                            add.insert(e);
                        }
                    }
                    std::size_t merged = wave_misses.size();
                    for (const auto e : add) {
                        if (!wave_misses.count(e)) {
                            ++merged;
                        }
                    }
                    if (t > wave_begin && merged > slots_per_side) {
                        waves.push_back({wave_begin, t});
                        wave_begin = t;
                        wave_misses = add;
                    } else {
                        wave_misses.insert(add.begin(), add.end());
                    }
                }
                waves.push_back({wave_begin, chunk_n});
                for (const auto& [w0, w1] : waves) {
                    std::vector<std::uint32_t> distinct;
                    {
                        std::unordered_set<std::uint32_t> seen;
                        for (std::uint32_t t = w0; t < w1; ++t) {
                            for (const std::uint32_t e : routes[t].ids) {
                                if (seen.insert(e).second) {
                                    distinct.push_back(e);
                                }
                            }
                        }
                        std::sort(distinct.begin(), distinct.end());
                    }
                    LayerPlacementRequest req;
                    req.layer = l;
                    req.routed_experts = distinct;
                    req.mode = PlacementMode::ModeAPrefill;
                    req.ring_slots = slots_per_side;
                    req.allow_admission = false;
                    req.deduplicate = false;
                    req.admit_misses_to_cache = false;
                    const auto placement_scope = residency_.place_layer(req);
                    std::vector<ExpertLoadItem> items;
                    items.reserve(placement_scope.misses.size());
                    for (const auto& m : placement_scope.misses) {
                        items.push_back({m.expert_id, m.pool_id, m.slot_index});
                    }
                    const std::uint64_t ev = shared_event_.next_value();
                    auto batch = submit_expert_loads(
                        l, items, cur_prefetch.side,
                        [this, ev](bool) { shared_event_.signal(ev); });
                    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                    by_expert.reserve(placement_scope.placements.size());
                    for (const auto& p : placement_scope.placements) {
                        by_expert[p.expert_id] = {p.expert_id, p.pool_id, p.slot_index};
                    }
                    build_slot_table(by_expert, l & 1u);
                    void* cmd2 = kernels_.new_command_buffer();
                    shared_event_.encode_wait(cmd2, ev);
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    encode_moe(enc2, lw, w0, w1 - w0, cfg_.top_k_experts,
                               off_topk_ids_ + static_cast<std::size_t>(w0) * cfg_.top_k_experts * 4,
                               off_topk_weights_ +
                                   static_cast<std::size_t>(w0) * cfg_.top_k_experts * 4,
                               off_moe_out_ + static_cast<std::size_t>(w0) * cfg_.d_model * 2,
                               cur_prefetch.side);
                    const bool last_wave = w1 == chunk_n;
                    if (last_wave) {
                        finish_ffn(enc2, lw, true, false);
                    }
                    kernels_.end_compute_encoder(enc2);
                    kernels_.commit_async(cmd2);
                    try {
                        batch.wait();
                    } catch (...) {
                        kernels_.wait_completed(cmd2);
                        throw;
                    }
                    prof.lap_gpu("moe.L" + std::to_string(l) +
                                     (last_wave ? ".wave_final" : ".wave"),
                                 kernels_.wait_completed_gpu_ms(cmd2));
                    if (last_wave) {
                        dump_hidden(layer_tag);
                    }
                }
            }
            cur_prefetch = std::move(next_prefetch);
        } else {
            // #163: pin the slots this layer's dispatches resolve or admit so
            // admission for the miss wave cannot recycle a slot a still
            // in-flight dispatch reads.
            // Mode B: cached-first wave splitting via ExpertResidency.
            std::vector<std::uint32_t> distinct;
            {
                std::unordered_set<std::uint32_t> seen;
                for (const auto& r : routes) {
                    for (const std::uint32_t e : r.ids) {
                        if (seen.insert(e).second) {
                            distinct.push_back(e);
                        }
                    }
                }
            }
            LayerPlacementRequest req;
            req.layer = l;
            req.routed_experts = distinct;
            req.mode = verify_mode_ ? PlacementMode::ModeBVerify : PlacementMode::ModeBDecode;
            req.verify_policy = VerifyAdmissionPolicy::AdmitAll;
            req.ring_slots = slots_per_side;
            req.allow_admission = true;
            req.deduplicate = false;
            req.admit_misses_to_cache = true;
            LayerPlacementScope placement_scope = residency_.place_layer(req);
            std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
            by_expert.reserve(placement_scope.placements.size());
            std::vector<std::uint32_t> cached_list;
            std::vector<std::uint32_t> miss_list;
            for (const auto& p : placement_scope.placements) {
                by_expert[p.expert_id] = {p.expert_id, p.pool_id, p.slot_index};
                if (!p.newly_admitted && p.pool_id == 0u) {
                    cached_list.push_back(p.expert_id);
                } else {
                    miss_list.push_back(p.expert_id);
                }
            }
            std::vector<ExpertLoadItem> miss_items;
            miss_items.reserve(placement_scope.misses.size());
            for (const auto& m : placement_scope.misses) {
                miss_items.push_back({m.expert_id, m.pool_id, m.slot_index});
            }
            if (miss_list.empty()) {
                // Warm-hit collapse: all routed experts are in Expert Cache;
                // run routed experts + FFN finish in one command buffer and
                // one compute encoder with zero split-wave sync.
                // When pipelined inside run_chunk(), defer commit_and_wait so
                // layer l+1's attention+router encodes into the same command buffer.
                build_slot_table(by_expert);
                void* cmd1 = kernels_.new_command_buffer();
                if (verify_mode_) {
                    ++verify_command_buffers_;
                }
                const bool sample = pipeline_warm_cb_ && l + 1 < cfg_.n_layers;
                void* enc1 = phase_sampler_.begin(cmd1, JoinedPhase::Moe, sample);
                encode_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                           off_topk_weights_, off_moe_out_, 0,
                           gpu_router ? off_topk_slots_ : kNoTopkSlots);
                finish_ffn(enc1, lw, true, false);
                if (pipeline_warm_cb_) {
                    // Leave the encoder open: the next layer appends its
                    // attention after a same-encoder barrier.
                    pending_warm_cmd_ = cmd1;
                    phase_sampler_.close();
                    pending_warm_enc_ = phase_sampler_.encoder();
                } else {
                    kernels_.end_compute_encoder(enc1);
                    phase_sampler_.forget();
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".warm",
                                 kernels_.commit_and_wait_gpu_ms(cmd1));
                    dump_hidden(layer_tag);
                    dump_ffn_out(layer_tag);
                }
            } else {
                const bool decode_wave_split =
                    chunk_n == 1 && !cached_list.empty() && !act.prefill_math;
                // Medium Mode-B split-wave (#387): for T >= 9 below the Mode-A
                // cutoff, overlap Wave 1 cached routed experts with Wave 2 NVMe
                // miss streaming via MTLSharedEvent. Wave 1 writes cached pairs
                // into moe_scratch y_off with skip_reduce=true; Wave 2 writes
                // missed pairs and reduces all pairs in exact original order via
                // reduce_ids_buf=off_topk_ids_ so finish_ffn runs the exact
                // Gemma-4 sandwich norm with zero extra FP16 rounding.
                // T <= 8 keeps the single-wave path so small-M prefills stay
                // invariant across cache states.
                const bool multi_token_wave_split =
                    !decode_wave_split && !cached_list.empty() && chunk_n >= 9u;
                if (multi_token_wave_split) {
                    // Misses are already placed by ExpertResidency (admitted
                    // into Expert Cache when possible, otherwise staging ring);
                    // start streaming FIRST so NVMe I/O overlaps with Wave 1
                    // encoding and GPU execution.
                    const std::uint64_t ev = shared_event_.next_value();
                    drain_pending_io();
                    auto batch = submit_expert_loads(
                        l, miss_items, 0, [this, ev](bool) { shared_event_.signal(ev); });
                    // Own the batch immediately so PipelineGuard / destructor
                    // drains it even if command encoding throws below (#387).
                    pending_io_batch_ = std::move(batch);
                    pending_io_ = true;

                    std::vector<std::uint8_t> is_miss(cfg_.n_experts, 0u);
                    for (const std::uint32_t e : miss_list) {
                        is_miss[e] = 1u;
                    }
                    auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_.contents());
                    const auto* all_ids =
                        reinterpret_cast<const std::uint32_t*>(scratch_bytes + off_topk_ids_);
                    auto* w1_ids =
                        reinterpret_cast<std::uint32_t*>(scratch_bytes + off_prefill_wave_ids_);
                    auto* w2_ids =
                        reinterpret_cast<std::uint32_t*>(scratch_bytes + off_prefill_wave2_ids_);
                    const std::size_t n_pairs =
                        static_cast<std::size_t>(chunk_n) * cfg_.top_k_experts;
                    for (std::size_t i = 0; i < n_pairs; ++i) {
                        const std::uint32_t e = all_ids[i];
                        if (is_miss[e] != 0u) {
                            w1_ids[i] = kSkippedExpert;
                            w2_ids[i] = e;
                        } else {
                            w1_ids[i] = e;
                            w2_ids[i] = kSkippedExpert;
                        }
                    }
                    auto* wave2_slot_table_ptr = reinterpret_cast<metal::MoEExpertSlot*>(
                        scratch_bytes + off_wave2_slot_table_);
                    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                        slot_table_ptr[e] = {kMoEInvalidPool, 0u};
                        wave2_slot_table_ptr[e] = {kMoEInvalidPool, 0u};
                    }
                    for (const std::uint32_t e : cached_list) {
                        const auto& p = by_expert[e];
                        slot_table_ptr[e] = {p.pool_id, p.slot_index};
                    }
                    for (const std::uint32_t e : miss_list) {
                        const auto& p = by_expert[e];
                        const std::uint32_t mapped =
                            p.pool_id == 0u ? p.slot_index : map_staging_slot(0u, p.slot_index);
                        wave2_slot_table_ptr[e] = {p.pool_id, mapped};
                    }

                    void* cmd1 = kernels_.new_command_buffer();
                    void* enc1 = kernels_.begin_compute_encoder(cmd1);
                    encode_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts, off_prefill_wave_ids_,
                               off_topk_weights_, off_moe_out_, 0, kNoTopkSlots,
                               /*skip_reduce=*/true);
                    kernels_.end_compute_encoder(enc1);
                    kernels_.commit_async(cmd1);
                    ++mode_b_split_wave_dispatches_;
                    struct Cmd1Guard {
                        metal::DenseKernels& k;
                        void* cmd;
                        ~Cmd1Guard() {
                            if (cmd != nullptr) {
                                k.wait_completed(cmd);
                            }
                        }
                    } cmd1_guard{kernels_, cmd1};

                    void* cmd2 = kernels_.new_command_buffer();
                    shared_event_.encode_wait(cmd2, ev);
                    const bool sample =
                        pipeline_warm_cb_ && pipeline_expert_io_ && l + 1 < cfg_.n_layers;
                    void* enc2 = phase_sampler_.begin(cmd2, JoinedPhase::Moe, sample);
                    encode_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_prefill_wave2_ids_,
                               off_topk_weights_, off_moe_out_, 0, kNoTopkSlots,
                               /*skip_reduce=*/false, /*reduce_ids_off=*/off_topk_ids_,
                               /*slot_table_override=*/off_wave2_slot_table_);
                    finish_ffn(enc2, lw, true, false);
                    if (pipeline_warm_cb_ && pipeline_expert_io_) {
                        pending_warm_cmd_ = cmd2;
                        cmd1_guard.cmd = nullptr;
                        phase_sampler_.close();
                        pending_warm_enc_ = phase_sampler_.encoder();
                        if (sample) {
                            phase_sampler_.note_event_wait();
                        }
                    } else {
                        kernels_.end_compute_encoder(enc2);
                        phase_sampler_.forget();
                        kernels_.commit_async(cmd2);
                        cmd1_guard.cmd = nullptr;
                        drain_pending_io();
                        kernels_.wait_completed(cmd1);
                        prof.lap_gpu("moe.L" + std::to_string(l) + ".miss",
                                     kernels_.wait_completed_gpu_ms(cmd2));
                    }
                    dump_hidden(layer_tag);
                    dump_ffn_out(layer_tag);
                } else {
                // Wave 1 (immediate): cached routed experts (shared/dense branch
                // already ran alongside the attention phase above).
                const metal::QuantType down_qtype = to_metal_quant(lw.expert_layout.down_type);
                const bool decode_fp32_split =
                    decode_wave_split && cfg_.top_k_experts <= 16u &&
                    (down_qtype == metal::QuantType::IQ4_NL ||
                     down_qtype == metal::QuantType::IQ4_XS ||
                     down_qtype == metal::QuantType::Q8_0);
                void* cmd1 = nullptr;
                if (decode_wave_split) {
                    cmd1 = kernels_.new_command_buffer();
                    if (verify_mode_) {
                        ++verify_command_buffers_;
                    }
                    build_slot_table(by_expert);
                    void* enc1 = kernels_.begin_compute_encoder(cmd1);
                    if (decode_fp32_split) {
                        auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_.contents());
                        auto* w1_ids = reinterpret_cast<std::uint32_t*>(
                            scratch_bytes + off_prefill_wave_ids_);
                        auto* w2_ids = reinterpret_cast<std::uint32_t*>(
                            scratch_bytes + off_prefill_wave2_ids_);
                        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                            const std::uint32_t e = routes[0].ids[k];
                            if (std::find(miss_list.begin(), miss_list.end(), e) ==
                                miss_list.end()) {
                                w1_ids[k] = e;
                                w2_ids[k] = kSkippedExpert;
                            } else {
                                w1_ids[k] = kSkippedExpert;
                                w2_ids[k] = e;
                            }
                        }
                        encode_moe(enc1, lw, 0, 1, cfg_.top_k_experts, off_prefill_wave_ids_,
                                   off_topk_weights_, off_moe_out_, 0, kNoTopkSlots,
                                   /*skip_reduce=*/true);
                    } else {
                        auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                            static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_);
                        auto* wave_ws = reinterpret_cast<float*>(
                            static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_);
                        std::uint32_t n_cached_wave = 0;
                        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                            const std::uint32_t e = routes[0].ids[k];
                            if (std::find(miss_list.begin(), miss_list.end(), e) ==
                                miss_list.end()) {
                                wave_ids[n_cached_wave] = e;
                                wave_ws[n_cached_wave] = routes[0].weights[k];
                                ++n_cached_wave;
                            }
                        }
                        encode_moe(enc1, lw, 0, 1, n_cached_wave, off_wave_ids_, off_wave_weights_,
                                   off_moe_out_, 0);
                    }
                    kernels_.end_compute_encoder(enc1);
                    kernels_.commit_async(cmd1);
                }

                // Stream misses placed by ExpertResidency in parallel with wave 1 above.
                const std::uint64_t ev = shared_event_.next_value();
                // Reusing the staging-ring side: the previous layer's batch is
                // already complete (the joined command buffer consumed its
                // event), so this is where a leftover is reaped for errors.
                drain_pending_io();
                auto batch = submit_expert_loads(
                    l, miss_items, 0, [this, ev](bool) { shared_event_.signal(ev); });

                void* cmd2 = kernels_.new_command_buffer();
                if (verify_mode_) {
                    ++verify_command_buffers_;
                }
                shared_event_.encode_wait(cmd2, ev);
                const bool sample =
                    pipeline_warm_cb_ && pipeline_expert_io_ && l + 1 < cfg_.n_layers;
                void* enc2 = phase_sampler_.begin(cmd2, JoinedPhase::Moe, sample);
                if (chunk_n == 1 && !act.prefill_math) {
                    // Wave-1 reads the wave/slot-table buffers (or lay.y_off on
                    // decode_fp32_split) being rewritten/reduced below; it must
                    // be complete first (streaming above already overlapped its
                    // GPU execution).
                    kernels_.wait_completed(cmd1);
                    cmd1 = nullptr;
                    if (decode_fp32_split) {
                        auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_.contents());
                        auto* wave2_slot_table_ptr = reinterpret_cast<metal::MoEExpertSlot*>(
                            scratch_bytes + off_wave2_slot_table_);
                        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                            wave2_slot_table_ptr[e] = {kMoEInvalidPool, 0u};
                        }
                        for (const std::uint32_t e : miss_list) {
                            const auto& p = by_expert[e];
                            const std::uint32_t mapped =
                                p.pool_id == 0u ? p.slot_index : map_staging_slot(0u, p.slot_index);
                            wave2_slot_table_ptr[e] = {p.pool_id, mapped};
                        }
                        encode_moe(enc2, lw, 0, 1, cfg_.top_k_experts, off_prefill_wave2_ids_,
                                   off_topk_weights_, off_moe_out_, 0, kNoTopkSlots,
                                   /*skip_reduce=*/false, /*reduce_ids_off=*/off_topk_ids_,
                                   /*slot_table_override=*/off_wave2_slot_table_);
                        finish_ffn(enc2, lw, true, false);
                    } else {
                        auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                            static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_);
                        auto* wave_ws = reinterpret_cast<float*>(
                            static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_);
                        std::uint32_t n_miss_wave = 0;
                        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                            const std::uint32_t e = routes[0].ids[k];
                            if (std::find(miss_list.begin(), miss_list.end(), e) != miss_list.end()) {
                                wave_ids[n_miss_wave] = e;
                                wave_ws[n_miss_wave] = routes[0].weights[k];
                                ++n_miss_wave;
                            }
                        }
                        build_slot_table(by_expert);
                        encode_moe(enc2, lw, 0, 1, n_miss_wave, off_wave_ids_, off_wave_weights_,
                                   off_moe_out2_, 0);
                        finish_ffn(enc2, lw, decode_wave_split, true);
                    }
                } else {
                    build_slot_table(by_expert);
                    encode_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                               off_topk_weights_, off_moe_out_, 0);
                    finish_ffn(enc2, lw, true, false);
                }
                pending_io_batch_ = std::move(batch);
                pending_io_ = true;
                if (pipeline_warm_cb_ && pipeline_expert_io_) {
                    // Keep the miss encoder open: the next layer's attention is
                    // appended after a same-encoder barrier, so the host never
                    // blocks on the expert loads - the GPU waits on the shared
                    // event at first use, and one command-buffer wait covers
                    // the whole layer.
                    pending_warm_cmd_ = cmd2;
                    phase_sampler_.close();
                    pending_warm_enc_ = phase_sampler_.encoder();
                    if (sample) {
                        phase_sampler_.note_event_wait();
                    }
                } else {
                    kernels_.end_compute_encoder(enc2);
                    phase_sampler_.forget();
                    kernels_.commit_async(cmd2);
                    drain_pending_io();
                    if (cmd1 != nullptr) {
                        kernels_.wait_completed(cmd1);
                    }
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".miss",
                                 kernels_.wait_completed_gpu_ms(cmd2));
                }
                dump_hidden(layer_tag);
                dump_ffn_out(layer_tag);
                }
            }
            if (pending_warm_cmd_ != nullptr) {
                // The deferred command buffer still reads these slots; keep
                // them pinned until it completes.
                pending_dispatch_scope_ = std::move(placement_scope);
            }
        }
    }

    PrefillStageResult result;
    result.updated_activations = act;
    return result;
}

PrefillStats Gemma4MoeRunner::prefill(std::span<const std::int32_t> tokens,
                                      ActivePrefixState& state, std::uint32_t start_pos) {
    if (tokens.empty()) {
        return {};
    }
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Gemma4MoeRunner::prefill: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Elastic shared staging pool (#340): borrow cold unpinned slots for the
    // duration of this prefill and return them on scope exit so Mode-B decode
    // immediately reclaims the full Expert Cache capacity.
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    const bool elastic_mode_a = tokens.size() >= kModeBMaxTokens;
    if (use_elastic) {
        elastic_staging_ = residency_.borrow_staging(
            elastic_mode_a
                ? pool_->budget().staging_slots_per_side
                : std::min({static_cast<std::uint32_t>(tokens.size()) * cfg_.top_k_experts,
                            cfg_.n_experts, pool_->budget().staging_slots_per_side}),
            /*double_buffered=*/elastic_mode_a);
    }
    struct ElasticReset {
        ExpertResidency::StagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const bool want_tap = hidden_tap_ != nullptr && hidden_tap_->configured();
    std::uint32_t last_chunk_start = start_pos;
    std::uint32_t last_chunk_n = 0;
    TapGuard tap_guard{capture_tap_};
    while (offset < total) {
        const std::uint32_t chunk_n = std::min(max_chunk_tokens_, total - offset);
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
        for (std::uint32_t i = 0; i < chunk_n; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }
        const bool is_last_chunk = (offset + chunk_n == total);
        capture_tap_ = want_tap && is_last_chunk;
        run_chunk(chunk_n, start_pos + offset, state, /*flush_tail=*/true,
                  /*prefill_math=*/true);
        capture_tap_ = false;
        if (is_last_chunk) {
            last_chunk_start = start_pos + offset;
            last_chunk_n = chunk_n;
        }
        offset += chunk_n;
    }
    if (want_tap && last_chunk_n > 0u) {
        const std::uint32_t keep = std::min(last_chunk_n, hidden_tap_->max_tokens());
        hidden_tap_->commit_range(last_chunk_start + (last_chunk_n - keep), keep);
    }
    state.current_seq_len = start_pos + total;
    const auto t1 = std::chrono::steady_clock::now();
    return PrefillStats{total, std::chrono::duration<double, std::milli>(t1 - t0).count()};
}

// Deferred-miss decode (#123): one command buffer for the whole token. The
// GPU resolves every routed expert from a slot table built with Expert Cache
// peeks and writes a per-layer miss flag; the flags are checked after the one
// wait. A miss replays the token through the classic per-layer path, which
// streams the missing expert in. Gemma has no recurrent state, and attention
// KV at a position is simply overwritten by the replay, so no snapshot is
// needed.
std::span<const metal::TopKCandidate> Gemma4MoeRunner::decode_step_deferred_miss(
    std::int32_t token_id, std::uint32_t pos, ActivePrefixState& state, std::uint32_t top_k) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    ++deferred_miss_passes_;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    StageProfiler& prof = StageProfiler::instance();

    if (pending_warm_cmd_ != nullptr) {
        void* tail = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
            phase_sampler_.forget();
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
        pending_dispatch_scope_.reset();
    }
    drain_pending_io();

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        build_slot_table_from_cache(l, deferred_router_buffers(l).slot_table);
    }

    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    void* cmd = kernels_.new_command_buffer();
    {
        void* enc = kernels_.begin_compute_encoder(cmd);
        kernels_.encode_embed_lookup(enc, token_embd_.qtype, token_embd_.mtl_buffer,
                                     token_embd_.offset, sb, off_token_ids_, sb, off_hidden_, 1,
                                     cfg_.d_model, true);
        kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_hidden_, sb, off_hidden_,
                                     cfg_.d_model, std::sqrt(static_cast<float>(cfg_.d_model)),
                                     true);
        kernels_.end_compute_encoder(enc);
    }
    const bool want_tap = hidden_tap_ != nullptr && hidden_tap_->configured();
    TapGuard tap_guard{capture_tap_};
    capture_tap_ = want_tap;
    ActivationChunk act{sb, off_hidden_, 1, pos, cfg_.d_model};
    optimistic_layer_ = true;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = run_layer_stage(cmd, act, l, state).updated_activations;
    }
    optimistic_layer_ = false;
    {
        void* enc = kernels_.begin_compute_encoder(cmd);
        run_lm_head(enc, 0);
        kernels_.encode_topk(enc, sb, off_logits_, sb, off_topk_out_[slot], sb, off_topk_scratch_,
                             cfg_.vocab_size, k, false);
        kernels_.end_compute_encoder(enc);
    }
    kernels_.commit_async(cmd);
    prof.lap_gpu("moe.deferred", kernels_.wait_completed_gpu_ms(cmd));

    bool any_miss = false;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto* flag = reinterpret_cast<const std::uint32_t*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) +
            deferred_router_buffers(l).miss_flag);
        any_miss = any_miss || flag[0] != 0u;
    }

    if (any_miss) {
        miss_free_streak_ = 0;
        ++deferred_miss_fallbacks_;
        capture_tap_ = want_tap;
        run_chunk(1, pos, state, /*flush_tail=*/false, /*prefill_math=*/false);
        capture_tap_ = false;
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            if (pending_warm_enc_ != nullptr) {
                kernels_.end_compute_encoder(pending_warm_enc_);
                pending_warm_enc_ = nullptr;
                phase_sampler_.forget();
            }
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
            pending_dispatch_scope_.reset();
        }
        void* cmd2 = kernels_.new_command_buffer();
        void* enc2 = kernels_.begin_compute_encoder(cmd2);
        run_lm_head(enc2, 0);
        kernels_.encode_topk(enc2, sb, off_logits_, sb, off_topk_out_[slot], sb, off_topk_scratch_,
                             cfg_.vocab_size, k, false);
        kernels_.end_compute_encoder(enc2);
        kernels_.commit_async(cmd2);
        prof.lap_gpu("moe.lm_head", kernels_.wait_completed_gpu_ms(cmd2));
    } else {
        ++miss_free_streak_;
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const RouterBuffers rb = deferred_router_buffers(l);
            const auto* gid = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) + rb.topk_ids);
            LayerPlacementRequest req;
            req.layer = l;
            req.routed_experts = std::span<const std::uint32_t>(gid, cfg_.top_k_experts);
            req.mode = PlacementMode::ModeBDecode;
            req.verify_policy = VerifyAdmissionPolicy::AdmitAll;
            req.ring_slots = 0u;
            req.allow_admission = true;
            req.deduplicate = false;
            req.admit_misses_to_cache = false;
            (void)residency_.place_layer(req);
        }
    }
    if (want_tap) {
        hidden_tap_->commit_range(pos, 1u);
    }
    state.current_seq_len = pos + 1u;
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::span<const metal::TopKCandidate> Gemma4MoeRunner::decode_step(std::int32_t token_id,
                                                                  std::uint32_t pos,
                                                                  ActivePrefixState& state,
                                                                  std::uint32_t top_k) {
    if (pos >= state.max_seq_len()) {
        throw std::runtime_error("Gemma4MoeRunner::decode_step: position exceeds capacity");
    }
    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    // Only attempt the optimistic single-command-buffer pass when it is
    // predicted to pay (see the option comment); otherwise stay on the classic
    // per-layer path, which streams just the missing experts (#127).
    bool use_deferred = false;
    if (deferred_miss_decode_) {
        use_deferred = miss_free_streak_ >= min_miss_free_tokens_ || all_experts_resident();
    }
    if (use_deferred) {
        return decode_step_deferred_miss(token_id, pos, state, top_k);
    }
    const std::uint64_t misses_before = residency_.stats().misses;
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    const bool want_tap = hidden_tap_ != nullptr && hidden_tap_->configured();
    TapGuard tap_guard{capture_tap_};
    capture_tap_ = want_tap;
    run_chunk(1, pos, state, /*flush_tail=*/false, /*prefill_math=*/false);
    capture_tap_ = false;

    StageProfiler& prof = StageProfiler::instance();
    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    if (pending_warm_cmd_ != nullptr && pending_warm_enc_ != nullptr) {
        // The last layer's command buffer is still open: append the LM head and
        // top-k to it after an explicit barrier instead of paying another
        // command-buffer round trip. One wait covers the whole tail.
        void* tail = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        void* enc = pending_warm_enc_;
        pending_warm_enc_ = nullptr;
        kernels_.encode_barrier(enc);
        run_lm_head(enc, 0);
        kernels_.encode_topk(enc, scratch_.native_buffer(), off_logits_,
                             scratch_.native_buffer(), off_topk_out_[slot],
                             scratch_.native_buffer(), off_topk_scratch_, cfg_.vocab_size, k,
                             false);
        kernels_.end_compute_encoder(enc);
        phase_sampler_.forget();
        kernels_.commit_async(tail);
        prof.lap_gpu("moe.tail", kernels_.wait_completed_gpu_ms(tail));
        pending_dispatch_scope_.reset();
        prof.dump("hidden", stage_tag(1u, pos, cfg_.n_layers - 1u),
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                  cfg_.d_model, /*src_is_f16=*/true);
    } else {
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
            pending_dispatch_scope_.reset();
            prof.dump("hidden", stage_tag(1u, pos, cfg_.n_layers - 1u),
                      static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                      cfg_.d_model, /*src_is_f16=*/true);
        }
        drain_pending_io();
        void* cmd = kernels_.new_command_buffer();
        void* enc = kernels_.begin_compute_encoder(cmd);
        run_lm_head(enc, 0);
        kernels_.encode_topk(enc, scratch_.native_buffer(), off_logits_,
                             scratch_.native_buffer(), off_topk_out_[slot],
                             scratch_.native_buffer(), off_topk_scratch_, cfg_.vocab_size, k,
                             false);
        kernels_.end_compute_encoder(enc);
        kernels_.commit_async(cmd);
        prof.lap_gpu("moe.lm_head", kernels_.wait_completed_gpu_ms(cmd));
    }
    if (want_tap) {
        hidden_tap_->commit_range(pos, 1u);
    }
    state.current_seq_len = pos + 1u;
    if (residency_.stats().misses == misses_before) {
        ++miss_free_streak_;
    } else {
        miss_free_streak_ = 0;
    }
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::vector<float> Gemma4MoeRunner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                    ActivePrefixState& state,
                                                    std::uint32_t start_pos) {
    if (tokens.empty()) {
        throw std::invalid_argument("Gemma4MoeRunner::eval_logits_f32: empty tokens");
    }
    prefill(tokens, state, start_pos);
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t rem = total % max_chunk_tokens_;
    const std::uint32_t last_row = (rem == 0 ? max_chunk_tokens_ : rem) - 1u;
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, last_row);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
    StageProfiler::instance().dump(
        "logits", "cold_pos" + std::to_string(start_pos + total - 1u),
        logits_ptr, cfg_.vocab_size, /*src_is_f16=*/false);
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

WarmPrefillResult Gemma4MoeRunner::prefill_warm(std::span<const std::int32_t> tokens,
                                                Gemma4PrefixPool& pool,
                                                ActivePrefixState& state,
                                                const WarmPrefillOptions& opts) {
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    return run_warm_turn(*this, pool, tokens, state, opts, policy);
}

std::vector<float> Gemma4MoeRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                         Gemma4PrefixPool& pool,
                                                         ActivePrefixState& state,
                                                         const WarmPrefillOptions& opts,
                                                         WarmPrefillResult* out_result) {
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    policy.reset_on_miss_eval = false;
    return run_eval_logits_warm(*this, pool, tokens, state, opts, out_result, policy);
}

Gemma4VerifyResult Gemma4MoeRunner::verify_batch(std::span<const std::int32_t> tokens,
                                                 ActivePrefixState& state,
                                                 std::uint32_t start_pos) {
    const std::uint32_t m = static_cast<std::uint32_t>(tokens.size());
    if (m == 0 || m > kMaxVerifyRows) {
        throw std::invalid_argument(
            "Gemma4MoeRunner::verify_batch: row count must be in [1, " +
            std::to_string(kMaxVerifyRows) + "]");
    }
    if (m > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Gemma4MoeRunner::verify_batch: rows exceed allocated chunk tokens");
    }
    if (start_pos + m > state.max_seq_len()) {
        throw std::runtime_error(
            "Gemma4MoeRunner::verify_batch: sequence exceeds capacity");
    }
    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
    for (std::uint32_t i = 0; i < m; ++i) {
        ids[i] = static_cast<std::uint32_t>(tokens[i]);
    }

    verify_union_accum_ = 0;
    verify_routed_tokens_ = m;
    verify_routed_ids_.resize(cfg_.n_layers);
    for (auto& layer_ids : verify_routed_ids_) {
        layer_ids.clear();
    }
    last_h_in_verify_ = false;
    const bool want_tap = hidden_tap_ != nullptr && hidden_tap_->configured();
    struct VerifyModeGuard {
        Gemma4MoeRunner& self;
        ~VerifyModeGuard() {
            self.verify_mode_ = false;
            self.capture_tap_ = false;
        }
    } mode_guard{*this};
    verify_mode_ = true;
    capture_tap_ = want_tap;
    run_chunk(m, start_pos, state, /*flush_tail=*/true, /*prefill_math=*/false);
    capture_tap_ = false;
    verify_mode_ = false;
    if (want_tap) {
        const std::uint32_t keep = std::min(m, hidden_tap_->max_tokens());
        hidden_tap_->commit_range(start_pos + (m - keep), keep);
    }
    last_verify_union_unique_ = verify_union_accum_;

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_verify_lm_head(enc, m);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    ++verify_command_buffers_;

    verify_rows_ = m;
    last_h_in_verify_ = true;
    state.current_seq_len = start_pos + m;

    Gemma4VerifyResult res;
    res.row_argmax.resize(m);
    res.row_h_nextn_f16.resize(m);
    res.verify_union_unique = last_verify_union_unique_;
    const auto* h_ptr = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_h_);
    const auto* topk = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_topk_);
    for (std::uint32_t r = 0; r < m; ++r) {
        const auto* row_topk = topk + static_cast<std::size_t>(r) * 256u;
        res.row_argmax[r] = static_cast<std::int32_t>(row_topk[0].token_id);
        res.row_h_nextn_f16[r].assign(
            h_ptr + static_cast<std::size_t>(r) * cfg_.d_model,
            h_ptr + static_cast<std::size_t>(r + 1) * cfg_.d_model);
    }
    return res;
}

std::vector<metal::TopKCandidate> Gemma4MoeRunner::topk_verify_rows(std::uint32_t n_rows,
                                                                    std::uint32_t top_k) {
    if (n_rows == 0u) {
        return {};
    }
    if (n_rows > verify_rows_ || n_rows > kMaxVerifyRows) {
        throw std::invalid_argument(
            "Gemma4MoeRunner::topk_verify_rows: n_rows exceeds last verify batch");
    }
    const std::uint32_t eff_k =
        std::max<std::uint32_t>(1u, std::min<std::uint32_t>(top_k, 256u));
    void* sb = scratch_.native_buffer();
    if (eff_k > 1u) {
        void* cmd = kernels_.new_command_buffer();
        void* enc = kernels_.begin_compute_encoder(cmd);
        for (std::uint32_t r = 0; r < n_rows; ++r) {
            const std::size_t row_logits =
                off_verify_logits_ +
                static_cast<std::size_t>(r) * cfg_.vocab_size * sizeof(float);
            const std::size_t row_topk =
                off_verify_topk_ +
                static_cast<std::size_t>(r) * 256u * sizeof(metal::TopKCandidate);
            kernels_.encode_topk(enc, sb, row_logits, sb, row_topk, sb, off_topk_scratch_,
                                 cfg_.vocab_size, eff_k, false);
        }
        kernels_.end_compute_encoder(enc);
        kernels_.commit_and_wait(cmd);
        ++verify_command_buffers_;
    }
    const auto* topk = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_topk_);
    std::vector<metal::TopKCandidate> out;
    out.reserve(static_cast<std::size_t>(n_rows) * eff_k);
    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const auto* row = topk + static_cast<std::size_t>(r) * 256u;
        out.insert(out.end(), row, row + eff_k);
    }
    return out;
}

std::vector<float> Gemma4MoeRunner::verify_logits_row(std::uint32_t row) const {
    if (row >= verify_rows_ || row >= kMaxVerifyRows) {
        throw std::out_of_range(
            "Gemma4MoeRunner::verify_logits_row: row exceeds last verify batch");
    }
    const auto* ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_logits_ +
        static_cast<std::size_t>(row) * cfg_.vocab_size * sizeof(float));
    return std::vector<float>(ptr, ptr + cfg_.vocab_size);
}

std::vector<std::uint16_t> Gemma4MoeRunner::last_h_nextn_f16() const {
    if (last_h_in_verify_) {
        if (verify_rows_ == 0u) {
            return {};
        }
        const auto* h_ptr = reinterpret_cast<const std::uint16_t*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_verify_h_);
        const std::uint32_t row = verify_rows_ - 1u;
        return std::vector<std::uint16_t>(
            h_ptr + static_cast<std::size_t>(row) * cfg_.d_model,
            h_ptr + static_cast<std::size_t>(row + 1u) * cfg_.d_model);
    }
    // Non-verify path (decode/eval/prefill): materialize the post-final-norm
    // F16 row of the last evaluated token on demand.
    auto* self = const_cast<Gemma4MoeRunner*>(this);
    const std::size_t row_off =
        self->off_hidden_ +
        static_cast<std::size_t>(self->last_hidden_row_) * cfg_.d_model * sizeof(std::uint16_t);
    void* cmd = self->kernels_.new_command_buffer();
    void* enc = self->kernels_.begin_compute_encoder(cmd);
    self->kernels_.encode_rmsnorm(enc, scratch_.native_buffer(), row_off,
                                  self->output_norm_.mtl_buffer, self->output_norm_.offset,
                                  self->scratch_.native_buffer(), self->off_norm_, 1u,
                                  cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    self->kernels_.end_compute_encoder(enc);
    self->kernels_.commit_and_wait(cmd);
    const auto* row = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + self->off_norm_);
    return std::vector<std::uint16_t>(row, row + cfg_.d_model);
}

void Gemma4MoeRunner::encode_hidden_tap_copy(void* enc, std::uint32_t layer_idx,
                                             std::uint32_t chunk_n) {
    if (!capture_tap_ || hidden_tap_ == nullptr || !hidden_tap_->configured()) {
        return;
    }
    const std::int32_t tap_idx = hidden_tap_->tap_index(layer_idx);
    if (tap_idx < 0) {
        return;
    }
    const std::uint32_t keep = std::min(chunk_n, hidden_tap_->max_tokens());
    const std::uint32_t src_row = chunk_n - keep;
    const std::size_t src_off =
        off_hidden_ + static_cast<std::size_t>(src_row) * cfg_.d_model * sizeof(std::uint16_t);
    const std::size_t dst_off = hidden_tap_->tap_byte_offset(static_cast<std::uint32_t>(tap_idx));
    void* sb = scratch_.native_buffer();
    kernels_.encode_barrier(enc);
    kernels_.encode_residual_add(enc, sb, src_off, sb, src_off, hidden_tap_->mtl_buffer(), dst_off,
                                 keep * cfg_.d_model, 0.0f, /*io_is_f16=*/true);
}

void Gemma4MoeRunner::rollback_hidden_taps(std::uint32_t new_seq_len) noexcept {
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->rollback_to(new_seq_len);
    }
}

void Gemma4MoeRunner::invalidate_hidden_taps() noexcept {
    if (hidden_tap_ != nullptr) {
        hidden_tap_->invalidate();
    }
}

bool Gemma4MoeRunner::reseed_hidden_taps_if_needed(std::int32_t anchor_token,
                                                   std::uint32_t anchor_pos,
                                                   ActivePrefixState& state,
                                                   std::uint32_t top_k) {
    if (hidden_tap_ == nullptr || !hidden_tap_->configured() || !hidden_tap_->needs_reseed()) {
        return false;
    }
    (void)decode_step(anchor_token, anchor_pos, state, top_k);
    return true;
}

void Gemma4MoeRunner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, token_row_idx);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
}

const float* Gemma4MoeRunner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
}

const std::vector<std::uint32_t>& Gemma4MoeRunner::verify_routed_ids(std::uint32_t layer) const {
    static const std::vector<std::uint32_t> kEmpty;
    if (layer >= verify_routed_ids_.size()) {
        return kEmpty;
    }
    return verify_routed_ids_[layer];
}

std::size_t Gemma4MoeRunner::admit_accepted_verify_experts(std::uint32_t accepted_tokens) {
    drain_pending_io();
    const std::uint32_t rows = std::min(accepted_tokens, verify_routed_tokens_);
    verify_routed_tokens_ = 0u;
    if (rows == 0u || verify_routed_ids_.empty()) {
        return 0u;
    }
    std::size_t admitted = 0u;
    const std::size_t count = static_cast<std::size_t>(rows) * cfg_.top_k_experts;
    std::vector<std::uint32_t> valid_ids;
    valid_ids.reserve(count);
    for (std::uint32_t l = 0; l < verify_routed_ids_.size(); ++l) {
        const auto& routed = verify_routed_ids_[l];
        if (routed.size() < count) {
            continue;
        }
        valid_ids.clear();
        for (std::size_t i = 0; i < count; ++i) {
            if (routed[i] < cfg_.n_experts) {
                valid_ids.push_back(routed[i]);
            }
        }
        const auto loads = residency_.admit_accepted_with_slots(l, valid_ids);
        if (!loads.empty()) {
            std::vector<ExpertLoadItem> items;
            items.reserve(loads.size());
            for (const auto& m : loads) {
                items.push_back({m.expert_id, m.pool_id, m.slot_index});
            }
            auto batch = submit_expert_loads(l, items, 0u);
            batch.wait();
            admitted += items.size();
        }
    }
    return admitted;
}

} // namespace m1infer::core
