#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/core/warm_turn.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

} // namespace

Qwen35MoeRunner::Qwen35MoeRunner(const ExpertStreamedModelPool& pool, const Qwen35Config& cfg,
                                 MemoryLedger* ledger, const Qwen35MoeRunnerOptions& opts)
    : cfg_(cfg)
    , pool_(&pool)
    , ledger_(ledger)
    , shader_runtime_(device_.handle(), make_shader_options(opts))
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , gdn_(device_.handle(), shader_runtime_)
    , moe_kernels_(device_.handle(), shader_runtime_)
    , shared_event_(device_.handle())
    , phase_sampler_(kernels_)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)) {
    deferred_miss_decode_ = opts.deferred_miss_decode;
    pipeline_expert_io_ = opts.pipeline_expert_io;
    min_miss_free_tokens_ = opts.min_miss_free_tokens;
    // #223 prototype knob: 0 (unset) keeps the historical whole-token pass.
    // A positive value splits the token into that many layer groups. This is a
    // measurement knob, not a production option, so it is env-only.
    if (const char* groups = std::getenv("M1INFER_OPTIMISTIC_GROUPS")) {
        optimistic_layer_groups_ = static_cast<std::uint32_t>(std::max(0, std::atoi(groups)));
    }
    optimistic_layer_misses_.assign(cfg_.n_layers, 0u);
    if (!cfg_.is_moe) {
        throw std::runtime_error("Qwen35MoeRunner: config is not qwen35moe");
    }
    if (pool.expert_count() != cfg_.n_experts) {
        throw std::runtime_error("Qwen35MoeRunner: expert count mismatch with weight pack");
    }
    // Per-layer expert layouts (quant types + slot offsets) are resolved
    // per layer below, as in Gemma4MoeRunner: layers may differ.

    token_embd_ = require_tensor(pool, "token_embd.weight");
    output_norm_ = require_tensor(pool, "output_norm.weight");
    output_weight_ = pool.find_tensor("output.weight") != nullptr
                         ? require_tensor(pool, "output.weight")
                         : token_embd_;

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        lw.is_full_attention = cfg_.is_full_attention(l);
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(pool, p + "post_attention_norm.weight");
        lw.router = require_tensor(pool, p + "ffn_gate_inp.weight");
        lw.shexp_gate_inp = require_tensor(pool, p + "ffn_gate_inp_shexp.weight");
        lw.shexp_gate = require_tensor(pool, p + "ffn_gate_shexp.weight");
        lw.shexp_up = require_tensor(pool, p + "ffn_up_shexp.weight");
        lw.shexp_down = require_tensor(pool, p + "ffn_down_shexp.weight");
        if (!lw.is_full_attention) {
            lw.attn_qkv = require_tensor(pool, p + "attn_qkv.weight");
            lw.attn_gate = require_tensor(pool, p + "attn_gate.weight");
            lw.ssm_a = require_tensor(pool, p + "ssm_a");
            lw.ssm_dt_bias = require_tensor(pool, p + "ssm_dt.bias");
            if (cfg_.uses_fused_ssm_ba) {
                // Fused, group-interleaved [b0,b1,a0,a1] per GQA group.
                lw.ssm_ba = require_tensor(pool, p + "ssm_ba.weight");
            } else {
                lw.ssm_alpha = require_tensor(pool, p + "ssm_alpha.weight");
                lw.ssm_beta = require_tensor(pool, p + "ssm_beta.weight");
            }
            lw.ssm_conv1d = require_tensor(pool, p + "ssm_conv1d.weight");
            lw.ssm_norm = require_tensor(pool, p + "ssm_norm.weight");
            lw.ssm_out = require_tensor(pool, p + "ssm_out.weight");
        } else {
            lw.attn_q = require_tensor(pool, p + "attn_q.weight");
            lw.attn_k = require_tensor(pool, p + "attn_k.weight");
            lw.attn_v = require_tensor(pool, p + "attn_v.weight");
            lw.attn_output = require_tensor(pool, p + "attn_output.weight");
            lw.attn_q_norm = require_tensor(pool, p + "attn_q_norm.weight");
            lw.attn_k_norm = require_tensor(pool, p + "attn_k_norm.weight");
        }
        lw.expert_layout = pool.expert_layout(l);
    }

    // Scratch layout for the allocated chunk ceiling.
    const std::size_t M = allocated_max_chunk_tokens_;
    const auto ssm_cfg = cfg_.ssm_config();
    const std::size_t qkv_cols =
        std::max<std::size_t>(ssm_cfg.qkv_dim(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head * 2u);
    const std::size_t inner_cols =
        std::max<std::size_t>(ssm_cfg.inner_size(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head);
    const std::size_t kv_cols = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;
    const std::size_t f16 = 2;

    std::size_t cur = 0;
    off_hidden_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    const std::size_t region_a = cur;
    off_qkv_ = cur; cur = align256(cur + M * qkv_cols * f16);
    off_q_ = cur; cur = align256(cur + M * inner_cols * f16);
    off_gate_ = cur; cur = align256(cur + M * inner_cols * f16);
    off_k_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_v_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_alpha_ = cur; cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_beta_ = cur; cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_attn_out_ = cur; cur = align256(cur + M * inner_cols * f16);
    (void)region_a;
    // FFN intermediates alias Region A (shared-expert gate/up).
    off_ffn_gate_ = off_qkv_;
    off_ffn_up_ = align256(off_ffn_gate_ + M * cfg_.shared_ff * f16);
    off_shared_out_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_moe_out_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_moe_out2_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_router_logits_ = cur; cur = align256(cur + M * cfg_.n_experts * sizeof(float));
    off_router_candidates_ = cur;
    cur = align256(cur + 256u * sizeof(metal::TopKCandidate));
    off_shexp_scalar_ = cur; cur = align256(cur + M * sizeof(float));
    off_topk_ids_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_topk_weights_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(float));
    off_topk_slots_ = cur;
    cur = align256(cur + M * cfg_.top_k_experts * sizeof(metal::MoEExpertSlot));
    off_miss_flag_ = cur; cur = align256(cur + 16u);
    off_wave_ids_ = cur; cur = align256(cur + cfg_.top_k_experts * sizeof(std::uint32_t));
    off_wave_weights_ = cur; cur = align256(cur + cfg_.top_k_experts * sizeof(float));
    off_slot_table_ = cur;
    // Ping-pong: layer l+1 prepares its table while layer l's deferred MoE
    // encoder may still be reading the other one.
    cur = align256(cur + 2u * cfg_.n_experts * sizeof(metal::MoEExpertSlot));
    // Deferred-miss decode (#123): one slot table, id/weight row and miss flag
    // per layer, so a single command buffer can carry the whole token and the
    // host reads them all after one wait.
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
    off_token_ids_ = cur; cur = align256(cur + M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device_.handle());
    slot_mirror_.assign(static_cast<std::size_t>(cfg_.n_layers) * cfg_.n_experts,
                        metal::MoEExpertSlot{kMoEInvalidPool, 0u});
    {
        ExpertCache& cache = pool_->expert_cache();
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                if (const auto slot = cache.peek(expert_key(l, e)); slot.has_value()) {
                    slot_mirror_[static_cast<std::size_t>(l) * cfg_.n_experts + e] = {0u, *slot};
                }
            }
        }
        slot_mirror_hook_id_ = cache.add_slot_change_hook(
            [this](std::uint64_t key, std::uint32_t slot, bool resident) {
                const auto layer = static_cast<std::uint32_t>(key >> 32);
                const auto expert = static_cast<std::uint32_t>(key & 0xffffffffu);
                if (layer < cfg_.n_layers && expert < cfg_.n_experts) {
                    slot_mirror_[static_cast<std::size_t>(layer) * cfg_.n_experts + expert] =
                        resident ? metal::MoEExpertSlot{0u, slot}
                                 : metal::MoEExpertSlot{kMoEInvalidPool, 0u};
                }
            });
    }
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
}

Qwen35MoeRunner::~Qwen35MoeRunner() {
    if (std::getenv("M1INFER_OPTIMISTIC_STATS") != nullptr) {
        // #223 measurement dump (env-gated, stderr): per-layer optimistic miss
        // counts and the group-boundary snapshot/restore cost.
        std::fprintf(stderr,
                     "[optimistic] groups=%u passes=%u fallbacks=%u group_passes=%u "
                     "group_replays=%u snapshot_us=%.1f restore_us=%.1f\n",
                     optimistic_layer_groups_, deferred_miss_passes_,
                     deferred_miss_fallbacks_, grouped_group_passes_, grouped_group_replays_,
                     grouped_snapshot_us_, grouped_restore_us_);
        std::fprintf(stderr, "[optimistic] layer_misses=");
        for (std::uint32_t l = 0; l < optimistic_layer_misses_.size(); ++l) {
            std::fprintf(stderr, "%s%u", l == 0 ? "" : ",", optimistic_layer_misses_[l]);
        }
        std::fprintf(stderr, "\n");
    }
    pool_->expert_cache().remove_slot_change_hook(slot_mirror_hook_id_);
    // An in-flight expert batch holds a callback into this runner and targets
    // the staging ring: it must finish before the scratch/event go away.
    try {
        drain_pending_io();
    } catch (...) {
    }
    scratch_.release();
    wy_scratch_.release();
    if (ledger_ != nullptr && wy_scratch_reserved_ > 0) {
        ledger_->release(wy_scratch_reserved_, LedgerCategory::Scratch);
        wy_scratch_reserved_ = 0;
    }
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

void Qwen35MoeRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    if (chunk_tokens == 0 || chunk_tokens > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen35MoeRunner::set_max_chunk_tokens: must be in [1, allocated_max_chunk_tokens]");
    }
    max_chunk_tokens_ = chunk_tokens;
}

ActivePrefixState Qwen35MoeRunner::create_prefix_state(std::uint32_t max_seq_len,
                                                       metal::KvQuantType kv_type) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = 256;
    st.kv_type = kv_type;
    st.attn_cfg = cfg_.attn_config(kv_type);
    st.max_pages = (max_seq_len + st.page_tokens - 1u) / st.page_tokens;
    if (st.max_pages == 0) {
        st.max_pages = 1;
    }
    st.page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) {
        pt[p] = p;
    }
    const std::size_t page_bytes = metal::PagedAttention::kv_page_bytes(st.attn_cfg);
    const std::size_t pool_bytes = static_cast<std::size_t>(st.max_pages) * page_bytes;
    const auto ssm_cfg = cfg_.ssm_config();
    st.layer_state_index.resize(cfg_.n_layers);
    st.layer_is_full_attention.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const bool is_fa = cfg_.is_full_attention(l);
        st.layer_is_full_attention[l] = is_fa;
        if (is_fa) {
            st.layer_state_index[l] = st.attn_kv.size();
            ActivePrefixState::AttentionLayerKv kv;
            kv.layer_idx = l;
            kv.k_pages = metal::ZeroCopyBuffer(pool_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(pool_bytes);
            st.attn_kv.push_back(std::move(kv));
        } else {
            st.layer_state_index[l] = st.ssm_states.size();
            metal::GatedDeltaNetState ssm(ssm_cfg);
            ssm.zero();
            st.ssm_states.push_back(std::move(ssm));
        }
    }
    return st;
}

void Qwen35MoeRunner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    const std::size_t row_off =
        off_hidden_ + static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    kernels_.encode_rmsnorm(cmd_buf, scratch_.native_buffer(), row_off, output_norm_.mtl_buffer,
                            output_norm_.offset, scratch_.native_buffer(), off_norm_, 1,
                            cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true);
    encode_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), off_norm_,
                  scratch_.native_buffer(), off_logits_, 1, true, false);
}

void Qwen35MoeRunner::run_attn_phase(void* cmd_buf, const LayerView& lw, ActivePrefixState& state,
                                     const ActivationChunk& act, bool gpu_router,
                                     const RouterBuffers& rb) {
    const std::uint32_t M = act.n_tokens;
    const bool prefill_math = act.prefill_math;
    void* sb = scratch_.native_buffer();
    void* x_buf = act.mtl_buffer;
    const std::size_t x_off = act.offset;

    kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                            sb, off_norm_, M, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false,
                            true);

    if (!lw.is_full_attention) {
        {
            const TensorSlice ws[2] = {lw.attn_qkv, lw.attn_gate};
            const std::size_t ys[2] = {off_qkv_, off_gate_};
            encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, M, true, true,
                                prefill_math);
        }
        if (cfg_.uses_fused_ssm_ba) {
            // One fused linear into [M, 2*n_v], then split the per-group
            // [b0,b1,a0,a1] layout into natural-order beta/alpha. off_attn_out_
            // is a safe staging area: it is only written by the GDN op below.
            encode_linear(kernels_, cmd_buf, lw.ssm_ba, sb, off_norm_, sb, off_attn_out_, M, true,
                          true, prefill_math);
            const auto ssm = cfg_.ssm_config();
            kernels_.encode_deinterleave_q_gate(cmd_buf, sb, off_attn_out_, sb, off_beta_, sb,
                                               off_alpha_, M, ssm.n_k_heads, 2, true);
        } else {
            encode_linear(kernels_, cmd_buf, lw.ssm_alpha, sb, off_norm_, sb, off_alpha_, M, true,
                          true, prefill_math);
            encode_linear(kernels_, cmd_buf, lw.ssm_beta, sb, off_norm_, sb, off_beta_, M, true,
                          true, prefill_math);
        }
        const std::size_t ssm_idx = state.layer_state_index[lw.layer_idx];
        auto& ssm_state = state.ssm_states[ssm_idx];
        if (M > 1) {
            const auto ssm = cfg_.ssm_config();
            const std::uint32_t n_chunks = (M + 63u) / 64u;
            auto align_up = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
            const std::size_t qk_bytes = align_up(static_cast<std::size_t>(M) * ssm.n_k_heads * ssm.d_head * sizeof(float));
            const std::size_t uw_bytes = align_up(static_cast<std::size_t>(M) * ssm.n_v_heads * ssm.d_head * sizeof(float));
            const std::size_t a_bytes = align_up(static_cast<std::size_t>(n_chunks) * ssm.n_v_heads * 64u * 64u * sizeof(float));
            const std::size_t gamma_bytes = align_up(static_cast<std::size_t>(M) * ssm.n_v_heads * sizeof(float));
            const std::size_t gamma_tot_bytes = align_up(static_cast<std::size_t>(n_chunks) * ssm.n_v_heads * sizeof(float));
            const std::size_t wy_bytes = qk_bytes * 2 + uw_bytes * 2 + a_bytes + gamma_bytes + gamma_tot_bytes;
            if (!wy_scratch_.valid() || wy_scratch_.size() < wy_bytes) {
                wy_scratch_.release();
                if (ledger_ != nullptr && wy_scratch_reserved_ > 0) {
                    ledger_->release(wy_scratch_reserved_, LedgerCategory::Scratch);
                    wy_scratch_reserved_ = 0;
                }
                wy_scratch_ = metal::ZeroCopyBuffer(wy_bytes);
                if (ledger_ != nullptr) {
                    wy_scratch_reserved_ = ledger_->reserve(page_align(wy_scratch_.size()), LedgerCategory::Scratch);
                }
            }
        }
        gdn_.forward_offset(cmd_buf, cfg_.ssm_config(), sb, off_qkv_, sb, off_alpha_, sb,
                            off_beta_, sb, off_gate_, lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset,
                            lw.ssm_a.mtl_buffer, lw.ssm_a.offset, lw.ssm_dt_bias.mtl_buffer,
                            lw.ssm_dt_bias.offset, lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset,
                            ssm_state, sb, off_attn_out_, M,
                            wy_scratch_.native_buffer(), 0, wy_scratch_.size());
        encode_linear(kernels_, cmd_buf, lw.ssm_out, sb, off_attn_out_, sb, off_norm_, M, true,
                      true, prefill_math);
    } else {
        encode_linear(kernels_, cmd_buf, lw.attn_q, sb, off_norm_, sb, off_qkv_, M, true, true,
                      prefill_math);
        encode_linear(kernels_, cmd_buf, lw.attn_k, sb, off_norm_, sb, off_k_, M, true, true,
                      prefill_math);
        encode_linear(kernels_, cmd_buf, lw.attn_v, sb, off_norm_, sb, off_v_, M, true, true,
                      prefill_math);
        kernels_.encode_deinterleave_q_gate(cmd_buf, sb, off_qkv_, sb, off_q_, sb, off_gate_, M,
                                            cfg_.n_q_heads, cfg_.d_head, true);
        kernels_.encode_rmsnorm(cmd_buf, sb, off_q_, lw.attn_q_norm.mtl_buffer,
                                lw.attn_q_norm.offset, sb, off_q_, M * cfg_.n_q_heads, cfg_.d_head,
                                cfg_.rms_norm_eps, 0.0f, true, false, true);
        kernels_.encode_rmsnorm(cmd_buf, sb, off_k_, lw.attn_k_norm.mtl_buffer,
                                lw.attn_k_norm.offset, sb, off_k_, M * cfg_.n_kv_heads, cfg_.d_head,
                                cfg_.rms_norm_eps, 0.0f, true, false, true);
        kernels_.encode_rope(cmd_buf, sb, off_q_, sb, off_q_, nullptr, 0, M, cfg_.n_q_heads,
                             cfg_.d_head, cfg_.rope_rot_dim, act.start_pos, cfg_.rope_freq_base,
                             1.0f, true, true);
        kernels_.encode_rope(cmd_buf, sb, off_k_, sb, off_k_, nullptr, 0, M, cfg_.n_kv_heads,
                             cfg_.d_head, cfg_.rope_rot_dim, act.start_pos, cfg_.rope_freq_base,
                             1.0f, true, true);
        const std::size_t kv_idx = state.layer_state_index[lw.layer_idx];
        auto& kv = state.attn_kv[kv_idx];
        const std::uint32_t kv_len = act.start_pos + M;
        paged_attn_.append_kv_offset(cmd_buf, state.attn_cfg, sb, off_k_, sb, off_v_, kv.k_buf(),
                                     kv.v_buf(), state.page_table_buf.native_buffer(),
                                     act.start_pos, M);
        paged_attn_.forward_offset(cmd_buf, state.attn_cfg, sb, off_q_, kv.k_buf(), kv.v_buf(),
                                   state.page_table_buf.native_buffer(), sb, off_attn_out_,
                                   act.start_pos, M, kv_len, prefill_math);
        kernels_.encode_sigmoid_mul(cmd_buf, sb, off_attn_out_, sb, off_gate_, sb, off_attn_out_,
                                    M * cfg_.n_q_heads * cfg_.d_head, true);
        encode_linear(kernels_, cmd_buf, lw.attn_output, sb, off_attn_out_, sb, off_norm_, M, true,
                      true, prefill_math);
    }

    // Residual + post-attention norm + router logits.
    kernels_.encode_residual_add(cmd_buf, x_buf, x_off, sb, off_norm_, x_buf, x_off,
                                 M * cfg_.d_model, 1.0f, true);
    kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.post_attention_norm.mtl_buffer,
                            lw.post_attention_norm.offset, sb, off_norm_, M, cfg_.d_model,
                            cfg_.rms_norm_eps, 0.0f, true, false, true);
    encode_linear(kernels_, cmd_buf, lw.router, sb, off_norm_, sb, off_router_logits_, M, true,
                  false, prefill_math);
    encode_linear(kernels_, cmd_buf, lw.shexp_gate_inp, sb, off_norm_, sb, off_shexp_scalar_, M,
                  true, false, prefill_math);
    if (gpu_router) {
        // Router top-k and expert row-offset resolution stay on the GPU, so a
        // fully cache-hit layer never reads router logits back to the host.
        kernels_.encode_barrier(cmd_buf);
        kernels_.encode_topk(cmd_buf, sb, off_router_logits_, sb, off_router_candidates_, sb,
                             off_topk_scratch_, cfg_.n_experts, cfg_.top_k_experts, false);
        moe_kernels_.encode_router_finalize(
            cmd_buf, sb, off_router_candidates_, sb, off_router_logits_, sb, rb.slot_table, sb,
            rb.topk_ids, sb, rb.topk_weights, sb, rb.topk_slots, sb, rb.miss_flag,
            cfg_.n_experts, cfg_.top_k_experts, /*renormalize=*/true);
    }
}

void Qwen35MoeRunner::run_shared_expert(void* cmd_buf, const LayerView& lw, std::uint32_t tokens,
                                        bool prefill_math) {
    void* sb = scratch_.native_buffer();
    {
        const TensorSlice ws[2] = {lw.shexp_gate, lw.shexp_up};
        const std::size_t ys[2] = {off_ffn_gate_, off_ffn_up_};
        encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, tokens, true, true,
                            prefill_math);
    }
    kernels_.encode_swiglu(cmd_buf, sb, off_ffn_gate_, sb, off_ffn_up_, sb, off_ffn_gate_,
                           tokens * cfg_.shared_ff, true);
    encode_linear(kernels_, cmd_buf, lw.shexp_down, sb, off_ffn_gate_, sb, off_shared_out_,
                  tokens, true, true, prefill_math);
    kernels_.encode_row_sigmoid_scale_mul(cmd_buf, sb, off_shared_out_, sb, off_shexp_scalar_, sb,
                                          off_shared_out_, tokens, cfg_.d_model, true);
}

void Qwen35MoeRunner::encode_layer_moe(void* cmd, const LayerView& lw, std::uint32_t token_begin,
                                       std::uint32_t token_count, std::uint32_t topk,
                                       std::size_t ids_off, std::size_t weights_off,
                                       std::size_t moe_out_off, std::uint32_t ring_side,
                                       std::size_t slot_table_off, std::size_t slots_off,
                                       bool force_prefill) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t slots_per_side = pool_->budget().staging_slots_per_side;
    moe_kernels_.encode_moe_forward(
        cmd, to_metal_quant(lw.expert_layout.gate_type),
        to_metal_quant(lw.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        pool_->expert_cache_buffer().native_buffer(), 0,
        pool_->staging_ring_buffer().native_buffer(),
        static_cast<std::size_t>(ring_side) * slots_per_side * pool_->slot_stride_bytes(), sb,
        slot_table_off, pool_->slot_stride_bytes(), lw.expert_layout.gate_offset,
        lw.expert_layout.up_offset, lw.expert_layout.down_offset, nullptr, 0, sb,
        off_norm_ + static_cast<std::size_t>(token_begin) * cfg_.d_model * sizeof(std::uint16_t),
        sb, ids_off, sb, weights_off, sb, moe_out_off, sb, off_moe_scratch_, token_count,
        cfg_.n_experts, topk, cfg_.d_model, cfg_.expert_ff, true, true,
        slots_off == kNoTopkSlots ? nullptr : sb, slots_off == kNoTopkSlots ? 0 : slots_off,
        force_prefill);
}

void Qwen35MoeRunner::encode_residual_adds(void* cmd, std::uint32_t chunk_n, bool add_moe_out,
                                           bool add_moe_out2) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t count = chunk_n * cfg_.d_model;
    if (add_moe_out) {
        kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_moe_out_, sb, off_hidden_,
                                     count, 1.0f, true);
    }
    if (add_moe_out2) {
        kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_moe_out2_, sb, off_hidden_,
                                     count, 1.0f, true);
    }
    kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_shared_out_, sb, off_hidden_,
                                 count, 1.0f, true);
}

void Qwen35MoeRunner::build_slot_table_from_cache(std::uint32_t layer, std::size_t table_off) {
    auto* table = reinterpret_cast<metal::MoEExpertSlot*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + table_off);
    std::memcpy(table, slot_mirror_.data() + static_cast<std::size_t>(layer) * cfg_.n_experts,
                static_cast<std::size_t>(cfg_.n_experts) * sizeof(metal::MoEExpertSlot));
}

// True when every expert of every layer is resident, so an optimistic decode
// pass cannot miss and needs neither a state snapshot nor a fallback.
bool Qwen35MoeRunner::all_experts_resident() const {
    const ExpertCache& cache = pool_->expert_cache();
    // Decode asks this every token: the cache cannot hold all experts unless it
    // has at least that many slots, so reject in O(1) before the full scan.
    if (static_cast<std::uint64_t>(cache.resident_count()) <
        static_cast<std::uint64_t>(cfg_.n_layers) * cfg_.n_experts) {
        return false;
    }
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (!cache.contains(expert_key(l, e))) {
                return false;
            }
        }
    }
    return true;
}

Qwen35MoeRunner::RouterBuffers Qwen35MoeRunner::classic_router_buffers(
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

Qwen35MoeRunner::RouterBuffers Qwen35MoeRunner::deferred_router_buffers(
    std::uint32_t layer) const {
    RouterBuffers rb;
    rb.slot_table = off_layer_slot_tables_ + static_cast<std::size_t>(layer) * cfg_.n_experts *
                                              sizeof(metal::MoEExpertSlot);
    rb.topk_ids = off_layer_topk_ids_ +
                  static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(std::uint32_t);
    rb.topk_weights = off_layer_topk_weights_ +
                      static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(float);
    // Shared: the finalize writes it and the same layer's MoE reads it, with a
    // barrier before the next layer overwrites it.
    rb.topk_slots = off_topk_slots_;
    rb.miss_flag = off_layer_miss_flags_ + static_cast<std::size_t>(layer) * 16u;
    return rb;
}

void Qwen35MoeRunner::snapshot_ssm_state(const ActivePrefixState& state) {
    ssm_snapshot_.resize(state.ssm_states.size());
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& ssm = state.ssm_states[i];
        auto& blob = ssm_snapshot_[i];
        blob.resize(ssm.conv_bytes() + ssm.ssm_bytes());
        std::memcpy(blob.data(), ssm.conv_ptr(), ssm.conv_bytes());
        std::memcpy(blob.data() + ssm.conv_bytes(), ssm.ssm_ptr(), ssm.ssm_bytes());
    }
}

void Qwen35MoeRunner::restore_ssm_state(ActivePrefixState& state) {
    for (std::size_t i = 0; i < state.ssm_states.size() && i < ssm_snapshot_.size(); ++i) {
        auto& ssm = state.ssm_states[i];
        const auto& blob = ssm_snapshot_[i];
        std::memcpy(ssm.conv_ptr(), blob.data(), ssm.conv_bytes());
        std::memcpy(ssm.ssm_ptr(), blob.data() + ssm.conv_bytes(), ssm.ssm_bytes());
    }
}

void Qwen35MoeRunner::snapshot_group_state(const ActivePrefixState& state, std::uint32_t l0,
                                           std::uint32_t l1) {
    const auto t0 = std::chrono::steady_clock::now();
    ssm_group_snapshot_.clear();
    for (std::uint32_t l = l0; l < l1; ++l) {
        if (state.layer_is_full_attention[l]) {
            continue;
        }
        const std::size_t idx = state.layer_state_index[l];
        const auto& ssm = state.ssm_states[idx];
        SsmGroupSnapshot entry;
        entry.ssm_index = idx;
        entry.blob.resize(ssm.conv_bytes() + ssm.ssm_bytes());
        std::memcpy(entry.blob.data(), ssm.conv_ptr(), ssm.conv_bytes());
        std::memcpy(entry.blob.data() + ssm.conv_bytes(), ssm.ssm_ptr(), ssm.ssm_bytes());
        ssm_group_snapshot_.push_back(std::move(entry));
    }
    if (l0 > 0) {
        // Group 0 is preceded by the embedding write, which the caller redoes
        // on replay; every later group starts from a settled hidden buffer.
        hidden_group_snapshot_.resize(static_cast<std::size_t>(cfg_.d_model) * sizeof(std::uint16_t));
        std::memcpy(hidden_group_snapshot_.data(),
                    static_cast<std::uint8_t*>(scratch_.contents()) + off_hidden_,
                    hidden_group_snapshot_.size());
    }
    grouped_snapshot_us_ +=
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen35MoeRunner::restore_group_state(ActivePrefixState& state) {
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& entry : ssm_group_snapshot_) {
        auto& ssm = state.ssm_states[entry.ssm_index];
        std::memcpy(ssm.conv_ptr(), entry.blob.data(), ssm.conv_bytes());
        std::memcpy(ssm.ssm_ptr(), entry.blob.data() + ssm.conv_bytes(), ssm.ssm_bytes());
    }
    if (!hidden_group_snapshot_.empty()) {
        std::memcpy(static_cast<std::uint8_t*>(scratch_.contents()) + off_hidden_,
                    hidden_group_snapshot_.data(), hidden_group_snapshot_.size());
    }
    grouped_restore_us_ +=
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen35MoeRunner::run_classic_layer_range(std::uint32_t l0, std::uint32_t l1,
                                              std::uint32_t start_pos,
                                              ActivePrefixState& state) {
    pipeline_warm_cb_ = true;
    pending_warm_cmd_ = nullptr;
    pending_warm_enc_ = nullptr;
    phase_sampler_.forget();
    ActivationChunk act{scratch_.native_buffer(), off_hidden_, 1, start_pos, cfg_.d_model, false};
    cur_prefetch_ = {};
    for (std::uint32_t l = l0; l < l1; ++l) {
        void* pass_cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        act = run_layer_stage(pass_cmd, act, l, state).updated_activations;
    }
    pipeline_warm_cb_ = false;
    if (pending_warm_cmd_ != nullptr) {
        void* cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
            phase_sampler_.forget();
        }
        kernels_.commit_and_wait(cmd);
        pending_dispatch_scope_.reset();
    }
    drain_pending_io();
    cur_prefetch_ = {};
}


ExpertStreamer::Batch Qwen35MoeRunner::submit_expert_loads(std::uint32_t layer,
                                                           const std::vector<ExpertLoadItem>& items,
                                                           std::uint32_t ring_side) {
    std::vector<ExpertStreamer::Job> jobs;
    const auto& pack = pool_->weight_pack();
    const std::uint64_t side_base =
        static_cast<std::uint64_t>(ring_side) * pool_->budget().staging_slots_per_side *
        pool_->slot_stride_bytes();
    auto* cache_base = static_cast<std::uint8_t*>(pool_->expert_cache_buffer().contents());
    auto* ring_base = static_cast<std::uint8_t*>(pool_->staging_ring_buffer().contents());
    for (const auto& item : items) {
        const auto* ext = pack.find_expert(layer, item.expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Qwen35MoeRunner: expert extent not found");
        }
        std::uint8_t* dst = item.pool_id == 0
                                ? cache_base + static_cast<std::uint64_t>(item.slot_index) *
                                                   pool_->slot_stride_bytes()
                                : ring_base + side_base +
                                      static_cast<std::uint64_t>(item.slot_index) *
                                          pool_->slot_stride_bytes();
        auto expert_jobs = expert_stream_jobs(*ext, pack.is_m1pack(), dst);
        jobs.insert(jobs.end(), expert_jobs.begin(), expert_jobs.end());
    }
    return pool_->streamer().submit(std::move(jobs));
}

void Qwen35MoeRunner::drain_pending_io() {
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

Qwen35MoeRunner::ModeAPrefetch Qwen35MoeRunner::maybe_prefetch(std::uint32_t layer,
                                                                 std::uint32_t side) {
    ModeAPrefetch pf;
    pf.layer = layer;
    pf.side = side;
    pf.ring_slot_of.assign(cfg_.n_experts, -1);
    ExpertCache& cache = pool_->expert_cache();
    const std::uint32_t slots_per_side = pool_->budget().staging_slots_per_side;
    std::vector<ExpertLoadItem> items;
    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
        if (!cache.contains(expert_key(layer, e))) {
            pf.ring_slot_of[e] = static_cast<std::int32_t>(items.size());
            items.push_back({e, 1u, static_cast<std::uint32_t>(items.size())});
        }
    }
    if (items.size() > slots_per_side) {
        return pf; // too many misses: caller falls back to per-wave loads
    }
    pf.event_value = shared_event_.next_value();
    pf.batch = submit_expert_loads(layer, items, side);
    // Finding #2: signal the shared event from the worker on I/O
    // completion; the GPU wait is encoded later, while this batch may
    // still be in flight -- never batch.wait() before encoding.
    pf.batch.set_on_complete([this, ev = pf.event_value]() { shared_event_.signal(ev); });
    pf.active = true;
    return pf;
}

void Qwen35MoeRunner::run_chunk(std::uint32_t chunk_n, std::uint32_t start_pos,
                                ActivePrefixState& state, bool flush_tail, bool prefill_math) {
    void* sb = scratch_.native_buffer();
    const bool mode_a = chunk_n >= kModeBMaxTokens;
    pipeline_warm_cb_ = !mode_a;
    pending_warm_cmd_ = nullptr;
    pending_warm_enc_ = nullptr;
    phase_sampler_.forget();
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
    struct PipelineGuard {
        Qwen35MoeRunner& self;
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

    // Embedding lookup into the hidden buffer.
    {
        void* cmd = kernels_.new_command_buffer();
        kernels_.encode_embed_lookup(cmd, token_embd_.qtype, token_embd_.mtl_buffer,
                                     token_embd_.offset, sb, off_token_ids_, sb, off_hidden_,
                                     chunk_n, cfg_.d_model, true);
        if (!mode_a) {
            pending_warm_cmd_ = cmd;
        } else {
            prof.lap_gpu("moe.embed", kernels_.commit_and_wait_gpu_ms(cmd));
        }
    }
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
    }
    guard.active = false;
}

PrefillStageResult Qwen35MoeRunner::run_layer_stage(void* cmd_buf, const ActivationChunk& act,
                                                    std::uint32_t l, ActivePrefixState& state) {
    const std::uint32_t chunk_n = act.n_tokens;
    const std::size_t slot_off = off_slot_table_ +
        (static_cast<std::size_t>(l) & 1u) * cfg_.n_experts * sizeof(metal::MoEExpertSlot);
    const bool mode_a = chunk_n >= kModeBMaxTokens;
    StageProfiler& prof = StageProfiler::instance();
    ExpertCache& cache = pool_->expert_cache();
    const std::uint32_t slots_per_side = pool_->budget().staging_slots_per_side;

    auto* slot_table_ptr =
        reinterpret_cast<metal::MoEExpertSlot*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                slot_off);
    auto build_slot_table = [&](const std::unordered_map<std::uint32_t, ExpertPlacement>& by_expert) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            slot_table_ptr[e] = {kMoEInvalidPool, 0u};
        }
        for (const auto& [e, p] : by_expert) {
            slot_table_ptr[e] = {p.pool_id, p.slot_index};
        }
    };
    // Warm decode: index every resident expert so GPU-resolved routes can read
    // their row offsets without the host knowing which experts were routed.
    // The expert->slot mirror behind this is refreshed only when the Expert
    // Cache changes, so the per-layer cost is a memcpy.
    auto build_slot_table_from_cache = [&]() { this->build_slot_table_from_cache(l, slot_off); };
    auto compute_routes = [&]() {
        std::vector<RouterTopK> routes;
        routes.reserve(chunk_n);
        const auto* logits = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_logits_);
        for (std::uint32_t t = 0; t < chunk_n; ++t) {
            // llama.cpp's qwen35moe builds its MoE FFN with norm_w=true, i.e.
            // the selected top-k softmax weights are renormalized to sum to 1.
            routes.push_back(compute_router_topk(
                std::span<const float>(logits + static_cast<std::size_t>(t) * cfg_.n_experts,
                                       cfg_.n_experts),
                cfg_.top_k_experts, /*renormalize=*/true));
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

    ModeAPrefetch& cur_prefetch = cur_prefetch_;
    if (cur_prefetch.active && cur_prefetch.layer != l) {
        cur_prefetch = {};
    }
    // Decode (one token) keeps the router on the GPU; the full slot table is
    // indexed by expert id, so the host does not need the routed ids first.
    const bool gpu_router = !mode_a && chunk_n == 1 && !act.prefill_math;
    if (gpu_router) {
        prof.start();
        build_slot_table_from_cache();
        prof.lap("moe.host_slot_table");
    }
    {
        const auto& lw = layers_[l];
        // The deferred MoE encoder and this layer's attention share one
        // encoder when pipelining decode: an explicit in-encoder memory
        // barrier orders every aliased RAW/WAR/WAW between them. A barrier
        // encoded in a *separate* encoder does not order these dispatches.
        void* cmd = nullptr;
        bool joined = false;
        if (cmd_buf != nullptr &&
            (pending_warm_enc_ != nullptr || phase_sampler_.sampling())) {
            // Continue the deferred MoE encoder in place: same encoder plus an
            // explicit memory barrier, so every aliased RAW/WAR/WAW between the
            // MoE and this attention is ordered by the GPU itself.
            void* enc = pending_warm_enc_;
            pending_warm_enc_ = nullptr;
            if (enc == nullptr) {
                // Sampled join (#221): the MoE phases were closed after their
                // timestamped passes, so reopen on the same command buffer.
                enc = phase_sampler_.begin(cmd_buf, JoinedPhase::Attn, /*sample=*/true);
            }
            kernels_.encode_barrier(enc);
            run_attn_phase(enc, lw, state, act, gpu_router, classic_router_buffers(l));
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
            run_attn_phase(enc, lw, state, act, gpu_router, classic_router_buffers(l));
            kernels_.end_compute_encoder(enc);
        }
        ModeAPrefetch next_prefetch;
        if (mode_a) {
            if (cmd_buf != nullptr) {
                prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                             kernels_.wait_completed_gpu_ms(cmd_buf));
            }
            kernels_.commit_async(cmd);
            if (l + 1 < cfg_.n_layers) {
                next_prefetch = maybe_prefetch(l + 1, cur_prefetch.side ^ 1u);
            }
            kernels_.wait_completed(cmd);
        } else {
            if (joined) {
                const auto wall_begin = std::chrono::steady_clock::now();
                const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             wall_begin)
                        .count();
                prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred", gpu_ms);
                phase_sampler_.report(l - 1, l, gpu_ms, wall_ms);
            } else {
                if (cmd_buf != nullptr) {
                    prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                                 kernels_.wait_completed_gpu_ms(cmd_buf));
                }
                prof.lap_gpu("moe.L" + std::to_string(l) + ".attn",
                             kernels_.commit_and_wait_gpu_ms(cmd));
            }
        }
        // Any command buffer inherited from the previous layer has completed
        // by here (joined wait or explicit wait above), so its slots are free.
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

        if (mode_a) {
            if (cur_prefetch.active) {
                // I/O may still be in flight; the worker signals
                // cur_prefetch.event_value on completion (maybe_prefetch).
                std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                    // Slot-table scan only: peek() keeps LRU/frequency and the
                    // hit/miss counters untouched. Nothing is dispatched yet, so
                    // there is nothing to pin (#222).
                    if (const auto slot = cache.peek(expert_key(l, e)); slot.has_value()) {
                        by_expert[e] = {e, 0u, *slot};
                    } else {
                        by_expert[e] = {e, 1u,
                                        static_cast<std::uint32_t>(cur_prefetch.ring_slot_of[e])};
                    }
                }
                build_slot_table(by_expert);
                void* cmd2 = kernels_.new_command_buffer();
                shared_event_.encode_wait(cmd2, cur_prefetch.event_value);
                void* enc2 = kernels_.begin_compute_encoder(cmd2);
                run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                encode_layer_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                                 off_topk_weights_, off_moe_out_, cur_prefetch.side, slot_off,
                                 kNoTopkSlots, act.prefill_math);
                encode_residual_adds(enc2, chunk_n, true, false);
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
                kernels_.wait_completed(cmd2);
            } else {
                // Wave fallback: split tokens so each wave's ring misses fit.
                std::vector<std::pair<std::uint32_t, std::uint32_t>> waves;
                std::uint32_t wave_begin = 0;
                std::unordered_set<std::uint32_t> wave_misses;
                for (std::uint32_t t = 0; t < chunk_n; ++t) {
                    std::unordered_set<std::uint32_t> add;
                    for (const std::uint32_t e : routes[t].ids) {
                        if (!cache.contains(expert_key(l, e))) {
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
                bool first_wave = true;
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
                    const auto plan = plan_mode_a(cache, l, distinct, slots_per_side);
                    std::vector<ExpertLoadItem> items;
                    for (std::size_t i = 0; i < plan.experts_to_stream.size(); ++i) {
                        items.push_back(
                            {plan.experts_to_stream[i], 1u, plan.ring_slots[i]});
                    }
                    const std::uint64_t ev = shared_event_.next_value();
                    auto batch = submit_expert_loads(l, items, cur_prefetch.side);
                    batch.set_on_complete(
                        [this, ev]() { shared_event_.signal(ev); });
                    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                    for (const auto& p : plan.placements) {
                        by_expert[p.expert_id] = p;
                    }
                    build_slot_table(by_expert);
                    void* cmd2 = kernels_.new_command_buffer();
                    shared_event_.encode_wait(cmd2, ev);
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    if (first_wave) {
                        run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                        first_wave = false;
                    }
                    encode_layer_moe(
                        enc2, lw, w0, w1 - w0, cfg_.top_k_experts,
                        off_topk_ids_ + static_cast<std::size_t>(w0) * cfg_.top_k_experts * 4,
                        off_topk_weights_ +
                            static_cast<std::size_t>(w0) * cfg_.top_k_experts * 4,
                        off_moe_out_ + static_cast<std::size_t>(w0) * cfg_.d_model * 2,
                        cur_prefetch.side, slot_off, kNoTopkSlots, act.prefill_math);
                    const bool last_wave = w1 == chunk_n;
                    if (last_wave) {
                        encode_residual_adds(enc2, chunk_n, true, false);
                    }
                    kernels_.end_compute_encoder(enc2);
                    kernels_.commit_async(cmd2);
                    try {
                        batch.wait();
                    } catch (...) {
                        kernels_.wait_completed(cmd2);
                        throw;
                    }
                    kernels_.wait_completed(cmd2);
                }
            }
            cur_prefetch = std::move(next_prefetch);
        } else {
            // #163: the host admission policy runs ahead of the GPU. Pin every
            // slot this layer's dispatches resolve or admit so an insert for the
            // miss wave cannot recycle a slot a still-in-flight dispatch reads.
            // The pins release when the layer's command buffers are committed.
            ExpertCache::DispatchScope dispatch_pins(cache);
            // Mode B: cached-first wave splitting.
            prof.start();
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
            std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
            std::vector<std::uint32_t> cached_list;
            std::vector<std::uint32_t> miss_list;
            for (const std::uint32_t e : distinct) {
                if (const auto slot = cache.lookup(expert_key(l, e)); slot.has_value()) {
                    by_expert[e] = {e, 0u, *slot};
                    cached_list.push_back(e);
                } else {
                    miss_list.push_back(e);
                }
            }
            if (miss_list.empty()) {
                // Warm-hit collapse: all routed experts are in Expert Cache;
                // run shared expert + routed experts + residual adds in one
                // command buffer and one encoder with zero split-wave sync.
                // When pipelined inside run_chunk(), defer commit_and_wait so
                // layer l+1's attention+router encodes into the same command buffer.
                build_slot_table(by_expert);
                void* cmd1 = kernels_.new_command_buffer();
                const bool sample = pipeline_warm_cb_ && l + 1 < cfg_.n_layers;
                void* enc1 = phase_sampler_.begin(cmd1, JoinedPhase::Shared, sample);
                run_shared_expert(enc1, lw, chunk_n, act.prefill_math);
                enc1 = phase_sampler_.next(cmd1, JoinedPhase::Moe);
                encode_layer_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                                 off_topk_weights_, off_moe_out_, 0, slot_off,
                                 gpu_router ? off_topk_slots_ : kNoTopkSlots, act.prefill_math);
                encode_residual_adds(enc1, chunk_n, true, false);
                if (pipeline_warm_cb_) {
                    // Leave the encoder open: the next layer appends its
                    // attention after a same-encoder barrier.
                    pending_warm_cmd_ = cmd1;
                    // Sampling closes the pass after its phases; the join then
                    // reopens a sampled pass on the same command buffer.
                    phase_sampler_.close();
                    pending_warm_enc_ = phase_sampler_.encoder();
                } else {
                    kernels_.end_compute_encoder(enc1);
                    phase_sampler_.forget();
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".warm",
                                 kernels_.commit_and_wait_gpu_ms(cmd1));
                }
            } else {
                // Wave 1 (immediate): shared expert + cached routed experts.
                void* cmd1 = kernels_.new_command_buffer();
                void* enc1 = kernels_.begin_compute_encoder(cmd1);
                run_shared_expert(enc1, lw, chunk_n, act.prefill_math);
                const bool decode_wave_split =
                    chunk_n == 1 && !cached_list.empty() && !act.prefill_math;
                if (decode_wave_split) {
                    auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_);
                    auto* wave_ws = reinterpret_cast<float*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_);
                    std::uint32_t n_cached_wave = 0;
                    for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                        const std::uint32_t e = routes[0].ids[k];
                        if (by_expert.count(e) != 0) {
                            wave_ids[n_cached_wave] = e;
                            wave_ws[n_cached_wave] = routes[0].weights[k];
                            ++n_cached_wave;
                        }
                    }
                    build_slot_table(by_expert);
                    prof.lap("moe.host_lookup");
                    encode_layer_moe(enc1, lw, 0, 1, n_cached_wave, off_wave_ids_,
                                     off_wave_weights_, off_moe_out_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                }
                kernels_.end_compute_encoder(enc1);
                kernels_.commit_async(cmd1);

                // Stream misses in parallel with wave 1 above: admit into the
                // Expert Cache when possible, otherwise the staging ring.
                prof.start();
                std::vector<ExpertLoadItem> items;
                std::uint32_t next_ring_slot = 0;
                for (const std::uint32_t e : miss_list) {
                    if (const auto slot = cache.insert(expert_key(l, e)); slot.has_value()) {
                        by_expert[e] = {e, 0u, *slot};
                        items.push_back({e, 0u, *slot});
                    } else {
                        by_expert[e] = {e, 1u, next_ring_slot};
                        items.push_back({e, 1u, next_ring_slot});
                        ++next_ring_slot;
                    }
                }
                prof.lap("moe.host_insert");
                const std::uint64_t ev = shared_event_.next_value();
                // Reusing the staging-ring side: the previous layer's batch is
                // already complete (the joined command buffer consumed its
                // event), so this is where a leftover is reaped for errors.
                drain_pending_io();
                auto batch = submit_expert_loads(l, items, 0);
                batch.set_on_complete([this, ev]() { shared_event_.signal(ev); });

                void* cmd2 = kernels_.new_command_buffer();
                shared_event_.encode_wait(cmd2, ev);
                const bool sample =
                    pipeline_warm_cb_ && pipeline_expert_io_ && l + 1 < cfg_.n_layers;
                void* enc2 = phase_sampler_.begin(cmd2, JoinedPhase::Moe, sample);
                if (chunk_n == 1 && !act.prefill_math) {
                    // Wave-1 reads the wave/slot-table buffers being rewritten
                    // below; it must be complete first (streaming above already
                    // overlapped its GPU execution).
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".wave1",
                                 kernels_.wait_completed_gpu_ms(cmd1));
                    cmd1 = nullptr;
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
                    encode_layer_moe(enc2, lw, 0, 1, n_miss_wave, off_wave_ids_,
                                     off_wave_weights_, off_moe_out2_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                    encode_residual_adds(enc2, chunk_n, decode_wave_split, true);
                } else {
                    build_slot_table(by_expert);
                    encode_layer_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                                     off_topk_weights_, off_moe_out_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                    encode_residual_adds(enc2, chunk_n, true, false);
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
                        prof.lap_gpu("moe.L" + std::to_string(l) + ".wave1",
                                     kernels_.wait_completed_gpu_ms(cmd1));
                    }
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".miss",
                                 kernels_.wait_completed_gpu_ms(cmd2));
                }
            }
            if (pending_warm_cmd_ != nullptr) {
                // The deferred command buffer still reads these slots; keep
                // them pinned until it completes.
                pending_dispatch_scope_ = std::move(dispatch_pins);
            }
        }
    }

    PrefillStageResult result;
    result.updated_activations = act;
    return result;
}

PrefillStats Qwen35MoeRunner::prefill(std::span<const std::int32_t> tokens,
                                      ActivePrefixState& state, std::uint32_t start_pos) {
    if (tokens.empty()) {
        return {};
    }
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Qwen35MoeRunner::prefill: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    while (offset < total) {
        const std::uint32_t chunk_n = std::min(max_chunk_tokens_, total - offset);
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
        for (std::uint32_t i = 0; i < chunk_n; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }
        run_chunk(chunk_n, start_pos + offset, state, /*flush_tail=*/true,
                  /*prefill_math=*/true);
        offset += chunk_n;
    }
    state.current_seq_len = start_pos + total;
    const auto t1 = std::chrono::steady_clock::now();
    return PrefillStats{total, std::chrono::duration<double, std::milli>(t1 - t0).count()};
}

// Deferred-miss decode (#123): one command buffer and one compute encoder for
// the whole token. Every routed expert is resolved on the GPU from a slot
// table built with Expert Cache peeks; the GPU-written per-layer miss flags are
// checked after the single wait. A clean pass never touches the host between
// layers; a miss restores the pre-token SSM state and re-runs the token through
// the classic per-layer path, which loads the missing experts.
std::span<const metal::TopKCandidate> Qwen35MoeRunner::decode_step_deferred_miss(
    std::int32_t token_id, std::uint32_t pos, ActivePrefixState& state, std::uint32_t top_k,
    bool provably_warm) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    ++deferred_miss_passes_;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    StageProfiler& prof = StageProfiler::instance();

    // Any deferred encoder from an earlier token must land before the buffers
    // below are reused.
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

    // A miss is only possible when some expert is not resident; when it is,
    // keep the pre-token SSM state so the fallback can replay the token.
    const bool warm = provably_warm;
    if (!warm) {
        snapshot_ssm_state(state);
    }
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
        kernels_.end_compute_encoder(enc);
    }
    ActivationChunk act{sb, off_hidden_, 1, pos, cfg_.d_model};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        const RouterBuffers rb = deferred_router_buffers(l);
        // One encoder per layer: the encoder boundary orders layer l against
        // l-1, and the explicit barrier orders the attention phase's writes
        // from the MoE reads that used to live in a separate command buffer.
        void* enc = kernels_.begin_compute_encoder(cmd);
        run_attn_phase(enc, lw, state, act, /*gpu_router=*/true, rb);
        kernels_.encode_barrier(enc);
        run_shared_expert(enc, lw, 1);
        encode_layer_moe(enc, lw, 0, 1, cfg_.top_k_experts, rb.topk_ids, rb.topk_weights,
                         off_moe_out_, 0, rb.slot_table, rb.topk_slots);
        encode_residual_adds(enc, 1, true, false);
        kernels_.end_compute_encoder(enc);
    }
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
        if (!warm) {
            restore_ssm_state(state);
        }
        // The prediction was wrong: this token cannot be repaired inside the
        // command buffer, so replay it through the classic path (which loads
        // the missing experts) and stay on that path until the cache has been
        // miss-free long enough to trust another optimistic pass.
        miss_free_streak_ = 0;
        ++deferred_miss_fallbacks_;
        // Replay the token through the classic path: it partitions each layer
        // on the host, streams the missing experts and waits for their I/O.
        run_chunk(1, pos, state, /*flush_tail=*/false);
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
        // Warm pass: the optimistic pass paid for itself.
        ++miss_free_streak_;
        // Replay the Expert Cache admissions the classic path would
        // have done per layer (promotions only; everything routed was resident).
        ExpertCache& cache = pool_->expert_cache();
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const RouterBuffers rb = deferred_router_buffers(l);
            const auto* gid = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) + rb.topk_ids);
            for (std::uint32_t kk = 0; kk < cfg_.top_k_experts; ++kk) {
                (void)cache.lookup(expert_key(l, gid[kk]));
            }
        }
    }
    state.current_seq_len = pos + 1u;
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::span<const metal::TopKCandidate> Qwen35MoeRunner::decode_step_grouped_optimistic(
    std::int32_t token_id, std::uint32_t pos, ActivePrefixState& state, std::uint32_t top_k) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    ++deferred_miss_passes_;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    StageProfiler& prof = StageProfiler::instance();

    // Any deferred encoder from an earlier token must land before the buffers
    // below are reused (same reap as decode_step_deferred_miss).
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

    const std::uint32_t groups =
        std::clamp<std::uint32_t>(optimistic_layer_groups_, 1u, cfg_.n_layers);
    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    ActivationChunk act{sb, off_hidden_, 1, pos, cfg_.d_model};
    bool any_miss = false;

    for (std::uint32_t g = 0; g < groups; ++g) {
        const std::uint32_t l0 = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(g) * cfg_.n_layers) / groups);
        const std::uint32_t l1 = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(g + 1) * cfg_.n_layers) / groups);
        snapshot_group_state(state, l0, l1);
        for (std::uint32_t l = l0; l < l1; ++l) {
            build_slot_table_from_cache(l, deferred_router_buffers(l).slot_table);
        }

        void* cmd = kernels_.new_command_buffer();
        if (g == 0) {
            void* enc = kernels_.begin_compute_encoder(cmd);
            kernels_.encode_embed_lookup(enc, token_embd_.qtype, token_embd_.mtl_buffer,
                                         token_embd_.offset, sb, off_token_ids_, sb, off_hidden_, 1,
                                         cfg_.d_model, true);
            kernels_.end_compute_encoder(enc);
        }
        for (std::uint32_t l = l0; l < l1; ++l) {
            const auto& lw = layers_[l];
            const RouterBuffers rb = deferred_router_buffers(l);
            void* enc = kernels_.begin_compute_encoder(cmd);
            run_attn_phase(enc, lw, state, act, /*gpu_router=*/true, rb);
            kernels_.encode_barrier(enc);
            run_shared_expert(enc, lw, 1);
            encode_layer_moe(enc, lw, 0, 1, cfg_.top_k_experts, rb.topk_ids, rb.topk_weights,
                             off_moe_out_, 0, rb.slot_table, rb.topk_slots);
            encode_residual_adds(enc, 1, true, false);
            kernels_.end_compute_encoder(enc);
        }
        kernels_.commit_async(cmd);
        prof.lap_gpu("moe.group", kernels_.wait_completed_gpu_ms(cmd));

        bool group_miss = false;
        for (std::uint32_t l = l0; l < l1; ++l) {
            const auto* flag = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) +
                deferred_router_buffers(l).miss_flag);
            if (flag[0] != 0u) {
                group_miss = true;
                ++optimistic_layer_misses_[l];
            }
        }
        ++grouped_group_passes_;
        if (group_miss) {
            any_miss = true;
            ++grouped_group_replays_;
            restore_group_state(state);
            if (g == 0) {
                // hidden holds the previous token's activation; the classic
                // range expects this token's embedding.
                void* ecmd = kernels_.new_command_buffer();
                void* eenc = kernels_.begin_compute_encoder(ecmd);
                kernels_.encode_embed_lookup(eenc, token_embd_.qtype, token_embd_.mtl_buffer,
                                             token_embd_.offset, sb, off_token_ids_, sb, off_hidden_,
                                             1, cfg_.d_model, true);
                kernels_.end_compute_encoder(eenc);
                kernels_.commit_and_wait(ecmd);
            }
            run_classic_layer_range(l0, l1, pos, state);
        } else {
            // Match the classic path's admission/promotion policy for a clean
            // group (everything routed was resident, so these are promotions).
            ExpertCache& cache = pool_->expert_cache();
            for (std::uint32_t l = l0; l < l1; ++l) {
                const RouterBuffers rb = deferred_router_buffers(l);
                const auto* gid = reinterpret_cast<const std::uint32_t*>(
                    static_cast<const std::uint8_t*>(scratch_.contents()) + rb.topk_ids);
                for (std::uint32_t kk = 0; kk < cfg_.top_k_experts; ++kk) {
                    (void)cache.lookup(expert_key(l, gid[kk]));
                }
            }
        }
    }

    if (any_miss) {
        miss_free_streak_ = 0;
        ++deferred_miss_fallbacks_;
    } else {
        ++miss_free_streak_;
    }

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, 0);
    kernels_.encode_topk(enc, sb, off_logits_, sb, off_topk_out_[slot], sb, off_topk_scratch_,
                         cfg_.vocab_size, k, false);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_async(cmd);
    prof.lap_gpu("moe.lm_head", kernels_.wait_completed_gpu_ms(cmd));

    state.current_seq_len = pos + 1u;
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::span<const metal::TopKCandidate> Qwen35MoeRunner::decode_step(std::int32_t token_id,
                                                                  std::uint32_t pos,
                                                                  ActivePrefixState& state,
                                                                  std::uint32_t top_k) {
    if (pos >= state.max_seq_len()) {
        throw std::runtime_error("Qwen35MoeRunner::decode_step: position exceeds capacity");
    }
    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    // Only attempt the optimistic single-command-buffer pass when it is
    // predicted to pay: every expert resident, or a run of miss-free tokens.
    // Otherwise stay on the classic path, which streams just the missing
    // experts instead of replaying the whole token (#127).
    bool provably_warm = false;
    bool use_deferred = false;
    if (deferred_miss_decode_ && optimistic_layer_groups_ > 0) {
        // #223 prototype: grouped optimistic pass. It tolerates misses (only
        // the missed group is replayed), so it does not use the streak gate.
        return decode_step_grouped_optimistic(token_id, pos, state, top_k);
    }
    if (deferred_miss_decode_) {
        use_deferred = miss_free_streak_ >= min_miss_free_tokens_;
        if (!use_deferred) {
            provably_warm = all_experts_resident();
            use_deferred = provably_warm;
        }
    }
    if (use_deferred) {
        return decode_step_deferred_miss(token_id, pos, state, top_k, provably_warm);
    }
    const std::uint64_t misses_before = pool_->expert_cache().stats().misses;
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                            off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    run_chunk(1, pos, state, /*flush_tail=*/false);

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
    } else {
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
            pending_dispatch_scope_.reset();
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
    state.current_seq_len = pos + 1u;
    if (pool_->expert_cache().stats().misses == misses_before) {
        ++miss_free_streak_;
    } else {
        miss_free_streak_ = 0;
    }
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::vector<float> Qwen35MoeRunner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                    ActivePrefixState& state,
                                                    std::uint32_t start_pos) {
    if (tokens.empty()) {
        throw std::invalid_argument("Qwen35MoeRunner::eval_logits_f32: empty tokens");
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
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

WarmPrefillResult Qwen35MoeRunner::prefill_warm(std::span<const std::int32_t> tokens,
                                                Qwen35PrefixPool& prefix_pool,
                                                ActivePrefixState& state,
                                                const WarmPrefillOptions& opts) {
    return run_warm_turn(*this, prefix_pool, tokens, state, opts, WarmTurnPolicy{});
}

std::vector<float> Qwen35MoeRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                         Qwen35PrefixPool& prefix_pool,
                                                         ActivePrefixState& state,
                                                         const WarmPrefillOptions& opts,
                                                         WarmPrefillResult* out_result) {
    return run_eval_logits_warm(*this, prefix_pool, tokens, state, opts, out_result,
                                WarmTurnPolicy{});
}

void Qwen35MoeRunner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, token_row_idx);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
}

const float* Qwen35MoeRunner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
}

} // namespace m1infer::core
