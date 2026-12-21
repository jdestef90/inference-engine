#include <m1infer/core/gemma4moe_runner.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/stage_profiler.hpp>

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

constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

// Slot-table pool id for a routed expert that is not resident. The GPU
// router finalize turns it into a miss flag instead of an invalid dispatch.
constexpr std::uint32_t kMoEInvalidPool = 0xFFFFFFFFu;
constexpr std::size_t kNoTopkSlots = static_cast<std::size_t>(-1);

TensorSlice require_tensor(const ExpertStreamedModelPool& pool, std::string_view name) {
    const auto* tv = pool.find_tensor(name);
    if (tv == nullptr) {
        throw std::runtime_error("Gemma4MoeRunner: missing required tensor '" +
                                 std::string(name) + "'");
    }
    TensorSlice s;
    s.mtl_buffer = pool.dense_buffer().native_buffer();
    s.offset = tv->buffer_offset;
    s.qtype = to_metal_quant(tv->descriptor.type, "Gemma4MoeRunner");
    for (int i = 0; i < 4; ++i) {
        s.ne[i] = tv->descriptor.dims[i];
    }
    return s;
}

bool has_tensor(const ExpertStreamedModelPool& pool, std::string_view name) {
    return pool.find_tensor(name) != nullptr;
}

void encode_linear(metal::DenseKernels& kernels, void* cmd_buf, const TensorSlice& w,
                   const void* x_buf, std::size_t x_offset, void* y_buf, std::size_t y_offset,
                   std::uint32_t M, bool x_is_f16 = true, bool y_is_f16 = true,
                   bool force_gemm = false) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_linear(cmd_buf, w.qtype, w.mtl_buffer, w.offset, x_buf, x_offset,
                          y_buf, y_offset, M, N, K, x_is_f16, y_is_f16, force_gemm);
}

// Fuse several projections that read the same x into one dispatch (M == 1
// decode only; the kernel falls back to sequential dispatches otherwise).
// force_gemm keeps a prefill chunk on the tiled GEMM for every M, so a
// prompt's arithmetic does not depend on how it was split (#108).
void encode_linear_multi(metal::DenseKernels& kernels, void* cmd_buf,
                         const TensorSlice* w, const std::size_t* y_offsets,
                         std::uint32_t n, void* y_buf, const void* x_buf,
                         std::size_t x_offset, std::uint32_t M, bool x_is_f16 = true,
                         bool y_is_f16 = true, bool force_gemm = false) {
    if (force_gemm) {
        for (std::uint32_t i = 0; i < n; ++i) {
            encode_linear(kernels, cmd_buf, w[i], x_buf, x_offset, y_buf, y_offsets[i], M,
                          x_is_f16, y_is_f16, true);
        }
        return;
    }
    metal::DenseKernels::LinearProjectionSpec specs[4]{};
    for (std::uint32_t i = 0; i < n; ++i) {
        specs[i] = {w[i].qtype, w[i].mtl_buffer, w[i].offset, y_buf, y_offsets[i],
                    static_cast<std::uint32_t>(w[i].ne[1])};
    }
    kernels.encode_linear_multi(cmd_buf, x_buf, x_offset, M,
                                static_cast<std::uint32_t>(w[0].ne[0]), specs, n, x_is_f16,
                                y_is_f16);
}

metal::ShaderLibraryOptions make_shader_options(const Gemma4MoeRunnerOptions& opts) {
    metal::ShaderLibraryOptions slo;
    slo.shader_dir = opts.shader_dir;
    slo.no_shader_cache = opts.no_shader_cache;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    if (slo.shader_dir.empty()) {
        slo.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        slo.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
    }
#endif
    return slo;
}

} // namespace

Gemma4MoeRunner::Gemma4MoeRunner(const ExpertStreamedModelPool& pool, const Gemma4Config& cfg,
                                 MemoryLedger* ledger, const Gemma4MoeRunnerOptions& opts)
    : cfg_(cfg)
    , pool_(&pool)
    , ledger_(ledger)
    , shader_runtime_(device_.handle(), make_shader_options(opts))
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , moe_kernels_(device_.handle(), shader_runtime_)
    , shared_event_(device_.handle())
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)) {
    deferred_miss_decode_ = opts.deferred_miss_decode;
    min_miss_free_tokens_ = opts.min_miss_free_tokens;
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

    layer_weights_views_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& src = layers_[l];
        auto& dst = layer_weights_views_[l];
        dst.layer_idx = l;
        dst.is_full_attention = true;
        dst.attn_norm = src.attn_norm;
        dst.post_attention_norm = src.post_attention_norm;
        dst.ffn_gate = src.ffn_gate;
        dst.ffn_up = src.ffn_up;
        dst.ffn_down = src.ffn_down;
        dst.ffn_norm = src.ffn_norm;
        dst.ffn_post_norm = src.post_ffw_norm;
        dst.layer_output_scale = src.layer_output_scale;
        dst.has_layer_output_scale = src.has_layer_output_scale;
        dst.attn_q = src.attn_q;
        dst.attn_k = src.attn_k;
        dst.attn_v = src.attn_v;
        dst.attn_output = src.attn_output;
        dst.attn_q_norm = src.attn_q_norm;
        dst.attn_k_norm = src.attn_k_norm;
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
    off_slot_table_ = cur;
    // Ping-pong: layer l+1 prepares its table while layer l's deferred MoE
    // encoder may still be reading the other one.
    cur = align256(cur + 2u * cfg_.n_experts * sizeof(metal::MoEExpertSlot));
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
    off_token_ids_ = cur; cur = align256(cur + M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device_.handle());
    std::memset(static_cast<std::uint8_t*>(scratch_.contents()) + off_zero_, 0,
                M * zero_cols * f16);
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
    prefill_runner_ = std::make_unique<Gemma4MoePrefillRunner>(*this);
}

PrefillStageResult Gemma4MoePrefillRunner::run_layer_stage(
    void* cmd_buf,
    const ActivationChunk& activation_chunk,
    const LayerWeightsView& layer_weights,
    ActivePrefixState& active_prefix_state) {
    return owner_.run_layer_stage_impl(cmd_buf, activation_chunk, layer_weights,
                                       active_prefix_state);
}

std::uint32_t Gemma4MoePrefillRunner::max_chunk_tokens() const {
    return owner_.max_chunk_tokens();
}

void Gemma4MoePrefillRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    owner_.set_max_chunk_tokens(chunk_tokens);
}

Gemma4MoeRunner::~Gemma4MoeRunner() {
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
    const std::size_t page_bytes = cfg_.uniform_page_stride_bytes(kv_type);
    const std::size_t pool_bytes = static_cast<std::size_t>(st.max_pages) * page_bytes;
    st.layer_state_index.resize(cfg_.n_layers);
    st.layer_is_full_attention.assign(cfg_.n_layers, true);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        st.layer_state_index[l] = st.attn_kv.size();
        ActivePrefixState::AttentionLayerKv kv;
        kv.layer_idx = l;
        kv.k_pages = metal::ZeroCopyBuffer(pool_bytes);
        kv.v_pages = metal::ZeroCopyBuffer(pool_bytes);
        st.attn_kv.push_back(std::move(kv));
    }
    return st;
}

void Gemma4MoeRunner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    const std::size_t row_off =
        off_hidden_ + static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    kernels_.encode_rmsnorm(cmd_buf, scratch_.native_buffer(), row_off, output_norm_.mtl_buffer,
                            output_norm_.offset, scratch_.native_buffer(), off_norm_, 1,
                            cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true);
    encode_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), off_norm_,
                  scratch_.native_buffer(), off_logits_, 1, true, false);
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels_.encode_barrier(cmd_buf);
        kernels_.encode_softcap(cmd_buf, scratch_.native_buffer(), off_logits_, cfg_.vocab_size,
                                cfg_.final_logit_softcapping, false);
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

    // 1. Pre-attention RMSNorm (Gemma sandwich: 1 + w).
    kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                            sb, off_norm_, M, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false,
                            true, true);

    // 2. Q/K/V projections (V = pre-norm K on global layers without attn_v).
    const std::uint32_t kv_count = M * n_kv * d_head;
    if (lw.has_attn_v) {
        const TensorSlice ws[3] = {lw.attn_q, lw.attn_k, lw.attn_v};
        const std::size_t ys[3] = {off_q_, off_k_, off_v_};
        encode_linear_multi(kernels_, cmd_buf, ws, ys, 3, sb, sb, off_norm_, M, true, true,
                            prefill_math);
    } else {
        const TensorSlice ws[2] = {lw.attn_q, lw.attn_k};
        const std::size_t ys[2] = {off_q_, off_k_};
        encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, M, true, true,
                            prefill_math);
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
    const std::uint32_t kv_len = act.start_pos + M;
    paged_attn_.append_kv_offset(cmd_buf, attn_cfg, sb, off_k_, sb, off_v_, kv.k_buf(), kv.v_buf(),
                                 state.page_table_buf.native_buffer(), act.start_pos, M);
    paged_attn_.forward_offset(cmd_buf, attn_cfg, sb, off_q_, kv.k_buf(), kv.v_buf(),
                               state.page_table_buf.native_buffer(), sb, off_attn_out_,
                               act.start_pos, M, kv_len, prefill_math);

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
    kernels_.encode_rmsnorm(cmd_buf, sb, off_hidden_, lw.ffn_norm.mtl_buffer, lw.ffn_norm.offset,
                            sb, off_norm_, tokens, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true,
                            false, true, true);
    {
        const TensorSlice ws[2] = {lw.ffn_gate, lw.ffn_up};
        const std::size_t ys[2] = {off_ffn_gate_, off_ffn_up_};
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
    ExpertCache& cache = pool_->expert_cache();
    auto* table = reinterpret_cast<metal::MoEExpertSlot*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + table_off);
    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
        if (const auto slot = cache.peek(expert_key(layer, e)); slot.has_value()) {
            table[e] = {0u, *slot};
        } else {
            table[e] = {kMoEInvalidPool, 0u};
        }
    }
}

bool Gemma4MoeRunner::all_experts_resident() const {
    const ExpertCache& cache = pool_->expert_cache();
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (!cache.contains(expert_key(l, e))) {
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

ExpertStreamer::Batch Gemma4MoeRunner::submit_expert_loads(std::uint32_t layer,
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
            throw std::runtime_error("Gemma4MoeRunner: expert extent not found");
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

Gemma4MoeRunner::ModeAPrefetch Gemma4MoeRunner::maybe_prefetch(std::uint32_t layer,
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

void Gemma4MoeRunner::run_chunk(std::uint32_t chunk_n, std::uint32_t start_pos,
                                ActivePrefixState& state, bool flush_tail,
                                bool prefill_math) {
    void* sb = scratch_.native_buffer();
    const bool mode_a = chunk_n >= kModeBMaxTokens;
    pipeline_warm_cb_ = !mode_a;
    pending_warm_cmd_ = nullptr;
    pending_warm_enc_ = nullptr;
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
                }
                self.kernels_.commit_and_wait(cmd);
            }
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
    }
    // A multi-token prefill chunk keeps the tiled GEMM/tiled attention path for
    // every M so its arithmetic does not depend on how the prompt was split
    // (#108). A single token is the decode path and keeps the GEMV kernels.
    ActivationChunk act{sb, off_hidden_, chunk_n, start_pos, cfg_.d_model,
                        prefill_math && chunk_n > 1u};
    cur_prefetch_ = mode_a ? maybe_prefetch(0, 0) : ModeAPrefetch{};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        void* pass_cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        act = prefill_runner_->run_layer_stage(pass_cmd, act, layer_weights_views_[l], state)
                  .updated_activations;
    }
    cur_prefetch_ = {};
    pipeline_warm_cb_ = false;
    if (flush_tail && pending_warm_cmd_ != nullptr) {
        void* cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(cmd));
        prof.dump("hidden", stage_tag(chunk_n, start_pos, cfg_.n_layers - 1u),
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                  chunk_n * cfg_.d_model, /*src_is_f16=*/true);
    }
    guard.active = false;
}

PrefillStageResult Gemma4MoeRunner::run_layer_stage_impl(void* cmd_buf,
                                                          const ActivationChunk& act,
                                                          const LayerWeightsView& layer_weights,
                                                          ActivePrefixState& state) {
    const std::uint32_t l = layer_weights.layer_idx;
    const std::uint32_t chunk_n = act.n_tokens;
    void* sb = scratch_.native_buffer();
    const std::size_t slot_off = off_slot_table_ +
        (static_cast<std::size_t>(l) & 1u) * cfg_.n_experts * sizeof(metal::MoEExpertSlot);
    const bool mode_a = chunk_n >= kModeBMaxTokens;
    ExpertCache& cache = pool_->expert_cache();
    const std::uint32_t slots_per_side = pool_->budget().staging_slots_per_side;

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
    auto build_slot_table_from_cache = [&]() {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (const auto slot = cache.peek(expert_key(l, e)); slot.has_value()) {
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
                          std::uint32_t ring_side, std::size_t slots_off = kNoTopkSlots) {
        moe_kernels_.encode_moe_forward(
            cmd, to_metal_quant(lw.expert_layout.gate_type),
            to_metal_quant(lw.expert_layout.down_type), metal::MoEActivation::GeGLU,
            pool_->expert_cache_buffer().native_buffer(), 0,
            pool_->staging_ring_buffer().native_buffer(),
            static_cast<std::size_t>(ring_side) * slots_per_side * pool_->slot_stride_bytes(), sb,
            slot_off, pool_->slot_stride_bytes(), lw.expert_layout.gate_offset,
            lw.expert_layout.up_offset, lw.expert_layout.down_offset,
            lw.has_down_scale ? pool_->dense_buffer().native_buffer() : nullptr,
            lw.has_down_scale ? lw.down_scale.offset : 0, sb,
            off_moe_in_ + static_cast<std::size_t>(token_begin) * cfg_.d_model * sizeof(std::uint16_t),
            sb, ids_off, sb, weights_off, sb, moe_out_off, sb, off_moe_scratch_, token_count,
            cfg_.n_experts, topk, cfg_.d_model, cfg_.expert_ff, true, true,
            slots_off == kNoTopkSlots ? nullptr : sb,
            slots_off == kNoTopkSlots ? 0 : slots_off);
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
    };

    ModeAPrefetch& cur_prefetch = cur_prefetch_;
    if (cur_prefetch.active && cur_prefetch.layer != l) {
        cur_prefetch = {};
    }

    // Decode (one token) keeps the router on the GPU; the full slot table is
    // indexed by expert id, so the host does not need the routed ids first.
    const bool gpu_router = !mode_a && chunk_n == 1;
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
        auto encode_attn_phase = [&](void* enc) {
            run_attn_phase(enc, lw, state, act);
            run_dense_branch(enc, lw, chunk_n, act.prefill_math);
            // Router input: rmsnorm(attn_out) * gate_inp_scale (weight_offset 0);
            // moe_in: pre_ffw_norm_2(attn_out) (hidden still holds attn_out).
            kernels_.encode_rmsnorm(enc, sb, off_hidden_, lw.router_scale.mtl_buffer,
                                    lw.router_scale.offset, sb, off_norm_, chunk_n, cfg_.d_model,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true, true);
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
            kernels_.encode_rmsnorm(enc, sb, off_hidden_, lw.pre_ffw_norm_2.mtl_buffer,
                                    lw.pre_ffw_norm_2.offset, sb, off_moe_in_, chunk_n,
                                    cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true,
                                    true);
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
        if (cmd_buf != nullptr && pending_warm_enc_ != nullptr) {
            void* enc = pending_warm_enc_;
            pending_warm_enc_ = nullptr;
            kernels_.encode_barrier(enc);
            encode_attn_phase(enc);
            kernels_.end_compute_encoder(enc);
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
                attn_gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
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
        prof.lap_gpu("moe.L" + std::to_string(l) + ".attn", attn_gpu_ms);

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

        if (mode_a) {
            if (cur_prefetch.active) {
                // I/O may still be in flight; the worker signals
                // cur_prefetch.event_value on completion (maybe_prefetch).
                std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                    if (const auto slot = cache.lookup(expert_key(l, e)); slot.has_value()) {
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
            // Mode B: cached-first wave splitting.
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
                // run routed experts + FFN finish in one command buffer and
                // one compute encoder with zero split-wave sync.
                // When pipelined inside run_chunk(), defer commit_and_wait so
                // layer l+1's attention+router encodes into the same command buffer.
                build_slot_table(by_expert);
                void* cmd1 = kernels_.new_command_buffer();
                void* enc1 = kernels_.begin_compute_encoder(cmd1);
                encode_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                           off_topk_weights_, off_moe_out_, 0,
                           gpu_router ? off_topk_slots_ : kNoTopkSlots);
                finish_ffn(enc1, lw, true, false);
                if (pipeline_warm_cb_) {
                    // Leave the encoder open: the next layer appends its
                    // attention after a same-encoder barrier.
                    pending_warm_cmd_ = cmd1;
                    pending_warm_enc_ = enc1;
                } else {
                    kernels_.end_compute_encoder(enc1);
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".warm",
                                 kernels_.commit_and_wait_gpu_ms(cmd1));
                    dump_hidden(layer_tag);
                    dump_ffn_out(layer_tag);
                }
            } else {
                // Wave 1 (immediate): cached routed experts (shared/dense branch
                // already ran alongside the attention phase above).
                void* cmd1 = kernels_.new_command_buffer();
                const bool decode_wave_split = chunk_n == 1 && !cached_list.empty();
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
                    void* enc1 = kernels_.begin_compute_encoder(cmd1);
                    encode_moe(enc1, lw, 0, 1, n_cached_wave, off_wave_ids_, off_wave_weights_,
                               off_moe_out_, 0);
                    kernels_.end_compute_encoder(enc1);
                }
                kernels_.commit_async(cmd1);

                // Stream misses in parallel with wave 1 above: admit into the
                // Expert Cache when possible, otherwise the staging ring.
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
                const std::uint64_t ev = shared_event_.next_value();
                auto batch = submit_expert_loads(l, items, 0);
                batch.set_on_complete([this, ev]() { shared_event_.signal(ev); });

                void* cmd2 = kernels_.new_command_buffer();
                shared_event_.encode_wait(cmd2, ev);
                if (chunk_n == 1) {
                    // Wave-1 reads the wave/slot-table buffers being rewritten
                    // below; it must be complete first (streaming above already
                    // overlapped its GPU execution).
                    kernels_.wait_completed(cmd1);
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
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    encode_moe(enc2, lw, 0, 1, n_miss_wave, off_wave_ids_, off_wave_weights_,
                               off_moe_out2_, 0);
                    finish_ffn(enc2, lw, decode_wave_split, true);
                    kernels_.end_compute_encoder(enc2);
                } else {
                    build_slot_table(by_expert);
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    encode_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                               off_topk_weights_, off_moe_out_, 0);
                    finish_ffn(enc2, lw, true, false);
                    kernels_.end_compute_encoder(enc2);
                }
                kernels_.commit_async(cmd2);
                prof.start();
                try {
                    batch.wait();
                } catch (...) {
                    if (cmd1 != nullptr) kernels_.wait_completed(cmd1);
                    kernels_.wait_completed(cmd2);
                    throw;
                }
                prof.lap("moe.io_wait");
                if (cmd1 != nullptr) {
                    kernels_.wait_completed(cmd1);
                }
                prof.lap_gpu("moe.L" + std::to_string(l) + ".miss",
                             kernels_.wait_completed_gpu_ms(cmd2));
                dump_hidden(layer_tag);
                dump_ffn_out(layer_tag);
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
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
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
        kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_hidden_, sb, off_hidden_,
                                     cfg_.d_model, std::sqrt(static_cast<float>(cfg_.d_model)),
                                     true);
        kernels_.end_compute_encoder(enc);
    }
    ActivationChunk act{sb, off_hidden_, 1, pos, cfg_.d_model};
    optimistic_layer_ = true;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(cmd, act, layer_weights_views_[l], state)
                  .updated_activations;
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
        run_chunk(1, pos, state, /*flush_tail=*/false, /*prefill_math=*/false);
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            if (pending_warm_enc_ != nullptr) {
                kernels_.end_compute_encoder(pending_warm_enc_);
                pending_warm_enc_ = nullptr;
            }
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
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
    const std::uint64_t misses_before = pool_->expert_cache().stats().misses;
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    run_chunk(1, pos, state, /*flush_tail=*/false, /*prefill_math=*/false);

    StageProfiler& prof = StageProfiler::instance();
    if (pending_warm_cmd_ != nullptr) {
        void* tail = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
        prof.dump("hidden", stage_tag(1u, pos, cfg_.n_layers - 1u),
                  static_cast<const std::uint8_t*>(scratch_.contents()) + off_hidden_,
                  cfg_.d_model, /*src_is_f16=*/true);
    }
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, 0);
    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    kernels_.encode_topk(enc, scratch_.native_buffer(), off_logits_,
                         scratch_.native_buffer(), off_topk_out_[slot], scratch_.native_buffer(),
                         off_topk_scratch_, cfg_.vocab_size, k, false);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_async(cmd);
    prof.lap_gpu("moe.lm_head", kernels_.wait_completed_gpu_ms(cmd));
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
    if (tokens.empty()) {
        return {};
    }
    if (tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Gemma4MoeRunner::prefill_warm: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    double restore_ms = 0.0;
    const bool restored = pool.try_restore_from_prefix_store(tokens, opts.branch_id, &restore_ms);

    auto& cache = pool.cache();
    const auto match = cache.lookup(tokens);
    const std::uint32_t cache_n = match.cache_n;
    auto plan = cache.begin_branch_write(tokens, match);
    if (plan.page_table.size() > state.max_pages) {
        cache.abort_branch_write(plan.pin_handle, {}, plan, opts.branch_id, std::nullopt);
        throw std::runtime_error("Gemma4MoeRunner::prefill_warm: page_table exceeds capacity");
    }
    auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
    for (std::size_t i = 0; i < plan.page_table.size(); ++i) pt[i] = plan.page_table[i];

    if (match.checkpoint != nullptr) {
        pool.restore_checkpoint(state, *match.checkpoint);
    }

    std::vector<PrefixCheckpointData> captured;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t periodic = cache.config().periodic_checkpoint_interval;
    std::uint32_t pos = cache_n;

    while (pos < total) {
        if (opts.should_abort && opts.should_abort()) {
            std::optional<PrefixCheckpointData> abort_cp;
            if (pos - cache_n >= cache.config().abort_checkpoint_min_new_tokens) {
                abort_cp = pool.capture_checkpoint(state, CheckpointKind::AbortBoundary, pos,
                                                   opts.branch_id);
            }
            cache.abort_branch_write(plan.pin_handle, tokens.subspan(0, pos), plan,
                                     opts.branch_id, std::move(abort_cp));
            state.current_seq_len = pos;
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return WarmPrefillResult{cache_n, pos - cache_n, ms, ms, restore_ms, restored, true,
                                     static_cast<std::uint32_t>(captured.size())};
        }
        std::uint32_t next_stop = std::min(total, pos + max_chunk_tokens_);
        if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
            next_stop = opts.system_prefix_len;
        }
        if (periodic > 0) {
            const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
            if (next_periodic > pos && next_periodic < next_stop) next_stop = next_periodic;
        }
        const std::uint32_t chunk_n = next_stop - pos;
        prefill(tokens.subspan(pos, chunk_n), state, pos);
        pos = next_stop;

        if (opts.system_prefix_len > 0 && pos == opts.system_prefix_len && pos > cache_n) {
            captured.push_back(pool.capture_checkpoint(state, CheckpointKind::SystemBoundary, pos,
                                                       opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(pool.capture_checkpoint(state, CheckpointKind::Periodic, pos,
                                                       opts.branch_id));
        }
    }

    if (opts.capture_turn_tip && total > cache_n) {
        captured.push_back(pool.capture_checkpoint(state, CheckpointKind::TurnTip, total,
                                                   opts.branch_id));
    }
    const std::uint32_t n_cp = static_cast<std::uint32_t>(captured.size());
    std::optional<PrefixCheckpointData> async_cp;
    if (!captured.empty() && captured.back().token_pos == total) {
        async_cp = captured.back();
    }
    std::vector<PrefixCheckpointData> extra_store_cps;
    for (const auto& cp : captured) {
        if (cp.token_pos > cache_n && cp.token_pos < total &&
            (cp.kind == CheckpointKind::SystemBoundary || cp.kind == CheckpointKind::Periodic)) {
            extra_store_cps.push_back(cp);
        }
    }
    cache.commit_branch_write(plan.pin_handle, tokens, plan, opts.branch_id, std::move(captured));
    state.current_seq_len = total;

    if (total > cache_n) {
        for (const auto& cp : extra_store_cps) {
            const std::size_t cp_pages =
                (static_cast<std::size_t>(cp.token_pos) + 255u) / 256u;
            pool.maybe_enqueue_async_write_behind(
                tokens.subspan(0, cp.token_pos),
                std::span<const std::uint32_t>(
                    plan.page_table.data(),
                    std::min(cp_pages, plan.page_table.size())),
                &cp,
                /*is_branch_tip=*/false,
                cp.token_pos - cache_n);
        }
        pool.maybe_enqueue_async_write_behind(tokens, plan.page_table,
                                              async_cp ? &*async_cp : nullptr,
                                              opts.capture_turn_tip, total - cache_n);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return WarmPrefillResult{cache_n, total - cache_n, ms, ms, restore_ms, restored, false, n_cp};
}

std::vector<float> Gemma4MoeRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                         Gemma4PrefixPool& pool,
                                                         ActivePrefixState& state,
                                                         const WarmPrefillOptions& opts,
                                                         WarmPrefillResult* out_result) {
    if (tokens.empty()) {
        throw std::invalid_argument("Gemma4MoeRunner::eval_logits_f32_warm: empty tokens");
    }
    const WarmPrefillResult res = prefill_warm(tokens, pool, state, opts);
    if (out_result != nullptr) *out_result = res;
    if (res.aborted) {
        return {};
    }

    std::uint32_t last_row = 0;
    if (res.prompt_n == 0) {
        const auto prev_tokens = tokens.subspan(0, tokens.size() - 1);
        auto m_prev = pool.cache().lookup(prev_tokens);
        if (m_prev.cache_n == 0 && !prev_tokens.empty()) {
            if (pool.try_restore_from_prefix_store(prev_tokens, opts.branch_id)) {
                m_prev = pool.cache().lookup(prev_tokens);
            }
        }
        if (m_prev.checkpoint != nullptr) {
            pool.restore_checkpoint(state, *m_prev.checkpoint);
        }
        const std::uint32_t rem_start = m_prev.cache_n;
        const std::uint32_t rem_n = static_cast<std::uint32_t>(tokens.size()) - rem_start;
        prefill(tokens.subspan(rem_start, rem_n), state, rem_start);
        const std::uint32_t chunk_rem = rem_n % max_chunk_tokens_;
        last_row = (chunk_rem == 0 ? max_chunk_tokens_ : chunk_rem) - 1u;
    } else {
        const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t periodic = pool.cache().config().periodic_checkpoint_interval;
        std::uint32_t pos = res.cache_n;
        std::uint32_t last_chunk_n = 1;
        while (pos < total) {
            std::uint32_t next_stop = std::min(total, pos + max_chunk_tokens_);
            if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
                next_stop = opts.system_prefix_len;
            }
            if (periodic > 0) {
                const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
                if (next_periodic > pos && next_periodic < next_stop) next_stop = next_periodic;
            }
            last_chunk_n = next_stop - pos;
            pos = next_stop;
        }
        last_row = last_chunk_n - 1u;
    }

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, last_row);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
    StageProfiler::instance().dump(
        "logits", "warm_pos" + std::to_string(tokens.size() - 1u),
        logits_ptr, cfg_.vocab_size, /*src_is_f16=*/false);
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

} // namespace m1infer::core
