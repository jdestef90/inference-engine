#include <m1infer/core/prefix_pool_utils.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/stage_profiler.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace m1infer::core {

namespace {

constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

TensorSlice require_tensor(const RamResidentModelPool& pool,
                           std::string_view name) {
    const auto* tv = pool.find_tensor(name);
    if (tv == nullptr) {
        throw std::runtime_error("Qwen35Runner: missing required tensor '" +
                                 std::string(name) + "'");
    }
    TensorSlice s;
    s.mtl_buffer = pool.buffer().native_buffer();
    s.offset = tv->buffer_offset;
    s.qtype = to_metal_quant(tv->descriptor.type, "Qwen35Runner");
    for (int i = 0; i < 4; ++i) {
        s.ne[i] = tv->descriptor.dims[i];
    }
    return s;
}

void encode_linear(metal::DenseKernels& kernels,
                   void* cmd_buf,
                   const TensorSlice& w,
                   const void* x_buf,
                   std::size_t x_offset,
                   void* y_buf,
                   std::size_t y_offset,
                   std::uint32_t M,
                   bool x_is_f16 = true,
                   bool y_is_f16 = true,
                   bool force_gemm = false) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_linear(cmd_buf, w.qtype,
                          w.mtl_buffer, w.offset,
                          x_buf, x_offset,
                          y_buf, y_offset,
                          M, N, K, x_is_f16, y_is_f16, force_gemm);
}

metal::ShaderLibraryOptions make_shader_options(const Qwen35RunnerOptions& opts) {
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

std::uint64_t ActivePrefixState::allocated_bytes() const {
    std::uint64_t total = page_table_buf.size();
    for (const auto& kv : attn_kv) {
        total += kv.k_pages.size() + kv.v_pages.size() + kv.indexer_k_pages.size();
    }
    for (const auto& ssm : ssm_states) {
        total += ssm.conv_bytes() + ssm.ssm_bytes();
    }
    return total;
}

void ActivePrefixState::reset() {
    current_seq_len = 0;
    for (auto& ssm : ssm_states) {
        ssm.zero();
    }
}

namespace {

template <typename Source>
Qwen35Config config_from_kv(const Source& src, const std::string& arch,
                            const std::function<std::optional<std::uint64_t>()>& vocab_of) {
    if (arch != "qwen35" && arch != "qwen35moe") {
        throw std::runtime_error("Qwen35Config: expected architecture 'qwen35'/'qwen35moe', got '" +
                                 arch + "'");
    }
    const std::string p = arch + ".";
    Qwen35Config cfg;
    cfg.architecture = arch;
    cfg.is_moe = arch == "qwen35moe";
    const std::uint32_t block_count = src.get_u32(p + "block_count");
    if (cfg.is_moe) {
        cfg.nextn_predict_layers =
            src.has_kv(p + "nextn_predict_layers") ? src.get_u32(p + "nextn_predict_layers") : 0;
        if (cfg.nextn_predict_layers > block_count) {
            throw std::runtime_error("Qwen35Config: nextn_predict_layers exceeds block_count");
        }
        cfg.n_layers = block_count - cfg.nextn_predict_layers;
        cfg.n_experts = src.get_u32(p + "expert_count");
        cfg.top_k_experts = src.get_u32(p + "expert_used_count");
        cfg.expert_ff = src.get_u32(p + "expert_feed_forward_length");
        cfg.shared_ff = src.get_u32(p + "expert_shared_feed_forward_length");
        cfg.d_ff = cfg.expert_ff;
    } else {
        cfg.n_layers = block_count;
        cfg.d_ff = src.get_u32(p + "feed_forward_length");
    }
    cfg.d_model = src.get_u32(p + "embedding_length");
    cfg.n_q_heads = src.get_u32(p + "attention.head_count");
    cfg.n_kv_heads = src.get_u32(p + "attention.head_count_kv");
    cfg.d_head = src.get_u32(p + "attention.key_length");
    cfg.full_attention_interval = src.get_u32(p + "full_attention_interval");
    cfg.rms_norm_eps = src.get_f32(p + "attention.layer_norm_rms_epsilon");
    cfg.rope_freq_base = src.get_f32(p + "rope.freq_base");
    cfg.rope_rot_dim = src.get_u32(p + "rope.dimension_count");
    cfg.ssm_conv_kernel = src.get_u32(p + "ssm.conv_kernel");
    cfg.ssm_state_size = src.get_u32(p + "ssm.state_size");
    cfg.ssm_group_count = src.get_u32(p + "ssm.group_count");
    cfg.ssm_time_step_rank = src.get_u32(p + "ssm.time_step_rank");
    cfg.context_length = src.get_u32(p + "context_length");

    if (const auto vocab = vocab_of()) {
        cfg.vocab_size = static_cast<std::uint32_t>(*vocab);
    }
    if (const auto* eos = src.find_kv("tokenizer.ggml.eos_token_id")) {
        if (std::holds_alternative<std::uint32_t>(eos->data)) {
            cfg.eos_token_id = static_cast<std::int32_t>(std::get<std::uint32_t>(eos->data));
        } else if (std::holds_alternative<std::int32_t>(eos->data)) {
            cfg.eos_token_id = std::get<std::int32_t>(eos->data);
        }
    }
    return cfg;
}

} // namespace

Qwen35Config Qwen35Config::from_gguf(const weights::GgufFile& gguf) {
    return config_from_kv(gguf, gguf.architecture(), [&gguf]() -> std::optional<std::uint64_t> {
        if (const auto* embd = gguf.find_tensor("token_embd.weight")) {
            return embd->dims[1];
        }
        return std::nullopt;
    });
}

Qwen35Config Qwen35Config::from_weight_pack(const weights::WeightPack& pack) {
    return config_from_kv(pack, pack.architecture(), [&pack]() -> std::optional<std::uint64_t> {
        if (const auto* embd = pack.find_dense_tensor("token_embd.weight")) {
            return embd->dims[1];
        }
        return std::nullopt;
    });
}

Qwen35PrefillRunner::Qwen35PrefillRunner(const Qwen35Config& cfg,
                                         metal::DenseKernels& kernels,
                                         metal::PagedAttention& paged_attn,
                                         metal::GatedDeltaNet& gdn,
                                         std::uint32_t max_chunk_tokens,
                                         MemoryLedger* ledger,
                                         const void* device)
    : cfg_(cfg)
    , kernels_(kernels)
    , paged_attn_(paged_attn)
    , gdn_(gdn)
    , ledger_(ledger)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, max_chunk_tokens)) {
    const std::size_t M = max_chunk_tokens_;
    const std::size_t f16 = sizeof(std::uint16_t);

    const auto ssm_cfg = cfg_.ssm_config();
    const std::size_t qkv_cols = std::max<std::size_t>(
        ssm_cfg.qkv_dim(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head * 2u);
    const std::size_t inner_cols = std::max<std::size_t>(
        ssm_cfg.inner_size(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head);
    const std::size_t kv_cols = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;

    std::size_t cur = 0;
    off_hidden_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);

    // Region A: Attention / SSM intermediates
    const std::size_t region_start = cur;
    off_qkv_ = cur;
    cur = align256(cur + M * qkv_cols * f16);
    off_q_ = cur;
    cur = align256(cur + M * inner_cols * f16);
    off_gate_ = cur;
    cur = align256(cur + M * inner_cols * f16);
    off_k_ = cur;
    cur = align256(cur + M * kv_cols * f16);
    off_v_ = cur;
    cur = align256(cur + M * kv_cols * f16);
    off_alpha_ = cur;
    cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_beta_ = cur;
    cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_attn_out_ = cur;
    cur = align256(cur + M * inner_cols * f16);

    // Region B: FFN intermediates (aliased over Region A: ffn_gate=off_qkv_, ffn_up=aliased right after)
    const std::size_t ffn_up_end = align256(region_start + M * cfg_.d_ff * f16);
    const std::size_t ffn_end = align256(ffn_up_end + M * cfg_.d_ff * f16);
    cur = std::max(cur, ffn_end);

    off_logits_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    off_topk_scratch_ = cur;
    cur = align256(cur + std::max<std::size_t>(
        metal::DenseKernels::topk_scratch_bytes(cfg_.vocab_size, 256), 256));
    const std::size_t topk_bytes = 256u * sizeof(metal::TopKCandidate);
    off_topk_out_[0] = cur;
    cur = align256(cur + topk_bytes);
    off_topk_out_[1] = cur;
    cur = align256(cur + topk_bytes);
    off_token_ids_ = cur;
    cur = align256(cur + M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device);
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
}

Qwen35PrefillRunner::~Qwen35PrefillRunner() {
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

void Qwen35PrefillRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    if (chunk_tokens == 0 || chunk_tokens > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen35PrefillRunner::set_max_chunk_tokens: must be in [1, allocated_max_chunk_tokens]");
    }
    max_chunk_tokens_ = chunk_tokens;
}

PrefillStageResult Qwen35PrefillRunner::run_layer_stage(void* cmd_buf,
                                                        const ActivationChunk& activation_chunk,
                                                        const LayerWeightsView& lw,
                                                        ActivePrefixState& active_prefix_state) {
    const std::uint32_t M = activation_chunk.n_tokens;
    const bool prefill_math = activation_chunk.prefill_math;
    void* sb = scratch_.native_buffer();
    void* x_buf = activation_chunk.mtl_buffer;
    const std::size_t x_off = activation_chunk.offset;

    // 1. Pre-attention / pre-SSM RMSNorm
    kernels_.encode_rmsnorm(cmd_buf,
                            x_buf, x_off,
                            lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                            sb, off_norm_,
                            M, cfg_.d_model, cfg_.rms_norm_eps,
                            /*weight_offset=*/0.0f,
                            /*x_is_f16=*/true, /*w_is_f16=*/false, /*out_is_f16=*/true);

    PrefillStageResult result;
    result.updated_activations = activation_chunk;

    if (!lw.is_full_attention) {
        // GatedDeltaNet SSM layer
        encode_linear(kernels_, cmd_buf, lw.attn_qkv, sb, off_norm_, sb, off_qkv_, M, true, true, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.attn_gate, sb, off_norm_, sb, off_gate_, M, true, true, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.ssm_alpha, sb, off_norm_, sb, off_alpha_, M, true, true, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.ssm_beta, sb, off_norm_, sb, off_beta_, M, true, true, prefill_math);

        const std::size_t ssm_idx = active_prefix_state.layer_state_index[lw.layer_idx];
        auto& ssm_state = active_prefix_state.ssm_states[ssm_idx];
        // Ensure WY scratch exists for multi-token SSM prefill chunks.
        // Sized for chunk M and this model's SSM shape; allocated once and
        // tracked in MemoryLedger (Scratch) like other activation scratch.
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
        gdn_.forward_offset(cmd_buf, cfg_.ssm_config(),
                            sb, off_qkv_,
                            sb, off_alpha_,
                            sb, off_beta_,
                            sb, off_gate_,
                            lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset,
                            lw.ssm_a.mtl_buffer, lw.ssm_a.offset,
                            lw.ssm_dt_bias.mtl_buffer, lw.ssm_dt_bias.offset,
                            lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset,
                            ssm_state,
                            sb, off_attn_out_,
                            M,
                            wy_scratch_.native_buffer(), 0, wy_scratch_.size());

        encode_linear(kernels_, cmd_buf, lw.ssm_out, sb, off_attn_out_, sb, off_norm_, M, true, true, prefill_math);
    } else {
        // Full-attention layer (Q+gate interleaved, QK norm, partial NeoX RoPE, PagedAttention, sigmoid gate)
        encode_linear(kernels_, cmd_buf, lw.attn_q, sb, off_norm_, sb, off_qkv_, M, true, true, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.attn_k, sb, off_norm_, sb, off_k_, M, true, true, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.attn_v, sb, off_norm_, sb, off_v_, M, true, true, prefill_math);

        kernels_.encode_deinterleave_q_gate(cmd_buf,
                                            sb, off_qkv_,
                                            sb, off_q_,
                                            sb, off_gate_,
                                            M, cfg_.n_q_heads, cfg_.d_head, true);

        // Per-head Q and K RMSNorm
        kernels_.encode_rmsnorm(cmd_buf,
                                sb, off_q_,
                                lw.attn_q_norm.mtl_buffer, lw.attn_q_norm.offset,
                                sb, off_q_,
                                M * cfg_.n_q_heads, cfg_.d_head, cfg_.rms_norm_eps,
                                0.0f, true, false, true);
        kernels_.encode_rmsnorm(cmd_buf,
                                sb, off_k_,
                                lw.attn_k_norm.mtl_buffer, lw.attn_k_norm.offset,
                                sb, off_k_,
                                M * cfg_.n_kv_heads, cfg_.d_head, cfg_.rms_norm_eps,
                                0.0f, true, false, true);

        // Partial NeoX RoPE
        kernels_.encode_rope(cmd_buf,
                             sb, off_q_, sb, off_q_,
                             nullptr, 0,
                             M, cfg_.n_q_heads, cfg_.d_head, cfg_.rope_rot_dim,
                             activation_chunk.start_pos, cfg_.rope_freq_base, 1.0f,
                             /*is_neox=*/true, /*io_is_f16=*/true);
        kernels_.encode_rope(cmd_buf,
                             sb, off_k_, sb, off_k_,
                             nullptr, 0,
                             M, cfg_.n_kv_heads, cfg_.d_head, cfg_.rope_rot_dim,
                             activation_chunk.start_pos, cfg_.rope_freq_base, 1.0f,
                             /*is_neox=*/true, /*io_is_f16=*/true);

        const std::size_t kv_idx = active_prefix_state.layer_state_index[lw.layer_idx];
        auto& kv = active_prefix_state.attn_kv[kv_idx];
        const std::uint32_t kv_len = activation_chunk.start_pos + M;

        paged_attn_.append_kv_offset(cmd_buf, active_prefix_state.attn_cfg,
                                     sb, off_k_,
                                     sb, off_v_,
                                     kv.k_buf(),
                                     kv.v_buf(),
                                     active_prefix_state.page_table_buf.native_buffer(),
                                     activation_chunk.start_pos, M);

        paged_attn_.forward_offset(cmd_buf, active_prefix_state.attn_cfg,
                                   sb, off_q_,
                                   kv.k_buf(),
                                   kv.v_buf(),
                                   active_prefix_state.page_table_buf.native_buffer(),
                                   sb, off_attn_out_,
                                   activation_chunk.start_pos, M, kv_len, prefill_math);

        kernels_.encode_sigmoid_mul(cmd_buf,
                                    sb, off_attn_out_,
                                    sb, off_gate_,
                                    sb, off_attn_out_,
                                    M * cfg_.n_q_heads * cfg_.d_head, true);

        encode_linear(kernels_, cmd_buf, lw.attn_output, sb, off_attn_out_, sb, off_norm_, M, true, true, prefill_math);

        const std::uint32_t p0 = activation_chunk.start_pos / active_prefix_state.page_tokens;
        const std::uint32_t p1 = (kv_len - 1u) / active_prefix_state.page_tokens;
        for (std::uint32_t p = p0; p <= p1; ++p) {
            result.written_kv_pages.push_back(p);
        }
    }

    // 2. Residual add: x = x + attn_or_ssm_proj
    kernels_.encode_residual_add(cmd_buf,
                                 x_buf, x_off,
                                 sb, off_norm_,
                                 x_buf, x_off,
                                 M * cfg_.d_model, 1.0f, true);

    // 3. Post-attention RMSNorm -> SwiGLU FFN (aliased over off_qkv_)
    kernels_.encode_rmsnorm(cmd_buf,
                            x_buf, x_off,
                            lw.post_attention_norm.mtl_buffer, lw.post_attention_norm.offset,
                            sb, off_norm_,
                            M, cfg_.d_model, cfg_.rms_norm_eps,
                            0.0f, true, false, true);

    const std::size_t off_ffn_gate = off_qkv_;
    const std::size_t off_ffn_up = align256(off_ffn_gate + static_cast<std::size_t>(M) * cfg_.d_ff * sizeof(std::uint16_t));

    encode_linear(kernels_, cmd_buf, lw.ffn_gate, sb, off_norm_, sb, off_ffn_gate, M, true, true, prefill_math);
    encode_linear(kernels_, cmd_buf, lw.ffn_up, sb, off_norm_, sb, off_ffn_up, M, true, true, prefill_math);
    kernels_.encode_swiglu(cmd_buf,
                           sb, off_ffn_gate,
                           sb, off_ffn_up,
                           sb, off_ffn_gate,
                           M * cfg_.d_ff, true);
    encode_linear(kernels_, cmd_buf, lw.ffn_down, sb, off_ffn_gate, sb, off_norm_, M, true, true, prefill_math);

    // 4. Residual add: x = x + ffn_down
    kernels_.encode_residual_add(cmd_buf,
                                 x_buf, x_off,
                                 sb, off_norm_,
                                 x_buf, x_off,
                                 M * cfg_.d_model, 1.0f, true);

    return result;
}

Qwen35Runner::Qwen35Runner(const weights::GgufFile& gguf,
                           const RamResidentModelPool& pool,
                           const Qwen35RunnerOptions& opts,
                           MemoryLedger* ledger)
    : Qwen35Runner(Qwen35Config::from_gguf(gguf), pool, opts, ledger) {}

Qwen35Runner::Qwen35Runner(const weights::WeightPack& pack,
                           const RamResidentModelPool& pool,
                           const Qwen35RunnerOptions& opts,
                           MemoryLedger* ledger)
    : Qwen35Runner(Qwen35Config::from_weight_pack(pack), pool, opts, ledger) {}

Qwen35Runner::Qwen35Runner(const Qwen35Config& cfg,
                           const RamResidentModelPool& pool,
                           const Qwen35RunnerOptions& opts,
                           MemoryLedger* ledger)
    : cfg_(cfg)
    , shader_runtime_(device_.handle(), make_shader_options(opts))
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , gdn_(device_.handle(), shader_runtime_) {
    token_embd_ = require_tensor(pool, "token_embd.weight");
    output_norm_ = require_tensor(pool, "output_norm.weight");
    if (pool.find_tensor("output.weight") != nullptr) {
        output_weight_ = require_tensor(pool, "output.weight");
    } else {
        output_weight_ = token_embd_; // Tied LM head
    }

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        lw.is_full_attention = cfg_.is_full_attention(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(pool, p + "post_attention_norm.weight");
        lw.ffn_gate = require_tensor(pool, p + "ffn_gate.weight");
        lw.ffn_up = require_tensor(pool, p + "ffn_up.weight");
        lw.ffn_down = require_tensor(pool, p + "ffn_down.weight");

        if (!lw.is_full_attention) {
            lw.attn_qkv = require_tensor(pool, p + "attn_qkv.weight");
            lw.attn_gate = require_tensor(pool, p + "attn_gate.weight");
            lw.ssm_a = require_tensor(pool, p + "ssm_a");
            lw.ssm_dt_bias = require_tensor(pool, p + "ssm_dt.bias");
            lw.ssm_alpha = require_tensor(pool, p + "ssm_alpha.weight");
            lw.ssm_beta = require_tensor(pool, p + "ssm_beta.weight");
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
    }

    prefill_runner_ = std::make_unique<Qwen35PrefillRunner>(
        cfg_, kernels_, paged_attn_, gdn_, opts.max_chunk_tokens, ledger, device_.handle());
}

Qwen35Runner::~Qwen35Runner() {
    for (int i = 0; i < 2; ++i) {
        if (pending_decode_cmd_[i] != nullptr) {
            kernels_.release_command_buffer(pending_decode_cmd_[i]);
            pending_decode_cmd_[i] = nullptr;
        }
    }
}

ActivePrefixState Qwen35Runner::create_prefix_state(std::uint32_t max_seq_len,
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

void Qwen35Runner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    void* sb = prefill_runner_->hidden_buffer();
    const std::size_t row_off = prefill_runner_->hidden_offset() +
        static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);

    kernels_.encode_rmsnorm(cmd_buf,
                            sb, row_off,
                            output_norm_.mtl_buffer, output_norm_.offset,
                            sb, prefill_runner_->norm_offset(),
                            /*rows=*/1, cfg_.d_model, cfg_.rms_norm_eps,
                            0.0f, /*x_is_f16=*/true, /*w_is_f16=*/false, /*out_is_f16=*/true);

    encode_linear(kernels_, cmd_buf, output_weight_,
                  sb, prefill_runner_->norm_offset(),
                  sb, prefill_runner_->logits_offset(),
                  /*M=*/1, /*x_is_f16=*/true, /*y_is_f16=*/false);
}

PrefillStats Qwen35Runner::prefill(std::span<const std::int32_t> tokens,
                                   ActivePrefixState& state,
                                   std::uint32_t start_pos,
                                   bool prefill_math) {
    if (tokens.empty()) {
        return {};
    }
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Qwen35Runner::prefill: sequence exceeds ActivePrefixState capacity");
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    StageProfiler& prof = StageProfiler::instance();
    prof.start();

    while (offset < total) {
        const std::uint32_t chunk_n = std::min(prefill_runner_->max_chunk_tokens(), total - offset);
        auto* ids = static_cast<std::uint32_t*>(prefill_runner_->token_ids_ptr());
        for (std::uint32_t i = 0; i < chunk_n; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }

        void* cmd = kernels_.new_command_buffer();
        void* enc = kernels_.begin_compute_encoder(cmd);
        kernels_.encode_embed_lookup(enc, token_embd_.qtype,
                                     token_embd_.mtl_buffer, token_embd_.offset,
                                     prefill_runner_->token_ids_buffer(),
                                     prefill_runner_->token_ids_offset(),
                                     prefill_runner_->hidden_buffer(),
                                     prefill_runner_->hidden_offset(),
                                     chunk_n, cfg_.d_model, /*out_is_f16=*/true);

        ActivationChunk act{
            prefill_runner_->hidden_buffer(),
            prefill_runner_->hidden_offset(),
            chunk_n,
            start_pos + offset,
            cfg_.d_model,
            prefill_math,
        };
        if (prof.enabled()) {
            // Attribute GPU completion time per stage: end the encoder and
            // wait before each lap so the next stage starts clean.
            kernels_.end_compute_encoder(enc);
            kernels_.commit_and_wait(cmd);
            prof.lap("prefill.embed");
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        }
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state).updated_activations;
            if (prof.diagnosing()) {
                kernels_.end_compute_encoder(enc);
                const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                prof.lap_gpu("prefill.L" + std::to_string(l) +
                                 (layers_[l].is_full_attention ? ".attn" : ".gdn"),
                             gpu_ms);
                prof.dump("hidden", stage_tag(chunk_n, start_pos + offset, l),
                          static_cast<const std::uint8_t*>(act.mtl_buffer) + act.offset,
                          chunk_n * cfg_.d_model, /*src_is_f16=*/true);
                cmd = kernels_.new_command_buffer();
                enc = kernels_.begin_compute_encoder(cmd);
            }
        }
        kernels_.end_compute_encoder(enc);
        kernels_.commit_and_wait(cmd);
        offset += chunk_n;
    }

    state.current_seq_len = start_pos + total;
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return PrefillStats{total, ms};
}

std::span<const metal::TopKCandidate> Qwen35Runner::decode_step(std::int32_t token_id,
                                                                std::uint32_t pos,
                                                                ActivePrefixState& state,
                                                                std::uint32_t top_k) {
    if (pos >= state.max_seq_len()) {
        throw std::runtime_error("Qwen35Runner::decode_step: position exceeds ActivePrefixState capacity");
    }
    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    const std::uint32_t slot = decode_slot_ & 1u;
    const std::uint32_t next_slot = slot ^ 1u;
    decode_slot_ = next_slot;

    auto* ids = static_cast<std::uint32_t*>(prefill_runner_->token_ids_ptr());
    ids[0] = static_cast<std::uint32_t>(token_id);

    StageProfiler& prof = StageProfiler::instance();
    prof.start();

    void* cmd = pending_decode_cmd_[slot];
    if (cmd == nullptr) {
        cmd = kernels_.new_command_buffer();
    } else {
        pending_decode_cmd_[slot] = nullptr;
    }
    void* enc = kernels_.begin_compute_encoder(cmd);
    kernels_.encode_embed_lookup(enc, token_embd_.qtype,
                                 token_embd_.mtl_buffer, token_embd_.offset,
                                 prefill_runner_->token_ids_buffer(),
                                 prefill_runner_->token_ids_offset(),
                                 prefill_runner_->hidden_buffer(),
                                 prefill_runner_->hidden_offset(),
                                 1u, cfg_.d_model, /*out_is_f16=*/true);

    ActivationChunk act{
        prefill_runner_->hidden_buffer(),
        prefill_runner_->hidden_offset(),
        1u,
        pos,
        cfg_.d_model,
    };
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state).updated_activations;
        if (prof.diagnosing()) {
            kernels_.end_compute_encoder(enc);
            const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
            prof.lap_gpu("decode.L" + std::to_string(l) +
                             (layers_[l].is_full_attention ? ".attn" : ".gdn"),
                         gpu_ms);
            prof.dump("hidden", stage_tag(1u, pos, l),
                      static_cast<const std::uint8_t*>(act.mtl_buffer) + act.offset,
                      cfg_.d_model, /*src_is_f16=*/true);
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        }
    }

    run_lm_head(enc, 0u);
    const std::uint32_t k = std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    kernels_.encode_topk(enc,
                         prefill_runner_->logits_buffer(), prefill_runner_->logits_offset(),
                         prefill_runner_->topk_out_buffer(slot), prefill_runner_->topk_out_offset(slot),
                         prefill_runner_->topk_scratch_buffer(), prefill_runner_->topk_scratch_offset(),
                         cfg_.vocab_size, k, /*logits_are_f16=*/false);

    kernels_.end_compute_encoder(enc);
    kernels_.commit_async(cmd);
    if (pending_decode_cmd_[next_slot] == nullptr) {
        pending_decode_cmd_[next_slot] = kernels_.new_command_buffer();
    }
    kernels_.wait_completed(cmd);
    prof.lap("decode.lm_head");
    state.current_seq_len = pos + 1u;

    const auto* ptr = prefill_runner_->topk_out_ptr(slot);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::vector<float> Qwen35Runner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                 ActivePrefixState& state,
                                                 std::uint32_t start_pos) {
    if (tokens.empty()) {
        throw std::invalid_argument("Qwen35Runner::eval_logits_f32: empty tokens");
    }
    prefill(tokens, state, start_pos);

    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t rem = total % prefill_runner_->max_chunk_tokens();
    const std::uint32_t last_row = (rem == 0 ? prefill_runner_->max_chunk_tokens() : rem) - 1u;

    void* cmd = kernels_.new_command_buffer();
    run_lm_head(cmd, last_row);
    kernels_.commit_and_wait(cmd);

    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(
            prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() +
        prefill_runner_->logits_offset());
    StageProfiler::instance().dump(
        "logits", "cold_pos" + std::to_string(start_pos + total - 1u),
        logits_ptr, cfg_.vocab_size, /*src_is_f16=*/false);
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

Qwen35PrefixPool::Qwen35PrefixPool(const Qwen35Config& cfg,
                                   MemoryLedger& ledger,
                                   std::uint32_t max_pool_pages,
                                   std::uint64_t max_ram_bytes,
                                   metal::KvQuantType kv_type,
                                   PrefixSpillCallback spill_cb)
    : cfg_(cfg)
    , ledger_(&ledger)
    , max_pool_pages_(std::max<std::uint32_t>(1, max_pool_pages))
    , kv_type_(kv_type)
    , attn_cfg_(cfg.attn_config(kv_type))
    , page_bytes_per_layer_(metal::PagedAttention::kv_page_bytes(attn_cfg_))
    , user_spill_cb_(std::move(spill_cb)) {
    const std::size_t page_bytes = page_bytes_per_layer_;
    const std::size_t pool_bytes_per_kv = static_cast<std::size_t>(max_pool_pages_) * page_bytes;
    const auto ssm_cfg = cfg_.ssm_config();
    const std::size_t ssm_cp_bytes =
        static_cast<std::size_t>(ssm_cfg.conv_history_len()) * ssm_cfg.qkv_dim() * sizeof(float) +
        static_cast<std::size_t>(ssm_cfg.n_v_heads) * ssm_cfg.d_head * ssm_cfg.d_head * sizeof(float);

    std::uint32_t n_attn = 0;
    PrefixCacheConfig cache_cfg;
    cache_cfg.page_tokens = attn_cfg_.page_tokens;
    cache_cfg.max_physical_pages = max_pool_pages_;
    cache_cfg.ledger = ledger_;
    cache_cfg.spill_callback = [this](const PrefixSpillRecord& rec) {
        if (prefix_store_ != nullptr &&
            rec.tokens.size() >= prefix_store_->config().min_sync_flush_tokens &&
            (!cache_->has_opaque_state() || rec.has_checkpoint)) {
            prefix_store_->flush_sync(
                prefix_store_scope(),
                rec.tokens,
                rec.physical_page_ids,
                kv_pool_view(),
                rec.has_checkpoint ? &rec.checkpoint : nullptr,
                rec.is_branch_tip);
        }
        if (user_spill_cb_) {
            user_spill_cb_(rec);
        }
    };

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_full_attention(l)) {
            ++n_attn;
            cache_cfg.layers.push_back({l, LayerStateKind::PagedGlobalKV, 2ULL * page_bytes, 0, 0});
        } else {
            cache_cfg.layers.push_back({l, LayerStateKind::OpaqueCheckpointState, 0, 0, ssm_cp_bytes});
        }
    }

    const std::uint64_t total_kv_bytes = static_cast<std::uint64_t>(n_attn) * 2ULL * pool_bytes_per_kv;
    reserved_bytes_ = ledger_->reserve(total_kv_bytes, LedgerCategory::PrefixState);
    if (reserved_bytes_ > 0) {
        reserved_chunks_.push_back(reserved_bytes_);
    }

    try {
        k_pools_.reserve(n_attn);
        v_pools_.reserve(n_attn);
        for (std::uint32_t i = 0; i < n_attn; ++i) {
            k_pools_.emplace_back(pool_bytes_per_kv);
            v_pools_.emplace_back(pool_bytes_per_kv);
        }
    } catch (...) {
        k_pools_.clear();
        v_pools_.clear();
        release_kv_pool_ledger(ledger_, reserved_bytes_, reserved_chunks_);
        throw;
    }

    cache_cfg.max_ram_bytes = max_ram_bytes > 0
        ? max_ram_bytes
        : (total_kv_bytes + 512ULL * 1024ULL * 1024ULL);

    const std::size_t row_bytes = (kv_type_ == metal::KvQuantType::Q8_0)
        ? (static_cast<std::size_t>(attn_cfg_.d_head) / 32u) * 34u
        : static_cast<std::size_t>(attn_cfg_.d_head) * sizeof(std::uint16_t);
    const std::size_t head_stride = static_cast<std::size_t>(attn_cfg_.page_tokens) * row_bytes;

    cache_cfg.cow_page_copy = [this, page_bytes, row_bytes, head_stride](
                                  std::uint32_t src_pid, std::uint32_t dst_pid, std::uint32_t valid_tokens) {
        if (src_pid >= max_pool_pages_ || dst_pid >= max_pool_pages_) {
            throw std::out_of_range("Qwen35PrefixPool: physical page ID exceeds pool capacity");
        }
        const std::size_t copy_bytes = static_cast<std::size_t>(valid_tokens) * row_bytes;
        for (std::size_t i = 0; i < k_pools_.size(); ++i) {
            auto* k_base = static_cast<std::uint8_t*>(k_pools_[i].contents());
            auto* v_base = static_cast<std::uint8_t*>(v_pools_[i].contents());
            for (std::uint32_t h = 0; h < attn_cfg_.n_kv_heads; ++h) {
                const std::size_t src_off = static_cast<std::size_t>(src_pid) * page_bytes + h * head_stride;
                const std::size_t dst_off = static_cast<std::size_t>(dst_pid) * page_bytes + h * head_stride;
                std::memcpy(k_base + dst_off, k_base + src_off, copy_bytes);
                std::memcpy(v_base + dst_off, v_base + src_off, copy_bytes);
            }
        }
    };

    cache_ = std::make_unique<PrefixCache>(std::move(cache_cfg));
}

Qwen35PrefixPool::~Qwen35PrefixPool() {
    release();
}

bool Qwen35PrefixPool::grow(std::uint32_t new_max_pool_pages) {
    if (!cache_) return false;
    return grow_kv_pool_buffers(
        KvPoolGrowState{k_pools_, v_pools_, page_bytes_per_layer_, max_pool_pages_,
                        ledger_, reserved_bytes_, reserved_chunks_, *cache_},
        new_max_pool_pages);
}

void Qwen35PrefixPool::release() {
    if (prefix_store_ != nullptr && cache_) {
        flush_to_prefix_store();
        prefix_store_ = nullptr;
    }
    if (cache_) {
        cache_->clear();
    }
    k_pools_.clear();
    v_pools_.clear();
    release_kv_pool_ledger(ledger_, reserved_bytes_, reserved_chunks_);
}

ActivePrefixState Qwen35PrefixPool::create_active_state(std::uint32_t max_seq_len) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = attn_cfg_.page_tokens;
    st.kv_type = kv_type_;
    st.attn_cfg = attn_cfg_;
    st.max_pages = std::max<std::uint32_t>(1, (max_seq_len + st.page_tokens - 1u) / st.page_tokens);
    st.page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));

    const auto ssm_cfg = cfg_.ssm_config();
    st.layer_state_index.resize(cfg_.n_layers);
    st.layer_is_full_attention.resize(cfg_.n_layers);

    std::size_t attn_i = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const bool is_fa = cfg_.is_full_attention(l);
        st.layer_is_full_attention[l] = is_fa;
        if (is_fa) {
            st.layer_state_index[l] = st.attn_kv.size();
            ActivePrefixState::AttentionLayerKv kv;
            kv.layer_idx = l;
            kv.k_pages_mtl = k_pools_[attn_i].native_buffer();
            kv.v_pages_mtl = v_pools_[attn_i].native_buffer();
            ++attn_i;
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

PrefixCheckpointData Qwen35PrefixPool::capture_checkpoint(const ActivePrefixState& state,
                                                          CheckpointKind kind,
                                                          std::uint32_t token_pos,
                                                          std::uint64_t branch_id) const {
    PrefixCheckpointData cp;
    cp.kind = kind;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;
    cp.layer_blobs.resize(state.ssm_states.size());
    std::uint64_t total_bytes = 0;
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& ssm = state.ssm_states[i];
        const std::size_t cb = ssm.conv_bytes();
        const std::size_t sb = ssm.ssm_bytes();
        cp.layer_blobs[i].resize(cb + sb);
        std::memcpy(cp.layer_blobs[i].data(), ssm.conv_ptr(), cb);
        std::memcpy(cp.layer_blobs[i].data() + cb, ssm.ssm_ptr(), sb);
        total_bytes += cb + sb;
    }
    cp.accounted_bytes = total_bytes;
    return cp;
}

void Qwen35PrefixPool::restore_checkpoint(ActivePrefixState& state,
                                          const PrefixCheckpointData& cp) const {
    if (cp.layer_blobs.size() != state.ssm_states.size()) {
        throw std::runtime_error("Qwen35PrefixPool::restore_checkpoint: SSM layer count mismatch");
    }
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        auto& ssm = state.ssm_states[i];
        const std::size_t cb = ssm.conv_bytes();
        const std::size_t sb = ssm.ssm_bytes();
        if (cp.layer_blobs[i].size() != cb + sb) {
            throw std::runtime_error("Qwen35PrefixPool::restore_checkpoint: SSM state size mismatch");
        }
        std::memcpy(ssm.conv_ptr(), cp.layer_blobs[i].data(), cb);
        std::memcpy(ssm.ssm_ptr(), cp.layer_blobs[i].data() + cb, sb);
    }
}

void Qwen35PrefixPool::attach_prefix_store(PrefixStore* store,
                                             std::uint64_t model_file_fingerprint) {
    prefix_store_ = store;
    model_file_fingerprint_ = model_file_fingerprint;
}

PrefixStoreScope Qwen35PrefixPool::prefix_store_scope() const {
    PrefixStoreScope scope;
    scope.model_file_fingerprint = model_file_fingerprint_;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = (kv_type_ == metal::KvQuantType::F16)
        ? PrefixKvQuant::F16
        : PrefixKvQuant::Q8_0;
    scope.page_tokens = attn_cfg_.page_tokens;
    scope.num_kv_layers = static_cast<std::uint32_t>(k_pools_.size());
    scope.num_opaque_layers = static_cast<std::uint32_t>(cfg_.n_layers - k_pools_.size());
    scope.kv_page_bytes_per_layer = page_bytes_per_layer_;
    return scope;
}

KvPoolView Qwen35PrefixPool::kv_pool_view() const {
    KvPoolView view;
    view.page_bytes_per_layer = page_bytes_per_layer_;
    view.k_pools.reserve(k_pools_.size());
    view.v_pools.reserve(v_pools_.size());
    for (std::size_t i = 0; i < k_pools_.size(); ++i) {
        view.k_pools.push_back(k_pools_[i].contents());
        view.v_pools.push_back(v_pools_[i].contents());
    }
    return view;
}

std::size_t Qwen35PrefixPool::flush_to_prefix_store() {
    if (prefix_store_ == nullptr || !cache_) {
        return 0;
    }
    prefix_store_->drain_async_writes();
    const auto scope = prefix_store_scope();
    const auto view = kv_pool_view();
    const auto recs = cache_->snapshot_flushable_prefixes(
        prefix_store_->config().min_sync_flush_tokens);
    std::size_t flushed = 0;
    for (const auto& rec : recs) {
        if (cache_->has_opaque_state() && !rec.has_checkpoint) {
            continue;
        }
        const auto meta = prefix_store_->flush_sync(
            scope,
            rec.tokens,
            rec.physical_page_ids,
            view,
            rec.has_checkpoint ? &rec.checkpoint : nullptr,
            rec.is_branch_tip);
        if (meta.has_value()) {
            ++flushed;
        }
    }
    return flushed;
}

bool Qwen35PrefixPool::try_restore_from_prefix_store(std::span<const std::int32_t> tokens,
                                                     std::uint64_t branch_id,
                                                     double* out_restore_ms) {
    if (prefix_store_ == nullptr || !cache_ || tokens.empty()) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto scope = prefix_store_scope();
    const auto matches = prefix_store_->find_best_matches(scope, tokens);
    if (matches.empty()) {
        return false;
    }

    const auto ram_match = cache_->lookup(tokens);
    if (ram_match.cache_n >= matches.front().token_count) {
        return false;
    }

    const auto view = kv_pool_view();
    for (const auto& m : matches) {
        if (ram_match.cache_n >= m.token_count) {
            break;
        }
        prefix_store_->pin_segment(m.segment_id);
        // Reuse the pages already resident for this prefix so the restore only
        // reads the missing tail from NVMe instead of the whole segment.
        auto plan = cache_->begin_branch_write(tokens.subspan(0, m.token_count), ram_match);
        const std::uint32_t skip_pages =
            ram_match.cache_n / cache_->config().page_tokens;
        auto rr = prefix_store_->restore_segment(m.segment_id, plan.page_table, view, skip_pages);
        prefix_store_->unpin_segment(m.segment_id);

        if (!rr.ok) {
            cache_->abort_branch_write(plan.pin_handle, {}, plan, branch_id, std::nullopt);
            if (rr.corrupted) {
                continue;
            }
            return false;
        }

        std::vector<PrefixCheckpointData> cps;
        if (rr.checkpoint.has_value()) {
            rr.checkpoint->branch_id = branch_id;
            cps.push_back(std::move(*rr.checkpoint));
        }
        cache_->commit_branch_write(plan.pin_handle, rr.tokens, plan, branch_id, std::move(cps));
        if (out_restore_ms != nullptr) {
            const auto t1 = std::chrono::steady_clock::now();
            *out_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
    return false;
}

void Qwen35PrefixPool::maybe_enqueue_async_write_behind(
    std::span<const std::int32_t> tokens,
    std::span<const std::uint32_t> page_table,
    const PrefixCheckpointData* checkpoint,
    bool is_branch_tip,
    std::uint32_t newly_evaluated_tokens) {
    if (prefix_store_ == nullptr ||
        newly_evaluated_tokens < prefix_store_->config().min_async_write_tokens ||
        tokens.size() < prefix_store_->config().min_async_write_tokens) {
        return;
    }
    if (cache_->has_opaque_state() && checkpoint == nullptr) {
        return;
    }
    const std::uint64_t payload_bytes = estimated_async_payload_bytes(
        k_pools_.size(), page_table.size(), page_bytes_per_layer_, checkpoint,
        tokens.size());
    if (!prefix_store_->async_write_fits(payload_bytes)) {
        return;
    }

    OwnedPrefixPayload payload;
    payload.scope = prefix_store_scope();
    payload.tokens.assign(tokens.begin(), tokens.end());
    payload.is_branch_tip = is_branch_tip;

    const std::size_t n_layers = k_pools_.size();
    const std::size_t n_pages = page_table.size();
    payload.k_pages.resize(n_layers);
    payload.v_pages.resize(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        payload.k_pages[l].resize(n_pages * page_bytes_per_layer_);
        payload.v_pages[l].resize(n_pages * page_bytes_per_layer_);
        const auto* k_base = static_cast<const std::uint8_t*>(k_pools_[l].contents());
        const auto* v_base = static_cast<const std::uint8_t*>(v_pools_[l].contents());
        for (std::size_t p = 0; p < n_pages; ++p) {
            const std::uint32_t pid = page_table[p];
            if (pid == kInvalidKvPageId) continue;
            std::memcpy(payload.k_pages[l].data() + p * page_bytes_per_layer_,
                        k_base + static_cast<std::size_t>(pid) * page_bytes_per_layer_,
                        page_bytes_per_layer_);
            std::memcpy(payload.v_pages[l].data() + p * page_bytes_per_layer_,
                        v_base + static_cast<std::size_t>(pid) * page_bytes_per_layer_,
                        page_bytes_per_layer_);
        }
    }
    if (checkpoint != nullptr) {
        payload.has_checkpoint = true;
        payload.checkpoint = *checkpoint;
    }
    prefix_store_->enqueue_async_write(std::move(payload));
}

WarmPrefillResult Qwen35Runner::prefill_warm(std::span<const std::int32_t> tokens,
                                             Qwen35PrefixPool& pool,
                                             ActivePrefixState& state,
                                             const WarmPrefillOptions& opts) {
    if (tokens.empty()) {
        return {};
    }
    if (tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Qwen35Runner::prefill_warm: sequence exceeds ActivePrefixState capacity");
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
        throw std::runtime_error("Qwen35Runner::prefill_warm: page_table exceeds ActivePrefixState max_pages");
    }
    auto* pt = static_cast<std::uint32_t*>(state.page_table_buf.contents());
    for (std::size_t i = 0; i < plan.page_table.size(); ++i) {
        pt[i] = plan.page_table[i];
    }

    if (match.checkpoint != nullptr) {
        pool.restore_checkpoint(state, *match.checkpoint);
    } else {
        state.reset();
    }

    std::vector<PrefixCheckpointData> captured;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t periodic = cache.config().periodic_checkpoint_interval;
    std::uint32_t pos = cache_n;

    while (pos < total) {
        if (opts.should_abort && opts.should_abort()) {
            // Preserve any Periodic/SystemBoundary checkpoints captured in
            // this run, and add an AbortBoundary checkpoint only when at
            // least abort_checkpoint_min_new_tokens ran since the last
            // checkpoint (the cache-hit checkpoint at cache_n, or the most
            // recent captured checkpoint).
            const std::uint32_t last_cp_pos =
                captured.empty() ? cache_n : captured.back().token_pos;
            std::vector<PrefixCheckpointData> commit_cps = captured;
            if (pos - last_cp_pos >= cache.config().abort_checkpoint_min_new_tokens) {
                commit_cps.push_back(pool.capture_checkpoint(
                    state, CheckpointKind::AbortBoundary, pos, opts.branch_id));
            }
            const std::uint32_t n_cp = static_cast<std::uint32_t>(commit_cps.size());
            if (pos > cache_n) {
                cache.commit_branch_write(
                    plan.pin_handle,
                    tokens.subspan(0, pos),
                    plan,
                    opts.branch_id,
                    std::move(commit_cps));
            } else {
                cache.abort_branch_write(
                    plan.pin_handle, tokens.subspan(0, pos), plan, opts.branch_id, std::nullopt);
            }
            state.current_seq_len = pos;
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return WarmPrefillResult{cache_n, pos - cache_n, ms, ms, restore_ms, restored, true, n_cp};
        }

        std::uint32_t next_stop = std::min(total, pos + prefill_runner_->max_chunk_tokens());
        if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
            next_stop = opts.system_prefix_len;
        }
        if (periodic > 0) {
            const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
            if (next_periodic > pos && next_periodic < next_stop) {
                next_stop = next_periodic;
            }
        }

        const std::uint32_t chunk_n = next_stop - pos;
        prefill(tokens.subspan(pos, chunk_n), state, pos);
        pos = next_stop;

        if (opts.system_prefix_len > 0 && pos == opts.system_prefix_len && pos > cache_n) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::SystemBoundary, pos, opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::Periodic, pos, opts.branch_id));
        }
    }

    if (opts.capture_turn_tip && total > cache_n) {
        captured.push_back(pool.capture_checkpoint(
            state, CheckpointKind::TurnTip, total, opts.branch_id));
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
        pool.maybe_enqueue_async_write_behind(
            tokens,
            plan.page_table,
            async_cp ? &*async_cp : nullptr,
            opts.capture_turn_tip,
            total - cache_n);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return WarmPrefillResult{cache_n, total - cache_n, ms, ms, restore_ms, restored, false, n_cp};
}

std::vector<float> Qwen35Runner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                      Qwen35PrefixPool& pool,
                                                      ActivePrefixState& state,
                                                      const WarmPrefillOptions& opts,
                                                      WarmPrefillResult* out_result) {
    if (tokens.empty()) {
        throw std::invalid_argument("Qwen35Runner::eval_logits_f32_warm: empty tokens");
    }
    const WarmPrefillResult res = prefill_warm(tokens, pool, state, opts);
    if (out_result != nullptr) {
        *out_result = res;
    }
    if (res.aborted) {
        // The submitted chunk drained at the abort boundary; there is no
        // valid last-token row to run the LM head over. Callers observe
        // WarmPrefillResult::aborted and must discard this empty result.
        return {};
    }

    std::uint32_t last_row = 0;
    if (res.prompt_n == 0) {
        // 100% cache hit: evaluate the last token via decode-sized single-row prefill
        // from the state if needed; otherwise run_lm_head on row 0 after a 1-token eval.
        const auto prev_tokens = tokens.subspan(0, tokens.size() - 1);
        auto m_prev = pool.cache().lookup(prev_tokens);
        if (m_prev.cache_n == 0 && !prev_tokens.empty()) {
            if (pool.try_restore_from_prefix_store(prev_tokens, opts.branch_id)) {
                m_prev = pool.cache().lookup(prev_tokens);
            }
        }
        if (m_prev.checkpoint != nullptr) {
            pool.restore_checkpoint(state, *m_prev.checkpoint);
        } else {
            state.reset();
        }
        const std::uint32_t rem_start = m_prev.cache_n;
        const std::uint32_t rem_n = static_cast<std::uint32_t>(tokens.size()) - rem_start;
        // Decode-sized continuation over KV written by decode_step: keep the
        // small-M arithmetic that matches decode instead of uniform prefill.
        prefill(tokens.subspan(rem_start, rem_n), state, rem_start,
                /*prefill_math=*/false);
        const std::uint32_t chunk_rem = rem_n % prefill_runner_->max_chunk_tokens();
        last_row = (chunk_rem == 0 ? prefill_runner_->max_chunk_tokens() : chunk_rem) - 1u;
    } else {
        // Note: prefill_warm splits at checkpoint boundaries; the last chunk length
        // is `total - last_chunk_start`, but `prefill()` was called on `chunk_n`.
        // Re-compute last_row from the final chunk? Even simpler:
        // `prefill_warm` leaves the last chunk's rows in `hidden_buffer()`, and
        // `tokens.size()` was split at `system_prefix_len` / `periodic` / `max_chunk_tokens`.
        // Let's compute the exact last chunk size!
        const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t periodic = pool.cache().config().periodic_checkpoint_interval;
        std::uint32_t pos = res.cache_n;
        std::uint32_t last_chunk_n = 1;
        while (pos < total) {
            std::uint32_t next_stop = std::min(total, pos + prefill_runner_->max_chunk_tokens());
            if (opts.system_prefix_len > pos && opts.system_prefix_len < next_stop) {
                next_stop = opts.system_prefix_len;
            }
            if (periodic > 0) {
                const std::uint32_t next_periodic = ((pos / periodic) + 1u) * periodic;
                if (next_periodic > pos && next_periodic < next_stop) {
                    next_stop = next_periodic;
                }
            }
            last_chunk_n = next_stop - pos;
            pos = next_stop;
        }
        last_row = last_chunk_n - 1u;
    }

    void* cmd = kernels_.new_command_buffer();
    run_lm_head(cmd, last_row);
    kernels_.commit_and_wait(cmd);

    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(
            prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() +
        prefill_runner_->logits_offset());
    StageProfiler::instance().dump(
        "logits", "warm_pos" + std::to_string(tokens.size() - 1u),
        logits_ptr, cfg_.vocab_size, /*src_is_f16=*/false);
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

} // namespace m1infer::core
