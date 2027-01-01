#include <m1infer/core/gemma4_mtp.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/stage_profiler.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <variant>

namespace m1infer::core {

std::uint64_t gemma4_mtp_pinned_bytes(std::uint64_t target_weight_bytes,
                                      std::uint64_t draft_weight_bytes) {
    return page_align(target_weight_bytes) + page_align(draft_weight_bytes);
}

bool gemma4_mtp_within_pinned_budget(std::uint64_t target_weight_bytes,
                                     std::uint64_t draft_weight_bytes,
                                     std::uint64_t budget_bytes) {
    return gemma4_mtp_pinned_bytes(target_weight_bytes, draft_weight_bytes) <= budget_bytes;
}

std::uint32_t gemma4_last_swa_layer(const Gemma4Config& target_cfg) {
    for (std::uint32_t l = target_cfg.n_layers; l-- > 0;) {
        if (target_cfg.is_swa(l)) return l;
    }
    return std::numeric_limits<std::uint32_t>::max();
}

std::uint32_t gemma4_last_global_layer(const Gemma4Config& target_cfg) {
    for (std::uint32_t l = target_cfg.n_layers; l-- > 0;) {
        if (!target_cfg.is_swa(l)) return l;
    }
    return std::numeric_limits<std::uint32_t>::max();
}

Gemma4AssistantConfig Gemma4AssistantConfig::from_weight_source(
    const weights::WeightSource& source) {
    if (source.architecture() != "gemma4-assistant") {
        throw std::runtime_error("Gemma4AssistantConfig: expected architecture "
                                 "'gemma4-assistant', got '" +
                                 source.architecture() + "'");
    }
    constexpr const char* kP = "gemma4-assistant.";
    Gemma4AssistantConfig cfg;
    cfg.n_layers = source.get_u32(std::string(kP) + "block_count");
    cfg.context_length = source.get_u32(std::string(kP) + "context_length");
    cfg.d_model = source.get_u32(std::string(kP) + "embedding_length");
    cfg.backbone_dim = source.get_u32(std::string(kP) + "embedding_length_out");
    cfg.d_ff = source.get_u32(std::string(kP) + "feed_forward_length");
    cfg.n_q_heads = source.get_u32(std::string(kP) + "attention.head_count");
    cfg.rms_norm_eps = source.get_f32(std::string(kP) + "attention.layer_norm_rms_epsilon");
    cfg.key_length = source.get_u32(std::string(kP) + "attention.key_length");
    cfg.value_length = source.has_kv(std::string(kP) + "attention.value_length")
                           ? source.get_u32(std::string(kP) + "attention.value_length")
                           : cfg.key_length;
    cfg.key_length_swa = source.has_kv(std::string(kP) + "attention.key_length_swa")
                             ? source.get_u32(std::string(kP) + "attention.key_length_swa")
                             : 256;
    cfg.value_length_swa = source.has_kv(std::string(kP) + "attention.value_length_swa")
                               ? source.get_u32(std::string(kP) + "attention.value_length_swa")
                               : cfg.key_length_swa;
    cfg.sliding_window = source.has_kv(std::string(kP) + "attention.sliding_window")
                             ? source.get_u32(std::string(kP) + "attention.sliding_window")
                             : 1024;
    cfg.rope_freq_base = source.has_kv(std::string(kP) + "rope.freq_base")
                             ? source.get_f32(std::string(kP) + "rope.freq_base")
                             : 1000000.0f;
    cfg.rope_freq_base_swa = source.has_kv(std::string(kP) + "rope.freq_base_swa")
                                 ? source.get_f32(std::string(kP) + "rope.freq_base_swa")
                                 : 10000.0f;
    cfg.rope_dim = source.has_kv(std::string(kP) + "rope.dimension_count")
                       ? source.get_u32(std::string(kP) + "rope.dimension_count")
                       : cfg.key_length;
    cfg.rope_dim_swa = source.has_kv(std::string(kP) + "rope.dimension_count_swa")
                           ? source.get_u32(std::string(kP) + "rope.dimension_count_swa")
                           : cfg.key_length_swa;
    cfg.global_rope_rot_dim = cfg.rope_dim;
    cfg.final_logit_softcapping = source.has_kv(std::string(kP) + "final_logit_softcapping")
                                      ? source.get_f32(std::string(kP) + "final_logit_softcapping")
                                      : 0.0f;
    cfg.shared_kv_layers = source.has_kv(std::string(kP) + "attention.shared_kv_layers")
                               ? source.get_u32(std::string(kP) + "attention.shared_kv_layers")
                               : cfg.n_layers;
    cfg.nextn_predict_layers = source.has_kv(std::string(kP) + "nextn_predict_layers")
                                   ? source.get_u32(std::string(kP) + "nextn_predict_layers")
                                   : cfg.n_layers;
    if (source.has_kv(std::string(kP) + "embedding_length_per_layer_input") &&
        source.get_u32(std::string(kP) + "embedding_length_per_layer_input") != 0) {
        throw std::runtime_error(
            "Gemma4AssistantConfig: per-layer embeddings are not supported");
    }
    const std::string kv_key = std::string(kP) + "attention.head_count_kv";
    if (const auto* kv = source.find_kv(kv_key)) {
        if (std::holds_alternative<std::vector<std::uint32_t>>(kv->data)) {
            cfg.n_kv_heads_per_layer = source.get_u32_array(kv_key);
        } else if (std::holds_alternative<std::vector<std::int32_t>>(kv->data)) {
            for (std::int32_t v : source.get_i32_array(kv_key)) {
                cfg.n_kv_heads_per_layer.push_back(static_cast<std::uint32_t>(v));
            }
        } else {
            cfg.n_kv_heads_per_layer.assign(cfg.n_layers, source.get_u32(kv_key));
        }
    }
    const std::string pat_key = std::string(kP) + "attention.sliding_window_pattern";
    if (source.has_kv(pat_key)) {
        const auto& pat = source.get_bool_array(pat_key);
        cfg.sliding_window_pattern.assign(pat.begin(), pat.end());
    }
    if (const auto* embd = source.find_dense_tensor("token_embd.weight")) {
        cfg.vocab_size = static_cast<std::uint32_t>(embd->dims[1]);
    }
    return cfg;
}

Gemma4AssistantConfig Gemma4AssistantConfig::from_gguf(const weights::GgufFile& gguf) {
    return from_weight_source(gguf);
}

Gemma4KvTailRollback rollback_gemma4_kv_tail_bases(const Gemma4Config& cfg,
                                                    ActivePrefixState& state,
                                                    std::uint32_t new_len,
                                                    std::span<void* const> k_bases,
                                                    std::span<void* const> v_bases) {
    const std::uint32_t old_len = state.current_seq_len;
    if (new_len > old_len) {
        throw std::invalid_argument(
            "rollback_gemma4_kv_tail: new_len exceeds current_seq_len");
    }
    if (old_len > state.max_seq_len()) {
        throw std::invalid_argument("rollback_gemma4_kv_tail: current_seq_len exceeds capacity");
    }
    if (k_bases.size() != cfg.n_layers || v_bases.size() != cfg.n_layers) {
        throw std::invalid_argument("rollback_gemma4_kv_tail: base count != layer count");
    }
    Gemma4KvTailRollback res;
    res.old_len = old_len;
    res.new_len = new_len;
    res.tokens_rolled_back = old_len - new_len;
    const std::uint32_t page_tokens = state.page_tokens;
    res.first_page = page_tokens > 0 ? new_len / page_tokens : 0;
    res.last_page = old_len > new_len && page_tokens > 0 ? (old_len - 1) / page_tokens
                                                         : res.first_page;
    if (res.tokens_rolled_back == 0) return res;

    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        const std::size_t stride = cfg.layer_page_stride_bytes(l, state.kv_type);
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        const auto* pt = state.page_table_data_for(kv);
        const std::uint32_t d_head = cfg.head_dim(l);
        const std::size_t row_bytes = metal::kv_row_bytes(state.kv_type, d_head);
        const std::size_t head_stride = static_cast<std::size_t>(page_tokens) * row_bytes;
        auto* kbase = static_cast<std::uint8_t*>(k_bases[l]);
        auto* vbase = static_cast<std::uint8_t*>(v_bases[l]);
        for (std::uint32_t t = new_len; t < old_len; ++t) {
            const std::uint32_t phys = pt[t / page_tokens];
            const std::size_t tok_off = static_cast<std::size_t>(t % page_tokens) * row_bytes;
            for (std::uint32_t h = 0; h < cfg.n_kv_heads(l); ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * stride +
                                        static_cast<std::size_t>(h) * head_stride + tok_off;
                std::memset(kbase + off, 0, row_bytes);
                std::memset(vbase + off, 0, row_bytes);
            }
        }
    }
    state.current_seq_len = new_len;
    return res;
}

Gemma4KvTailRollback rollback_gemma4_kv_tail(const Gemma4Config& cfg,
                                              ActivePrefixState& state,
                                              std::uint32_t new_len) {
    std::vector<void*> k_bases;
    std::vector<void*> v_bases;
    k_bases.reserve(cfg.n_layers);
    v_bases.reserve(cfg.n_layers);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        if (kv.k_pages.size() == 0 || kv.v_pages.size() == 0) {
            throw std::invalid_argument(
                "rollback_gemma4_kv_tail: pool-backed state needs the pool rollback");
        }
        k_bases.push_back(kv.k_pages.contents());
        v_bases.push_back(kv.v_pages.contents());
    }
    return rollback_gemma4_kv_tail_bases(cfg, state, new_len, k_bases, v_bases);
}

namespace {

void encode_linear_mtp(metal::DenseKernels& kernels,
                       void* enc,
                       const TensorSlice& w,
                       const void* x_buf,
                       std::size_t x_offset,
                       void* y_buf,
                       std::size_t y_offset,
                       bool y_is_f16 = true) {
    const std::uint32_t K = static_cast<std::uint32_t>(w.ne[0]);
    const std::uint32_t N = static_cast<std::uint32_t>(w.ne[1]);
    kernels.encode_gemv(enc, w.qtype, w.mtl_buffer, w.offset,
                        x_buf, x_offset, y_buf, y_offset, N, K, true, y_is_f16);
}

} // namespace

std::uint64_t gemma4_assistant_scratch_bytes(const Gemma4AssistantConfig& cfg) {
    const std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_cols = static_cast<std::size_t>(cfg.n_q_heads) *
                               std::max(cfg.key_length, cfg.key_length_swa);
    const std::size_t zero_cols = std::max<std::size_t>(cfg.backbone_dim, cfg.d_model);
    std::size_t cur = 0;
    cur = align256(cur + 2 * static_cast<std::size_t>(cfg.backbone_dim) * f16);
    cur = align256(cur + cfg.d_model * f16);
    cur = align256(cur + cfg.d_model * f16);
    cur = align256(cur + zero_cols * f16);
    cur = align256(cur + q_cols * f16);
    cur = align256(cur + q_cols * f16);
    cur = align256(cur + cfg.d_ff * f16);
    cur = align256(cur + cfg.d_ff * f16);
    cur = align256(cur + static_cast<std::size_t>(cfg.vocab_size) * sizeof(float));
    cur = align256(cur + std::max<std::size_t>(
        metal::DenseKernels::topk_scratch_bytes(cfg.vocab_size, 1), 256));
    cur = align256(cur + sizeof(metal::TopKCandidate));
    cur = align256(cur + 64 * sizeof(std::uint32_t));
    return page_align(static_cast<std::uint64_t>(cur));
}

Gemma4AssistantRunner::Gemma4AssistantRunner(const weights::WeightSource& draft_source,
                                             const RamResidentModelPool& draft_pool,
                                             const TensorSlice& target_embedding,
                                             const Gemma4Config& target_cfg,
                                             const Gemma4AssistantRunnerOptions& opts,
                                             MemoryLedger* ledger)
    : cfg_(Gemma4AssistantConfig::from_weight_source(draft_source))
    , target_cfg_(target_cfg)
    , target_embedding_(target_embedding)
    , owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts)))
    , shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                 : *owned_shader_runtime_)
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , ledger_(ledger) {
    if (cfg_.backbone_dim != target_cfg_.d_model) {
        throw std::runtime_error(
            "Gemma4AssistantRunner: backbone_dim != target d_model");
    }
    if (cfg_.n_q_heads != target_cfg_.n_q_heads) {
        throw std::runtime_error("Gemma4AssistantRunner: n_q_heads != target n_q_heads");
    }
    if (cfg_.vocab_size != target_cfg_.vocab_size) {
        throw std::runtime_error("Gemma4AssistantRunner: vocab_size != target vocab_size");
    }
    if (target_embedding_.mtl_buffer == nullptr) {
        throw std::runtime_error("Gemma4AssistantRunner: target embedding slice is empty");
    }
    if (gemma4_last_swa_layer(target_cfg_) == std::numeric_limits<std::uint32_t>::max() ||
        gemma4_last_global_layer(target_cfg_) == std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error(
            "Gemma4AssistantRunner: target needs both SWA and global layers");
    }

    lm_head_ = require_tensor(draft_pool, "token_embd.weight");
    if (has_tensor(draft_pool, "output.weight")) {
        lm_head_ = require_tensor(draft_pool, "output.weight");
    }
    output_norm_ = require_tensor(draft_pool, "output_norm.weight");
    if (has_tensor(draft_pool, "rope_freqs.weight")) {
        rope_freqs_ = require_tensor(draft_pool, "rope_freqs.weight");
    }
    pre_proj_ = require_tensor(draft_pool, "nextn.pre_projection.weight");
    post_proj_ = require_tensor(draft_pool, "nextn.post_projection.weight");
    if (pre_proj_.ne[0] != 2ULL * cfg_.backbone_dim ||
        pre_proj_.ne[1] != cfg_.d_model ||
        post_proj_.ne[0] != cfg_.d_model ||
        post_proj_.ne[1] != cfg_.backbone_dim) {
        throw std::runtime_error("Gemma4AssistantRunner: nextn projection shapes mismatch");
    }

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm = require_tensor(draft_pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(draft_pool, p + "post_attention_norm.weight");
        lw.ffn_norm = require_tensor(draft_pool, p + "ffn_norm.weight");
        lw.ffn_post_norm = require_tensor(draft_pool, p + "post_ffw_norm.weight");
        lw.attn_q = require_tensor(draft_pool, p + "attn_q.weight");
        lw.attn_q_norm = require_tensor(draft_pool, p + "attn_q_norm.weight");
        lw.attn_output = require_tensor(draft_pool, p + "attn_output.weight");
        lw.ffn_gate = require_tensor(draft_pool, p + "ffn_gate.weight");
        lw.ffn_up = require_tensor(draft_pool, p + "ffn_up.weight");
        lw.ffn_down = require_tensor(draft_pool, p + "ffn_down.weight");
        if (has_tensor(draft_pool, p + "layer_output_scale.weight")) {
            const auto* tv = draft_pool.find_tensor(p + "layer_output_scale.weight");
            const auto* base = static_cast<const std::uint8_t*>(draft_pool.buffer().contents()) +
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
    }

    const std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_cols = static_cast<std::size_t>(cfg_.n_q_heads) *
                               std::max(cfg_.key_length, cfg_.key_length_swa);
    const std::size_t zero_cols = std::max<std::size_t>(cfg_.backbone_dim, cfg_.d_model);
    std::size_t cur = 0;
    off_xh_ = cur;
    cur = align256(cur + 2 * static_cast<std::size_t>(cfg_.backbone_dim) * f16);
    off_hidden_ = cur;
    cur = align256(cur + cfg_.d_model * f16);
    off_norm_ = cur;
    cur = align256(cur + cfg_.d_model * f16);
    off_zero_ = cur;
    cur = align256(cur + zero_cols * f16);
    off_q_ = cur;
    cur = align256(cur + q_cols * f16);
    off_attn_out_ = cur;
    cur = align256(cur + q_cols * f16);
    off_ffn_gate_ = cur;
    cur = align256(cur + cfg_.d_ff * f16);
    off_ffn_up_ = cur;
    cur = align256(cur + cfg_.d_ff * f16);
    off_logits_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    off_topk_scratch_ = cur;
    cur = align256(cur + std::max<std::size_t>(
        metal::DenseKernels::topk_scratch_bytes(cfg_.vocab_size, 1), 256));
    off_topk_out_ = cur;
    cur = align256(cur + sizeof(metal::TopKCandidate));
    off_token_ids_ = cur;
    cur = align256(cur + 64 * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device_.handle());
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
    std::memset(static_cast<std::uint8_t*>(scratch_.contents()) + off_zero_, 0,
                zero_cols * f16);
}

Gemma4AssistantRunner::~Gemma4AssistantRunner() {
    scratch_.release();
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

std::vector<std::int32_t> Gemma4AssistantRunner::draft_chain(
    std::int32_t first_token,
    std::span<const std::uint16_t> first_h_f16,
    std::uint32_t draft_pos,
    std::uint32_t kv_len,
    const ActivePrefixState& target_state,
    std::uint32_t steps) {
    if (steps == 0 || steps > 63) {
        throw std::invalid_argument("Gemma4AssistantRunner::draft_chain: steps out of range");
    }
    if (first_h_f16.size() != cfg_.backbone_dim) {
        throw std::invalid_argument("Gemma4AssistantRunner::draft_chain: h width mismatch");
    }
    if (kv_len > target_state.current_seq_len || kv_len == 0) {
        throw std::invalid_argument("Gemma4AssistantRunner::draft_chain: kv_len out of range");
    }

    void* sb = scratch_.native_buffer();
    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) +
        off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(first_token);
    std::memcpy(static_cast<std::uint8_t*>(scratch_.contents()) + off_xh_ +
                    static_cast<std::size_t>(cfg_.backbone_dim) * sizeof(std::uint16_t),
                first_h_f16.data(), first_h_f16.size() * sizeof(std::uint16_t));

    auto rms = [&](void* enc, const void* x, std::size_t xoff, const TensorSlice& w,
                   void* out, std::size_t ooff, std::uint32_t rows, std::uint32_t dim) {
        kernels_.encode_rmsnorm(enc, x, xoff, w.mtl_buffer, w.offset, out, ooff,
                                rows, dim, cfg_.rms_norm_eps, 0.0f, true, false, true, true);
    };

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    const std::size_t xh_h_off =
        off_xh_ + static_cast<std::size_t>(cfg_.backbone_dim) * sizeof(std::uint16_t);

    for (std::uint32_t step = 0; step < steps; ++step) {
        // Input: scaled target embedding of token_ids[step] ++ h (from the
        // target for step 0, from the previous step's post-projection after).
        kernels_.encode_embed_lookup(enc, target_embedding_.qtype,
                                     target_embedding_.mtl_buffer, target_embedding_.offset,
                                     sb, off_token_ids_ + step * sizeof(std::uint32_t),
                                     sb, off_xh_, 1u, cfg_.backbone_dim, true);
        kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_xh_, sb, off_xh_,
                                     cfg_.backbone_dim,
                                     std::sqrt(static_cast<float>(cfg_.backbone_dim)), true);
        encode_linear_mtp(kernels_, enc, pre_proj_, sb, off_xh_, sb, off_hidden_);

        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const auto& lw = layers_[l];
            const std::uint32_t d_head = cfg_.head_dim(l);
            rms(enc, sb, off_hidden_, lw.attn_norm, sb, off_norm_, 1u, cfg_.d_model);
            encode_linear_mtp(kernels_, enc, lw.attn_q, sb, off_norm_, sb, off_q_);
            rms(enc, sb, off_q_, lw.attn_q_norm, sb, off_q_, cfg_.n_q_heads, d_head);
            kernels_.encode_rope(enc, sb, off_q_, sb, off_q_, nullptr, 0,
                                 1u, cfg_.n_q_heads, d_head, cfg_.rope_rot_dim(l),
                                 draft_pos, cfg_.rope_base(l), 1.0f, true, true,
                                 cfg_.rope_freq_dim(l),
                                 cfg_.is_swa(l) || rope_freqs_.mtl_buffer == nullptr
                                     ? nullptr
                                     : rope_freqs_.mtl_buffer,
                                 rope_freqs_.offset);
            const std::uint32_t source = cfg_.shared_kv_source_layer(l, target_cfg_);
            const auto attn_cfg = target_cfg_.padded_attn_config(source, target_state.kv_type);
            const auto& kv = target_state.attn_kv[target_state.layer_state_index[source]];
            paged_attn_.forward_offset_split_auto(enc, attn_cfg, sb, off_q_,
                                                  kv.k_buf(), kv.v_buf(),
                                                  target_state.page_table_for(kv),
                                                  sb, off_attn_out_, draft_pos, 1u, kv_len);
            encode_linear_mtp(kernels_, enc, lw.attn_output, sb, off_attn_out_, sb, off_norm_);
            rms(enc, sb, off_norm_, lw.post_attention_norm, sb, off_norm_, 1u, cfg_.d_model);
            kernels_.encode_residual_add(enc, sb, off_hidden_, sb, off_norm_, sb, off_hidden_,
                                         cfg_.d_model, 1.0f, true);
            rms(enc, sb, off_hidden_, lw.ffn_norm, sb, off_norm_, 1u, cfg_.d_model);
            encode_linear_mtp(kernels_, enc, lw.ffn_gate, sb, off_norm_, sb, off_ffn_gate_);
            encode_linear_mtp(kernels_, enc, lw.ffn_up, sb, off_norm_, sb, off_ffn_up_);
            kernels_.encode_geglu(enc, sb, off_ffn_gate_, sb, off_ffn_up_, sb, off_ffn_gate_,
                                  cfg_.d_ff, true);
            encode_linear_mtp(kernels_, enc, lw.ffn_down, sb, off_ffn_gate_, sb, off_norm_);
            rms(enc, sb, off_norm_, lw.ffn_post_norm, sb, off_norm_, 1u, cfg_.d_model);
            kernels_.encode_residual_add(enc, sb, off_hidden_, sb, off_norm_, sb, off_hidden_,
                                         cfg_.d_model, 1.0f, true);
            if (lw.has_layer_output_scale) {
                kernels_.encode_residual_add(enc, sb, off_zero_, sb, off_hidden_, sb, off_hidden_,
                                             cfg_.d_model, lw.layer_output_scale, true);
            }
        }

        rms(enc, sb, off_hidden_, output_norm_, sb, off_norm_, 1u, cfg_.d_model);
        encode_linear_mtp(kernels_, enc, lm_head_, sb, off_norm_, sb, off_logits_, false);
        if (cfg_.final_logit_softcapping > 0.0f) {
            kernels_.encode_barrier(enc);
            kernels_.encode_softcap(enc, sb, off_logits_, cfg_.vocab_size,
                                    cfg_.final_logit_softcapping, false);
        }
        kernels_.encode_topk(enc, sb, off_logits_, sb, off_topk_out_,
                             sb, off_topk_scratch_, cfg_.vocab_size, 1u, false);
        // On-GPU handoff to the next step: top-1 token id + post-projection.
        kernels_.encode_extract_top1_token(
            enc, sb, off_topk_out_, sb,
            off_token_ids_ + (step + 1) * sizeof(std::uint32_t));
        if (step + 1 < steps) {
            encode_linear_mtp(kernels_, enc, post_proj_, sb, off_norm_, sb, xh_h_off);
        }
    }
    kernels_.end_compute_encoder(enc);
    StageProfiler& prof = StageProfiler::instance();
    if (prof.enabled()) {
        prof.lap_gpu("mtp.draft_gpu", kernels_.commit_and_wait_gpu_ms(cmd));
    } else {
        kernels_.commit_and_wait(cmd);
    }
    ++chain_buffers_;
    ++chain_waits_;
    chain_steps_ += steps;

    std::vector<std::int32_t> drafted;
    drafted.reserve(steps);
    for (std::uint32_t s = 0; s < steps; ++s) {
        drafted.push_back(static_cast<std::int32_t>(ids[s + 1]));
    }
    return drafted;
}

Gemma4MtpSpeculator::Gemma4MtpSpeculator(Gemma4Runner& target,
                                         Gemma4AssistantRunner& draft,
                                         RollbackFn rollback_fn,
                                         const AdaptiveSpecConfig& k_cfg)
    : Gemma4MtpSpeculator(
          [&target](std::span<const std::int32_t> tokens, ActivePrefixState& state,
                    std::uint32_t start_pos) {
              return target.verify_batch(tokens, state, start_pos);
          },
          draft, std::move(rollback_fn), k_cfg) {}

Gemma4MtpSpeculator::Gemma4MtpSpeculator(VerifyFn verify_fn,
                                         Gemma4AssistantRunner& draft,
                                         RollbackFn rollback_fn,
                                         const AdaptiveSpecConfig& k_cfg)
    : verify_fn_(std::move(verify_fn))
    , draft_(draft)
    , rollback_fn_(std::move(rollback_fn))
    , adaptive_(k_cfg) {
    if (!verify_fn_) {
        throw std::invalid_argument("Gemma4MtpSpeculator: verify functor is required");
    }
    if (!rollback_fn_) {
        throw std::invalid_argument("Gemma4MtpSpeculator: rollback functor is required");
    }
}

void Gemma4MtpSpeculator::reset(std::int32_t last_token,
                                std::uint32_t seq_len,
                                std::span<const std::uint16_t> pending_h_f16) {
    if (pending_h_f16.size() != draft_.backbone_dim()) {
        throw std::invalid_argument("Gemma4MtpSpeculator::reset: pending h width mismatch");
    }
    last_token_ = last_token;
    seq_len_ = seq_len;
    pending_h_.assign(pending_h_f16.begin(), pending_h_f16.end());
    adaptive_.reset();
    stats_ = SpecDecodeStats{};
    stats_.final_k = adaptive_.current_k();
    started_ = true;
}

Gemma4MtpRoundResult Gemma4MtpSpeculator::step(ActivePrefixState& state,
                                               std::uint32_t emit_limit) {
    if (!started_) {
        throw std::logic_error("Gemma4MtpSpeculator::step: reset() has not been called");
    }
    Gemma4MtpRoundResult round;
    if (emit_limit == 0) return round;
    if (state.current_seq_len != seq_len_) {
        throw std::runtime_error(
            "Gemma4MtpSpeculator::step: state length diverged from speculator");
    }

    const std::uint32_t k = emit_limit <= 1
        ? 0
        : std::min({fixed_k_ > 0 ? fixed_k_ : adaptive_.current_k(),
                    kGemma4MtpMaxDraftSteps, emit_limit - 1});

    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    std::vector<std::int32_t> drafts;
    if (k > 0) {
        const auto t_draft = Clock::now();
        drafts = draft_.draft_chain(last_token_, pending_h_, seq_len_, seq_len_, state, k);
        round.draft_ms = ms_since(t_draft);
    }

    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(k + 1);
    verify_tokens.push_back(last_token_);
    verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());
    const auto t_verify = Clock::now();
    const auto verify = verify_fn_(verify_tokens, state, seq_len_);
    round.verify_ms = ms_since(t_verify);

    auto outcome = verify_greedy_speculative_tokens(drafts, verify.row_argmax);
    const std::uint32_t accepted = outcome.accepted;
    const bool all_accepted = accepted == k;
    const std::int32_t corrected = outcome.bonus_token;
    round.emitted = std::move(outcome.emitted);
    round.accepted_drafts = accepted;
    round.offered_drafts = k;
    round.bonus_token = all_accepted;
    round.rolled_back = k - accepted;

    const std::uint32_t new_len = seq_len_ + accepted + 1;
    StageProfiler& prof = StageProfiler::instance();
    if (round.rolled_back > 0) {
        prof.start();
        const auto t_rb = Clock::now();
        rollback_fn_(state, new_len);
        round.rollback_ms = ms_since(t_rb);
        prof.lap("mtp.rollback_cpu");
    }

    pending_h_ = verify.row_h_nextn_f16[accepted];
    last_token_ = corrected;
    seq_len_ = new_len;
    const std::uint32_t next_k =
        k > 0 ? adaptive_.observe(k, accepted) : adaptive_.current_k();

    stats_.record_round(k, accepted, static_cast<std::uint32_t>(round.emitted.size()),
                        /*is_fallback=*/false, next_k,
                        round.draft_ms, round.verify_ms, round.rollback_ms);
    if (verify.verify_union_unique > 0) {
        stats_.record_verify_union(verify.verify_union_unique);
    }
    return round;
}

Gemma4PrefixPool::KvTailRollback Gemma4PrefixPool::rollback_kv_tail(ActivePrefixState& state,
                                                                    std::uint32_t new_len) {
    std::vector<void*> k_bases;
    std::vector<void*> v_bases;
    k_bases.reserve(cfg_.n_layers);
    v_bases.reserve(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        k_bases.push_back(layer_base(state, true, l));
        v_bases.push_back(layer_base(state, false, l));
    }
    const auto r = rollback_gemma4_kv_tail_bases(cfg_, state, new_len, k_bases, v_bases);
    return KvTailRollback{r.old_len, r.new_len, r.tokens_rolled_back, r.first_page, r.last_page};
}

} // namespace m1infer::core
