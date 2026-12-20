#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/prefix_pool_utils.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/stage_profiler.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace m1infer::core {

namespace {

constexpr std::size_t align256(std::size_t v) {
    return (v + 255u) & ~std::size_t(255u);
}

TensorSlice require_tensor(const RamResidentModelPool& pool, std::string_view name) {
    const auto* tv = pool.find_tensor(name);
    if (tv == nullptr) {
        throw std::runtime_error("Gemma4Runner: missing required tensor '" +
                                 std::string(name) + "'");
    }
    TensorSlice s;
    s.mtl_buffer = pool.buffer().native_buffer();
    s.offset = tv->buffer_offset;
    s.qtype = to_metal_quant(tv->descriptor.type, "Gemma4Runner");
    for (int i = 0; i < 4; ++i) s.ne[i] = tv->descriptor.dims[i];
    return s;
}

bool has_tensor(const RamResidentModelPool& pool, std::string_view name) {
    return pool.find_tensor(name) != nullptr;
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
    kernels.encode_linear(cmd_buf, w.qtype, w.mtl_buffer, w.offset,
                          x_buf, x_offset, y_buf, y_offset, M, N, K, x_is_f16, y_is_f16,
                          force_gemm);
}

metal::ShaderLibraryOptions make_shader_options(const Gemma4RunnerOptions& opts) {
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

template <typename Src>
std::int32_t read_eos(const Src& gguf) {
    if (const auto* eos = gguf.find_kv("tokenizer.ggml.eos_token_id")) {
        if (std::holds_alternative<std::uint32_t>(eos->data)) {
            return static_cast<std::int32_t>(std::get<std::uint32_t>(eos->data));
        }
        if (std::holds_alternative<std::int32_t>(eos->data)) {
            return std::get<std::int32_t>(eos->data);
        }
    }
    return 106;
}

} // namespace

namespace {

// Shared gemma4 config parse over GgufFile / WeightPack (both expose the same
// KV accessor surface). `vocab_size` comes from the token_embd tensor shape,
// which differs between the two sources.
template <typename Src>
Gemma4Config gemma4_config_from(const Src& gguf, std::optional<std::uint32_t> vocab_size) {
    if (gguf.architecture() != "gemma4") {
        throw std::runtime_error("Gemma4Config: expected architecture 'gemma4', got '" +
                                 gguf.architecture() + "'");
    }
    Gemma4Config cfg;
    cfg.n_layers = gguf.get_u32("gemma4.block_count");
    cfg.context_length = gguf.get_u32("gemma4.context_length");
    cfg.d_model = gguf.get_u32("gemma4.embedding_length");
    cfg.d_ff = gguf.get_u32("gemma4.feed_forward_length");
    cfg.n_q_heads = gguf.get_u32("gemma4.attention.head_count");
    cfg.rms_norm_eps = gguf.get_f32("gemma4.attention.layer_norm_rms_epsilon");
    cfg.key_length = gguf.get_u32("gemma4.attention.key_length");
    cfg.value_length = gguf.has_kv("gemma4.attention.value_length")
                           ? gguf.get_u32("gemma4.attention.value_length")
                           : cfg.key_length;
    cfg.key_length_swa = gguf.has_kv("gemma4.attention.key_length_swa")
                             ? gguf.get_u32("gemma4.attention.key_length_swa")
                             : 256;
    cfg.value_length_swa = gguf.has_kv("gemma4.attention.value_length_swa")
                               ? gguf.get_u32("gemma4.attention.value_length_swa")
                               : cfg.key_length_swa;
    cfg.sliding_window = gguf.has_kv("gemma4.attention.sliding_window")
                             ? gguf.get_u32("gemma4.attention.sliding_window")
                             : 1024;
    cfg.rope_freq_base = gguf.has_kv("gemma4.rope.freq_base")
                             ? gguf.get_f32("gemma4.rope.freq_base")
                             : 1000000.0f;
    cfg.rope_freq_base_swa = gguf.has_kv("gemma4.rope.freq_base_swa")
                                 ? gguf.get_f32("gemma4.rope.freq_base_swa")
                                 : 10000.0f;
    cfg.rope_dim = gguf.has_kv("gemma4.rope.dimension_count")
                       ? gguf.get_u32("gemma4.rope.dimension_count")
                       : cfg.key_length;
    cfg.rope_dim_swa = gguf.has_kv("gemma4.rope.dimension_count_swa")
                           ? gguf.get_u32("gemma4.rope.dimension_count_swa")
                           : cfg.key_length_swa;
    cfg.global_rope_rot_dim = cfg.rope_dim;
    cfg.final_logit_softcapping = gguf.has_kv("gemma4.final_logit_softcapping")
                                       ? gguf.get_f32("gemma4.final_logit_softcapping")
                                       : 0.0f;
    cfg.shared_kv_layers = gguf.has_kv("gemma4.attention.shared_kv_layers")
                               ? gguf.get_u32("gemma4.attention.shared_kv_layers")
                               : 0;
    if (cfg.shared_kv_layers != 0) {
        throw std::runtime_error(
            "Gemma4Config: shared KV layers are not supported by the RAM-Resident "
            "Gemma4 runner (Gemma-4-12b declares 0)");
    }
    cfg.embedding_length_per_layer =
        gguf.has_kv("gemma4.embedding_length_per_layer_input")
            ? gguf.get_u32("gemma4.embedding_length_per_layer_input")
            : 0;
    if (cfg.embedding_length_per_layer != 0) {
        throw std::runtime_error(
            "Gemma4Config: per-layer embeddings (PLE) are not supported");
    }

    // Per-layer KV head counts: array (Gemma-4-12b) or scalar broadcast.
    if (const auto* kv = gguf.find_kv("gemma4.attention.head_count_kv")) {
        if (std::holds_alternative<std::vector<std::uint32_t>>(kv->data)) {
            cfg.n_kv_heads_per_layer = gguf.get_u32_array("gemma4.attention.head_count_kv");
        } else if (std::holds_alternative<std::vector<std::int32_t>>(kv->data)) {
            for (std::int32_t v : gguf.get_i32_array("gemma4.attention.head_count_kv")) {
                cfg.n_kv_heads_per_layer.push_back(static_cast<std::uint32_t>(v));
            }
        } else {
            cfg.n_kv_heads_per_layer.assign(cfg.n_layers, gguf.get_u32("gemma4.attention.head_count_kv"));
        }
    }
    if (gguf.has_kv("gemma4.attention.sliding_window_pattern")) {
        const auto& pat = gguf.get_bool_array("gemma4.attention.sliding_window_pattern");
        cfg.sliding_window_pattern.assign(pat.begin(), pat.end());
    }

    if (vocab_size.has_value()) {
        cfg.vocab_size = *vocab_size;
    }
    if (gguf.has_kv("gemma4.expert_count")) {
        cfg.n_experts = gguf.get_u32("gemma4.expert_count");
        cfg.is_moe = cfg.n_experts > 0;
    }
    if (cfg.is_moe) {
        cfg.top_k_experts = gguf.has_kv("gemma4.expert_used_count")
                                ? gguf.get_u32("gemma4.expert_used_count")
                                : 8;
        cfg.expert_ff = gguf.get_u32("gemma4.expert_feed_forward_length");
    }
    cfg.eos_token_id = read_eos(gguf);
    return cfg;
}

} // namespace

Gemma4Config Gemma4Config::from_gguf(const weights::GgufFile& gguf) {
    std::optional<std::uint32_t> vocab;
    if (const auto* embd = gguf.find_tensor("token_embd.weight")) {
        vocab = static_cast<std::uint32_t>(embd->dims[1]);
    }
    return gemma4_config_from(gguf, vocab);
}

Gemma4Config Gemma4Config::from_weight_pack(const weights::WeightPack& pack) {
    std::optional<std::uint32_t> vocab;
    if (const auto* embd = pack.find_dense_tensor("token_embd.weight")) {
        vocab = static_cast<std::uint32_t>(embd->dims[1]);
    }
    return gemma4_config_from(pack, vocab);
}

// ---------------------------------------------------------------------------
// Gemma4PrefillRunner
// ---------------------------------------------------------------------------

Gemma4PrefillRunner::Gemma4PrefillRunner(const Gemma4Config& cfg,
                                         metal::DenseKernels& kernels,
                                         metal::PagedAttention& paged_attn,
                                         std::uint32_t max_chunk_tokens,
                                         MemoryLedger* ledger,
                                         const void* device,
                                         TensorSlice rope_freqs)
    : cfg_(cfg)
    , kernels_(kernels)
    , paged_attn_(paged_attn)
    , ledger_(ledger)
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, max_chunk_tokens))
    , max_chunk_tokens_(allocated_max_chunk_tokens_)
    , rope_freqs_(rope_freqs) {
    const std::size_t M = max_chunk_tokens_;
    const std::size_t f16 = sizeof(std::uint16_t);

    const std::size_t q_cols = static_cast<std::size_t>(cfg_.n_q_heads) *
                               std::max(cfg_.key_length, cfg_.key_length_swa);
    std::size_t kv_cols = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        kv_cols = std::max(kv_cols,
                           static_cast<std::size_t>(cfg_.n_kv_heads(l)) * cfg_.head_dim(l));
    }
    const std::size_t zero_cols = std::max<std::size_t>(cfg_.d_model, kv_cols);

    std::size_t cur = 0;
    off_hidden_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_zero_ = cur;
    cur = align256(cur + M * zero_cols * f16);
    off_q_ = cur;
    cur = align256(cur + M * q_cols * f16);
    off_k_ = cur;
    cur = align256(cur + M * kv_cols * f16);
    off_v_ = cur;
    cur = align256(cur + M * kv_cols * f16);
    off_attn_out_ = cur;
    cur = align256(cur + M * q_cols * f16);
    off_ffn_gate_ = cur;
    cur = align256(cur + M * cfg_.d_ff * f16);
    off_ffn_up_ = cur;
    cur = align256(cur + M * cfg_.d_ff * f16);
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
    constexpr std::size_t kVerifyMaxRows = 5; // K_MAX (4) + 1
    off_verify_logits_ = cur;
    cur = align256(cur + kVerifyMaxRows * cfg_.vocab_size * sizeof(float));
    off_verify_h_ = cur;
    cur = align256(cur + kVerifyMaxRows * cfg_.d_model * sizeof(std::uint16_t));
    off_verify_topk_ = cur;
    cur = align256(cur + kVerifyMaxRows * sizeof(metal::TopKCandidate));
    off_token_ids_ = cur;
    cur = align256(cur + M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cur, device);
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
    // The zero region must stay all-zero: it is the additive identity for
    // in-place scaling (residual_add with a = zero, b = scale * x).
    std::memset(static_cast<std::uint8_t*>(scratch_.contents()) + off_zero_, 0,
                M * zero_cols * f16);
}

Gemma4PrefillRunner::~Gemma4PrefillRunner() {
    scratch_.release();
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

void Gemma4PrefillRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    if (chunk_tokens == 0 || chunk_tokens > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Gemma4PrefillRunner::set_max_chunk_tokens: must be in [1, allocated_max]");
    }
    max_chunk_tokens_ = chunk_tokens;
}

PrefillStageResult Gemma4PrefillRunner::run_layer_stage(
    void* cmd_buf,
    const ActivationChunk& activation_chunk,
    const LayerWeightsView& lw,
    ActivePrefixState& active_prefix_state) {
    const std::uint32_t M = activation_chunk.n_tokens;
    const std::uint32_t layer = lw.layer_idx;
    const bool prefill_math = activation_chunk.prefill_math;
    const std::uint32_t d_head = cfg_.head_dim(layer);
    const std::uint32_t n_kv = cfg_.n_kv_heads(layer);
    void* sb = scratch_.native_buffer();
    void* x_buf = activation_chunk.mtl_buffer;
    const std::size_t x_off = activation_chunk.offset;

    auto rms = [&](const void* x, std::size_t xoff, const TensorSlice& w,
                   void* out, std::size_t ooff, std::uint32_t rows, std::uint32_t dim,
                   bool has_weight) {
        kernels_.encode_rmsnorm(cmd_buf, x, xoff,
                                w.mtl_buffer, w.offset,
                                out, ooff, rows, dim, cfg_.rms_norm_eps,
                                0.0f, true, false, true, has_weight);
    };

    // 1. Pre-attention RMSNorm.
    rms(x_buf, x_off, lw.attn_norm, sb, off_norm_, M, cfg_.d_model, true);

    // 2. Q/K/V projections.
    encode_linear(kernels_, cmd_buf, lw.attn_q, sb, off_norm_, sb, off_q_, M, true, true, prefill_math);
    encode_linear(kernels_, cmd_buf, lw.attn_k, sb, off_norm_, sb, off_k_, M, true, true, prefill_math);
    const std::uint32_t kv_count = M * n_kv * d_head;
    if (lw.attn_v.mtl_buffer != nullptr) {
        encode_linear(kernels_, cmd_buf, lw.attn_v, sb, off_norm_, sb, off_v_, M, true, true, prefill_math);
    } else {
        // Gemma4 global layers: V = K (before norm/RoPE).
        kernels_.encode_residual_add(cmd_buf, sb, off_zero_, sb, off_k_,
                                     sb, off_v_, kv_count, 1.0f, true);
    }

    // 3. Per-head Q/K RMSNorm; V RMSNorm without weights.
    rms(sb, off_q_, lw.attn_q_norm, sb, off_q_, M * cfg_.n_q_heads, d_head, true);
    rms(sb, off_k_, lw.attn_k_norm, sb, off_k_, M * n_kv, d_head, true);
    rms(sb, off_v_, lw.attn_v, sb, off_v_, M * n_kv, d_head, false);

    // 4. RoPE: SWA full rotation (base 1e4); global proportional rotation
    // (first rope_rot_dim dims, frequencies over rope_dim, base 1e6).
    const std::uint32_t rot_dim = cfg_.rope_rot_dim(layer);
    const std::uint32_t freq_dim = cfg_.rope_freq_dim(layer);
    const bool global_layer = !cfg_.is_swa(layer);
    const void* freq_buf = (global_layer && rope_freqs_.mtl_buffer != nullptr)
                               ? rope_freqs_.mtl_buffer
                               : nullptr;
    const std::size_t freq_off = freq_buf != nullptr ? rope_freqs_.offset : 0;
    kernels_.encode_rope(cmd_buf, sb, off_q_, sb, off_q_, nullptr, 0,
                         M, cfg_.n_q_heads, d_head, rot_dim,
                         activation_chunk.start_pos, cfg_.rope_base(layer), 1.0f,
                         true, true, freq_dim, freq_buf, freq_off);
    kernels_.encode_rope(cmd_buf, sb, off_k_, sb, off_k_, nullptr, 0,
                         M, n_kv, d_head, rot_dim,
                         activation_chunk.start_pos, cfg_.rope_base(layer), 1.0f,
                         true, true, freq_dim, freq_buf, freq_off);

    // 5. Paged FlashAttention (scale 1.0, SWA-1024 on sliding layers).
    const auto attn_cfg = cfg_.padded_attn_config(layer, active_prefix_state.kv_type);
    const std::size_t kv_idx = active_prefix_state.layer_state_index[layer];
    auto& kv = active_prefix_state.attn_kv[kv_idx];
    const std::uint32_t kv_len = activation_chunk.start_pos + M;
    paged_attn_.append_kv_offset(cmd_buf, attn_cfg, sb, off_k_, sb, off_v_,
                                 kv.k_buf(), kv.v_buf(),
                                 active_prefix_state.page_table_buf.native_buffer(),
                                 activation_chunk.start_pos, M);
    paged_attn_.forward_offset(cmd_buf, attn_cfg, sb, off_q_,
                               kv.k_buf(), kv.v_buf(),
                               active_prefix_state.page_table_buf.native_buffer(),
                               sb, off_attn_out_,
                               activation_chunk.start_pos, M, kv_len, prefill_math);

    // 6. Output projection + post-attention sandwich RMSNorm + residual.
    encode_linear(kernels_, cmd_buf, lw.attn_output, sb, off_attn_out_, sb, off_norm_, M, true, true, prefill_math);
    rms(sb, off_norm_, lw.post_attention_norm, sb, off_norm_, M, cfg_.d_model, true);
    kernels_.encode_residual_add(cmd_buf, x_buf, x_off, sb, off_norm_,
                                 x_buf, x_off, M * cfg_.d_model, 1.0f, true);

    // 7. GeGLU dense MLP.
    rms(x_buf, x_off, lw.ffn_norm, sb, off_norm_, M, cfg_.d_model, true);
    encode_linear(kernels_, cmd_buf, lw.ffn_gate, sb, off_norm_, sb, off_ffn_gate_, M, true, true, prefill_math);
    encode_linear(kernels_, cmd_buf, lw.ffn_up, sb, off_norm_, sb, off_ffn_up_, M, true, true, prefill_math);
    kernels_.encode_geglu(cmd_buf, sb, off_ffn_gate_, sb, off_ffn_up_,
                          sb, off_ffn_gate_, M * cfg_.d_ff, true);
    encode_linear(kernels_, cmd_buf, lw.ffn_down, sb, off_ffn_gate_, sb, off_norm_, M, true, true, prefill_math);

    // 8. Post-FFN sandwich RMSNorm + residual.
    rms(sb, off_norm_, lw.ffn_post_norm, sb, off_norm_, M, cfg_.d_model, true);
    kernels_.encode_residual_add(cmd_buf, x_buf, x_off, sb, off_norm_,
                                 x_buf, x_off, M * cfg_.d_model, 1.0f, true);

    // 9. Per-layer output scale.
    if (lw.has_layer_output_scale) {
        kernels_.encode_residual_add(cmd_buf, sb, off_zero_, x_buf, x_off,
                                     x_buf, x_off, M * cfg_.d_model,
                                     lw.layer_output_scale, true);
    }

    PrefillStageResult result;
    result.updated_activations = activation_chunk;
    const std::uint32_t p0 = activation_chunk.start_pos / active_prefix_state.page_tokens;
    const std::uint32_t p1 = (kv_len - 1u) / active_prefix_state.page_tokens;
    for (std::uint32_t p = p0; p <= p1; ++p) {
        result.written_kv_pages.push_back(p);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Gemma4PrefixPool
// ---------------------------------------------------------------------------

Gemma4PrefixPool::Gemma4PrefixPool(const Gemma4Config& cfg,
                                   MemoryLedger& ledger,
                                   std::uint32_t max_pool_pages,
                                   std::uint64_t max_ram_bytes,
                                   metal::KvQuantType kv_type,
                                   PrefixSpillCallback spill_cb)
    : cfg_(cfg)
    , ledger_(&ledger)
    , max_pool_pages_(std::max<std::uint32_t>(1, max_pool_pages))
    , kv_type_(kv_type)
    , page_bytes_per_layer_(cfg.uniform_page_stride_bytes(kv_type))
    , user_spill_cb_(std::move(spill_cb)) {
    const std::size_t page_bytes = static_cast<std::size_t>(page_bytes_per_layer_);
    const std::size_t pool_bytes_per_kv = static_cast<std::size_t>(max_pool_pages_) * page_bytes;

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        layer_cfgs_.push_back(cfg_.padded_attn_config(l, kv_type_));
    }

    PrefixCacheConfig cache_cfg;
    cache_cfg.page_tokens = 256;
    cache_cfg.max_physical_pages = max_pool_pages_;
    cache_cfg.ledger = ledger_;
    cache_cfg.spill_callback = [this](const PrefixSpillRecord& rec) {
        if (prefix_store_ != nullptr &&
            rec.tokens.size() >= prefix_store_->config().min_sync_flush_tokens) {
            prefix_store_->flush_sync(
                prefix_store_scope(), rec.tokens, rec.physical_page_ids,
                kv_pool_view(),
                rec.has_checkpoint ? &rec.checkpoint : nullptr,
                rec.is_branch_tip);
        }
        if (user_spill_cb_) user_spill_cb_(rec);
    };

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_swa(l)) {
            cache_cfg.layers.push_back(
                {l, LayerStateKind::SlidingWindowKV, 2ULL * page_bytes, cfg_.sliding_window, 0});
        } else {
            cache_cfg.layers.push_back(
                {l, LayerStateKind::PagedGlobalKV, 2ULL * page_bytes, 0, 0});
        }
    }

    const std::uint64_t total_kv_bytes =
        static_cast<std::uint64_t>(cfg_.n_layers) * 2ULL * pool_bytes_per_kv;
    reserved_bytes_ = ledger_->reserve(total_kv_bytes, LedgerCategory::PrefixState);
    if (reserved_bytes_ > 0) {
        reserved_chunks_.push_back(reserved_bytes_);
    }

    try {
        k_pools_.reserve(cfg_.n_layers);
        v_pools_.reserve(cfg_.n_layers);
        for (std::uint32_t i = 0; i < cfg_.n_layers; ++i) {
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

    cache_cfg.cow_page_copy = [this, page_bytes](std::uint32_t src_pid,
                                                  std::uint32_t dst_pid,
                                                  std::uint32_t valid_tokens) {
        if (src_pid >= max_pool_pages_ || dst_pid >= max_pool_pages_) {
            throw std::out_of_range("Gemma4PrefixPool: physical page ID exceeds pool capacity");
        }
        for (std::size_t i = 0; i < k_pools_.size(); ++i) {
            const auto& acfg = layer_cfgs_[i];
            const std::size_t row_bytes = (kv_type_ == metal::KvQuantType::Q8_0)
                ? (static_cast<std::size_t>(acfg.d_head) / 32u) * 34u
                : static_cast<std::size_t>(acfg.d_head) * sizeof(std::uint16_t);
            const std::size_t head_stride =
                static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
            const std::size_t copy_bytes = static_cast<std::size_t>(valid_tokens) * row_bytes;
            auto* k_base = static_cast<std::uint8_t*>(k_pools_[i].contents());
            auto* v_base = static_cast<std::uint8_t*>(v_pools_[i].contents());
            for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
                const std::size_t src_off = static_cast<std::size_t>(src_pid) * page_bytes + h * head_stride;
                const std::size_t dst_off = static_cast<std::size_t>(dst_pid) * page_bytes + h * head_stride;
                std::memcpy(k_base + dst_off, k_base + src_off, copy_bytes);
                std::memcpy(v_base + dst_off, v_base + src_off, copy_bytes);
            }
        }
    };

    cache_ = std::make_unique<PrefixCache>(std::move(cache_cfg));
}

Gemma4PrefixPool::~Gemma4PrefixPool() { release(); }

bool Gemma4PrefixPool::grow(std::uint32_t new_max_pool_pages) {
    if (!cache_) return false;
    return grow_kv_pool_buffers(
        KvPoolGrowState{k_pools_, v_pools_, page_bytes_per_layer_, max_pool_pages_,
                        ledger_, reserved_bytes_, reserved_chunks_, *cache_},
        new_max_pool_pages);
}

void Gemma4PrefixPool::release() {
    if (prefix_store_ != nullptr && cache_) {
        flush_to_prefix_store();
        prefix_store_ = nullptr;
    }
    if (cache_) cache_->clear();
    k_pools_.clear();
    v_pools_.clear();
    release_kv_pool_ledger(ledger_, reserved_bytes_, reserved_chunks_);
}

ActivePrefixState Gemma4PrefixPool::create_active_state(std::uint32_t max_seq_len) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = 256;
    st.kv_type = kv_type_;
    st.attn_cfg = cfg_.padded_attn_config(0, kv_type_);
    st.max_pages = std::max<std::uint32_t>(1, (max_seq_len + st.page_tokens - 1u) / st.page_tokens);
    st.page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) pt[p] = p;

    st.layer_state_index.resize(cfg_.n_layers);
    st.layer_is_full_attention.assign(cfg_.n_layers, true);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        st.layer_state_index[l] = st.attn_kv.size();
        ActivePrefixState::AttentionLayerKv kv;
        kv.layer_idx = l;
        kv.k_pages_mtl = k_pools_[l].native_buffer();
        kv.v_pages_mtl = v_pools_[l].native_buffer();
        st.attn_kv.push_back(std::move(kv));
    }
    return st;
}

std::uint8_t* Gemma4PrefixPool::layer_base(const ActivePrefixState& state,
                                           bool is_k,
                                           std::uint32_t layer) const {
    const std::size_t idx = state.layer_state_index[layer];
    const auto& kv = state.attn_kv[idx];
    if (is_k) {
        return kv.k_pages.size() > 0
                   ? static_cast<std::uint8_t*>(kv.k_pages.contents())
                   : static_cast<std::uint8_t*>(k_pools_[layer].contents());
    }
    return kv.v_pages.size() > 0
               ? static_cast<std::uint8_t*>(kv.v_pages.contents())
               : static_cast<std::uint8_t*>(v_pools_[layer].contents());
}

PrefixCheckpointData Gemma4PrefixPool::capture_checkpoint(const ActivePrefixState& state,
                                                          CheckpointKind kind,
                                                          std::uint32_t token_pos,
                                                          std::uint64_t branch_id) const {
    PrefixCheckpointData cp;
    cp.kind = kind;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;

    const std::uint32_t window = cfg_.sliding_window;
    const std::uint32_t begin = token_pos > window ? token_pos - window : 0;
    const std::uint32_t n_tok = token_pos - begin;
    const auto* pt = static_cast<const std::uint32_t*>(state.page_table_buf.contents());

    std::uint64_t total = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (!cfg_.is_swa(l)) continue;
        const auto& acfg = layer_cfgs_[l];
        const std::size_t row_bytes = (kv_type_ == metal::KvQuantType::Q8_0)
            ? (static_cast<std::size_t>(acfg.d_head) / 32u) * 34u
            : static_cast<std::size_t>(acfg.d_head) * sizeof(std::uint16_t);
        const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
        std::vector<std::uint8_t> blob;
        blob.reserve(static_cast<std::size_t>(n_tok) * acfg.n_kv_heads * row_bytes * 2);
        const std::uint8_t* kbase = layer_base(state, true, l);
        const std::uint8_t* vbase = layer_base(state, false, l);
        for (std::uint32_t t = begin; t < token_pos; ++t) {
            const std::uint32_t phys = pt[t / acfg.page_tokens];
            const std::size_t tok_off = static_cast<std::size_t>(t % acfg.page_tokens) * row_bytes;
            for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * page_bytes_per_layer_ +
                                        static_cast<std::size_t>(h) * head_stride + tok_off;
                blob.insert(blob.end(), kbase + off, kbase + off + row_bytes);
                blob.insert(blob.end(), vbase + off, vbase + off + row_bytes);
            }
        }
        total += blob.size();
        cp.layer_blobs.push_back(std::move(blob));
    }
    cp.accounted_bytes = total;
    return cp;
}

void Gemma4PrefixPool::restore_checkpoint(ActivePrefixState& state,
                                          const PrefixCheckpointData& cp) const {
    if (cp.layer_blobs.empty()) return; // metadata-only checkpoint
    const std::uint32_t n_swa = cfg_.n_swa_layers();
    if (cp.layer_blobs.size() != n_swa) {
        throw std::runtime_error("Gemma4PrefixPool::restore_checkpoint: SWA layer count mismatch");
    }
    const std::uint32_t window = cfg_.sliding_window;
    const std::uint32_t begin = cp.token_pos > window ? cp.token_pos - window : 0;
    const std::uint32_t n_tok = cp.token_pos - begin;
    const auto* pt = static_cast<const std::uint32_t*>(state.page_table_buf.contents());

    std::size_t blob_idx = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (!cfg_.is_swa(l)) continue;
        const auto& acfg = layer_cfgs_[l];
        const std::size_t row_bytes = (kv_type_ == metal::KvQuantType::Q8_0)
            ? (static_cast<std::size_t>(acfg.d_head) / 32u) * 34u
            : static_cast<std::size_t>(acfg.d_head) * sizeof(std::uint16_t);
        const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
        const auto& blob = cp.layer_blobs[blob_idx++];
        const std::size_t expected =
            static_cast<std::size_t>(n_tok) * acfg.n_kv_heads * row_bytes * 2;
        if (blob.size() != expected) {
            throw std::runtime_error("Gemma4PrefixPool::restore_checkpoint: SWA window blob size mismatch");
        }
        std::uint8_t* kbase = layer_base(state, true, l);
        std::uint8_t* vbase = layer_base(state, false, l);
        const std::uint8_t* src = blob.data();
        for (std::uint32_t t = begin; t < cp.token_pos; ++t) {
            const std::uint32_t phys = pt[t / acfg.page_tokens];
            const std::size_t tok_off = static_cast<std::size_t>(t % acfg.page_tokens) * row_bytes;
            for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * page_bytes_per_layer_ +
                                        static_cast<std::size_t>(h) * head_stride + tok_off;
                std::memcpy(kbase + off, src, row_bytes);
                src += row_bytes;
                std::memcpy(vbase + off, src, row_bytes);
                src += row_bytes;
            }
        }
    }
}

void Gemma4PrefixPool::attach_prefix_store(PrefixStore* store,
                                           std::uint64_t model_file_fingerprint) {
    prefix_store_ = store;
    model_file_fingerprint_ = model_file_fingerprint;
}

PrefixStoreScope Gemma4PrefixPool::prefix_store_scope() const {
    PrefixStoreScope scope;
    scope.model_file_fingerprint = model_file_fingerprint_;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = (kv_type_ == metal::KvQuantType::F16) ? PrefixKvQuant::F16
                                                            : PrefixKvQuant::Q8_0;
    scope.page_tokens = 256;
    scope.num_kv_layers = static_cast<std::uint32_t>(cfg_.n_layers);
    scope.num_opaque_layers = cfg_.n_swa_layers();
    scope.kv_page_bytes_per_layer = page_bytes_per_layer_;
    return scope;
}

KvPoolView Gemma4PrefixPool::kv_pool_view() const {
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

std::size_t Gemma4PrefixPool::flush_to_prefix_store() {
    if (prefix_store_ == nullptr || !cache_) return 0;
    prefix_store_->drain_async_writes();
    const auto scope = prefix_store_scope();
    const auto view = kv_pool_view();
    const auto recs = cache_->snapshot_flushable_prefixes(
        prefix_store_->config().min_sync_flush_tokens);
    std::size_t flushed = 0;
    for (const auto& rec : recs) {
        const auto meta = prefix_store_->flush_sync(
            scope, rec.tokens, rec.physical_page_ids, view,
            rec.has_checkpoint ? &rec.checkpoint : nullptr, rec.is_branch_tip);
        if (meta.has_value()) ++flushed;
    }
    return flushed;
}

bool Gemma4PrefixPool::try_restore_from_prefix_store(std::span<const std::int32_t> tokens,
                                                     std::uint64_t branch_id,
                                                     double* out_restore_ms) {
    if (prefix_store_ == nullptr || !cache_ || tokens.empty()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto scope = prefix_store_scope();
    const auto matches = prefix_store_->find_best_matches(scope, tokens);
    if (matches.empty()) return false;

    const auto ram_match = cache_->lookup(tokens);
    if (ram_match.cache_n >= matches.front().token_count) return false;

    const auto view = kv_pool_view();
    for (const auto& m : matches) {
        if (ram_match.cache_n >= m.token_count) break;
        prefix_store_->pin_segment(m.segment_id);
        // Reuse resident pages; restore only the missing tail from NVMe.
        auto plan = cache_->begin_branch_write(tokens.subspan(0, m.token_count), ram_match);
        const std::uint32_t skip_pages =
            ram_match.cache_n / cache_->config().page_tokens;
        auto rr = prefix_store_->restore_segment(m.segment_id, plan.page_table, view, skip_pages);
        prefix_store_->unpin_segment(m.segment_id);
        if (!rr.ok) {
            cache_->abort_branch_write(plan.pin_handle, {}, plan, branch_id, std::nullopt);
            if (rr.corrupted) continue;
            return false;
        }
        std::vector<PrefixCheckpointData> cps;
        if (rr.checkpoint.has_value()) {
            rr.checkpoint->branch_id = branch_id;
            cps.push_back(std::move(*rr.checkpoint));
        }
        cache_->commit_branch_write(plan.pin_handle, rr.tokens, plan, branch_id,
                                     std::move(cps));
        if (out_restore_ms != nullptr) {
            const auto t1 = std::chrono::steady_clock::now();
            *out_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
    return false;
}

void Gemma4PrefixPool::maybe_enqueue_async_write_behind(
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
    payload.k_pages.resize(k_pools_.size());
    payload.v_pages.resize(k_pools_.size());
    const std::size_t n_pages = page_table.size();
    for (std::size_t l = 0; l < k_pools_.size(); ++l) {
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

// ---------------------------------------------------------------------------
// Gemma4Runner
// ---------------------------------------------------------------------------

Gemma4Runner::Gemma4Runner(const weights::GgufFile& gguf,
                           const RamResidentModelPool& pool,
                           const Gemma4RunnerOptions& opts,
                           MemoryLedger* ledger)
    : Gemma4Runner(Gemma4Config::from_gguf(gguf), pool, opts, ledger) {}

Gemma4Runner::Gemma4Runner(const weights::WeightPack& pack,
                           const RamResidentModelPool& pool,
                           const Gemma4RunnerOptions& opts,
                           MemoryLedger* ledger)
    : Gemma4Runner(Gemma4Config::from_weight_pack(pack), pool, opts, ledger) {}

Gemma4Runner::Gemma4Runner(const Gemma4Config& cfg,
                           const RamResidentModelPool& pool,
                           const Gemma4RunnerOptions& opts,
                           MemoryLedger* ledger)
    : cfg_(cfg)
    , shader_runtime_(device_.handle(), make_shader_options(opts))
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_) {
    if (cfg_.is_moe) {
        throw std::runtime_error(
            "Gemma4Runner: gemma4 MoE (Gemma-4-26B-A4B) requires the Expert-Streamed "
            "Gemma4MoeRunner");
    }
    token_embd_ = require_tensor(pool, "token_embd.weight");
    output_norm_ = require_tensor(pool, "output_norm.weight");
    if (has_tensor(pool, "output.weight")) {
        output_weight_ = require_tensor(pool, "output.weight");
    } else {
        output_weight_ = token_embd_;
    }
    if (has_tensor(pool, "rope_freqs.weight")) {
        rope_freqs_ = require_tensor(pool, "rope_freqs.weight");
    }

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        lw.is_full_attention = true;
        const std::string p = "blk." + std::to_string(l) + ".";

        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(pool, p + "post_attention_norm.weight");
        lw.ffn_norm = require_tensor(pool, p + "ffn_norm.weight");
        lw.ffn_post_norm = require_tensor(pool, p + "post_ffw_norm.weight");
        lw.ffn_gate = require_tensor(pool, p + "ffn_gate.weight");
        lw.ffn_up = require_tensor(pool, p + "ffn_up.weight");
        lw.ffn_down = require_tensor(pool, p + "ffn_down.weight");
        lw.attn_q = require_tensor(pool, p + "attn_q.weight");
        lw.attn_k = require_tensor(pool, p + "attn_k.weight");
        lw.attn_q_norm = require_tensor(pool, p + "attn_q_norm.weight");
        lw.attn_k_norm = require_tensor(pool, p + "attn_k_norm.weight");
        lw.attn_output = require_tensor(pool, p + "attn_output.weight");
        if (has_tensor(pool, p + "attn_v.weight")) {
            lw.attn_v = require_tensor(pool, p + "attn_v.weight");
        }
        if (has_tensor(pool, p + "layer_output_scale.weight")) {
            const auto* tv = pool.find_tensor(p + "layer_output_scale.weight");
            const auto* base = static_cast<const std::uint8_t*>(pool.buffer().contents()) +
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

    prefill_runner_ = std::make_unique<Gemma4PrefillRunner>(
        cfg_, kernels_, paged_attn_, opts.max_chunk_tokens, ledger, device_.handle(),
        rope_freqs_);

    allocated_chunk_tokens_ = opts.max_chunk_tokens;
}

Gemma4Runner::~Gemma4Runner() {
    for (int i = 0; i < 2; ++i) {
        if (pending_decode_cmd_[i] != nullptr) {
            kernels_.release_command_buffer(pending_decode_cmd_[i]);
            pending_decode_cmd_[i] = nullptr;
        }
    }
}

ActivePrefixState Gemma4Runner::create_prefix_state(
    std::uint32_t max_seq_len, metal::KvQuantType kv_type) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = 256;
    st.kv_type = kv_type;
    st.attn_cfg = cfg_.padded_attn_config(cfg_.n_layers > 0 ? 0 : 0, kv_type);
    st.max_pages = (max_seq_len + st.page_tokens - 1u) / st.page_tokens;
    if (st.max_pages == 0) st.max_pages = 1;

    st.page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) pt[p] = p;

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

void Gemma4Runner::scale_embeddings(void* enc, std::uint32_t n_tokens) {
    // Gemma scaled word embeddings: embd * sqrt(d_model), via
    // residual_add(a = zero, b = embd, scale = sqrt(d_model)).
    kernels_.encode_residual_add(
        enc, prefill_runner_->zero_buffer(), prefill_runner_->zero_offset(),
        prefill_runner_->hidden_buffer(), prefill_runner_->hidden_offset(),
        prefill_runner_->hidden_buffer(), prefill_runner_->hidden_offset(),
        n_tokens * cfg_.d_model, std::sqrt(static_cast<float>(cfg_.d_model)), true);
}

void Gemma4Runner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    last_h_in_verify_ = false;
    void* sb = prefill_runner_->hidden_buffer();
    const std::size_t row_off = prefill_runner_->hidden_offset() +
        static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    kernels_.encode_rmsnorm(cmd_buf, sb, row_off,
                            output_norm_.mtl_buffer, output_norm_.offset,
                            sb, prefill_runner_->norm_offset(),
                            1, cfg_.d_model, cfg_.rms_norm_eps,
                            0.0f, true, false, true);
    encode_linear(kernels_, cmd_buf, output_weight_,
                  sb, prefill_runner_->norm_offset(),
                  sb, prefill_runner_->logits_offset(),
                  1, true, false);
    if (cfg_.final_logit_softcapping > 0.0f) {
        // The GEMV just wrote the logits; an in-place elementwise pass must
        // not run until those writes are visible.
        kernels_.encode_barrier(cmd_buf);
        kernels_.encode_softcap(cmd_buf,
                                sb, prefill_runner_->logits_offset(),
                                cfg_.vocab_size, cfg_.final_logit_softcapping, false);
    }
}

PrefillStats Gemma4Runner::prefill(std::span<const std::int32_t> tokens,
                                   ActivePrefixState& state,
                                   std::uint32_t start_pos,
                                   bool prefill_math) {
    if (tokens.empty()) return {};
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Gemma4Runner::prefill: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    while (offset < total) {
        const std::uint32_t chunk_n =
            std::min(prefill_runner_->max_chunk_tokens(), total - offset);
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
                                     chunk_n, cfg_.d_model, true);
        scale_embeddings(enc, chunk_n);
        ActivationChunk act{prefill_runner_->hidden_buffer(),
                            prefill_runner_->hidden_offset(),
                            chunk_n, start_pos + offset, cfg_.d_model,
                            prefill_math};
        // Opt-in per-layer hidden dumps (#49): split the chunk command buffer
        // at layer boundaries only while diagnosing, and blit the aliased
        // scratch out to a host-visible buffer before reading it. Off by
        // default; results are unchanged.
        const bool dump_hidden = StageProfiler::instance().wants_dump("hidden");
        auto dump_scratch = [&](const std::string& tag, std::size_t offset,
                                std::size_t elements, bool src_is_f16) {
            kernels_.end_compute_encoder(enc);
            const std::size_t bytes = elements * (src_is_f16 ? 2u : 4u);
            const auto host = kernels_.readback(cmd, prefill_runner_->hidden_buffer(),
                                               offset, bytes);
            StageProfiler::instance().dump("hidden", tag, host.data(), elements,
                                           src_is_f16);
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        };
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state)
                      .updated_activations;
            if (dump_hidden) {
                dump_scratch(stage_tag(chunk_n, start_pos + offset, l),
                             prefill_runner_->hidden_offset(), chunk_n * cfg_.d_model,
                             true);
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

std::span<const metal::TopKCandidate> Gemma4Runner::decode_step(
    std::int32_t token_id, std::uint32_t pos, ActivePrefixState& state,
    std::uint32_t top_k) {
    if (pos >= state.max_seq_len()) {
        throw std::runtime_error("Gemma4Runner::decode_step: position exceeds capacity");
    }
    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    const std::uint32_t slot = decode_slot_ & 1u;
    const std::uint32_t next_slot = slot ^ 1u;
    decode_slot_ = next_slot;
    auto* ids = static_cast<std::uint32_t*>(prefill_runner_->token_ids_ptr());
    ids[0] = static_cast<std::uint32_t>(token_id);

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
                                 1u, cfg_.d_model, true);
    scale_embeddings(enc, 1u);
    ActivationChunk act{prefill_runner_->hidden_buffer(),
                        prefill_runner_->hidden_offset(), 1u, pos, cfg_.d_model};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state)
                  .updated_activations;
    }
    run_lm_head(enc, 0u);
    const std::uint32_t k = std::clamp<std::uint32_t>(
        top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    kernels_.encode_topk(enc,
                         prefill_runner_->logits_buffer(), prefill_runner_->logits_offset(),
                         prefill_runner_->topk_out_buffer(slot),
                         prefill_runner_->topk_out_offset(slot),
                         prefill_runner_->topk_scratch_buffer(),
                         prefill_runner_->topk_scratch_offset(),
                         cfg_.vocab_size, k, false);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_async(cmd);
    if (pending_decode_cmd_[next_slot] == nullptr) {
        pending_decode_cmd_[next_slot] = kernels_.new_command_buffer();
    }
    kernels_.wait_completed(cmd);
    state.current_seq_len = pos + 1u;

    const auto* ptr = prefill_runner_->topk_out_ptr(slot);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

Gemma4VerifyResult Gemma4Runner::verify_batch(std::span<const std::int32_t> tokens,
                                              ActivePrefixState& state,
                                              std::uint32_t start_pos) {
    const std::uint32_t m = static_cast<std::uint32_t>(tokens.size());
    if (m == 0 || m > 5) {
        throw std::invalid_argument("Gemma4Runner::verify_batch: row count must be in [1, 5]");
    }
    if (m > allocated_chunk_tokens_) {
        throw std::invalid_argument(
            "Gemma4Runner::verify_batch: rows exceed allocated chunk tokens");
    }
    if (start_pos + m > state.max_seq_len()) {
        throw std::runtime_error("Gemma4Runner::verify_batch: sequence exceeds capacity");
    }
    auto* ids = static_cast<std::uint32_t*>(prefill_runner_->token_ids_ptr());
    for (std::uint32_t i = 0; i < m; ++i) ids[i] = static_cast<std::uint32_t>(tokens[i]);

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    kernels_.encode_embed_lookup(enc, token_embd_.qtype,
                                 token_embd_.mtl_buffer, token_embd_.offset,
                                 prefill_runner_->token_ids_buffer(),
                                 prefill_runner_->token_ids_offset(),
                                 prefill_runner_->hidden_buffer(),
                                 prefill_runner_->hidden_offset(),
                                 m, cfg_.d_model, true);
    scale_embeddings(enc, m);
    ActivationChunk act{prefill_runner_->hidden_buffer(),
                        prefill_runner_->hidden_offset(), m, start_pos, cfg_.d_model};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state).updated_activations;
    }
    // Per-row post-final-norm hidden (h_nextn) doubles as the LM-head input.
    void* sb = prefill_runner_->hidden_buffer();
    kernels_.encode_rmsnorm(enc, sb, prefill_runner_->hidden_offset(),
                            output_norm_.mtl_buffer, output_norm_.offset,
                            prefill_runner_->verify_h_buffer(),
                            prefill_runner_->verify_h_offset(),
                            m, cfg_.d_model, cfg_.rms_norm_eps,
                            0.0f, true, false, true);
    encode_linear(kernels_, enc, output_weight_,
                  prefill_runner_->verify_h_buffer(),
                  prefill_runner_->verify_h_offset(),
                  prefill_runner_->verify_logits_buffer(),
                  prefill_runner_->verify_logits_offset(),
                  m, true, false);
    if (cfg_.final_logit_softcapping > 0.0f) {
        kernels_.encode_barrier(enc);
        kernels_.encode_softcap(enc, prefill_runner_->verify_logits_buffer(),
                                prefill_runner_->verify_logits_offset(),
                                m * cfg_.vocab_size, cfg_.final_logit_softcapping, false);
    }
    for (std::uint32_t r = 0; r < m; ++r) {
        kernels_.encode_topk(enc,
                             prefill_runner_->verify_logits_buffer(),
                             prefill_runner_->verify_logits_offset() +
                                 static_cast<std::size_t>(r) * cfg_.vocab_size * sizeof(float),
                             prefill_runner_->verify_topk_buffer(),
                             prefill_runner_->verify_topk_offset() +
                                 static_cast<std::size_t>(r) * sizeof(metal::TopKCandidate),
                             prefill_runner_->topk_scratch_buffer(),
                             prefill_runner_->topk_scratch_offset(),
                             cfg_.vocab_size, 1u, false);
    }
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    ++verify_command_buffers_;
    state.current_seq_len = start_pos + m;
    last_h_in_verify_ = true;
    last_verify_rows_ = m;

    Gemma4VerifyResult res;
    res.row_argmax.resize(m);
    res.row_h_nextn_f16.resize(m);
    const auto* cands = prefill_runner_->verify_topk_ptr();
    const auto* h_ptr = prefill_runner_->verify_h_ptr();
    for (std::uint32_t r = 0; r < m; ++r) {
        res.row_argmax[r] = static_cast<std::int32_t>(cands[r].token_id);
        res.row_h_nextn_f16[r].assign(h_ptr + static_cast<std::size_t>(r) * cfg_.d_model,
                                      h_ptr + static_cast<std::size_t>(r + 1) * cfg_.d_model);
    }
    return res;
}

std::vector<std::uint16_t> Gemma4Runner::last_h_nextn_f16() const {
    if (last_h_in_verify_) {
        // Rows are known only to the last verify_batch caller; the most
        // recent row is the last one written.
        const auto* h_ptr = prefill_runner_->verify_h_ptr();
        // Row count is tracked by the caller-visible result; use the final
        // row of the most recent (<=5-row) pass via stored row count below.
        const std::uint32_t rows = last_verify_rows_;
        if (rows == 0) return {};
        const std::uint32_t last = rows - 1;
        return std::vector<std::uint16_t>(
            h_ptr + static_cast<std::size_t>(last) * cfg_.d_model,
            h_ptr + static_cast<std::size_t>(last + 1) * cfg_.d_model);
    }
    const auto* base = static_cast<const std::uint8_t*>(
        prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() + prefill_runner_->norm_offset();
    const auto* row = reinterpret_cast<const std::uint16_t*>(base);
    return std::vector<std::uint16_t>(row, row + cfg_.d_model);
}

std::vector<float> Gemma4Runner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                 ActivePrefixState& state,
                                                 std::uint32_t start_pos) {
    if (tokens.empty()) throw std::invalid_argument("Gemma4Runner::eval_logits_f32: empty tokens");
    prefill(tokens, state, start_pos);
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t rem = total % prefill_runner_->max_chunk_tokens();
    const std::uint32_t last_row =
        (rem == 0 ? prefill_runner_->max_chunk_tokens() : rem) - 1u;
    void* cmd = kernels_.new_command_buffer();
    // One encoder for the whole LM head so the barrier before softcapping
    // orders it against the projection that wrote the logits.
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, last_row);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() + prefill_runner_->logits_offset());
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

WarmPrefillResult Gemma4Runner::prefill_warm(std::span<const std::int32_t> tokens,
                                             Gemma4PrefixPool& pool,
                                             ActivePrefixState& state,
                                             const WarmPrefillOptions& opts) {
    if (tokens.empty()) return {};
    if (tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Gemma4Runner::prefill_warm: sequence exceeds capacity");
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
        throw std::runtime_error("Gemma4Runner::prefill_warm: page_table exceeds capacity");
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
                abort_cp = pool.capture_checkpoint(state, CheckpointKind::AbortBoundary,
                                                   pos, opts.branch_id);
            }
            cache.abort_branch_write(plan.pin_handle, tokens.subspan(0, pos), plan,
                                     opts.branch_id, std::move(abort_cp));
            state.current_seq_len = pos;
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return WarmPrefillResult{cache_n, pos - cache_n, ms, ms, restore_ms, restored,
                                     true, static_cast<std::uint32_t>(captured.size())};
        }
        std::uint32_t next_stop = std::min(total, pos + prefill_runner_->max_chunk_tokens());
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
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::SystemBoundary, pos, opts.branch_id));
        } else if (periodic > 0 && (pos % periodic) == 0 && pos < total) {
            captured.push_back(pool.capture_checkpoint(
                state, CheckpointKind::Periodic, pos, opts.branch_id));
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

std::vector<float> Gemma4Runner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                      Gemma4PrefixPool& pool,
                                                      ActivePrefixState& state,
                                                      const WarmPrefillOptions& opts,
                                                      WarmPrefillResult* out_result) {
    if (tokens.empty()) {
        throw std::invalid_argument("Gemma4Runner::eval_logits_f32_warm: empty tokens");
    }
    const WarmPrefillResult res = prefill_warm(tokens, pool, state, opts);
    if (out_result != nullptr) *out_result = res;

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
        // This is a decode-sized continuation over KV written by decode_step,
        // so use the small-M arithmetic that matches decode rather than the
        // uniform prefill path.
        prefill(tokens.subspan(rem_start, rem_n), state, rem_start,
                /*prefill_math=*/false);
        const std::uint32_t chunk_rem = rem_n % prefill_runner_->max_chunk_tokens();
        last_row = (chunk_rem == 0 ? prefill_runner_->max_chunk_tokens() : chunk_rem) - 1u;
    } else {
        const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t periodic = pool.cache().config().periodic_checkpoint_interval;
        std::uint32_t pos = res.cache_n;
        std::uint32_t last_chunk_n = 1;
        while (pos < total) {
            std::uint32_t next_stop =
                std::min(total, pos + prefill_runner_->max_chunk_tokens());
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
    // One encoder for the whole LM head so the barrier before softcapping
    // orders it against the projection that wrote the logits.
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, last_row);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
    const auto* logits_ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() + prefill_runner_->logits_offset());
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

} // namespace m1infer::core
