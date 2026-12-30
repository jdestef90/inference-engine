#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/prefix_pool.hpp>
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
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace m1infer::core {

namespace {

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
    void* pt_buf = active_prefix_state.page_table_for(kv);
    const std::uint32_t kv_len = activation_chunk.start_pos + M;
    const std::size_t q_row_bytes =
        static_cast<std::size_t>(cfg_.n_q_heads) * d_head * sizeof(std::uint16_t);
    const std::size_t kv_row_bytes =
        static_cast<std::size_t>(n_kv) * d_head * sizeof(std::uint16_t);
    if (kv.is_swa_ring) {
        // Keep each SWA ring write inside a single logical page so a chunk
        // crossing a page boundary never overwrites live window tokens.
        for (std::uint32_t off = 0; off < M;) {
            const std::uint32_t sub_start = activation_chunk.start_pos + off;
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
        paged_attn_.append_kv_offset(cmd_buf, attn_cfg, sb, off_k_, sb, off_v_,
                                     kv.k_buf(), kv.v_buf(), pt_buf,
                                     activation_chunk.start_pos, M);
        paged_attn_.forward_offset_split_auto(cmd_buf, attn_cfg, sb, off_q_,
                                              kv.k_buf(), kv.v_buf(), pt_buf,
                                              sb, off_attn_out_,
                                              activation_chunk.start_pos, M, kv_len, prefill_math);
    }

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

namespace {

PrefixPoolPolicy gemma4_pool_policy(const Gemma4Config& cfg,
                                    metal::KvQuantType kv_type) {
    const std::uint64_t global_page_bytes = cfg.global_page_stride_bytes(kv_type);
    PrefixPoolPolicy policy;
    policy.page_tokens = kDefaultKvPageTokens;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_swa(l)) {
            const std::uint64_t row_bytes = metal::kv_row_bytes(kv_type, cfg.head_dim(l));
            const std::uint64_t cp_bytes =
                static_cast<std::uint64_t>(cfg.sliding_window) * cfg.n_kv_heads(l) * row_bytes *
                2ULL;
            policy.layers.push_back(
                {l, LayerStateKind::OpaqueCheckpointState, 0, cfg.sliding_window, cp_bytes});
        } else {
            policy.layers.push_back(
                {l, LayerStateKind::PagedGlobalKV, 2ULL * global_page_bytes, 0, 0});
        }
    }
    policy.kv_layers = cfg.n_global_layers();
    policy.opaque_layers = cfg.n_swa_layers();
    policy.store_kv_quant = kv_type == metal::KvQuantType::F16
                                ? PrefixKvQuant::F16
                                : (kv_type == metal::KvQuantType::Q4_0 ? PrefixKvQuant::Q4_0
                                                                       : PrefixKvQuant::Q8_0);
    return policy;
}

std::uint64_t gemma4_kv_ledger_bytes(const Gemma4Config& cfg,
                                     metal::KvQuantType kv_type,
                                     std::uint32_t max_pool_pages) {
    return static_cast<std::uint64_t>(cfg.n_global_layers()) * 2ULL *
           static_cast<std::uint64_t>(std::max<std::uint32_t>(1, max_pool_pages)) *
           cfg.global_page_stride_bytes(kv_type);
}

} // namespace

Gemma4PrefixPool::Gemma4PrefixPool(const Gemma4Config& cfg,
                                   MemoryLedger& ledger,
                                   std::uint32_t max_pool_pages,
                                   std::uint64_t max_ram_bytes,
                                   metal::KvQuantType kv_type,
                                   PrefixSpillCallback spill_cb)
    : PrefixPool(&ledger,
                 max_pool_pages,
                 kv_type,
                 cfg.global_page_stride_bytes(kv_type),
                 gemma4_kv_ledger_bytes(cfg, kv_type, max_pool_pages),
                 max_ram_bytes,
                 gemma4_pool_policy(cfg, kv_type),
                 std::move(spill_cb))
    , cfg_(cfg) {
    layer_cfgs_.reserve(cfg_.n_layers);
    global_kv_index_.assign(cfg_.n_layers, 0);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto acfg = cfg_.padded_attn_config(l, kv_type_);
        layer_cfgs_.push_back(acfg);
        if (!cfg_.is_swa(l)) {
            global_kv_index_[l] = global_layer_cfgs_.size();
            global_layer_cfgs_.push_back(acfg);
        }
    }
    allocate_contiguous_backing(
        cfg_.n_global_layers(),
        static_cast<std::uint64_t>(max_pool_pages_) * page_bytes_per_layer_);
}

Gemma4PrefixPool::~Gemma4PrefixPool() { release(); }

void Gemma4PrefixPool::copy_kv_page(std::uint32_t src_pid,
                                    std::uint32_t dst_pid,
                                    std::uint32_t valid_tokens) {
    if (src_pid >= max_pool_pages_ || dst_pid >= max_pool_pages_) {
        throw std::out_of_range("Gemma4PrefixPool: physical page ID exceeds pool capacity");
    }
    for (std::size_t i = 0; i < k_pools_.size(); ++i) {
        const auto& acfg = global_layer_cfgs_[i];
        const std::size_t row_bytes = metal::kv_row_bytes(kv_type_, acfg.d_head);
        const std::size_t head_stride =
            static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
        const std::size_t copy_bytes = static_cast<std::size_t>(valid_tokens) * row_bytes;
        auto* k_base = static_cast<std::uint8_t*>(k_pools_[i].contents());
        auto* v_base = static_cast<std::uint8_t*>(v_pools_[i].contents());
        for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
            const std::size_t src_off =
                static_cast<std::size_t>(src_pid) * page_bytes_per_layer_ + h * head_stride;
            const std::size_t dst_off =
                static_cast<std::size_t>(dst_pid) * page_bytes_per_layer_ + h * head_stride;
            std::memcpy(k_base + dst_off, k_base + src_off, copy_bytes);
            std::memcpy(v_base + dst_off, v_base + src_off, copy_bytes);
        }
    }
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

    const std::uint32_t ring_pages = cfg_.swa_ring_pages();
    const std::uint32_t swa_stride = cfg_.swa_page_stride_bytes(kv_type_);
    const std::size_t swa_ring_bytes = static_cast<std::size_t>(ring_pages) * swa_stride;
    if (cfg_.n_swa_layers() > 0) {
        st.swa_page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
        auto* swa_pt = static_cast<std::uint32_t*>(st.swa_page_table_buf.contents());
        for (std::uint32_t p = 0; p < st.max_pages; ++p) swa_pt[p] = p % ring_pages;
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
            kv.k_pages = metal::ZeroCopyBuffer(swa_ring_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(swa_ring_bytes);
        } else {
            const std::size_t g_idx = global_kv_index_[l];
            kv.k_pages_mtl = k_pools_[g_idx].native_buffer();
            kv.v_pages_mtl = v_pools_[g_idx].native_buffer();
        }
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
        if (kv.k_pages.size() > 0) {
            return static_cast<std::uint8_t*>(kv.k_pages.contents());
        }
        return static_cast<std::uint8_t*>(k_pools_[global_kv_index_[layer]].contents());
    }
    if (kv.v_pages.size() > 0) {
        return static_cast<std::uint8_t*>(kv.v_pages.contents());
    }
    return static_cast<std::uint8_t*>(v_pools_[global_kv_index_[layer]].contents());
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

    std::uint64_t total = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (!cfg_.is_swa(l)) continue;
        const auto& acfg = layer_cfgs_[l];
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        const std::uint32_t* pt = state.page_table_data_for(kv);
        const std::size_t layer_stride = acfg.page_stride_bytes;
        const std::size_t row_bytes = metal::kv_row_bytes(kv_type_, acfg.d_head);
        const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
        std::vector<std::uint8_t> blob;
        blob.reserve(static_cast<std::size_t>(n_tok) * acfg.n_kv_heads * row_bytes * 2);
        const std::uint8_t* kbase = layer_base(state, true, l);
        const std::uint8_t* vbase = layer_base(state, false, l);
        for (std::uint32_t t = begin; t < token_pos; ++t) {
            const std::uint32_t phys = pt[t / acfg.page_tokens];
            const std::size_t tok_off = static_cast<std::size_t>(t % acfg.page_tokens) * row_bytes;
            for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
                const std::size_t off = static_cast<std::size_t>(phys) * layer_stride +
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

    std::size_t blob_idx = 0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (!cfg_.is_swa(l)) continue;
        const auto& acfg = layer_cfgs_[l];
        const auto& kv = state.attn_kv[state.layer_state_index[l]];
        const std::uint32_t* pt = state.page_table_data_for(kv);
        const std::size_t layer_stride = acfg.page_stride_bytes;
        const std::size_t row_bytes = metal::kv_row_bytes(kv_type_, acfg.d_head);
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
                const std::size_t off = static_cast<std::size_t>(phys) * layer_stride +
                                        static_cast<std::size_t>(h) * head_stride + tok_off;
                std::memcpy(kbase + off, src, row_bytes);
                src += row_bytes;
                std::memcpy(vbase + off, src, row_bytes);
                src += row_bytes;
            }
        }
    }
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
    , owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts)))
    , shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                 : *owned_shader_runtime_)
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , prefill_cmd_budget_(opts.prefill_cmd_buf_budget_ms, opts.prefill_max_layers_per_cmd) {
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

    const std::uint32_t ring_pages = cfg_.swa_ring_pages();
    const std::size_t swa_pool_bytes =
        static_cast<std::size_t>(ring_pages) * cfg_.swa_page_stride_bytes(kv_type);
    const std::size_t global_pool_bytes =
        static_cast<std::size_t>(st.max_pages) * cfg_.global_page_stride_bytes(kv_type);
    if (cfg_.n_swa_layers() > 0) {
        st.swa_page_table_buf = metal::ZeroCopyBuffer(st.max_pages * sizeof(std::uint32_t));
        auto* swa_pt = static_cast<std::uint32_t*>(st.swa_page_table_buf.contents());
        for (std::uint32_t p = 0; p < st.max_pages; ++p) swa_pt[p] = p % ring_pages;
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
                                   bool prefill_math,
                                   const std::function<bool()>& should_abort) {
    if (tokens.empty()) return {};
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Gemma4Runner::prefill: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    std::uint64_t cmd_buffers_submitted = 0;
    bool aborted = false;
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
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
        if (prof.enabled()) {
            // Attribute GPU completion time: end the encoder and wait before
            // the lap so the next stage starts clean. Inert unless profiling.
            kernels_.end_compute_encoder(enc);
            kernels_.commit_and_wait(cmd);
            ++cmd_buffers_submitted;
            prof.lap("prefill.embed");
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        }
        ActivationChunk act{prefill_runner_->hidden_buffer(),
                            prefill_runner_->hidden_offset(),
                            chunk_n, start_pos + offset, cfg_.d_model,
                            prefill_math};
        // Opt-in per-layer hidden dumps (#49): split the chunk command buffer
        // at layer boundaries only while diagnosing, and blit the aliased
        // scratch out to a host-visible buffer before reading it. Off by
        // default; results are unchanged.
        const bool dump_hidden = prof.wants_dump("hidden");
        std::uint32_t batch_limit = prefill_cmd_budget_.next_layer_batch(cfg_.n_layers, chunk_n);
        std::uint32_t layers_in_batch = 0;
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state)
                      .updated_activations;
            ++layers_in_batch;
            if (prof.diagnosing()) {
                kernels_.end_compute_encoder(enc);
                const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                ++cmd_buffers_submitted;
                if (prof.enabled()) {
                    prof.lap_gpu("prefill.L" + std::to_string(l) +
                                     (cfg_.is_swa(l) ? ".attn_swa" : ".attn"),
                                 gpu_ms);
                }
                if (dump_hidden) {
                    void* blit = kernels_.new_command_buffer();
                    const std::size_t elements = chunk_n * cfg_.d_model;
                    const auto host = kernels_.readback(
                        blit, prefill_runner_->hidden_buffer(),
                        prefill_runner_->hidden_offset(), elements * 2u);
                    prof.dump("hidden",
                              stage_tag(chunk_n, start_pos + offset, l),
                              host.data(), elements, true);
                }
                cmd = kernels_.new_command_buffer();
                enc = kernels_.begin_compute_encoder(cmd);
                layers_in_batch = 0;
            } else if (layers_in_batch >= batch_limit) {
                kernels_.end_compute_encoder(enc);
                const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                ++cmd_buffers_submitted;
                prefill_cmd_budget_.record_batch(layers_in_batch, chunk_n, gpu_ms);
                cmd = nullptr;
                enc = nullptr;
                layers_in_batch = 0;
                if (l + 1 < cfg_.n_layers) {
                    if (should_abort && should_abort()) {
                        aborted = true;
                        break;
                    }
                    batch_limit = prefill_cmd_budget_.next_layer_batch(
                        cfg_.n_layers - (l + 1), chunk_n);
                    cmd = kernels_.new_command_buffer();
                    enc = kernels_.begin_compute_encoder(cmd);
                }
            }
        }
        if (cmd != nullptr) {
            kernels_.end_compute_encoder(enc);
            kernels_.commit_and_wait(cmd);
            ++cmd_buffers_submitted;
        }
        if (aborted) {
            break;
        }
        offset += chunk_n;
    }
    state.current_seq_len = start_pos + offset;
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return PrefillStats{offset, ms, cmd_buffers_submitted, aborted};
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
    StageProfiler& prof = StageProfiler::instance();
    double layer_gpu_ms = 0.0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state)
                  .updated_activations;
        if (prof.diagnosing()) {
            kernels_.end_compute_encoder(enc);
            const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
            layer_gpu_ms += gpu_ms;
            if (prof.enabled()) {
                prof.lap_gpu("decode.L" + std::to_string(l) +
                                 (cfg_.is_swa(l) ? ".attn_swa" : ".attn"),
                             gpu_ms);
            }
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        }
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
    if (prof.enabled()) {
        // The per-layer laps above already waited each layer; this final wait
        // covers the LM head and top-k. Keep the aggregate decode.gpu row so
        // the whole-token GPU span stays comparable with earlier reports.
        const double tail_ms = kernels_.wait_completed_gpu_ms(cmd);
        prof.lap_gpu("decode.lm_head", tail_ms);
        prof.lap_gpu("decode.gpu", layer_gpu_ms + tail_ms);
    } else {
        kernels_.wait_completed(cmd);
    }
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
    StageProfiler& prof = StageProfiler::instance();
    double layer_gpu_ms = 0.0;
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        act = prefill_runner_->run_layer_stage(enc, act, layers_[l], state).updated_activations;
        if (prof.enabled()) {
            kernels_.end_compute_encoder(enc);
            const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
            layer_gpu_ms += gpu_ms;
            prof.lap_gpu("mtp.verify.L" + std::to_string(l) +
                             (cfg_.is_swa(l) ? ".attn_swa" : ".attn"),
                         gpu_ms);
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_compute_encoder(cmd);
        }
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
    if (prof.enabled()) {
        const double tail_ms = kernels_.commit_and_wait_gpu_ms(cmd);
        prof.lap_gpu("mtp.verify.lm_head", tail_ms);
        prof.lap_gpu("mtp.verify_gpu", layer_gpu_ms + tail_ms);
    } else {
        kernels_.commit_and_wait(cmd);
    }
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
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    return run_warm_turn(*this, pool, tokens, state, opts, policy);
}

std::vector<float> Gemma4Runner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                      Gemma4PrefixPool& pool,
                                                      ActivePrefixState& state,
                                                      const WarmPrefillOptions& opts,
                                                      WarmPrefillResult* out_result) {
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    policy.aborted_returns_empty = false;
    policy.reset_on_miss_eval = false;
    policy.dump_logits = false;
    return run_eval_logits_warm(*this, pool, tokens, state, opts, out_result, policy);
}

void Gemma4Runner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cmd = kernels_.new_command_buffer();
    // One encoder for the whole LM head so the barrier before softcapping
    // orders it against the projection that wrote the logits.
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, token_row_idx);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
}

const float* Gemma4Runner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() + prefill_runner_->logits_offset());
}

} // namespace m1infer::core
