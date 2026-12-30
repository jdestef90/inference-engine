#include <m1infer/core/qwen4exp_attention.hpp>

#include "qwen4exp_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace m1infer::core {

namespace {

// Queries are scored and selected in tiles so the score matrix stays bounded
// by tile * n_blocks instead of chunk * n_blocks.
constexpr std::uint32_t kIndexerQueryTile = 8;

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

std::size_t Qwen4ExpFullAttentionLayer::required_scratch_bytes(
    const Qwen4ExpConfig& cfg,
    std::uint32_t max_chunk_tokens) {
    const std::size_t M = std::max<std::uint32_t>(1, max_chunk_tokens);
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_dim = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.n_kv_heads) * cfg.d_head;
    const std::size_t idx_dim =
        static_cast<std::size_t>(cfg.indexer_head_count) * cfg.indexer_key_length;
    const std::size_t idx_k_dim = cfg.indexer_key_length;

    std::size_t cur = 0;
    cur = align256(cur + M * cfg.d_model * f16);
    cur = align256(cur + M * 2u * q_dim * f16);
    cur = align256(cur + M * q_dim * f16);
    cur = align256(cur + M * q_dim * f16);
    cur = align256(cur + M * kv_dim * f16);
    cur = align256(cur + M * kv_dim * f16);
    cur = align256(cur + M * q_dim * f16);
    cur = align256(cur + M * cfg.d_model * f16);
    cur = align256(cur + M * cfg.d_model * f16);
    cur = align256(cur + M * idx_dim * sizeof(float));
    cur = align256(cur + M * idx_k_dim * sizeof(float));
    return std::max<std::size_t>(cur, 256);
}

Qwen4ExpFullAttentionLayer::Qwen4ExpFullAttentionLayer(const Qwen4ExpConfig& cfg,
                                                       metal::DenseKernels& kernels,
                                                       metal::PagedAttention& paged_attn,
                                                       const Qwen4ExpAttentionOptions& opts)
    : cfg_(cfg)
    , kernels_(kernels)
    , paged_attn_(paged_attn)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , pre_norm_(opts.pre_norm)
    , residual_add_(opts.residual_add) {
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
    const std::size_t idx_dim =
        static_cast<std::size_t>(cfg_.indexer_head_count) * cfg_.indexer_key_length;
    const std::size_t idx_k_dim = cfg_.indexer_key_length;

    std::size_t cur = 0;
    auto take = [&](std::size_t n) {
        const std::size_t at = cur;
        cur = align256(cur + n);
        return at;
    };
    const std::size_t l_norm = take(M * cfg_.d_model * f16);
    const std::size_t l_q_gate = take(M * 2u * q_dim * f16);
    const std::size_t l_q = take(M * q_dim * f16);
    const std::size_t l_gate = take(M * q_dim * f16);
    const std::size_t l_k = take(M * kv_dim * f16);
    const std::size_t l_v = take(M * kv_dim * f16);
    const std::size_t l_attn_out = take(M * q_dim * f16);
    const std::size_t l_proj = take(M * cfg_.d_model * f16);
    const std::size_t l_idx_bf16 = take(M * cfg_.d_model * f16);
    const std::size_t l_idx_q = take(M * idx_dim * sizeof(float));
    const std::size_t l_idx_k = take(M * idx_k_dim * sizeof(float));
    const std::size_t total_bytes = std::max<std::size_t>(cur, 256);

    if (opts.external_scratch != nullptr) {
        if (opts.external_scratch_bytes < total_bytes) {
            throw std::invalid_argument(
                "Qwen4ExpFullAttentionLayer: external_scratch_bytes is smaller than required");
        }
        scratch_buf_ = opts.external_scratch;
        scratch_base_ = opts.external_scratch_offset;
        owned_scratch_bytes_ = 0;
    } else {
        scratch_ = metal::ZeroCopyBuffer(total_bytes);
        scratch_buf_ = scratch_.native_buffer();
        scratch_base_ = 0;
        owned_scratch_bytes_ = scratch_.size();
    }
    off_norm_ = scratch_base_ + l_norm;
    off_q_gate_ = scratch_base_ + l_q_gate;
    off_q_ = scratch_base_ + l_q;
    off_gate_ = scratch_base_ + l_gate;
    off_k_ = scratch_base_ + l_k;
    off_v_ = scratch_base_ + l_v;
    off_attn_out_ = scratch_base_ + l_attn_out;
    off_proj_ = scratch_base_ + l_proj;
    off_idx_bf16_ = scratch_base_ + l_idx_bf16;
    off_idx_q_ = scratch_base_ + l_idx_q;
    off_idx_k_ = scratch_base_ + l_idx_k;
}

Qwen4ExpFullAttentionLayer::~Qwen4ExpFullAttentionLayer() = default;

std::vector<std::uint32_t> Qwen4ExpFullAttentionLayer::run(
    void* cmd_buf,
    const ActivationChunk& chunk,
    const LayerWeightsView& weights,
    const Qwen4ExpKvPages& kv) {
    return run_impl(cmd_buf, chunk, weights, kv, nullptr);
}

std::vector<std::uint32_t> Qwen4ExpFullAttentionLayer::run(
    void* cmd_buf,
    const ActivationChunk& chunk,
    const LayerWeightsView& weights,
    const Qwen4ExpKvPages& kv,
    const Qwen4ExpIndexerContext& indexer) {
    return run_impl(cmd_buf, chunk, weights, kv, &indexer);
}

std::vector<std::uint32_t> Qwen4ExpFullAttentionLayer::run_impl(
    void* cmd_buf,
    const ActivationChunk& chunk,
    const LayerWeightsView& weights,
    const Qwen4ExpKvPages& kv,
    const Qwen4ExpIndexerContext* indexer) {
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

    if (pre_norm_) require_tensor_1d(weights.attn_norm, cfg_.d_model, "attn_norm.weight");
    require_tensor_2d(weights.attn_q, cfg_.d_model, 2u * q_dim, "attn_q.weight");
    require_tensor_2d(weights.attn_k, cfg_.d_model, kv_dim, "attn_k.weight");
    require_tensor_2d(weights.attn_v, cfg_.d_model, kv_dim, "attn_v.weight");
    require_tensor_2d(weights.attn_output, q_dim, cfg_.d_model, "attn_output.weight");
    require_tensor_1d(weights.attn_q_norm, cfg_.d_head, "attn_q_norm.weight");
    require_tensor_1d(weights.attn_k_norm, cfg_.d_head, "attn_k_norm.weight");

    const bool have_indexer = indexer != nullptr && indexer->kernel != nullptr &&
                              indexer->weights != nullptr && indexer->cache != nullptr;
    const std::uint32_t H = cfg_.indexer_head_count;
    const std::uint32_t D = cfg_.indexer_key_length;
    const std::uint32_t idx_dim = H * D;
    const std::uint32_t idx_k_dim = D; // one shared K head (MQA)
    const std::uint32_t cr = std::max<std::uint32_t>(1u, cfg_.compress_ratio(weights.layer_idx));
    const std::uint32_t kv_len = chunk.start_pos + M;
    const std::uint32_t n_blocks = (kv_len + cr - 1u) / cr;
    const std::uint32_t top_k = cfg_.indexer_top_k;

    if (have_indexer) {
        if (H == 0 || D == 0 || cfg_.indexer_top_k == 0) {
            throw std::invalid_argument(
                "Qwen4ExpFullAttentionLayer: indexer head count, key length and top-k must be > 0");
        }
        if (!indexer->weights->q_proj.valid() || !indexer->weights->k_proj.valid() ||
            indexer->weights->q_proj.rows != idx_dim ||
            indexer->weights->k_proj.rows != idx_k_dim ||
            indexer->weights->q_proj.cols != cfg_.d_model ||
            indexer->weights->k_proj.cols != cfg_.d_model) {
            throw std::invalid_argument(
                "Qwen4ExpFullAttentionLayer: indexer q_proj must be "
                "[heads*key_len, d_model] and k_proj [key_len, d_model] BF16 "
                "(one shared K head)");
        }
        require_tensor_1d(indexer->weights->q_norm, D, "indexer.q_norm.weight");
        require_tensor_1d(indexer->weights->k_norm, D, "indexer.k_norm.weight");
        if (indexer->cache->k_cache == nullptr ||
            chunk.start_pos + M > indexer->cache->capacity_tokens) {
            throw std::invalid_argument(
                "Qwen4ExpFullAttentionLayer: indexer K cache cannot hold KV positions up to " +
                std::to_string(chunk.start_pos + M));
        }
        if (!supports_sparse_indexer_kv(attn_cfg_.kv_type)) {
            throw std::invalid_argument(
                "Qwen4ExpFullAttentionLayer: the sparse indexer path requires F16 or Q8_0 KV");
        }
    }

    void* sb = scratch_buf_;
    void* x_buf = chunk.mtl_buffer;
    const std::size_t x_off = chunk.offset;

    // 1. Pre-attention RMSNorm + 2. Q(+gate) / K / V projections.
    // The trunk input is already normalized by the Hyper-Connection mixer
    // (pre_norm_ == false); on the standalone contract, fuse pre-norm into Q/K/V
    // for M = 1..8 when all projections support it and no sparse indexer needs
    // the materialized normalized input.
    const TensorSlice qkv_projs[3] = {weights.attn_q, weights.attn_k, weights.attn_v};
    const std::size_t qkv_y[3] = {off_q_gate_, off_k_, off_v_};
    const void* norm_buf = x_buf;
    std::size_t norm_off = x_off;
    if (pre_norm_ && indexer == nullptr && can_fuse_rmsnorm_linear(qkv_projs, 3, M)) {
        for (std::uint32_t i = 0; i < 3; ++i) {
            encode_rmsnorm_linear(kernels_, cmd_buf, qkv_projs[i], x_buf, x_off, weights.attn_norm,
                                  nullptr, 0, sb, qkv_y[i], M, cfg_.rms_norm_eps);
        }
    } else {
        if (pre_norm_) {
            kernels_.encode_rmsnorm(cmd_buf,
                                    x_buf, x_off,
                                    weights.attn_norm.mtl_buffer, weights.attn_norm.offset,
                                    sb, off_norm_,
                                    M, cfg_.d_model, cfg_.rms_norm_eps,
                                    /*weight_offset=*/0.0f,
                                    /*x_is_f16=*/true, /*weight_is_f16=*/false,
                                    /*out_is_f16=*/true);
            norm_buf = sb;
            norm_off = off_norm_;
            kernels_.encode_barrier_if_concurrent(cmd_buf);
        }

        // Q(+gate) / K / V share the normalized input: one fused dispatch on
        // decode, the sequential GEMVs on prefill.
        encode_linear_multi(kernels_, cmd_buf, qkv_projs, qkv_y, 3, sb, norm_buf, norm_off, M);
    }
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    // 3. Split the interleaved per-head [q, gate] rows.
    kernels_.encode_deinterleave_q_gate(cmd_buf,
                                       sb, off_q_gate_,
                                       sb, off_q_,
                                       sb, off_gate_,
                                       M, cfg_.n_q_heads, cfg_.d_head,
                                       /*io_is_f16=*/true);
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    // 4. Per-head Q and K RMSNorm (disjoint buffers; overlap concurrently).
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
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    // 5. Partial NeoX RoPE (disjoint buffers; overlap concurrently).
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
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    // 6. KV append.
    paged_attn_.append_kv_offset(cmd_buf, attn_cfg_,
                                sb, off_k_,
                                sb, off_v_,
                                kv.k_pages, kv.v_pages, kv.page_table,
                                chunk.start_pos, M);
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    // 7. Indexer K projection + cache append (every chunk: a later chunk that
    // crosses the top-k threshold still needs the full history), then selection
    // and sparse attention when the KV length exceeds the selection size.
    bool used_sparse = false;
    if (have_indexer) {
        metal::SparseIndexer& ix = *indexer->kernel;
        const Qwen4ExpIndexerWeights& iw = *indexer->weights;

        ix.encode_f16_to_bf16(cmd_buf, norm_buf, norm_off, sb, off_idx_bf16_,
                              M * cfg_.d_model);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        ix.encode_matmul_bf16_nt(cmd_buf, sb, off_idx_bf16_,
                                iw.k_proj.mtl_buffer, iw.k_proj.offset,
                                sb, off_idx_k_, M, idx_k_dim, cfg_.d_model);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        kernels_.encode_rmsnorm(cmd_buf,
                                sb, off_idx_k_,
                                iw.k_norm.mtl_buffer, iw.k_norm.offset,
                                sb, off_idx_k_,
                                M, D, cfg_.rms_norm_eps,
                                /*weight_offset=*/0.0f,
                                /*x_is_f16=*/false, /*weight_is_f16=*/false,
                                /*out_is_f16=*/false);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        ix.encode_f32_to_f16(cmd_buf, sb, off_idx_k_,
                            indexer->cache->k_cache,
                            static_cast<std::size_t>(chunk.start_pos) * idx_k_dim *
                                sizeof(std::uint16_t),
                            M * idx_k_dim);
        kernels_.encode_barrier_if_concurrent(cmd_buf);

        if (n_blocks > top_k) {
            const std::size_t scores_bytes =
                static_cast<std::size_t>(kIndexerQueryTile) * n_blocks * sizeof(float);
            const std::size_t selection_bytes =
                static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t);
            if (!idx_scores_.valid() || idx_scores_.size() < scores_bytes) {
                idx_scores_ = metal::ZeroCopyBuffer(scores_bytes);
            }
            if (!idx_selection_.valid() || idx_selection_.size() < selection_bytes) {
                idx_selection_ = metal::ZeroCopyBuffer(selection_bytes);
            }

            ix.encode_matmul_bf16_nt(cmd_buf, sb, off_idx_bf16_,
                                    iw.q_proj.mtl_buffer, iw.q_proj.offset,
                                    sb, off_idx_q_, M, idx_dim, cfg_.d_model);
            kernels_.encode_barrier_if_concurrent(cmd_buf);
            kernels_.encode_rmsnorm(cmd_buf,
                                    sb, off_idx_q_,
                                    iw.q_norm.mtl_buffer, iw.q_norm.offset,
                                    sb, off_idx_q_,
                                    M * H, D, cfg_.rms_norm_eps,
                                    /*weight_offset=*/0.0f,
                                    /*x_is_f16=*/false, /*weight_is_f16=*/false,
                                    /*out_is_f16=*/false);
            kernels_.encode_barrier_if_concurrent(cmd_buf);

            const float indexer_scale = 1.0f / std::sqrt(static_cast<float>(D));
            for (std::uint32_t t0 = 0; t0 < M; t0 += kIndexerQueryTile) {
                const std::uint32_t tn = std::min(kIndexerQueryTile, M - t0);
                ix.encode_scores(cmd_buf,
                                 sb, off_idx_q_ + static_cast<std::size_t>(t0) * idx_dim * sizeof(float),
                                 indexer->cache->k_cache, 0,
                                 idx_scores_.native_buffer(), 0,
                                 tn, kv_len, n_blocks, cr, H, D,
                                 chunk.start_pos + t0, indexer_scale);
                kernels_.encode_barrier_if_concurrent(cmd_buf);
                ix.encode_topk(cmd_buf,
                               idx_scores_.native_buffer(), 0,
                               idx_selection_.native_buffer(),
                               static_cast<std::size_t>(t0) * top_k * sizeof(std::uint32_t),
                               tn, n_blocks, top_k);
                kernels_.encode_barrier_if_concurrent(cmd_buf);
            }

            const float attn_scale = attn_cfg_.attn_scale != 0.0f
                                         ? attn_cfg_.attn_scale
                                         : 1.0f / std::sqrt(static_cast<float>(cfg_.d_head));
            if (attn_cfg_.kv_type == metal::KvQuantType::Q8_0 ||
                attn_cfg_.kv_type == metal::KvQuantType::Q4_0) {
                std::uint32_t max_splits = 8;
                if (const char* e = std::getenv("M1INFER_Q4_ATTN_SPLITS")) {
                    max_splits = static_cast<std::uint32_t>(std::max(1, std::atoi(e)));
                }
                const std::uint32_t sel_count = std::min(top_k, n_blocks);
                std::uint32_t n_splits = 1;
                if (M >= 1 && M <= 8 && sel_count >= 64 && max_splits > 1) {
                    n_splits = std::min<std::uint32_t>(max_splits, 8u);
                    const std::size_t need = static_cast<std::size_t>(M) * n_splits *
                                             cfg_.n_q_heads * (cfg_.d_head + 2u) * sizeof(float);
                    if (!split_partials_.valid() || split_partials_.size() < need) {
                        split_partials_ = metal::ZeroCopyBuffer(need);
                    }
                }
                if (attn_cfg_.kv_type == metal::KvQuantType::Q4_0) {
                    ix.encode_gather_attention_q4_0(
                        cmd_buf,
                        sb, off_q_,
                        kv.k_pages, kv.v_pages, kv.page_table,
                        idx_selection_.native_buffer(), 0,
                        sb, off_attn_out_,
                        chunk.start_pos, M, kv_len,
                        sel_count, cr, top_k,
                        cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.d_head,
                        attn_cfg_.page_tokens, attn_scale,
                        n_splits > 1 ? split_partials_.native_buffer() : nullptr,
                        n_splits);
                } else {
                    ix.encode_gather_attention_q8_0(
                        cmd_buf,
                        sb, off_q_,
                        kv.k_pages, kv.v_pages, kv.page_table,
                        idx_selection_.native_buffer(), 0,
                        sb, off_attn_out_,
                        chunk.start_pos, M, kv_len,
                        sel_count, cr, top_k,
                        cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.d_head,
                        attn_cfg_.page_tokens, attn_scale,
                        n_splits > 1 ? split_partials_.native_buffer() : nullptr,
                        n_splits);
                }
            } else {
                ix.encode_gather_attention(cmd_buf,
                                           sb, off_q_,
                                           kv.k_pages, kv.v_pages, kv.page_table,
                                           idx_selection_.native_buffer(), 0,
                                           sb, off_attn_out_,
                                           chunk.start_pos, M, kv_len,
                                           std::min(top_k, n_blocks), cr, top_k,
                                           cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.d_head,
                                           attn_cfg_.page_tokens, attn_scale);
            }
            used_sparse = true;
        }
    }

    // 8. Dense PagedAttention is the fallback (and the only path without an
    // indexer): short KV lengths pay no indexer cost in attention.
    if (!used_sparse) {
        // Decode (one query row) splits the KV range across threadgroups: the
        // scalar kernel is latency-bound, and more threadgroups hide that
        // latency almost linearly (measured: flat from 1 to 16 head groups).
        // Small KV lengths keep one split to amortize startup.
        std::uint32_t max_splits = 8;
        if (const char* e = std::getenv("M1INFER_Q4_ATTN_SPLITS")) {
            max_splits = static_cast<std::uint32_t>(std::max(1, std::atoi(e)));
        }
        std::uint32_t n_splits = 1;
        if (M == 1 && kv_len >= 256 && max_splits > 1) {
            // Measured at the real geometry: 8 splits is fastest from kv_len
            // 256 (0.37 ms) through 2048, and more than 8 stops helping. The
            // per-split range is then as small as 32 tokens at kv_len 256.
            n_splits = std::min<std::uint32_t>(max_splits, 8u);
            const std::size_t need = static_cast<std::size_t>(n_splits) *
                                    cfg_.n_q_heads * (cfg_.d_head + 2u) * sizeof(float);
            if (!split_partials_.valid() || split_partials_.size() < need) {
                split_partials_ = metal::ZeroCopyBuffer(need);
            }
        }
        paged_attn_.forward_offset(cmd_buf, attn_cfg_,
                                  sb, off_q_,
                                  kv.k_pages, kv.v_pages, kv.page_table,
                                  sb, off_attn_out_,
                                  chunk.start_pos, M, kv_len,
                                  /*force_tiled=*/false,
                                  n_splits > 1 ? split_partials_.native_buffer() : nullptr,
                                  n_splits);
    }

    // 9. Sigmoid gate, output projection, residual.
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    kernels_.encode_sigmoid_mul(cmd_buf,
                                sb, off_attn_out_,
                                sb, off_gate_,
                                sb, off_attn_out_,
                                M * q_dim,
                                /*io_is_f16=*/true);
    kernels_.encode_barrier_if_concurrent(cmd_buf);

    if (residual_add_) {
        encode_linear_add(kernels_, cmd_buf, weights.attn_output,
                          sb, off_attn_out_, x_buf, x_off, sb, off_proj_, M);
    } else {
        encode_linear(kernels_, cmd_buf, weights.attn_output,
                      sb, off_attn_out_, sb, off_proj_, M);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        // Sublayer contract: hand back the projection alone. residual_add_op
        // with a = b = src and scale 0 is an exact F16 copy.
        kernels_.encode_residual_add(cmd_buf,
                                     sb, off_proj_,
                                     sb, off_proj_,
                                     x_buf, x_off,
                                     M * cfg_.d_model, 0.0f,
                                     /*io_is_f16=*/true);
    }

    if (indexer != nullptr && indexer->result != nullptr) {
        Qwen4ExpIndexerResult& res = *indexer->result;
        res.used_sparse = used_sparse;
        res.n_blocks = have_indexer ? n_blocks : 0;
        res.selected = used_sparse ? std::min(top_k, n_blocks) : 0;
        res.stride = top_k;
        res.indices = (used_sparse && idx_selection_.valid())
                          ? static_cast<const std::uint32_t*>(idx_selection_.contents())
                          : nullptr;
    }

    std::vector<std::uint32_t> written_pages;
    const std::uint32_t p0 = chunk.start_pos / attn_cfg_.page_tokens;
    const std::uint32_t p1 = (kv_len - 1u) / attn_cfg_.page_tokens;
    for (std::uint32_t p = p0; p <= p1; ++p) {
        written_pages.push_back(p);
    }
    return written_pages;
}

} // namespace m1infer::core
