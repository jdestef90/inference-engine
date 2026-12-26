#include <m1infer/core/qwen2_draft_runner.hpp>
#include <m1infer/core/runner_common.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace m1infer::core {

bool is_qwen2_masked_special_token(std::uint32_t token_id) noexcept {
    for (std::uint32_t id : kQwen2MaskedSpecialTokenIds) {
        if (token_id == id) {
            return true;
        }
    }
    return false;
}

void mask_qwen2_special_logits(std::span<float> logits) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (std::uint32_t id : kQwen2MaskedSpecialTokenIds) {
        if (id < logits.size()) {
            logits[id] = neg_inf;
        }
    }
}

namespace {

std::size_t kv_row_bytes(const metal::PagedAttentionConfig& acfg) {
    if (acfg.kv_type == metal::KvQuantType::Q8_0) {
        return static_cast<std::size_t>(acfg.d_head / 32u) * 34u;
    }
    return static_cast<std::size_t>(acfg.d_head) * sizeof(std::uint16_t);
}

void zero_kv_pool_range(const metal::PagedAttentionConfig& acfg,
                        void* pool_base,
                        const std::uint32_t* page_table,
                        std::uint32_t new_len,
                        std::uint32_t old_len) {
    if (!pool_base || !page_table || new_len >= old_len) {
        return;
    }
    const std::size_t row_bytes = kv_row_bytes(acfg);
    const std::size_t page_bytes = metal::PagedAttention::kv_page_bytes(acfg);
    const std::size_t head_stride = static_cast<std::size_t>(acfg.page_tokens) * row_bytes;
    auto* base = static_cast<std::uint8_t*>(pool_base);

    std::uint32_t pos = new_len;
    while (pos < old_len) {
        const std::uint32_t logical_page = pos / acfg.page_tokens;
        const std::uint32_t page_off = pos % acfg.page_tokens;
        const std::uint32_t count = std::min(acfg.page_tokens - page_off, old_len - pos);
        const std::uint32_t phys_page = page_table[logical_page];
        const std::size_t page_base = static_cast<std::size_t>(phys_page) * page_bytes;

        for (std::uint32_t h = 0; h < acfg.n_kv_heads; ++h) {
            const std::size_t off =
                page_base + static_cast<std::size_t>(h) * head_stride +
                static_cast<std::size_t>(page_off) * row_bytes;
            std::memset(base + off, 0, static_cast<std::size_t>(count) * row_bytes);
        }
        pos += count;
    }
}

std::int32_t argmax_masked(std::span<const float> logits) {
    if (logits.empty()) {
        throw std::runtime_error("Qwen2DraftRunner: cannot select argmax from empty logits");
    }
    float best_val = -std::numeric_limits<float>::infinity();
    std::uint32_t best_id = 0;
    bool found = false;
    for (std::uint32_t i = 0; i < logits.size(); ++i) {
        if (is_qwen2_masked_special_token(i)) {
            continue;
        }
        const float v = logits[i];
        if (!found || v > best_val) {
            best_val = v;
            best_id = i;
            found = true;
        }
    }
    if (!found) {
        throw std::runtime_error("Qwen2DraftRunner: all vocab tokens are masked");
    }
    return static_cast<std::int32_t>(best_id);
}

// Compute tight scratch requirement for the draft runner (no 512 MiB bloat).
std::size_t compute_draft_scratch_bytes(const Qwen2DraftConfig& cfg,
                                        std::uint32_t max_chunk_tokens) {
    const std::size_t M = std::max<std::uint32_t>(1u, max_chunk_tokens);
    const std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_dim = static_cast<std::size_t>(cfg.n_q_heads) * cfg.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.n_kv_heads) * cfg.d_head;

    std::size_t cur = 0;
    cur = align256(cur + M * cfg.d_model * f16);            // hidden
    cur = align256(cur + M * cfg.d_model * f16);            // norm
    cur = align256(cur + M * q_dim * f16);                  // q
    cur = align256(cur + M * kv_dim * f16);                 // k
    cur = align256(cur + M * kv_dim * f16);                 // v
    cur = align256(cur + M * std::max<std::size_t>(q_dim, cfg.d_model) * f16); // attn_out
    cur = align256(cur + M * cfg.d_ff * f16);               // ffn_gate
    cur = align256(cur + M * cfg.d_ff * f16);               // ffn_up
    cur = align256(cur + M * cfg.d_ff * f16);               // ffn_act
    cur = align256(cur + static_cast<std::size_t>(cfg.vocab_size) * sizeof(float)); // logits
    cur = align256(cur + M * sizeof(std::uint32_t));        // token_ids
    return static_cast<std::size_t>(page_align(cur));
}

} // namespace

Qwen2DraftConfig Qwen2DraftConfig::from_gguf(const weights::GgufFile& gguf) {
    const std::string arch = gguf.architecture();
    if (arch != "qwen2") {
        throw std::runtime_error("Qwen2DraftConfig: expected architecture 'qwen2', got '" + arch +
                                 "'");
    }
    const std::string p = "qwen2.";
    Qwen2DraftConfig cfg;
    cfg.n_layers = gguf.get_u32(p + "block_count");
    cfg.d_model = gguf.get_u32(p + "embedding_length");
    cfg.d_ff = gguf.get_u32(p + "feed_forward_length");
    cfg.n_q_heads = gguf.get_u32(p + "attention.head_count");
    cfg.n_kv_heads = gguf.get_u32(p + "attention.head_count_kv");
    if (gguf.has_kv(p + "attention.key_length")) {
        cfg.d_head = gguf.get_u32(p + "attention.key_length");
    } else if (cfg.n_q_heads > 0) {
        cfg.d_head = cfg.d_model / cfg.n_q_heads;
    }
    cfg.context_length = gguf.has_kv(p + "context_length") ? gguf.get_u32(p + "context_length")
                                                           : 32768u;
    cfg.rms_norm_eps = gguf.has_kv(p + "attention.layer_norm_rms_epsilon")
                           ? gguf.get_f32(p + "attention.layer_norm_rms_epsilon")
                           : 1e-6f;
    cfg.rope_freq_base = gguf.has_kv(p + "rope.freq_base") ? gguf.get_f32(p + "rope.freq_base")
                                                           : 1000000.0f;

    if (const auto* embd = gguf.find_tensor("token_embd.weight")) {
        cfg.vocab_size = static_cast<std::uint32_t>(embd->dims[1]);
    }
    if (cfg.d_head == 0 || (cfg.d_head % 32u) != 0) {
        throw std::runtime_error("Qwen2DraftConfig: d_head must be a positive multiple of 32");
    }
    if (cfg.n_q_heads == 0 || cfg.n_kv_heads == 0 || (cfg.n_q_heads % cfg.n_kv_heads) != 0) {
        throw std::runtime_error("Qwen2DraftConfig: invalid n_q_heads/n_kv_heads ratio");
    }
    return cfg;
}

metal::PagedAttentionConfig Qwen2DraftConfig::attn_config() const {
    metal::PagedAttentionConfig acfg;
    acfg.n_q_heads = n_q_heads;
    acfg.n_kv_heads = n_kv_heads;
    acfg.d_head = d_head;
    acfg.page_tokens = page_tokens;
    acfg.window_size = 0; // global causal
    acfg.attn_scale = 0.0f;
    acfg.kv_type = kv_type;
    acfg.page_stride_bytes = 0;
    return acfg;
}

std::uint64_t Qwen2DraftConfig::kv_bytes_per_page_all_layers() const {
    const std::uint64_t per_layer_single = metal::PagedAttention::kv_page_bytes(attn_config());
    return static_cast<std::uint64_t>(n_layers) * 2ULL * per_layer_single;
}

std::uint64_t Qwen2DraftKvState::allocated_bytes() const noexcept {
    std::uint64_t total = page_table_buf.size();
    for (const auto& kv : layers) {
        total += kv.k_pages.size() + kv.v_pages.size();
    }
    return total;
}

void Qwen2DraftKvState::reset() noexcept {
    current_seq_len = 0;
}

Qwen2KvTailRollback rollback_qwen2_kv_tail(const Qwen2DraftConfig& cfg,
                                           Qwen2DraftKvState& state,
                                           std::uint32_t new_len) {
    if (new_len > state.current_seq_len) {
        throw std::invalid_argument("rollback_qwen2_kv_tail: new_len exceeds current_seq_len");
    }
    Qwen2KvTailRollback out;
    out.old_len = state.current_seq_len;
    out.new_len = new_len;
    out.tokens_rolled_back = state.current_seq_len - new_len;
    if (out.tokens_rolled_back == 0) {
        return out;
    }

    const auto acfg = cfg.attn_config();
    out.first_page = new_len / acfg.page_tokens;
    out.last_page = (state.current_seq_len - 1u) / acfg.page_tokens;

    const auto* page_table = static_cast<const std::uint32_t*>(state.page_table_buf.contents());
    for (auto& layer_kv : state.layers) {
        zero_kv_pool_range(acfg, layer_kv.k_pages.contents(), page_table, new_len,
                           state.current_seq_len);
        zero_kv_pool_range(acfg, layer_kv.v_pages.contents(), page_table, new_len,
                           state.current_seq_len);
    }
    state.current_seq_len = new_len;
    return out;
}

Qwen2DraftRunner::Qwen2DraftRunner(const Qwen2DraftConfig& cfg,
                                   const RamResidentModelPool& pool,
                                   MemoryLedger* ledger,
                                   const Qwen2DraftRunnerOptions& opts)
    : Qwen2DraftRunner(cfg, nullptr, pool, ledger, opts) {}

Qwen2DraftRunner::Qwen2DraftRunner(const Qwen2DraftConfig& cfg,
                                   std::unique_ptr<RamResidentModelPool> owned_pool,
                                   const RamResidentModelPool& pool,
                                   MemoryLedger* ledger,
                                   const Qwen2DraftRunnerOptions& opts)
    : cfg_(cfg)
    , owned_pool_(std::move(owned_pool))
    , ledger_(ledger)
    , weights_reserved_bytes_(pool.budget().weights_bytes)
    , max_chunk_tokens_(std::max<std::uint32_t>(1u, opts.max_chunk_tokens))
    , owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts)))
    , shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                 : *owned_shader_runtime_)
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_) {
    cfg_.kv_type = opts.kv_type;
    try {
        bind_weights(pool);
        allocate_scratch_and_kv(opts);
        const auto usage = ledger_usage();
        if (opts.max_total_bytes > 0 && usage.total_bytes() > opts.max_total_bytes) {
            throw std::bad_alloc();
        }
        loaded_ = true;
    } catch (...) {
        unload();
        throw;
    }
}

std::unique_ptr<Qwen2DraftRunner> Qwen2DraftRunner::load(const weights::GgufFile& gguf,
                                                         MemoryLedger& ledger,
                                                         const Qwen2DraftRunnerOptions& opts) {
    Qwen2DraftConfig cfg = Qwen2DraftConfig::from_gguf(gguf);
    cfg.kv_type = opts.kv_type;

    // Pass 0 scratch to RamResidentModelPool so it doesn't reserve the 512 MiB
    // target default; Qwen2DraftRunner reserves its own compact scratch + KV.
    auto owned_pool = std::make_unique<RamResidentModelPool>(
        RamResidentModelPool::load(gguf, ledger, /*scratch_bytes=*/0));
    const RamResidentModelPool& pool_ref = *owned_pool;

    return std::unique_ptr<Qwen2DraftRunner>(
        new Qwen2DraftRunner(cfg, std::move(owned_pool), pool_ref, &ledger, opts));
}

Qwen2DraftRunner::~Qwen2DraftRunner() {
    unload();
}

void Qwen2DraftRunner::bind_weights(const RamResidentModelPool& pool) {
    token_embd_ = require_tensor(pool, "token_embd.weight", "Qwen2DraftRunner");
    output_norm_ = require_tensor(pool, "output_norm.weight", "Qwen2DraftRunner");
    if (has_tensor(pool, "output.weight")) {
        lm_head_ = require_tensor(pool, "output.weight", "Qwen2DraftRunner");
    } else {
        // Qwen2.5-0.5B-Instruct ties output.weight to token_embd.weight.
        lm_head_ = token_embd_;
    }

    layers_.clear();
    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight", "Qwen2DraftRunner");
        lw.attn_q = require_tensor(pool, p + "attn_q.weight", "Qwen2DraftRunner");
        lw.attn_k = require_tensor(pool, p + "attn_k.weight", "Qwen2DraftRunner");
        lw.attn_v = require_tensor(pool, p + "attn_v.weight", "Qwen2DraftRunner");
        lw.attn_output = require_tensor(pool, p + "attn_output.weight", "Qwen2DraftRunner");
        lw.ffn_norm = require_tensor(pool, p + "ffn_norm.weight", "Qwen2DraftRunner");
        lw.ffn_gate = require_tensor(pool, p + "ffn_gate.weight", "Qwen2DraftRunner");
        lw.ffn_up = require_tensor(pool, p + "ffn_up.weight", "Qwen2DraftRunner");
        lw.ffn_down = require_tensor(pool, p + "ffn_down.weight", "Qwen2DraftRunner");

        if (has_tensor(pool, p + "attn_q.bias")) {
            lw.attn_q_bias = require_tensor(pool, p + "attn_q.bias", "Qwen2DraftRunner");
            lw.has_q_bias = true;
        }
        if (has_tensor(pool, p + "attn_k.bias")) {
            lw.attn_k_bias = require_tensor(pool, p + "attn_k.bias", "Qwen2DraftRunner");
            lw.has_k_bias = true;
        }
        if (has_tensor(pool, p + "attn_v.bias")) {
            lw.attn_v_bias = require_tensor(pool, p + "attn_v.bias", "Qwen2DraftRunner");
            lw.has_v_bias = true;
        }
    }
}

void Qwen2DraftRunner::allocate_scratch_and_kv(const Qwen2DraftRunnerOptions& opts) {
    const std::size_t M = max_chunk_tokens_;
    const std::size_t f16 = sizeof(std::uint16_t);
    const std::size_t q_dim = static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;

    std::size_t cur = 0;
    off_hidden_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur;
    cur = align256(cur + M * cfg_.d_model * f16);
    off_q_ = cur;
    cur = align256(cur + M * q_dim * f16);
    off_k_ = cur;
    cur = align256(cur + M * kv_dim * f16);
    off_v_ = cur;
    cur = align256(cur + M * kv_dim * f16);
    off_attn_out_ = cur;
    cur = align256(cur + M * std::max<std::size_t>(q_dim, cfg_.d_model) * f16);
    off_ffn_gate_ = cur;
    cur = align256(cur + M * cfg_.d_ff * f16);
    off_ffn_up_ = cur;
    cur = align256(cur + M * cfg_.d_ff * f16);
    off_ffn_act_ = cur;
    cur = align256(cur + M * cfg_.d_ff * f16);
    off_logits_ = cur;
    cur = align256(cur + static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    off_token_ids_ = cur;
    cur = align256(cur + M * sizeof(std::uint32_t));

    const std::uint64_t scratch_bytes = compute_draft_scratch_bytes(cfg_, max_chunk_tokens_);
    if (ledger_) {
        scratch_reserved_bytes_ = ledger_->reserve(scratch_bytes, LedgerCategory::Scratch);
    }
    scratch_ = metal::ScratchHeap(scratch_bytes, device_.handle());

    // Allocate draft KV pages.
    const auto acfg = cfg_.attn_config();
    const std::uint32_t max_ctx =
        std::min<std::uint32_t>(std::max<std::uint32_t>(opts.max_context_tokens, acfg.page_tokens),
                                cfg_.context_length > 0 ? cfg_.context_length
                                                        : opts.max_context_tokens);
    const std::uint32_t max_pages = (max_ctx + acfg.page_tokens - 1u) / acfg.page_tokens;
    const std::uint64_t per_layer_pool_bytes =
        page_align(static_cast<std::uint64_t>(max_pages) *
                   metal::PagedAttention::kv_page_bytes(acfg));
    const std::uint64_t page_table_bytes =
        page_align(static_cast<std::uint64_t>(max_pages) * sizeof(std::uint32_t));
    const std::uint64_t total_kv_bytes =
        static_cast<std::uint64_t>(cfg_.n_layers) * 2ULL * per_layer_pool_bytes + page_table_bytes;

    if (ledger_) {
        kv_reserved_bytes_ = ledger_->reserve(total_kv_bytes, LedgerCategory::PrefixState);
    }

    kv_state_.max_pages = max_pages;
    kv_state_.current_seq_len = 0;
    kv_state_.ledger_reserved_bytes = kv_reserved_bytes_;
    kv_state_.page_table_buf = metal::ZeroCopyBuffer(page_table_bytes);
    auto* pt = static_cast<std::uint32_t*>(kv_state_.page_table_buf.contents());
    for (std::uint32_t p = 0; p < max_pages; ++p) {
        pt[p] = p;
    }

    kv_state_.layers.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        kv_state_.layers[l].k_pages = metal::ZeroCopyBuffer(per_layer_pool_bytes);
        kv_state_.layers[l].v_pages = metal::ZeroCopyBuffer(per_layer_pool_bytes);
    }
}

Qwen2DraftLedgerUsage Qwen2DraftRunner::ledger_usage() const noexcept {
    if (!loaded_ && !owned_pool_) {
        return {};
    }
    Qwen2DraftLedgerUsage usage;
    usage.weights_bytes = owned_pool_ ? owned_pool_->budget().weights_bytes : weights_reserved_bytes_;
    usage.scratch_bytes = scratch_reserved_bytes_;
    usage.kv_bytes = kv_reserved_bytes_;
    return usage;
}

void Qwen2DraftRunner::ensure_loaded() const {
    if (!loaded_) {
        throw std::runtime_error("Qwen2DraftRunner: runner has been unloaded");
    }
}

void Qwen2DraftRunner::forward_logits(std::span<const std::int32_t> tokens,
                                      std::span<float> out_logits) {
    ensure_loaded();
    if (tokens.empty()) {
        return;
    }
    if (!out_logits.empty() && out_logits.size() < cfg_.vocab_size) {
        throw std::invalid_argument("Qwen2DraftRunner::forward_logits: out_logits too small");
    }

    const std::uint32_t total_tokens = static_cast<std::uint32_t>(tokens.size());
    const std::uint32_t max_ctx = kv_state_.max_pages * cfg_.page_tokens;
    if (kv_state_.current_seq_len + total_tokens > max_ctx) {
        throw std::runtime_error("Qwen2DraftRunner: draft context length exceeds KV pool");
    }

    const auto acfg = cfg_.attn_config();
    const std::uint32_t q_dim = cfg_.n_q_heads * cfg_.d_head;
    const std::uint32_t kv_dim = cfg_.n_kv_heads * cfg_.d_head;
    void* sbuf = scratch_.native_buffer();
    auto* sbase = static_cast<std::uint8_t*>(scratch_.contents());

    std::uint32_t consumed = 0;
    while (consumed < total_tokens) {
        const std::uint32_t M = std::min(max_chunk_tokens_, total_tokens - consumed);
        const std::uint32_t start_pos = kv_state_.current_seq_len;
        const bool is_last_chunk = (consumed + M == total_tokens);

        auto* tok_ptr = reinterpret_cast<std::uint32_t*>(sbase + off_token_ids_);
        for (std::uint32_t i = 0; i < M; ++i) {
            tok_ptr[i] = static_cast<std::uint32_t>(tokens[consumed + i]);
        }

        void* cmd_buf = kernels_.new_command_buffer();
        try {
            // Embedding lookup: token_ids[0..M) -> hidden[M, d_model] (F16)
            kernels_.encode_embed_lookup(cmd_buf, token_embd_.qtype, token_embd_.mtl_buffer,
                                         token_embd_.offset, sbuf, off_token_ids_, sbuf,
                                         off_hidden_, M, cfg_.d_model, /*out_is_f16=*/true);

            for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
                const auto& lw = layers_[l];
                auto& lkv = kv_state_.layers[l];

                // 1. Attention RMSNorm
                kernels_.encode_rmsnorm(cmd_buf, sbuf, off_hidden_, lw.attn_norm.mtl_buffer,
                                        lw.attn_norm.offset, sbuf, off_norm_, M, cfg_.d_model,
                                        cfg_.rms_norm_eps, /*weight_offset=*/0.0f,
                                        /*x_is_f16=*/true,
                                        /*weight_is_f16=*/lw.attn_norm.qtype == metal::QuantType::F16,
                                        /*out_is_f16=*/true);

                // 2. Q/K/V projections + optional biases
                encode_linear(kernels_, cmd_buf, lw.attn_q, sbuf, off_norm_, sbuf, off_q_, M);
                if (lw.has_q_bias) {
                    kernels_.encode_bias_add(
                        cmd_buf, sbuf, off_q_, lw.attn_q_bias.mtl_buffer, lw.attn_q_bias.offset,
                        sbuf, off_q_, M, q_dim, /*io_is_f16=*/true,
                        /*bias_is_f16=*/lw.attn_q_bias.qtype == metal::QuantType::F16);
                }

                encode_linear(kernels_, cmd_buf, lw.attn_k, sbuf, off_norm_, sbuf, off_k_, M);
                if (lw.has_k_bias) {
                    kernels_.encode_bias_add(
                        cmd_buf, sbuf, off_k_, lw.attn_k_bias.mtl_buffer, lw.attn_k_bias.offset,
                        sbuf, off_k_, M, kv_dim, /*io_is_f16=*/true,
                        /*bias_is_f16=*/lw.attn_k_bias.qtype == metal::QuantType::F16);
                }

                encode_linear(kernels_, cmd_buf, lw.attn_v, sbuf, off_norm_, sbuf, off_v_, M);
                if (lw.has_v_bias) {
                    kernels_.encode_bias_add(
                        cmd_buf, sbuf, off_v_, lw.attn_v_bias.mtl_buffer, lw.attn_v_bias.offset,
                        sbuf, off_v_, M, kv_dim, /*io_is_f16=*/true,
                        /*bias_is_f16=*/lw.attn_v_bias.qtype == metal::QuantType::F16);
                }

                // 3. NeoX RoPE on Q and K
                kernels_.encode_rope(cmd_buf, sbuf, off_q_, sbuf, off_q_, nullptr, 0, M,
                                     cfg_.n_q_heads, cfg_.d_head, cfg_.d_head, start_pos,
                                     cfg_.rope_freq_base, /*freq_scale=*/1.0f, /*is_neox=*/true,
                                     /*io_is_f16=*/true);
                kernels_.encode_rope(cmd_buf, sbuf, off_k_, sbuf, off_k_, nullptr, 0, M,
                                     cfg_.n_kv_heads, cfg_.d_head, cfg_.d_head, start_pos,
                                     cfg_.rope_freq_base, /*freq_scale=*/1.0f, /*is_neox=*/true,
                                     /*io_is_f16=*/true);

                // 4. Append K/V to draft paged KV cache & run causal attention
                paged_attn_.append_kv_offset(cmd_buf, acfg, sbuf, off_k_, sbuf, off_v_,
                                             lkv.k_pages.native_buffer(),
                                             lkv.v_pages.native_buffer(),
                                             kv_state_.page_table_buf.native_buffer(), start_pos,
                                             M);
                paged_attn_.forward_offset_split_auto(cmd_buf, acfg, sbuf, off_q_,
                                                      lkv.k_pages.native_buffer(),
                                                      lkv.v_pages.native_buffer(),
                                                      kv_state_.page_table_buf.native_buffer(),
                                                      sbuf, off_attn_out_, start_pos, M,
                                                      start_pos + M);

                // 5. O projection & residual add
                encode_linear(kernels_, cmd_buf, lw.attn_output, sbuf, off_attn_out_, sbuf,
                              off_norm_, M);
                kernels_.encode_residual_add(cmd_buf, sbuf, off_hidden_, sbuf, off_norm_, sbuf,
                                             off_hidden_, M * cfg_.d_model, /*scale=*/1.0f,
                                             /*io_is_f16=*/true);

                // 6. FFN RMSNorm
                kernels_.encode_rmsnorm(cmd_buf, sbuf, off_hidden_, lw.ffn_norm.mtl_buffer,
                                        lw.ffn_norm.offset, sbuf, off_norm_, M, cfg_.d_model,
                                        cfg_.rms_norm_eps, /*weight_offset=*/0.0f,
                                        /*x_is_f16=*/true,
                                        /*weight_is_f16=*/lw.ffn_norm.qtype == metal::QuantType::F16,
                                        /*out_is_f16=*/true);

                // 7. SwiGLU FFN & residual add
                encode_linear(kernels_, cmd_buf, lw.ffn_gate, sbuf, off_norm_, sbuf, off_ffn_gate_,
                              M);
                encode_linear(kernels_, cmd_buf, lw.ffn_up, sbuf, off_norm_, sbuf, off_ffn_up_, M);
                kernels_.encode_swiglu(cmd_buf, sbuf, off_ffn_gate_, sbuf, off_ffn_up_, sbuf,
                                       off_ffn_act_, M * cfg_.d_ff, /*io_is_f16=*/true);
                encode_linear(kernels_, cmd_buf, lw.ffn_down, sbuf, off_ffn_act_, sbuf, off_norm_,
                              M);
                kernels_.encode_residual_add(cmd_buf, sbuf, off_hidden_, sbuf, off_norm_, sbuf,
                                             off_hidden_, M * cfg_.d_model, /*scale=*/1.0f,
                                             /*io_is_f16=*/true);
            }

            if (is_last_chunk && !out_logits.empty()) {
                const std::size_t last_row_off =
                    off_hidden_ + static_cast<std::size_t>(M - 1u) * cfg_.d_model * sizeof(std::uint16_t);
                kernels_.encode_rmsnorm(cmd_buf, sbuf, last_row_off, output_norm_.mtl_buffer,
                                        output_norm_.offset, sbuf, off_norm_, /*rows=*/1,
                                        cfg_.d_model, cfg_.rms_norm_eps, /*weight_offset=*/0.0f,
                                        /*x_is_f16=*/true,
                                        /*weight_is_f16=*/output_norm_.qtype == metal::QuantType::F16,
                                        /*out_is_f16=*/true);
                encode_linear(kernels_, cmd_buf, lm_head_, sbuf, off_norm_, sbuf, off_logits_,
                              /*M=*/1, /*x_is_f16=*/true, /*y_is_f16=*/false);
            }

            kernels_.commit_and_wait(cmd_buf);
        } catch (...) {
            kernels_.release_command_buffer(cmd_buf);
            throw;
        }

        if (is_last_chunk && !out_logits.empty()) {
            std::memcpy(out_logits.data(), sbase + off_logits_,
                        static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
            mask_qwen2_special_logits(out_logits.subspan(0, cfg_.vocab_size));
        }

        kv_state_.current_seq_len += M;
        consumed += M;
    }
}

std::int32_t Qwen2DraftRunner::forward_greedy_next(std::span<const std::int32_t> tokens) {
    ensure_loaded();
    std::vector<float> logits(cfg_.vocab_size);
    forward_logits(tokens, logits);
    return argmax_masked(logits);
}

std::vector<std::int32_t> Qwen2DraftRunner::draft_tokens(std::int32_t first_token,
                                                         std::uint32_t steps) {
    ensure_loaded();
    std::vector<std::int32_t> drafted;
    drafted.reserve(steps);
    std::int32_t cur = first_token;
    std::vector<float> logits(cfg_.vocab_size);
    for (std::uint32_t s = 0; s < steps; ++s) {
        const std::int32_t input_tok[1] = {cur};
        forward_logits(input_tok, logits);
        cur = argmax_masked(logits);
        drafted.push_back(cur);
    }
    return drafted;
}

Qwen2KvTailRollback Qwen2DraftRunner::rollback_kv(std::uint32_t new_len) {
    ensure_loaded();
    return rollback_qwen2_kv_tail(cfg_, kv_state_, new_len);
}

void Qwen2DraftRunner::reset() noexcept {
    kv_state_.reset();
}

void Qwen2DraftRunner::unload() noexcept {
    for (auto& lkv : kv_state_.layers) {
        lkv.k_pages.release();
        lkv.v_pages.release();
    }
    kv_state_.layers.clear();
    kv_state_.page_table_buf.release();
    kv_state_.max_pages = 0;
    kv_state_.current_seq_len = 0;
    kv_state_.ledger_reserved_bytes = 0;

    if (ledger_ && kv_reserved_bytes_ > 0) {
        ledger_->release(kv_reserved_bytes_, LedgerCategory::PrefixState);
        kv_reserved_bytes_ = 0;
    }

    scratch_.release();
    if (ledger_ && scratch_reserved_bytes_ > 0) {
        ledger_->release(scratch_reserved_bytes_, LedgerCategory::Scratch);
        scratch_reserved_bytes_ = 0;
    }

    if (owned_pool_) {
        owned_pool_->unload();
        owned_pool_.reset();
        weights_reserved_bytes_ = 0;
    }
    loaded_ = false;
}

} // namespace m1infer::core
