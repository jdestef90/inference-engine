#include <m1infer/core/lfm2moe_runner.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/warm_turn.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

namespace {

constexpr std::uint32_t kMoEInvalidPool = 0xFFFFFFFFu;

template <typename Source>
Lfm2MoeConfig config_from_kv(const Source& src,
                             const std::string& arch,
                             const std::function<std::optional<std::uint64_t>()>& vocab_of) {
    if (arch != "lfm2moe") {
        throw std::runtime_error("Lfm2MoeConfig: expected architecture 'lfm2moe', got '" + arch +
                                 "'");
    }
    Lfm2MoeConfig cfg;
    cfg.architecture = arch;
    cfg.n_layers = src.get_u32("lfm2moe.block_count");
    cfg.d_model = src.get_u32("lfm2moe.embedding_length");
    cfg.d_ff = src.get_u32("lfm2moe.feed_forward_length");
    cfg.n_q_heads = src.get_u32("lfm2moe.attention.head_count");
    if (cfg.n_q_heads == 0 || (cfg.d_model % cfg.n_q_heads) != 0) {
        throw std::runtime_error("Lfm2MoeConfig: invalid attention.head_count for embedding_length");
    }
    cfg.d_head = cfg.d_model / cfg.n_q_heads;

    cfg.head_count_kv.assign(cfg.n_layers, 0u);
    if (const auto* kv = src.find_kv("lfm2moe.attention.head_count_kv")) {
        if (kv->type == weights::GgufKvType::Array) {
            if (kv->array_elem_type == weights::GgufKvType::Int32) {
                const auto& arr = src.get_i32_array("lfm2moe.attention.head_count_kv");
                if (arr.size() != cfg.n_layers) {
                    throw std::runtime_error(
                        "Lfm2MoeConfig: attention.head_count_kv length mismatch");
                }
                for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
                    cfg.head_count_kv[l] = arr[l] > 0 ? static_cast<std::uint32_t>(arr[l]) : 0u;
                }
            } else if (kv->array_elem_type == weights::GgufKvType::Uint32) {
                const auto& arr = src.get_u32_array("lfm2moe.attention.head_count_kv");
                if (arr.size() != cfg.n_layers) {
                    throw std::runtime_error(
                        "Lfm2MoeConfig: attention.head_count_kv length mismatch");
                }
                cfg.head_count_kv = arr;
            } else {
                throw std::runtime_error(
                    "Lfm2MoeConfig: unsupported array element type for attention.head_count_kv");
            }
        } else if (kv->type == weights::GgufKvType::Uint32) {
            cfg.head_count_kv.assign(cfg.n_layers, src.get_u32("lfm2moe.attention.head_count_kv"));
        } else if (kv->type == weights::GgufKvType::Int32) {
            const auto v = src.get_i32("lfm2moe.attention.head_count_kv");
            cfg.head_count_kv.assign(cfg.n_layers, v > 0 ? static_cast<std::uint32_t>(v) : 0u);
        }
    }

    if (src.has_kv("lfm2moe.leading_dense_block_count")) {
        cfg.leading_dense_block_count = src.get_u32("lfm2moe.leading_dense_block_count");
    }
    if (src.has_kv("lfm2moe.attention.layer_norm_rms_epsilon")) {
        cfg.rms_norm_eps = src.get_f32("lfm2moe.attention.layer_norm_rms_epsilon");
    }
    if (src.has_kv("lfm2moe.rope.freq_base")) {
        cfg.rope_freq_base = src.get_f32("lfm2moe.rope.freq_base");
    }
    if (src.has_kv("lfm2moe.shortconv.l_cache")) {
        cfg.conv_l_cache = src.get_u32("lfm2moe.shortconv.l_cache");
    }
    if (src.has_kv("lfm2moe.expert_count")) {
        cfg.n_experts = src.get_u32("lfm2moe.expert_count");
    }
    if (src.has_kv("lfm2moe.expert_used_count")) {
        cfg.top_k_experts = src.get_u32("lfm2moe.expert_used_count");
    }
    if (src.has_kv("lfm2moe.expert_feed_forward_length")) {
        cfg.expert_ff = src.get_u32("lfm2moe.expert_feed_forward_length");
    }
    if (src.has_kv("lfm2moe.expert_gating_func")) {
        cfg.expert_gating_func = src.get_u32("lfm2moe.expert_gating_func");
    }
    if (cfg.expert_gating_func != 2u) {
        throw std::runtime_error(
            "Lfm2MoeConfig: unsupported expert_gating_func=" +
            std::to_string(cfg.expert_gating_func) + " (expected 2 = sigmoid)");
    }
    if (src.has_kv("lfm2moe.context_length")) {
        cfg.context_length = src.get_u32("lfm2moe.context_length");
    }
    if (src.has_kv("lfm2moe.vocab_size")) {
        cfg.vocab_size = src.get_u32("lfm2moe.vocab_size");
    } else if (auto v = vocab_of(); v.has_value()) {
        cfg.vocab_size = static_cast<std::uint32_t>(*v);
    }
    if (src.has_kv("tokenizer.ggml.eos_token_id")) {
        cfg.eos_token_id = static_cast<std::int32_t>(src.get_u32("tokenizer.ggml.eos_token_id"));
    }
    return cfg;
}

PrefixPoolPolicy make_lfm2moe_pool_policy(const Lfm2MoeConfig& cfg) {
    PrefixPoolPolicy p;
    p.page_tokens = kDefaultKvPageTokens;
    p.kv_layers = cfg.num_full_attention_layers();
    p.opaque_layers = cfg.num_shortconv_layers();
    p.store_kv_quant = PrefixKvQuant::Q8_0;
    p.restore_reuses_resident_pages = true;

    const auto attn_cfg = cfg.attn_config(metal::KvQuantType::Q8_0);
    const std::uint64_t kv_page_bytes =
        attn_cfg.n_kv_heads > 0 ? 2ULL * metal::PagedAttention::kv_page_bytes(attn_cfg) : 0ULL;
    const std::uint64_t conv_bytes = cfg.conv_state_bytes_per_layer();

    p.layers.reserve(cfg.n_layers);
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        LayerStateSpec spec;
        spec.layer_idx = l;
        if (cfg.is_full_attention(l)) {
            spec.kind = LayerStateKind::PagedGlobalKV;
            spec.kv_page_bytes = kv_page_bytes;
        } else {
            spec.kind = LayerStateKind::OpaqueCheckpointState;
            spec.checkpoint_bytes = conv_bytes;
        }
        p.layers.push_back(spec);
    }
    return p;
}

} // namespace

Lfm2MoeConfig Lfm2MoeConfig::from_gguf(const weights::GgufFile& gguf) {
    return config_from_kv(gguf, gguf.architecture(), [&]() -> std::optional<std::uint64_t> {
        if (const auto* t = gguf.find_tensor("token_embd.weight")) {
            return t->dims[1];
        }
        return std::nullopt;
    });
}

Lfm2MoeConfig Lfm2MoeConfig::from_weight_pack(const weights::WeightPack& pack) {
    return config_from_kv(pack, pack.architecture(), [&]() -> std::optional<std::uint64_t> {
        if (const auto* t = pack.find_dense_tensor("token_embd.weight")) {
            return t->dims[1];
        }
        return std::nullopt;
    });
}

// ---------------------------------------------------------------------------
// Lfm2MoePrefixPool
// ---------------------------------------------------------------------------

Lfm2MoePrefixPool::Lfm2MoePrefixPool(const Lfm2MoeConfig& cfg,
                                     MemoryLedger& ledger,
                                     std::uint32_t max_pool_pages,
                                     std::uint64_t max_ram_bytes,
                                     metal::KvQuantType kv_type,
                                     PrefixSpillCallback spill_cb)
    : PrefixPool(&ledger,
                 max_pool_pages,
                 kv_type,
                 cfg.num_full_attention_layers() > 0
                     ? 2ULL * metal::PagedAttention::kv_page_bytes(cfg.attn_config(kv_type))
                     : 0ULL,
                 static_cast<std::uint64_t>(max_pool_pages) * cfg.kv_bytes_per_page(kv_type),
                 max_ram_bytes > 0
                     ? max_ram_bytes
                     : (static_cast<std::uint64_t>(max_pool_pages) * cfg.kv_bytes_per_page(kv_type) +
                        (64ULL << 20)),
                 make_lfm2moe_pool_policy(cfg),
                 std::move(spill_cb)),
      cfg_(cfg),
      num_attn_layers_(cfg.num_full_attention_layers()),
      num_conv_layers_(cfg.num_shortconv_layers()),
      attn_cfg_(cfg.attn_config(kv_type)) {
    if (num_attn_layers_ > 0) {
        const std::uint64_t pool_bytes_per_kv =
            static_cast<std::uint64_t>(max_pool_pages) *
            metal::PagedAttention::kv_page_bytes(attn_cfg_);
        allocate_contiguous_backing(num_attn_layers_, pool_bytes_per_kv);
    }
}

Lfm2MoePrefixPool::~Lfm2MoePrefixPool() = default;

void Lfm2MoePrefixPool::copy_kv_page(std::uint32_t src_pid,
                                     std::uint32_t dst_pid,
                                     std::uint32_t valid_tokens) {
    if (num_attn_layers_ == 0 || valid_tokens == 0) return;
    const std::size_t row_bytes = metal::kv_row_bytes(kv_type_, attn_cfg_.d_head);
    const std::size_t page_bytes = metal::PagedAttention::kv_page_bytes(attn_cfg_);
    const std::size_t head_stride = static_cast<std::size_t>(attn_cfg_.page_tokens) * row_bytes;
    const std::size_t copy_bytes =
        static_cast<std::size_t>(std::min(valid_tokens, attn_cfg_.page_tokens)) * row_bytes;

    for (std::uint32_t a = 0; a < num_attn_layers_; ++a) {
        auto* k_base = static_cast<std::uint8_t*>(k_pools_[a].contents());
        auto* v_base = static_cast<std::uint8_t*>(v_pools_[a].contents());
        for (std::uint32_t h = 0; h < attn_cfg_.n_kv_heads; ++h) {
            const std::size_t off_src = static_cast<std::size_t>(src_pid) * page_bytes +
                                        static_cast<std::size_t>(h) * head_stride;
            const std::size_t off_dst = static_cast<std::size_t>(dst_pid) * page_bytes +
                                        static_cast<std::size_t>(h) * head_stride;
            std::memcpy(k_base + off_dst, k_base + off_src, copy_bytes);
            std::memcpy(v_base + off_dst, v_base + off_src, copy_bytes);
        }
    }
}

ActivePrefixState Lfm2MoePrefixPool::bind_active_state(std::uint32_t max_seq_len) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = kDefaultKvPageTokens;
    st.max_pages = (max_seq_len + kDefaultKvPageTokens - 1u) / kDefaultKvPageTokens;
    st.current_seq_len = 0;
    st.kv_type = kv_type_;
    st.attn_cfg = attn_cfg_;

    const std::size_t page_table_bytes =
        std::max<std::size_t>(st.max_pages, 1u) * sizeof(std::uint32_t);
    const std::size_t conv_bytes = cfg_.conv_state_bytes_per_layer();
    if (ledger_ != nullptr) {
        const std::uint64_t pt_aligned = page_align(page_table_bytes);
        const std::uint64_t conv_aligned =
            (conv_bytes > 0)
                ? static_cast<std::uint64_t>(num_conv_layers_) * page_align(conv_bytes)
                : 0ULL;
        const std::uint64_t total_reserve = pt_aligned + conv_aligned;
        if (total_reserve > 0) {
            const std::uint64_t reserved =
                ledger_->reserve(total_reserve, LedgerCategory::PrefixState);
            st.ledger_lease =
                ActivePrefixState::LedgerLease(ledger_, reserved, LedgerCategory::PrefixState);
        }
    }

    st.page_table_buf = metal::ZeroCopyBuffer(page_table_bytes);
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) pt[p] = p;

    st.layer_state_index.assign(cfg_.n_layers, 0);
    st.layer_is_full_attention.assign(cfg_.n_layers, false);

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_full_attention(l)) {
            const std::size_t idx = st.attn_kv.size();
            st.layer_is_full_attention[l] = true;
            st.layer_state_index[l] = idx;
            ActivePrefixState::AttentionLayerKv kv;
            kv.layer_idx = l;
            kv.k_pages_mtl = k_pools_[idx].native_buffer();
            kv.v_pages_mtl = v_pools_[idx].native_buffer();
            st.attn_kv.push_back(std::move(kv));
        } else {
            st.layer_is_full_attention[l] = false;
            st.layer_state_index[l] = st.conv_states.size();
            metal::ZeroCopyBuffer conv(conv_bytes);
            std::memset(conv.contents(), 0, conv_bytes);
            st.conv_states.push_back(std::move(conv));
        }
    }
    return st;
}

PrefixCheckpointData Lfm2MoePrefixPool::capture_checkpoint(const ActivePrefixState& state,
                                                           CheckpointKind kind,
                                                           std::uint32_t token_pos,
                                                           std::uint64_t branch_id) const {
    PrefixCheckpointData cp;
    cp.kind = kind;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;
    cp.layer_blobs.resize(state.conv_states.size());
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < state.conv_states.size(); ++i) {
        const auto& conv = state.conv_states[i];
        cp.layer_blobs[i].resize(conv.size());
        if (conv.size() > 0 && conv.contents() != nullptr) {
            std::memcpy(cp.layer_blobs[i].data(), conv.contents(), conv.size());
        }
        total += conv.size();
    }
    cp.accounted_bytes = total;
    return cp;
}

void Lfm2MoePrefixPool::restore_checkpoint(ActivePrefixState& state,
                                           const PrefixCheckpointData& cp) const {
    if (cp.layer_blobs.size() != state.conv_states.size()) {
        throw std::runtime_error("Lfm2MoePrefixPool: checkpoint conv layer count mismatch");
    }
    for (std::size_t i = 0; i < state.conv_states.size(); ++i) {
        auto& conv = state.conv_states[i];
        if (cp.layer_blobs[i].size() != conv.size()) {
            throw std::runtime_error("Lfm2MoePrefixPool: checkpoint conv blob size mismatch");
        }
        if (conv.size() > 0 && conv.contents() != nullptr) {
            std::memcpy(conv.contents(), cp.layer_blobs[i].data(), conv.size());
        }
    }
}

// ---------------------------------------------------------------------------
// Lfm2MoeRunner
// ---------------------------------------------------------------------------

Lfm2MoeRunner::Lfm2MoeRunner(const ExpertStreamedModelPool& pool,
                             const Lfm2MoeConfig& cfg,
                             MemoryLedger* ledger,
                             const Lfm2MoeRunnerOptions& opts)
    : cfg_(cfg),
      pool_(&pool),
      ledger_(ledger),
      owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts))),
      shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                   : *owned_shader_runtime_),
      kernels_(device_.handle(), shader_runtime_),
      paged_attn_(device_.handle(), shader_runtime_),
      lfm2_kernels_(device_.handle(), shader_runtime_),
      moe_kernels_(device_.handle(), shader_runtime_),
      shared_event_(device_.handle()),
      residency_(pool_->expert_cache(), pool_->elastic_staging()),
      max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)),
      allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens)) {
    if (pool.expert_count() != cfg_.n_experts) {
        throw std::runtime_error("Lfm2MoeRunner: expert count mismatch with weight pack");
    }
    if (cfg_.conv_l_cache < 1 || cfg_.conv_l_cache > metal::Lfm2Kernels::kMaxKernelWidth) {
        throw std::runtime_error("Lfm2MoeRunner: unsupported shortconv.l_cache");
    }

    token_embd_ = require_tensor(pool, "token_embd.weight", "Lfm2MoeRunner");
    output_norm_ = require_tensor(pool, "token_embd_norm.weight", "Lfm2MoeRunner");
    output_weight_ = has_tensor(pool, "output.weight")
                         ? require_tensor(pool, "output.weight", "Lfm2MoeRunner")
                         : token_embd_;

    const auto* dense_base = static_cast<const std::uint8_t*>(pool.dense_buffer().contents());

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        lw.is_full_attention = cfg_.is_full_attention(l);
        lw.is_dense_ffn = cfg_.is_dense_ffn(l);
        const std::string p = "blk." + std::to_string(l) + ".";

        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight", "Lfm2MoeRunner");
        lw.ffn_norm = require_tensor(pool, p + "ffn_norm.weight", "Lfm2MoeRunner");

        if (lw.is_full_attention) {
            lw.attn_q = require_tensor(pool, p + "attn_q.weight", "Lfm2MoeRunner");
            lw.attn_k = require_tensor(pool, p + "attn_k.weight", "Lfm2MoeRunner");
            lw.attn_v = require_tensor(pool, p + "attn_v.weight", "Lfm2MoeRunner");
            lw.attn_q_norm = require_tensor(pool, p + "attn_q_norm.weight", "Lfm2MoeRunner");
            lw.attn_k_norm = require_tensor(pool, p + "attn_k_norm.weight", "Lfm2MoeRunner");
            lw.attn_output = require_tensor(pool, p + "attn_output.weight", "Lfm2MoeRunner");
        } else {
            lw.shortconv_in_proj =
                require_tensor(pool, p + "shortconv.in_proj.weight", "Lfm2MoeRunner");
            lw.shortconv_conv =
                require_tensor(pool, p + "shortconv.conv.weight", "Lfm2MoeRunner");
            lw.shortconv_out_proj =
                require_tensor(pool, p + "shortconv.out_proj.weight", "Lfm2MoeRunner");
        }

        if (lw.is_dense_ffn) {
            lw.ffn_gate = require_tensor(pool, p + "ffn_gate.weight", "Lfm2MoeRunner");
            lw.ffn_up = require_tensor(pool, p + "ffn_up.weight", "Lfm2MoeRunner");
            lw.ffn_down = require_tensor(pool, p + "ffn_down.weight", "Lfm2MoeRunner");
        } else {
            lw.router = require_tensor(pool, p + "ffn_gate_inp.weight", "Lfm2MoeRunner");
            if (has_tensor(pool, p + "exp_probs_b.bias")) {
                lw.router_bias = require_tensor(pool, p + "exp_probs_b.bias", "Lfm2MoeRunner");
                lw.has_router_bias = true;
                lw.router_bias_host.resize(cfg_.n_experts, 0.0f);
                std::memcpy(lw.router_bias_host.data(),
                            dense_base + lw.router_bias.offset,
                            cfg_.n_experts * sizeof(float));
            }
            lw.expert_layout = pool.expert_layout(l);
        }
    }

    // Allocate single unified scratch heap sized for `allocated_max_chunk_tokens_`.
    const std::size_t M = allocated_max_chunk_tokens_;
    const std::size_t H = cfg_.d_model;
    const std::size_t q_dim = static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head;
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.uniform_kv_heads()) * cfg_.d_head;
    const std::size_t ffn_dim = std::max<std::size_t>(cfg_.d_ff, 1u);
    const std::size_t E = std::max<std::size_t>(cfg_.n_experts, 1u);
    const std::size_t K = std::max<std::size_t>(cfg_.top_k_experts, 1u);

    std::size_t cursor = 0;
    auto alloc = [&](std::size_t bytes) -> std::size_t {
        const std::size_t off = cursor;
        cursor += align256(bytes);
        return off;
    };

    off_hidden_ = alloc(M * H * sizeof(std::uint16_t));
    off_norm_ = alloc(M * H * sizeof(std::uint16_t));
    off_in_proj_ = alloc(M * 3 * H * sizeof(std::uint16_t));
    off_conv_out_ = alloc(M * H * sizeof(std::uint16_t));
    off_q_ = alloc(M * std::max<std::size_t>(q_dim, 1u) * sizeof(std::uint16_t));
    off_k_ = alloc(M * std::max<std::size_t>(kv_dim, 1u) * sizeof(std::uint16_t));
    off_v_ = alloc(M * std::max<std::size_t>(kv_dim, 1u) * sizeof(std::uint16_t));
    off_attn_out_ = alloc(M * std::max<std::size_t>(q_dim, 1u) * sizeof(std::uint16_t));
    off_ffn_gate_ = alloc(M * ffn_dim * sizeof(std::uint16_t));
    off_ffn_up_ = alloc(M * ffn_dim * sizeof(std::uint16_t));
    off_tmp_ = alloc(M * H * sizeof(std::uint16_t));
    off_router_logits_ = alloc(M * E * sizeof(float));
    off_topk_ids_ = alloc(M * K * sizeof(std::uint32_t));
    off_topk_weights_ = alloc(M * K * sizeof(float));
    off_slot_table_ = alloc(E * sizeof(metal::MoEExpertSlot));
    off_moe_out_ = alloc(M * H * sizeof(std::uint16_t));
    off_moe_scratch_ = alloc(metal::MoEKernels::scratch_bytes(
        static_cast<std::uint32_t>(M),
        static_cast<std::uint32_t>(E),
        static_cast<std::uint32_t>(K),
        static_cast<std::uint32_t>(H),
        static_cast<std::uint32_t>(std::max<std::size_t>(cfg_.expert_ff, 1u))));
    off_logits_ = alloc(static_cast<std::size_t>(cfg_.vocab_size) * sizeof(float));
    off_topk_scratch_ = alloc(metal::DenseKernels::topk_scratch_bytes(cfg_.vocab_size, 256u));
    off_topk_out_[0] = alloc(256u * sizeof(metal::TopKCandidate));
    off_topk_out_[1] = alloc(256u * sizeof(metal::TopKCandidate));
    off_token_ids_ = alloc(M * sizeof(std::uint32_t));

    scratch_ = metal::ScratchHeap(cursor, device_.handle());
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
}

Lfm2MoeRunner::~Lfm2MoeRunner() {
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

void Lfm2MoeRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    max_chunk_tokens_ = std::clamp<std::uint32_t>(chunk_tokens, 1u, allocated_max_chunk_tokens_);
}

MoeRunnerSnapshot Lfm2MoeRunner::snapshot() const {
    MoeRunnerSnapshot snap;
    snap.scratch_bytes = scratch_reserved_;
    populate_moe_snapshot_common(snap, pool_, ledger_);
    return snap;
}

ActivePrefixState Lfm2MoeRunner::create_prefix_state(std::uint32_t max_seq_len,
                                                     metal::KvQuantType kv_type) const {
    ActivePrefixState st;
    st.n_layers = cfg_.n_layers;
    st.page_tokens = kDefaultKvPageTokens;
    st.max_pages = (max_seq_len + kDefaultKvPageTokens - 1u) / kDefaultKvPageTokens;
    st.current_seq_len = 0;
    st.kv_type = kv_type;
    st.attn_cfg = cfg_.attn_config(kv_type);

    const std::size_t page_table_bytes =
        std::max<std::size_t>(st.max_pages, 1u) * sizeof(std::uint32_t);
    const std::size_t kv_bytes =
        st.attn_cfg.n_kv_heads > 0
            ? static_cast<std::size_t>(st.max_pages) *
                  metal::PagedAttention::kv_page_bytes(st.attn_cfg)
            : 0u;
    const std::size_t conv_bytes = cfg_.conv_state_bytes_per_layer();

    if (ledger_ != nullptr) {
        const std::uint64_t pt_aligned = page_align(page_table_bytes);
        const std::uint64_t kv_aligned =
            (kv_bytes > 0)
                ? static_cast<std::uint64_t>(cfg_.num_full_attention_layers()) * 2ULL *
                      page_align(kv_bytes)
                : 0ULL;
        const std::uint64_t conv_aligned =
            (conv_bytes > 0)
                ? static_cast<std::uint64_t>(cfg_.num_shortconv_layers()) * page_align(conv_bytes)
                : 0ULL;
        const std::uint64_t total_reserve = pt_aligned + kv_aligned + conv_aligned;
        if (total_reserve > 0) {
            const std::uint64_t reserved =
                ledger_->reserve(total_reserve, LedgerCategory::PrefixState);
            st.ledger_lease =
                ActivePrefixState::LedgerLease(ledger_, reserved, LedgerCategory::PrefixState);
        }
    }

    st.page_table_buf = metal::ZeroCopyBuffer(page_table_bytes);
    auto* pt = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t p = 0; p < st.max_pages; ++p) pt[p] = p;

    st.layer_state_index.assign(cfg_.n_layers, 0);
    st.layer_is_full_attention.assign(cfg_.n_layers, false);

    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if (cfg_.is_full_attention(l)) {
            st.layer_is_full_attention[l] = true;
            st.layer_state_index[l] = st.attn_kv.size();
            ActivePrefixState::AttentionLayerKv kv;
            kv.layer_idx = l;
            kv.k_pages = metal::ZeroCopyBuffer(kv_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(kv_bytes);
            st.attn_kv.push_back(std::move(kv));
        } else {
            st.layer_is_full_attention[l] = false;
            st.layer_state_index[l] = st.conv_states.size();
            metal::ZeroCopyBuffer conv(conv_bytes);
            std::memset(conv.contents(), 0, conv_bytes);
            st.conv_states.push_back(std::move(conv));
        }
    }
    return st;
}

void Lfm2MoeRunner::route_sigmoid_topk_host(const LayerView& lw,
                                            std::uint32_t chunk_tokens,
                                            std::uint32_t* out_ids,
                                            float* out_weights) const {
    const auto* logits = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_logits_);
    const std::uint32_t E = cfg_.n_experts;
    const std::uint32_t K = std::min(cfg_.top_k_experts, E);
    std::vector<float> probs(E);
    std::vector<float> scores(E);

    for (std::uint32_t t = 0; t < chunk_tokens; ++t) {
        const float* row = logits + static_cast<std::size_t>(t) * E;
        for (std::uint32_t e = 0; e < E; ++e) {
            const float v = row[e];
            const float p = 1.0f / (1.0f + std::exp(-v));
            probs[e] = p;
            scores[e] = lw.has_router_bias ? (p + lw.router_bias_host[e]) : p;
        }
        // Deterministic top-K by (score desc, expert_id asc).
        float w_sum = 0.0f;
        for (std::uint32_t k = 0; k < K; ++k) {
            float best_score = -INFINITY;
            std::uint32_t best_id = 0;
            for (std::uint32_t e = 0; e < E; ++e) {
                if (scores[e] > best_score) {
                    best_score = scores[e];
                    best_id = e;
                }
            }
            out_ids[static_cast<std::size_t>(t) * K + k] = best_id;
            out_weights[static_cast<std::size_t>(t) * K + k] = probs[best_id];
            w_sum += probs[best_id];
            scores[best_id] = -INFINITY;
        }
        if (w_sum > 0.0f) {
            const float inv = 1.0f / w_sum;
            for (std::uint32_t k = 0; k < K; ++k) {
                out_weights[static_cast<std::size_t>(t) * K + k] *= inv;
            }
        }
    }
}

void Lfm2MoeRunner::submit_and_wait_expert_loads(std::uint32_t layer,
                                                 const std::vector<ExpertMissLoad>& loads,
                                                 std::uint32_t ring_side) {
    if (loads.empty()) return;
    const auto& pack = pool_->weight_pack();
    const bool is_m1pack = pack.is_m1pack();
    const std::uint64_t stride = pool_->slot_stride_bytes();
    auto* cache_base = static_cast<std::uint8_t*>(pool_->expert_cache_buffer().contents());
    auto* ring_base = static_cast<std::uint8_t*>(pool_->staging_ring_buffer().contents());
    const std::size_t ring_side_off =
        pool_->elastic_staging()
            ? 0u
            : static_cast<std::size_t>(ring_side) * pool_->budget().staging_slots_per_side * stride;

    std::vector<ExpertStreamer::Job> jobs;
    jobs.reserve(loads.size() * (is_m1pack ? 1u : 3u));
    for (const auto& item : loads) {
        const auto* ext = pack.find_expert(layer, item.expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Lfm2MoeRunner: missing expert extent for layer " +
                                     std::to_string(layer) + " expert " +
                                     std::to_string(item.expert_id));
        }
        void* dst = (item.pool_id == 0u)
                        ? (cache_base + static_cast<std::size_t>(item.slot_index) * stride)
                        : (ring_base + ring_side_off +
                           static_cast<std::size_t>(item.slot_index) * stride);
        auto item_jobs = expert_stream_jobs(*ext, is_m1pack, dst);
        for (auto& j : item_jobs) {
            jobs.push_back(std::move(j));
        }
    }
    auto batch = pool_->streamer().submit(std::move(jobs), /*high_priority=*/true);
    batch.wait();
}

std::uint32_t Lfm2MoeRunner::run_chunk(std::uint32_t chunk_tokens,
                                      std::uint32_t start_pos,
                                      ActivePrefixState& state,
                                      bool prefill_math,
                                      bool run_lm_head,
                                      std::uint32_t lm_head_row,
                                      std::uint32_t top_k,
                                      std::uint32_t topk_slot) {
    void* buf = scratch_.native_buffer();
    const std::uint32_t H = cfg_.d_model;
    std::uint32_t cb_count = 0;

    // Keep one command buffer open across non-host-sync work:
    //   - Embed + leading dense layers + layer L0's attn/shortconv + router share 1 CB.
    //   - Each MoE layer waits only after its router logits, then keeps the post-MoE
    //     compute CB open to absorb the next layer's attn/shortconv + ffn_norm + router
    //     (or final LM head + top-k).
    // This reduces commit_and_wait() calls from (1 + 2*dense + 3*moe [+ lm_head [+ topk]])
    // to exactly (moe + 1) per chunk (e.g. 119-121 -> 39 on LFM2.5-24B-A2B).
    void* cb = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cb);
    std::optional<LayerPlacementScope> active_scope;

    auto flush_cb = [&]() {
        if (enc != nullptr) {
            kernels_.end_compute_encoder(enc);
            enc = nullptr;
        }
        kernels_.commit_and_wait(cb);
        ++cb_count;
        active_scope.reset();
        cb = nullptr;
    };

    // Embed tokens into hidden_[0..chunk_tokens).
    kernels_.encode_embed_lookup(enc, token_embd_.qtype, token_embd_.mtl_buffer,
                                 token_embd_.offset, buf, off_token_ids_, buf, off_hidden_,
                                 chunk_tokens, H, /*out_is_f16=*/true);

    for (const auto& lw : layers_) {
        // 1. Attention / short-conv sub-layer.
        kernels_.encode_rmsnorm(enc, buf, off_hidden_, lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                                buf, off_norm_, chunk_tokens, H, cfg_.rms_norm_eps, 0.0f, true,
                                false, true, true);
        if (!lw.is_full_attention) {
            const std::size_t conv_idx = state.layer_state_index[lw.layer_idx];
            void* conv_state_buf = state.conv_states[conv_idx].native_buffer();
            encode_linear(kernels_, enc, lw.shortconv_in_proj, buf, off_norm_, buf, off_in_proj_,
                          chunk_tokens, true, true, prefill_math);
            lfm2_kernels_.encode_shortconv(enc, buf, off_in_proj_, lw.shortconv_conv.mtl_buffer,
                                           lw.shortconv_conv.offset, conv_state_buf, 0, buf,
                                           off_conv_out_, H, chunk_tokens, cfg_.conv_l_cache,
                                           /*io_is_f16=*/true);
            encode_linear_add(kernels_, enc, lw.shortconv_out_proj, buf, off_conv_out_, buf,
                              off_hidden_, buf, off_tmp_, chunk_tokens, true, true, prefill_math);
        } else {
            const std::uint32_t n_q = cfg_.n_q_heads;
            const std::uint32_t n_kv = cfg_.kv_heads_for(lw.layer_idx);
            const std::uint32_t d_head = cfg_.d_head;
            encode_linear(kernels_, enc, lw.attn_q, buf, off_norm_, buf, off_q_, chunk_tokens, true,
                          true, prefill_math);
            encode_linear(kernels_, enc, lw.attn_k, buf, off_norm_, buf, off_k_, chunk_tokens, true,
                          true, prefill_math);
            encode_linear(kernels_, enc, lw.attn_v, buf, off_norm_, buf, off_v_, chunk_tokens, true,
                          true, prefill_math);
            kernels_.encode_rmsnorm(enc, buf, off_q_, lw.attn_q_norm.mtl_buffer,
                                    lw.attn_q_norm.offset, buf, off_q_, chunk_tokens * n_q, d_head,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true, true);
            kernels_.encode_rmsnorm(enc, buf, off_k_, lw.attn_k_norm.mtl_buffer,
                                    lw.attn_k_norm.offset, buf, off_k_, chunk_tokens * n_kv, d_head,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true, true);
            kernels_.encode_rope(enc, buf, off_q_, buf, off_q_, nullptr, 0, chunk_tokens, n_q,
                                 d_head, d_head, start_pos, cfg_.rope_freq_base, 1.0f,
                                 /*is_neox=*/true, /*io_is_f16=*/true);
            kernels_.encode_rope(enc, buf, off_k_, buf, off_k_, nullptr, 0, chunk_tokens, n_kv,
                                 d_head, d_head, start_pos, cfg_.rope_freq_base, 1.0f,
                                 /*is_neox=*/true, /*io_is_f16=*/true);
            const std::size_t kv_idx = state.layer_state_index[lw.layer_idx];
            auto& kv = state.attn_kv[kv_idx];
            auto attn_cfg = state.attn_cfg;
            attn_cfg.n_kv_heads = n_kv;
            kernels_.end_compute_encoder(enc);
            paged_attn_.append_kv_offset(cb, attn_cfg, buf, off_k_, buf, off_v_, kv.k_buf(),
                                         kv.v_buf(), state.page_table_for(kv), start_pos,
                                         chunk_tokens);
            paged_attn_.forward_offset_split_auto(
                cb, attn_cfg, buf, off_q_, kv.k_buf(), kv.v_buf(), state.page_table_for(kv), buf,
                off_attn_out_, start_pos, chunk_tokens, start_pos + chunk_tokens,
                /*force_tiled=*/prefill_math);
            enc = kernels_.begin_compute_encoder(cb);
            encode_linear_add(kernels_, enc, lw.attn_output, buf, off_attn_out_, buf, off_hidden_,
                              buf, off_tmp_, chunk_tokens, true, true, prefill_math);
        }

        // 2. FFN sub-layer (dense warmup or expert-streamed MoE).
        kernels_.encode_rmsnorm(enc, buf, off_hidden_, lw.ffn_norm.mtl_buffer, lw.ffn_norm.offset,
                                buf, off_norm_, chunk_tokens, H, cfg_.rms_norm_eps, 0.0f, true,
                                false, true, true);
        if (lw.is_dense_ffn) {
            encode_linear(kernels_, enc, lw.ffn_gate, buf, off_norm_, buf, off_ffn_gate_,
                          chunk_tokens, true, true, prefill_math);
            encode_linear(kernels_, enc, lw.ffn_up, buf, off_norm_, buf, off_ffn_up_, chunk_tokens,
                          true, true, prefill_math);
            kernels_.encode_swiglu(enc, buf, off_ffn_gate_, buf, off_ffn_up_, buf, off_ffn_gate_,
                                   chunk_tokens * cfg_.d_ff, /*io_is_f16=*/true);
            encode_linear_add(kernels_, enc, lw.ffn_down, buf, off_ffn_gate_, buf, off_hidden_, buf,
                              off_tmp_, chunk_tokens, true, true, prefill_math);
        } else {
            // Router logits require host readout for exact sigmoid+bias top-k and expert placement.
            encode_linear(kernels_, enc, lw.router, buf, off_norm_, buf, off_router_logits_,
                          chunk_tokens, /*x_is_f16=*/true, /*y_is_f16=*/false,
                          /*force_gemm=*/false);
            flush_cb();

            const std::uint32_t E = cfg_.n_experts;
            const std::uint32_t K = std::min(cfg_.top_k_experts, E);
            auto* topk_ids = reinterpret_cast<std::uint32_t*>(
                static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_ids_);
            auto* topk_weights = reinterpret_cast<float*>(
                static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_weights_);
            route_sigmoid_topk_host(lw, chunk_tokens, topk_ids, topk_weights);

            std::vector<std::uint32_t> routed;
            routed.reserve(static_cast<std::size_t>(chunk_tokens) * K);
            for (std::size_t i = 0; i < static_cast<std::size_t>(chunk_tokens) * K; ++i) {
                routed.push_back(topk_ids[i]);
            }

            const std::uint32_t ring_side = 0u;
            LayerPlacementRequest req;
            req.layer = lw.layer_idx;
            req.routed_experts = routed;
            req.mode = prefill_math ? PlacementMode::ModeAPrefill : PlacementMode::ModeBDecode;
            req.verify_policy = VerifyAdmissionPolicy::AdmitAll;
            req.ring_slots = pool_->budget().staging_slots_per_side;
            req.allow_admission = true;
            req.deduplicate = true;
            req.admit_misses_to_cache = !prefill_math;
            req.overflow_to_cache = prefill_math;

            active_scope.emplace(residency_.place_layer(req));
            submit_and_wait_expert_loads(lw.layer_idx, active_scope->misses, ring_side);

            auto* slot_table = reinterpret_cast<metal::MoEExpertSlot*>(
                static_cast<std::uint8_t*>(scratch_.contents()) + off_slot_table_);
            for (std::uint32_t e = 0; e < E; ++e) {
                slot_table[e] = {kMoEInvalidPool, 0u};
            }
            for (const auto& p : active_scope->placements) {
                if (p.expert_id < E) {
                    slot_table[p.expert_id] = {p.pool_id, p.slot_index};
                }
            }

            const std::size_t ring_side_off =
                pool_->elastic_staging()
                    ? 0u
                    : static_cast<std::size_t>(ring_side) * pool_->budget().staging_slots_per_side *
                          pool_->slot_stride_bytes();

            cb = kernels_.new_command_buffer();
            moe_kernels_.encode_moe_forward(
                cb,
                to_metal_quant(lw.expert_layout.gate_type, "Lfm2MoeRunner"),
                to_metal_quant(lw.expert_layout.down_type, "Lfm2MoeRunner"),
                metal::MoEActivation::SwiGLU,
                pool_->expert_cache_buffer().native_buffer(),
                0,
                pool_->staging_ring_buffer().native_buffer(),
                ring_side_off,
                buf,
                off_slot_table_,
                pool_->slot_stride_bytes(),
                lw.expert_layout.gate_offset,
                lw.expert_layout.up_offset,
                lw.expert_layout.down_offset,
                nullptr,
                0,
                buf,
                off_norm_,
                buf,
                off_topk_ids_,
                buf,
                off_topk_weights_,
                buf,
                off_moe_out_,
                buf,
                off_moe_scratch_,
                chunk_tokens,
                E,
                K,
                H,
                cfg_.expert_ff,
                /*x_is_f16=*/true,
                /*out_is_f16=*/true,
                /*topk_slots_buf=*/nullptr,
                0,
                /*force_prefill=*/prefill_math);
            enc = kernels_.begin_compute_encoder(cb);
            kernels_.encode_residual_add(enc, buf, off_hidden_, buf, off_moe_out_, buf, off_hidden_,
                                         chunk_tokens * H, 1.0f, /*io_is_f16=*/true);
        }
    }

    if (run_lm_head) {
        encode_lm_head(enc, lm_head_row);
        if (top_k > 0) {
            kernels_.encode_topk(enc, buf, off_logits_, buf, off_topk_out_[topk_slot], buf,
                                 off_topk_scratch_, cfg_.vocab_size, top_k,
                                 /*logits_are_f16=*/false);
        }
    }

    flush_cb();
    return cb_count;
}

void Lfm2MoeRunner::encode_lm_head(void* enc, std::uint32_t token_row_idx) {
    void* buf = scratch_.native_buffer();
    const std::size_t row_off =
        off_hidden_ + static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    kernels_.encode_rmsnorm(enc, buf, row_off, output_norm_.mtl_buffer, output_norm_.offset, buf,
                            off_norm_, 1u, cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true,
                            true);
    encode_linear(kernels_, enc, output_weight_, buf, off_norm_, buf, off_logits_, 1u,
                  /*x_is_f16=*/true, /*y_is_f16=*/false, /*force_gemm=*/false);
}

void Lfm2MoeRunner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cb = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cb);
    encode_lm_head(enc, token_row_idx);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cb);
}

const float* Lfm2MoeRunner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
}

PrefillStats Lfm2MoeRunner::prefill(std::span<const std::int32_t> tokens,
                                    ActivePrefixState& state,
                                    std::uint32_t start_pos) {
    const auto t0 = std::chrono::steady_clock::now();
    PrefillStats stats;
    std::uint32_t offset = 0;
    const auto total = static_cast<std::uint32_t>(tokens.size());
    while (offset < total) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, total - offset);
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
        for (std::uint32_t i = 0; i < chunk; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }
        stats.command_buffers_submitted +=
            run_chunk(chunk, start_pos + offset, state, /*prefill_math=*/true);
        offset += chunk;
        stats.tokens_processed += chunk;
    }
    state.current_seq_len = std::max(state.current_seq_len, start_pos + total);
    const auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return stats;
}

WarmPrefillResult Lfm2MoeRunner::prefill_warm(std::span<const std::int32_t> tokens,
                                              Lfm2MoePrefixPool& pool,
                                              ActivePrefixState& state,
                                              const WarmPrefillOptions& opts) {
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    return run_warm_turn(*this, pool, tokens, state, opts, policy);
}

std::span<const metal::TopKCandidate> Lfm2MoeRunner::decode_step(std::int32_t token_id,
                                                                 std::uint32_t pos,
                                                                 ActivePrefixState& state,
                                                                 std::uint32_t top_k) {
    const std::uint32_t k = std::clamp<std::uint32_t>(top_k, 1u, 256u);
    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);

    const std::uint32_t slot = decode_slot_ & 1u;
    ++decode_slot_;
    run_chunk(1u, pos, state, /*prefill_math=*/false, /*run_lm_head=*/true, /*lm_head_row=*/0u,
              /*top_k=*/k, /*topk_slot=*/slot);
    state.current_seq_len = std::max(state.current_seq_len, pos + 1u);

    const auto* out = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return {out, k};
}

std::vector<float> Lfm2MoeRunner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                  ActivePrefixState& state,
                                                  std::uint32_t start_pos) {
    if (tokens.empty()) return {};
    const auto total = static_cast<std::uint32_t>(tokens.size());
    std::uint32_t offset = 0;
    while (offset < total) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, total - offset);
        const bool is_last = (offset + chunk) == total;
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
        for (std::uint32_t i = 0; i < chunk; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }
        run_chunk(chunk, start_pos + offset, state, /*prefill_math=*/true,
                  /*run_lm_head=*/is_last, /*lm_head_row=*/is_last ? (chunk - 1u) : 0u);
        offset += chunk;
    }
    state.current_seq_len = std::max(state.current_seq_len, start_pos + total);

    const auto* logits = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
    return {logits, logits + cfg_.vocab_size};
}

std::vector<float> Lfm2MoeRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                       Lfm2MoePrefixPool& pool,
                                                       ActivePrefixState& state,
                                                       const WarmPrefillOptions& opts,
                                                       WarmPrefillResult* out_result) {
    WarmTurnPolicy policy;
    policy.abort_policy = WarmAbortPolicy::AbortCheckpointOnly;
    policy.reset_on_miss = false;
    policy.reset_on_miss_eval = false;
    return run_eval_logits_warm(*this, pool, tokens, state, opts, out_result, policy);
}

} // namespace m1infer::core
