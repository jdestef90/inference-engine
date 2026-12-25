#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/core/warm_turn.hpp>
#include <m1infer/metal/ane_layer_model.hpp>
#include <m1infer/metal/ane_shared_surface.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace m1infer::core {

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
    if (arch != "qwen35" && arch != "qwen35moe" && arch != "qwen3next") {
        throw std::runtime_error(
            "Qwen35Config: expected architecture 'qwen35'/'qwen35moe'/'qwen3next', got '" + arch +
            "'");
    }
    const std::string p = arch + ".";
    Qwen35Config cfg;
    cfg.architecture = arch;
    // Qwen3-Next is a MoE model (512 experts, 10 active + shared expert).
    cfg.is_moe = arch == "qwen35moe" || arch == "qwen3next";
    cfg.gdn_kv_head_repeat_interleave = arch == "qwen3next";
    cfg.uses_fused_ssm_ba = arch == "qwen3next";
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

struct Qwen35PrefillRunner::AneLayerState {
    std::uint32_t bucket_tokens = 0;
    std::optional<metal::AneLayerModel> pre_gdn;
    std::optional<metal::AneLayerModel> post_gdn;
    metal::AneSharedSurface x_norm;
    metal::AneSharedSurface qkv;
    metal::AneSharedSurface gate;
    metal::AneSharedSurface alpha;
    metal::AneSharedSurface beta;
    metal::AneSharedSurface gdn_out;
    metal::AneSharedSurface x_in;
    metal::AneSharedSurface x_out;
    std::uint64_t reserved_surface_bytes = 0;

    AneLayerState(const Qwen35Config& cfg,
                  std::uint32_t M,
                  const std::string& model_path)
        : bucket_tokens(M)
        , x_norm({1, M, cfg.d_model}, 2)
        , qkv({1, M, (2u * cfg.ssm_group_count + cfg.ssm_time_step_rank) * cfg.ssm_state_size}, 2)
        , gate({1, M, cfg.ssm_time_step_rank * cfg.ssm_state_size}, 2)
        , alpha({1, M, cfg.ssm_time_step_rank}, 2)
        , beta({1, M, cfg.ssm_time_step_rank}, 2)
        , gdn_out({1, M, cfg.ssm_time_step_rank * cfg.ssm_state_size}, 2)
        , x_in({1, M, cfg.d_model}, 2)
        , x_out({1, M, cfg.d_model}, 2) {
        if (!model_path.empty()) {
            pre_gdn.emplace(model_path, "pre_gdn");
            post_gdn.emplace(model_path, "post_gdn");
        }
    }

    std::uint64_t surface_bytes() const {
        return static_cast<std::uint64_t>(x_norm.size_bytes()) +
               qkv.size_bytes() +
               gate.size_bytes() +
               alpha.size_bytes() +
               beta.size_bytes() +
               gdn_out.size_bytes() +
               x_in.size_bytes() +
               x_out.size_bytes();
    }
};

void Qwen35PrefillRunner::insert_ane_layer_state(std::uint32_t layer_idx,
                                                 std::uint32_t bucket_tokens,
                                                 std::unique_ptr<AneLayerState> state) {
    const std::uint64_t surface_reserved = page_align(state->surface_bytes());
    if (ledger_ != nullptr && surface_reserved > 0) {
        state->reserved_surface_bytes =
            ledger_->reserve(surface_reserved, LedgerCategory::Scratch);
    }

    const std::uint64_t key = ane_layer_key(layer_idx, bucket_tokens);
    auto existing = ane_layers_.find(key);
    if (existing != ane_layers_.end()) {
        const std::uint64_t old_reserved = existing->second->reserved_surface_bytes;
        if (ledger_ != nullptr && old_reserved > 0) {
            ledger_->release(old_reserved, LedgerCategory::Scratch);
        }
        ane_surface_reserved_ -= old_reserved;
        ane_layers_.erase(existing);
    }

    ane_surface_reserved_ += state->reserved_surface_bytes;
    ane_layers_.emplace(key, std::move(state));
}

void Qwen35PrefillRunner::attach_ane_layer(std::uint32_t layer_idx,
                                           std::uint32_t bucket_tokens,
                                           const std::string& model_path) {
    if (bucket_tokens == 0) {
        throw std::invalid_argument("Qwen35PrefillRunner::attach_ane_layer: bucket_tokens must be > 0");
    }
    auto state = std::make_unique<AneLayerState>(cfg_, bucket_tokens, model_path);
    insert_ane_layer_state(layer_idx, bucket_tokens, std::move(state));
}

bool Qwen35PrefillRunner::load_ane_bundle(const AneBundleManifest& manifest,
                                          const std::filesystem::path& bundle_dir,
                                          std::string* error_out,
                                          const AneLayerAttachFn& attach_fn) {
    clear_ane_layers();

    std::vector<const AneBundleLayerEntry*> compiled_entries;
    std::uint64_t total_bytes = 0;
    for (const auto& entry : manifest.layers) {
        if (!entry.compiled) {
            continue;
        }
        if (entry.bucket_tokens == 0 || entry.mlmodelc_path.empty()) {
            if (error_out != nullptr) {
                *error_out = "invalid compiled entry at layer " +
                             std::to_string(entry.layer_index);
            }
            return false;
        }
        const std::filesystem::path model_path = bundle_dir / entry.mlmodelc_path;
        std::error_code ec;
        if (!std::filesystem::exists(model_path, ec)) {
            if (error_out != nullptr) {
                *error_out = "missing compiled .mlmodelc for layer " +
                             std::to_string(entry.layer_index) + ": " +
                             model_path.string();
            }
            return false;
        }
        const std::uint64_t layer_bytes =
            entry.bytes > 0 ? entry.bytes : directory_size_bytes(model_path);
        total_bytes += layer_bytes;
        compiled_entries.push_back(&entry);
    }

    if (compiled_entries.empty()) {
        if (error_out != nullptr) {
            *error_out = "manifest contains no compiled layers";
        }
        return false;
    }

    // Reserve ANE bundle residency in the 13.5 GiB Memory Ledger under
    // LedgerCategory::Weights before loading CoreML layer models so oversized
    // bundles fail cleanly and fall back to Metal GPU.
    if (ledger_ != nullptr && total_bytes > 0) {
        try {
            ane_bundle_reserved_ =
                ledger_->reserve(page_align(total_bytes), LedgerCategory::Weights);
        } catch (const std::bad_alloc&) {
            if (error_out != nullptr) {
                *error_out = "ANE bundle (" + std::to_string(total_bytes) +
                             " bytes) exceeds remaining Memory Ledger ceiling";
            }
            return false;
        }
    }
    ane_bundle_bytes_ = total_bytes;

    try {
        for (const AneBundleLayerEntry* entry : compiled_entries) {
            const std::filesystem::path model_path = bundle_dir / entry->mlmodelc_path;
            if (attach_fn) {
                attach_fn(entry->layer_index, entry->bucket_tokens, model_path.string());
                // Reserve and track AneSharedSurface buffers even when using the
                // test seam so ane_layer_count() and Scratch ledger reflect reality.
                auto state = std::make_unique<AneLayerState>(
                    cfg_, entry->bucket_tokens, std::string{});
                insert_ane_layer_state(entry->layer_index, entry->bucket_tokens, std::move(state));
            } else {
                attach_ane_layer(entry->layer_index, entry->bucket_tokens, model_path.string());
            }
        }
    } catch (const std::exception& e) {
        clear_ane_layers();
        if (error_out != nullptr) {
            *error_out = e.what();
        }
        return false;
    }

    return true;
}

bool Qwen35PrefillRunner::has_ane_layer(std::uint32_t layer_idx) const {
    for (const auto& [key, _] : ane_layers_) {
        if (static_cast<std::uint32_t>(key >> 32) == layer_idx) {
            return true;
        }
    }
    return false;
}

void Qwen35PrefillRunner::set_ane_sync_callbacks(AneSyncCallbacks callbacks) {
    ane_sync_ = std::move(callbacks);
}

void Qwen35PrefillRunner::clear_ane_layers() {
    ane_layers_.clear();
    ane_bundle_bytes_ = 0;
    if (ledger_ != nullptr && ane_surface_reserved_ > 0) {
        ledger_->release(ane_surface_reserved_, LedgerCategory::Scratch);
        ane_surface_reserved_ = 0;
    }
    if (ledger_ != nullptr && ane_bundle_reserved_ > 0) {
        ledger_->release(ane_bundle_reserved_, LedgerCategory::Weights);
        ane_bundle_reserved_ = 0;
    }
}

void Qwen35PrefillRunner::ensure_wy_scratch(std::uint32_t n_tokens) {
    if (n_tokens <= 1) {
        return;
    }
    const auto ssm = cfg_.ssm_config();
    const std::uint32_t n_chunks = (n_tokens + 63u) / 64u;
    auto align_up = [](std::size_t v) { return (v + 255u) & ~std::size_t(255u); };
    const std::size_t qk_bytes = align_up(static_cast<std::size_t>(n_tokens) * ssm.n_k_heads * ssm.d_head * sizeof(float));
    const std::size_t uw_bytes = align_up(static_cast<std::size_t>(n_tokens) * ssm.n_v_heads * ssm.d_head * sizeof(float));
    const std::size_t a_bytes = align_up(static_cast<std::size_t>(n_chunks) * ssm.n_v_heads * 64u * 64u * sizeof(float));
    const std::size_t gamma_bytes = align_up(static_cast<std::size_t>(n_tokens) * ssm.n_v_heads * sizeof(float));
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

Qwen35PrefillRunner::~Qwen35PrefillRunner() {
    clear_ane_layers();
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

    // Stage 2b ANE GDN layer path: runs pre_gdn and post_gdn on ANE over
    // zero-copy AneSharedSurface buffers while keeping RMSNorm (pre) and the
    // GatedDeltaNet recurrence on Metal GPU.
    if (!lw.is_full_attention && !ane_layers_.empty() &&
        ane_sync_.flush_and_wait && ane_sync_.reopen_encoder) {
        // Exact match first; otherwise pad to the smallest compiled bucket >= M
        // when utilization is >= 50% (since pre_gdn and post_gdn are token-wise
        // [1, B, C] graphs and GDN recurrence still runs on Metal for M rows).
        auto it = ane_layers_.find(ane_layer_key(lw.layer_idx, M));
        std::uint32_t bucket_m = M;
        if (it == ane_layers_.end() && M >= 64u) {
            std::uint32_t best_b = 0;
            auto best_it = ane_layers_.end();
            for (auto cand = ane_layers_.begin(); cand != ane_layers_.end(); ++cand) {
                const std::uint32_t l = static_cast<std::uint32_t>(cand->first >> 32);
                const std::uint32_t b = static_cast<std::uint32_t>(cand->first & 0xFFFFFFFFu);
                if (l == lw.layer_idx && b > M && M * 2u >= b && (best_b == 0 || b < best_b)) {
                    best_b = b;
                    best_it = cand;
                }
            }
            if (best_it != ane_layers_.end()) {
                it = best_it;
                bucket_m = best_b;
            }
        }
        if (it != ane_layers_.end() && it->second->pre_gdn && it->second->post_gdn) {
            AneLayerState& ane = *it->second;
            const std::size_t x_bytes =
                static_cast<std::size_t>(M) * cfg_.d_model * sizeof(std::uint16_t);
            const std::size_t pad_x_bytes =
                static_cast<std::size_t>(bucket_m - M) * cfg_.d_model * sizeof(std::uint16_t);

            // 1. Pre-SSM RMSNorm on Metal GPU directly into zero-copy AneSharedSurface.
            kernels_.encode_rmsnorm(cmd_buf,
                                    x_buf, x_off,
                                    lw.attn_norm.mtl_buffer, lw.attn_norm.offset,
                                    ane.x_norm.metal_buffer(), 0,
                                    M, cfg_.d_model, cfg_.rms_norm_eps,
                                    /*weight_offset=*/0.0f,
                                    /*x_is_f16=*/true, /*w_is_f16=*/false, /*out_is_f16=*/true);
            ane_sync_.flush_and_wait();
            if (pad_x_bytes > 0) {
                std::memset(static_cast<std::uint8_t*>(ane.x_norm.base_address()) + x_bytes,
                            0, pad_x_bytes);
            }

            // 2. pre_gdn projections on ANE over AneSharedSurface (zero-copy).
            ane.pre_gdn->predict(
                {{"x_norm", &ane.x_norm}},
                {{"qkv", &ane.qkv}, {"gate", &ane.gate}, {"alpha", &ane.alpha}, {"beta", &ane.beta}});

            // 3. GatedDeltaNet recurrence on Metal GPU reading/writing AneSharedSurface directly.
            cmd_buf = ane_sync_.reopen_encoder();
            const std::size_t ssm_idx = active_prefix_state.layer_state_index[lw.layer_idx];
            auto& ssm_state = active_prefix_state.ssm_states[ssm_idx];
            ensure_wy_scratch(M);
            gdn_.forward_offset(cmd_buf, cfg_.ssm_config(),
                                ane.qkv.metal_buffer(), 0,
                                ane.alpha.metal_buffer(), 0,
                                ane.beta.metal_buffer(), 0,
                                ane.gate.metal_buffer(), 0,
                                lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset,
                                lw.ssm_a.mtl_buffer, lw.ssm_a.offset,
                                lw.ssm_dt_bias.mtl_buffer, lw.ssm_dt_bias.offset,
                                lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset,
                                ssm_state,
                                ane.gdn_out.metal_buffer(), 0,
                                M,
                                wy_scratch_.native_buffer(), 0, wy_scratch_.size());
            ane_sync_.flush_and_wait();

            // 4. post_gdn (ssm_out + residual + post_norm + SwiGLU FFN + residual) on ANE.
            if (pad_x_bytes > 0) {
                const std::size_t gdn_dim =
                    static_cast<std::size_t>(cfg_.ssm_time_step_rank) * cfg_.ssm_state_size;
                const std::size_t gdn_bytes =
                    static_cast<std::size_t>(M) * gdn_dim * sizeof(std::uint16_t);
                const std::size_t pad_gdn_bytes =
                    static_cast<std::size_t>(bucket_m - M) * gdn_dim * sizeof(std::uint16_t);
                std::memset(static_cast<std::uint8_t*>(ane.gdn_out.base_address()) + gdn_bytes,
                            0, pad_gdn_bytes);
            }
            if (x_buf != ane.x_in.metal_buffer() || x_off != 0) {
                const auto* src = static_cast<const std::uint8_t*>(
                                      metal::metal_buffer_contents(x_buf)) + x_off;
                std::memcpy(ane.x_in.base_address(), src, x_bytes);
            }
            if (pad_x_bytes > 0) {
                std::memset(static_cast<std::uint8_t*>(ane.x_in.base_address()) + x_bytes,
                            0, pad_x_bytes);
            }
            ane.post_gdn->predict(
                {{"gdn_out", &ane.gdn_out}, {"x_in", &ane.x_in}},
                {{"x_out", &ane.x_out}});
            if (x_buf != ane.x_out.metal_buffer() || x_off != 0) {
                auto* dst = static_cast<std::uint8_t*>(
                                metal::metal_buffer_contents(x_buf)) + x_off;
                std::memcpy(dst, ane.x_out.base_address(), x_bytes);
            }

            // Re-open the caller's encoder so subsequent stages proceed cleanly.
            (void)ane_sync_.reopen_encoder();

            PrefillStageResult result;
            result.updated_activations = activation_chunk;
            return result;
        }
    }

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
        ensure_wy_scratch(M);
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
    : Qwen35Runner(Qwen35Config::from_gguf(gguf),
                   pool,
                   opts,
                   ledger,
                   opts.ane_prefill.enabled ? compute_ane_model_fingerprint(gguf) : std::string{}) {}

Qwen35Runner::Qwen35Runner(const weights::WeightPack& pack,
                           const RamResidentModelPool& pool,
                           const Qwen35RunnerOptions& opts,
                           MemoryLedger* ledger)
    : Qwen35Runner(Qwen35Config::from_weight_pack(pack),
                   pool,
                   opts,
                   ledger,
                   [&pack, &opts]() -> std::string {
                       if (!opts.ane_prefill.enabled || pack.is_m1pack()) {
                           return {};
                       }
                       try {
                           const auto gguf = weights::GgufFile::open(pack.path());
                           return compute_ane_model_fingerprint(gguf);
                       } catch (const std::exception&) {
                           return {};
                       }
                   }()) {}

Qwen35Runner::Qwen35Runner(const Qwen35Config& cfg,
                           const RamResidentModelPool& pool,
                           const Qwen35RunnerOptions& opts,
                           MemoryLedger* ledger,
                           std::string ane_model_fingerprint)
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
    if (opts.ane_prefill.enabled) {
        // ANE prefill: snap full chunks to a compiled static shape. Chunk
        // size is invariant for results (chunk-invariance tests), so this only
        // changes how the prompt is split when the ANE path is explicitly on.
        const std::uint32_t bucket = opts.ane_prefill.buckets.largest_fitting(opts.max_chunk_tokens);
        if (bucket > 0) {
            prefill_runner_->set_max_chunk_tokens(bucket);
        }

        // Strict offline bundle lookup — never invokes offline compilation.
        // Any missing, mismatched, or unloadable bundle falls back cleanly to
        // all-Metal GPU without failing model load or serving.
        if (ane_model_fingerprint.empty()) {
            std::cerr << "m1infer: ANE prefill requested, but model fingerprint is unavailable "
                         "(use a raw .gguf paired with `m1infer pack --ane`); "
                         "falling back to Metal GPU\n";
        } else {
            try {
                const std::string cache_key = compute_ane_cache_key({
                    .model_fingerprint = ane_model_fingerprint,
                    .bucket_shapes = opts.ane_prefill.buckets.capacities(),
                    .os_version = metal::ane_host_os_version(),
                    .gpu_name = metal::ane_host_gpu_name(),
                    .quant_scheme = std::string(kAneQuantSchemeU8PerChannel),
                });
                const std::filesystem::path cache_root =
                    opts.ane_prefill.cache_dir.empty()
                        ? default_ane_cache_root()
                        : std::filesystem::path(opts.ane_prefill.cache_dir);
                const AneBundleLoadResult lookup =
                    load_ane_bundle_manifest(cache_root, cache_key, kAneQuantSchemeU8PerChannel);
                if (!lookup.found) {
                    std::cerr << "m1infer: ANE prefill bundle not loaded (" << lookup.reason
                              << "); falling back to Metal GPU\n";
                } else {
                    std::string load_err;
                    if (prefill_runner_->load_ane_bundle(
                            lookup.manifest, lookup.bundle_dir, &load_err)) {
                        std::cerr << "m1infer: loaded ANE prefill bundle ("
                                  << prefill_runner_->ane_layer_count() << " layers, "
                                  << prefill_runner_->ane_bundle_bytes() << " bytes, "
                                  << "cache_key=" << cache_key << ")\n";
                    } else {
                        std::cerr << "m1infer: ANE prefill bundle load failed (" << load_err
                                  << "); falling back to Metal GPU\n";
                    }
                }
            } catch (const std::exception& e) {
                prefill_runner_->clear_ane_layers();
                std::cerr << "m1infer: ANE prefill initialization error (" << e.what()
                          << "); falling back to Metal GPU\n";
            }
        }
    }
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

    // The LM head is a pure M=1 GEMV whose output is immediately reduced to
    // top-k, so it uses the dedicated decode GEMV rather than the small-batch
    // kernel: same per-row block partition and same dot order, but x is
    // loaded per block instead of once per (block, row).
    kernels_.encode_gemv(cmd_buf, output_weight_.qtype,
                         output_weight_.mtl_buffer, output_weight_.offset,
                         sb, prefill_runner_->norm_offset(),
                         sb, prefill_runner_->logits_offset(),
                         static_cast<std::uint32_t>(output_weight_.ne[1]),
                         static_cast<std::uint32_t>(output_weight_.ne[0]),
                         /*x_is_f16=*/true, /*y_is_f16=*/false);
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
            if (prefill_runner_->has_ane_layer(l)) {
                prefill_runner_->set_ane_sync_callbacks({
                    [&]() {
                        kernels_.end_compute_encoder(enc);
                        kernels_.commit_and_wait(cmd);
                        cmd = nullptr;
                        enc = nullptr;
                    },
                    [&]() -> void* {
                        cmd = kernels_.new_command_buffer();
                        enc = kernels_.begin_compute_encoder(cmd);
                        return enc;
                    },
                });
            }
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

namespace {

std::uint32_t qwen35_attn_layers(const Qwen35Config& cfg) {
    std::uint32_t n = 0;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_full_attention(l)) ++n;
    }
    return n;
}

std::uint64_t qwen35_ssm_checkpoint_bytes(const Qwen35Config& cfg) {
    const auto ssm_cfg = cfg.ssm_config();
    return static_cast<std::uint64_t>(ssm_cfg.conv_history_len()) * ssm_cfg.qkv_dim() *
               sizeof(float) +
           static_cast<std::uint64_t>(ssm_cfg.n_v_heads) * ssm_cfg.d_head * ssm_cfg.d_head *
               sizeof(float);
}

PrefixPoolPolicy qwen35_pool_policy(const Qwen35Config& cfg,
                                    metal::KvQuantType kv_type) {
    const auto attn_cfg = cfg.attn_config(kv_type);
    const std::uint64_t page_bytes = metal::PagedAttention::kv_page_bytes(attn_cfg);
    const std::uint64_t ssm_cp_bytes = qwen35_ssm_checkpoint_bytes(cfg);
    PrefixPoolPolicy policy;
    policy.page_tokens = attn_cfg.page_tokens;
    std::uint32_t n_attn = 0;
    for (std::uint32_t l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_full_attention(l)) {
            ++n_attn;
            policy.layers.push_back({l, LayerStateKind::PagedGlobalKV, 2ULL * page_bytes, 0, 0});
        } else {
            policy.layers.push_back({l, LayerStateKind::OpaqueCheckpointState, 0, 0, ssm_cp_bytes});
        }
    }
    policy.kv_layers = n_attn;
    policy.opaque_layers = cfg.n_layers - n_attn;
    policy.store_kv_quant = kv_type == metal::KvQuantType::F16 ? PrefixKvQuant::F16
                                                              : PrefixKvQuant::Q8_0;
    return policy;
}

std::uint64_t qwen35_kv_ledger_bytes(const Qwen35Config& cfg,
                                    metal::KvQuantType kv_type,
                                    std::uint32_t max_pool_pages) {
    const std::uint64_t page_bytes =
        metal::PagedAttention::kv_page_bytes(cfg.attn_config(kv_type));
    return static_cast<std::uint64_t>(qwen35_attn_layers(cfg)) * 2ULL *
           static_cast<std::uint64_t>(std::max<std::uint32_t>(1, max_pool_pages)) * page_bytes;
}

} // namespace

Qwen35PrefixPool::Qwen35PrefixPool(const Qwen35Config& cfg,
                                   MemoryLedger& ledger,
                                   std::uint32_t max_pool_pages,
                                   std::uint64_t max_ram_bytes,
                                   metal::KvQuantType kv_type,
                                   PrefixSpillCallback spill_cb)
    : PrefixPool(&ledger,
                 max_pool_pages,
                 kv_type,
                 metal::PagedAttention::kv_page_bytes(cfg.attn_config(kv_type)),
                 qwen35_kv_ledger_bytes(cfg, kv_type, max_pool_pages),
                 max_ram_bytes,
                 qwen35_pool_policy(cfg, kv_type),
                 std::move(spill_cb))
    , cfg_(cfg)
    , attn_cfg_(cfg.attn_config(kv_type)) {
    allocate_contiguous_backing(
        qwen35_attn_layers(cfg_),
        static_cast<std::uint64_t>(max_pool_pages_) * page_bytes_per_layer_);
}

Qwen35PrefixPool::~Qwen35PrefixPool() {
    release();
}

void Qwen35PrefixPool::copy_kv_page(std::uint32_t src_pid,
                                    std::uint32_t dst_pid,
                                    std::uint32_t valid_tokens) {
    if (src_pid >= max_pool_pages_ || dst_pid >= max_pool_pages_) {
        throw std::out_of_range("Qwen35PrefixPool: physical page ID exceeds pool capacity");
    }
    const std::size_t row_bytes = (kv_type_ == metal::KvQuantType::Q8_0)
        ? (static_cast<std::size_t>(attn_cfg_.d_head) / 32u) * 34u
        : static_cast<std::size_t>(attn_cfg_.d_head) * sizeof(std::uint16_t);
    const std::size_t head_stride = static_cast<std::size_t>(attn_cfg_.page_tokens) * row_bytes;
    const std::size_t copy_bytes = static_cast<std::size_t>(valid_tokens) * row_bytes;
    for (std::size_t i = 0; i < k_pools_.size(); ++i) {
        auto* k_base = static_cast<std::uint8_t*>(k_pools_[i].contents());
        auto* v_base = static_cast<std::uint8_t*>(v_pools_[i].contents());
        for (std::uint32_t h = 0; h < attn_cfg_.n_kv_heads; ++h) {
            const std::size_t src_off =
                static_cast<std::size_t>(src_pid) * page_bytes_per_layer_ + h * head_stride;
            const std::size_t dst_off =
                static_cast<std::size_t>(dst_pid) * page_bytes_per_layer_ + h * head_stride;
            std::memcpy(k_base + dst_off, k_base + src_off, copy_bytes);
            std::memcpy(v_base + dst_off, v_base + src_off, copy_bytes);
        }
    }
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

WarmPrefillResult Qwen35Runner::prefill_warm(std::span<const std::int32_t> tokens,
                                             Qwen35PrefixPool& pool,
                                             ActivePrefixState& state,
                                             const WarmPrefillOptions& opts) {
    return run_warm_turn(*this, pool, tokens, state, opts, WarmTurnPolicy{});
}

std::vector<float> Qwen35Runner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                      Qwen35PrefixPool& pool,
                                                      ActivePrefixState& state,
                                                      const WarmPrefillOptions& opts,
                                                      WarmPrefillResult* out_result) {
    return run_eval_logits_warm(*this, pool, tokens, state, opts, out_result,
                                WarmTurnPolicy{});
}

void Qwen35Runner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cmd = kernels_.new_command_buffer();
    run_lm_head(cmd, token_row_idx);
    kernels_.commit_and_wait(cmd);
}

const float* Qwen35Runner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(prefill_runner_->token_ids_ptr()) -
        prefill_runner_->token_ids_offset() + prefill_runner_->logits_offset());
}

} // namespace m1infer::core
