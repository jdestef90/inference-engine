#include <m1infer/core/qwen4exp_metal_runner.hpp>

#include <m1infer/core/qwen35moe_runner.hpp>

#include "qwen4exp_internal.hpp"

#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/core/warm_turn.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace m1infer::core {

namespace {

std::uint16_t f32_to_f16_bits(float v) {
    const __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(std::uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

// Round-to-nearest-even F32 -> BF16, matching the Metal converter.
std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return static_cast<std::uint16_t>(bits >> 16); // inf / nan: preserve the high payload
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

// Tokens per PLE kernel batch. The PLE sublayer is one layer, so a chunk is
// walked in batches that keep its activation scratch small (a few MiB) instead
// of sizing six [tokens, hc * d] FP32 buffers for the whole chunk.
constexpr std::uint32_t kPleBatchTokens = 64;

// Attributes a command buffer's own GPU execution time to `stage` when the
// StageProfiler is enabled; otherwise just waits.
void commit_wait_profiled(metal::DenseKernels& kernels, void* cmd, StageProfiler& prof,
                          std::string_view stage) {
    if (!prof.enabled()) {
        kernels.commit_and_wait(cmd);
        return;
    }
    prof.lap_gpu(stage, kernels.commit_and_wait_gpu_ms(cmd));
}

std::string stage_name(std::uint32_t n_tokens, std::string_view suffix) {
    return std::string(n_tokens == 1 ? "decode." : "prefill.") + std::string(suffix);
}

std::string layer_prefix(std::uint32_t layer) {
    return "blk." + std::to_string(layer) + ".";
}

// Row indices the PLE gather reads for token `t` of the full sequence,
// written into caller storage ([ple_heads] entries) with no heap allocation
// (#369). The n-gram context lives in a fixed stack array.
void ple_rows_for_token(const Qwen4ExpConfig& cfg,
                        const std::vector<std::int32_t>& seq,
                        std::uint32_t t,
                        std::uint64_t* out) {
    constexpr std::uint32_t kMaxNgram = 16;
    const std::uint32_t n_gram = cfg.ple_ngram_size;
    if (n_gram < 2 || n_gram > kMaxNgram) {
        throw std::runtime_error("Qwen4ExpMetalRunner: unsupported PLE n-gram size " +
                                 std::to_string(n_gram));
    }
    const std::uint32_t per_gram = cfg.ple_heads_per_ngram;
    const std::int32_t eos = static_cast<std::int32_t>(cfg.ple_eos_token_id);
    std::array<std::int32_t, kMaxNgram> ctx{};
    ctx[0] = seq[t];
    bool cut = false;
    for (std::uint32_t s = 1; s < n_gram; ++s) {
        const std::int32_t prev = (t >= s) ? seq[t - s] : -1;
        if (cut || prev < 0 || prev == eos) {
            cut = true;
            ctx[s] = eos;
        } else {
            ctx[s] = prev;
        }
    }
    for (std::uint32_t n = 2; n <= n_gram; ++n) {
        std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * cfg.ple_layer_multipliers[0];
        for (std::uint32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<std::uint64_t>(ctx[j]) * cfg.ple_layer_multipliers[j];
        }
        const std::uint32_t base = (n - 2) * per_gram;
        for (std::uint32_t g = 0; g < per_gram; ++g) {
            const std::uint32_t h = base + g;
            out[h] = mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h];
        }
    }
}

} // namespace

void Qwen4ExpMetalState::reset() {
    prefix.reset();
    tokens.clear();
    for (auto& c : ple_conv) std::fill(c.begin(), c.end(), 0.0f);
    for (auto& ix : indexer) {
        ix.used_sparse = false;
        ix.n_blocks = 0;
        ix.selected = 0;
    }
    last_streams.clear();
}

Qwen4ExpMetalRunner::Qwen4ExpMetalRunner(const ExpertStreamedModelPool& pool,
                                         MemoryLedger* ledger,
                                         const Qwen4ExpMetalRunnerOptions& opts)
    : weights_(Qwen4ExpWeights::bind(pool.weight_pack()))
    , pool_(&pool)
    , ledger_(ledger)
    , owned_shader_runtime_(opts.shared_shader_runtime
                                ? nullptr
                                : std::make_unique<metal::ShaderRuntime>(
                                      device_.handle(), make_shader_options(opts)))
    , shader_runtime_(opts.shared_shader_runtime ? *opts.shared_shader_runtime
                                                 : *owned_shader_runtime_)
    , kernels_(device_.handle(), shader_runtime_)
    , paged_attn_(device_.handle(), shader_runtime_)
    , gdn_(device_.handle(), shader_runtime_)
    , moe_kernels_(device_.handle(), shader_runtime_)
    , hyper_connection_(device_.handle(), shader_runtime_)
    , sparse_indexer_(device_.handle(), shader_runtime_)
    , ple_(device_.handle(), shader_runtime_)
    , shared_event_(device_.handle())
    , wave_sync_event_(device_.handle())
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , kv_type_(opts.kv_type)
    , rollback_snapshot_(ledger)
    , replay_rollback_(ledger)
    , ple_staging_(ledger)
    , deferred_miss_decode_(opts.deferred_miss_decode)
    , min_miss_free_tokens_(opts.min_miss_free_tokens) {
    if (const auto err = validate_moe_topk_config(opts.moe_topk)) {
        throw std::invalid_argument("Qwen4ExpMetalRunner: " + *err);
    }
    moe_topk_ = opts.moe_topk;
    if (ledger_ != nullptr) {
        hyper_connection_.set_ledger_hooks(
            [this](std::size_t bytes) {
                ledger_->reserve(static_cast<std::uint64_t>(bytes), LedgerCategory::Scratch);
            },
            [this](std::size_t bytes) {
                ledger_->release(static_cast<std::uint64_t>(bytes), LedgerCategory::Scratch);
            });
    }
    cfg_ = weights_.config();
    n_trunk_ = cfg_.trunk_layer_count();
    if (n_trunk_ == 0) {
        throw std::runtime_error("Qwen4ExpMetalRunner: no executable trunk layers");
    }
    if (pool.expert_count() != cfg_.n_experts) {
        throw std::runtime_error("Qwen4ExpMetalRunner: expert count mismatch with weight pack");
    }

    Qwen4ExpPrefixPoolConfig pcfg;
    pcfg.page_tokens = 256;
    pcfg.max_pool_pages = std::max<std::uint32_t>(1, opts.prefix_pool_pages);
    pcfg.max_ram_bytes = opts.prefix_max_ram_bytes;
    pcfg.max_kv_bytes = opts.prefix_max_kv_bytes > 0
                            ? opts.prefix_max_kv_bytes
                            : (opts.prefix_max_ram_bytes / 2);
    pcfg.periodic_checkpoint_interval = opts.prefix_periodic_checkpoint_interval;
    pcfg.abort_checkpoint_min_new_tokens = opts.prefix_abort_checkpoint_min_new_tokens;
    pcfg.kv_type = opts.kv_type;
    // The sparse indexer K cache is needed on both F16 and Q8_0 KV Pages.
    pcfg.indexer_k_pages = supports_sparse_indexer_kv(kv_type_);
    pcfg.metal_backed = true;
    prefix_pool_ = std::make_unique<Qwen4ExpPrefixPool>(cfg_, pcfg, ledger_);

    streams_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(allocated_max_chunk_tokens_) *
                                    cfg_.hyper_connection_count * cfg_.d_model *
                                    sizeof(std::uint16_t));
    if (ledger_ != nullptr) {
        streams_reserved_ =
            ledger_->reserve(page_align(streams_.size()), LedgerCategory::Scratch);
    }

    load_weights();
    plan_scratch();
    init_deferred_miss_buffers();

    // Construct layers backed by the shared ledger-tracked ScratchHeap arena.
    const std::size_t arena_offset =
        static_cast<std::size_t>(scratch_.size()) > off_slot_table_ ? off_proj_ : 0;
    const std::size_t ssm_arena_bytes =
        Qwen4ExpSsmLayer::required_scratch_bytes(cfg_, allocated_max_chunk_tokens_);
    const std::size_t attn_arena_bytes =
        Qwen4ExpFullAttentionLayer::required_scratch_bytes(cfg_, allocated_max_chunk_tokens_);
    Qwen4ExpSsmLayerOptions sopts;
    sopts.max_chunk_tokens = allocated_max_chunk_tokens_;
    sopts.external_scratch = scratch_.native_buffer();
    sopts.external_scratch_contents = scratch_.contents();
    sopts.external_scratch_offset = arena_offset;
    sopts.external_scratch_bytes = ssm_arena_bytes;
    ssm_layer_ = std::make_unique<Qwen4ExpSsmLayer>(
        cfg_, kernels_, gdn_, moe_kernels_, hyper_connection_, sopts);

    Qwen4ExpAttentionOptions aopts;
    aopts.max_chunk_tokens = allocated_max_chunk_tokens_;
    aopts.page_tokens = 256;
    aopts.kv_type = kv_type_;
    aopts.pre_norm = false;
    aopts.residual_add = false;
    aopts.external_scratch = scratch_.native_buffer();
    aopts.external_scratch_offset = arena_offset;
    aopts.external_scratch_bytes = attn_arena_bytes;
    attn_layer_ = std::make_unique<Qwen4ExpFullAttentionLayer>(cfg_, kernels_, paged_attn_,
                                                              aopts);

    if (!cfg_.ple_layers.empty()) {
        metal::PleConfig pc = ple_config(
            cfg_, weights_.ple_table().valid() ? weights_.ple_table().table_rows
                                               : cfg_.ple_table_rows());
        pc.stream_dim = cfg_.d_model;
        ple_conv_scratch_ = std::make_unique<metal::PleConvState>(pc);
    }

    if (StageProfiler::instance().enabled()) {
        std::fprintf(stderr,
                     "[stage] qwen4exp config: trunk_layers=%u d_model=%u hc=%u experts=%u "
                     "top_k=%u expert_ff=%u shared_ff=%u full_attention=%u ple_layers=%zu "
                     "ple_ngram=%u ple_heads_per_ngram=%u ple_embd=%u\n",
                     n_trunk_, cfg_.d_model, cfg_.hyper_connection_count, cfg_.n_experts,
                     cfg_.top_k_experts, cfg_.expert_ff, cfg_.shared_ff,
                     cfg_.full_attention_count(), cfg_.ple_layers.size(), cfg_.ple_ngram_size,
                     cfg_.ple_heads_per_ngram, cfg_.ple_embd_per_layer);
    }
}

Qwen4ExpMetalRunner::~Qwen4ExpMetalRunner() {
    if (slot_mirror_hook_id_ != 0 && pool_ != nullptr) {
        pool_->expert_cache().remove_slot_change_hook(slot_mirror_hook_id_);
        slot_mirror_hook_id_ = 0;
    }
    try {
        reap_deferred();
    } catch (...) {
        // A destructor must not throw; the deferred buffer is released anyway.
    }
    try {
        wait_experts();
    } catch (...) {
    }
    try {
        drain_prefetch();
    } catch (...) {
    }
    try {
        drain_pending_admits();
    } catch (...) {
    }
    shutdown_ple_worker();
    ple_staging_.release();
    if (decode_active_ && prefix_pool_) {
        try {
            prefix_pool_->cache().abort_branch_write(
                decode_plan_.pin_handle, {}, decode_plan_, decode_branch_id_, std::nullopt);
        } catch (...) {
        }
    }
    prefix_pool_.reset();
    ssm_layer_.reset();
    attn_layer_.reset();
    rollback_snapshot_.release();
    replay_rollback_.release();
    spec_head_buf_.release();
    spec_logits_buf_.release();
    spec_topk_buf_.release();
    nextn_.expert_buf.release();
    nextn_.slot_table_buf.release();
    nextn_.streams_buf.release();
    nextn_.eh_cat_buf.release();
    nextn_.owned_weight_buffers.clear();
    scratch_.release();
    deferred_router_buf_.release();
    slot_table_gpu_.release();
    streams_.release();
    ple_layer_weights_.clear();
    hc_buffers_.clear();
    indexer_weight_buffers_.clear();
    hyper_connection_.set_ledger_hooks({}, {});
    if (ledger_ != nullptr) {
        if (nextn_.scratch_reserved > 0) {
            ledger_->release(nextn_.scratch_reserved, LedgerCategory::Scratch);
            nextn_.scratch_reserved = 0;
        }
        if (nextn_.weights_reserved > 0) {
            ledger_->release(nextn_.weights_reserved, LedgerCategory::Weights);
            nextn_.weights_reserved = 0;
        }
        if (scratch_reserved_ > 0) {
            ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
            scratch_reserved_ = 0;
        }
        if (deferred_router_reserved_ > 0) {
            ledger_->release(deferred_router_reserved_, LedgerCategory::Scratch);
            deferred_router_reserved_ = 0;
        }
        if (slot_table_reserved_ > 0) {
            ledger_->release(slot_table_reserved_, LedgerCategory::Scratch);
            slot_table_reserved_ = 0;
        }
        if (streams_reserved_ > 0) {
            ledger_->release(streams_reserved_, LedgerCategory::Scratch);
            streams_reserved_ = 0;
        }
        if (weights_reserved_ > 0) {
            ledger_->release(weights_reserved_, LedgerCategory::Weights);
            weights_reserved_ = 0;
        }
    }
}

std::size_t Qwen4ExpMetalRunner::ple_owned_weight_bytes() const {
    std::size_t total = 0;
    for (const auto& pw : ple_layer_weights_) {
        total += pw.key_gpu.size() + pw.value_gpu.size() + pw.norm_key_gpu.size() +
                 pw.norm_query_gpu.size() + pw.norm_conv_gpu.size() + pw.conv_gpu.size();
    }
    return total;
}

std::size_t Qwen4ExpMetalRunner::ssm_owned_scratch_bytes() const {
    return ssm_layer_ ? ssm_layer_->owned_scratch_bytes() : 0;
}

std::size_t Qwen4ExpMetalRunner::attn_owned_scratch_bytes() const {
    return attn_layer_ ? attn_layer_->owned_scratch_bytes() : 0;
}

MoeRunnerSnapshot Qwen4ExpMetalRunner::snapshot() const {
    MoeRunnerSnapshot snap;
    snap.scratch_bytes = static_cast<std::uint64_t>(scratch_.size());
    if (pool_ != nullptr) {
        snap.budget = pool_->budget();
        snap.expert_cache = pool_->expert_cache().stats();
        snap.expert_streamer = pool_->streamer().stats();
    }
    if (ledger_ != nullptr) {
        snap.ledger.weights = ledger_->usage(LedgerCategory::Weights);
        snap.ledger.caches = ledger_->usage(LedgerCategory::Caches);
        snap.ledger.scratch = ledger_->usage(LedgerCategory::Scratch);
        snap.ledger.prefix_state = ledger_->usage(LedgerCategory::PrefixState);
    }
    snap.deferred_miss_passes = deferred_miss_passes_;
    snap.deferred_miss_fallbacks = deferred_miss_fallbacks_;
    snap.mode_b_split_wave_dispatches = mode_b_split_wave_dispatches_;
    snap.mode_a_staging_soa_dispatches = mode_a_staging_soa_dispatches_;
    snap.mode_a_staging_aos_dispatches = mode_a_staging_aos_dispatches_;

    Qwen4ExpDiagnostics q4;
    q4.ple_owned_weight_bytes = static_cast<std::uint64_t>(ple_owned_weight_bytes());
    q4.ssm_owned_scratch_bytes = static_cast<std::uint64_t>(ssm_owned_scratch_bytes());
    q4.attn_owned_scratch_bytes = static_cast<std::uint64_t>(attn_owned_scratch_bytes());
    q4.gdn_owned_conv_scratch_bytes = static_cast<std::uint64_t>(gdn_.owned_conv_scratch_bytes());
    q4.slot_table_gpu_bytes = static_cast<std::uint64_t>(slot_table_gpu_.size());
    q4.deferred_router_bytes = static_cast<std::uint64_t>(deferred_router_buf_.size());
    q4.ple_prefill_staging_reserved_bytes =
        static_cast<std::uint64_t>(ple_staging_.ledger_reserved_bytes());
    q4.ple_prefill_staging_allocations = ple_staging_.allocations();
    q4.async_ple_gather_jobs = async_ple_gather_jobs_;
    q4.ple_gather_sync_waits = ple_gather_sync_waits_;
    q4.hc_buffer_count = hc_buffers_.size();
    q4.indexer_buffer_count = indexer_weight_buffers_.size();
    q4.all_experts_resident = all_experts_resident();
    snap.qwen4exp = q4;
    return snap;
}

void Qwen4ExpMetalRunner::load_weights() {
    output_weight_ = require_tensor(*pool_, "output.weight");
    if (const auto* emb_tv = pool_->find_tensor("token_embd.weight");
        emb_tv != nullptr && pool_->dense_buffer().contents() != nullptr &&
        emb_tv->descriptor.dims[0] == cfg_.d_model && emb_tv->descriptor.dims[1] > 0) {
        token_embd_host_ =
            static_cast<const std::uint8_t*>(pool_->dense_buffer().contents()) +
            emb_tv->buffer_offset;
        token_embd_type_ = emb_tv->descriptor.type;
        token_embd_vocab_ = emb_tv->descriptor.dims[1];
        token_embd_row_bytes_ =
            static_cast<std::size_t>(emb_tv->descriptor.byte_size / emb_tv->descriptor.dims[1]);
    }

    auto reserve_weight = [this](std::size_t bytes) {
        if (ledger_ != nullptr && bytes > 0) {
            weights_reserved_ += ledger_->reserve(page_align(bytes), LedgerCategory::Weights);
        }
    };

    // Bind Hyper-Connection weights directly from pool_->dense_buffer() when
    // already stored in a kernel-native format (F32 for norms, Q8_0/F32 for
    // down/up). Fall back to an owned ledger-tracked buffer only for other types.
    void* dense_buf = pool_->dense_buffer().native_buffer();
    auto bind_or_upload_hc_norm = [this, dense_buf, &reserve_weight](
                                      const std::string& name, const void*& dst,
                                      std::size_t& dst_offset) {
        const auto* tv = pool_->find_tensor(name);
        if (tv != nullptr && tv->descriptor.type == weights::GgmlType::F32 &&
            dense_buf != nullptr) {
            dst = dense_buf;
            dst_offset = tv->buffer_offset;
            return;
        }
        const auto vals = weights_.read_f32(name);
        metal::ZeroCopyBuffer buf(vals.size() * sizeof(float));
        std::memcpy(buf.contents(), vals.data(), vals.size() * sizeof(float));
        reserve_weight(buf.size());
        hc_buffers_.push_back(std::move(buf));
        dst = hc_buffers_.back().native_buffer();
        dst_offset = 0;
    };
    auto bind_or_upload_hc_matrix = [this, dense_buf, &reserve_weight](
                                        const std::string& name, const void*& dst,
                                        std::size_t& dst_offset,
                                        metal::HyperConnectionWeightType& type) {
        const auto* tv = pool_->find_tensor(name);
        if (tv != nullptr && dense_buf != nullptr) {
            if (tv->descriptor.type == weights::GgmlType::Q8_0) {
                dst = dense_buf;
                dst_offset = tv->buffer_offset;
                type = metal::HyperConnectionWeightType::Q8_0;
                return;
            }
            if (tv->descriptor.type == weights::GgmlType::F32) {
                dst = dense_buf;
                dst_offset = tv->buffer_offset;
                type = metal::HyperConnectionWeightType::F32;
                return;
            }
        }
        const auto vals = weights_.read_f32(name);
        metal::ZeroCopyBuffer buf(vals.size() * sizeof(float));
        std::memcpy(buf.contents(), vals.data(), vals.size() * sizeof(float));
        reserve_weight(buf.size());
        hc_buffers_.push_back(std::move(buf));
        dst = hc_buffers_.back().native_buffer();
        dst_offset = 0;
        type = metal::HyperConnectionWeightType::F32;
    };
    auto bind_hc_pair = [&](const std::string& down_name, const std::string& up_name,
                            metal::HyperConnectionWeights& w) {
        metal::HyperConnectionWeightType down_type;
        metal::HyperConnectionWeightType up_type;
        bind_or_upload_hc_matrix(down_name, w.down_inject_weight,
                                 w.down_inject_weight_offset, down_type);
        bind_or_upload_hc_matrix(up_name, w.up_weight, w.up_weight_offset, up_type);
        if (down_type != up_type) {
            throw std::runtime_error(
                "Qwen4ExpMetalRunner: HC down/up weight types differ: " + down_name);
        }
        w.weight_type = down_type;
    };
    bind_or_upload_hc_norm("output_hc_norm.weight", output_hc_.norm_weight,
                           output_hc_.norm_weight_offset);
    bind_hc_pair("output_hc_down.weight", "output_hc_up.weight", output_hc_);

    layers_.resize(n_trunk_);
    attn_views_.resize(n_trunk_);
    ple_layer_weights_.resize(n_trunk_);
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        LayerView& lv = layers_[l];
        lv.is_full_attention = cfg_.is_full_attention(l);
        lv.has_ple = cfg_.has_ple(l);
        const std::string p = layer_prefix(l);
        bind_or_upload_hc_norm(p + "hc_attn_norm.weight", lv.hc_attn.norm_weight,
                               lv.hc_attn.norm_weight_offset);
        bind_hc_pair(p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight",
                     lv.hc_attn);
        bind_or_upload_hc_norm(p + "hc_ffn_norm.weight", lv.hc_ffn.norm_weight,
                               lv.hc_ffn.norm_weight_offset);
        bind_hc_pair(p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight",
                     lv.hc_ffn);

        lv.router = require_tensor(*pool_, p + "ffn_gate_inp.weight");
        lv.shexp_gate_inp = require_tensor(*pool_, p + "ffn_gate_inp_shexp.weight");
        lv.shexp_gate = require_tensor(*pool_, p + "ffn_gate_shexp.weight");
        lv.shexp_up = require_tensor(*pool_, p + "ffn_up_shexp.weight");
        lv.shexp_down = require_tensor(*pool_, p + "ffn_down_shexp.weight");

        lv.ssm.hc_attn = lv.hc_attn;
        lv.ssm.hc_ffn = lv.hc_ffn;
        lv.ssm.router = lv.router;
        lv.ssm.shexp_gate_inp = lv.shexp_gate_inp;
        lv.ssm.shexp_gate = lv.shexp_gate;
        lv.ssm.shexp_up = lv.shexp_up;
        lv.ssm.shexp_down = lv.shexp_down;
        lv.ssm.expert_layout = weights_.expert_layout(l);

        if (lv.has_ple) {
            // Keep ple_key / ple_value in BF16 (80 MiB -> 40 MiB): bind directly
            // from dense_buffer_ when already BF16, otherwise convert once into a
            // ledger-tracked BF16 buffer. Norms bind directly when F32.
            PleLayerWeights& pw = ple_layer_weights_[l];
            auto bind_or_bf16 = [this, dense_buf, &p, &reserve_weight](
                                    const std::string& name, const void*& out_buf,
                                    std::size_t& out_offset, metal::PleWeightType& out_type,
                                    metal::ZeroCopyBuffer& owned) {
                const std::string full = p + name;
                const auto* tv = pool_->find_tensor(full);
                if (tv != nullptr && tv->descriptor.type == weights::GgmlType::BF16 &&
                    dense_buf != nullptr) {
                    out_buf = dense_buf;
                    out_offset = tv->buffer_offset;
                    out_type = metal::PleWeightType::BF16;
                    return;
                }
                const auto vals = weights_.read_f32(full);
                owned = metal::ZeroCopyBuffer(vals.size() * sizeof(std::uint16_t));
                auto* dst = static_cast<std::uint16_t*>(owned.contents());
                for (std::size_t i = 0; i < vals.size(); ++i) {
                    dst[i] = f32_to_bf16_bits(vals[i]);
                }
                reserve_weight(owned.size());
                out_buf = owned.native_buffer();
                out_offset = 0;
                out_type = metal::PleWeightType::BF16;
            };
            auto bind_or_f32 = [this, dense_buf, &p, &reserve_weight](
                                   const std::string& name, const void*& out_buf,
                                   std::size_t& out_offset,
                                   metal::ZeroCopyBuffer& owned) {
                const std::string full = p + name;
                const auto* tv = pool_->find_tensor(full);
                if (tv != nullptr && tv->descriptor.type == weights::GgmlType::F32 &&
                    dense_buf != nullptr) {
                    out_buf = dense_buf;
                    out_offset = tv->buffer_offset;
                    return;
                }
                const auto vals = weights_.read_f32(full);
                owned = metal::ZeroCopyBuffer(vals.size() * sizeof(float));
                std::memcpy(owned.contents(), vals.data(), vals.size() * sizeof(float));
                reserve_weight(owned.size());
                out_buf = owned.native_buffer();
                out_offset = 0;
            };
            bind_or_bf16("ple_key.weight", pw.key_buf, pw.key_offset, pw.key_type, pw.key_gpu);
            bind_or_bf16("ple_value.weight", pw.value_buf, pw.value_offset, pw.value_type,
                         pw.value_gpu);
            bind_or_f32("ple_norm_key.weight", pw.norm_key_buf, pw.norm_key_offset,
                        pw.norm_key_gpu);
            bind_or_f32("ple_norm_query.weight", pw.norm_query_buf, pw.norm_query_offset,
                        pw.norm_query_gpu);
            bind_or_f32("ple_norm_conv.weight", pw.norm_conv_buf, pw.norm_conv_offset,
                        pw.norm_conv_gpu);

            // The GGUF stores the conv as [channel][kernel]; the kernel walks
            // [kernel][channel], so transpose once here.
            const auto conv = weights_.read_f32(p + "ple_conv1d.weight");
            const std::uint32_t kern = cfg_.ple_conv_kernel;
            const std::uint32_t channels = cfg_.hyper_connection_count * cfg_.d_model;
            if (conv.size() != static_cast<std::size_t>(kern) * channels) {
                throw std::runtime_error(
                    "Qwen4ExpMetalRunner: ple_conv1d.weight has " +
                    std::to_string(conv.size()) + " values, expected " +
                    std::to_string(static_cast<std::size_t>(kern) * channels));
            }
            pw.conv_gpu = metal::ZeroCopyBuffer(conv.size() * sizeof(float));
            reserve_weight(pw.conv_gpu.size());
            auto* dst = static_cast<float*>(pw.conv_gpu.contents());
            for (std::uint32_t c = 0; c < channels; ++c) {
                for (std::uint32_t k = 0; k < kern; ++k) {
                    dst[static_cast<std::size_t>(k) * channels + c] =
                        conv[static_cast<std::size_t>(c) * kern + k];
                }
            }
        }

        LayerWeightsView& av = attn_views_[l];
        av.layer_idx = l;
        av.is_full_attention = lv.is_full_attention;
        if (lv.is_full_attention) {
            av.attn_q = require_tensor(*pool_, p + "attn_q.weight");
            av.attn_k = require_tensor(*pool_, p + "attn_k.weight");
            av.attn_v = require_tensor(*pool_, p + "attn_v.weight");
            av.attn_output = require_tensor(*pool_, p + "attn_output.weight");
            av.attn_q_norm = require_tensor(*pool_, p + "attn_q_norm.weight");
            av.attn_k_norm = require_tensor(*pool_, p + "attn_k_norm.weight");

            // Bind BF16 indexer projections directly from dense_buffer_ when
            // possible; otherwise convert once into a ledger-tracked BF16 buffer.
            auto load_bf16 = [this, dense_buf, &reserve_weight](
                                 const std::string& name,
                                 std::uint32_t rows) -> Qwen4ExpBf16Matrix {
                const auto* tv = pool_->find_tensor(name);
                if (tv != nullptr && tv->descriptor.type == weights::GgmlType::BF16 &&
                    dense_buf != nullptr) {
                    Qwen4ExpBf16Matrix m;
                    m.mtl_buffer = dense_buf;
                    m.offset = tv->buffer_offset;
                    m.rows = rows;
                    m.cols = cfg_.d_model;
                    return m;
                }
                const auto vals = weights_.read_f32(name);
                if (vals.size() != static_cast<std::size_t>(rows) * cfg_.d_model) {
                    throw std::runtime_error(
                        "Qwen4ExpMetalRunner: tensor '" + name + "' has " +
                        std::to_string(vals.size()) + " values, expected " +
                        std::to_string(static_cast<std::size_t>(rows) * cfg_.d_model));
                }
                metal::ZeroCopyBuffer buf(vals.size() * sizeof(std::uint16_t));
                auto* dst = static_cast<std::uint16_t*>(buf.contents());
                for (std::size_t i = 0; i < vals.size(); ++i) dst[i] = f32_to_bf16_bits(vals[i]);
                reserve_weight(buf.size());
                indexer_weight_buffers_.push_back(std::move(buf));
                Qwen4ExpBf16Matrix m;
                m.mtl_buffer = indexer_weight_buffers_.back().native_buffer();
                m.offset = 0;
                m.rows = rows;
                m.cols = cfg_.d_model;
                return m;
            };
            const std::uint32_t idx_heads = cfg_.indexer_head_count;
            const std::uint32_t idx_dim = cfg_.indexer_key_length;
            lv.indexer.q_proj = load_bf16(p + "indexer.q_proj.weight", idx_heads * idx_dim);
            lv.indexer.k_proj = load_bf16(p + "indexer.k_proj.weight", idx_dim);
            lv.indexer.q_norm = require_tensor(*pool_, p + "indexer.q_norm.weight");
            lv.indexer.k_norm = require_tensor(*pool_, p + "indexer.k_norm.weight");
        } else {
            lv.ssm.attn_qkv_gate = require_tensor(*pool_, p + "attn_qkv_gate.weight");
            {
                // GatedDeltaNet consumes qkv and gate as two contiguous
                // [tokens, ...] buffers, so address each row range separately.
                const auto* qkv_tv = pool_->find_tensor(p + "attn_qkv_gate.weight");
                const std::uint64_t row_bytes =
                    qkv_tv->descriptor.byte_size / qkv_tv->descriptor.dims[1];
                const std::uint32_t qkv_dim = (2 * cfg_.ssm_group_count +
                                               cfg_.ssm_time_step_rank) * cfg_.ssm_state_size;
                const std::uint32_t inner = cfg_.ssm_time_step_rank * cfg_.ssm_state_size;
                lv.ssm.attn_qkv_gate.ne[1] = qkv_dim;
                lv.ssm.attn_gate = lv.ssm.attn_qkv_gate;
                lv.ssm.attn_gate.offset += static_cast<std::size_t>(qkv_dim) * row_bytes;
                lv.ssm.attn_gate.ne[1] = inner;
            }
            lv.ssm.ssm_beta_alpha = require_tensor(*pool_, p + "ssm_beta_alpha.weight");
            {
                // GatedDeltaNet consumes beta and alpha as two contiguous
                // [tokens, n_v_heads] buffers, so address the alpha rows separately.
                const auto* ba_tv = pool_->find_tensor(p + "ssm_beta_alpha.weight");
                const std::uint64_t row_bytes =
                    ba_tv->descriptor.byte_size / ba_tv->descriptor.dims[1];
                lv.ssm.ssm_beta_alpha.ne[1] = cfg_.ssm_time_step_rank;
                lv.ssm.ssm_alpha = lv.ssm.ssm_beta_alpha;
                lv.ssm.ssm_alpha.offset +=
                    static_cast<std::size_t>(cfg_.ssm_time_step_rank) * row_bytes;
                lv.ssm.ssm_alpha.ne[1] = cfg_.ssm_time_step_rank;
            }
            lv.ssm.ssm_conv1d = require_tensor(*pool_, p + "ssm_conv1d.weight");
            lv.ssm.ssm_a = require_tensor(*pool_, p + "ssm_a");
            lv.ssm.ssm_dt_bias = require_tensor(*pool_, p + "ssm_dt.bias");
            lv.ssm.ssm_norm = require_tensor(*pool_, p + "ssm_norm.weight");
            lv.ssm.ssm_out = require_tensor(*pool_, p + "ssm_out.weight");
        }
    }
}

void Qwen4ExpMetalRunner::prepare_experts(std::uint32_t layer,
                                          std::span<const std::uint32_t> routed,
                                          bool mode_a, bool staging_is_soa) {
    // Reap any previous layer's async I/O batch (whose GPU wait has already
    // completed with the just-waited Phase 1 CB) so errors propagate and the
    // staging ring is cleanly idle before reuse.
    if (pending_stream_) {
        wait_experts();
    }
    drain_pending_admits_for_layer(layer);
    last_layer_misses_.clear();
    pending_io_event_ = 0;

    ExpertCache& cache = pool_->expert_cache();
    const std::uint32_t n_experts = cfg_.n_experts;
    const std::uint32_t slots_per_side = active_staging_slots_per_side();
    // Double-buffered ring: a layer's MoE reads one side while the next layer's
    // prefetch fills the other. Layer l-1 completed before layer l starts, so
    // the alternate side is free.
    const std::uint32_t ring_side = layer & 1u;
    auto* table = reinterpret_cast<metal::MoEExpertSlot*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + layers_[layer].slot_table_offset);
    for (std::uint32_t e = 0; e < n_experts; ++e) table[e] = {0u, 0u};

    // Whole-layer prefetch started by the previous layer: its I/O overlapped
    // that layer's GPU work, so the table is resolved from the cache (peek, no
    // policy mutation) plus the prefetched ring side, and the wait below is
    // normally already satisfied.
    if (mode_a && cur_prefetch_.active && cur_prefetch_.layer == layer) {
        for (std::uint32_t e = 0; e < n_experts; ++e) {
            if (const auto slot = cache.peek(expert_key(layer, e)); slot.has_value()) {
                table[e] = {0u, *slot};
            } else {
                const std::uint32_t mapped = map_staging_slot(
                    cur_prefetch_.side, static_cast<std::uint32_t>(cur_prefetch_.ring_slot_of[e]));
                table[e] = {1u, mapped};
            }
        }
        pending_batch_ = cur_prefetch_.batch;
        pending_stream_ = true;
        cur_prefetch_ = {};
        if (layer + 1 < n_trunk_) {
            start_prefetch(layer + 1, ring_side ^ 1u, staging_is_soa);
        }
        return;
    }

    std::vector<std::uint32_t> distinct;
    {
        std::unordered_set<std::uint32_t> seen;
        for (const std::uint32_t e : routed) {
            if (e < n_experts && seen.insert(e).second) distinct.push_back(e);
        }
    }
    std::vector<ExpertLoadItem> loads;
    if (distinct.empty()) {
        pending_stream_ = false;
        pending_io_event_ = 0;
        pending_soa_repacks_.clear();
        if (mode_a && layer + 1 < n_trunk_) {
            start_prefetch(layer + 1, ring_side ^ 1u, staging_is_soa);
        }
        return;
    }

    if (verify_record_replay_ && layer < verify_routed_ids_.size()) {
        verify_routed_ids_[layer].assign(routed.begin(), routed.end());
    }

    // During speculative verify (`verify_no_admit_`), Token 0 (the first
    // `top_k_experts` entries of `routed`) is the already-committed anchor
    // token that can never be rejected. Admitting Token 0's misses directly
    // into ExpertCache on the first NVMe read avoids double-reading them from
    // NVMe after verify while keeping rejected draft tokens strictly isolated
    // in the Prefill Staging Ring.
    std::unordered_set<std::uint32_t> anchor_experts;
    if (verify_no_admit_) {
        const std::size_t anchor_n =
            std::min<std::size_t>(routed.size(), cfg_.top_k_experts);
        for (std::size_t i = 0; i < anchor_n; ++i) {
            if (routed[i] < n_experts) anchor_experts.insert(routed[i]);
        }
    }

    // Pin every slot placed for this layer across the miss-insertion loop so
    // an anchor/normal cache.insert() can never evict a slot already assigned
    // to another hit (including peek-only draft hits) in the same layer.
    ExpertCache::DispatchScope dispatch_scope(cache);

    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
    std::vector<std::uint32_t> misses;
    for (const std::uint32_t e : distinct) {
        const std::uint64_t key = expert_key(layer, e);
        const bool allow_touch = !verify_no_admit_ || anchor_experts.count(e) > 0;
        const auto slot = allow_touch ? cache.lookup(key) : cache.peek(key);
        if (slot.has_value()) {
            if (!allow_touch) cache.pin_dispatch_slot(*slot);
            by_expert[e] = {e, 0u, *slot};
        } else {
            misses.push_back(e);
        }
    }

    // Admitting a miss can evict. Only allow that when the cache can hold this
    // layer's whole distinct set: admissions are MRU/protected, so the victim
    // is then never a slot this same MoE dispatch still reads.
    // Under verify_no_admit_ (speculative draft-verify isolation), only the
    // guaranteed-accepted anchor token (Token 0) may admit into ExpertCache;
    // draft-only misses stream exclusively into the Prefill Staging Ring.
    const bool cache_fits_layer = distinct.size() <= cache.capacity_slots();
    const bool can_admit = !verify_no_admit_ && cache_fits_layer;
    const bool can_admit_anchor = verify_no_admit_ && cache_fits_layer && !anchor_experts.empty();
    if ((can_admit || can_admit_anchor) && !misses.empty() && has_pending_admits_) {
        // Admitting into ExpertCache may evict a slot from another layer, so
        // ensure all other layers' background admissions have finished first.
        drain_pending_admits();
    }
    std::uint32_t next_ring = 0;
    for (const std::uint32_t e : misses) {
        bool placed = false;
        auto place_in_ring = [&]() {
            if (next_ring < slots_per_side) {
                by_expert[e] = {e, 1u, next_ring};
                loads.push_back({e, 1u, next_ring});
                ++next_ring;
                placed = true;
            }
        };
        auto place_in_cache = [&]() {
            if (!cache_fits_layer) return;
            if (const auto slot = cache.insert(expert_key(layer, e)); slot.has_value()) {
                by_expert[e] = {e, 0u, *slot};
                loads.push_back({e, 0u, *slot});
                placed = true;
            }
        };
        if (verify_no_admit_) {
            // Speculative verify isolation (#302/#308): anchor token (Token 0)
            // is guaranteed accepted and admits directly on first NVMe read;
            // draft-only misses route to the Prefill Staging Ring so rejected
            // drafts cannot evict hot entries.
            if (can_admit_anchor && anchor_experts.count(e) > 0) {
                place_in_cache();
                if (!placed) place_in_ring();
            } else {
                place_in_ring();
            }
        } else if (mode_a) {
            // Prefill prefers the ring so a long sweep cannot pollute the
            // Expert Cache; only overflow is admitted.
            place_in_ring();
            if (!placed) place_in_cache();
        } else {
            place_in_cache();
            if (!placed) place_in_ring();
        }
        if (!placed) {
            throw std::runtime_error(
                "Qwen4ExpMetalRunner: no Expert Cache or staging slot for expert " +
                std::to_string(e) + " of layer " + std::to_string(layer));
        }
    }

    for (const auto& [e, p] : by_expert) {
        const std::uint32_t mapped =
            p.pool_id == 0 ? p.slot_index : map_staging_slot(mode_a ? ring_side : 0u, p.slot_index);
        table[e] = {p.pool_id, mapped};
    }
    if (!misses.empty()) {
        chunk_had_miss_ = true;
    }
    last_layer_misses_ = std::move(misses);
    pending_soa_repacks_.clear();
    if (loads.empty()) {
        pending_stream_ = false;
        pending_io_event_ = 0;
    } else if (!mode_a) {
        std::vector<std::uint32_t> soa_slots;
        if (pool_->soa_repack_enabled()) {
            for (const auto& item : loads) {
                if (item.pool_id == 0u) {
                    soa_slots.push_back(item.slot_index);
                }
            }
        }
        const std::uint64_t ev = shared_event_.next_value();
        // Mode-B on-admission SoA repacking runs on the I/O worker that
        // finishes the batch, registered at submit time so it can never fall
        // back to the main thread (#362). The shared event is signalled only
        // after every repack, so Wave-2 GPU work consumes repacked slots;
        // Batch::wait() additionally blocks until this callback finishes, so
        // wait_experts() drains can never race the repack. A repack failure
        // still signals (the GPU must not hang) and is rethrown by wait().
        pending_batch_ = submit_expert_loads(
            layer, loads, 0u, [this, ev, layer, slots = std::move(soa_slots)](bool ok) mutable {
                std::exception_ptr repack_error;
                if (ok) {
                    try {
                        for (const std::uint32_t slot : slots) {
                            (void)pool_->repack_expert_slot_soa(layer, slot);
                        }
                    } catch (...) {
                        repack_error = std::current_exception();
                    }
                }
                shared_event_.signal(ev);
                if (repack_error) {
                    std::rethrow_exception(repack_error);
                }
            });
        pending_io_event_ = ev;
        pending_stream_ = true;
    } else {
        // Mode-A fallback: repack both cache admissions (pool_id=0) and
        // staging-ring loads (pool_id=1) on the finishing I/O worker (#366),
        // keeping wait_experts() strictly a join point.
        std::vector<std::uint32_t> soa_cache_slots;
        std::vector<std::uint32_t> soa_staging_slots;
        const std::uint64_t side_off = ring_side_offset(ring_side);
        if (pool_->soa_repack_enabled()) {
            for (const auto& item : loads) {
                if (item.pool_id == 0u) {
                    soa_cache_slots.push_back(item.slot_index);
                } else if (staging_is_soa) {
                    soa_staging_slots.push_back(map_staging_slot(ring_side, item.slot_index));
                }
            }
        }
        pending_batch_ = submit_expert_loads(
            layer, loads, ring_side,
            [this, layer, side_off, cache_slots = std::move(soa_cache_slots),
             staging_slots = std::move(soa_staging_slots)](bool ok) mutable {
                if (!ok) {
                    return;
                }
                for (const std::uint32_t slot : cache_slots) {
                    (void)pool_->repack_expert_slot_soa(layer, slot);
                }
                for (const std::uint32_t slot : staging_slots) {
                    (void)pool_->repack_staging_slot_soa(layer, slot, side_off);
                }
            });
        pending_io_event_ = 0;
        pending_stream_ = true;
    }
    if (mode_a && layer + 1 < n_trunk_) {
        start_prefetch(layer + 1, ring_side ^ 1u, staging_is_soa);
    }
}

std::uint64_t Qwen4ExpMetalRunner::ring_side_offset(std::uint32_t side) const {
    if (pool_->elastic_staging()) return 0u;
    return static_cast<std::uint64_t>(side) * pool_->budget().staging_slots_per_side *
           pool_->slot_stride_bytes();
}

void Qwen4ExpMetalRunner::start_prefetch(std::uint32_t layer, std::uint32_t side,
                                         bool staging_is_soa) {
    drain_prefetch();
    const std::uint32_t slots_per_side = active_staging_slots_per_side();
    const auto plan = plan_layer_prefetch(pool_->expert_cache(), layer, cfg_.n_experts,
                                         slots_per_side);
    if (!plan.has_value()) {
        return; // too many misses for one ring side: per-layer loads stay
    }
    std::vector<ExpertLoadItem> items;
    std::vector<std::uint32_t> soa_staging_slots;
    const std::uint64_t side_off = ring_side_offset(side);
    items.reserve(plan->experts_to_stream.size());
    if (staging_is_soa) {
        soa_staging_slots.reserve(plan->experts_to_stream.size());
    }
    for (std::size_t i = 0; i < plan->experts_to_stream.size(); ++i) {
        items.push_back({plan->experts_to_stream[i], 1u, plan->ring_slots[i]});
        if (staging_is_soa) {
            soa_staging_slots.push_back(map_staging_slot(side, plan->ring_slots[i]));
        }
    }
    cur_prefetch_.layer = layer;
    cur_prefetch_.side = side;
    cur_prefetch_.ring_slot_of = plan->ring_slot_of;
    // Repack prefetched IQ4_NL/IQ4_XS experts in the Prefill Staging Ring to
    // coalesced SoA on the finishing I/O worker while the previous layer runs
    // on Metal (#366).
    cur_prefetch_.batch = submit_expert_loads(
        layer, items, side,
        [this, layer, side_off,
         staging_slots = std::move(soa_staging_slots)](bool ok) mutable {
            if (!ok) {
                return;
            }
            for (const std::uint32_t slot : staging_slots) {
                (void)pool_->repack_staging_slot_soa(layer, slot, side_off);
            }
        });
    cur_prefetch_.active = true;
}

void Qwen4ExpMetalRunner::drain_prefetch() {
    if (!cur_prefetch_.active) {
        return;
    }
    try {
        cur_prefetch_.batch.wait();
    } catch (...) {
        // A failed prefetch is re-raised by the layer that consumes it; here we
        // only guarantee the ring writes are finished before it is reused.
    }
    cur_prefetch_ = {};
}

void Qwen4ExpMetalRunner::wait_experts() {
    if (!pending_stream_) return;
    try {
        pending_batch_.wait();
    } catch (...) {
        pending_soa_repacks_.clear();
        pending_stream_ = false;
        pending_io_event_ = 0;
        throw;
    }
    if (pool_->soa_repack_enabled()) {
        for (const auto& [layer, slot] : pending_soa_repacks_) {
            (void)pool_->repack_expert_slot_soa(layer, slot);
        }
    }
    pending_soa_repacks_.clear();
    pending_stream_ = false;
    pending_io_event_ = 0;
}

void Qwen4ExpMetalRunner::reap_deferred() {
    if (joined_cmd_ != nullptr) {
        void* cmd = joined_cmd_;
        void* enc = joined_enc_;
        joined_cmd_ = nullptr;
        joined_enc_ = nullptr;
        if (enc != nullptr) {
            kernels_.end_compute_encoder(enc);
        }
        if (StageProfiler::instance().enabled()) {
            StageProfiler::instance().lap_gpu(
                "decode.joined_tail", kernels_.commit_and_wait_gpu_ms(cmd));
        } else {
            kernels_.commit_and_wait(cmd);
        }
    }
    if (deferred_cmd_ != nullptr) {
        // A later command buffer on the same queue has already completed, so this
        // one has too: waiting only collects its GPU time and error status.
        if (StageProfiler::instance().enabled()) {
            StageProfiler::instance().lap_gpu(
                deferred_stage_, kernels_.wait_completed_gpu_ms(deferred_cmd_));
        } else {
            kernels_.wait_completed(deferred_cmd_);
        }
        deferred_cmd_ = nullptr;
        deferred_stage_.clear();
    }
    if (pending_stream_) {
        wait_experts();
    }
}

void Qwen4ExpMetalRunner::drain_pending_admits_for_layer(std::uint32_t layer) {
    if (!has_pending_admits_ || layer >= pending_admit_by_layer_.size()) return;
    if (!pending_admit_by_layer_[layer].has_value()) return;
    auto batch = std::move(*pending_admit_by_layer_[layer]);
    pending_admit_by_layer_[layer].reset();
    batch.wait();
}

void Qwen4ExpMetalRunner::drain_pending_admits() {
    if (!has_pending_admits_) return;
    has_pending_admits_ = false;
    std::exception_ptr first_err;
    for (auto& slot : pending_admit_by_layer_) {
        if (!slot.has_value()) continue;
        auto batch = std::move(*slot);
        slot.reset();
        try {
            batch.wait();
        } catch (...) {
            if (!first_err) first_err = std::current_exception();
        }
    }
    if (first_err) {
        std::rethrow_exception(first_err);
    }
}

void Qwen4ExpMetalRunner::defer_command(void* cmd, std::string_view stage) {
    // Reap ONLY the previous layer's already-completed deferred Wave 1 command
    // buffer. Do NOT call reap_deferred() here: `pending_stream_` belongs to
    // the CURRENT layer's async NVMe + SoA repack batch, which must stay in
    // flight to overlap with `cmd` (Wave 1) until the next layer's
    // prepare_experts() or end-of-chunk reap_deferred().
    if (deferred_cmd_ != nullptr) {
        if (StageProfiler::instance().enabled()) {
            StageProfiler::instance().lap_gpu(
                deferred_stage_, kernels_.wait_completed_gpu_ms(deferred_cmd_));
        } else {
            kernels_.wait_completed(deferred_cmd_);
        }
        deferred_cmd_ = nullptr;
        deferred_stage_.clear();
    }
    deferred_cmd_ = cmd;
    deferred_stage_.assign(stage);
}

ExpertStreamer::Batch Qwen4ExpMetalRunner::submit_expert_loads(
    std::uint32_t layer, const std::vector<ExpertLoadItem>& items, std::uint32_t ring_side,
    std::function<void(bool)> on_complete) {
    std::vector<ExpertStreamer::Job> jobs;
    const auto& pack = pool_->weight_pack();
    const std::uint64_t stride = pool_->slot_stride_bytes();
    const std::uint64_t side_base = ring_side_offset(ring_side);
    auto* cache_base = static_cast<std::uint8_t*>(pool_->expert_cache_buffer().contents());
    auto* ring_base = static_cast<std::uint8_t*>(pool_->staging_ring_buffer().contents());
    for (const auto& item : items) {
        const auto* ext = pack.find_expert(layer, item.expert_id);
        if (ext == nullptr) {
            throw std::runtime_error("Qwen4ExpMetalRunner: expert extent not found for layer " +
                                     std::to_string(layer) + " expert " +
                                     std::to_string(item.expert_id));
        }
        const std::uint32_t mapped_slot =
            item.pool_id == 0 ? item.slot_index : map_staging_slot(ring_side, item.slot_index);
        std::uint8_t* dst = item.pool_id == 0
                                ? cache_base +
                                      static_cast<std::uint64_t>(mapped_slot) * stride
                                : ring_base + side_base +
                                      static_cast<std::uint64_t>(mapped_slot) * stride;
        auto expert_jobs = expert_stream_jobs(*ext, pack.is_m1pack(), dst);
        jobs.insert(jobs.end(), expert_jobs.begin(), expert_jobs.end());
    }
    return pool_->streamer().submit(std::move(jobs), false, std::move(on_complete));
}

void Qwen4ExpMetalRunner::plan_scratch() {
    const std::uint32_t M = allocated_max_chunk_tokens_;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t n_experts = cfg_.n_experts;
    const std::uint32_t top_k = cfg_.top_k_experts;
    const std::uint32_t expert_ff = cfg_.expert_ff;
    const std::uint32_t shared_ff = cfg_.shared_ff;
    const std::uint32_t ple_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    const std::uint32_t ple_dim = ple_heads * cfg_.ple_embd_per_layer;
    const std::uint32_t vocab = cfg_.vocab_size;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    constexpr std::size_t f32 = sizeof(float);

    std::size_t cur = 0;
    auto take = [&](std::size_t& cptr, std::size_t n) {
        const std::size_t at = cptr;
        cptr = align256(cptr + n);
        return at;
    };
    // Persistent across layers / sublayers within a chunk.
    off_slot_table_ = take(cur, static_cast<std::size_t>(n_trunk_) * n_experts *
                                    sizeof(metal::MoEExpertSlot));
    off_head_ = take(cur, static_cast<std::size_t>(d) * f16);
    off_logits_ = take(cur, static_cast<std::size_t>(vocab) * f32);
    off_topk_out_ = take(cur, static_cast<std::size_t>(256u) * sizeof(metal::TopKCandidate));
    off_topk_scratch_ = take(cur, metal::DenseKernels::topk_scratch_bytes(vocab, 256u));
    off_token_ids_ = take(cur, static_cast<std::size_t>(M) * sizeof(std::uint32_t));
    off_x_attn_ = take(cur, static_cast<std::size_t>(M) * d * f16);
    off_x_ffn_ = take(cur, static_cast<std::size_t>(M) * d * f16);
    off_shexp_scalar_ = take(cur, static_cast<std::size_t>(M) * f32);
    off_topk_ids_ = take(cur, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
    off_topk_weights_ = take(cur, static_cast<std::size_t>(M) * top_k * f32);

    // Shared non-concurrent arena (stored in off_proj_ so layers bind here).
    const std::size_t arena_base = cur;
    off_proj_ = arena_base;

    // Branch A: SSM layer (Phase 1 GDN conv + WY aliased with Phase 2 MoE).
    const std::size_t ssm_arena = Qwen4ExpSsmLayer::required_scratch_bytes(cfg_, M);

    // Branch B: Full-attention layer core + sparse indexer activations.
    const std::size_t attn_arena = Qwen4ExpFullAttentionLayer::required_scratch_bytes(cfg_, M);

    // Branch C: Runner MoE (used by full-attention layers after attn_layer_ finishes).
    std::size_t mc = arena_base;
    off_router_ = take(mc, static_cast<std::size_t>(M) * n_experts * f32);
    off_shexp_gate_ = take(mc, static_cast<std::size_t>(M) * shared_ff * f16);
    off_shexp_up_ = take(mc, static_cast<std::size_t>(M) * shared_ff * f16);
    off_shared_out_ = take(mc, static_cast<std::size_t>(M) * d * f16);
    off_moe_out_ = take(mc, static_cast<std::size_t>(M) * d * f32);
    off_moe_miss_out_ = take(mc, static_cast<std::size_t>(M) * d * f32);
    off_wave1_ids_ = take(mc, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
    off_wave1_weights_ = take(mc, static_cast<std::size_t>(M) * top_k * f32);
    off_wave2_ids_ = take(mc, static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
    off_wave2_weights_ = take(mc, static_cast<std::size_t>(M) * top_k * f32);
    off_moe_scratch_ = take(mc, metal::MoEKernels::scratch_bytes(M, n_experts, top_k, d, expert_ff));
    const std::size_t moe_arena = mc - arena_base;

    // Branch D: PLE sublayer (batched by kPleBatchTokens).
    std::size_t pc = arena_base;
    if (ple_dim > 0) {
        const std::uint32_t PB = std::min(M, kPleBatchTokens);
        const std::uint32_t hc = cfg_.hyper_connection_count;
        const std::uint32_t H = hc * d;
        off_ple_emb_ = take(pc, static_cast<std::size_t>(PB) * ple_dim * f32);
        off_ple_key_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
        off_ple_hidden_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
        off_ple_value_ = take(pc, static_cast<std::size_t>(PB) * d * f32);
        off_ple_gate_ = take(pc, static_cast<std::size_t>(PB) * hc * f32);
        off_ple_gated_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
        off_ple_conv_in_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
        off_ple_conv_out_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
        off_ple_streams_ = take(pc, static_cast<std::size_t>(PB) * H * f32);
    }
    const std::size_t ple_arena = pc - arena_base;

    cur = arena_base + std::max({ssm_arena, attn_arena, moe_arena, ple_arena});

    // Each layer addresses its own row of the slot-indirection table.
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        layers_[l].slot_table_offset =
            off_slot_table_ +
            static_cast<std::size_t>(l) * n_experts * sizeof(metal::MoEExpertSlot);
    }
    // Keep a little room so tiny synthetic geometries never allocate 0 bytes.
    scratch_ = metal::ScratchHeap(std::max<std::size_t>(cur, 256), device_.handle());
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
}

void Qwen4ExpMetalRunner::init_deferred_miss_buffers() {
    constexpr std::uint32_t kMoEInvalidPool = 2u;
    const std::uint32_t n_experts = cfg_.n_experts;
    const std::uint32_t top_k = cfg_.top_k_experts;
    const std::uint32_t M = kMaxDeferredM;

    // Persistent GPU-readable per-layer expert slot table updated on Expert Cache
    // admission/eviction via add_slot_change_hook (#350).
    // ADR-0006: reserve Memory Ledger budget BEFORE allocating buffers or
    // registering hooks so a thrown reserve() never bypasses accounting or
    // leaves a dangling hook in ExpertCache.
    const std::size_t slot_table_bytes =
        std::max<std::size_t>(256u, static_cast<std::size_t>(n_trunk_) * n_experts *
                                        sizeof(metal::MoEExpertSlot));
    const std::uint64_t slot_table_reserve = page_align(slot_table_bytes);

    std::size_t cur = 0;
    auto take = [&](std::size_t n) {
        const std::size_t at = cur;
        cur = align256(cur + n);
        return at;
    };
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        layers_[l].deferred_topk_ids_offset =
            take(static_cast<std::size_t>(M) * top_k * sizeof(std::uint32_t));
        layers_[l].deferred_topk_weights_offset =
            take(static_cast<std::size_t>(M) * top_k * sizeof(float));
        layers_[l].deferred_topk_slots_offset =
            take(static_cast<std::size_t>(M) * top_k * sizeof(metal::MoEExpertSlot));
        layers_[l].deferred_miss_flag_offset =
            take(static_cast<std::size_t>(M) * sizeof(std::uint32_t));
    }
    const std::size_t deferred_router_bytes = std::max<std::size_t>(cur, 256u);
    const std::uint64_t deferred_router_reserve = page_align(deferred_router_bytes);

    if (ledger_ != nullptr) {
        slot_table_reserved_ = ledger_->reserve(slot_table_reserve, LedgerCategory::Scratch);
        try {
            deferred_router_reserved_ =
                ledger_->reserve(deferred_router_reserve, LedgerCategory::Scratch);
        } catch (...) {
            ledger_->release(slot_table_reserved_, LedgerCategory::Scratch);
            slot_table_reserved_ = 0;
            throw;
        }
    }

    slot_table_gpu_ = metal::ZeroCopyBuffer(slot_table_bytes);
    auto* table = static_cast<metal::MoEExpertSlot*>(slot_table_gpu_.contents());
    for (std::uint32_t i = 0; i < n_trunk_ * n_experts; ++i) {
        table[i] = {kMoEInvalidPool, 0u};
    }
    deferred_router_buf_ = metal::ZeroCopyBuffer(deferred_router_bytes);
    std::memset(deferred_router_buf_.contents(), 0, deferred_router_buf_.size());

    {
        ExpertCache& cache = pool_->expert_cache();
        for (std::uint32_t l = 0; l < n_trunk_; ++l) {
            layers_[l].deferred_slot_table_offset =
                static_cast<std::size_t>(l) * n_experts * sizeof(metal::MoEExpertSlot);
            for (std::uint32_t e = 0; e < n_experts; ++e) {
                if (const auto slot = cache.peek(expert_key(l, e)); slot.has_value()) {
                    table[static_cast<std::size_t>(l) * n_experts + e] = {0u, *slot};
                }
            }
        }
        slot_mirror_hook_id_ = cache.add_slot_change_hook(
            [this](std::uint64_t key, std::uint32_t slot, bool resident) {
                const auto layer = static_cast<std::uint32_t>(key >> 32);
                const auto expert = static_cast<std::uint32_t>(key & 0xffffffffu);
                if (layer < n_trunk_ && expert < cfg_.n_experts &&
                    slot_table_gpu_.contents() != nullptr) {
                    auto* dst = static_cast<metal::MoEExpertSlot*>(slot_table_gpu_.contents());
                    dst[static_cast<std::size_t>(layer) * cfg_.n_experts + expert] =
                        resident ? metal::MoEExpertSlot{0u, slot}
                                 : metal::MoEExpertSlot{kMoEInvalidPool, 0u};
                }
            });
    }
}

bool Qwen4ExpMetalRunner::all_experts_resident() const {
    const ExpertCache& cache = pool_->expert_cache();
    if (static_cast<std::uint64_t>(cache.resident_count()) <
        static_cast<std::uint64_t>(n_trunk_) * cfg_.n_experts) {
        return false;
    }
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (!cache.contains(expert_key(l, e))) {
                return false;
            }
        }
    }
    return true;
}

std::uint32_t Qwen4ExpMetalRunner::static_decode_active_k(std::uint32_t layer,
                                                          std::uint32_t n_tokens) const {
    if (n_tokens != 1u || !moe_topk_.enabled() || moe_topk_.top_k == 0u ||
        moe_topk_.top_p > 0.0f || moe_topk_.is_edge_layer(layer, n_trunk_)) {
        return cfg_.top_k_experts;
    }
    return std::min(moe_topk_.top_k, cfg_.top_k_experts);
}

bool Qwen4ExpMetalRunner::can_use_deferred_miss(std::uint32_t n_tokens,
                                                bool* out_provably_warm) const {
    if (out_provably_warm != nullptr) *out_provably_warm = false;
    if (!deferred_miss_decode_) return false;
    if (n_tokens == 0u || n_tokens > kMaxDeferredM || n_tokens > max_chunk_tokens_) return false;
    // Dynamic --moe-top-p determines active_k from router weights at runtime,
    // so single-token decode routes through the synchronous path (#274/#355).
    if (n_tokens == 1u && moe_topk_.top_p > 0.0f) return false;
    if (cfg_.n_experts > 512u || cfg_.top_k_experts > 16u) return false;
    if (StageProfiler::instance().wants_dump("hidden") ||
        StageProfiler::instance().wants_dump("router") ||
        StageProfiler::instance().wants_dump("router_ids") ||
        StageProfiler::instance().wants_dump("router_weights")) {
        return false;
    }
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        const metal::QuantType qt = layers_[l].router.qtype;
        if (qt != metal::QuantType::F32 && qt != metal::QuantType::F16) {
            return false;
        }
    }
    const bool warm = all_experts_resident();
    if (out_provably_warm != nullptr) *out_provably_warm = warm;
    return warm || (miss_free_streak_ >= min_miss_free_tokens_);
}

void Qwen4ExpMetalRunner::snapshot_recurrent_state(const Qwen4ExpMetalState& state) {
    const std::size_t n_ssm = state.prefix.ssm_states.size();
    if (ssm_snapshots_.size() != n_ssm) {
        ssm_snapshots_.resize(n_ssm);
    }
    for (std::size_t i = 0; i < n_ssm; ++i) {
        const auto& src = state.prefix.ssm_states[i];
        auto& dst = ssm_snapshots_[i];
        const std::size_t c_elems = src.conv_bytes() / sizeof(float);
        const std::size_t s_elems = src.ssm_bytes() / sizeof(float);
        dst.conv_state.resize(c_elems);
        dst.ssm_state.resize(s_elems);
        if (src.conv_bytes() > 0) {
            std::memcpy(dst.conv_state.data(), src.conv_ptr(), src.conv_bytes());
        }
        if (src.ssm_bytes() > 0) {
            std::memcpy(dst.ssm_state.data(), src.ssm_ptr(), src.ssm_bytes());
        }
    }
    ple_conv_snapshots_ = state.ple_conv;
    indexer_snapshots_ = state.indexer;
}

void Qwen4ExpMetalRunner::restore_recurrent_state(Qwen4ExpMetalState& state) {
    const std::size_t n_ssm = std::min(ssm_snapshots_.size(), state.prefix.ssm_states.size());
    for (std::size_t i = 0; i < n_ssm; ++i) {
        auto& dst = state.prefix.ssm_states[i];
        const auto& src = ssm_snapshots_[i];
        if (dst.conv_bytes() > 0 && src.conv_state.size() * sizeof(float) == dst.conv_bytes()) {
            std::memcpy(dst.conv_ptr(), src.conv_state.data(), dst.conv_bytes());
        }
        if (dst.ssm_bytes() > 0 && src.ssm_state.size() * sizeof(float) == dst.ssm_bytes()) {
            std::memcpy(dst.ssm_ptr(), src.ssm_state.data(), dst.ssm_bytes());
        }
    }
    if (ple_conv_snapshots_.size() == state.ple_conv.size()) {
        state.ple_conv = ple_conv_snapshots_;
    }
    if (indexer_snapshots_.size() == state.indexer.size()) {
        state.indexer = indexer_snapshots_;
    }
}

void Qwen4ExpMetalRunner::read_token_embd_row(std::int32_t token_id, float* dst) const {
    const std::uint64_t tid = static_cast<std::uint64_t>(token_id);
    if (token_embd_host_ != nullptr && token_id >= 0 && tid < token_embd_vocab_) {
        dequantize_to_f32(token_embd_type_,
                          token_embd_host_ + static_cast<std::size_t>(tid) * token_embd_row_bytes_,
                          dst, cfg_.d_model);
        return;
    }
    const auto emb = weights_.read_rows("token_embd.weight", tid, 1);
    std::memcpy(dst, emb.data(), static_cast<std::size_t>(cfg_.d_model) * sizeof(float));
}

void Qwen4ExpMetalRunner::encode_hidden_tap_in_cmd(void* cmd,
                                                   std::uint32_t layer_idx,
                                                   std::uint32_t n_tokens,
                                                   bool is_open_encoder) {
    if (hidden_tap_ == nullptr || !hidden_tap_->configured()) {
        return;
    }
    const std::int32_t tap_idx = hidden_tap_->tap_index(layer_idx);
    if (tap_idx < 0) {
        return;
    }
    const std::uint32_t keep = std::min(n_tokens, hidden_tap_->max_tokens());
    if (keep == 0u) {
        return;
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    const std::uint32_t src_row = n_tokens - keep;
    const std::size_t src_off = static_cast<std::size_t>(src_row) * H * sizeof(std::uint16_t);
    const std::size_t dst_off = hidden_tap_->tap_byte_offset(static_cast<std::uint32_t>(tap_idx));

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    if (is_open_encoder) {
        kernels_.encode_barrier(cmd);
    }
    hyper_connection_.mix_batch(cmd, hcfg, output_hc_, streams_.native_buffer(),
                                hidden_tap_->mtl_buffer(), keep, src_off, dst_off);
}

void Qwen4ExpMetalRunner::encode_full_attention_layer_deferred_miss(
    void* cmd, std::uint32_t layer, std::uint32_t n_tokens, std::uint32_t start_pos,
    Qwen4ExpMetalState& state, std::uint32_t active_k, bool is_open_encoder) {
    const LayerView& lv = layers_[layer];
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t top_k = cfg_.top_k_experts;
    void* sb = scratch_.native_buffer();
    void* slot_buf = slot_table_gpu_.native_buffer();
    void* dr_buf = deferred_router_buf_.native_buffer();

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    // Single concurrent compute encoder across Phase 1, fused GPU router, and Phase 2.
    void* enc = is_open_encoder ? cmd : kernels_.begin_concurrent_compute_encoder(cmd);
    hyper_connection_.mix_batch(enc, hcfg, lv.hc_attn, streams_.native_buffer(),
                                sb, n_tokens, 0, off_x_attn_);
    kernels_.encode_barrier(enc);

    {
        ActivationChunk chunk{sb, off_x_attn_, n_tokens, start_pos, d};
        const std::size_t kv_idx = state.prefix.layer_state_index[layer];
        auto& kv = state.prefix.attn_kv[kv_idx];
        Qwen4ExpKvPages pages;
        pages.k_pages = kv.k_buf();
        pages.v_pages = kv.v_buf();
        pages.page_table = state.prefix.page_table_buf.native_buffer();

        Qwen4ExpMetalState::IndexerLayerState* ix =
            layer < state.indexer.size() ? &state.indexer[layer] : nullptr;
        const Qwen4ExpIndexerWeights& iw = layers_[layer].indexer;
        const bool indexer_ready =
            ix != nullptr && kv.indexer_k_buf() != nullptr &&
            supports_sparse_indexer_kv(kv_type_) &&
            iw.q_proj.valid() && iw.k_proj.valid();

        Qwen4ExpIndexerCache cache;
        Qwen4ExpIndexerResult result;
        Qwen4ExpIndexerContext ctx;
        if (indexer_ready) {
            cache.k_cache = kv.indexer_k_buf();
            cache.capacity_tokens = ix->capacity_tokens;
            ctx.kernel = &sparse_indexer_;
            ctx.weights = &iw;
            ctx.cache = &cache;
            ctx.result = &result;
            attn_layer_->run(enc, chunk, attn_views_[layer], pages, ctx);
            ix->used_sparse = result.used_sparse;
            ix->n_blocks = result.n_blocks;
            ix->selected = result.selected;
        } else {
            attn_layer_->run(enc, chunk, attn_views_[layer], pages);
        }
    }
    kernels_.encode_barrier(enc);

    if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
        hyper_connection_.update_from_mix(
            enc, hcfg, lv.hc_attn, streams_.native_buffer(), sb, 0, off_x_attn_, n_tokens);
    } else {
        hyper_connection_.update_batch(
            enc, hcfg, lv.hc_attn, streams_.native_buffer(), sb, n_tokens, 0, off_x_attn_);
    }
    kernels_.encode_barrier(enc);

    hyper_connection_.mix_batch(enc, hcfg, lv.hc_ffn, streams_.native_buffer(),
                                sb, n_tokens, 0, off_x_ffn_);
    kernels_.encode_barrier(enc);

    encode_linear(kernels_, enc, lv.shexp_gate_inp, sb, off_x_ffn_, sb, off_shexp_scalar_,
                  n_tokens, /*x_is_f16=*/true, /*y_is_f16=*/false);
    // Fused GPU router inside the same concurrent encoder: resolves topk_slots
    // against persistent GPU slot table and writes per-token miss flags.
    moe_kernels_.encode_router_fused(
        enc, lv.router.mtl_buffer, lv.router.offset, sb, off_x_ffn_,
        slot_buf, lv.deferred_slot_table_offset,
        dr_buf, lv.deferred_topk_ids_offset,
        dr_buf, lv.deferred_topk_weights_offset,
        dr_buf, lv.deferred_topk_slots_offset,
        dr_buf, lv.deferred_miss_flag_offset,
        /*out_logits_buf=*/nullptr, 0,
        n_tokens, cfg_.n_experts, d, top_k, /*renormalize=*/true, active_k,
        /*x_is_f16=*/true,
        /*w_is_f16=*/lv.router.qtype == metal::QuantType::F16, /*logit_scale=*/1.0f);
    kernels_.encode_barrier(enc);

    // Phase 2: shared expert + routed MoE (via GPU-resolved topk_slots) -> HC update(ffn).
    const TensorSlice shexp_projs[2] = {lv.shexp_gate, lv.shexp_up};
    const std::size_t shexp_y[2] = {off_shexp_gate_, off_shexp_up_};
    encode_linear_multi(kernels_, enc, shexp_projs, shexp_y, 2, sb, sb, off_x_ffn_, n_tokens);
    kernels_.encode_barrier(enc);

    kernels_.encode_swiglu(enc, sb, off_shexp_gate_, sb, off_shexp_up_, sb, off_shexp_gate_,
                           n_tokens * cfg_.shared_ff, /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    encode_linear(kernels_, enc, lv.shexp_down, sb, off_shexp_gate_, sb, off_shared_out_,
                  n_tokens);
    kernels_.encode_barrier(enc);

    kernels_.encode_row_sigmoid_scale_mul(enc, sb, off_shared_out_, sb, off_shexp_scalar_,
                                          sb, off_shared_out_, n_tokens, d,
                                          /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    const std::uint32_t fwd_k =
        (n_tokens == 1u && active_k > 0u && active_k < top_k) ? active_k : top_k;
    moe_kernels_.encode_moe_forward(
        enc, to_metal_quant(lv.ssm.expert_layout.gate_type),
        to_metal_quant(lv.ssm.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        pool_->expert_cache_buffer().native_buffer(), 0,
        pool_->staging_ring_buffer().native_buffer(), 0,
        slot_buf, lv.deferred_slot_table_offset, pool_->slot_stride_bytes(),
        lv.ssm.expert_layout.gate_offset, lv.ssm.expert_layout.up_offset,
        lv.ssm.expert_layout.down_offset, nullptr, 0, sb, off_x_ffn_,
        dr_buf, lv.deferred_topk_ids_offset,
        dr_buf, lv.deferred_topk_weights_offset,
        sb, off_moe_out_, sb, off_moe_scratch_, n_tokens,
        cfg_.n_experts, fwd_k, d, cfg_.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/true,
        dr_buf, lv.deferred_topk_slots_offset, /*force_prefill=*/false,
        pool_->soa_repack_enabled());
    kernels_.encode_barrier(enc);

    kernels_.encode_residual_add(enc, sb, off_moe_out_, sb, off_shared_out_, sb, off_moe_out_,
                                 n_tokens * d, 1.0f, /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
        hyper_connection_.update_from_mix(
            enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, 0, off_moe_out_, n_tokens);
    } else {
        hyper_connection_.update_batch(
            enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, n_tokens, 0, off_moe_out_);
    }
    if (!is_open_encoder) {
        kernels_.end_compute_encoder(enc);
    }
}

bool Qwen4ExpMetalRunner::run_chunk_deferred_miss(std::span<const std::int32_t> chunk,
                                                  std::uint32_t start_pos,
                                                  Qwen4ExpMetalState& state,
                                                  bool provably_warm,
                                                  std::uint32_t active_k) {
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t T = static_cast<std::uint32_t>(chunk.size());
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    StageProfiler& prof = StageProfiler::instance();

    reap_deferred();
    drain_pending_admits();
    ++deferred_miss_passes_;

    if (!provably_warm) {
        snapshot_recurrent_state(state);
    }

    auto* host = static_cast<std::uint8_t*>(scratch_.contents());
    auto* ids = reinterpret_cast<std::uint32_t*>(host + off_token_ids_);
    auto* stream_bits = static_cast<std::uint16_t*>(streams_.contents());

    // Full sequence up to the end of this chunk, for the PLE n-gram window.
    std::vector<std::int32_t> seq = state.tokens;
    seq.insert(seq.end(), chunk.begin(), chunk.end());

    // Launch PLE row gather (once per chunk; no-op when ple_dim == 0).
    // When async gathering is enabled (#354), NVMe preads run on the dedicated
    // background worker while token embeddings are loaded and earlier trunk
    // layers execute on Metal; we synchronize immediately before the first PLE
    // sublayer consumes the staging rows.
    const std::uint32_t ple_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    const std::uint32_t ple_dim = ple_heads * cfg_.ple_embd_per_layer;
    const std::uint64_t ple_table_rows = weights_.ple_table().table_rows;
    bool ple_gather_pending = false;
    struct PleGatherGuard {
        Qwen4ExpMetalRunner* self;
        bool* pending;
        ~PleGatherGuard() {
            if (*pending) {
                self->drain_async_ple_gather();
                *pending = false;
            }
        }
    } ple_gather_guard{this, &ple_gather_pending};
    if (ple_dim > 0 && ple_table_rows > 0) {
        if (async_ple_gather_) {
            start_async_ple_gather(seq, start_pos, T);
            ple_gather_pending = true;
        } else {
            if (prof.enabled()) prof.start();
            gather_ple_embeddings(seq, start_pos, T);
            if (prof.enabled()) prof.lap(stage_name(T, "ple_gather"));
        }
    }

    // Token embedding replicated into every Hyper-Connection stream (F16).
    if (prof.enabled()) prof.start();
    std::vector<float> emb_row(d);
    for (std::uint32_t t = 0; t < T; ++t) {
        ids[t] = static_cast<std::uint32_t>(seq[start_pos + t]);
        read_token_embd_row(seq[start_pos + t], emb_row.data());
        for (std::uint32_t s = 0; s < hc; ++s) {
            for (std::uint32_t i = 0; i < d; ++i) {
                stream_bits[static_cast<std::size_t>(t) * H + s * d + i] =
                    f32_to_f16_bits(emb_row[i]);
            }
        }
    }
    if (prof.enabled()) prof.lap(stage_name(T, "embed"));

    void* slot_buf = slot_table_gpu_.native_buffer();
    void* dr_buf = deferred_router_buf_.native_buffer();
    void* cmd = nullptr;
    void* enc = nullptr;
    auto flush_cmd = [&]() {
        if (cmd == nullptr) return;
        if (enc != nullptr) {
            kernels_.end_compute_encoder(enc);
            enc = nullptr;
        }
        kernels_.commit_async(cmd);
        const double gpu_ms = kernels_.wait_completed_gpu_ms(cmd);
        if (prof.enabled()) prof.lap_gpu("moe.deferred", gpu_ms);
        cmd = nullptr;
    };

    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (layers_[l].has_ple) {
            // PLE sublayer reads/writes streams_ on the host, so commit earlier
            // trunk layers first so GPU execution overlaps any remaining async
            // PLE gather I/O, then synchronize both before running PLE.
            if (cmd != nullptr) {
                if (enc != nullptr) {
                    kernels_.end_compute_encoder(enc);
                    enc = nullptr;
                }
                kernels_.commit_async(cmd);
                void* in_flight = cmd;
                cmd = nullptr;
                if (ple_gather_pending) {
                    if (prof.enabled()) prof.start();
                    wait_async_ple_gather(true);
                    if (prof.enabled()) prof.lap(stage_name(T, "ple_gather_wait"));
                    ple_gather_pending = false;
                }
                const double gpu_ms = kernels_.wait_completed_gpu_ms(in_flight);
                if (prof.enabled()) prof.lap_gpu("moe.deferred", gpu_ms);
            } else if (ple_gather_pending) {
                if (prof.enabled()) prof.start();
                wait_async_ple_gather(true);
                if (prof.enabled()) prof.lap(stage_name(T, "ple_gather_wait"));
                ple_gather_pending = false;
            }
            run_ple_sublayer(l, T, state.ple_conv[l]);
        }
        if (cmd == nullptr) {
            cmd = kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd);
        } else {
            kernels_.encode_barrier(enc);
        }
        const std::uint32_t layer_k =
            (active_k > 0u && active_k < cfg_.top_k_experts)
                ? active_k
                : static_decode_active_k(l, T);
        if (layers_[l].is_full_attention) {
            encode_full_attention_layer_deferred_miss(enc, l, T, start_pos, state, layer_k,
                                                      /*is_open_encoder=*/true);
        } else {
            Qwen4ExpExpertResidency res;
            res.expert_cache = pool_->expert_cache_buffer().native_buffer();
            res.expert_cache_offset = 0;
            res.staging_ring = pool_->staging_ring_buffer().native_buffer();
            res.staging_ring_offset = 0;
            res.slot_table = slot_buf;
            res.slot_table_offset = layers_[l].deferred_slot_table_offset;
            res.slot_stride_bytes = pool_->slot_stride_bytes();
            res.cache_is_soa = pool_->soa_repack_enabled();
            const std::uint32_t ssm_idx = state.prefix.layer_state_index[l];
            if (verify_record_replay_ && replay_rollback_.has_record()) {
                res.replay_undo = replay_rollback_.layer_undo_slice(ssm_idx);
                res.replay_qkv_extra = replay_rollback_.layer_qkv_extra_slice(ssm_idx);
            }
            auto& ssm_state = state.prefix.ssm_states[ssm_idx];
            ssm_layer_->encode_deferred_miss(
                enc, layers_[l].ssm, ssm_state, streams_.native_buffer(), T, res,
                dr_buf, layers_[l].deferred_topk_ids_offset,
                dr_buf, layers_[l].deferred_topk_weights_offset,
                dr_buf, layers_[l].deferred_topk_slots_offset,
                dr_buf, layers_[l].deferred_miss_flag_offset,
                layer_k, /*is_open_encoder=*/true);
        }
        encode_hidden_tap_in_cmd(enc, l, T, /*is_open_encoder=*/true);
    }
    flush_cmd();
    if (ple_gather_pending) {
        ple_gather_pending = false;
        wait_async_ple_gather(true);
    }

    const auto* dr_host = static_cast<const std::uint8_t*>(deferred_router_buf_.contents());
    bool any_miss = false;
    for (std::uint32_t l = 0; l < n_trunk_ && !any_miss; ++l) {
        const auto* flags = reinterpret_cast<const std::uint32_t*>(
            dr_host + layers_[l].deferred_miss_flag_offset);
        for (std::uint32_t t = 0; t < T; ++t) {
            if (flags[t] != 0u) {
                any_miss = true;
                break;
            }
        }
    }

    if (any_miss) {
        if (!provably_warm) {
            restore_recurrent_state(state);
        }
        miss_free_streak_ = 0u;
        ++deferred_miss_fallbacks_;
        return false;
    }

    // All-hit chained pass succeeded: promote routed experts in Expert Cache
    // (unless verify_no_admit_ prohibits cache mutations) and record routed IDs
    // for Replay Undo Log admission if active.
    ++miss_free_streak_;
    ExpertCache& cache = pool_->expert_cache();
    const std::size_t routed_count = static_cast<std::size_t>(T) * cfg_.top_k_experts;
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        const std::uint32_t layer_k =
            (active_k > 0u && active_k < cfg_.top_k_experts)
                ? active_k
                : static_decode_active_k(l, T);
        const auto* gid = reinterpret_cast<const std::uint32_t*>(
            dr_host + layers_[l].deferred_topk_ids_offset);
        if (verify_record_replay_ && l < verify_routed_ids_.size()) {
            verify_routed_ids_[l].assign(gid, gid + routed_count);
        }
        if (!verify_no_admit_) {
            for (std::uint32_t t = 0; t < T; ++t) {
                for (std::uint32_t kk = 0; kk < layer_k; ++kk) {
                    (void)cache.lookup(expert_key(l, gid[static_cast<std::size_t>(t) *
                                                             cfg_.top_k_experts + kk]));
                }
            }
        }
    }
    return true;
}

Qwen4ExpMetalState Qwen4ExpMetalRunner::create_state(std::uint32_t max_seq_len,
                                                     metal::KvQuantType kv_type) const {
    if (kv_type != kv_type_) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::create_state: kv_type must match the runner's");
    }
    Qwen4ExpMetalState st;
    ActivePrefixState& prefix = st.prefix;
    prefix.n_layers = n_trunk_;
    prefix.page_tokens = 256;
    prefix.kv_type = kv_type;
    prefix.attn_cfg = cfg_.attn_config(kv_type);
    prefix.attn_cfg.page_tokens = 256;
    prefix.max_pages = (max_seq_len + prefix.page_tokens - 1u) / prefix.page_tokens;
    if (prefix.max_pages == 0) prefix.max_pages = 1;
    prefix.page_table_buf = metal::ZeroCopyBuffer(prefix.max_pages * sizeof(std::uint32_t));
    auto* pt = static_cast<std::uint32_t*>(prefix.page_table_buf.contents());
    for (std::uint32_t p = 0; p < prefix.max_pages; ++p) pt[p] = p;

    const std::size_t page_bytes = metal::PagedAttention::kv_page_bytes(prefix.attn_cfg);
    const std::size_t pool_bytes = static_cast<std::size_t>(prefix.max_pages) * page_bytes;
    const auto ssm_cfg = cfg_.ssm_config();
    prefix.layer_state_index.resize(n_trunk_);
    prefix.layer_is_full_attention.resize(n_trunk_);
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.is_full_attention(l)) {
            prefix.layer_is_full_attention[l] = true;
            prefix.layer_state_index[l] = prefix.attn_kv.size();
            ActivePrefixState::AttentionLayerKv kv;
            kv.layer_idx = l;
            kv.k_pages = metal::ZeroCopyBuffer(pool_bytes);
            kv.v_pages = metal::ZeroCopyBuffer(pool_bytes);
            if (supports_sparse_indexer_kv(kv_type) &&
                cfg_.indexer_head_count > 0 && cfg_.indexer_key_length > 0) {
                const std::uint64_t idx_row_bytes =
                    static_cast<std::uint64_t>(cfg_.indexer_key_length) * sizeof(std::uint16_t);
                kv.indexer_k_pages = metal::ZeroCopyBuffer(
                    static_cast<std::size_t>(prefix.max_pages) * prefix.page_tokens *
                    idx_row_bytes);
            }
            prefix.attn_kv.push_back(std::move(kv));
        } else {
            prefix.layer_is_full_attention[l] = false;
            prefix.layer_state_index[l] = prefix.ssm_states.size();
            metal::GatedDeltaNetState ssm(ssm_cfg);
            ssm.zero();
            prefix.ssm_states.push_back(std::move(ssm));
        }
    }

    st.ple_conv.resize(n_trunk_);
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.has_ple(l)) {
            const std::uint32_t hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;
            st.ple_conv[l].assign(static_cast<std::size_t>(hist) * cfg_.hyper_connection_count *
                                     cfg_.d_model,
                                 0.0f);
        }
    }

    // The Sparse Attention Indexer keeps one F16 shared K head per KV position
    // per full-attention layer, allocated from that layer's KV Pages. Both F16
    // and Q8_0 KV Pages support the sparse gather kernel.
    st.indexer.resize(n_trunk_);
    if (supports_sparse_indexer_kv(kv_type) &&
        cfg_.indexer_head_count > 0 && cfg_.indexer_key_length > 0) {
        for (std::uint32_t l = 0; l < n_trunk_; ++l) {
            if (!cfg_.is_full_attention(l)) continue;
            st.indexer[l].capacity_tokens = prefix.max_pages * prefix.page_tokens;
        }
    }
    return st;
}

void Qwen4ExpMetalRunner::bind_prefix_state(Qwen4ExpMetalState& state) {
    auto& prefix = state.prefix;
    if (prefix.kv_type != metal::KvQuantType::Q8_0 &&
        prefix.kv_type != metal::KvQuantType::Q4_0) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::bind_prefix_state: Prefix State requires Q8_0 or Q4_0 KV");
    }
    if (prefix.page_tokens != prefix_pool_->kv_pages().page_tokens ||
        metal::PagedAttention::kv_page_bytes(prefix.attn_cfg) !=
            prefix_pool_->page_bytes()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::bind_prefix_state: KV page layout does not match the pool");
    }
    if (prefix.max_pages < prefix_pool_->max_pool_pages()) {
        prefix.max_pages = prefix_pool_->max_pool_pages();
        prefix.page_table_buf =
            metal::ZeroCopyBuffer(static_cast<std::size_t>(prefix.max_pages) *
                                  sizeof(std::uint32_t));
    }
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (!cfg_.is_full_attention(l)) continue;
        auto& kv = prefix.attn_kv[prefix.layer_state_index[l]];
        kv.k_pages.release();
        kv.v_pages.release();
        kv.indexer_k_pages.release();
        kv.k_pages_mtl = prefix_pool_->kv_pages().k_mtl(l);
        kv.v_pages_mtl = prefix_pool_->kv_pages().v_mtl(l);
        kv.indexer_k_pages_mtl = prefix_pool_->kv_pages().indexer_k_mtl(l);
        if (l < state.indexer.size() && kv.indexer_k_pages_mtl != nullptr) {
            state.indexer[l].capacity_tokens =
                prefix_pool_->max_pool_pages() * prefix_pool_->kv_pages().page_tokens;
        }
    }
}

void Qwen4ExpMetalRunner::upload_page_table(Qwen4ExpMetalState& state,
                                            std::span<const std::uint32_t> page_table) {
    if (page_table.size() > state.prefix.max_pages) {
        throw std::runtime_error(
            "Qwen4ExpMetalRunner::upload_page_table: page table exceeds the state capacity");
    }
    auto* dst = static_cast<std::uint32_t*>(state.prefix.page_table_buf.contents());
    std::copy(page_table.begin(), page_table.end(), dst);
}

void Qwen4ExpMetalRunner::bind_warm_branch(Qwen4ExpMetalState& state,
                                           std::span<const std::uint32_t> page_table,
                                           std::span<const std::int32_t> tokens,
                                           std::uint32_t cache_n) {
    state.reset();
    bind_prefix_state(state);
    upload_page_table(state, page_table);
    state.tokens.assign(tokens.begin(), tokens.begin() + cache_n);
    state.prefix.current_seq_len = cache_n;
}

namespace {

// Family policy of a qwen4exp Warm Prefix Turn for the shared lifecycle
// (warm_turn.hpp): the Metal trunk evaluates inline over the owned KV pages.
struct Qwen4MetalTurnOps {
    Qwen4ExpMetalRunner& r;
    Qwen4ExpPrefixPool& pool;
    std::uint32_t chunk;

    void validate(Qwen4ExpMetalState& state, std::span<const std::int32_t> tokens) {
        const std::uint32_t cap = pool.cap_pages();
        if (cap > 0 &&
            tokens.size() > static_cast<std::uint64_t>(cap) * state.prefix.page_tokens) {
            throw std::invalid_argument(
                "Qwen4ExpMetalRunner::prefill_warm: sequence exceeds capacity");
        }
    }
    std::uint32_t max_chunk_tokens() { return chunk; }
    bool plan_fits(Qwen4ExpMetalState&, const PrefixCache::BranchWritePlan& plan) {
        return plan.page_table.size() <= pool.max_pool_pages();
    }
    void before_plan(Qwen4ExpPrefixPool& p,
                     std::span<const std::int32_t> tokens,
                     PrefixCache& cache) {
        if (p.kv_pages().page_tokens > 0) {
            const std::uint32_t needed_pages =
                (static_cast<std::uint32_t>(tokens.size()) + p.kv_pages().page_tokens - 1u) /
                p.kv_pages().page_tokens;
            const std::uint32_t desired =
                static_cast<std::uint32_t>(cache.stats().active_physical_pages) + needed_pages;
            const std::uint32_t cap = p.cap_pages();
            const std::uint32_t soft_target = cap > 0 ? std::min(desired, cap) : desired;
            // Soft-grow when ledger headroom permits (preserving warm cached prefixes
            // and CoW tail room); if tight, keep the pool and let PrefixCache evict LRU turns.
            if (soft_target > p.max_pool_pages()) {
                (void)p.grow(soft_target);
            }
            if (needed_pages > p.max_pool_pages()) {
                p.ensure_capacity(needed_pages);
            }
        }
    }
    void bind_plan(Qwen4ExpMetalState& state,
                   const PrefixCache::BranchWritePlan& plan,
                   std::span<const std::int32_t> tokens,
                   std::uint32_t cache_n) {
        r.bind_warm_branch(state, plan.page_table, tokens, cache_n);
    }
    void reset(Qwen4ExpMetalState&) {}
    std::vector<float> evaluate(Qwen4ExpMetalState& state,
                                std::span<const std::int32_t> tokens,
                                std::uint32_t pos,
                                bool) {
        return r.eval_logits_f32(tokens, state, pos);
    }
    void set_position(Qwen4ExpMetalState& state, std::uint32_t pos) {
        state.prefix.current_seq_len = pos;
    }
};

} // namespace

Qwen4ExpWarmResult Qwen4ExpMetalRunner::prefill_warm(
    std::span<const std::int32_t> tokens, Qwen4ExpMetalState& state,
    const Qwen4ExpWarmOptions& opts) {
    Qwen4ExpWarmResult result;
    if (tokens.empty()) return result;

    auto& cache = prefix_pool_->cache();
    double restore_ms = 0.0;
    result.restored_from_prefix_store =
        prefix_pool_->try_restore_from_prefix_store(tokens, opts.branch_id, &restore_ms);
    result.prefix_restore_ms = restore_ms;

    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());

    // A 100% hit can resume exactly at the tip when the tip checkpoint carries
    // the last token's hidden state: the LM head reads it directly. Otherwise
    // fall back to re-evaluating the final token so a hidden state exists.
    auto match = cache.lookup(tokens);
    const bool full_hit =
        match.cache_n == total && total > 0 && match.checkpoint != nullptr &&
        checkpoint_has_hidden_streams(*match.checkpoint);
    if (match.cache_n == total && total > 0 && !full_hit) {
        match = cache.lookup(tokens.first(tokens.size() - 1));
    }
    const std::uint32_t cache_n = match.cache_n;
    result.cache_n = cache_n;

    if (full_hit) {
        if (opts.should_abort && opts.should_abort()) {
            result.aborted = true;
            result.prompt_n = 0;
            return result;
        }
        state.reset();
        bind_prefix_state(state);
        upload_page_table(state, match.page_table);
        prefix_pool_->restore_checkpoint(state, *match.checkpoint);
        state.tokens.assign(tokens.begin(), tokens.end());
        state.prefix.current_seq_len = cache_n;
        // Put the restored tip hidden state back where the LM head reads it.
        const std::size_t H = static_cast<std::size_t>(cfg_.hyper_connection_count) *
                              cfg_.d_model;
        if (state.last_streams.size() != H) {
            throw std::runtime_error(
                "Qwen4ExpMetalRunner::prefill_warm: tip hidden state size mismatch");
        }
        auto* dst = static_cast<std::uint16_t*>(streams_.contents());
        for (std::size_t i = 0; i < H; ++i) dst[i] = f32_to_f16_bits(state.last_streams[i]);
        // Clear any stale hidden-state taps from a prior request so DFlash 2
        // does not draft from unrelated previous-turn activations on 100% hit.
        if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
            hidden_tap_->set_captured_tokens(0u);
        }
        run_output_head(0, result.logits);
        result.prompt_n = 0;
        return result;
    }

    const std::uint32_t chunk = opts.chunk_tokens > 0 ? opts.chunk_tokens : max_chunk_tokens_;
    Qwen4MetalTurnOps ops{*this, *prefix_pool_, chunk};
    WarmTurnPolicy policy;
    policy.reset_on_miss = false; // bind_warm_branch resets and binds the KV pages
    auto out = run_warm_turn_core(state, *prefix_pool_, tokens, opts, ops, policy, &match,
                                   restore_ms, result.restored_from_prefix_store);
    result.cache_n = out.cache_n;
    result.prompt_n = out.prompt_n;
    result.checkpoints_captured = out.checkpoints_captured;
    result.aborted = out.aborted;
    result.logits = std::move(out.logits);
    return result;
}


std::vector<float> Qwen4ExpMetalRunner::eval_logits_f32_warm(
    std::span<const std::int32_t> tokens, Qwen4ExpMetalState& state,
    const Qwen4ExpWarmOptions& opts, Qwen4ExpWarmResult* out_result) {
    Qwen4ExpWarmResult res = prefill_warm(tokens, state, opts);
    if (out_result != nullptr) *out_result = res;
    if (res.aborted) return {};
    return std::move(res.logits);
}

void Qwen4ExpMetalRunner::begin_decode(Qwen4ExpMetalState& state,
                                       std::uint64_t branch_id) {
    if (decode_active_) {
        throw std::runtime_error("Qwen4ExpMetalRunner::begin_decode: a decode is active");
    }
    if (state.tokens.empty()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::begin_decode: the state holds no prefix");
    }
    auto& cache = prefix_pool_->cache();
    const auto match = cache.lookup(state.tokens);
    if (match.cache_n != state.tokens.size()) {
        throw std::runtime_error(
            "Qwen4ExpMetalRunner::begin_decode: the prefix tip is not committed");
    }
    PinnedBranchGuard pin_guard(cache, cache.begin_branch_write(state.tokens, match));
    if (pin_guard.plan().page_table.size() > prefix_pool_->max_pool_pages()) {
        pin_guard.abort({}, branch_id, std::nullopt);
        throw std::runtime_error(
            "Qwen4ExpMetalRunner::begin_decode: page table exceeds the KV page pool");
    }
    bind_prefix_state(state);
    upload_page_table(state, pin_guard.plan().page_table);
    decode_plan_ = pin_guard.release();
    decode_branch_id_ = branch_id;
    decode_start_pos_ = state.prefix.current_seq_len;
    decode_state_ = &state;
    decode_active_ = true;
}

void Qwen4ExpMetalRunner::ensure_decode_pages(Qwen4ExpMetalState& state,
                                              std::uint32_t end_pos) {
    if (!decode_active_ || decode_state_ != &state) return;
    if (end_pos == 0) return;
    const std::uint32_t last_pos = end_pos - 1u;
    if (end_pos > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::ensure_decode_pages: tokens exceed the state capacity");
    }
    const std::uint32_t last_page = last_pos / state.prefix.page_tokens;
    if (decode_plan_.page_table.size() <= last_page) {
        const std::uint32_t seq_pages = last_page + 1u;
        const std::uint32_t extra =
            static_cast<std::uint32_t>(seq_pages - decode_plan_.page_table.size());
        auto& cache = prefix_pool_->cache();
        const std::uint32_t desired =
            static_cast<std::uint32_t>(cache.stats().active_physical_pages) + extra;
        const std::uint32_t cap = prefix_pool_->cap_pages();
        const std::uint32_t soft_target = cap > 0 ? std::min(desired, cap) : desired;
        if (soft_target > prefix_pool_->max_pool_pages()) {
            (void)prefix_pool_->grow(soft_target);
        }
        if (seq_pages > prefix_pool_->max_pool_pages()) {
            prefix_pool_->ensure_capacity(seq_pages);
        }
        if (state.prefix.max_pages < prefix_pool_->max_pool_pages()) {
            state.prefix.max_pages = prefix_pool_->max_pool_pages();
            auto new_pt = metal::ZeroCopyBuffer(
                static_cast<std::size_t>(state.prefix.max_pages) * sizeof(std::uint32_t));
            std::memcpy(new_pt.contents(), state.prefix.page_table_buf.contents(),
                        decode_plan_.page_table.size() * sizeof(std::uint32_t));
            state.prefix.page_table_buf = std::move(new_pt);
        }
    }
    auto* table = static_cast<std::uint32_t*>(state.prefix.page_table_buf.contents());
    while (decode_plan_.page_table.size() <= last_page) {
        prefix_pool_->cache().allocate_decode_page(decode_plan_.pin_handle, decode_plan_);
        const std::size_t idx = decode_plan_.page_table.size() - 1u;
        table[idx] = decode_plan_.page_table[idx];
    }
}

std::vector<float> Qwen4ExpMetalRunner::decode_step(std::int32_t token,
                                                    Qwen4ExpMetalState& state) {
    if (!decode_active_ || decode_state_ != &state) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::decode_step: no decode is active for this state");
    }
    const std::uint32_t pos = state.prefix.current_seq_len;
    if (pos >= state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::decode_step: tokens exceed the state capacity");
    }
    const std::uint32_t page = pos / state.prefix.page_tokens;
    if (page >= decode_plan_.page_table.size()) {
        const std::uint32_t seq_pages = page + 1u;
        auto& cache = prefix_pool_->cache();
        const std::uint32_t desired =
            static_cast<std::uint32_t>(cache.stats().active_physical_pages) + 1u;
        const std::uint32_t cap = prefix_pool_->cap_pages();
        const std::uint32_t soft_target = cap > 0 ? std::min(desired, cap) : desired;
        if (soft_target > prefix_pool_->max_pool_pages()) {
            (void)prefix_pool_->grow(soft_target);
        }
        if (seq_pages > prefix_pool_->max_pool_pages()) {
            prefix_pool_->ensure_capacity(seq_pages);
        }
        if (state.prefix.max_pages < prefix_pool_->max_pool_pages()) {
            state.prefix.max_pages = prefix_pool_->max_pool_pages();
            auto new_pt = metal::ZeroCopyBuffer(
                static_cast<std::size_t>(state.prefix.max_pages) * sizeof(std::uint32_t));
            std::memcpy(new_pt.contents(), state.prefix.page_table_buf.contents(),
                        decode_plan_.page_table.size() * sizeof(std::uint32_t));
            state.prefix.page_table_buf = std::move(new_pt);
        }
        prefix_pool_->cache().allocate_decode_page(decode_plan_.pin_handle, decode_plan_);
    }
    auto* table = static_cast<std::uint32_t*>(state.prefix.page_table_buf.contents());
    table[page] = decode_plan_.page_table[page];

    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    const std::int32_t one[1] = {token};
    return eval_logits_f32(std::span<const std::int32_t>(one, 1), state, pos);
}

std::vector<metal::TopKCandidate> Qwen4ExpMetalRunner::decode_step_topk(
    std::int32_t token, Qwen4ExpMetalState& state, std::uint32_t top_k) {
    if (!decode_active_ || decode_state_ != &state) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::decode_step_topk: no decode is active for this state");
    }
    const std::uint32_t pos = state.prefix.current_seq_len;
    if (pos >= state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::decode_step_topk: tokens exceed the state capacity");
    }
    const std::uint32_t page = pos / state.prefix.page_tokens;
    if (page >= decode_plan_.page_table.size()) {
        const std::uint32_t seq_pages = page + 1u;
        auto& cache = prefix_pool_->cache();
        const std::uint32_t desired =
            static_cast<std::uint32_t>(cache.stats().active_physical_pages) + 1u;
        const std::uint32_t cap = prefix_pool_->cap_pages();
        const std::uint32_t soft_target = cap > 0 ? std::min(desired, cap) : desired;
        if (soft_target > prefix_pool_->max_pool_pages()) {
            (void)prefix_pool_->grow(soft_target);
        }
        if (seq_pages > prefix_pool_->max_pool_pages()) {
            prefix_pool_->ensure_capacity(seq_pages);
        }
        if (state.prefix.max_pages < prefix_pool_->max_pool_pages()) {
            state.prefix.max_pages = prefix_pool_->max_pool_pages();
            auto new_pt = metal::ZeroCopyBuffer(
                static_cast<std::size_t>(state.prefix.max_pages) * sizeof(std::uint32_t));
            std::memcpy(new_pt.contents(), state.prefix.page_table_buf.contents(),
                        decode_plan_.page_table.size() * sizeof(std::uint32_t));
            state.prefix.page_table_buf = std::move(new_pt);
        }
        prefix_pool_->cache().allocate_decode_page(decode_plan_.pin_handle, decode_plan_);
    }
    auto* table = static_cast<std::uint32_t*>(state.prefix.page_table_buf.contents());
    table[page] = decode_plan_.page_table[page];

    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    const std::int32_t one[1] = {token};
    return eval_topk_f32(std::span<const std::int32_t>(one, 1), state, pos, top_k);
}

void Qwen4ExpMetalRunner::finish_decode(Qwen4ExpMetalState& state,
                                        CheckpointKind kind) {
    if (!decode_active_ || decode_state_ != &state) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::finish_decode: no decode is active for this state");
    }
    std::vector<PrefixCheckpointData> cps;
    if (state.prefix.current_seq_len > decode_start_pos_) {
        cps.push_back(prefix_pool_->capture_checkpoint(
            state, kind, state.prefix.current_seq_len, decode_branch_id_));
    }
    const std::uint64_t handle = decode_plan_.pin_handle;
    decode_active_ = false;
    decode_state_ = nullptr;
    decode_plan_.pin_handle = 0;
    prefix_pool_->cache().commit_branch_write(
        handle, state.tokens, decode_plan_, decode_branch_id_,
        std::move(cps));
}

void Qwen4ExpMetalRunner::abort_decode(Qwen4ExpMetalState& state) {
    if (!decode_active_ || decode_state_ != &state) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::abort_decode: no decode is active for this state");
    }
    std::optional<PrefixCheckpointData> cp;
    if (state.prefix.current_seq_len > decode_start_pos_) {
        cp = prefix_pool_->capture_checkpoint(
            state, CheckpointKind::AbortBoundary, state.prefix.current_seq_len,
            decode_branch_id_);
    }
    const std::uint64_t handle = decode_plan_.pin_handle;
    decode_active_ = false;
    decode_state_ = nullptr;
    decode_plan_.pin_handle = 0;
    prefix_pool_->cache().abort_branch_write(
        handle, state.tokens, decode_plan_, decode_branch_id_,
        std::move(cp));
}

void Qwen4ExpMetalRunner::attach_ple_cache(PleTableCache* cache) {
    drain_async_ple_gather();
    ple_cache_ = cache;
}

void Qwen4ExpMetalRunner::gather_ple_embeddings(const std::vector<std::int32_t>& seq,
                                                std::uint32_t start_pos,
                                                std::uint32_t n_tokens) const {
    const std::uint32_t ple_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    const std::uint32_t ple_dim = ple_heads * cfg_.ple_embd_per_layer;
    const std::uint32_t row_elems = cfg_.ple_embd_per_layer;
    if (ple_dim == 0 || n_tokens == 0) {
        return;
    }
    const auto& table = weights_.ple_table();
    if (table.table_rows == 0) {
        return;
    }
    if (!table.valid()) {
        throw std::runtime_error(
            "Qwen4ExpMetalRunner: tensor not bound: per_layer_token_embd.weight");
    }

    // Size the reused staging on the calling thread; the gather workers below
    // (async PLE worker and/or parallel token threads) only write disjoint
    // rows into it and never reallocate.
    const auto rows_all = ple_staging_.ensure_rows(n_tokens, ple_heads);
    (void)ple_staging_.ensure_values(n_tokens, ple_dim);
    std::uint16_t* values = ple_staging_.values().data();

    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        std::uint64_t* dst = rows_all.data() + static_cast<std::size_t>(t) * ple_heads;
        ple_rows_for_token(cfg_, seq, start_pos + t, dst);
        for (std::uint32_t h = 0; h < ple_heads; ++h) {
            if (dst[h] >= table.table_rows) {
                throw std::out_of_range(
                    "Qwen4ExpMetalRunner: PLE row " + std::to_string(dst[h]) +
                    " is past the table's " + std::to_string(table.table_rows) + " rows");
            }
        }
    }

    // One fetch for the whole chunk when a cache is attached (the cache
    // dedups blocks and stays single-fetch-at-a-time); refuse a cache that
    // describes a different table before any lookup.
    PleFetch fetch;
    const std::vector<PleBlockPlacement>* placements = nullptr;
    const PleTableLayout* layout = nullptr;
    if (ple_cache_ != nullptr) {
        layout = &ple_cache_->layout();
        if (layout->table_rows != table.table_rows || layout->row_bytes != table.row_bytes ||
            layout->rows_per_block == 0) {
            throw std::runtime_error(
                "Qwen4ExpMetalRunner: the attached PLE cache does not match the "
                "per_layer_token_embd.weight geometry");
        }
        fetch = ple_cache_->fetch(rows_all);
        fetch.wait();
        placements = &fetch.placements();
    }

    auto cached_src = [&](std::uint64_t row) -> const std::uint8_t* {
        for (const auto& p : *placements) {
            if (row >= p.first_row && row < p.first_row + layout->rows_per_block) {
                return static_cast<const std::uint8_t*>(ple_cache_->row_pointer(p, row));
            }
        }
        throw std::runtime_error(
            "Qwen4ExpMetalRunner: PLE cache fetch did not place the requested row");
    };

    // Per-worker scratch (raw row + FP32 dequant temp) is allocated once per
    // worker, never per token.
    auto gather_token = [&](std::uint32_t t, std::uint8_t* raw, float* tmp) {
        std::uint16_t* dst =
            values + static_cast<std::size_t>(t) * ple_dim;
        for (std::uint32_t h = 0; h < ple_heads; ++h) {
            const std::uint64_t r =
                rows_all[static_cast<std::size_t>(t) * ple_heads + h];
            const std::uint8_t* src = nullptr;
            if (placements != nullptr) {
                src = cached_src(r);
            } else {
                weights_.read_ple_rows_raw(r, 1, raw);
                src = raw;
            }
            dequantize_to_f32(table.type, src, tmp, row_elems);
            std::uint16_t* row_dst = dst + static_cast<std::size_t>(h) * row_elems;
            for (std::uint32_t i = 0; i < row_elems; ++i) {
                row_dst[i] = f32_to_f16_bits(tmp[i]);
            }
        }
    };

    std::uint32_t n_workers = 1;
    if (n_tokens >= 32) {
        const std::uint32_t hc = std::thread::hardware_concurrency();
        n_workers = std::min<std::uint32_t>(hc > 0 ? hc : 4u, 8u);
        n_workers = std::min(n_workers, n_tokens);
    }
    if (n_workers <= 1) {
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(table.row_bytes));
        std::vector<float> tmp(row_elems);
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            gather_token(t, raw.data(), tmp.data());
        }
        return;
    }

    std::vector<std::exception_ptr> errors(n_workers);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (std::uint32_t w = 0; w < n_workers; ++w) {
        const std::uint32_t begin = n_tokens * w / n_workers;
        const std::uint32_t end = n_tokens * (w + 1) / n_workers;
        workers.emplace_back([&, w, begin, end]() {
            try {
                std::vector<std::uint8_t> raw(static_cast<std::size_t>(table.row_bytes));
                std::vector<float> tmp(row_elems);
                for (std::uint32_t t = begin; t < end; ++t) {
                    gather_token(t, raw.data(), tmp.data());
                }
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    }
    for (auto& th : workers) th.join();
    for (const auto& err : errors) {
        if (err) std::rethrow_exception(err);
    }
}

void Qwen4ExpMetalRunner::start_async_ple_gather(std::vector<std::int32_t> seq,
                                                 std::uint32_t start_pos,
                                                 std::uint32_t n_tokens) {
    // Ensure at most one job is ever in flight (PleTableCache invariant).
    drain_async_ple_gather();
    if (!ple_worker_thread_.joinable()) {
        ple_worker_stop_ = false;
        ple_worker_thread_ = std::thread([this]() {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> lock(ple_worker_mu_);
                    ple_worker_cv_.wait(lock, [this]() {
                        return ple_worker_stop_ || ple_worker_has_job_;
                    });
                    if (ple_worker_stop_ && !ple_worker_has_job_) {
                        return;
                    }
                    job = std::move(ple_worker_job_);
                    ple_worker_has_job_ = false;
                    ple_worker_busy_ = true;
                }
                std::exception_ptr err;
                try {
                    job();
                } catch (...) {
                    err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lock(ple_worker_mu_);
                    ple_worker_error_ = std::move(err);
                    ple_worker_busy_ = false;
                }
                ple_worker_done_cv_.notify_all();
            }
        });
    }
    // Grow the reused staging here, on the launching thread, so the worker
    // only writes into already-sized storage and never reallocates under
    // the trunk work that overlaps the gather.
    {
        const std::uint32_t ple_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
        const std::uint32_t ple_dim = ple_heads * cfg_.ple_embd_per_layer;
        if (ple_dim > 0 && n_tokens > 0 && weights_.ple_table().table_rows > 0) {
            (void)ple_staging_.ensure_rows(n_tokens, ple_heads);
            (void)ple_staging_.ensure_values(n_tokens, ple_dim);
        }
    }
    ++async_ple_gather_jobs_;
    {
        std::lock_guard<std::mutex> lock(ple_worker_mu_);
        ple_worker_error_ = nullptr;
        ple_worker_job_ = [this, s = std::move(seq), start_pos, n_tokens]() {
            gather_ple_embeddings(s, start_pos, n_tokens);
        };
        ple_worker_has_job_ = true;
    }
    ple_worker_cv_.notify_one();
}

void Qwen4ExpMetalRunner::wait_async_ple_gather(bool rethrow) {
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lock(ple_worker_mu_);
        if (ple_worker_has_job_ || ple_worker_busy_) {
            ++ple_gather_sync_waits_;
        }
        ple_worker_done_cv_.wait(lock, [this]() {
            return !ple_worker_has_job_ && !ple_worker_busy_;
        });
        err = std::move(ple_worker_error_);
        ple_worker_error_ = nullptr;
    }
    if (rethrow && err) {
        std::rethrow_exception(err);
    }
}

void Qwen4ExpMetalRunner::drain_async_ple_gather() noexcept {
    try {
        wait_async_ple_gather(/*rethrow=*/false);
    } catch (...) {
    }
}

void Qwen4ExpMetalRunner::shutdown_ple_worker() noexcept {
    drain_async_ple_gather();
    if (ple_worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(ple_worker_mu_);
            ple_worker_stop_ = true;
        }
        ple_worker_cv_.notify_all();
        ple_worker_thread_.join();
        ple_worker_stop_ = false;
    }
}

void Qwen4ExpMetalRunner::run_ple_sublayer(std::uint32_t layer, std::uint32_t n_tokens,
                                          std::vector<float>& conv_hist) {
    const std::span<const std::uint16_t> emb = ple_staging_.values();
    if (n_tokens == 0 || ple_conv_scratch_ == nullptr) {
        return;
    }
    // The host prep below reads the Hyper-Connection streams, which a deferred
    // FFN buffer may still be writing, so drain it first (one layer only).
    reap_deferred();
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t H = hc * d;

    metal::PleConfig pcfg = ple_config(
        cfg_, weights_.ple_table().valid() ? weights_.ple_table().table_rows
                                           : cfg_.ple_table_rows());
    pcfg.stream_dim = d;
    const std::uint32_t ple_dim = pcfg.n_embd();
    if (ple_dim == 0 || emb.size() < static_cast<std::size_t>(n_tokens) * ple_dim) {
        return;
    }

    auto* host = static_cast<std::uint8_t*>(scratch_.contents());
    auto* emb_dev = reinterpret_cast<float*>(host + off_ple_emb_);
    auto* hidden_dev = reinterpret_cast<float*>(host + off_ple_hidden_);
    auto* streams_dev = reinterpret_cast<float*>(host + off_ple_streams_);
    auto* stream_bits = static_cast<std::uint16_t*>(streams_.contents());

    const PleLayerWeights& pw = ple_layer_weights_[layer];
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();
    const std::string gpu_stage = stage_name(n_tokens, "ple_gpu");
    const std::string prep_stage = stage_name(n_tokens, "ple_prepare");

    // The canonical conv history lives in the request state (and is
    // checkpointed from there); the kernels advance a device copy per chunk.
    std::memcpy(ple_conv_scratch_->ptr(), conv_hist.data(),
                conv_hist.size() * sizeof(float));

    for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += kPleBatchTokens) {
        const std::uint32_t b = std::min(kPleBatchTokens, n_tokens - t0);

        if (prof.enabled()) prof.start();
        for (std::uint32_t t = 0; t < b; ++t) {
            const std::uint16_t* row =
                emb.data() + static_cast<std::size_t>(t0 + t) * ple_dim;
            for (std::uint32_t i = 0; i < ple_dim; ++i) {
                emb_dev[i * b + t] = f16_bits_to_f32(row[i]);
            }
            const std::uint16_t* src = stream_bits + static_cast<std::size_t>(t0 + t) * H;
            for (std::uint32_t c = 0; c < H; ++c) {
                const float v = f16_bits_to_f32(src[c]);
                // The gate reduces over the stream width; the conv/residual
                // stage below consumes [token][stream][channel].
                hidden_dev[c * b + t] = v;
                streams_dev[static_cast<std::size_t>(t) * H + c] = v;
            }
        }
        if (prof.enabled()) prof.lap(prep_stage);

        void* cmd = kernels_.new_command_buffer();
        ple_.encode_matvec(cmd, pw.key_type, pw.key_buf, pw.key_offset,
                           sb, off_ple_emb_, sb, off_ple_key_, ple_dim, H, b);
        ple_.encode_matvec(cmd, pw.value_type, pw.value_buf, pw.value_offset,
                           sb, off_ple_emb_, sb, off_ple_value_, ple_dim, d, b);
        ple_.encode_gate(cmd, sb, off_ple_key_, sb, off_ple_hidden_,
                         pw.norm_key_buf, pw.norm_key_offset,
                         pw.norm_query_buf, pw.norm_query_offset,
                         sb, off_ple_gate_, pcfg, b);
        ple_.encode_gated_norm(cmd, sb, off_ple_value_, sb, off_ple_gate_,
                               pw.norm_conv_buf, pw.norm_conv_offset,
                               sb, off_ple_gated_, sb, off_ple_conv_in_, pcfg, b);
        ple_.encode_conv1d(cmd, sb, off_ple_conv_in_, metal::PleWeightType::F32,
                           pw.conv_gpu.native_buffer(), 0, *ple_conv_scratch_,
                           sb, off_ple_conv_out_, pcfg, b);
        ple_.encode_residual_add(cmd, sb, off_ple_streams_, sb, off_ple_gated_,
                                 sb, off_ple_conv_out_, b * H);
        if (prof.enabled()) {
            prof.lap_gpu(gpu_stage, kernels_.commit_and_wait_gpu_ms(cmd));
        } else {
            kernels_.commit_and_wait(cmd);
        }

        if (prof.enabled()) prof.start();
        for (std::uint32_t t = 0; t < b; ++t) {
            std::uint16_t* dst = stream_bits + static_cast<std::size_t>(t0 + t) * H;
            const float* src = streams_dev + static_cast<std::size_t>(t) * H;
            for (std::uint32_t c = 0; c < H; ++c) dst[c] = f32_to_f16_bits(src[c]);
        }
        if (prof.enabled()) prof.lap(prep_stage);
    }

    std::memcpy(conv_hist.data(), ple_conv_scratch_->ptr(),
                conv_hist.size() * sizeof(float));
}

void Qwen4ExpMetalRunner::run_ssm_layer(std::uint32_t layer, std::uint32_t n_tokens,
                                        std::uint32_t start_pos, Qwen4ExpMetalState& state) {
    Qwen4ExpExpertResidency res;
    res.expert_cache = pool_->expert_cache_buffer().native_buffer();
    res.expert_cache_offset = 0;
    res.staging_ring = pool_->staging_ring_buffer().native_buffer();
    // Adaptive Mode-A policy (#360): cross-layer prefetch activates once the
    // expected distinct routed experts reach the policy density; speculative
    // verify stays on Mode-B to preserve draft/anchor isolation.
    const bool mode_a =
        !verify_no_admit_ && !verify_record_replay_ &&
        plan_adaptive_mode_a(n_tokens, cfg_.n_experts, cfg_.top_k_experts,
                             pool_->budget().staging_slots_per_side)
            .use_mode_a;
    // Mode A double-buffers the ring side per layer; Mode B keeps side 0.
    res.staging_ring_offset = ring_side_offset(mode_a ? (layer & 1u) : 0u);
    res.slot_table = scratch_.native_buffer();
    res.slot_table_offset = layers_[layer].slot_table_offset;
    res.slot_stride_bytes = pool_->slot_stride_bytes();
    res.cache_is_soa = pool_->soa_repack_enabled();
    const bool staging_soa =
        should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), n_tokens);
    res.staging_is_soa = staging_soa;
    if (mode_a) {
        staging_soa ? ++mode_a_staging_soa_dispatches_ : ++mode_a_staging_aos_dispatches_;
    }
    res.prepare_experts = [this, layer, mode_a, staging_soa](std::span<const std::uint32_t> routed) {
        prepare_experts(layer, routed, mode_a, staging_soa);
    };
    res.wait_experts = [this]() { wait_experts(); };
    res.defer_ffn_commit = [this](void* cmd, std::string_view stage) {
        defer_command(cmd, stage);
    };
    res.take_joined_cmd_enc = [this](void*& out_cmd, void*& out_enc) {
        out_cmd = joined_cmd_;
        out_enc = joined_enc_;
        joined_cmd_ = nullptr;
        joined_enc_ = nullptr;
    };
    res.set_joined_cmd_enc = [this](void* cmd, void* enc) {
        if (joined_cmd_ != nullptr) {
            reap_deferred();
        }
        joined_cmd_ = cmd;
        joined_enc_ = enc;
    };
    res.pending_io_event = [this]() -> std::uint64_t { return pending_io_event_; };
    res.encode_io_wait = [this](void* cmd, std::uint64_t ev) {
        shared_event_.encode_wait(cmd, ev);
    };
    res.encode_wave_signal = [this](void* cmd) -> std::uint64_t {
        const std::uint64_t ev = wave_sync_event_.next_value();
        wave_sync_event_.encode_signal(cmd, ev);
        return ev;
    };
    res.encode_wave_wait = [this](void* cmd, std::uint64_t ev) {
        wave_sync_event_.encode_wait(cmd, ev);
    };
    res.is_expert_missed = [this](std::uint32_t eid) -> bool {
        return std::find(last_layer_misses_.begin(), last_layer_misses_.end(), eid) !=
               last_layer_misses_.end();
    };
    res.on_split_wave_dispatch = [this]() { ++mode_b_split_wave_dispatches_; };
    res.moe_topk = &moe_topk_;
    res.n_layers = n_trunk_;

    const std::uint32_t ssm_idx = state.prefix.layer_state_index[layer];
    if (verify_record_replay_ && replay_rollback_.has_record()) {
        res.replay_undo = replay_rollback_.layer_undo_slice(ssm_idx);
        res.replay_qkv_extra = replay_rollback_.layer_qkv_extra_slice(ssm_idx);
    }

    auto& ssm_state = state.prefix.ssm_states[ssm_idx];
    ssm_layer_->run(layers_[layer].ssm, ssm_state, streams_.native_buffer(), n_tokens, res,
                    layer, start_pos);
}

void Qwen4ExpMetalRunner::run_moe_router(std::uint32_t layer, std::uint32_t n_tokens,
                                         std::size_t x_ffn_offset, void* enc) {
    const LayerView& lv = layers_[layer];
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();
    if (prof.enabled()) prof.start();
    encode_linear(kernels_, enc, lv.router, sb, x_ffn_offset, sb, off_router_, n_tokens,
                  /*x_is_f16=*/true, /*y_is_f16=*/false);
    encode_linear(kernels_, enc, lv.shexp_gate_inp, sb, x_ffn_offset, sb, off_shexp_scalar_,
                  n_tokens, /*x_is_f16=*/true, /*y_is_f16=*/false);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.router_encode"));
}

void Qwen4ExpMetalRunner::run_moe_experts(std::uint32_t layer, std::uint32_t n_tokens,
                                          std::size_t x_ffn_offset,
                                          std::size_t slot_table_offset, void* enc,
                                          std::uint32_t active_k) {
    const LayerView& lv = layers_[layer];
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t top_k = cfg_.top_k_experts;
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();

    const TensorSlice shexp_projs[2] = {lv.shexp_gate, lv.shexp_up};
    const std::size_t shexp_y[2] = {off_shexp_gate_, off_shexp_up_};
    encode_linear_multi(kernels_, enc, shexp_projs, shexp_y, 2, sb, sb, x_ffn_offset,
                        n_tokens);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.shexp_gate_up_encode"));
    kernels_.encode_barrier(enc);

    kernels_.encode_swiglu(enc, sb, off_shexp_gate_, sb, off_shexp_up_, sb, off_shexp_gate_,
                           n_tokens * cfg_.shared_ff, /*io_is_f16=*/true);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.shexp_swiglu_encode"));
    kernels_.encode_barrier(enc);

    encode_linear(kernels_, enc, lv.shexp_down, sb, off_shexp_gate_, sb, off_shared_out_,
                  n_tokens);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.shexp_down_encode"));
    kernels_.encode_barrier(enc);

    kernels_.encode_row_sigmoid_scale_mul(enc, sb, off_shared_out_, sb, off_shexp_scalar_,
                                          sb, off_shared_out_, n_tokens, d,
                                          /*io_is_f16=*/true);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.shexp_scale_encode"));
    kernels_.encode_barrier(enc);

    if (prof.enabled()) prof.start();
    wait_experts();
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.io_wait"));
    // Mode A alternates ring sides per layer; Mode B keeps side 0.
    const bool mode_a =
        !verify_no_admit_ && !verify_record_replay_ &&
        plan_adaptive_mode_a(n_tokens, cfg_.n_experts, cfg_.top_k_experts,
                             pool_->budget().staging_slots_per_side)
            .use_mode_a;
    const std::uint32_t ring_side = mode_a ? (layer & 1u) : 0u;
    const std::uint32_t fwd_k =
        (n_tokens == 1u && active_k > 0u && active_k < top_k) ? active_k : top_k;
    const bool staging_soa =
        should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), n_tokens);
    if (mode_a) {
        staging_soa ? ++mode_a_staging_soa_dispatches_ : ++mode_a_staging_aos_dispatches_;
    }
    moe_kernels_.encode_moe_forward(
        enc, to_metal_quant(lv.ssm.expert_layout.gate_type),
        to_metal_quant(lv.ssm.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        pool_->expert_cache_buffer().native_buffer(), 0,
        pool_->staging_ring_buffer().native_buffer(), ring_side_offset(ring_side),
        scratch_.native_buffer(), slot_table_offset, pool_->slot_stride_bytes(),
        lv.ssm.expert_layout.gate_offset, lv.ssm.expert_layout.up_offset,
        lv.ssm.expert_layout.down_offset, nullptr, 0, sb, x_ffn_offset, sb, off_topk_ids_,
        sb, off_topk_weights_, sb, off_moe_miss_out_, sb, off_moe_scratch_, n_tokens,
        cfg_.n_experts, fwd_k, d, cfg_.expert_ff, /*x_is_f16=*/true, /*out_is_f16=*/false,
        /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0, /*force_prefill=*/false,
        pool_->soa_repack_enabled(), /*skip_reduce=*/false, /*reduce_ids_buf=*/nullptr,
        /*reduce_ids_offset=*/0,
        /*staging_is_soa=*/staging_soa);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.experts_encode"));
    kernels_.encode_barrier(enc);

    kernels_.encode_residual_add(enc, sb, off_shared_out_, sb, off_moe_miss_out_, sb, off_moe_out_,
                                 n_tokens * d, 1.0f, /*io_is_f16=*/true, /*b_is_f32=*/true);
    if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.residual_encode"));
}

void Qwen4ExpMetalRunner::run_full_attention_layer(std::uint32_t layer,
                                                   std::uint32_t n_tokens,
                                                   std::uint32_t start_pos,
                                                   Qwen4ExpMetalState& state) {
    const LayerView& lv = layers_[layer];
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();
    const std::string mode = n_tokens == 1 ? "decode." : "prefill.";

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    // First command buffer: HC mix -> attention -> HC update -> HC mix ->
    // router. The CPU router top-k reads the router logits, so that is the one
    // hard boundary; everything else is a barrier inside one encoder.
    void* cmd = nullptr;
    void* enc = nullptr;
    if (n_tokens <= 8 && joined_cmd_ != nullptr && joined_enc_ != nullptr) {
        cmd = joined_cmd_;
        enc = joined_enc_;
        joined_cmd_ = nullptr;
        joined_enc_ = nullptr;
        kernels_.encode_barrier(enc);
    } else {
        if (n_tokens <= 8 && joined_cmd_ != nullptr) {
            cmd = joined_cmd_;
            joined_cmd_ = nullptr;
        } else {
            cmd = kernels_.new_command_buffer();
        }
        enc = n_tokens > 8u ? kernels_.begin_compute_encoder(cmd)
                            : kernels_.begin_concurrent_compute_encoder(cmd);
    }
    if (prof.enabled()) prof.start();

    hyper_connection_.mix_batch(enc, hcfg, lv.hc_attn, streams_.native_buffer(),
                                sb, n_tokens, 0, off_x_attn_);
    if (prof.enabled()) prof.lap(mode + "attn.hc_mix_encode");
    kernels_.encode_barrier(enc);

    // Full-attention sublayer: writes the projection into the input buffer.
    {
        ActivationChunk chunk{sb, off_x_attn_, n_tokens, start_pos, d};
        const std::size_t kv_idx = state.prefix.layer_state_index[layer];
        auto& kv = state.prefix.attn_kv[kv_idx];
        Qwen4ExpKvPages pages;
        pages.k_pages = kv.k_buf();
        pages.v_pages = kv.v_buf();
        pages.page_table = state.prefix.page_table_buf.native_buffer();

        Qwen4ExpMetalState::IndexerLayerState* ix =
            layer < state.indexer.size() ? &state.indexer[layer] : nullptr;
        const Qwen4ExpIndexerWeights& iw = layers_[layer].indexer;
        const bool indexer_ready =
            ix != nullptr && kv.indexer_k_buf() != nullptr &&
            supports_sparse_indexer_kv(kv_type_) &&
            iw.q_proj.valid() && iw.k_proj.valid();

        Qwen4ExpIndexerCache cache;
        Qwen4ExpIndexerResult result;
        Qwen4ExpIndexerContext ctx;
        if (indexer_ready) {
            cache.k_cache = kv.indexer_k_buf();
            cache.capacity_tokens = ix->capacity_tokens;
            ctx.kernel = &sparse_indexer_;
            ctx.weights = &iw;
            ctx.cache = &cache;
            ctx.result = &result;
        }

        if (indexer_ready) {
            attn_layer_->run(enc, chunk, attn_views_[layer], pages, ctx);
        } else {
            attn_layer_->run(enc, chunk, attn_views_[layer], pages);
        }
        if (prof.enabled()) prof.lap(mode + "attn.core_encode");

        if (indexer_ready) {
            ix->used_sparse = result.used_sparse;
            ix->n_blocks = result.n_blocks;
            ix->selected = result.selected;
        }
    }
    kernels_.encode_barrier(enc);

    if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
        hyper_connection_.update_from_mix(
            enc, hcfg, lv.hc_attn, streams_.native_buffer(), sb, 0, off_x_attn_, n_tokens);
    } else {
        hyper_connection_.update_batch(
            enc, hcfg, lv.hc_attn, streams_.native_buffer(), sb, n_tokens, 0, off_x_attn_);
    }
    if (prof.enabled()) prof.lap(mode + "attn.hc_update_encode");
    kernels_.encode_barrier(enc);

    hyper_connection_.mix_batch(enc, hcfg, lv.hc_ffn, streams_.native_buffer(),
                                sb, n_tokens, 0, off_x_ffn_);
    if (prof.enabled()) prof.lap(mode + "ffn.hc_mix_encode");
    kernels_.encode_barrier(enc);

    const bool can_fuse_router =
        cfg_.n_experts <= 512u && cfg_.top_k_experts <= 16u && n_tokens <= 8u &&
        (lv.router.qtype == metal::QuantType::F32 || lv.router.qtype == metal::QuantType::F16);
    if (can_fuse_router) {
        if (prof.enabled()) prof.start();
        encode_linear(kernels_, enc, lv.shexp_gate_inp, sb, off_x_ffn_, sb, off_shexp_scalar_,
                      n_tokens, /*x_is_f16=*/true, /*y_is_f16=*/false);
        const bool want_router_dump =
            prof.wants_dump("router") || prof.wants_dump("router_ids") ||
            prof.wants_dump("router_weights");
        moe_kernels_.encode_router_fused(
            enc, lv.router.mtl_buffer, lv.router.offset, sb, off_x_ffn_,
            /*slot_table_buf=*/nullptr, 0, sb, off_topk_ids_, sb, off_topk_weights_,
            /*topk_slots_buf=*/nullptr, 0, /*miss_flag_buf=*/nullptr, 0,
            want_router_dump ? sb : nullptr, want_router_dump ? off_router_ : 0,
            n_tokens, cfg_.n_experts, cfg_.d_model, cfg_.top_k_experts, /*renormalize=*/true,
            /*active_k=*/0u, /*x_is_f16=*/true,
            /*w_is_f16=*/lv.router.qtype == metal::QuantType::F16, /*logit_scale=*/1.0f);
        if (prof.enabled()) prof.lap(stage_name(n_tokens, "moe.router_encode"));
        kernels_.end_compute_encoder(enc);
    } else {
        run_moe_router(layer, n_tokens, off_x_ffn_, enc);
        kernels_.end_compute_encoder(enc);
    }
    if (prof.enabled()) {
        prof.lap_gpu(mode + "attn.layer1_gpu", kernels_.commit_and_wait_gpu_ms(cmd));
    } else {
        kernels_.commit_and_wait(cmd);
    }

    // CPU final routing stage (ADR-0004) when the fused GPU router did not run.
    const auto* router_logits = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_);
    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_ids_);
    auto* ws = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_weights_);
    if (!can_fuse_router) {
        if (prof.enabled()) prof.start();
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            compute_router_topk_into(
                std::span<const float>(router_logits + static_cast<std::size_t>(t) * cfg_.n_experts,
                                       cfg_.n_experts),
                cfg_.top_k_experts, /*renormalize=*/true,
                ids + static_cast<std::size_t>(t) * cfg_.top_k_experts,
                ws + static_cast<std::size_t>(t) * cfg_.top_k_experts);
        }
        if (prof.enabled()) prof.lap(mode + "moe.router_topk");
    }
    if (prof.wants_dump("router") || prof.wants_dump("router_ids") ||
        prof.wants_dump("router_weights")) {
        for (std::uint32_t t = 0; t < n_tokens; ++t) {
            const std::size_t row = static_cast<std::size_t>(t);
            prof.dump_router(
                stage_tag(1, start_pos + t, layer),
                std::span<const float>(router_logits + row * cfg_.n_experts, cfg_.n_experts),
                std::span<const std::uint32_t>(ids + row * cfg_.top_k_experts,
                                              cfg_.top_k_experts),
                std::span<const float>(ws + row * cfg_.top_k_experts, cfg_.top_k_experts));
        }
    }

    // Decode-only Decoupled Renormalization pruning (#274/#355).
    std::uint32_t layer_k = cfg_.top_k_experts;
    if (n_tokens == 1u && moe_topk_.enabled()) {
        RouterTopK route;
        route.ids.assign(ids, ids + cfg_.top_k_experts);
        route.weights.assign(ws, ws + cfg_.top_k_experts);
        layer_k = apply_moe_topk_pruning(route, layer, n_trunk_, cfg_.top_k_experts,
                                         n_tokens, moe_topk_);
        for (std::uint32_t k = 0; k < layer_k; ++k) {
            ids[k] = route.ids[k];
            ws[k] = route.weights[k];
        }
    }

    // Resolve the routed experts now; the NVMe loads overlap with the second
    // command buffer's encode and are waited on only before the MoE dispatch.
    if (prof.enabled()) prof.start();
    const bool mode_a =
        !verify_no_admit_ && !verify_record_replay_ &&
        plan_adaptive_mode_a(n_tokens, cfg_.n_experts, cfg_.top_k_experts,
                             pool_->budget().staging_slots_per_side)
            .use_mode_a;
    const bool staging_soa =
        should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), n_tokens);
    prepare_experts(
        layer,
        std::span<const std::uint32_t>(ids,
                                       static_cast<std::size_t>(n_tokens) * layer_k),
        mode_a, staging_soa);
    if (prof.enabled()) prof.lap(mode + "moe.expert_prepare");

    // Second command buffer: shared expert + routed MoE -> HC update (FFN).
    // Mode-B async split-wave overlap runs for both small-M (n_tokens <= 8)
    // and medium Mode-B turns (n_tokens >= 9 below the adaptive Mode-A cutoff,
    // where prepare_experts leaves pending_io_event_ non-zero; #364).
    const bool can_join_ffn = (n_tokens <= 8);
    if (pending_io_event_ != 0u) {
        const TensorSlice shexp_projs[2] = {lv.shexp_gate, lv.shexp_up};
        const std::size_t shexp_y[2] = {off_shexp_gate_, off_shexp_up_};
        const std::uint32_t fwd_k =
            (n_tokens == 1u && layer_k > 0u && layer_k < cfg_.top_k_experts)
                ? layer_k
                : cfg_.top_k_experts;
        {
            const std::uint64_t io_ev = pending_io_event_;
            bool split_waves = false;
            {
                constexpr std::uint32_t kSkipExpert = 0xFFFFFFFFu;
                auto* host_bytes = static_cast<std::uint8_t*>(scratch_.contents());
                auto* w1_ids = reinterpret_cast<std::uint32_t*>(host_bytes + off_wave1_ids_);
                auto* w2_ids = reinterpret_cast<std::uint32_t*>(host_bytes + off_wave2_ids_);
                std::uint32_t n_cached = 0;
                std::uint32_t n_missed = 0;
                for (std::uint32_t t = 0; t < n_tokens; ++t) {
                    for (std::uint32_t k = 0; k < fwd_k; ++k) {
                        const std::size_t idx =
                            static_cast<std::size_t>(t) * cfg_.top_k_experts + k;
                        const std::size_t widx = static_cast<std::size_t>(t) * fwd_k + k;
                        const std::uint32_t eid = ids[idx];
                        const bool missed =
                            std::find(last_layer_misses_.begin(), last_layer_misses_.end(),
                                      eid) != last_layer_misses_.end();
                        if (missed) {
                            w1_ids[widx] = kSkipExpert;
                            w2_ids[widx] = eid;
                            ++n_missed;
                        } else {
                            w1_ids[widx] = eid;
                            w2_ids[widx] = kSkipExpert;
                            ++n_cached;
                        }
                    }
                }
                split_waves = (n_cached > 0u && n_missed > 0u);
            }

            void* cmd1 = kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd1);
            encode_linear_multi(kernels_, enc, shexp_projs, shexp_y, 2, sb, sb, off_x_ffn_,
                                n_tokens);
            kernels_.encode_barrier(enc);
            kernels_.encode_swiglu(enc, sb, off_shexp_gate_, sb, off_shexp_up_, sb, off_shexp_gate_,
                                   n_tokens * cfg_.shared_ff, /*io_is_f16=*/true);
            kernels_.encode_barrier(enc);
            encode_linear(kernels_, enc, lv.shexp_down, sb, off_shexp_gate_, sb, off_shared_out_,
                          n_tokens);
            kernels_.encode_barrier(enc);
            kernels_.encode_row_sigmoid_scale_mul(enc, sb, off_shared_out_, sb, off_shexp_scalar_,
                                                  sb, off_shared_out_, n_tokens, d,
                                                  /*io_is_f16=*/true);
            if (split_waves) {
                ++mode_b_split_wave_dispatches_;
                kernels_.encode_barrier(enc);
                moe_kernels_.encode_moe_forward(
                    enc, to_metal_quant(lv.ssm.expert_layout.gate_type),
                    to_metal_quant(lv.ssm.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                    pool_->expert_cache_buffer().native_buffer(), 0,
                    pool_->staging_ring_buffer().native_buffer(), ring_side_offset(0u),
                    scratch_.native_buffer(), lv.slot_table_offset, pool_->slot_stride_bytes(),
                    lv.ssm.expert_layout.gate_offset, lv.ssm.expert_layout.up_offset,
                    lv.ssm.expert_layout.down_offset, nullptr, 0, sb, off_x_ffn_, sb,
                    off_wave1_ids_, sb, off_topk_weights_,
                    sb, off_moe_out_, sb, off_moe_scratch_, n_tokens, cfg_.n_experts,
                    fwd_k, d, cfg_.expert_ff, /*x_is_f16=*/true,
                    /*out_is_f16=*/false, /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0,
                    /*force_prefill=*/false, pool_->soa_repack_enabled(), /*skip_reduce=*/true);
            }
            kernels_.end_compute_encoder(enc);
            const std::uint64_t w1_ev = wave_sync_event_.next_value();
            wave_sync_event_.encode_signal(cmd1, w1_ev);
            kernels_.commit_async(cmd1);
            defer_command(cmd1, mode + "attn.wave1_gpu");

            void* cmd2 = kernels_.new_command_buffer();
            shared_event_.encode_wait(cmd2, io_ev);
            wave_sync_event_.encode_wait(cmd2, w1_ev);
            enc = kernels_.begin_concurrent_compute_encoder(cmd2);
            if (split_waves) {
                moe_kernels_.encode_moe_forward(
                    enc, to_metal_quant(lv.ssm.expert_layout.gate_type),
                    to_metal_quant(lv.ssm.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                    pool_->expert_cache_buffer().native_buffer(), 0,
                    pool_->staging_ring_buffer().native_buffer(), ring_side_offset(0u),
                    scratch_.native_buffer(), lv.slot_table_offset, pool_->slot_stride_bytes(),
                    lv.ssm.expert_layout.gate_offset, lv.ssm.expert_layout.up_offset,
                    lv.ssm.expert_layout.down_offset, nullptr, 0, sb, off_x_ffn_, sb,
                    off_wave2_ids_, sb, off_topk_weights_,
                    sb, off_moe_miss_out_, sb, off_moe_scratch_, n_tokens, cfg_.n_experts,
                    fwd_k, d, cfg_.expert_ff,
                    /*x_is_f16=*/true, /*out_is_f16=*/false, /*topk_slots_buf=*/nullptr,
                    /*topk_slots_offset=*/0, /*force_prefill=*/false, pool_->soa_repack_enabled(),
                    /*skip_reduce=*/false, /*reduce_ids_buf=*/sb,
                    /*reduce_ids_offset=*/off_topk_ids_);
                kernels_.encode_barrier(enc);
                kernels_.encode_residual_add(enc, sb, off_shared_out_, sb, off_moe_miss_out_, sb,
                                             off_moe_out_, n_tokens * d, 1.0f, /*io_is_f16=*/true,
                                             /*b_is_f32=*/true);
                kernels_.encode_barrier(enc);
            } else {
                moe_kernels_.encode_moe_forward(
                    enc, to_metal_quant(lv.ssm.expert_layout.gate_type),
                    to_metal_quant(lv.ssm.expert_layout.down_type), metal::MoEActivation::SwiGLU,
                    pool_->expert_cache_buffer().native_buffer(), 0,
                    pool_->staging_ring_buffer().native_buffer(), ring_side_offset(0u),
                    scratch_.native_buffer(), lv.slot_table_offset, pool_->slot_stride_bytes(),
                    lv.ssm.expert_layout.gate_offset, lv.ssm.expert_layout.up_offset,
                    lv.ssm.expert_layout.down_offset, nullptr, 0, sb, off_x_ffn_, sb,
                    off_topk_ids_, sb, off_topk_weights_, sb, off_moe_miss_out_, sb, off_moe_scratch_,
                    n_tokens, cfg_.n_experts, fwd_k, d, cfg_.expert_ff, /*x_is_f16=*/true,
                    /*out_is_f16=*/false, /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0,
                    /*force_prefill=*/false, pool_->soa_repack_enabled());
                kernels_.encode_barrier(enc);
                kernels_.encode_residual_add(enc, sb, off_shared_out_, sb, off_moe_miss_out_, sb,
                                             off_moe_out_, n_tokens * d, 1.0f, /*io_is_f16=*/true,
                                             /*b_is_f32=*/true);
                kernels_.encode_barrier(enc);
            }
            if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
                hyper_connection_.update_from_mix(
                    enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, 0, off_moe_out_, n_tokens);
            } else {
                hyper_connection_.update_batch(
                    enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, n_tokens, 0, off_moe_out_);
            }
            if (prof.enabled()) prof.lap(mode + "ffn.hc_update_encode");
            if (can_join_ffn) {
                if (joined_cmd_ != nullptr) reap_deferred();
                joined_cmd_ = cmd2;
                joined_enc_ = enc;
            } else {
                kernels_.end_compute_encoder(enc);
                if (prof.enabled()) {
                    prof.lap_gpu(mode + "attn.wave2_gpu", kernels_.commit_and_wait_gpu_ms(cmd2));
                } else {
                    kernels_.commit_and_wait(cmd2);
                }
            }
            return;
        }
    }

    if (can_join_ffn) {
        // All-hit Phase 2: leave cmd and enc open so layer l+1 appends its Phase 1 directly.
        cmd = kernels_.new_command_buffer();
        enc = kernels_.begin_concurrent_compute_encoder(cmd);
        run_moe_experts(layer, n_tokens, off_x_ffn_, lv.slot_table_offset, enc, layer_k);
        kernels_.encode_barrier(enc);
        if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
            hyper_connection_.update_from_mix(
                enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, 0, off_moe_out_, n_tokens);
        } else {
            hyper_connection_.update_batch(
                enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, n_tokens, 0, off_moe_out_);
        }
        if (prof.enabled()) prof.lap(mode + "ffn.hc_update_encode");
        if (joined_cmd_ != nullptr) reap_deferred();
        joined_cmd_ = cmd;
        joined_enc_ = enc;
        return;
    }

    cmd = kernels_.new_command_buffer();
    // Prefill MoE uses dispatchThreadgroupsWithIndirectBuffer; use a serial
    // compute encoder so Metal orders indirect-arg writes before dispatch (#370).
    enc = n_tokens > 8u ? kernels_.begin_compute_encoder(cmd)
                        : kernels_.begin_concurrent_compute_encoder(cmd);

    run_moe_experts(layer, n_tokens, off_x_ffn_, lv.slot_table_offset, enc, layer_k);
    kernels_.encode_barrier(enc);

    if (n_tokens <= metal::HyperConnection::kMaxBatchTile) {
        hyper_connection_.update_from_mix(
            enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, 0, off_moe_out_, n_tokens);
    } else {
        hyper_connection_.update_batch(
            enc, hcfg, lv.hc_ffn, streams_.native_buffer(), sb, n_tokens, 0, off_moe_out_);
    }
    if (prof.enabled()) prof.lap(mode + "ffn.hc_update_encode");
    kernels_.end_compute_encoder(enc);
    if (prof.enabled()) {
        prof.lap_gpu(mode + "attn.layer2_gpu", kernels_.commit_and_wait_gpu_ms(cmd));
    } else {
        kernels_.commit_and_wait(cmd);
    }
}

void Qwen4ExpMetalRunner::run_chunk(std::span<const std::int32_t> chunk,
                                    std::uint32_t start_pos,
                                    Qwen4ExpMetalState& state) {
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t T = static_cast<std::uint32_t>(chunk.size());
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    StageProfiler& prof = StageProfiler::instance();
    chunk_had_miss_ = false;
    // Adaptive Mode-A policy (#360): cross-layer prefetch activates once the
    // expected distinct routed experts reach the shared policy density.
    // Speculative verify stays on Mode-B to preserve draft/anchor isolation.
    const auto mode_a_plan = plan_adaptive_mode_a(
        T, cfg_.n_experts, cfg_.top_k_experts, pool_->budget().staging_slots_per_side);
    const bool mode_a = !verify_no_admit_ && !verify_record_replay_ && mode_a_plan.use_mode_a;
    // Always reap any deferred FFN command buffer before the CPU overwrites
    // `streams_` with this chunk's embeddings (no-op when already reaped).
    reap_deferred();
    // Ensure elastic staging slots are borrowed before any Mode-A prefetch or
    // staging-ring write (even when run_chunk is called directly outside
    // eval_logits_f32, e.g. via verify_batch / decode_step).
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(),
            mode_a ? mode_a_plan.staging_slots_per_side
                   : std::min({T * cfg_.top_k_experts, cfg_.n_experts,
                               pool_->budget().staging_slots_per_side}),
            /*double_buffered=*/mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    // If this call owns elastic_staging_, drain joined/deferred GPU work and
    // async expert I/O BEFORE elastic_reset releases the staging slots. Also
    // drain on exception unwinding so Wave 1/Wave 2 events and pending I/O
    // batches never leak or deadlock on abort/error (#364).
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        int uncaught;
        ~JoinedDrain() {
            if (own || std::uncaught_exceptions() > uncaught) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
                try {
                    self->wait_experts();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic, std::uncaught_exceptions()};
    if (mode_a) {
        const bool staging_soa =
            should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), T);
        start_prefetch(0, 0, staging_soa);
    }
    // If the chunk unwinds with a prefetch in flight, finish its writes before
    // the ring can be reused.
    struct PrefetchDrain {
        Qwen4ExpMetalRunner* self;
        ~PrefetchDrain() { self->drain_prefetch(); }
    } prefetch_drain{this};

    auto* host = static_cast<std::uint8_t*>(scratch_.contents());
    auto* ids = reinterpret_cast<std::uint32_t*>(host + off_token_ids_);
    auto* stream_bits = static_cast<std::uint16_t*>(streams_.contents());

    // Full sequence up to the end of this chunk, for the PLE n-gram window.
    std::vector<std::int32_t> seq = state.tokens;
    seq.insert(seq.end(), chunk.begin(), chunk.end());

    // Launch PLE row gather (once per chunk; the table is read from storage).
    // When async gathering is enabled (#354), NVMe preads run on the dedicated
    // background worker while token embeddings are loaded and earlier trunk
    // layers execute on Metal; we synchronize immediately before the first PLE
    // sublayer consumes the staging rows.
    const std::uint32_t ple_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    const std::uint32_t ple_dim = ple_heads * cfg_.ple_embd_per_layer;
    const std::uint64_t ple_table_rows = weights_.ple_table().table_rows;
    bool ple_gather_pending = false;
    struct PleGatherGuard {
        Qwen4ExpMetalRunner* self;
        bool* pending;
        ~PleGatherGuard() {
            if (*pending) {
                self->drain_async_ple_gather();
                *pending = false;
            }
        }
    } ple_gather_guard{this, &ple_gather_pending};
    if (ple_dim > 0 && ple_table_rows > 0) {
        if (async_ple_gather_) {
            start_async_ple_gather(seq, start_pos, T);
            ple_gather_pending = true;
        } else {
            if (prof.enabled()) prof.start();
            gather_ple_embeddings(seq, start_pos, T);
            if (prof.enabled()) prof.lap(stage_name(T, "ple_gather"));
        }
    }

    // Token embedding replicated into every Hyper-Connection stream (F16).
    if (prof.enabled()) prof.start();
    std::vector<float> emb_row(d);
    for (std::uint32_t t = 0; t < T; ++t) {
        ids[t] = static_cast<std::uint32_t>(seq[start_pos + t]);
        read_token_embd_row(seq[start_pos + t], emb_row.data());
        for (std::uint32_t s = 0; s < hc; ++s) {
            for (std::uint32_t i = 0; i < d; ++i) {
                stream_bits[static_cast<std::size_t>(t) * H + s * d + i] =
                    f32_to_f16_bits(emb_row[i]);
            }
        }
    }
    if (prof.enabled()) prof.lap(stage_name(T, "embed"));

    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (layers_[l].has_ple) {
            if (joined_cmd_ != nullptr) {
                void* in_flight = joined_cmd_;
                void* in_enc = joined_enc_;
                joined_cmd_ = nullptr;
                joined_enc_ = nullptr;
                if (in_enc != nullptr) {
                    kernels_.end_compute_encoder(in_enc);
                }
                kernels_.commit_async(in_flight);
                if (ple_gather_pending) {
                    if (prof.enabled()) prof.start();
                    wait_async_ple_gather(true);
                    if (prof.enabled()) prof.lap(stage_name(T, "ple_gather_wait"));
                    ple_gather_pending = false;
                }
                if (prof.enabled()) {
                    prof.lap_gpu("decode.joined_ple_flush",
                                 kernels_.wait_completed_gpu_ms(in_flight));
                } else {
                    kernels_.wait_completed(in_flight);
                }
            } else if (ple_gather_pending) {
                if (prof.enabled()) prof.start();
                wait_async_ple_gather(true);
                if (prof.enabled()) prof.lap(stage_name(T, "ple_gather_wait"));
                ple_gather_pending = false;
            }
            run_ple_sublayer(l, T, state.ple_conv[l]);
        }

        if (layers_[l].is_full_attention) {
            run_full_attention_layer(l, T, start_pos, state);
        } else {
            run_ssm_layer(l, T, start_pos, state);
        }
        if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
            capture_hidden_tap(l, T);
        }
        // Per-layer hidden dump for parity localization: the Hyper-Connection
        // residual streams after layer `l`, as [tokens, hc*d_model] F16. The
        // layer's command buffers have completed here, so the read is
        // consistent. Off unless M1INFER_STAGE_DUMP includes "hidden".
        if (prof.wants_dump("hidden")) {
            // The dump reads the streams on the host, so a deferred FFN buffer
            // must have completed first.
            reap_deferred();
            prof.dump("hidden", stage_tag(T, start_pos, l), streams_.contents(),
                      static_cast<std::size_t>(T) * H, /*src_is_f16=*/true);
        }
    }
    if (ple_gather_pending) {
        ple_gather_pending = false;
        wait_async_ple_gather(true);
    }
}

std::vector<float> Qwen4ExpMetalRunner::eval_logits_f32(
    std::span<const std::int32_t> tokens, Qwen4ExpMetalState& state, std::uint32_t start_pos) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument("Qwen4ExpMetalRunner::eval_logits_f32: empty tokens");
    }
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_f32: start_pos " + std::to_string(start_pos) +
            " does not match the state's " + std::to_string(state.prefix.current_seq_len) +
            " tokens");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_f32: tokens exceed the state capacity");
    }

    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const std::uint32_t max_chunk = std::min(max_chunk_tokens_, T);
        const auto mode_a_plan = plan_adaptive_mode_a(
            max_chunk, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(), mode_a_plan.staging_slots_per_side,
            /*double_buffered=*/mode_a_plan.use_mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    // If this call owns elastic_staging_, drain joined/deferred GPU work and
    // async expert I/O BEFORE elastic_reset releases the staging slots. Also
    // drain on exception unwinding so Wave 1/Wave 2 events and pending I/O
    // batches never leak or deadlock on abort/error (#364).
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        int uncaught;
        ~JoinedDrain() {
            if (own || std::uncaught_exceptions() > uncaught) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
                try {
                    self->wait_experts();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic, std::uncaught_exceptions()};

    std::uint32_t offset = 0;
    std::uint32_t last_chunk = 0;
    while (offset < T) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, T - offset);
        const auto span = tokens.subspan(offset, chunk);
        bool provably_warm = false;
        const bool try_deferred = can_use_deferred_miss(chunk, &provably_warm);
        if (try_deferred &&
            run_chunk_deferred_miss(span, start_pos + offset, state, provably_warm)) {
            // Chained all-hit pass completed without per-layer host round trips.
        } else {
            run_chunk(span, start_pos + offset, state);
            if (chunk <= kMaxDeferredM) {
                if (!chunk_had_miss_) {
                    ++miss_free_streak_;
                } else {
                    miss_free_streak_ = 0u;
                }
            }
        }
        state.tokens.insert(state.tokens.end(), tokens.begin() + offset,
                            tokens.begin() + offset + chunk);
        offset += chunk;
        last_chunk = chunk;
    }
    state.prefix.current_seq_len = start_pos + T;
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(last_chunk, hidden_tap_->max_tokens()));
    }

    std::vector<float> logits;
    run_output_head(last_chunk - 1u, logits);

    // Keep the tip token's streams so a Prefix Checkpoint can carry them and a
    // 100% hit can run the LM head without re-evaluating.
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    const auto* row = static_cast<const std::uint16_t*>(streams_.contents()) +
                      static_cast<std::size_t>(last_chunk - 1u) * H;
    state.last_streams.resize(H);
    for (std::size_t i = 0; i < H; ++i) state.last_streams[i] = f16_bits_to_f32(row[i]);
    return logits;
}

std::vector<metal::TopKCandidate> Qwen4ExpMetalRunner::eval_topk_f32(
    std::span<const std::int32_t> tokens, Qwen4ExpMetalState& state,
    std::uint32_t start_pos, std::uint32_t top_k) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument("Qwen4ExpMetalRunner::eval_topk_f32: empty tokens");
    }
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_f32: start_pos mismatch");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_f32: tokens exceed the state capacity");
    }

    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const std::uint32_t max_chunk = std::min(max_chunk_tokens_, T);
        const auto mode_a_plan = plan_adaptive_mode_a(
            max_chunk, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(), mode_a_plan.staging_slots_per_side,
            /*double_buffered=*/mode_a_plan.use_mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        ~JoinedDrain() {
            if (own) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic};

    std::uint32_t offset = 0;
    std::uint32_t last_chunk = 0;
    while (offset < T) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, T - offset);
        const auto span = tokens.subspan(offset, chunk);
        bool provably_warm = false;
        const bool try_deferred = can_use_deferred_miss(chunk, &provably_warm);
        if (try_deferred &&
            run_chunk_deferred_miss(span, start_pos + offset, state, provably_warm)) {
            // Chained all-hit pass completed without per-layer host round trips.
        } else {
            run_chunk(span, start_pos + offset, state);
            if (chunk <= kMaxDeferredM) {
                if (!chunk_had_miss_) {
                    ++miss_free_streak_;
                } else {
                    miss_free_streak_ = 0u;
                }
            }
        }
        state.tokens.insert(state.tokens.end(), tokens.begin() + offset,
                            tokens.begin() + offset + chunk);
        offset += chunk;
        last_chunk = chunk;
    }
    state.prefix.current_seq_len = start_pos + T;
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(last_chunk, hidden_tap_->max_tokens()));
    }

    auto cands = run_output_head_topk(last_chunk - 1u, top_k);

    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    const auto* row = static_cast<const std::uint16_t*>(streams_.contents()) +
                      static_cast<std::size_t>(last_chunk - 1u) * H;
    state.last_streams.resize(H);
    for (std::size_t i = 0; i < H; ++i) state.last_streams[i] = f16_bits_to_f32(row[i]);
    return cands;
}

std::vector<float> Qwen4ExpMetalRunner::eval_logits_and_streams_f32(
    std::span<const std::int32_t> tokens, Qwen4ExpMetalState& state, std::uint32_t start_pos,
    std::vector<float>& out_token_streams) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_f32: empty tokens");
    }
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_f32: start_pos " +
            std::to_string(start_pos) + " does not match the state's " +
            std::to_string(state.prefix.current_seq_len) + " tokens");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_f32: tokens exceed the state capacity");
    }

    const std::size_t H = static_cast<std::size_t>(cfg_.hyper_connection_count) * cfg_.d_model;
    out_token_streams.resize(static_cast<std::size_t>(T) * H);

    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const std::uint32_t max_chunk = std::min(max_chunk_tokens_, T);
        const auto mode_a_plan = plan_adaptive_mode_a(
            max_chunk, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(), mode_a_plan.staging_slots_per_side,
            /*double_buffered=*/mode_a_plan.use_mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    // If this call owns elastic_staging_, drain joined/deferred GPU work and
    // async expert I/O BEFORE elastic_reset releases the staging slots. Also
    // drain on exception unwinding so Wave 1/Wave 2 events and pending I/O
    // batches never leak or deadlock on abort/error (#364).
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        int uncaught;
        ~JoinedDrain() {
            if (own || std::uncaught_exceptions() > uncaught) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
                try {
                    self->wait_experts();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic, std::uncaught_exceptions()};

    std::uint32_t offset = 0;
    std::uint32_t last_chunk = 0;
    while (offset < T) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, T - offset);
        run_chunk(tokens.subspan(offset, chunk), start_pos + offset, state);
        reap_deferred();
        const auto* src = static_cast<const std::uint16_t*>(streams_.contents());
        float* dst = out_token_streams.data() + static_cast<std::size_t>(offset) * H;
        const std::size_t count = static_cast<std::size_t>(chunk) * H;
        for (std::size_t i = 0; i < count; ++i) dst[i] = f16_bits_to_f32(src[i]);
        state.tokens.insert(state.tokens.end(), tokens.begin() + offset,
                            tokens.begin() + offset + chunk);
        offset += chunk;
        last_chunk = chunk;
    }
    state.prefix.current_seq_len = start_pos + T;
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(last_chunk, hidden_tap_->max_tokens()));
    }

    std::vector<float> logits;
    run_output_head(last_chunk - 1u, logits);

    state.last_streams.assign(
        out_token_streams.end() - static_cast<std::ptrdiff_t>(H),
        out_token_streams.end());
    return logits;
}

void Qwen4ExpMetalRunner::run_output_head(std::uint32_t token_row,
                                          std::vector<float>& logits) {
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    {
        void* cmd = nullptr;
        void* enc = nullptr;
        if (joined_cmd_ != nullptr && joined_enc_ != nullptr) {
            cmd = joined_cmd_;
            enc = joined_enc_;
            joined_cmd_ = nullptr;
            joined_enc_ = nullptr;
            kernels_.encode_barrier(enc);
        } else {
            cmd = joined_cmd_ != nullptr ? std::exchange(joined_cmd_, nullptr)
                                         : kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd);
        }
        hyper_connection_.mix_batch(enc, hcfg, output_hc_, streams_.native_buffer(), sb,
                                    1u, static_cast<std::size_t>(token_row) * H * f16, off_head_);
        kernels_.encode_barrier(enc);
        encode_linear(kernels_, enc, output_weight_, sb, off_head_, sb, off_logits_, 1,
                      /*x_is_f16=*/true, /*y_is_f16=*/false);
        kernels_.end_compute_encoder(enc);
        commit_wait_profiled(kernels_, cmd, prof, "output_head.lm_head");
    }
    reap_deferred();
    const auto* ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
    logits.assign(ptr, ptr + cfg_.vocab_size);
}

std::vector<metal::TopKCandidate> Qwen4ExpMetalRunner::run_output_head_topk(
    std::uint32_t token_row, std::uint32_t top_k) {
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    void* sb = scratch_.native_buffer();
    StageProfiler& prof = StageProfiler::instance();

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    {
        void* cmd = nullptr;
        void* enc = nullptr;
        if (joined_cmd_ != nullptr && joined_enc_ != nullptr) {
            cmd = joined_cmd_;
            enc = joined_enc_;
            joined_cmd_ = nullptr;
            joined_enc_ = nullptr;
            kernels_.encode_barrier(enc);
        } else {
            cmd = joined_cmd_ != nullptr ? std::exchange(joined_cmd_, nullptr)
                                         : kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd);
        }
        hyper_connection_.mix_batch(enc, hcfg, output_hc_, streams_.native_buffer(), sb,
                                    1u, static_cast<std::size_t>(token_row) * H * f16, off_head_);
        kernels_.encode_barrier(enc);
        encode_linear(kernels_, enc, output_weight_, sb, off_head_, sb, off_logits_, 1,
                      /*x_is_f16=*/true, /*y_is_f16=*/false);
        kernels_.encode_barrier(enc);
        kernels_.encode_topk(enc, sb, off_logits_, sb, off_topk_out_, sb, off_topk_scratch_,
                             cfg_.vocab_size, k, /*logits_are_f16=*/false);
        kernels_.end_compute_encoder(enc);
        commit_wait_profiled(kernels_, cmd, prof, "output_head.lm_head");
    }
    reap_deferred();
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_);
    return std::vector<metal::TopKCandidate>(ptr, ptr + k);
}

void Qwen4ExpMetalRunner::run_output_head_batch(std::uint32_t n_rows,
                                                std::vector<float>& out_logits) {
    if (n_rows == 0) {
        out_logits.clear();
        return;
    }
    if (n_rows == 1) {
        run_output_head(0, out_logits);
        return;
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::uint32_t vocab = cfg_.vocab_size;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    StageProfiler& prof = StageProfiler::instance();

    if (spec_logits_rows_ < n_rows) {
        spec_head_buf_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_rows) * d * f16);
        spec_logits_buf_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_rows) * vocab * sizeof(float));
        spec_logits_rows_ = n_rows;
    }

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    // Fuse HC mix and LM head projection into one command buffer with a single
    // encoder barrier to eliminate a synchronous CPU<->GPU round trip per verify step.
    {
        void* cmd = nullptr;
        void* enc = nullptr;
        if (joined_cmd_ != nullptr && joined_enc_ != nullptr) {
            cmd = joined_cmd_;
            enc = joined_enc_;
            joined_cmd_ = nullptr;
            joined_enc_ = nullptr;
            kernels_.encode_barrier(enc);
        } else {
            cmd = joined_cmd_ != nullptr ? std::exchange(joined_cmd_, nullptr)
                                         : kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd);
        }
        hyper_connection_.mix_batch(enc, hcfg, output_hc_, streams_.native_buffer(),
                                    spec_head_buf_.native_buffer(), n_rows, 0, 0);
        kernels_.encode_barrier(enc);
        encode_linear(kernels_, enc, output_weight_,
                      spec_head_buf_.native_buffer(), 0,
                      spec_logits_buf_.native_buffer(), 0,
                      n_rows, /*x_is_f16=*/true, /*y_is_f16=*/false);
        kernels_.end_compute_encoder(enc);
        commit_wait_profiled(kernels_, cmd, prof, "output_head.batch_gpu");
    }
    reap_deferred();
    const auto* ptr = static_cast<const float*>(spec_logits_buf_.contents());
    out_logits.assign(ptr, ptr + static_cast<std::size_t>(n_rows) * vocab);
}

std::vector<metal::TopKCandidate> Qwen4ExpMetalRunner::run_output_head_batch_topk(
    std::uint32_t n_rows, std::uint32_t top_k) {
    if (n_rows == 0) {
        return {};
    }
    const std::uint32_t vocab = cfg_.vocab_size;
    const std::uint32_t eff_k = std::max<std::uint32_t>(1u, std::min(top_k, std::min(vocab, 256u)));
    if (n_rows == 1) {
        return run_output_head_topk(0, eff_k);
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    constexpr std::size_t f16 = sizeof(std::uint16_t);
    StageProfiler& prof = StageProfiler::instance();

    const std::size_t need_topk_bytes =
        static_cast<std::size_t>(n_rows) * eff_k * sizeof(metal::TopKCandidate);
    if (spec_logits_rows_ < n_rows) {
        spec_head_buf_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_rows) * d * f16);
        spec_logits_buf_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_rows) * vocab * sizeof(float));
        spec_logits_rows_ = n_rows;
    }
    if (!spec_topk_buf_.valid() || spec_topk_buf_.size() < need_topk_bytes) {
        spec_topk_buf_ = metal::ZeroCopyBuffer(std::max<std::size_t>(256u, need_topk_bytes));
    }

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;
    void* sb = scratch_.native_buffer();

    {
        void* cmd = nullptr;
        void* enc = nullptr;
        if (joined_cmd_ != nullptr && joined_enc_ != nullptr) {
            cmd = joined_cmd_;
            enc = joined_enc_;
            joined_cmd_ = nullptr;
            joined_enc_ = nullptr;
            kernels_.encode_barrier(enc);
        } else {
            cmd = joined_cmd_ != nullptr ? std::exchange(joined_cmd_, nullptr)
                                         : kernels_.new_command_buffer();
            enc = kernels_.begin_concurrent_compute_encoder(cmd);
        }
        hyper_connection_.mix_batch(enc, hcfg, output_hc_, streams_.native_buffer(),
                                    spec_head_buf_.native_buffer(), n_rows, 0, 0);
        kernels_.encode_barrier(enc);
        encode_linear(kernels_, enc, output_weight_,
                      spec_head_buf_.native_buffer(), 0,
                      spec_logits_buf_.native_buffer(), 0,
                      n_rows, /*x_is_f16=*/true, /*y_is_f16=*/false);
        kernels_.encode_barrier(enc);
        for (std::uint32_t r = 0; r < n_rows; ++r) {
            const std::size_t row_logits_off = static_cast<std::size_t>(r) * vocab * sizeof(float);
            const std::size_t row_topk_off =
                static_cast<std::size_t>(r) * eff_k * sizeof(metal::TopKCandidate);
            kernels_.encode_topk(enc, spec_logits_buf_.native_buffer(), row_logits_off,
                                 spec_topk_buf_.native_buffer(), row_topk_off,
                                 sb, off_topk_scratch_, vocab, eff_k, /*logits_are_f16=*/false);
            if (r + 1u < n_rows) {
                kernels_.encode_barrier(enc);
            }
        }
        kernels_.end_compute_encoder(enc);
        commit_wait_profiled(kernels_, cmd, prof, "output_head.batch_gpu");
    }
    reap_deferred();
    const auto* cands = static_cast<const metal::TopKCandidate*>(spec_topk_buf_.contents());
    return std::vector<metal::TopKCandidate>(
        cands, cands + static_cast<std::size_t>(n_rows) * eff_k);
}

std::vector<std::int32_t> Qwen4ExpMetalRunner::run_output_head_batch_greedy(std::uint32_t n_rows) {
    const auto top = run_output_head_batch_topk(n_rows, 1u);
    std::vector<std::int32_t> out(top.size());
    for (std::size_t r = 0; r < top.size(); ++r) {
        out[r] = static_cast<std::int32_t>(top[r].token_id);
    }
    return out;
}

void Qwen4ExpMetalRunner::capture_hidden_tap(std::uint32_t layer_idx, std::uint32_t n_tokens) {
    if (hidden_tap_ == nullptr || !hidden_tap_->configured()) {
        return;
    }
    const std::int32_t tap_idx = hidden_tap_->tap_index(layer_idx);
    if (tap_idx < 0) {
        return;
    }
    const std::uint32_t keep = std::min(n_tokens, hidden_tap_->max_tokens());
    if (keep == 0u) {
        return;
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    const std::uint32_t src_row = n_tokens - keep;
    const std::size_t src_off = static_cast<std::size_t>(src_row) * H * sizeof(std::uint16_t);
    const std::size_t dst_off = hidden_tap_->tap_byte_offset(static_cast<std::uint32_t>(tap_idx));

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    if (joined_cmd_ != nullptr && joined_enc_ != nullptr) {
        kernels_.encode_barrier(joined_enc_);
        hyper_connection_.mix_batch(joined_enc_, hcfg, output_hc_, streams_.native_buffer(),
                                    hidden_tap_->mtl_buffer(), keep, src_off, dst_off);
        return;
    }

    void* cmd = kernels_.new_command_buffer();
    hyper_connection_.mix_batch(cmd, hcfg, output_hc_, streams_.native_buffer(),
                                hidden_tap_->mtl_buffer(), keep, src_off, dst_off);
    kernels_.commit_and_wait(cmd);
    reap_deferred();
}

void Qwen4ExpMetalRunner::eval_logits_and_streams_batch_f32(
    std::span<const std::int32_t> tokens,
    Qwen4ExpMetalState& state,
    std::uint32_t start_pos,
    std::vector<float>& out_token_streams,
    std::vector<float>& out_logits,
    bool no_admit,
    bool record_replay) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_batch_f32: empty tokens");
    }
    if (T > max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_batch_f32: batch exceeds max_chunk_tokens");
    }
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_batch_f32: start_pos mismatch");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_logits_and_streams_batch_f32: exceeds state capacity");
    }

    const bool prev_no_admit = std::exchange(verify_no_admit_, no_admit);
    const bool prev_record_replay = std::exchange(verify_record_replay_, record_replay);
    struct VerifyFlagGuard {
        bool& no_admit_flag;
        bool prev_na;
        bool& record_flag;
        bool prev_rr;
        ~VerifyFlagGuard() {
            no_admit_flag = prev_na;
            record_flag = prev_rr;
        }
    } flag_guard{verify_no_admit_, prev_no_admit, verify_record_replay_, prev_record_replay};

    if (record_replay) {
        const std::uint32_t max_verify = std::max<std::uint32_t>(4u, T);
        const std::uint32_t ple_hist =
            (cfg_.ple_conv_kernel > 0 ? (cfg_.ple_conv_kernel - 1u) : 0u) * cfg_.ple_ngram_size;
        replay_rollback_.ensure_for_state(state.prefix, max_verify, state.ple_conv, ple_hist);
        replay_rollback_.begin_verify(state.prefix, T, state.ple_conv);
        verify_routed_tokens_ = T;
        verify_routed_ids_.resize(n_trunk_);
        for (auto& v : verify_routed_ids_) v.clear();
    } else {
        verify_routed_tokens_ = 0;
    }

    const std::size_t H = static_cast<std::size_t>(cfg_.hyper_connection_count) * cfg_.d_model;
    out_token_streams.resize(static_cast<std::size_t>(T) * H);

    bool provably_warm = false;
    const bool try_deferred = can_use_deferred_miss(T, &provably_warm);
    if (try_deferred &&
        run_chunk_deferred_miss(tokens, start_pos, state, provably_warm)) {
        // Chained all-hit small-M verify completed with Replay Undo Log recorded.
    } else {
        run_chunk(tokens, start_pos, state);
        reap_deferred();
        if (T <= kMaxDeferredM) {
            if (!chunk_had_miss_) {
                ++miss_free_streak_;
            } else {
                miss_free_streak_ = 0u;
            }
        }
    }

    const auto* src = static_cast<const std::uint16_t*>(streams_.contents());
    const std::size_t count = static_cast<std::size_t>(T) * H;
    for (std::size_t i = 0; i < count; ++i) {
        out_token_streams[i] = f16_bits_to_f32(src[i]);
    }
    state.tokens.insert(state.tokens.end(), tokens.begin(), tokens.end());
    state.prefix.current_seq_len = start_pos + T;
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(T, hidden_tap_->max_tokens()));
    }

    run_output_head_batch(T, out_logits);

    state.last_streams.assign(
        out_token_streams.end() - static_cast<std::ptrdiff_t>(H),
        out_token_streams.end());
}

std::vector<metal::TopKCandidate> Qwen4ExpMetalRunner::eval_topk_verify_batch(
    std::span<const std::int32_t> tokens,
    Qwen4ExpMetalState& state,
    std::uint32_t start_pos,
    std::uint32_t top_k,
    std::vector<float>& out_token_streams,
    bool no_admit,
    bool record_replay) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_verify_batch: empty tokens");
    }
    if (T > max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_verify_batch: batch exceeds max_chunk_tokens");
    }
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_verify_batch: start_pos mismatch");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_topk_verify_batch: exceeds state capacity");
    }

    const bool prev_no_admit = std::exchange(verify_no_admit_, no_admit);
    const bool prev_record_replay = std::exchange(verify_record_replay_, record_replay);
    struct VerifyFlagGuard {
        bool& no_admit_flag;
        bool prev_na;
        bool& record_flag;
        bool prev_rr;
        ~VerifyFlagGuard() {
            no_admit_flag = prev_na;
            record_flag = prev_rr;
        }
    } flag_guard{verify_no_admit_, prev_no_admit, verify_record_replay_, prev_record_replay};

    if (record_replay) {
        const std::uint32_t max_verify = std::max<std::uint32_t>(4u, T);
        const std::uint32_t ple_hist =
            (cfg_.ple_conv_kernel > 0 ? (cfg_.ple_conv_kernel - 1u) : 0u) * cfg_.ple_ngram_size;
        replay_rollback_.ensure_for_state(state.prefix, max_verify, state.ple_conv, ple_hist);
        replay_rollback_.begin_verify(state.prefix, T, state.ple_conv);
        verify_routed_tokens_ = T;
        verify_routed_ids_.resize(n_trunk_);
        for (auto& v : verify_routed_ids_) v.clear();
    } else {
        verify_routed_tokens_ = 0;
    }

    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const auto mode_a_plan = plan_adaptive_mode_a(
            T, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        const bool elastic_mode_a =
            !verify_no_admit_ && !verify_record_replay_ && mode_a_plan.use_mode_a;
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(),
            elastic_mode_a ? mode_a_plan.staging_slots_per_side
                           : std::min({T * cfg_.top_k_experts, cfg_.n_experts,
                                       pool_->budget().staging_slots_per_side}),
            /*double_buffered=*/elastic_mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        ~JoinedDrain() {
            if (own) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic};

    bool provably_warm = false;
    const bool try_deferred = can_use_deferred_miss(T, &provably_warm);
    if (try_deferred &&
        run_chunk_deferred_miss(tokens, start_pos, state, provably_warm)) {
        // Chained all-hit small-M verify completed with Replay Undo Log recorded.
    } else {
        run_chunk(tokens, start_pos, state);
        if (T <= kMaxDeferredM) {
            if (!chunk_had_miss_) {
                ++miss_free_streak_;
            } else {
                miss_free_streak_ = 0u;
            }
        }
    }

    // Fuse LM head + per-row GPU top-k directly into joined_cmd_/joined_enc_
    // (one wait covers the tail layer + LM head + top-k, no 5 MiB logits copy).
    auto topk = run_output_head_batch_topk(T, top_k);

    const std::size_t H = static_cast<std::size_t>(cfg_.hyper_connection_count) * cfg_.d_model;
    out_token_streams.resize(static_cast<std::size_t>(T) * H);
    const auto* src = static_cast<const std::uint16_t*>(streams_.contents());
    const std::size_t count = static_cast<std::size_t>(T) * H;
    for (std::size_t i = 0; i < count; ++i) {
        out_token_streams[i] = f16_bits_to_f32(src[i]);
    }
    state.tokens.insert(state.tokens.end(), tokens.begin(), tokens.end());
    state.prefix.current_seq_len = start_pos + T;
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(T, hidden_tap_->max_tokens()));
    }
    state.last_streams.assign(
        out_token_streams.end() - static_cast<std::ptrdiff_t>(H),
        out_token_streams.end());
    return topk;
}

std::vector<std::int32_t> Qwen4ExpMetalRunner::eval_greedy_verify_batch(
    std::span<const std::int32_t> tokens,
    Qwen4ExpMetalState& state,
    std::uint32_t start_pos,
    std::vector<float>& out_token_streams,
    bool no_admit,
    bool record_replay) {
    const auto top = eval_topk_verify_batch(
        tokens, state, start_pos, /*top_k=*/1u, out_token_streams, no_admit, record_replay);
    std::vector<std::int32_t> greedy(top.size());
    for (std::size_t i = 0; i < top.size(); ++i) {
        greedy[i] = static_cast<std::int32_t>(top[i].token_id);
    }
    return greedy;
}

std::span<const float> Qwen4ExpMetalRunner::last_verify_logits_span(
    std::uint32_t n_rows) const noexcept {
    if (n_rows == 0u) return {};
    const std::size_t vocab = cfg_.vocab_size;
    if (n_rows == 1u) {
        const auto* ptr = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
        return std::span<const float>(ptr, vocab);
    }
    if (!spec_logits_buf_.valid() || spec_logits_rows_ < n_rows) {
        return {};
    }
    const auto* ptr = static_cast<const float*>(spec_logits_buf_.contents());
    return std::span<const float>(ptr, static_cast<std::size_t>(n_rows) * vocab);
}

void Qwen4ExpMetalRunner::rollback_replay_to(Qwen4ExpMetalState& state,
                                             std::uint32_t accepted_tokens) {
    void* cmd = kernels_.new_command_buffer();
    replay_rollback_.rollback_to(cmd, gdn_, state.prefix, accepted_tokens,
                                 state.ple_conv, &state.tokens, /*keep_record=*/true);
    kernels_.commit_and_wait(cmd);
}

std::size_t Qwen4ExpMetalRunner::admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                                               bool allow_bg_reload) {
    drain_pending_admits();
    const std::uint32_t rows = std::min(accepted_tokens, verify_routed_tokens_);
    if (rows == 0 || verify_routed_ids_.empty()) {
        return 0;
    }
    std::size_t admitted = 0;
    ExpertCache& cache = pool_->expert_cache();
    const std::size_t count = static_cast<std::size_t>(rows) * cfg_.top_k_experts;
    if (pending_admit_by_layer_.size() < verify_routed_ids_.size()) {
        pending_admit_by_layer_.resize(verify_routed_ids_.size());
    }
    // Token 0's misses were already admitted directly into ExpertCache on their
    // first NVMe read during verify. When DFlash2/nextn has a ~22-50 ms draft
    // window (`allow_bg_reload == true`), allow up to 2 accepted draft-token
    // misses per layer to stream asynchronously into ExpertCache in parallel
    // with drafting; on fast SuffixDrafter hits (`allow_bg_reload == false`),
    // skip duplicate NVMe reads so the next verify is never stalled.
    std::size_t max_reload_per_layer = allow_bg_reload ? 2u : 0u;
    if (const char* env = std::getenv("M1INFER_VERIFY_ADMIT_RELOAD")) {
        const long v = std::strtol(env, nullptr, 10);
        max_reload_per_layer = v > 0 ? static_cast<std::size_t>(v) : 0u;
    }
    for (std::uint32_t l = 0; l < verify_routed_ids_.size(); ++l) {
        if (verify_routed_ids_[l].size() < count) {
            continue;
        }
        std::vector<ExpertLoadItem> items;
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t expert_id = verify_routed_ids_[l][i];
            if (expert_id >= cfg_.n_experts) {
                continue;
            }
            const std::uint64_t key = expert_key(l, expert_id);
            if (cache.contains(key)) {
                (void)cache.lookup(key);
                continue;
            }
            if (items.size() < max_reload_per_layer) {
                if (const auto slot = cache.insert(key); slot.has_value()) {
                    items.push_back({expert_id, 0u, *slot});
                }
            }
        }
        if (!items.empty()) {
            // Stream real expert weights + background SoA repack asynchronously
            // so I/O overlaps with rollback and the next draft round; drained
            // before the next target verify/decode reads ExpertCache.
            std::vector<std::uint32_t> slots;
            if (pool_->soa_repack_enabled()) {
                slots.reserve(items.size());
                for (const auto& it : items) {
                    if (it.pool_id == 0u) slots.push_back(it.slot_index);
                }
            }
            // Repack on the finishing I/O worker (#362); drain_pending_admits
            // -> Batch::wait() blocks until the callback has finished.
            auto batch = submit_expert_loads(
                l, items, /*ring_side=*/0u, [this, l, slots = std::move(slots)](bool ok) mutable {
                    if (!ok) return;
                    for (const std::uint32_t slot : slots) {
                        (void)pool_->repack_expert_slot_soa(l, slot);
                    }
                });
            pending_admit_by_layer_[l] = std::move(batch);
            has_pending_admits_ = true;
            admitted += items.size();
        }
    }
    return admitted;
}

void Qwen4ExpMetalRunner::eval_chunk_only_f32(std::span<const std::int32_t> tokens,
                                              Qwen4ExpMetalState& state,
                                              std::uint32_t start_pos) {
    const std::uint32_t T = static_cast<std::uint32_t>(tokens.size());
    if (T == 0) return;
    if (state.prefix.current_seq_len != start_pos ||
        state.tokens.size() != static_cast<std::size_t>(start_pos)) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_chunk_only_f32: start_pos mismatch");
    }
    if (start_pos + T > state.prefix.max_seq_len()) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::eval_chunk_only_f32: exceeds state capacity");
    }
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const std::uint32_t max_chunk = std::min(max_chunk_tokens_, T);
        const auto mode_a_plan = plan_adaptive_mode_a(
            max_chunk, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        elastic_staging_ = ExpertCache::ElasticStagingScope(
            pool_->expert_cache(), mode_a_plan.staging_slots_per_side,
            /*double_buffered=*/mode_a_plan.use_mode_a);
    }
    struct ElasticReset {
        ExpertCache::ElasticStagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    // If this call owns elastic_staging_, drain joined/deferred GPU work and
    // async expert I/O BEFORE elastic_reset releases the staging slots. Also
    // drain on exception unwinding so Wave 1/Wave 2 events and pending I/O
    // batches never leak or deadlock on abort/error (#364).
    struct JoinedDrain {
        Qwen4ExpMetalRunner* self;
        bool own;
        int uncaught;
        ~JoinedDrain() {
            if (own || std::uncaught_exceptions() > uncaught) {
                try {
                    self->reap_deferred();
                } catch (...) {
                }
                try {
                    self->wait_experts();
                } catch (...) {
                }
            }
        }
    } joined_drain{this, use_elastic, std::uncaught_exceptions()};

    std::uint32_t offset = 0;
    std::uint32_t last_chunk = 0;
    while (offset < T) {
        const std::uint32_t chunk = std::min(max_chunk_tokens_, T - offset);
        const auto span = tokens.subspan(offset, chunk);
        bool provably_warm = false;
        const bool try_deferred = can_use_deferred_miss(chunk, &provably_warm);
        if (try_deferred &&
            run_chunk_deferred_miss(span, start_pos + offset, state, provably_warm)) {
            // Chained all-hit pass completed without per-layer host round trips.
        } else {
            run_chunk(span, start_pos + offset, state);
            if (chunk <= kMaxDeferredM) {
                if (!chunk_had_miss_) {
                    ++miss_free_streak_;
                } else {
                    miss_free_streak_ = 0u;
                }
            }
        }
        state.tokens.insert(state.tokens.end(), tokens.begin() + offset,
                            tokens.begin() + offset + chunk);
        offset += chunk;
        last_chunk = chunk;
    }
    reap_deferred();
    state.prefix.current_seq_len = start_pos + T;
    const std::size_t H = static_cast<std::size_t>(cfg_.hyper_connection_count) * cfg_.d_model;
    const auto* row = static_cast<const std::uint16_t*>(streams_.contents()) +
                      static_cast<std::size_t>(last_chunk - 1u) * H;
    state.last_streams.resize(H);
    for (std::size_t i = 0; i < H; ++i) state.last_streams[i] = f16_bits_to_f32(row[i]);
}

std::vector<float> Qwen4ExpMetalRunner::project_lm_head_from_hidden_f32(
    std::span<const float> hidden_f32) {
    const std::uint32_t d = cfg_.d_model;
    if (hidden_f32.size() != d) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::project_lm_head_from_hidden_f32: size mismatch");
    }
    reap_deferred();
    void* sb = scratch_.native_buffer();
    auto* dst = reinterpret_cast<std::uint16_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_head_);
    for (std::uint32_t i = 0; i < d; ++i) dst[i] = f32_to_f16_bits(hidden_f32[i]);

    StageProfiler& prof = StageProfiler::instance();
    void* cmd = kernels_.new_command_buffer();
    encode_linear(kernels_, cmd, output_weight_, sb, off_head_, sb, off_logits_, 1,
                  /*x_is_f16=*/true, /*y_is_f16=*/false);
    commit_wait_profiled(kernels_, cmd, prof, "nextn.lm_head");

    const auto* ptr = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
    return std::vector<float>(ptr, ptr + cfg_.vocab_size);
}

// ---------------------------------------------------------------------------
// Metal nextn MTP Head body with paged KV reuse (#306)
// ---------------------------------------------------------------------------

namespace {

inline float host_sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float host_silu_f32(float x) { return x * host_sigmoid_f32(x); }

std::vector<float> host_rmsnorm_f32(std::span<const float> x,
                                    std::span<const float> w,
                                    float eps) {
    const std::size_t n = x.size();
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    return out;
}

std::vector<float> host_grouped_rmsnorm_f32(std::span<const float> x,
                                            std::span<const float> w,
                                            std::uint32_t hc,
                                            std::uint32_t d,
                                            float eps) {
    std::vector<float> out(static_cast<std::size_t>(hc) * d);
    for (std::uint32_t s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (std::uint32_t i = 0; i < d; ++i) {
            const double v = x[static_cast<std::size_t>(s) * d + i];
            ss += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
        for (std::uint32_t i = 0; i < d; ++i) {
            out[static_cast<std::size_t>(s) * d + i] =
                x[static_cast<std::size_t>(s) * d + i] * inv *
                w[static_cast<std::size_t>(s) * d + i];
        }
    }
    return out;
}

std::vector<float> host_hc_head_mix_f32(const Qwen4ExpWeights& weights,
                                        std::uint32_t layer_idx,
                                        std::span<const float> x,
                                        std::uint32_t hc,
                                        std::uint32_t d,
                                        std::uint32_t low_rank,
                                        float eps) {
    const std::string p = "blk." + std::to_string(layer_idx) + ".nextn.";
    const auto norm = weights.read_f32(p + "hc_head_norm.weight");
    const auto down = weights.read_f32(p + "hc_head_down.weight");
    const auto up = weights.read_f32(p + "hc_head_up.weight");
    const std::uint32_t H = hc * d;
    const auto xn = host_grouped_rmsnorm_f32(x, norm, hc, d, eps);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> lo(low_rank, 0.0f);
    for (std::uint32_t r = 0; r < low_rank; ++r) {
        double acc = 0.0;
        for (std::uint32_t c = 0; c < H; ++c) {
            acc += static_cast<double>(down[static_cast<std::size_t>(r) * H + c]) * xn[c];
        }
        lo[r] = host_silu_f32(static_cast<float>(acc) * inv_hc);
    }
    std::vector<float> mixed(d, 0.0f);
    for (std::uint32_t s = 0; s < hc; ++s) {
        for (std::uint32_t i = 0; i < d; ++i) {
            const std::uint32_t row = s * d + i;
            double acc = 0.0;
            for (std::uint32_t c = 0; c < low_rank; ++c) {
                acc += static_cast<double>(up[static_cast<std::size_t>(row) * low_rank + c]) *
                       lo[c];
            }
            mixed[i] += xn[row] * host_sigmoid_f32(static_cast<float>(acc)) * inv_hc;
        }
    }
    return mixed;
}

} // namespace

Qwen4ExpNextnMetalState::~Qwen4ExpNextnMetalState() { release(); }

Qwen4ExpNextnMetalState::Qwen4ExpNextnMetalState(Qwen4ExpNextnMetalState&& other) noexcept
    : k_pages(std::move(other.k_pages))
    , v_pages(std::move(other.v_pages))
    , page_table_buf(std::move(other.page_table_buf))
    , max_seq_len(std::exchange(other.max_seq_len, 0))
    , page_tokens(other.page_tokens)
    , n_tokens(std::exchange(other.n_tokens, 0))
    , kv_type(other.kv_type)
    , ledger(std::exchange(other.ledger, nullptr))
    , reserved_bytes(std::exchange(other.reserved_bytes, 0)) {}

Qwen4ExpNextnMetalState& Qwen4ExpNextnMetalState::operator=(
    Qwen4ExpNextnMetalState&& other) noexcept {
    if (this != &other) {
        release();
        k_pages = std::move(other.k_pages);
        v_pages = std::move(other.v_pages);
        page_table_buf = std::move(other.page_table_buf);
        max_seq_len = std::exchange(other.max_seq_len, 0);
        page_tokens = other.page_tokens;
        n_tokens = std::exchange(other.n_tokens, 0);
        kv_type = other.kv_type;
        ledger = std::exchange(other.ledger, nullptr);
        reserved_bytes = std::exchange(other.reserved_bytes, 0);
    }
    return *this;
}

void Qwen4ExpNextnMetalState::release() noexcept {
    k_pages.release();
    v_pages.release();
    page_table_buf.release();
    if (ledger != nullptr && reserved_bytes > 0) {
        ledger->release(reserved_bytes, LedgerCategory::PrefixState);
        reserved_bytes = 0;
    }
    ledger = nullptr;
    max_seq_len = 0;
    n_tokens = 0;
}

void Qwen4ExpMetalRunner::ensure_nextn_loaded() const {
    if (nextn_.initialized) return;
    nextn_.initialized = true;
    nextn_.has_body = false;

    if (cfg_.nextn_predict_layers == 0) return;
    const std::uint32_t layer_idx = cfg_.trunk_layer_count();
    const std::string p = layer_prefix(layer_idx);
    const char* required_names[] = {
        "nextn.enorm.weight",         "nextn.hnorm.weight",         "nextn.eh_proj.weight",
        "nextn.hc_head_norm.weight",  "nextn.hc_head_down.weight",  "nextn.hc_head_up.weight",
        "hc_attn_norm.weight",        "hc_attn_down_inject.weight", "hc_attn_up.weight",
        "hc_ffn_norm.weight",         "hc_ffn_down_inject.weight",  "hc_ffn_up.weight",
        "attn_q.weight",              "attn_k.weight",              "attn_v.weight",
        "attn_output.weight",         "attn_q_norm.weight",         "attn_k_norm.weight",
        "ffn_gate_inp.weight",        "ffn_gate_inp_shexp.weight",  "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",        "ffn_down_shexp.weight",
    };
    for (const char* name : required_names) {
        if (pool_->find_tensor(p + name) == nullptr) return;
    }
    if (qwen4exp_layer_kind(cfg_, layer_idx) != Qwen4ExpLayerKind::FullAttention) return;

    const auto& pack = pool_->weight_pack();
    const auto* exp0 = pack.find_expert(layer_idx, 0);
    if (exp0 == nullptr) return;

    std::uint64_t max_payload = 0;
    for (const auto& e : pack.expert_extents()) {
        if (e.layer == layer_idx) {
            max_payload = std::max(max_payload, e.payload_size);
        }
    }
    if (max_payload == 0) return;
    const std::uint64_t slot_stride = (max_payload + 4095ULL) & ~4095ULL;

    nextn_.layer_idx = layer_idx;
    nextn_.expert_layout.gate_offset = exp0->gate_offset;
    nextn_.expert_layout.up_offset =
        exp0->is_fused_gate_up ? (exp0->gate_offset + exp0->gate_size / 2u) : exp0->up_offset;
    nextn_.expert_layout.down_offset = exp0->down_offset;
    nextn_.expert_layout.gate_type = exp0->gate_type;
    nextn_.expert_layout.up_type = exp0->up_type;
    nextn_.expert_layout.down_type = exp0->down_type;
    nextn_.expert_layout.fused_gate_up = exp0->is_fused_gate_up;
    nextn_.slot_stride_bytes = slot_stride;

    auto reserve_w = [this](std::size_t bytes) {
        if (ledger_ != nullptr && bytes > 0) {
            nextn_.weights_reserved +=
                ledger_->reserve(page_align(bytes), LedgerCategory::Weights);
        }
    };
    auto reserve_s = [this](std::size_t bytes) {
        if (ledger_ != nullptr && bytes > 0) {
            nextn_.scratch_reserved +=
                ledger_->reserve(page_align(bytes), LedgerCategory::Scratch);
        }
    };

    void* dense_buf = pool_->dense_buffer().native_buffer();
    auto bind_hc_norm = [this, dense_buf, &reserve_w](
                            const std::string& name, const void*& dst,
                            std::size_t& dst_offset) {
        const auto* tv = pool_->find_tensor(name);
        if (tv != nullptr && tv->descriptor.type == weights::GgmlType::F32 &&
            dense_buf != nullptr) {
            dst = dense_buf;
            dst_offset = tv->buffer_offset;
            return;
        }
        const auto vals = weights_.read_f32(name);
        metal::ZeroCopyBuffer buf(vals.size() * sizeof(float));
        std::memcpy(buf.contents(), vals.data(), vals.size() * sizeof(float));
        reserve_w(buf.size());
        nextn_.owned_weight_buffers.push_back(std::move(buf));
        dst = nextn_.owned_weight_buffers.back().native_buffer();
        dst_offset = 0;
    };
    auto bind_hc_mat = [this, dense_buf, &reserve_w](
                           const std::string& name, const void*& dst,
                           std::size_t& dst_offset,
                           metal::HyperConnectionWeightType& type) {
        const auto* tv = pool_->find_tensor(name);
        if (tv != nullptr && dense_buf != nullptr) {
            if (tv->descriptor.type == weights::GgmlType::Q8_0) {
                dst = dense_buf;
                dst_offset = tv->buffer_offset;
                type = metal::HyperConnectionWeightType::Q8_0;
                return;
            }
            if (tv->descriptor.type == weights::GgmlType::F32) {
                dst = dense_buf;
                dst_offset = tv->buffer_offset;
                type = metal::HyperConnectionWeightType::F32;
                return;
            }
        }
        const auto vals = weights_.read_f32(name);
        metal::ZeroCopyBuffer buf(vals.size() * sizeof(float));
        std::memcpy(buf.contents(), vals.data(), vals.size() * sizeof(float));
        reserve_w(buf.size());
        nextn_.owned_weight_buffers.push_back(std::move(buf));
        dst = nextn_.owned_weight_buffers.back().native_buffer();
        dst_offset = 0;
        type = metal::HyperConnectionWeightType::F32;
    };
    auto bind_hc_pair = [&](const std::string& down_name, const std::string& up_name,
                            metal::HyperConnectionWeights& w) {
        metal::HyperConnectionWeightType dt;
        metal::HyperConnectionWeightType ut;
        bind_hc_mat(down_name, w.down_inject_weight, w.down_inject_weight_offset, dt);
        bind_hc_mat(up_name, w.up_weight, w.up_weight_offset, ut);
        if (dt != ut) {
            throw std::runtime_error(
                "Qwen4ExpMetalRunner: nextn HC down/up weight types differ: " + down_name);
        }
        w.weight_type = dt;
    };

    nextn_.enorm = weights_.read_f32(p + "nextn.enorm.weight");
    nextn_.hnorm = weights_.read_f32(p + "nextn.hnorm.weight");
    nextn_.eh_proj = require_tensor(*pool_, p + "nextn.eh_proj.weight");

    bind_hc_norm(p + "nextn.hc_head_norm.weight", nextn_.hc_head.norm_weight,
                 nextn_.hc_head.norm_weight_offset);
    bind_hc_pair(p + "nextn.hc_head_down.weight", p + "nextn.hc_head_up.weight",
                 nextn_.hc_head);

    bind_hc_norm(p + "hc_attn_norm.weight", nextn_.hc_attn.norm_weight,
                 nextn_.hc_attn.norm_weight_offset);
    bind_hc_pair(p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight",
                 nextn_.hc_attn);

    bind_hc_norm(p + "hc_ffn_norm.weight", nextn_.hc_ffn.norm_weight,
                 nextn_.hc_ffn.norm_weight_offset);
    bind_hc_pair(p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight",
                 nextn_.hc_ffn);

    nextn_.attn_view.layer_idx = layer_idx;
    nextn_.attn_view.is_full_attention = true;
    nextn_.attn_view.attn_q = require_tensor(*pool_, p + "attn_q.weight");
    nextn_.attn_view.attn_k = require_tensor(*pool_, p + "attn_k.weight");
    nextn_.attn_view.attn_v = require_tensor(*pool_, p + "attn_v.weight");
    nextn_.attn_view.attn_output = require_tensor(*pool_, p + "attn_output.weight");
    nextn_.attn_view.attn_q_norm = require_tensor(*pool_, p + "attn_q_norm.weight");
    nextn_.attn_view.attn_k_norm = require_tensor(*pool_, p + "attn_k_norm.weight");

    nextn_.router = require_tensor(*pool_, p + "ffn_gate_inp.weight");
    nextn_.shexp_gate_inp = require_tensor(*pool_, p + "ffn_gate_inp_shexp.weight");
    nextn_.shexp_gate = require_tensor(*pool_, p + "ffn_gate_shexp.weight");
    nextn_.shexp_up = require_tensor(*pool_, p + "ffn_up_shexp.weight");
    nextn_.shexp_down = require_tensor(*pool_, p + "ffn_down_shexp.weight");

    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    const std::size_t expert_buf_bytes =
        static_cast<std::size_t>(std::max<std::uint32_t>(1u, cfg_.top_k_experts)) * slot_stride;
    const std::size_t slot_table_bytes =
        static_cast<std::size_t>(cfg_.n_experts) * sizeof(metal::MoEExpertSlot);
    const std::size_t streams_bytes = H * sizeof(std::uint16_t);
    const std::size_t eh_cat_bytes =
        static_cast<std::size_t>(hc) * 2u * d * sizeof(std::uint16_t);

    nextn_.expert_buf = metal::ZeroCopyBuffer(expert_buf_bytes);
    nextn_.slot_table_buf = metal::ZeroCopyBuffer(slot_table_bytes);
    nextn_.streams_buf = metal::ZeroCopyBuffer(streams_bytes);
    nextn_.eh_cat_buf = metal::ZeroCopyBuffer(eh_cat_bytes);
    reserve_s(nextn_.expert_buf.size());
    reserve_s(nextn_.slot_table_buf.size());
    reserve_s(nextn_.streams_buf.size());
    reserve_s(nextn_.eh_cat_buf.size());

    nextn_.slot_expert_ids.assign(std::max<std::uint32_t>(1u, cfg_.top_k_experts), -1);
    nextn_.has_body = true;
}

bool Qwen4ExpMetalRunner::has_nextn_body() const {
    if (!nextn_enabled_) {
        return false;
    }
    ensure_nextn_loaded();
    return nextn_.has_body;
}

Qwen4ExpNextnMetalState Qwen4ExpMetalRunner::create_nextn_state(
    std::uint32_t max_seq_len) const {
    if (!nextn_enabled_) {
        throw std::runtime_error(
            "Qwen4ExpMetalRunner::create_nextn_state: nextn disabled (DFlash 2 active)");
    }
    ensure_nextn_loaded();
    if (!nextn_.has_body) {
        throw std::runtime_error("Qwen4ExpMetalRunner::create_nextn_state: nextn body absent");
    }
    const auto& acfg = attn_layer_->attn_config();
    const std::uint32_t page_tokens = acfg.page_tokens;
    const std::uint32_t n_pages =
        std::max<std::uint32_t>(1u, (max_seq_len + page_tokens - 1u) / page_tokens);
    const std::size_t page_bytes = metal::PagedAttention::kv_page_bytes(acfg);

    Qwen4ExpNextnMetalState st;
    st.max_seq_len = n_pages * page_tokens;
    st.page_tokens = page_tokens;
    st.n_tokens = 0;
    st.kv_type = acfg.kv_type;
    st.k_pages = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * page_bytes);
    st.v_pages = metal::ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * page_bytes);
    st.page_table_buf =
        metal::ZeroCopyBuffer(static_cast<std::size_t>(n_pages) * sizeof(std::uint32_t));
    auto* table = static_cast<std::uint32_t*>(st.page_table_buf.contents());
    for (std::uint32_t i = 0; i < n_pages; ++i) table[i] = i;

    if (ledger_ != nullptr) {
        st.ledger = ledger_;
        st.reserved_bytes +=
            ledger_->reserve(page_align(st.k_pages.size()), LedgerCategory::PrefixState);
        st.reserved_bytes +=
            ledger_->reserve(page_align(st.v_pages.size()), LedgerCategory::PrefixState);
        st.reserved_bytes +=
            ledger_->reserve(page_align(st.page_table_buf.size()), LedgerCategory::PrefixState);
    }
    return st;
}

void Qwen4ExpMetalRunner::run_nextn_body_metal_on_device(
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnMetalState& state,
    Qwen4ExpNextnInputFormula formula,
    bool run_lm_head,
    std::vector<float>* out_streams,
    std::vector<float>* out_logits,
    std::int32_t* out_top1) {
    ensure_nextn_loaded();
    if (!nextn_.has_body) {
        throw std::runtime_error(
            "Qwen4ExpMetalRunner::nextn_forward_metal: nextn body absent");
    }
    const std::uint32_t hc = cfg_.hyper_connection_count;
    const std::uint32_t d = cfg_.d_model;
    const std::size_t H = static_cast<std::size_t>(hc) * d;
    if (h_streams.size() != H || token_embd.size() != d) {
        throw std::invalid_argument(
            "Qwen4ExpMetalRunner::nextn_forward_metal: input shape mismatch");
    }
    if (pos >= state.max_seq_len) {
        throw std::out_of_range(
            "Qwen4ExpMetalRunner::nextn_forward_metal: pos exceeds KV cache");
    }

    // Drain any deferred trunk FFN command buffer before reusing shared scratch.
    reap_deferred();

    // 1. Prepare fused [e, h] or [h, e] input buffer (F16 [hc, 2*d]) for eh_proj.
    const auto e_n = host_rmsnorm_f32(token_embd, nextn_.enorm, cfg_.rms_norm_eps);
    auto* eh_dst = static_cast<std::uint16_t*>(nextn_.eh_cat_buf.contents());
    auto write_eh_row = [&](std::uint32_t row, std::span<const float> h_d, bool e_first) {
        std::uint16_t* dst = eh_dst + static_cast<std::size_t>(row) * 2u * d;
        if (e_first) {
            for (std::uint32_t i = 0; i < d; ++i) dst[i] = f32_to_f16_bits(e_n[i]);
            for (std::uint32_t i = 0; i < d; ++i) dst[d + i] = f32_to_f16_bits(h_d[i]);
        } else {
            for (std::uint32_t i = 0; i < d; ++i) dst[i] = f32_to_f16_bits(h_d[i]);
            for (std::uint32_t i = 0; i < d; ++i) dst[d + i] = f32_to_f16_bits(e_n[i]);
        }
    };

    switch (formula) {
        case Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm:
        case Qwen4ExpNextnInputFormula::PerStream_HE_GroupedNorm:
        case Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm:
        case Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm: {
            const bool global_norm =
                formula == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm ||
                formula == Qwen4ExpNextnInputFormula::PerStream_HE_GlobalNorm;
            const bool e_first =
                formula == Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm ||
                formula == Qwen4ExpNextnInputFormula::PerStream_EH_GlobalNorm;
            const auto h_n =
                global_norm
                    ? host_rmsnorm_f32(h_streams, nextn_.hnorm, cfg_.rms_norm_eps)
                    : host_grouped_rmsnorm_f32(h_streams, nextn_.hnorm, hc, d, cfg_.rms_norm_eps);
            for (std::uint32_t s = 0; s < hc; ++s) {
                write_eh_row(
                    s, std::span<const float>(h_n.data() + static_cast<std::size_t>(s) * d, d),
                    e_first);
            }
            break;
        }
        default: {
            std::vector<float> h_vec(d, 0.0f);
            bool e_first = true;
            if (formula == Qwen4ExpNextnInputFormula::HcHeadMix_EH ||
                formula == Qwen4ExpNextnInputFormula::HcHeadMix_HE) {
                h_vec = host_hc_head_mix_f32(weights_, nextn_.layer_idx, h_streams, hc, d,
                                             cfg_.hyper_connection_low_rank, cfg_.rms_norm_eps);
                e_first = (formula == Qwen4ExpNextnInputFormula::HcHeadMix_EH);
            } else {
                const bool global_norm =
                    formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm ||
                    formula == Qwen4ExpNextnInputFormula::MeanStreams_HE_GlobalNorm;
                const bool sum_streams =
                    formula == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                    formula == Qwen4ExpNextnInputFormula::SumStreams_HE_GroupedNorm;
                e_first =
                    formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GroupedNorm ||
                    formula == Qwen4ExpNextnInputFormula::SumStreams_EH_GroupedNorm ||
                    formula == Qwen4ExpNextnInputFormula::MeanStreams_EH_GlobalNorm;
                const auto h_n =
                    global_norm
                        ? host_rmsnorm_f32(h_streams, nextn_.hnorm, cfg_.rms_norm_eps)
                        : host_grouped_rmsnorm_f32(h_streams, nextn_.hnorm, hc, d,
                                                   cfg_.rms_norm_eps);
                const float scale = sum_streams ? 1.0f : (1.0f / static_cast<float>(hc));
                for (std::uint32_t s = 0; s < hc; ++s) {
                    for (std::uint32_t i = 0; i < d; ++i) {
                        h_vec[i] += h_n[static_cast<std::size_t>(s) * d + i] * scale;
                    }
                }
            }
            for (std::uint32_t s = 0; s < hc; ++s) {
                write_eh_row(s, h_vec, e_first);
            }
            break;
        }
    }

    metal::HyperConnectionConfig hcfg;
    hcfg.n_streams = hc;
    hcfg.d_model = d;
    hcfg.low_rank = cfg_.hyper_connection_low_rank;
    hcfg.norm_eps = cfg_.rms_norm_eps;

    void* sb = scratch_.native_buffer();
    void* n_streams_buf = nextn_.streams_buf.native_buffer();
    StageProfiler& prof = StageProfiler::instance();

    // 2. Command buffer 1: eh_proj -> HC mix -> paged attention -> HC update
    //    -> FFN HC mix -> router + shexp gate.
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_concurrent_compute_encoder(cmd);

    encode_linear(kernels_, enc, nextn_.eh_proj, nextn_.eh_cat_buf.native_buffer(), 0,
                  n_streams_buf, 0, hc, /*x_is_f16=*/true, /*y_is_f16=*/true);
    kernels_.encode_barrier(enc);

    hyper_connection_.mix_fused(enc, hcfg, nextn_.hc_attn, n_streams_buf, sb, 0, off_x_attn_);
    kernels_.encode_barrier(enc);

    {
        ActivationChunk chunk{sb, off_x_attn_, 1, pos, d};
        Qwen4ExpKvPages pages;
        pages.k_pages = state.k_pages.native_buffer();
        pages.v_pages = state.v_pages.native_buffer();
        pages.page_table = state.page_table_buf.native_buffer();
        attn_layer_->run(enc, chunk, nextn_.attn_view, pages);
    }
    kernels_.encode_barrier(enc);

    hyper_connection_.update_from_mix(enc, hcfg, nextn_.hc_attn, n_streams_buf, sb, 0,
                                      off_x_attn_);
    kernels_.encode_barrier(enc);

    hyper_connection_.mix_fused(enc, hcfg, nextn_.hc_ffn, n_streams_buf, sb, 0, off_x_ffn_);
    kernels_.encode_barrier(enc);

    encode_linear(kernels_, enc, nextn_.router, sb, off_x_ffn_, sb, off_router_, 1,
                  /*x_is_f16=*/true, /*y_is_f16=*/false);
    encode_linear(kernels_, enc, nextn_.shexp_gate_inp, sb, off_x_ffn_, sb, off_shexp_scalar_, 1,
                  /*x_is_f16=*/true, /*y_is_f16=*/false);
    kernels_.end_compute_encoder(enc);
    commit_wait_profiled(kernels_, cmd, prof, "nextn.layer1_gpu");

    // 3. CPU router top-k + dedicated nextn expert staging (reusing resident slots).
    const auto* router_logits = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_);
    const auto topk = compute_router_topk(
        std::span<const float>(router_logits, cfg_.n_experts), cfg_.top_k_experts,
        /*renormalize=*/true);

    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_ids_);
    auto* ws = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_topk_weights_);
    for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
        ids[k] = topk.ids[k];
        ws[k] = topk.weights[k];
    }

    const auto& pack = pool_->weight_pack();
    auto* slot_table = static_cast<metal::MoEExpertSlot*>(nextn_.slot_table_buf.contents());
    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
        slot_table[e].pool_id = 2u; // non-resident sentinel
        slot_table[e].slot_index = 0u;
    }

    // Reuse the shared ExpertCache (thousands of slots in RAM, zero extra Memory
    // Ledger cost) when nextn shares the trunk's slot stride; eliminates serial
    // disk preads from the tiny top_k-slot staging buffer on every draft/align step.
    ExpertCache& cache = pool_->expert_cache();
    const bool use_shared_cache =
        (nextn_.slot_stride_bytes == pool_->slot_stride_bytes()) &&
        (cache.capacity_slots() >= cfg_.top_k_experts);
    const bool nextn_soa =
        use_shared_cache && pool_->soa_repack_enabled() &&
        (pool_->layer_uses_iq4_nl(nextn_.layer_idx) ||
         pool_->layer_uses_iq4_xs(nextn_.layer_idx));

    if (use_shared_cache) {
        std::vector<std::uint32_t> misses;
        misses.reserve(cfg_.top_k_experts);
        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
            const std::uint32_t eid = topk.ids[k];
            if (eid >= cfg_.n_experts || slot_table[eid].pool_id == 0u) continue;
            const std::uint64_t key = expert_key(nextn_.layer_idx, eid);
            if (const auto slot = cache.lookup(key); slot.has_value()) {
                slot_table[eid].pool_id = 0u;
                slot_table[eid].slot_index = *slot;
            } else {
                misses.push_back(eid);
            }
        }
        if (!misses.empty()) {
            // Only drain async trunk admissions when nextn needs to allocate/insert
            // cache slots (hits on nextn_.layer_idx never touch trunk layers 0..39).
            drain_pending_admits();
            std::vector<ExpertLoadItem> loads;
            loads.reserve(misses.size());
            for (const std::uint32_t eid : misses) {
                if (const auto slot = cache.insert(expert_key(nextn_.layer_idx, eid));
                    slot.has_value()) {
                    slot_table[eid].pool_id = 0u;
                    slot_table[eid].slot_index = *slot;
                    loads.push_back({eid, 0u, *slot});
                }
            }
            if (!loads.empty()) {
                // SoA repacking runs on the finishing I/O worker (#362);
                // batch.wait() blocks until it completes, before the GPU
                // dispatch below consumes the slots.
                std::vector<std::uint32_t> soa_slots;
                if (nextn_soa) {
                    soa_slots.reserve(loads.size());
                    for (const auto& it : loads) {
                        soa_slots.push_back(it.slot_index);
                    }
                }
                auto batch = submit_expert_loads(
                    nextn_.layer_idx, loads, 0u,
                    [this, slots = std::move(soa_slots)](bool ok) mutable {
                        if (!ok) return;
                        for (const std::uint32_t slot : slots) {
                            (void)pool_->repack_expert_slot_soa(nextn_.layer_idx, slot);
                        }
                    });
                batch.wait();
            }
        }
    } else {
        const std::uint32_t n_slots = static_cast<std::uint32_t>(nextn_.slot_expert_ids.size());
        std::vector<std::uint8_t> slot_pinned(n_slots, 0);
        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
            const std::int32_t eid = static_cast<std::int32_t>(topk.ids[k]);
            for (std::uint32_t s = 0; s < n_slots; ++s) {
                if (nextn_.slot_expert_ids[s] == eid) {
                    slot_pinned[s] = 1u;
                    slot_table[eid].pool_id = 0u;
                    slot_table[eid].slot_index = s;
                    break;
                }
            }
        }
        auto* expert_base = static_cast<std::uint8_t*>(nextn_.expert_buf.contents());
        std::uint32_t next_victim = 0;
        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
            const std::uint32_t eid = topk.ids[k];
            if (slot_table[eid].pool_id == 0u) continue;
            while (next_victim < n_slots && slot_pinned[next_victim]) ++next_victim;
            const std::uint32_t s = next_victim;
            slot_pinned[s] = 1u;
            nextn_.slot_expert_ids[s] = static_cast<std::int32_t>(eid);
            const weights::ExpertExtent* ext = pack.find_expert(nextn_.layer_idx, eid);
            if (ext == nullptr) {
                throw std::runtime_error(
                    "Qwen4ExpMetalRunner: nextn expert extent missing for id " + std::to_string(eid));
            }
            pack.read_expert(nextn_.layer_idx, eid,
                             expert_base + static_cast<std::size_t>(s) * nextn_.slot_stride_bytes,
                             static_cast<std::size_t>(ext->aligned_size));
            slot_table[eid].pool_id = 0u;
            slot_table[eid].slot_index = s;
        }
    }

    // 4. Command buffer 2: shared expert + native-quant MoE + HC update (+ optional LM head).
    cmd = kernels_.new_command_buffer();
    enc = kernels_.begin_concurrent_compute_encoder(cmd);

    const TensorSlice shexp_projs[2] = {nextn_.shexp_gate, nextn_.shexp_up};
    const std::size_t shexp_y[2] = {off_shexp_gate_, off_shexp_up_};
    encode_linear_multi(kernels_, enc, shexp_projs, shexp_y, 2, sb, sb, off_x_ffn_, 1);
    kernels_.encode_barrier(enc);

    kernels_.encode_swiglu(enc, sb, off_shexp_gate_, sb, off_shexp_up_, sb, off_shexp_gate_,
                           cfg_.shared_ff, /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    encode_linear(kernels_, enc, nextn_.shexp_down, sb, off_shexp_gate_, sb, off_shared_out_, 1);
    kernels_.encode_barrier(enc);

    kernels_.encode_row_sigmoid_scale_mul(enc, sb, off_shared_out_, sb, off_shexp_scalar_,
                                          sb, off_shared_out_, 1, d, /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    void* nextn_pool_buf = use_shared_cache
                               ? pool_->expert_cache_buffer().native_buffer()
                               : nextn_.expert_buf.native_buffer();
    moe_kernels_.encode_moe_forward(
        enc, to_metal_quant(nextn_.expert_layout.gate_type),
        to_metal_quant(nextn_.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        nextn_pool_buf, 0,
        nextn_pool_buf, 0,
        nextn_.slot_table_buf.native_buffer(), 0, nextn_.slot_stride_bytes,
        nextn_.expert_layout.gate_offset, nextn_.expert_layout.up_offset,
        nextn_.expert_layout.down_offset, nullptr, 0, sb, off_x_ffn_, sb, off_topk_ids_,
        sb, off_topk_weights_, sb, off_moe_out_, sb, off_moe_scratch_, 1,
        cfg_.n_experts, cfg_.top_k_experts, d, cfg_.expert_ff,
        /*x_is_f16=*/true, /*out_is_f16=*/true,
        /*topk_slots_buf=*/nullptr, /*topk_slots_offset=*/0, /*force_prefill=*/false,
        nextn_soa);
    kernels_.encode_barrier(enc);

    kernels_.encode_residual_add(enc, sb, off_moe_out_, sb, off_shared_out_, sb, off_moe_out_,
                                 d, 1.0f, /*io_is_f16=*/true);
    kernels_.encode_barrier(enc);

    hyper_connection_.update_from_mix(enc, hcfg, nextn_.hc_ffn, n_streams_buf, sb, 0,
                                      off_moe_out_);

    const bool gpu_top1 = (run_lm_head && out_top1 != nullptr && out_logits == nullptr);
    if (run_lm_head) {
        kernels_.encode_barrier(enc);
        hyper_connection_.mix_fused(enc, hcfg, nextn_.hc_head, n_streams_buf, sb, 0, off_head_);
        kernels_.encode_barrier(enc);
        encode_linear(kernels_, enc, output_weight_, sb, off_head_, sb, off_logits_, 1,
                      /*x_is_f16=*/true, /*y_is_f16=*/false);
        if (gpu_top1) {
            kernels_.encode_barrier(enc);
            kernels_.encode_topk(enc, sb, off_logits_, spec_topk_buf_.native_buffer(), 0,
                                 sb, off_topk_scratch_, cfg_.vocab_size, 1u,
                                 /*logits_is_f16=*/false);
        }
    }

    kernels_.end_compute_encoder(enc);
    commit_wait_profiled(kernels_, cmd, prof, run_lm_head ? "nextn.layer2_head_gpu"
                                                          : "nextn.layer2_gpu");

    if (pos + 1u > state.n_tokens) state.n_tokens = pos + 1u;

    if (out_streams != nullptr) {
        out_streams->resize(H);
        const auto* src = static_cast<const std::uint16_t*>(nextn_.streams_buf.contents());
        for (std::size_t i = 0; i < H; ++i) (*out_streams)[i] = f16_bits_to_f32(src[i]);
    }
    if (gpu_top1) {
        const auto* cand = static_cast<const metal::TopKCandidate*>(spec_topk_buf_.contents());
        *out_top1 = static_cast<std::int32_t>(cand[0].token_id);
    } else if (run_lm_head && out_logits != nullptr) {
        const auto* ptr = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
        out_logits->assign(ptr, ptr + cfg_.vocab_size);
        if (out_top1 != nullptr) {
            *out_top1 = spec_argmax(*out_logits);
        }
    }
}

std::vector<float> Qwen4ExpMetalRunner::nextn_forward_streams_metal(
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnMetalState& state,
    Qwen4ExpNextnInputFormula formula) {
    std::vector<float> streams;
    run_nextn_body_metal_on_device(h_streams, token_embd, pos, state, formula,
                                   /*run_lm_head=*/false, &streams, nullptr);
    return streams;
}

std::vector<float> Qwen4ExpMetalRunner::nextn_forward_logits_metal(
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnMetalState& state,
    Qwen4ExpNextnInputFormula formula,
    std::vector<float>* out_streams) {
    std::vector<float> logits;
    run_nextn_body_metal_on_device(h_streams, token_embd, pos, state, formula,
                                   /*run_lm_head=*/true, out_streams, &logits);
    return logits;
}

std::int32_t Qwen4ExpMetalRunner::nextn_predict_top1_metal(
    std::span<const float> h_streams,
    std::span<const float> token_embd,
    std::uint32_t pos,
    Qwen4ExpNextnMetalState& state,
    Qwen4ExpNextnInputFormula formula,
    std::vector<float>* out_streams,
    std::vector<float>* out_logits) {
    if (out_logits == nullptr) {
        std::int32_t best = 0;
        run_nextn_body_metal_on_device(h_streams, token_embd, pos, state, formula,
                                       /*run_lm_head=*/true, out_streams, nullptr, &best);
        return best;
    }
    std::vector<float> logits;
    run_nextn_body_metal_on_device(h_streams, token_embd, pos, state, formula,
                                   /*run_lm_head=*/true, out_streams, &logits);
    const std::int32_t best = spec_argmax(logits);
    *out_logits = std::move(logits);
    return best;
}

Qwen4ExpSpeculativeSession::Qwen4ExpSpeculativeSession(Qwen4ExpMetalRunner& runner,
                                                       Qwen4ExpNextnHead& head,
                                                       const AdaptiveSpecConfig& cfg)
    : runner_(runner), head_(head), controller_(cfg) {
    const auto& cs = runner_.expert_cache_stats();
    prev_cache_hits_ = cs.hits;
    prev_cache_misses_ = cs.misses;
    stats_.final_k = controller_.current_k();
}

void Qwen4ExpSpeculativeSession::reset_stats() noexcept {
    controller_.reset();
    stats_ = {};
    stats_.final_k = controller_.current_k();
    const auto& cs = runner_.expert_cache_stats();
    prev_cache_hits_ = cs.hits;
    prev_cache_misses_ = cs.misses;
}

void Qwen4ExpSpeculativeSession::prefill_nextn(
    std::span<const std::int32_t> prompt_tokens,
    std::span<const float> prompt_streams,
    Qwen4ExpNextnState& mtp_state) {
    const std::size_t H = static_cast<std::size_t>(runner_.config().hyper_connection_count) *
                          runner_.config().d_model;
    mtp_state.reset();
    if (prompt_tokens.size() < 2) return;
    if (prompt_streams.size() < prompt_tokens.size() * H) {
        throw std::invalid_argument(
            "Qwen4ExpSpeculativeSession::prefill_nextn: prompt_streams too small");
    }
    const auto& weights = runner_.weights();
    for (std::uint32_t pos = 0; pos + 1u < prompt_tokens.size(); ++pos) {
        const auto h_row = prompt_streams.subspan(static_cast<std::size_t>(pos) * H, H);
        const auto emb = weights.read_rows(
            "token_embd.weight",
            static_cast<std::uint64_t>(prompt_tokens[pos + 1u]), 1);
        (void)head_.forward_streams_cpu(h_row, emb, pos, mtp_state);
    }
}

GreedyVerifyOutcome Qwen4ExpSpeculativeSession::step_greedy(
    std::int32_t pending_token,
    Qwen4ExpMetalState& trunk_state,
    Qwen4ExpNextnState& mtp_state) {
    const auto& cfg = runner_.config();
    const auto& weights = runner_.weights();
    const std::size_t H = static_cast<std::size_t>(cfg.hyper_connection_count) * cfg.d_model;
    const std::uint32_t P = trunk_state.prefix.current_seq_len;
    const std::uint32_t avail = trunk_state.prefix.max_seq_len() > P
                                    ? (trunk_state.prefix.max_seq_len() - P)
                                    : 0u;
    if (avail == 0u) {
        throw std::invalid_argument(
            "Qwen4ExpSpeculativeSession::step_greedy: trunk state at capacity");
    }

    const std::uint32_t K = std::min<std::uint32_t>(
        controller_.current_k(),
        std::min<std::uint32_t>(avail - 1u, runner_.max_chunk_tokens() - 1u));

    const auto& cs_before = runner_.expert_cache_stats();
    const std::uint64_t hits_before = cs_before.hits;
    const std::uint64_t misses_before = cs_before.misses;

    // Save pre-step trunk streams into reusable buffer for prompt-aligning nextn KV.
    prev_streams_.assign(trunk_state.last_streams.begin(), trunk_state.last_streams.end());

    // 1. Draft K tokens with nextn body (CPU) + shared output.weight (Metal ~5 ms).
    //    Iteration i=0 writes mtp_state[P-1] with the exact trunk stream prev_streams_
    //    and pending_token, so Step 5 skips re-computing i=0.
    std::vector<std::int32_t> drafted;
    drafted.reserve(K);
    bool step0_mtp_done = false;
    if (K > 0 && P > 0 && prev_streams_.size() == H) {
        std::vector<float> cur_h = prev_streams_;
        std::int32_t cur_tok = pending_token;
        const std::uint32_t mtp_base = P - 1u;
        mtp_state.n_tokens = mtp_base;
        for (std::uint32_t i = 0; i < K; ++i) {
            const auto emb = weights.read_rows(
                "token_embd.weight", static_cast<std::uint64_t>(cur_tok), 1);
            cur_h = head_.forward_streams_cpu(cur_h, emb, mtp_base + i, mtp_state);
            if (i == 0u) step0_mtp_done = true;
            const auto mixed = head_.mix_head_cpu(cur_h);
            const auto logits = runner_.project_lm_head_from_hidden_f32(mixed);
            const std::int32_t d_tok = spec_argmax(logits);
            drafted.push_back(d_tok);
            cur_tok = d_tok;
        }
    }

    GreedyVerifyOutcome outcome;
    const std::uint32_t used_k = static_cast<std::uint32_t>(drafted.size());
    if (used_k == 0) {
        // K=0 fallback: single-token M=1 decode step.
        runner_.ensure_decode_pages(trunk_state, P + 1u);
        const std::int32_t one[1] = {pending_token};
        const auto logits = runner_.eval_logits_f32(one, trunk_state, P);
        outcome.accepted = 0;
        outcome.bonus_token = spec_argmax(logits);
        outcome.emitted.push_back(outcome.bonus_token);

        if (P > 0 && prev_streams_.size() == H && !step0_mtp_done) {
            mtp_state.n_tokens = P - 1u;
            const auto emb = weights.read_rows(
                "token_embd.weight", static_cast<std::uint64_t>(pending_token), 1);
            (void)head_.forward_streams_cpu(prev_streams_, emb, P - 1u, mtp_state);
        }
    } else {
        // 2. Snapshot pre-verify GDN + PLE state (#239) and run batched M=K+1 verify.
        auto& snap = runner_.rollback_snapshot();
        snap.ensure_for_state(trunk_state.prefix, trunk_state.ple_conv);
        snap.snapshot(trunk_state.prefix, trunk_state.ple_conv);

        batch_.clear();
        batch_.reserve(used_k + 1u);
        batch_.push_back(pending_token);
        batch_.insert(batch_.end(), drafted.begin(), drafted.end());

        runner_.ensure_decode_pages(trunk_state, P + used_k + 1u);
        runner_.eval_logits_and_streams_batch_f32(
            batch_, trunk_state, P, batch_streams_, batch_logits_);

        // 3. Exact greedy verification.
        outcome = verify_greedy_speculative_logits(drafted, batch_logits_, cfg.vocab_size);

        // 4. Rollback trunk state if any drafted token was rejected.
        if (outcome.accepted < used_k) {
            const std::uint32_t advance_n = outcome.accepted + 1u;
            snap.rollback_state_to(
                trunk_state, advance_n,
                [&](std::uint32_t adv) {
                    runner_.eval_chunk_only_f32(
                        std::span<const std::int32_t>(batch_.data(), adv),
                        trunk_state, P);
                });
            // Keep the exact verified stream at position P + accepted.
            const auto* srow = batch_streams_.data() +
                               static_cast<std::size_t>(outcome.accepted) * H;
            trunk_state.last_streams.assign(srow, srow + H);
        } else {
            snap.discard();
        }

        // 5. Re-align nextn KV cache to the trunk's exact Hyper-Connection streams
        //    over positions P-1 .. P+accepted-1 so future drafts stay prompt-aligned.
        //    Position P-1 (i=0) is skipped when Step 1 already computed it identically.
        if (P > 0 && prev_streams_.size() == H) {
            mtp_state.n_tokens = step0_mtp_done ? P : (P - 1u);
            const std::uint32_t start_i = step0_mtp_done ? 1u : 0u;
            for (std::uint32_t i = start_i; i <= outcome.accepted; ++i) {
                const float* h_ptr = (i == 0)
                                         ? prev_streams_.data()
                                         : (batch_streams_.data() +
                                            static_cast<std::size_t>(i - 1u) * H);
                const auto emb = weights.read_rows(
                    "token_embd.weight", static_cast<std::uint64_t>(batch_[i]), 1);
                (void)head_.forward_streams_cpu(
                    std::span<const float>(h_ptr, H), emb, P - 1u + i, mtp_state);
            }
        }
    }

    // 6. Update Expert Cache delta hit rate and adaptive K controller.
    const auto& cs_after = runner_.expert_cache_stats();
    const std::uint64_t d_hits = cs_after.hits - hits_before;
    const std::uint64_t d_misses = cs_after.misses - misses_before;
    const double hit_rate =
        (d_hits + d_misses > 0)
            ? static_cast<double>(d_hits) / static_cast<double>(d_hits + d_misses)
            : -1.0;
    prev_cache_hits_ = cs_after.hits;
    prev_cache_misses_ = cs_after.misses;

    const std::uint32_t next_k = controller_.observe(used_k, outcome.accepted, hit_rate);
    stats_.record_round(used_k, outcome.accepted,
                        static_cast<std::uint32_t>(outcome.emitted.size()),
                        /*is_fallback=*/used_k == 0, next_k);

    return outcome;
}

void Qwen4ExpSpeculativeSession::prefill_nextn(
    std::span<const std::int32_t> prompt_tokens,
    std::span<const float> prompt_streams,
    Qwen4ExpNextnMetalState& mtp_state) {
    const std::size_t H = static_cast<std::size_t>(runner_.config().hyper_connection_count) *
                          runner_.config().d_model;
    mtp_state.reset();
    if (prompt_tokens.size() < 2) return;
    if (prompt_streams.size() < prompt_tokens.size() * H) {
        throw std::invalid_argument(
            "Qwen4ExpSpeculativeSession::prefill_nextn: prompt_streams too small");
    }
    const auto& weights = runner_.weights();
    const auto formula = head_.formula();
    for (std::uint32_t pos = 0; pos + 1u < prompt_tokens.size(); ++pos) {
        const auto h_row = prompt_streams.subspan(static_cast<std::size_t>(pos) * H, H);
        const auto emb = weights.read_rows(
            "token_embd.weight",
            static_cast<std::uint64_t>(prompt_tokens[pos + 1u]), 1);
        (void)runner_.nextn_forward_streams_metal(h_row, emb, pos, mtp_state, formula);
    }
}

GreedyVerifyOutcome Qwen4ExpSpeculativeSession::step_greedy(
    std::int32_t pending_token,
    Qwen4ExpMetalState& trunk_state,
    Qwen4ExpNextnMetalState& mtp_state) {
    const auto& cfg = runner_.config();
    const auto& weights = runner_.weights();
    const auto formula = head_.formula();
    const std::size_t H = static_cast<std::size_t>(cfg.hyper_connection_count) * cfg.d_model;
    const std::uint32_t P = trunk_state.prefix.current_seq_len;
    const std::uint32_t avail = trunk_state.prefix.max_seq_len() > P
                                    ? (trunk_state.prefix.max_seq_len() - P)
                                    : 0u;
    if (avail == 0u) {
        throw std::invalid_argument(
            "Qwen4ExpSpeculativeSession::step_greedy: trunk state at capacity");
    }

    const std::uint32_t K = std::min<std::uint32_t>(
        controller_.current_k(),
        std::min<std::uint32_t>(avail - 1u, runner_.max_chunk_tokens() - 1u));

    const auto& cs_before = runner_.expert_cache_stats();
    const std::uint64_t hits_before = cs_before.hits;
    const std::uint64_t misses_before = cs_before.misses;

    prev_streams_.assign(trunk_state.last_streams.begin(), trunk_state.last_streams.end());

    // 1. Draft K tokens with Metal nextn body + fused hc_head + output.weight.
    //    Iteration i=0 writes mtp_state[P-1] with exact trunk streams prev_streams_
    //    and pending_token, so Step 5 reuses it without recomputing.
    std::vector<std::int32_t> drafted;
    drafted.reserve(K);
    bool step0_mtp_done = false;
    if (K > 0 && P > 0 && prev_streams_.size() == H) {
        std::vector<float> cur_h = prev_streams_;
        std::int32_t cur_tok = pending_token;
        const std::uint32_t mtp_base = P - 1u;
        mtp_state.n_tokens = mtp_base;
        for (std::uint32_t i = 0; i < K; ++i) {
            const auto emb = weights.read_rows(
                "token_embd.weight", static_cast<std::uint64_t>(cur_tok), 1);
            std::vector<float> next_h;
            const std::int32_t d_tok = runner_.nextn_predict_top1_metal(
                cur_h, emb, mtp_base + i, mtp_state, formula,
                (i + 1u < K) ? &next_h : nullptr, nullptr);
            if (i == 0u) step0_mtp_done = true;
            drafted.push_back(d_tok);
            cur_tok = d_tok;
            if (i + 1u < K) cur_h = std::move(next_h);
        }
    }

    GreedyVerifyOutcome outcome;
    const std::uint32_t used_k = static_cast<std::uint32_t>(drafted.size());
    if (used_k == 0) {
        runner_.ensure_decode_pages(trunk_state, P + 1u);
        const std::int32_t one[1] = {pending_token};
        const auto logits = runner_.eval_logits_f32(one, trunk_state, P);
        outcome.accepted = 0;
        outcome.bonus_token = spec_argmax(logits);
        outcome.emitted.push_back(outcome.bonus_token);

        if (P > 0 && prev_streams_.size() == H && !step0_mtp_done) {
            mtp_state.n_tokens = P - 1u;
            const auto emb = weights.read_rows(
                "token_embd.weight", static_cast<std::uint64_t>(pending_token), 1);
            (void)runner_.nextn_forward_streams_metal(prev_streams_, emb, P - 1u, mtp_state,
                                                      formula);
        }
    } else {
        auto& snap = runner_.rollback_snapshot();
        snap.ensure_for_state(trunk_state.prefix, trunk_state.ple_conv);
        snap.snapshot(trunk_state.prefix, trunk_state.ple_conv);

        batch_.clear();
        batch_.reserve(used_k + 1u);
        batch_.push_back(pending_token);
        batch_.insert(batch_.end(), drafted.begin(), drafted.end());

        runner_.ensure_decode_pages(trunk_state, P + used_k + 1u);
        runner_.eval_logits_and_streams_batch_f32(
            batch_, trunk_state, P, batch_streams_, batch_logits_);

        outcome = verify_greedy_speculative_logits(drafted, batch_logits_, cfg.vocab_size);

        if (outcome.accepted < used_k) {
            const std::uint32_t advance_n = outcome.accepted + 1u;
            snap.rollback_state_to(
                trunk_state, advance_n,
                [&](std::uint32_t adv) {
                    runner_.eval_chunk_only_f32(
                        std::span<const std::int32_t>(batch_.data(), adv),
                        trunk_state, P);
                });
            const auto* srow = batch_streams_.data() +
                               static_cast<std::size_t>(outcome.accepted) * H;
            trunk_state.last_streams.assign(srow, srow + H);
        } else {
            snap.discard();
        }

        // Reuse mtp_state[P-1] when Step 1 already computed it with exact trunk streams;
        // align only positions P .. P+accepted-1 once each.
        if (P > 0 && prev_streams_.size() == H) {
            mtp_state.n_tokens = step0_mtp_done ? P : (P - 1u);
            const std::uint32_t start_i = step0_mtp_done ? 1u : 0u;
            for (std::uint32_t i = start_i; i <= outcome.accepted; ++i) {
                const float* h_ptr = (i == 0)
                                         ? prev_streams_.data()
                                         : (batch_streams_.data() +
                                            static_cast<std::size_t>(i - 1u) * H);
                const auto emb = weights.read_rows(
                    "token_embd.weight", static_cast<std::uint64_t>(batch_[i]), 1);
                (void)runner_.nextn_forward_streams_metal(
                    std::span<const float>(h_ptr, H), emb, P - 1u + i, mtp_state, formula);
            }
        }
    }

    const auto& cs_after = runner_.expert_cache_stats();
    const std::uint64_t d_hits = cs_after.hits - hits_before;
    const std::uint64_t d_misses = cs_after.misses - misses_before;
    const double hit_rate =
        (d_hits + d_misses > 0)
            ? static_cast<double>(d_hits) / static_cast<double>(d_hits + d_misses)
            : -1.0;
    prev_cache_hits_ = cs_after.hits;
    prev_cache_misses_ = cs_after.misses;

    const std::uint32_t next_k = controller_.observe(used_k, outcome.accepted, hit_rate);
    stats_.record_round(used_k, outcome.accepted,
                        static_cast<std::uint32_t>(outcome.emitted.size()),
                        /*is_fallback=*/used_k == 0, next_k);

    return outcome;
}

Qwen4ExpHybridSpecSession::Qwen4ExpHybridSpecSession(Qwen4ExpMetalRunner& runner,
                                                     Qwen4ExpNextnHead& head,
                                                     const Qwen4ExpHybridSpecConfig& cfg)
    : runner_(runner)
    , head_(head)
    , cfg_(cfg)
    , drafter_(cfg.suffix)
    , controller_(cfg.adaptive) {
    draft_scratch_.resize(std::max<std::uint32_t>(1u, cfg_.max_draft_k));
}

void Qwen4ExpHybridSpecSession::reset_stats() noexcept {
    stats_ = {};
    controller_.reset();
}

void Qwen4ExpHybridSpecSession::seed_prompt(std::span<const std::int32_t> prompt_tokens) {
    drafter_.reset();
    drafter_.append(prompt_tokens);
}

void Qwen4ExpHybridSpecSession::prefill(std::span<const std::int32_t> prompt_tokens,
                                        std::span<const float> prompt_streams,
                                        Qwen4ExpNextnMetalState& mtp_state) {
    drafter_.reset();
    drafter_.append(prompt_tokens);

    const std::size_t H = static_cast<std::size_t>(runner_.config().hyper_connection_count) *
                          runner_.config().d_model;
    mtp_state.reset();
    if (prompt_tokens.size() < 2) return;
    if (prompt_streams.size() < prompt_tokens.size() * H) {
        throw std::invalid_argument(
            "Qwen4ExpHybridSpecSession::prefill: prompt_streams too small");
    }
    const auto& weights = runner_.weights();
    const auto formula = head_.formula();
    for (std::uint32_t pos = 0; pos + 1u < prompt_tokens.size(); ++pos) {
        const auto h_row = prompt_streams.subspan(static_cast<std::size_t>(pos) * H, H);
        const auto emb = weights.read_rows(
            "token_embd.weight",
            static_cast<std::uint64_t>(prompt_tokens[pos + 1u]), 1);
        (void)runner_.nextn_forward_streams_metal(h_row, emb, pos, mtp_state, formula);
    }
}

GreedyVerifyOutcome Qwen4ExpHybridSpecSession::step_greedy(
    std::int32_t pending_token,
    Qwen4ExpMetalState& trunk_state,
    Qwen4ExpNextnMetalState& mtp_state) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    const auto& cfg = runner_.config();
    const auto formula = head_.formula();
    const std::size_t H = static_cast<std::size_t>(cfg.hyper_connection_count) * cfg.d_model;
    const std::uint32_t P = trunk_state.prefix.current_seq_len;
    const std::uint32_t avail = trunk_state.prefix.max_seq_len() > P
                                    ? (trunk_state.prefix.max_seq_len() - P)
                                    : 0u;
    if (avail == 0u) {
        throw std::invalid_argument(
            "Qwen4ExpHybridSpecSession::step_greedy: trunk state at capacity");
    }

    const std::uint32_t max_k = std::min<std::uint32_t>(
        cfg_.max_draft_k,
        std::min<std::uint32_t>(avail - 1u, runner_.max_chunk_tokens() - 1u));
    const std::uint32_t K = std::min<std::uint32_t>(controller_.current_k(), max_k);

    const auto& cs_before = runner_.expert_cache_stats();
    const std::uint64_t hits_before = cs_before.hits;
    const std::uint64_t misses_before = cs_before.misses;

    prev_streams_.assign(trunk_state.last_streams.begin(), trunk_state.last_streams.end());
    drafter_.append(pending_token);

    // 1. Draft: try zero-RAM SuffixDrafter first (0 ms draft cost, bypasses
    //    Metal nextn completely on suffix hits). Fall back to Metal nextn MTP
    //    Head only on suffix misses.
    const auto draft_t0 = Clock::now();
    std::vector<std::int32_t> drafted;
    bool suffix_hit = false;
    bool step0_mtp_done = false;

    if (max_k > 0) {
        if (draft_scratch_.size() < max_k) draft_scratch_.resize(max_k);
        const std::size_t n_suffix = drafter_.draft(
            max_k, std::span<std::int32_t>(draft_scratch_.data(), max_k));
        if (n_suffix > 0) {
            suffix_hit = true;
            drafted.assign(draft_scratch_.begin(), draft_scratch_.begin() + n_suffix);
        }
    }

    if (!suffix_hit && K > 0 && P > 0 && prev_streams_.size() == H && runner_.has_nextn_body()) {
        drafted.reserve(K);
        std::vector<float> cur_h = prev_streams_;
        std::vector<float> emb(cfg.d_model);
        std::int32_t cur_tok = pending_token;
        const std::uint32_t mtp_base = P - 1u;
        mtp_state.n_tokens = mtp_base;
        for (std::uint32_t i = 0; i < K; ++i) {
            runner_.read_token_embd_row_f32(cur_tok, emb.data());
            std::vector<float> next_h;
            const std::int32_t d_tok = runner_.nextn_predict_top1_metal(
                cur_h, emb, mtp_base + i, mtp_state, formula,
                (i + 1u < K) ? &next_h : nullptr, nullptr);
            if (i == 0u) step0_mtp_done = true;
            ++stats_.nextn_draft_steps;
            drafted.push_back(d_tok);
            cur_tok = d_tok;
            if (i + 1u < K) cur_h = std::move(next_h);
        }
    }
    const auto draft_t1 = Clock::now();
    stats_.draft_ms += elapsed_ms(draft_t0, draft_t1);

    GreedyVerifyOutcome outcome;
    const std::uint32_t used_k = static_cast<std::uint32_t>(drafted.size());
    if (used_k == 0) {
        const auto ver_t0 = Clock::now();
        runner_.ensure_decode_pages(trunk_state, P + 1u);
        const std::int32_t one[1] = {pending_token};
        const auto top = runner_.eval_topk_f32(one, trunk_state, P, 1u);
        outcome.accepted = 0;
        outcome.bonus_token = top.empty() ? 0 : static_cast<std::int32_t>(top[0].token_id);
        outcome.emitted.push_back(outcome.bonus_token);
        const auto ver_t1 = Clock::now();
        stats_.verify_ms += elapsed_ms(ver_t0, ver_t1);
        ++stats_.fallback_rounds;

        if (P > 0 && prev_streams_.size() == H && !step0_mtp_done && runner_.has_nextn_body()) {
            mtp_state.n_tokens = P - 1u;
            std::vector<float> emb(cfg.d_model);
            runner_.read_token_embd_row_f32(pending_token, emb.data());
            (void)runner_.nextn_forward_streams_metal(prev_streams_, emb, P - 1u, mtp_state,
                                                      formula);
        }
    } else {
        if (suffix_hit) {
            ++stats_.suffix_hit_rounds;
        } else {
            ++stats_.nextn_draft_rounds;
        }

        batch_.clear();
        batch_.reserve(used_k + 1u);
        batch_.push_back(pending_token);
        batch_.insert(batch_.end(), drafted.begin(), drafted.end());

        // 2. Verify with no_admit=true (Prefill Staging Ring isolation) and
        //    record_replay=true (bounded <= 6 MiB ReplaySSM undo log).
        const auto ver_t0 = Clock::now();
        runner_.ensure_decode_pages(trunk_state, P + used_k + 1u);
        const auto greedy_tokens = runner_.eval_greedy_verify_batch(
            batch_, trunk_state, P, batch_streams_,
            /*no_admit=*/true, /*record_replay=*/true);
        outcome = verify_greedy_speculative_tokens(drafted, greedy_tokens);
        const auto ver_t1 = Clock::now();
        stats_.verify_ms += elapsed_ms(ver_t0, ver_t1);

        // 3. Roll back rejected suffix via GdnReplayRollback (no trunk replay).
        if (outcome.accepted < used_k) {
            const auto rb_t0 = Clock::now();
            runner_.rollback_replay_to(trunk_state, outcome.accepted + 1u);
            const auto* srow = batch_streams_.data() +
                               static_cast<std::size_t>(outcome.accepted) * H;
            trunk_state.last_streams.assign(srow, srow + H);
            const auto rb_t1 = Clock::now();
            stats_.rollback_ms += elapsed_ms(rb_t0, rb_t1);
            ++stats_.rollbacks;
        } else {
            runner_.replay_rollback().commit();
        }

        // 4. Admit ONLY accepted-prefix experts into Expert Cache with real
        //    weight streaming from storage.
        stats_.admitted_experts += runner_.admit_accepted_verify_experts(outcome.accepted + 1u);

        // 5. Commit accepted drafted tokens (not bonus; next call appends bonus).
        if (outcome.accepted > 0) {
            drafter_.append(std::span<const std::int32_t>(drafted.data(), outcome.accepted));
        }

        // 6. Keep Metal nextn KV state aligned for future suffix misses.
        if (P > 0 && prev_streams_.size() == H && runner_.has_nextn_body()) {
            mtp_state.n_tokens = step0_mtp_done ? P : (P - 1u);
            const std::uint32_t start_i = step0_mtp_done ? 1u : 0u;
            std::vector<float> emb(cfg.d_model);
            for (std::uint32_t i = start_i; i <= outcome.accepted; ++i) {
                const float* h_ptr = (i == 0)
                                         ? prev_streams_.data()
                                         : (batch_streams_.data() +
                                            static_cast<std::size_t>(i - 1u) * H);
                runner_.read_token_embd_row_f32(batch_[i], emb.data());
                (void)runner_.nextn_forward_streams_metal(
                    std::span<const float>(h_ptr, H), emb, P - 1u + i, mtp_state, formula);
            }
        }
    }

    const auto& cs_after = runner_.expert_cache_stats();
    const std::uint64_t d_hits = cs_after.hits - hits_before;
    const std::uint64_t d_misses = cs_after.misses - misses_before;
    const double hit_rate =
        (d_hits + d_misses > 0)
            ? static_cast<double>(d_hits) / static_cast<double>(d_hits + d_misses)
            : -1.0;

    (void)controller_.observe(used_k, outcome.accepted, hit_rate);
    ++stats_.rounds;
    stats_.drafted_tokens += used_k;
    stats_.accepted_tokens += outcome.accepted;
    stats_.emitted_tokens += static_cast<std::uint64_t>(outcome.emitted.size());

    return outcome;
}

} // namespace m1infer::core
