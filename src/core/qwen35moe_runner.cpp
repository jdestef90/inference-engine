#include <m1infer/core/quant_utils.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/core/warm_turn.hpp>

#include "qwen35_ane_executor.hpp"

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

// Slot-table pool id for a routed expert that is not resident. The GPU
// router finalize turns it into a miss flag instead of an invalid dispatch.
constexpr std::uint32_t kMoEInvalidPool = 0xFFFFFFFFu;
constexpr std::size_t kNoTopkSlots = static_cast<std::size_t>(-1);

} // namespace

HiddenStateTap::~HiddenStateTap() {
    release();
}

HiddenStateTap::HiddenStateTap(HiddenStateTap&& other) noexcept
    : ledger_(other.ledger_)
    , owned_buf_(std::move(other.owned_buf_))
    , reserved_bytes_(other.reserved_bytes_)
    , mtl_buffer_(other.mtl_buffer_)
    , host_ptr_(other.host_ptr_)
    , byte_offset_(other.byte_offset_)
    , max_tokens_(other.max_tokens_)
    , d_model_(other.d_model_)
    , captured_tokens_(other.captured_tokens_)
    , base_pos_(other.base_pos_)
    , needs_reseed_(other.needs_reseed_)
    , layer_ids_(std::move(other.layer_ids_))
    , layer_to_tap_(std::move(other.layer_to_tap_)) {
    other.ledger_ = nullptr;
    other.reserved_bytes_ = 0;
    other.mtl_buffer_ = nullptr;
    other.host_ptr_ = nullptr;
    other.byte_offset_ = 0;
    other.max_tokens_ = 0;
    other.d_model_ = 0;
    other.captured_tokens_ = 0;
    other.base_pos_ = 0;
    other.needs_reseed_ = false;
}

HiddenStateTap& HiddenStateTap::operator=(HiddenStateTap&& other) noexcept {
    if (this != &other) {
        release();
        ledger_ = other.ledger_;
        owned_buf_ = std::move(other.owned_buf_);
        reserved_bytes_ = other.reserved_bytes_;
        mtl_buffer_ = other.mtl_buffer_;
        host_ptr_ = other.host_ptr_;
        byte_offset_ = other.byte_offset_;
        max_tokens_ = other.max_tokens_;
        d_model_ = other.d_model_;
        captured_tokens_ = other.captured_tokens_;
        base_pos_ = other.base_pos_;
        needs_reseed_ = other.needs_reseed_;
        layer_ids_ = std::move(other.layer_ids_);
        layer_to_tap_ = std::move(other.layer_to_tap_);
        other.ledger_ = nullptr;
        other.reserved_bytes_ = 0;
        other.mtl_buffer_ = nullptr;
        other.host_ptr_ = nullptr;
        other.byte_offset_ = 0;
        other.max_tokens_ = 0;
        other.d_model_ = 0;
        other.captured_tokens_ = 0;
        other.base_pos_ = 0;
        other.needs_reseed_ = false;
    }
    return *this;
}

std::size_t HiddenStateTap::required_bytes(std::size_t num_taps, std::uint32_t max_tokens,
                                           std::uint32_t d_model) {
    return num_taps * static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(d_model) *
           sizeof(std::uint16_t);
}

void HiddenStateTap::set_layer_ids(std::span<const std::uint32_t> target_layer_ids) {
    if (target_layer_ids.empty()) {
        throw std::invalid_argument("HiddenStateTap: target_layer_ids must not be empty");
    }
    std::uint32_t max_layer = 0;
    for (const std::uint32_t id : target_layer_ids) {
        max_layer = std::max(max_layer, id);
    }
    std::vector<std::int32_t> mapping(static_cast<std::size_t>(max_layer) + 1u, -1);
    for (std::size_t i = 0; i < target_layer_ids.size(); ++i) {
        const std::uint32_t id = target_layer_ids[i];
        if (mapping[id] >= 0) {
            throw std::invalid_argument("HiddenStateTap: duplicate target layer id " +
                                        std::to_string(id));
        }
        mapping[id] = static_cast<std::int32_t>(i);
    }
    layer_ids_.assign(target_layer_ids.begin(), target_layer_ids.end());
    layer_to_tap_ = std::move(mapping);
}

void HiddenStateTap::allocate(MemoryLedger* ledger,
                              std::span<const std::uint32_t> target_layer_ids,
                              std::uint32_t max_tokens, std::uint32_t d_model) {
    release();
    if (max_tokens == 0 || d_model == 0) {
        throw std::invalid_argument("HiddenStateTap::allocate: max_tokens and d_model must be > 0");
    }
    set_layer_ids(target_layer_ids);
    const std::size_t bytes = required_bytes(layer_ids_.size(), max_tokens, d_model);
    std::uint64_t reserved = 0;
    if (ledger != nullptr) {
        reserved = ledger->reserve(page_align(bytes), LedgerCategory::Scratch);
    }
    try {
        owned_buf_ = metal::ZeroCopyBuffer(bytes);
    } catch (...) {
        if (ledger != nullptr && reserved > 0) {
            ledger->release(reserved, LedgerCategory::Scratch);
        }
        layer_ids_.clear();
        layer_to_tap_.clear();
        throw;
    }
    ledger_ = ledger;
    reserved_bytes_ = reserved;
    mtl_buffer_ = owned_buf_.native_buffer();
    host_ptr_ = static_cast<std::uint16_t*>(owned_buf_.contents());
    byte_offset_ = 0;
    max_tokens_ = max_tokens;
    d_model_ = d_model;
    captured_tokens_ = 0;
    base_pos_ = 0;
    needs_reseed_ = false;
}

void HiddenStateTap::attach_external(std::span<const std::uint32_t> target_layer_ids,
                                     std::uint32_t max_tokens, std::uint32_t d_model,
                                     void* mtl_buffer, std::uint16_t* host_ptr,
                                     std::size_t byte_offset, std::size_t byte_capacity) {
    release();
    if (max_tokens == 0 || d_model == 0) {
        throw std::invalid_argument(
            "HiddenStateTap::attach_external: max_tokens and d_model must be > 0");
    }
    if (mtl_buffer == nullptr || host_ptr == nullptr) {
        throw std::invalid_argument(
            "HiddenStateTap::attach_external: buffer pointers must not be null");
    }
    const std::size_t need = required_bytes(target_layer_ids.size(), max_tokens, d_model);
    if (byte_capacity < need) {
        throw std::invalid_argument(
            "HiddenStateTap::attach_external: buffer capacity smaller than required bytes");
    }
    set_layer_ids(target_layer_ids);
    mtl_buffer_ = mtl_buffer;
    host_ptr_ = host_ptr;
    byte_offset_ = byte_offset;
    max_tokens_ = max_tokens;
    d_model_ = d_model;
    captured_tokens_ = 0;
    base_pos_ = 0;
    needs_reseed_ = false;
}

void HiddenStateTap::release() {
    owned_buf_.release();
    if (ledger_ != nullptr && reserved_bytes_ > 0) {
        ledger_->release(reserved_bytes_, LedgerCategory::Scratch);
    }
    ledger_ = nullptr;
    reserved_bytes_ = 0;
    mtl_buffer_ = nullptr;
    host_ptr_ = nullptr;
    byte_offset_ = 0;
    max_tokens_ = 0;
    d_model_ = 0;
    captured_tokens_ = 0;
    base_pos_ = 0;
    needs_reseed_ = false;
    layer_ids_.clear();
    layer_to_tap_.clear();
}

std::int32_t HiddenStateTap::tap_index(std::uint32_t layer_idx) const noexcept {
    if (layer_idx >= layer_to_tap_.size()) {
        return -1;
    }
    return layer_to_tap_[layer_idx];
}

std::size_t HiddenStateTap::tap_byte_offset(std::uint32_t tap_idx) const noexcept {
    return byte_offset_ + static_cast<std::size_t>(tap_idx) * max_tokens_ * d_model_ *
                              sizeof(std::uint16_t);
}

const std::uint16_t* HiddenStateTap::layer_ptr_f16(std::uint32_t tap_idx) const {
    if (!configured() || tap_idx >= layer_ids_.size()) {
        throw std::out_of_range("HiddenStateTap::layer_ptr_f16: tap_idx out of range");
    }
    return host_ptr_ + static_cast<std::size_t>(tap_idx) * max_tokens_ * d_model_;
}

std::uint16_t* HiddenStateTap::mutable_layer_ptr_f16(std::uint32_t tap_idx) {
    if (!configured() || tap_idx >= layer_ids_.size()) {
        throw std::out_of_range("HiddenStateTap::mutable_layer_ptr_f16: tap_idx out of range");
    }
    return host_ptr_ + static_cast<std::size_t>(tap_idx) * max_tokens_ * d_model_;
}

std::span<const std::uint16_t> HiddenStateTap::row_f16(std::uint32_t tap_idx,
                                                       std::uint32_t token_row) const {
    if (!configured() || tap_idx >= layer_ids_.size() || token_row >= captured_tokens_) {
        throw std::out_of_range("HiddenStateTap::row_f16: index out of range");
    }
    const std::uint16_t* ptr = layer_ptr_f16(tap_idx) +
                               static_cast<std::size_t>(token_row) * d_model_;
    return std::span<const std::uint16_t>(ptr, d_model_);
}

std::vector<float> HiddenStateTap::row_f32(std::uint32_t tap_idx, std::uint32_t token_row) const {
    const auto src = row_f16(tap_idx, token_row);
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __fp16 h;
        std::memcpy(&h, &src[i], sizeof(h));
        out[i] = static_cast<float>(h);
    }
    return out;
}

Qwen35MoeRunner::Qwen35MoeRunner(const ExpertStreamedModelPool& pool, const Qwen35Config& cfg,
                                 MemoryLedger* ledger, const Qwen35MoeRunnerOptions& opts)
    : cfg_(cfg)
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
    , shared_event_(device_.handle())
    , prefetch_event_(device_.handle())
    , wave_sync_event_(device_.handle())
    , residency_(pool_->expert_cache(), pool_->elastic_staging())
    , phase_sampler_(kernels_)
    , max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , allocated_max_chunk_tokens_(std::max<std::uint32_t>(1, opts.max_chunk_tokens))
    , rollback_snapshot_(ledger)
    , replay_rollback_(ledger) {
    deferred_miss_decode_ = opts.deferred_miss_decode;
    pipeline_expert_io_ = opts.pipeline_expert_io;
    min_miss_free_tokens_ = opts.min_miss_free_tokens;
    if (const auto err = validate_moe_topk_config(opts.moe_topk)) {
        throw std::invalid_argument("Qwen35MoeRunner: " + *err);
    }
    moe_topk_ = opts.moe_topk;
    if (!cfg_.is_moe) {
        throw std::runtime_error("Qwen35MoeRunner: config is not qwen35moe");
    }
    if (pool.expert_count() != cfg_.n_experts) {
        throw std::runtime_error("Qwen35MoeRunner: expert count mismatch with weight pack");
    }
    // Per-layer expert layouts (quant types + slot offsets) are resolved
    // per layer below, as in Gemma4MoeRunner: layers may differ.

    token_embd_ = require_tensor(pool, "token_embd.weight");
    output_norm_ = require_tensor(pool, "output_norm.weight");
    output_weight_ = pool.find_tensor("output.weight") != nullptr
                         ? require_tensor(pool, "output.weight")
                         : token_embd_;

    layers_.resize(cfg_.n_layers);
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_[l];
        lw.layer_idx = l;
        lw.is_full_attention = cfg_.is_full_attention(l);
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.attn_norm = require_tensor(pool, p + "attn_norm.weight");
        lw.post_attention_norm = require_tensor(pool, p + "post_attention_norm.weight");
        lw.router = require_tensor(pool, p + "ffn_gate_inp.weight");
        lw.shexp_gate_inp = require_tensor(pool, p + "ffn_gate_inp_shexp.weight");
        lw.shexp_gate = require_tensor(pool, p + "ffn_gate_shexp.weight");
        lw.shexp_up = require_tensor(pool, p + "ffn_up_shexp.weight");
        lw.shexp_down = require_tensor(pool, p + "ffn_down_shexp.weight");
        if (!lw.is_full_attention) {
            lw.attn_qkv = require_tensor(pool, p + "attn_qkv.weight");
            lw.attn_gate = require_tensor(pool, p + "attn_gate.weight");
            lw.ssm_a = require_tensor(pool, p + "ssm_a");
            lw.ssm_dt_bias = require_tensor(pool, p + "ssm_dt.bias");
            if (cfg_.uses_fused_ssm_ba) {
                // Fused, group-interleaved [b0,b1,a0,a1] per GQA group.
                lw.ssm_ba = require_tensor(pool, p + "ssm_ba.weight");
            } else {
                lw.ssm_alpha = require_tensor(pool, p + "ssm_alpha.weight");
                lw.ssm_beta = require_tensor(pool, p + "ssm_beta.weight");
            }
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
        lw.expert_layout = pool.expert_layout(l);
    }

    // Scratch layout for the allocated chunk ceiling.
    const std::size_t M = allocated_max_chunk_tokens_;
    const auto ssm_cfg = cfg_.ssm_config();
    const std::size_t qkv_cols =
        std::max<std::size_t>(ssm_cfg.qkv_dim(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head * 2u);
    const std::size_t inner_cols =
        std::max<std::size_t>(ssm_cfg.inner_size(), static_cast<std::size_t>(cfg_.n_q_heads) * cfg_.d_head);
    const std::size_t kv_cols = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.d_head;
    const std::size_t f16 = 2;

    std::size_t cur = 0;
    off_hidden_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    off_norm_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    const std::size_t region_a = cur;
    off_qkv_ = cur; cur = align256(cur + M * qkv_cols * f16);
    off_q_ = cur; cur = align256(cur + M * inner_cols * f16);
    off_gate_ = cur; cur = align256(cur + M * inner_cols * f16);
    off_k_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_v_ = cur; cur = align256(cur + M * kv_cols * f16);
    off_alpha_ = cur; cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_beta_ = cur; cur = align256(cur + M * cfg_.ssm_time_step_rank * f16);
    off_attn_out_ = cur; cur = align256(cur + M * inner_cols * f16);
    (void)region_a;
    // FFN intermediates alias Region A (shared-expert gate/up).
    off_ffn_gate_ = off_qkv_;
    off_ffn_up_ = align256(off_ffn_gate_ + M * cfg_.shared_ff * f16);
    off_shared_out_ = cur; cur = align256(cur + M * cfg_.d_model * f16);
    // Sized for FP32 so Mode-A partial-wave accumulation avoids intermediate
    // FP16 rounding before draining once into FP16 off_hidden_ (#305).
    off_moe_out_ = cur; cur = align256(cur + M * cfg_.d_model * sizeof(float));
    off_moe_out2_ = cur; cur = align256(cur + M * cfg_.d_model * sizeof(float));
    off_router_logits_ = cur; cur = align256(cur + M * cfg_.n_experts * sizeof(float));
    off_router_candidates_ = cur;
    cur = align256(cur + 256u * sizeof(metal::TopKCandidate));
    off_shexp_scalar_ = cur; cur = align256(cur + M * sizeof(float));
    off_topk_ids_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_topk_weights_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(float));
    off_topk_slots_ = cur;
    cur = align256(cur + M * cfg_.top_k_experts * sizeof(metal::MoEExpertSlot));
    off_miss_flag_ = cur; cur = align256(cur + 16u);
    // Double-buffered wave metadata so Wave 1 and Wave 2 can both be encoded
    // on the CPU without waiting for Wave 1's GPU read to finish (#277).
    for (int w = 0; w < 2; ++w) {
        off_wave_ids_[w] = cur;
        cur = align256(cur + cfg_.top_k_experts * sizeof(std::uint32_t));
        off_wave_weights_[w] = cur;
        cur = align256(cur + cfg_.top_k_experts * sizeof(float));
    }
    off_prefill_wave_ids_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_prefill_wave2_ids_ = cur; cur = align256(cur + M * cfg_.top_k_experts * sizeof(std::uint32_t));
    off_slot_table_ = cur;
    // Ping-pong: layer l+1 prepares its table while layer l's deferred MoE
    // encoder may still be reading the other one.
    cur = align256(cur + 2u * cfg_.n_experts * sizeof(metal::MoEExpertSlot));
    // Separate slot table for Wave 2 miss-layer decode so Wave 2 never
    // overwrites the slot table Wave 1 is still reading (#277).
    off_wave2_slot_table_ = cur;
    cur = align256(cur + cfg_.n_experts * sizeof(metal::MoEExpertSlot));
    // Deferred-miss decode (#123): one slot table, id/weight row and miss flag
    // per layer, so a single command buffer can carry the whole token and the
    // host reads them all after one wait.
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
    slot_mirror_.assign(static_cast<std::size_t>(cfg_.n_layers) * cfg_.n_experts,
                        metal::MoEExpertSlot{kMoEInvalidPool, 0u});
    {
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                if (const auto slot = residency_.peek_slot(l, e); slot.has_value()) {
                    slot_mirror_[static_cast<std::size_t>(l) * cfg_.n_experts + e] = {0u, *slot};
                }
            }
        }
        slot_mirror_hook_id_ = residency_.add_slot_change_hook(
            [this](std::uint64_t key, std::uint32_t slot, bool resident) {
                const auto layer = static_cast<std::uint32_t>(key >> 32);
                const auto expert = static_cast<std::uint32_t>(key & 0xffffffffu);
                if (layer < cfg_.n_layers && expert < cfg_.n_experts) {
                    slot_mirror_[static_cast<std::size_t>(layer) * cfg_.n_experts + expert] =
                        resident ? metal::MoEExpertSlot{0u, slot}
                                 : metal::MoEExpertSlot{kMoEInvalidPool, 0u};
                }
            });
    }
    if (ledger_ != nullptr) {
        scratch_reserved_ = ledger_->reserve(page_align(scratch_.size()), LedgerCategory::Scratch);
    }
    ane_executor_ = std::make_unique<Qwen35AneExecutor>(cfg_, ledger_);
}

void Qwen35MoeRunner::attach_ane_layer(std::uint32_t layer_idx, std::uint32_t bucket_tokens,
                                       const std::string& model_path, bool is_proj_only) {
    ane_executor_->attach_layer(layer_idx, bucket_tokens, model_path, is_proj_only);
}

bool Qwen35MoeRunner::load_ane_bundle(const AneBundleManifest& manifest,
                                      const std::filesystem::path& bundle_dir,
                                      std::string* error_out) {
    return ane_executor_->load_bundle(manifest, bundle_dir, error_out);
}

bool Qwen35MoeRunner::has_ane_layer(std::uint32_t layer_idx) const {
    return ane_executor_ && ane_executor_->has_layer(layer_idx);
}

std::uint32_t Qwen35MoeRunner::ane_layer_count() const {
    return ane_executor_ ? ane_executor_->layer_count() : 0u;
}

std::uint64_t Qwen35MoeRunner::ane_bundle_bytes() const {
    return ane_executor_ ? ane_executor_->bundle_bytes() : 0u;
}

std::uint64_t Qwen35MoeRunner::ane_bundle_reserved_bytes() const {
    return ane_executor_ ? ane_executor_->bundle_reserved_bytes() : 0u;
}

std::uint64_t Qwen35MoeRunner::ane_surface_reserved_bytes() const {
    return ane_executor_ ? ane_executor_->surface_reserved_bytes() : 0u;
}

void Qwen35MoeRunner::clear_ane_layers() {
    if (ane_executor_) {
        ane_executor_->clear();
    }
}

void Qwen35MoeRunner::ensure_wy_scratch(std::uint32_t n_tokens) {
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
        std::uint64_t new_reserved = 0;
        if (ledger_ != nullptr) {
            new_reserved = ledger_->reserve(page_align(wy_bytes), LedgerCategory::Scratch);
        }
        try {
            wy_scratch_ = metal::ZeroCopyBuffer(wy_bytes);
        } catch (...) {
            if (ledger_ != nullptr && new_reserved > 0) {
                ledger_->release(new_reserved, LedgerCategory::Scratch);
            }
            throw;
        }
        wy_scratch_reserved_ = new_reserved;
    }
}

Qwen35MoeRunner::~Qwen35MoeRunner() {
    clear_ane_layers();
    residency_.remove_slot_change_hook(slot_mirror_hook_id_);
    // An in-flight expert batch holds a callback into this runner and targets
    // the staging ring: it must finish before the scratch/event go away.
    try {
        drain_prefetch();
        drain_pending_io();
        drain_pending_admits();
    } catch (...) {
    }
    rollback_snapshot_.release();
    replay_rollback_.release();
    scratch_.release();
    wy_scratch_.release();
    verify_lm_buf_.release();
    if (ledger_ != nullptr && verify_lm_reserved_ > 0) {
        ledger_->release(verify_lm_reserved_, LedgerCategory::Scratch);
        verify_lm_reserved_ = 0;
    }
    if (ledger_ != nullptr && wy_scratch_reserved_ > 0) {
        ledger_->release(wy_scratch_reserved_, LedgerCategory::Scratch);
        wy_scratch_reserved_ = 0;
    }
    if (ledger_ != nullptr && scratch_reserved_ > 0) {
        ledger_->release(scratch_reserved_, LedgerCategory::Scratch);
        scratch_reserved_ = 0;
    }
}

void Qwen35MoeRunner::set_max_chunk_tokens(std::uint32_t chunk_tokens) {
    if (chunk_tokens == 0 || chunk_tokens > allocated_max_chunk_tokens_) {
        throw std::invalid_argument(
            "Qwen35MoeRunner::set_max_chunk_tokens: must be in [1, allocated_max_chunk_tokens]");
    }
    max_chunk_tokens_ = chunk_tokens;
}

ActivePrefixState Qwen35MoeRunner::create_prefix_state(std::uint32_t max_seq_len,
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

void Qwen35MoeRunner::run_lm_head(void* cmd_buf, std::uint32_t token_row_idx) {
    const std::size_t row_off =
        off_hidden_ + static_cast<std::size_t>(token_row_idx) * cfg_.d_model * sizeof(std::uint16_t);
    if (can_fuse_rmsnorm_linear(&output_weight_, 1, 1u)) {
        encode_rmsnorm_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), row_off,
                              output_norm_, nullptr, 0, scratch_.native_buffer(), off_logits_, 1,
                              cfg_.rms_norm_eps, 0.0f, 1.0f, true, false, true, false, true, false);
    } else {
        kernels_.encode_rmsnorm(cmd_buf, scratch_.native_buffer(), row_off, output_norm_.mtl_buffer,
                                output_norm_.offset, scratch_.native_buffer(), off_norm_, 1,
                                cfg_.d_model, cfg_.rms_norm_eps, 0.0f, true, false, true);
        encode_linear(kernels_, cmd_buf, output_weight_, scratch_.native_buffer(), off_norm_,
                      scratch_.native_buffer(), off_logits_, 1, true, false);
    }
}

void Qwen35MoeRunner::run_attn_phase(void* cmd_buf, const LayerView& lw, ActivePrefixState& state,
                                     const ActivationChunk& act, bool gpu_router,
                                     const RouterBuffers& rb, std::uint32_t check_active_k,
                                     bool skip_gdn) {
    const std::uint32_t M = act.n_tokens;
    const bool prefill_math = act.prefill_math;
    void* sb = scratch_.native_buffer();
    void* x_buf = act.mtl_buffer;
    const std::size_t x_off = act.offset;

    if (skip_gdn) {
        // ANE executor already ran pre-SSM RMSNorm, GDN projections, GDN recurrence,
        // and ssm_out residual add; proceed straight to post_attention_norm + MoE FFN.
    } else if (!lw.is_full_attention) {
        const TensorSlice ssm_fused_ws[3] = {lw.attn_qkv, lw.attn_gate, lw.ssm_ba};
        const TensorSlice ssm_split_ws[4] = {lw.attn_qkv, lw.attn_gate, lw.ssm_alpha, lw.ssm_beta};
        const bool fuse_attn_norm =
            cfg_.uses_fused_ssm_ba
                ? can_fuse_rmsnorm_linear(ssm_fused_ws, 3, M, prefill_math)
                : can_fuse_rmsnorm_linear(ssm_split_ws, 4, M, prefill_math);
        if (fuse_attn_norm) {
            encode_rmsnorm_linear(kernels_, cmd_buf, lw.attn_qkv, x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, off_qkv_, M, cfg_.rms_norm_eps);
            encode_rmsnorm_linear(kernels_, cmd_buf, lw.attn_gate, x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, off_gate_, M, cfg_.rms_norm_eps);
            if (cfg_.uses_fused_ssm_ba) {
                encode_rmsnorm_linear(kernels_, cmd_buf, lw.ssm_ba, x_buf, x_off, lw.attn_norm,
                                      nullptr, 0, sb, off_attn_out_, M, cfg_.rms_norm_eps);
                kernels_.encode_barrier_if_concurrent(cmd_buf);
                const auto ssm = cfg_.ssm_config();
                kernels_.encode_deinterleave_q_gate(cmd_buf, sb, off_attn_out_, sb, off_beta_, sb,
                                                   off_alpha_, M, ssm.n_k_heads, 2, true);
            } else {
                encode_rmsnorm_linear(kernels_, cmd_buf, lw.ssm_alpha, x_buf, x_off, lw.attn_norm,
                                      nullptr, 0, sb, off_alpha_, M, cfg_.rms_norm_eps);
                encode_rmsnorm_linear(kernels_, cmd_buf, lw.ssm_beta, x_buf, x_off, lw.attn_norm,
                                      nullptr, 0, sb, off_beta_, M, cfg_.rms_norm_eps);
            }
        } else {
            kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.attn_norm.mtl_buffer,
                                    lw.attn_norm.offset, sb, off_norm_, M, cfg_.d_model,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true);
            kernels_.encode_barrier_if_concurrent(cmd_buf);
            {
                const TensorSlice ws[2] = {lw.attn_qkv, lw.attn_gate};
                const std::size_t ys[2] = {off_qkv_, off_gate_};
                encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, M, true, true,
                                    prefill_math);
            }
            if (cfg_.uses_fused_ssm_ba) {
                // One fused linear into [M, 2*n_v], then split the per-group
                // [b0,b1,a0,a1] layout into natural-order beta/alpha. off_attn_out_
                // is a safe staging area: it is only written by the GDN op below.
                encode_linear(kernels_, cmd_buf, lw.ssm_ba, sb, off_norm_, sb, off_attn_out_, M,
                              true, true, prefill_math);
                kernels_.encode_barrier_if_concurrent(cmd_buf);
                const auto ssm = cfg_.ssm_config();
                kernels_.encode_deinterleave_q_gate(cmd_buf, sb, off_attn_out_, sb, off_beta_, sb,
                                                   off_alpha_, M, ssm.n_k_heads, 2, true);
            } else {
                encode_linear(kernels_, cmd_buf, lw.ssm_alpha, sb, off_norm_, sb, off_alpha_, M,
                              true, true, prefill_math);
                encode_linear(kernels_, cmd_buf, lw.ssm_beta, sb, off_norm_, sb, off_beta_, M, true,
                              true, prefill_math);
            }
        }
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        const std::size_t ssm_idx = state.layer_state_index[lw.layer_idx];
        auto& ssm_state = state.ssm_states[ssm_idx];
        ensure_wy_scratch(M);
        if (record_replay_ && replay_rollback_.has_record()) {
            const auto undo = replay_rollback_.layer_undo_slice(static_cast<std::uint32_t>(ssm_idx));
            const auto extra = replay_rollback_.layer_qkv_extra_slice(static_cast<std::uint32_t>(ssm_idx));
            gdn_.forward_verify_record(
                cmd_buf, cfg_.ssm_config(), sb, off_qkv_, sb, off_alpha_, sb, off_beta_, sb,
                off_gate_, lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset, lw.ssm_a.mtl_buffer,
                lw.ssm_a.offset, lw.ssm_dt_bias.mtl_buffer, lw.ssm_dt_bias.offset,
                lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset, ssm_state, sb, off_attn_out_, M,
                undo.buffer, undo.k_offset, undo.delta_offset, undo.g_offset,
                nullptr, 0, 0, extra.buffer, extra.offset);
        } else {
            gdn_.forward_offset(cmd_buf, cfg_.ssm_config(), sb, off_qkv_, sb, off_alpha_, sb,
                                off_beta_, sb, off_gate_, lw.ssm_conv1d.mtl_buffer, lw.ssm_conv1d.offset,
                                lw.ssm_a.mtl_buffer, lw.ssm_a.offset, lw.ssm_dt_bias.mtl_buffer,
                                lw.ssm_dt_bias.offset, lw.ssm_norm.mtl_buffer, lw.ssm_norm.offset,
                                ssm_state, sb, off_attn_out_, M,
                                wy_scratch_.native_buffer(), 0, wy_scratch_.size());
        }
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        encode_linear_add(kernels_, cmd_buf, lw.ssm_out, sb, off_attn_out_, x_buf, x_off,
                          sb, off_norm_, M, true, true, prefill_math);
    } else {
        const TensorSlice qkv_ws[3] = {lw.attn_q, lw.attn_k, lw.attn_v};
        if (can_fuse_rmsnorm_linear(qkv_ws, 3, M, prefill_math)) {
            encode_rmsnorm_linear(kernels_, cmd_buf, lw.attn_q, x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, off_qkv_, M, cfg_.rms_norm_eps);
            encode_rmsnorm_linear(kernels_, cmd_buf, lw.attn_k, x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, off_k_, M, cfg_.rms_norm_eps);
            encode_rmsnorm_linear(kernels_, cmd_buf, lw.attn_v, x_buf, x_off, lw.attn_norm,
                                  nullptr, 0, sb, off_v_, M, cfg_.rms_norm_eps);
        } else {
            kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.attn_norm.mtl_buffer,
                                    lw.attn_norm.offset, sb, off_norm_, M, cfg_.d_model,
                                    cfg_.rms_norm_eps, 0.0f, true, false, true);
            kernels_.encode_barrier_if_concurrent(cmd_buf);
            encode_linear(kernels_, cmd_buf, lw.attn_q, sb, off_norm_, sb, off_qkv_, M, true, true,
                          prefill_math);
            encode_linear(kernels_, cmd_buf, lw.attn_k, sb, off_norm_, sb, off_k_, M, true, true,
                          prefill_math);
            encode_linear(kernels_, cmd_buf, lw.attn_v, sb, off_norm_, sb, off_v_, M, true, true,
                          prefill_math);
        }
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        kernels_.encode_deinterleave_q_gate(cmd_buf, sb, off_qkv_, sb, off_q_, sb, off_gate_, M,
                                            cfg_.n_q_heads, cfg_.d_head, true);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        kernels_.encode_rmsnorm(cmd_buf, sb, off_q_, lw.attn_q_norm.mtl_buffer,
                                lw.attn_q_norm.offset, sb, off_q_, M * cfg_.n_q_heads, cfg_.d_head,
                                cfg_.rms_norm_eps, 0.0f, true, false, true);
        kernels_.encode_rmsnorm(cmd_buf, sb, off_k_, lw.attn_k_norm.mtl_buffer,
                                lw.attn_k_norm.offset, sb, off_k_, M * cfg_.n_kv_heads, cfg_.d_head,
                                cfg_.rms_norm_eps, 0.0f, true, false, true);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        kernels_.encode_rope(cmd_buf, sb, off_q_, sb, off_q_, nullptr, 0, M, cfg_.n_q_heads,
                             cfg_.d_head, cfg_.rope_rot_dim, act.start_pos, cfg_.rope_freq_base,
                             1.0f, true, true);
        kernels_.encode_rope(cmd_buf, sb, off_k_, sb, off_k_, nullptr, 0, M, cfg_.n_kv_heads,
                             cfg_.d_head, cfg_.rope_rot_dim, act.start_pos, cfg_.rope_freq_base,
                             1.0f, true, true);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        const std::size_t kv_idx = state.layer_state_index[lw.layer_idx];
        auto& kv = state.attn_kv[kv_idx];
        const std::uint32_t kv_len = act.start_pos + M;
        paged_attn_.append_kv_offset(cmd_buf, state.attn_cfg, sb, off_k_, sb, off_v_, kv.k_buf(),
                                     kv.v_buf(), state.page_table_buf.native_buffer(),
                                     act.start_pos, M);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        paged_attn_.forward_offset_split_auto(
            cmd_buf, state.attn_cfg, sb, off_q_, kv.k_buf(), kv.v_buf(),
            state.page_table_buf.native_buffer(), sb, off_attn_out_, act.start_pos, M, kv_len,
            prefill_math);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        kernels_.encode_sigmoid_mul(cmd_buf, sb, off_attn_out_, sb, off_gate_, sb, off_attn_out_,
                                    M * cfg_.n_q_heads * cfg_.d_head, true);
        kernels_.encode_barrier_if_concurrent(cmd_buf);
        encode_linear_add(kernels_, cmd_buf, lw.attn_output, sb, off_attn_out_, x_buf, x_off,
                          sb, off_norm_, M, true, true, prefill_math);
    }

    // Post-attention norm + router logits (residual already fused above).
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    kernels_.encode_rmsnorm(cmd_buf, x_buf, x_off, lw.post_attention_norm.mtl_buffer,
                            lw.post_attention_norm.offset, sb, off_norm_, M, cfg_.d_model,
                            cfg_.rms_norm_eps, 0.0f, true, false, true);
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    const bool can_fuse_router =
        gpu_router && cfg_.n_experts <= 512u && cfg_.top_k_experts <= 16u && M <= 8u &&
        (lw.router.qtype == metal::QuantType::F32 || lw.router.qtype == metal::QuantType::F16);
    if (can_fuse_router) {
        moe_kernels_.encode_router_fused(
            cmd_buf, lw.router.mtl_buffer, lw.router.offset, sb, off_norm_, sb, rb.slot_table,
            sb, rb.topk_ids, sb, rb.topk_weights, sb, rb.topk_slots, sb, rb.miss_flag,
            /*out_logits_buf=*/sb, /*out_logits_offset=*/off_router_logits_,
            M, cfg_.n_experts, cfg_.d_model, cfg_.top_k_experts, /*renormalize=*/true,
            check_active_k, /*x_is_f16=*/true,
            /*w_is_f16=*/lw.router.qtype == metal::QuantType::F16, /*logit_scale=*/1.0f);
        encode_linear(kernels_, cmd_buf, lw.shexp_gate_inp, sb, off_norm_, sb, off_shexp_scalar_, M,
                      true, false, prefill_math);
    } else {
        encode_linear(kernels_, cmd_buf, lw.router, sb, off_norm_, sb, off_router_logits_, M, true,
                      false, prefill_math);
        encode_linear(kernels_, cmd_buf, lw.shexp_gate_inp, sb, off_norm_, sb, off_shexp_scalar_, M,
                      true, false, prefill_math);
        if (gpu_router) {
            // Router top-k and expert row-offset resolution stay on the GPU, so a
            // fully cache-hit layer never reads router logits back to the host and
            // batched verify (M = 2..8) uses bitwise-identical routing to M = 1.
            kernels_.encode_barrier(cmd_buf);
            const std::size_t n_exp = cfg_.n_experts;
            const std::size_t top_k = cfg_.top_k_experts;
            for (std::uint32_t t = 0; t < M; ++t) {
                if (t > 0u) {
                    kernels_.encode_barrier(cmd_buf);
                }
                const std::size_t logits_off_t =
                    off_router_logits_ + static_cast<std::size_t>(t) * n_exp * sizeof(float);
                kernels_.encode_topk(cmd_buf, sb, logits_off_t, sb, off_router_candidates_, sb,
                                     off_topk_scratch_, cfg_.n_experts, cfg_.top_k_experts, false);
                kernels_.encode_barrier_if_concurrent(cmd_buf);
                moe_kernels_.encode_router_finalize(
                    cmd_buf, sb, off_router_candidates_, sb, logits_off_t, sb, rb.slot_table,
                    sb, rb.topk_ids + static_cast<std::size_t>(t) * top_k * sizeof(std::uint32_t),
                    sb, rb.topk_weights + static_cast<std::size_t>(t) * top_k * sizeof(float),
                    sb, rb.topk_slots + static_cast<std::size_t>(t) * top_k * sizeof(metal::MoEExpertSlot),
                    sb, rb.miss_flag, cfg_.n_experts, cfg_.top_k_experts, /*renormalize=*/true,
                    check_active_k);
            }
        }
    }
}

void Qwen35MoeRunner::run_shared_expert(void* cmd_buf, const LayerView& lw, std::uint32_t tokens,
                                        bool prefill_math) {
    void* sb = scratch_.native_buffer();
    {
        const TensorSlice ws[2] = {lw.shexp_gate, lw.shexp_up};
        const std::size_t ys[2] = {off_ffn_gate_, off_ffn_up_};
        encode_linear_multi(kernels_, cmd_buf, ws, ys, 2, sb, sb, off_norm_, tokens, true, true,
                            prefill_math);
    }
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    kernels_.encode_swiglu(cmd_buf, sb, off_ffn_gate_, sb, off_ffn_up_, sb, off_ffn_gate_,
                           tokens * cfg_.shared_ff, true);
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    encode_linear(kernels_, cmd_buf, lw.shexp_down, sb, off_ffn_gate_, sb, off_shared_out_,
                  tokens, true, true, prefill_math);
    kernels_.encode_barrier_if_concurrent(cmd_buf);
    kernels_.encode_row_sigmoid_scale_mul(cmd_buf, sb, off_shared_out_, sb, off_shexp_scalar_, sb,
                                          off_shared_out_, tokens, cfg_.d_model, true);
}

void Qwen35MoeRunner::encode_layer_moe(void* cmd, const LayerView& lw, std::uint32_t token_begin,
                                       std::uint32_t token_count, std::uint32_t topk,
                                       std::size_t ids_off, std::size_t weights_off,
                                       std::size_t moe_out_off, std::uint32_t ring_side,
                                       std::size_t slot_table_off, std::size_t slots_off,
                                       bool force_prefill, bool out_is_f16,
                                       bool staging_is_soa) {
    void* sb = scratch_.native_buffer();
    moe_kernels_.encode_moe_forward(
        cmd, to_metal_quant(lw.expert_layout.gate_type),
        to_metal_quant(lw.expert_layout.down_type), metal::MoEActivation::SwiGLU,
        pool_->expert_cache_buffer().native_buffer(), 0,
        pool_->staging_ring_buffer().native_buffer(),
        active_ring_side_offset(ring_side), sb,
        slot_table_off, pool_->slot_stride_bytes(), lw.expert_layout.gate_offset,
        lw.expert_layout.up_offset, lw.expert_layout.down_offset, nullptr, 0, sb,
        off_norm_ + static_cast<std::size_t>(token_begin) * cfg_.d_model * sizeof(std::uint16_t),
        sb, ids_off, sb, weights_off, sb, moe_out_off, sb, off_moe_scratch_, token_count,
        cfg_.n_experts, topk, cfg_.d_model, cfg_.expert_ff, true, out_is_f16,
        slots_off == kNoTopkSlots ? nullptr : sb, slots_off == kNoTopkSlots ? 0 : slots_off,
        force_prefill, pool_->soa_repack_enabled(), /*skip_reduce=*/false,
        /*reduce_ids_buf=*/nullptr, /*reduce_ids_offset=*/0, staging_is_soa);
}

void Qwen35MoeRunner::encode_residual_adds(void* cmd, std::uint32_t chunk_n, bool add_moe_out,
                                           bool add_moe_out2) {
    void* sb = scratch_.native_buffer();
    const std::uint32_t count = chunk_n * cfg_.d_model;
    if (add_moe_out) {
        kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_moe_out_, sb, off_hidden_,
                                     count, 1.0f, true);
        kernels_.encode_barrier_if_concurrent(cmd);
    }
    if (add_moe_out2) {
        kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_moe_out2_, sb, off_hidden_,
                                     count, 1.0f, true);
        kernels_.encode_barrier_if_concurrent(cmd);
    }
    kernels_.encode_residual_add(cmd, sb, off_hidden_, sb, off_shared_out_, sb, off_hidden_,
                                 count, 1.0f, true);
}

void Qwen35MoeRunner::encode_hidden_tap_copy(void* enc, std::uint32_t layer_idx,
                                             std::uint32_t chunk_n) {
    if (!capture_tap_ || hidden_tap_ == nullptr || !hidden_tap_->configured()) {
        return;
    }
    const std::int32_t tap_idx = hidden_tap_->tap_index(layer_idx);
    if (tap_idx < 0) {
        return;
    }
    const std::uint32_t keep = std::min(chunk_n, hidden_tap_->max_tokens());
    const std::uint32_t src_row = chunk_n - keep;
    const std::size_t src_off =
        off_hidden_ + static_cast<std::size_t>(src_row) * cfg_.d_model * sizeof(std::uint16_t);
    const std::size_t dst_off = hidden_tap_->tap_byte_offset(static_cast<std::uint32_t>(tap_idx));
    void* sb = scratch_.native_buffer();
    kernels_.encode_barrier(enc);
    kernels_.encode_residual_add(enc, sb, src_off, sb, src_off, hidden_tap_->mtl_buffer(), dst_off,
                                 keep * cfg_.d_model, 0.0f, /*io_is_f16=*/true);
}

void Qwen35MoeRunner::build_slot_table_from_cache(std::uint32_t layer, std::size_t table_off) {
    auto* table = reinterpret_cast<metal::MoEExpertSlot*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + table_off);
    std::memcpy(table, slot_mirror_.data() + static_cast<std::size_t>(layer) * cfg_.n_experts,
                static_cast<std::size_t>(cfg_.n_experts) * sizeof(metal::MoEExpertSlot));
}

// True when every expert of every layer is resident, so an optimistic decode
// pass cannot miss and needs neither a state snapshot nor a fallback.
bool Qwen35MoeRunner::all_experts_resident() const {
    // Decode asks this every token: the cache cannot hold all experts unless it
    // has at least that many slots, so reject in O(1) before the full scan.
    if (static_cast<std::uint64_t>(residency_.resident_count()) <
        static_cast<std::uint64_t>(cfg_.n_layers) * cfg_.n_experts) {
        return false;
    }
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            if (!residency_.contains(l, e)) {
                return false;
            }
        }
    }
    return true;
}

Qwen35MoeRunner::RouterBuffers Qwen35MoeRunner::classic_router_buffers(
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

Qwen35MoeRunner::RouterBuffers Qwen35MoeRunner::deferred_router_buffers(
    std::uint32_t layer) const {
    RouterBuffers rb;
    rb.slot_table = off_layer_slot_tables_ + static_cast<std::size_t>(layer) * cfg_.n_experts *
                                              sizeof(metal::MoEExpertSlot);
    rb.topk_ids = off_layer_topk_ids_ +
                  static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(std::uint32_t);
    rb.topk_weights = off_layer_topk_weights_ +
                      static_cast<std::size_t>(layer) * cfg_.top_k_experts * sizeof(float);
    // Shared: the finalize writes it and the same layer's MoE reads it, with a
    // barrier before the next layer overwrites it.
    rb.topk_slots = off_topk_slots_;
    rb.miss_flag = off_layer_miss_flags_ + static_cast<std::size_t>(layer) * 16u;
    return rb;
}

void Qwen35MoeRunner::snapshot_ssm_state(const ActivePrefixState& state) {
    ssm_snapshot_.resize(state.ssm_states.size());
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& ssm = state.ssm_states[i];
        auto& blob = ssm_snapshot_[i];
        blob.resize(ssm.conv_bytes() + ssm.ssm_bytes());
        std::memcpy(blob.data(), ssm.conv_ptr(), ssm.conv_bytes());
        std::memcpy(blob.data() + ssm.conv_bytes(), ssm.ssm_ptr(), ssm.ssm_bytes());
    }
}

void Qwen35MoeRunner::restore_ssm_state(ActivePrefixState& state) {
    for (std::size_t i = 0; i < state.ssm_states.size() && i < ssm_snapshot_.size(); ++i) {
        auto& ssm = state.ssm_states[i];
        const auto& blob = ssm_snapshot_[i];
        std::memcpy(ssm.conv_ptr(), blob.data(), ssm.conv_bytes());
        std::memcpy(ssm.ssm_ptr(), blob.data() + ssm.conv_bytes(), ssm.ssm_bytes());
    }
}

ExpertStreamer::Batch Qwen35MoeRunner::submit_expert_loads(std::uint32_t layer,
                                                           const std::vector<ExpertLoadItem>& items,
                                                           std::uint32_t ring_side,
                                                           bool high_priority,
                                                           std::function<void(bool)> on_complete) {
    std::vector<ExpertStreamer::Job> jobs;
    const auto& pack = pool_->weight_pack();
    const std::uint64_t side_base = active_ring_side_offset(ring_side);
    auto* cache_base = static_cast<std::uint8_t*>(pool_->expert_cache_buffer().contents());
    auto* ring_base = static_cast<std::uint8_t*>(pool_->staging_ring_buffer().contents());
    for (const auto& item : items) {
        const auto* ext = pack.find_expert(layer, item.expert_id);
        if (ext == nullptr) {
            throw std::runtime_error(
                "Qwen35MoeRunner: expert extent not found (layer=" + std::to_string(layer) +
                " expert_id=" + std::to_string(item.expert_id) +
                " n_experts=" + std::to_string(cfg_.n_experts) +
                " pool_id=" + std::to_string(item.pool_id) + ")");
        }
        const std::uint32_t mapped_slot =
            item.pool_id == 0 ? item.slot_index : map_staging_slot(ring_side, item.slot_index);
        std::uint8_t* dst = item.pool_id == 0
                                ? cache_base + static_cast<std::uint64_t>(mapped_slot) *
                                                   pool_->slot_stride_bytes()
                                : ring_base + side_base +
                                      static_cast<std::uint64_t>(mapped_slot) *
                                          pool_->slot_stride_bytes();
        auto expert_jobs = expert_stream_jobs(*ext, pack.is_m1pack(), dst);
        jobs.insert(jobs.end(), expert_jobs.begin(), expert_jobs.end());
    }
    return pool_->streamer().submit(std::move(jobs), high_priority, std::move(on_complete));
}

ExpertStreamer::Batch Qwen35MoeRunner::submit_mode_a_staging_loads(
    std::uint32_t layer, const std::vector<ExpertLoadItem>& items, std::uint32_t ring_side,
    bool high_priority, metal::SharedEventSync& event, std::uint64_t event_value,
    bool staging_is_soa) {
    std::vector<std::uint32_t> soa_staging_slots;
    const std::uint64_t side_off = active_ring_side_offset(ring_side);
    if (staging_is_soa) {
        soa_staging_slots.reserve(items.size());
        for (const auto& it : items) {
            if (it.pool_id == 1u) {
                soa_staging_slots.push_back(map_staging_slot(ring_side, it.slot_index));
            }
        }
    }
    // Repack staged IQ4_NL/IQ4_XS experts to coalesced SoA on the finishing
    // I/O worker before signalling the event the GPU waits on (#366).
    // On error, skip repack or capture exception, still signal so the encoded
    // command buffer cannot hang, and rethrow so batch.wait() surfaces it.
    return submit_expert_loads(
        layer, items, ring_side, high_priority,
        [this, &event, event_value, layer, side_off,
         slots = std::move(soa_staging_slots)](bool ok) mutable {
            std::exception_ptr repack_error;
            if (ok) {
                try {
                    for (const std::uint32_t slot : slots) {
                        (void)pool_->repack_staging_slot_soa(layer, slot, side_off);
                    }
                } catch (...) {
                    repack_error = std::current_exception();
                }
            }
            event.signal(event_value);
            if (repack_error) {
                std::rethrow_exception(repack_error);
            }
        });
}

void Qwen35MoeRunner::drain_prefetch() {
    if (!cur_prefetch_.active) {
        return;
    }
    try {
        cur_prefetch_.batch.wait();
    } catch (...) {
        // Guarantee background staging-ring writes/repacks finish before
        // abort unwind or runner destruction / POST /unload (#366).
    }
    cur_prefetch_ = {};
}

void Qwen35MoeRunner::drain_pending_io() {
    if (!pending_io_) {
        return;
    }
    pending_io_ = false;
    ++io_drains_;
    if (!pending_io_batch_.done()) {
        ++io_blocking_drains_;
    }
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
    pending_io_batch_.wait();
    prof.lap("moe.io_wait");
}

Qwen35MoeRunner::ModeAPrefetch Qwen35MoeRunner::maybe_prefetch(std::uint32_t layer,
                                                                 std::uint32_t side,
                                                                 bool staging_is_soa) {
    ModeAPrefetch pf;
    pf.layer = layer;
    pf.side = side;
    const std::uint32_t slots_per_side = active_staging_slots_per_side();
    const LayerPrefetchPlan plan =
        residency_.plan_partial_prefetch(layer, cfg_.n_experts, slots_per_side);
    pf.ring_slot_of = plan.ring_slot_of;
    pf.is_partial = plan.is_partial();
    std::vector<ExpertLoadItem> items;
    items.reserve(plan.experts_to_stream.size());
    for (std::size_t i = 0; i < plan.experts_to_stream.size(); ++i) {
        items.push_back({plan.experts_to_stream[i], 1u, plan.ring_slots[i]});
    }
    pf.event_value = prefetch_event_.next_value();
    // Finding #2 + #366: signal prefetch_event_ from the finishing I/O worker
    // after streaming (and SoA-repacking when enabled). Kept separate from
    // shared_event_ so a high-priority tail/fallback wave on layer l can never
    // advance the monotonic counter past an in-flight prefetch for layer l+1.
    pf.batch = submit_mode_a_staging_loads(layer, items, side, /*high_priority=*/false,
                                           prefetch_event_, pf.event_value, staging_is_soa);
    pf.active = true;
    return pf;
}

void Qwen35MoeRunner::run_chunk(std::uint32_t chunk_n, std::uint32_t start_pos,
                                ActivePrefixState& state, bool flush_tail, bool prefill_math,
                                bool no_admit, bool record_replay, bool capture_tap) {
    drain_pending_admits();
    void* sb = scratch_.native_buffer();
    // Adaptive Mode-A policy (#359): prefill-math chunks cross over to
    // cross-layer Mode-A prefetch once the expected distinct routed experts
    // reach the policy density for this geometry (T=51 for the real
    // 256-expert top-8 layer). Decode/verify chunks (prefill_math == false)
    // stay on the Mode-B GPU-router path regardless of M, preserving the
    // bitwise decode/verify parity those paths guarantee.
    const auto mode_a_plan = plan_adaptive_mode_a(
        chunk_n, cfg_.n_experts, cfg_.top_k_experts, pool_->budget().staging_slots_per_side);
    const bool mode_a = prefill_math && mode_a_plan.use_mode_a;
    // Ensure elastic staging slots are borrowed for every entry point that
    // invokes run_chunk (decode_step, verify_batch, prefill). Mode-A borrows
    // proportionally to the expected distinct count (double-buffered);
    // Mode-B borrows the hard upper bound min(chunk*top_k, n_experts) because
    // its miss wave must fit the ring without a tail fallback.
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        elastic_staging_ = residency_.borrow_staging(
            mode_a ? mode_a_plan.staging_slots_per_side
                   : std::min({chunk_n * cfg_.top_k_experts, cfg_.n_experts,
                               pool_->budget().staging_slots_per_side}),
            /*double_buffered=*/mode_a);
    }
    struct ElasticReset {
        ExpertResidency::StagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    pipeline_warm_cb_ = !mode_a;
    const bool prev_no_admit = std::exchange(no_admit_, no_admit);
    const bool prev_record_replay = std::exchange(record_replay_, record_replay);
    const bool prev_capture_tap = std::exchange(capture_tap_, capture_tap);
    if (record_replay) {
        if (verify_routed_ids_.size() != cfg_.n_layers) {
            verify_routed_ids_.resize(cfg_.n_layers);
        }
        verify_routed_tokens_ = chunk_n;
    }
    struct FlagGuard {
        bool& no_admit_flag;
        bool prev_na;
        bool& replay_flag;
        bool prev_rp;
        bool& tap_flag;
        bool prev_tap;
        ~FlagGuard() {
            no_admit_flag = prev_na;
            replay_flag = prev_rp;
            tap_flag = prev_tap;
        }
    } flag_guard{no_admit_, prev_no_admit, record_replay_, prev_record_replay, capture_tap_,
                 prev_capture_tap};
    pending_warm_cmd_ = nullptr;
    pending_warm_enc_ = nullptr;
    phase_sampler_.forget();
    StageProfiler& prof = StageProfiler::instance();
    prof.start();
    struct PipelineGuard {
        Qwen35MoeRunner& self;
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
                    self.phase_sampler_.forget();
                }
                self.kernels_.commit_and_wait(cmd);
                self.pending_dispatch_scope_.reset();
            }
            self.drain_prefetch();
            self.drain_pending_io();
        }
    } guard{*this};

    // Embedding lookup into the hidden buffer.
    {
        void* cmd = kernels_.new_command_buffer();
        kernels_.encode_embed_lookup(cmd, token_embd_.qtype, token_embd_.mtl_buffer,
                                     token_embd_.offset, sb, off_token_ids_, sb, off_hidden_,
                                     chunk_n, cfg_.d_model, true);
        if (!mode_a) {
            pending_warm_cmd_ = cmd;
        } else {
            prof.lap_gpu("moe.embed", kernels_.commit_and_wait_gpu_ms(cmd));
        }
    }
    ActivationChunk act{sb, off_hidden_, chunk_n, start_pos, cfg_.d_model, prefill_math};
    const bool staging_soa =
        should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), chunk_n);
    cur_prefetch_ = mode_a ? maybe_prefetch(0, 0, staging_soa) : ModeAPrefetch{};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        void* pass_cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        act = run_layer_stage(pass_cmd, act, l, state).updated_activations;
    }
    cur_prefetch_ = {};
    pipeline_warm_cb_ = false;
    if (flush_tail && pending_warm_cmd_ != nullptr) {
        void* cmd = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
            phase_sampler_.forget();
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(cmd));
        pending_dispatch_scope_.reset();
    }
    if (capture_tap && hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(std::min(chunk_n, hidden_tap_->max_tokens()));
    }
    guard.active = false;
}

PrefillStageResult Qwen35MoeRunner::run_layer_stage(void* cmd_buf, const ActivationChunk& act,
                                                    std::uint32_t l, ActivePrefixState& state) {
    const std::uint32_t chunk_n = act.n_tokens;
    const std::size_t slot_off = off_slot_table_ +
        (static_cast<std::size_t>(l) & 1u) * cfg_.n_experts * sizeof(metal::MoEExpertSlot);
    // Same adaptive policy as run_chunk (#359), gated on prefill math so
    // decode/verify chunks keep the Mode-B GPU-router path.
    const bool mode_a =
        act.prefill_math &&
        plan_adaptive_mode_a(chunk_n, cfg_.n_experts, cfg_.top_k_experts,
                             pool_->budget().staging_slots_per_side)
            .use_mode_a;
    const bool staging_soa =
        should_repack_mode_a_staging_soa(mode_a, pool_->soa_repack_enabled(), chunk_n);
    StageProfiler& prof = StageProfiler::instance();
    const std::uint32_t slots_per_side = active_staging_slots_per_side();

    auto* slot_table_ptr =
        reinterpret_cast<metal::MoEExpertSlot*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                slot_off);
    auto build_slot_table = [&](const std::unordered_map<std::uint32_t, ExpertPlacement>& by_expert,
                                std::uint32_t ring_side = 0u) {
        for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
            slot_table_ptr[e] = {kMoEInvalidPool, 0u};
        }
        for (const auto& [e, p] : by_expert) {
            const std::uint32_t mapped =
                p.pool_id == 0 ? p.slot_index : map_staging_slot(ring_side, p.slot_index);
            slot_table_ptr[e] = {p.pool_id, mapped};
        }
    };
    // Warm decode: index every resident expert so GPU-resolved routes can read
    // their row offsets without the host knowing which experts were routed.
    // The expert->slot mirror behind this is refreshed only when the Expert
    // Cache changes, so the per-layer cost is a memcpy.
    auto build_slot_table_from_cache = [&]() { this->build_slot_table_from_cache(l, slot_off); };
    auto compute_routes = [&]() {
        std::vector<RouterTopK> routes;
        routes.reserve(chunk_n);
        const auto* logits = reinterpret_cast<const float*>(
            static_cast<const std::uint8_t*>(scratch_.contents()) + off_router_logits_);
        for (std::uint32_t t = 0; t < chunk_n; ++t) {
            // llama.cpp's qwen35moe builds its MoE FFN with norm_w=true, i.e.
            // the selected top-k softmax weights are renormalized to sum to 1.
            routes.push_back(compute_router_topk(
                std::span<const float>(logits + static_cast<std::size_t>(t) * cfg_.n_experts,
                                       cfg_.n_experts),
                cfg_.top_k_experts, /*renormalize=*/true));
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

    ModeAPrefetch& cur_prefetch = cur_prefetch_;
    if (cur_prefetch.active && cur_prefetch.layer != l) {
        drain_prefetch();
    }
    // Decode and small-M speculative verify (prefill_math == false) keep the
    // router on the GPU so top-k selection and FP32 softmax weights match
    // bitwise between M = 1 decode and M > 1 verify.
    const bool gpu_router = !mode_a && !act.prefill_math;
    if (gpu_router) {
        prof.start();
        build_slot_table_from_cache();
        prof.lap("moe.host_slot_table");
    }
    {
        const auto& lw = layers_[l];
        // The deferred MoE encoder and this layer's attention share one
        // encoder when pipelining decode: an explicit in-encoder memory
        // barrier orders every aliased RAW/WAR/WAW between them. A barrier
        // encoded in a *separate* encoder does not order these dispatches.
        void* cmd = nullptr;
        bool joined = false;
        if (cmd_buf != nullptr &&
            (pending_warm_enc_ != nullptr || phase_sampler_.sampling())) {
            // Continue the deferred MoE encoder in place: same encoder plus an
            // explicit memory barrier, so every aliased RAW/WAR/WAW between the
            // MoE and this attention is ordered by the GPU itself.
            void* enc = pending_warm_enc_;
            pending_warm_enc_ = nullptr;
            if (enc == nullptr) {
                // Sampled join (#221): the MoE phases were closed after their
                // timestamped passes, so reopen on the same command buffer.
                enc = phase_sampler_.begin(cmd_buf, JoinedPhase::Attn, /*sample=*/true);
            }
            kernels_.encode_barrier(enc);
            run_attn_phase(enc, lw, state, act, gpu_router, classic_router_buffers(l));
            if (phase_sampler_.sampling()) {
                phase_sampler_.close();
            } else {
                kernels_.end_compute_encoder(enc);
                phase_sampler_.forget();
            }
            cmd = cmd_buf;
            joined = true;
        } else {
            if (cmd_buf != nullptr) {
                kernels_.commit_async(cmd_buf);
            }
            cmd = kernels_.new_command_buffer();
            void* enc = kernels_.begin_compute_encoder(cmd);
            bool skip_gdn = false;
            if (mode_a && !lw.is_full_attention && ane_executor_ &&
                ane_executor_->has_layer(l)) {
                ane_executor_->set_sync_callbacks({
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
                struct AneSyncReset {
                    Qwen35AneExecutor& exec;
                    ~AneSyncReset() { exec.set_sync_callbacks({}); }
                } sync_reset{*ane_executor_};

                LayerWeightsView lw_view;
                lw_view.layer_idx = lw.layer_idx;
                lw_view.is_full_attention = lw.is_full_attention;
                lw_view.attn_norm = lw.attn_norm;
                lw_view.ssm_conv1d = lw.ssm_conv1d;
                lw_view.ssm_a = lw.ssm_a;
                lw_view.ssm_dt_bias = lw.ssm_dt_bias;
                lw_view.ssm_norm = lw.ssm_norm;

                const auto ane_res = ane_executor_->try_run_layer(
                    enc, act, lw_view, state, kernels_, gdn_,
                    [this](std::uint32_t n) {
                        ensure_wy_scratch(n);
                        return std::pair<void*, std::size_t>{
                            wy_scratch_.native_buffer(), wy_scratch_.size()};
                    });
                switch (ane_res) {
                case Qwen35AneExecutor::LayerRunResult::AttnOnlyDone:
                    skip_gdn = true;
                    break;
                case Qwen35AneExecutor::LayerRunResult::FullLayerDone:
                    if (enc != nullptr) {
                        kernels_.end_compute_encoder(enc);
                        enc = nullptr;
                    }
                    throw std::runtime_error(
                        "Qwen35MoeRunner: ANE bundle returned FullLayerDone (dense 'gdn') "
                        "on an MoE layer; use a projection-only 'gdn_proj' ANE bundle for "
                        "Qwen3.5 MoE");
                case Qwen35AneExecutor::LayerRunResult::Fallback:
                    break;
                }
            }
            run_attn_phase(enc, lw, state, act, gpu_router, classic_router_buffers(l), 0u,
                           skip_gdn);
            kernels_.end_compute_encoder(enc);
        }
        ModeAPrefetch next_prefetch;
        struct NextPrefetchGuard {
            ModeAPrefetch& pf;
            ~NextPrefetchGuard() {
                if (pf.active) {
                    try {
                        pf.batch.wait();
                    } catch (...) {
                    }
                    pf = {};
                }
            }
        } next_pf_guard{next_prefetch};
        if (mode_a) {
            if (cmd_buf != nullptr) {
                prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                             kernels_.wait_completed_gpu_ms(cmd_buf));
            }
            kernels_.commit_async(cmd);
            if (l + 1 < cfg_.n_layers) {
                next_prefetch = maybe_prefetch(l + 1, cur_prefetch.side ^ 1u, staging_soa);
            }
            prof.lap_gpu("moe.prefill_attn_gpu", kernels_.wait_completed_gpu_ms(cmd));
        } else {
            if (joined) {
                const auto wall_begin = std::chrono::steady_clock::now();
                const double gpu_ms = kernels_.commit_and_wait_gpu_ms(cmd);
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             wall_begin)
                        .count();
                prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred", gpu_ms);
                phase_sampler_.report(l - 1, l, gpu_ms, wall_ms);
            } else {
                if (cmd_buf != nullptr) {
                    prof.lap_gpu("moe.L" + std::to_string(l - 1) + ".moe_deferred",
                                 kernels_.wait_completed_gpu_ms(cmd_buf));
                }
                prof.lap_gpu("moe.L" + std::to_string(l) + ".attn",
                             kernels_.commit_and_wait_gpu_ms(cmd));
            }
        }
        // Any command buffer inherited from the previous layer has completed
        // by here (joined wait or explicit wait above), so its slots are free.
        pending_dispatch_scope_.reset();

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

        if (record_replay_ && l < verify_routed_ids_.size()) {
            auto& dst = verify_routed_ids_[l];
            dst.resize(static_cast<std::size_t>(chunk_n) * cfg_.top_k_experts);
            for (std::uint32_t t = 0; t < chunk_n; ++t) {
                std::memcpy(dst.data() + static_cast<std::size_t>(t) * cfg_.top_k_experts,
                            routes[t].ids.data(),
                            cfg_.top_k_experts * sizeof(std::uint32_t));
            }
        }

        std::uint32_t active_k = cfg_.top_k_experts;
        if (moe_topk_.enabled() && chunk_n == 1 && !routes.empty()) {
            active_k = apply_moe_topk_pruning(routes[0], l, cfg_.n_layers, cfg_.top_k_experts,
                                              chunk_n, moe_topk_);
        }

        if (mode_a) {
            const bool pruned_decode =
                moe_topk_.enabled() && chunk_n == 1 && active_k < cfg_.top_k_experts;
            const std::uint32_t layer_k = pruned_decode ? active_k : cfg_.top_k_experts;
            std::size_t layer_topk_ids_off = off_topk_ids_;
            std::size_t layer_topk_weights_off = off_topk_weights_;
            if (pruned_decode) {
                auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                    static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_[0]);
                auto* wave_ws = reinterpret_cast<float*>(
                    static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_[0]);
                for (std::uint32_t k = 0; k < active_k; ++k) {
                    wave_ids[k] = routes[0].ids[k];
                    wave_ws[k] = routes[0].weights[k];
                }
                layer_topk_ids_off = off_wave_ids_[0];
                layer_topk_weights_off = off_wave_weights_[0];
            }
            if (cur_prefetch.active && !cur_prefetch.is_partial) {
                // Full-layer prefetch path (untouched when whole layer fits).
                // I/O may still be in flight; the worker signals
                // cur_prefetch.event_value on completion (maybe_prefetch).
                std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                    // Slot-table scan only: peek_slot() keeps LRU/frequency and the
                    // hit/miss counters untouched. Nothing is dispatched yet, so
                    // there is nothing to pin (#222).
                    if (const auto slot = residency_.peek_slot(l, e); slot.has_value()) {
                        by_expert[e] = {e, 0u, *slot};
                    } else {
                        by_expert[e] = {e, 1u,
                                        static_cast<std::uint32_t>(cur_prefetch.ring_slot_of[e])};
                    }
                }
                build_slot_table(by_expert, cur_prefetch.side);
                void* cmd2 = kernels_.new_command_buffer();
                prefetch_event_.encode_wait(cmd2, cur_prefetch.event_value);
                void* enc2 = kernels_.begin_compute_encoder(cmd2);
                run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                encode_layer_moe(enc2, lw, 0, chunk_n, layer_k, layer_topk_ids_off,
                                 layer_topk_weights_off, off_moe_out_, cur_prefetch.side, slot_off,
                                 kNoTopkSlots, act.prefill_math, /*out_is_f16=*/true,
                                 /*staging_is_soa=*/staging_soa);
                staging_soa ? ++mode_a_staging_soa_dispatches_ : ++mode_a_staging_aos_dispatches_;
                encode_residual_adds(enc2, chunk_n, true, false);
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
                prof.lap_gpu("moe.prefill_moe_gpu", kernels_.wait_completed_gpu_ms(cmd2));
            } else if (cur_prefetch.active && cur_prefetch.is_partial) {
                // Partial-layer Mode-A prefetch: Wave 0 dispatches Expert Cache
                // hits + prefetched experts on cur_prefetch.side immediately;
                // only after Wave 0 completes (so cur_prefetch.side is free and
                // cur_prefetch.side ^ 1u stays untouched for next_prefetch) do
                // we stream the remaining tail experts into cur_prefetch.side.
                const std::size_t n_pairs =
                    static_cast<std::size_t>(chunk_n) * layer_k;
                const auto* routed_ptr = reinterpret_cast<const std::uint32_t*>(
                    static_cast<const std::uint8_t*>(scratch_.contents()) + layer_topk_ids_off);
                const PartialModeAWavePlan wave_plan = residency_.plan_tail_waves(
                    l, std::span<const std::uint32_t>(routed_ptr, n_pairs),
                    cur_prefetch.ring_slot_of, slots_per_side);
                bool has_ready = false;
                for (const std::uint32_t id : wave_plan.ready_topk_ids) {
                    if (id != kSkippedExpert) {
                        has_ready = true;
                        break;
                    }
                }
                bool has_moe_out = has_ready;
                const bool has_tail_waves = !wave_plan.tail_waves.empty();
                if (has_ready) {
                    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                    for (std::uint32_t e = 0; e < cfg_.n_experts; ++e) {
                        if (const auto slot = residency_.peek_slot(l, e); slot.has_value()) {
                            by_expert[e] = {e, 0u, *slot};
                        } else if (cur_prefetch.ring_slot_of[e] >= 0) {
                            by_expert[e] = {
                                e, 1u,
                                static_cast<std::uint32_t>(cur_prefetch.ring_slot_of[e])};
                        }
                    }
                    build_slot_table(by_expert, cur_prefetch.side);
                    auto* wave_ids_ptr = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_prefill_wave_ids_);
                    std::memcpy(wave_ids_ptr, wave_plan.ready_topk_ids.data(),
                                n_pairs * sizeof(std::uint32_t));
                    void* cmd2 = kernels_.new_command_buffer();
                    prefetch_event_.encode_wait(cmd2, cur_prefetch.event_value);
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                    encode_layer_moe(enc2, lw, 0, chunk_n, layer_k,
                                     off_prefill_wave_ids_, layer_topk_weights_off, off_moe_out_,
                                     cur_prefetch.side, slot_off, kNoTopkSlots,
                                     act.prefill_math, /*out_is_f16=*/!has_tail_waves,
                                     /*staging_is_soa=*/staging_soa);
                    staging_soa ? ++mode_a_staging_soa_dispatches_
                                : ++mode_a_staging_aos_dispatches_;
                    // Defer adding into FP16 off_hidden_ until all tail waves
                    // finish accumulating in FP32 inside off_moe_out_, avoiding
                    // intermediate FP16 wave-boundary rounding (#305).
                    if (!has_tail_waves) {
                        encode_residual_adds(enc2, chunk_n, true, false);
                    }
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
                    prof.lap_gpu("moe.prefill_moe_gpu", kernels_.wait_completed_gpu_ms(cmd2));
                } else {
                    prof.start();
                    cur_prefetch.batch.wait();
                    prof.lap("moe.io_wait");
                    void* cmd2 = kernels_.new_command_buffer();
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                    if (!has_tail_waves) {
                        encode_residual_adds(enc2, chunk_n, false, false);
                    }
                    kernels_.end_compute_encoder(enc2);
                    kernels_.commit_and_wait(cmd2);
                }

                // Ring side `cur_prefetch.side` is now idle; stream tail waves
                // into it while `cur_prefetch.side ^ 1u` remains owned by
                // `next_prefetch` for layer l+1.
                for (std::size_t tw_idx = 0; tw_idx < wave_plan.tail_waves.size(); ++tw_idx) {
                    const auto& tw = wave_plan.tail_waves[tw_idx];
                    const bool is_last_tail = (tw_idx + 1 == wave_plan.tail_waves.size());
                    std::vector<ExpertLoadItem> items;
                    items.reserve(tw.experts_to_stream.size());
                    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                    for (std::size_t i = 0; i < tw.experts_to_stream.size(); ++i) {
                        items.push_back({tw.experts_to_stream[i], 1u, tw.ring_slots[i]});
                        by_expert[tw.experts_to_stream[i]] = {tw.experts_to_stream[i], 1u,
                                                              tw.ring_slots[i]};
                    }
                    const std::uint64_t ev = shared_event_.next_value();
                    auto batch = submit_mode_a_staging_loads(l, items, cur_prefetch.side,
                                                             /*high_priority=*/true,
                                                             shared_event_, ev, staging_soa);
                    build_slot_table(by_expert, cur_prefetch.side);
                    auto* wave_ids_ptr = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_prefill_wave_ids_);
                    std::memcpy(wave_ids_ptr, tw.topk_ids.data(),
                                n_pairs * sizeof(std::uint32_t));
                    void* cmd_tw = kernels_.new_command_buffer();
                    shared_event_.encode_wait(cmd_tw, ev);
                    void* enc_tw = kernels_.begin_compute_encoder(cmd_tw);
                    const std::size_t dst_moe_off = has_moe_out ? off_moe_out2_ : off_moe_out_;
                    encode_layer_moe(enc_tw, lw, 0, chunk_n, layer_k,
                                     off_prefill_wave_ids_, layer_topk_weights_off, dst_moe_off,
                                     cur_prefetch.side, slot_off, kNoTopkSlots,
                                     act.prefill_math, /*out_is_f16=*/false,
                                     /*staging_is_soa=*/staging_soa);
                    staging_soa ? ++mode_a_staging_soa_dispatches_
                                : ++mode_a_staging_aos_dispatches_;
                    if (has_moe_out) {
                        kernels_.encode_residual_add(enc_tw, scratch_.native_buffer(), off_moe_out_,
                                                     scratch_.native_buffer(), off_moe_out2_,
                                                     scratch_.native_buffer(), off_moe_out_,
                                                     chunk_n * cfg_.d_model, 1.0f,
                                                     /*io_is_f16=*/false);
                    }
                    has_moe_out = true;
                    if (is_last_tail) {
                        kernels_.encode_residual_add(enc_tw, scratch_.native_buffer(), off_hidden_,
                                                     scratch_.native_buffer(), off_moe_out_,
                                                     scratch_.native_buffer(), off_hidden_,
                                                     chunk_n * cfg_.d_model, 1.0f,
                                                     /*io_is_f16=*/true, /*b_is_f32=*/true);
                    }
                    kernels_.end_compute_encoder(enc_tw);
                    kernels_.commit_async(cmd_tw);
                    prof.start();
                    try {
                        batch.wait();
                    } catch (...) {
                        kernels_.wait_completed(cmd_tw);
                        throw;
                    }
                    prof.lap("moe.prefill_wave_io_wait");
                    prof.lap_gpu("moe.prefill_moe_gpu", kernels_.wait_completed_gpu_ms(cmd_tw));
                }
            } else {
                // Wave fallback: split tokens so each wave's ring misses fit.
                std::vector<std::pair<std::uint32_t, std::uint32_t>> waves;
                std::uint32_t wave_begin = 0;
                std::unordered_set<std::uint32_t> wave_misses;
                for (std::uint32_t t = 0; t < chunk_n; ++t) {
                    std::unordered_set<std::uint32_t> add;
                    for (const std::uint32_t e : routes[t].ids) {
                        if (!residency_.contains(l, e)) {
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
                bool first_wave = true;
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
                    LayerPlacementRequest req;
                    req.layer = l;
                    req.routed_experts = distinct;
                    req.mode = PlacementMode::ModeAPrefill;
                    req.ring_slots = slots_per_side;
                    req.allow_admission = false;
                    req.deduplicate = false;
                    req.admit_misses_to_cache = false;
                    const auto placement_scope = residency_.place_layer(req);
                    std::vector<ExpertLoadItem> items;
                    items.reserve(placement_scope.misses.size());
                    for (const auto& m : placement_scope.misses) {
                        items.push_back({m.expert_id, m.pool_id, m.slot_index});
                    }
                    const std::uint64_t ev = shared_event_.next_value();
                    auto batch = submit_mode_a_staging_loads(l, items, cur_prefetch.side,
                                                             /*high_priority=*/true,
                                                             shared_event_, ev, staging_soa);
                    std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
                    by_expert.reserve(placement_scope.placements.size());
                    for (const auto& p : placement_scope.placements) {
                        by_expert[p.expert_id] = {p.expert_id, p.pool_id, p.slot_index};
                    }
                    build_slot_table(by_expert, l & 1u);
                    void* cmd2 = kernels_.new_command_buffer();
                    shared_event_.encode_wait(cmd2, ev);
                    void* enc2 = kernels_.begin_compute_encoder(cmd2);
                    if (first_wave) {
                        run_shared_expert(enc2, lw, chunk_n, act.prefill_math);
                        first_wave = false;
                    }
                    encode_layer_moe(
                        enc2, lw, w0, w1 - w0, layer_k,
                        layer_topk_ids_off + static_cast<std::size_t>(w0) * layer_k * 4,
                        layer_topk_weights_off +
                            static_cast<std::size_t>(w0) * layer_k * 4,
                        off_moe_out_ + static_cast<std::size_t>(w0) * cfg_.d_model * 2,
                        cur_prefetch.side, slot_off, kNoTopkSlots, act.prefill_math,
                        /*out_is_f16=*/true, /*staging_is_soa=*/staging_soa);
                    staging_soa ? ++mode_a_staging_soa_dispatches_
                                : ++mode_a_staging_aos_dispatches_;
                    const bool last_wave = w1 == chunk_n;
                    if (last_wave) {
                        encode_residual_adds(enc2, chunk_n, true, false);
                    }
                    kernels_.end_compute_encoder(enc2);
                    kernels_.commit_async(cmd2);
                    prof.start();
                    try {
                        batch.wait();
                    } catch (...) {
                        kernels_.wait_completed(cmd2);
                        throw;
                    }
                    prof.lap("moe.prefill_wave_io_wait");
                    prof.lap_gpu("moe.prefill_moe_gpu", kernels_.wait_completed_gpu_ms(cmd2));
                }
            }
            cur_prefetch = std::move(next_prefetch);
            if (capture_tap_ && hidden_tap_ != nullptr && hidden_tap_->configured()) {
                const std::int32_t tap_idx = hidden_tap_->tap_index(l);
                if (tap_idx >= 0) {
                    const std::uint32_t keep = std::min(chunk_n, hidden_tap_->max_tokens());
                    const std::uint32_t src_row = chunk_n - keep;
                    const auto* src = reinterpret_cast<const std::uint16_t*>(
                                          static_cast<const std::uint8_t*>(scratch_.contents()) +
                                          off_hidden_) +
                                      static_cast<std::size_t>(src_row) * cfg_.d_model;
                    std::uint16_t* dst =
                        hidden_tap_->mutable_layer_ptr_f16(static_cast<std::uint32_t>(tap_idx));
                    std::memcpy(dst, src,
                                static_cast<std::size_t>(keep) * cfg_.d_model *
                                    sizeof(std::uint16_t));
                }
            }
        } else {
            // #163: the host admission policy runs ahead of the GPU. Pin every
            // slot this layer's dispatches resolve or admit so an insert for the
            // miss wave cannot recycle a slot a still-in-flight dispatch reads.
            // The pins release when the layer's command buffers are committed.
            // Mode B: cached-first wave splitting via ExpertResidency.
            prof.start();
            std::vector<std::uint32_t> distinct;
            std::vector<std::uint32_t> cached_list;
            std::vector<std::uint32_t> miss_list;
            std::unordered_map<std::uint32_t, ExpertPlacement> by_expert;
            constexpr std::uint32_t kSmallDecodeMaxTopK = 32u;
            const bool small_decode_route =
                chunk_n == 1 && !act.prefill_math && cfg_.top_k_experts <= kSmallDecodeMaxTopK;
            std::uint32_t small_cached_ids[kSmallDecodeMaxTopK];
            float small_cached_ws[kSmallDecodeMaxTopK];
            std::uint32_t small_cached_slots[kSmallDecodeMaxTopK];
            std::uint32_t n_small_cached = 0;
            std::uint32_t small_miss_ids[kSmallDecodeMaxTopK];
            float small_miss_ws[kSmallDecodeMaxTopK];
            std::uint32_t n_small_miss = 0;
            ExpertPlacement small_miss_placements[kSmallDecodeMaxTopK];
            LayerPlacementScope placement_scope;
            auto make_mode_b_request = [&](std::span<const std::uint32_t> routed_ids) {
                LayerPlacementRequest req;
                req.layer = l;
                req.routed_experts = routed_ids;
                req.mode = no_admit_ ? PlacementMode::ModeBVerify : PlacementMode::ModeBDecode;
                req.verify_policy = no_admit_ ? VerifyAdmissionPolicy::ReadOnlyNoAdmit
                                              : VerifyAdmissionPolicy::AdmitAll;
                req.ring_slots = slots_per_side;
                req.allow_admission = !no_admit_;
                req.deduplicate = true;
                req.admit_misses_to_cache = !no_admit_;
                req.record_stats = !no_admit_;
                return req;
            };
            auto place_mode_b_or_throw = [&](const LayerPlacementRequest& req) {
                try {
                    return residency_.place_layer(req);
                } catch (const std::invalid_argument&) {
                    throw std::runtime_error(
                        "Qwen35MoeRunner: staging ring too small for miss wave");
                }
            };
            if (small_decode_route) {
                placement_scope = place_mode_b_or_throw(
                    make_mode_b_request(std::span<const std::uint32_t>(routes[0].ids.data(), active_k)));
                for (std::uint32_t k = 0; k < active_k; ++k) {
                    const std::uint32_t e = routes[0].ids[k];
                    const float w = routes[0].weights[k];
                    for (const auto& p : placement_scope.placements) {
                        if (p.expert_id != e) continue;
                        if (!p.newly_admitted && p.pool_id == 0u) {
                            small_cached_ids[n_small_cached] = e;
                            small_cached_ws[n_small_cached] = w;
                            small_cached_slots[n_small_cached] = p.slot_index;
                            ++n_small_cached;
                        } else {
                            small_miss_ids[n_small_miss] = e;
                            small_miss_ws[n_small_miss] = w;
                            small_miss_placements[n_small_miss] = {e, p.pool_id, p.slot_index};
                            ++n_small_miss;
                        }
                        break;
                    }
                }
            } else {
                std::unordered_set<std::uint32_t> seen;
                for (const auto& r : routes) {
                    for (const std::uint32_t e : r.ids) {
                        if (seen.insert(e).second) {
                            distinct.push_back(e);
                        }
                    }
                }
                placement_scope = place_mode_b_or_throw(make_mode_b_request(distinct));
                by_expert.reserve(placement_scope.placements.size());
                for (const auto& p : placement_scope.placements) {
                    by_expert[p.expert_id] = {p.expert_id, p.pool_id, p.slot_index};
                    if (!p.newly_admitted && p.pool_id == 0u) {
                        cached_list.push_back(p.expert_id);
                    } else {
                        miss_list.push_back(p.expert_id);
                    }
                }
            }
            prof.lap("moe.host_lookup");
            const bool all_hit = small_decode_route ? (n_small_miss == 0) : miss_list.empty();
            if (all_hit) {
                // Warm-hit collapse: all routed experts are in Expert Cache;
                // run shared expert + routed experts + residual adds in one
                // command buffer and one encoder with zero split-wave sync.
                // When pipelined inside run_chunk(), defer commit_and_wait so
                // layer l+1's attention+router encodes into the same command buffer.
                if (!gpu_router) {
                    if (small_decode_route) {
                        for (std::uint32_t i = 0; i < n_small_cached; ++i) {
                            slot_table_ptr[small_cached_ids[i]] = {0u, small_cached_slots[i]};
                        }
                    } else {
                        build_slot_table(by_expert);
                    }
                }
                void* cmd1 = kernels_.new_command_buffer();
                const bool sample = pipeline_warm_cb_ && l + 1 < cfg_.n_layers;
                void* enc1 = phase_sampler_.begin(cmd1, JoinedPhase::Shared, sample);
                run_shared_expert(enc1, lw, chunk_n, act.prefill_math);
                enc1 = phase_sampler_.next(cmd1, JoinedPhase::Moe);
                if (active_k < cfg_.top_k_experts && chunk_n == 1) {
                    auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_[0]);
                    auto* wave_ws = reinterpret_cast<float*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_[0]);
                    for (std::uint32_t k = 0; k < active_k; ++k) {
                        wave_ids[k] = routes[0].ids[k];
                        wave_ws[k] = routes[0].weights[k];
                    }
                    encode_layer_moe(enc1, lw, 0, chunk_n, active_k, off_wave_ids_[0],
                                     off_wave_weights_[0], off_moe_out_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                } else {
                    encode_layer_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                                     off_topk_weights_, off_moe_out_, 0, slot_off,
                                     gpu_router ? off_topk_slots_ : kNoTopkSlots, act.prefill_math);
                }
                encode_residual_adds(enc1, chunk_n, true, false);
                encode_hidden_tap_copy(enc1, l, chunk_n);
                if (pipeline_warm_cb_) {
                    // Leave the encoder open: the next layer appends its
                    // attention after a same-encoder barrier.
                    pending_warm_cmd_ = cmd1;
                    // Sampling closes the pass after its phases; the join then
                    // reopens a sampled pass on the same command buffer.
                    phase_sampler_.close();
                    pending_warm_enc_ = phase_sampler_.encoder();
                } else {
                    kernels_.end_compute_encoder(enc1);
                    phase_sampler_.forget();
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".warm",
                                 kernels_.commit_and_wait_gpu_ms(cmd1));
                }
            } else {
                // Launch async NVMe loads for misses already placed by
                // ExpertResidency so I/O overlaps wave-1 CPU encoding and GPU
                // execution (#218). Wave-1 cached slots are pinned inside
                // placement_scope.
                prof.start();
                std::vector<ExpertLoadItem> items;
                items.reserve(placement_scope.misses.size());
                for (const auto& m : placement_scope.misses) {
                    items.push_back({m.expert_id, m.pool_id, m.slot_index});
                }
                prof.lap("moe.host_insert");
                const std::uint64_t ev = shared_event_.next_value();
                // Reusing the staging-ring side: the previous layer's batch is
                // already complete (the joined command buffer consumed its
                // event), so this is where a leftover is reaped for errors.
                drain_pending_io();
                // #361: register the on-admission SoA repack at submit time
                // so an I/O worker always runs it (before signalling the
                // shared event the GPU waits on) - never inline on this
                // thread, even if the batch completes instantly. On I/O
                // error the repack is skipped but the event still signals
                // so the encoded wave-2 command cannot hang; the error is
                // rethrown by drain_pending_io()'s wait(), which now also
                // joins the callback body.
                std::vector<std::uint32_t> soa_slots;
                if (pool_->soa_repack_enabled()) {
                    for (const auto& it : items) {
                        if (it.pool_id == 0u) soa_slots.push_back(it.slot_index);
                    }
                }
                auto batch = submit_expert_loads(
                    l, items, 0, false,
                    [this, ev, l, soa_slots = std::move(soa_slots)](bool ok) {
                        try {
                            if (ok) {
                                for (const std::uint32_t slot : soa_slots) {
                                    (void)pool_->repack_expert_slot_soa(l, slot);
                                }
                            }
                        } catch (...) {
                            shared_event_.signal(ev);
                            throw;
                        }
                        shared_event_.signal(ev);
                    });
                // Own the batch immediately so PipelineGuard / destructor
                // drains it even if command encoding throws below (#363).
                pending_io_batch_ = std::move(batch);
                pending_io_ = true;

                // Wave 1 (immediate): shared expert + cached routed experts.
                void* cmd1 = kernels_.new_command_buffer();
                void* enc1 = kernels_.begin_compute_encoder(cmd1);
                run_shared_expert(enc1, lw, chunk_n, act.prefill_math);
                const bool has_cached =
                    small_decode_route ? (n_small_cached > 0) : !cached_list.empty();
                const bool decode_wave_split = chunk_n == 1 && has_cached && !act.prefill_math;
                // Medium Mode-B split-wave (#363): for T >= 9 up to the
                // adaptive Mode-A cutoff, overlap Wave 1 cached routed experts
                // with Wave 2 async streaming + SoA repack via MTLSharedEvent.
                // T <= 8 keeps the single-wave path so small-M verify and
                // tiny prompt prefills stay bitwise invariant across cache states.
                const bool multi_token_wave_split =
                    !decode_wave_split && has_cached && chunk_n >= 9u;
                if (decode_wave_split) {
                    auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_[0]);
                    auto* wave_ws = reinterpret_cast<float*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_[0]);
                    std::uint32_t n_cached_wave = 0;
                    if (small_decode_route) {
                        for (std::uint32_t i = 0; i < n_small_cached; ++i) {
                            const std::uint32_t e = small_cached_ids[i];
                            wave_ids[n_cached_wave] = e;
                            wave_ws[n_cached_wave] = small_cached_ws[i];
                            slot_table_ptr[e] = {0u, small_cached_slots[i]};
                            ++n_cached_wave;
                        }
                    } else {
                        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                            const std::uint32_t e = routes[0].ids[k];
                            if (const auto it = by_expert.find(e);
                                it != by_expert.end() &&
                                std::find(miss_list.begin(), miss_list.end(), e) ==
                                    miss_list.end()) {
                                wave_ids[n_cached_wave] = e;
                                wave_ws[n_cached_wave] = routes[0].weights[k];
                                slot_table_ptr[e] = {it->second.pool_id, it->second.slot_index};
                                ++n_cached_wave;
                            }
                        }
                    }
                    encode_layer_moe(enc1, lw, 0, 1, n_cached_wave, off_wave_ids_[0],
                                     off_wave_weights_[0], off_moe_out_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                } else if (multi_token_wave_split) {
                    std::vector<std::uint8_t> is_miss(cfg_.n_experts, 0u);
                    for (const std::uint32_t e : miss_list) {
                        is_miss[e] = 1u;
                    }
                    auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_.contents());
                    const auto* all_ids =
                        reinterpret_cast<const std::uint32_t*>(scratch_bytes + off_topk_ids_);
                    auto* w1_ids =
                        reinterpret_cast<std::uint32_t*>(scratch_bytes + off_prefill_wave_ids_);
                    auto* w2_ids =
                        reinterpret_cast<std::uint32_t*>(scratch_bytes + off_prefill_wave2_ids_);
                    const std::size_t n_pairs =
                        static_cast<std::size_t>(chunk_n) * cfg_.top_k_experts;
                    for (std::size_t i = 0; i < n_pairs; ++i) {
                        const std::uint32_t e = all_ids[i];
                        if (is_miss[e] != 0u) {
                            w1_ids[i] = kSkippedExpert;
                            w2_ids[i] = e;
                        } else {
                            w1_ids[i] = e;
                            w2_ids[i] = kSkippedExpert;
                        }
                    }
                    for (const std::uint32_t e : cached_list) {
                        const auto& p = by_expert[e];
                        slot_table_ptr[e] = {p.pool_id, p.slot_index};
                    }
                    auto* wave2_slot_table_ptr = reinterpret_cast<metal::MoEExpertSlot*>(
                        scratch_bytes + off_wave2_slot_table_);
                    for (const std::uint32_t e : miss_list) {
                        const auto& p = by_expert[e];
                        const std::uint32_t mapped =
                            p.pool_id == 0u ? p.slot_index : map_staging_slot(0u, p.slot_index);
                        wave2_slot_table_ptr[e] = {p.pool_id, mapped};
                    }
                    encode_layer_moe(enc1, lw, 0, chunk_n, cfg_.top_k_experts,
                                     off_prefill_wave_ids_, off_topk_weights_, off_moe_out_, 0,
                                     slot_off, kNoTopkSlots, act.prefill_math,
                                     /*out_is_f16=*/false);
                    ++mode_b_split_wave_dispatches_;
                }
                kernels_.end_compute_encoder(enc1);
                const std::uint64_t w1_ev = wave_sync_event_.next_value();
                wave_sync_event_.encode_signal(cmd1, w1_ev);
                kernels_.commit_async(cmd1);

                void* cmd2 = kernels_.new_command_buffer();
                shared_event_.encode_wait(cmd2, ev);
                wave_sync_event_.encode_wait(cmd2, w1_ev);
                const bool sample =
                    pipeline_warm_cb_ && pipeline_expert_io_ && l + 1 < cfg_.n_layers;
                void* enc2 = phase_sampler_.begin(cmd2, JoinedPhase::Moe, sample);
                if (chunk_n == 1 && !act.prefill_math) {
                    // Wave 2 writes into its own double-buffered wave IDs,
                    // weights, and slot table (#277), so it never overwrites
                    // metadata Wave 1 is still reading on the GPU.
                    auto* wave_ids = reinterpret_cast<std::uint32_t*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_ids_[1]);
                    auto* wave_ws = reinterpret_cast<float*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave_weights_[1]);
                    auto* wave2_slot_table_ptr = reinterpret_cast<metal::MoEExpertSlot*>(
                        static_cast<std::uint8_t*>(scratch_.contents()) + off_wave2_slot_table_);
                    std::uint32_t n_miss_wave = 0;
                    if (small_decode_route) {
                        for (std::uint32_t i = 0; i < n_small_miss; ++i) {
                            const std::uint32_t e = small_miss_ids[i];
                            wave_ids[n_miss_wave] = e;
                            wave_ws[n_miss_wave] = small_miss_ws[i];
                            wave2_slot_table_ptr[e] = {small_miss_placements[i].pool_id,
                                                       small_miss_placements[i].slot_index};
                            ++n_miss_wave;
                        }
                    } else {
                        for (std::uint32_t k = 0; k < cfg_.top_k_experts; ++k) {
                            const std::uint32_t e = routes[0].ids[k];
                            if (std::find(miss_list.begin(), miss_list.end(), e) !=
                                miss_list.end()) {
                                wave_ids[n_miss_wave] = e;
                                wave_ws[n_miss_wave] = routes[0].weights[k];
                                const auto& p = by_expert[e];
                                wave2_slot_table_ptr[e] = {p.pool_id, p.slot_index};
                                ++n_miss_wave;
                            }
                        }
                    }
                    encode_layer_moe(enc2, lw, 0, 1, n_miss_wave, off_wave_ids_[1],
                                     off_wave_weights_[1], off_moe_out2_, 0,
                                     off_wave2_slot_table_, kNoTopkSlots, act.prefill_math);
                    encode_residual_adds(enc2, chunk_n, decode_wave_split, true);
                    encode_hidden_tap_copy(enc2, l, chunk_n);
                } else if (multi_token_wave_split) {
                    // Wave 2 reads the disjoint wave2 IDs and slot table,
                    // sums both FP32 wave outputs before draining once into
                    // FP16 hidden (#305/#363), then adds the shared expert.
                    encode_layer_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts,
                                     off_prefill_wave2_ids_, off_topk_weights_, off_moe_out2_, 0,
                                     off_wave2_slot_table_, kNoTopkSlots, act.prefill_math,
                                     /*out_is_f16=*/false);
                    void* sb = scratch_.native_buffer();
                    const std::uint32_t count = chunk_n * cfg_.d_model;
                    kernels_.encode_barrier_if_concurrent(enc2);
                    kernels_.encode_residual_add(enc2, sb, off_moe_out_, sb, off_moe_out2_, sb,
                                                 off_moe_out_, count, 1.0f, /*io_is_f16=*/false);
                    kernels_.encode_barrier_if_concurrent(enc2);
                    kernels_.encode_residual_add(enc2, sb, off_hidden_, sb, off_moe_out_, sb,
                                                 off_hidden_, count, 1.0f, /*io_is_f16=*/true,
                                                 /*b_is_f32=*/true);
                    kernels_.encode_barrier_if_concurrent(enc2);
                    kernels_.encode_residual_add(enc2, sb, off_hidden_, sb, off_shared_out_, sb,
                                                 off_hidden_, count, 1.0f, /*io_is_f16=*/true);
                    encode_hidden_tap_copy(enc2, l, chunk_n);
                } else {
                    build_slot_table(by_expert);
                    encode_layer_moe(enc2, lw, 0, chunk_n, cfg_.top_k_experts, off_topk_ids_,
                                     off_topk_weights_, off_moe_out_, 0, slot_off,
                                     kNoTopkSlots, act.prefill_math);
                    encode_residual_adds(enc2, chunk_n, true, false);
                    encode_hidden_tap_copy(enc2, l, chunk_n);
                }
                if (pipeline_warm_cb_ && pipeline_expert_io_) {
                    // cmd1 was already committed ahead of cmd2 on the same
                    // serial command queue and uses separate wave metadata
                    // buffers (#277); release our CPU handle without blocking.
                    if (cmd1 != nullptr) {
                        kernels_.release_command_buffer(cmd1);
                        cmd1 = nullptr;
                    }
                    // Keep the miss encoder open: the next layer's attention is
                    // appended after a same-encoder barrier, so the host never
                    // blocks on the expert loads - the GPU waits on the shared
                    // event at first use, and one command-buffer wait covers
                    // the whole layer.
                    pending_warm_cmd_ = cmd2;
                    phase_sampler_.close();
                    pending_warm_enc_ = phase_sampler_.encoder();
                    if (sample) {
                        phase_sampler_.note_event_wait();
                    }
                } else {
                    kernels_.end_compute_encoder(enc2);
                    phase_sampler_.forget();
                    kernels_.commit_async(cmd2);
                    drain_pending_io();
                    if (cmd1 != nullptr) {
                        prof.lap_gpu("moe.L" + std::to_string(l) + ".wave1",
                                     kernels_.wait_completed_gpu_ms(cmd1));
                    }
                    prof.lap_gpu("moe.L" + std::to_string(l) + ".miss",
                                 kernels_.wait_completed_gpu_ms(cmd2));
                }
            }
            if (pending_warm_cmd_ != nullptr) {
                // The deferred command buffer still reads these slots; keep
                // them pinned until it completes.
                pending_dispatch_scope_ = std::move(placement_scope);
            }
        }
    }

    PrefillStageResult result;
    result.updated_activations = act;
    return result;
}

PrefillStats Qwen35MoeRunner::prefill(std::span<const std::int32_t> tokens,
                                      ActivePrefixState& state, std::uint32_t start_pos) {
    if (tokens.empty()) {
        return {};
    }
    if (start_pos + tokens.size() > state.max_seq_len()) {
        throw std::runtime_error("Qwen35MoeRunner::prefill: sequence exceeds capacity");
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Elastic shared staging pool (#340): borrow cold unpinned slots for the
    // duration of this prefill and return them on scope exit so Mode-B decode
    // immediately reclaims the full Expert Cache capacity.
    const bool use_elastic = pool_->elastic_staging() && !elastic_staging_.active();
    if (use_elastic) {
        const std::uint32_t max_chunk =
            std::min(max_chunk_tokens_, static_cast<std::uint32_t>(tokens.size()));
        const auto mode_a_plan = plan_adaptive_mode_a(
            max_chunk, cfg_.n_experts, cfg_.top_k_experts,
            pool_->budget().staging_slots_per_side);
        elastic_staging_ = residency_.borrow_staging(
            mode_a_plan.staging_slots_per_side,
            /*double_buffered=*/mode_a_plan.use_mode_a);
    }
    struct ElasticReset {
        ExpertResidency::StagingScope& s;
        bool own;
        ~ElasticReset() { if (own) s.release(); }
    } elastic_reset{elastic_staging_, use_elastic};
    std::uint32_t offset = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    while (offset < total) {
        const std::uint32_t chunk_n = std::min(max_chunk_tokens_, total - offset);
        auto* ids = reinterpret_cast<std::uint32_t*>(
            static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
        for (std::uint32_t i = 0; i < chunk_n; ++i) {
            ids[i] = static_cast<std::uint32_t>(tokens[offset + i]);
        }
        const bool is_last_chunk = (offset + chunk_n == total);
        run_chunk(chunk_n, start_pos + offset, state, /*flush_tail=*/true,
                  /*prefill_math=*/true, /*no_admit=*/false, /*record_replay=*/false,
                  /*capture_tap=*/is_last_chunk);
        offset += chunk_n;
    }
    state.current_seq_len = start_pos + total;
    const auto t1 = std::chrono::steady_clock::now();
    return PrefillStats{total, std::chrono::duration<double, std::milli>(t1 - t0).count()};
}

// Deferred-miss decode (#123): one command buffer and one compute encoder for
// the whole token. Every routed expert is resolved on the GPU from a slot
// table built with Expert Cache peeks; the GPU-written per-layer miss flags are
// checked after the single wait. A clean pass never touches the host between
// layers; a miss restores the pre-token SSM state and re-runs the token through
// the classic per-layer path, which loads the missing experts.
std::span<const metal::TopKCandidate> Qwen35MoeRunner::decode_step_deferred_miss(
    std::int32_t token_id, std::uint32_t pos, ActivePrefixState& state, std::uint32_t top_k,
    bool provably_warm) {
    drain_pending_admits();
    void* sb = scratch_.native_buffer();
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    ++deferred_miss_passes_;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                                 off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    StageProfiler& prof = StageProfiler::instance();

    // Any deferred encoder from an earlier token must land before the buffers
    // below are reused.
    if (pending_warm_cmd_ != nullptr) {
        void* tail = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        if (pending_warm_enc_ != nullptr) {
            kernels_.end_compute_encoder(pending_warm_enc_);
            pending_warm_enc_ = nullptr;
            phase_sampler_.forget();
        }
        prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
        pending_dispatch_scope_.reset();
    }

    // A miss is only possible when some expert is not resident; when it is,
    // keep the pre-token SSM state so the fallback can replay the token.
    const bool warm = provably_warm;
    if (!warm) {
        snapshot_ssm_state(state);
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
        kernels_.end_compute_encoder(enc);
    }
    ActivationChunk act{sb, off_hidden_, 1, pos, cfg_.d_model};
    for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& lw = layers_[l];
        const RouterBuffers rb = deferred_router_buffers(l);
        // One encoder per layer: the encoder boundary orders layer l against
        // l-1, and the explicit barrier orders the attention phase's writes
        // from the MoE reads that used to live in a separate command buffer.
        void* enc = kernels_.begin_concurrent_compute_encoder(cmd);
        const std::uint32_t layer_k =
            (moe_topk_.top_k > 0 && moe_topk_.top_p == 0.0f &&
             !moe_topk_.is_edge_layer(l, cfg_.n_layers))
                ? std::min(moe_topk_.top_k, cfg_.top_k_experts)
                : cfg_.top_k_experts;
        run_attn_phase(enc, lw, state, act, /*gpu_router=*/true, rb, layer_k);
        kernels_.encode_barrier(enc);
        run_shared_expert(enc, lw, 1);
        encode_layer_moe(enc, lw, 0, 1, layer_k, rb.topk_ids, rb.topk_weights,
                         off_moe_out_, 0, rb.slot_table, rb.topk_slots);
        kernels_.encode_barrier(enc);
        encode_residual_adds(enc, 1, true, false);
        encode_hidden_tap_copy(enc, l, 1);
        kernels_.end_compute_encoder(enc);
    }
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
        if (!warm) {
            restore_ssm_state(state);
        }
        // The prediction was wrong: this token cannot be repaired inside the
        // command buffer, so replay it through the classic path (which loads
        // the missing experts) and stay on that path until the cache has been
        // miss-free long enough to trust another optimistic pass.
        miss_free_streak_ = 0;
        ++deferred_miss_fallbacks_;
        // Replay the token through the classic path: it partitions each layer
        // on the host, streams the missing experts and waits for their I/O.
        run_chunk(1, pos, state, /*flush_tail=*/false);
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            if (pending_warm_enc_ != nullptr) {
                kernels_.end_compute_encoder(pending_warm_enc_);
                pending_warm_enc_ = nullptr;
                phase_sampler_.forget();
            }
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
            pending_dispatch_scope_.reset();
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
        // Warm pass: the optimistic pass paid for itself.
        ++miss_free_streak_;
        // Replay the Expert Cache admissions the classic path would
        // have done per layer (promotions only; everything routed was resident).
        for (std::uint32_t l = 0; l < cfg_.n_layers; ++l) {
            const RouterBuffers rb = deferred_router_buffers(l);
            const auto* gid = reinterpret_cast<const std::uint32_t*>(
                static_cast<const std::uint8_t*>(scratch_.contents()) + rb.topk_ids);
            const std::uint32_t layer_k =
                (moe_topk_.top_k > 0 && moe_topk_.top_p == 0.0f &&
                 !moe_topk_.is_edge_layer(l, cfg_.n_layers))
                    ? std::min(moe_topk_.top_k, cfg_.top_k_experts)
                    : cfg_.top_k_experts;
            LayerPlacementRequest req;
            req.layer = l;
            req.routed_experts = std::span<const std::uint32_t>(gid, layer_k);
            req.mode = PlacementMode::ModeBDecode;
            req.verify_policy = VerifyAdmissionPolicy::AdmitAll;
            req.ring_slots = 0u;
            req.allow_admission = true;
            req.deduplicate = false;
            req.admit_misses_to_cache = false;
            (void)residency_.place_layer(req);
        }
    }
    if (hidden_tap_ != nullptr && hidden_tap_->configured()) {
        hidden_tap_->set_captured_tokens(1u);
    }
    state.current_seq_len = pos + 1u;
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::span<const metal::TopKCandidate> Qwen35MoeRunner::decode_step(std::int32_t token_id,
                                                                  std::uint32_t pos,
                                                                  ActivePrefixState& state,
                                                                  std::uint32_t top_k) {
    if (pos >= state.max_seq_len()) {
        throw std::runtime_error("Qwen35MoeRunner::decode_step: position exceeds capacity");
    }
    // Attribute this token's command-buffer waits and encoders to the stage
    // profiler (issue #121); inert unless M1INFER_STAGE_PROFILE is set.
    [[maybe_unused]] const auto dispatch_scope = StageProfiler::instance().token_scope();
    // Only attempt the optimistic single-command-buffer pass when it is
    // predicted to pay: every expert resident, or a run of miss-free tokens.
    // Otherwise stay on the classic path, which streams just the missing
    // experts instead of replaying the whole token (#127).
    bool provably_warm = false;
    bool use_deferred = false;
    const bool moe_topk_static_ok =
        !moe_topk_.enabled() || (moe_topk_.top_k > 0 && moe_topk_.top_p == 0.0f);
    if (deferred_miss_decode_ && moe_topk_static_ok) {
        use_deferred = miss_free_streak_ >= min_miss_free_tokens_;
        if (!use_deferred) {
            provably_warm = all_experts_resident();
            use_deferred = provably_warm;
        }
    }
    if (use_deferred) {
        return decode_step_deferred_miss(token_id, pos, state, top_k, provably_warm);
    }
    const std::uint64_t misses_before = residency_.stats().misses;
    const std::uint32_t slot = decode_slot_ & 1u;
    decode_slot_ ^= 1u;
    auto* ids = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(scratch_.contents()) +
                                            off_token_ids_);
    ids[0] = static_cast<std::uint32_t>(token_id);
    run_chunk(1, pos, state, /*flush_tail=*/false);

    StageProfiler& prof = StageProfiler::instance();
    const std::uint32_t k =
        std::clamp<std::uint32_t>(top_k, 1u, std::min<std::uint32_t>(256u, cfg_.vocab_size));
    if (pending_warm_cmd_ != nullptr && pending_warm_enc_ != nullptr) {
        // The last layer's command buffer is still open: append the LM head and
        // top-k to it after an explicit barrier instead of paying another
        // command-buffer round trip. One wait covers the whole tail.
        void* tail = pending_warm_cmd_;
        pending_warm_cmd_ = nullptr;
        void* enc = pending_warm_enc_;
        pending_warm_enc_ = nullptr;
        kernels_.encode_barrier(enc);
        run_lm_head(enc, 0);
        kernels_.encode_topk(enc, scratch_.native_buffer(), off_logits_,
                             scratch_.native_buffer(), off_topk_out_[slot],
                             scratch_.native_buffer(), off_topk_scratch_, cfg_.vocab_size, k,
                             false);
        kernels_.end_compute_encoder(enc);
        phase_sampler_.forget();
        kernels_.commit_async(tail);
        prof.lap_gpu("moe.tail", kernels_.wait_completed_gpu_ms(tail));
        pending_dispatch_scope_.reset();
    } else {
        if (pending_warm_cmd_ != nullptr) {
            void* tail = pending_warm_cmd_;
            pending_warm_cmd_ = nullptr;
            prof.lap_gpu("moe.tail", kernels_.commit_and_wait_gpu_ms(tail));
            pending_dispatch_scope_.reset();
        }
        drain_pending_io();
        void* cmd = kernels_.new_command_buffer();
        void* enc = kernels_.begin_compute_encoder(cmd);
        run_lm_head(enc, 0);
        kernels_.encode_topk(enc, scratch_.native_buffer(), off_logits_,
                             scratch_.native_buffer(), off_topk_out_[slot],
                             scratch_.native_buffer(), off_topk_scratch_, cfg_.vocab_size, k,
                             false);
        kernels_.end_compute_encoder(enc);
        kernels_.commit_async(cmd);
        prof.lap_gpu("moe.lm_head", kernels_.wait_completed_gpu_ms(cmd));
    }
    state.current_seq_len = pos + 1u;
    if (residency_.stats().misses == misses_before) {
        ++miss_free_streak_;
    } else {
        miss_free_streak_ = 0;
    }
    const auto* ptr = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_topk_out_[slot]);
    return std::span<const metal::TopKCandidate>(ptr, k);
}

std::vector<float> Qwen35MoeRunner::eval_logits_f32(std::span<const std::int32_t> tokens,
                                                    ActivePrefixState& state,
                                                    std::uint32_t start_pos) {
    if (tokens.empty()) {
        throw std::invalid_argument("Qwen35MoeRunner::eval_logits_f32: empty tokens");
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
    return std::vector<float>(logits_ptr, logits_ptr + cfg_.vocab_size);
}

WarmPrefillResult Qwen35MoeRunner::prefill_warm(std::span<const std::int32_t> tokens,
                                                Qwen35PrefixPool& prefix_pool,
                                                ActivePrefixState& state,
                                                const WarmPrefillOptions& opts) {
    return run_warm_turn(*this, prefix_pool, tokens, state, opts, WarmTurnPolicy{});
}

std::vector<float> Qwen35MoeRunner::eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                                         Qwen35PrefixPool& prefix_pool,
                                                         ActivePrefixState& state,
                                                         const WarmPrefillOptions& opts,
                                                         WarmPrefillResult* out_result) {
    return run_eval_logits_warm(*this, prefix_pool, tokens, state, opts, out_result,
                                WarmTurnPolicy{});
}

void Qwen35MoeRunner::forward_verify_batch(std::span<const std::int32_t> tokens,
                                           std::uint32_t start_pos,
                                           ActivePrefixState& state,
                                           bool no_admit,
                                           bool record_replay) {
    if (tokens.empty()) {
        return;
    }
    const std::uint32_t m = static_cast<std::uint32_t>(tokens.size());
    if (m > max_chunk_tokens_) {
        throw std::invalid_argument("Qwen35MoeRunner::forward_verify_batch: batch exceeds max_chunk_tokens");
    }
    if (start_pos + m > state.max_seq_len()) {
        throw std::runtime_error("Qwen35MoeRunner::forward_verify_batch: sequence exceeds capacity");
    }
    auto* ids = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(scratch_.contents()) + off_token_ids_);
    for (std::uint32_t i = 0; i < m; ++i) {
        ids[i] = static_cast<std::uint32_t>(tokens[i]);
    }
    run_chunk(m, start_pos, state, /*flush_tail=*/true, /*prefill_math=*/false, no_admit,
              record_replay);
    state.current_seq_len = start_pos + m;
}

void Qwen35MoeRunner::rollback_replay_to(ActivePrefixState& state, std::uint32_t accepted_tokens) {
    void* cmd = kernels_.new_command_buffer();
    replay_rollback_.rollback_to(cmd, gdn_, state, accepted_tokens, {}, nullptr, /*keep_record=*/true);
    kernels_.commit_and_wait(cmd);
}

void Qwen35MoeRunner::drain_pending_admits() {
    if (pending_admit_batches_.empty()) return;
    auto batches = std::move(pending_admit_batches_);
    pending_admit_batches_.clear();
    std::exception_ptr first_err;
    for (auto& batch : batches) {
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

std::size_t Qwen35MoeRunner::admit_accepted_verify_experts(std::uint32_t accepted_tokens) {
    drain_pending_admits();
    const std::uint32_t rows = std::min(accepted_tokens, verify_routed_tokens_);
    if (rows == 0 || verify_routed_ids_.empty()) {
        return 0;
    }
    std::size_t admitted = 0;
    const std::size_t count = static_cast<std::size_t>(rows) * cfg_.top_k_experts;
    pending_admit_batches_.reserve(verify_routed_ids_.size());
    std::vector<std::uint32_t> valid_ids;
    valid_ids.reserve(count);
    for (std::uint32_t l = 0; l < verify_routed_ids_.size(); ++l) {
        if (verify_routed_ids_[l].size() < count) {
            continue;
        }
        valid_ids.clear();
        for (std::size_t i = 0; i < count; ++i) {
            if (verify_routed_ids_[l][i] < cfg_.n_experts) {
                valid_ids.push_back(verify_routed_ids_[l][i]);
            }
        }
        const auto loads = residency_.admit_accepted_with_slots(l, valid_ids);
        std::vector<ExpertLoadItem> items;
        items.reserve(loads.size());
        for (const auto& m : loads) {
            items.push_back({m.expert_id, m.pool_id, m.slot_index});
        }
        if (!items.empty()) {
            // Stream real expert weights + background SoA repack asynchronously
            // so I/O overlaps with rollback and the next draft round; drained
            // before the next target verify/decode reads ExpertCache.
            // #361: submit-time callback (worker-run, joined by wait()) so
            // the drain above can never race a still-repacking slot; on I/O
            // error the repack is skipped and wait() rethrows.
            std::vector<std::uint32_t> slots;
            if (pool_->soa_repack_enabled()) {
                slots.reserve(items.size());
                for (const auto& it : items) {
                    if (it.pool_id == 0u) slots.push_back(it.slot_index);
                }
            }
            auto batch = submit_expert_loads(
                l, items, /*ring_side=*/0u, /*high_priority=*/true,
                slots.empty() ? std::function<void(bool)>{}
                              : std::function<void(bool)>{
                                    [this, l, slots = std::move(slots)](bool ok) {
                                        if (!ok) return;
                                        for (const std::uint32_t slot : slots) {
                                            (void)pool_->repack_expert_slot_soa(l, slot);
                                        }
                                    }});
            pending_admit_batches_.push_back(std::move(batch));
            admitted += items.size();
        }
    }
    return admitted;
}

void Qwen35MoeRunner::run_lm_head_wait(std::uint32_t token_row_idx) {
    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    run_lm_head(enc, token_row_idx);
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);
}

std::vector<metal::TopKCandidate> Qwen35MoeRunner::topk_verify_rows(std::uint32_t n_rows,
                                                                    std::uint32_t top_k) {
    if (n_rows == 0u) {
        return {};
    }
    if (n_rows > allocated_max_chunk_tokens_ || n_rows > 8u) {
        throw std::invalid_argument(
            "Qwen35MoeRunner::topk_verify_rows: n_rows must be in [1, min(8, max_chunk_tokens)]");
    }
    const std::size_t vocab = cfg_.vocab_size;
    const std::uint32_t eff_k = std::max<std::uint32_t>(
        1u, std::min<std::uint32_t>(top_k, std::min<std::uint32_t>(cfg_.vocab_size, 256u)));
    if (verify_lm_cap_rows_ < n_rows || verify_lm_cap_topk_ < eff_k) {
        const std::uint32_t alloc_rows = std::max(n_rows, 8u);
        const std::uint32_t alloc_k = std::max(eff_k, 256u);
        const std::size_t alloc_logits =
            ((static_cast<std::size_t>(alloc_rows) * vocab * sizeof(float)) + 255u) & ~std::size_t(255u);
        const std::size_t alloc_topk =
            ((static_cast<std::size_t>(alloc_rows) * alloc_k * sizeof(metal::TopKCandidate)) + 255u) & ~std::size_t(255u);
        const std::uint64_t need = page_align(alloc_logits + alloc_topk);
        verify_lm_buf_.release();
        if (ledger_ != nullptr && verify_lm_reserved_ > 0u) {
            ledger_->release(verify_lm_reserved_, LedgerCategory::Scratch);
            verify_lm_reserved_ = 0u;
        }
        if (ledger_ != nullptr) {
            verify_lm_reserved_ = ledger_->reserve(need, LedgerCategory::Scratch);
        }
        verify_lm_buf_ = metal::ZeroCopyBuffer(need);
        verify_lm_cap_rows_ = alloc_rows;
        verify_lm_cap_topk_ = alloc_k;
    }

    const std::size_t off_v_logits = 0u;
    const std::size_t off_v_topk =
        ((static_cast<std::size_t>(verify_lm_cap_rows_) * vocab * sizeof(float)) + 255u) & ~std::size_t(255u);
    void* sb = scratch_.native_buffer();
    void* vb = verify_lm_buf_.native_buffer();

    void* cmd = kernels_.new_command_buffer();
    void* enc = kernels_.begin_compute_encoder(cmd);
    if (can_fuse_rmsnorm_linear(&output_weight_, 1, n_rows)) {
        encode_rmsnorm_linear(kernels_, enc, output_weight_, sb, off_hidden_, output_norm_,
                              nullptr, 0, vb, off_v_logits, n_rows, cfg_.rms_norm_eps,
                              0.0f, 1.0f, true, false, true, false, true, false);
    } else {
        kernels_.encode_rmsnorm(enc, sb, off_hidden_, output_norm_.mtl_buffer, output_norm_.offset,
                                sb, off_norm_, n_rows, cfg_.d_model, cfg_.rms_norm_eps,
                                0.0f, true, false, true);
        encode_linear(kernels_, enc, output_weight_, sb, off_norm_, vb, off_v_logits,
                      n_rows, true, false);
    }
    for (std::uint32_t r = 0; r < n_rows; ++r) {
        const std::size_t row_logits_off = off_v_logits + static_cast<std::size_t>(r) * vocab * sizeof(float);
        const std::size_t row_topk_off =
            off_v_topk + static_cast<std::size_t>(r) * eff_k * sizeof(metal::TopKCandidate);
        kernels_.encode_topk(enc, vb, row_logits_off, vb, row_topk_off, sb, off_topk_scratch_,
                             cfg_.vocab_size, eff_k, false);
    }
    kernels_.end_compute_encoder(enc);
    kernels_.commit_and_wait(cmd);

    const auto* cands = reinterpret_cast<const metal::TopKCandidate*>(
        static_cast<const std::uint8_t*>(verify_lm_buf_.contents()) + off_v_topk);
    return std::vector<metal::TopKCandidate>(
        cands, cands + static_cast<std::size_t>(n_rows) * eff_k);
}

std::vector<std::int32_t> Qwen35MoeRunner::greedy_verify_rows(std::uint32_t n_rows) {
    const auto top = topk_verify_rows(n_rows, 1u);
    std::vector<std::int32_t> out(top.size());
    for (std::size_t r = 0; r < top.size(); ++r) {
        out[r] = static_cast<std::int32_t>(top[r].token_id);
    }
    return out;
}

MoeRunnerSnapshot Qwen35MoeRunner::snapshot() const {
    MoeRunnerSnapshot snap;
    snap.scratch_bytes = scratch_reserved_;
    populate_moe_snapshot_common(snap, pool_, ledger_);
    snap.io_drains = io_drains_;
    snap.io_blocking_drains = io_blocking_drains_;
    snap.deferred_miss_passes = deferred_miss_passes_;
    snap.deferred_miss_fallbacks = deferred_miss_fallbacks_;
    snap.mode_b_split_wave_dispatches = mode_b_split_wave_dispatches_;
    snap.mode_a_staging_soa_dispatches = mode_a_staging_soa_dispatches_;
    snap.mode_a_staging_aos_dispatches = mode_a_staging_aos_dispatches_;
    snap.qwen35 = Qwen35MoeDiagnostics{replay_rollback_.storage_bytes()};
    return snap;
}

std::span<const float> Qwen35MoeRunner::verify_logits_row(std::uint32_t token_row_idx) {
    run_lm_head_wait(token_row_idx);
    return std::span<const float>(logits_ptr(), cfg_.vocab_size);
}

const float* Qwen35MoeRunner::logits_ptr() const {
    return reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(scratch_.contents()) + off_logits_);
}

} // namespace m1infer::core
