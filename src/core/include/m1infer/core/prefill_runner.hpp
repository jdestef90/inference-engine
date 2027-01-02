#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace m1infer::core {

inline constexpr std::uint32_t kDefaultPrefillChunkTokens = 2048;
inline constexpr std::uint32_t kDefaultRamResidentPrefillChunkTokens = 2048;
inline constexpr std::uint32_t kDefaultExpertStreamedPrefillChunkTokens = 4096;
inline constexpr double kDefaultPrefillCmdBufBudgetMs = 2000.0;

// Bounds how many layers are encoded into one Metal command buffer during
// unprofiled RAM-Resident prefill so no single GPU submission risks a macOS
// GPU watchdog timeout (MTLCommandBufferErrorTimeout, ~2 s cap).
class PrefillCommandBufferBudget {
public:
    explicit PrefillCommandBufferBudget(
        double budget_ms = kDefaultPrefillCmdBufBudgetMs,
        std::uint32_t max_layers_override = 0,
        double safety_factor = 0.85)
        : budget_ms_(budget_ms),
          target_ms_(budget_ms * safety_factor),
          max_layers_override_(max_layers_override) {}

    // Returns the maximum number of layers to encode in the next command
    // buffer given `remaining_layers` and the current chunk token count.
    std::uint32_t next_layer_batch(std::uint32_t remaining_layers,
                                   std::uint32_t chunk_tokens) const {
        if (remaining_layers == 0) return 0;
        if (max_layers_override_ > 0) {
            return std::min(remaining_layers, max_layers_override_);
        }
        if (budget_ms_ <= 0.0) {
            return remaining_layers;
        }
        if (est_ms_per_layer_ <= 0.0 || last_chunk_tokens_ == 0) {
            // Conservative cold start before observing GPU time per layer:
            // encode 1 layer so a large unprofiled chunk (e.g. 2048 tokens on
            // Gemma-4-12b at ~0.92 s/layer) cannot exceed the watchdog.
            return 1;
        }
        const double scale =
            static_cast<double>(chunk_tokens) / static_cast<double>(last_chunk_tokens_);
        const double scaled_ms_per_layer = est_ms_per_layer_ * std::max(0.25, scale);
        if (scaled_ms_per_layer <= 0.0) {
            return remaining_layers;
        }
        const auto count = static_cast<std::uint32_t>(
            std::floor(target_ms_ / scaled_ms_per_layer));
        return std::clamp<std::uint32_t>(count, 1u, remaining_layers);
    }

    // Records the observed GPU execution time for a completed layer batch.
    void record_batch(std::uint32_t layers_executed,
                      std::uint32_t chunk_tokens,
                      double gpu_ms) {
        if (layers_executed == 0 || chunk_tokens == 0 || gpu_ms <= 0.0) return;
        const double sample = gpu_ms / static_cast<double>(layers_executed);
        if (est_ms_per_layer_ <= 0.0 || last_chunk_tokens_ != chunk_tokens) {
            est_ms_per_layer_ = sample;
        } else {
            // Track the slower of the EWMA and latest sample so growing
            // attention context or WindowServer contention shrinks batches.
            const double ewma = 0.7 * est_ms_per_layer_ + 0.3 * sample;
            est_ms_per_layer_ = std::max(ewma, sample * 0.9);
        }
        last_chunk_tokens_ = chunk_tokens;
    }

    double budget_ms() const { return budget_ms_; }
    double estimated_ms_per_layer() const { return est_ms_per_layer_; }
    std::uint32_t max_layers_override() const { return max_layers_override_; }

private:
    double budget_ms_ = kDefaultPrefillCmdBufBudgetMs;
    double target_ms_ = kDefaultPrefillCmdBufBudgetMs * 0.85;
    std::uint32_t max_layers_override_ = 0;
    double est_ms_per_layer_ = 0.0;
    std::uint32_t last_chunk_tokens_ = 0;
};

enum class ResidencyMode {
    RamResident,
    ExpertStreamed,
};

// ADR-0011: Expert-Streamed models default to 4,096-token prefill chunks when
// the Memory Ledger has headroom for the larger activation scratch; RAM-Resident
// models retain 2,048-token chunks.
inline constexpr std::uint32_t default_prefill_chunk_tokens(ResidencyMode mode,
                                                            bool has_budget_headroom = true) {
    if (mode == ResidencyMode::ExpertStreamed && has_budget_headroom) {
        return kDefaultExpertStreamedPrefillChunkTokens;
    }
    return kDefaultRamResidentPrefillChunkTokens;
}

struct TensorSlice {
    const void* mtl_buffer = nullptr;
    std::size_t offset = 0;
    metal::QuantType qtype = metal::QuantType::F32;
    std::uint64_t ne[4] = {1, 1, 1, 1};
};

// Non-owning view into a single layer's resident weights (RAM-Resident or
// Expert-Streamed pinned dense weights).
struct LayerWeightsView {
    std::uint32_t layer_idx = 0;
    bool is_full_attention = false;

    // Common norms & dense FFN (SwiGLU)
    TensorSlice attn_norm;
    TensorSlice post_attention_norm;
    TensorSlice ffn_gate;
    TensorSlice ffn_up;
    TensorSlice ffn_down;
    // Gemma4 sandwich norms / output scale (unused by qwen35).
    TensorSlice ffn_norm;
    TensorSlice ffn_post_norm;
    float layer_output_scale = 1.0f;
    bool has_layer_output_scale = false;

    // GatedDeltaNet SSM weights (!is_full_attention)
    TensorSlice attn_qkv;
    TensorSlice attn_gate;
    TensorSlice ssm_a;
    TensorSlice ssm_dt_bias;
    TensorSlice ssm_alpha;
    TensorSlice ssm_beta;
    TensorSlice ssm_conv1d;
    TensorSlice ssm_norm;
    TensorSlice ssm_out;

    // Full-attention weights (is_full_attention)
    TensorSlice attn_q;
    TensorSlice attn_k;
    TensorSlice attn_v;
    TensorSlice attn_output;
    TensorSlice attn_q_norm;
    TensorSlice attn_k_norm;
};

struct ActivationChunk {
    void* mtl_buffer = nullptr;
    std::size_t offset = 0;
    std::uint32_t n_tokens = 0;
    std::uint32_t start_pos = 0;
    std::uint32_t d_model = 0;
    // Prefill work runs the large-M kernels (tiled GEMM + tiled FlashAttention)
    // for every chunk size so a prompt's result does not depend on how it was
    // split. Decode and MTP verification leave this false to keep their
    // latency path and greedy identity with decode_step.
    bool prefill_math = false;
};

struct PrefixCheckpointRef {
    std::uint32_t layer_idx = 0;
    std::uint32_t token_pos = 0;
};

// Per-request active Prefix State (KV Pages for full-attention layers +
// strict FP32 GatedDeltaNetState for hybrid SSM layers).
struct ActivePrefixState {
    struct AttentionLayerKv {
        std::uint32_t layer_idx = 0;
        metal::ZeroCopyBuffer k_pages;
        metal::ZeroCopyBuffer v_pages;
        // Sparse Attention Indexer K (F16, one shared head) is part of the KV
        // Pages, not caller-owned: it is addressed by the same page table and
        // counted in allocated_bytes().
        metal::ZeroCopyBuffer indexer_k_pages;
        void* k_pages_mtl = nullptr;
        void* v_pages_mtl = nullptr;
        void* indexer_k_pages_mtl = nullptr;
        // True when k_pages/v_pages are owned bounded SWA ring buffers
        // indexed via ActivePrefixState::swa_page_table_buf (pt[p] = p % ring_pages).
        bool is_swa_ring = false;
        std::uint32_t ring_pages = 0;

        void* k_buf() const { return k_pages_mtl ? k_pages_mtl : k_pages.native_buffer(); }
        void* v_buf() const { return v_pages_mtl ? v_pages_mtl : v_pages.native_buffer(); }
        void* indexer_k_buf() const {
            return indexer_k_pages_mtl ? indexer_k_pages_mtl
                                       : indexer_k_pages.native_buffer();
        }
    };

    std::uint32_t n_layers = 0;
    std::uint32_t page_tokens = 256;
    std::uint32_t max_pages = 0;
    std::uint32_t current_seq_len = 0;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
    metal::PagedAttentionConfig attn_cfg{};

    metal::ZeroCopyBuffer page_table_buf; // uint32_t[max_pages] identity map for tracer bullet
    // Optional bounded ring page table for SWA layers: swa_pt[p] = p % ring_pages.
    metal::ZeroCopyBuffer swa_page_table_buf;
    std::vector<AttentionLayerKv> attn_kv;
    std::vector<metal::GatedDeltaNetState> ssm_states;
    // Strict FP32 rolling conv states for short-conv hybrid families (e.g. lfm2moe:
    // (l_cache - 1) * d_model * sizeof(float) per short-conv layer, zero SSM state).
    std::vector<metal::ZeroCopyBuffer> conv_states;
    // Maps layer_idx -> index in attn_kv, ssm_states, or conv_states
    std::vector<std::size_t> layer_state_index;
    std::vector<bool> layer_is_full_attention;

    // Optional RAII MemoryLedger reservation covering owned buffers (unpooled
    // KV pages, page tables, conv states) under LedgerCategory::PrefixState.
    struct LedgerLease {
        MemoryLedger* ledger = nullptr;
        std::uint64_t reserved_bytes = 0;
        LedgerCategory category = LedgerCategory::PrefixState;

        LedgerLease() = default;
        LedgerLease(MemoryLedger* l,
                    std::uint64_t bytes,
                    LedgerCategory cat = LedgerCategory::PrefixState)
            : ledger(l), reserved_bytes(bytes), category(cat) {}
        ~LedgerLease() { release(); }

        LedgerLease(const LedgerLease&) = delete;
        LedgerLease& operator=(const LedgerLease&) = delete;
        LedgerLease(LedgerLease&& other) noexcept
            : ledger(std::exchange(other.ledger, nullptr)),
              reserved_bytes(std::exchange(other.reserved_bytes, 0)),
              category(other.category) {}
        LedgerLease& operator=(LedgerLease&& other) noexcept {
            if (this != &other) {
                release();
                ledger = std::exchange(other.ledger, nullptr);
                reserved_bytes = std::exchange(other.reserved_bytes, 0);
                category = other.category;
            }
            return *this;
        }

        void release() noexcept {
            if (ledger != nullptr && reserved_bytes > 0) {
                ledger->release(reserved_bytes, category);
            }
            ledger = nullptr;
            reserved_bytes = 0;
        }
    };

    LedgerLease ledger_lease;

    void* page_table_for(const AttentionLayerKv& kv) const {
        if (kv.is_swa_ring && swa_page_table_buf.native_buffer() != nullptr) {
            return swa_page_table_buf.native_buffer();
        }
        return page_table_buf.native_buffer();
    }
    const std::uint32_t* page_table_data_for(const AttentionLayerKv& kv) const {
        if (kv.is_swa_ring && swa_page_table_buf.contents() != nullptr) {
            return static_cast<const std::uint32_t*>(swa_page_table_buf.contents());
        }
        return static_cast<const std::uint32_t*>(page_table_buf.contents());
    }

    std::uint32_t max_seq_len() const { return max_pages * page_tokens; }
    std::uint64_t allocated_bytes() const;
    void reset();
};

struct PrefillStageResult {
    ActivationChunk updated_activations;
    std::vector<std::uint32_t> written_kv_pages;
    std::vector<PrefixCheckpointRef> prefix_checkpoints;
};

// Layer-stage execution seam (GLOSSARY.md, ARCHITECTURE.md §6):
// advances a chunk of token activations through one layer and updates
// ActivePrefixState, decoupling compute backends from the prefix tree,
// Prefix Store, and decode loop.
class PrefillRunner {
public:
    virtual ~PrefillRunner() = default;

    virtual PrefillStageResult run_layer_stage(void* cmd_buf,
                                               const ActivationChunk& activation_chunk,
                                               const LayerWeightsView& layer_weights,
                                               ActivePrefixState& active_prefix_state) = 0;

    virtual std::uint32_t max_chunk_tokens() const = 0;
    virtual void set_max_chunk_tokens(std::uint32_t chunk_tokens) = 0;
};

} // namespace m1infer::core
