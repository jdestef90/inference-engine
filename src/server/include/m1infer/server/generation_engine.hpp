#pragma once

#include <m1infer/core/model_coordinator.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>
#include <m1infer/core/ple_table_cache.hpp>
#include <m1infer/core/spec_policy.hpp>
#include <m1infer/server/model_registry.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::server {

// Prefix State at or above this many tokens is flushed to the Prefix Store
// on graceful shutdown (ADR-0007, ARCHITECTURE.md §9).
inline constexpr std::uint32_t kMinShutdownFlushTokens = 512;

enum class GenerationPhase { PrefixRestore, Prefill, Decode };

struct GenerationCallbacks {
    std::function<void()> on_keepalive;          // prefill chunk / swap heartbeat
    std::function<bool()> should_abort;          // client disconnect / shutdown
    std::function<void(std::string_view)> on_token; // raw decoded token piece
    // Optional: notified on coarse request lifecycle phase transitions.
    std::function<void(GenerationPhase, std::uint64_t cached_tokens)> on_phase;
    // Optional: returns true once when reasoning_budget is exhausted and the
    // engine must inject the family closing tag into the active decode state
    // before sampling subsequent tokens.
    std::function<bool()> should_inject_reasoning_close;
    // Optional: pre-tokenized prompt IDs from the HTTP layer to avoid
    // re-tokenizing the full prompt inside GenerationEngine::generate.
    std::span<const std::int32_t> pretokenized_prompt{};
};

enum class StopKind { Stop, Length, Aborted };

struct Timings {
    std::int64_t prompt_n = 0;
    std::int64_t cache_n = 0;
    std::int64_t predicted_n = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    double swap_ms = 0.0;
    double prefix_restore_ms = 0.0;
    // Coarse always-on stage timers and telemetry (no M1INFER_STAGE_PROFILE needed).
    double prefill_attn_ms = 0.0;
    double prefill_ssm_ms = 0.0;
    double prefill_moe_ms = 0.0;
    double ple_wait_ms = 0.0;
    double sparse_gather_ms = 0.0;
    std::uint64_t kv_len = 0;
    bool sparse_indexer_active = false;
    std::uint64_t spec_drafted = 0;
    std::uint64_t spec_accepted = 0;
    std::uint64_t spec_steps = 0;
};

struct GenerationResult {
    std::uint32_t prompt_tokens = 0;
    Timings timings;
    StopKind stop = StopKind::Stop;
    bool swapped = false; // this turn loaded/swapped the model weights
};

struct EngineStatus {
    bool loaded = false;
    std::string model_id;
    std::string residency_mode; // "RAM-Resident" / "Expert-Streamed" / ""
    std::uint64_t ledger_ceiling_bytes = 0;
    std::uint64_t ledger_reserved_bytes = 0;
    std::uint64_t ledger_weights_bytes = 0;
    std::uint64_t ledger_caches_bytes = 0;
    std::uint64_t ledger_scratch_bytes = 0;
    std::uint64_t ledger_prefix_state_bytes = 0;
    std::uint64_t prefix_store_bytes = 0;
    std::uint32_t prefix_store_segments = 0;
    std::uint64_t prefix_store_sync_flushes = 0;
    std::uint64_t prefix_store_async_enqueued = 0;
    std::uint64_t prefix_store_async_completed = 0;
    std::uint64_t prefix_store_async_dropped = 0;
    std::uint64_t prefix_store_async_rejected = 0;
    std::uint32_t prefill_chunk_tokens = 2048;
    // NVMe PLE stream cache (qwen4exp Expert-Streamed). Absent for families
    // without a PLE table; /status renders it as null in that case.
    bool has_ple_cache = false;
    core::PleCacheStats ple_cache;
    // Sparse Attention Indexer availability (qwen4exp full-attention layers).
    // Families without an indexer leave `has_sparse_indexer` false so /status
    // renders it as null; when it is present but disabled, `reason` says why.
    bool has_sparse_indexer = false;
    bool sparse_indexer_enabled = false;
    std::string sparse_indexer_reason;
    // Cross-swap persistence counters (ticket #282).
    std::uint64_t shader_library_compiles = 0;
    std::uint64_t shader_pipeline_compiles = 0;
    std::uint64_t tokenizer_parses = 0;
};

// Generation seam between the HTTP layer and a concrete model runner.
// chat_template() may return "" (HTTP layer falls back to ChatML).
class GenerationEngine : public core::CoordinatedEngine {
public:
    ~GenerationEngine() override = default;

    virtual std::uint32_t max_context_tokens(const ModelEntry& entry) = 0;
    virtual std::uint32_t prompt_token_count(const ModelEntry& entry,
                                             std::string_view rendered_prompt) = 0;
    virtual std::string chat_template(const ModelEntry& entry) = 0;
    virtual GenerationResult generate(const ModelEntry& entry,
                                      std::string_view rendered_prompt,
                                      const ResolvedSampling& sampling,
                                      std::uint32_t max_tokens,
                                      std::uint64_t seed,
                                      const GenerationCallbacks& callbacks) = 0;
    virtual EngineStatus status() const = 0;
    // GGUF architecture of `entry` ("qwen35", "gemma4", ...), used by the
    // HTTP layer to select the family-native streaming parser. Default ""
    // keeps the qwen35 parser (test fakes).
    virtual std::string architecture(const ModelEntry& entry) {
        (void)entry;
        return "";
    }
    // Flushes eligible >=512-token Prefix State; returns segments flushed.
    std::size_t flush_prefix_state_on_shutdown() override = 0;
    void unload() override = 0;

    // Loads `entry`'s weights/pools (no-op when already resident). Invoked by
    // the Model Coordinator inside the zero-overlap swap protocol, after the
    // outgoing model was flushed, released, and verified at 0 resident bytes.
    // The coordinator seam is `core::ModelDescriptor`; there is no sliced
    // ModelEntry overload.
    // Resident model bytes per the Memory Ledger (0 when unloaded).
    std::uint64_t resident_model_bytes() const override;
    // Memory-pressure ladder step 1: flush then shed cold in-RAM Prefix State.
    // Returns segments shed/flushed.
    std::size_t shed_cold_prefix_state() override;
    // Memory-pressure ladder step 2: trim the Expert Cache by up to `bytes`.
    // Forwards to the pluggable callback when one is registered; dense
    // RAM-Resident engines have no expert cache and return false.
    bool trim_expert_cache(std::size_t bytes) override;
    virtual void set_expert_cache_trim_callback(std::function<bool(std::size_t)> callback);
    // Memory-pressure ladder step 3: prefill chunk step-down (2048->1024->512).
    void set_prefill_chunk_tokens(std::uint32_t tokens) override;
    std::uint32_t prefill_chunk_tokens() const override;
    virtual std::string_view kv_quant_mode() const { return "q8_0"; }
    // Tokenizes a rendered prompt for the prefix-affinity queue (token-level
    // affinity, finding #7). Default {} = tokenization unavailable, in which
    // case queue selection falls back explicitly to FIFO.
    virtual std::vector<std::int32_t> tokenize_prompt(const ModelEntry& entry,
                                                      std::string_view rendered_prompt);
    // Optional Memory Ledger accessor for proactive soft-ceiling telemetry (#336).
    virtual core::MemoryLedger* memory_ledger() { return nullptr; }

protected:
    std::function<bool(std::size_t)> expert_cache_trim_callback_;
};

inline std::uint64_t GenerationEngine::resident_model_bytes() const {
    const EngineStatus st = status();
    return st.loaded ? st.ledger_reserved_bytes : 0;
}

inline std::size_t GenerationEngine::shed_cold_prefix_state() {
    return 0;
}

inline bool GenerationEngine::trim_expert_cache(std::size_t bytes) {
    return expert_cache_trim_callback_ ? expert_cache_trim_callback_(bytes) : false;
}

inline void GenerationEngine::set_expert_cache_trim_callback(
    std::function<bool(std::size_t)> callback) {
    expert_cache_trim_callback_ = std::move(callback);
}

inline void GenerationEngine::set_prefill_chunk_tokens(std::uint32_t) {}

inline std::uint32_t GenerationEngine::prefill_chunk_tokens() const {
    return 2048;
}

inline std::vector<std::int32_t> GenerationEngine::tokenize_prompt(const ModelEntry&,
                                                                   std::string_view) {
    return {};
}

// --- System/tools prefix boundary (finding #4) -----------------------------
// The serve path renders the full chat template into one string; the
// system+tools preamble is everything before the first user turn when a
// system turn precedes it. Tokenizing that preamble separately can diverge
// at the boundary token (BPE merge across the cut), so the usable boundary
// is the common token prefix of the preamble tokenization and the full
// prompt tokenization -- always a true token boundary of the full prompt.
inline std::size_t system_tools_prefix_end(std::string_view rendered,
                                           std::string_view system_marker,
                                           std::string_view user_marker) {
    const std::size_t sys = rendered.find(system_marker);
    const std::size_t usr = rendered.find(user_marker);
    if (sys == std::string_view::npos || usr == std::string_view::npos || usr <= sys) return 0;
    return usr;
}

inline std::uint32_t common_token_prefix_len(std::span<const std::int32_t> a,
                                             std::span<const std::int32_t> b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<std::uint32_t>(i);
}

inline std::uint32_t system_prefix_token_len(std::string_view rendered,
                                             std::string_view system_marker,
                                             std::string_view user_marker,
                                             std::span<const std::int32_t> full_ids,
                                             std::span<const std::int32_t> prefix_ids) {
    if (system_tools_prefix_end(rendered, system_marker, user_marker) == 0) return 0;
    return common_token_prefix_len(full_ids, prefix_ids);
}

// --- Pre-think prefix boundary (ticket #276) -------------------------------
// When a generation prompt ends with a thinking open-tag (`<think>\n` or
// `<|channel>thought\n`), clients that strip `reasoning_content` diverge
// right before that tag on the next turn. Returning its byte offset lets the
// engine capture a Prefix Checkpoint right before the open-tag so multi-turn
// opaque-state sessions keep reusing prior turns incrementally.
inline std::size_t trailing_think_open_tag_pos(std::string_view rendered) {
    std::string_view trimmed = rendered;
    while (!trimmed.empty() &&
           (trimmed.back() == ' ' || trimmed.back() == '\n' ||
            trimmed.back() == '\r' || trimmed.back() == '\t')) {
        trimmed.remove_suffix(1);
    }
    for (std::string_view tag : {std::string_view("<think>"),
                                 std::string_view("<|channel>thought")}) {
        if (trimmed.ends_with(tag)) {
            return trimmed.size() - tag.size();
        }
    }
    return 0;
}

inline std::uint32_t pre_think_prefix_token_len(std::string_view rendered,
                                                std::span<const std::int32_t> full_ids,
                                                std::span<const std::int32_t> prefix_ids) {
    if (trailing_think_open_tag_pos(rendered) == 0) return 0;
    return common_token_prefix_len(full_ids, prefix_ids);
}

struct RealEngineConfig {
    std::string shader_dir;
    bool no_shader_cache = false;
    // Optional gemma4-assistant MTP or DFlash 2 draft override (serve --draft-model).
    std::filesystem::path draft_model_path;
    // Optional DFlash 2 block size B and selector top-K overrides (0 = unset).
    // Precedence: CLI > models.json > checkpoint default.
    std::uint32_t dflash_block_size = 0;
    std::uint32_t dflash_top_k = 0;
    double max_memory_gib = 13.5;
    std::filesystem::path prefix_store_dir; // empty = default
    double prefix_store_gib = 16.0;
    // Explicit adaptive speculative draft-length config shared with bench.
    // When unset, family strategies select their explicit family default
    // (qwen3next_default() or gemma4_mtp_default()).
    std::optional<core::AdaptiveSpecConfig> spec_config;
    // Opt-in decode-only MoE active-expert pruning (Spec #274 / #311).
    // Default keeps full k_train (lossless, zero output change).
    core::MoeTopKConfig moe_topk;
    // Opt-in 4-bit (Q4_0) KV Page cache mode (#346); default Q8_0.
    bool kv_q4 = false;
    // Pinned context window (ADR-0006 amendment). 0 = implicit default 131072 (128K);
    // explicit requests exceeding the Memory Ledger fail loudly at load time.
    std::uint32_t ctx_size_tokens = 0;
    bool ctx_size_explicit = false;
};

// Real engine dispatching on GGUF architecture through per-family traits:
// qwen35/qwen35moe, qwen3next, gemma4 (dense + MoE) and qwen4exp. Throws
// std::runtime_error for unsupported architectures and on GGUF load failures.
std::unique_ptr<GenerationEngine> make_unified_engine(RealEngineConfig cfg);

} // namespace m1infer::server
