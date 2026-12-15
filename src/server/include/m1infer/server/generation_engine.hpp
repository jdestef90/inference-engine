#pragma once

#include <m1infer/server/model_registry.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace m1infer::server {

// Prefix State at or above this many tokens is flushed to the Prefix Store
// on graceful shutdown (ADR-0007, ARCHITECTURE.md §9).
inline constexpr std::uint32_t kMinShutdownFlushTokens = 512;

struct GenerationCallbacks {
    std::function<void()> on_keepalive;          // prefill chunk / swap heartbeat
    std::function<bool()> should_abort;          // client disconnect / shutdown
    std::function<void(std::string_view)> on_token; // raw decoded token piece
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
    std::uint32_t prefill_chunk_tokens = 2048;
};

// Generation seam between the HTTP layer and a concrete model runner.
// chat_template() may return "" (HTTP layer falls back to ChatML).
class GenerationEngine {
public:
    virtual ~GenerationEngine() = default;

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
    virtual std::size_t flush_prefix_state_on_shutdown() = 0;
    virtual void unload() = 0;

    // Loads `entry`'s weights/pools (no-op when already resident). Invoked by
    // the Model Coordinator inside the zero-overlap swap protocol, after the
    // outgoing model was flushed, released, and verified at 0 resident bytes.
    virtual void load_model(const ModelEntry& entry,
                            const std::function<void()>& on_keepalive);
    // Resident model bytes per the Memory Ledger (0 when unloaded).
    virtual std::uint64_t resident_model_bytes() const;
    // Memory-pressure ladder step 1: flush then shed cold in-RAM Prefix State.
    // Returns segments shed/flushed.
    virtual std::size_t shed_cold_prefix_state();
    // Memory-pressure ladder step 2: trim the Expert Cache by up to `bytes`.
    // Forwards to the pluggable callback when one is registered; dense
    // RAM-Resident engines have no expert cache and return false.
    virtual bool trim_expert_cache(std::size_t bytes);
    virtual void set_expert_cache_trim_callback(std::function<bool(std::size_t)> callback);
    // Memory-pressure ladder step 3: prefill chunk step-down (2048->1024->512).
    virtual void set_prefill_chunk_tokens(std::uint32_t tokens);
    virtual std::uint32_t prefill_chunk_tokens() const;

protected:
    std::function<bool(std::size_t)> expert_cache_trim_callback_;
};

inline void GenerationEngine::load_model(const ModelEntry&,
                                         const std::function<void()>& on_keepalive) {
    if (on_keepalive) on_keepalive();
}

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

struct RealEngineConfig {
    std::string shader_dir;
    bool no_shader_cache = false;
    // Optional gemma4-assistant MTP draft override (serve --draft-model);
    // per-model models.json `draft_model` takes precedence (ticket #27).
    std::filesystem::path draft_model_path;
    double max_memory_gib = 13.5;
    std::filesystem::path prefix_store_dir; // empty = default
    double prefix_store_gib = 16.0;
};

// Real Metal engine dispatching on GGUF architecture: qwen35 and gemma4
// RAM-Resident runners (throws std::runtime_error for unsupported
// architectures such as qwen35moe) and on GGUF load failures. The
// historical make_qwen35_engine name is retained for the CLI call site.
std::unique_ptr<GenerationEngine> make_qwen35_engine(RealEngineConfig cfg);

} // namespace m1infer::server
