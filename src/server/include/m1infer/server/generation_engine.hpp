#pragma once

#include <m1infer/server/model_registry.hpp>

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
};

struct RealEngineConfig {
    std::string shader_dir;
    bool no_shader_cache = false;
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
