#pragma once

#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/server/stream_parser.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace m1infer::server {

struct ApiError {
    int status = 400;
    std::string message;
    std::string type = "invalid_request_error";
    std::string code;
    std::optional<std::int64_t> prompt_tokens;
    std::optional<std::int64_t> max_context_tokens;
    bool retry_after = false;

    std::string to_json() const;
};

std::string error_envelope_json(const ApiError& error);

struct ParsedRequest {
    bool is_chat = true;
    std::string model;
    bool stream = false;
    bool include_usage = false;
    // Normalized JSON texts handed to the chat template. For completions,
    // prompt_text holds the raw prompt instead.
    std::string messages_json;
    std::string tools_json;
    std::string prompt_text;
    SamplingSettings sampling;
    std::optional<std::uint32_t> max_tokens;
    std::uint64_t seed = 0;
    std::string tool_choice; // "", "auto", "none"
    bool parse_tool_calls = true;
    // True when any incoming assistant message carries a non-empty
    // `reasoning_content` string, enabling `preserve_thinking: true`.
    bool has_assistant_reasoning = false;
};

struct ParseResult {
    bool ok = false;
    ParsedRequest request;
    ApiError error;
};

// OpenAI request validation (ADR-0007): harmless SDK fields (store, user,
// metadata, parallel_tool_calls, n=1) are ignored; unsupported capabilities
// (image/audio parts, n>1, logprobs:true, json_schema, forced tool grammars)
// fail fast with 400. Does not resolve the model ID (404 is the caller's
// job once the registry is consulted, but an explicit unknown model in a
// non-empty registry is also reported by parse_*_request_with_registry).
ParseResult parse_chat_request(std::string_view body);
ParseResult parse_completion_request(std::string_view body);

std::string usage_json(std::int64_t prompt_tokens, std::int64_t cached_tokens,
                       std::int64_t completion_tokens);
std::string timings_json(const Timings& timings);

std::string chat_completion_json(std::string_view id, std::string_view model,
                                 std::string_view reasoning_content,
                                 std::string_view content,
                                 const std::vector<ToolCallDelta>& tool_calls,
                                 std::string_view finish_reason,
                                 std::string_view usage_json_text,
                                 std::string_view timings_json_text);

std::string completion_json(std::string_view id, std::string_view model,
                            std::string_view text, std::string_view finish_reason,
                            std::string_view usage_json_text,
                            std::string_view timings_json_text);

// One SSE `data:` payload (without the trailing blank line).
// finish_reason empty => an intermediate delta chunk; usage/timings texts
// empty => omitted.
std::string stream_chunk_json(std::string_view id, std::string_view model,
                              bool is_chat, std::string_view reasoning_content,
                              std::string_view content,
                              const std::vector<ToolCallDelta>& tool_calls,
                              std::string_view finish_reason,
                              std::string_view usage_json_text,
                              std::string_view timings_json_text);

std::string model_object_json(const ModelEntry& entry);
std::string models_list_json(const ModelRegistry& registry);
std::string make_completion_id(bool chat);

struct ServerStatusPayload {
    EngineStatus engine;
    std::uint32_t queue_depth = 0;
    std::uint32_t active_requests = 0;
    std::string_view coordinator_state;
    bool coordinator_loaded = false;
    std::string_view coordinator_model;
    std::uint32_t idle_evict_sec = 0;
    double last_swap_ms = 0.0;
    int pressure_rung = 0;
    bool rejecting_new_turns = false;
    std::uint32_t prefill_chunk_tokens = 2048;
    std::uint64_t soft_ceiling_bytes = 0;
    std::uint64_t proactive_trims = 0;
    std::uint64_t swap_delta_bytes = 0;
    std::uint64_t phys_footprint_bytes = 0;
    std::string_view kv_quant = "q8_0";
};

std::string server_status_json(const ServerStatusPayload& status);
std::optional<bool> parse_unload_force_json(std::string_view body);
std::string unload_result_json(std::uint64_t resident_bytes, std::size_t flushed_segments);

struct ChatTemplateMessage {
    std::string role;
    std::string text;
    std::vector<std::string> tool_calls_json;
};

std::vector<ChatTemplateMessage> parse_chat_messages_json(std::string_view messages_json);
std::vector<std::string> parse_chat_tools_json(std::string_view tools_json);

std::string json_object_from_kv_pairs(
    const std::vector<std::pair<std::string, std::string>>& kvs);
std::optional<std::string> parse_gemma_tool_args_json(std::string_view args_text);

// Parse a Qwen-family JSON tool-call body (the Qwen3-Next template shape):
// `{"name": "...", "arguments": {...}}` or an arguments string holding a JSON
// object. Returns {name, arguments-object-json}.
std::optional<std::pair<std::string, std::string>> parse_qwen_tool_json(
    std::string_view body);

} // namespace m1infer::server
