#pragma once

#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/server/stream_parser.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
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

} // namespace m1infer::server
