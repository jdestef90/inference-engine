#include <m1infer/server/json_support.hpp>

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace m1infer::server {
namespace {

using json = nlohmann::ordered_json;

ApiError fail(int status, std::string message, std::string code, std::string type = "invalid_request_error") {
    ApiError e;
    e.status = status;
    e.message = std::move(message);
    e.code = std::move(code);
    e.type = std::move(type);
    return e;
}

ParseResult error_result(ApiError e) {
    ParseResult r;
    r.ok = false;
    r.error = std::move(e);
    return r;
}

json tool_calls_json(const std::vector<ToolCallDelta>& tool_calls) {
    json arr = json::array();
    for (const auto& tc : tool_calls) {
        arr.push_back(json{
            {"index", tc.index},
            {"id", tc.id},
            {"type", "function"},
            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}},
        });
    }
    return arr;
}

std::string fmt_double(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << v;
    return oss.str();
}

bool parse_common(const json& root, ParsedRequest& out, ApiError& err) {
    if (root.contains("model") && !root["model"].is_null()) {
        if (!root["model"].is_string()) {
            err = fail(400, "'model' must be a string", "invalid_model");
            return false;
        }
        out.model = root["model"].get<std::string>();
    }
    if (root.contains("n") && !root["n"].is_null()) {
        if (!root["n"].is_number() || root["n"].get<std::int64_t>() != 1) {
            err = fail(400, "only n=1 is supported", "unsupported_parameter_n");
            return false;
        }
    }
    if (root.contains("logprobs") && root["logprobs"].is_boolean() && root["logprobs"].get<bool>()) {
        err = fail(400, "logprobs is not supported", "unsupported_parameter_logprobs");
        return false;
    }
    if (root.contains("response_format") && root["response_format"].is_object()) {
        const auto& rf = root["response_format"];
        if (rf.contains("type") && rf["type"].is_string() &&
            rf["type"].get<std::string>() == "json_schema") {
            err = fail(400, "response_format json_schema is not supported in v1",
                       "unsupported_response_format_json_schema");
            return false;
        }
    }
    if (root.contains("tool_choice") && !root["tool_choice"].is_null()) {
        const auto& tc = root["tool_choice"];
        if (tc.is_string()) {
            const std::string v = tc.get<std::string>();
            if (v == "auto") {
                out.tool_choice = "auto";
                out.parse_tool_calls = true;
            } else if (v == "none") {
                out.tool_choice = "none";
                out.parse_tool_calls = false;
            } else {
                err = fail(400, "unsupported tool_choice '" + v + "' (forced tool grammars are not supported in v1)",
                           "unsupported_tool_choice");
                return false;
            }
        } else {
            err = fail(400, "forced tool_choice grammars are not supported in v1",
                       "unsupported_tool_choice");
            return false;
        }
    }
    if (root.contains("stream") && root["stream"].is_boolean()) {
        out.stream = root["stream"].get<bool>();
    }
    if (root.contains("stream_options") && root["stream_options"].is_object() &&
        root["stream_options"].contains("include_usage") &&
        root["stream_options"]["include_usage"].is_boolean()) {
        out.include_usage = root["stream_options"]["include_usage"].get<bool>();
    }
    if (root.contains("temperature") && root["temperature"].is_number()) {
        out.sampling.temperature = root["temperature"].get<float>();
    }
    if (root.contains("top_p") && root["top_p"].is_number()) {
        out.sampling.top_p = root["top_p"].get<float>();
    }
    if (root.contains("top_k") && root["top_k"].is_number()) {
        out.sampling.top_k = root["top_k"].get<std::uint32_t>();
    }
    if (root.contains("min_p") && root["min_p"].is_number()) {
        out.sampling.min_p = root["min_p"].get<float>();
    }
    if (root.contains("reasoning_budget") && root["reasoning_budget"].is_number()) {
        out.sampling.reasoning_budget = root["reasoning_budget"].get<std::int64_t>();
    }
    if (root.contains("seed") && root["seed"].is_number()) {
        out.seed = static_cast<std::uint64_t>(root["seed"].get<std::int64_t>());
    }
    const json* max_tok = nullptr;
    if (root.contains("max_completion_tokens") && root["max_completion_tokens"].is_number()) {
        max_tok = &root["max_completion_tokens"];
    } else if (root.contains("max_tokens") && root["max_tokens"].is_number()) {
        max_tok = &root["max_tokens"];
    }
    if (max_tok) {
        const auto v = max_tok->get<std::int64_t>();
        if (v < 0) {
            err = fail(400, "max_tokens must be >= 0", "invalid_max_tokens");
            return false;
        }
        out.max_tokens = static_cast<std::uint32_t>(v);
    }
    // Harmless SDK metadata fields are intentionally ignored here:
    // store, user, metadata, parallel_tool_calls, n=1 (handled above).
    return true;
}

// Normalize a message content value to text. Returns false with err set for
// unsupported (image/audio/file/...) parts.
bool normalize_content(const json& content, std::string& out_text, ApiError& err) {
    if (content.is_null()) {
        out_text.clear();
        return true;
    }
    if (content.is_string()) {
        out_text = content.get<std::string>();
        return true;
    }
    if (content.is_array()) {
        out_text.clear();
        for (const auto& part : content) {
            if (!part.is_object()) continue;
            const std::string type =
                part.contains("type") && part["type"].is_string() ? part["type"].get<std::string>() : "";
            if (type == "text") {
                if (part.contains("text") && part["text"].is_string()) {
                    out_text += part["text"].get<std::string>();
                }
            } else {
                err = fail(400,
                           "unsupported content part type '" + type +
                               "' (image/audio inputs are not supported in v1)",
                           "unsupported_content_type");
                return false;
            }
        }
        return true;
    }
    err = fail(400, "message content must be a string or array of parts", "invalid_content");
    return false;
}

std::string dump(const json& j) { return j.dump(); }

} // namespace

std::string ApiError::to_json() const { return error_envelope_json(*this); }

std::string error_envelope_json(const ApiError& error) {
    json err{{"message", error.message}, {"type", error.type}, {"code", error.code}};
    if (error.prompt_tokens) err["prompt_tokens"] = *error.prompt_tokens;
    if (error.max_context_tokens) err["max_context_tokens"] = *error.max_context_tokens;
    json root{{"error", err}};
    return root.dump();
}

ParseResult parse_chat_request(std::string_view body) {
    json root;
    try {
        root = json::parse(body);
    } catch (const std::exception& e) {
        return error_result(fail(400, std::string("invalid JSON: ") + e.what(), "invalid_json"));
    }
    if (!root.is_object()) {
        return error_result(fail(400, "request body must be a JSON object", "invalid_request"));
    }
    ParsedRequest req;
    req.is_chat = true;
    ApiError err;
    if (!parse_common(root, req, err)) return error_result(std::move(err));
    if (!root.contains("messages") || !root["messages"].is_array() || root["messages"].empty()) {
        return error_result(fail(400, "'messages' must be a non-empty array", "invalid_messages"));
    }
    json normalized = json::array();
    for (const auto& msg : root["messages"]) {
        if (!msg.is_object() || !msg.contains("role") || !msg["role"].is_string()) {
            return error_result(fail(400, "each message needs a string 'role'", "invalid_messages"));
        }
        json out{{"role", msg["role"].get<std::string>()}};
        std::string text;
        if (msg.contains("content")) {
            if (!normalize_content(msg["content"], text, err)) return error_result(std::move(err));
        }
        const bool has_tool_calls = msg.contains("tool_calls") && !msg["tool_calls"].is_null();
        if (has_tool_calls) {
            // Keep tool_calls verbatim; content may be null for tool turns.
            out["content"] = msg.contains("content") && !msg["content"].is_null()
                                 ? json(text)
                                 : json(nullptr);
            out["tool_calls"] = msg["tool_calls"];
        } else {
            out["content"] = text;
        }
        if (msg.contains("tool_call_id") && msg["tool_call_id"].is_string()) {
            out["tool_call_id"] = msg["tool_call_id"];
        }
        if (msg.contains("name") && msg["name"].is_string()) {
            out["name"] = msg["name"];
        }
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
            out["reasoning_content"] = msg["reasoning_content"];
        }
        normalized.push_back(std::move(out));
    }
    req.messages_json = dump(normalized);
    req.tools_json = root.contains("tools") && !root["tools"].is_null() ? dump(root["tools"]) : "[]";
    ParseResult r;
    r.ok = true;
    r.request = std::move(req);
    return r;
}

ParseResult parse_completion_request(std::string_view body) {
    json root;
    try {
        root = json::parse(body);
    } catch (const std::exception& e) {
        return error_result(fail(400, std::string("invalid JSON: ") + e.what(), "invalid_json"));
    }
    if (!root.is_object()) {
        return error_result(fail(400, "request body must be a JSON object", "invalid_request"));
    }
    ParsedRequest req;
    req.is_chat = false;
    ApiError err;
    if (!parse_common(root, req, err)) return error_result(std::move(err));
    if (!root.contains("prompt")) {
        return error_result(fail(400, "'prompt' is required", "invalid_prompt"));
    }
    const auto& prompt = root["prompt"];
    if (prompt.is_string()) {
        req.prompt_text = prompt.get<std::string>();
    } else if (prompt.is_array()) {
        for (const auto& part : prompt) {
            if (part.is_string()) {
                req.prompt_text += part.get<std::string>();
            } else if (part.is_array()) {
                ApiError e2;
                (void)e2;
                return error_result(fail(400, "token-array prompts are not supported", "invalid_prompt"));
            }
        }
    } else {
        return error_result(fail(400, "'prompt' must be a string or array of strings", "invalid_prompt"));
    }
    ParseResult r;
    r.ok = true;
    r.request = std::move(req);
    return r;
}

std::string usage_json(std::int64_t prompt_tokens, std::int64_t cached_tokens,
                       std::int64_t completion_tokens) {
    json usage{{"prompt_tokens", prompt_tokens},
               {"completion_tokens", completion_tokens},
               {"total_tokens", prompt_tokens + completion_tokens},
               {"prompt_tokens_details", {{"cached_tokens", cached_tokens}}}};
    return usage.dump();
}

std::string timings_json(const Timings& t) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3);
    ss << "{\"prompt_n\":" << t.prompt_n << ",\"cache_n\":" << t.cache_n
       << ",\"prompt_ms\":";
    ss << fmt_double(t.prompt_ms);
    ss << ",\"prompt_per_second\":"
       << fmt_double(t.prompt_ms > 0 ? static_cast<double>(t.prompt_n) * 1000.0 / t.prompt_ms : 0.0)
       << ",\"predicted_n\":" << t.predicted_n << ",\"predicted_ms\":";
    ss << fmt_double(t.predicted_ms);
    ss << ",\"predicted_per_second\":"
       << fmt_double(t.predicted_ms > 0 ? static_cast<double>(t.predicted_n) * 1000.0 / t.predicted_ms : 0.0)
       << ",\"swap_ms\":" << fmt_double(t.swap_ms)
       << ",\"prefix_restore_ms\":" << fmt_double(t.prefix_restore_ms) << "}";
    return ss.str();
}

std::string chat_completion_json(std::string_view id, std::string_view model,
                                 std::string_view reasoning_content, std::string_view content,
                                 const std::vector<ToolCallDelta>& tool_calls,
                                 std::string_view finish_reason, std::string_view usage_json_text,
                                 std::string_view timings_json_text) {
    json message{{"role", "assistant"}, {"content", std::string(content)}};
    if (!reasoning_content.empty()) {
        message["reasoning_content"] = std::string(reasoning_content);
    }
    if (!tool_calls.empty()) {
        message["tool_calls"] = tool_calls_json(tool_calls);
    }
    json root{{"id", std::string(id)},
              {"object", "chat.completion"},
              {"created", static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count())},
              {"model", std::string(model)},
              {"choices", json::array({json{{"index", 0},
                                              {"message", message},
                                              {"finish_reason",
                                               finish_reason.empty() ? json(nullptr)
                                                                     : json(std::string(finish_reason))}}})}};
    if (!usage_json_text.empty()) root["usage"] = json::parse(usage_json_text);
    if (!timings_json_text.empty()) root["timings"] = json::parse(timings_json_text);
    return root.dump();
}

std::string completion_json(std::string_view id, std::string_view model, std::string_view text,
                            std::string_view finish_reason, std::string_view usage_json_text,
                            std::string_view timings_json_text) {
    json root{{"id", std::string(id)},
              {"object", "text_completion"},
              {"created", static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count())},
              {"model", std::string(model)},
              {"choices", json::array({json{{"index", 0},
                                              {"text", std::string(text)},
                                              {"finish_reason",
                                               finish_reason.empty() ? json(nullptr)
                                                                     : json(std::string(finish_reason))}}})}};
    if (!usage_json_text.empty()) root["usage"] = json::parse(usage_json_text);
    if (!timings_json_text.empty()) root["timings"] = json::parse(timings_json_text);
    return root.dump();
}

std::string stream_chunk_json(std::string_view id, std::string_view model, bool is_chat,
                              std::string_view reasoning_content, std::string_view content,
                              const std::vector<ToolCallDelta>& tool_calls,
                              std::string_view finish_reason, std::string_view usage_json_text,
                              std::string_view timings_json_text) {
    json delta = json::object();
    if (is_chat) {
        if (finish_reason.empty() && reasoning_content.empty() && content.empty() && tool_calls.empty()) {
            delta["role"] = "assistant";
        }
        if (!reasoning_content.empty()) delta["reasoning_content"] = std::string(reasoning_content);
        if (!content.empty()) delta["content"] = std::string(content);
        if (!tool_calls.empty()) delta["tool_calls"] = tool_calls_json(tool_calls);
        // First chunk of a stream carries the role even when it also has text.
        if (!delta.contains("role") && finish_reason.empty()) {
            // role is only emitted on the leading chunk by the caller via an
            // empty delta; keep other chunks minimal like OpenAI.
        }
    } else {
        delta["text"] = std::string(content);
    }
    json choice{{"index", 0}, {"delta", delta}};
    if (finish_reason.empty()) {
        choice["finish_reason"] = nullptr;
    } else {
        choice["finish_reason"] = std::string(finish_reason);
    }
    json root{{"id", std::string(id)},
              {"object", is_chat ? "chat.completion.chunk" : "text_completion.chunk"},
              {"created", static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count())},
              {"model", std::string(model)},
              {"choices", json::array({choice})}};
    if (!usage_json_text.empty()) root["usage"] = json::parse(usage_json_text);
    if (!timings_json_text.empty()) root["timings"] = json::parse(timings_json_text);
    return root.dump();
}

std::string model_object_json(const ModelEntry& entry) {
    json obj{{"id", entry.id},
             {"object", "model"},
             {"created", static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch()).count())},
             {"owned_by", "m1infer"}};
    return obj.dump();
}

std::string models_list_json(const ModelRegistry& registry) {
    json data = json::array();
    for (const auto& entry : registry.models()) {
        data.push_back(json::parse(model_object_json(entry)));
    }
    json root{{"object", "list"}, {"data", data}};
    return root.dump();
}

std::string make_completion_id(bool chat) {
    static std::atomic<std::uint64_t> counter{0};
    const auto n = counter.fetch_add(1);
    const auto tick = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    std::ostringstream oss;
    oss << (chat ? "chatcmpl-" : "cmpl-") << std::hex << tick << "-" << n;
    return oss.str();
}

} // namespace m1infer::server
