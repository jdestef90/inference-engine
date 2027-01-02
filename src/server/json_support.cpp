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
    if (!out.sampling.reasoning_budget.has_value() &&
        root.contains("chat_template_kwargs") && root["chat_template_kwargs"].is_object()) {
        const auto& ctk = root["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_boolean() &&
            !ctk["enable_thinking"].get<bool>()) {
            out.sampling.reasoning_budget = 0;
        }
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

std::string dump(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

} // namespace

std::string ApiError::to_json() const { return error_envelope_json(*this); }

std::string error_envelope_json(const ApiError& error) {
    json err{{"message", error.message}, {"type", error.type}, {"code", error.code}};
    if (error.prompt_tokens) err["prompt_tokens"] = *error.prompt_tokens;
    if (error.max_context_tokens) err["max_context_tokens"] = *error.max_context_tokens;
    json root{{"error", err}};
    return dump(root);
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
            if (out["role"] == "assistant" &&
                !msg["reasoning_content"].get_ref<const std::string&>().empty()) {
                req.has_assistant_reasoning = true;
            }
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
    return dump(root);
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
    return dump(root);
}

std::string stream_chunk_json(std::string_view id, std::string_view model, bool is_chat,
                              std::string_view reasoning_content, std::string_view content,
                              const std::vector<ToolCallDelta>& tool_calls,
                              std::string_view finish_reason, std::string_view usage_json_text,
                              std::string_view timings_json_text) {
    const bool usage_only = finish_reason.empty() && reasoning_content.empty() &&
                            content.empty() && tool_calls.empty() &&
                            !usage_json_text.empty();
    json choices = json::array();
    if (!usage_only) {
        json delta = json::object();
        if (is_chat) {
            if (finish_reason.empty() && reasoning_content.empty() && content.empty() &&
                tool_calls.empty()) {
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
        choices.push_back(std::move(choice));
    }
    json root{{"id", std::string(id)},
              {"object", is_chat ? "chat.completion.chunk" : "text_completion.chunk"},
              {"created", static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count())},
              {"model", std::string(model)},
              {"choices", std::move(choices)}};
    if (!usage_json_text.empty()) root["usage"] = json::parse(usage_json_text);
    if (!timings_json_text.empty()) root["timings"] = json::parse(timings_json_text);
    return dump(root);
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

namespace {

SamplingSettings parse_registry_sampling(const json& obj) {
    SamplingSettings s;
    if (obj.contains("temperature") && obj["temperature"].is_number()) {
        s.temperature = obj["temperature"].get<float>();
    }
    if (obj.contains("top_p") && obj["top_p"].is_number()) {
        s.top_p = obj["top_p"].get<float>();
    }
    if (obj.contains("top_k") && obj["top_k"].is_number()) {
        s.top_k = obj["top_k"].get<std::uint32_t>();
    }
    if (obj.contains("min_p") && obj["min_p"].is_number()) {
        s.min_p = obj["min_p"].get<float>();
    }
    if (obj.contains("reasoning_budget") && obj["reasoning_budget"].is_number()) {
        s.reasoning_budget = obj["reasoning_budget"].get<std::int64_t>();
    }
    return s;
}

ModelEntry parse_registry_entry(const std::string& id, const json& obj) {
    if (!obj.is_object()) {
        throw std::runtime_error("models.json: entry '" + id + "' must be an object");
    }
    ModelEntry entry;
    entry.id = id;
    if (!obj.contains("path") || !obj["path"].is_string() ||
        obj["path"].get<std::string>().empty()) {
        throw std::runtime_error("models.json: entry '" + id + "' is missing a 'path'");
    }
    entry.path = obj["path"].get<std::string>();
    if (obj.contains("draft_model") && obj["draft_model"].is_string()) {
        entry.draft_model = obj["draft_model"].get<std::string>();
    } else if (obj.contains("draft") && obj["draft"].is_string()) {
        entry.draft_model = obj["draft"].get<std::string>();
    }
    if (obj.contains("idle_evict_sec") && obj["idle_evict_sec"].is_number()) {
        entry.idle_evict_sec = obj["idle_evict_sec"].get<std::uint32_t>();
    }
    if (obj.contains("context_tokens") && obj["context_tokens"].is_number_unsigned()) {
        entry.context_tokens = obj["context_tokens"].get<std::uint32_t>();
    } else if (obj.contains("ctx_size") && obj["ctx_size"].is_number_unsigned()) {
        entry.context_tokens = obj["ctx_size"].get<std::uint32_t>();
    }
    if (obj.contains("spec_k")) {
        if (!obj["spec_k"].is_number_unsigned()) {
            throw std::runtime_error("models.json: entry '" + id + "' field 'spec_k' must be a positive integer");
        }
        const auto k = obj["spec_k"].get<std::uint32_t>();
        if (k == 0u) {
            throw std::runtime_error("models.json: entry '" + id + "' field 'spec_k' must be >= 1");
        }
        entry.spec_k = k;
    }
    if (obj.contains("dflash_block_size")) {
        if (!obj["dflash_block_size"].is_number_unsigned()) {
            throw std::runtime_error("models.json: entry '" + id +
                                     "' field 'dflash_block_size' must be an integer >= 2");
        }
        const auto b = obj["dflash_block_size"].get<std::uint32_t>();
        if (b < 2u) {
            throw std::runtime_error("models.json: entry '" + id +
                                     "' field 'dflash_block_size' must be >= 2");
        }
        entry.dflash_block_size = b;
    }
    if (obj.contains("dflash_top_k")) {
        if (!obj["dflash_top_k"].is_number_unsigned()) {
            throw std::runtime_error("models.json: entry '" + id +
                                     "' field 'dflash_top_k' must be a positive integer");
        }
        const auto tk = obj["dflash_top_k"].get<std::uint32_t>();
        if (tk == 0u) {
            throw std::runtime_error("models.json: entry '" + id +
                                     "' field 'dflash_top_k' must be >= 1");
        }
        entry.dflash_top_k = tk;
    }
    entry.defaults = parse_registry_sampling(obj);
    return entry;
}

json parse_ordered_or_throw(std::string_view text, const char* what) {
    try {
        return json::parse(text);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(what) + ": invalid JSON: " + e.what());
    }
}

struct GemmaValueParser {
    std::string_view s;
    std::size_t pos = 0;
    bool ok = true;

    static bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

    static std::string_view trim_sv(std::string_view v) {
        while (!v.empty() && is_ws(v.front())) v.remove_prefix(1);
        while (!v.empty() && is_ws(v.back())) v.remove_suffix(1);
        return v;
    }

    void skip_ws() {
        while (pos < s.size() && is_ws(s[pos])) ++pos;
    }

    bool consume(std::string_view kw) {
        if (s.substr(pos).starts_with(kw)) {
            const std::size_t after = pos + kw.size();
            if (after == s.size() || s[after] == ',' || s[after] == '}' ||
                s[after] == ']' || is_ws(s[after])) {
                pos = after;
                return true;
            }
        }
        return false;
    }

    bool parse_delimited_string(std::string& out) {
        constexpr std::string_view kDelim = "<|\"|>";
        if (!s.substr(pos).starts_with(kDelim)) return false;
        pos += kDelim.size();
        const std::size_t end = s.find(kDelim, pos);
        if (end == std::string_view::npos) return false;
        out.assign(s.substr(pos, end - pos));
        pos = end + kDelim.size();
        return true;
    }

    json parse_value() {
        skip_ws();
        if (pos >= s.size()) {
            ok = false;
            return {};
        }
        const char c = s[pos];
        if (c == '<') {
            std::string str;
            if (!parse_delimited_string(str)) {
                ok = false;
                return {};
            }
            return json(str);
        }
        if (c == '{') {
            ++pos;
            json obj = json::object();
            skip_ws();
            if (pos < s.size() && s[pos] == '}') {
                ++pos;
                return obj;
            }
            while (ok) {
                skip_ws();
                std::string key;
                if (pos < s.size() && s[pos] == '<') {
                    if (!parse_delimited_string(key)) {
                        ok = false;
                        return {};
                    }
                } else {
                    const std::size_t key_begin = pos;
                    while (pos < s.size() && s[pos] != ':' && s[pos] != ',' && s[pos] != '}') {
                        ++pos;
                    }
                    key = std::string(trim_sv(s.substr(key_begin, pos - key_begin)));
                    if (key.empty()) {
                        ok = false;
                        return {};
                    }
                }
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') {
                    ok = false;
                    return {};
                }
                ++pos;
                obj[key] = parse_value();
                if (!ok) return {};
                skip_ws();
                if (pos < s.size() && s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < s.size() && s[pos] == '}') {
                    ++pos;
                    break;
                }
                ok = false;
                return {};
            }
            return obj;
        }
        if (c == '[') {
            ++pos;
            json arr = json::array();
            skip_ws();
            if (pos < s.size() && s[pos] == ']') {
                ++pos;
                return arr;
            }
            while (ok) {
                arr.push_back(parse_value());
                if (!ok) return {};
                skip_ws();
                if (pos < s.size() && s[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < s.size() && s[pos] == ']') {
                    ++pos;
                    break;
                }
                ok = false;
                return {};
            }
            return arr;
        }
        if (consume("null")) return json(nullptr);
        if (consume("true")) return json(true);
        if (consume("false")) return json(false);
        const std::size_t begin = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               !is_ws(s[pos])) {
            ++pos;
        }
        auto parsed = json::parse(s.substr(begin, pos - begin), nullptr, false);
        if (parsed.is_discarded() || !parsed.is_number()) {
            ok = false;
            return {};
        }
        return parsed;
    }
};

} // namespace

ModelRegistry ModelRegistry::from_json(std::string_view json_text) {
    json root;
    try {
        root = json::parse(json_text);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("models.json: invalid JSON: ") + e.what());
    }
    ModelRegistry reg;
    if (root.is_object() && root.contains("models")) {
        const json& models = root["models"];
        if (models.is_object()) {
            for (auto it = models.begin(); it != models.end(); ++it) {
                reg.add_entry(parse_registry_entry(it.key(), it.value()));
            }
        } else if (models.is_array()) {
            for (const auto& item : models) {
                if (!item.contains("id") || !item["id"].is_string()) {
                    throw std::runtime_error("models.json: array entry is missing 'id'");
                }
                reg.add_entry(parse_registry_entry(item["id"].get<std::string>(), item));
            }
        } else {
            throw std::runtime_error("models.json: 'models' must be an object or array");
        }
        return reg;
    }
    if (root.is_object()) {
        for (auto it = root.begin(); it != root.end(); ++it) {
            reg.add_entry(parse_registry_entry(it.key(), it.value()));
        }
        return reg;
    }
    if (root.is_array()) {
        for (const auto& item : root) {
            if (!item.contains("id") || !item["id"].is_string()) {
                throw std::runtime_error("models.json: array entry is missing 'id'");
            }
            reg.add_entry(parse_registry_entry(item["id"].get<std::string>(), item));
        }
        return reg;
    }
    throw std::runtime_error("models.json: top level must be an object or array");
}

std::string server_status_json(const ServerStatusPayload& status) {
    const auto& st = status.engine;
    json body{
        {"status", "ok"},
        {"active_model", st.loaded ? json(st.model_id) : json(nullptr)},
        {"residency_mode", st.loaded ? json(st.residency_mode) : json(nullptr)},
        {"memory_ledger",
         {{"ceiling_bytes", st.ledger_ceiling_bytes},
          {"reserved_bytes", st.ledger_reserved_bytes},
          {"weights_bytes", st.ledger_weights_bytes},
          {"caches_bytes", st.ledger_caches_bytes},
          {"scratch_bytes", st.ledger_scratch_bytes},
          {"prefix_state_bytes", st.ledger_prefix_state_bytes}}},
        {"prefix_store",
         {{"segments", st.prefix_store_segments},
          {"total_disk_bytes", st.prefix_store_bytes},
          {"sync_flushes", st.prefix_store_sync_flushes},
          {"async_enqueued", st.prefix_store_async_enqueued},
          {"async_completed", st.prefix_store_async_completed},
          {"async_dropped", st.prefix_store_async_dropped},
          {"async_rejected", st.prefix_store_async_rejected}}},
        {"ple_cache",
         st.has_ple_cache
             ? json{{"hits", st.ple_cache.hits},
                    {"misses", st.ple_cache.misses},
                    {"resident_bytes", st.ple_cache.resident_bytes},
                    {"capacity_bytes", st.ple_cache.capacity_bytes},
                    {"hit_rate", st.ple_cache.hit_rate()}}
             : json(nullptr)},
        {"sparse_indexer",
         st.has_sparse_indexer
             ? json{{"enabled", st.sparse_indexer_enabled},
                    {"reason", st.sparse_indexer_enabled
                                   ? json(nullptr)
                                   : json(st.sparse_indexer_reason)}}
             : json(nullptr)},
        {"queue_depth", status.queue_depth},
        {"active_requests", status.active_requests},
        {"coordinator_state", std::string(status.coordinator_state)},
        {"coordinator_model",
         status.coordinator_loaded ? json(std::string(status.coordinator_model)) : json(nullptr)},
        {"idle_evict_sec", status.idle_evict_sec},
        {"last_swap_ms", status.last_swap_ms},
        {"kv_quant", std::string(status.kv_quant)},
        {"memory_pressure",
         {{"rung", status.pressure_rung},
          {"rejecting_new_turns", status.rejecting_new_turns},
          {"prefill_chunk_tokens", status.prefill_chunk_tokens},
          {"soft_ceiling_bytes", status.soft_ceiling_bytes},
          {"proactive_trims", status.proactive_trims},
          {"swap_delta_bytes", status.swap_delta_bytes},
          {"phys_footprint_bytes", status.phys_footprint_bytes}}},
    };
    return body.dump();
}

std::optional<bool> parse_unload_force_json(std::string_view body) {
    if (body.empty()) return std::nullopt;
    try {
        auto j = json::parse(body);
        if (j.is_object() && j.contains("force") && j["force"].is_boolean()) {
            return j["force"].get<bool>();
        }
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

std::string unload_result_json(std::uint64_t resident_bytes, std::size_t flushed_segments) {
    json body{{"unloaded", true},
              {"resident_bytes", resident_bytes},
              {"flushed_segments", flushed_segments}};
    return body.dump();
}

std::vector<ChatTemplateMessage> parse_chat_messages_json(std::string_view messages_json) {
    const json messages = parse_ordered_or_throw(messages_json, "chat template messages");
    auto text_of = [](const json& msg) -> std::string {
        if (!msg.contains("content") || msg["content"].is_null()) return {};
        if (msg["content"].is_string()) return msg["content"].get<std::string>();
        std::string joined;
        if (msg["content"].is_array()) {
            for (const auto& part : msg["content"]) {
                if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                    joined += part["text"].get<std::string>();
                }
            }
        }
        return joined;
    };
    std::vector<ChatTemplateMessage> out;
    for (const auto& msg : messages) {
        ChatTemplateMessage item;
        item.role = msg.contains("role") && msg["role"].is_string()
                        ? msg["role"].get<std::string>()
                        : "user";
        item.text = text_of(msg);
        if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
            for (const auto& tc : msg["tool_calls"]) {
                item.tool_calls_json.push_back(tc.dump());
            }
        }
        out.push_back(std::move(item));
    }
    return out;
}

std::vector<std::string> parse_chat_tools_json(std::string_view tools_json) {
    if (tools_json.empty()) return {};
    const json tools = parse_ordered_or_throw(tools_json, "chat template tools");
    std::vector<std::string> out;
    if (tools.is_array()) {
        for (const auto& tool : tools) {
            out.push_back(tool.dump());
        }
    }
    return out;
}

std::string json_object_from_kv_pairs(
    const std::vector<std::pair<std::string, std::string>>& kvs) {
    json args = json::object();
    for (const auto& [k, v] : kvs) {
        if (v.empty()) {
            args[k] = "";
        } else {
            auto eq_ascii_ci = [](std::string_view a, std::string_view b) {
                if (a.size() != b.size()) return false;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + 32) : a[i];
                    if (ca != b[i]) return false;
                }
                return true;
            };
            if (eq_ascii_ci(v, "true")) {
                args[k] = true;
            } else if (eq_ascii_ci(v, "false")) {
                args[k] = false;
            } else {
                auto parsed = json::parse(v, nullptr, /*allow_exceptions=*/false);
                if (!parsed.is_discarded()) {
                    args[k] = std::move(parsed);
                } else {
                    args[k] = v;
                }
            }
        }
    }
    return args.dump();
}

std::optional<std::pair<std::string, std::string>> parse_qwen_tool_json(
    std::string_view body) {
    const json root = json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) return std::nullopt;
    const auto name_it = root.find("name");
    if (name_it == root.end() || !name_it->is_string()) return std::nullopt;
    std::string name = name_it->get<std::string>();
    if (name.empty()) return std::nullopt;
    json args = json::object();
    const auto args_it = root.find("arguments");
    if (args_it != root.end() && !args_it->is_null()) {
        if (args_it->is_string()) {
            auto parsed = json::parse(args_it->get<std::string>(), nullptr,
                                      /*allow_exceptions=*/false);
            if (parsed.is_discarded() || !parsed.is_object()) return std::nullopt;
            args = std::move(parsed);
        } else if (args_it->is_object()) {
            args = *args_it;
        } else {
            return std::nullopt;
        }
    }
    return std::make_pair(std::move(name), args.dump());
}

std::optional<std::string> parse_gemma_tool_args_json(std::string_view args_text) {
    GemmaValueParser parser{args_text, 0, true};
    json args = parser.parse_value();
    if (!parser.ok || !args.is_object()) {
        return std::nullopt;
    }
    parser.skip_ws();
    if (parser.pos != parser.s.size()) {
        return std::nullopt;
    }
    return args.dump();
}

} // namespace m1infer::server
