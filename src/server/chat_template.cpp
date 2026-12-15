#include <m1infer/server/chat_template.hpp>

#include <minja/chat-template.hpp>

#include <nlohmann/json.hpp>

#include <stdexcept>

namespace m1infer::server {
namespace {
using ordered_json = nlohmann::ordered_json;

ordered_json parse_or_throw(std::string_view text, const char* what) {
    try {
        return ordered_json::parse(text);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(what) + ": invalid JSON: " + e.what());
    }
}
} // namespace

std::string render_chat_template(std::string_view template_source, std::string_view messages_json,
                                 std::string_view tools_json, bool add_generation_prompt,
                                 std::string_view extra_context_json) {
    minja::chat_template tmpl(std::string(template_source), {}, {});
    minja::chat_template_inputs inputs;
    inputs.messages = parse_or_throw(messages_json, "chat template messages");
    inputs.tools = tools_json.empty() ? ordered_json::array()
                                      : parse_or_throw(tools_json, "chat template tools");
    inputs.add_generation_prompt = add_generation_prompt;
    inputs.extra_context = extra_context_json.empty()
                               ? ordered_json::object()
                               : parse_or_throw(extra_context_json, "chat template extra context");
    try {
        return tmpl.apply(inputs);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("chat template rendering failed: ") + e.what());
    }
}

std::string fallback_chat_template(std::string_view messages_json, std::string_view tools_json,
                                   bool add_generation_prompt) {
    const ordered_json messages = parse_or_throw(messages_json, "chat template messages");
    std::string out;
    auto text_of = [](const ordered_json& msg) -> std::string {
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
    if (!tools_json.empty()) {
        const ordered_json tools = parse_or_throw(tools_json, "chat template tools");
        if (tools.is_array() && !tools.empty()) {
            out += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& tool : tools) {
                out += "\n" + tool.dump();
            }
            out += "</tools><|im_end|>\n";
        }
    }
    for (const auto& msg : messages) {
        const std::string role = msg.contains("role") && msg["role"].is_string()
                                     ? msg["role"].get<std::string>()
                                     : "user";
        if (role == "tool") {
            out += "<|im_start|>user\n<tool_response>\n" + text_of(msg) + "\n</tool_response><|im_end|>\n";
            continue;
        }
        out += "<|im_start|>" + role + "\n" + text_of(msg);
        if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
            for (const auto& tc : msg["tool_calls"]) {
                out += "\n<tool_call>\n" + tc.dump() + "\n</tool_call>";
            }
        }
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

std::string render_chat_template_or_fallback(std::string_view template_source,
                                             std::string_view messages_json,
                                             std::string_view tools_json,
                                             bool add_generation_prompt,
                                             std::string_view extra_context_json) {
    if (template_source.empty()) {
        return fallback_chat_template(messages_json, tools_json, add_generation_prompt);
    }
    return render_chat_template(template_source, messages_json, tools_json, add_generation_prompt,
                                extra_context_json);
}

} // namespace m1infer::server
