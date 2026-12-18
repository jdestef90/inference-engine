#include <m1infer/server/chat_template.hpp>
#include <m1infer/server/json_support.hpp>

#include <minja/chat-template.hpp>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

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
    // Parsing the template source (and the capability probes the constructor
    // runs) costs hundreds of ms per request for real templates, while the
    // source is constant for a given model. Cache the parsed template for the
    // process. apply() is const and the parsed tree is immutable, so shared
    // read-only use across request threads is safe; only insertion is locked.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<const minja::chat_template>> parsed;
    std::shared_ptr<const minja::chat_template> tmpl;
    {
        const std::string key(template_source);
        std::lock_guard<std::mutex> lock(mutex);
        auto it = parsed.find(key);
        if (it == parsed.end()) {
            it = parsed
                     .emplace(key, std::make_shared<const minja::chat_template>(
                                       key, std::string{}, std::string{}))
                     .first;
        }
        tmpl = it->second;
    }
    minja::chat_template_inputs inputs;
    inputs.messages = parse_or_throw(messages_json, "chat template messages");
    inputs.tools = tools_json.empty() ? ordered_json::array()
                                      : parse_or_throw(tools_json, "chat template tools");
    inputs.add_generation_prompt = add_generation_prompt;
    inputs.extra_context = extra_context_json.empty()
                               ? ordered_json::object()
                               : parse_or_throw(extra_context_json, "chat template extra context");
    try {
        return tmpl->apply(inputs);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("chat template rendering failed: ") + e.what());
    }
}

std::string fallback_chat_template(std::string_view messages_json, std::string_view tools_json,
                                   bool add_generation_prompt) {
    const auto messages = parse_chat_messages_json(messages_json);
    std::string out;
    if (!tools_json.empty()) {
        const auto tools = parse_chat_tools_json(tools_json);
        if (!tools.empty()) {
            out += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& tool : tools) {
                out += "\n" + tool;
            }
            out += "</tools><|im_end|>\n";
        }
    }
    for (const auto& msg : messages) {
        if (msg.role == "tool") {
            out += "<|im_start|>user\n<tool_response>\n" + msg.text + "\n</tool_response><|im_end|>\n";
            continue;
        }
        out += "<|im_start|>" + msg.role + "\n" + msg.text;
        for (const auto& tc : msg.tool_calls_json) {
            out += "\n<tool_call>\n" + tc + "\n</tool_call>";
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
