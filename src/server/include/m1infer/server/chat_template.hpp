#pragma once

#include <string>
#include <string_view>

namespace m1infer::server {

// Render a GGUF `tokenizer.chat_template` with minja (ADR-0007).
// messages_json / tools_json / extra_context_json are JSON texts (arrays /
// object); extra context keys become template variables (e.g.
// {"enable_thinking": true}). Throws std::runtime_error on template errors.
std::string render_chat_template(std::string_view template_source,
                                 std::string_view messages_json,
                                 std::string_view tools_json,
                                 bool add_generation_prompt = true,
                                 std::string_view extra_context_json = "{}");

// Minimal ChatML fallback used when a GGUF carries no chat template.
std::string fallback_chat_template(std::string_view messages_json,
                                   std::string_view tools_json,
                                   bool add_generation_prompt = true);

std::string render_chat_template_or_fallback(std::string_view template_source,
                                             std::string_view messages_json,
                                             std::string_view tools_json,
                                             bool add_generation_prompt = true,
                                             std::string_view extra_context_json = "{}");

} // namespace m1infer::server
