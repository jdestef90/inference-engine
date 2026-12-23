#include <m1infer/server/stream_parser.hpp>
#include <m1infer/server/json_support.hpp>

#include <algorithm>
#include <initializer_list>
#include <optional>
#include <utility>

namespace m1infer::server {
namespace {

constexpr std::string_view kQwenToolCallOpen = "<tool_call>";
constexpr std::string_view kQwenToolCallClose = "</tool_call>";
constexpr std::string_view kQwenFunctionClose = "</function>";
constexpr std::string_view kQwenParameterClose = "</parameter>";

constexpr std::string_view kGemmaToolCallOpen = "<|tool_call>";
constexpr std::string_view kGemmaToolCallClose = "<tool_call|>";

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

std::string_view trim(std::string_view s) {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

bool all_space(std::string_view s) {
    for (char c : s) {
        if (!is_space(c)) return false;
    }
    return true;
}

// Parse one complete raw qwen35 `<tool_call>...</tool_call>` block. Returns
// nullopt on any malformation (caller falls back to raw content).
std::optional<ToolCallDelta> parse_qwen35_tool_call(std::string_view raw, int index) {
    if (!raw.starts_with(kQwenToolCallOpen) || !raw.ends_with(kQwenToolCallClose)) {
        return std::nullopt;
    }
    std::string_view inner =
        raw.substr(kQwenToolCallOpen.size(),
                   raw.size() - kQwenToolCallOpen.size() - kQwenToolCallClose.size());
    inner = trim(inner);
    constexpr std::string_view kFunctionOpen = "<function=";
    if (!inner.starts_with(kFunctionOpen)) {
        return std::nullopt;
    }
    const std::size_t name_end = inner.find('>');
    if (name_end == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view name = inner.substr(kFunctionOpen.size(), name_end - kFunctionOpen.size());
    if (name.empty() || all_space(name)) {
        return std::nullopt;
    }
    for (char c : name) {
        if (is_space(c) || c == '<' || c == '>' || c == '=') {
            return std::nullopt;
        }
    }
    std::string_view body = inner.substr(name_end + 1);
    const std::size_t fn_close = body.find(kQwenFunctionClose);
    if (fn_close == std::string_view::npos) {
        return std::nullopt;
    }
    if (!trim(body.substr(fn_close + kQwenFunctionClose.size())).empty()) {
        return std::nullopt;
    }
    body = body.substr(0, fn_close);

    std::vector<std::pair<std::string, std::string>> kvs;
    constexpr std::string_view kParameterOpen = "<parameter=";
    while (true) {
        body = trim(body);
        if (body.empty()) break;
        if (!body.starts_with(kParameterOpen)) {
            return std::nullopt;
        }
        const std::size_t p_name_end = body.find('>');
        if (p_name_end == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view p_name =
            body.substr(kParameterOpen.size(), p_name_end - kParameterOpen.size());
        if (p_name.empty() || all_space(p_name)) {
            return std::nullopt;
        }
        for (char c : p_name) {
            if (is_space(c) || c == '<' || c == '>' || c == '=') {
                return std::nullopt;
            }
        }
        std::string_view rest = body.substr(p_name_end + 1);
        const std::size_t p_close = rest.find(kQwenParameterClose);
        if (p_close == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view value = trim(rest.substr(0, p_close));
        kvs.emplace_back(std::string(p_name), std::string(value));
        body = rest.substr(p_close + kQwenParameterClose.size());
    }

    ToolCallDelta tc;
    tc.index = index;
    tc.id = "call_qwen_" + std::to_string(index);
    tc.name = std::string(name);
    tc.arguments = json_object_from_kv_pairs(kvs);
    return tc;
}

// Parse one complete raw gemma4 `<|tool_call>call:name{...}<tool_call|>`
// block. Returns nullopt on any malformation (caller falls back to raw
// content).
std::optional<ToolCallDelta> parse_gemma4_tool_call(std::string_view raw, int index) {
    if (!raw.starts_with(kGemmaToolCallOpen) || !raw.ends_with(kGemmaToolCallClose)) {
        return std::nullopt;
    }
    std::string_view inner =
        raw.substr(kGemmaToolCallOpen.size(),
                   raw.size() - kGemmaToolCallOpen.size() - kGemmaToolCallClose.size());
    constexpr std::string_view kCall = "call:";
    if (!inner.starts_with(kCall)) {
        return std::nullopt;
    }
    inner = inner.substr(kCall.size());
    const std::size_t brace = inner.find('{');
    if (brace == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view name = trim(inner.substr(0, brace));
    if (name.empty()) {
        return std::nullopt;
    }
    for (char c : name) {
        if (is_space(c) || c == '<' || c == '>' || c == '{' || c == '}') {
            return std::nullopt;
        }
    }
    auto args_json = parse_gemma_tool_args_json(inner.substr(brace));
    if (!args_json) {
        return std::nullopt;
    }
    ToolCallDelta tc;
    tc.index = index;
    tc.id = "call_gemma4_" + std::to_string(index);
    tc.name = std::string(name);
    tc.arguments = std::move(*args_json);
    return tc;
}

// qwen35/qwen35moe: ` thinking...</think>` and XML tool calls.
class Qwen35Grammar : public StreamGrammar {
public:
    std::string_view reasoning_open() const override { return "<think>"; }
    std::string_view reasoning_close() const override { return "</think>"; }
    std::string_view tool_open() const override { return kQwenToolCallOpen; }
    std::string_view tool_close() const override { return kQwenToolCallClose; }
    std::optional<ToolCallDelta> parse_tool_call(std::string_view raw,
                                                 int index) const override {
        return parse_qwen35_tool_call(raw, index);
    }
};

// qwen3next: same think markers as qwen35, but the chat template wraps a JSON
// object in <tool_call> tags instead of the XML <function=...> body.
class Qwen3NextGrammar final : public Qwen35Grammar {
public:
    std::optional<ToolCallDelta> parse_tool_call(std::string_view raw,
                                                 int index) const override {
        if (!raw.starts_with(kQwenToolCallOpen) || !raw.ends_with(kQwenToolCallClose)) {
            return std::nullopt;
        }
        const std::string_view inner =
            trim(raw.substr(kQwenToolCallOpen.size(),
                            raw.size() - kQwenToolCallOpen.size() -
                                kQwenToolCallClose.size()));
        auto parsed = parse_qwen_tool_json(inner);
        if (!parsed) return std::nullopt;
        ToolCallDelta tc;
        tc.index = index;
        tc.id = "call_qwen_" + std::to_string(index);
        tc.name = std::move(parsed->first);
        tc.arguments = std::move(parsed->second);
        return tc;
    }
};

// gemma4: `<|channel>thought...<channel|>` and the Gemma DSL tool calls.
class Gemma4Grammar final : public StreamGrammar {
public:
    std::string_view reasoning_open() const override { return "<|channel>"; }
    std::string_view reasoning_close() const override { return "<channel|>"; }
    std::string_view tool_open() const override { return kGemmaToolCallOpen; }
    std::string_view tool_close() const override { return kGemmaToolCallClose; }
    std::string_view reasoning_name() const override { return "thought"; }
    bool reasoning_reopens_from_content() const override { return true; }
    bool strip_newline_after_reasoning_name() const override { return true; }
    bool scans_accumulated_tool_call() const override { return true; }
    std::optional<ToolCallDelta> parse_tool_call(std::string_view raw,
                                                 int index) const override {
        return parse_gemma4_tool_call(raw, index);
    }
};

} // namespace

const StreamGrammar& qwen35_stream_grammar() {
    static const Qwen35Grammar grammar;
    return grammar;
}

const StreamGrammar& gemma4_stream_grammar() {
    static const Gemma4Grammar grammar;
    return grammar;
}

const StreamGrammar& qwen3next_stream_grammar() {
    static const Qwen3NextGrammar grammar;
    return grammar;
}

StreamParser::StreamParser(const StreamGrammar& grammar, StreamParserOptions opts)
    : opts_(opts), grammar_(grammar) {
    if (opts_.starts_in_reasoning) {
        mode_ = Mode::Reasoning;
    }
}

std::size_t StreamParser::incomplete_utf8_tail_len(std::string_view s) {
    const std::size_t n = s.size();
    if (n == 0) return 0;
    std::size_t i = n;
    std::size_t continuations = 0;
    while (i > 0 && continuations < 3) {
        const auto c = static_cast<unsigned char>(s[i - 1]);
        if ((c & 0xC0u) == 0x80u) {
            ++continuations;
            --i;
            continue;
        }
        std::size_t need = 0;
        if ((c & 0xE0u) == 0xC0u) need = 1;
        else if ((c & 0xF0u) == 0xE0u) need = 2;
        else if ((c & 0xF8u) == 0xF0u) need = 3;
        else return 0; // ASCII or invalid lead: sequence is not truncated here
        if (continuations < need) {
            return (n - (i - 1));
        }
        return 0;
    }
    return 0;
}

// Longest suffix of s (shorter than tag) that is a proper prefix of tag.
std::size_t StreamParser::partial_tag_suffix_len(std::string_view s, std::string_view tag) {
    if (tag.empty()) return 0;
    std::size_t best = 0;
    const std::size_t max_check = std::min(s.size(), tag.size() - 1);
    for (std::size_t len = 1; len <= max_check; ++len) {
        if (s.substr(s.size() - len) == tag.substr(0, len)) {
            best = len;
        }
    }
    return best;
}

std::size_t StreamParser::safe_prefix_len(std::string_view s,
                                          std::initializer_list<std::string_view> held_tags,
                                          bool hold_angle_fragment) {
    std::size_t safe = s.size() - incomplete_utf8_tail_len(s);
    for (std::string_view tag : held_tags) {
        safe = std::min(safe, s.size() - partial_tag_suffix_len(s, tag));
    }
    if (hold_angle_fragment) {
        const std::size_t lt = s.rfind('<');
        if (lt != std::string_view::npos && s.find('>', lt) == std::string_view::npos) {
            safe = std::min(safe, lt);
        }
    }
    return safe;
}

void StreamParser::emit_reasoning(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    if (opts_.reasoning_budget == 0) return; // thinking disabled: suppress
    delta.reasoning_content.append(text);
    reasoning_text_.append(text);
}

void StreamParser::emit_content(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    delta.content.append(text);
    content_text_.append(text);
}

bool StreamParser::in_reasoning() const {
    return mode_ == Mode::Reasoning || (mode_ == Mode::Initial && opts_.starts_in_reasoning);
}

StreamParser::Mode StreamParser::enter_reasoning() {
    return grammar_.reasoning_name().empty() ? Mode::Reasoning : Mode::ReasoningName;
}

ParsedDelta StreamParser::push(std::string_view piece) {
    pending_.append(piece);
    return process();
}

ParsedDelta StreamParser::push_token(std::string_view piece) {
    const bool was_reasoning = in_reasoning();
    pending_.append(piece);
    ParsedDelta delta = process();
    if (was_reasoning) {
        ++reasoning_tokens_;
        if (opts_.reasoning_budget > 0 && mode_ == Mode::Reasoning &&
            reasoning_tokens_ >= opts_.reasoning_budget) {
            ParsedDelta close = clean_close_reasoning();
            delta.reasoning_content += close.reasoning_content;
            delta.content += close.content;
            delta.reasoning_just_closed = true;
        }
    }
    return delta;
}

ParsedDelta StreamParser::force_close_reasoning() {
    if (!in_reasoning()) return {};
    return clean_close_reasoning();
}

ParsedDelta StreamParser::clean_close_reasoning() {
    ParsedDelta delta;
    // Drop the held suffix: partial UTF-8 sequence, partial tag, or partial
    // XML/code-fence fragment is never emitted. The conceptual injection of
    // the family closing tag is represented by reasoning_just_closed + the
    // mode switch.
    if (incomplete_utf8_tail_len(pending_) > 0) {
        drop_leading_continuations_ = true;
    }
    pending_.clear();
    strip_leading_newline_ = false;
    // Trim a trailing un-emitted angle fragment from accumulated reasoning
    // for consistency (bytes already streamed in earlier deltas cannot be
    // retracted, but held fragments were never emitted by construction).
    const std::size_t lt = reasoning_text_.rfind('<');
    if (lt != std::string::npos && reasoning_text_.find('>', lt) == std::string::npos) {
        reasoning_text_.erase(lt);
    }
    mode_ = Mode::Content;
    reasoning_closed_ = true;
    budget_exhausted_ = true;
    delta.reasoning_just_closed = true;
    return delta;
}

ParsedDelta StreamParser::process() {
    ParsedDelta delta;
    while (true) {
        switch (mode_) {
        case Mode::Initial: {
            if (pending_.empty()) return delta;
            const std::string_view open = grammar_.reasoning_open();
            if (pending_.size() < open.size() &&
                open.substr(0, pending_.size()) == pending_) {
                return delta; // may still become the reasoning opener
            }
            if (pending_.starts_with(open)) {
                pending_.erase(0, open.size());
                mode_ = enter_reasoning();
                continue;
            }
            mode_ = Mode::Content;
            continue;
        }
        case Mode::ReasoningName: {
            const std::string_view name = grammar_.reasoning_name();
            if (pending_.size() < name.size() &&
                name.substr(0, pending_.size()) == pending_) {
                return delta; // may still become the channel name
            }
            if (pending_.starts_with(name)) {
                pending_.erase(0, name.size());
                strip_leading_newline_ = grammar_.strip_newline_after_reasoning_name();
                mode_ = Mode::Reasoning;
                continue;
            }
            // Unknown channel: fall back to raw content.
            emit_content(delta, grammar_.reasoning_open());
            mode_ = Mode::Content;
            continue;
        }
        case Mode::Reasoning: {
            if (strip_leading_newline_) {
                if (pending_.empty()) return delta;
                if (pending_.front() == '\n') {
                    pending_.erase(pending_.begin());
                }
                strip_leading_newline_ = false;
                continue;
            }
            const std::string_view close_tag = grammar_.reasoning_close();
            const std::size_t close = pending_.find(close_tag);
            if (close != std::string::npos) {
                emit_reasoning(delta, std::string_view(pending_).substr(0, close));
                pending_.erase(0, close + close_tag.size());
                mode_ = Mode::Content;
                reasoning_closed_ = true;
                delta.reasoning_just_closed = true;
                continue;
            }
            const std::size_t safe =
                safe_prefix_len(pending_, {close_tag}, /*hold_angle_fragment=*/true);
            emit_reasoning(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            return delta;
        }
        case Mode::Content: {
            if (drop_leading_continuations_ && !pending_.empty()) {
                const auto first = static_cast<unsigned char>(pending_.front());
                if ((first & 0xC0u) == 0x80u) {
                    pending_.erase(pending_.begin());
                    continue;
                }
                drop_leading_continuations_ = false;
            }
            if (!opts_.parse_tool_calls) {
                const std::size_t safe = safe_prefix_len(pending_, {}, false);
                emit_content(delta, std::string_view(pending_).substr(0, safe));
                pending_.erase(0, safe);
                return delta;
            }
            const std::size_t tool_open = pending_.find(grammar_.tool_open());
            const std::size_t channel_open =
                grammar_.reasoning_reopens_from_content()
                    ? pending_.find(grammar_.reasoning_open())
                    : std::string::npos;
            const std::size_t open =
                (tool_open == std::string::npos) ? channel_open
                : (channel_open == std::string::npos) ? tool_open
                                                     : std::min(tool_open, channel_open);
            if (open != std::string::npos) {
                const std::string_view before = std::string_view(pending_).substr(0, open);
                if (!(tool_sequence_ && all_space(before))) {
                    emit_content(delta, before);
                }
                if (open == tool_open) {
                    pending_.erase(0, open + grammar_.tool_open().size());
                    tool_raw_ = std::string(grammar_.tool_open());
                    mode_ = Mode::ToolCall;
                } else {
                    pending_.erase(0, open + grammar_.reasoning_open().size());
                    mode_ = enter_reasoning();
                }
                continue;
            }
            std::size_t safe = 0;
            if (grammar_.reasoning_reopens_from_content()) {
                safe = safe_prefix_len(
                    pending_, {grammar_.tool_open(), grammar_.reasoning_open()}, false);
            } else {
                safe = safe_prefix_len(pending_, {grammar_.tool_open()}, false);
            }
            if (tool_sequence_) {
                // Hold separator whitespace after a tool call until the next
                // piece disambiguates tool-vs-content.
                while (safe > 0 && is_space(pending_[safe - 1])) --safe;
            }
            emit_content(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            return delta;
        }
        case Mode::ToolCall: {
            std::size_t close = std::string::npos;
            std::size_t total = 0;
            if (grammar_.scans_accumulated_tool_call()) {
                // Accumulate first, then scan the accumulated raw text so a
                // close tag split across pieces is still detected.
                tool_raw_ += pending_;
                pending_.clear();
                close = tool_raw_.find(grammar_.tool_close());
                if (close == std::string::npos) return delta;
                total = close + grammar_.tool_close().size();
                pending_ = tool_raw_.substr(total);
                tool_raw_.resize(total);
            } else {
                close = pending_.find(grammar_.tool_close());
                if (close == std::string::npos) {
                    tool_raw_ += pending_;
                    pending_.clear();
                    return delta;
                }
                total = close + grammar_.tool_close().size();
                tool_raw_.append(pending_.substr(0, total));
                pending_.erase(0, total);
            }
            if (auto tc = grammar_.parse_tool_call(tool_raw_, next_tool_index_)) {
                delta.tool_calls.push_back(*tc);
                tool_calls_.push_back(*tc);
                ++next_tool_index_;
                tool_sequence_ = true;
            } else {
                // Malformed tool call: fall back to raw content, never swallow.
                emit_content(delta, tool_raw_);
                tool_sequence_ = false;
            }
            tool_raw_.clear();
            mode_ = Mode::Content;
            continue;
        }
        }
    }
}

ParsedDelta StreamParser::flush() {
    ParsedDelta delta = process();
    if (mode_ == Mode::ToolCall) {
        std::string raw = tool_raw_ + pending_;
        emit_content(delta, raw);
        tool_raw_.clear();
        pending_.clear();
        mode_ = Mode::Content;
        return delta;
    }
    if (mode_ == Mode::ReasoningName) {
        std::string raw = std::string(grammar_.reasoning_open()) + pending_;
        emit_content(delta, raw);
        pending_.clear();
        mode_ = Mode::Content;
        return delta;
    }
    if (mode_ == Mode::Reasoning) {
        if (strip_leading_newline_ && pending_.starts_with("\n")) {
            pending_.erase(pending_.begin());
        }
        strip_leading_newline_ = false;
        const std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
        emit_reasoning(delta, std::string_view(pending_).substr(0, safe));
        pending_.clear();
        return delta;
    }
    // Initial/Content: release any held partial tag as raw content, dropping
    // only a truncated trailing UTF-8 sequence. Whitespace held purely as a
    // separator between tool calls is dropped at end of stream.
    if (tool_sequence_ && mode_ == Mode::Content && all_space(pending_)) {
        pending_.clear();
        return delta;
    }
    const std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
    emit_content(delta, std::string_view(pending_).substr(0, safe));
    pending_.clear();
    return delta;
}

std::string StreamParser::finish_reason(bool hit_length) const {
    if (!tool_calls_.empty()) return "tool_calls";
    if (hit_length) return "length";
    return "stop";
}

} // namespace m1infer::server
