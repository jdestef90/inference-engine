#include <m1infer/server/stream_parser.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <utility>

namespace m1infer::server {
namespace {

constexpr std::string_view kToolCallOpen = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParameterClose = "</parameter>";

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

// Longest suffix of s (shorter than tag) that is a proper prefix of tag.
std::size_t partial_tag_suffix_len(std::string_view s, std::string_view tag) {
    std::size_t best = 0;
    const std::size_t max_check = std::min(s.size(), tag.size() - 1);
    for (std::size_t len = 1; len <= max_check; ++len) {
        if (s.substr(s.size() - len) == tag.substr(0, len)) {
            best = len;
        }
    }
    return best;
}

// Parse one complete raw `<tool_call>...</tool_call>` block. Returns nullopt
// on any malformation (caller falls back to raw content).
std::optional<ToolCallDelta> parse_tool_call(std::string_view raw, int index) {
    using ordered_json = nlohmann::ordered_json;
    if (!raw.starts_with(kToolCallOpen) || !raw.ends_with(kToolCallClose)) {
        return std::nullopt;
    }
    std::string_view inner = raw.substr(kToolCallOpen.size(),
                                        raw.size() - kToolCallOpen.size() - kToolCallClose.size());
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
    const std::size_t fn_close = body.find(kFunctionClose);
    if (fn_close == std::string_view::npos) {
        return std::nullopt;
    }
    if (!trim(body.substr(fn_close + kFunctionClose.size())).empty()) {
        return std::nullopt;
    }
    body = body.substr(0, fn_close);

    ordered_json args = ordered_json::object();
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
        const std::size_t p_close = rest.find(kParameterClose);
        if (p_close == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view value = trim(rest.substr(0, p_close));
        if (value.empty()) {
            args[std::string(p_name)] = "";
        } else {
            auto parsed = ordered_json::parse(value, nullptr, /*allow_exceptions=*/false);
            if (!parsed.is_discarded()) {
                args[std::string(p_name)] = std::move(parsed);
            } else {
                args[std::string(p_name)] = std::string(value);
            }
        }
        body = rest.substr(p_close + kParameterClose.size());
    }

    ToolCallDelta tc;
    tc.index = index;
    tc.id = "call_qwen_" + std::to_string(index);
    tc.name = std::string(name);
    tc.arguments = args.dump();
    return tc;
}

} // namespace

Qwen35StreamParser::Qwen35StreamParser(StreamParserOptions opts) : opts_(opts) {
    if (opts_.starts_in_reasoning) {
        mode_ = Mode::Reasoning;
    }
}

std::size_t Qwen35StreamParser::incomplete_utf8_tail_len(std::string_view s) {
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

std::size_t Qwen35StreamParser::safe_prefix_len(std::string_view s, bool hold_angle_fragment) {
    std::size_t safe = s.size() - incomplete_utf8_tail_len(s);
    if (hold_angle_fragment) {
        const std::size_t lt = s.rfind('<');
        if (lt != std::string_view::npos && s.find('>', lt) == std::string_view::npos) {
            safe = std::min(safe, lt);
        }
    }
    return safe;
}

void Qwen35StreamParser::emit_reasoning(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    if (opts_.reasoning_budget == 0) return; // thinking disabled: suppress
    delta.reasoning_content.append(text);
    reasoning_text_.append(text);
}

void Qwen35StreamParser::emit_content(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    delta.content.append(text);
    content_text_.append(text);
}

bool Qwen35StreamParser::in_reasoning() const {
    return mode_ == Mode::Reasoning || (mode_ == Mode::Initial && opts_.starts_in_reasoning);
}

ParsedDelta Qwen35StreamParser::push(std::string_view piece) {
    pending_.append(piece);
    return process(/*final=*/false);
}

ParsedDelta Qwen35StreamParser::push_token(std::string_view piece) {
    const bool was_reasoning = in_reasoning();
    pending_.append(piece);
    ParsedDelta delta = process(/*final=*/false);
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

ParsedDelta Qwen35StreamParser::force_close_reasoning() {
    if (!in_reasoning()) return {};
    return clean_close_reasoning();
}

ParsedDelta Qwen35StreamParser::clean_close_reasoning() {
    ParsedDelta delta;
    // Drop the held suffix: partial UTF-8 sequence, partial tag, or partial
    // XML/code-fence fragment is never emitted. The conceptual injection of
    // "</think>" is represented by reasoning_just_closed + the mode switch.
    if (incomplete_utf8_tail_len(pending_) > 0) {
        drop_leading_continuations_ = true;
    }
    pending_.clear();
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

ParsedDelta Qwen35StreamParser::process(bool /*final*/) {
    ParsedDelta delta;
    while (true) {
        if (mode_ == Mode::Initial) {
            if (pending_.empty()) break;
            if (pending_.size() < kThinkOpen.size() &&
                kThinkOpen.substr(0, pending_.size()) == pending_) {
                break; // may still become <think>
            }
            if (pending_.starts_with(kThinkOpen)) {
                pending_.erase(0, kThinkOpen.size());
                mode_ = Mode::Reasoning;
                continue;
            }
            mode_ = Mode::Content;
            continue;
        }
        if (mode_ == Mode::Reasoning) {
            const std::size_t close = pending_.find(kThinkClose);
            if (close != std::string::npos) {
                emit_reasoning(delta, std::string_view(pending_).substr(0, close));
                pending_.erase(0, close + kThinkClose.size());
                mode_ = Mode::Content;
                reasoning_closed_ = true;
                delta.reasoning_just_closed = true;
                continue;
            }
            const std::size_t safe = safe_prefix_len(pending_, /*hold_angle_fragment=*/true);
            emit_reasoning(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            break;
        }
        if (mode_ == Mode::Content) {
            if (drop_leading_continuations_ && !pending_.empty()) {
                const auto first = static_cast<unsigned char>(pending_.front());
                if ((first & 0xC0u) == 0x80u) {
                    pending_.erase(pending_.begin());
                    continue;
                }
                drop_leading_continuations_ = false;
            }
            if (!opts_.parse_tool_calls) {
                const std::size_t safe = safe_prefix_len(pending_, /*hold_angle_fragment=*/false);
                emit_content(delta, std::string_view(pending_).substr(0, safe));
                pending_.erase(0, safe);
                break;
            }
            const std::size_t open = pending_.find(kToolCallOpen);
            if (open != std::string::npos) {
                std::string_view before = std::string_view(pending_).substr(0, open);
                if (!(tool_sequence_ && all_space(before))) {
                    emit_content(delta, before);
                }
                pending_.erase(0, open + kToolCallOpen.size());
                tool_raw_ = std::string(kToolCallOpen);
                mode_ = Mode::ToolCall;
                continue;
            }
            std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
            safe = std::min(safe, pending_.size() - partial_tag_suffix_len(pending_, kToolCallOpen));
            if (tool_sequence_) {
                // Hold separator whitespace after a tool call until the next
                // piece disambiguates tool-vs-content.
                while (safe > 0 && is_space(pending_[safe - 1])) --safe;
            }
            emit_content(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            break;
        }
        // Mode::ToolCall
        const std::size_t close = pending_.find(kToolCallClose);
        if (close == std::string::npos) {
            tool_raw_ += pending_;
            pending_.clear();
            break;
        }
        const std::size_t total = close + kToolCallClose.size();
        tool_raw_.append(pending_.substr(0, total));
        pending_.erase(0, total);
        if (auto tc = parse_tool_call(tool_raw_, next_tool_index_)) {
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
    }
    return delta;
}

ParsedDelta Qwen35StreamParser::flush() {
    ParsedDelta delta = process(/*final=*/true);
    if (mode_ == Mode::ToolCall) {
        std::string raw = tool_raw_ + pending_;
        emit_content(delta, raw);
        tool_raw_.clear();
        pending_.clear();
        mode_ = Mode::Content;
        return delta;
    }
    if (mode_ == Mode::Reasoning) {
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

std::string Qwen35StreamParser::finish_reason(bool hit_length) const {
    if (!tool_calls_.empty()) return "tool_calls";
    if (hit_length) return "length";
    return "stop";
}

// ---------------------------------------------------------------------------
// Gemma4StreamParser
// ---------------------------------------------------------------------------
namespace {

std::size_t partial_suffix_len(std::string_view s, std::string_view tag) {
    std::size_t best = 0;
    const std::size_t max_check = std::min(s.size(), tag.size() - 1);
    for (std::size_t len = 1; len <= max_check; ++len) {
        if (s.substr(s.size() - len) == tag.substr(0, len)) {
            best = len;
        }
    }
    return best;
}

struct GemmaValueParser {
    std::string_view s;
    std::size_t pos = 0;
    bool ok = true;

    void skip_ws() {
        while (pos < s.size() && is_space(s[pos])) ++pos;
    }
    bool consume(std::string_view tok) {
        if (s.substr(pos).starts_with(tok)) {
            pos += tok.size();
            return true;
        }
        return false;
    }
    // Parses a `<|"|>...<|"|>` delimited string at pos.
    bool parse_delimited_string(std::string& out) {
        constexpr std::string_view delim = "<|\"|>";
        if (!s.substr(pos).starts_with(delim)) return false;
        const std::size_t begin = pos + delim.size();
        const std::size_t end = s.find(delim, begin);
        if (end == std::string_view::npos) return false;
        out = std::string(s.substr(begin, end - begin));
        pos = end + delim.size();
        return true;
    }
    nlohmann::ordered_json parse_value() {
        using ordered_json = nlohmann::ordered_json;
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
            return ordered_json(str);
        }
        if (c == '{') {
            ++pos;
            ordered_json obj = ordered_json::object();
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
                    key = std::string(trim(s.substr(key_begin, pos - key_begin)));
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
            ordered_json arr = ordered_json::array();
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
        if (consume("null")) return ordered_json(nullptr);
        if (consume("true")) return ordered_json(true);
        if (consume("false")) return ordered_json(false);
        // Bare number token.
        const std::size_t begin = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               !is_space(s[pos])) {
            ++pos;
        }
        auto parsed =
            nlohmann::ordered_json::parse(s.substr(begin, pos - begin), nullptr, false);
        if (parsed.is_discarded() || !parsed.is_number()) {
            ok = false;
            return {};
        }
        return parsed;
    }
};

std::optional<ToolCallDelta> parse_gemma_tool_call(std::string_view raw, int index) {
    using ordered_json = nlohmann::ordered_json;
    constexpr std::string_view kOpen = "<|tool_call>";
    constexpr std::string_view kClose = "<tool_call|>";
    if (!raw.starts_with(kOpen) || !raw.ends_with(kClose)) {
        return std::nullopt;
    }
    std::string_view inner = raw.substr(kOpen.size(), raw.size() - kOpen.size() - kClose.size());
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
    GemmaValueParser parser{inner.substr(brace), 0, true};
    ordered_json args = parser.parse_value();
    if (!parser.ok || !args.is_object()) {
        return std::nullopt;
    }
    parser.skip_ws();
    if (parser.pos != parser.s.size()) {
        return std::nullopt;
    }
    ToolCallDelta tc;
    tc.index = index;
    tc.id = "call_gemma4_" + std::to_string(index);
    tc.name = std::string(name);
    tc.arguments = args.dump();
    return tc;
}

} // namespace

Gemma4StreamParser::Gemma4StreamParser(StreamParserOptions opts) : opts_(opts) {
    if (opts_.starts_in_reasoning) {
        mode_ = Mode::Reasoning;
    }
}

std::size_t Gemma4StreamParser::incomplete_utf8_tail_len(std::string_view s) {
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
        else return 0;
        return (continuations < need) ? (n - (i - 1)) : 0;
    }
    return 0;
}

bool Gemma4StreamParser::in_reasoning() const {
    return mode_ == Mode::Reasoning;
}

void Gemma4StreamParser::emit_reasoning(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    if (opts_.reasoning_budget == 0) return;
    delta.reasoning_content.append(text);
    reasoning_text_.append(text);
}

void Gemma4StreamParser::emit_content(ParsedDelta& delta, std::string_view text) {
    if (text.empty()) return;
    delta.content.append(text);
    content_text_.append(text);
}

ParsedDelta Gemma4StreamParser::push(std::string_view piece) {
    pending_.append(piece);
    return process(/*final=*/false);
}

ParsedDelta Gemma4StreamParser::push_token(std::string_view piece) {
    const bool was_reasoning = in_reasoning();
    pending_.append(piece);
    ParsedDelta delta = process(/*final=*/false);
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

ParsedDelta Gemma4StreamParser::force_close_reasoning() {
    if (!in_reasoning()) return {};
    return clean_close_reasoning();
}

ParsedDelta Gemma4StreamParser::clean_close_reasoning() {
    ParsedDelta delta;
    pending_.clear();
    strip_leading_newline_ = false;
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

ParsedDelta Gemma4StreamParser::process(bool /*final*/) {
    ParsedDelta delta;
    while (true) {
        if (mode_ == Mode::Initial) {
            if (pending_.empty()) break;
            if (pending_.size() < kChannelOpen.size() &&
                kChannelOpen.substr(0, pending_.size()) == pending_) {
                break; // may still become <|channel>
            }
            if (pending_.starts_with(kChannelOpen)) {
                pending_.erase(0, kChannelOpen.size());
                mode_ = Mode::ChannelName;
                continue;
            }
            mode_ = Mode::Content;
            continue;
        }
        if (mode_ == Mode::ChannelName) {
            if (pending_.size() < kThoughtName.size() &&
                (kThoughtName.substr(0, pending_.size()) == pending_)) {
                if (pending_.empty()) break;
                break; // may still become "thought"
            }
            if (pending_.starts_with(kThoughtName)) {
                pending_.erase(0, kThoughtName.size());
                mode_ = Mode::Reasoning;
                strip_leading_newline_ = true;
                continue;
            }
            // Unknown channel: fall back to raw content.
            emit_content(delta, kChannelOpen);
            mode_ = Mode::Content;
            continue;
        }
        if (mode_ == Mode::Reasoning) {
            if (strip_leading_newline_) {
                if (pending_.empty()) break;
                if (pending_.front() == '\n') {
                    pending_.erase(pending_.begin());
                }
                strip_leading_newline_ = false;
                continue;
            }
            const std::size_t close = pending_.find(kChannelClose);
            if (close != std::string::npos) {
                emit_reasoning(delta, std::string_view(pending_).substr(0, close));
                pending_.erase(0, close + kChannelClose.size());
                mode_ = Mode::Content;
                reasoning_closed_ = true;
                delta.reasoning_just_closed = true;
                continue;
            }
            std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
            safe = std::min(safe, pending_.size() - partial_suffix_len(pending_, kChannelClose));
            emit_reasoning(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            break;
        }
        if (mode_ == Mode::Content) {
            if (!opts_.parse_tool_calls) {
                const std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
                emit_content(delta, std::string_view(pending_).substr(0, safe));
                pending_.erase(0, safe);
                break;
            }
            const std::size_t tool_open = pending_.find(kToolCallOpen);
            const std::size_t chan_open = pending_.find(kChannelOpen);
            const std::size_t open =
                (tool_open == std::string::npos) ? chan_open
                : (chan_open == std::string::npos) ? tool_open
                                                  : std::min(tool_open, chan_open);
            if (open != std::string::npos) {
                std::string_view before = std::string_view(pending_).substr(0, open);
                if (!(tool_sequence_ && all_space(before))) {
                    emit_content(delta, before);
                }
                if (open == tool_open) {
                    pending_.erase(0, open + kToolCallOpen.size());
                    tool_raw_ = std::string(kToolCallOpen);
                    mode_ = Mode::ToolCall;
                } else {
                    pending_.erase(0, open + kChannelOpen.size());
                    mode_ = Mode::ChannelName;
                }
                continue;
            }
            std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
            safe = std::min(safe, pending_.size() - partial_suffix_len(pending_, kToolCallOpen));
            safe =
                std::min(safe, pending_.size() - partial_suffix_len(pending_, kChannelOpen));
            if (tool_sequence_) {
                while (safe > 0 && is_space(pending_[safe - 1])) --safe;
            }
            emit_content(delta, std::string_view(pending_).substr(0, safe));
            pending_.erase(0, safe);
            break;
        }
        // Mode::ToolCall: accumulate first, then scan the accumulated raw
        // text so a close tag split across pieces is still detected.
        tool_raw_ += pending_;
        pending_.clear();
        const std::size_t close = tool_raw_.find(kToolCallClose);
        if (close == std::string::npos) {
            break;
        }
        const std::size_t total = close + kToolCallClose.size();
        pending_ = tool_raw_.substr(total);
        tool_raw_.resize(total);
        if (auto tc = parse_gemma_tool_call(tool_raw_, next_tool_index_)) {
            delta.tool_calls.push_back(*tc);
            tool_calls_.push_back(*tc);
            ++next_tool_index_;
            tool_sequence_ = true;
        } else {
            emit_content(delta, tool_raw_);
            tool_sequence_ = false;
        }
        tool_raw_.clear();
        mode_ = Mode::Content;
    }
    return delta;
}

ParsedDelta Gemma4StreamParser::flush() {
    ParsedDelta delta = process(/*final=*/true);
    if (mode_ == Mode::ToolCall) {
        std::string raw = tool_raw_ + pending_;
        emit_content(delta, raw);
        tool_raw_.clear();
        pending_.clear();
        mode_ = Mode::Content;
        return delta;
    }
    if (mode_ == Mode::ChannelName) {
        std::string raw = std::string(kChannelOpen) + pending_;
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
    if (tool_sequence_ && mode_ == Mode::Content && all_space(pending_)) {
        pending_.clear();
        return delta;
    }
    const std::size_t safe = pending_.size() - incomplete_utf8_tail_len(pending_);
    emit_content(delta, std::string_view(pending_).substr(0, safe));
    pending_.clear();
    return delta;
}

std::string Gemma4StreamParser::finish_reason(bool hit_length) const {
    if (!tool_calls_.empty()) return "tool_calls";
    if (hit_length) return "length";
    return "stop";
}

} // namespace m1infer::server
