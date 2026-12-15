#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::server {

// One OpenAI-shaped tool call translated from a native qwen35/qwen35moe
// XML `<tool_call><function=...>` block.
struct ToolCallDelta {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments; // JSON object string
};

// Streaming-parser output for one incoming piece. Any field may be empty.
struct ParsedDelta {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCallDelta> tool_calls;
    bool reasoning_just_closed = false;
};

struct StreamParserOptions {
    // -1 = unlimited reasoning, 0 = thinking disabled (reasoning blocks are
    // suppressed, never emitted), >0 = max reasoning tokens before a clean
    // forced close (see Qwen35StreamParser).
    std::int64_t reasoning_budget = -1;
    bool parse_tool_calls = true;
    // True when the rendered prompt already ends inside a think block
    // (enable_thinking), so generated text starts as reasoning without a
    // leading `<think>` tag.
    bool starts_in_reasoning = false;
};

// Streaming translator for qwen35/qwen35moe native output:
//   `<think>...</think>`        -> delta.reasoning_content
//   `<tool_call><function=...>` -> delta.tool_calls (finish via caller)
//   everything else             -> delta.content
//
// push() accepts arbitrary byte chunks (tags and multi-byte UTF-8 sequences
// may split across chunks; partial suffixes are held until disambiguated).
// push_token() additionally counts the piece as one generated token toward
// reasoning_budget: when the budget is spent while still reasoning, the
// held suffix (partial UTF-8 sequence or partial tag/XML/code-fence
// fragment) is discarded rather than emitted, reasoning is cleanly closed
// (the family closing tag is injected conceptually), and later pieces are
// parsed as content or tool calls. flush() finalizes: an incomplete tool
// call is emitted verbatim as raw content so output is never swallowed.
class Qwen35StreamParser {
public:
    explicit Qwen35StreamParser(StreamParserOptions opts = {});

    ParsedDelta push(std::string_view piece);
    ParsedDelta push_token(std::string_view piece);
    ParsedDelta force_close_reasoning();
    ParsedDelta flush();

    bool in_reasoning() const;
    bool reasoning_closed() const { return reasoning_closed_; }
    bool budget_exhausted() const { return budget_exhausted_; }
    std::int64_t reasoning_tokens() const { return reasoning_tokens_; }
    const std::string& reasoning_text() const { return reasoning_text_; }
    const std::string& content_text() const { return content_text_; }
    const std::vector<ToolCallDelta>& tool_calls() const { return tool_calls_; }

    // "tool_calls" when any complete tool call was parsed, else "length"
    // when the caller hit the token cap, else "stop".
    std::string finish_reason(bool hit_length) const;

    static constexpr std::string_view kThinkOpen = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";

private:
    enum class Mode { Initial, Reasoning, Content, ToolCall };

    ParsedDelta process(bool final);
    ParsedDelta clean_close_reasoning();
    static std::size_t safe_prefix_len(std::string_view s, bool hold_angle_fragment);
    static std::size_t incomplete_utf8_tail_len(std::string_view s);
    void emit_reasoning(ParsedDelta& delta, std::string_view text);
    void emit_content(ParsedDelta& delta, std::string_view text);

    StreamParserOptions opts_{};
    Mode mode_ = Mode::Initial;
    std::string pending_;
    std::string tool_raw_;
    std::string reasoning_text_;
    std::string content_text_;
    std::vector<ToolCallDelta> tool_calls_;
    std::int64_t reasoning_tokens_ = 0;
    bool reasoning_closed_ = false;
    bool budget_exhausted_ = false;
    int next_tool_index_ = 0;
    bool tool_sequence_ = false; // whitespace between tool calls is dropped
    bool drop_leading_continuations_ = false; // after dropping a partial UTF-8 tail
};

// Streaming translator for gemma4 native output:
//   `<|channel>thought...<channel|>`      -> delta.reasoning_content
//   `<|tool_call>call:name{...}<tool_call|>` -> delta.tool_calls
//   everything else                        -> delta.content
// Tool-call arguments use the Gemma DSL from the chat template:
// strings are `<|"|>...<|"|>`-delimited, numbers/booleans/null are bare,
// and objects/arrays nest with bare (or delimited) keys. Malformed or
// truncated tool calls fall back to raw delta.content. reasoning_budget
// semantics mirror Qwen35StreamParser.
class Gemma4StreamParser {
public:
    explicit Gemma4StreamParser(StreamParserOptions opts = {});

    ParsedDelta push(std::string_view piece);
    ParsedDelta push_token(std::string_view piece);
    ParsedDelta force_close_reasoning();
    ParsedDelta flush();

    bool in_reasoning() const;
    bool reasoning_closed() const { return reasoning_closed_; }
    bool budget_exhausted() const { return budget_exhausted_; }
    std::int64_t reasoning_tokens() const { return reasoning_tokens_; }
    const std::string& reasoning_text() const { return reasoning_text_; }
    const std::string& content_text() const { return content_text_; }
    const std::vector<ToolCallDelta>& tool_calls() const { return tool_calls_; }
    std::string finish_reason(bool hit_length) const;

    static constexpr std::string_view kChannelOpen = "<|channel>";
    static constexpr std::string_view kChannelClose = "<channel|>";
    static constexpr std::string_view kThoughtName = "thought";
    static constexpr std::string_view kToolCallOpen = "<|tool_call>";
    static constexpr std::string_view kToolCallClose = "<tool_call|>";
    static constexpr std::string_view kStrDelim = "<|\"|>";

private:
    enum class Mode { Initial, ChannelName, Reasoning, Content, ToolCall };

    ParsedDelta process(bool final);
    ParsedDelta clean_close_reasoning();
    static std::size_t incomplete_utf8_tail_len(std::string_view s);
    void emit_reasoning(ParsedDelta& delta, std::string_view text);
    void emit_content(ParsedDelta& delta, std::string_view text);

    StreamParserOptions opts_{};
    Mode mode_ = Mode::Initial;
    std::string pending_;
    std::string tool_raw_;
    std::string reasoning_text_;
    std::string content_text_;
    std::vector<ToolCallDelta> tool_calls_;
    std::int64_t reasoning_tokens_ = 0;
    bool reasoning_closed_ = false;
    bool budget_exhausted_ = false;
    bool strip_leading_newline_ = false; // consume one '\n' after "thought"
    int next_tool_index_ = 0;
    bool tool_sequence_ = false;
    bool drop_leading_continuations_ = false;
};

} // namespace m1infer::server
