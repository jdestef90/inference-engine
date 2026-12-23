#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::server {

// One OpenAI-shaped tool call translated from a native family tool block:
// qwen35/qwen35moe XML `<tool_call><function=...>` or gemma4
// `<|tool_call>call:name{...}<tool_call|>`.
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
    // forced close (see StreamParser).
    std::int64_t reasoning_budget = -1;
    bool parse_tool_calls = true;
    // True when the rendered prompt already ends inside a think block
    // (enable_thinking), so generated text starts as reasoning without a
    // leading reasoning-open tag.
    bool starts_in_reasoning = false;
};

// Family grammar policy: the bounded differences behind StreamParser -- tag
// vocabulary and tool-call grammar. The mode machine, pending buffer, UTF-8
// holding, reasoning budget, and flush fallbacks are shared by the one parser
// implementation; a family supplies only what its native format changes.
class StreamGrammar {
public:
    virtual ~StreamGrammar() = default;

    // Reasoning tags: qwen35 ` thinking`/`</think>`, gemma4
    // `<|channel>`/`<channel|>`.
    virtual std::string_view reasoning_open() const = 0;
    virtual std::string_view reasoning_close() const = 0;
    // Tool-call tags: qwen35 `<tool_call>`/`</tool_call>`, gemma4
    // `<|tool_call>`/`<tool_call|>`.
    virtual std::string_view tool_open() const = 0;
    virtual std::string_view tool_close() const = 0;

    // Optional channel name between reasoning_open and the reasoning body
    // (gemma4: "thought"). Empty means the body starts immediately.
    virtual std::string_view reasoning_name() const { return {}; }
    // Content can re-enter reasoning through another reasoning_open tag
    // (gemma4 channel blocks) instead of only through tool calls.
    virtual bool reasoning_reopens_from_content() const { return false; }
    // One newline directly after reasoning_name is chat-template filler.
    virtual bool strip_newline_after_reasoning_name() const { return false; }
    // Whether a tool-call terminator split across pieces is found by scanning
    // the accumulated raw block (gemma4) or only the newest piece (qwen35,
    // whose historical behavior this preserves).
    virtual bool scans_accumulated_tool_call() const { return false; }

    // Translate one complete raw tool-call block into an OpenAI-shaped
    // delta. nullopt means malformed/truncated: the caller falls back to raw
    // content so output is never swallowed.
    virtual std::optional<ToolCallDelta> parse_tool_call(std::string_view raw,
                                                          int index) const = 0;
};

// The locked v1 family grammars (ADR-0007).
const StreamGrammar& qwen35_stream_grammar();
const StreamGrammar& gemma4_stream_grammar();
// Qwen3-Next: ChatML/think markers like qwen35, but its chat template wraps a
// JSON object (`{"name": ..., "arguments": ...}`) in <tool_call> tags.
const StreamGrammar& qwen3next_stream_grammar();

// Streaming translator for native family output:
//   reasoning block -> delta.reasoning_content
//   tool-call block -> delta.tool_calls (finish via caller)
//   everything else -> delta.content
//
// push() accepts arbitrary byte chunks (tags and multi-byte UTF-8 sequences
// may split across chunks; partial suffixes are held until disambiguated).
// push_token() additionally counts the piece as one generated token toward
// reasoning_budget: when the budget is spent while still reasoning, the held
// suffix (partial UTF-8 sequence or partial tag/XML/code-fence fragment) is
// discarded rather than emitted, reasoning is cleanly closed (the family
// closing tag is injected conceptually), and later pieces are parsed as
// content or tool calls. flush() finalizes: an incomplete tool call is
// emitted verbatim as raw content so output is never swallowed.
class StreamParser {
public:
    // `grammar` must outlive the parser; the family accessors above return
    // static instances.
    explicit StreamParser(const StreamGrammar& grammar, StreamParserOptions opts = {});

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

private:
    enum class Mode { Initial, ReasoningName, Reasoning, Content, ToolCall };

    ParsedDelta process();
    ParsedDelta clean_close_reasoning();
    Mode enter_reasoning();
    static std::size_t incomplete_utf8_tail_len(std::string_view s);
    static std::size_t partial_tag_suffix_len(std::string_view s, std::string_view tag);
    static std::size_t safe_prefix_len(std::string_view s,
                                      std::initializer_list<std::string_view> held_tags,
                                      bool hold_angle_fragment);
    void emit_reasoning(ParsedDelta& delta, std::string_view text);
    void emit_content(ParsedDelta& delta, std::string_view text);

    StreamParserOptions opts_{};
    const StreamGrammar& grammar_;
    Mode mode_ = Mode::Initial;
    std::string pending_;
    std::string tool_raw_;
    std::string reasoning_text_;
    std::string content_text_;
    std::vector<ToolCallDelta> tool_calls_;
    std::int64_t reasoning_tokens_ = 0;
    bool reasoning_closed_ = false;
    bool budget_exhausted_ = false;
    bool strip_leading_newline_ = false; // consume one '\n' after the channel name
    int next_tool_index_ = 0;
    bool tool_sequence_ = false; // whitespace between tool calls is dropped
    bool drop_leading_continuations_ = false; // after dropping a partial UTF-8 tail
};

} // namespace m1infer::server
