#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/server/stream_parser.hpp>

#include <string>

namespace {

using namespace m1infer::server;

std::string join_reasoning(StreamParser& p, const std::string& text) {
    std::string reasoning;
    for (char c : text) {
        auto d = p.push(std::string(1, c));
        reasoning += d.reasoning_content;
    }
    auto tail = p.flush();
    reasoning += tail.reasoning_content;
    return reasoning;
}

} // namespace

TEST_CASE("Gemma4StreamParser thought channel to reasoning_content") {
    StreamParser p(gemma4_stream_grammar());
    const std::string text = "<|channel>thought\nI think therefore I am\n<channel|>Hello!";
    const std::string reasoning = join_reasoning(p, text);
    CHECK(p.reasoning_text() == "I think therefore I am\n");
    CHECK(reasoning == "I think therefore I am\n");
    CHECK(p.content_text() == "Hello!");
    CHECK(p.reasoning_closed());
    CHECK(p.tool_calls().empty());
    CHECK(p.finish_reason(false) == "stop");
}

TEST_CASE("Gemma4StreamParser plain content passes through") {
    StreamParser p(gemma4_stream_grammar());
    auto d = p.push("Just an answer");
    auto tail = p.flush();
    CHECK(p.content_text() == "Just an answer");
    CHECK(p.reasoning_text().empty());
}

TEST_CASE("Gemma4StreamParser tool call to delta.tool_calls") {
    StreamParser p(gemma4_stream_grammar());
    const std::string text =
        "<|channel>thought\nneed weather\n<channel|>"
        "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>,units:<|\"|>celsius<|\"|>}<tool_call|>";
    for (char c : text) {
        p.push(std::string(1, c));
    }
    p.flush();
    INFO("content41=[" << p.content_text() << "] reasoning=[" << p.reasoning_text() << "]");
    REQUIRE(p.tool_calls().size() == 1);
    CHECK(p.tool_calls()[0].name == "get_weather");
    CHECK(p.tool_calls()[0].arguments.find("\"Paris\"") != std::string::npos);
    CHECK(p.tool_calls()[0].arguments.find("\"celsius\"") != std::string::npos);
    CHECK(p.finish_reason(false) == "tool_calls");
    CHECK(p.content_text().empty());
}

TEST_CASE("Gemma4StreamParser nested and typed tool arguments") {
    StreamParser p(gemma4_stream_grammar());
    p.push("<|tool_call>call:search{query:<|\"|>a b<|\"|>,limit:3,ratio:1.5,"
           "flag:true,missing:null,opts:{deep:false},tags:[<|\"|>x<|\"|>,2]}<tool_call|>");
    p.flush();
    REQUIRE(p.tool_calls().size() == 1);
    const std::string& args = p.tool_calls()[0].arguments;
    CHECK(args.find("\"limit\":3") != std::string::npos);
    CHECK(args.find("\"ratio\":1.5") != std::string::npos);
    CHECK(args.find("\"flag\":true") != std::string::npos);
    CHECK(args.find("\"missing\":null") != std::string::npos);
    CHECK(args.find("\"deep\":false") != std::string::npos);
    CHECK(args.find("\"tags\":[\"x\",2]") != std::string::npos);
}

TEST_CASE("Gemma4StreamParser malformed tool call falls back to raw content") {
    StreamParser p(gemma4_stream_grammar());
    const std::string text = "hi<|tool_call>call:broken{unclosed<tool_call|>";
    p.push(text);
    p.flush();
    CHECK(p.tool_calls().empty());
    CHECK(p.content_text() == text);
}

TEST_CASE("Gemma4StreamParser truncated tool call flushes as content") {
    StreamParser p(gemma4_stream_grammar());
    p.push("<|tool_call>call:never_finishes{x:1}");
    auto tail = p.flush();
    CHECK(p.tool_calls().empty());
    CHECK(p.content_text() == "<|tool_call>call:never_finishes{x:1}");
    (void)tail;
}

TEST_CASE("Gemma4StreamParser reasoning_budget force-closes mid-thought") {
    StreamParserOptions opts;
    opts.reasoning_budget = 2;
    StreamParser p(gemma4_stream_grammar(), opts);
    p.push_token("<|channel>thought\n");
    p.push_token("thinking ");
    p.push_token("more thoughts");
    CHECK(p.budget_exhausted());
    CHECK(p.reasoning_closed());
    CHECK(p.reasoning_text() == "thinking more thoughts");
    auto d = p.push_token("visible answer");
    CHECK(d.content == "visible answer");
    CHECK(p.finish_reason(false) == "stop");
}

TEST_CASE("Gemma4StreamParser reasoning disabled suppresses thought") {
    StreamParserOptions opts;
    opts.reasoning_budget = 0;
    StreamParser p(gemma4_stream_grammar(), opts);
    p.push("<|channel>thought\nsecret\n<channel|>shown");
    p.flush();
    CHECK(p.reasoning_text().empty());
    CHECK(p.content_text() == "shown");
}

TEST_CASE("Gemma4StreamParser starts_in_reasoning for continuation prompts") {
    StreamParserOptions opts;
    opts.starts_in_reasoning = true;
    StreamParser p(gemma4_stream_grammar(), opts);
    p.push("inner thought<channel|>outer");
    p.flush();
    CHECK(p.reasoning_text() == "inner thought");
    CHECK(p.content_text() == "outer");
}

TEST_CASE("Gemma4StreamParser reasoning_budget truncation mid-UTF-8 drops partial sequence cleanly") {
    StreamParserOptions opts;
    opts.reasoning_budget = 1;
    opts.starts_in_reasoning = true;
    StreamParser p(gemma4_stream_grammar(), opts);
    const std::string e_acute = "\xC3\xA9"; // é
    auto d0 = p.push_token("caf" + e_acute.substr(0, 1));
    CHECK(d0.reasoning_just_closed);
    CHECK(p.budget_exhausted());
    CHECK(p.reasoning_text() == "caf");
    p.push_token(e_acute.substr(1) + " rest");
    p.push_token("after");
    p.flush();
    CHECK(p.reasoning_text().find("\xC3") == std::string::npos);
    CHECK(p.content_text() == " restafter");
}

TEST_CASE("Gemma4StreamParser reasoning_budget truncation mid-tag/XML fragment then tool call") {
    StreamParserOptions opts;
    opts.reasoning_budget = 2;
    opts.starts_in_reasoning = true;
    StreamParser p(gemma4_stream_grammar(), opts);
    auto d0 = p.push_token("plan:\n```xml\n<tool_ca");
    CHECK(d0.reasoning_content.find("<tool_ca") == std::string::npos);
    auto d1 = p.push_token("ll> still thinking");
    CHECK(d1.reasoning_just_closed);
    CHECK(p.budget_exhausted());
    p.push_token("<|tool_call>call:go{x:true}<tool_call|>");
    p.flush();
    REQUIRE(p.tool_calls().size() == 1);
    CHECK(p.tool_calls()[0].name == "go");
    CHECK(p.tool_calls()[0].arguments == R"({"x":true})");
    CHECK(p.finish_reason(false) == "tool_calls");
    CHECK(p.content_text().find("<tool_ca") == std::string::npos);
}
