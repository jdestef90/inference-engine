#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/dflash2_speculator.hpp>
#include <m1infer/core/prefix_state.hpp>
#include <m1infer/server/chat_template.hpp>
#include <m1infer/server/json_support.hpp>
#include <m1infer/server/model_registry.hpp>
#include <m1infer/server/server.hpp>
#include <m1infer/server/stream_parser.hpp>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <thread>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <arpa/inet.h>
#include <netinet/in.h>

namespace {

using namespace m1infer::server;
using m1infer::core::MemoryPressureLevel;

std::string tool_block(const std::string& name, const std::string& params) {
    return "<tool_call>\n<function=" + name + ">\n" + params + "</function>\n</tool_call>";
}

TEST_CASE("stream parser: reasoning and content across arbitrary chunk splits") {
    StreamParser p(qwen35_stream_grammar());
    const std::string full = "<think>hel<lo wor</think>ld</think>Answer <tool_call>not closed</think> tail";
    // Simpler canonical stream, fed one byte at a time (splits every tag).
    const std::string stream = "<think>thinking here</think>Hello, world!";
    (void)full;
    for (char c : stream) {
        p.push(std::string(1, c));
    }
    auto tail = p.flush();
    (void)tail;
    CHECK(p.reasoning_text() == "thinking here");
    CHECK(p.content_text() == "Hello, world!");
    CHECK(p.tool_calls().empty());
    CHECK(p.finish_reason(false) == "stop");
}

TEST_CASE("stream parser: starts_in_reasoning without leading tag") {
    StreamParserOptions opts;
    opts.starts_in_reasoning = true;
    StreamParser p(qwen35_stream_grammar(), opts);
    p.push("deep thought</thi");
    p.push("nk>final");
    p.flush();
    CHECK(p.reasoning_text() == "deep thought");
    CHECK(p.content_text() == "final");
}

TEST_CASE("stream parser: single and parallel tool calls") {
    StreamParser p(qwen35_stream_grammar());
    p.push("<think>use tools</think>Calling now.");
    p.push(tool_block("read_file", "<parameter=path>/tmp/a.txt</parameter>\n"));
    p.push("\n");
    p.push(tool_block("run_shell",
                      "<parameter=command>ls -la</parameter>\n<parameter=timeout>42</parameter>\n"));
    p.push(tool_block("noop", ""));
    p.flush();
    REQUIRE(p.tool_calls().size() == 3);
    CHECK(p.tool_calls()[0].name == "read_file");
    CHECK(p.tool_calls()[0].arguments == R"({"path":"/tmp/a.txt"})");
    CHECK(p.tool_calls()[0].index == 0);
    CHECK(p.tool_calls()[1].name == "run_shell");
    CHECK(p.tool_calls()[1].arguments == R"({"command":"ls -la","timeout":42})");
    CHECK(p.tool_calls()[1].index == 1);
    CHECK(p.tool_calls()[2].name == "noop");
    CHECK(p.tool_calls()[2].arguments == "{}");
    CHECK(p.content_text() == "Calling now.");
    CHECK(p.finish_reason(false) == "tool_calls");
}

TEST_CASE("stream parser: qwen35 XML boolean parameter coercion (#312)") {
    StreamParser p(qwen35_stream_grammar());
    p.push(tool_block("run_tests",
                      "<parameter=target>all</parameter>\n"
                      "<parameter=verbose>True</parameter>\n"
                      "<parameter=stat_only>False</parameter>\n"
                      "<parameter=case_sensitive>TRUE</parameter>\n"
                      "<parameter=decode_only>FALSE</parameter>\n"
                      "<parameter=read_only>true</parameter>\n"
                      "<parameter=dry_run>false</parameter>\n"));
    p.flush();
    REQUIRE(p.tool_calls().size() == 1);
    CHECK(p.tool_calls()[0].arguments ==
          R"({"target":"all","verbose":true,"stat_only":false,"case_sensitive":true,"decode_only":false,"read_only":true,"dry_run":false})");
}

TEST_CASE("stream parser: truncated tool call at flush falls back to raw content") {
    StreamParser p(qwen35_stream_grammar());
    p.push("text ");
    p.push("<tool_call>\n<function=read");
    auto d = p.flush();
    CHECK(p.tool_calls().empty());
    CHECK(p.content_text() == "text <tool_call>\n<function=read");
    CHECK(d.content.find("<tool_call>") != std::string::npos);
}

TEST_CASE("stream parser: malformed tool call XML falls back to raw content") {
    StreamParser p(qwen35_stream_grammar());
    const std::string bad = "<tool_call><function=broken><parameter=x>1</function></tool_call>";
    p.push(bad);
    p.flush();
    CHECK(p.tool_calls().empty());
    CHECK(p.content_text() == bad);
}

TEST_CASE("stream parser: reasoning_budget 0 suppresses thinking") {
    StreamParserOptions opts;
    opts.reasoning_budget = 0;
    StreamParser p(qwen35_stream_grammar(), opts);
    p.push("<think>secret thoughts</think>visible");
    p.flush();
    CHECK(p.reasoning_text().empty());
    CHECK(p.content_text() == "visible");
}

TEST_CASE("stream parser: reasoning_budget >0 truncation mid-word then parallel tool calls") {
    StreamParserOptions opts;
    opts.reasoning_budget = 2;
    opts.starts_in_reasoning = true;
    StreamParser p(qwen35_stream_grammar(), opts);
    auto d0 = p.push_token("partial wor");
    auto d1 = p.push_token("d is cut");
    CHECK(d0.reasoning_content == "partial wor");
    CHECK(d1.reasoning_just_closed);
    CHECK(p.budget_exhausted());
    CHECK(!p.in_reasoning());
    // Remaining generation is tool calls, immediately after the budget close.
    p.push_token(tool_block("first", "<parameter=a>1</parameter>"));
    p.push_token(tool_block("second", "<parameter=b>2</parameter>"));
    p.push_token(tool_block("third", "<parameter=c>3</parameter>"));
    p.flush();
    REQUIRE(p.tool_calls().size() == 3);
    CHECK(p.tool_calls()[0].name == "first");
    CHECK(p.tool_calls()[2].name == "third");
    CHECK(p.finish_reason(false) == "tool_calls");
}

TEST_CASE("stream parser: reasoning_budget truncation mid-UTF-8 drops partial sequence cleanly") {
    StreamParserOptions opts;
    opts.reasoning_budget = 1;
    opts.starts_in_reasoning = true;
    StreamParser p(qwen35_stream_grammar(), opts);
    const std::string e_acute = "\xC3\xA9"; // é
    auto d0 = p.push_token("caf" + e_acute.substr(0, 1)); // token 1 ends mid-UTF-8, spends budget
    CHECK(d0.reasoning_just_closed);
    CHECK(p.reasoning_text() == "caf");
    // The continuation byte completing the dropped sequence is discarded,
    // not emitted as invalid UTF-8 content.
    p.push_token(e_acute.substr(1) + " rest");
    p.push_token("after");
    p.flush();
    CHECK(p.reasoning_text().find("\xC3") == std::string::npos);
    CHECK(p.content_text() == " restafter");
}

TEST_CASE("stream parser: reasoning_budget truncation mid-code-fence/XML fragment") {
    StreamParserOptions opts;
    opts.reasoning_budget = 2;
    opts.starts_in_reasoning = true;
    StreamParser p(qwen35_stream_grammar(), opts);
    p.push_token("plan:\n```xml\n<tool_ca");
    auto d1 = p.push_token("ll> still thinking");
    CHECK(d1.reasoning_just_closed);
    p.push_token(tool_block("go", "<parameter=x>true</parameter>"));
    p.push_token(tool_block("stop_now", ""));
    p.flush();
    REQUIRE(p.tool_calls().size() == 2);
    CHECK(p.tool_calls()[0].name == "go");
    CHECK(p.tool_calls()[0].arguments == R"({"x":true})");
    CHECK(p.finish_reason(false) == "tool_calls");
    // The held "<tool_ca" fragment never leaks into content.
    CHECK(p.content_text().find("<tool_ca") == std::string::npos);
}

TEST_CASE("stream parser: force_close_reasoning transitions to content") {
    StreamParserOptions opts;
    opts.starts_in_reasoning = true;
    StreamParser p(qwen35_stream_grammar(), opts);
    p.push("thinking <par");
    auto d = p.force_close_reasoning();
    CHECK(d.reasoning_just_closed);
    p.push("answer");
    p.flush();
    CHECK(p.content_text() == "answer");
}

TEST_CASE("models.json: wrapper, bare map, aliases, and --model shorthand") {
    auto reg = ModelRegistry::from_json(R"({
      "models": {
        "Qwen3.5-4B": {"path": "/models/qwen35-4b.gguf", "temperature": 0.7, "reasoning_budget": 128, "idle_evict_sec": 60},
        "Qwen-alias": {"path": "/models/qwen35-4b.gguf"}
      }
    })");
    REQUIRE(reg.models().size() == 2);
    const auto* qwen = reg.find("Qwen3.5-4B");
    REQUIRE(qwen != nullptr);
    CHECK(qwen->defaults.temperature.value() == 0.7f);
    CHECK(qwen->defaults.reasoning_budget.value() == 128);
    CHECK(qwen->idle_evict_sec == 60);
    const auto* alias = reg.find("Qwen-alias");
    REQUIRE(alias != nullptr);
    CHECK(ModelRegistry::same_weights(*qwen, *alias)); // 0 ms alias switch
    CHECK(reg.find("nope") == nullptr);

    auto bare = ModelRegistry::from_json(R"({"m1": {"path": "/tmp/m1.gguf"}})");
    REQUIRE(bare.find("m1") != nullptr);

    auto arr = ModelRegistry::from_json(R"([{"id": "m2", "path": "/tmp/m2.m1pack"}])");
    REQUIRE(arr.find("m2") != nullptr);
    CHECK(arr.find("m2")->path.extension() == ".m1pack");

    auto shorthand = ModelRegistry::from_json("{}");
    shorthand.add_model_shorthand("/models/Qwen3.5-4B-UD-Q4_K_XL.gguf");
    CHECK(shorthand.find("Qwen3.5-4B-UD-Q4_K_XL") != nullptr);

    bool threw = false;
    try {
        (void)ModelRegistry::from_json(R"({"bad": {"temperature": 1.0}})");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw); // entry without a path is malformed

    auto with_spec = ModelRegistry::from_json(R"({
      "models": {
        "gemma4-26b": {
          "path": "/models/gemma-4-26B-A4B.m1pack",
          "draft_model": "/models/gemma4-assistant.gguf",
          "spec_k": 3
        },
        "gemma4-default-k": {
          "path": "/models/gemma-4-26B-A4B.m1pack"
        }
      }
    })");
    const auto* g26 = with_spec.find("gemma4-26b");
    REQUIRE(g26 != nullptr);
    CHECK(g26->draft_model == "/models/gemma4-assistant.gguf");
    REQUIRE(g26->spec_k.has_value());
    CHECK(*g26->spec_k == 3u);
    const auto* gd = with_spec.find("gemma4-default-k");
    REQUIRE(gd != nullptr);
    CHECK_FALSE(gd->spec_k.has_value());

    bool bad_spec_k = false;
    try {
        (void)ModelRegistry::from_json(R"({"m": {"path": "/tmp/m.gguf", "spec_k": 0}})");
    } catch (const std::exception&) {
        bad_spec_k = true;
    }
    CHECK(bad_spec_k);
}

TEST_CASE("sampling precedence: request > models.json > engine default") {
    SamplingSettings alias;
    alias.temperature = 0.7f;
    alias.top_p = 0.9f;
    alias.reasoning_budget = 64;

    SamplingSettings empty_request;
    auto resolved = resolve_sampling(empty_request, alias);
    CHECK(resolved.temperature == 0.7f);       // alias beats engine default
    CHECK(resolved.top_p == 0.9f);
    CHECK(resolved.reasoning_budget == 64);
    CHECK(resolved.top_k == 256);              // engine default

    SamplingSettings request;
    request.temperature = 0.0f; // explicit greedy must win, not be "unset"
    request.reasoning_budget = 0;
    auto overridden = resolve_sampling(request, alias);
    CHECK(overridden.temperature == 0.0f);
    CHECK(overridden.reasoning_budget == 0);
    CHECK(overridden.top_p == 0.9f); // untouched field still from alias

    auto defaults = resolve_sampling(SamplingSettings{}, SamplingSettings{});
    CHECK(defaults.temperature == 0.0f);
    CHECK(defaults.reasoning_budget == -1);
}

TEST_CASE("chat template: minja renders tools and multi-turn tool_calls/tool messages") {
    const std::string tmpl = R"(
{%- if tools %}
<tools>{% for t in tools %}{{ t.function.name }};{% endfor %}</tools>
{%- endif %}
{%- for m in messages %}
<|{{ m.role }}|>{{ m.content }}
{%- if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call><function={{ tc.function.name }}>{% for k in tc.function.arguments %}<parameter={{ k }}>{{ tc.function.arguments[k] }}</parameter>{% endfor %}</function></tool_call>{% endfor %}
{%- endif %}
{%- if m.role == 'tool' %}<tool_response>{{ m.content }}</tool_response>{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|assistant|>{% endif %}
{%- if enable_thinking is defined and enable_thinking is true %}<think>{% endif %}
)";
    const std::string messages = R"([
      {"role":"system","content":"Be terse."},
      {"role":"user","content":"Read /tmp/a.txt"},
      {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":{"path":"/tmp/a.txt"}}}]},
      {"role":"tool","tool_call_id":"call_1","content":"file contents here"},
      {"role":"user","content":"Summarize it"}
    ])";
    const std::string tools =
        R"([{"type":"function","function":{"name":"read_file","description":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])";
    const std::string out =
        render_chat_template(tmpl, messages, tools, /*add_generation_prompt=*/true, "{}");
    CHECK(out.find("<tools>read_file;</tools>") != std::string::npos);
    CHECK(out.find("Be terse.") != std::string::npos);
    CHECK(out.find("<function=read_file>") != std::string::npos);
    CHECK(out.find("<parameter=path>/tmp/a.txt</parameter>") != std::string::npos);
    CHECK(out.find("<tool_response>file contents here</tool_response>") != std::string::npos);
    CHECK(out.find("<|assistant|>") != std::string::npos);
    CHECK(out.find("<think>") == std::string::npos); // thinking off by default here

    const std::string thinking = render_chat_template(
        tmpl, messages, tools, true, R"({"enable_thinking": true})");
    CHECK(thinking.find("<think>") != std::string::npos);

    const std::string fb = render_chat_template_or_fallback("", messages, tools, true, "{}");
    CHECK(fb.find("Summarize it") != std::string::npos);
    CHECK(fb.find("<|im_start|>assistant") != std::string::npos);
}

TEST_CASE("chat template: sort(attribute=...) orders items (Qwen4 template shape)") {
    // The Qwen4 GGUF template buffers tool messages and emits them with
    // `order.pending | sort(attribute='position')`; minja's builtins must
    // provide Jinja's sort filter for that render to succeed.
    const std::string tmpl = R"(
{%- set order = namespace(pending=[]) -%}
{%- for message in messages -%}
{%- set order.pending = order.pending + [{'position': message.position, 'message': message}] -%}
{%- endfor -%}
{%- for item in order.pending | sort(attribute='position') -%}[{{ item.message.content }}]{%- endfor -%}
)";
    const std::string messages = R"([
      {"role":"user","content":"second","position":1},
      {"role":"user","content":"first","position":0}
    ])";
    const std::string out = render_chat_template(tmpl, messages, "", false, "{}");
    CHECK(out.find("[first][second]") != std::string::npos);
    CHECK(out.find("[second][first]") == std::string::npos);
}

TEST_CASE("chat template: sort honors case_sensitive (Jinja default is insensitive)") {
    // Jinja's sort filter defaults to case_sensitive=false; the flag must
    // actually change string ordering rather than being accepted and dropped.
    const std::string tmpl = R"(
{%- set items = ['b', 'A', 'a', 'B'] -%}
default={{ items | sort | join(',') }}
sensitive={{ items | sort(case_sensitive=true) | join(',') }}
)";
    const std::string out = render_chat_template(tmpl, "[]", "", false, "{}");
    // Case-insensitive and stable: A,a then b,B.
    CHECK(out.find("default=A,a,b,B") != std::string::npos);
    // Case-sensitive compares raw strings: uppercase before lowercase.
    CHECK(out.find("sensitive=A,B,a,b") != std::string::npos);
}

TEST_CASE("chat template: repeated and interleaved renders stay consistent") {
    // The parsed template is cached per template source; interleaving two
    // sources must never let one template's parse leak into the other, and
    // repeated renders of the same source must be stable.
    const std::string tmpl_a = "{% for m in messages %}A[{{ m.role }}]{{ m.content }}\n{% endfor %}";
    const std::string tmpl_b = "{% for m in messages %}B<{{ m.role }}>{{ m.content }}{% endfor %}";
    const std::string messages = R"([{"role":"system","content":"s"},{"role":"user","content":"u"}])";
    const std::string a0 = render_chat_template(tmpl_a, messages, "", true, "{}");
    const std::string b0 = render_chat_template(tmpl_b, messages, "", true, "{}");
    CHECK(a0.find("A[system]s") != std::string::npos);
    CHECK(b0.find("B<system>s") != std::string::npos);
    CHECK(a0 != b0);
    for (int i = 0; i < 5; ++i) {
        CHECK(render_chat_template(tmpl_a, messages, "", true, "{}") == a0);
        CHECK(render_chat_template(tmpl_b, messages, "", true, "{}") == b0);
    }
}

TEST_CASE("request validation: harmless SDK fields are ignored") {
    auto r = parse_chat_request(R"({
      "model": "m", "store": true, "user": "u1", "metadata": {"k":"v"},
      "parallel_tool_calls": true, "n": 1,
      "messages": [{"role":"user","content":"hi"}]
    })");
    REQUIRE(r.ok);
    CHECK(r.request.model == "m");
    CHECK(r.request.messages_json.find("hi") != std::string::npos);

    auto typed = parse_chat_request(R"({
      "model":"m",
      "messages":[{"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}]
    })");
    REQUIRE(typed.ok);
    CHECK(typed.request.messages_json.find("hello world") != std::string::npos);
}

TEST_CASE("request validation: unsupported capabilities fail fast with 400") {
    auto expect400 = [](const std::string& body, const std::string& code_part) {
        auto r = parse_chat_request(body);
        REQUIRE(!r.ok);
        CHECK(r.error.status == 400);
        CHECK(r.error.code.find(code_part) != std::string::npos);
        CHECK(r.error.to_json().find("\"error\"") != std::string::npos);
    };
    expect400(R"({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
              "unsupported");
    expect400(R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"x"}}]}]})",
              "unsupported");
    expect400(R"({"model":"m","n":2,"messages":[{"role":"user","content":"hi"}]})", "n");
    expect400(R"({"model":"m","logprobs":true,"messages":[{"role":"user","content":"hi"}]})",
              "logprobs");
    expect400(R"({"model":"m","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{}}},"messages":[{"role":"user","content":"hi"}]})",
              "json_schema");
    expect400(R"({"model":"m","tool_choice":{"type":"function","function":{"name":"f"}},"messages":[{"role":"user","content":"hi"}]})",
              "tool_choice");
    expect400(R"({"model":"m","tool_choice":"required","messages":[{"role":"user","content":"hi"}]})",
              "tool_choice");
    expect400(R"({"model":"m","messages":[{"role":"user","content":[{"type":"image_url"}]}]})",
              "unsupported");

    auto bad_json = parse_chat_request("{not json");
    REQUIRE(!bad_json.ok);
    CHECK(bad_json.error.status == 400);

    auto no_messages = parse_chat_request(R"({"model":"m"})");
    REQUIRE(!no_messages.ok);
    CHECK(no_messages.error.status == 400);

    auto none_choice = parse_chat_request(
        R"({"model":"m","tool_choice":"none","messages":[{"role":"user","content":"hi"}]})");
    REQUIRE(none_choice.ok);
    CHECK(!none_choice.request.parse_tool_calls);
}

TEST_CASE("request validation: completions prompt forms and sampling extraction") {
    auto r = parse_completion_request(
        R"({"model":"m","prompt":"once upon","max_tokens":17,"temperature":0.5,"top_p":0.8,"seed":7})");
    REQUIRE(r.ok);
    CHECK(r.request.prompt_text == "once upon");
    REQUIRE(r.request.max_tokens.has_value());
    CHECK(r.request.max_tokens.value() == 17);
    CHECK(r.request.sampling.temperature.value() == 0.5f);
    CHECK(r.request.seed == 7);

    auto arr = parse_completion_request(R"({"model":"m","prompt":["a","b"]})");
    REQUIRE(arr.ok);
    CHECK(arr.request.prompt_text == "ab");
}

TEST_CASE("error envelope: context_length_exceeded carries token fields") {
    ApiError e;
    e.status = 400;
    e.code = "context_length_exceeded";
    e.message = "prompt too long";
    e.prompt_tokens = 999;
    e.max_context_tokens = 128;
    const std::string j = e.to_json();
    CHECK(j.find(R"("code":"context_length_exceeded")") != std::string::npos);
    CHECK(j.find(R"("prompt_tokens":999)") != std::string::npos);
    CHECK(j.find(R"("max_context_tokens":128)") != std::string::npos);
}


// Word->id tokenization for queue tests: equal words share ids, distinct
// words differ, mirroring the engine tokenize_prompt seam.
std::vector<std::int32_t> tok_ids(std::string_view text) {
    static std::unordered_map<std::string, std::int32_t> ids;
    static std::int32_t next_id = 1;
    std::vector<std::int32_t> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t')) ++i;
        const std::size_t begin = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\n' && text[i] != '\t') ++i;
        if (begin < i) {
            const std::string word(text.substr(begin, i - begin));
            auto [it, inserted] = ids.try_emplace(word, next_id);
            if (inserted) ++next_id;
            out.push_back(it->second);
        }
    }
    return out;
}

TEST_CASE("prefix-affinity queue: longest token prefix wins, starvation aging bounds skips") {
    using Queue = PrefixAffinityQueue;
    // Waiting: [other, matches-last-long] ; last completed prefers index 1.
    CHECK(Queue::select_next_index({tok_ids("unrelated prompt"), tok_ids("shared prefix REST")},
                                   {0, 0}, tok_ids("shared prefix BASE")) == 1);
    // A waiter skipped twice wins next even against a better prefix match.
    CHECK(Queue::select_next_index({tok_ids("shared prefix NEW"), tok_ids("old waiter")},
                                   {0, 2}, tok_ids("shared prefix BASE")) == 1);
    // FIFO tie-break.
    CHECK(Queue::select_next_index({tok_ids("aaa"), tok_ids("aab")}, {0, 0}, tok_ids("zzz")) == 0);
    CHECK(Queue::select_next_index({tok_ids("only")}, {0}, {}) == 0);
}

TEST_CASE("prefix-affinity queue: token-level LCP, not rendered-string LCP (finding #7)") {
    using Queue = PrefixAffinityQueue;
    // String LCP would pick index 0 ("sharedpre..." shares a long char run
    // inside its first token-ish word), but token LCP is 1 vs 2: index 1
    // extends the last completed token sequence further.
    const auto last = tok_ids("alpha beta gamma");
    const std::vector<std::vector<std::int32_t>> waiting = {
        tok_ids("alphaX"),               // 0 shared tokens (word differs)
        tok_ids("alpha beta delta"),     // 2 shared tokens
    };
    CHECK(Queue::select_next_index(waiting, {0, 0}, last) == 1);
}

TEST_CASE("prefix-affinity queue: empty tokenization falls back explicitly to FIFO") {
    using Queue = PrefixAffinityQueue;
    // No last-completed tokens (tokenizer unavailable): FIFO, index 0 --
    // even though a string match would have picked index 1.
    CHECK(Queue::select_next_index({tok_ids("unrelated"), tok_ids("aa bb cc")}, {0, 0}, {}) == 0);
    // Candidates with empty tokens score 0 and lose to a real token match.
    CHECK(Queue::select_next_index({{}, tok_ids("aa bb")}, {0, 0}, tok_ids("aa bb cc")) == 1);
    // End-to-end queue fallback: enqueue without tokens -> FIFO order.
    Queue q;
    Queue::Ticket a, x, y;
    REQUIRE(q.try_enqueue({}, a));
    REQUIRE(q.wait_turn(a) == Queue::WaitResult::Chosen);
    REQUIRE(q.try_enqueue({}, x));
    REQUIRE(q.try_enqueue({}, y));
    q.finish(a, {});
    CHECK(q.wait_turn_for(y, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    CHECK(q.wait_turn_for(x, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    q.finish(x, {});
    CHECK(q.wait_turn(y) == Queue::WaitResult::Chosen);
    q.finish(y, {});
}

TEST_CASE("system-prefix boundary: tokenized system+tools prefix clamped to full-prompt tokens") {
    const std::string rendered =
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n";
    const std::vector<std::int32_t> full = {1, 2, 3, 4, 5, 6};
    // Prefix tokenization agrees on the first 4 tokens then diverges at the
    // boundary merge: usable checkpoint length is the common prefix (4).
    const std::vector<std::int32_t> prefix = {1, 2, 3, 4, 99};
    CHECK(system_prefix_token_len(rendered, "<|im_start|>system", "<|im_start|>user", full,
                                  prefix) == 4);
    // No system turn -> no boundary.
    CHECK(system_prefix_token_len("<|im_start|>user\nHi", "<|im_start|>system",
                                  "<|im_start|>user", full, prefix) == 0);
    // System after user (out of order) -> no boundary.
    CHECK(system_prefix_token_len("<|im_start|>user\nHi<|im_start|>system\nlate",
                                  "<|im_start|>system", "<|im_start|>user", full, prefix) == 0);
    CHECK(common_token_prefix_len(full, prefix) == 4);
}

TEST_CASE("Ticket #37: gemma4 system-prefix boundary uses <|turn>system and <|turn>user") {
    const std::string gemma4_rendered =
        "<|turn>system\nYou are helpful.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n";
    const std::vector<std::int32_t> full = {10, 11, 12, 13, 14, 15, 16};
    const std::vector<std::int32_t> prefix = {10, 11, 12, 13, 99};
    CHECK(system_tools_prefix_end(gemma4_rendered, "<|turn>system", "<|turn>user") ==
          gemma4_rendered.find("<|turn>user"));
    CHECK(system_prefix_token_len(gemma4_rendered, "<|turn>system", "<|turn>user", full,
                                  prefix) == 4);
    // Legacy <start_of_turn> markers must not match gemma4 rendered prompts.
    CHECK(system_tools_prefix_end(gemma4_rendered, "<start_of_turn>system",
                                  "<start_of_turn>user") == 0);
}

TEST_CASE("prefix-affinity queue: resident-tip extension jumps queue, starvation bound forces oldest waiter") {
    using Queue = PrefixAffinityQueue;
    auto claim = [&](Queue& q, const Queue::Ticket& t) {
        // The ticket must already be chosen; a bounded wait claims it.
        CHECK(q.wait_turn_for(t, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    };
    Queue q;
    Queue::Ticket a, u, e1, e2, e3;
    REQUIRE(q.try_enqueue(tok_ids("base prompt"), a));
    claim(q, a);
    // Unrelated waiter queues first, then a resident-tip extension.
    REQUIRE(q.try_enqueue(tok_ids("unrelated"), u));
    REQUIRE(q.try_enqueue(tok_ids("base prompt ext1"), e1));
    q.finish(a, tok_ids("base prompt"));
    // Extension runs ahead of the unrelated waiter (skip #1 for u).
    CHECK(q.wait_turn_for(u, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    claim(q, e1);
    REQUIRE(q.try_enqueue(tok_ids("base prompt ext2"), e2));
    REQUIRE(q.try_enqueue(tok_ids("base prompt ext3"), e3));
    q.finish(e1, tok_ids("base prompt ext1"));
    // Extension again wins over u (skip #2 for u); e2/e3 tie -> FIFO e2.
    CHECK(q.wait_turn_for(u, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    CHECK(q.wait_turn_for(e3, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    claim(q, e2);
    // u has now been skipped twice: starvation aging forces it next even
    // though e3 extends the resident tip better.
    q.finish(e2, tok_ids("base prompt ext2"));
    CHECK(q.wait_turn_for(e3, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    claim(q, u);
    q.finish(u, tok_ids("unrelated"));
    claim(q, e3);
    q.finish(e3, tok_ids("base prompt ext3"));
    CHECK(q.depth() == 0);
    CHECK(q.active_count() == 0);
}

TEST_CASE("prefix-affinity queue: FIFO tie-break and default depth 8 with 503-style rejection") {
    using Queue = PrefixAffinityQueue;
    Queue q; // default max depth 8
    Queue::Ticket a, x, y;
    REQUIRE(q.try_enqueue(tok_ids("first"), a));
    REQUIRE(q.wait_turn(a) == Queue::WaitResult::Chosen);
    REQUIRE(q.try_enqueue(tok_ids("aaa"), x));
    REQUIRE(q.try_enqueue(tok_ids("aab"), y));
    q.finish(a, tok_ids("zzz")); // neither extends "zzz": FIFO decides
    CHECK(q.wait_turn_for(y, std::chrono::milliseconds(10)) == Queue::WaitResult::Timeout);
    CHECK(q.wait_turn_for(x, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    q.finish(x, tok_ids("aaa"));
    CHECK(q.wait_turn(y) == Queue::WaitResult::Chosen);
    q.finish(y, tok_ids("aab"));

    Queue full;
    Queue::Ticket head;
    REQUIRE(full.try_enqueue(tok_ids("head"), head));
    REQUIRE(full.wait_turn(head) == Queue::WaitResult::Chosen);
    for (int i = 0; i < 8; ++i) {
        Queue::Ticket t;
        REQUIRE(full.try_enqueue(tok_ids("waiter " + std::to_string(i)), t));
    }
    CHECK(full.depth() == 8);
    Queue::Ticket ninth;
    CHECK_FALSE(full.try_enqueue(tok_ids("one too many"), ninth)); // caller returns 503 + Retry-After
    CHECK(full.depth() == 8);
}

TEST_CASE("prefix-affinity queue: disconnected waiter is dropped instantly, even when chosen") {
    using Queue = PrefixAffinityQueue;
    Queue q;
    Queue::Ticket a, d, n;
    REQUIRE(q.try_enqueue(tok_ids("base prompt"), a));
    REQUIRE(q.wait_turn(a) == Queue::WaitResult::Chosen);
    REQUIRE(q.try_enqueue(tok_ids("base prompt ext"), d)); // would be chosen next
    REQUIRE(q.try_enqueue(tok_ids("unrelated"), n));
    q.finish(a, tok_ids("base prompt")); // d is now the chosen ticket
    // Disconnect is reported before d ever claims its turn: it must be
    // dropped (not activated) and the next waiter promoted instead.
    CHECK(q.wait_turn_for(d, std::chrono::milliseconds(10), [] { return true; }) ==
          Queue::WaitResult::Aborted);
    CHECK(q.depth() == 1);
    CHECK(q.wait_turn(n) == Queue::WaitResult::Chosen);
    q.finish(n, tok_ids("unrelated"));
    CHECK(q.depth() == 0);
}

TEST_CASE("prefix-affinity queue: wait_turn_for returns Timeout while another turn is active") {
    PrefixAffinityQueue queue;
    PrefixAffinityQueue::Ticket active, waiter;
    REQUIRE(queue.try_enqueue(tok_ids("active prompt"), active));
    REQUIRE(queue.wait_turn(active) == PrefixAffinityQueue::WaitResult::Chosen);
    REQUIRE(queue.try_enqueue(tok_ids("waiting prompt"), waiter));

    // A bounded wait on a non-chosen ticket must time out (streaming handler
    // relies on Timeout to emit SSE keep-alives while queued), not block
    // until chosen. Run on a thread so a regression cannot hang the suite:
    // force-release it via the abort probe if it does not return in time.
    std::atomic<bool> abort_now{false};
    std::atomic<int> result{-1};
    std::thread t([&] {
        auto r = queue.wait_turn_for(waiter, std::chrono::milliseconds(20),
                                     [&] { return abort_now.load(); });
        result.store(static_cast<int>(r));
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (result.load() < 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const bool returned_promptly = result.load() >= 0;
    if (!returned_promptly) abort_now.store(true);
    t.join();
    CHECK(returned_promptly);
    if (returned_promptly) {
        CHECK(result.load() == static_cast<int>(PrefixAffinityQueue::WaitResult::Timeout));
        queue.finish(active, tok_ids("active prompt"));
        CHECK(queue.wait_turn(waiter) == PrefixAffinityQueue::WaitResult::Chosen);
        queue.finish(waiter, tok_ids("waiting prompt"));
    }
}

// ---------------------------------------------------------------------------
// HTTP integration tests with a fake generation engine
// ---------------------------------------------------------------------------

class FakeEngine final : public GenerationEngine {
public:
    std::vector<std::string> pieces;
    std::uint32_t context_tokens = 100000;
    std::uint32_t cached_tokens = 0;
    bool block_generate = false;
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
    std::atomic<int> token_delay_ms{0};
    std::atomic<int> aborted_count{0};
    std::mutex seen_mutex;
    std::vector<std::string> seen_prompts;
    std::vector<std::string> prompts_seen() {
        std::lock_guard<std::mutex> lock(seen_mutex);
        return seen_prompts;
    }
    std::size_t count_seen(std::string_view needle) {
        std::size_t n = 0;
        for (const auto& p : prompts_seen()) {
            if (p.find(needle) != std::string::npos) ++n;
        }
        return n;
    }
    std::atomic<int> flush_calls{0};
    std::atomic<long> last_flush_result{-1};
    std::uint32_t last_prompt_tokens = 0;
    bool loaded_flag = false; // boots unloaded unless preloaded / first turn loads
    std::atomic<int> load_calls{0};
    std::atomic<int> unload_calls{0};
    std::atomic<int> load_delay_ms{0};
    std::atomic<int> shed_calls{0};
    std::mutex chunk_mutex;
    std::vector<std::size_t> trim_steps;
    std::vector<std::uint32_t> chunk_values;
    std::uint32_t chunk_tokens = 2048;
    std::string loaded_id_str;
    std::string loaded_path_str;
    std::string arch_str;
    std::string chat_template_str;
    std::atomic<int> inject_close_calls{0};
    std::vector<std::string> post_inject_pieces;

    std::string architecture(const ModelEntry&) override { return arch_str; }

    std::vector<std::int32_t> tokenize_prompt(const ModelEntry&, std::string_view text) override {
        std::vector<std::int32_t> out;
        std::size_t i = 0;
        while (i < text.size()) {
            while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t' || text[i] == '\r')) ++i;
            const std::size_t begin = i;
            while (i < text.size() && text[i] != ' ' && text[i] != '\n' && text[i] != '\t' && text[i] != '\r') ++i;
            if (begin < i) {
                const auto h = std::hash<std::string>{}(std::string(text.substr(begin, i - begin)));
                out.push_back(static_cast<std::int32_t>(h & 0x7fffffffu) + 1);
            }
        }
        return out;
    }
    std::uint32_t max_context_tokens(const ModelEntry&) override { return context_tokens; }
    std::uint32_t prompt_token_count(const ModelEntry&, std::string_view text) override {
        std::uint32_t words = 0;
        bool in_word = false;
        for (char c : text) {
            if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
                in_word = false;
            } else if (!in_word) {
                in_word = true;
                ++words;
            }
        }
        return words;
    }
    std::string chat_template(const ModelEntry&) override {
        if (!chat_template_str.empty()) return chat_template_str;
        return "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
               "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    }
    void load_model(const m1infer::core::ModelDescriptor& entry,
                    const std::function<void()>& on_keepalive) override {
        ++load_calls;
        loaded_flag = true;
        loaded_id_str = entry.id;
        loaded_path_str = entry.path.string();
        if (on_keepalive) on_keepalive();
        for (int i = 0; i < load_delay_ms.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    void unload() override {
        loaded_flag = false;
        ++unload_calls;
        loaded_id_str.clear();
        loaded_path_str.clear();
    }
    std::size_t shed_cold_prefix_state() override {
        ++shed_calls;
        return 1;
    }
    bool trim_expert_cache(std::size_t bytes) override {
        std::lock_guard<std::mutex> lock(chunk_mutex);
        trim_steps.push_back(bytes);
        return true;
    }
    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        std::lock_guard<std::mutex> lock(chunk_mutex);
        chunk_tokens = tokens;
        chunk_values.push_back(tokens);
    }
    std::uint32_t prefill_chunk_tokens() const override {
        return const_cast<FakeEngine*>(this)->chunk_tokens;
    }

    GenerationResult generate(const ModelEntry& entry, std::string_view prompt,
                              const ResolvedSampling&, std::uint32_t, std::uint64_t,
                              const GenerationCallbacks& cbs) override {
        if (!loaded_flag) { // auto-load fallback for direct engine use in tests
            loaded_flag = true;
            loaded_id_str = entry.id;
            loaded_path_str = entry.path.string();
        }
        entered.store(true);
        {
            std::lock_guard<std::mutex> lock(seen_mutex);
            seen_prompts.emplace_back(prompt);
        }
        last_prompt_tokens = prompt_token_count(ModelEntry{}, prompt);
        auto aborted = [&]() { return cbs.should_abort && cbs.should_abort(); };
        if (block_generate) {
            while (!release.load()) {
                if (aborted()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (cbs.on_keepalive) cbs.on_keepalive();
        GenerationResult r;
        r.prompt_tokens = last_prompt_tokens;
        r.timings.prompt_n = static_cast<std::int64_t>(last_prompt_tokens) -
                             static_cast<std::int64_t>(cached_tokens);
        r.timings.cache_n = cached_tokens;
        r.timings.prompt_ms = 1.5;
        r.timings.prefix_restore_ms = 0.25;
        if (aborted()) {
            ++aborted_count;
            r.stop = StopKind::Aborted;
            return r;
        }
        std::int64_t emitted = 0;
        bool switched_post_inject = false;
        for (const auto& piece : pieces) {
            // Poll disconnect before every decode token, like the real engine.
            if (aborted()) {
                ++aborted_count;
                r.stop = StopKind::Aborted;
                r.timings.predicted_n = emitted;
                return r;
            }
            if (cbs.on_token) cbs.on_token(piece);
            ++emitted;
            if (cbs.should_inject_reasoning_close && cbs.should_inject_reasoning_close()) {
                ++inject_close_calls;
                if (!post_inject_pieces.empty()) {
                    switched_post_inject = true;
                    break;
                }
            }
            for (int i = 0; i < token_delay_ms.load(); ++i) {
                if (aborted()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (switched_post_inject) {
            for (const auto& piece : post_inject_pieces) {
                if (aborted()) {
                    ++aborted_count;
                    r.stop = StopKind::Aborted;
                    r.timings.predicted_n = emitted;
                    return r;
                }
                if (cbs.on_token) cbs.on_token(piece);
                ++emitted;
            }
        }
        r.timings.predicted_n = emitted;
        r.timings.predicted_ms = 0.5 * static_cast<double>(emitted);
        return r;
    }
    EngineStatus status() const override {
        EngineStatus st;
        st.loaded = loaded_flag;
        st.model_id = loaded_id_str.empty() ? "fake-model" : loaded_id_str;
        st.residency_mode = loaded_flag ? "RAM-Resident" : "";
        st.ledger_ceiling_bytes = 1000;
        st.ledger_reserved_bytes = loaded_flag ? 42 : 0;
        st.ledger_weights_bytes = loaded_flag ? 42 : 0;
        st.prefix_store_segments = 1;
        st.prefill_chunk_tokens = chunk_tokens;
        return st;
    }
    std::size_t flush_prefix_state_on_shutdown() override {
        flush_calls.fetch_add(1);
        const long result = last_prompt_tokens >= kMinShutdownFlushTokens ? 1 : 0;
        last_flush_result.store(result);
        return static_cast<std::size_t>(result);
    }
};

struct TestServer {
    HttpServer server;
    FakeEngine* fake = nullptr;
    int port = 0;
    explicit TestServer(std::unique_ptr<FakeEngine> engine, const std::string& api_key = "",
                        std::uint32_t queue_depth = kDefaultQueueMaxDepth,
                        const std::string& registry_json = "",
                        const std::string& preload_model = "fake-model")
        : server(make_cfg(api_key, queue_depth, registry_json, preload_model), std::move(engine)) {
        REQUIRE(server.start());
        port = server.actual_port();
        REQUIRE(port > 0);
    }
    static ServerConfig make_cfg(const std::string& api_key, std::uint32_t queue_depth,
                                 const std::string& registry_json = "",
                                 const std::string& preload_model = "fake-model") {
        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.api_key = api_key;
        cfg.log_level = LogLevel::Error;
        cfg.queue_max_depth = queue_depth;
        cfg.preload_model = preload_model;
        cfg.registry = ModelRegistry::from_json(
            registry_json.empty()
                ? R"({"models": {"fake-model": {"path": "/tmp/fake.gguf", "temperature": 0.7}}})"
                : registry_json);
        return cfg;
    }
    httplib::Client client() const {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(30);
        return cli;
    }
};

std::unique_ptr<FakeEngine> make_fake(std::vector<std::string> pieces) {
    auto f = std::make_unique<FakeEngine>();
    f->pieces = std::move(pieces);
    return f;
}

TEST_CASE("http: health, models, status, and envelope 404s") {
    auto owned = make_fake({"hi"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned));
    (void)fake;
    auto cli = ts.client();

    auto health = cli.Get("/health");
    REQUIRE(health);
    CHECK(health->status == 200);
    CHECK(health->body.find(R"("status":"ok")") != std::string::npos);

    auto dummy_auth =
        cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer dummy-token"}});
    REQUIRE(dummy_auth);
    CHECK(dummy_auth->status == 200); // ignored when no api key configured
    CHECK(dummy_auth->body.find("fake-model") != std::string::npos);

    auto one = cli.Get("/v1/models/fake-model");
    REQUIRE(one);
    CHECK(one->status == 200);
    CHECK(one->body.find(R"("id":"fake-model")") != std::string::npos);

    auto missing = cli.Get("/v1/models/nope");
    REQUIRE(missing);
    CHECK(missing->status == 404);
    CHECK(missing->body.find("model_not_found") != std::string::npos);

    auto no_route = cli.Get("/definitely-not-a-route");
    REQUIRE(no_route);
    CHECK(no_route->status == 404);
    CHECK(no_route->body.find("\"error\"") != std::string::npos);

    auto status = cli.Get("/status");
    REQUIRE(status);
    CHECK(status->status == 200);
    CHECK(status->body.find(R"("active_model":"fake-model")") != std::string::npos);
    CHECK(status->body.find(R"("residency_mode":"RAM-Resident")") != std::string::npos);
    CHECK(status->body.find("\"memory_ledger\"") != std::string::npos);
    CHECK(status->body.find("\"prefix_store\"") != std::string::npos);
    CHECK(status->body.find("\"ple_cache\"") != std::string::npos);
    CHECK(status->body.find("\"sparse_indexer\"") != std::string::npos);
    CHECK(status->body.find("\"queue_depth\"") != std::string::npos);
}

TEST_CASE("status surface: PLE cache hits, misses and resident bytes") {
    ServerStatusPayload payload;
    payload.engine.has_ple_cache = true;
    payload.engine.ple_cache.hits = 12;
    payload.engine.ple_cache.misses = 4;
    payload.engine.ple_cache.resident_bytes = 4096;
    payload.engine.ple_cache.capacity_bytes = 8192;
    const std::string body = server_status_json(payload);
    CHECK(body.find("\"ple_cache\":{") != std::string::npos);
    CHECK(body.find("\"hits\":12") != std::string::npos);
    CHECK(body.find("\"misses\":4") != std::string::npos);
    CHECK(body.find("\"resident_bytes\":4096") != std::string::npos);
    CHECK(body.find("\"capacity_bytes\":8192") != std::string::npos);
    CHECK(body.find("\"hit_rate\":0.75") != std::string::npos);

    // Families without a PLE table keep the key but report null.
    const ServerStatusPayload none;
    CHECK(server_status_json(none).find("\"ple_cache\":null") != std::string::npos);
}

TEST_CASE("status surface: sparse indexer availability and reason") {
    ServerStatusPayload payload;
    payload.engine.has_sparse_indexer = true;
    payload.engine.sparse_indexer_enabled = false;
    payload.engine.sparse_indexer_reason =
        "Q8_0 KV Pages: sparse gather attention requires F16";
    const std::string body = server_status_json(payload);
    CHECK(body.find("\"sparse_indexer\":{") != std::string::npos);
    CHECK(body.find("\"enabled\":false") != std::string::npos);
    CHECK(body.find("\"reason\":\"Q8_0 KV Pages") != std::string::npos);

    payload.engine.sparse_indexer_enabled = true;
    const std::string enabled = server_status_json(payload);
    CHECK(enabled.find("\"enabled\":true") != std::string::npos);
    CHECK(enabled.find("\"reason\":null") != std::string::npos);

    // Families without an indexer keep the key but report null.
    const ServerStatusPayload none;
    CHECK(server_status_json(none).find("\"sparse_indexer\":null") != std::string::npos);
}

TEST_CASE("http: api key enforcement when configured") {
    TestServer ts(make_fake({"hi"}), "secret-key");
    auto cli = ts.client();
    auto no_auth = cli.Get("/health");
    REQUIRE(no_auth);
    CHECK(no_auth->status == 401);
    CHECK(no_auth->body.find("invalid_api_key") != std::string::npos);
    auto wrong = cli.Get("/health", httplib::Headers{{"Authorization", "Bearer nope"}});
    REQUIRE(wrong);
    CHECK(wrong->status == 401);
    auto right = cli.Get("/health", httplib::Headers{{"Authorization", "Bearer secret-key"}});
    REQUIRE(right);
    CHECK(right->status == 200);
}

std::vector<nlohmann::json> parse_sse_json_events(const std::string& body) {
    std::vector<nlohmann::json> events;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::size_t end = (nl == std::string::npos) ? body.size() : nl;
        std::string line = body.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) == 0) {
            const std::string payload = line.substr(6);
            if (payload != "[DONE]") {
                events.push_back(nlohmann::json::parse(payload));
            }
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return events;
}

TEST_CASE("http: non-streaming chat with reasoning, tool call, usage and timings") {
    auto owned = make_fake({"<think>", "thinking ", "hard</think>", "Answer.",
                            "<tool_call>\n<function=read_file>\n<parameter=path>/tmp/a.txt</parameter>\n</function>\n</tool_call>"});
    owned->cached_tokens = 3;
    TestServer ts(std::move(owned));
    auto cli = ts.client();
    const std::string body = R"({
      "model": "fake-model", "store": true, "user": "tester", "metadata": {"a": 1},
      "messages": [{"role": "user", "content": "read the file"}]
    })";
    auto res = cli.Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->body.find(R"("reasoning_content":"thinking hard")") != std::string::npos);
    CHECK(res->body.find(R"("content":"Answer.")") != std::string::npos);
    CHECK(res->body.find(R"("name":"read_file")") != std::string::npos);
    CHECK(res->body.find(R"(/tmp/a.txt)") != std::string::npos);
    CHECK(res->body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
    const auto parsed = nlohmann::json::parse(res->body);
    REQUIRE(parsed.contains("usage"));
    const auto& usage = parsed["usage"];
    CHECK(usage["prompt_tokens"].is_number_integer());
    CHECK(usage["completion_tokens"].is_number_integer());
    CHECK(usage["total_tokens"].is_number_integer());
    CHECK(usage["prompt_tokens"].get<std::int64_t>() == 5);
    CHECK(usage["completion_tokens"].get<std::int64_t>() == 5);
    CHECK(usage["total_tokens"].get<std::int64_t>() == 10);
    CHECK(usage["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 3);
    for (const char* key : {"\"prompt_n\"", "\"cache_n\"", "\"prompt_ms\"", "\"predicted_n\"",
                            "\"predicted_ms\"", "\"swap_ms\"", "\"prefix_restore_ms\""}) {
        CHECK(res->body.find(key) != std::string::npos);
    }
}

TEST_CASE("http: streaming chat emits SSE deltas, keep-alive, usage, timings, [DONE]") {
    auto owned = make_fake({"<think>", "thinking ", "hard</think>", "Answer.", " more"});
    TestServer ts(std::move(owned));
    auto cli = ts.client();
    const std::string body = R"({
      "model": "fake-model", "stream": true, "stream_options": {"include_usage": true},
      "messages": [{"role": "user", "content": "hello there"}]
    })";
    auto res = cli.Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->body.find(": keep-alive") != std::string::npos);
    CHECK(res->body.find("data: [DONE]") != std::string::npos);
    CHECK(res->body.find("\"role\":\"assistant\"") != std::string::npos);
    CHECK(res->body.find("\"reasoning_content\":\"thinking \"") != std::string::npos);
    CHECK(res->body.find("\"content\":\"Answer.\"") != std::string::npos);
    CHECK(res->body.find("\"finish_reason\":\"stop\"") != std::string::npos);
    CHECK(res->body.find("\"timings\"") != std::string::npos);
    const auto events = parse_sse_json_events(res->body);
    REQUIRE(events.size() >= 2);
    const auto& usage_chunk = events.back();
    CHECK(usage_chunk["choices"].is_array());
    CHECK(usage_chunk["choices"].empty());
    REQUIRE(usage_chunk.contains("usage"));
    const auto& usage = usage_chunk["usage"];
    CHECK(usage["prompt_tokens"].is_number_integer());
    CHECK(usage["completion_tokens"].is_number_integer());
    CHECK(usage["total_tokens"].is_number_integer());
    CHECK(usage["prompt_tokens"].get<std::int64_t>() == 4);
    CHECK(usage["completion_tokens"].get<std::int64_t>() == 5);
    CHECK(usage["total_tokens"].get<std::int64_t>() == 9);
    CHECK(usage["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 0);
}

TEST_CASE("http: usage token counts on Cold Prefill and Warm Prefix Turn") {
    auto owned = make_fake({"one", " two", " three"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned));
    auto cli = ts.client();

    // Cold Prefill: 8 prompt tokens, 0 cached, 3 completion tokens.
    fake->cached_tokens = 0;
    const std::string cold_non_stream = R"({
      "model": "fake-model",
      "messages": [{"role": "user", "content": "one two three four five six"}]
    })";
    auto r1 = cli.Post("/v1/chat/completions", cold_non_stream, "application/json");
    REQUIRE(r1);
    REQUIRE(r1->status == 200);
    const auto j1 = nlohmann::json::parse(r1->body);
    CHECK(j1["usage"]["prompt_tokens"].get<std::int64_t>() == 8);
    CHECK(j1["usage"]["completion_tokens"].get<std::int64_t>() == 3);
    CHECK(j1["usage"]["total_tokens"].get<std::int64_t>() == 11);
    CHECK(j1["usage"]["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 0);

    const std::string cold_stream = R"({
      "model": "fake-model", "stream": true, "stream_options": {"include_usage": true},
      "messages": [{"role": "user", "content": "one two three four five six"}]
    })";
    auto r2 = cli.Post("/v1/chat/completions", cold_stream, "application/json");
    REQUIRE(r2);
    REQUIRE(r2->status == 200);
    const auto e2 = parse_sse_json_events(r2->body);
    REQUIRE(e2.size() >= 2);
    CHECK(e2.back()["choices"].empty());
    CHECK(e2.back()["usage"]["prompt_tokens"].get<std::int64_t>() == 8);
    CHECK(e2.back()["usage"]["completion_tokens"].get<std::int64_t>() == 3);
    CHECK(e2.back()["usage"]["total_tokens"].get<std::int64_t>() == 11);
    CHECK(e2.back()["usage"]["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 0);

    // Warm Prefix Turn: 8 prompt tokens, 4 cached (only 4 suffix tokens prefilled).
    fake->cached_tokens = 4;
    auto r3 = cli.Post("/v1/chat/completions", cold_non_stream, "application/json");
    REQUIRE(r3);
    REQUIRE(r3->status == 200);
    const auto j3 = nlohmann::json::parse(r3->body);
    CHECK(j3["usage"]["prompt_tokens"].get<std::int64_t>() == 8);
    CHECK(j3["usage"]["completion_tokens"].get<std::int64_t>() == 3);
    CHECK(j3["usage"]["total_tokens"].get<std::int64_t>() == 11);
    CHECK(j3["usage"]["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 4);
    CHECK(j3["timings"]["cache_n"].get<std::int64_t>() == 4);
    CHECK(j3["timings"]["prompt_n"].get<std::int64_t>() == 4);

    auto r4 = cli.Post("/v1/chat/completions", cold_stream, "application/json");
    REQUIRE(r4);
    REQUIRE(r4->status == 200);
    const auto e4 = parse_sse_json_events(r4->body);
    REQUIRE(e4.size() >= 2);
    CHECK(e4.back()["choices"].empty());
    CHECK(e4.back()["usage"]["prompt_tokens"].get<std::int64_t>() == 8);
    CHECK(e4.back()["usage"]["completion_tokens"].get<std::int64_t>() == 3);
    CHECK(e4.back()["usage"]["total_tokens"].get<std::int64_t>() == 11);
    CHECK(e4.back()["usage"]["prompt_tokens_details"]["cached_tokens"].get<std::int64_t>() == 4);
    const auto& finish_chunk = e4[e4.size() - 2];
    CHECK(finish_chunk["choices"][0]["finish_reason"].get<std::string>() == "stop");
    CHECK(finish_chunk["timings"]["cache_n"].get<std::int64_t>() == 4);
    CHECK(finish_chunk["timings"]["prompt_n"].get<std::int64_t>() == 4);
    CHECK_FALSE(finish_chunk.contains("usage"));

    // Without include_usage, no usage-only chunk is emitted.
    const std::string no_usage_stream = R"({
      "model": "fake-model", "stream": true,
      "messages": [{"role": "user", "content": "one two three four five six"}]
    })";
    auto r5 = cli.Post("/v1/chat/completions", no_usage_stream, "application/json");
    REQUIRE(r5);
    REQUIRE(r5->status == 200);
    const auto e5 = parse_sse_json_events(r5->body);
    REQUIRE(!e5.empty());
    CHECK_FALSE(e5.back().contains("usage"));
    CHECK(e5.back()["choices"][0]["finish_reason"].get<std::string>() == "stop");
}

TEST_CASE("http: completions non-streaming and streaming") {
    TestServer ts(make_fake({"Hel", "lo"}));
    auto cli = ts.client();
    auto plain = cli.Post("/v1/completions",
                          R"({"model":"fake-model","prompt":"say"})", "application/json");
    REQUIRE(plain);
    CHECK(plain->status == 200);
    CHECK(plain->body.find(R"("text":"Hello")") != std::string::npos);
    CHECK(plain->body.find("\"timings\"") != std::string::npos);

    auto streamed = cli.Post(
        "/v1/completions",
        R"({"model":"fake-model","prompt":"say","stream":true})", "application/json");
    REQUIRE(streamed);
    CHECK(streamed->status == 200);
    CHECK(streamed->body.find("\"text\":\"Hel\"") != std::string::npos);
    CHECK(streamed->body.find("data: [DONE]") != std::string::npos);
}

TEST_CASE("http: context_length_exceeded, validation and unknown-model errors") {
    auto owned = make_fake({"x"});
    owned->context_tokens = 16;
    TestServer ts(std::move(owned));
    auto cli = ts.client();

    std::string long_prompt = "word ";
    for (int i = 0; i < 40; ++i) long_prompt += "word ";
    const std::string body =
        "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"" + long_prompt + "\"}]}";
    auto res = cli.Post("/v1/chat/completions", body, "application/json");
    REQUIRE(res);
    CHECK(res->status == 400);
    CHECK(res->body.find("context_length_exceeded") != std::string::npos);
    CHECK(res->body.find(R"("max_context_tokens":16)") != std::string::npos);
    CHECK(res->body.find(R"("prompt_tokens":)") != std::string::npos);

    auto image = cli.Post("/v1/chat/completions",
                          R"({"model":"fake-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
                          "application/json");
    REQUIRE(image);
    CHECK(image->status == 400);

    auto unknown = cli.Post("/v1/chat/completions",
                            R"({"model":"ghost","messages":[{"role":"user","content":"hi"}]})",
                            "application/json");
    REQUIRE(unknown);
    CHECK(unknown->status == 404);
    CHECK(unknown->body.find("model_not_found") != std::string::npos);
}

TEST_CASE("http: POST /unload flushes and reports zero resident bytes") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned));
    auto cli = ts.client();
    auto res = cli.Post("/unload", "{}", "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->body.find(R"("resident_bytes":0)") != std::string::npos);
    CHECK(!fake->loaded_flag);
}

TEST_CASE("http: full queue returns 503 with Retry-After") {
    auto owned = make_fake({"done"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned), "", /*queue_depth=*/1);
    const std::string body =
        R"({"model":"fake-model","messages":[{"role":"user","content":"hi there"}]})";
    int first_status = -1, second_status = -1;
    std::thread t1([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", body, "application/json");
        if (r) first_status = r->status;
    });
    for (int i = 0; i < 500 && !fake->entered.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(fake->entered.load());
    std::thread t2([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", body, "application/json");
        if (r) second_status = r->status;
    });
    for (int i = 0; i < 500 && ts.server.queue_depth() != 1; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(ts.server.queue_depth() == 1);
    {
        auto cli = ts.client();
        auto rejected = cli.Post("/v1/chat/completions", body, "application/json");
        REQUIRE(rejected);
        CHECK(rejected->status == 503);
        CHECK(rejected->get_header_value("Retry-After") == "1");
        CHECK(rejected->body.find("queue_full") != std::string::npos);
    }
    fake->release.store(true);
    t1.join();
    t2.join();
    CHECK(first_status == 200);
    CHECK(second_status == 200);
}

bool wait_until(const std::function<bool()>& pred, int timeout_ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

int raw_connect(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    timeval tv{};
    tv.tv_sec = 10;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

bool raw_send_all(int fd, const std::string& data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

std::string http_post_request(const std::string& body) {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

std::string chat_body(const std::string& content, bool stream = false) {
    std::string b = "{\"model\":\"fake-model\",\"messages\":[{\"role\":\"user\",\"content\":\"" + content + "\"}]";
    if (stream) b += ",\"stream\":true";
    return b + "}";
}

TEST_CASE("http: resident-tip extension runs ahead of unrelated waiter") {
    auto owned = make_fake({"done"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned));
    int s1 = -1, s2 = -1, s3 = -1;
    std::thread t1([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("shared base prompt here now please"), "application/json");
        if (r) s1 = r->status;
    });
    REQUIRE(wait_until([&] { return fake->entered.load(); }));
    std::thread t2([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("completely unrelated zebra prompt"), "application/json");
        if (r) s2 = r->status;
    });
    REQUIRE(wait_until([&] { return ts.server.queue_depth() == 1; }));
    std::thread t3([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("shared base prompt here now please extended tail"), "application/json");
        if (r) s3 = r->status;
    });
    REQUIRE(wait_until([&] { return ts.server.queue_depth() == 2; }));
    fake->release.store(true);
    t1.join(); t2.join(); t3.join();
    CHECK(s1 == 200); CHECK(s2 == 200); CHECK(s3 == 200);
    const auto seen = fake->prompts_seen();
    REQUIRE(seen.size() == 3);
    CHECK(seen[1].find("extended tail") != std::string::npos);
    CHECK(seen[2].find("zebra") != std::string::npos);
}

TEST_CASE("http: disconnected queued client is dropped instantly and never generates") {
    auto owned = make_fake({"done"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned));
    int s1 = -1;
    std::thread t1([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("blocker prompt words here"), "application/json");
        if (r) s1 = r->status;
    });
    REQUIRE(wait_until([&] { return fake->entered.load(); }));
    const int fd = raw_connect(ts.port);
    REQUIRE(fd >= 0);
    REQUIRE(raw_send_all(fd, http_post_request(chat_body("dropme unique queued prompt"))));
    REQUIRE(wait_until([&] { return ts.server.queue_depth() == 1; }));
    ::close(fd); // client disconnects while queued behind the blocker
    CHECK(wait_until([&] { return ts.server.queue_depth() == 0; }));
    CHECK(fake->count_seen("dropme") == 0);
    fake->release.store(true);
    t1.join();
    CHECK(s1 == 200);
    auto cli = ts.client();
    auto after = cli.Post("/v1/chat/completions", chat_body("after drop prompt"), "application/json");
    REQUIRE(after);
    CHECK(after->status == 200);
    CHECK(fake->count_seen("dropme") == 0);
    CHECK(fake->count_seen("after drop") == 1);
}

TEST_CASE("http: queue depth 8 at default returns 503 with Retry-After for the ninth waiter") {
    auto owned = make_fake({"done"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned)); // default queue depth 8
    int s1 = -1;
    std::thread t1([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("blocker prompt words"), "application/json");
        if (r) s1 = r->status;
    });
    REQUIRE(wait_until([&] { return fake->entered.load(); }));
    std::vector<std::thread> waiters;
    std::vector<int> statuses(8, -1);
    for (int i = 0; i < 8; ++i) {
        waiters.emplace_back([&, i] {
            auto cli = ts.client();
            auto r = cli.Post("/v1/chat/completions", chat_body("queued prompt number " + std::to_string(i)), "application/json");
            if (r) statuses[static_cast<std::size_t>(i)] = r->status;
        });
    }
    REQUIRE(wait_until([&] { return ts.server.queue_depth() == 8; }));
    {
        auto cli = ts.client();
        auto rejected = cli.Post("/v1/chat/completions", chat_body("ninth waiter prompt"), "application/json");
        REQUIRE(rejected);
        CHECK(rejected->status == 503);
        CHECK(rejected->get_header_value("Retry-After") == "1");
        CHECK(rejected->body.find("queue_full") != std::string::npos);
    }
    fake->release.store(true);
    t1.join();
    for (auto& t : waiters) t.join();
    CHECK(s1 == 200);
    for (int s : statuses) CHECK(s == 200);
}

TEST_CASE("http: disconnect mid-decode aborts generation and engine serves the next request") {
    std::vector<std::string> pieces;
    for (int i = 0; i < 50; ++i) pieces.push_back("w" + std::to_string(i) + " ");
    auto owned = make_fake(pieces);
    FakeEngine* fake = owned.get();
    owned->token_delay_ms.store(15);
    TestServer ts(std::move(owned));
    const int fd = raw_connect(ts.port);
    REQUIRE(fd >= 0);
    REQUIRE(raw_send_all(fd, http_post_request(chat_body("stream me please now", /*stream=*/true))));
    std::string received;
    char buf[1024];
    while (received.find("\"content\":\"w0") == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        REQUIRE(n > 0);
        received.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    CHECK(wait_until([&] { return fake->aborted_count.load() >= 1; }));
    CHECK(wait_until([&] { return ts.server.queue_depth() == 0 && ts.server.queue_depth() == 0; }));
    fake->token_delay_ms.store(0);
    auto cli = ts.client();
    auto after = cli.Post("/v1/chat/completions", chat_body("healthy retry prompt"), "application/json");
    REQUIRE(after);
    CHECK(after->status == 200);
    CHECK(after->body.find("w49") != std::string::npos);
}

TEST_CASE("shutdown flushes >=512-token Prefix State through the engine") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    owned->last_prompt_tokens = 600;
    TestServer ts(std::move(owned));
    ts.server.shutdown();
    CHECK(fake->flush_calls.load() == 1);
    CHECK(fake->last_flush_result.load() == 1);
}

TEST_CASE("SIGTERM triggers clean shutdown flush of >=512-token Prefix State") {
    const auto base = std::filesystem::temp_directory_path() /
                      ("m1infer_sigtest_" + std::to_string(::getpid()));
    const auto port_file = base.string() + ".port";
    const auto marker_file = base.string() + ".marker";
    std::error_code ec;
    std::filesystem::remove(port_file, ec);
    std::filesystem::remove(marker_file, ec);

    const pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        auto owned = make_fake({"x"});
        FakeEngine* fake = owned.get();
        owned->last_prompt_tokens = 600;
        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.log_level = LogLevel::Error;
        cfg.registry = ModelRegistry::from_json(R"({"fake-model": {"path": "/tmp/fake.gguf"}})");
        HttpServer server(std::move(cfg), std::move(owned));
        server.install_signal_handlers();
        if (!server.start()) ::_exit(3);
        {
            std::ofstream pf(port_file);
            pf << server.actual_port();
        }
        while (!server.should_stop()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        server.shutdown();
        {
            std::ofstream mf(marker_file);
            mf << fake->flush_calls.load() << ":" << fake->last_flush_result.load();
            mf.flush();
        }
        ::_exit(0);
    }
    // Parent: wait for the port file, then SIGTERM the child.
    int port = 0;
    for (int i = 0; i < 500 && port == 0; ++i) {
        std::ifstream pf(port_file);
        if (pf) pf >> port;
        if (port == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(port > 0);
    REQUIRE(::kill(child, SIGTERM) == 0);
    int wstatus = 0;
    pid_t waited = 0;
    for (int i = 0; i < 500 && waited == 0; ++i) {
        waited = ::waitpid(child, &wstatus, WNOHANG);
        if (waited == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(waited == child);
    CHECK(WIFEXITED(wstatus));
    CHECK(WEXITSTATUS(wstatus) == 0);
    std::ifstream mf(marker_file);
    std::string marker{std::istreambuf_iterator<char>(mf), std::istreambuf_iterator<char>()};
    CHECK(marker == "1:1");
    std::filesystem::remove(port_file, ec);
    std::filesystem::remove(marker_file, ec);
}

TEST_CASE("http: boots unloaded, loads on first turn, and --preload loads at boot") {
    auto owned = make_fake({"hi"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned), "", kDefaultQueueMaxDepth, "", /*preload_model=*/"");
    CHECK(fake->load_calls.load() == 0);
    CHECK_FALSE(fake->loaded_flag);
    auto cli = ts.client();
    auto status = cli.Get("/status");
    REQUIRE(status);
    CHECK(status->body.find(R"("active_model":null)") != std::string::npos);
    CHECK(status->body.find(R"("coordinator_state":"unloaded")") != std::string::npos);

    auto res = cli.Post("/v1/chat/completions", chat_body("first turn prompt"), "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(fake->load_calls.load() == 1);
    CHECK(fake->loaded_flag);

    // Default TestServer preloads fake-model, so boot is loaded there.
    auto owned2 = make_fake({"hi"});
    FakeEngine* fake2 = owned2.get();
    TestServer ts2(std::move(owned2));
    CHECK(fake2->load_calls.load() >= 1);
    CHECK(fake2->loaded_flag);
}

TEST_CASE("http: POST /unload?force=true cancels the active turn and returns at zero bytes") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned));
    int gen_status = -1;
    std::thread gen_thread([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("blocked prompt words"), "application/json");
        if (r) gen_status = r->status;
    });
    REQUIRE(wait_until([&] { return fake->entered.load(); }));
    const auto t0 = std::chrono::steady_clock::now();
    auto cli = ts.client();
    auto res = cli.Post("/unload?force=true", "{}", "application/json");
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->body.find(R"("resident_bytes":0)") != std::string::npos);
    CHECK(elapsed_ms < 2000.0);
    CHECK_FALSE(fake->loaded_flag);
    gen_thread.join();
    CHECK(fake->aborted_count.load() >= 1); // the turn was cancelled, not drained to completion
    (void)gen_status;

    // Body form {"force":true} is accepted too (model already unloaded here).
    auto again = cli.Post("/unload", R"({"force":true})", "application/json");
    REQUIRE(again);
    CHECK(again->status == 200);
    CHECK(again->body.find(R"("resident_bytes":0)") != std::string::npos);
}

TEST_CASE("http: POST /unload drains the active turn and 503s new turns during unload") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    owned->block_generate = true;
    TestServer ts(std::move(owned));
    int gen_status = -1;
    std::thread gen_thread([&] {
        auto cli = ts.client();
        auto r = cli.Post("/v1/chat/completions", chat_body("draining prompt words"), "application/json");
        if (r) gen_status = r->status;
    });
    REQUIRE(wait_until([&] { return fake->entered.load(); }));
    std::atomic<bool> unload_done{false};
    int unload_status = -1;
    std::thread unload_thread([&] {
        auto cli = ts.client();
        auto r = cli.Post("/unload", "{}", "application/json");
        if (r) unload_status = r->status;
        unload_done.store(true);
    });
    // Give the unload handler time to enter the draining state.
    REQUIRE(wait_until([&] {
        auto cli = ts.client();
        auto s = cli.Get("/status");
        return s && s->body.find(R"("coordinator_state":"unloading")") != std::string::npos;
    }));
    CHECK_FALSE(unload_done.load()); // 200 only after the drain completes
    {
        auto cli = ts.client();
        auto rejected = cli.Post("/v1/chat/completions", chat_body("new turn during unload"),
                                 "application/json");
        REQUIRE(rejected);
        CHECK(rejected->status == 503);
        CHECK(rejected->body.find("unload") != std::string::npos);
    }
    fake->release.store(true);
    gen_thread.join();
    unload_thread.join();
    CHECK(gen_status == 200);
    CHECK(unload_status == 200);
    CHECK_FALSE(fake->loaded_flag);
    CHECK(fake->aborted_count.load() == 0); // drain let the turn finish naturally
}

TEST_CASE("http: idle_evict_sec automatically flushes and unloads after inactivity") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned), "", kDefaultQueueMaxDepth,
                  R"({"models": {"fake-model": {"path": "/tmp/fake.gguf", "idle_evict_sec": 1}}})");
    REQUIRE(fake->loaded_flag); // preloaded at boot
    CHECK(wait_until([&] { return !fake->loaded_flag; }, 8000));
    CHECK(fake->unload_calls.load() >= 1);
    CHECK(fake->flush_calls.load() >= 1);
    auto cli = ts.client();
    auto status = cli.Get("/status");
    REQUIRE(status);
    CHECK(status->body.find(R"("active_model":null)") != std::string::npos);
}

TEST_CASE("http: memory pressure ladder steps the chunk down then returns retryable 503") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    TestServer ts(std::move(owned));
    auto cli = ts.client();

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // shed
    CHECK(fake->shed_calls.load() >= 1);
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // expert trim
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // chunk 1024
    CHECK(fake->chunk_tokens == 1024);
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // chunk 512
    CHECK(fake->chunk_tokens == 512);
    auto ok = cli.Post("/v1/chat/completions", chat_body("still accepted prompt"), "application/json");
    REQUIRE(ok);
    CHECK(ok->status == 200);

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // reject new turns
    auto rejected = cli.Post("/v1/chat/completions", chat_body("rejected prompt words"),
                             "application/json");
    REQUIRE(rejected);
    CHECK(rejected->status == 503);
    CHECK(rejected->body.find("memory_pressure") != std::string::npos);
    CHECK(rejected->get_header_value("Retry-After") == "1");

    auto status = cli.Get("/status");
    REQUIRE(status);
    CHECK(status->body.find(R"("prefill_chunk_tokens":512)") != std::string::npos);

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(fake->chunk_tokens == 2048);
    auto after = cli.Post("/v1/chat/completions", chat_body("accepted again prompt"), "application/json");
    REQUIRE(after);
    CHECK(after->status == 200);
}

TEST_CASE("http: Expert-Streamed 4096 memory pressure ladder steps 4096 -> 2048 -> 1024 -> 512 -> 503") {
    auto owned = make_fake({"x"});
    FakeEngine* fake = owned.get();
    fake->chunk_tokens = 4096;
    TestServer ts(std::move(owned));
    auto cli = ts.client();

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 1: shed
    CHECK(fake->shed_calls.load() >= 1);
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 2: expert trim
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 3: 4096 -> 2048
    CHECK(fake->chunk_tokens == 2048);
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 4: 2048 -> 1024
    CHECK(fake->chunk_tokens == 1024);
    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 5: 1024 -> 512
    CHECK(fake->chunk_tokens == 512);
    auto ok = cli.Post("/v1/chat/completions", chat_body("still accepted prompt"), "application/json");
    REQUIRE(ok);
    CHECK(ok->status == 200);

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Warn); // rung 6: reject 503
    auto rejected = cli.Post("/v1/chat/completions", chat_body("rejected prompt words"),
                             "application/json");
    REQUIRE(rejected);
    CHECK(rejected->status == 503);
    CHECK(rejected->body.find("memory_pressure") != std::string::npos);
    CHECK(rejected->get_header_value("Retry-After") == "1");

    ts.server.coordinator().handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(fake->chunk_tokens == 4096);
    auto after = cli.Post("/v1/chat/completions", chat_body("accepted again prompt"), "application/json");
    REQUIRE(after);
    CHECK(after->status == 200);
}

TEST_CASE("http: cross-model swap turn keeps SSE alive and reports swap_ms; alias reports 0") {
    auto owned = make_fake({"swap-ok"});
    FakeEngine* fake = owned.get();
    owned->load_delay_ms.store(3);
    TestServer ts(std::move(owned), "", kDefaultQueueMaxDepth,
                  R"({"models": {
                    "fake-a": {"path": "/tmp/a.gguf"},
                    "fake-a-alias": {"path": "/tmp/a.gguf"},
                    "fake-b": {"path": "/tmp/b.gguf"}
                  }})",
                  /*preload_model=*/"fake-a");
    REQUIRE(fake->loaded_flag);
    REQUIRE(fake->loaded_path_str.find("a.gguf") != std::string::npos);
    const int loads_after_preload = fake->load_calls.load();
    const int unloads_after_preload = fake->unload_calls.load();
    auto cli = ts.client();

    auto streamed = cli.Post("/v1/chat/completions",
                             R"({"model":"fake-b","stream":true,"messages":[{"role":"user","content":"swap prompt here"}]})",
                             "application/json");
    REQUIRE(streamed);
    CHECK(streamed->status == 200);
    CHECK(streamed->body.find(": keep-alive") != std::string::npos);
    CHECK(streamed->body.find(R"("swap_ms":0.0,)") == std::string::npos); // a real swap was timed
    CHECK(fake->load_calls.load() == loads_after_preload + 1);
    CHECK(fake->unload_calls.load() == unloads_after_preload + 1); // outgoing released before load
    CHECK(fake->loaded_path_str.find("b.gguf") != std::string::npos);

    // Swap back via the alias id: a cross-model swap again...
    auto back = cli.Post("/v1/chat/completions",
                         R"({"model":"fake-a-alias","messages":[{"role":"user","content":"back prompt"}]})",
                         "application/json");
    REQUIRE(back);
    CHECK(back->status == 200);
    CHECK(back->body.find(R"("swap_ms":0.0,)") == std::string::npos);
    CHECK(fake->load_calls.load() == loads_after_preload + 2);
    CHECK(fake->loaded_path_str.find("a.gguf") != std::string::npos);

    // ...then the sibling alias id for the same weights switches in 0 ms.
    auto alias = cli.Post("/v1/chat/completions",
                          R"({"model":"fake-a","messages":[{"role":"user","content":"again prompt"}]})",
                          "application/json");
    REQUIRE(alias);
    CHECK(alias->status == 200);
    CHECK(alias->body.find(R"("swap_ms":0.0,)") != std::string::npos); // same weights: 0 ms
    CHECK(fake->load_calls.load() == loads_after_preload + 2);          // no reload for the alias turn
    CHECK(fake->unload_calls.load() == unloads_after_preload + 2);
}

TEST_CASE("HTTP chat/completions: reasoning_budget > 0 signals decode-loop close injection for qwen35 and gemma4") {
    auto engine = std::make_unique<FakeEngine>();
    FakeEngine* fake = engine.get();
    TestServer ts(std::move(engine));
    auto cli = ts.client();

    SUBCASE("qwen35: budget cut mid-UTF-8/tag triggers single injection then tool_calls") {
        fake->arch_str = "qwen35";
        fake->inject_close_calls = 0;
        const std::string e_acute = "\xC3\xA9";
        fake->pieces = {"<think>", "caf" + e_acute.substr(0, 1), e_acute.substr(1) + "<tool_ca", "ll>still_thinking"};
        fake->post_inject_pieces = {
            "<tool_call><function=search><parameter=q>ok</parameter></function></tool_call>"
        };

        auto res = cli.Post(
            "/v1/chat/completions",
            R"({"model":"fake-model","reasoning_budget":2,"stream":false,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(res);
        CHECK(res->status == 200);
        CHECK(fake->inject_close_calls.load() == 1);
        CHECK(res->body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
        CHECK(res->body.find("\"reasoning_content\":\"caf" + e_acute + "\"") != std::string::npos);
        CHECK(res->body.find("<tool_ca") == std::string::npos);
        CHECK(res->body.find(R"("name":"search")") != std::string::npos);
    }

    SUBCASE("gemma4: budget cut mid-thought triggers single injection then content") {
        fake->arch_str = "gemma4";
        fake->inject_close_calls = 0;
        fake->pieces = {"<|channel>thought\n", "step 1 ", "step 2", "leaked_thought"};
        fake->post_inject_pieces = {"final answer"};

        auto res = cli.Post(
            "/v1/chat/completions",
            R"({"model":"fake-model","reasoning_budget":2,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(res);
        CHECK(res->status == 200);
        CHECK(fake->inject_close_calls.load() == 1);
        CHECK(res->body.find("final answer") != std::string::npos);
        CHECK(res->body.find("leaked_thought") == std::string::npos);
    }

    SUBCASE("natural close before budget does not trigger injection") {
        fake->arch_str = "qwen35";
        fake->inject_close_calls = 0;
        fake->pieces = {"<think>", "short", "</think>", "answer"};
        fake->post_inject_pieces.clear();

        auto res = cli.Post(
            "/v1/chat/completions",
            R"({"model":"fake-model","reasoning_budget":5,"stream":false,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(res);
        CHECK(res->status == 200);
        CHECK(fake->inject_close_calls.load() == 0);
        CHECK(res->body.find(R"("reasoning_content":"short")") != std::string::npos);
        CHECK(res->body.find(R"("content":"answer")") != std::string::npos);
    }

    SUBCASE("qwen4exp: budget cut signals injection then parses native tool calls") {
        fake->arch_str = "qwen4exp";
        fake->inject_close_calls = 0;
        fake->pieces = {"<think>", "reason one ", "reason two ", "leaked"};
        fake->post_inject_pieces = {
            tool_block("lookup", "<parameter=q>hi</parameter>\n")};

        auto res = cli.Post(
            "/v1/chat/completions",
            R"({"model":"fake-model","reasoning_budget":2,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(res);
        CHECK(res->status == 200);
        CHECK(fake->inject_close_calls.load() == 1);
        CHECK(res->body.find("reason one ") != std::string::npos);
        CHECK(res->body.find("leaked") == std::string::npos);
        CHECK(res->body.find(R"("name":"lookup")") != std::string::npos);
        CHECK(res->body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
    }
}

TEST_CASE("HTTP chat/completions: qwen4exp native reasoning and tool calls use the Qwen parser") {
    auto engine = std::make_unique<FakeEngine>();
    FakeEngine* fake = engine.get();
    fake->arch_str = "qwen4exp";
    // Qwen4 native format: ` thinking` reasoning, then content, then XML tool
    // calls. The Gemma parser would not understand this shape.
    fake->pieces = {"<think>", "step ", "one", "</think>", "Answer. ",
                    tool_block("read_file", "<parameter=path>/tmp/a.txt</parameter>\n")};
    TestServer ts(std::move(engine));
    auto cli = ts.client();

    auto res = cli.Post("/v1/chat/completions",
                        R"({"model":"fake-model","stream":true,"messages":[{"role":"user","content":"read it"}]})",
                        "application/json");
    REQUIRE(res);
    CHECK(res->status == 200);
    CHECK(res->body.find(R"("reasoning_content":"step ")") != std::string::npos);
    CHECK(res->body.find(R"("reasoning_content":"one")") != std::string::npos);
    CHECK(res->body.find(R"("content":"Answer. ")") != std::string::npos);
    CHECK(res->body.find(R"("name":"read_file")") != std::string::npos);
    CHECK(res->body.find(R"("/tmp/a.txt)") != std::string::npos);
    CHECK(res->body.find(R"("finish_reason":"tool_calls")") != std::string::npos);
}

TEST_CASE("Ticket 276: trailing_think_open_tag_pos and pre_think_prefix_token_len") {
    const std::string qwen_prompt =
        "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    const std::size_t qpos = trailing_think_open_tag_pos(qwen_prompt);
    CHECK(qpos > 0);
    CHECK(qwen_prompt.substr(0, qpos).ends_with("<|im_start|>assistant\n"));
    CHECK(qwen_prompt.substr(qpos) == "<think>\n");

    const std::string bare_think = "<|im_start|>assistant\n<think>";
    const std::size_t bpos = trailing_think_open_tag_pos(bare_think);
    CHECK(bare_think.substr(bpos) == "<think>");

    const std::string gemma_prompt = "<|turn>model\n<|channel>thought\n";
    const std::size_t gpos = trailing_think_open_tag_pos(gemma_prompt);
    CHECK(gemma_prompt.substr(gpos) == "<|channel>thought\n");

    CHECK(trailing_think_open_tag_pos("<|im_start|>assistant\n") == 0);
    CHECK(trailing_think_open_tag_pos("<|im_start|>assistant\n<think>done</think>hi") == 0);

    const std::vector<std::int32_t> full_ids = {1, 2, 3, 4, 248068, 198};
    const std::vector<std::int32_t> prefix_ids = {1, 2, 3, 4};
    CHECK(pre_think_prefix_token_len(qwen_prompt, full_ids, prefix_ids) == 4);
    CHECK(pre_think_prefix_token_len("<|im_start|>assistant\n", full_ids, prefix_ids) == 0);
}

TEST_CASE("Ticket 276: HTTP chat/completions passes preserve_thinking when assistant has reasoning_content") {
    auto engine = std::make_unique<FakeEngine>();
    FakeEngine* fake = engine.get();
    fake->chat_template_str =
        "{% for m in messages %}"
        "<|im_start|>{{ m.role }}\n"
        "{% if m.role == 'assistant' and preserve_thinking is defined and preserve_thinking and m.reasoning_content is defined %}"
        "<think>{{ m.reasoning_content }}</think>"
        "{% endif %}"
        "{{ m.content }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";
    TestServer ts(std::move(engine));
    auto cli = ts.client();

    // Preserved reasoning_content -> server must pass preserve_thinking: true.
    auto res_pres = cli.Post(
        "/v1/chat/completions",
        R"({"model":"fake-model","messages":[{"role":"user","content":"q1"},{"role":"assistant","reasoning_content":"step1","content":"a1"},{"role":"user","content":"q2"}]})",
        "application/json");
    REQUIRE(res_pres);
    CHECK(res_pres->status == 200);
    REQUIRE(!fake->seen_prompts.empty());
    CHECK(fake->seen_prompts.back().find("<think>step1</think>a1") != std::string::npos);

    // Stripped reasoning_content -> preserve_thinking must not be set.
    auto res_strip = cli.Post(
        "/v1/chat/completions",
        R"({"model":"fake-model","messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"a1"},{"role":"user","content":"q2"}]})",
        "application/json");
    REQUIRE(res_strip);
    CHECK(res_strip->status == 200);
    REQUIRE(fake->seen_prompts.size() == 2);
    CHECK(fake->seen_prompts.back().find("<think>step1</think>") == std::string::npos);
    CHECK(fake->seen_prompts.back().find("<|im_start|>assistant\na1<|im_end|>") != std::string::npos);
}

TEST_CASE("JSON response serializers replace invalid UTF-8 bytes instead of throwing") {
    const std::string bad_utf8 = "a\xCCz";
    const std::string chat =
        chat_completion_json("id1", "m1", bad_utf8, bad_utf8, {}, "stop", "", "");
    CHECK(chat.find("\xEF\xBF\xBD") != std::string::npos);
    const std::string comp = completion_json("id2", "m1", bad_utf8, "stop", "", "");
    CHECK(comp.find("\xEF\xBF\xBD") != std::string::npos);
    const std::string chunk =
        stream_chunk_json("id3", "m1", true, bad_utf8, bad_utf8, {}, "", "", "");
    CHECK(chunk.find("\xEF\xBF\xBD") != std::string::npos);
}

TEST_CASE("Overlapping requests serialize cleanly with concurrency 1 and queued cancel releases slot") {
    auto engine = std::make_unique<FakeEngine>();
    engine->token_delay_ms = 20;
    engine->pieces = {"a", "b", "c"};
    TestServer ts(std::move(engine));

    std::atomic<int> ok_count{0};
    auto worker = [&](const char* prompt) {
        auto cli = ts.client();
        const std::string body =
            std::string(R"({"model":"fake-model","messages":[{"role":"user","content":")") +
            prompt + R"("}]})";
        auto res = cli.Post("/v1/chat/completions", body, "application/json");
        if (res && res->status == 200) {
            ok_count.fetch_add(1);
        }
    };
    std::thread t1(worker, "first");
    std::thread t2(worker, "second");
    t1.join();
    t2.join();
    CHECK(ok_count.load() == 2);
    CHECK(ts.server.queue_depth() == 0);

    // Direct queue cancel test: cancelling a queued ticket (or chosen ticket)
    // must never block the subsequent waiter.
    PrefixAffinityQueue q(4);
    PrefixAffinityQueue::Ticket tk1, tk2, tk3;
    REQUIRE(q.try_enqueue({1, 2, 3}, tk1));
    REQUIRE(q.try_enqueue({1, 2, 4}, tk2));
    REQUIRE(q.try_enqueue({1, 2, 5}, tk3));
    REQUIRE(q.wait_turn_for(tk1, std::chrono::milliseconds(100)) ==
            PrefixAffinityQueue::WaitResult::Chosen);
    // tk2 disconnects while queued.
    q.cancel(tk2);
    CHECK(q.depth() == 1);
    q.finish(tk1, {1, 2, 3});
    REQUIRE(q.wait_turn_for(tk3, std::chrono::milliseconds(200)) ==
            PrefixAffinityQueue::WaitResult::Chosen);
    q.finish(tk3, {1, 2, 5});
    CHECK(q.active_count() == 0);
    CHECK(q.depth() == 0);
}

TEST_CASE("models.json parses and validates dflash_block_size and dflash_top_k (#402)") {
    const char* json_ok = R"({
        "models": {
            "gemma4-26b": {
                "path": "/tmp/gemma4.gguf",
                "draft_model": "/tmp/dflash2.gguf",
                "dflash_block_size": 6,
                "dflash_top_k": 12
            }
        }
    })";
    auto reg = ModelRegistry::from_json(json_ok);
    const auto* e = reg.find("gemma4-26b");
    REQUIRE(e != nullptr);
    CHECK(e->draft_model == "/tmp/dflash2.gguf");
    REQUIRE(e->dflash_block_size.has_value());
    CHECK(*e->dflash_block_size == 6u);
    REQUIRE(e->dflash_top_k.has_value());
    CHECK(*e->dflash_top_k == 12u);

    // Invalid dflash_block_size (< 2 or non-integer)
    CHECK_THROWS_AS(ModelRegistry::from_json(R"({"models":{"m":{"path":"/tmp/m.gguf","dflash_block_size":1}}})"),
                    std::runtime_error);
    CHECK_THROWS_AS(ModelRegistry::from_json(R"({"models":{"m":{"path":"/tmp/m.gguf","dflash_block_size":"4"}}})"),
                    std::runtime_error);
    // Invalid dflash_top_k (0 or non-integer)
    CHECK_THROWS_AS(ModelRegistry::from_json(R"({"models":{"m":{"path":"/tmp/m.gguf","dflash_top_k":0}}})"),
                    std::runtime_error);
    CHECK_THROWS_AS(ModelRegistry::from_json(R"({"models":{"m":{"path":"/tmp/m.gguf","dflash_top_k":-1}}})"),
                    std::runtime_error);
}

TEST_CASE("DFlash2 companion budget reservation carves out and releases cleanly to 0 (#402)") {
    m1infer::core::MemoryLedger ledger(13.5);
    REQUIRE(ledger.reserved_bytes() == 0);

    m1infer::core::DFlash2Config cfg;
    cfg.block_size = 6;
    cfg.d_model = 2816;
    cfg.n_layers = 5;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.swa_window = 512;
    cfg.target_layer_ids = {1, 8, 15, 22, 28};

    constexpr std::uint64_t kWeightsBytes = 568ULL * 1024ULL * 1024ULL;
    const auto est = m1infer::core::estimate_dflash2_companion_bytes(cfg, kWeightsBytes);
    CHECK(est.weights_bytes >= kWeightsBytes);
    CHECK(est.swa_kv_ring_bytes > 0);
    CHECK(est.tap_bytes > 0);
    CHECK(est.scratch_bytes > 0);
    CHECK(est.total_bytes() < ledger.ceiling_bytes());

    {
        m1infer::core::DFlash2CompanionBudgetReservation res;
        res.reserve(ledger, est);
        CHECK(res.active());
        CHECK(ledger.reserved_bytes() == res.total_reserved_bytes());
        CHECK(ledger.reserved_bytes() == est.total_bytes());
        CHECK(ledger.available_bytes() == ledger.ceiling_bytes() - est.total_bytes());
    }
    // Unload / RAII drop releases the full companion reservation to exactly 0 bytes.
    CHECK(ledger.reserved_bytes() == 0);
    CHECK(ledger.available_bytes() == ledger.ceiling_bytes());
}

TEST_CASE("PrefixAffinityQueue: Fifo policy strictly preserves enqueue order even with token LCP match (#436)") {
    using Queue = PrefixAffinityQueue;
    Queue q(4, Queue::Policy::Fifo);
    Queue::Ticket a, unrelated, better_lcp;
    REQUIRE(q.try_enqueue(tok_ids("base prompt"), a));
    REQUIRE(q.wait_turn_for(a, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    // Enqueue unrelated first, then a prompt that shares tokens with `a`.
    REQUIRE(q.try_enqueue(tok_ids("unrelated prompt"), unrelated));
    REQUIRE(q.try_enqueue(tok_ids("base prompt extension"), better_lcp));
    q.finish(a, tok_ids("base prompt"));
    // Under strict FIFO, `unrelated` must run before `better_lcp`.
    CHECK(q.wait_turn_for(better_lcp, std::chrono::milliseconds(15)) == Queue::WaitResult::Timeout);
    REQUIRE(q.wait_turn_for(unrelated, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    q.finish(unrelated, tok_ids("unrelated prompt"));
    REQUIRE(q.wait_turn_for(better_lcp, std::chrono::milliseconds(100)) == Queue::WaitResult::Chosen);
    q.finish(better_lcp, tok_ids("base prompt extension"));
    CHECK(q.depth() == 0);
    CHECK(q.active_count() == 0);
}

TEST_CASE("http: 3 overlapping requests execute in FIFO order and auto-spill/restore warm from PrefixStore (#436)") {
    const std::filesystem::path store_dir =
        std::filesystem::temp_directory_path() /
        ("m1infer_436_http_fifo_" + std::to_string(getpid()));
    std::filesystem::remove_all(store_dir);
    std::filesystem::create_directories(store_dir);

    {
    m1infer::core::PrefixStoreConfig scfg;
    scfg.store_dir = store_dir;
    scfg.max_bytes = 64ULL << 20;
    scfg.min_sync_flush_tokens = 256;
    scfg.min_async_write_tokens = 2048;
    scfg.io_threads = 1;
    scfg.use_nocache_io = false;
    m1infer::core::PrefixStore store(scfg);

    m1infer::core::PrefixStateConfig pcfg;
    pcfg.page_tokens = 256;
    pcfg.max_pool_pages = 2; // Tight budget: fits exactly one 512-token prefix.
    pcfg.kv_layers = 1;
    pcfg.opaque_layers = 0;
    pcfg.page_bytes_per_layer = 4096;
    pcfg.store = &store;
    pcfg.model_file_fingerprint = 0x4360ULL;
    m1infer::core::PrefixState prefix_state(std::move(pcfg));

    struct TurnRecord {
        std::string prompt_tag;
        bool restored = false;
        std::uint32_t cache_n = 0;
    };

    class TightPoolEngine final : public GenerationEngine {
    public:
        explicit TightPoolEngine(m1infer::core::PrefixState& ps) : ps_(ps) {}

        std::vector<std::int32_t> tokenize_prompt(const ModelEntry&, std::string_view text) override {
            // Stable deterministic 512-token vector keyed on tag.
            std::int32_t base = 1000;
            if (text.find("REQ_1") != std::string::npos) base = 1000;
            else if (text.find("REQ_2") != std::string::npos) base = 2000;
            else if (text.find("REQ_3") != std::string::npos) base = 3000;
            std::vector<std::int32_t> ids(512);
            for (int i = 0; i < 512; ++i) ids[i] = base + i;
            return ids;
        }
        std::string chat_template(const ModelEntry&) override { return {}; }
        std::uint32_t max_context_tokens(const ModelEntry&) override { return 4096; }
        std::uint32_t prompt_token_count(const ModelEntry& e, std::string_view text) override {
            return static_cast<std::uint32_t>(tokenize_prompt(e, text).size());
        }
        void load_model(const m1infer::core::ModelDescriptor&,
                        const std::function<void()>&) override {
            loaded_ = true;
        }
        void unload() override { loaded_ = false; }
        EngineStatus status() const override {
            EngineStatus st;
            st.loaded = loaded_;
            st.model_id = loaded_ ? "fake-model" : "";
            st.residency_mode = loaded_ ? "RAM-Resident" : "";
            return st;
        }
        std::size_t flush_prefix_state_on_shutdown() override { return 0; }

        GenerationResult generate(const ModelEntry& entry, std::string_view prompt,
                                  const ResolvedSampling&, std::uint32_t, std::uint64_t,
                                  const GenerationCallbacks& cbs) override {
            std::string tag = "OTHER";
            if (prompt.find("REQ_1") != std::string::npos) tag = "REQ_1";
            else if (prompt.find("REQ_2") != std::string::npos) tag = "REQ_2";
            else if (prompt.find("REQ_3") != std::string::npos) tag = "REQ_3";

            const auto ids = tokenize_prompt(entry, prompt);
            auto lease = ps_.acquire(ids, /*branch_id=*/1);
            if (!lease.active() || !lease.admitted()) {
                throw std::runtime_error("PrefixCache: physical page pool exhausted");
            }
            if (tag == "REQ_1" && !lease.restored_from_store()) {
                // Simulate holding turn 1 active long enough for REQ_2 and REQ_3 to queue behind it.
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                records_.push_back(TurnRecord{tag, lease.restored_from_store(), lease.cache_n()});
            }
            GenerationResult r;
            r.prompt_tokens = static_cast<std::uint32_t>(ids.size());
            r.timings.cache_n = lease.cache_n();
            r.timings.prompt_n = static_cast<std::int64_t>(ids.size()) - lease.cache_n();
            r.timings.predicted_n = 1;
            r.stop = StopKind::Stop;
            if (cbs.on_token) cbs.on_token("ok");
            lease.commit(ids);
            return r;
        }

        std::vector<TurnRecord> records() const {
            std::lock_guard<std::mutex> lock(mu_);
            return records_;
        }

    private:
        m1infer::core::PrefixState& ps_;
        bool loaded_ = true;
        mutable std::mutex mu_;
        std::vector<TurnRecord> records_;
    };

    auto engine = std::make_unique<TightPoolEngine>(prefix_state);
    auto* eng_ptr = engine.get();
    ServerConfig cfg;
    cfg.port = 0;
    cfg.log_level = LogLevel::Error;
    cfg.queue_max_depth = 8;
    cfg.queue_policy = PrefixAffinityQueue::Policy::Fifo;
    cfg.registry = ModelRegistry::from_json(
        R"({"models": {"fake-model": {"path": "/tmp/fake.gguf"}}})");
    cfg.preload_model = "fake-model";
    HttpServer server(std::move(cfg), std::move(engine));
    REQUIRE(server.start());
    const int port = server.actual_port();

    std::atomic<int> status[3]{0, 0, 0};
    auto send = [&](int idx, const char* tag) {
        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(10, 0);
        const std::string body =
            std::string(R"({"model":"fake-model","messages":[{"role":"user","content":")") +
            tag + R"("}]})";
        auto res = cli.Post("/v1/chat/completions", body, "application/json");
        status[idx].store(res ? res->status : -1);
    };

    std::thread t1(send, 0, "REQ_1");
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::thread t2(send, 1, "REQ_2");
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::thread t3(send, 2, "REQ_3");
    t1.join();
    t2.join();
    t3.join();

    CHECK(status[0].load() == 200);
    CHECK(status[1].load() == 200);
    CHECK(status[2].load() == 200);

    auto recs = eng_ptr->records();
    REQUIRE(recs.size() == 3);
    CHECK(recs[0].prompt_tag == "REQ_1");
    CHECK(recs[1].prompt_tag == "REQ_2");
    CHECK(recs[2].prompt_tag == "REQ_3");

    // Returning to REQ_1 restores warm from PrefixStore.
    send(0, "REQ_1");
    CHECK(status[0].load() == 200);
    recs = eng_ptr->records();
    REQUIRE(recs.size() == 4);
    CHECK(recs[3].prompt_tag == "REQ_1");
    CHECK(recs[3].restored);
    CHECK(recs[3].cache_n == 512);

    server.shutdown();
    }
    std::error_code ec;
    std::filesystem::remove_all(store_dir, ec);
}

} // namespace
