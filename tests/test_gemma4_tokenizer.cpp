#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/gemma4_tokenizer.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;

Gemma4Tokenizer make_synthetic_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    auto push = [&](const std::string& t, std::int32_t ty) {
        tokens.push_back(t);
        types.push_back(ty);
        return static_cast<std::int32_t>(tokens.size() - 1);
    };
    push("<pad>", 3);                    // 0
    push("<eos>", 3);                    // 1
    push("<bos>", 3);                    // 2
    push("<unk>", 2);                    // 3
    push("<|channel>", 3);               // 4
    push("<channel|>", 3);               // 5
    push("<|tool_call>", 4);             // 6
    push("<tool_call|>", 4);             // 7
    push("<|\"|>", 4);                    // 8
    push("<|turn>", 3);                  // 9
    push("<turn|>", 3);                  // 10
    for (int b = 0; b < 256; ++b) {      // 11..266 byte tokens
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        push(buf, 6);
    }
    push("\n", 1);                       // 267
    push("\n\n", 1);                     // 268
    push("h", 1);
    push("i", 1);
    push("a", 1);
    push("b", 1);
    push("t", 1);
    push("h", 1);                        // (dup intentionally shadowed by first)
    push("\xE2\x96\x81", 1);             // "▁"
    push("\xC3\xA9", 1);                 // "é"
    push("hi", 1);
    push("thought", 1);
    push("hello", 1);
    push("\xE2\x96\x81hello", 1);        // "▁hello"
    push("\xE2\x96\x81hi", 1);           // "▁hi"
    push("there", 1);
    push("\xE2\x96\x81there", 1);        // "▁there"
    push("he", 1);
    push("ll", 1);
    push("hell", 1);

    std::vector<std::string> merges = {
        "h i",
        "he ll",
        "hell o",
        "\xE2\x96\x81 hi",
        "\xE2\x96\x81 there",
        "\n \n",
        "h e",
        "l l",
    };
    return Gemma4Tokenizer(std::move(tokens), std::move(types), std::move(merges),
                           /*bos=*/2, /*eos=*/1, /*pad=*/0, /*unk=*/3, /*add_bos=*/false);
}

} // namespace

TEST_CASE("Gemma4Tokenizer SentencePiece BPE encoding and decoding") {
    auto tok = make_synthetic_tokenizer();

    SUBCASE("metaspace: leading and inner spaces become U+2581 tokens") {
        const auto ids = tok.encode(" hello", true);
        CHECK(ids.size() == 1);
        CHECK(tok.id_to_token(ids[0]) == "\xE2\x96\x81hello");
        CHECK(tok.decode(ids) == " hello");
        const auto ids2 = tok.encode("hi there", true);
        CHECK(tok.decode(ids2) == "hi there");
    }

    SUBCASE("BPE merges apply in rank order over codepoints") {
        const auto ids = tok.encode("hello", true);
        CHECK(ids.size() == 1);
        CHECK(tok.decode(ids) == "hello");
    }

    SUBCASE("special tokens split verbatim and are skipped on request") {
        const auto ids = tok.encode("<|channel>thought", true);
        REQUIRE(ids.size() >= 2);
        CHECK(ids[0] == 4);
        CHECK(tok.decode(ids, false) == "<|channel>thought");
        CHECK(tok.decode(ids, true) == "thought");
    }

    SUBCASE("byte fallback for codepoints missing from vocab round-trips") {
        const std::string text = "a\xF0\x9F\x9A\x80" "b"; // a<rocket>b, rocket not a token
        const auto ids = tok.encode(text, true);
        CHECK(tok.decode(ids) == text);
        // first tokens are 'a' then four byte tokens for the rocket
        REQUIRE(ids.size() >= 5);
        CHECK(ids[0] == tok.token_to_id("a"));
        CHECK(ids[1] == tok.token_to_id("<0xF0>"));
        CHECK(ids[4] == tok.token_to_id("<0x80>"));
    }

    SUBCASE("newline runs are their own pre-tokenizer pieces") {
        const auto ids = tok.encode("a\n\nb", true);
        CHECK(tok.decode(ids) == "a\n\nb");
        REQUIRE(ids.size() == 3);
        CHECK(tok.id_to_token(ids[1]) == "\n\n");
    }

    SUBCASE("add_bos_token prepends bos when enabled") {
        std::vector<std::string> tokens = {"<bos>", "a"};
        std::vector<std::int32_t> types = {3, 1};
        Gemma4Tokenizer t(tokens, types, {}, 0, -1, -1, -1, true);
        const auto ids = t.encode("a", true);
        CHECK(ids == std::vector<std::int32_t>{0, 1});
    }
}
