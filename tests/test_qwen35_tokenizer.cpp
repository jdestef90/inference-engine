#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen35_tokenizer.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace m1infer::core;

// Builds a minimal GPT-2 byte-level vocab containing all 256 single-byte
// tokens + merged tokens + special tokens.
std::string gpt2_byte_to_utf8(std::uint8_t b) {
    std::uint32_t cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
        // Compute sequential offset among the 68 non-printable/control bytes
        std::uint32_t offset = 0;
        for (int i = 0; i < b; ++i) {
            if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))) {
                ++offset;
            }
        }
        cp = 256 + offset;
    }
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

Qwen35Tokenizer make_synthetic_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;

    // 0..255: byte tokens
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(gpt2_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(static_cast<std::int32_t>(TokenType::Normal));
    }

    // 256..260: merged tokens
    tokens.push_back("he");   // 256
    types.push_back(1);
    tokens.push_back("ll");   // 257
    types.push_back(1);
    tokens.push_back("hell"); // 258
    types.push_back(1);
    tokens.push_back("hello");// 259
    types.push_back(1);
    tokens.push_back("\xC4\xA0w"); // 260: "Ġw"
    types.push_back(1);

    // 261..262: special tokens
    tokens.push_back("<|im_start|>"); // 261 (Control)
    types.push_back(static_cast<std::int32_t>(TokenType::Control));
    tokens.push_back("<|im_end|>");   // 262 (Control)
    types.push_back(static_cast<std::int32_t>(TokenType::Control));

    std::vector<std::string> merges = {
        "h e",
        "l l",
        "he ll",
        "hell o",
        "\xC4\xA0 w",
    };

    return Qwen35Tokenizer(std::move(tokens), std::move(types), std::move(merges),
                           -1, 262, -1, false);
}

} // namespace

TEST_CASE("Qwen35Tokenizer encodes and decodes BPE merges, special tokens, and Unicode byte fallback") {
    auto tok = make_synthetic_tokenizer();

    SUBCASE("BPE merge priority") {
        const auto ids = tok.encode("hello");
        CHECK(ids == std::vector<std::int32_t>{259});
        CHECK(tok.decode(ids) == "hello");
    }

    SUBCASE("special chat tokens are matched verbatim and skipped when requested") {
        const std::string prompt = "<|im_start|>hello<|im_end|>";
        const auto ids = tok.encode(prompt, true);
        CHECK(ids == std::vector<std::int32_t>{261, 259, 262});
        CHECK(tok.decode(ids, false) == prompt);
        CHECK(tok.decode(ids, true) == "hello");
    }

    SUBCASE("Unicode multi-byte UTF-8 and digits round-trip via byte fallback") {
        const std::string text = "hello w12 \xF0\x9F\x9A\x80"; // "hello w12 🚀"
        const auto ids = tok.encode(text);
        CHECK(ids.size() > 3);
        // '1' and '2' must be split into single digits (qwen35 \p{N} rule)
        CHECK(tok.decode(ids) == text);
    }
}
