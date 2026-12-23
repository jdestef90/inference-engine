#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace m1infer::weights;

// GPT-2 byte -> UTF-8 token string (the vocabulary's byte alphabet).
std::string gpt2_byte_to_utf8(std::uint8_t b) {
    std::uint32_t cp = b;
    if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))) {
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

struct GgufWriter {
    std::vector<std::uint8_t> buf;
    std::uint64_t kv_count = 0;

    template <typename T>
    void raw(const T& v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    void str(std::string_view s) {
        raw<std::uint64_t>(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void header(std::uint64_t tensors, std::uint64_t kvs) {
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        raw<std::uint32_t>(3);
        raw<std::uint64_t>(tensors);
        raw<std::uint64_t>(kvs);
    }
    void kv_string(std::string_view key, std::string_view val) {
        ++kv_count;
        str(key);
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::String));
        str(val);
    }
    void kv_u32(std::string_view key, std::uint32_t val) {
        ++kv_count;
        str(key);
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::Uint32));
        raw<std::uint32_t>(val);
    }
    void kv_string_array(std::string_view key, const std::vector<std::string>& vals) {
        ++kv_count;
        str(key);
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::Array));
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::String));
        raw<std::uint64_t>(vals.size());
        for (const auto& v : vals) str(v);
    }
    void kv_i32_array(std::string_view key, const std::vector<std::int32_t>& vals) {
        ++kv_count;
        str(key);
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::Array));
        raw<std::uint32_t>(static_cast<std::uint32_t>(GgufKvType::Int32));
        raw<std::uint64_t>(vals.size());
        for (const auto v : vals) raw<std::int32_t>(v);
    }
};

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(std::string_view name, const std::vector<std::uint8_t>& data) {
        path = std::filesystem::temp_directory_path() / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct SyntheticVocab {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    std::vector<std::string> merges;
};

// 256 byte tokens, then merged tokens:
//   256 "he", 257 "ll", 258 "hell", 259 "hello",
//   260 "e" + combining acute (U+0301).
SyntheticVocab make_vocab() {
    SyntheticVocab v;
    for (int b = 0; b < 256; ++b) {
        v.tokens.push_back(gpt2_byte_to_utf8(static_cast<std::uint8_t>(b)));
        v.types.push_back(static_cast<std::int32_t>(TokenType::Normal));
    }
    const std::string mark = gpt2_byte_to_utf8(0xCC) + gpt2_byte_to_utf8(0x81);
    for (const std::string& t : std::vector<std::string>{"he", "ll", "hell", "hello", "e" + mark}) {
        v.tokens.push_back(t);
        v.types.push_back(static_cast<std::int32_t>(TokenType::Normal));
    }
    v.merges = {"h e", "l l", "he ll", "hell o"};
    v.merges.push_back(std::string("e ") + gpt2_byte_to_utf8(0xCC));
    v.merges.push_back(std::string("e") + gpt2_byte_to_utf8(0xCC) + " " +
                       gpt2_byte_to_utf8(0x81));
    return v;
}

std::vector<std::uint8_t> make_tokenizer_gguf(const SyntheticVocab& v,
                                             std::string_view pre) {
    GgufWriter w;
    w.header(0, 0);
    w.kv_string("general.architecture", "qwen4exp");
    w.kv_string("tokenizer.ggml.model", "gpt2");
    if (!pre.empty()) w.kv_string("tokenizer.ggml.pre", pre);
    w.kv_string_array("tokenizer.ggml.tokens", v.tokens);
    w.kv_i32_array("tokenizer.ggml.token_type", v.types);
    w.kv_string_array("tokenizer.ggml.merges", v.merges);
    w.kv_u32("tokenizer.ggml.eos_token_id", 2);
    // Patch the header's KV count now that every entry is written.
    std::memcpy(w.buf.data() + 4 + 4 + 8, &w.kv_count, sizeof(w.kv_count));
    // No tensors: the data section is empty but must still start inside the
    // file, so pad the header to the 32-byte alignment the reader expects.
    while (w.buf.size() % 32 != 0) w.buf.push_back(0);
    return w.buf;
}

Qwen35Tokenizer open_tokenizer(const TempFile& file) {
    const auto gguf = GgufFile::open(file.path);
    return Qwen35Tokenizer::from_gguf(gguf);
}

} // namespace

TEST_CASE("qwen4 tokenizer metadata selects the qwen4 pre-tokenizer") {
    const auto vocab = make_vocab();
    TempFile qwen4("m1infer_qwen4_tok.gguf", make_tokenizer_gguf(vocab, "qwen4"));
    TempFile legacy("m1infer_qwen35_tok.gguf", make_tokenizer_gguf(vocab, "qwen35"));

    const auto tok4 = open_tokenizer(qwen4);
    const auto tok35 = open_tokenizer(legacy);
    CHECK(tok4.pre_tokenizer() == Qwen35Tokenizer::PreTokenizer::Qwen4);
    CHECK(tok4.ignore_merges());
    CHECK(tok35.pre_tokenizer() == Qwen35Tokenizer::PreTokenizer::Qwen35);
    CHECK_FALSE(tok35.ignore_merges());
}

TEST_CASE("qwen4 tokenizer produces the reference tokenization for fixed prompts") {
    const auto vocab = make_vocab();
    TempFile file("m1infer_qwen4_tok_prompts.gguf", make_tokenizer_gguf(vocab, "qwen4"));
    const auto tok = open_tokenizer(file);

    // "hello" is one merged token; " world" is a letter run with a leading
    // space prefix, so the space joins the run and each byte stays a token.
    CHECK(tok.encode("hello world", false) ==
          std::vector<std::int32_t>{259, 32, 119, 111, 114, 108, 100});
    // Digits split one at a time (\p{N}).
    CHECK(tok.encode("12 34", false) == std::vector<std::int32_t>{49, 50, 32, 51, 52});
    // Punctuation attaches to a preceding space and swallows trailing newlines.
    CHECK(tok.encode("hi!!\n\n", false) ==
          std::vector<std::int32_t>{104, 105, 33, 33, 10, 10});
    // Round-trip is lossless.
    const std::string text = "hello world 12 34!!\n";
    CHECK(tok.decode(tok.encode(text, false)) == text);
}

TEST_CASE("qwen4 pre-tokenizer keeps combining marks in a letter run; qwen35 does not") {
    const auto vocab = make_vocab();
    TempFile qwen4("m1infer_qwen4_tok_marks.gguf", make_tokenizer_gguf(vocab, "qwen4"));
    TempFile legacy("m1infer_qwen35_tok_marks.gguf", make_tokenizer_gguf(vocab, "qwen35"));
    const std::string text = "e\xCC\x81"; // e + U+0301 COMBINING ACUTE ACCENT

    // qwen4: one pre-token, matched whole (ignore_merges) -> the 260 token.
    CHECK(open_tokenizer(qwen4).encode(text, false) == std::vector<std::int32_t>{260});
    // qwen35: the mark is not a letter, so it starts a punctuation piece.
    CHECK(open_tokenizer(legacy).encode(text, false) ==
          std::vector<std::int32_t>{101, 204, 129});
}

TEST_CASE("qwen2 pre-tokenizer (Qwen3-Next) keeps the qwen35 no-marks rules") {
    // Decision for ticket #200: tokenizer.ggml.pre = "qwen2" (Qwen3-Next) maps
    // to the existing qwen35 rules, matching llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN2
    // (a combining mark is not part of a letter run). No separate variant.
    const auto vocab = make_vocab();
    TempFile qwen2("m1infer_qwen2_tok.gguf", make_tokenizer_gguf(vocab, "qwen2"));
    const auto tok = open_tokenizer(qwen2);
    CHECK(tok.pre_tokenizer() == Qwen35Tokenizer::PreTokenizer::Qwen35);
    CHECK_FALSE(tok.ignore_merges());

    const std::string text = "e\xCC\x81"; // e + U+0301 COMBINING ACUTE ACCENT
    CHECK(tok.encode(text, false) == std::vector<std::int32_t>{101, 204, 129});
}
