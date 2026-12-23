// Verification of the Qwen3-Next tokenizer against llama.cpp's reference
// tokenizer on the real Qwen3-Next GGUF. Registered with ctest but skips
// (exit code 77) when the 42.8 GB model is absent, so it runs where it exists.
//
//   ./build/tests/verify_live_qwen3next_tokenizer [model.gguf]
//
// The Qwen3-Next GGUF declares tokenizer.ggml.pre = "qwen2"; this binary pins
// the recorded decision that "qwen2" uses the existing qwen35 (no combining
// marks in a letter run) pre-tokenizer rules.

#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// ctest SKIP_RETURN_CODE convention (see tests/CMakeLists.txt).
constexpr int kSkipReturnCode = 77;

struct Case {
    const char* prompt;
    std::vector<std::int32_t> expected;
};

constexpr const char* kDefaultModel =
    "/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/"
    "Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf";

} // namespace

int main(int argc, char** argv) {
    const std::string model = argc > 1 ? argv[1] : kDefaultModel;
    if (::access(model.c_str(), R_OK) != 0) {
        std::fprintf(stderr, "skip: model not found at %s\n", model.c_str());
        return kSkipReturnCode;
    }
    try {
        const auto gguf = m1infer::weights::GgufFile::open(model);
        const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_gguf(gguf);
        if (tokenizer.pre_tokenizer() !=
            m1infer::core::Qwen35Tokenizer::PreTokenizer::Qwen35) {
            std::fprintf(stderr, "expected tokenizer.ggml.pre=qwen2 to use the qwen35 rules\n");
            return 1;
        }

        // Reference ids from llama.cpp's tokenizer (llama-tokenize --ids).
        const std::vector<Case> cases = {
            {"Hello, world!", {9707, 11, 1879, 0}},
            {"I'm sure we'll've finished by then.",
             {40, 2776, 2704, 582, 3278, 3003, 8060, 553, 1221, 13}},
            {"def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
             {750, 15801, 1445, 25, 526, 8, 1464, 526, 510, 262, 470, 308, 421, 308, 2651, 220,
              16, 770, 15801, 1445, 481, 220, 16, 8, 488, 15801, 1445, 481, 220, 17, 340}},
            {"\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF\xE4\xB8\x96\xE7\x95\x8C"
             "\xE3\x80\x81\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
             {89015, 99489, 5373, 108386, 3837, 99489}},
            {"caf\xC3\xA9 r\xC3\xA9sum\xC3\xA9 na\xC3\xAFve",
             {924, 58858, 9333, 1242, 963, 94880, 586}},
            {"e\xCC\x81 combining", {68, 53839, 34171}}, // e + U+0301
            {"1234567890 3.14159 0xFF",
             {16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 220, 18, 13, 16, 19, 16, 20, 24, 220, 15,
              9264}},
            {"  multiple   spaces and\ttab", {220, 5248, 256, 12621, 323, 58149}},
            {"\xF0\x9F\x9A\x80 emoji \xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD",
             {145836, 42365, 61804, 235, 145375}},
        };

        std::size_t mismatches = 0;
        for (const auto& c : cases) {
            const std::string prompt = c.prompt;
            const auto ids = tokenizer.encode(prompt, /*parse_special=*/true);
            const bool decoded_ok =
                tokenizer.decode(ids, /*skip_special_tokens=*/false) == prompt;
            const bool ok = ids == c.expected && decoded_ok;
            if (!ok) {
                ++mismatches;
                std::printf("FAIL prompt=\"%s\"\n  got     [", prompt.c_str());
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    std::printf("%s%d", i ? ", " : "", ids[i]);
                }
                std::printf("]\n  expected [");
                for (std::size_t i = 0; i < c.expected.size(); ++i) {
                    std::printf("%s%d", i ? ", " : "", c.expected[i]);
                }
                std::printf("] roundtrip=%d\n", static_cast<int>(decoded_ok));
            } else {
                std::printf("ok   prompt=\"%s\" n_tokens=%zu\n", prompt.c_str(), ids.size());
            }
        }
        if (mismatches != 0) {
            std::printf("FAIL %zu/%zu prompts mismatched\n", mismatches, cases.size());
            return 1;
        }
        std::printf("PASS %zu/%zu prompts match the reference tokenizer\n", cases.size(),
                    cases.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
