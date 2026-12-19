// On-demand verification of the qwen4 pre-tokenizer against llama.cpp's
// reference tokenizer on the real Qwen4-35B-A3B GGUF. Not registered with
// ctest: it needs the real model on disk.
//
//   ./build/tests/verify_live_qwen4_tokenizer [model.gguf]

#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* prompt;
    std::vector<std::int32_t> expected;
};

constexpr const char* kDefaultModel =
    "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
    "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf";

} // namespace

int main(int argc, char** argv) {
    const std::string model = argc > 1 ? argv[1] : kDefaultModel;
    try {
        const auto gguf = m1infer::weights::GgufFile::open(model);
        const auto tokenizer = m1infer::core::Qwen35Tokenizer::from_gguf(gguf);
        if (tokenizer.pre_tokenizer() !=
            m1infer::core::Qwen35Tokenizer::PreTokenizer::Qwen4) {
            std::fprintf(stderr, "expected the qwen4 pre-tokenizer\n");
            return 1;
        }

        // Reference ids from llama.cpp's tokenizer (llama-tokenize --ids).
        const std::vector<Case> cases = {
            {"Hello, world!", {9419, 11, 1814, 0}},
            {"The quick brown fox jumps over the lazy dog.",
             {760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13}},
            {"def main():\n    return 42\n",
             {727, 1822, 4406, 198, 262, 460, 220, 19, 17, 198}},
            {"  multiple   spaces and\tmore\n",
             {220, 5081, 256, 12258, 321, 2041, 451, 198}},
            {"e\xCC\x81 combining", {68, 52033, 33041}}, // e + U+0301
            {"\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x8C\xE4\xB8\x96\xE7\x95\x8C",
             {109266, 3709, 96748}},
            {"Qwen4 test: 1234567890 + (a-b)/c = 42?? \xE4\xBD\xA0\xE5\xA5\xBD",
             {48, 16451, 19, 1228, 25, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 478, 318, 64,
              1402, 5443, 66, 283, 220, 19, 17, 7403, 220, 109266}},
        };

        std::size_t mismatches = 0;
        for (const auto& c : cases) {
            const std::string prompt = c.prompt;
            const auto ids = tokenizer.encode(prompt, /*parse_special=*/true);
            const bool decoded_ok = tokenizer.decode(ids, /*skip_special_tokens=*/false) == prompt;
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
