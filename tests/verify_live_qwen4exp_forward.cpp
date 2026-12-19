// On-demand live verification of the full qwen4exp forward against the real
// two-shard Qwen4-35B-A3B GGUF. NOT registered with ctest: it needs the 30+ GiB
// model on disk.
//
//   verify_live_qwen4exp_forward <model.gguf> <token-ids.txt> <logits-out.bin> [max_tokens]
//
// The token id file is whitespace-separated ints (llama-tokenize --ids). The
// binary prints the top candidates and writes full-vocabulary FP32 logits for
// the last token, for comparison with the baseline engine's logits.
//
// Optional modes (environment):
//   Q4EXP_STEP=1     feed the ids one at a time on one state (Warm Prefix Turn)
//                    and write one logits vector per step.
//   Q4EXP_GEN=N      greedy-decode N tokens after the prompt, writing the
//                    prompt logits and then each generated step's logits.
//   Q4EXP_KV_F16=1   round K/V through F16 on append (an F16 KV cache).

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/gguf.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <token-ids.txt> <logits-out.bin> [max_tokens]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string ids_path = argv[2];
    const std::string out_path = argv[3];

    try {
        std::vector<std::int32_t> ids;
        {
            std::ifstream in(ids_path);
            if (!in) {
                std::cerr << "cannot open token id file " << ids_path << "\n";
                return 2;
            }
            std::int64_t v;
            while (in >> v) ids.push_back(static_cast<std::int32_t>(v));
        }
        if (ids.empty()) {
            std::cerr << "no token ids in " << ids_path << "\n";
            return 2;
        }
        const std::uint32_t max_tokens =
            argc > 4 ? static_cast<std::uint32_t>(std::stoul(argv[4]))
                     : static_cast<std::uint32_t>(ids.size());

        const auto gguf = m1infer::weights::GgufFile::open(model_path);
        const m1infer::core::Qwen4ExpRunner runner(gguf);
        auto state = runner.create_forward_state(max_tokens);
        state.kv_f16 = std::getenv("Q4EXP_KV_F16") != nullptr;

        auto write = [&](std::ostream& out, const std::vector<float>& logits) {
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
        };
        auto top1 = [](const std::vector<float>& logits) {
            std::uint32_t best = 0;
            for (std::uint32_t j = 1; j < logits.size(); ++j)
                if (logits[j] > logits[best]) best = j;
            return best;
        };

        if (std::getenv("Q4EXP_STEP")) {
            // One token at a time on the same state: the warm-prefix path.
            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const std::int32_t one = ids[i];
                const auto logits = runner.eval_logits_f32(
                    std::span<const std::int32_t>(&one, 1), state, state.n_tokens);
                write(out, logits);
                const auto best = top1(logits);
                std::cout << "step " << i << " top1=" << best
                          << " logit=" << logits[best] << "\n";
            }
            std::cout << "wrote " << out_path << "\n";
            return 0;
        }

        if (const char* gen = std::getenv("Q4EXP_GEN")) {
            // Greedy decode N tokens on top of the prompt. Every step after the
            // prompt is a Warm Prefix Turn on the same state.
            const int n_gen = std::atoi(gen);
            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            auto logits = runner.eval_logits_f32(ids, state, 0);
            write(out, logits);
            for (int i = 0; i < n_gen; ++i) {
                const auto best = top1(logits);
                std::cout << "gen " << i << " id=" << best << "\n";
                const std::int32_t one = static_cast<std::int32_t>(best);
                logits = runner.eval_logits_f32_warm(std::span<const std::int32_t>(&one, 1), state);
                write(out, logits);
            }
            std::cout << "wrote " << out_path << " state=" << state.n_tokens << "\n";
            return 0;
        }

        const auto logits = runner.eval_logits_f32(ids, state, 0);
        std::vector<std::uint32_t> order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                          [&](std::uint32_t a, std::uint32_t b) {
                              return logits[a] > logits[b];
                          });
        std::cout << "tokens=" << ids.size() << " vocab=" << logits.size()
                  << " state=" << state.n_tokens << "\n";
        for (int i = 0; i < 10; ++i) {
            std::cout << "  top" << i << ": id=" << order[i]
                      << " logit=" << logits[order[i]] << "\n";
        }

        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        write(out, logits);
        if (!out) {
            std::cerr << "failed to write " << out_path << "\n";
            return 1;
        }
        std::cout << "wrote " << out_path << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
