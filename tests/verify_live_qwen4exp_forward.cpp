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
//   Q4EXP_METAL=1    run the Metal Expert-Streamed runner (#82/#83/#86) instead
//                    of the CPU tracer. The CPU tracer stays the reference
//                    oracle; both write the same logits file layout.
//   Q4EXP_STEP=1     feed the ids one at a time on one state (Warm Prefix Turn)
//                    and write one logits vector per step.
//   Q4EXP_GEN=N      greedy-decode N tokens after the prompt, writing the
//                    prompt logits and then each generated step's logits.
//   Q4EXP_KV_F16=1   round K/V through F16 on append (an F16 KV cache).
//                    The Metal runner uses F16 KV by default; Q4EXP_KV_Q8=1
//                    selects Q8_0 for it instead.
//   Q4EXP_COMPARE=<oracle.bin>
//                    after writing, compare every step against an oracle
//                    logits file from the other runner: greedy top-1 exact
//                    match and per-step logit cosine (the #88 gate is 0.999,
//                    or 0.9999 with F16 KV).
//
// Metal timings are printed for the cold prefill and for the decode steps, so
// Q4EXP_GEN=32 on the Expert-Streamed runner is the Qwen4 decode measurement.

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/qwen4exp_metal_runner.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

std::uint32_t top1(const std::vector<float>& logits) {
    std::uint32_t best = 0;
    for (std::uint32_t j = 1; j < logits.size(); ++j)
        if (logits[j] > logits[best]) best = j;
    return best;
}

void write_vec(std::ostream& out, const std::vector<float>& logits) {
    out.write(reinterpret_cast<const char*>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

int compare_with_oracle(const std::string& out_path, const std::string& oracle_path,
                        std::size_t vocab) {
    std::ifstream o(oracle_path, std::ios::binary);
    if (!o) {
        std::cerr << "cannot open oracle logits " << oracle_path << "\n";
        return 2;
    }
    std::ifstream m(out_path, std::ios::binary);
    if (!m) {
        std::cerr << "cannot open measured logits " << out_path << "\n";
        return 2;
    }
    std::vector<float> ov(vocab), mv(vocab);
    std::size_t steps = 0, top1_match = 0;
    double min_cos = 1.0;
    while (o.read(reinterpret_cast<char*>(ov.data()),
                  static_cast<std::streamsize>(vocab * sizeof(float))) &&
           m.read(reinterpret_cast<char*>(mv.data()),
                  static_cast<std::streamsize>(vocab * sizeof(float)))) {
        const auto ot = top1(ov);
        const auto mt = top1(mv);
        const double c = cosine(ov, mv);
        min_cos = std::min(min_cos, c);
        if (ot == mt) ++top1_match;
        std::cout << "compare " << steps << " oracle_top1=" << ot << " metal_top1=" << mt
                  << " match=" << (ot == mt ? 1 : 0) << " cosine=" << c << "\n";
        ++steps;
    }
    if (steps == 0) {
        std::cerr << "no comparable logits (oracle and measured sizes differ)\n";
        return 2;
    }
    std::cout << "parity: steps=" << steps << " top1_match=" << top1_match << "/" << steps
              << " min_cosine=" << min_cos << "\n";
    return top1_match == steps ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.gguf> <token-ids.txt> <logits-out.bin> [max_tokens]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string ids_path = argv[2];
    const std::string out_path = argv[3];
    const bool metal_runner = std::getenv("Q4EXP_METAL") != nullptr;
    const bool step_mode = std::getenv("Q4EXP_STEP") != nullptr;
    const char* gen_env = std::getenv("Q4EXP_GEN");
    const int n_gen = gen_env != nullptr ? std::atoi(gen_env) : -1;
    const char* compare_env = std::getenv("Q4EXP_COMPARE");
    const std::string compare_path = compare_env != nullptr ? compare_env : "";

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

        // One generic driver over either runner: `cold` evaluates a span from
        // an empty state, `step` continues the state one token at a time, and
        // `length` is the state's current token count. It writes exactly the
        // same logits layout for both runners, so the oracle comparison is
        // runner-agnostic.
        auto drive = [&](auto&& cold, auto&& step, auto&& length, bool timed) {
            std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            std::size_t decode_steps = 0;
            if (step_mode) {
                // One token at a time on the same state: the warm-prefix path.
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto logits = step(ids[i], length());
                    const auto t1 = std::chrono::steady_clock::now();
                    decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    ++decode_steps;
                    write_vec(out, logits);
                    const auto best = top1(logits);
                    std::cout << "step " << i << " top1=" << best
                              << " logit=" << logits[best] << "\n";
                }
            } else if (n_gen >= 0) {
                const auto t0 = std::chrono::steady_clock::now();
                auto logits = cold(ids);
                const auto t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                write_vec(out, logits);
                for (int i = 0; i < n_gen; ++i) {
                    const auto best = top1(logits);
                    std::cout << "gen " << i << " id=" << best << "\n";
                    const auto d0 = std::chrono::steady_clock::now();
                    logits = step(static_cast<std::int32_t>(best), length());
                    const auto d1 = std::chrono::steady_clock::now();
                    decode_ms += std::chrono::duration<double, std::milli>(d1 - d0).count();
                    ++decode_steps;
                    write_vec(out, logits);
                }
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                const auto logits = cold(ids);
                const auto t1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::vector<std::uint32_t> order(logits.size());
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                                  [&](std::uint32_t a, std::uint32_t b) {
                                      return logits[a] > logits[b];
                                  });
                std::cout << "tokens=" << ids.size() << " vocab=" << logits.size()
                          << " state=" << length() << "\n";
                for (int i = 0; i < 10; ++i) {
                    std::cout << "  top" << i << ": id=" << order[i]
                              << " logit=" << logits[order[i]] << "\n";
                }
                write_vec(out, logits);
            }
            if (!out) {
                std::cerr << "failed to write " << out_path << "\n";
                return 1;
            }
            if (timed) {
                if (prefill_ms > 0.0) {
                    std::cout << "prefill: " << ids.size() << " tokens in " << prefill_ms
                              << " ms = " << (ids.size() * 1000.0 / prefill_ms) << " tok/s\n";
                }
                if (decode_steps > 0) {
                    std::cout << "decode: " << decode_steps << " steps in " << decode_ms
                              << " ms = " << (decode_steps * 1000.0 / decode_ms) << " tok/s\n";
                }
            }
            std::cout << "wrote " << out_path << "\n";
            return 0;
        };

        int rc = 0;
        std::size_t vocab = 0;
        if (metal_runner) {
            using namespace m1infer::core;
            const auto pack = m1infer::weights::WeightPack::open(model_path);
            MemoryLedger ledger(13.5);
            ExpertStreamedLoadOptions lopts;
            // The PLE table is streamed by the runner; never pin it dense.
            lopts.skip_dense_tensor = [](std::string_view name) {
                return name == "per_layer_token_embd.weight";
            };
            auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
            Qwen4ExpMetalRunnerOptions ropts;
            ropts.max_chunk_tokens = 32;
            ropts.kv_type = std::getenv("Q4EXP_KV_Q8") != nullptr
                                ? m1infer::metal::KvQuantType::Q8_0
                                : m1infer::metal::KvQuantType::F16;
            Qwen4ExpMetalRunner runner(pool, &ledger, ropts);
            auto state = runner.create_state(max_tokens + 16u, ropts.kv_type);
            vocab = runner.config().vocab_size;
            auto cold = [&](const std::vector<std::int32_t>& in) {
                return runner.eval_logits_f32(in, state, 0);
            };
            auto step = [&](std::int32_t id, std::uint32_t pos) {
                return runner.eval_logits_f32(std::span<const std::int32_t>(&id, 1), state, pos);
            };
            auto length = [&]() { return static_cast<std::uint32_t>(state.tokens.size()); };
            rc = drive(cold, step, length, /*timed=*/true);
            runner.prefix_pool().release();
            pool.unload();
            // The state still owns its standalone buffers here; this is
            // informational, not a gate (rotation/unload checks zero).
            std::cout << "ledger_reserved_after_release=" << ledger.reserved_bytes() << "\n";
        } else {
            using namespace m1infer::core;
            const auto gguf = m1infer::weights::GgufFile::open(model_path);
            const Qwen4ExpRunner runner(gguf);
            auto state = runner.create_forward_state(max_tokens);
            state.kv_f16 = std::getenv("Q4EXP_KV_F16") != nullptr;
            vocab = runner.config().vocab_size;
            auto cold = [&](const std::vector<std::int32_t>& in) {
                return runner.eval_logits_f32(in, state, 0);
            };
            auto step = [&](std::int32_t id, std::uint32_t pos) {
                return runner.eval_logits_f32(std::span<const std::int32_t>(&id, 1), state, pos);
            };
            auto length = [&]() { return state.n_tokens; };
            rc = drive(cold, step, length, /*timed=*/false);
        }
        if (rc == 0 && !compare_path.empty() && vocab > 0) {
            rc = compare_with_oracle(out_path, compare_path, vocab);
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
