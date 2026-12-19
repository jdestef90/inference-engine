// On-demand live verification against the real two-shard Qwen4-35B-A3B
// GGUF. NOT registered with ctest: it needs the 30+ GiB model on disk.
//
// It binds the split GGUF without merging shards, prints per-layer expert
// layouts, then executes one SSM layer twice (runner and independent CPU
// reference) from the same weights and compares the results.

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string_view type_name(m1infer::weights::GgmlType t) {
    return m1infer::weights::to_string(t);
}

float synth_value(std::uint64_t idx) {
    std::uint32_t h = static_cast<std::uint32_t>(idx * 2654435761u + 0x9e3779b9u);
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return (static_cast<float>(h % 2001u) / 1000.0f - 1.0f) * 0.1f;
}

} // namespace

int main(int argc, char** argv) {
    const std::string path =
        (argc > 1)
            ? argv[1]
            : "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
              "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf";
    try {
        const auto gguf = m1infer::weights::GgufFile::open(path);
        std::cout << "arch=" << gguf.architecture() << " shards=" << gguf.shard_count()
                  << " tensors=" << gguf.tensors().size() << "\n";

        const m1infer::core::Qwen4ExpWeights w = m1infer::core::Qwen4ExpWeights::bind(gguf);
        const auto& cfg = w.config();
        std::cout << "layers=" << cfg.n_layers << " d_model=" << cfg.d_model
                  << " experts=" << cfg.n_experts << " top_k=" << cfg.top_k_experts
                  << " hc=" << cfg.hyper_connection_count
                  << " low_rank=" << cfg.hyper_connection_low_rank
                  << " full_attention=" << cfg.full_attention_count() << "\n";

        if (const auto* ple = w.find("per_layer_token_embd.weight")) {
            std::cout << "PLE table shard=" << ple->shard << " dims=[" << ple->dims[0] << ","
                      << ple->dims[1] << "] type=" << type_name(ple->type) << "\n";
        }
        for (std::uint32_t l : {0u, 3u, 39u}) {
            const auto& lay = w.expert_layout(l);
            std::cout << "layer " << l << " expert layout gate=" << type_name(lay.gate_type)
                      << " up=" << type_name(lay.up_type) << " down=" << type_name(lay.down_type)
                      << " gate_bytes=" << lay.gate_expert_bytes
                      << " down_bytes=" << lay.down_expert_bytes << "\n";
        }
        // The embedded nextn MTP block is bound and classified, never run.
        std::cout << "trunk_layers=" << cfg.trunk_layer_count()
                  << " nextn_tensors=" << w.nextn_tensors().size() << "\n";

        const m1infer::core::Qwen4ExpRunner runner(gguf);
        std::vector<float> hidden(cfg.d_model);
        for (std::uint32_t i = 0; i < cfg.d_model; ++i) hidden[i] = synth_value(i + 3);
        const auto streams = runner.initial_streams(hidden);

        // Layer 0 is an SSM layer in the real model.
        if (cfg.is_full_attention(0)) {
            std::cerr << "layer 0 unexpectedly full attention\n";
            return 1;
        }
        const auto got = runner.eval_ssm_layer(0, streams);
        const auto want = m1infer::core::reference_ssm_layer(w, 0, streams);
        if (got.size() != want.size()) {
            std::cerr << "size mismatch\n";
            return 1;
        }
        double max_abs = 0.0;
        double dot = 0.0, na = 0.0, nb = 0.0, diff_sq = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double diff = static_cast<double>(got[i]) - want[i];
            max_abs = std::max(max_abs, std::abs(diff));
            diff_sq += diff * diff;
            dot += static_cast<double>(got[i]) * want[i];
            na += static_cast<double>(got[i]) * got[i];
            nb += static_cast<double>(want[i]) * want[i];
        }
        const double cosine = dot / std::sqrt(na * nb);
        const double rel_l2 = std::sqrt(diff_sq / nb);
        std::cout << "layer0 max_abs_diff=" << max_abs << " rel_l2=" << rel_l2
                  << " cosine=" << cosine << "\n";
        return (rel_l2 < 1e-3 && cosine > 0.9999) ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
