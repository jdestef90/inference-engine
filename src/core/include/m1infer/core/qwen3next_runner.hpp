#pragma once

#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/core/qwen35moe_runner.hpp>

namespace m1infer::core {

// Qwen3-Next (GGUF arch `qwen3next`) configuration. It shares the hybrid
// GatedDeltaNet / full-attention layout with Qwen3.5, but is always MoE and its
// GDN layers use the fused, group-interleaved `ssm_ba` projection and the
// repeat-interleaved Q/K head mapping (see Qwen35Config::ssm_config()).
struct Qwen3NextConfig : Qwen35Config {
    static Qwen3NextConfig from_gguf(const weights::GgufFile& gguf);
    static Qwen3NextConfig from_weight_pack(const weights::WeightPack& pack);
};

using Qwen3NextRunnerOptions = Qwen35MoeRunnerOptions;

// Qwen3-Next runner. It reuses the shared Expert-Streamed hybrid MoE
// implementation in Qwen35MoeRunner; the only family-specific behavior
// (fused group-interleaved ssm_ba and repeat-interleaved GDN Q/K heads) is
// selected from Qwen3NextConfig::architecture. This keeps the qwen35 paths
// untouched while giving Qwen3-Next its own type at the call site.
class Qwen3NextRunner final : public Qwen35MoeRunner {
public:
    using Qwen35MoeRunner::Qwen35MoeRunner;
};

} // namespace m1infer::core
