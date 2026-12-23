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

// Qwen3-Next runner: the family seam for qwen3next. It adds no behaviour of
// its own; it reuses the shared Expert-Streamed hybrid MoE implementation in
// Qwen35MoeRunner, and the family-specific choices (fused group-interleaved
// ssm_ba, repeat-interleaved GDN Q/K heads) are carried by Qwen3NextConfig's
// semantic flags rather than by architecture-string checks in the runner.
// The distinct type lets the server/bench dispatch and registry name the
// family without duplicating the qwen35 engine.
class Qwen3NextRunner final : public Qwen35MoeRunner {
public:
    using Qwen35MoeRunner::Qwen35MoeRunner;
};

} // namespace m1infer::core
