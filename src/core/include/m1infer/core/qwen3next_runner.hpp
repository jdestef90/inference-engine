#pragma once

#include <m1infer/core/qwen35_runner.hpp>

namespace m1infer::core {

// Qwen3-Next (GGUF arch `qwen3next`) configuration. It shares the hybrid
// GatedDeltaNet / full-attention layout with Qwen3.5, but is always MoE and its
// GDN layers use the fused, group-interleaved `ssm_ba` projection and the
// repeat-interleaved Q/K head mapping (see Qwen35Config::ssm_config()).
struct Qwen3NextConfig : Qwen35Config {
    static Qwen3NextConfig from_gguf(const weights::GgufFile& gguf);
    static Qwen3NextConfig from_weight_pack(const weights::WeightPack& pack);
};

} // namespace m1infer::core
