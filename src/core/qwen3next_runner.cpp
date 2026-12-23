#include <m1infer/core/qwen3next_runner.hpp>

namespace m1infer::core {

Qwen3NextConfig Qwen3NextConfig::from_gguf(const weights::GgufFile& gguf) {
    Qwen3NextConfig out;
    static_cast<Qwen35Config&>(out) = Qwen35Config::from_gguf(gguf);
    return out;
}

Qwen3NextConfig Qwen3NextConfig::from_weight_pack(const weights::WeightPack& pack) {
    Qwen3NextConfig out;
    static_cast<Qwen35Config&>(out) = Qwen35Config::from_weight_pack(pack);
    return out;
}

} // namespace m1infer::core
