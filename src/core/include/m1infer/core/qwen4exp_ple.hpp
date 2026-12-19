#pragma once

#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/ple.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>

namespace m1infer::core {

// Actual row count of `per_layer_token_embd.weight`, taken from the tensor
// shape rather than the head-vocabulary sum (the converter pads the table, so
// the sum is smaller). Gathers must never run past this count. Falls back to
// Qwen4ExpConfig::ple_table_rows() when the tensor is absent.
std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::GgufFile& gguf);
std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::WeightPack& pack);

// Maps the `qwen4exp.*` PLE metadata onto the Metal PLE kernel config.
// `table_rows` must be the actual tensor row count from the model file.
metal::PleConfig ple_config(const Qwen4ExpConfig& cfg, std::uint64_t table_rows);

} // namespace m1infer::core
