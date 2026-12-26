#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace m1infer::cli {

// Compiles an `.mlpackage` offline via CoreML.framework into `dst_mlmodelc_dir`
// and returns the recursive byte size of the compiled `.mlmodelc` directory.
// ONLY for use by `m1infer pack --ane` — never invoked by `serve` or `bench`.
std::uint64_t ane_compile_mlpackage_offline(const std::filesystem::path& mlpackage_dir,
                                            const std::filesystem::path& dst_mlmodelc_dir);

// Warms a compiled `.mlmodelc` directory offline via CoreML
// `modelWithContentsOfURL:configuration:error:` using the same compute units
// as serving (`MLComputeUnitsCPUAndNeuralEngine`), so the cold E5RT
// first-load compilation penalty happens during packing rather than serving.
// ONLY for use by `m1infer pack --ane` — never invoked by `serve` or `bench`.
void ane_warmup_mlmodelc_offline(const std::filesystem::path& mlmodelc_dir);

} // namespace m1infer::cli
