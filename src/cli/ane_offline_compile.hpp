#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace m1infer::cli {

// Returns macOS version string (NSProcessInfo.operatingSystemVersionString).
std::string ane_host_os_version();

// Returns the default Metal GPU device name (e.g. "Apple M1").
std::string ane_host_gpu_name();

// Compiles an `.mlpackage` offline via CoreML.framework into `dst_mlmodelc_dir`
// and returns the recursive byte size of the compiled `.mlmodelc` directory.
// ONLY for use by `m1infer pack --ane` — never invoked by `serve` or `bench`.
std::uint64_t ane_compile_mlpackage_offline(const std::filesystem::path& mlpackage_dir,
                                            const std::filesystem::path& dst_mlmodelc_dir);

} // namespace m1infer::cli
