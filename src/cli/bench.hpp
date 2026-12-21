#pragma once

#include "global_options.hpp"

#include <string>
#include <vector>

namespace m1infer::cli {

// `m1infer bench` entry point: parses the bench flags, loads the model through
// the family-specific runner and prints the key=value bench summary. Output is
// parsed by scripts/bench_suite.py, so its format is a contract.
int run_bench(const GlobalOptions& globals, const std::vector<std::string>& args);

} // namespace m1infer::cli
