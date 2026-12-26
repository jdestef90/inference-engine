#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>

#include <string>

namespace m1infer::cli {

// Global flags parsed before the subcommand (see print_usage in main.cpp).
struct GlobalOptions {
    double max_memory_gib = core::MemoryLedger::kDefaultCeilingGiB;
    std::string shader_dir;
    bool no_shader_cache = false;
    std::string prefix_store_dir;
    double prefix_store_gib = 16.0;
    core::MoeTopKConfig moe_topk;
};

} // namespace m1infer::cli
