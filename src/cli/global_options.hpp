#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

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

// Shared parser for --moe-top-k and --moe-top-p across global, serve, and
// bench option loops. Returns true if `flag` matched one of those options;
// on parse or validation failure, populates `error`.
inline bool parse_moe_topk_option(std::string_view flag,
                                  const std::vector<std::string>& args,
                                  std::size_t& i,
                                  core::MoeTopKConfig& cfg,
                                  std::string& error) {
    if (flag != "--moe-top-k" && flag != "--moe-top-p") {
        return false;
    }
    if (i + 1 >= args.size()) {
        error = std::string(flag) + " requires a value";
        return true;
    }
    const std::string& raw = args[++i];
    if (flag == "--moe-top-k") {
        try {
            const long long v = std::stoll(raw);
            if (v < 0) {
                error = "--moe-top-k must be >= 0";
                return true;
            }
            cfg.top_k = static_cast<std::uint32_t>(v);
        } catch (const std::exception&) {
            error = "--moe-top-k expects an integer, got '" + raw + "'";
            return true;
        }
    } else {
        try {
            const float v = std::stof(raw);
            if (v == 0.0f) {
                error = "--moe-top-p must be in (0, 1]";
                return true;
            }
            cfg.top_p = v;
        } catch (const std::exception&) {
            error = "--moe-top-p expects a number, got '" + raw + "'";
            return true;
        }
    }
    if (const auto err = core::validate_moe_topk_config(cfg)) {
        error = *err;
    }
    return true;
}

} // namespace m1infer::cli
