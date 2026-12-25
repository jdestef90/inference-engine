#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace m1infer::core {

// Static-shape bucketing for ANE prefill (ticket #214).
//
// The ANE executes only statically shaped graphs: every tensor shape is baked
// into the compiled model. A prefill chunk of `n` tokens is therefore served
// by the smallest compiled bucket whose capacity is >= n; rows between n and
// the bucket capacity are padding and must be masked by the ANE graph (the
// causal mask makes padded query rows produce no KV writes and no state
// update, so the result is exact).
class AneShapeBuckets {
public:
    // Default capacities for the 2048-token default prefill chunk. They are
    // powers of two so a prompt splits into a small number of bucket shapes.
    static constexpr std::uint32_t kDefaultCapacities[] = {64, 128, 256, 512, 1024, 2048};

    AneShapeBuckets();
    // Sorts and de-duplicates `capacities`. Throws std::invalid_argument if
    // the list is empty or contains a zero.
    explicit AneShapeBuckets(std::vector<std::uint32_t> capacities);

    // Smallest capacity >= n_tokens. Throws std::invalid_argument for 0 and
    // std::out_of_range when n_tokens exceeds the largest bucket.
    std::uint32_t capacity_for(std::uint32_t n_tokens) const;

    bool fits(std::uint32_t n_tokens) const;

    // capacity_for(n_tokens) - n_tokens (masked rows in the ANE graph).
    std::uint32_t padding_for(std::uint32_t n_tokens) const;

    std::uint32_t max_capacity() const;

    // Largest capacity <= limit, or 0 when no bucket fits. Used to pick a
    // chunk size that lands on a compiled shape for every full chunk.
    std::uint32_t largest_fitting(std::uint32_t limit) const;

    const std::vector<std::uint32_t>& capacities() const { return capacities_; }

private:
    std::vector<std::uint32_t> capacities_;
};

// Runtime switch for the ANE prefill prototype. Default-off: the ANE path is
// selected only when M1INFER_ANE_PREFILL is set to a truthy value. See
// docs/research/2026-12-23-ane-prefill-spike.md.
struct AnePrefillConfig {
    static constexpr const char* kEnableEnv = "M1INFER_ANE_PREFILL";
    static constexpr const char* kBucketsEnv = "M1INFER_ANE_BUCKETS";
    static constexpr const char* kCacheDirEnv = "M1INFER_ANE_CACHE_DIR";

    bool enabled = false;
    AneShapeBuckets buckets{};
    // Override for the ANE bundle disk-cache root (empty = default ~/Library/Caches/m1infer/ane).
    std::string cache_dir;

    // `enable_value` / `buckets_value` / `cache_dir_value` default to the process
    // environment. Truthy enable values: 1, true, yes, on (case-insensitive);
    // anything else is off. Buckets are a comma-separated list of positive integers.
    // Throws std::invalid_argument on a malformed bucket list.
    static AnePrefillConfig from_env(const char* enable_value = nullptr,
                                     const char* buckets_value = nullptr,
                                     const char* cache_dir_value = nullptr);
};

} // namespace m1infer::core
