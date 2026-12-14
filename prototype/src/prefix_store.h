#pragma once

#include "gguf_probe.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace proto {

constexpr uint32_t kKvPageTokens = 256;

// Simple 256-token Q8_0 KV page descriptor (physical page index + valid token count)
struct KvPageRef {
    uint32_t physical_page = 0;
    uint32_t valid_tokens = kKvPageTokens;
};

// Polymorphic non-trimmable checkpoint payload (e.g. 31 layers x 2.0 MiB FP32 SSM state)
struct PrefixCheckpoint {
    uint32_t token_pos = 0;
    AlignedBuf payload; // 16 KiB-aligned FP32 state snapshot
    uint64_t payload_bytes = 0;
    uint64_t fnv1a_hash = 0;
};

struct RadixNode {
    std::vector<int32_t> tokens; // edge label (up to 256 tokens per page node)
    uint32_t physical_page = 0;
    std::shared_ptr<PrefixCheckpoint> checkpoint;
    std::unordered_map<int32_t, std::unique_ptr<RadixNode>> children;
};

struct PrefixMatch {
    uint32_t matched_tokens = 0;
    uint32_t checkpoint_token_pos = 0;
    std::vector<KvPageRef> pages;
    const PrefixCheckpoint* checkpoint = nullptr;
};

// Throwaway Paged Block Radix Tree + 16 KiB-aligned NVMe Prefix Store
class PrefixTreeAndStore {
public:
    PrefixTreeAndStore() = default;

    void reset(const std::string& model_id, uint64_t bytes_per_kv_page, uint64_t checkpoint_bytes);

    // Insert a sequence of tokens (creates 256-token KV pages and attaches checkpoint at end)
    void insert_prefix(const std::vector<int32_t>& tokens,
                       const void* ssm_state_src,
                       uint64_t ssm_state_bytes);

    // Longest-common-prefix match with trimmable tail page & latest checkpoint <= matched_tokens
    PrefixMatch lookup(const std::vector<int32_t>& tokens) const;

    // Flush 100% of in-memory pages + checkpoints to 16 KiB-aligned F_NOCACHE NVMe Prefix Store
    bool flush_to_nvme(const std::string& store_path, double& out_ms, uint64_t& out_bytes);

    // Restore from NVMe Prefix Store into fresh 16 KiB-aligned in-memory buffers
    bool restore_from_nvme(const std::string& store_path, double& out_ms, uint64_t& out_bytes);

    // Clear all in-memory state (simulates model unload)
    void clear_ram();

    uint64_t ram_bytes() const;
    size_t num_pages() const { return kv_pages_.size(); }

private:
    std::string model_id_;
    uint64_t bytes_per_kv_page_ = 0;
    uint64_t checkpoint_bytes_ = 0;
    std::unique_ptr<RadixNode> root_ = std::make_unique<RadixNode>();
    std::vector<AlignedBuf> kv_pages_;
    std::vector<std::vector<int32_t>> stored_sequences_;
};

uint64_t fnv1a_64(const void* data, size_t len);

} // namespace proto
