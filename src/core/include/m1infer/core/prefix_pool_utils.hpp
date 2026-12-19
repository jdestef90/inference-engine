#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

namespace m1infer::core {

// Async write-behind copies a whole branch (KV pages + checkpoint) into an
// owned payload. Estimate that copy before allocating it so an oversized
// payload is never materialised just to be rejected by the store's RAM cap.
inline std::uint64_t estimated_async_payload_bytes(
    std::size_t n_kv_layers, std::size_t n_pages, std::uint64_t page_bytes_per_layer,
    const PrefixCheckpointData* checkpoint, std::size_t token_count) {
    std::uint64_t total =
        static_cast<std::uint64_t>(token_count) * sizeof(std::int32_t);
    total += 2ULL * static_cast<std::uint64_t>(n_kv_layers) *
             static_cast<std::uint64_t>(n_pages) * page_bytes_per_layer;
    if (checkpoint != nullptr) {
        for (const auto& blob : checkpoint->layer_blobs) {
            total += blob.size();
        }
    }
    return total;
}

// Grows a PrefixPool's KV page buffers in-place without destroying any live
// cached branches or checkpoints in `cache`. Returns false if MemoryLedger
// headroom or buffer allocation cannot satisfy `new_max_pool_pages`.
struct KvPoolGrowState {
    std::vector<metal::ZeroCopyBuffer>& k_pools;
    std::vector<metal::ZeroCopyBuffer>& v_pools;
    std::uint64_t page_bytes_per_layer = 0;
    std::uint32_t& max_pool_pages;
    MemoryLedger* ledger = nullptr;
    std::uint64_t& reserved_bytes;
    std::vector<std::uint64_t>& reserved_chunks;
    PrefixCache& cache;
};

// Grows a PrefixPool's KV page buffers in-place without destroying any live
// cached branches or checkpoints in `cache`. Accounts for peak concurrent
// allocation (old + new buffers live during copy) so MemoryLedger never
// under-reports transient usage. Returns false if MemoryLedger headroom or
// buffer allocation cannot satisfy `new_max_pool_pages`.
inline bool grow_kv_pool_buffers(KvPoolGrowState state,
                                 std::uint32_t new_max_pool_pages) {
    auto& k_pools = state.k_pools;
    auto& v_pools = state.v_pools;
    auto& max_pool_pages = state.max_pool_pages;
    auto* ledger = state.ledger;
    auto& reserved_bytes = state.reserved_bytes;
    auto& reserved_chunks = state.reserved_chunks;
    auto& cache = state.cache;
    const std::uint64_t page_bytes_per_layer = state.page_bytes_per_layer;
    if (new_max_pool_pages <= max_pool_pages) {
        return true;
    }
    const std::size_t n_layers = k_pools.size();
    const std::uint64_t old_bytes_per_layer =
        static_cast<std::uint64_t>(max_pool_pages) * page_bytes_per_layer;
    const std::uint64_t new_bytes_per_layer =
        static_cast<std::uint64_t>(new_max_pool_pages) * page_bytes_per_layer;
    const std::uint64_t new_total_bytes =
        static_cast<std::uint64_t>(n_layers) * 2ULL * new_bytes_per_layer;
    const std::uint64_t old_total_bytes =
        static_cast<std::uint64_t>(n_layers) * 2ULL * old_bytes_per_layer;

    // Peak during copy is old_total + new_total. Reserve the new buffers up
    // front (old is already reserved), then release old after the swap.
    std::uint64_t new_reserved = 0;
    if (ledger != nullptr && new_total_bytes > 0) {
        const std::uint64_t aligned_new = page_align(new_total_bytes);
        if (ledger->available_bytes() < aligned_new) {
            return false;
        }
        new_reserved = ledger->reserve(new_total_bytes, LedgerCategory::PrefixState);
    }

    try {
        std::vector<metal::ZeroCopyBuffer> new_k;
        std::vector<metal::ZeroCopyBuffer> new_v;
        new_k.reserve(n_layers);
        new_v.reserve(n_layers);
        for (std::size_t i = 0; i < n_layers; ++i) {
            metal::ZeroCopyBuffer kb(static_cast<std::size_t>(new_bytes_per_layer));
            metal::ZeroCopyBuffer vb(static_cast<std::size_t>(new_bytes_per_layer));
            if (old_bytes_per_layer > 0) {
                std::memcpy(kb.contents(), k_pools[i].contents(),
                            static_cast<std::size_t>(old_bytes_per_layer));
                std::memcpy(vb.contents(), v_pools[i].contents(),
                            static_cast<std::size_t>(old_bytes_per_layer));
            }
            new_k.push_back(std::move(kb));
            new_v.push_back(std::move(vb));
        }
        k_pools = std::move(new_k);
        v_pools = std::move(new_v);
    } catch (...) {
        if (ledger != nullptr && new_reserved > 0) {
            ledger->release(new_reserved, LedgerCategory::PrefixState);
        }
        return false;
    }

    if (ledger != nullptr) {
        // Peak accounting: new was reserved before allocation (old was already
        // reserved), so ledger saw old+new during copy. Now release old.
        for (std::uint64_t chunk : reserved_chunks) {
            if (chunk > 0) ledger->release(chunk, LedgerCategory::PrefixState);
        }
        reserved_chunks.clear();
        reserved_bytes = 0;
        if (new_reserved > 0) {
            reserved_bytes = new_reserved;
            reserved_chunks.push_back(new_reserved);
        }
    } else {
        reserved_bytes = new_total_bytes;
        reserved_chunks.assign(1, new_total_bytes);
    }

    max_pool_pages = new_max_pool_pages;
    cache.expand_physical_pages(new_max_pool_pages, new_total_bytes + (512ULL << 20));
    return true;
}

inline void release_kv_pool_ledger(MemoryLedger* ledger,
                                   std::uint64_t& reserved_bytes,
                                   std::vector<std::uint64_t>& reserved_chunks) {
    if (ledger != nullptr) {
        for (std::uint64_t chunk : reserved_chunks) {
            if (chunk > 0) {
                ledger->release(chunk, LedgerCategory::PrefixState);
            }
        }
    }
    reserved_chunks.clear();
    reserved_bytes = 0;
}

} // namespace m1infer::core
