#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::core {

// Unified-memory accounting authority (GLOSSARY: Memory Ledger, ADR-0006).
//
// Tracks resident allocations across weights, caches, scratch, and Prefix
// State against a hard ceiling (default 13.5 GiB, max 14.0 GiB via
// --max-memory-gib). Allocations are page-aligned; the ledger rejects any
// reservation that would exceed the ceiling.

inline constexpr std::uint64_t kPageSize = 16384; // M1 macOS page size (16 KiB)

// Ledger categories tracked per ADR-0006.
enum class LedgerCategory {
    Weights,
    Caches,      // Expert Cache
    Scratch,     // activation scratch / Prefill Staging Ring
    PrefixState, // KV Pages + Prefix Checkpoints
};

inline std::string_view to_string(LedgerCategory category) {
    switch (category) {
    case LedgerCategory::Weights:
        return "weights";
    case LedgerCategory::Caches:
        return "caches";
    case LedgerCategory::Scratch:
        return "scratch";
    case LedgerCategory::PrefixState:
        return "prefix_state";
    }
    return "unknown";
}

// Rounds `bytes` up to the next multiple of kPageSize.
inline std::uint64_t page_align(std::uint64_t bytes) {
    return (bytes + kPageSize - 1) / kPageSize * kPageSize;
}

class MemoryLedger {
public:
    inline static constexpr double kDefaultCeilingGiB = 13.5;
    inline static constexpr double kMaxCeilingGiB = 14.0;
    inline static constexpr std::uint64_t kBytesPerGiB = 1ULL << 30;
    // Minimum usable soft ceiling so learned host headroom margins never
    // collapse the ledger below a functional floor (#336).
    inline static constexpr std::uint64_t kMinSoftCeilingBytes = 2ULL * kBytesPerGiB;

    explicit MemoryLedger(double ceiling_gib = kDefaultCeilingGiB);

    // Validates a --max-memory-gib value: must be > 0 and <= 14.0.
    // Throws std::invalid_argument otherwise.
    static double validated_ceiling_gib(double gib);

    double ceiling_gib() const { return ceiling_gib_; }
    std::uint64_t ceiling_bytes() const { return ceiling_bytes_; }

    // Proactive soft ceiling (#336): clamped to [min(kMinSoftCeilingBytes, ceiling), ceiling].
    // Never overrides --max-memory-gib upward.
    std::uint64_t soft_ceiling_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return soft_ceiling_bytes_;
    }
    double soft_ceiling_gib() const {
        return static_cast<double>(soft_ceiling_bytes()) / static_cast<double>(kBytesPerGiB);
    }
    void set_soft_ceiling_bytes(std::uint64_t bytes);
    std::uint64_t observed_headroom_margin_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return headroom_margin_bytes_;
    }
    void record_host_headroom_margin(std::uint64_t margin_bytes);
    void reset_soft_ceiling();
    bool exceeds_soft_ceiling() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reserved_bytes_ > soft_ceiling_bytes_;
    }
    std::uint64_t soft_overage_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reserved_bytes_ > soft_ceiling_bytes_ ? reserved_bytes_ - soft_ceiling_bytes_ : 0;
    }
    std::uint64_t proactive_trim_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return proactive_trim_count_;
    }
    void record_proactive_trim() {
        std::lock_guard<std::mutex> lock(mu_);
        ++proactive_trim_count_;
    }

    // Persists and reloads learned host headroom margin across swaps/restarts.
    bool save_headroom_margin(const std::filesystem::path& path) const;
    bool load_headroom_margin(const std::filesystem::path& path);

    // Reserves `bytes` (page-aligned up) in `category`.
    // Throws std::bad_alloc when the reservation would exceed the ceiling.
    // Returns the page-aligned size actually reserved.
    std::uint64_t reserve(std::uint64_t bytes, LedgerCategory category);

    // Releases a prior reservation of exactly `bytes` in `category`.
    // Throws std::out_of_range when no matching reservation exists.
    void release(std::uint64_t bytes, LedgerCategory category);

    std::uint64_t reserved_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return reserved_bytes_;
    }
    std::uint64_t reserved_bytes(LedgerCategory category) const;
    std::uint64_t available_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return ceiling_bytes_ > reserved_bytes_ ? ceiling_bytes_ - reserved_bytes_ : 0;
    }

    // Per-category reservation snapshot (for /status and tests).
    struct CategoryUsage {
        std::uint64_t reserved_bytes = 0;
        std::uint64_t reservation_count = 0;
    };
    CategoryUsage usage(LedgerCategory category) const;
    std::vector<LedgerCategory> categories() const;

private:
    mutable std::mutex mu_;
    double ceiling_gib_;
    std::uint64_t ceiling_bytes_;
    std::uint64_t soft_ceiling_bytes_;
    std::uint64_t headroom_margin_bytes_ = 0;
    std::uint64_t proactive_trim_count_ = 0;
    std::uint64_t reserved_bytes_ = 0;
    // category -> (reserved bytes, count)
    std::uint64_t reserved_by_category_[4] = {0, 0, 0, 0};
    std::uint64_t count_by_category_[4] = {0, 0, 0, 0};
};

// Computes effective max context tokens as min(model_arch_max, ledger_prefix_capacity),
// where ledger_prefix_capacity is derived from the Prefix State RAM budget and
// bytes per KV Page (ADR-0006).
std::uint32_t compute_effective_max_context_tokens(
    std::uint32_t model_arch_max,
    std::uint64_t prefix_state_budget_bytes,
    std::uint64_t bytes_per_kv_page,
    std::uint32_t page_tokens = 256);

} // namespace m1infer::core