#include <m1infer/core/memory_ledger.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace m1infer::core {

MemoryLedger::MemoryLedger(double ceiling_gib)
    : ceiling_gib_(validated_ceiling_gib(ceiling_gib)),
      ceiling_bytes_(static_cast<std::uint64_t>(ceiling_gib * kBytesPerGiB)),
      soft_ceiling_bytes_(ceiling_bytes_) {
}

void MemoryLedger::set_soft_ceiling_bytes(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::uint64_t floor_bytes = std::min(kMinSoftCeilingBytes, ceiling_bytes_);
    soft_ceiling_bytes_ = std::clamp(bytes, floor_bytes, ceiling_bytes_);
}

void MemoryLedger::record_host_headroom_margin(std::uint64_t margin_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    headroom_margin_bytes_ = std::max(headroom_margin_bytes_, page_align(margin_bytes));
    const std::uint64_t target =
        ceiling_bytes_ > headroom_margin_bytes_ ? ceiling_bytes_ - headroom_margin_bytes_ : 0;
    const std::uint64_t floor_bytes = std::min(kMinSoftCeilingBytes, ceiling_bytes_);
    soft_ceiling_bytes_ = std::clamp(target, floor_bytes, ceiling_bytes_);
}

void MemoryLedger::reset_soft_ceiling() {
    std::lock_guard<std::mutex> lock(mu_);
    headroom_margin_bytes_ = 0;
    soft_ceiling_bytes_ = ceiling_bytes_;
}

bool MemoryLedger::save_headroom_margin(const std::filesystem::path& path) const {
    if (path.empty()) return false;
    std::uint64_t margin = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        margin = headroom_margin_bytes_;
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::trunc);
    if (!out) return false;
    out << margin << '\n';
    return static_cast<bool>(out);
}

bool MemoryLedger::load_headroom_margin(const std::filesystem::path& path) {
    if (path.empty()) return false;
    std::ifstream in(path);
    if (!in) return false;
    std::uint64_t saved = 0;
    if (!(in >> saved)) return false;
    // Apply via record_host_headroom_margin so it is always clamped to
    // [min(kMinSoftCeilingBytes, ceiling_bytes_), ceiling_bytes_].
    {
        std::lock_guard<std::mutex> lock(mu_);
        headroom_margin_bytes_ = 0;
    }
    record_host_headroom_margin(saved);
    return true;
}

double MemoryLedger::validated_ceiling_gib(double gib) {
    if (!(gib > 0.0) || gib > kMaxCeilingGiB) {
        throw std::invalid_argument(
            "--max-memory-gib must be > 0 and <= 14.0 (got " + std::to_string(gib) + ")");
    }
    return gib;
}

std::uint64_t MemoryLedger::reserve(std::uint64_t bytes, LedgerCategory category) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = static_cast<std::size_t>(category);
    const std::uint64_t aligned = page_align(bytes);
    if (aligned > ceiling_bytes_ - reserved_bytes_) {
        throw std::bad_alloc();
    }
    reserved_bytes_ += aligned;
    reserved_by_category_[idx] += aligned;
    count_by_category_[idx] += 1;
    return aligned;
}

void MemoryLedger::release(std::uint64_t bytes, LedgerCategory category) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = static_cast<std::size_t>(category);
    const std::uint64_t aligned = page_align(bytes);
    if (count_by_category_[idx] == 0 || reserved_by_category_[idx] < aligned) {
        throw std::out_of_range("no matching reservation to release");
    }
    reserved_bytes_ -= aligned;
    reserved_by_category_[idx] -= aligned;
    count_by_category_[idx] -= 1;
}

std::uint64_t MemoryLedger::reserved_bytes(LedgerCategory category) const {
    std::lock_guard<std::mutex> lock(mu_);
    return reserved_by_category_[static_cast<std::size_t>(category)];
}

MemoryLedger::CategoryUsage MemoryLedger::usage(LedgerCategory category) const {
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = static_cast<std::size_t>(category);
    return CategoryUsage{reserved_by_category_[idx], count_by_category_[idx]};
}

std::vector<LedgerCategory> MemoryLedger::categories() const {
    return {LedgerCategory::Weights, LedgerCategory::Caches,
            LedgerCategory::Scratch, LedgerCategory::PrefixState};
}

std::uint32_t compute_effective_max_context_tokens(
    std::uint32_t model_arch_max,
    std::uint64_t prefix_state_budget_bytes,
    std::uint64_t bytes_per_kv_page,
    std::uint32_t page_tokens) {
    if (bytes_per_kv_page == 0 || page_tokens == 0) {
        return model_arch_max;
    }
    const std::uint64_t max_pages = prefix_state_budget_bytes / bytes_per_kv_page;
    const std::uint64_t ledger_cap = max_pages * static_cast<std::uint64_t>(page_tokens);
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(model_arch_max, ledger_cap));
}

} // namespace m1infer::core