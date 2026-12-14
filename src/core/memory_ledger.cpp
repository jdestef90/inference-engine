#include <m1infer/core/memory_ledger.hpp>

#include <stdexcept>

namespace m1infer::core {

MemoryLedger::MemoryLedger(double ceiling_gib)
    : ceiling_gib_(validated_ceiling_gib(ceiling_gib)),
      ceiling_bytes_(static_cast<std::uint64_t>(ceiling_gib * kBytesPerGiB)) {
}

double MemoryLedger::validated_ceiling_gib(double gib) {
    if (!(gib > 0.0) || gib > kMaxCeilingGiB) {
        throw std::invalid_argument(
            "--max-memory-gib must be > 0 and <= 14.0 (got " + std::to_string(gib) + ")");
    }
    return gib;
}

std::uint64_t MemoryLedger::reserve(std::uint64_t bytes, LedgerCategory category) {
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
    return reserved_by_category_[static_cast<std::size_t>(category)];
}

MemoryLedger::CategoryUsage MemoryLedger::usage(LedgerCategory category) const {
    const std::size_t idx = static_cast<std::size_t>(category);
    return CategoryUsage{reserved_by_category_[idx], count_by_category_[idx]};
}

std::vector<LedgerCategory> MemoryLedger::categories() const {
    return {LedgerCategory::Weights, LedgerCategory::Caches,
            LedgerCategory::Scratch, LedgerCategory::PrefixState};
}

} // namespace m1infer::core