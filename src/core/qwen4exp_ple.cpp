#include <m1infer/core/qwen4exp_ple.hpp>

#include <m1infer/weights/ple_table.hpp>

#include <limits>
#include <stdexcept>

namespace m1infer::core {

std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::GgufFile& gguf) {
    const auto geometry = weights::ple_table_geometry(gguf);
    return geometry.table_rows > 0 ? geometry.table_rows : cfg.ple_table_rows();
}

std::uint64_t ple_table_rows(const Qwen4ExpConfig& cfg, const weights::WeightPack& pack) {
    const auto geometry = weights::ple_table_geometry(pack);
    return geometry.table_rows > 0 ? geometry.table_rows : cfg.ple_table_rows();
}

metal::PleConfig ple_config(const Qwen4ExpConfig& cfg, std::uint64_t table_rows) {
    if (table_rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("ple_config: PLE table row count exceeds u32");
    }
    metal::PleConfig c;
    c.n_heads = static_cast<std::uint32_t>(cfg.ple_head_offsets.size());
    c.heads_per_ngram = cfg.ple_heads_per_ngram;
    c.ngram_size = cfg.ple_ngram_size;
    c.embd_per_head = cfg.ple_embd_per_layer;
    c.n_streams = cfg.hyper_connection_count;
    c.conv_kernel = cfg.ple_conv_kernel;
    c.eos_token_id = cfg.ple_eos_token_id;
    c.table_rows = static_cast<std::uint32_t>(table_rows);
    c.norm_eps = cfg.rms_norm_eps;

    // Every head range must fit inside the real table; the kernel clamps as a
    // second line of defence but a bad range is a loader error.
    for (std::size_t h = 0; h < cfg.ple_head_offsets.size(); ++h) {
        if (cfg.ple_head_offsets[h] + cfg.ple_head_vocab_sizes[h] > table_rows) {
            throw std::runtime_error(
                "ple_config: PLE head range exceeds the table row count");
        }
    }
    return c;
}

PlePrefillStagingBuffer::PlePrefillStagingBuffer(MemoryLedger* ledger) : ledger_(ledger) {}

PlePrefillStagingBuffer::~PlePrefillStagingBuffer() {
    release();
}

std::span<std::uint16_t> PlePrefillStagingBuffer::ensure_values(std::uint32_t n_tokens,
                                                               std::uint32_t ple_dim) {
    if (n_tokens == 0 || ple_dim == 0) {
        return {};
    }
    const std::size_t need = static_cast<std::size_t>(n_tokens) * ple_dim;
    if (ple_dim == ple_dim_ && values_.size() >= need) {
        return std::span<std::uint16_t>(values_.data(), need);
    }
    // Allocate and reserve the new buffer before releasing the old
    // reservation, so a ledger refusal leaves the old storage intact.
    std::vector<std::uint16_t> fresh(need);
    std::uint64_t reserved = 0;
    if (ledger_ != nullptr) {
        reserved = ledger_->reserve(page_align(fresh.size() * sizeof(std::uint16_t)),
                                     LedgerCategory::Scratch);
    }
    if (ledger_ != nullptr && values_reserved_ > 0) {
        ledger_->release(values_reserved_, LedgerCategory::Scratch);
    }
    values_ = std::move(fresh);
    values_reserved_ = reserved;
    values_capacity_tokens_ = n_tokens;
    ple_dim_ = ple_dim;
    ++allocations_;
    return std::span<std::uint16_t>(values_.data(), need);
}

std::span<std::uint64_t> PlePrefillStagingBuffer::ensure_rows(std::uint32_t n_tokens,
                                                             std::uint32_t ple_heads) {
    if (n_tokens == 0 || ple_heads == 0) {
        return {};
    }
    const std::size_t need = static_cast<std::size_t>(n_tokens) * ple_heads;
    if (ple_heads == ple_heads_ && rows_.size() >= need) {
        return std::span<std::uint64_t>(rows_.data(), need);
    }
    std::vector<std::uint64_t> fresh(need);
    std::uint64_t reserved = 0;
    if (ledger_ != nullptr) {
        reserved = ledger_->reserve(page_align(fresh.size() * sizeof(std::uint64_t)),
                                     LedgerCategory::Scratch);
    }
    if (ledger_ != nullptr && rows_reserved_ > 0) {
        ledger_->release(rows_reserved_, LedgerCategory::Scratch);
    }
    rows_ = std::move(fresh);
    rows_reserved_ = reserved;
    rows_capacity_tokens_ = n_tokens;
    ple_heads_ = ple_heads;
    ++allocations_;
    return std::span<std::uint64_t>(rows_.data(), need);
}

std::span<std::uint16_t> PlePrefillStagingBuffer::row(std::uint32_t t) {
    if (ple_dim_ == 0 || t >= values_capacity_tokens_) {
        throw std::out_of_range("PlePrefillStagingBuffer: token row past staging capacity");
    }
    return std::span<std::uint16_t>(values_.data() + static_cast<std::size_t>(t) * ple_dim_,
                                     ple_dim_);
}

std::span<const std::uint16_t> PlePrefillStagingBuffer::row(std::uint32_t t) const {
    if (ple_dim_ == 0 || t >= values_capacity_tokens_) {
        throw std::out_of_range("PlePrefillStagingBuffer: token row past staging capacity");
    }
    return std::span<const std::uint16_t>(values_.data() +
                                              static_cast<std::size_t>(t) * ple_dim_,
                                          ple_dim_);
}

void PlePrefillStagingBuffer::release() noexcept {
    try {
        if (ledger_ != nullptr && values_reserved_ > 0) {
            ledger_->release(values_reserved_, LedgerCategory::Scratch);
        }
        if (ledger_ != nullptr && rows_reserved_ > 0) {
            ledger_->release(rows_reserved_, LedgerCategory::Scratch);
        }
    } catch (...) {
        // A mismatched release must never escape a destructor; the counters
        // below are cleared regardless so a second call stays a no-op.
    }
    values_reserved_ = 0;
    rows_reserved_ = 0;
    values_.clear();
    values_.shrink_to_fit();
    rows_.clear();
    rows_.shrink_to_fit();
    values_capacity_tokens_ = 0;
    rows_capacity_tokens_ = 0;
    ple_dim_ = 0;
    ple_heads_ = 0;
    allocations_ = 0;
}

} // namespace m1infer::core
