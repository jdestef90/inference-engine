#include <m1infer/core/gdn_rollback.hpp>

#include <cstring>
#include <stdexcept>
#include <string>

namespace m1infer::core {

std::uint64_t GdnRollbackLayout::raw_bytes() const {
    std::uint64_t total = static_cast<std::uint64_t>(n_ssm_layers) *
                          (static_cast<std::uint64_t>(conv_bytes_per_layer) +
                           static_cast<std::uint64_t>(ssm_bytes_per_layer));
    for (std::size_t b : ple_conv_bytes_per_layer) {
        total += static_cast<std::uint64_t>(b);
    }
    return total;
}

GdnRollbackLayout GdnRollbackLayout::from_config(
    std::uint32_t n_ssm_layers,
    const metal::GatedDeltaNetConfig& ssm_cfg,
    std::vector<std::size_t> ple_conv_bytes) {
    GdnRollbackLayout layout;
    layout.n_ssm_layers = n_ssm_layers;
    layout.conv_bytes_per_layer =
        static_cast<std::size_t>(ssm_cfg.conv_history_len()) *
        static_cast<std::size_t>(ssm_cfg.qkv_dim()) * sizeof(float);
    layout.ssm_bytes_per_layer =
        static_cast<std::size_t>(ssm_cfg.n_v_heads) *
        static_cast<std::size_t>(ssm_cfg.d_head) *
        static_cast<std::size_t>(ssm_cfg.d_head) * sizeof(float);
    layout.ple_conv_bytes_per_layer = std::move(ple_conv_bytes);
    return layout;
}

GdnRollbackLayout GdnRollbackLayout::from_state(
    const ActivePrefixState& state,
    std::span<const std::vector<float>> ple_conv) {
    GdnRollbackLayout layout;
    layout.n_ssm_layers = static_cast<std::uint32_t>(state.ssm_states.size());
    if (!state.ssm_states.empty()) {
        layout.conv_bytes_per_layer = state.ssm_states[0].conv_bytes();
        layout.ssm_bytes_per_layer = state.ssm_states[0].ssm_bytes();
        for (std::size_t i = 1; i < state.ssm_states.size(); ++i) {
            if (state.ssm_states[i].conv_bytes() != layout.conv_bytes_per_layer ||
                state.ssm_states[i].ssm_bytes() != layout.ssm_bytes_per_layer) {
                throw std::invalid_argument(
                    "GdnRollbackLayout::from_state: non-uniform SSM layer state sizes");
            }
        }
    }
    if (!ple_conv.empty()) {
        layout.ple_conv_bytes_per_layer.reserve(ple_conv.size());
        bool any_nonzero = false;
        for (const auto& c : ple_conv) {
            const std::size_t bytes = c.size() * sizeof(float);
            if (bytes > 0) any_nonzero = true;
            layout.ple_conv_bytes_per_layer.push_back(bytes);
        }
        if (!any_nonzero) {
            layout.ple_conv_bytes_per_layer.clear();
        }
    }
    return layout;
}

GdnRollbackSnapshot::GdnRollbackSnapshot(MemoryLedger* ledger)
    : ledger_(ledger) {}

GdnRollbackSnapshot::~GdnRollbackSnapshot() {
    release();
}

GdnRollbackSnapshot::GdnRollbackSnapshot(GdnRollbackSnapshot&& other) noexcept
    : ledger_(other.ledger_),
      buffer_(std::move(other.buffer_)),
      layout_(std::move(other.layout_)),
      ssm_offsets_(std::move(other.ssm_offsets_)),
      ple_offsets_(std::move(other.ple_offsets_)),
      reserved_bytes_(other.reserved_bytes_),
      snapshot_bytes_(other.snapshot_bytes_),
      base_seq_len_(other.base_seq_len_),
      has_snapshot_(other.has_snapshot_) {
    other.ledger_ = nullptr;
    other.reserved_bytes_ = 0;
    other.snapshot_bytes_ = 0;
    other.base_seq_len_ = 0;
    other.has_snapshot_ = false;
}

GdnRollbackSnapshot& GdnRollbackSnapshot::operator=(GdnRollbackSnapshot&& other) noexcept {
    if (this != &other) {
        release();
        ledger_ = other.ledger_;
        buffer_ = std::move(other.buffer_);
        layout_ = std::move(other.layout_);
        ssm_offsets_ = std::move(other.ssm_offsets_);
        ple_offsets_ = std::move(other.ple_offsets_);
        reserved_bytes_ = other.reserved_bytes_;
        snapshot_bytes_ = other.snapshot_bytes_;
        base_seq_len_ = other.base_seq_len_;
        has_snapshot_ = other.has_snapshot_;

        other.ledger_ = nullptr;
        other.reserved_bytes_ = 0;
        other.snapshot_bytes_ = 0;
        other.base_seq_len_ = 0;
        other.has_snapshot_ = false;
    }
    return *this;
}

void GdnRollbackSnapshot::compute_offsets(const GdnRollbackLayout& layout) {
    ssm_offsets_.resize(layout.n_ssm_layers);
    const std::size_t per_ssm = layout.conv_bytes_per_layer + layout.ssm_bytes_per_layer;
    std::size_t off = 0;
    for (std::uint32_t i = 0; i < layout.n_ssm_layers; ++i) {
        ssm_offsets_[i] = off;
        off += per_ssm;
    }
    ple_offsets_.resize(layout.ple_conv_bytes_per_layer.size());
    for (std::size_t i = 0; i < layout.ple_conv_bytes_per_layer.size(); ++i) {
        ple_offsets_[i] = off;
        off += layout.ple_conv_bytes_per_layer[i];
    }
}

void GdnRollbackSnapshot::reserve(const GdnRollbackLayout& layout) {
    const std::uint64_t raw = layout.raw_bytes();
    if (raw == 0) {
        release();
        layout_ = layout;
        compute_offsets(layout_);
        snapshot_bytes_ = 0;
        return;
    }

    const std::uint64_t aligned = page_align(raw);
    if (buffer_.valid() && reserved_bytes_ >= aligned) {
        layout_ = layout;
        compute_offsets(layout_);
        snapshot_bytes_ = raw;
        has_snapshot_ = false;
        return;
    }

    // Reserve in the Memory Ledger before allocating the ZeroCopyBuffer.
    std::uint64_t new_reserved = 0;
    if (ledger_ != nullptr) {
        new_reserved = ledger_->reserve(aligned, LedgerCategory::Scratch);
    }

    metal::ZeroCopyBuffer new_buf;
    try {
        new_buf = metal::ZeroCopyBuffer(static_cast<std::size_t>(aligned));
    } catch (...) {
        if (ledger_ != nullptr && new_reserved > 0) {
            ledger_->release(new_reserved, LedgerCategory::Scratch);
        }
        throw;
    }

    // Commit new buffer and release any previous reservation cleanly.
    const std::uint64_t old_reserved = reserved_bytes_;
    buffer_ = std::move(new_buf);
    reserved_bytes_ = new_reserved;
    if (ledger_ != nullptr && old_reserved > 0) {
        ledger_->release(old_reserved, LedgerCategory::Scratch);
    }

    layout_ = layout;
    compute_offsets(layout_);
    snapshot_bytes_ = raw;
    has_snapshot_ = false;
}

void GdnRollbackSnapshot::ensure_for_state(const ActivePrefixState& state,
                                           std::span<const std::vector<float>> ple_conv) {
    const auto needed = GdnRollbackLayout::from_state(state, ple_conv);
    if (buffer_.valid() &&
        layout_.n_ssm_layers == needed.n_ssm_layers &&
        layout_.conv_bytes_per_layer == needed.conv_bytes_per_layer &&
        layout_.ssm_bytes_per_layer == needed.ssm_bytes_per_layer &&
        layout_.ple_conv_bytes_per_layer == needed.ple_conv_bytes_per_layer) {
        return;
    }
    reserve(needed);
}

void GdnRollbackSnapshot::release() noexcept {
    buffer_.release();
    if (ledger_ != nullptr && reserved_bytes_ > 0) {
        try {
            ledger_->release(reserved_bytes_, LedgerCategory::Scratch);
        } catch (...) {
            // noexcept: release must not throw during teardown / unload.
        }
        reserved_bytes_ = 0;
    }
    ssm_offsets_.clear();
    ple_offsets_.clear();
    layout_ = {};
    snapshot_bytes_ = 0;
    base_seq_len_ = 0;
    has_snapshot_ = false;
}

void GdnRollbackSnapshot::validate_state(const ActivePrefixState& state,
                                         std::span<const std::vector<float>> ple_conv) const {
    if (!buffer_.valid()) {
        throw std::logic_error("GdnRollbackSnapshot: buffer not allocated (call reserve first)");
    }
    if (state.ssm_states.size() != layout_.n_ssm_layers) {
        throw std::invalid_argument(
            "GdnRollbackSnapshot: SSM layer count mismatch (got " +
            std::to_string(state.ssm_states.size()) + ", expected " +
            std::to_string(layout_.n_ssm_layers) + ")");
    }
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& ssm = state.ssm_states[i];
        if (ssm.conv_bytes() != layout_.conv_bytes_per_layer ||
            ssm.ssm_bytes() != layout_.ssm_bytes_per_layer) {
            throw std::invalid_argument(
                "GdnRollbackSnapshot: SSM buffer size mismatch at layer " + std::to_string(i));
        }
    }
    if (!layout_.ple_conv_bytes_per_layer.empty()) {
        if (ple_conv.size() != layout_.ple_conv_bytes_per_layer.size()) {
            throw std::invalid_argument(
                "GdnRollbackSnapshot: PLE conv layer count mismatch (got " +
                std::to_string(ple_conv.size()) + ", expected " +
                std::to_string(layout_.ple_conv_bytes_per_layer.size()) + ")");
        }
        for (std::size_t i = 0; i < ple_conv.size(); ++i) {
            const std::size_t bytes = ple_conv[i].size() * sizeof(float);
            if (bytes != layout_.ple_conv_bytes_per_layer[i]) {
                throw std::invalid_argument(
                    "GdnRollbackSnapshot: PLE conv buffer size mismatch at layer " +
                    std::to_string(i));
            }
        }
    }
}

void GdnRollbackSnapshot::snapshot(const ActivePrefixState& state,
                                   std::span<const std::vector<float>> ple_conv) {
    validate_state(state, ple_conv);
    std::uint8_t* dst = static_cast<std::uint8_t*>(buffer_.contents());

    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& ssm = state.ssm_states[i];
        std::uint8_t* base = dst + ssm_offsets_[i];
        if (layout_.conv_bytes_per_layer > 0) {
            std::memcpy(base, ssm.conv_ptr(), layout_.conv_bytes_per_layer);
        }
        if (layout_.ssm_bytes_per_layer > 0) {
            std::memcpy(base + layout_.conv_bytes_per_layer,
                        ssm.ssm_ptr(), layout_.ssm_bytes_per_layer);
        }
    }

    for (std::size_t i = 0; i < layout_.ple_conv_bytes_per_layer.size(); ++i) {
        const std::size_t bytes = layout_.ple_conv_bytes_per_layer[i];
        if (bytes > 0) {
            std::memcpy(dst + ple_offsets_[i], ple_conv[i].data(), bytes);
        }
    }

    base_seq_len_ = state.current_seq_len;
    has_snapshot_ = true;
}

void GdnRollbackSnapshot::restore(ActivePrefixState& state,
                                  std::span<std::vector<float>> ple_conv,
                                  std::vector<std::int32_t>* tokens) const {
    if (!has_snapshot_) {
        throw std::logic_error("GdnRollbackSnapshot::restore: no active snapshot");
    }
    validate_state(state, ple_conv);
    const std::uint8_t* src = static_cast<const std::uint8_t*>(buffer_.contents());

    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        auto& ssm = state.ssm_states[i];
        const std::uint8_t* base = src + ssm_offsets_[i];
        if (layout_.conv_bytes_per_layer > 0) {
            std::memcpy(ssm.conv_ptr(), base, layout_.conv_bytes_per_layer);
        }
        if (layout_.ssm_bytes_per_layer > 0) {
            std::memcpy(ssm.ssm_ptr(), base + layout_.conv_bytes_per_layer,
                        layout_.ssm_bytes_per_layer);
        }
    }

    for (std::size_t i = 0; i < layout_.ple_conv_bytes_per_layer.size(); ++i) {
        const std::size_t bytes = layout_.ple_conv_bytes_per_layer[i];
        if (bytes > 0) {
            std::memcpy(ple_conv[i].data(), src + ple_offsets_[i], bytes);
        }
    }

    // In-place KV Page tail trim back to the pre-verify boundary.
    state.current_seq_len = base_seq_len_;
    if (tokens != nullptr && tokens->size() > base_seq_len_) {
        tokens->resize(base_seq_len_);
    }
}

} // namespace m1infer::core
