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

namespace {

constexpr std::size_t kUndoAlign = 256u;

inline std::size_t align_up_size(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline std::uint16_t float_to_f16_bits(float v) noexcept {
    const __fp16 h = static_cast<__fp16>(v);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_bits_to_float(std::uint16_t bits) noexcept {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

} // namespace

std::uint64_t GdnReplayLayout::raw_bytes() const noexcept {
    std::uint64_t off = 0;
    // GPU undo logs first (each layer 256-byte aligned for Metal offsets).
    const std::size_t per_undo = undo_bytes_per_layer();
    for (std::uint32_t i = 0; i < n_ssm_layers; ++i) {
        off = align_up_size(static_cast<std::size_t>(off), kUndoAlign);
        off += static_cast<std::uint64_t>(per_undo);
    }
    // Exact FP16 conv_state anchors + extra FP16 qkv rows.
    const std::uint64_t per_conv =
        static_cast<std::uint64_t>(conv_anchor_bytes_per_layer()) +
        static_cast<std::uint64_t>(qkv_extra_bytes_per_layer());
    off += static_cast<std::uint64_t>(n_ssm_layers) * per_conv;
    for (std::size_t b : ple_conv_bytes_per_layer) {
        off += static_cast<std::uint64_t>(b);
    }
    return off;
}

GdnReplayLayout GdnReplayLayout::from_config(
    std::uint32_t n_ssm_layers,
    const metal::GatedDeltaNetConfig& ssm_cfg,
    std::uint32_t max_verify_tokens,
    std::vector<std::size_t> ple_conv_bytes,
    std::uint32_t ple_conv_history_len) {
    GdnReplayLayout layout;
    layout.n_ssm_layers = n_ssm_layers;
    layout.n_k_heads = ssm_cfg.n_k_heads;
    layout.n_v_heads = ssm_cfg.n_v_heads;
    layout.d_head = ssm_cfg.d_head;
    layout.conv_kernel = ssm_cfg.conv_kernel;
    layout.max_verify_tokens = max_verify_tokens;
    layout.ple_conv_history_len = ple_conv_history_len;
    layout.ple_conv_bytes_per_layer = std::move(ple_conv_bytes);
    return layout;
}

GdnReplayLayout GdnReplayLayout::from_state(
    const ActivePrefixState& state,
    std::uint32_t max_verify_tokens,
    std::span<const std::vector<float>> ple_conv,
    std::uint32_t ple_conv_history_len) {
    GdnReplayLayout layout;
    layout.n_ssm_layers = static_cast<std::uint32_t>(state.ssm_states.size());
    layout.max_verify_tokens = max_verify_tokens;
    layout.ple_conv_history_len = ple_conv_history_len;
    if (!state.ssm_states.empty()) {
        const auto& cfg0 = state.ssm_states[0].config();
        layout.n_k_heads = cfg0.n_k_heads;
        layout.n_v_heads = cfg0.n_v_heads;
        layout.d_head = cfg0.d_head;
        layout.conv_kernel = cfg0.conv_kernel;
        for (std::size_t i = 1; i < state.ssm_states.size(); ++i) {
            const auto& cfgi = state.ssm_states[i].config();
            if (cfgi.n_k_heads != layout.n_k_heads ||
                cfgi.n_v_heads != layout.n_v_heads ||
                cfgi.d_head != layout.d_head ||
                cfgi.conv_kernel != layout.conv_kernel) {
                throw std::invalid_argument(
                    "GdnReplayLayout::from_state: non-uniform SSM layer configs");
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

GdnReplayRollback::GdnReplayRollback(MemoryLedger* ledger)
    : ledger_(ledger) {}

GdnReplayRollback::~GdnReplayRollback() {
    release();
}

GdnReplayRollback::GdnReplayRollback(GdnReplayRollback&& other) noexcept
    : ledger_(other.ledger_),
      buffer_(std::move(other.buffer_)),
      layout_(std::move(other.layout_)),
      undo_offsets_(std::move(other.undo_offsets_)),
      conv_anchor_offsets_(std::move(other.conv_anchor_offsets_)),
      qkv_extra_offsets_(std::move(other.qkv_extra_offsets_)),
      ple_offsets_(std::move(other.ple_offsets_)),
      reserved_bytes_(other.reserved_bytes_),
      storage_bytes_(other.storage_bytes_),
      base_seq_len_(other.base_seq_len_),
      verify_tokens_(other.verify_tokens_),
      has_record_(other.has_record_) {
    other.ledger_ = nullptr;
    other.reserved_bytes_ = 0;
    other.storage_bytes_ = 0;
    other.base_seq_len_ = 0;
    other.verify_tokens_ = 0;
    other.has_record_ = false;
}

GdnReplayRollback& GdnReplayRollback::operator=(GdnReplayRollback&& other) noexcept {
    if (this != &other) {
        release();
        ledger_ = other.ledger_;
        buffer_ = std::move(other.buffer_);
        layout_ = std::move(other.layout_);
        undo_offsets_ = std::move(other.undo_offsets_);
        conv_anchor_offsets_ = std::move(other.conv_anchor_offsets_);
        qkv_extra_offsets_ = std::move(other.qkv_extra_offsets_);
        ple_offsets_ = std::move(other.ple_offsets_);
        reserved_bytes_ = other.reserved_bytes_;
        storage_bytes_ = other.storage_bytes_;
        base_seq_len_ = other.base_seq_len_;
        verify_tokens_ = other.verify_tokens_;
        has_record_ = other.has_record_;

        other.ledger_ = nullptr;
        other.reserved_bytes_ = 0;
        other.storage_bytes_ = 0;
        other.base_seq_len_ = 0;
        other.verify_tokens_ = 0;
        other.has_record_ = false;
    }
    return *this;
}

void GdnReplayRollback::compute_offsets(const GdnReplayLayout& layout) {
    undo_offsets_.resize(layout.n_ssm_layers);
    conv_anchor_offsets_.resize(layout.n_ssm_layers);
    qkv_extra_offsets_.resize(layout.n_ssm_layers);

    std::size_t off = 0;
    const std::size_t per_undo = layout.undo_bytes_per_layer();
    for (std::uint32_t i = 0; i < layout.n_ssm_layers; ++i) {
        off = align_up_size(off, kUndoAlign);
        undo_offsets_[i] = off;
        off += per_undo;
    }
    const std::size_t anchor_bytes = layout.conv_anchor_bytes_per_layer();
    const std::size_t extra_bytes = layout.qkv_extra_bytes_per_layer();
    for (std::uint32_t i = 0; i < layout.n_ssm_layers; ++i) {
        conv_anchor_offsets_[i] = off;
        off += anchor_bytes;
        qkv_extra_offsets_[i] = off;
        off += extra_bytes;
    }
    ple_offsets_.resize(layout.ple_conv_bytes_per_layer.size());
    for (std::size_t i = 0; i < layout.ple_conv_bytes_per_layer.size(); ++i) {
        ple_offsets_[i] = off;
        off += layout.ple_conv_bytes_per_layer[i];
    }
}

void GdnReplayRollback::reserve(const GdnReplayLayout& layout) {
    const std::uint64_t raw = layout.raw_bytes();
    if (raw == 0) {
        release();
        layout_ = layout;
        compute_offsets(layout_);
        storage_bytes_ = 0;
        return;
    }

    const std::uint64_t aligned = page_align(raw);
    if (buffer_.valid() && reserved_bytes_ >= aligned) {
        layout_ = layout;
        compute_offsets(layout_);
        storage_bytes_ = raw;
        has_record_ = false;
        verify_tokens_ = 0;
        return;
    }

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

    const std::uint64_t old_reserved = reserved_bytes_;
    buffer_ = std::move(new_buf);
    reserved_bytes_ = new_reserved;
    if (ledger_ != nullptr && old_reserved > 0) {
        ledger_->release(old_reserved, LedgerCategory::Scratch);
    }

    layout_ = layout;
    compute_offsets(layout_);
    storage_bytes_ = raw;
    has_record_ = false;
    verify_tokens_ = 0;
}

void GdnReplayRollback::ensure_for_state(const ActivePrefixState& state,
                                         std::uint32_t max_verify_tokens,
                                         std::span<const std::vector<float>> ple_conv,
                                         std::uint32_t ple_conv_history_len) {
    const auto needed =
        GdnReplayLayout::from_state(state, max_verify_tokens, ple_conv, ple_conv_history_len);
    if (buffer_.valid() &&
        layout_.n_ssm_layers == needed.n_ssm_layers &&
        layout_.n_k_heads == needed.n_k_heads &&
        layout_.n_v_heads == needed.n_v_heads &&
        layout_.d_head == needed.d_head &&
        layout_.conv_kernel == needed.conv_kernel &&
        layout_.max_verify_tokens >= needed.max_verify_tokens &&
        layout_.ple_conv_history_len == needed.ple_conv_history_len &&
        layout_.ple_conv_bytes_per_layer == needed.ple_conv_bytes_per_layer) {
        return;
    }
    reserve(needed);
}

void GdnReplayRollback::release() noexcept {
    buffer_.release();
    if (ledger_ != nullptr && reserved_bytes_ > 0) {
        try {
            ledger_->release(reserved_bytes_, LedgerCategory::Scratch);
        } catch (...) {
        }
        reserved_bytes_ = 0;
    }
    undo_offsets_.clear();
    conv_anchor_offsets_.clear();
    qkv_extra_offsets_.clear();
    ple_offsets_.clear();
    layout_ = {};
    storage_bytes_ = 0;
    base_seq_len_ = 0;
    verify_tokens_ = 0;
    has_record_ = false;
}

void GdnReplayRollback::validate_state(const ActivePrefixState& state,
                                       std::span<const std::vector<float>> ple_conv) const {
    if (!buffer_.valid()) {
        throw std::logic_error("GdnReplayRollback: buffer not allocated (call reserve first)");
    }
    if (state.ssm_states.size() != layout_.n_ssm_layers) {
        throw std::invalid_argument(
            "GdnReplayRollback: SSM layer count mismatch (got " +
            std::to_string(state.ssm_states.size()) + ", expected " +
            std::to_string(layout_.n_ssm_layers) + ")");
    }
    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        const auto& cfg = state.ssm_states[i].config();
        if (cfg.n_k_heads != layout_.n_k_heads ||
            cfg.n_v_heads != layout_.n_v_heads ||
            cfg.d_head != layout_.d_head ||
            cfg.conv_kernel != layout_.conv_kernel) {
            throw std::invalid_argument(
                "GdnReplayRollback: SSM config mismatch at layer " + std::to_string(i));
        }
    }
    if (!layout_.ple_conv_bytes_per_layer.empty()) {
        if (ple_conv.size() != layout_.ple_conv_bytes_per_layer.size()) {
            throw std::invalid_argument(
                "GdnReplayRollback: PLE conv layer count mismatch");
        }
        for (std::size_t i = 0; i < ple_conv.size(); ++i) {
            const std::size_t bytes = ple_conv[i].size() * sizeof(float);
            if (bytes != layout_.ple_conv_bytes_per_layer[i]) {
                throw std::invalid_argument(
                    "GdnReplayRollback: PLE conv size mismatch at layer " + std::to_string(i));
            }
            if (bytes > 0 && layout_.ple_conv_history_len > 0 &&
                (bytes % layout_.ple_conv_history_len) != 0) {
                throw std::invalid_argument(
                    "GdnReplayRollback: PLE conv bytes not divisible by ple_conv_history_len at layer " +
                    std::to_string(i));
            }
        }
    }
}

void GdnReplayRollback::begin_verify(const ActivePrefixState& state,
                                     std::uint32_t n_verify_tokens,
                                     std::span<const std::vector<float>> ple_conv) {
    validate_state(state, ple_conv);
    if (n_verify_tokens == 0 || n_verify_tokens > layout_.max_verify_tokens) {
        throw std::invalid_argument(
            "GdnReplayRollback::begin_verify: n_verify_tokens out of range");
    }

    std::uint8_t* dst = static_cast<std::uint8_t*>(buffer_.contents());
    const std::size_t conv_elems =
        static_cast<std::size_t>(layout_.conv_history_len()) * layout_.qkv_dim();

    for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
        if (conv_elems > 0) {
            const float* src_f32 = state.ssm_states[i].conv_ptr();
            auto* dst_f16 = reinterpret_cast<std::uint16_t*>(dst + conv_anchor_offsets_[i]);
            for (std::size_t e = 0; e < conv_elems; ++e) {
                dst_f16[e] = float_to_f16_bits(src_f32[e]);
            }
        }
    }

    for (std::size_t i = 0; i < layout_.ple_conv_bytes_per_layer.size(); ++i) {
        const std::size_t bytes = layout_.ple_conv_bytes_per_layer[i];
        if (bytes > 0) {
            std::memcpy(dst + ple_offsets_[i], ple_conv[i].data(), bytes);
        }
    }

    base_seq_len_ = state.current_seq_len;
    verify_tokens_ = n_verify_tokens;
    has_record_ = true;
}

void GdnReplayRollback::record_layer_qkv(std::uint32_t layer_idx, const void* qkv_f16_ptr) {
    if (!has_record_) {
        throw std::logic_error("GdnReplayRollback::record_layer_qkv: no active verify record");
    }
    if (layer_idx >= layout_.n_ssm_layers) {
        throw std::out_of_range("GdnReplayRollback::record_layer_qkv: layer index out of range");
    }
    const std::uint32_t hist = layout_.conv_history_len();
    if (verify_tokens_ <= hist || qkv_f16_ptr == nullptr) {
        return;
    }
    const std::size_t extra_rows = static_cast<std::size_t>(verify_tokens_ - hist);
    const std::size_t bytes = extra_rows * layout_.qkv_dim() * sizeof(std::uint16_t);
    std::uint8_t* dst = static_cast<std::uint8_t*>(buffer_.contents()) + qkv_extra_offsets_[layer_idx];
    std::memcpy(dst, qkv_f16_ptr, bytes);
}

GdnUndoLogSlice GdnReplayRollback::layer_undo_slice(std::uint32_t layer_idx) const {
    if (!buffer_.valid()) {
        throw std::logic_error("GdnReplayRollback::layer_undo_slice: buffer not allocated");
    }
    if (layer_idx >= layout_.n_ssm_layers) {
        throw std::out_of_range("GdnReplayRollback::layer_undo_slice: layer index out of range");
    }
    const std::size_t k_off = undo_offsets_[layer_idx];
    const std::size_t d_off = k_off + layout_.undo_k_bytes_per_layer();
    const std::size_t g_off = d_off + layout_.undo_delta_bytes_per_layer();
    return GdnUndoLogSlice{buffer_.native_buffer(), k_off, d_off, g_off, layout_.max_verify_tokens};
}

GdnQkvExtraSlice GdnReplayRollback::layer_qkv_extra_slice(std::uint32_t layer_idx) const {
    if (!buffer_.valid()) {
        throw std::logic_error("GdnReplayRollback::layer_qkv_extra_slice: buffer not allocated");
    }
    if (layer_idx >= layout_.n_ssm_layers) {
        throw std::out_of_range("GdnReplayRollback::layer_qkv_extra_slice: layer index out of range");
    }
    const std::size_t bytes = layout_.qkv_extra_bytes_per_layer();
    return GdnQkvExtraSlice{bytes > 0 ? buffer_.native_buffer() : nullptr,
                            qkv_extra_offsets_[layer_idx], bytes};
}

void GdnReplayRollback::restore_conv_and_trim(ActivePrefixState& state,
                                              std::uint32_t accepted,
                                              std::span<std::vector<float>> ple_conv,
                                              std::vector<std::int32_t>* tokens) const {
    if (!has_record_) {
        throw std::logic_error("GdnReplayRollback::restore_conv_and_trim: no active verify record");
    }
    if (accepted > verify_tokens_) {
        throw std::invalid_argument("GdnReplayRollback: accepted > verify_tokens");
    }
    validate_state(state, ple_conv);

    const std::uint8_t* src = static_cast<const std::uint8_t*>(buffer_.contents());
    const std::int32_t hist = static_cast<std::int32_t>(layout_.conv_history_len());
    const std::int32_t m = static_cast<std::int32_t>(verify_tokens_);
    const std::int32_t a = static_cast<std::int32_t>(accepted);
    const std::size_t qkv_dim = static_cast<std::size_t>(layout_.qkv_dim());

    // Reconstruct exact conv_state at position `a` in-place.
    // Iterating h from hist-1 down to 0 is overwrite-safe because for any
    // slot copied from conv_state_M, src_h = a - m + h <= h since a <= m.
    if (hist > 0 && accepted < verify_tokens_) {
        for (std::size_t i = 0; i < state.ssm_states.size(); ++i) {
            float* conv = state.ssm_states[i].conv_ptr();
            const auto* anchor = reinterpret_cast<const std::uint16_t*>(src + conv_anchor_offsets_[i]);
            const auto* extra = reinterpret_cast<const std::uint16_t*>(src + qkv_extra_offsets_[i]);

            for (std::int32_t h = hist - 1; h >= 0; --h) {
                const std::int32_t idx = a - hist + h;
                float* dst_row = conv + static_cast<std::size_t>(h) * qkv_dim;
                if (idx < 0) {
                    const std::uint16_t* src_row = anchor + static_cast<std::size_t>(hist + idx) * qkv_dim;
                    for (std::size_t c = 0; c < qkv_dim; ++c) {
                        dst_row[c] = f16_bits_to_float(src_row[c]);
                    }
                } else if (idx < m - hist) {
                    const std::uint16_t* src_row = extra + static_cast<std::size_t>(idx) * qkv_dim;
                    for (std::size_t c = 0; c < qkv_dim; ++c) {
                        dst_row[c] = f16_bits_to_float(src_row[c]);
                    }
                } else {
                    const std::int32_t src_h = idx - (m - hist);
                    if (src_h != h) {
                        const float* src_row = conv + static_cast<std::size_t>(src_h) * qkv_dim;
                        std::memcpy(dst_row, src_row, qkv_dim * sizeof(float));
                    }
                }
            }
        }
    }

    // Rewind PLE conv history to base_seq_len_ + accepted in-place.
    // On full accept (accepted == verify_tokens_), leave ple_conv untouched.
    if (accepted < verify_tokens_) {
        const std::int32_t p_hist = static_cast<std::int32_t>(layout_.ple_conv_history_len);
        for (std::size_t i = 0; i < layout_.ple_conv_bytes_per_layer.size(); ++i) {
            const std::size_t bytes = layout_.ple_conv_bytes_per_layer[i];
            if (bytes == 0) {
                continue;
            }
            const std::uint8_t* anchor_bytes = src + ple_offsets_[i];
            auto* dst_bytes = reinterpret_cast<std::uint8_t*>(ple_conv[i].data());
            if (accepted == 0) {
                std::memcpy(dst_bytes, anchor_bytes, bytes);
                continue;
            }
            if (p_hist <= 0 || m > p_hist) {
                throw std::logic_error(
                    "GdnReplayRollback::restore_conv_and_trim: partial-accept PLE conv rewind "
                    "requires 0 < verify_tokens <= ple_conv_history_len");
            }
            const std::size_t row_bytes = bytes / static_cast<std::size_t>(p_hist);
            // Iterating h from p_hist-1 down to 0 is overwrite-safe because for
            // any slot copied from C_M, src_h = a + h - m <= h since a <= m.
            for (std::int32_t h = p_hist - 1; h >= 0; --h) {
                std::uint8_t* dst_row = dst_bytes + static_cast<std::size_t>(h) * row_bytes;
                const std::int32_t combined = a + h;
                if (combined < p_hist) {
                    std::memcpy(dst_row,
                                anchor_bytes + static_cast<std::size_t>(combined) * row_bytes,
                                row_bytes);
                } else {
                    const std::int32_t src_h = combined - m;
                    if (src_h != h) {
                        std::memcpy(dst_row,
                                    dst_bytes + static_cast<std::size_t>(src_h) * row_bytes,
                                    row_bytes);
                    }
                }
            }
        }
    }

    const std::uint32_t target_len = base_seq_len_ + accepted;
    state.current_seq_len = target_len;
    if (tokens != nullptr && tokens->size() > target_len) {
        tokens->resize(target_len);
    }
}

void GdnReplayRollback::rollback_to(void* cmd_buf,
                                    metal::GatedDeltaNet& gdn,
                                    ActivePrefixState& state,
                                    std::uint32_t accepted,
                                    std::span<std::vector<float>> ple_conv,
                                    std::vector<std::int32_t>* tokens,
                                    bool keep_record) {
    restore_conv_and_trim(state, accepted, ple_conv, tokens);
    if (accepted < verify_tokens_) {
        for (std::uint32_t i = 0; i < layout_.n_ssm_layers; ++i) {
            const auto slice = layer_undo_slice(i);
            gdn.rollback_inverse(
                cmd_buf,
                state.ssm_states[i].config(),
                state.ssm_states[i],
                slice.buffer,
                slice.k_offset,
                slice.delta_offset,
                slice.g_offset,
                verify_tokens_,
                accepted);
        }
    }
    if (keep_record) {
        verify_tokens_ = accepted;
    } else {
        has_record_ = false;
        verify_tokens_ = 0;
    }
}

} // namespace m1infer::core
