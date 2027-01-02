#include <m1infer/core/prefix_state.hpp>

#include <m1infer/core/prefix_pool.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <utility>

namespace m1infer::core {

namespace {

constexpr std::uint64_t kDefaultPrefixRamHeadroom = 512ULL * 1024ULL * 1024ULL;

// Numeric tags are part of the on-disk Prefix Store format (qwen4exp_prefix.cpp).
// Do not renumber.
enum class Qwen4CheckpointRecordKind : std::uint32_t {
    SsmConv = 0,
    SsmState = 1,
    PleConv = 2,
    HiddenStreams = 3,
};

void append_tlv(std::vector<std::uint8_t>& out,
                std::uint32_t layer,
                Qwen4CheckpointRecordKind kind,
                const std::uint8_t* data,
                std::uint64_t bytes) {
    if (data == nullptr || bytes == 0) {
        return;
    }
    const std::uint32_t kind_tag = static_cast<std::uint32_t>(kind);
    const std::size_t off = out.size();
    out.resize(off + 16 + static_cast<std::size_t>(bytes));
    std::memcpy(out.data() + off, &layer, sizeof(layer));
    std::memcpy(out.data() + off + 4, &kind_tag, sizeof(kind_tag));
    std::memcpy(out.data() + off + 8, &bytes, sizeof(bytes));
    std::memcpy(out.data() + off + 16, data, static_cast<std::size_t>(bytes));
}

std::uint64_t estimated_async_payload_bytes(std::size_t n_kv_layers,
                                            std::size_t n_pages,
                                            std::uint64_t page_bytes_per_layer,
                                            const PrefixCheckpointData* checkpoint,
                                            std::size_t token_count) {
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

std::vector<LayerStateSpec> synthesize_layers(const PrefixStateConfig& cfg) {
    if (!cfg.layers.empty()) {
        return cfg.layers;
    }
    std::vector<LayerStateSpec> layers;
    layers.reserve(cfg.kv_layers + cfg.opaque_layers);
    for (std::uint32_t i = 0; i < cfg.kv_layers; ++i) {
        LayerStateSpec spec;
        spec.layer_idx = i;
        spec.kind = LayerStateKind::PagedGlobalKV;
        spec.kv_page_bytes = cfg.page_bytes_per_layer;
        layers.push_back(spec);
    }
    for (std::uint32_t i = 0; i < cfg.opaque_layers; ++i) {
        LayerStateSpec spec;
        spec.layer_idx = cfg.kv_layers + i;
        spec.kind = LayerStateKind::OpaqueCheckpointState;
        layers.push_back(spec);
    }
    return layers;
}

// ---------------------------------------------------------------------------
// Built-in family checkpoint adapters
// ---------------------------------------------------------------------------

class SsmCheckpointAdapter final : public PrefixCheckpointAdapter {
public:
    WarmAbortPolicy abort_policy() const noexcept override {
        return WarmAbortPolicy::PreserveCaptured;
    }

    PrefixCheckpointData capture(const void* raw_state,
                                 CheckpointKind kind,
                                 std::uint32_t token_pos,
                                 std::uint64_t branch_id) const override {
        if (raw_state == nullptr) {
            throw std::invalid_argument("SsmCheckpointAdapter::capture: null state");
        }
        const auto& state = *static_cast<const SsmCheckpointState*>(raw_state);
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = token_pos;
        cp.branch_id = branch_id;
        cp.layer_blobs.resize(state.layers.size());
        std::uint64_t total_bytes = 0;
        for (std::size_t i = 0; i < state.layers.size(); ++i) {
            const auto& layer = state.layers[i];
            cp.layer_blobs[i].resize(layer.conv_bytes + layer.ssm_bytes);
            if (layer.conv_bytes > 0) {
                std::memcpy(cp.layer_blobs[i].data(), layer.conv_ptr, layer.conv_bytes);
            }
            if (layer.ssm_bytes > 0) {
                std::memcpy(cp.layer_blobs[i].data() + layer.conv_bytes,
                            layer.ssm_ptr, layer.ssm_bytes);
            }
            total_bytes += layer.conv_bytes + layer.ssm_bytes;
        }
        cp.accounted_bytes = total_bytes;
        return cp;
    }

    void restore(void* raw_state, const PrefixCheckpointData& cp) const override {
        if (raw_state == nullptr) {
            throw std::invalid_argument("SsmCheckpointAdapter::restore: null state");
        }
        auto& state = *static_cast<SsmCheckpointState*>(raw_state);
        if (cp.layer_blobs.size() != state.layers.size()) {
            throw std::runtime_error(
                "SsmCheckpointAdapter::restore: SSM layer count mismatch");
        }
        for (std::size_t i = 0; i < state.layers.size(); ++i) {
            auto& layer = state.layers[i];
            if (cp.layer_blobs[i].size() != layer.conv_bytes + layer.ssm_bytes) {
                throw std::runtime_error(
                    "SsmCheckpointAdapter::restore: SSM state size mismatch");
            }
            if (layer.conv_bytes > 0) {
                std::memcpy(layer.conv_ptr, cp.layer_blobs[i].data(), layer.conv_bytes);
            }
            if (layer.ssm_bytes > 0) {
                std::memcpy(layer.ssm_ptr,
                            cp.layer_blobs[i].data() + layer.conv_bytes, layer.ssm_bytes);
            }
        }
    }
};

class SwaCheckpointAdapter final : public PrefixCheckpointAdapter {
public:
    explicit SwaCheckpointAdapter(std::uint32_t sliding_window)
        : sliding_window_(sliding_window) {}

    WarmAbortPolicy abort_policy() const noexcept override {
        return WarmAbortPolicy::AbortCheckpointOnly;
    }

    PrefixCheckpointData capture(const void* raw_state,
                                 CheckpointKind kind,
                                 std::uint32_t token_pos,
                                 std::uint64_t branch_id) const override {
        if (raw_state == nullptr) {
            throw std::invalid_argument("SwaCheckpointAdapter::capture: null state");
        }
        const auto& state = *static_cast<const SwaCheckpointState*>(raw_state);
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = token_pos;
        cp.branch_id = branch_id;

        const std::uint32_t begin =
            token_pos > sliding_window_ ? token_pos - sliding_window_ : 0;
        const std::uint32_t n_tok = token_pos - begin;

        std::uint64_t total = 0;
        cp.layer_blobs.reserve(state.layers.size());
        for (const auto& layer : state.layers) {
            const std::size_t head_stride =
                static_cast<std::size_t>(layer.page_tokens) * layer.row_bytes;
            std::vector<std::uint8_t> blob;
            blob.reserve(static_cast<std::size_t>(n_tok) * layer.n_kv_heads *
                         layer.row_bytes * 2);
            for (std::uint32_t t = begin; t < token_pos; ++t) {
                const std::uint32_t phys = layer.page_table[t / layer.page_tokens];
                const std::size_t tok_off =
                    static_cast<std::size_t>(t % layer.page_tokens) * layer.row_bytes;
                for (std::uint32_t h = 0; h < layer.n_kv_heads; ++h) {
                    const std::size_t off =
                        static_cast<std::size_t>(phys) * layer.page_stride_bytes +
                        static_cast<std::size_t>(h) * head_stride + tok_off;
                    blob.insert(blob.end(), layer.k_base + off,
                                layer.k_base + off + layer.row_bytes);
                    blob.insert(blob.end(), layer.v_base + off,
                                layer.v_base + off + layer.row_bytes);
                }
            }
            total += blob.size();
            cp.layer_blobs.push_back(std::move(blob));
        }
        cp.accounted_bytes = total;
        return cp;
    }

    void restore(void* raw_state, const PrefixCheckpointData& cp) const override {
        if (cp.layer_blobs.empty()) {
            return; // metadata-only checkpoint
        }
        if (raw_state == nullptr) {
            throw std::invalid_argument("SwaCheckpointAdapter::restore: null state");
        }
        auto& state = *static_cast<SwaCheckpointState*>(raw_state);
        if (cp.layer_blobs.size() != state.layers.size()) {
            throw std::runtime_error(
                "SwaCheckpointAdapter::restore: SWA layer count mismatch");
        }
        const std::uint32_t begin =
            cp.token_pos > sliding_window_ ? cp.token_pos - sliding_window_ : 0;
        const std::uint32_t n_tok = cp.token_pos - begin;

        for (std::size_t i = 0; i < state.layers.size(); ++i) {
            const auto& layer = state.layers[i];
            const auto& blob = cp.layer_blobs[i];
            const std::size_t expected =
                static_cast<std::size_t>(n_tok) * layer.n_kv_heads * layer.row_bytes * 2;
            if (blob.size() != expected) {
                throw std::runtime_error(
                    "SwaCheckpointAdapter::restore: SWA window blob size mismatch");
            }
            const std::size_t head_stride =
                static_cast<std::size_t>(layer.page_tokens) * layer.row_bytes;
            const std::uint8_t* src = blob.data();
            for (std::uint32_t t = begin; t < cp.token_pos; ++t) {
                const std::uint32_t phys = layer.page_table[t / layer.page_tokens];
                const std::size_t tok_off =
                    static_cast<std::size_t>(t % layer.page_tokens) * layer.row_bytes;
                for (std::uint32_t h = 0; h < layer.n_kv_heads; ++h) {
                    const std::size_t off =
                        static_cast<std::size_t>(phys) * layer.page_stride_bytes +
                        static_cast<std::size_t>(h) * head_stride + tok_off;
                    std::memcpy(layer.k_base + off, src, layer.row_bytes);
                    src += layer.row_bytes;
                    std::memcpy(layer.v_base + off, src, layer.row_bytes);
                    src += layer.row_bytes;
                }
            }
        }
    }

private:
    std::uint32_t sliding_window_;
};

class Qwen4ExpCheckpointAdapter final : public PrefixCheckpointAdapter {
public:
    WarmAbortPolicy abort_policy() const noexcept override {
        return WarmAbortPolicy::PreserveCaptured;
    }

    bool restore_reuses_resident_pages() const noexcept override { return false; }

    PrefixCheckpointData capture(const void* raw_state,
                                 CheckpointKind kind,
                                 std::uint32_t token_pos,
                                 std::uint64_t branch_id) const override {
        if (raw_state == nullptr) {
            throw std::invalid_argument(
                "Qwen4ExpCheckpointAdapter::capture: null state");
        }
        const auto& state = *static_cast<const Qwen4ExpCheckpointState*>(raw_state);
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = token_pos;
        cp.branch_id = branch_id;

        std::vector<std::uint8_t> payload;
        for (const auto& layer : state.layers) {
            append_tlv(payload, layer.layer_idx, Qwen4CheckpointRecordKind::SsmConv,
                       layer.ssm_conv_ptr, layer.ssm_conv_bytes);
            append_tlv(payload, layer.layer_idx, Qwen4CheckpointRecordKind::SsmState,
                       layer.ssm_state_ptr, layer.ssm_state_bytes);
            append_tlv(payload, layer.layer_idx, Qwen4CheckpointRecordKind::PleConv,
                       layer.ple_conv_ptr, layer.ple_conv_bytes);
        }
        append_tlv(payload, 0, Qwen4CheckpointRecordKind::HiddenStreams,
                   state.hidden_streams_ptr, state.hidden_streams_bytes);

        cp.accounted_bytes = payload.size();
        cp.layer_blobs.push_back(std::move(payload));
        return cp;
    }

    void restore(void* raw_state, const PrefixCheckpointData& cp) const override {
        if (raw_state == nullptr) {
            throw std::invalid_argument(
                "Qwen4ExpCheckpointAdapter::restore: null state");
        }
        auto& state = *static_cast<Qwen4ExpCheckpointState*>(raw_state);
        std::vector<std::uint8_t> payload;
        for (const auto& b : cp.layer_blobs) {
            payload.insert(payload.end(), b.begin(), b.end());
        }

        auto find_layer = [&](std::uint32_t layer_idx) -> Qwen4ExpLayerStateView* {
            for (auto& l : state.layers) {
                if (l.layer_idx == layer_idx) {
                    return &l;
                }
            }
            return nullptr;
        };

        std::size_t off = 0;
        while (off + 16 <= payload.size()) {
            std::uint32_t layer_idx = 0;
            std::uint32_t kind_tag = 0;
            std::uint64_t bytes = 0;
            std::memcpy(&layer_idx, payload.data() + off, sizeof(layer_idx));
            std::memcpy(&kind_tag, payload.data() + off + 4, sizeof(kind_tag));
            std::memcpy(&bytes, payload.data() + off + 8, sizeof(bytes));
            off += 16;
            if (off + bytes > payload.size()) {
                throw std::runtime_error(
                    "Qwen4ExpCheckpointAdapter::restore: truncated TLV payload");
            }
            const std::uint8_t* src = payload.data() + off;
            off += static_cast<std::size_t>(bytes);

            const auto kind = static_cast<Qwen4CheckpointRecordKind>(kind_tag);
            if (kind == Qwen4CheckpointRecordKind::HiddenStreams) {
                if (state.hidden_streams_ptr == nullptr ||
                    bytes != state.hidden_streams_bytes) {
                    throw std::runtime_error(
                        "Qwen4ExpCheckpointAdapter::restore: HiddenStreams size mismatch");
                }
                std::memcpy(state.hidden_streams_ptr, src,
                            static_cast<std::size_t>(bytes));
                continue;
            }

            auto* layer = find_layer(layer_idx);
            if (layer == nullptr) {
                throw std::runtime_error(
                    "Qwen4ExpCheckpointAdapter::restore: unknown layer index");
            }
            switch (kind) {
            case Qwen4CheckpointRecordKind::SsmConv:
                if (layer->ssm_conv_ptr == nullptr || bytes != layer->ssm_conv_bytes) {
                    throw std::runtime_error(
                        "Qwen4ExpCheckpointAdapter::restore: SsmConv size mismatch");
                }
                std::memcpy(layer->ssm_conv_ptr, src, static_cast<std::size_t>(bytes));
                break;
            case Qwen4CheckpointRecordKind::SsmState:
                if (layer->ssm_state_ptr == nullptr || bytes != layer->ssm_state_bytes) {
                    throw std::runtime_error(
                        "Qwen4ExpCheckpointAdapter::restore: SsmState size mismatch");
                }
                std::memcpy(layer->ssm_state_ptr, src, static_cast<std::size_t>(bytes));
                break;
            case Qwen4CheckpointRecordKind::PleConv:
                if (layer->ple_conv_ptr == nullptr || bytes != layer->ple_conv_bytes) {
                    throw std::runtime_error(
                        "Qwen4ExpCheckpointAdapter::restore: PleConv size mismatch");
                }
                std::memcpy(layer->ple_conv_ptr, src, static_cast<std::size_t>(bytes));
                break;
            case Qwen4CheckpointRecordKind::HiddenStreams:
                break;
            }
        }
        if (off != payload.size()) {
            throw std::runtime_error(
                "Qwen4ExpCheckpointAdapter::restore: trailing bytes in TLV payload");
        }
    }
};

struct SegmentUnpinGuard {
    PrefixStore* store = nullptr;
    std::uint64_t seg_id = 0;
    bool armed = true;

    ~SegmentUnpinGuard() noexcept {
        if (armed && store != nullptr) {
            try {
                store->unpin_segment(seg_id);
            } catch (...) {
            }
        }
    }

    void release() noexcept {
        if (armed && store != nullptr) {
            armed = false;
            store->unpin_segment(seg_id);
        }
    }
};

} // namespace

std::shared_ptr<PrefixCheckpointAdapter> make_ssm_checkpoint_adapter() {
    return std::make_shared<SsmCheckpointAdapter>();
}

std::shared_ptr<PrefixCheckpointAdapter> make_swa_checkpoint_adapter(
    std::uint32_t sliding_window) {
    return std::make_shared<SwaCheckpointAdapter>(sliding_window);
}

std::shared_ptr<PrefixCheckpointAdapter> make_qwen4exp_checkpoint_adapter() {
    return std::make_shared<Qwen4ExpCheckpointAdapter>();
}

// ---------------------------------------------------------------------------
// PrefixState::Lease
// ---------------------------------------------------------------------------

PrefixState::Lease::Lease(PrefixState* owner,
                          PinnedBranchGuard guard,
                          std::uint64_t branch_id,
                          PrefixAdmissionResult admission,
                          std::uint32_t lcp_tokens,
                          std::uint32_t cache_n,
                          bool tail_needs_cow,
                          std::shared_ptr<const PrefixCheckpointData> checkpoint,
                          bool restored_from_store,
                          double restore_ms) noexcept
    : owner_(owner)
    , guard_(std::move(guard))
    , branch_id_(branch_id)
    , admission_(std::move(admission))
    , lcp_tokens_(lcp_tokens)
    , cache_n_(cache_n)
    , tail_needs_cow_(tail_needs_cow)
    , checkpoint_(std::move(checkpoint))
    , restored_from_store_(restored_from_store)
    , restore_ms_(restore_ms)
    , last_checkpoint_pos_(cache_n) {}

PrefixState::Lease::~Lease() noexcept {
    abort();
}

void PrefixState::Lease::reset_from(Lease&& other) noexcept {
    owner_ = other.owner_;
    guard_ = std::move(other.guard_);
    branch_id_ = other.branch_id_;
    admission_ = std::move(other.admission_);
    lcp_tokens_ = other.lcp_tokens_;
    cache_n_ = other.cache_n_;
    tail_needs_cow_ = other.tail_needs_cow_;
    checkpoint_ = std::move(other.checkpoint_);
    restored_from_store_ = other.restored_from_store_;
    restore_ms_ = other.restore_ms_;
    last_checkpoint_pos_ = other.last_checkpoint_pos_;
    pending_checkpoints_ = std::move(other.pending_checkpoints_);

    other.owner_ = nullptr;
    other.branch_id_ = 0;
    other.lcp_tokens_ = 0;
    other.cache_n_ = 0;
    other.tail_needs_cow_ = false;
    other.restored_from_store_ = false;
    other.restore_ms_ = 0.0;
    other.last_checkpoint_pos_ = 0;
    other.pending_checkpoints_.clear();
}

PrefixState::Lease::Lease(Lease&& other) noexcept {
    reset_from(std::move(other));
}

PrefixState::Lease& PrefixState::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        abort();
        reset_from(std::move(other));
    }
    return *this;
}

std::uint32_t PrefixState::Lease::allocate_decode_page() {
    if (!active() || owner_ == nullptr) {
        throw std::runtime_error("PrefixState::Lease::allocate_decode_page: inactive lease");
    }
    return owner_->cache_->allocate_decode_page(guard_.plan().pin_handle, guard_.plan());
}

void PrefixState::Lease::capture_checkpoint(CheckpointKind kind,
                                            std::uint32_t token_pos,
                                            const void* family_state) {
    if (!active() || owner_ == nullptr) {
        throw std::runtime_error("PrefixState::Lease::capture_checkpoint: inactive lease");
    }
    if (!owner_->adapter_) {
        throw std::runtime_error(
            "PrefixState::Lease::capture_checkpoint: no checkpoint adapter configured");
    }
    auto cp = owner_->adapter_->capture(family_state, kind, token_pos, branch_id_);
    record_checkpoint(std::move(cp));
}

void PrefixState::Lease::record_checkpoint(PrefixCheckpointData checkpoint) {
    if (!active()) {
        return;
    }
    if (checkpoint.branch_id == 0) {
        checkpoint.branch_id = branch_id_;
    }
    if (checkpoint.token_pos > last_checkpoint_pos_) {
        last_checkpoint_pos_ = checkpoint.token_pos;
    }
    pending_checkpoints_.push_back(std::move(checkpoint));
}

bool PrefixState::Lease::should_capture_abort_checkpoint(
    std::uint32_t completed_tokens, bool mid_chunk_abort) const noexcept {
    if (owner_ == nullptr) {
        return false;
    }
    const auto policy = owner_->abort_policy();
    if (policy == WarmAbortPolicy::PreserveCaptured && mid_chunk_abort) {
        return false;
    }
    const std::uint32_t baseline =
        (policy == WarmAbortPolicy::AbortCheckpointOnly) ? cache_n_ : last_checkpoint_pos_;
    if (completed_tokens <= baseline) {
        return false;
    }
    return (completed_tokens - baseline) >=
           owner_->cfg_.abort_checkpoint_min_new_tokens;
}

void PrefixState::Lease::commit(std::span<const std::int32_t> tokens,
                                std::uint32_t newly_evaluated_tokens) {
    if (!active() || owner_ == nullptr) {
        return;
    }
    PrefixState* owner = owner_;
    const auto page_table_copy = guard_.plan().page_table;
    auto cps = std::move(pending_checkpoints_);
    pending_checkpoints_.clear();

    const PrefixCheckpointData* tip_cp = nullptr;
    PrefixCheckpointData tip_cp_copy;
    if (!cps.empty()) {
        tip_cp_copy = cps.back();
        tip_cp = &tip_cp_copy;
    }

    owner_ = nullptr;
    guard_.commit(tokens, branch_id_, std::move(cps));

    if (newly_evaluated_tokens > 0) {
        owner->maybe_enqueue_async_write_behind(
            tokens, page_table_copy, tip_cp, /*is_branch_tip=*/true,
            newly_evaluated_tokens);
    }
}

void PrefixState::Lease::abort(std::span<const std::int32_t> completed_tokens,
                               bool mid_chunk_abort,
                               const void* abort_family_state) noexcept {
    if (!active()) {
        owner_ = nullptr;
        pending_checkpoints_.clear();
        return;
    }
    PrefixState* owner = owner_;
    const std::uint32_t start = guard_.plan().start_pos;
    const auto policy = owner != nullptr ? owner->abort_policy()
                                         : WarmAbortPolicy::PreserveCaptured;

    auto captured = std::move(pending_checkpoints_);
    pending_checkpoints_.clear();

    std::optional<PrefixCheckpointData> abort_cp;
    if (owner != nullptr && abort_family_state != nullptr && owner->adapter_ &&
        should_capture_abort_checkpoint(static_cast<std::uint32_t>(completed_tokens.size()),
                                        mid_chunk_abort)) {
        try {
            abort_cp = owner->adapter_->capture(
                abort_family_state, CheckpointKind::AbortBoundary,
                static_cast<std::uint32_t>(completed_tokens.size()), branch_id_);
        } catch (...) {
            abort_cp.reset();
        }
    }

    owner_ = nullptr;

    if (policy == WarmAbortPolicy::PreserveCaptured && !captured.empty() &&
        completed_tokens.size() > start) {
        if (abort_cp.has_value()) {
            captured.push_back(std::move(*abort_cp));
        }
        try {
            guard_.commit(completed_tokens, branch_id_, std::move(captured));
            return;
        } catch (...) {
            // Fall through to safe abort/unpin if commit fails.
        }
    }

    guard_.abort(completed_tokens, branch_id_, std::move(abort_cp));
}

// ---------------------------------------------------------------------------
// PrefixState
// ---------------------------------------------------------------------------

PrefixState::PrefixState(PrefixStateConfig cfg)
    : cfg_(std::move(cfg))
    , ledger_(cfg_.ledger)
    , store_(cfg_.store)
    , model_file_fingerprint_(cfg_.model_file_fingerprint)
    , adapter_(cfg_.checkpoint_adapter)
    , max_pool_pages_(std::max<std::uint32_t>(1, cfg_.max_pool_pages)) {
    const std::uint64_t kv_backing_bytes =
        cfg_.allocate_kv_backing
            ? 2ULL * static_cast<std::uint64_t>(cfg_.kv_layers) *
                  cfg_.page_bytes_per_layer * max_pool_pages_
            : 0;

    if (ledger_ != nullptr && kv_backing_bytes > 0) {
        reserved_kv_bytes_ =
            ledger_->reserve(kv_backing_bytes, LedgerCategory::PrefixState);
        if (reserved_kv_bytes_ > 0) {
            reserved_chunks_.push_back(reserved_kv_bytes_);
        }
    }

    if (cfg_.allocate_kv_backing && cfg_.kv_layers > 0 &&
        cfg_.page_bytes_per_layer > 0) {
        const std::uint64_t pool_bytes_per_kv =
            cfg_.page_bytes_per_layer * max_pool_pages_;
        try {
            k_pools_.reserve(cfg_.kv_layers);
            v_pools_.reserve(cfg_.kv_layers);
            for (std::uint32_t l = 0; l < cfg_.kv_layers; ++l) {
                k_pools_.emplace_back(pool_bytes_per_kv);
                v_pools_.emplace_back(pool_bytes_per_kv);
            }
        } catch (...) {
            k_pools_.clear();
            v_pools_.clear();
            release_ledger();
            throw;
        }
    }

    PrefixCacheConfig cache_cfg;
    cache_cfg.page_tokens = cfg_.page_tokens == 0 ? kDefaultKvPageTokens : cfg_.page_tokens;
    cache_cfg.max_physical_pages = max_pool_pages_;
    cache_cfg.max_ram_bytes =
        cfg_.max_ram_bytes > 0 ? cfg_.max_ram_bytes
                               : kv_backing_bytes + kDefaultPrefixRamHeadroom;
    cache_cfg.historical_checkpoint_soft_cap_ratio =
        cfg_.historical_checkpoint_soft_cap_ratio;
    cache_cfg.periodic_checkpoint_interval = cfg_.periodic_checkpoint_interval;
    cache_cfg.abort_checkpoint_min_new_tokens = cfg_.abort_checkpoint_min_new_tokens;
    cache_cfg.layers = synthesize_layers(cfg_);
    cache_cfg.ledger = ledger_;
    cache_cfg.spill_callback = [this](const PrefixSpillRecord& rec) {
        if (store_ != nullptr &&
            rec.tokens.size() >= store_->config().min_sync_flush_tokens &&
            (!cache_->has_opaque_state() || rec.has_checkpoint)) {
            store_->flush_sync(
                store_scope(), rec.tokens, rec.physical_page_ids, kv_pool_view(),
                rec.has_checkpoint ? &rec.checkpoint : nullptr, rec.is_branch_tip);
        }
        if (cfg_.spill_callback) {
            cfg_.spill_callback(rec);
        }
    };
    cache_cfg.cow_page_copy = [this](std::uint32_t src_pid, std::uint32_t dst_pid,
                                     std::uint32_t valid_tokens) {
        if (cfg_.cow_page_copy) {
            cfg_.cow_page_copy(src_pid, dst_pid, valid_tokens);
        } else {
            copy_kv_page_default(src_pid, dst_pid, valid_tokens);
        }
    };

    cache_ = std::make_unique<PrefixCache>(std::move(cache_cfg));
}

WarmAbortPolicy PrefixState::abort_policy() const noexcept {
    if (adapter_) {
        return adapter_->abort_policy();
    }
    return cfg_.abort_policy;
}

bool PrefixState::restore_reuses_resident_pages() const noexcept {
    if (adapter_) {
        return adapter_->restore_reuses_resident_pages();
    }
    return cfg_.restore_reuses_resident_pages;
}

void PrefixState::attach_store(PrefixStore* store, std::uint64_t model_file_fingerprint) {
    store_ = store;
    model_file_fingerprint_ = model_file_fingerprint;
}

PrefixStoreScope PrefixState::store_scope() const {
    PrefixStoreScope scope;
    scope.model_file_fingerprint = model_file_fingerprint_;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = cfg_.store_kv_quant;
    scope.page_tokens = cfg_.page_tokens == 0 ? kDefaultKvPageTokens : cfg_.page_tokens;
    scope.num_kv_layers = cfg_.kv_layers;
    scope.num_opaque_layers = cfg_.opaque_layers;
    scope.kv_page_bytes_per_layer = cfg_.page_bytes_per_layer;
    return scope;
}

KvPoolView PrefixState::kv_pool_view() const {
    KvPoolView view;
    view.page_bytes_per_layer = cfg_.page_bytes_per_layer;
    view.k_pools.reserve(k_pools_.size());
    view.v_pools.reserve(v_pools_.size());
    for (std::size_t i = 0; i < k_pools_.size(); ++i) {
        void* k = k_pools_[i].contents();
        void* v = v_pools_[i].contents();
        if (k == nullptr || v == nullptr) {
            continue;
        }
        view.k_pools.push_back(k);
        view.v_pools.push_back(v);
    }
    return view;
}

void PrefixState::copy_kv_page_default(std::uint32_t src_pid,
                                       std::uint32_t dst_pid,
                                       std::uint32_t valid_tokens) {
    if (k_pools_.empty() || cfg_.page_bytes_per_layer == 0) {
        return;
    }
    const std::uint32_t page_tokens =
        cfg_.page_tokens == 0 ? kDefaultKvPageTokens : cfg_.page_tokens;
    const std::size_t copy_bytes =
        valid_tokens >= page_tokens
            ? static_cast<std::size_t>(cfg_.page_bytes_per_layer)
            : (static_cast<std::size_t>(cfg_.page_bytes_per_layer) * valid_tokens) /
                  page_tokens;
    if (copy_bytes == 0) {
        return;
    }
    const std::size_t src_off = static_cast<std::size_t>(src_pid) * cfg_.page_bytes_per_layer;
    const std::size_t dst_off = static_cast<std::size_t>(dst_pid) * cfg_.page_bytes_per_layer;
    for (std::size_t l = 0; l < k_pools_.size(); ++l) {
        auto* k = static_cast<std::uint8_t*>(k_pools_[l].contents());
        auto* v = static_cast<std::uint8_t*>(v_pools_[l].contents());
        if (k != nullptr) {
            std::memcpy(k + dst_off, k + src_off, copy_bytes);
        }
        if (v != nullptr) {
            std::memcpy(v + dst_off, v + src_off, copy_bytes);
        }
    }
}

bool PrefixState::try_restore_from_store(std::span<const std::int32_t> tokens,
                                         std::uint64_t branch_id,
                                         double* out_restore_ms) {
    if (store_ == nullptr || !cache_ || tokens.empty()) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto scope = store_scope();
    const auto matches = store_->find_best_matches(scope, tokens);
    if (matches.empty()) {
        return false;
    }

    const auto ram_match = cache_->lookup(tokens);
    if (ram_match.cache_n >= matches.front().token_count) {
        return false;
    }

    const auto view = kv_pool_view();
    const bool reuse = restore_reuses_resident_pages();
    for (const auto& m : matches) {
        if (ram_match.cache_n >= m.token_count) {
            break;
        }
        store_->pin_segment(m.segment_id);
        SegmentUnpinGuard seg_guard{store_, m.segment_id, true};

        const auto prefix_tokens = tokens.subspan(0, m.token_count);
        const auto match_for_plan = reuse ? ram_match : PrefixLookupResult{};
        const auto adm = cache_->check_admission(prefix_tokens, match_for_plan, 0);
        if (!adm.admitted) {
            seg_guard.release();
            return false;
        }

        PinnedBranchGuard pin_guard;
        try {
            pin_guard = PinnedBranchGuard(
                *cache_, cache_->begin_branch_write(prefix_tokens, match_for_plan));
        } catch (...) {
            seg_guard.release();
            return false;
        }

        const std::uint32_t skip_pages =
            reuse ? (ram_match.cache_n / cache_->config().page_tokens) : 0;
        auto rr = store_->restore_segment(m.segment_id, pin_guard.plan().page_table,
                                          view, skip_pages);
        seg_guard.release();

        if (!rr.ok) {
            pin_guard.abort({}, branch_id, std::nullopt);
            if (rr.corrupted) {
                continue;
            }
            return false;
        }

        std::vector<PrefixCheckpointData> cps;
        if (rr.checkpoint.has_value()) {
            cps.push_back(std::move(*rr.checkpoint));
        }
        pin_guard.commit(rr.tokens, branch_id, std::move(cps));
        if (out_restore_ms != nullptr) {
            const auto t1 = std::chrono::steady_clock::now();
            *out_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
    return false;
}

void PrefixState::maybe_enqueue_async_write_behind(
    std::span<const std::int32_t> tokens,
    std::span<const std::uint32_t> page_table,
    const PrefixCheckpointData* checkpoint,
    bool is_branch_tip,
    std::uint32_t newly_evaluated_tokens) {
    if (store_ == nullptr || !cache_) {
        return;
    }
    if (newly_evaluated_tokens < store_->config().min_async_write_tokens) {
        return;
    }
    if (tokens.size() < store_->config().min_async_write_tokens) {
        return;
    }
    if (cache_->has_opaque_state() && checkpoint == nullptr) {
        return;
    }
    const auto view = kv_pool_view();
    if (view.k_pools.empty()) {
        return;
    }
    const std::uint64_t est = estimated_async_payload_bytes(
        view.k_pools.size(), page_table.size(), view.page_bytes_per_layer,
        checkpoint, tokens.size());
    if (!store_->async_write_fits(est)) {
        return;
    }

    OwnedPrefixPayload payload;
    payload.scope = store_scope();
    payload.tokens.assign(tokens.begin(), tokens.end());
    payload.is_branch_tip = is_branch_tip;
    if (checkpoint != nullptr) {
        payload.has_checkpoint = true;
        payload.checkpoint = *checkpoint;
    }
    const std::size_t n_layers = view.k_pools.size();
    const std::size_t n_pages = page_table.size();
    const std::uint64_t pb = view.page_bytes_per_layer;
    payload.k_pages.resize(n_layers);
    payload.v_pages.resize(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        payload.k_pages[l].resize(n_pages * pb);
        payload.v_pages[l].resize(n_pages * pb);
        const auto* k_src = static_cast<const std::uint8_t*>(view.k_pools[l]);
        const auto* v_src = static_cast<const std::uint8_t*>(view.v_pools[l]);
        for (std::size_t p = 0; p < n_pages; ++p) {
            const std::size_t src_off = static_cast<std::size_t>(page_table[p]) * pb;
            const std::size_t dst_off = p * pb;
            std::memcpy(payload.k_pages[l].data() + dst_off, k_src + src_off, pb);
            std::memcpy(payload.v_pages[l].data() + dst_off, v_src + src_off, pb);
        }
    }
    store_->enqueue_async_write(std::move(payload));
}

PrefixState::Lease PrefixState::acquire(std::span<const std::int32_t> tokens,
                                        std::uint64_t branch_id,
                                        std::uint32_t gen_headroom_tokens) {
    if (!cache_) {
        Lease empty;
        empty.admission_.admitted = false;
        return empty;
    }

    double restore_ms = 0.0;
    const bool restored = try_restore_from_store(tokens, branch_id, &restore_ms);

    const auto match = cache_->lookup(tokens);
    auto admission = cache_->check_admission(tokens, match, gen_headroom_tokens);
    if (!admission.admitted) {
        cache_->log_pool_exhausted(admission.requested_tokens,
                                   admission.needed_pages, admission.snapshot);
        Lease rejected;
        rejected.branch_id_ = branch_id;
        rejected.admission_ = std::move(admission);
        rejected.lcp_tokens_ = match.lcp_tokens;
        rejected.cache_n_ = match.cache_n;
        rejected.tail_needs_cow_ = match.tail_needs_cow;
        rejected.checkpoint_ = match.checkpoint;
        rejected.restored_from_store_ = restored;
        rejected.restore_ms_ = restore_ms;
        return rejected;
    }

    PrefixCache::BranchWritePlan plan;
    try {
        plan = cache_->begin_branch_write(tokens, match);
    } catch (...) {
        Lease failed;
        failed.branch_id_ = branch_id;
        failed.admission_ = cache_->check_admission(tokens, match, gen_headroom_tokens);
        failed.admission_.admitted = false;
        failed.lcp_tokens_ = match.lcp_tokens;
        failed.cache_n_ = match.cache_n;
        failed.tail_needs_cow_ = match.tail_needs_cow;
        failed.checkpoint_ = match.checkpoint;
        failed.restored_from_store_ = restored;
        failed.restore_ms_ = restore_ms;
        return failed;
    }

    return Lease(this, PinnedBranchGuard(*cache_, std::move(plan)), branch_id,
                 std::move(admission), match.lcp_tokens, match.cache_n,
                 match.tail_needs_cow, match.checkpoint, restored, restore_ms);
}

void PrefixState::restore_checkpoint(void* family_state,
                                     const PrefixCheckpointData& cp) const {
    if (!adapter_) {
        throw std::runtime_error(
            "PrefixState::restore_checkpoint: no checkpoint adapter configured");
    }
    adapter_->restore(family_state, cp);
}

void PrefixState::add_checkpoint(std::span<const std::int32_t> tokens,
                                 PrefixCheckpointData checkpoint) {
    if (!cache_) {
        return;
    }
    cache_->add_checkpoint(tokens, std::move(checkpoint));
}

std::size_t PrefixState::spill_all(bool clear_after) {
    std::size_t flushed = 0;
    if (store_ != nullptr && cache_) {
        store_->drain_async_writes();
        const auto scope = store_scope();
        const auto view = kv_pool_view();
        const auto recs =
            cache_->snapshot_flushable_prefixes(store_->config().min_sync_flush_tokens);
        for (const auto& rec : recs) {
            if (cache_->has_opaque_state() && !rec.has_checkpoint) {
                continue;
            }
            const auto meta = store_->flush_sync(
                scope, rec.tokens, rec.physical_page_ids, view,
                rec.has_checkpoint ? &rec.checkpoint : nullptr, rec.is_branch_tip);
            if (meta.has_value()) {
                ++flushed;
            }
        }
    }
    if (clear_after && cache_) {
        cache_->clear();
    }
    return flushed;
}

bool PrefixState::grow(std::uint32_t new_max_pool_pages) {
    if (new_max_pool_pages <= max_pool_pages_) {
        return true;
    }
    if (!cfg_.allocate_kv_backing || cfg_.kv_layers == 0 ||
        cfg_.page_bytes_per_layer == 0) {
        max_pool_pages_ = new_max_pool_pages;
        cache_->expand_physical_pages(new_max_pool_pages);
        return true;
    }

    const std::uint64_t old_bytes =
        2ULL * static_cast<std::uint64_t>(cfg_.kv_layers) *
        cfg_.page_bytes_per_layer * max_pool_pages_;
    const std::uint64_t new_bytes =
        2ULL * static_cast<std::uint64_t>(cfg_.kv_layers) *
        cfg_.page_bytes_per_layer * new_max_pool_pages;
    const std::uint64_t delta = new_bytes - old_bytes;

    std::uint64_t extra_reserved = 0;
    if (ledger_ != nullptr && delta > 0) {
        if (ledger_->available_bytes() < page_align(delta)) {
            return false;
        }
        try {
            extra_reserved = ledger_->reserve(delta, LedgerCategory::PrefixState);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    const std::uint64_t old_per_layer =
        cfg_.page_bytes_per_layer * max_pool_pages_;
    const std::uint64_t new_per_layer =
        cfg_.page_bytes_per_layer * new_max_pool_pages;
    try {
        std::vector<metal::ZeroCopyBuffer> new_k;
        std::vector<metal::ZeroCopyBuffer> new_v;
        new_k.reserve(cfg_.kv_layers);
        new_v.reserve(cfg_.kv_layers);
        for (std::uint32_t l = 0; l < cfg_.kv_layers; ++l) {
            new_k.emplace_back(new_per_layer);
            new_v.emplace_back(new_per_layer);
            if (old_per_layer > 0) {
                std::memcpy(new_k.back().contents(), k_pools_[l].contents(),
                            old_per_layer);
                std::memcpy(new_v.back().contents(), v_pools_[l].contents(),
                            old_per_layer);
            }
        }
        k_pools_ = std::move(new_k);
        v_pools_ = std::move(new_v);
    } catch (...) {
        if (ledger_ != nullptr && extra_reserved > 0) {
            ledger_->release(extra_reserved, LedgerCategory::PrefixState);
        }
        return false;
    }

    if (extra_reserved > 0) {
        reserved_chunks_.push_back(extra_reserved);
        reserved_kv_bytes_ += extra_reserved;
    }
    max_pool_pages_ = new_max_pool_pages;
    cache_->expand_physical_pages(new_max_pool_pages);
    return true;
}

std::uint32_t PrefixState::ensure_turn_capacity(std::uint32_t seq_pages,
                                                std::uint32_t restore_extra_pages,
                                                std::uint32_t page_cap) {
    const std::uint32_t resident = cache_ ? cache_->stats().active_physical_pages : 0;
    const std::uint32_t needed =
        planned_pool_pages(seq_pages, resident, restore_extra_pages, page_cap);
    if (needed > max_pool_pages_) {
        grow(needed);
    }
    return max_pool_pages_;
}

void PrefixState::release_ledger() {
    if (ledger_ == nullptr) {
        reserved_chunks_.clear();
        reserved_kv_bytes_ = 0;
        return;
    }
    for (std::uint64_t bytes : reserved_chunks_) {
        ledger_->release(bytes, LedgerCategory::PrefixState);
    }
    reserved_chunks_.clear();
    reserved_kv_bytes_ = 0;
}

void PrefixState::release() {
    if (cache_) {
        spill_all(/*clear_after=*/true);
    }
    k_pools_.clear();
    v_pools_.clear();
    release_ledger();
}

PrefixStateMetrics PrefixState::metrics() const {
    PrefixStateMetrics m;
    if (cache_) {
        m.cache = cache_->stats();
        m.pool = cache_->pool_snapshot();
        m.pinned_pages = cache_->pinned_page_count();
    }
    m.kv_backing_ledger_bytes = reserved_kv_bytes_;
    if (ledger_ != nullptr) {
        m.ledger_prefix_state_bytes = ledger_->reserved_bytes(LedgerCategory::PrefixState);
        m.ledger_available_bytes = ledger_->available_bytes();
    } else {
        m.ledger_prefix_state_bytes = reserved_kv_bytes_ +
                                      m.cache.tip_checkpoints_ram_bytes +
                                      m.cache.historical_checkpoints_ram_bytes;
    }
    if (store_ != nullptr) {
        m.has_store = true;
        m.store = store_->stats();
    }
    return m;
}

PrefixPoolSnapshot PrefixState::pool_snapshot() const {
    return cache_ ? cache_->pool_snapshot() : PrefixPoolSnapshot{};
}

std::uint32_t PrefixState::pinned_page_count() const {
    return cache_ ? cache_->pinned_page_count() : 0;
}

std::uint32_t PrefixState::page_refcount(std::uint32_t phys_page_id) const {
    return cache_ ? cache_->page_refcount(phys_page_id) : 0;
}

} // namespace m1infer::core
