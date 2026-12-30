#include <m1infer/core/qwen4exp_prefix.hpp>

#include <m1infer/core/qwen4exp_metal_runner.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace m1infer::core {

namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

// Record tags inside a framed Prefix Checkpoint payload. The numeric values are
// part of the on-disk Prefix Store format; do not renumber them.
enum class CheckpointRecordKind : std::uint32_t {
    SsmConv = 0,
    SsmState = 1,
    PleConv = 2,
    // Hyper-Connection streams of the tip token (the LM-head input). The layer
    // field is unused. Appended after the per-layer state so an older reader
    // rejects it explicitly instead of misreading it.
    HiddenStreams = 3,
};

} // namespace

bool checkpoint_has_hidden_streams(const PrefixCheckpointData& cp) {
    std::vector<std::uint8_t> payload;
    for (const auto& b : cp.layer_blobs) payload.insert(payload.end(), b.begin(), b.end());
    std::size_t off = 0;
    while (off + 16 <= payload.size()) {
        std::uint32_t kind_tag = 0;
        std::uint64_t bytes = 0;
        std::memcpy(&kind_tag, payload.data() + off + 4, sizeof(kind_tag));
        std::memcpy(&bytes, payload.data() + off + 8, sizeof(bytes));
        off += 16;
        if (off + bytes > payload.size()) return false;
        if (static_cast<CheckpointRecordKind>(kind_tag) ==
                CheckpointRecordKind::HiddenStreams &&
            bytes > 0) {
            return true;
        }
        off += bytes;
    }
    return false;
}

namespace {

std::uint32_t q4_page_tokens(const Qwen4ExpPrefixPoolConfig& pool_cfg) {
    return pool_cfg.page_tokens == 0 ? kDefaultKvPageTokens : pool_cfg.page_tokens;
}

std::uint32_t q4_trunk_layers(const Qwen4ExpConfig& cfg) {
    return cfg.n_layers - cfg.nextn_predict_layers;
}

std::uint32_t q4_attn_layers(const Qwen4ExpConfig& cfg) {
    std::uint32_t n = 0;
    for (std::uint32_t l = 0; l < q4_trunk_layers(cfg); ++l) {
        if (cfg.is_full_attention(l)) ++n;
    }
    return n;
}

std::uint64_t q4_page_bytes(const Qwen4ExpConfig& cfg,
                            const Qwen4ExpPrefixPoolConfig& pool_cfg) {
    const std::uint64_t dim = static_cast<std::uint64_t>(cfg.n_kv_heads) * cfg.d_head;
    const std::uint64_t row_bytes = (pool_cfg.kv_type == metal::KvQuantType::Q4_0)
                                        ? ((dim / 32ULL) * 18ULL)
                                        : q8_0_row_bytes(dim);
    return static_cast<std::uint64_t>(q4_page_tokens(pool_cfg)) * row_bytes;
}

std::uint64_t q4_indexer_page_bytes(const Qwen4ExpConfig& cfg,
                                    const Qwen4ExpPrefixPoolConfig& pool_cfg) {
    if (!pool_cfg.indexer_k_pages || cfg.indexer_head_count == 0 ||
        cfg.indexer_key_length == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(q4_page_tokens(pool_cfg)) *
           cfg.indexer_key_length * sizeof(std::uint16_t);
}

std::uint64_t q4_kv_ledger_bytes(const Qwen4ExpConfig& cfg,
                                 const Qwen4ExpPrefixPoolConfig& pool_cfg) {
    const std::uint64_t per_page =
        2ULL * q4_page_bytes(cfg, pool_cfg) + q4_indexer_page_bytes(cfg, pool_cfg);
    return static_cast<std::uint64_t>(q4_attn_layers(cfg)) * per_page *
           std::max<std::uint32_t>(1, pool_cfg.max_pool_pages);
}

PrefixPoolPolicy q4_pool_policy(const Qwen4ExpConfig& cfg,
                                const Qwen4ExpPrefixPoolConfig& pool_cfg) {
    const std::uint64_t page_bytes = q4_page_bytes(cfg, pool_cfg);
    const std::uint64_t conv_bytes =
        static_cast<std::uint64_t>(cfg.ssm_conv_kernel - 1) *
        ((2ULL * cfg.ssm_group_count + cfg.ssm_time_step_rank) * cfg.ssm_state_size) *
        sizeof(float);
    const std::uint64_t ssm_bytes = static_cast<std::uint64_t>(cfg.ssm_time_step_rank) *
                                    cfg.ssm_state_size * cfg.ssm_state_size * sizeof(float);
    const std::uint64_t ple_bytes = static_cast<std::uint64_t>(cfg.ple_conv_kernel - 1) *
                                    cfg.ple_ngram_size * cfg.hyper_connection_count *
                                    cfg.d_model * sizeof(float);

    PrefixPoolPolicy policy;
    policy.page_tokens = q4_page_tokens(pool_cfg);
    policy.store_kv_quant = pool_cfg.kv_type == metal::KvQuantType::F16
                                ? PrefixKvQuant::F16
                                : (pool_cfg.kv_type == metal::KvQuantType::Q4_0
                                       ? PrefixKvQuant::Q4_0
                                       : PrefixKvQuant::Q8_0);
    policy.periodic_checkpoint_interval = pool_cfg.periodic_checkpoint_interval;
    policy.abort_checkpoint_min_new_tokens = pool_cfg.abort_checkpoint_min_new_tokens;
    // Qwen4 restores into a fresh branch plan rather than reusing resident pages.
    policy.restore_reuses_resident_pages = false;
    const std::uint32_t n_trunk = q4_trunk_layers(cfg);
    for (std::uint32_t l = 0; l < n_trunk; ++l) {
        if (cfg.is_full_attention(l)) {
            policy.layers.push_back(
                {l, LayerStateKind::PagedGlobalKV, 2ULL * page_bytes, 0, 0});
        } else {
            std::uint64_t cp_bytes = conv_bytes + ssm_bytes;
            if (cfg.has_ple(l)) cp_bytes += ple_bytes;
            policy.layers.push_back(
                {l, LayerStateKind::OpaqueCheckpointState, 0, 0, cp_bytes});
        }
    }
    policy.kv_layers = q4_attn_layers(cfg);
    policy.opaque_layers = n_trunk - policy.kv_layers;
    return policy;
}

} // namespace

Qwen4ExpPrefixPool::Qwen4ExpPrefixPool(const Qwen4ExpConfig& cfg,
                                       Qwen4ExpPrefixPoolConfig pool_cfg,
                                       MemoryLedger* ledger,
                                       PrefixSpillCallback spill_cb)
    : PrefixPool(ledger,
                 pool_cfg.max_pool_pages,
                 pool_cfg.kv_type,
                 q4_page_bytes(cfg, pool_cfg),
                 q4_kv_ledger_bytes(cfg, pool_cfg),
                 pool_cfg.max_ram_bytes,
                 q4_pool_policy(cfg, pool_cfg),
                 std::move(spill_cb))
    , cfg_(cfg)
    , n_trunk_(q4_trunk_layers(cfg))
    , max_ram_bytes_(pool_cfg.max_ram_bytes)
    , max_kv_bytes_(pool_cfg.max_kv_bytes)
    , metal_backed_(pool_cfg.metal_backed) {
    const std::uint32_t kv_dim = cfg_.n_kv_heads * cfg_.d_head;
    pages_.page_tokens = q4_page_tokens(pool_cfg);
    pages_.kv_dim = kv_dim;
    pages_.kv_type = pool_cfg.kv_type;
    pages_.indexer_head_dim =
        (pool_cfg.indexer_k_pages && cfg_.indexer_head_count > 0 &&
         cfg_.indexer_key_length > 0)
            ? cfg_.indexer_key_length
            : 0;
    if (pool_cfg.metal_backed) {
        pages_.k_metal.resize(cfg_.n_layers);
        pages_.v_metal.resize(cfg_.n_layers);
        pages_.indexer_k_metal.resize(cfg_.n_layers);
    } else {
        pages_.k.resize(cfg_.n_layers);
        pages_.v.resize(cfg_.n_layers);
        pages_.indexer_k.resize(cfg_.n_layers);
    }

    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.is_full_attention(l)) kv_layer_ids_.push_back(l);
    }
    n_opaque_ = n_trunk_ - static_cast<std::uint32_t>(kv_layer_ids_.size());

    const std::uint64_t indexer_page_bytes = pages_.indexer_page_bytes();

    try {
        const std::size_t pool_bytes =
            static_cast<std::size_t>(max_pool_pages_) * pages_.page_bytes();
        for (std::uint32_t l = 0; l < n_trunk_; ++l) {
            if (!cfg_.is_full_attention(l)) continue;
            const std::size_t indexer_pool_bytes =
                static_cast<std::size_t>(max_pool_pages_) * indexer_page_bytes;
            if (pool_cfg.metal_backed) {
                pages_.k_metal[l] = metal::ZeroCopyBuffer(pool_bytes);
                pages_.v_metal[l] = metal::ZeroCopyBuffer(pool_bytes);
                std::memset(pages_.k_metal[l].contents(), 0, pool_bytes);
                std::memset(pages_.v_metal[l].contents(), 0, pool_bytes);
                if (indexer_pool_bytes > 0) {
                    pages_.indexer_k_metal[l] = metal::ZeroCopyBuffer(indexer_pool_bytes);
                    std::memset(pages_.indexer_k_metal[l].contents(), 0,
                                indexer_pool_bytes);
                }
            } else {
                pages_.k[l].assign(pool_bytes, 0);
                pages_.v[l].assign(pool_bytes, 0);
                if (indexer_pool_bytes > 0) pages_.indexer_k[l].assign(indexer_pool_bytes, 0);
            }
        }
    } catch (...) {
        for (auto& b : pages_.k) b.clear();
        for (auto& b : pages_.v) b.clear();
        for (auto& b : pages_.indexer_k) b.clear();
        pages_.k_metal.clear();
        pages_.v_metal.clear();
        pages_.indexer_k_metal.clear();
        release_ledger();
        throw;
    }
}

Qwen4ExpPrefixPool::~Qwen4ExpPrefixPool() {
    release();
}

void Qwen4ExpPrefixPool::copy_kv_page(std::uint32_t src_pid,
                                      std::uint32_t dst_pid,
                                      std::uint32_t valid_tokens) {
    if (src_pid >= max_pool_pages_ || dst_pid >= max_pool_pages_) {
        throw std::out_of_range(
            "Qwen4ExpPrefixPool: physical page ID exceeds pool capacity");
    }
    const std::size_t src_off = static_cast<std::size_t>(src_pid) * pages_.page_bytes();
    const std::size_t dst_off = static_cast<std::size_t>(dst_pid) * pages_.page_bytes();
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        std::uint8_t* k_dst = pages_.k_data(l);
        std::uint8_t* v_dst = pages_.v_data(l);
        if (k_dst == nullptr || v_dst == nullptr) continue;
        if (metal_backed_) {
            // PagedAttention layout is [page][kv_head][token][d_head], so a
            // partial tail page copies the first `valid_tokens` of every
            // head, not one contiguous prefix of the page.
            const std::size_t head_row_bytes = metal::kv_row_bytes(kv_type_, cfg_.d_head);
            const std::size_t head_page_bytes =
                static_cast<std::size_t>(pages_.page_tokens) * head_row_bytes;
            const std::size_t valid_bytes =
                static_cast<std::size_t>(valid_tokens) * head_row_bytes;
            for (std::uint32_t h = 0; h < cfg_.n_kv_heads; ++h) {
                const std::size_t h_off = static_cast<std::size_t>(h) * head_page_bytes;
                std::memcpy(k_dst + dst_off + h_off, k_dst + src_off + h_off, valid_bytes);
                std::memcpy(v_dst + dst_off + h_off, v_dst + src_off + h_off, valid_bytes);
            }
        } else {
            const std::size_t copy_bytes =
                static_cast<std::size_t>(valid_tokens) * pages_.row_bytes();
            std::memcpy(k_dst + dst_off, k_dst + src_off, copy_bytes);
            std::memcpy(v_dst + dst_off, v_dst + src_off, copy_bytes);
        }
    }
}

void Qwen4ExpPrefixPool::release_kv_backing() {
    for (auto& b : pages_.k) b.clear();
    for (auto& b : pages_.v) b.clear();
    for (auto& b : pages_.indexer_k) b.clear();
    for (auto& b : pages_.k_metal) b.release();
    for (auto& b : pages_.v_metal) b.release();
    for (auto& b : pages_.indexer_k_metal) b.release();
}

std::uint32_t Qwen4ExpPrefixPool::kv_layer_count() const {
    return static_cast<std::uint32_t>(kv_layer_ids_.size());
}

std::uint8_t* Qwen4ExpPrefixPool::k_page_data(std::uint32_t kv_index) const {
    if (kv_index >= kv_layer_ids_.size()) return nullptr;
    return const_cast<std::uint8_t*>(pages_.k_data(kv_layer_ids_[kv_index]));
}

std::uint8_t* Qwen4ExpPrefixPool::v_page_data(std::uint32_t kv_index) const {
    if (kv_index >= kv_layer_ids_.size()) return nullptr;
    return const_cast<std::uint8_t*>(pages_.v_data(kv_layer_ids_[kv_index]));
}

std::uint64_t Qwen4ExpPrefixPool::kv_page_bytes_per_layer() const {
    return pages_.page_bytes();
}

bool Qwen4ExpPrefixPool::grow(std::uint32_t new_max_pool_pages) {
    if (new_max_pool_pages <= max_pool_pages_) return true;
    const std::uint32_t cap = cap_pages();
    if (cap > 0 && new_max_pool_pages > cap) {
        return false;
    }
    const std::uint32_t n_attn = static_cast<std::uint32_t>(kv_layer_ids_.size());
    const std::uint64_t page_bytes = pages_.page_bytes();
    const std::uint64_t indexer_page_bytes = pages_.indexer_page_bytes();
    const std::uint64_t per_page = 2ULL * page_bytes + indexer_page_bytes;
    const std::uint64_t old_total =
        static_cast<std::uint64_t>(n_attn) * per_page * max_pool_pages_;
    const std::uint64_t new_total =
        static_cast<std::uint64_t>(n_attn) * per_page * new_max_pool_pages;

    std::uint64_t extra_reserved = 0;
    if (ledger_ != nullptr && new_total > old_total) {
        const std::uint64_t delta = new_total - old_total;
        if (ledger_->available_bytes() < page_align(delta)) {
            return false;
        }
        try {
            extra_reserved = ledger_->reserve(delta, LedgerCategory::PrefixState);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    const std::size_t old_bytes =
        static_cast<std::size_t>(max_pool_pages_) * page_bytes;
    const std::size_t new_bytes = static_cast<std::size_t>(new_max_pool_pages) * page_bytes;
    const std::size_t old_indexer_bytes =
        static_cast<std::size_t>(max_pool_pages_) * indexer_page_bytes;
    const std::size_t new_indexer_bytes =
        static_cast<std::size_t>(new_max_pool_pages) * indexer_page_bytes;
    try {
        if (metal_backed_) {
            std::vector<metal::ZeroCopyBuffer> new_k(n_trunk_);
            std::vector<metal::ZeroCopyBuffer> new_v(n_trunk_);
            std::vector<metal::ZeroCopyBuffer> new_ix(n_trunk_);
            for (std::uint32_t l = 0; l < n_trunk_; ++l) {
                if (!cfg_.is_full_attention(l)) continue;
                new_k[l] = metal::ZeroCopyBuffer(new_bytes);
                new_v[l] = metal::ZeroCopyBuffer(new_bytes);
                std::memcpy(new_k[l].contents(), pages_.k_metal[l].contents(), old_bytes);
                std::memcpy(new_v[l].contents(), pages_.v_metal[l].contents(), old_bytes);
                std::memset(static_cast<std::uint8_t*>(new_k[l].contents()) + old_bytes, 0,
                            new_bytes - old_bytes);
                std::memset(static_cast<std::uint8_t*>(new_v[l].contents()) + old_bytes, 0,
                            new_bytes - old_bytes);
                if (new_indexer_bytes > 0) {
                    new_ix[l] = metal::ZeroCopyBuffer(new_indexer_bytes);
                    std::memcpy(new_ix[l].contents(), pages_.indexer_k_metal[l].contents(),
                                old_indexer_bytes);
                    std::memset(
                        static_cast<std::uint8_t*>(new_ix[l].contents()) + old_indexer_bytes,
                        0, new_indexer_bytes - old_indexer_bytes);
                }
            }
            for (std::uint32_t l = 0; l < n_trunk_; ++l) {
                if (!cfg_.is_full_attention(l)) continue;
                pages_.k_metal[l] = std::move(new_k[l]);
                pages_.v_metal[l] = std::move(new_v[l]);
                if (new_indexer_bytes > 0) {
                    pages_.indexer_k_metal[l] = std::move(new_ix[l]);
                }
            }
        } else {
            for (std::uint32_t l = 0; l < n_trunk_; ++l) {
                if (!cfg_.is_full_attention(l)) continue;
                pages_.k[l].resize(new_bytes, 0);
                pages_.v[l].resize(new_bytes, 0);
                if (new_indexer_bytes > 0) {
                    pages_.indexer_k[l].resize(new_indexer_bytes, 0);
                }
            }
        }
    } catch (...) {
        if (ledger_ != nullptr && extra_reserved > 0) {
            ledger_->release(extra_reserved, LedgerCategory::PrefixState);
        }
        return false;
    }

    if (extra_reserved > 0) {
        reserved_bytes_ += extra_reserved;
        reserved_chunks_.push_back(extra_reserved);
    }
    max_pool_pages_ = new_max_pool_pages;
    const std::uint64_t headroom = 512ULL * kMiB;
    const std::uint64_t new_ram_cap =
        max_ram_bytes_ > 0 ? max_ram_bytes_ : (new_total + headroom);
    cache_->expand_physical_pages(new_max_pool_pages, new_ram_cap);
    return true;
}

std::uint32_t Qwen4ExpPrefixPool::cap_pages() const {
    const std::uint64_t kv_cap = max_kv_bytes_ > 0 ? max_kv_bytes_ : max_ram_bytes_;
    if (kv_cap == 0) return 0;
    const std::uint64_t n_attn = kv_layer_ids_.size();
    const std::uint64_t per_page =
        2ULL * pages_.page_bytes() + pages_.indexer_page_bytes();
    const std::uint64_t bytes_per_pool_page = n_attn * per_page;
    if (bytes_per_pool_page == 0) return 0;
    return static_cast<std::uint32_t>(kv_cap / bytes_per_pool_page);
}

void Qwen4ExpPrefixPool::ensure_capacity(std::uint32_t required_pages) {
    if (required_pages <= max_pool_pages_) return;
    const std::uint32_t cap = cap_pages();
    if (cap > 0 && required_pages > cap) {
        throw std::bad_alloc();
    }
    std::uint32_t doubled = std::max(required_pages, max_pool_pages_ * 2u);
    if (cap > 0 && doubled > cap) {
        doubled = cap;
    }
    if (grow(doubled)) {
        return;
    }
    if (doubled > required_pages && grow(required_pages)) {
        return;
    }
    throw std::bad_alloc();
}

PrefixCheckpointData Qwen4ExpPrefixPool::capture_checkpoint(
    const Qwen4ExpRunner::ForwardState& state, CheckpointKind kind,
    std::uint32_t token_pos, std::uint64_t branch_id) const {
    // The Prefix Store writes exactly one checkpoint slice per opaque layer, so
    // the whole non-trimmable payload is framed inside those blobs: a sequence
    // of (layer_idx, kind, byte_count, bytes) records. Blob 0 carries it and
    // the remaining opaque blobs stay empty.
    std::vector<std::uint8_t> payload;
    auto append_record = [&](std::uint32_t layer, CheckpointRecordKind kind,
                             const std::vector<float>& src) {
        if (src.empty()) return;
        const auto kind_tag = static_cast<std::uint32_t>(kind);
        const std::uint64_t bytes = src.size() * sizeof(float);
        const std::size_t off = payload.size();
        payload.resize(off + 8 + 8 + bytes);
        std::memcpy(payload.data() + off, &layer, sizeof(layer));
        std::memcpy(payload.data() + off + 4, &kind_tag, sizeof(kind_tag));
        std::memcpy(payload.data() + off + 8, &bytes, sizeof(bytes));
        std::memcpy(payload.data() + off + 16, src.data(), bytes);
    };
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (l >= state.ssm.size()) continue;
        append_record(l, CheckpointRecordKind::SsmConv, state.ssm[l].conv);
        append_record(l, CheckpointRecordKind::SsmState, state.ssm[l].state);
        if (l < state.ple_conv.size()) {
            append_record(l, CheckpointRecordKind::PleConv, state.ple_conv[l]);
        }
    }
    if (!state.last_streams.empty()) {
        append_record(0, CheckpointRecordKind::HiddenStreams, state.last_streams);
    }

    PrefixCheckpointData cp;
    cp.kind = kind;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;
    cp.layer_blobs.resize(n_opaque_);
    if (!payload.empty()) {
        if (n_opaque_ == 0) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool: cannot checkpoint state without opaque layers");
        }
        cp.layer_blobs[0] = std::move(payload);
    }
    cp.accounted_bytes = 0;
    for (const auto& b : cp.layer_blobs) cp.accounted_bytes += b.size();
    return cp;
}

void Qwen4ExpPrefixPool::restore_checkpoint(Qwen4ExpRunner::ForwardState& state,
                                            const PrefixCheckpointData& cp) const {
    if (cp.layer_blobs.size() != n_opaque_) {
        throw std::runtime_error(
            "Qwen4ExpPrefixPool::restore_checkpoint: layer count mismatch");
    }
    std::vector<std::uint8_t> payload;
    for (const auto& b : cp.layer_blobs) payload.insert(payload.end(), b.begin(), b.end());

    state.last_streams.clear();
    std::size_t off = 0;
    while (off < payload.size()) {
        if (off + 16 > payload.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: truncated checkpoint");
        }
        std::uint32_t layer = 0;
        std::uint32_t kind_tag = 0;
        std::uint64_t bytes = 0;
        std::memcpy(&layer, payload.data() + off, sizeof(layer));
        std::memcpy(&kind_tag, payload.data() + off + 4, sizeof(kind_tag));
        std::memcpy(&bytes, payload.data() + off + 8, sizeof(bytes));
        off += 16;
        if (off + bytes > payload.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: invalid checkpoint record");
        }
        if (static_cast<CheckpointRecordKind>(kind_tag) ==
            CheckpointRecordKind::HiddenStreams) {
            if (bytes % sizeof(float) != 0) {
                throw std::runtime_error(
                    "Qwen4ExpPrefixPool::restore_checkpoint: bad hidden-state record");
            }
            state.last_streams.resize(bytes / sizeof(float));
            std::memcpy(state.last_streams.data(), payload.data() + off, bytes);
            off += bytes;
            continue;
        }
        if (layer >= n_trunk_ || layer >= state.ssm.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: invalid checkpoint record");
        }
        std::vector<float>* dst = nullptr;
        switch (static_cast<CheckpointRecordKind>(kind_tag)) {
            case CheckpointRecordKind::SsmConv:
                dst = &state.ssm[layer].conv;
                break;
            case CheckpointRecordKind::SsmState:
                dst = &state.ssm[layer].state;
                break;
            case CheckpointRecordKind::PleConv:
                if (layer < state.ple_conv.size()) dst = &state.ple_conv[layer];
                break;
            default:
                break;
        }
        if (dst == nullptr) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: unknown record kind");
        }
        if (dst->size() * sizeof(float) != bytes) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: state size mismatch at layer " +
                std::to_string(layer));
        }
        std::memcpy(dst->data(), payload.data() + off, bytes);
        off += bytes;
    }
}

PrefixCheckpointData Qwen4ExpPrefixPool::capture_checkpoint(
    const Qwen4ExpMetalState& state, CheckpointKind kind,
    std::uint32_t token_pos, std::uint64_t branch_id) const {
    std::vector<std::uint8_t> payload;
    auto append_record = [&](std::uint32_t layer, CheckpointRecordKind rec_kind,
                             const void* src, std::size_t bytes) {
        if (src == nullptr || bytes == 0) return;
        const auto kind_tag = static_cast<std::uint32_t>(rec_kind);
        const std::uint64_t byte_count = bytes;
        const std::size_t off = payload.size();
        payload.resize(off + 16 + bytes);
        std::memcpy(payload.data() + off, &layer, sizeof(layer));
        std::memcpy(payload.data() + off + 4, &kind_tag, sizeof(kind_tag));
        std::memcpy(payload.data() + off + 8, &byte_count, sizeof(byte_count));
        std::memcpy(payload.data() + off + 16, src, bytes);
    };
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (l >= state.prefix.layer_state_index.size()) continue;
        if (state.prefix.layer_is_full_attention[l]) continue;
        const std::size_t idx = state.prefix.layer_state_index[l];
        if (idx >= state.prefix.ssm_states.size()) continue;
        const auto& ssm = state.prefix.ssm_states[idx];
        append_record(l, CheckpointRecordKind::SsmConv, ssm.conv_ptr(), ssm.conv_bytes());
        append_record(l, CheckpointRecordKind::SsmState, ssm.ssm_ptr(), ssm.ssm_bytes());
        if (l < state.ple_conv.size() && !state.ple_conv[l].empty()) {
            append_record(l, CheckpointRecordKind::PleConv, state.ple_conv[l].data(),
                          state.ple_conv[l].size() * sizeof(float));
        }
    }
    if (!state.last_streams.empty()) {
        append_record(0, CheckpointRecordKind::HiddenStreams, state.last_streams.data(),
                      state.last_streams.size() * sizeof(float));
    }

    PrefixCheckpointData cp;
    cp.kind = kind;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;
    cp.layer_blobs.resize(n_opaque_);
    if (!payload.empty()) {
        if (n_opaque_ == 0) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool: cannot checkpoint state without opaque layers");
        }
        cp.layer_blobs[0] = std::move(payload);
    }
    cp.accounted_bytes = 0;
    for (const auto& b : cp.layer_blobs) cp.accounted_bytes += b.size();
    return cp;
}

void Qwen4ExpPrefixPool::restore_checkpoint(Qwen4ExpMetalState& state,
                                            const PrefixCheckpointData& cp) const {
    if (cp.layer_blobs.size() != n_opaque_) {
        throw std::runtime_error(
            "Qwen4ExpPrefixPool::restore_checkpoint: layer count mismatch");
    }
    std::vector<std::uint8_t> payload;
    for (const auto& b : cp.layer_blobs) payload.insert(payload.end(), b.begin(), b.end());

    state.last_streams.clear();
    std::size_t off = 0;
    while (off < payload.size()) {
        if (off + 16 > payload.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: truncated checkpoint");
        }
        std::uint32_t layer = 0;
        std::uint32_t kind_tag = 0;
        std::uint64_t bytes = 0;
        std::memcpy(&layer, payload.data() + off, sizeof(layer));
        std::memcpy(&kind_tag, payload.data() + off + 4, sizeof(kind_tag));
        std::memcpy(&bytes, payload.data() + off + 8, sizeof(bytes));
        off += 16;
        if (off + bytes > payload.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: invalid checkpoint record");
        }
        if (static_cast<CheckpointRecordKind>(kind_tag) ==
            CheckpointRecordKind::HiddenStreams) {
            if (bytes % sizeof(float) != 0) {
                throw std::runtime_error(
                    "Qwen4ExpPrefixPool::restore_checkpoint: bad hidden-state record");
            }
            state.last_streams.resize(bytes / sizeof(float));
            std::memcpy(state.last_streams.data(), payload.data() + off, bytes);
            off += bytes;
            continue;
        }
        if (layer >= n_trunk_ || layer >= state.prefix.layer_state_index.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: invalid checkpoint record");
        }
        if (state.prefix.layer_is_full_attention[layer]) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: record for a KV layer");
        }
        const std::size_t idx = state.prefix.layer_state_index[layer];
        if (idx >= state.prefix.ssm_states.size()) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: missing SSM layer state");
        }
        auto& ssm = state.prefix.ssm_states[idx];
        void* dst = nullptr;
        std::size_t dst_bytes = 0;
        switch (static_cast<CheckpointRecordKind>(kind_tag)) {
            case CheckpointRecordKind::SsmConv:
                dst = ssm.conv_ptr();
                dst_bytes = ssm.conv_bytes();
                break;
            case CheckpointRecordKind::SsmState:
                dst = ssm.ssm_ptr();
                dst_bytes = ssm.ssm_bytes();
                break;
            case CheckpointRecordKind::PleConv:
                if (layer < state.ple_conv.size()) {
                    dst = state.ple_conv[layer].data();
                    dst_bytes = state.ple_conv[layer].size() * sizeof(float);
                }
                break;
            default:
                break;
        }
        if (dst == nullptr) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: unknown record kind");
        }
        if (dst_bytes != bytes) {
            throw std::runtime_error(
                "Qwen4ExpPrefixPool::restore_checkpoint: state size mismatch at layer " +
                std::to_string(layer));
        }
        std::memcpy(dst, payload.data() + off, bytes);
        off += bytes;
    }
}

} // namespace m1infer::core
