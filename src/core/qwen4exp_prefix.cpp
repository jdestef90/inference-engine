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

Qwen4ExpPrefixPool::Qwen4ExpPrefixPool(const Qwen4ExpConfig& cfg,
                                       Qwen4ExpPrefixPoolConfig pool_cfg,
                                       MemoryLedger* ledger,
                                       PrefixSpillCallback spill_cb)
    : cfg_(cfg)
    , n_trunk_(cfg.n_layers - cfg.nextn_predict_layers)
    , max_pool_pages_(std::max<std::uint32_t>(1, pool_cfg.max_pool_pages))
    , metal_backed_(pool_cfg.metal_backed)
    , ledger_(ledger)
    , user_spill_cb_(std::move(spill_cb)) {
    const std::uint32_t kv_dim = cfg_.n_kv_heads * cfg_.d_head;
    pages_.page_tokens = pool_cfg.page_tokens == 0 ? kDefaultKvPageTokens : pool_cfg.page_tokens;
    pages_.kv_dim = kv_dim;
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

    std::uint32_t n_attn = 0;
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.is_full_attention(l)) ++n_attn;
    }
    n_opaque_ = n_trunk_ - n_attn;

    const std::uint64_t page_bytes = pages_.page_bytes();
    const std::uint64_t indexer_page_bytes = pages_.indexer_page_bytes();
    const std::uint64_t total_kv_bytes =
        static_cast<std::uint64_t>(n_attn) * (2ULL * page_bytes + indexer_page_bytes) *
        max_pool_pages_;
    if (ledger_ != nullptr && total_kv_bytes > 0) {
        reserved_bytes_ = ledger_->reserve(total_kv_bytes, LedgerCategory::PrefixState);
    }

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
        if (ledger_ != nullptr && reserved_bytes_ > 0) {
            ledger_->release(reserved_bytes_, LedgerCategory::PrefixState);
        }
        reserved_bytes_ = 0;
        throw;
    }

    PrefixCacheConfig cache_cfg;
    cache_cfg.page_tokens = pages_.page_tokens;
    cache_cfg.max_physical_pages = max_pool_pages_;
    cache_cfg.ledger = ledger_;
    cache_cfg.periodic_checkpoint_interval = pool_cfg.periodic_checkpoint_interval;
    cache_cfg.abort_checkpoint_min_new_tokens = pool_cfg.abort_checkpoint_min_new_tokens;
    cache_cfg.max_ram_bytes = pool_cfg.max_ram_bytes > 0
        ? pool_cfg.max_ram_bytes
        : total_kv_bytes + 512ULL * kMiB;

    cache_cfg.spill_callback = [this](const PrefixSpillRecord& rec) {
        if (prefix_store_ != nullptr &&
            rec.tokens.size() >= prefix_store_->config().min_sync_flush_tokens &&
            (!cache_->has_opaque_state() || rec.has_checkpoint)) {
            prefix_store_->flush_sync(prefix_store_scope(),
                                      rec.tokens,
                                      rec.physical_page_ids,
                                      kv_pool_view(),
                                      rec.has_checkpoint ? &rec.checkpoint : nullptr,
                                      rec.is_branch_tip);
        }
        if (user_spill_cb_) user_spill_cb_(rec);
    };

    const std::uint64_t conv_bytes =
        static_cast<std::uint64_t>(cfg_.ssm_conv_kernel - 1) *
        ((2ULL * cfg_.ssm_group_count + cfg_.ssm_time_step_rank) * cfg_.ssm_state_size) *
        sizeof(float);
    const std::uint64_t ssm_bytes = static_cast<std::uint64_t>(cfg_.ssm_time_step_rank) *
                                    cfg_.ssm_state_size * cfg_.ssm_state_size * sizeof(float);
    const std::uint64_t ple_bytes = static_cast<std::uint64_t>(cfg_.ple_conv_kernel - 1) *
                                    cfg_.ple_ngram_size * cfg_.hyper_connection_count *
                                    cfg_.d_model * sizeof(float);

    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.is_full_attention(l)) {
            cache_cfg.layers.push_back(
                {l, LayerStateKind::PagedGlobalKV, 2ULL * page_bytes, 0, 0});
        } else {
            std::uint64_t cp_bytes = conv_bytes + ssm_bytes;
            if (cfg_.has_ple(l)) cp_bytes += ple_bytes;
            cache_cfg.layers.push_back(
                {l, LayerStateKind::OpaqueCheckpointState, 0, 0, cp_bytes});
        }
    }

    cache_cfg.cow_page_copy = [this](std::uint32_t src_pid, std::uint32_t dst_pid,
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
                const std::size_t head_row_bytes = q8_0_row_bytes(cfg_.d_head);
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
    };

    cache_ = std::make_unique<PrefixCache>(std::move(cache_cfg));
}

Qwen4ExpPrefixPool::~Qwen4ExpPrefixPool() {
    release();
}

void Qwen4ExpPrefixPool::release() {
    if (prefix_store_ != nullptr && cache_) {
        flush_to_prefix_store();
        prefix_store_ = nullptr;
    }
    if (cache_) cache_->clear();
    for (auto& b : pages_.k) b.clear();
    for (auto& b : pages_.v) b.clear();
    for (auto& b : pages_.indexer_k) b.clear();
    for (auto& b : pages_.k_metal) b.release();
    for (auto& b : pages_.v_metal) b.release();
    for (auto& b : pages_.indexer_k_metal) b.release();
    if (ledger_ != nullptr && reserved_bytes_ > 0) {
        ledger_->release(reserved_bytes_, LedgerCategory::PrefixState);
    }
    reserved_bytes_ = 0;
}

void Qwen4ExpPrefixPool::ensure_capacity(std::uint32_t required_pages) {
    if (required_pages <= max_pool_pages_) return;
    const std::uint32_t new_max =
        std::max(required_pages, max_pool_pages_ * 2u);
    const std::uint32_t n_attn = n_trunk_ - n_opaque_;
    const std::uint64_t page_bytes = pages_.page_bytes();
    const std::uint64_t indexer_page_bytes = pages_.indexer_page_bytes();
    const std::uint64_t per_page = 2ULL * page_bytes + indexer_page_bytes;
    const std::uint64_t old_total =
        static_cast<std::uint64_t>(n_attn) * per_page * max_pool_pages_;
    const std::uint64_t new_total =
        static_cast<std::uint64_t>(n_attn) * per_page * new_max;

    std::uint64_t extra_reserved = 0;
    if (ledger_ != nullptr && new_total > old_total) {
        extra_reserved = ledger_->reserve(new_total - old_total, LedgerCategory::PrefixState);
    }

    const std::size_t old_bytes =
        static_cast<std::size_t>(max_pool_pages_) * page_bytes;
    const std::size_t new_bytes = static_cast<std::size_t>(new_max) * page_bytes;
    const std::size_t old_indexer_bytes =
        static_cast<std::size_t>(max_pool_pages_) * indexer_page_bytes;
    const std::size_t new_indexer_bytes =
        static_cast<std::size_t>(new_max) * indexer_page_bytes;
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
        throw;
    }

    reserved_bytes_ += extra_reserved;
    max_pool_pages_ = new_max;
    const std::uint64_t headroom = 512ULL * kMiB;
    cache_->expand_physical_pages(new_max, new_total + headroom);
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

void Qwen4ExpPrefixPool::attach_prefix_store(PrefixStore* store,
                                             std::uint64_t model_file_fingerprint) {
    prefix_store_ = store;
    model_file_fingerprint_ = model_file_fingerprint;
}

PrefixStoreScope Qwen4ExpPrefixPool::prefix_store_scope() const {
    PrefixStoreScope scope;
    scope.model_file_fingerprint = model_file_fingerprint_;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = PrefixKvQuant::Q8_0;
    scope.page_tokens = pages_.page_tokens;
    std::uint32_t n_attn = 0;
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        if (cfg_.is_full_attention(l)) ++n_attn;
    }
    scope.num_kv_layers = n_attn;
    scope.num_opaque_layers = n_opaque_;
    scope.kv_page_bytes_per_layer = pages_.page_bytes();
    return scope;
}

KvPoolView Qwen4ExpPrefixPool::kv_pool_view() const {
    KvPoolView view;
    view.page_bytes_per_layer = pages_.page_bytes();
    for (std::uint32_t l = 0; l < n_trunk_; ++l) {
        const std::uint8_t* k = pages_.k_data(l);
        const std::uint8_t* v = pages_.v_data(l);
        if (k == nullptr || v == nullptr) continue;
        view.k_pools.push_back(const_cast<std::uint8_t*>(k));
        view.v_pools.push_back(const_cast<std::uint8_t*>(v));
    }
    return view;
}

std::size_t Qwen4ExpPrefixPool::flush_to_prefix_store() {
    if (prefix_store_ == nullptr || !cache_) return 0;
    prefix_store_->drain_async_writes();
    const auto scope = prefix_store_scope();
    const auto view = kv_pool_view();
    const auto recs =
        cache_->snapshot_flushable_prefixes(prefix_store_->config().min_sync_flush_tokens);
    std::size_t flushed = 0;
    for (const auto& rec : recs) {
        if (cache_->has_opaque_state() && !rec.has_checkpoint) continue;
        const auto meta = prefix_store_->flush_sync(
            scope, rec.tokens, rec.physical_page_ids, view,
            rec.has_checkpoint ? &rec.checkpoint : nullptr, rec.is_branch_tip);
        if (meta.has_value()) ++flushed;
    }
    return flushed;
}

bool Qwen4ExpPrefixPool::try_restore_from_prefix_store(
    std::span<const std::int32_t> tokens, std::uint64_t branch_id,
    double* out_restore_ms) {
    if (prefix_store_ == nullptr || !cache_ || tokens.empty()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto scope = prefix_store_scope();
    const auto matches = prefix_store_->find_best_matches(scope, tokens);
    if (matches.empty()) return false;

    const auto ram_match = cache_->lookup(tokens);
    if (ram_match.cache_n >= matches.front().token_count) return false;

    const auto view = kv_pool_view();
    for (const auto& m : matches) {
        if (ram_match.cache_n >= m.token_count) break;
        prefix_store_->pin_segment(m.segment_id);
        PrefixLookupResult empty_match;
        auto plan = cache_->begin_branch_write(tokens.subspan(0, m.token_count), empty_match);
        auto rr = prefix_store_->restore_segment(m.segment_id, plan.page_table, view);
        prefix_store_->unpin_segment(m.segment_id);

        if (!rr.ok) {
            cache_->abort_branch_write(plan.pin_handle, {}, plan, branch_id, std::nullopt);
            if (rr.corrupted) continue;
            return false;
        }

        std::vector<PrefixCheckpointData> cps;
        if (rr.checkpoint.has_value()) {
            rr.checkpoint->branch_id = branch_id;
            cps.push_back(std::move(*rr.checkpoint));
        }
        cache_->commit_branch_write(plan.pin_handle, rr.tokens, plan, branch_id,
                                    std::move(cps));
        if (out_restore_ms != nullptr) {
            const auto t1 = std::chrono::steady_clock::now();
            *out_restore_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
    return false;
}

} // namespace m1infer::core
