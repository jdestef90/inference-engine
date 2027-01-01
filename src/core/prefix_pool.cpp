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

constexpr std::uint64_t kPrefixRamHeadroom = 512ULL * 1024ULL * 1024ULL;

// Async write-behind copies a whole branch (KV pages + checkpoint) into an
// owned payload. Estimate that copy before allocating it so an oversized
// payload is never materialised just to be rejected by the store's RAM cap.
std::uint64_t estimated_async_payload_bytes(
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

} // namespace

PrefixPool::PrefixPool(MemoryLedger* ledger,
                       std::uint32_t max_pool_pages,
                       metal::KvQuantType kv_type,
                       std::uint64_t page_bytes_per_layer,
                       std::uint64_t kv_ledger_bytes,
                       std::uint64_t max_ram_bytes,
                       PrefixPoolPolicy policy,
                       PrefixSpillCallback spill_cb)
    : ledger_(ledger)
    , policy_(std::move(policy))
    , max_pool_pages_(std::max<std::uint32_t>(1, max_pool_pages))
    , kv_type_(kv_type)
    , page_bytes_per_layer_(page_bytes_per_layer)
    , user_spill_cb_(std::move(spill_cb)) {
    if (ledger_ != nullptr && kv_ledger_bytes > 0) {
        reserved_bytes_ = ledger_->reserve(kv_ledger_bytes, LedgerCategory::PrefixState);
        if (reserved_bytes_ > 0) {
            reserved_chunks_.push_back(reserved_bytes_);
        }
    }

    PrefixCacheConfig cache_cfg;
    cache_cfg.page_tokens = policy_.page_tokens;
    cache_cfg.max_physical_pages = max_pool_pages_;
    cache_cfg.ledger = ledger_;
    cache_cfg.periodic_checkpoint_interval = policy_.periodic_checkpoint_interval;
    cache_cfg.abort_checkpoint_min_new_tokens = policy_.abort_checkpoint_min_new_tokens;
    cache_cfg.layers = policy_.layers;
    cache_cfg.max_ram_bytes =
        max_ram_bytes > 0 ? max_ram_bytes : kv_ledger_bytes + kPrefixRamHeadroom;
    cache_cfg.spill_callback = [this](const PrefixSpillRecord& rec) {
        const bool trace = std::getenv("M1INFER_PREFIX_TRACE") != nullptr;
        if (prefix_store_ != nullptr &&
            rec.tokens.size() >= prefix_store_->config().min_sync_flush_tokens &&
            (!cache_->has_opaque_state() || rec.has_checkpoint)) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto meta = prefix_store_->flush_sync(
                prefix_store_scope(), rec.tokens, rec.physical_page_ids,
                kv_pool_view(),
                rec.has_checkpoint ? &rec.checkpoint : nullptr,
                rec.is_branch_tip);
            if (trace) {
                const auto t1 = std::chrono::steady_clock::now();
                std::fprintf(stderr,
                             "[prefix-spill] tokens=%zu pages=%zu tip=%d cp=%d "
                             "flush_ms=%.2f store_seg=%llu store_bytes=%llu\n",
                             rec.tokens.size(), rec.physical_page_ids.size(),
                             rec.is_branch_tip ? 1 : 0, rec.has_checkpoint ? 1 : 0,
                             std::chrono::duration<double, std::milli>(t1 - t0).count(),
                             static_cast<unsigned long long>(meta ? meta->segment_id : 0),
                             static_cast<unsigned long long>(meta ? meta->total_file_size : 0));
            }
        } else if (trace) {
            std::fprintf(stderr,
                         "[prefix-spill] skipped tokens=%zu pages=%zu tip=%d cp=%d\n",
                         rec.tokens.size(), rec.physical_page_ids.size(),
                         rec.is_branch_tip ? 1 : 0, rec.has_checkpoint ? 1 : 0);
        }
        if (user_spill_cb_) {
            user_spill_cb_(rec);
        }
    };
    cache_cfg.cow_page_copy = [this](std::uint32_t src_pid, std::uint32_t dst_pid,
                                     std::uint32_t valid_tokens) {
        copy_kv_page(src_pid, dst_pid, valid_tokens);
    };

    cache_ = std::make_unique<PrefixCache>(std::move(cache_cfg));
}

void PrefixPool::attach_prefix_store(PrefixStore* store,
                                     std::uint64_t model_file_fingerprint) {
    prefix_store_ = store;
    model_file_fingerprint_ = model_file_fingerprint;
}

PrefixStoreScope PrefixPool::prefix_store_scope() const {
    PrefixStoreScope scope;
    scope.model_file_fingerprint = model_file_fingerprint_;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = policy_.store_kv_quant;
    scope.page_tokens = policy_.page_tokens;
    scope.num_kv_layers = policy_.kv_layers;
    scope.num_opaque_layers = policy_.opaque_layers;
    scope.kv_page_bytes_per_layer = kv_page_bytes_per_layer();
    return scope;
}

std::uint32_t PrefixPool::kv_layer_count() const {
    return static_cast<std::uint32_t>(k_pools_.size());
}

std::uint8_t* PrefixPool::k_page_data(std::uint32_t kv_index) const {
    return static_cast<std::uint8_t*>(k_pools_[kv_index].contents());
}

std::uint8_t* PrefixPool::v_page_data(std::uint32_t kv_index) const {
    return static_cast<std::uint8_t*>(v_pools_[kv_index].contents());
}

KvPoolView PrefixPool::kv_pool_view() const {
    KvPoolView view;
    view.page_bytes_per_layer = kv_page_bytes_per_layer();
    const std::uint32_t n = kv_layer_count();
    view.k_pools.reserve(n);
    view.v_pools.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint8_t* k = k_page_data(i);
        std::uint8_t* v = v_page_data(i);
        if (k == nullptr || v == nullptr) {
            continue;
        }
        view.k_pools.push_back(k);
        view.v_pools.push_back(v);
    }
    return view;
}

std::size_t PrefixPool::flush_to_prefix_store() {
    if (prefix_store_ == nullptr || !cache_) {
        return 0;
    }
    prefix_store_->drain_async_writes();
    const auto scope = prefix_store_scope();
    const auto view = kv_pool_view();
    const auto recs =
        cache_->snapshot_flushable_prefixes(prefix_store_->config().min_sync_flush_tokens);
    std::size_t flushed = 0;
    for (const auto& rec : recs) {
        if (cache_->has_opaque_state() && !rec.has_checkpoint) {
            continue;
        }
        const auto meta = prefix_store_->flush_sync(
            scope, rec.tokens, rec.physical_page_ids, view,
            rec.has_checkpoint ? &rec.checkpoint : nullptr, rec.is_branch_tip);
        if (meta.has_value()) {
            ++flushed;
        }
    }
    return flushed;
}

bool PrefixPool::try_restore_from_prefix_store(std::span<const std::int32_t> tokens,
                                               std::uint64_t branch_id,
                                               double* out_restore_ms) {
    if (prefix_store_ == nullptr || !cache_ || tokens.empty()) {
        return false;
    }
    const bool trace = std::getenv("M1INFER_PREFIX_TRACE") != nullptr;
    auto ms_since = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = std::chrono::steady_clock::now();
    const auto scope = prefix_store_scope();
    const auto matches = prefix_store_->find_best_matches(scope, tokens);
    const auto t_lookup = std::chrono::steady_clock::now();
    if (matches.empty()) {
        if (trace) {
            std::fprintf(stderr, "[prefix-restore] miss tokens=%zu lookup_ms=%.2f\n",
                         tokens.size(), ms_since(t0, t_lookup));
        }
        return false;
    }

    const auto ram_match = cache_->lookup(tokens);
    const auto t_ram = std::chrono::steady_clock::now();
    if (ram_match.cache_n >= matches.front().token_count) {
        if (trace) {
            std::fprintf(stderr,
                         "[prefix-restore] ram-hit tokens=%zu cache_n=%u store_n=%u "
                         "lookup_ms=%.2f ram_lookup_ms=%.2f\n",
                         tokens.size(), ram_match.cache_n, matches.front().token_count,
                         ms_since(t0, t_lookup), ms_since(t_lookup, t_ram));
        }
        return false;
    }

    const auto view = kv_pool_view();
    for (const auto& m : matches) {
        if (ram_match.cache_n >= m.token_count) {
            break;
        }
        prefix_store_->pin_segment(m.segment_id);
        struct SegmentUnpinGuard {
            PrefixStore* store = nullptr;
            std::uint64_t seg_id = 0;
            bool armed = true;
            ~SegmentUnpinGuard() noexcept {
                if (armed && store) {
                    try {
                        store->unpin_segment(seg_id);
                    } catch (...) {
                    }
                }
            }
            void release() noexcept {
                if (armed && store) {
                    armed = false;
                    store->unpin_segment(seg_id);
                }
            }
        } seg_guard{prefix_store_, m.segment_id, true};

        const auto stats0 = cache_->stats();
        // Reuse the pages already resident for this prefix so the restore only
        // reads the missing tail from NVMe instead of the whole segment.
        PinnedBranchGuard pin_guard(
            *cache_,
            cache_->begin_branch_write(
                tokens.subspan(0, m.token_count),
                policy_.restore_reuses_resident_pages ? ram_match : PrefixLookupResult{}));
        auto& plan = pin_guard.plan();
        const auto t_bind = std::chrono::steady_clock::now();
        if (trace) {
            const auto stats1 = cache_->stats();
            std::fprintf(stderr,
                         "[prefix-bind] pages_evicted=%llu tip_spills=%llu "
                         "hist_spills=%llu cow=%llu active_pages=%u tip_bytes=%llu "
                         "hist_bytes=%llu kv_bytes=%llu ram_bytes=%llu\n",
                         static_cast<unsigned long long>(stats1.page_evictions - stats0.page_evictions),
                         static_cast<unsigned long long>(stats1.tip_spills - stats0.tip_spills),
                         static_cast<unsigned long long>(stats1.historical_spills - stats0.historical_spills),
                         static_cast<unsigned long long>(stats1.cow_copies - stats0.cow_copies),
                         stats1.active_physical_pages,
                         static_cast<unsigned long long>(stats1.tip_checkpoints_ram_bytes),
                         static_cast<unsigned long long>(stats1.historical_checkpoints_ram_bytes),
                         static_cast<unsigned long long>(stats1.kv_pages_ram_bytes),
                         static_cast<unsigned long long>(stats1.total_ram_bytes));
        }
        const std::uint32_t skip_pages = policy_.restore_reuses_resident_pages
            ? ram_match.cache_n / cache_->config().page_tokens
            : 0;
        auto rr =
            prefix_store_->restore_segment(m.segment_id, plan.page_table, view, skip_pages);
        const auto t_read = std::chrono::steady_clock::now();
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
            rr.checkpoint->branch_id = branch_id;
            cps.push_back(std::move(*rr.checkpoint));
        }
        pin_guard.commit(rr.tokens, branch_id, std::move(cps));
        const auto t_commit = std::chrono::steady_clock::now();
        if (trace) {
            std::uint32_t runs = 0;
            for (std::size_t i = 0; i < plan.page_table.size(); ++i) {
                if (i == 0 || plan.page_table[i] != plan.page_table[i - 1] + 1u) ++runs;
            }
            const std::uint64_t kv_bytes =
                static_cast<std::uint64_t>(m.num_pages - skip_pages) *
                scope.kv_page_bytes_per_layer * scope.num_kv_layers * 2ULL;
            const double read_ms = ms_since(t_bind, t_read);
            std::fprintf(stderr,
                         "[prefix-restore] restored seg=%llu tokens=%u pages=%u "
                         "skip_pages=%u runs=%u kv_mib=%.1f read_ms=%.2f "
                         "read_mib_s=%.1f bind_ms=%.2f commit_ms=%.2f lookup_ms=%.2f "
                         "ram_lookup_ms=%.2f total_ms=%.2f cp_bytes=%llu\n",
                         static_cast<unsigned long long>(m.segment_id), m.token_count,
                         m.num_pages, skip_pages, runs,
                         static_cast<double>(kv_bytes) / (1024.0 * 1024.0), read_ms,
                         read_ms > 0.0 ? (static_cast<double>(kv_bytes) / (1024.0 * 1024.0)) /
                                             (read_ms / 1000.0)
                                       : 0.0,
                         ms_since(t_ram, t_bind), ms_since(t_read, t_commit),
                         ms_since(t0, t_lookup), ms_since(t_lookup, t_ram),
                         ms_since(t0, t_commit),
                         static_cast<unsigned long long>(
                             rr.checkpoint.has_value() ? rr.checkpoint->effective_bytes() : 0));
        }
        if (out_restore_ms != nullptr) {
            const auto t1 = std::chrono::steady_clock::now();
            *out_restore_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return true;
    }
    return false;
}

void PrefixPool::maybe_enqueue_async_write_behind(
    std::span<const std::int32_t> tokens,
    std::span<const std::uint32_t> page_table,
    const PrefixCheckpointData* checkpoint,
    bool is_branch_tip,
    std::uint32_t newly_evaluated_tokens) {
    if (prefix_store_ == nullptr ||
        newly_evaluated_tokens < prefix_store_->config().min_async_write_tokens ||
        tokens.size() < prefix_store_->config().min_async_write_tokens) {
        return;
    }
    if (cache_->has_opaque_state() && checkpoint == nullptr) {
        return;
    }
    const std::uint64_t payload_bytes = estimated_async_payload_bytes(
        kv_layer_count(), page_table.size(), kv_page_bytes_per_layer(), checkpoint,
        tokens.size());
    if (!prefix_store_->async_write_fits(payload_bytes)) {
        return;
    }

    OwnedPrefixPayload payload;
    payload.scope = prefix_store_scope();
    payload.tokens.assign(tokens.begin(), tokens.end());
    payload.is_branch_tip = is_branch_tip;

    const std::uint32_t n_layers = kv_layer_count();
    const std::uint64_t page_bytes = kv_page_bytes_per_layer();
    const std::size_t n_pages = page_table.size();
    payload.k_pages.resize(n_layers);
    payload.v_pages.resize(n_layers);
    for (std::uint32_t l = 0; l < n_layers; ++l) {
        payload.k_pages[l].resize(n_pages * page_bytes);
        payload.v_pages[l].resize(n_pages * page_bytes);
        const auto* k_base = k_page_data(l);
        const auto* v_base = v_page_data(l);
        if (k_base == nullptr || v_base == nullptr) {
            continue;
        }
        for (std::size_t p = 0; p < n_pages; ++p) {
            const std::uint32_t pid = page_table[p];
            if (pid == kInvalidKvPageId) {
                continue;
            }
            std::memcpy(payload.k_pages[l].data() + p * page_bytes,
                        k_base + static_cast<std::size_t>(pid) * page_bytes, page_bytes);
            std::memcpy(payload.v_pages[l].data() + p * page_bytes,
                        v_base + static_cast<std::size_t>(pid) * page_bytes, page_bytes);
        }
    }
    if (checkpoint != nullptr) {
        payload.has_checkpoint = true;
        payload.checkpoint = *checkpoint;
    }
    prefix_store_->enqueue_async_write(std::move(payload));
}

bool PrefixPool::grow(std::uint32_t new_max_pool_pages) {
    if (!cache_) {
        return false;
    }
    if (new_max_pool_pages <= max_pool_pages_) {
        return true;
    }
    const std::size_t n_layers = k_pools_.size();
    const std::uint64_t old_bytes_per_layer =
        static_cast<std::uint64_t>(max_pool_pages_) * page_bytes_per_layer_;
    const std::uint64_t new_bytes_per_layer =
        static_cast<std::uint64_t>(new_max_pool_pages) * page_bytes_per_layer_;
    const std::uint64_t new_total_bytes =
        static_cast<std::uint64_t>(n_layers) * 2ULL * new_bytes_per_layer;

    // Peak during copy is old_total + new_total. Reserve the new buffers up
    // front (old is already reserved), then release old after the swap.
    std::uint64_t new_reserved = 0;
    if (ledger_ != nullptr && new_total_bytes > 0) {
        const std::uint64_t aligned_new = page_align(new_total_bytes);
        if (ledger_->available_bytes() < aligned_new) {
            return false;
        }
        new_reserved = ledger_->reserve(new_total_bytes, LedgerCategory::PrefixState);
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
                std::memcpy(kb.contents(), k_pools_[i].contents(),
                            static_cast<std::size_t>(old_bytes_per_layer));
                std::memcpy(vb.contents(), v_pools_[i].contents(),
                            static_cast<std::size_t>(old_bytes_per_layer));
            }
            new_k.push_back(std::move(kb));
            new_v.push_back(std::move(vb));
        }
        k_pools_ = std::move(new_k);
        v_pools_ = std::move(new_v);
    } catch (...) {
        if (ledger_ != nullptr && new_reserved > 0) {
            ledger_->release(new_reserved, LedgerCategory::PrefixState);
        }
        return false;
    }

    if (ledger_ != nullptr) {
        // Peak accounting: new was reserved before allocation (old was already
        // reserved), so the ledger saw old+new during the copy. Release old now.
        for (std::uint64_t chunk : reserved_chunks_) {
            if (chunk > 0) {
                ledger_->release(chunk, LedgerCategory::PrefixState);
            }
        }
        reserved_chunks_.clear();
        reserved_bytes_ = 0;
        if (new_reserved > 0) {
            reserved_bytes_ = new_reserved;
            reserved_chunks_.push_back(new_reserved);
        }
    } else {
        reserved_bytes_ = new_total_bytes;
        reserved_chunks_.assign(1, new_total_bytes);
    }

    max_pool_pages_ = new_max_pool_pages;
    cache_->expand_physical_pages(new_max_pool_pages,
                                  new_total_bytes + kPrefixRamHeadroom);
    return true;
}

void PrefixPool::ensure_capacity(std::uint32_t required_pages) {
    if (required_pages <= max_pool_pages_) {
        return;
    }
    if (!grow(required_pages)) {
        throw std::bad_alloc();
    }
}

std::uint32_t PrefixPool::ensure_turn_capacity(std::uint32_t seq_pages,
                                                std::uint32_t restore_extra_pages,
                                                std::uint32_t page_cap) {
    const std::uint32_t resident_pages = cache_
        ? static_cast<std::uint32_t>(cache_->stats().active_physical_pages)
        : 0u;
    const std::uint32_t needed = planned_pool_pages(
        seq_pages, resident_pages, restore_extra_pages, page_cap);
    if (needed > max_pool_pages_) {
        // A failed grow (Memory Ledger or page cap) keeps the old pool: the
        // turn then falls back to the previous evict-and-spill behaviour.
        (void)grow(needed);
    }
    return max_pool_pages_;
}

void PrefixPool::release_kv_backing() {
    k_pools_.clear();
    v_pools_.clear();
}

void PrefixPool::release_ledger() {
    if (ledger_ != nullptr) {
        for (std::uint64_t chunk : reserved_chunks_) {
            if (chunk > 0) {
                ledger_->release(chunk, LedgerCategory::PrefixState);
            }
        }
    }
    reserved_chunks_.clear();
    reserved_bytes_ = 0;
}

void PrefixPool::allocate_contiguous_backing(std::uint32_t n_layers,
                                             std::uint64_t pool_bytes_per_kv) {
    try {
        k_pools_.reserve(n_layers);
        v_pools_.reserve(n_layers);
        for (std::uint32_t i = 0; i < n_layers; ++i) {
            k_pools_.emplace_back(static_cast<std::size_t>(pool_bytes_per_kv));
            v_pools_.emplace_back(static_cast<std::size_t>(pool_bytes_per_kv));
        }
    } catch (...) {
        k_pools_.clear();
        v_pools_.clear();
        release_ledger();
        throw;
    }
}

void PrefixPool::release() {
    if (prefix_store_ != nullptr && cache_) {
        flush_to_prefix_store();
        prefix_store_ = nullptr;
    }
    if (cache_) {
        cache_->clear();
    }
    release_kv_backing();
    release_ledger();
}

} // namespace m1infer::core
