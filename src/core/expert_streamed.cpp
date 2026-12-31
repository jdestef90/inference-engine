#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/weights/file_io.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <new>
#include <stdexcept>
#include <utility>

namespace m1infer::core {

namespace {

int open_nocache_fd(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("ExpertStreamer: failed to open " + path.string());
    }
    if (::fcntl(fd, F_NOCACHE, 1) != 0) {
        ::close(fd);
        throw std::runtime_error("ExpertStreamer: fcntl(F_NOCACHE) failed on " + path.string());
    }
    return fd;
}

} // namespace

ExpertStreamedBudget compute_expert_streamed_budget(const MemoryLedger& ledger,
                                                    std::uint64_t pinned_bytes,
                                                    std::uint64_t slot_bytes,
                                                    std::uint32_t expert_count,
                                                    std::uint64_t scratch_bytes,
                                                    std::uint64_t prefix_state_cap_bytes,
                                                    bool elastic_staging) {
    if (slot_bytes == 0 || expert_count == 0) {
        throw std::invalid_argument("compute_expert_streamed_budget: zero slot/expert count");
    }
    ExpertStreamedBudget b;
    b.ceiling_bytes = ledger.ceiling_bytes();
    b.pinned_bytes = page_align(pinned_bytes);
    b.scratch_bytes = page_align(scratch_bytes);
    b.prefix_state_cap_bytes = page_align(prefix_state_cap_bytes);
    b.slot_bytes = slot_bytes;
    b.elastic_staging = elastic_staging;

    const std::uint64_t full_ring = 2ULL * expert_count * slot_bytes;
    std::uint64_t slots_per_side = 0;
    if (full_ring <= kExpertStreamedMaxStagingBytes) {
        slots_per_side = expert_count;
    } else {
        slots_per_side = kExpertStreamedMaxStagingBytes / (2ULL * slot_bytes);
    }
    if (slots_per_side == 0) {
        throw std::bad_alloc();
    }
    b.staging_slots_per_side = static_cast<std::uint32_t>(slots_per_side);
    b.staging_ring_bytes = elastic_staging ? 0u : page_align(2ULL * slots_per_side * slot_bytes);

    const std::uint64_t fixed = b.pinned_bytes + b.staging_ring_bytes + b.scratch_bytes +
                                b.prefix_state_cap_bytes;
    const std::uint64_t available = ledger.available_bytes();
    if (fixed > available) {
        throw std::bad_alloc();
    }
    b.expert_cache_capacity_bytes = available - fixed;
    return b;
}

AdaptiveModeAPlan plan_adaptive_mode_a(std::uint32_t n_tokens, std::uint32_t n_experts,
                                       std::uint32_t top_k,
                                       std::uint32_t max_staging_slots_per_side) {
    AdaptiveModeAPlan plan;
    if (n_experts == 0 || top_k == 0) {
        return plan;
    }
    const std::uint32_t k = std::min(top_k, n_experts);
    // Smallest T with E(T) >= kModeAActivationDensity * N, i.e.
    // (1 - k/N)^T <= 1 - density. k == N routes the whole layer every token.
    if (k >= n_experts) {
        plan.threshold_tokens = 1;
    } else {
        const double miss_ratio = 1.0 - static_cast<double>(k) / static_cast<double>(n_experts);
        const double t = std::log(1.0 - kModeAActivationDensity) / std::log(miss_ratio);
        plan.threshold_tokens =
            static_cast<std::uint32_t>(std::ceil(t - 1e-9));
        if (plan.threshold_tokens == 0) {
            plan.threshold_tokens = 1;
        }
    }
    // Expected distinct experts. pow() underflows gracefully to 0 for huge T,
    // yielding the full layer. The epsilon keeps exact-integer cases (T=1
    // gives E=k) from rounding up on floating-point noise.
    if (n_tokens > 0) {
        const double miss_ratio =
            1.0 - static_cast<double>(k) / static_cast<double>(n_experts);
        const double expected = static_cast<double>(n_experts) *
                                (1.0 - std::pow(miss_ratio, static_cast<double>(n_tokens)));
        const std::uint32_t distinct = static_cast<std::uint32_t>(std::ceil(expected - 1e-6));
        plan.expected_distinct_per_layer = std::clamp(distinct, 1u, n_experts);
    }

    // Empirical Apple M1 (16 GiB) floor (#357/#370): on 256+/512-expert models,
    // double-buffered Mode-A below kModeBMaxTokens (256) borrows ~446 slots from
    // the Expert Cache, evicting hot experts and regressing cold_256 (-20%..-30%),
    // warm_suffix_64 (-23%..-29%), and subsequent decode (-32%..-81%).
    if (n_experts >= 256u) {
        plan.threshold_tokens = std::max(plan.threshold_tokens, kModeBMaxTokens);
    }
    plan.use_mode_a = max_staging_slots_per_side > 0 && n_tokens >= plan.threshold_tokens;
    if (max_staging_slots_per_side == 0) {
        plan.staging_slots_per_side = 0;
    } else if (plan.use_mode_a) {
        plan.staging_slots_per_side =
            std::min(plan.expected_distinct_per_layer, max_staging_slots_per_side);
    } else {
        const std::uint64_t hard_bound =
            std::min({static_cast<std::uint64_t>(n_tokens) * k,
                      static_cast<std::uint64_t>(n_experts),
                      static_cast<std::uint64_t>(max_staging_slots_per_side)});
        plan.staging_slots_per_side = static_cast<std::uint32_t>(hard_bound);
    }
    return plan;
}

PinnedPrefixBudget plan_pinned_prefix_budget(
    std::uint32_t requested_ctx_tokens,
    bool explicit_ctx,
    std::uint32_t model_arch_max_context,
    std::uint64_t kv_bytes_per_page,
    std::uint32_t page_tokens,
    std::uint64_t max_prefix_budget_bytes,
    bool kv_is_q4,
    std::uint64_t checkpoint_slice_bytes) {
    PinnedPrefixBudget out;
    const std::uint32_t pt = page_tokens > 0 ? page_tokens : 256u;
    const std::uint32_t arch_max = model_arch_max_context > 0 ? model_arch_max_context : requested_ctx_tokens;
    const std::uint32_t desired =
        requested_ctx_tokens > 0 ? requested_ctx_tokens : kDefaultPinnedContextTokens;
    const std::uint32_t target_ctx =
        arch_max > 0 ? std::min(desired, arch_max) : desired;

    if (kv_bytes_per_page == 0) {
        out.effective_context_tokens = target_ctx;
        out.kv_pages = (target_ctx + pt - 1u) / pt;
        out.checkpoint_slice_bytes = std::min(checkpoint_slice_bytes, max_prefix_budget_bytes);
        out.total_prefix_cap_bytes = page_align(out.checkpoint_slice_bytes);
        return out;
    }

    // Reserve hot checkpoint headroom first, but cap it so tiny synthetic
    // test budgets still leave room for at least 1 KV Page.
    const std::uint64_t cp_bytes =
        (max_prefix_budget_bytes > kv_bytes_per_page + checkpoint_slice_bytes)
            ? checkpoint_slice_bytes
            : (max_prefix_budget_bytes > kv_bytes_per_page
                   ? std::min(checkpoint_slice_bytes,
                              max_prefix_budget_bytes - kv_bytes_per_page)
                   : 0ULL);
    const std::uint64_t max_kv_budget =
        max_prefix_budget_bytes > cp_bytes ? (max_prefix_budget_bytes - cp_bytes) : 0ULL;
    const std::uint64_t max_fit_pages = max_kv_budget / kv_bytes_per_page;
    const std::uint32_t max_fit_ctx = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(arch_max > 0 ? arch_max : UINT32_MAX,
                                max_fit_pages * static_cast<std::uint64_t>(pt)));

    const std::uint32_t req_pages = std::max<std::uint32_t>(1u, (target_ctx + pt - 1u) / pt);
    const std::uint64_t req_kv_bytes = static_cast<std::uint64_t>(req_pages) * kv_bytes_per_page;
    const std::uint64_t req_total = page_align(req_kv_bytes + cp_bytes);

    if (req_total > max_prefix_budget_bytes) {
        if (explicit_ctx) {
            std::string msg =
                "m1infer serve: requested --ctx-size " + std::to_string(desired) +
                " requires " + std::to_string(req_total / (1024ULL * 1024ULL)) +
                " MiB of Prefix State (exceeding available " +
                std::to_string(max_prefix_budget_bytes / (1024ULL * 1024ULL)) +
                " MiB after weights/scratch/expert floor). Max context that fits is " +
                std::to_string(max_fit_ctx) + " tokens";
            if (!kv_is_q4) {
                msg += " (try --kv-q4 to roughly double max context, or pass a smaller --ctx-size)";
            } else {
                msg += " (pass a smaller --ctx-size or raise --max-memory-gib)";
            }
            throw std::invalid_argument(msg);
        }
        // Implicit default (128K) clamps safely to what fits in the ledger.
        const std::uint32_t clamped_pages = static_cast<std::uint32_t>(
            std::max<std::uint64_t>(1ULL, max_fit_pages));
        out.kv_pages = clamped_pages;
        out.effective_context_tokens =
            std::min<std::uint32_t>(target_ctx, clamped_pages * pt);
        out.kv_bytes = static_cast<std::uint64_t>(clamped_pages) * kv_bytes_per_page;
        out.checkpoint_slice_bytes = cp_bytes;
        out.total_prefix_cap_bytes = std::min(max_prefix_budget_bytes,
                                              page_align(out.kv_bytes + cp_bytes));
        return out;
    }

    out.kv_pages = req_pages;
    out.effective_context_tokens = target_ctx;
    out.kv_bytes = req_kv_bytes;
    out.checkpoint_slice_bytes = cp_bytes;
    out.total_prefix_cap_bytes = req_total;
    return out;
}

// ---------------------------------------------------------------------------
// ExpertCache
// ---------------------------------------------------------------------------

ExpertCache::ExpertCache(std::uint64_t capacity_bytes, std::uint64_t slot_bytes)
    : slot_bytes_(slot_bytes) {
    if (slot_bytes == 0) {
        throw std::invalid_argument("ExpertCache: slot_bytes must be > 0");
    }
    capacity_slots_ = static_cast<std::uint32_t>(capacity_bytes / slot_bytes);
    if (capacity_slots_ == 0) {
        throw std::invalid_argument("ExpertCache: capacity smaller than one slot");
    }
    probation_cap_slots_ = std::max<std::uint32_t>(1, capacity_slots_ / 5);
    protected_cap_slots_ = capacity_slots_ > probation_cap_slots_
                               ? capacity_slots_ - probation_cap_slots_
                               : 0;
    entries_.resize(capacity_slots_);
    is_borrowed_.assign(capacity_slots_, false);
    for (std::uint32_t i = capacity_slots_; i-- > 0;) {
        free_slots_.push_back(i);
    }
}

void ExpertCache::touch_freq(std::uint64_t key) {
    std::uint32_t& f = freq_sketch_[key];
    if (f < 15) {
        ++f;
    }
    const std::uint64_t decay_window =
        std::max<std::uint64_t>(4096, static_cast<std::uint64_t>(capacity_slots_) * 10ULL);
    if (++sketch_accesses_ >= decay_window) {
        sketch_accesses_ = 0;
        for (auto& [k, v] : freq_sketch_) {
            (void)k;
            v /= 2;
        }
    }
}

void ExpertCache::push_mru(int segment, std::uint32_t slot) {
    Entry& e = entries_[slot];
    e.segment = segment;
    auto& lru = segment == 0 ? probation_lru_ : protected_lru_;
    lru.push_back(slot);
    e.lru_it = std::prev(lru.end());
}

void ExpertCache::remove_from_lru(Entry& e) {
    auto& lru = e.segment == 0 ? probation_lru_ : protected_lru_;
    lru.erase(e.lru_it);
}

void ExpertCache::record_hit(std::uint32_t slot) {
    Entry& e = entries_[slot];
    remove_from_lru(e);
    const int seg = (e.segment == 0 && e.freq >= 3) ? 1 : e.segment;
    push_mru(seg, slot);
    rebalance();
}

void ExpertCache::rebalance() {
    while (protected_lru_.size() > protected_cap_slots_ && protected_cap_slots_ > 0) {
        const std::uint32_t demote = protected_lru_.front();
        remove_from_lru(entries_[demote]);
        push_mru(0, demote);
    }
    // Probation may borrow unused protected capacity; it is only drained
    // (coldest-first) when an insert needs room in a full cache, which is
    // what makes the cache scan-resistant without wasting slots.
}

void ExpertCache::evict_slot(std::uint32_t slot) {
    Entry& e = entries_[slot];
    const std::uint64_t key = e.key;
    remove_from_lru(e);
    index_.erase(key);
    dispatch_pins_.erase(slot);
    notify_slot_change(key, slot, false);
    if (release_hook_) {
        release_hook_();
    }
    free_slots_.push_back(slot);
}

std::vector<std::uint32_t> ExpertCache::borrow_staging_slots(std::uint32_t count) {
    std::vector<std::uint32_t> out;
    out.reserve(count);
    while (out.size() < count) {
        if (!free_slots_.empty()) {
            const std::uint32_t slot = free_slots_.back();
            free_slots_.pop_back();
            is_borrowed_[slot] = true;
            borrowed_slots_.push_back(slot);
            out.push_back(slot);
            continue;
        }
        const auto victim = pick_victim();
        if (!victim.has_value()) {
            break; // all remaining slots are dispatch-pinned or already borrowed
        }
        evict_slot(*victim);
        const std::uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        is_borrowed_[slot] = true;
        borrowed_slots_.push_back(slot);
        out.push_back(slot);
    }
    return out;
}

void ExpertCache::return_staging_slots(std::span<const std::uint32_t> slots) {
    for (const std::uint32_t slot : slots) {
        if (slot >= capacity_slots_ || !is_borrowed_[slot]) {
            throw std::invalid_argument(
                "ExpertCache::return_staging_slots: slot was not borrowed");
        }
        is_borrowed_[slot] = false;
        std::erase(borrowed_slots_, slot);
        free_slots_.push_back(slot);
    }
}

ExpertCache::ElasticStagingScope::ElasticStagingScope(ExpertCache& cache,
                                                      std::uint32_t requested_per_side,
                                                      bool double_buffered)
    : cache_(&cache), double_buffered_(double_buffered) {
    const std::uint32_t sides = double_buffered ? 2u : 1u;
    const std::uint32_t want = requested_per_side * sides;
    slots_ = cache_->borrow_staging_slots(want);
    per_side_ = static_cast<std::uint32_t>(slots_.size() / sides);
}

ExpertCache::ElasticStagingScope::~ElasticStagingScope() {
    release();
}

ExpertCache::ElasticStagingScope::ElasticStagingScope(ElasticStagingScope&& other) noexcept
    : cache_(other.cache_),
      slots_(std::move(other.slots_)),
      per_side_(other.per_side_),
      double_buffered_(other.double_buffered_) {
    other.cache_ = nullptr;
    other.per_side_ = 0;
}

ExpertCache::ElasticStagingScope&
ExpertCache::ElasticStagingScope::operator=(ElasticStagingScope&& other) noexcept {
    if (this != &other) {
        release();
        cache_ = other.cache_;
        slots_ = std::move(other.slots_);
        per_side_ = other.per_side_;
        double_buffered_ = other.double_buffered_;
        other.cache_ = nullptr;
        other.per_side_ = 0;
    }
    return *this;
}

void ExpertCache::ElasticStagingScope::release() noexcept {
    if (cache_ != nullptr && !slots_.empty()) {
        cache_->return_staging_slots(slots_);
        slots_.clear();
    }
    cache_ = nullptr;
    per_side_ = 0;
}

std::uint64_t ExpertCache::add_slot_change_hook(SlotChangeHook hook) {
    const std::uint64_t id = next_hook_id_++;
    slot_change_hooks_.emplace_back(id, std::move(hook));
    return id;
}

void ExpertCache::remove_slot_change_hook(std::uint64_t hook_id) {
    std::erase_if(slot_change_hooks_, [hook_id](const auto& entry) { return entry.first == hook_id; });
}

void ExpertCache::notify_slot_change(std::uint64_t key, std::uint32_t slot, bool resident) {
    for (const auto& [id, hook] : slot_change_hooks_) {
        (void)id;
        if (hook) {
            hook(key, slot, resident);
        }
    }
}

std::optional<std::uint32_t> ExpertCache::pick_victim() const {
    // Coldest first, but never a slot an in-flight dispatch still reads.
    for (const std::uint32_t slot : probation_lru_) {
        if (entries_[slot].pins == 0) {
            return slot;
        }
    }
    for (const std::uint32_t slot : protected_lru_) {
        if (entries_[slot].pins == 0) {
            return slot;
        }
    }
    return std::nullopt;
}

void ExpertCache::note_dispatch_use(std::uint32_t slot) {
    if (open_dispatches_ == 0) {
        return;
    }
    ++dispatch_pins_[slot];
    ++entries_[slot].pins;
}

void ExpertCache::begin_dispatch() {
    ++open_dispatches_;
}

void ExpertCache::end_dispatch() {
    if (open_dispatches_ == 0) {
        return;
    }
    if (--open_dispatches_ != 0) {
        return;
    }
    for (const auto& [slot, refs] : dispatch_pins_) {
        Entry& e = entries_[slot];
        e.pins = e.pins >= refs ? e.pins - refs : 0;
    }
    dispatch_pins_.clear();
}

std::optional<std::uint32_t> ExpertCache::lookup(std::uint64_t key) {
    touch_freq(key);
    const auto it = index_.find(key);
    if (it == index_.end()) {
        ++stats_.misses;
        return std::nullopt;
    }
    ++stats_.hits;
    Entry& e = entries_[it->second];
    e.freq = freq_sketch_[key];
    record_hit(it->second);
    note_dispatch_use(it->second);
    // record_hit may promote/move; the slot index is stable.
    return it->second;
}

bool ExpertCache::contains(std::uint64_t key) const {
    return index_.find(key) != index_.end();
}

std::optional<std::uint32_t> ExpertCache::peek(std::uint64_t key) const {
    const auto it = index_.find(key);
    if (it == index_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<std::uint32_t> ExpertCache::insert(std::uint64_t key) {
    touch_freq(key);
    if (const auto it = index_.find(key); it != index_.end()) {
        ++stats_.hits;
        entries_[it->second].freq = freq_sketch_[key];
        record_hit(it->second);
        note_dispatch_use(it->second);
        return it->second;
    }

    if (free_slots_.empty()) {
        // Evict the coldest unpinned entry (TinyLFU admission: protected
        // entries are only displaced when no probation candidate exists).
        const auto victim_opt = pick_victim();
        if (!victim_opt.has_value()) {
            // Every slot is read by an in-flight dispatch; the caller falls
            // back to the staging ring rather than recycling a live slot.
            return std::nullopt;
        }
        const std::uint32_t victim = *victim_opt;
        if (entries_[victim].segment == 1) {
            // Admission control: a low-frequency candidate may not displace a
            // frequently-hit protected expert.
            const auto vic_it = freq_sketch_.find(entries_[victim].key);
            const std::uint32_t victim_freq = vic_it != freq_sketch_.end() ? vic_it->second : 0u;
            if (freq_sketch_[key] < victim_freq) {
                return std::nullopt;
            }
        }
        evict_slot(victim);
        ++stats_.evictions;
    }

    if (acquire_hook_ && !acquire_hook_()) {
        return std::nullopt;
    }
    const std::uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    Entry& e = entries_[slot];
    e.key = key;
    e.freq = freq_sketch_[key];
    index_.emplace(key, slot);
    push_mru(0, slot);
    ++stats_.inserts;
    notify_slot_change(key, slot, true);
    rebalance();
    if (!contains(key)) {
        // Rebalance evicted the newcomer itself under a full cache; the
        // caller falls back to the staging ring for this wave.
        return std::nullopt;
    }
    note_dispatch_use(slot);
    return slot;
}

std::optional<std::uint32_t> ExpertCache::insert_warm(std::uint64_t key) {
    if (const auto it = index_.find(key); it != index_.end()) {
        return it->second;
    }
    if (free_slots_.empty()) {
        return std::nullopt;
    }
    if (acquire_hook_ && !acquire_hook_()) {
        return std::nullopt;
    }
    const std::uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    std::uint32_t& f = freq_sketch_[key];
    if (f < 3u) {
        f = 3u;
    }
    Entry& e = entries_[slot];
    e.key = key;
    e.freq = f;
    index_.emplace(key, slot);
    const int seg = protected_cap_slots_ > 0 ? 1 : 0;
    push_mru(seg, slot);
    ++stats_.inserts;
    notify_slot_change(key, slot, true);
    rebalance();
    if (!contains(key)) {
        return std::nullopt;
    }
    return slot;
}

bool ExpertCache::evict_key(std::uint64_t key) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    const std::uint32_t slot = it->second;
    if (entries_[slot].pins != 0) {
        return false;
    }
    evict_slot(slot);
    return true;
}

std::vector<ExpertRef> ExpertCache::hot_protected_entries(std::size_t max_entries) const {
    std::vector<ExpertRef> out;
    if (max_entries == 0 || protected_lru_.empty()) {
        return out;
    }
    out.reserve(std::min(max_entries, protected_lru_.size()));
    for (auto it = protected_lru_.rbegin(); it != protected_lru_.rend() && out.size() < max_entries;
         ++it) {
        const std::uint64_t key = entries_[*it].key;
        out.push_back(ExpertRef{expert_key_layer(key), expert_key_id(key)});
    }
    return out;
}

std::uint64_t ExpertCache::trim_bytes(std::uint64_t bytes) {
    ++stats_.trims;
    std::uint64_t evicted = 0;
    while (evicted < bytes && resident_count() > 0) {
        const auto victim = pick_victim();
        if (!victim.has_value()) {
            break; // everything left is read by an in-flight dispatch
        }
        evict_slot(*victim);
        ++stats_.evictions;
        evicted += slot_bytes_;
    }
    return evicted;
}

void ExpertCache::clear() {
    for (;;) {
        const auto victim = pick_victim();
        if (!victim.has_value()) {
            break; // pinned slots stay until their dispatch completes
        }
        evict_slot(*victim);
    }
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

std::uint32_t compute_router_topk_into(std::span<const float> logits, std::uint32_t top_k,
                                       bool renormalize, std::uint32_t* out_ids,
                                       float* out_weights) {
    if (logits.empty() || top_k == 0) {
        return 0u;
    }
    const std::size_t n = logits.size();
    const std::uint32_t k = std::min<std::uint32_t>(top_k, static_cast<std::uint32_t>(n));

    if (k <= 16u) {
        // Maintain top-k winners sorted descending by (logit, -index) on the stack
        // with zero heap allocations. Since exp() is strictly monotonic, selecting
        // directly on raw logits avoids all non-winning exp() calls; when
        // renormalize=true, the full-row softmax denominator cancels completely.
        std::array<float, 16> top_v{};
        std::array<std::uint32_t, 16> top_i{};
        std::uint32_t filled = 0u;
        float max_logit = logits[0];
        for (std::size_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (v > max_logit) {
                max_logit = v;
            }
            const auto idx = static_cast<std::uint32_t>(i);
            if (filled < k || v > top_v[k - 1u]) {
                std::uint32_t pos = filled < k ? filled++ : k - 1u;
                while (pos > 0u && v > top_v[pos - 1u]) {
                    top_v[pos] = top_v[pos - 1u];
                    top_i[pos] = top_i[pos - 1u];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = idx;
            }
        }
        double denom = 0.0;
        if (renormalize) {
            for (std::uint32_t j = 0; j < k; ++j) {
                const double e = std::exp(static_cast<double>(top_v[j] - max_logit));
                out_ids[j] = top_i[j];
                out_weights[j] = static_cast<float>(e);
                denom += e;
            }
            if (denom > 0.0) {
                const double inv = 1.0 / denom;
                for (std::uint32_t j = 0; j < k; ++j) {
                    out_weights[j] = static_cast<float>(static_cast<double>(out_weights[j]) * inv);
                }
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                denom += static_cast<double>(std::exp(static_cast<double>(logits[i] - max_logit)));
            }
            const double inv = denom > 0.0 ? 1.0 / denom : 0.0;
            for (std::uint32_t j = 0; j < k; ++j) {
                out_ids[j] = top_i[j];
                out_weights[j] =
                    static_cast<float>(std::exp(static_cast<double>(top_v[j] - max_logit)) * inv);
            }
        }
        return k;
    }

    float max_logit = logits[0];
    for (float v : logits) {
        max_logit = std::max(max_logit, v);
    }
    std::vector<float> probs(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        probs[i] = static_cast<float>(std::exp(static_cast<double>(logits[i] - max_logit)));
        sum += probs[i];
    }
    std::vector<std::uint32_t> order(n);
    for (std::size_t i = 0; i < n; ++i) {
        order[i] = static_cast<std::uint32_t>(i);
    }
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                          return probs[a] != probs[b] ? probs[a] > probs[b] : a < b;
                      });
    double topk_sum = 0.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        out_ids[i] = order[i];
        out_weights[i] = static_cast<float>(probs[order[i]] / sum);
        topk_sum += out_weights[i];
    }
    if (renormalize && topk_sum > 0.0) {
        for (std::uint32_t i = 0; i < k; ++i) {
            out_weights[i] = static_cast<float>(out_weights[i] / topk_sum);
        }
    }
    return k;
}

RouterTopK compute_router_topk(std::span<const float> logits, std::uint32_t top_k,
                               bool renormalize) {
    RouterTopK out;
    if (logits.empty() || top_k == 0) {
        return out;
    }
    const std::uint32_t k =
        std::min<std::uint32_t>(top_k, static_cast<std::uint32_t>(logits.size()));
    out.ids.resize(k);
    out.weights.resize(k);
    compute_router_topk_into(logits, k, renormalize, out.ids.data(), out.weights.data());
    return out;
}

// ---------------------------------------------------------------------------
// Mode planning
// ---------------------------------------------------------------------------

LayerPlan plan_mode_a(ExpertCache& cache, std::uint32_t layer,
                      std::span<const std::uint32_t> needed_experts, std::uint32_t ring_slots,
                      bool no_admit) {
    LayerPlan plan;
    plan.placements.reserve(needed_experts.size());
    std::uint32_t next_ring_slot = 0;
    for (const std::uint32_t expert_id : needed_experts) {
        const auto key = expert_key(layer, expert_id);
        const auto slot = no_admit ? cache.peek(key) : cache.lookup(key);
        if (slot.has_value()) {
            plan.placements.push_back({expert_id, 0u, *slot});
        } else {
            if (next_ring_slot >= ring_slots) {
                throw std::invalid_argument(
                    "plan_mode_a: staging ring too small for this wave's misses");
            }
            plan.placements.push_back({expert_id, 1u, next_ring_slot});
            plan.experts_to_stream.push_back(expert_id);
            plan.ring_slots.push_back(next_ring_slot);
            ++next_ring_slot;
        }
    }
    return plan;
}

std::size_t admit_accepted_experts(ExpertCache& cache, std::uint32_t layer,
                                   std::span<const std::uint32_t> expert_ids) {
    std::size_t inserted = 0;
    for (const std::uint32_t expert_id : expert_ids) {
        const std::uint64_t key = expert_key(layer, expert_id);
        const bool was_resident = cache.contains(key);
        if (cache.insert(key).has_value() && !was_resident) {
            ++inserted;
        }
    }
    return inserted;
}

std::optional<LayerPrefetchPlan> plan_layer_prefetch(const ExpertCache& cache,
                                                     std::uint32_t layer,
                                                     std::uint32_t expert_count,
                                                     std::uint32_t ring_slots) {
    LayerPrefetchPlan plan;
    plan.ring_slot_of.assign(expert_count, kNoRingSlot);
    for (std::uint32_t e = 0; e < expert_count; ++e) {
        if (cache.contains(expert_key(layer, e))) {
            continue;
        }
        if (plan.experts_to_stream.size() >= ring_slots) {
            return std::nullopt;
        }
        const auto slot = static_cast<std::uint32_t>(plan.experts_to_stream.size());
        plan.ring_slot_of[e] = static_cast<std::int32_t>(slot);
        plan.experts_to_stream.push_back(e);
        plan.ring_slots.push_back(slot);
    }
    return plan;
}

LayerPrefetchPlan plan_partial_layer_prefetch(const ExpertCache& cache, std::uint32_t layer,
                                              std::uint32_t expert_count,
                                              std::uint32_t ring_slots) {
    LayerPrefetchPlan plan;
    plan.ring_slot_of.assign(expert_count, kNoRingSlot);
    for (std::uint32_t e = 0; e < expert_count; ++e) {
        if (cache.contains(expert_key(layer, e))) {
            continue;
        }
        if (plan.experts_to_stream.size() >= ring_slots) {
            plan.tail_experts.push_back(e);
            continue;
        }
        const auto slot = static_cast<std::uint32_t>(plan.experts_to_stream.size());
        plan.ring_slot_of[e] = static_cast<std::int32_t>(slot);
        plan.experts_to_stream.push_back(e);
        plan.ring_slots.push_back(slot);
    }
    return plan;
}

PartialModeAWavePlan plan_partial_mode_a_waves(
    const ExpertCache& cache, std::uint32_t layer,
    std::span<const std::uint32_t> routed_topk_ids,
    std::span<const std::int32_t> prefetched_ring_slot_of, std::uint32_t ring_slots) {
    const std::size_t n_pairs = routed_topk_ids.size();
    const std::size_t n_experts = prefetched_ring_slot_of.size();
    PartialModeAWavePlan out;
    out.ready_topk_ids.assign(n_pairs, kSkippedExpert);

    // Map each tail expert id -> its tail wave index (dense over n_experts).
    std::vector<std::int32_t> tail_wave_of(n_experts, -1);
    std::vector<std::uint32_t> tail_experts;
    for (std::size_t i = 0; i < n_pairs; ++i) {
        const std::uint32_t e = routed_topk_ids[i];
        if (e >= n_experts) {
            throw std::invalid_argument("plan_partial_mode_a_waves: expert id out of range");
        }
        if (cache.contains(expert_key(layer, e)) || prefetched_ring_slot_of[e] >= 0) {
            out.ready_topk_ids[i] = e;
            continue;
        }
        if (tail_wave_of[e] < 0) {
            if (ring_slots == 0) {
                throw std::invalid_argument(
                    "plan_partial_mode_a_waves: ring_slots must be > 0 for tail experts");
            }
            const auto wave_idx = static_cast<std::int32_t>(tail_experts.size() / ring_slots);
            tail_wave_of[e] = wave_idx;
            tail_experts.push_back(e);
        }
    }
    if (tail_experts.empty()) {
        return out;
    }

    std::sort(tail_experts.begin(), tail_experts.end());
    tail_wave_of.assign(n_experts, -1);
    const std::size_t num_waves = (tail_experts.size() + ring_slots - 1) / ring_slots;
    out.tail_waves.resize(num_waves);
    for (std::size_t w = 0; w < num_waves; ++w) {
        const std::size_t begin = w * ring_slots;
        const std::size_t end = std::min(begin + ring_slots, tail_experts.size());
        auto& tw = out.tail_waves[w];
        tw.experts_to_stream.reserve(end - begin);
        tw.ring_slots.reserve(end - begin);
        tw.topk_ids.assign(n_pairs, kSkippedExpert);
        for (std::size_t k = begin; k < end; ++k) {
            const std::uint32_t e = tail_experts[k];
            tail_wave_of[e] = static_cast<std::int32_t>(w);
            tw.experts_to_stream.push_back(e);
            tw.ring_slots.push_back(static_cast<std::uint32_t>(k - begin));
        }
    }
    for (std::size_t i = 0; i < n_pairs; ++i) {
        if (out.ready_topk_ids[i] != kSkippedExpert) {
            continue;
        }
        const std::uint32_t e = routed_topk_ids[i];
        const std::int32_t w = tail_wave_of[e];
        out.tail_waves[static_cast<std::size_t>(w)].topk_ids[i] = e;
    }
    return out;
}

DecodePartition partition_decode_token(ExpertCache& cache, std::uint32_t layer,
                                       std::span<const std::uint32_t> routed_experts) {
    DecodePartition out;
    for (const std::uint32_t expert_id : routed_experts) {
        if (std::find(out.misses.begin(), out.misses.end(), expert_id) != out.misses.end()) {
            continue;
        }
        bool already_cached = false;
        for (const auto& p : out.cached) {
            if (p.expert_id == expert_id) {
                already_cached = true;
                break;
            }
        }
        if (already_cached) {
            continue;
        }
        if (const auto slot = cache.lookup(expert_key(layer, expert_id)); slot.has_value()) {
            out.cached.push_back({expert_id, 0u, *slot});
        } else {
            out.misses.push_back(expert_id);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// ExpertStreamer
// ---------------------------------------------------------------------------

ExpertStreamer::ExpertStreamer(const std::filesystem::path& path, std::uint32_t workers)
    : path_(path) {
    const std::uint32_t n = std::max<std::uint32_t>(1, workers);
    try {
        for (std::uint32_t i = 0; i < n; ++i) {
            const int fd = open_nocache_fd(path_);
            worker_fds_.push_back(fd);
            workers_.emplace_back([this, fd]() { worker_loop(fd); });
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            shutdown_ = true;
        }
        queue_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        for (int fd : worker_fds_) {
            ::close(fd);
        }
        throw;
    }
}

ExpertStreamer::~ExpertStreamer() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        shutdown_ = true;
    }
    queue_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    for (int fd : worker_fds_) {
        ::close(fd);
    }
}

void ExpertStreamer::enqueue(Job job, std::shared_ptr<BatchState> batch, bool high_priority) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (high_priority) {
            queue_.push_front(WorkItem{job, std::move(batch)});
        } else {
            queue_.push_back(WorkItem{job, std::move(batch)});
        }
    }
    queue_cv_.notify_one();
}

ExpertStreamer::Batch ExpertStreamer::submit(std::vector<Job> jobs, bool high_priority) {
    return submit(std::move(jobs), high_priority, {});
}

ExpertStreamer::Batch ExpertStreamer::submit(std::vector<Job> jobs, bool high_priority,
                                             std::function<void(bool)> on_complete) {
    auto state = std::make_shared<BatchState>();
    state->remaining = jobs.size();
    state->finished = jobs.empty();
    // Registered before enqueue (#361): the finishing worker owns the
    // callback, so it can never fire inline on the submitter.
    state->on_complete_ok = std::move(on_complete);
    state->callback_done = jobs.empty() && !state->on_complete_ok;
    pending_jobs_.fetch_add(jobs.size(), std::memory_order_acq_rel);
    if (high_priority) {
        // Insert in reverse so the first job in `jobs` sits at the front.
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
            enqueue(*it, state, true);
        }
    } else {
        for (auto& job : jobs) {
            enqueue(job, state, false);
        }
    }
    if (jobs.empty() && state->on_complete_ok) {
        // No worker will ever own this batch; run the callback inline (it
        // carries no I/O/repack work) and mark the join point.
        auto cb = std::move(state->on_complete_ok);
        state->complete_notified = true;
        std::exception_ptr cb_error;
        try {
            cb(true);
        } catch (...) {
            cb_error = std::current_exception();
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        if (cb_error && !state->error) {
            state->error = cb_error;
        }
        state->callback_done = true;
    }
    return Batch(std::move(state));
}

void ExpertStreamer::worker_loop(int fd) {
    for (;;) {
        WorkItem item;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() { return shutdown_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (shutdown_) {
                    return;
                }
                continue;
            }
            item = std::move(queue_.front());
            queue_.pop_front();
        }
        std::exception_ptr error;
        try {
            if (item.job.bytes > 0) {
                weights::pread_exact_or_throw(fd, item.job.dst, item.job.bytes,
                                              item.job.file_offset, "ExpertStreamer");
            }
        } catch (...) {
            error = std::current_exception();
        }
        jobs_completed_.fetch_add(1, std::memory_order_relaxed);
        bytes_completed_.fetch_add(item.job.bytes, std::memory_order_relaxed);
        pending_jobs_.fetch_sub(1, std::memory_order_acq_rel);

        BatchState& state = *item.batch;
        std::function<void()> completion_callback;
        std::function<void(bool)> completion_callback_ok;
        bool last_job = false;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            if (error && !state.error) {
                state.error = error;
            }
            if (--state.remaining == 0) {
                last_job = true;
                state.finished = true;
                if (!state.complete_notified && state.on_complete_ok) {
                    state.complete_notified = true;
                    completion_callback_ok = std::move(state.on_complete_ok);
                } else if (!state.complete_notified && state.on_complete) {
                    state.complete_notified = true;
                    completion_callback = std::move(state.on_complete);
                }
            }
        }
        if (last_job) {
            // Run the callback on this worker, outside the state lock. A
            // throwing callback is captured into the batch error (surfaced
            // by wait()) instead of killing the worker thread (#361).
            std::exception_ptr cb_error;
            try {
                if (completion_callback_ok) {
                    bool ok = false;
                    {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        ok = !state.error;
                    }
                    completion_callback_ok(ok);
                } else if (completion_callback) {
                    completion_callback();
                }
            } catch (...) {
                cb_error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                if (cb_error && !state.error) {
                    state.error = cb_error;
                }
                // Join point for Batch::wait(): set only after the callback
                // body has finished (or determined there is none) (#361).
                state.callback_done = true;
            }
        }
        state.cv.notify_all();
    }
}

void ExpertStreamer::Batch::set_on_complete(std::function<void()> callback) {
    if (!state_ || !callback) return;
    std::function<void()> fire_now;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->finished) {
            if (!state_->complete_notified) {
                state_->complete_notified = true;
                fire_now = std::move(callback);
            }
        } else {
            state_->on_complete = std::move(callback);
        }
    }
    if (fire_now) {
        // Late registration on an already-finished batch (#361): fires
        // inline on this thread, as documented. Capture a throw into the
        // batch error instead of propagating it into the registrant.
        std::exception_ptr cb_error;
        try {
            fire_now();
        } catch (...) {
            cb_error = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (cb_error && !state_->error) {
                state_->error = cb_error;
            }
            state_->callback_done = true;
        }
        state_->cv.notify_all();
    }
}

void ExpertStreamer::Batch::wait() {
    if (!state_) {
        return;
    }
    std::exception_ptr error;
    {
        std::unique_lock<std::mutex> lock(state_->mutex);
        // Join the callback body as well as the I/O (#361): finished alone
        // becomes true before the finishing worker runs the callback, so
        // returning on it would let drains/destruction race a worker that
        // is still repacking/signalling through caller state.
        state_->cv.wait(lock, [this]() { return state_->finished && state_->callback_done; });
        error = state_->error;
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

bool ExpertStreamer::Batch::done() const {
    if (!state_) {
        return true;
    }
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->finished;
}

std::vector<ExpertStreamer::Job> expert_stream_jobs(const weights::ExpertExtent& ext,
                                                    bool is_m1pack, void* dst) {
    auto* base = static_cast<std::uint8_t*>(dst);
    if (is_m1pack) {
        return {{ext.file_offset, dst, static_cast<std::size_t>(ext.aligned_size)}};
    }
    std::vector<ExpertStreamer::Job> jobs;
    jobs.push_back({ext.raw_gate_file_offset, base + ext.gate_offset, ext.gate_size});
    if (!ext.is_fused_gate_up && ext.up_size > 0) {
        jobs.push_back({ext.raw_up_file_offset, base + ext.up_offset, ext.up_size});
    }
    jobs.push_back({ext.raw_down_file_offset, base + ext.down_offset, ext.down_size});
    return jobs;
}

// ---------------------------------------------------------------------------
// On-admission in-RAM SoA expert repacking seam (ADR-0003 amendment, #351)
// ---------------------------------------------------------------------------

void repack_iq4_nl_aos_to_soa(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks) {
    if (num_blocks == 0) {
        return;
    }
    const std::size_t qs_total_bytes = num_blocks * kIq4NlQsBytes;
    std::uint8_t* dst_qs = dst;
    std::uint8_t* dst_d = dst + qs_total_bytes;
    for (std::size_t i = 0; i < num_blocks; ++i) {
        const std::uint8_t* block = src + i * kIq4NlBlockBytes;
        std::memcpy(dst_d + i * kIq4NlScaleBytes, block, kIq4NlScaleBytes);
        std::memcpy(dst_qs + i * kIq4NlQsBytes, block + kIq4NlScaleBytes, kIq4NlQsBytes);
    }
}

void repack_iq4_nl_soa_to_aos(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks) {
    if (num_blocks == 0) {
        return;
    }
    const std::size_t qs_total_bytes = num_blocks * kIq4NlQsBytes;
    const std::uint8_t* src_qs = src;
    const std::uint8_t* src_d = src + qs_total_bytes;
    for (std::size_t i = 0; i < num_blocks; ++i) {
        std::uint8_t* block = dst + i * kIq4NlBlockBytes;
        std::memcpy(block, src_d + i * kIq4NlScaleBytes, kIq4NlScaleBytes);
        std::memcpy(block + kIq4NlScaleBytes, src_qs + i * kIq4NlQsBytes, kIq4NlQsBytes);
    }
}

void repack_iq4_nl_slot_matrix_in_place(std::uint8_t* data, std::size_t byte_size,
                                        std::vector<std::uint8_t>& scratch) {
    if (byte_size == 0) {
        return;
    }
    if ((byte_size % kIq4NlBlockBytes) != 0) {
        throw std::invalid_argument(
            "repack_iq4_nl_slot_matrix_in_place: byte_size must be a multiple of 18");
    }
    if (scratch.size() < byte_size) {
        scratch.resize(byte_size);
    }
    const std::size_t num_blocks = byte_size / kIq4NlBlockBytes;
    repack_iq4_nl_aos_to_soa(data, scratch.data(), num_blocks);
    std::memcpy(data, scratch.data(), byte_size);
}

// ---------------------------------------------------------------------------
// On-admission in-RAM SoA expert repacking for IQ4_XS (#352)
// ---------------------------------------------------------------------------

void repack_iq4_xs_aos_to_soa(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks) {
    if (num_blocks == 0) {
        return;
    }
    const std::size_t qs_total_bytes = num_blocks * kIq4XsQsBytes;
    std::uint8_t* dst_qs = dst;
    std::uint8_t* dst_hdr = dst + qs_total_bytes;
    for (std::size_t i = 0; i < num_blocks; ++i) {
        const std::uint8_t* block = src + i * kIq4XsBlockBytes;
        std::memcpy(dst_hdr + i * kIq4XsHeaderBytes, block, kIq4XsHeaderBytes);
        std::memcpy(dst_qs + i * kIq4XsQsBytes, block + kIq4XsHeaderBytes, kIq4XsQsBytes);
    }
}

void repack_iq4_xs_soa_to_aos(const std::uint8_t* src, std::uint8_t* dst,
                              std::size_t num_blocks) {
    if (num_blocks == 0) {
        return;
    }
    const std::size_t qs_total_bytes = num_blocks * kIq4XsQsBytes;
    const std::uint8_t* src_qs = src;
    const std::uint8_t* src_hdr = src + qs_total_bytes;
    for (std::size_t i = 0; i < num_blocks; ++i) {
        std::uint8_t* block = dst + i * kIq4XsBlockBytes;
        std::memcpy(block, src_hdr + i * kIq4XsHeaderBytes, kIq4XsHeaderBytes);
        std::memcpy(block + kIq4XsHeaderBytes, src_qs + i * kIq4XsQsBytes, kIq4XsQsBytes);
    }
}

void repack_iq4_xs_slot_matrix_in_place(std::uint8_t* data, std::size_t byte_size,
                                        std::vector<std::uint8_t>& scratch) {
    if (byte_size == 0) {
        return;
    }
    if ((byte_size % kIq4XsBlockBytes) != 0) {
        throw std::invalid_argument(
            "repack_iq4_xs_slot_matrix_in_place: byte_size must be a multiple of 136");
    }
    if (scratch.size() < byte_size) {
        scratch.resize(byte_size);
    }
    const std::size_t num_blocks = byte_size / kIq4XsBlockBytes;
    repack_iq4_xs_aos_to_soa(data, scratch.data(), num_blocks);
    std::memcpy(data, scratch.data(), byte_size);
}

} // namespace m1infer::core
