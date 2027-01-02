#include <m1infer/core/prefix_cache.hpp>


#include <algorithm>
#include <cassert>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace m1infer::core {

namespace {

struct StoredCheckpoint {
    std::shared_ptr<PrefixCheckpointData> data;
    std::uint64_t bytes = 0;
    std::uint64_t ledger_reserved_bytes = 0;
    std::uint64_t last_access_seq = 0;
    bool is_branch_tip = false;
};

struct RadixNode {
    std::uint64_t id = 0;
    RadixNode* parent = nullptr;
    std::vector<std::unique_ptr<RadixNode>> children;
    std::vector<std::int32_t> tokens;
    std::uint32_t start_pos = 0;
    std::uint32_t page_id = kInvalidKvPageId;
    std::uint32_t pin_count = 0;
    std::uint64_t last_access_seq = 0;
    std::vector<StoredCheckpoint> checkpoints;

    std::uint32_t end_pos() const {
        return start_pos + static_cast<std::uint32_t>(tokens.size());
    }
};

struct ActivePin {
    std::vector<std::uint64_t> node_ids;
    std::vector<std::uint32_t> allocated_pages;
};

} // namespace

struct PrefixCache::Impl {
    PrefixCacheConfig cfg;
    bool has_opaque_state = false;
    std::uint64_t bytes_per_kv_page = 0;

    std::unique_ptr<RadixNode> root;
    std::uint64_t next_node_id = 1;
    std::uint64_t access_seq = 0;
    std::uint64_t next_pin_handle = 1;

    std::vector<std::uint32_t> page_ref_counts;
    std::vector<std::uint32_t> free_page_ids;
    std::unordered_map<std::uint64_t, ActivePin> active_pins;

    PrefixCacheStats stats;

    explicit Impl(PrefixCacheConfig c) : cfg(std::move(c)) {
        if (cfg.page_tokens == 0) {
            cfg.page_tokens = kDefaultKvPageTokens;
        }
        for (const auto& layer : cfg.layers) {
            if (layer.kind == LayerStateKind::OpaqueCheckpointState) {
                has_opaque_state = true;
            } else {
                bytes_per_kv_page += layer.kv_page_bytes;
            }
        }
        reset_tree();
    }

    void release_checkpoint_ledger(StoredCheckpoint& cp) {
        if (cfg.ledger != nullptr && cp.ledger_reserved_bytes > 0) {
            cfg.ledger->release(cp.ledger_reserved_bytes, LedgerCategory::PrefixState);
            cp.ledger_reserved_bytes = 0;
        }
    }

    void release_all_checkpoint_ledgers(RadixNode* cur) {
        if (!cur) return;
        for (auto& cp : cur->checkpoints) {
            release_checkpoint_ledger(cp);
        }
        for (const auto& ch : cur->children) {
            release_all_checkpoint_ledgers(ch.get());
        }
    }

    void reset_tree() {
        if (root) {
            release_all_checkpoint_ledgers(root.get());
        }
        root = std::make_unique<RadixNode>();
        root->id = 0;
        next_node_id = 1;
        access_seq = 0;
        next_pin_handle = 1;
        page_ref_counts.clear();
        free_page_ids.clear();
        active_pins.clear();
        stats = PrefixCacheStats{};
    }

    std::uint32_t allocate_page(std::uint32_t requested_tokens = 0,
                                std::uint32_t needed_pages = 0) {
        evict_if_needed(bytes_per_kv_page, /*check_ledger=*/true);
        if (cfg.max_physical_pages > 0 &&
            free_page_ids.empty() &&
            page_ref_counts.size() >= cfg.max_physical_pages) {
            while (free_page_ids.empty()) {
                if (!evict_one_lru_leaf()) {
                    const auto snap = compute_pool_snapshot();
                    log_exhausted(requested_tokens, needed_pages, snap);
                    throw std::runtime_error(
                        "PrefixCache: physical page pool exhausted (all pages pinned)");
                }
            }
        }
        std::uint32_t pid = kInvalidKvPageId;
        if (!free_page_ids.empty()) {
            pid = free_page_ids.back();
            free_page_ids.pop_back();
        } else {
            pid = static_cast<std::uint32_t>(page_ref_counts.size());
            page_ref_counts.push_back(0);
        }
        page_ref_counts[pid] = 1;
        stats.active_physical_pages += 1;
        stats.kv_pages_ram_bytes = static_cast<std::uint64_t>(stats.active_physical_pages) * bytes_per_kv_page;
        update_total_ram();
        return pid;
    }

    void retain_page(std::uint32_t pid) {
        if (pid == kInvalidKvPageId || pid >= page_ref_counts.size()) {
            return;
        }
        if (page_ref_counts[pid] == 0) {
            stats.active_physical_pages += 1;
        }
        page_ref_counts[pid] += 1;
        stats.kv_pages_ram_bytes = static_cast<std::uint64_t>(stats.active_physical_pages) * bytes_per_kv_page;
        update_total_ram();
    }

    void release_page(std::uint32_t pid) {
        if (pid == kInvalidKvPageId || pid >= page_ref_counts.size() || page_ref_counts[pid] == 0) {
            return;
        }
        page_ref_counts[pid] -= 1;
        if (page_ref_counts[pid] == 0) {
            free_page_ids.push_back(pid);
            stats.active_physical_pages -= 1;
            stats.kv_pages_ram_bytes = static_cast<std::uint64_t>(stats.active_physical_pages) * bytes_per_kv_page;
            update_total_ram();
        }
    }

    void update_total_ram() {
        stats.total_ram_bytes = stats.kv_pages_ram_bytes +
                                stats.tip_checkpoints_ram_bytes +
                                stats.historical_checkpoints_ram_bytes;
    }

    RadixNode* find_node_by_id(RadixNode* cur, std::uint64_t id) const {
        if (!cur) return nullptr;
        if (cur->id == id) return cur;
        for (const auto& ch : cur->children) {
            if (auto* found = find_node_by_id(ch.get(), id)) {
                return found;
            }
        }
        return nullptr;
    }

    void unpin_node_checked(RadixNode* n, const char* context) {
        if (!n) return;
        if (n->pin_count == 0) {
            std::fprintf(stderr,
                         "level=warn msg=\"PrefixCache: pin_count underflow prevented "
                         "node=%llu page_id=%u ctx=%s\"\n",
                         static_cast<unsigned long long>(n->id), n->page_id, context);
            std::fflush(stderr);
            assert(false && "PrefixCache: pin_count underflow");
            return;
        }
        n->pin_count -= 1;
    }

    struct ScopedNodePins {
        Impl* self = nullptr;
        std::vector<RadixNode*> nodes;
        const char* context = "";

        ScopedNodePins(Impl& impl, const char* ctx) : self(&impl), context(ctx) {}
        ~ScopedNodePins() noexcept {
            for (RadixNode* n : nodes) {
                self->unpin_node_checked(n, context);
            }
        }
        ScopedNodePins(const ScopedNodePins&) = delete;
        ScopedNodePins& operator=(const ScopedNodePins&) = delete;

        void pin(RadixNode* n) {
            if (!n) return;
            n->pin_count += 1;
            nodes.push_back(n);
        }
    };

    void pin_path(RadixNode* leaf, ActivePin& pin) {
        for (RadixNode* cur = leaf; cur != nullptr && cur != root.get(); cur = cur->parent) {
            cur->pin_count += 1;
            cur->last_access_seq = ++access_seq;
            pin.node_ids.push_back(cur->id);
        }
    }

    void rollback_active_pin(ActivePin& pin) noexcept {
        for (std::uint64_t nid : pin.node_ids) {
            if (RadixNode* n = find_node_by_id(root.get(), nid)) {
                unpin_node_checked(n, "rollback_active_pin");
            }
        }
        for (std::uint32_t pid : pin.allocated_pages) {
            release_page(pid);
        }
        pin.node_ids.clear();
        pin.allocated_pages.clear();
    }

    void unpin_handle(std::uint64_t pin_handle) {
        auto it = active_pins.find(pin_handle);
        if (it == active_pins.end()) {
            if (pin_handle != 0) {
                std::fprintf(stderr,
                             "level=warn msg=\"PrefixCache: double-unpin or unknown "
                             "pin_handle=%llu ignored\"\n",
                             static_cast<unsigned long long>(pin_handle));
                std::fflush(stderr);
            }
            return;
        }
        for (std::uint64_t nid : it->second.node_ids) {
            if (RadixNode* n = find_node_by_id(root.get(), nid)) {
                unpin_node_checked(n, "unpin_handle");
            }
        }
        for (std::uint32_t pid : it->second.allocated_pages) {
            release_page(pid);
        }
        active_pins.erase(it);
    }

    void collect_pinned_and_evictable(const RadixNode* cur,
                                      bool ancestor_pinned,
                                      std::unordered_set<std::uint32_t>& pinned_pages,
                                      std::unordered_map<std::uint32_t, std::uint32_t>& evictable_refs,
                                      bool& subtree_has_pin) const {
        if (!cur) {
            subtree_has_pin = false;
            return;
        }
        const bool is_root = (cur == root.get());
        const bool self_pinned = !is_root && (cur->pin_count > 0);
        if (self_pinned && cur->page_id != kInvalidKvPageId) {
            pinned_pages.insert(cur->page_id);
        }
        bool child_has_pin = false;
        for (const auto& ch : cur->children) {
            bool ch_pin = false;
            collect_pinned_and_evictable(ch.get(), ancestor_pinned || self_pinned,
                                         pinned_pages, evictable_refs, ch_pin);
            child_has_pin = child_has_pin || ch_pin;
        }
        subtree_has_pin = self_pinned || child_has_pin;
        if (!is_root && !subtree_has_pin && cur->page_id != kInvalidKvPageId) {
            evictable_refs[cur->page_id] += 1;
        }
    }

    PrefixPoolSnapshot compute_pool_snapshot() const {
        PrefixPoolSnapshot snap;
        snap.active_requests = static_cast<std::uint32_t>(active_pins.size());
        snap.total_pages = cfg.max_physical_pages;

        const std::uint32_t unallocated =
            (cfg.max_physical_pages > 0 && cfg.max_physical_pages > page_ref_counts.size())
                ? static_cast<std::uint32_t>(cfg.max_physical_pages - page_ref_counts.size())
                : 0u;
        snap.free_pages = static_cast<std::uint32_t>(free_page_ids.size()) + unallocated;

        std::unordered_set<std::uint32_t> pinned_pages;
        for (const auto& [_, pin] : active_pins) {
            for (std::uint32_t pid : pin.allocated_pages) {
                if (pid != kInvalidKvPageId) {
                    pinned_pages.insert(pid);
                }
            }
        }
        std::unordered_map<std::uint32_t, std::uint32_t> evictable_refs;
        bool root_has_pin = false;
        collect_pinned_and_evictable(root.get(), /*ancestor_pinned=*/false,
                                     pinned_pages, evictable_refs, root_has_pin);
        snap.pinned_pages = static_cast<std::uint32_t>(pinned_pages.size());

        std::uint32_t reclaimable = 0;
        for (const auto& [pid, dropped_refs] : evictable_refs) {
            if (pid < page_ref_counts.size() &&
                page_ref_counts[pid] > 0 &&
                dropped_refs >= page_ref_counts[pid] &&
                pinned_pages.count(pid) == 0) {
                reclaimable += 1;
            }
        }
        snap.evictable_pages = reclaimable;
        return snap;
    }

    void log_exhausted(std::uint32_t requested_tokens,
                       std::uint32_t needed_pages,
                       const PrefixPoolSnapshot& snap) const {
        std::fprintf(stderr,
                     "level=error msg=\"PrefixCache: physical page pool exhausted "
                     "active_requests=%u total_pages=%u free_pages=%u "
                     "pinned_pages=%u evictable_pages=%u requested_tokens=%u "
                     "needed_pages=%u\"\n",
                     snap.active_requests,
                     snap.total_pages,
                     snap.free_pages,
                     snap.pinned_pages,
                     snap.evictable_pages,
                     requested_tokens,
                     needed_pages);
        std::fflush(stderr);
    }

    // Splits `node` at `offset` (0 < offset < node->tokens.size()), creating a
    // suffix child that shares `node->page_id` (refcount incremented).
    RadixNode* split_node(RadixNode* node, std::size_t offset) {
        auto suffix = std::make_unique<RadixNode>();
        suffix->id = next_node_id++;
        suffix->parent = node;
        suffix->tokens.assign(node->tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                              node->tokens.end());
        suffix->start_pos = node->start_pos + static_cast<std::uint32_t>(offset);
        suffix->page_id = node->page_id;
        if (suffix->page_id != kInvalidKvPageId) {
            retain_page(suffix->page_id);
        }
        // Propagate only active-pin ownership to the split suffix so unpin_handle
        // releases both halves symmetrically (prevents leaked pin_count on suffix
        // when commit_branch_write splits a pinned partial tail node).
        suffix->pin_count = 0;
        if (node->pin_count > 0) {
            for (auto& [handle, pin] : active_pins) {
                (void)handle;
                if (std::find(pin.node_ids.begin(), pin.node_ids.end(), node->id) !=
                    pin.node_ids.end()) {
                    pin.node_ids.push_back(suffix->id);
                    suffix->pin_count += 1;
                }
            }
        }
        suffix->last_access_seq = node->last_access_seq;

        suffix->children = std::move(node->children);
        for (auto& ch : suffix->children) {
            ch->parent = suffix.get();
        }

        // Partition checkpoints by split boundary.
        const std::uint32_t split_pos = suffix->start_pos;
        std::vector<StoredCheckpoint> keep_prefix;
        for (auto& cp : node->checkpoints) {
            if (cp.data->token_pos > split_pos) {
                suffix->checkpoints.push_back(std::move(cp));
            } else {
                keep_prefix.push_back(std::move(cp));
            }
        }
        node->checkpoints = std::move(keep_prefix);
        node->tokens.resize(offset);

        RadixNode* suffix_ptr = suffix.get();
        node->children.clear();
        node->children.push_back(std::move(suffix));
        return suffix_ptr;
    }

    std::vector<std::int32_t> collect_path_tokens(const RadixNode* node,
                                                  std::uint32_t max_pos = std::numeric_limits<std::uint32_t>::max()) const {
        std::vector<const RadixNode*> path;
        for (const RadixNode* cur = node; cur != nullptr && cur != root.get(); cur = cur->parent) {
            path.push_back(cur);
        }
        std::reverse(path.begin(), path.end());
        std::vector<std::int32_t> out;
        for (const RadixNode* n : path) {
            for (std::size_t i = 0; i < n->tokens.size(); ++i) {
                if (n->start_pos + i >= max_pos) {
                    return out;
                }
                out.push_back(n->tokens[i]);
            }
        }
        return out;
    }

    std::vector<std::uint32_t> collect_path_pages(const RadixNode* node) const {
        std::vector<const RadixNode*> path;
        for (const RadixNode* cur = node; cur != nullptr && cur != root.get(); cur = cur->parent) {
            path.push_back(cur);
        }
        std::reverse(path.begin(), path.end());
        std::vector<std::uint32_t> pages;
        if (bytes_per_kv_page == 0 || path.empty()) {
            return pages;
        }
        for (const RadixNode* n : path) {
            if (n->page_id == kInvalidKvPageId) continue;
            const std::uint32_t lp = n->start_pos / cfg.page_tokens;
            if (lp >= pages.size()) {
                pages.resize(lp + 1, kInvalidKvPageId);
            }
            pages[lp] = n->page_id;
        }
        return pages;
    }

    // Demotes any existing TurnTip checkpoint on ancestors of `branch_leaf`
    // belonging to the same `branch_id` into historical checkpoints.
    void demote_prior_branch_tips(RadixNode* node, std::uint64_t branch_id) {
        for (RadixNode* cur = node; cur != nullptr; cur = cur->parent) {
            for (auto& cp : cur->checkpoints) {
                if (cp.is_branch_tip && cp.data->branch_id == branch_id) {
                    cp.is_branch_tip = false;
                    stats.tip_checkpoints_ram_bytes -= cp.bytes;
                    stats.active_tip_checkpoints -= 1;
                    stats.historical_checkpoints_ram_bytes += cp.bytes;
                    stats.active_historical_checkpoints += 1;
                }
            }
        }
    }

    void collect_nodes(RadixNode* cur, std::vector<RadixNode*>& out) const {
        if (!cur) return;
        out.push_back(cur);
        for (const auto& ch : cur->children) {
            collect_nodes(ch.get(), out);
        }
    }

    PrefixSpillRecord make_checkpoint_spill_record(const RadixNode* node,
                                                   const StoredCheckpoint& cp) const {
        PrefixSpillRecord rec;
        rec.tokens = collect_path_tokens(node, cp.data->token_pos);
        rec.physical_page_ids = collect_path_pages(node);
        const std::uint32_t needed_pages =
            (cp.data->token_pos + cfg.page_tokens - 1u) / cfg.page_tokens;
        if (rec.physical_page_ids.size() > needed_pages) {
            rec.physical_page_ids.resize(needed_pages);
        }
        rec.has_checkpoint = true;
        rec.checkpoint = *cp.data;
        rec.is_branch_tip = cp.is_branch_tip;
        return rec;
    }

    bool evict_one_lru_historical_checkpoint() {
        std::vector<RadixNode*> nodes;
        collect_nodes(root.get(), nodes);

        RadixNode* best_node = nullptr;
        std::size_t best_idx = 0;
        std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();

        // The SystemBoundary checkpoint is the anchor every later branched
        // turn in the session resumes from, so spill every other historical
        // checkpoint first. It is still evicted when nothing else is left, so
        // a many-session working set cannot pin it forever (#185).
        auto consider = [&](bool include_system_boundary) {
            for (RadixNode* n : nodes) {
                for (std::size_t i = 0; i < n->checkpoints.size(); ++i) {
                    const auto& cp = n->checkpoints[i];
                    if (cp.is_branch_tip) continue;
                    if (!include_system_boundary &&
                        cp.data->kind == CheckpointKind::SystemBoundary) {
                        continue;
                    }
                    if (cp.last_access_seq < best_seq) {
                        best_seq = cp.last_access_seq;
                        best_node = n;
                        best_idx = i;
                    }
                }
            }
        };
        consider(/*include_system_boundary=*/false);
        if (!best_node) {
            consider(/*include_system_boundary=*/true);
        }
        if (!best_node) {
            return false;
        }

        StoredCheckpoint cp = std::move(best_node->checkpoints[best_idx]);
        best_node->checkpoints.erase(best_node->checkpoints.begin() + static_cast<std::ptrdiff_t>(best_idx));

        if (cfg.spill_callback) {
            PrefixSpillRecord rec = make_checkpoint_spill_record(best_node, cp);
            rec.is_branch_tip = false;
            cfg.spill_callback(rec);
        }

        stats.historical_checkpoints_ram_bytes -= cp.bytes;
        stats.active_historical_checkpoints -= 1;
        stats.historical_spills += 1;
        release_checkpoint_ledger(cp);
        update_total_ram();
        return true;
    }

    bool evict_one_lru_leaf() {
        std::vector<RadixNode*> nodes;
        collect_nodes(root.get(), nodes);

        RadixNode* victim = nullptr;
        std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
        for (RadixNode* n : nodes) {
            if (n == root.get() || !n->children.empty() || n->pin_count > 0) {
                continue;
            }
            if (n->last_access_seq < best_seq) {
                best_seq = n->last_access_seq;
                victim = n;
            }
        }
        if (!victim || !victim->parent) {
            return false;
        }

        bool has_tip = false;
        std::size_t tip_idx = 0;
        for (std::size_t i = 0; i < victim->checkpoints.size(); ++i) {
            if (victim->checkpoints[i].is_branch_tip) {
                has_tip = true;
                tip_idx = i;
                break;
            }
        }

        const bool should_spill = has_tip ||
                                  !victim->checkpoints.empty() ||
                                  (!has_opaque_state && victim->page_id != kInvalidKvPageId);
        if (cfg.spill_callback && should_spill) {
            // For hybrid models every checkpoint is independently resumable
            // state, and several can sit on one node (a SystemBoundary and the
            // TurnTip that follows it). Spill each one as its own segment,
            // truncated to the token it can actually resume from, so evicting
            // the node never silently drops an anchor and a later branched
            // turn does not fall back to an older Periodic checkpoint (#58).
            if (has_opaque_state && !victim->checkpoints.empty()) {
                for (const auto& cp : victim->checkpoints) {
                    PrefixSpillRecord rec;
                    rec.tokens = collect_path_tokens(victim, cp.data->token_pos);
                    rec.physical_page_ids = collect_path_pages(victim);
                    const std::uint32_t needed_pages =
                        (cp.data->token_pos + cfg.page_tokens - 1u) / cfg.page_tokens;
                    if (rec.physical_page_ids.size() > needed_pages) {
                        rec.physical_page_ids.resize(needed_pages);
                    }
                    rec.has_checkpoint = true;
                    rec.checkpoint = *cp.data;
                    rec.is_branch_tip = cp.is_branch_tip;
                    cfg.spill_callback(rec);
                }
            } else {
                PrefixSpillRecord rec;
                rec.tokens = collect_path_tokens(victim);
                rec.physical_page_ids = collect_path_pages(victim);
                if (has_tip) {
                    rec.has_checkpoint = true;
                    rec.checkpoint = *victim->checkpoints[tip_idx].data;
                    rec.is_branch_tip = true;
                } else if (!victim->checkpoints.empty()) {
                    rec.has_checkpoint = true;
                    rec.checkpoint = *victim->checkpoints.back().data;
                    rec.is_branch_tip = false;
                }
                cfg.spill_callback(rec);
            }
        }

        for (auto& cp : victim->checkpoints) {
            if (cp.is_branch_tip) {
                stats.tip_checkpoints_ram_bytes -= cp.bytes;
                stats.active_tip_checkpoints -= 1;
                stats.tip_spills += 1;
            } else {
                stats.historical_checkpoints_ram_bytes -= cp.bytes;
                stats.active_historical_checkpoints -= 1;
                stats.historical_spills += 1;
            }
            release_checkpoint_ledger(cp);
        }
        victim->checkpoints.clear();

        if (victim->page_id != kInvalidKvPageId) {
            const std::uint32_t before_pages = stats.active_physical_pages;
            release_page(victim->page_id);
            if (stats.active_physical_pages < before_pages) {
                stats.page_evictions += 1;
            }
            victim->page_id = kInvalidKvPageId;
        }

        RadixNode* parent = victim->parent;
        auto& siblings = parent->children;
        siblings.erase(
            std::remove_if(siblings.begin(), siblings.end(),
                           [victim](const std::unique_ptr<RadixNode>& p) { return p.get() == victim; }),
            siblings.end());
        update_total_ram();
        return true;
    }

    void enforce_historical_soft_cap() {
        const std::uint64_t soft_cap = static_cast<std::uint64_t>(
            static_cast<double>(cfg.max_ram_bytes) * cfg.historical_checkpoint_soft_cap_ratio);
        while (stats.historical_checkpoints_ram_bytes > soft_cap) {
            if (!evict_one_lru_historical_checkpoint()) {
                break;
            }
        }
    }

    void evict_if_needed(std::uint64_t needed_bytes, bool check_ledger = false) {
        enforce_historical_soft_cap();
        const auto needs_eviction = [&]() {
            if (stats.total_ram_bytes + needed_bytes > cfg.max_ram_bytes) {
                return true;
            }
            if (check_ledger && cfg.ledger != nullptr && needed_bytes > 0) {
                return cfg.ledger->available_bytes() < page_align(needed_bytes);
            }
            return false;
        };
        while (needs_eviction()) {
            if (stats.historical_checkpoints_ram_bytes > 0 && evict_one_lru_historical_checkpoint()) {
                continue;
            }
            if (!evict_one_lru_leaf()) {
                break;
            }
        }
    }

    void attach_checkpoint_to_node(RadixNode* node, PrefixCheckpointData cp_data) {
        const std::uint64_t bytes = cp_data.effective_bytes();
        const bool is_tip = (cp_data.kind == CheckpointKind::TurnTip);

        // Protect `node` and its ancestors from eviction while making room for `bytes`.
        ScopedNodePins guard(*this, "attach_checkpoint_to_node");
        for (RadixNode* cur = node; cur != nullptr && cur != root.get(); cur = cur->parent) {
            guard.pin(cur);
        }

        if (is_tip) {
            demote_prior_branch_tips(node, cp_data.branch_id);
        }

        evict_if_needed(bytes, /*check_ledger=*/true);

        for (auto it = node->checkpoints.begin(); it != node->checkpoints.end(); ++it) {
            if (it->data->token_pos == cp_data.token_pos) {
                if (it->is_branch_tip) {
                    stats.tip_checkpoints_ram_bytes -= it->bytes;
                    stats.active_tip_checkpoints -= 1;
                } else {
                    stats.historical_checkpoints_ram_bytes -= it->bytes;
                    stats.active_historical_checkpoints -= 1;
                }
                release_checkpoint_ledger(*it);
                node->checkpoints.erase(it);
                break;
            }
        }

        if (cfg.ledger != nullptr && bytes > 0 &&
            cfg.ledger->available_bytes() < page_align(bytes)) {
            return;
        }
        StoredCheckpoint stored;
        stored.data = std::make_shared<PrefixCheckpointData>(std::move(cp_data));
        stored.bytes = bytes;
        if (cfg.ledger != nullptr && bytes > 0) {
            stored.ledger_reserved_bytes =
                cfg.ledger->reserve(bytes, LedgerCategory::PrefixState);
        }
        stored.last_access_seq = ++access_seq;
        stored.is_branch_tip = is_tip;

        if (is_tip) {
            stats.tip_checkpoints_ram_bytes += bytes;
            stats.active_tip_checkpoints += 1;
        } else {
            stats.historical_checkpoints_ram_bytes += bytes;
            stats.active_historical_checkpoints += 1;
        }
        node->checkpoints.push_back(std::move(stored));
        update_total_ram();
        enforce_historical_soft_cap();
    }
};

PrefixCache::PrefixCache(PrefixCacheConfig cfg)
    : cfg_(cfg)
    , impl_(std::make_unique<Impl>(std::move(cfg))) {
    has_opaque_state_ = impl_->has_opaque_state;
    bytes_per_kv_page_ = impl_->bytes_per_kv_page;
}

PrefixCache::~PrefixCache() {
    if (impl_ && impl_->root) {
        impl_->release_all_checkpoint_ledgers(impl_->root.get());
    }
}

PrefixLookupResult PrefixCache::lookup(std::span<const std::int32_t> tokens) {
    PrefixLookupResult res;
    if (tokens.empty()) {
        return res;
    }

    RadixNode* cur = impl_->root.get();
    std::uint32_t pos = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());

    std::vector<std::uint32_t> full_pages;
    std::shared_ptr<const PrefixCheckpointData> best_cp;
    RadixNode* best_cp_node = impl_->root.get();
    RadixNode* last_matched_node = impl_->root.get();
    std::uint32_t last_match_len = 0;

    while (pos < total) {
        RadixNode* child = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->tokens.empty() && ch->tokens[0] == tokens[pos]) {
                child = ch.get();
                break;
            }
        }
        if (!child) {
            break;
        }

        std::uint32_t m = 0;
        const std::uint32_t limit = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(child->tokens.size()), total - pos);
        while (m < limit && child->tokens[m] == tokens[pos + m]) {
            ++m;
        }
        child->last_access_seq = ++impl_->access_seq;

        if (impl_->bytes_per_kv_page > 0 && child->page_id != kInvalidKvPageId) {
            const std::uint32_t lp = child->start_pos / impl_->cfg.page_tokens;
            if (lp >= full_pages.size()) {
                full_pages.resize(lp + 1, kInvalidKvPageId);
            }
            full_pages[lp] = child->page_id;
        }

        for (auto& cp : child->checkpoints) {
            if (cp.data->token_pos <= child->start_pos + m) {
                cp.last_access_seq = impl_->access_seq;
                if (!best_cp || cp.data->token_pos >= best_cp->token_pos) {
                    best_cp = cp.data;
                    best_cp_node = child;
                }
            }
        }

        pos += m;
        last_matched_node = child;
        last_match_len = m;
        if (m < child->tokens.size()) {
            break;
        }
        cur = child;
    }

    res.lcp_tokens = pos;
    if (impl_->has_opaque_state) {
        if (best_cp) {
            res.cache_n = best_cp->token_pos;
            res.checkpoint = best_cp;
            res.matched_node_id = best_cp_node->id;
        } else {
            res.cache_n = 0;
            res.matched_node_id = 0;
        }
    } else {
        res.cache_n = pos;
        res.matched_node_id = last_matched_node->id;
    }

    if (res.cache_n > 0 && impl_->bytes_per_kv_page > 0) {
        const std::uint32_t needed_pages =
            (res.cache_n + impl_->cfg.page_tokens - 1u) / impl_->cfg.page_tokens;
        if (full_pages.size() >= needed_pages) {
            res.page_table.assign(full_pages.begin(),
                                  full_pages.begin() + static_cast<std::ptrdiff_t>(needed_pages));
        } else {
            res.page_table = std::move(full_pages);
        }
    }

    const std::uint32_t tail_rem = res.cache_n % impl_->cfg.page_tokens;
    if (tail_rem != 0 && !res.page_table.empty()) {
        const std::uint32_t tail_pid = res.page_table.back();
        const bool is_leaf_end = (res.cache_n == pos) &&
                                 (last_match_len == last_matched_node->tokens.size()) &&
                                 last_matched_node->children.empty() &&
                                 (page_refcount(tail_pid) == 1);
        res.tail_needs_cow = !is_leaf_end;
    }

    return res;
}

PrefixAdmissionResult PrefixCache::check_admission(
    std::span<const std::int32_t> tokens,
    const PrefixLookupResult& match,
    std::uint32_t gen_headroom_tokens) const {
    PrefixAdmissionResult res;
    const std::uint32_t page_tokens = impl_->cfg.page_tokens;
    const std::uint64_t total_tokens =
        static_cast<std::uint64_t>(tokens.size()) + static_cast<std::uint64_t>(gen_headroom_tokens);
    res.requested_tokens = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total_tokens, std::numeric_limits<std::uint32_t>::max()));
    res.snapshot = impl_->compute_pool_snapshot();

    if (impl_->bytes_per_kv_page == 0 || page_tokens == 0 || total_tokens == 0) {
        res.admitted = true;
        return res;
    }

    const std::uint32_t total_pages_needed = static_cast<std::uint32_t>(
        (total_tokens + page_tokens - 1u) / page_tokens);
    const std::uint32_t first_new_page =
        (match.cache_n + page_tokens - 1u) / page_tokens;
    const bool needs_cow_page =
        ((match.cache_n % page_tokens) != 0u) &&
        match.tail_needs_cow &&
        !match.page_table.empty();
    const std::uint32_t new_pages =
        (total_pages_needed > first_new_page ? (total_pages_needed - first_new_page) : 0u) +
        (needs_cow_page ? 1u : 0u);
    res.reusable_pages = first_new_page > (needs_cow_page ? 1u : 0u)
                             ? (first_new_page - (needs_cow_page ? 1u : 0u))
                             : 0u;
    res.needed_pages = new_pages;

    if (impl_->cfg.max_physical_pages > 0) {
        const std::uint64_t recoverable =
            static_cast<std::uint64_t>(res.snapshot.free_pages) +
            static_cast<std::uint64_t>(res.snapshot.evictable_pages);
        if (static_cast<std::uint64_t>(new_pages) > recoverable) {
            res.admitted = false;
        }
    }
    return res;
}

PrefixPoolSnapshot PrefixCache::pool_snapshot() const {
    return impl_->compute_pool_snapshot();
}

std::uint32_t PrefixCache::pinned_page_count() const {
    return impl_->compute_pool_snapshot().pinned_pages;
}

void PrefixCache::log_pool_exhausted(std::uint32_t requested_tokens,
                                     std::uint32_t needed_pages,
                                     const PrefixPoolSnapshot& snap) const {
    impl_->log_exhausted(requested_tokens, needed_pages, snap);
}

PrefixCache::BranchWritePlan PrefixCache::begin_branch_write(
    std::span<const std::int32_t> tokens, const PrefixLookupResult& match) {
    // Pre-pin admission check: reject upfront with zero partial pins if the
    // request cannot fit even after evicting all unpinned LRU leaves.
    const auto admission = check_admission(tokens, match, /*gen_headroom_tokens=*/0);
    if (!admission.admitted) {
        impl_->log_exhausted(admission.requested_tokens, admission.needed_pages,
                             admission.snapshot);
        throw std::runtime_error(
            "PrefixCache: physical page pool exhausted (request exceeds recoverable pool capacity)");
    }

    BranchWritePlan plan;
    plan.start_pos = match.cache_n;

    ActivePin pin;
    struct ActivePinRollback {
        Impl* self = nullptr;
        ActivePin* pin = nullptr;
        bool armed = true;
        ~ActivePinRollback() noexcept {
            if (armed && self && pin) {
                self->rollback_active_pin(*pin);
            }
        }
    } rollback{impl_.get(), &pin, true};

    if (match.matched_node_id != 0) {
        if (RadixNode* matched = impl_->find_node_by_id(impl_->root.get(), match.matched_node_id)) {
            impl_->pin_path(matched, pin);
        }
    }

    const std::uint32_t pt_size = tokens.empty()
        ? 0u
        : (static_cast<std::uint32_t>(tokens.size()) + impl_->cfg.page_tokens - 1u) / impl_->cfg.page_tokens;

    if (impl_->bytes_per_kv_page > 0 && pt_size > 0) {
        plan.page_table.resize(pt_size, kInvalidKvPageId);
        const std::uint32_t copy_pages = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(match.page_table.size()), pt_size);
        for (std::uint32_t i = 0; i < copy_pages; ++i) {
            plan.page_table[i] = match.page_table[i];
        }

        const std::uint32_t tail_rem = match.cache_n % impl_->cfg.page_tokens;
        if (tail_rem != 0 && match.tail_needs_cow && !match.page_table.empty()) {
            const std::uint32_t tail_idx = match.cache_n / impl_->cfg.page_tokens;
            const std::uint32_t src_pid = match.page_table[tail_idx];
            const std::uint32_t dst_pid =
                impl_->allocate_page(admission.requested_tokens, admission.needed_pages);
            pin.allocated_pages.push_back(dst_pid);
            if (impl_->cfg.cow_page_copy) {
                impl_->cfg.cow_page_copy(src_pid, dst_pid, tail_rem);
            }
            impl_->stats.cow_copies += 1;
            plan.page_table[tail_idx] = dst_pid;
        }

        const std::uint32_t first_new_page =
            (match.cache_n + impl_->cfg.page_tokens - 1u) / impl_->cfg.page_tokens;
        for (std::uint32_t p = first_new_page; p < pt_size; ++p) {
            const std::uint32_t pid =
                impl_->allocate_page(admission.requested_tokens, admission.needed_pages);
            pin.allocated_pages.push_back(pid);
            plan.page_table[p] = pid;
        }
        if (first_new_page < pt_size) {
            std::sort(plan.page_table.begin() + static_cast<std::ptrdiff_t>(first_new_page),
                      plan.page_table.end());
        }
    }

    plan.pin_handle = impl_->next_pin_handle++;
    impl_->active_pins.emplace(plan.pin_handle, std::move(pin));
    rollback.armed = false;
    return plan;
}

std::uint32_t PrefixCache::allocate_decode_page(std::uint64_t pin_handle,
                                                  BranchWritePlan& plan) {
    auto it = impl_->active_pins.find(pin_handle);
    if (it == impl_->active_pins.end()) {
        throw std::invalid_argument("PrefixCache::allocate_decode_page: unknown pin_handle");
    }
    if (impl_->bytes_per_kv_page == 0) {
        return kInvalidKvPageId;
    }
    const std::uint32_t req_tokens =
        static_cast<std::uint32_t>((plan.page_table.size() + 1u) * impl_->cfg.page_tokens);
    const std::uint32_t pid = impl_->allocate_page(req_tokens, 1u);
    it->second.allocated_pages.push_back(pid);
    plan.page_table.push_back(pid);
    return pid;
}

void PrefixCache::expand_physical_pages(std::uint32_t new_max_physical_pages,
                                          std::uint64_t new_max_ram_bytes) {
    if (new_max_physical_pages > impl_->cfg.max_physical_pages) {
        impl_->cfg.max_physical_pages = new_max_physical_pages;
        cfg_.max_physical_pages = new_max_physical_pages;
    }
    if (new_max_ram_bytes > impl_->cfg.max_ram_bytes) {
        impl_->cfg.max_ram_bytes = new_max_ram_bytes;
        cfg_.max_ram_bytes = new_max_ram_bytes;
    }
}

void PrefixCache::commit_branch_write(std::uint64_t pin_handle,
                                      std::span<const std::int32_t> tokens,
                                      const BranchWritePlan& plan,
                                      std::uint64_t branch_id,
                                      std::vector<PrefixCheckpointData> checkpoints) {
    std::sort(checkpoints.begin(), checkpoints.end(),
              [](const PrefixCheckpointData& a, const PrefixCheckpointData& b) {
                  return a.token_pos < b.token_pos;
              });

    RadixNode* cur = impl_->root.get();
    std::uint32_t pos = 0;
    const std::uint32_t total = static_cast<std::uint32_t>(tokens.size());
    std::vector<RadixNode*> path_nodes;

    while (pos < total) {
        RadixNode* child = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->tokens.empty() && ch->tokens[0] == tokens[pos]) {
                child = ch.get();
                break;
            }
        }

        if (child) {
            std::uint32_t m = 0;
            const std::uint32_t limit = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(child->tokens.size()), total - pos);
            while (m < limit && child->tokens[m] == tokens[pos + m]) {
                ++m;
            }
            if (m < child->tokens.size()) {
                impl_->split_node(child, m);
            }
            child->last_access_seq = ++impl_->access_seq;
            path_nodes.push_back(child);
            pos += m;
            cur = child;
            continue;
        }

        const std::uint32_t lp = pos / impl_->cfg.page_tokens;
        const std::uint32_t page_end = (lp + 1u) * impl_->cfg.page_tokens;
        const std::uint32_t chunk_end = std::min(total, page_end);
        const std::uint32_t chunk_len = chunk_end - pos;

        auto node = std::make_unique<RadixNode>();
        node->id = impl_->next_node_id++;
        node->parent = cur;
        node->start_pos = pos;
        node->tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                            tokens.begin() + static_cast<std::ptrdiff_t>(chunk_end));
        node->last_access_seq = ++impl_->access_seq;

        if (impl_->bytes_per_kv_page > 0 && lp < plan.page_table.size()) {
            node->page_id = plan.page_table[lp];
            impl_->retain_page(node->page_id);
        }

        RadixNode* node_ptr = node.get();
        cur->children.push_back(std::move(node));
        path_nodes.push_back(node_ptr);
        pos += chunk_len;
        cur = node_ptr;
    }

    struct HandleUnpinGuard {
        Impl* self = nullptr;
        std::uint64_t handle = 0;
        ~HandleUnpinGuard() noexcept {
            if (self) self->unpin_handle(handle);
        }
    } handle_guard{impl_.get(), pin_handle};

    Impl::ScopedNodePins path_guard(*impl_, "commit_branch_write");
    for (RadixNode* n : path_nodes) {
        path_guard.pin(n);
    }

    for (auto& cp : checkpoints) {
        if (cp.branch_id == 0) {
            cp.branch_id = branch_id;
        }
        if (cp.token_pos == 0) {
            impl_->attach_checkpoint_to_node(impl_->root.get(), std::move(cp));
            continue;
        }
        for (RadixNode* n : path_nodes) {
            if (cp.token_pos > n->start_pos && cp.token_pos <= n->end_pos()) {
                impl_->attach_checkpoint_to_node(n, std::move(cp));
                break;
            }
        }
    }
}

void PrefixCache::abort_branch_write(std::uint64_t pin_handle,
                                     std::span<const std::int32_t> completed_tokens,
                                     const BranchWritePlan& plan,
                                     std::uint64_t branch_id,
                                     std::optional<PrefixCheckpointData> abort_checkpoint) {
    std::vector<PrefixCheckpointData> cps;
    const std::uint32_t new_tokens = completed_tokens.size() > plan.start_pos
        ? static_cast<std::uint32_t>(completed_tokens.size()) - plan.start_pos
        : 0u;
    if (abort_checkpoint.has_value() && new_tokens >= impl_->cfg.abort_checkpoint_min_new_tokens) {
        abort_checkpoint->kind = CheckpointKind::AbortBoundary;
        abort_checkpoint->token_pos = static_cast<std::uint32_t>(completed_tokens.size());
        abort_checkpoint->branch_id = branch_id;
        cps.push_back(std::move(*abort_checkpoint));
    }
    if (completed_tokens.size() > plan.start_pos) {
        commit_branch_write(pin_handle, completed_tokens, plan, branch_id, std::move(cps));
    } else {
        impl_->unpin_handle(pin_handle);
    }
}

void PrefixCache::add_checkpoint(std::span<const std::int32_t> tokens,
                                 PrefixCheckpointData checkpoint) {
    RadixNode* cur = impl_->root.get();
    std::uint32_t pos = 0;
    const std::uint32_t target = std::min<std::uint32_t>(
        checkpoint.token_pos, static_cast<std::uint32_t>(tokens.size()));
    while (pos < target) {
        RadixNode* child = nullptr;
        for (const auto& ch : cur->children) {
            if (!ch->tokens.empty() && ch->tokens[0] == tokens[pos]) {
                child = ch.get();
                break;
            }
        }
        if (!child) break;
        const std::uint32_t rem = target - pos;
        if (rem <= child->tokens.size()) {
            impl_->attach_checkpoint_to_node(child, std::move(checkpoint));
            return;
        }
        pos += static_cast<std::uint32_t>(child->tokens.size());
        cur = child;
    }
}

std::uint32_t PrefixCache::page_refcount(std::uint32_t phys_page_id) const {
    if (phys_page_id == kInvalidKvPageId || phys_page_id >= impl_->page_ref_counts.size()) {
        return 0;
    }
    return impl_->page_ref_counts[phys_page_id];
}

PrefixCacheStats PrefixCache::stats() const {
    return impl_->stats;
}

std::vector<PrefixSpillRecord> PrefixCache::snapshot_flushable_prefixes(
    std::uint32_t min_tokens) const {
    std::vector<PrefixSpillRecord> out;
    std::vector<RadixNode*> nodes;
    impl_->collect_nodes(impl_->root.get(), nodes);

    if (impl_->has_opaque_state) {
        // Track nodes covered by an eligible checkpoint on themselves or a
        // descendant so historical trunk checkpoints (SystemBoundary, Periodic,
        // demoted TurnTips) are not duplicated alongside the active branch tip.
        std::unordered_set<const RadixNode*> covered;
        for (const RadixNode* n : nodes) {
            for (const auto& cp : n->checkpoints) {
                if (!cp.is_branch_tip || cp.data->token_pos < min_tokens) {
                    continue;
                }
                PrefixSpillRecord rec = impl_->make_checkpoint_spill_record(n, cp);
                if (rec.tokens.size() < min_tokens) {
                    continue;
                }
                out.push_back(std::move(rec));
                for (const RadixNode* cur = n; cur != nullptr; cur = cur->parent) {
                    covered.insert(cur);
                }
            }
        }
        // Fallback for branches without an active TurnTip (e.g. AbortBoundary
        // or SystemBoundary-only): emit the deepest eligible checkpoint per
        // leaf branch not already covered by an active branch tip.
        std::vector<const RadixNode*> ordered(nodes.begin(), nodes.end());
        std::sort(ordered.begin(), ordered.end(),
                  [](const RadixNode* a, const RadixNode* b) {
                      return a->end_pos() > b->end_pos();
                  });
        for (const RadixNode* n : ordered) {
            if (covered.count(n) != 0) {
                continue;
            }
            const StoredCheckpoint* best = nullptr;
            for (const auto& cp : n->checkpoints) {
                if (cp.data->token_pos < min_tokens) {
                    continue;
                }
                if (best == nullptr || cp.data->token_pos > best->data->token_pos) {
                    best = &cp;
                }
            }
            if (best == nullptr) {
                continue;
            }
            PrefixSpillRecord rec = impl_->make_checkpoint_spill_record(n, *best);
            if (rec.tokens.size() >= min_tokens) {
                out.push_back(std::move(rec));
                for (const RadixNode* cur = n; cur != nullptr; cur = cur->parent) {
                    covered.insert(cur);
                }
            }
        }
    } else {
        for (const RadixNode* n : nodes) {
            if (n == impl_->root.get() || !n->children.empty()) {
                continue;
            }
            if (n->end_pos() < min_tokens) {
                continue;
            }
            PrefixSpillRecord rec;
            rec.tokens = impl_->collect_path_tokens(n);
            if (rec.tokens.size() < min_tokens) {
                continue;
            }
            rec.physical_page_ids = impl_->collect_path_pages(n);
            rec.has_checkpoint = false;
            rec.is_branch_tip = true;
            out.push_back(std::move(rec));
        }
    }
    return out;
}

void PrefixCache::clear() {
    impl_->reset_tree();
}

} // namespace m1infer::core
