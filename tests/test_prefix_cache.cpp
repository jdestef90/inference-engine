#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/warm_turn.hpp>
#include <m1infer/weights/xxhash64.hpp>

#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace m1infer::core;

std::vector<std::int32_t> make_tokens(std::uint32_t count, std::int32_t base = 1000) {
    std::vector<std::int32_t> t(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        t[i] = base + static_cast<std::int32_t>(i);
    }
    return t;
}

PrefixCacheConfig make_pure_kv_config(std::uint64_t max_ram_bytes = 64ULL << 20) {
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = max_ram_bytes;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    return cfg;
}

} // namespace

TEST_CASE("Slice 1: Radix-tree LCP lookup, CoW branching, and exact tail-page trimming") {
    struct CowCopyEvent {
        std::uint32_t src;
        std::uint32_t dst;
        std::uint32_t valid_tokens;
    };
    std::vector<CowCopyEvent> cow_events;

    PrefixCacheConfig cfg = make_pure_kv_config();
    cfg.cow_page_copy = [&](std::uint32_t src, std::uint32_t dst, std::uint32_t valid_tokens) {
        cow_events.push_back({src, dst, valid_tokens});
    };

    PrefixCache cache(std::move(cfg));

    // Turn 1: 300 tokens -> 1 full 256-token page (P0) + 44-token partial tail page (P1).
    auto turn1 = make_tokens(300, 100);
    auto m1 = cache.lookup(turn1);
    CHECK(m1.lcp_tokens == 0);
    CHECK(m1.cache_n == 0);
    CHECK(m1.page_table.empty());

    auto p1 = cache.begin_branch_write(turn1, m1);
    CHECK(p1.start_pos == 0);
    REQUIRE(p1.page_table.size() == 2);
    const std::uint32_t page0 = p1.page_table[0];
    const std::uint32_t page1 = p1.page_table[1];
    CHECK(page0 != page1);
    cache.commit_branch_write(p1.pin_handle, turn1, p1, /*branch_id=*/1);

    // Exact match returns all 300 tokens.
    auto m_exact = cache.lookup(turn1);
    CHECK(m_exact.lcp_tokens == 300);
    CHECK(m_exact.cache_n == 300);
    REQUIRE(m_exact.page_table.size() == 2);
    CHECK(m_exact.page_table[0] == page0);
    CHECK(m_exact.page_table[1] == page1);

    // Turn 2: diverges at token 280 (24 tokens into page1).
    // Must reuse page0 (zero-copy) and CoW-copy only 24 valid tokens from page1 -> page2.
    auto turn2 = make_tokens(280, 100);
    for (int i = 0; i < 40; ++i) {
        turn2.push_back(9000 + i);
    }
    auto m2 = cache.lookup(turn2);
    CHECK(m2.lcp_tokens == 280);
    CHECK(m2.cache_n == 280);
    CHECK(m2.tail_needs_cow);
    REQUIRE(m2.page_table.size() == 2);
    CHECK(m2.page_table[0] == page0);

    auto p2 = cache.begin_branch_write(turn2, m2);
    CHECK(p2.start_pos == 280);
    REQUIRE(p2.page_table.size() == 2);
    CHECK(p2.page_table[0] == page0); // Shared!
    CHECK(p2.page_table[1] != page1); // CoW copy!
    REQUIRE(cow_events.size() == 1);
    CHECK(cow_events[0].src == page1);
    CHECK(cow_events[0].dst == p2.page_table[1]);
    CHECK(cow_events[0].valid_tokens == 24);
    cache.commit_branch_write(p2.pin_handle, turn2, p2, /*branch_id=*/2);

    // Both Turn 1 (300 tokens) and Turn 2 (320 tokens) remain intact and distinct.
    auto m1_after = cache.lookup(turn1);
    CHECK(m1_after.lcp_tokens == 300);
    CHECK(m1_after.page_table[0] == page0);
    CHECK(m1_after.page_table[1] == page1);

    auto m2_after = cache.lookup(turn2);
    CHECK(m2_after.lcp_tokens == 320);
    CHECK(m2_after.page_table[0] == page0);
    CHECK(m2_after.page_table[1] == p2.page_table[1]);
    CHECK(cache.page_refcount(page0) >= 1);
    CHECK(cache.stats().cow_copies == 1);
}

TEST_CASE("Slice 2: Hybrid checkpoint snapping, <= 40% historical soft cap, and active-context-first eviction") {
    constexpr std::uint64_t kMb = 1024ULL * 1024ULL;
    // Total RAM cap = 100 MiB -> 40% historical soft cap = 40 MiB.
    // Each KV page = 1 MiB (256 tokens). Each checkpoint = 15 MiB.
    std::vector<PrefixSpillRecord> spills;

    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 100 * kMb;
    cfg.historical_checkpoint_soft_cap_ratio = 0.40;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 1 * kMb, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 15 * kMb});
    cfg.spill_callback = [&](const PrefixSpillRecord& rec) {
        spills.push_back(rec);
    };

    PrefixCache cache(std::move(cfg));

    // Commit a 16,384-token (64 pages = 64 MiB) branch with:
    // - SystemBoundary at 1,024 (15 MiB)
    // - Periodic checkpoints at 4,096, 8,192, 12,288 (3 * 15 MiB = 45 MiB -> exceeds 40 MiB soft cap!)
    // - TurnTip at 16,384 (15 MiB, active branch tip)
    auto tokens = make_tokens(16384, 5000);
    auto m = cache.lookup(tokens);
    auto plan = cache.begin_branch_write(tokens, m);

    std::vector<PrefixCheckpointData> cps;
    for (std::uint32_t pos : {1024u, 4096u, 8192u, 12288u}) {
        PrefixCheckpointData cp;
        cp.kind = (pos == 1024u) ? CheckpointKind::SystemBoundary : CheckpointKind::Periodic;
        cp.token_pos = pos;
        cp.branch_id = 1;
        cp.accounted_bytes = 15 * kMb;
        cps.push_back(std::move(cp));
    }
    {
        PrefixCheckpointData tip;
        tip.kind = CheckpointKind::TurnTip;
        tip.token_pos = 16384;
        tip.branch_id = 1;
        tip.accounted_bytes = 15 * kMb;
        cps.push_back(std::move(tip));
    }

    cache.commit_branch_write(plan.pin_handle, tokens, plan, /*branch_id=*/1, std::move(cps));

    const auto st = cache.stats();
    // 64 MiB KV pages + 15 MiB TurnTip = 79 MiB, leaving <= 21 MiB for historical checkpoints!
    // Historical checkpoints must have spilled down to <= 15 MiB (and <= 40 MiB soft cap)
    // WITHOUT evicting any of the 64 active KV pages or the TurnTip!
    CHECK(st.active_physical_pages == 64);
    CHECK(st.active_tip_checkpoints == 1);
    CHECK(st.historical_checkpoints_ram_bytes <= 40 * kMb);
    CHECK(st.total_ram_bytes <= 100 * kMb);
    CHECK(st.historical_spills >= 3);
    CHECK(st.tip_spills == 0);
    CHECK(st.page_evictions == 0);

    // Hybrid lookup on a divergent branch at token 14,000 must snap back to a surviving
    // checkpoint <= 14,000 (or 0 if all historicals <= 14,000 were spilled to make room for active KV!).
    auto branch = make_tokens(14000, 5000);
    branch.push_back(999999);
    auto mb = cache.lookup(branch);
    CHECK(mb.lcp_tokens == 14000);
    CHECK(mb.cache_n <= 12288);
    if (mb.cache_n > 0) {
        REQUIRE(mb.checkpoint != nullptr);
        CHECK(mb.checkpoint->token_pos == mb.cache_n);
    }

    // Now grow active context to 85 pages (85 MiB + 15 MiB TurnTip = 100 MiB) ->
    // historical checkpoints must drop to 0 before any active KV page is evicted!
    auto long_tokens = make_tokens(21760, 5000); // 85 pages
    auto ml = cache.lookup(long_tokens);
    auto pl = cache.begin_branch_write(long_tokens, ml);
    PrefixCheckpointData tip2;
    tip2.kind = CheckpointKind::TurnTip;
    tip2.token_pos = 21760;
    tip2.branch_id = 1;
    tip2.accounted_bytes = 15 * kMb;
    cache.commit_branch_write(pl.pin_handle, long_tokens, pl, /*branch_id=*/1, {tip2});

    const auto st2 = cache.stats();
    CHECK(st2.active_historical_checkpoints == 0);
    CHECK(st2.historical_checkpoints_ram_bytes == 0);
    CHECK(st2.total_ram_bytes <= 100 * kMb);
}

TEST_CASE("Hybrid leaf eviction spills every checkpoint it holds (#58)") {
    constexpr std::uint64_t kMb = 1024ULL * 1024ULL;
    std::vector<PrefixSpillRecord> spills;

    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 30 * kMb;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 1 * kMb, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 15 * kMb});
    cfg.spill_callback = [&](const PrefixSpillRecord& rec) { spills.push_back(rec); };

    PrefixCache cache(std::move(cfg));

    // One branch carries both a SystemBoundary at 512 and a TurnTip at 1,024
    // on the same radix node. Evicting the node must preserve both states: the
    // SystemBoundary is the anchor every later branched turn resumes from.
    auto tokens = make_tokens(1024, 5000);
    auto plan = cache.begin_branch_write(tokens, cache.lookup(tokens));
    std::vector<PrefixCheckpointData> cps;
    for (auto [kind, pos] : {std::pair{CheckpointKind::SystemBoundary, 512u},
                            std::pair{CheckpointKind::TurnTip, 1024u}}) {
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = pos;
        cp.branch_id = 1;
        cp.accounted_bytes = 15 * kMb;
        cps.push_back(std::move(cp));
    }
    cache.commit_branch_write(plan.pin_handle, tokens, plan, 1, std::move(cps));

    // A second branch forces the first leaf out of RAM.
    auto other = make_tokens(1024, 9000);
    auto plan2 = cache.begin_branch_write(other, cache.lookup(other));
    PrefixCheckpointData tip2;
    tip2.kind = CheckpointKind::TurnTip;
    tip2.token_pos = 1024;
    tip2.branch_id = 2;
    tip2.accounted_bytes = 15 * kMb;
    cache.commit_branch_write(plan2.pin_handle, other, plan2, 2, {tip2});

    REQUIRE(!spills.empty());
    bool saw_system = false;
    bool saw_turn_tip = false;
    for (const auto& rec : spills) {
        if (!rec.has_checkpoint) continue;
        // Every spilled segment is exactly resumable: never longer than the
        // checkpoint it carries.
        CHECK(rec.tokens.size() == rec.checkpoint.token_pos);
        CHECK(rec.physical_page_ids.size() ==
              (rec.checkpoint.token_pos + 256u - 1u) / 256u);
        if (rec.checkpoint.kind == CheckpointKind::SystemBoundary &&
            rec.checkpoint.token_pos == 512) {
            saw_system = true;
        }
        if (rec.checkpoint.kind == CheckpointKind::TurnTip &&
            rec.checkpoint.token_pos == 1024) {
            saw_turn_tip = true;
        }
    }
    CHECK(saw_system);
    CHECK(saw_turn_tip);
}

TEST_CASE("SystemBoundary checkpoint is spilled last among historical anchors (#185)") {
    constexpr std::uint64_t kMb = 1024ULL * 1024ULL;
    std::vector<PrefixSpillRecord> spills;

    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 70 * kMb;
    cfg.historical_checkpoint_soft_cap_ratio = 0.50; // 35 MiB
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 1 * kMb, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 15 * kMb});
    cfg.spill_callback = [&](const PrefixSpillRecord& rec) { spills.push_back(rec); };

    PrefixCache cache(std::move(cfg));

    auto tokens = make_tokens(1024, 5000);
    auto plan = cache.begin_branch_write(tokens, cache.lookup(tokens));
    std::vector<PrefixCheckpointData> cps;
    auto add = [&](CheckpointKind kind, std::uint32_t pos) {
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = pos;
        cp.branch_id = 1;
        cp.accounted_bytes = 15 * kMb;
        cps.push_back(std::move(cp));
    };
    add(CheckpointKind::SystemBoundary, 512);
    add(CheckpointKind::Periodic, 640);
    add(CheckpointKind::Periodic, 768);
    add(CheckpointKind::Periodic, 896);
    add(CheckpointKind::TurnTip, 1024);
    cache.commit_branch_write(plan.pin_handle, tokens, plan, 1, std::move(cps));

    // 4 MiB KV + 15 MiB tip + 60 MiB historical > the 50 MiB soft cap. A
    // Periodic is spilled; the SystemBoundary anchor every later branched turn
    // resumes from stays resident.
    auto count = [&](CheckpointKind kind) {
        int n = 0;
        for (const auto& rec : spills) {
            if (rec.has_checkpoint && rec.checkpoint.kind == kind) ++n;
        }
        return n;
    };
    CHECK(count(CheckpointKind::SystemBoundary) == 0);
    CHECK(count(CheckpointKind::Periodic) >= 1);

    // Real pressure with no other historical left still evicts the anchor.
    auto big = make_tokens(8192, 9000); // 32 pages
    auto pb = cache.begin_branch_write(big, cache.lookup(big));
    PrefixCheckpointData tip_b;
    tip_b.kind = CheckpointKind::TurnTip;
    tip_b.token_pos = 8192;
    tip_b.branch_id = 2;
    tip_b.accounted_bytes = 15 * kMb;
    cache.commit_branch_write(pb.pin_handle, big, pb, 2, {tip_b});
    CHECK(count(CheckpointKind::SystemBoundary) >= 1);
}

TEST_CASE("Slice 2b: Abort-boundary checkpoint threshold (>= 1,024 new tokens)") {
    constexpr std::uint64_t kMb = 1024ULL * 1024ULL;
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 64 * kMb;
    cfg.abort_checkpoint_min_new_tokens = 1024;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 1 * kMb});

    PrefixCache cache(std::move(cfg));

    // Abort with only 512 new tokens -> NO abort checkpoint saved.
    auto t_short = make_tokens(512, 10);
    auto m1 = cache.lookup(t_short);
    auto p1 = cache.begin_branch_write(t_short, m1);
    PrefixCheckpointData cp_short;
    cp_short.accounted_bytes = 1 * kMb;
    cache.abort_branch_write(p1.pin_handle, t_short, p1, /*branch_id=*/1, cp_short);
    CHECK(cache.lookup(t_short).cache_n == 0);

    // Abort with 1,024 new tokens -> AbortBoundary checkpoint IS saved and reusable.
    auto t_ok = make_tokens(1024, 2000);
    auto m2 = cache.lookup(t_ok);
    auto p2 = cache.begin_branch_write(t_ok, m2);
    PrefixCheckpointData cp_ok;
    cp_ok.accounted_bytes = 1 * kMb;
    cache.abort_branch_write(p2.pin_handle, t_ok, p2, /*branch_id=*/2, cp_ok);
    auto m2_after = cache.lookup(t_ok);
    CHECK(m2_after.cache_n == 1024);
    REQUIRE(m2_after.checkpoint != nullptr);
    CHECK(m2_after.checkpoint->kind == CheckpointKind::AbortBoundary);

    // ADR-0011: Abort at a 4,096-token Expert-Streamed chunk boundary preserves
    // the AbortBoundary checkpoint cleanly for warm retry.
    auto t_4k = make_tokens(4096, 3000);
    auto m3 = cache.lookup(t_4k);
    auto p3 = cache.begin_branch_write(t_4k, m3);
    PrefixCheckpointData cp_4k;
    cp_4k.accounted_bytes = 1 * kMb;
    cache.abort_branch_write(p3.pin_handle, t_4k, p3, /*branch_id=*/3, cp_4k);
    auto m3_after = cache.lookup(t_4k);
    CHECK(m3_after.cache_n == 4096);
    REQUIRE(m3_after.checkpoint != nullptr);
    CHECK(m3_after.checkpoint->kind == CheckpointKind::AbortBoundary);
}

TEST_CASE("Slice 3: Branch-aware refcounted LRU and 3-session interleaved simulation (~64K + 2x ~16-32K + ~2K)") {
    // Simulate 3 concurrent sessions + 1 stray turn exceeding RAM cap:
    //   Main session: ~64K tokens (250 pages)
    //   Subagent A:   ~24K tokens (94 pages), sharing 4K system prefix with Main
    //   Subagent B:   ~20K tokens (78 pages), sharing 4K system prefix with Main
    //   Stray turn:   ~2K  tokens (8 pages), unshared
    // Total unique pages ~ 250 + 78 + 62 + 8 = 398 pages.
    // Set RAM cap so ~280 pages + 2 tip checkpoints fit in RAM, forcing synchronous spill
    // of evicted branch KV pages and tip checkpoints!
    constexpr std::uint64_t kPageBytes = 1024; // 1 KiB synthetic page
    constexpr std::uint64_t kTipBytes = 16 * 1024; // 16 KiB synthetic tip checkpoint
    constexpr std::uint64_t kMaxRam = 280 * kPageBytes + 2 * kTipBytes;

    struct SpilledTip {
        std::vector<std::int32_t> tokens;
        PrefixCheckpointData checkpoint;
    };
    std::vector<SpilledTip> spilled_tips;

    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = kMaxRam;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, kPageBytes, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, kTipBytes});
    cfg.spill_callback = [&](const PrefixSpillRecord& rec) {
        if (rec.is_branch_tip && rec.has_checkpoint) {
            spilled_tips.push_back({rec.tokens, rec.checkpoint});
        }
    };

    PrefixCache cache(std::move(cfg));

    const auto sys_prefix = make_tokens(4096, 100);
    auto make_session = [&](std::uint32_t total_len, std::int32_t salt) {
        auto t = sys_prefix;
        auto extra = make_tokens(total_len - 4096, salt);
        t.insert(t.end(), extra.begin(), extra.end());
        return t;
    };

    const auto main_tokens = make_session(64000, 100000);
    const auto sub_a_tokens = make_session(24576, 200000);
    const auto sub_b_tokens = make_session(20480, 300000);
    const auto stray_tokens = make_tokens(2048, 400000);

    auto run_turn = [&](std::span<const std::int32_t> tokens, std::uint64_t branch_id) {
        auto m = cache.lookup(tokens);
        auto p = cache.begin_branch_write(tokens, m);
        PrefixCheckpointData tip;
        tip.kind = CheckpointKind::TurnTip;
        tip.token_pos = static_cast<std::uint32_t>(tokens.size());
        tip.branch_id = branch_id;
        tip.accounted_bytes = kTipBytes;
        tip.layer_blobs = {{static_cast<std::uint8_t>(branch_id)}};
        cache.commit_branch_write(p.pin_handle, tokens, p, branch_id, {std::move(tip)});
    };

    run_turn(main_tokens, 1);
    run_turn(sub_a_tokens, 2);
    run_turn(sub_b_tokens, 3);
    run_turn(stray_tokens, 4);

    const auto st = cache.stats();
    CHECK(st.total_ram_bytes <= kMaxRam);
    CHECK(st.tip_spills > 0);
    CHECK(st.page_evictions > 0);

    // Verify all 3 active branch tips (1, 2, 3) are recoverable: either still
    // resident in RAM OR present in `spilled_tips` with exact token_pos and payload!
    auto is_recoverable = [&](std::span<const std::int32_t> tokens, std::uint64_t branch_id) -> bool {
        auto m = cache.lookup(tokens);
        if (m.cache_n == tokens.size() && m.checkpoint && m.checkpoint->branch_id == branch_id) {
            return true;
        }
        for (const auto& s : spilled_tips) {
            if (s.checkpoint.branch_id == branch_id &&
                s.checkpoint.token_pos == tokens.size() &&
                s.tokens.size() == tokens.size() &&
                std::equal(s.tokens.begin(), s.tokens.end(), tokens.begin())) {
                return true;
            }
        }
        return false;
    };

    CHECK(is_recoverable(main_tokens, 1));
    CHECK(is_recoverable(sub_a_tokens, 2));
    CHECK(is_recoverable(sub_b_tokens, 3));

    // Shared 4K system trunk should still be in RAM (branch-aware LRU evicts
    // unshared leaves / older side branches before shared trunks).
    CHECK(cache.lookup(sys_prefix).lcp_tokens == 4096);
}

TEST_CASE("Slice 1 (Ticket 22): Streaming XxHash64 parity and PrefixCache max_physical_pages + snapshot_flushable_prefixes") {
    // 1. Streaming XxHash64 matches one-shot xxhash64 across sizes and split points.
    std::vector<std::uint8_t> data(1000);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<std::uint8_t>((i * 37 + 13) & 0xFFu);
    }
    for (std::size_t len : {std::size_t{0}, std::size_t{1}, std::size_t{4}, std::size_t{31},
                            std::size_t{32}, std::size_t{33}, std::size_t{1000}}) {
        const std::uint64_t expected = m1infer::weights::xxhash64(data.data(), len, 0x123456789ABCDEF0ULL);
        for (std::size_t step : {std::size_t{1}, std::size_t{7}, std::size_t{32}, std::size_t{64}}) {
            m1infer::weights::XxHash64 h(0x123456789ABCDEF0ULL);
            for (std::size_t off = 0; off < len; off += step) {
                h.update(data.data() + off, std::min(step, len - off));
            }
            CHECK(h.digest() == expected);
        }
    }

    // 2. max_physical_pages enforces pool capacity via LRU leaf eviction.
    std::vector<PrefixSpillRecord> spills;
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_physical_pages = 4;
    cfg.max_ram_bytes = 64ULL << 20;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 1024});
    cfg.spill_callback = [&](const PrefixSpillRecord& rec) {
        spills.push_back(rec);
    };
    PrefixCache cache(std::move(cfg));

    auto b1 = make_tokens(512, 1000); // 2 pages
    auto b2 = make_tokens(512, 5000); // 2 pages
    auto b3 = make_tokens(512, 9000); // 2 pages -> forces eviction of b1

    auto commit = [&](std::span<const std::int32_t> t, std::uint64_t bid) {
        auto m = cache.lookup(t);
        auto p = cache.begin_branch_write(t, m);
        PrefixCheckpointData cp;
        cp.kind = CheckpointKind::TurnTip;
        cp.token_pos = static_cast<std::uint32_t>(t.size());
        cp.branch_id = bid;
        cp.accounted_bytes = 1024;
        cp.layer_blobs = {{static_cast<std::uint8_t>(bid)}};
        cache.commit_branch_write(p.pin_handle, t, p, bid, {std::move(cp)});
    };

    commit(b1, 1);
    commit(b2, 2);
    CHECK(cache.stats().active_physical_pages == 4);
    commit(b3, 3);
    CHECK(cache.stats().active_physical_pages <= 4);
    CHECK(cache.stats().page_evictions >= 2);
    CHECK(cache.stats().tip_spills >= 1);
    REQUIRE(!spills.empty());
    CHECK(spills.front().is_branch_tip);
    CHECK(spills.front().physical_page_ids.size() == 2);

    // 3. snapshot_flushable_prefixes returns resident >= 512-token entries.
    const auto snaps = cache.snapshot_flushable_prefixes(512);
    CHECK(snaps.size() == 2);
    for (const auto& s : snaps) {
        CHECK(s.tokens.size() == 512);
        CHECK(s.physical_page_ids.size() == 2);
        CHECK(s.has_checkpoint);
    }
}

TEST_CASE("Ticket #281: snapshot_flushable_prefixes spills only active branch tips for hybrid models") {
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_physical_pages = 32;
    cfg.max_ram_bytes = 64ULL << 20;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 1024});
    PrefixCache cache(std::move(cfg));

    auto make_cp = [](CheckpointKind kind, std::uint32_t pos, std::uint64_t bid) {
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = pos;
        cp.branch_id = bid;
        cp.accounted_bytes = 1024;
        cp.layer_blobs = {{static_cast<std::uint8_t>(pos & 0xFFu)}};
        return cp;
    };

    // Main branch: 2048 tokens with SystemBoundary (512), Periodic (1024, 1536),
    // and active TurnTip (2048). Only the active TurnTip should be flushed.
    auto main_tokens = make_tokens(2048, 100);
    {
        auto m = cache.lookup(main_tokens);
        auto p = cache.begin_branch_write(main_tokens, m);
        cache.commit_branch_write(
            p.pin_handle, main_tokens, p, /*branch_id=*/1,
            {make_cp(CheckpointKind::SystemBoundary, 512, 1),
             make_cp(CheckpointKind::Periodic, 1024, 1),
             make_cp(CheckpointKind::Periodic, 1536, 1),
             make_cp(CheckpointKind::TurnTip, 2048, 1)});
    }
    const auto single_snaps = cache.snapshot_flushable_prefixes(512);
    REQUIRE(single_snaps.size() == 1);
    CHECK(single_snaps[0].tokens.size() == 2048);
    CHECK(single_snaps[0].is_branch_tip);
    CHECK(single_snaps[0].checkpoint.kind == CheckpointKind::TurnTip);

    // Extend main branch to 2560 tokens: prior TurnTip at 2048 is demoted.
    // Still only the single active tip (2560) should be flushed.
    auto main_ext = make_tokens(2560, 100);
    {
        auto m = cache.lookup(main_ext);
        auto p = cache.begin_branch_write(main_ext, m);
        cache.commit_branch_write(
            p.pin_handle, main_ext, p, /*branch_id=*/1,
            {make_cp(CheckpointKind::TurnTip, 2560, 1)});
    }
    const auto ext_snaps = cache.snapshot_flushable_prefixes(512);
    REQUIRE(ext_snaps.size() == 1);
    CHECK(ext_snaps[0].tokens.size() == 2560);
    CHECK(ext_snaps[0].is_branch_tip);

    // Fork a second branch from token 1024 that aborts with only an AbortBoundary
    // at 1792 (and an intermediate Periodic at 1280). Both the main TurnTip (2560)
    // and the forked branch's deepest AbortBoundary (1792) should be flushed,
    // without any historical trunk or intermediate checkpoints.
    auto fork_tokens = make_tokens(1024, 100);
    auto fork_tail = make_tokens(768, 9000);
    fork_tokens.insert(fork_tokens.end(), fork_tail.begin(), fork_tail.end());
    {
        auto m = cache.lookup(fork_tokens);
        auto p = cache.begin_branch_write(fork_tokens, m);
        cache.commit_branch_write(
            p.pin_handle, fork_tokens, p, /*branch_id=*/2,
            {make_cp(CheckpointKind::Periodic, 1280, 2),
             make_cp(CheckpointKind::AbortBoundary, 1792, 2)});
    }
    const auto fork_snaps = cache.snapshot_flushable_prefixes(512);
    REQUIRE(fork_snaps.size() == 2);
    bool saw_main = false;
    bool saw_fork = false;
    for (const auto& s : fork_snaps) {
        if (s.tokens.size() == 2560 && s.is_branch_tip) saw_main = true;
        if (s.tokens.size() == 1792 && !s.is_branch_tip &&
            s.checkpoint.kind == CheckpointKind::AbortBoundary) {
            saw_fork = true;
        }
    }
    CHECK(saw_main);
    CHECK(saw_fork);
}

TEST_CASE("Ticket #37: Dynamic decode KV Page allocation, TurnTip commit/abort, and pool expansion") {
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_physical_pages = 8;
    cfg.max_ram_bytes = 64ULL << 20;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 512});
    PrefixCache cache(std::move(cfg));

    auto make_cp = [](CheckpointKind kind, std::uint32_t pos, std::uint64_t bid) {
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = pos;
        cp.branch_id = bid;
        cp.accounted_bytes = 512;
        cp.layer_blobs = {{static_cast<std::uint8_t>(bid & 0xFFu)}};
        return cp;
    };

    // 1. Sibling branch A: 300 tokens (pages P0, P1).
    auto branch_a = make_tokens(300, 100);
    {
        auto ma = cache.lookup(branch_a);
        auto pa = cache.begin_branch_write(branch_a, ma);
        cache.commit_branch_write(pa.pin_handle, branch_a, pa, /*branch_id=*/1,
                                  {make_cp(CheckpointKind::TurnTip, 300, 1)});
    }
    const auto ma_ref = cache.lookup(branch_a);
    REQUIRE(ma_ref.cache_n == 300);
    REQUIRE(ma_ref.page_table.size() == 2);
    const std::uint32_t a_p0 = ma_ref.page_table[0];
    const std::uint32_t a_p1 = ma_ref.page_table[1];

    // 2. Branch B: shares 200 tokens with A, diverges for 60-token prompt (total 260).
    auto branch_b = make_tokens(200, 100);
    for (int i = 0; i < 60; ++i) {
        branch_b.push_back(5000 + i);
    }
    {
        auto mb = cache.lookup(branch_b);
        auto pb = cache.begin_branch_write(branch_b, mb);
        cache.commit_branch_write(pb.pin_handle, branch_b, pb, /*branch_id=*/2,
                                  {make_cp(CheckpointKind::TurnTip, 260, 2)});
    }

    // 3. Dynamic decode on Branch B: generate 600 tokens (total 860, crossing 512 and 768).
    auto mb_dec = cache.lookup(branch_b);
    REQUIRE(mb_dec.cache_n == 260);
    auto dec_plan = cache.begin_branch_write(branch_b, mb_dec);
    REQUIRE(dec_plan.page_table.size() == 2);

    for (int i = 0; i < 600; ++i) {
        const std::uint32_t pos = 260u + static_cast<std::uint32_t>(i);
        const std::uint32_t page_idx = pos / 256u;
        if (page_idx >= dec_plan.page_table.size()) {
            const std::uint32_t pid = cache.allocate_decode_page(dec_plan.pin_handle, dec_plan);
            CHECK(pid != kInvalidKvPageId);
            CHECK(dec_plan.page_table.size() == page_idx + 1);
            CHECK(dec_plan.page_table.back() == pid);
        }
        branch_b.push_back(8000 + i);
    }
    REQUIRE(dec_plan.page_table.size() == 4);
    // All 4 pages in branch B are distinct, and post-prompt pages do not alias A's pages.
    for (std::size_t i = 0; i < dec_plan.page_table.size(); ++i) {
        for (std::size_t j = i + 1; j < dec_plan.page_table.size(); ++j) {
            CHECK(dec_plan.page_table[i] != dec_plan.page_table[j]);
        }
        if (i >= 1) {
            CHECK(dec_plan.page_table[i] != a_p0);
            CHECK(dec_plan.page_table[i] != a_p1);
        }
    }

    // Commit completed assistant turn + TurnTip checkpoint at 860.
    cache.commit_branch_write(dec_plan.pin_handle, branch_b, dec_plan, /*branch_id=*/2,
                              {make_cp(CheckpointKind::TurnTip, 860, 2)});

    // Verify completed-turn reuse and sibling A isolation.
    const auto mb_after = cache.lookup(branch_b);
    CHECK(mb_after.cache_n == 860);
    REQUIRE(mb_after.checkpoint != nullptr);
    CHECK(mb_after.checkpoint->kind == CheckpointKind::TurnTip);
    CHECK(mb_after.checkpoint->token_pos == 860);
    CHECK(mb_after.page_table == dec_plan.page_table);

    const auto ma_after = cache.lookup(branch_a);
    CHECK(ma_after.cache_n == 300);
    REQUIRE(ma_after.page_table.size() == 2);
    CHECK(ma_after.page_table[0] == a_p0);
    CHECK(ma_after.page_table[1] == a_p1);

    // 4. Aborted decode discards incomplete tail pages while preserving prompt.
    const std::uint32_t pages_before_abort = cache.stats().active_physical_pages;
    auto abort_prompt = make_tokens(200, 100);
    auto mc = cache.lookup(abort_prompt);
    auto pc = cache.begin_branch_write(abort_prompt, mc);
    (void)cache.allocate_decode_page(pc.pin_handle, pc);
    cache.abort_branch_write(pc.pin_handle, {}, pc, /*branch_id=*/3, std::nullopt);
    CHECK(cache.stats().active_physical_pages == pages_before_abort);

    // 5. Pool expansion preserves all live cached branches mid-session.
    cache.expand_physical_pages(16);
    CHECK(cache.config().max_physical_pages == 16);
    CHECK(cache.lookup(branch_a).cache_n == 300);
    CHECK(cache.lookup(branch_b).cache_n == 860);
    // Can now allocate beyond the original 8-page cap without evicting A or B.
    auto pc2 = cache.begin_branch_write(abort_prompt, cache.lookup(abort_prompt));
    for (int k = 0; k < 4; ++k) {
        CHECK(cache.allocate_decode_page(pc2.pin_handle, pc2) != kInvalidKvPageId);
    }
    cache.abort_branch_write(pc2.pin_handle, {}, pc2, /*branch_id=*/4, std::nullopt);
    CHECK(cache.lookup(branch_a).cache_n == 300);
    CHECK(cache.lookup(branch_b).cache_n == 860);
}

TEST_CASE("PrefixCache tracks PrefixCheckpoint memory in MemoryLedger across commit, eviction, and clear") {
    MemoryLedger ledger(13.5);
    {
        PrefixCacheConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_ram_bytes = 256ULL * 1024ULL; // 256 KiB cap
        cfg.historical_checkpoint_soft_cap_ratio = 0.5;
        cfg.ledger = &ledger;
        cfg.layers = {
            {0, LayerStateKind::PagedGlobalKV, 4096, 0, 0},
            {1, LayerStateKind::OpaqueCheckpointState, 0, 0, 32768},
        };
        PrefixCache cache(std::move(cfg));
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);

        auto t1 = make_tokens(256, 10);
        auto m1 = cache.lookup(t1);
        auto p1 = cache.begin_branch_write(t1, m1);
        PrefixCheckpointData cp1;
        cp1.kind = CheckpointKind::TurnTip;
        cp1.token_pos = 256;
        cp1.branch_id = 1;
        cp1.accounted_bytes = 32768;
        cache.commit_branch_write(p1.pin_handle, t1, p1, 1, {cp1});
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == page_align(32768));

        // Second branch with 32768-byte checkpoint
        auto t2 = make_tokens(256, 500);
        auto m2 = cache.lookup(t2);
        auto p2 = cache.begin_branch_write(t2, m2);
        PrefixCheckpointData cp2;
        cp2.kind = CheckpointKind::TurnTip;
        cp2.token_pos = 256;
        cp2.branch_id = 2;
        cp2.accounted_bytes = 32768;
        cache.commit_branch_write(p2.pin_handle, t2, p2, 2, {cp2});
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 2 * page_align(32768));

        cache.clear();
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    }
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("Ticket 276: run_warm_turn_core reuses pre-think checkpoint incrementally past 4,570 tokens") {
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 64ULL << 20;
    cfg.periodic_checkpoint_interval = 0;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 1024});

    struct FakeState {
        std::uint32_t pos = 0;
        std::uint64_t hash = 14695981039346656037ULL;
        void reset() {
            pos = 0;
            hash = 14695981039346656037ULL;
        }
    };
    struct FakePool {
        PrefixCache cache_obj;
        PrefixCache& cache() { return cache_obj; }
        bool try_restore_from_prefix_store(std::span<const std::int32_t>, std::uint64_t, double*) {
            return false;
        }
        PrefixCheckpointData capture_checkpoint(const FakeState& st, CheckpointKind kind,
                                                std::uint32_t token_pos, std::uint64_t branch_id) {
            PrefixCheckpointData cp;
            cp.kind = kind;
            cp.token_pos = token_pos;
            cp.branch_id = branch_id;
            cp.accounted_bytes = 1024;
            cp.layer_blobs.resize(1);
            cp.layer_blobs[0].resize(sizeof(st.hash));
            std::memcpy(cp.layer_blobs[0].data(), &st.hash, sizeof(st.hash));
            return cp;
        }
        void restore_checkpoint(FakeState& st, const PrefixCheckpointData& cp) {
            st.pos = cp.token_pos;
            REQUIRE(!cp.layer_blobs.empty());
            std::memcpy(&st.hash, cp.layer_blobs[0].data(), sizeof(st.hash));
        }
    };
    struct FakeOps {
        void validate(FakeState&, std::span<const std::int32_t>) {}
        std::uint32_t max_chunk_tokens() { return 2048; }
        bool plan_fits(FakeState&, const PrefixCache::BranchWritePlan&) { return true; }
        void bind_plan(FakeState&, const PrefixCache::BranchWritePlan&,
                       std::span<const std::int32_t>, std::uint32_t) {}
        void reset(FakeState& st) { st.reset(); }
        std::vector<float> evaluate(FakeState& st, std::span<const std::int32_t> chunk,
                                    std::uint32_t, bool) {
            for (std::int32_t tok : chunk) {
                st.hash ^= static_cast<std::uint64_t>(tok);
                st.hash *= 1099511628211ULL;
                ++st.pos;
            }
            return {};
        }
        void set_position(FakeState& st, std::uint32_t pos) { st.pos = pos; }
    };

    auto hash_tokens = [](std::span<const std::int32_t> toks) {
        std::uint64_t h = 14695981039346656037ULL;
        for (std::int32_t t : toks) {
            h ^= static_cast<std::uint64_t>(t);
            h *= 1099511628211ULL;
        }
        return h;
    };

    FakePool pool{PrefixCache(std::move(cfg))};
    FakeOps ops;
    FakeState st;

    // System prefix = 4,570 (exact Qwen3.6 baseline stall point from #259/#267).
    constexpr std::uint32_t kSysLen = 4570;
    auto turn1_pre = make_tokens(4900, 100);
    auto turn1 = turn1_pre;
    turn1.push_back(248068); // <think>
    turn1.push_back(198);    // \n

    auto turn2_pre = turn1_pre;
    auto t2_delta = make_tokens(300, 50000);
    turn2_pre.insert(turn2_pre.end(), t2_delta.begin(), t2_delta.end());
    auto turn2 = turn2_pre;
    turn2.push_back(248068);
    turn2.push_back(198);

    auto turn3_pre = turn2_pre;
    auto t3_delta = make_tokens(350, 90000);
    turn3_pre.insert(turn3_pre.end(), t3_delta.begin(), t3_delta.end());
    auto turn3 = turn3_pre;
    turn3.push_back(248068);
    turn3.push_back(198);

    WarmPrefillOptions o1{.branch_id = 1, .system_prefix_len = kSysLen, .pre_think_prefix_len = 4900};
    const auto r1 = run_warm_turn_core(st, pool, turn1, o1, ops, WarmTurnPolicy{});
    CHECK(r1.cache_n == 0);
    CHECK(r1.prompt_n == 4902);
    CHECK(r1.checkpoints_captured == 3); // SystemBoundary(4570), Periodic(4900), TurnTip(4902)
    CHECK(st.hash == hash_tokens(turn1));

    // Stripped reasoning_content: diverges at 4900 (right before <think>\n), must NOT stall at 4570.
    WarmPrefillOptions o2{.branch_id = 1, .system_prefix_len = kSysLen, .pre_think_prefix_len = 5200};
    const auto r2 = run_warm_turn_core(st, pool, turn2, o2, ops, WarmTurnPolicy{});
    CHECK(r2.cache_n == 4900);
    CHECK(r2.cache_n > kSysLen);
    CHECK(r2.prompt_n == 302);
    CHECK(st.hash == hash_tokens(turn2));

    // Next turn increments again past 4900 -> 5200.
    WarmPrefillOptions o3{.branch_id = 1, .system_prefix_len = kSysLen, .pre_think_prefix_len = 5550};
    const auto r3 = run_warm_turn_core(st, pool, turn3, o3, ops, WarmTurnPolicy{});
    CHECK(r3.cache_n == 5200);
    CHECK(r3.prompt_n == 352);
    CHECK(st.hash == hash_tokens(turn3));
}

TEST_CASE("PrefixCache evicts checkpoints when MemoryLedger available bytes are exhausted") {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    // Tight ledger (0.125 GiB = 128 MiB) while max_ram_bytes is generous (1 GiB).
    MemoryLedger ledger(0.125);
    PrefixCacheConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_ram_bytes = 1024ULL * kMiB;
    cfg.ledger = &ledger;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 32ULL * kMiB});
    PrefixCache cache(std::move(cfg));

    // Commit 8 unrelated branches each carrying a 32 MiB TurnTip checkpoint.
    // Without ledger-aware eviction in attach_checkpoint_to_node, branch #5
    // throws std::bad_alloc inside MemoryLedger::reserve().
    for (std::uint64_t b = 1; b <= 8; ++b) {
        auto tok = make_tokens(64, static_cast<std::int32_t>(b * 10000));
        auto match = cache.lookup(tok);
        auto plan = cache.begin_branch_write(tok, match);
        PrefixCheckpointData cp;
        cp.kind = CheckpointKind::TurnTip;
        cp.token_pos = static_cast<std::uint32_t>(tok.size());
        cp.branch_id = b;
        cp.accounted_bytes = 32ULL * kMiB;
        std::vector<PrefixCheckpointData> cps;
        cps.push_back(std::move(cp));
        REQUIRE_NOTHROW(cache.commit_branch_write(plan.pin_handle, tok, plan, b, std::move(cps)));
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) <= ledger.ceiling_bytes());
}

TEST_CASE("PrefixCache skips optional checkpoint when ledger remains full after eviction (#312)") {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    // Ceiling is 128 MiB; hold 112 MiB in another category so only 16 MiB remain.
    MemoryLedger ledger(0.125);
    const std::uint64_t held = ledger.reserve(112ULL * kMiB, LedgerCategory::Weights);

    PrefixCacheConfig cfg;
    cfg.page_tokens = 64;
    cfg.max_ram_bytes = 256ULL * kMiB;
    cfg.ledger = &ledger;
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 32ULL * kMiB});
    PrefixCache cache(std::move(cfg));

    auto tok = make_tokens(64, 4242);
    auto match = cache.lookup(tok);
    auto plan = cache.begin_branch_write(tok, match);
    PrefixCheckpointData cp;
    cp.kind = CheckpointKind::TurnTip;
    cp.token_pos = static_cast<std::uint32_t>(tok.size());
    cp.branch_id = 1;
    cp.accounted_bytes = 32ULL * kMiB;
    std::vector<PrefixCheckpointData> cps;
    cps.push_back(std::move(cp));

    // Must not throw std::bad_alloc when eviction cannot free enough ledger headroom.
    REQUIRE_NOTHROW(cache.commit_branch_write(plan.pin_handle, tok, plan, 1, std::move(cps)));
    CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());
    ledger.release(held, LedgerCategory::Weights);
}

TEST_CASE("RAII PinnedBranchGuard symmetry on commit, exception, abort, and double-unpin") {
    PrefixCacheConfig cfg = make_pure_kv_config();
    cfg.page_tokens = 64;
    cfg.max_physical_pages = 8;
    PrefixCache cache(std::move(cfg));

    // 1. Normal completion returns pinned_pages == 0 and active_requests == 0.
    {
        auto tok = make_tokens(128, 100);
        auto match = cache.lookup(tok);
        PinnedBranchGuard guard(cache, cache.begin_branch_write(tok, match));
        CHECK(guard.active());
        CHECK(cache.pool_snapshot().active_requests == 1);
        CHECK(cache.pinned_page_count() == 2);
        guard.commit(tok, /*branch_id=*/1);
        CHECK(!guard.active());
        // Double-commit / double-abort must be harmless no-ops.
        guard.commit(tok, /*branch_id=*/1);
        guard.abort();
    }
    CHECK(cache.pool_snapshot().active_requests == 0);
    CHECK(cache.pinned_page_count() == 0);

    // 2. Thrown exception mid-request unwinds guard and leaves pinned_pages == 0.
    auto tok_hit = make_tokens(160, 100); // matches first 128 tokens, allocates 1 new page
    bool caught = false;
    try {
        auto match = cache.lookup(tok_hit);
        PinnedBranchGuard guard(cache, cache.begin_branch_write(tok_hit, match));
        CHECK(cache.pool_snapshot().active_requests == 1);
        CHECK(cache.pinned_page_count() > 0);
        throw std::runtime_error("simulated mid-request failure");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(cache.pool_snapshot().active_requests == 0);
    CHECK(cache.pinned_page_count() == 0);

    // 3. Simulated mid-stream abort leaves pinned_pages == 0.
    {
        auto tok_abort = make_tokens(192, 5000);
        auto match = cache.lookup(tok_abort);
        PinnedBranchGuard guard(cache, cache.begin_branch_write(tok_abort, match));
        CHECK(cache.pool_snapshot().active_requests == 1);
        CHECK(cache.pinned_page_count() == 3);
        guard.abort();
        CHECK(!guard.active());
    }
    CHECK(cache.pool_snapshot().active_requests == 0);
    CHECK(cache.pinned_page_count() == 0);

    // 4. run_warm_turn_core exception mid-evaluate unwinds PinnedBranchGuard.
    struct FakePool {
        PrefixCache& c;
        PrefixCache& cache() { return c; }
        bool try_restore_from_prefix_store(std::span<const std::int32_t>, std::uint64_t, double*) {
            return false;
        }
        void restore_checkpoint(int&, const PrefixCheckpointData&) {}
        PrefixCheckpointData capture_checkpoint(int&, CheckpointKind, std::uint32_t, std::uint64_t) {
            return {};
        }
    } fake_pool{cache};
    struct ThrowingOps {
        void validate(int&, std::span<const std::int32_t>) {}
        std::uint32_t max_chunk_tokens() { return 64; }
        bool plan_fits(int&, const PrefixCache::BranchWritePlan&) { return true; }
        void bind_plan(int&, const PrefixCache::BranchWritePlan&, std::span<const std::int32_t>, std::uint32_t) {}
        void reset(int&) {}
        std::vector<float> evaluate(int&, std::span<const std::int32_t>, std::uint32_t, bool) {
            throw std::runtime_error("simulated prefill exception");
        }
        void set_position(int&, std::uint32_t) {}
    } throwing_ops;
    int fake_state = 0;
    struct FakeOpts {
        std::uint64_t branch_id = 7;
        std::uint32_t system_prefix_len = 0;
        std::uint32_t pre_think_prefix_len = 0;
        bool capture_turn_tip = false;
        std::function<bool()> should_abort;
    } fake_opts;
    auto tok_warm = make_tokens(128, 9000);
    CHECK_THROWS_AS(run_warm_turn_core(fake_state, fake_pool, tok_warm, fake_opts, throwing_ops, WarmTurnPolicy{}),
                    std::runtime_error);
    CHECK(cache.pool_snapshot().active_requests == 0);
    CHECK(cache.pinned_page_count() == 0);
}

TEST_CASE("Admission gate rejects oversized prompt before pinning and logs all diagnostic fields") {
    PrefixCacheConfig cfg = make_pure_kv_config();
    cfg.page_tokens = 64;
    cfg.max_physical_pages = 4; // 256 tokens max physical capacity
    PrefixCache cache(std::move(cfg));

    // Seed 2 evictable pages (128 tokens) so snapshot distinguishes evictable vs pinned.
    auto seed = make_tokens(128, 100);
    {
        auto m = cache.lookup(seed);
        PinnedBranchGuard guard(cache, cache.begin_branch_write(seed, m));
        guard.commit(seed, /*branch_id=*/1);
    }
    const auto snap_before = cache.pool_snapshot();
    CHECK(snap_before.active_requests == 0);
    CHECK(snap_before.total_pages == 4);
    CHECK(snap_before.free_pages == 2);
    CHECK(snap_before.pinned_pages == 0);
    CHECK(snap_before.evictable_pages == 2);

    // Oversized prompt: 320 tokens = 5 pages > 4 total physical pages.
    auto huge = make_tokens(320, 8000);
    auto m_huge = cache.lookup(huge);
    const auto adm = cache.check_admission(huge, m_huge, /*gen_headroom_tokens=*/0);
    CHECK(!adm.admitted);
    CHECK(adm.requested_tokens == 320);
    CHECK(adm.needed_pages == 5);

    // Capture stderr to verify all 7 diagnostic fields are emitted.
    std::fflush(stderr);
    const int saved_fd = dup(fileno(stderr));
    int pipe_fds[2] = {-1, -1};
    REQUIRE(pipe(pipe_fds) == 0);
    dup2(pipe_fds[1], fileno(stderr));
    close(pipe_fds[1]);

    bool threw = false;
    try {
        (void)cache.begin_branch_write(huge, m_huge);
    } catch (const std::runtime_error&) {
        threw = true;
    }

    std::fflush(stderr);
    dup2(saved_fd, fileno(stderr));
    close(saved_fd);

    std::string log_output;
    char buf[1024];
    ssize_t n = 0;
    while ((n = read(pipe_fds[0], buf, sizeof(buf))) > 0) {
        log_output.append(buf, static_cast<std::size_t>(n));
    }
    close(pipe_fds[0]);

    CHECK(threw);
    CHECK(cache.pool_snapshot().active_requests == 0);
    CHECK(cache.pinned_page_count() == 0);
    CHECK(log_output.find("active_requests=0") != std::string::npos);
    CHECK(log_output.find("total_pages=4") != std::string::npos);
    CHECK(log_output.find("free_pages=2") != std::string::npos);
    CHECK(log_output.find("pinned_pages=0") != std::string::npos);
    CHECK(log_output.find("evictable_pages=2") != std::string::npos);
    CHECK(log_output.find("requested_tokens=320") != std::string::npos);
    CHECK(log_output.find("needed_pages=5") != std::string::npos);
}
