#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/expert_residency.hpp>
#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using namespace m1infer::core;

constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
constexpr std::uint64_t GiB = 1024ULL * MiB;

TEST_SUITE("ExpertStreamed budget") {
    TEST_CASE("fixed load-time partition for Qwen3.6-35B-A3B-like sizes") {
        MemoryLedger ledger(13.5);
        const std::uint64_t pinned = 1800ULL * MiB; // ~1.76 GiB dense region
        const std::uint64_t slot = 1671168;          // IQ4_XS expert payload stride
        const auto b = compute_expert_streamed_budget(ledger, pinned, slot, 256);
        CHECK(b.ceiling_bytes == ledger.ceiling_bytes());
        CHECK(b.pinned_bytes == page_align(pinned));
        CHECK(b.prefix_state_cap_bytes == (175ULL * GiB / 100ULL)); // fixed 1.75 GiB
        CHECK(b.scratch_bytes >= 790ULL * MiB);
        CHECK(b.scratch_bytes <= 830ULL * MiB);
        CHECK(b.staging_ring_bytes >= 700ULL * MiB);
        CHECK(b.staging_ring_bytes <= 832ULL * MiB);
        CHECK(b.staging_slots_per_side == 256);
        CHECK(b.staging_ring_bytes == 2ULL * 256ULL * slot);
        CHECK(b.expert_cache_capacity_bytes >= 8000ULL * MiB);
        CHECK(b.expert_cache_capacity_bytes <= 9100ULL * MiB);
        const std::uint64_t sum = b.pinned_bytes + b.staging_ring_bytes + b.scratch_bytes +
                                  b.prefix_state_cap_bytes + b.expert_cache_capacity_bytes;
        CHECK(sum <= ledger.ceiling_bytes());
        CHECK(ledger.ceiling_bytes() - sum < 16ULL * MiB);
    }

    TEST_CASE("staging ring fits a whole layer when it fits under the cap") {
        // Gemma-4-26B-A4B-like: 128 experts of ~4 MiB. The full double-buffered
        // ring is 1 GiB, above the old 832 MiB cap, so that cap forced the
        // Mode-A prefetch into serial waves. It must now fit (#222).
        MemoryLedger ledger(13.5);
        const std::uint64_t slot = 4ULL * MiB;
        const auto b = compute_expert_streamed_budget(ledger, 1800ULL * MiB, slot, 128);
        CHECK(b.staging_slots_per_side == 128);
        CHECK(b.staging_ring_bytes == 2ULL * 128ULL * slot);
    }

    TEST_CASE("rejects pinned weights that cannot fit the partition") {
        MemoryLedger ledger(13.5);
        CHECK_THROWS_AS(compute_expert_streamed_budget(ledger, 13ULL * GiB, 1671168, 256),
                        std::bad_alloc);
    }
}

TEST_SUITE("ExpertCache SLRU/TinyLFU") {
    TEST_CASE("one-hit-wonder scan does not evict hot protected experts") {
        // 10 slots of 64 MiB; probation holds 20% (2 slots).
        ExpertCache cache(10ULL * 64ULL * MiB, 64ULL * MiB);
        std::vector<std::uint64_t> hot;
        for (std::uint32_t e = 0; e < 4; ++e) {
            const auto key = expert_key(0, e);
            hot.push_back(key);
            auto slot = cache.insert(key);
            REQUIRE(slot.has_value());
            // Repeated hits promote to the protected segment.
            for (int i = 0; i < 5; ++i) {
                REQUIRE(cache.lookup(key).has_value());
            }
        }
        // Large prefill-style scan: many distinct experts touched once.
        for (std::uint32_t e = 100; e < 300; ++e) {
            (void)cache.insert(expert_key(0, e));
        }
        for (const auto key : hot) {
            CHECK(cache.contains(key));
        }
        CHECK(cache.resident_bytes() == cache.capacity_bytes());
        CHECK(cache.stats().hits >= 20);
    }

    TEST_CASE("256 MiB pressure trim evicts coldest first in roughly one step") {
        ExpertCache cache(20ULL * 64ULL * MiB, 64ULL * MiB);
        for (std::uint32_t e = 0; e < 20; ++e) {
            REQUIRE(cache.insert(expert_key(1, e)).has_value());
        }
        REQUIRE(cache.resident_count() == 20);
        const std::uint64_t before = cache.resident_bytes();
        const std::uint64_t evicted = cache.trim_bytes(256ULL * MiB);
        CHECK(evicted >= 256ULL * MiB);
        CHECK(evicted <= 256ULL * MiB + 64ULL * MiB);
        CHECK(cache.resident_bytes() == before - evicted);
        // Coldest (earliest inserted, never re-touched) went first.
        CHECK_FALSE(cache.contains(expert_key(1, 0)));
        CHECK(cache.contains(expert_key(1, 19)));
    }

    TEST_CASE("peek does not touch hit/miss counters or LRU state") {
        ExpertCache cache(4ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(0, 0)).has_value());
        const auto before = cache.stats();
        for (int i = 0; i < 10; ++i) {
            CHECK(cache.peek(expert_key(0, 0)).has_value());
        }
        CHECK_FALSE(cache.peek(expert_key(0, 1)).has_value());
        // The Mode-A slot-table scan uses peek(): probing the table must never
        // count as a cache hit/miss or promote an entry (#222).
        CHECK(cache.stats().hits == before.hits);
        CHECK(cache.stats().misses == before.misses);
    }

    TEST_CASE("hot_protected_entries returns MRU-first protected experts capped to max_entries") {
        // 10 slots: 2 probation, 8 protected.
        ExpertCache cache(10ULL * MiB, MiB);
        // One probation entry (never promoted).
        REQUIRE(cache.insert(expert_key(0, 99)).has_value());
        CHECK(cache.hot_protected_entries(10).empty());

        // Promote 4 experts into protected segment in order: (0,1), (1,2), (2,3), (3,4).
        const std::vector<ExpertRef> refs = {{0, 1}, {1, 2}, {2, 3}, {3, 4}};
        for (const auto& r : refs) {
            const auto key = expert_key(r.layer, r.expert_id);
            REQUIRE(cache.insert(key).has_value());
            REQUIRE(cache.lookup(key).has_value());
            REQUIRE(cache.lookup(key).has_value());
        }
        // Re-touch (1,2) so it becomes the MRU protected entry.
        REQUIRE(cache.lookup(expert_key(1, 2)).has_value());

        const auto full = cache.hot_protected_entries(10);
        REQUIRE(full.size() == 4);
        CHECK(full[0] == ExpertRef{1, 2});
        CHECK(full[1] == ExpertRef{3, 4});
        CHECK(full[2] == ExpertRef{2, 3});
        CHECK(full[3] == ExpertRef{0, 1});

        const auto capped = cache.hot_protected_entries(2);
        REQUIRE(capped.size() == 2);
        CHECK(capped[0] == ExpertRef{1, 2});
        CHECK(capped[1] == ExpertRef{3, 4});
    }

    TEST_CASE("insert_warm admits directly to protected segment without touching hit/miss stats") {
        std::int64_t ledger_delta = 0;
        ExpertCache cache(10ULL * MiB, MiB);
        cache.set_ledger_hooks(
            [&]() {
                ledger_delta += static_cast<std::int64_t>(MiB);
                return true;
            },
            [&]() { ledger_delta -= static_cast<std::int64_t>(MiB); });

        const auto slot = cache.insert_warm(expert_key(2, 7));
        REQUIRE(slot.has_value());
        CHECK(cache.contains(expert_key(2, 7)));
        CHECK(cache.stats().hits == 0);
        CHECK(cache.stats().misses == 0);
        CHECK(cache.stats().inserts == 1);
        CHECK(ledger_delta == static_cast<std::int64_t>(MiB));

        const auto hot = cache.hot_protected_entries(10);
        REQUIRE(hot.size() == 1);
        CHECK(hot[0] == ExpertRef{2, 7});

        // Duplicate insert_warm returns existing slot without extra ledger reservation.
        const auto dup = cache.insert_warm(expert_key(2, 7));
        REQUIRE(dup.has_value());
        CHECK(*dup == *slot);
        CHECK(ledger_delta == static_cast<std::int64_t>(MiB));

        cache.clear();
        CHECK(ledger_delta == 0);
    }

    TEST_CASE("ledger hooks reserve on insert and release on trim") {
        std::int64_t ledger_delta = 0;
        ExpertCache cache(4ULL * MiB, MiB);
        cache.set_ledger_hooks(
            [&]() {
                ledger_delta += static_cast<std::int64_t>(MiB);
                return true;
            },
            [&]() { ledger_delta -= static_cast<std::int64_t>(MiB); });
        REQUIRE(cache.insert(expert_key(0, 0)).has_value());
        REQUIRE(cache.insert(expert_key(0, 1)).has_value());
        CHECK(ledger_delta == static_cast<std::int64_t>(2 * MiB));
        (void)cache.trim_bytes(MiB);
        CHECK(ledger_delta == static_cast<std::int64_t>(MiB));
        cache.clear();
        CHECK(ledger_delta == 0);
    }

    TEST_CASE("slot-change hooks mirror admissions and evictions") {
        ExpertCache cache(2ULL * MiB, MiB);
        std::unordered_map<std::uint64_t, std::uint32_t> mirror;
        const std::uint64_t hook = cache.add_slot_change_hook(
            [&](std::uint64_t key, std::uint32_t slot, bool resident) {
                if (resident) {
                    mirror[key] = slot;
                } else {
                    mirror.erase(key);
                }
            });
        const auto s0 = cache.insert(expert_key(0, 0));
        const auto s1 = cache.insert(expert_key(0, 1));
        REQUIRE(s0.has_value());
        REQUIRE(s1.has_value());
        CHECK(mirror.size() == 2);
        CHECK(mirror.at(expert_key(0, 0)) == *s0);
        // A third admission into the full cache evicts one entry: the mirror
        // sees both the eviction and the admission, so it never goes stale.
        REQUIRE(cache.insert(expert_key(0, 2)).has_value());
        CHECK(mirror.size() == 2);
        CHECK(mirror.count(expert_key(0, 2)) == 1);
        cache.trim_bytes(MiB);
        CHECK(mirror.size() == 1);
        cache.clear();
        CHECK(mirror.empty());
        // A removed hook stops receiving changes.
        cache.remove_slot_change_hook(hook);
        REQUIRE(cache.insert(expert_key(1, 0)).has_value());
        CHECK(mirror.empty());
    }

    TEST_CASE("TinyLFU scaled decay window keeps MoE decode hit rate >= 0.90") {
        // MoE decode workload: 500-slot cache, 460 hot experts + cold noise.
        // With 320+ accesses/token across 40+ layers, a fixed 1024-access
        // decay window wipes frequencies every ~3 tokens; scaling with
        // capacity_slots_ keeps hot experts promoted in protected_lru_.
        ExpertCache cache(500ULL * MiB, MiB);
        for (int rep = 0; rep < 2; ++rep) {
            for (std::uint32_t l = 0; l < 46; ++l) {
                for (std::uint32_t e = 0; e < 10; ++e) {
                    const auto key = expert_key(l, e);
                    if (!cache.lookup(key).has_value()) {
                        (void)cache.insert(key);
                    }
                }
            }
        }
        for (std::uint32_t i = 0; i < 40; ++i) {
            (void)cache.insert(expert_key(99, i));
        }
        const std::uint64_t hits_start = cache.stats().hits;
        const std::uint64_t misses_start = cache.stats().misses;
        std::uint32_t cold_id = 1000;
        for (int tok = 0; tok < 40; ++tok) {
            for (std::uint32_t l = 0; l < 46; ++l) {
                for (std::uint32_t k = 0; k < 8; ++k) {
                    const std::uint32_t e = (tok + k) % 10;
                    const auto key = expert_key(l, e);
                    if (!cache.lookup(key).has_value()) {
                        (void)cache.insert(key);
                    }
                }
                if ((l + tok) % 4 == 0) {
                    const auto cold_key = expert_key(l, cold_id++);
                    if (!cache.lookup(cold_key).has_value()) {
                        (void)cache.insert(cold_key);
                    }
                }
            }
        }
        const std::uint64_t dh = cache.stats().hits - hits_start;
        const std::uint64_t dm = cache.stats().misses - misses_start;
        const double hit_rate = static_cast<double>(dh) / static_cast<double>(dh + dm);
        CHECK(hit_rate >= 0.90);
    }

    TEST_CASE("admission cannot evict a slot an in-flight dispatch still reads") {
        // #163: with a tiny cache the host admission policy runs ahead of the
        // GPU. While a dispatch reads a slot it must be un-evictable, even
        // though insert() is already admitting the next wave.
        ExpertCache cache(2ULL * MiB, MiB);
        const auto a = cache.insert(expert_key(0, 1));
        const auto b = cache.insert(expert_key(0, 2));
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        REQUIRE(*a != *b);

        // Slot contents stand in for the expert weights the GPU reads; a
        // recycled slot would overwrite them under the in-flight dispatch.
        std::vector<std::uint32_t> slot_data(cache.capacity_slots(), 0);
        slot_data[*a] = 0xA5A5A5A5u;
        slot_data[*b] = 0x5A5A5A5Au;

        {
            ExpertCache::DispatchScope dispatch(cache);
            REQUIRE(cache.lookup(expert_key(0, 1)) == a);
            REQUIRE(cache.lookup(expert_key(0, 2)) == b);

            // Next wave's misses cannot recycle either slot.
            CHECK_FALSE(cache.insert(expert_key(0, 3)).has_value());
            CHECK_FALSE(cache.insert(expert_key(0, 4)).has_value());
            CHECK(cache.contains(expert_key(0, 1)));
            CHECK(cache.contains(expert_key(0, 2)));
            CHECK(cache.peek(expert_key(0, 1)) == a);
            CHECK(cache.peek(expert_key(0, 2)) == b);
            // Pressure trimming while the dispatch runs must not reclaim it.
            CHECK(cache.trim_bytes(2ULL * MiB) == 0);
            CHECK(cache.resident_count() == 2);

            // The data the dispatch reads is bitwise unchanged.
            CHECK(slot_data[*a] == 0xA5A5A5A5u);
            CHECK(slot_data[*b] == 0x5A5A5A5Au);
        }

        // Command buffer completed: admission may now recycle a slot.
        CHECK(cache.insert(expert_key(0, 3)).has_value());
        CHECK(cache.resident_count() == 2);
    }

    TEST_CASE("dispatch pins protect only the slots the dispatch touched") {
        ExpertCache cache(3ULL * MiB, MiB);
        const auto a = cache.insert(expert_key(1, 1));
        REQUIRE(cache.insert(expert_key(1, 2)).has_value());
        REQUIRE(cache.insert(expert_key(1, 3)).has_value());
        REQUIRE(a.has_value());
        {
            ExpertCache::DispatchScope dispatch(cache);
            REQUIRE(cache.lookup(expert_key(1, 1)) == a);
            // The other slots were not read by this dispatch, so the coldest
            // of them is still a valid victim.
            REQUIRE(cache.insert(expert_key(1, 4)).has_value());
            CHECK(cache.contains(expert_key(1, 1)));
            CHECK_FALSE(cache.contains(expert_key(1, 2)));
            CHECK(cache.resident_count() == 3);
        }
        CHECK(cache.contains(expert_key(1, 1)));
    }
}

TEST_SUITE("Router top-k") {
    TEST_CASE("softmax + top-k + renormalize matches literal expectations") {
        // Logits ln(1), ln(2), ln(3), ln(4): softmax probs are 0.1,0.2,0.3,0.4.
        // Top-2 renormalized: 4/7 and 3/7.
        const float logits[4] = {0.0f, std::log(2.0f), std::log(3.0f), std::log(4.0f)};
        const auto r = compute_router_topk(std::span<const float>(logits), 2,
                                           /*renormalize=*/true);
        REQUIRE(r.ids.size() == 2);
        CHECK(r.ids[0] == 3);
        CHECK(r.ids[1] == 2);
        CHECK(r.weights[0] == doctest::Approx(4.0 / 7.0).epsilon(1e-5));
        CHECK(r.weights[1] == doctest::Approx(3.0 / 7.0).epsilon(1e-5));
        // Default (renormalize=false): raw softmax probabilities.
        const auto raw = compute_router_topk(std::span<const float>(logits), 2);
        REQUIRE(raw.ids.size() == 2);
        CHECK(raw.weights[0] == doctest::Approx(0.4).epsilon(1e-5));
        CHECK(raw.weights[1] == doctest::Approx(0.3).epsilon(1e-5));
    }
}

TEST_SUITE("Mode planning") {
    TEST_CASE("Mode A streams misses into the ring without inserting into the cache") {
        ExpertCache cache(8ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(3, 7)).has_value());
        REQUIRE(cache.insert(expert_key(3, 9)).has_value());
        const std::uint64_t resident_before = cache.resident_bytes();
        std::vector<std::uint32_t> needed(256);
        std::iota(needed.begin(), needed.end(), 0u);
        const auto plan = plan_mode_a(cache, 3, needed, /*ring_slots=*/256);
        CHECK(plan.experts_to_stream.size() == 254);
        CHECK(plan.ring_slots.size() == 254);
        // Cached placements point at the Expert Cache pool (0).
        bool saw7 = false, saw9 = false;
        for (const auto& p : plan.placements) {
            if (p.expert_id == 7) {
                saw7 = p.pool_id == 0;
            }
            if (p.expert_id == 9) {
                saw9 = p.pool_id == 0;
            }
        }
        CHECK(saw7);
        CHECK(saw9);
        // Scan resistance: a prefill sweep must not pollute the Expert Cache.
        CHECK(cache.resident_bytes() == resident_before);
        CHECK_FALSE(cache.contains(expert_key(3, 0)));
    }

    TEST_CASE("whole-layer prefetch plans every non-cached expert into one ring side") {
        ExpertCache cache(8ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(4, 0)).has_value());
        REQUIRE(cache.insert(expert_key(4, 2)).has_value());
        const auto hits = cache.stats().hits;
        const auto misses = cache.stats().misses;
        const auto plan = plan_layer_prefetch(cache, /*layer=*/4, /*expert_count=*/8,
                                              /*ring_slots=*/8);
        REQUIRE(plan.has_value());
        REQUIRE(plan->ring_slot_of.size() == 8);
        CHECK(plan->ring_slot_of[0] == kNoRingSlot);
        CHECK(plan->ring_slot_of[2] == kNoRingSlot);
        REQUIRE(plan->experts_to_stream.size() == 6);
        // Experts 1,3,4,5,6,7 get side-relative slots 0..5 in id order.
        CHECK(plan->ring_slot_of[1] == 0);
        CHECK(plan->ring_slot_of[3] == 1);
        CHECK(plan->ring_slot_of[7] == 5);
        REQUIRE(plan->ring_slots.size() == 6);
        CHECK(plan->ring_slots[0] == 0);
        CHECK(plan->ring_slots[5] == 5);
        // Planning is a scan: no policy mutation and no hit/miss accounting.
        CHECK(cache.stats().hits == hits);
        CHECK(cache.stats().misses == misses);
        CHECK(cache.resident_count() == 2);
        // Too many misses for the ring side: no plan, caller falls back.
        CHECK_FALSE(plan_layer_prefetch(cache, 4, 8, /*ring_slots=*/5).has_value());
    }

    TEST_CASE("partial-layer prefetch fills one ring side and records tail without touching cache") {
        ExpertCache cache(8ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(4, 0)).has_value());
        REQUIRE(cache.insert(expert_key(4, 2)).has_value());
        const auto hits = cache.stats().hits;
        const auto misses = cache.stats().misses;

        // Full fit: identical to plan_layer_prefetch, not partial.
        const auto full = plan_partial_layer_prefetch(cache, /*layer=*/4, /*expert_count=*/8,
                                                      /*ring_slots=*/6);
        CHECK_FALSE(full.is_partial());
        REQUIRE(full.experts_to_stream.size() == 6);
        CHECK(full.tail_experts.empty());

        // Partial fit: 6 uncached experts, 4 ring slots -> 4 prefetched + 2 tail.
        const auto partial = plan_partial_layer_prefetch(cache, /*layer=*/4, /*expert_count=*/8,
                                                         /*ring_slots=*/4);
        CHECK(partial.is_partial());
        REQUIRE(partial.experts_to_stream == std::vector<std::uint32_t>{1, 3, 4, 5});
        REQUIRE(partial.ring_slots == std::vector<std::uint32_t>{0, 1, 2, 3});
        REQUIRE(partial.tail_experts == std::vector<std::uint32_t>{6, 7});
        CHECK(partial.ring_slot_of[0] == kNoRingSlot); // cached
        CHECK(partial.ring_slot_of[2] == kNoRingSlot); // cached
        CHECK(partial.ring_slot_of[1] == 0);
        CHECK(partial.ring_slot_of[3] == 1);
        CHECK(partial.ring_slot_of[4] == 2);
        CHECK(partial.ring_slot_of[5] == 3);
        CHECK(partial.ring_slot_of[6] == kNoRingSlot); // tail
        CHECK(partial.ring_slot_of[7] == kNoRingSlot); // tail
        // Cache stats and residency untouched.
        CHECK(cache.stats().hits == hits);
        CHECK(cache.stats().misses == misses);
        CHECK(cache.resident_count() == 2);
    }

    TEST_CASE("partial Mode-A waves partition routed pairs completely with no duplicate tail loads") {
        ExpertCache cache(8ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(1, 0)).has_value());
        REQUIRE(cache.insert(expert_key(1, 2)).has_value());
        // 10 experts, 2 cached (0,2), ring_slots=3 -> prefetched={1,3,4}, tail={5,6,7,8,9}.
        const auto pf = plan_partial_layer_prefetch(cache, /*layer=*/1, /*expert_count=*/10,
                                                    /*ring_slots=*/3);
        REQUIRE(pf.is_partial());
        const std::vector<std::uint32_t> routed = {
            0, 1, 5, 9,  // token 0: hit, prefetched, tail, tail
            2, 4, 6, 5,  // token 1: hit, prefetched, tail, duplicate tail
            7, 8, 9, 3,  // token 2: tail, tail, duplicate tail, prefetched
        };
        const auto waves = plan_partial_mode_a_waves(cache, /*layer=*/1, routed, pf.ring_slot_of,
                                                     /*ring_slots=*/3);
        // 5 distinct tail experts (5,6,7,8,9) with ring_slots=3 -> 2 tail waves (3 + 2).
        REQUIRE(waves.tail_waves.size() == 2);
        CHECK(waves.tail_waves[0].experts_to_stream == std::vector<std::uint32_t>{5, 6, 7});
        CHECK(waves.tail_waves[0].ring_slots == std::vector<std::uint32_t>{0, 1, 2});
        CHECK(waves.tail_waves[1].experts_to_stream == std::vector<std::uint32_t>{8, 9});
        CHECK(waves.tail_waves[1].ring_slots == std::vector<std::uint32_t>{0, 1});

        // Every routed pair must be dispatched in EXACTLY one wave (hit+prefetched or tail).
        for (std::size_t i = 0; i < routed.size(); ++i) {
            int count = 0;
            std::uint32_t dispatched = kSkippedExpert;
            if (waves.ready_topk_ids[i] != kSkippedExpert) {
                ++count;
                dispatched = waves.ready_topk_ids[i];
            }
            for (const auto& tw : waves.tail_waves) {
                if (tw.topk_ids[i] != kSkippedExpert) {
                    ++count;
                    dispatched = tw.topk_ids[i];
                }
            }
            CHECK(count == 1);
            CHECK(dispatched == routed[i]);
        }

        // If a cached expert is evicted before dispatch, it moves cleanly into tail waves.
        cache.clear();
        const auto evicted_waves = plan_partial_mode_a_waves(cache, /*layer=*/1, routed,
                                                             pf.ring_slot_of, /*ring_slots=*/3);
        // Ready wave still holds prefetched {1,3,4}; evicted {0,2} move to tail.
        CHECK(evicted_waves.ready_topk_ids[0] == kSkippedExpert);
        CHECK(evicted_waves.ready_topk_ids[4] == kSkippedExpert);
        CHECK(evicted_waves.ready_topk_ids[1] == 1);
        CHECK(evicted_waves.ready_topk_ids[5] == 4);
        CHECK(evicted_waves.ready_topk_ids[11] == 3);
        // Distinct tail experts are now {0,2,5,6,7,8,9} -> 3 tail waves (3 + 3 + 1).
        REQUIRE(evicted_waves.tail_waves.size() == 3);
        CHECK(evicted_waves.tail_waves[0].experts_to_stream == std::vector<std::uint32_t>{0, 2, 5});
        CHECK(evicted_waves.tail_waves[1].experts_to_stream == std::vector<std::uint32_t>{6, 7, 8});
        CHECK(evicted_waves.tail_waves[2].experts_to_stream == std::vector<std::uint32_t>{9});
    }

    TEST_CASE("Mode B partitions a decode token into cache hits and misses") {
        ExpertCache cache(8ULL * MiB, MiB);
        auto slot5 = cache.insert(expert_key(2, 5));
        REQUIRE(slot5.has_value());
        const std::uint32_t ids[4] = {5, 9, 12, 5};
        const auto part = partition_decode_token(cache, 2, std::span<const std::uint32_t>(ids));
        REQUIRE(part.cached.size() == 1); // expert 5 (deduped)
        CHECK(part.cached[0].expert_id == 5);
        CHECK(part.cached[0].slot_index == *slot5);
        REQUIRE(part.misses.size() == 2);
        CHECK(part.misses[0] == 9);
        CHECK(part.misses[1] == 12);
    }

    TEST_CASE("plan_mode_a no_admit streams misses through ring without mutating cache or hit rate") {
        // Fill a 4-slot cache with hot experts and promote them to protected.
        ExpertCache cache(4ULL * MiB, MiB);
        for (std::uint32_t e = 0; e < 4; ++e) {
            REQUIRE(cache.insert(expert_key(1, e)).has_value());
            for (int r = 0; r < 3; ++r) {
                CHECK(cache.lookup(expert_key(1, e)).has_value());
            }
        }
        const auto stats_before = cache.stats();
        const double hit_rate_before = stats_before.hit_rate();
        REQUIRE(hit_rate_before == doctest::Approx(1.0));

        // High-rejection synthetic draft sweeps: 100 rounds of mostly-cold draft experts.
        for (std::uint32_t round = 0; round < 100; ++round) {
            const std::uint32_t draft_experts[6] = {
                0, 1, 10 + round * 4, 11 + round * 4, 12 + round * 4, 13 + round * 4};
            const auto plan = plan_mode_a(cache, 1, std::span<const std::uint32_t>(draft_experts),
                                          /*ring_slots=*/8, /*no_admit=*/true);
            REQUIRE(plan.placements.size() == 6);
            CHECK(plan.placements[0].pool_id == 0u);
            CHECK(plan.placements[1].pool_id == 0u);
            CHECK(plan.placements[2].pool_id == 1u);
            CHECK(plan.placements[3].pool_id == 1u);
            CHECK(plan.placements[4].pool_id == 1u);
            CHECK(plan.placements[5].pool_id == 1u);
            CHECK(plan.experts_to_stream.size() == 4);
        }

        // Cache state and hit rate are completely untouched by rejected draft misses.
        const auto stats_after = cache.stats();
        CHECK(stats_after.hits == stats_before.hits);
        CHECK(stats_after.misses == stats_before.misses);
        CHECK(stats_after.inserts == stats_before.inserts);
        CHECK(stats_after.evictions == stats_before.evictions);
        CHECK(stats_after.hit_rate() == doctest::Approx(hit_rate_before));
        for (std::uint32_t e = 0; e < 4; ++e) {
            CHECK(cache.contains(expert_key(1, e)));
        }
        CHECK_FALSE(cache.contains(expert_key(1, 10)));
    }

    TEST_CASE("admit_accepted_experts admits accepted prefix while leaving rejected drafts uncached") {
        ExpertCache cache(4ULL * MiB, MiB);
        REQUIRE(cache.insert(expert_key(2, 0)).has_value());
        REQUIRE(cache.insert(expert_key(2, 1)).has_value());
        const auto inserts_before = cache.stats().inserts;

        // Verify pass with no_admit sees hits for {0,1} and streams {20,21,30,31} on ring.
        const std::uint32_t verify_experts[6] = {0, 1, 20, 21, 30, 31};
        const auto plan = plan_mode_a(cache, 2, std::span<const std::uint32_t>(verify_experts),
                                      /*ring_slots=*/8, /*no_admit=*/true);
        CHECK(plan.experts_to_stream.size() == 4);
        CHECK(cache.stats().inserts == inserts_before);

        // Only {0, 20, 21} were routed by accepted tokens; {30, 31} were rejected.
        const std::uint32_t accepted_experts[4] = {0, 20, 21, 20};
        const std::size_t admitted =
            admit_accepted_experts(cache, 2, std::span<const std::uint32_t>(accepted_experts));
        CHECK(admitted == 2);
        CHECK(cache.contains(expert_key(2, 0)));
        CHECK(cache.contains(expert_key(2, 1)));
        CHECK(cache.contains(expert_key(2, 20)));
        CHECK(cache.contains(expert_key(2, 21)));
        CHECK_FALSE(cache.contains(expert_key(2, 30)));
        CHECK_FALSE(cache.contains(expert_key(2, 31)));
    }
}

TEST_SUITE("ExpertStreamer") {
    TEST_CASE("4 F_NOCACHE workers land exact bytes from a plain file") {
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(1ULL * MiB);
            for (std::size_t i = 0; i < data.size(); ++i) {
                data[i] = static_cast<std::uint8_t>((i * 31u + 7u) & 0xFFu);
            }
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        std::vector<std::uint8_t> reference(1ULL * MiB);
        {
            std::ifstream in(path, std::ios::binary);
            in.read(reinterpret_cast<char*>(reference.data()),
                    static_cast<std::streamsize>(reference.size()));
        }

        ExpertStreamer streamer(path, 4);
        CHECK_FALSE(streamer.busy());
        std::vector<std::vector<std::uint8_t>> bufs(8, std::vector<std::uint8_t>(64 * 1024, 0));
        std::vector<ExpertStreamer::Job> jobs;
        for (std::uint32_t i = 0; i < 8; ++i) {
            jobs.push_back({static_cast<std::uint64_t>(i) * 64 * 1024, bufs[i].data(),
                            bufs[i].size()});
        }
        auto batch = streamer.submit(jobs);
        CHECK(streamer.busy());
        batch.wait();
        CHECK_FALSE(streamer.busy());
        for (std::uint32_t i = 0; i < 8; ++i) {
            CHECK(std::memcmp(bufs[i].data(), reference.data() + i * 64 * 1024,
                              bufs[i].size()) == 0);
        }
        CHECK(streamer.stats().jobs_completed == 8);
        CHECK(streamer.stats().bytes_completed == 8ULL * 64 * 1024);
        std::filesystem::remove(path);
    }

    TEST_CASE("completion callback fires from workers without a CPU wait (shared-event seam)") {
        // Finding #2: the MoE runners must encode the GPU wait on the shared
        // event while I/O is still in flight and have the worker signal it on
        // completion. That requires a completion callback: the CPU must not
        // batch.wait() before encoding. The callback must fire on its own,
        // exactly once, and a late-registered callback on an already-finished
        // batch must fire immediately. wait() afterwards still surfaces.
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_cb_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0xAB);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        ExpertStreamer streamer(path, 2);
        std::vector<std::uint8_t> buf(64 * 1024, 0);
        auto batch = streamer.submit({{0, buf.data(), buf.size()}});
        std::atomic<int> fired{0};
        batch.set_on_complete([&]() { fired.fetch_add(1); });
        // No batch.wait() yet: the callback alone must observe completion.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (fired.load() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(fired.load() == 1);
        batch.wait(); // proper sync point: still joins cleanly afterwards
        CHECK(fired.load() == 1); // exactly once

        auto done = streamer.submit({{0, buf.data(), buf.size()}});
        done.wait();
        std::atomic<int> late{0};
        done.set_on_complete([&]() { late.fetch_add(1); });
        CHECK(late.load() == 1); // already-finished batch fires immediately
        std::filesystem::remove(path);
    }

    TEST_CASE("Batch::wait blocks until the completion callback finishes (#362)") {
        // Mode-B SoA repacking runs inside the completion callback on an I/O
        // worker. wait_experts()/drain must not return (and let the GPU, the
        // next layer's cache admission, or runner destruction proceed) while
        // that repack is still running.
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_wait_cb_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0xCD);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        ExpertStreamer streamer(path, 2);
        std::vector<std::uint8_t> buf(64 * 1024, 0);
        auto batch = streamer.submit({{0, buf.data(), buf.size()}});
        std::atomic<bool> cb_started{false};
        std::atomic<bool> cb_release{false};
        std::atomic<bool> cb_done{false};
        batch.set_on_complete([&]() {
            cb_started.store(true);
            while (!cb_release.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            cb_done.store(true);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!cb_started.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        REQUIRE(cb_started.load());
        std::atomic<bool> wait_returned{false};
        std::thread waiter([&]() {
            batch.wait();
            wait_returned.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK_FALSE(wait_returned.load()); // callback still running: wait must block
        CHECK_FALSE(cb_done.load());
        cb_release.store(true);
        waiter.join();
        CHECK(wait_returned.load());
        CHECK(cb_done.load());
        std::filesystem::remove(path);
    }

    TEST_CASE("Batch completion callback exception is captured and rethrown by wait (#362)") {
        // A throwing repack callback must neither terminate the worker thread
        // nor vanish: wait() is the CPU sync point and must surface it.
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_cb_exc_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0xEF);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        ExpertStreamer streamer(path, 2);
        std::vector<std::uint8_t> buf(64 * 1024, 0);
        auto batch = streamer.submit({{0, buf.data(), buf.size()}});
        std::atomic<int> fired{0};
        batch.set_on_complete([&]() {
            fired.fetch_add(1);
            throw std::runtime_error("repack boom");
        });
        CHECK_THROWS_AS(batch.wait(), std::runtime_error);
        CHECK(fired.load() == 1);
        // The worker survived: a later batch still completes and waits cleanly.
        auto next = streamer.submit({{0, buf.data(), buf.size()}});
        next.wait();
        std::filesystem::remove(path);
    }

    TEST_CASE("pre-registered submit callback fires on a worker thread exactly once (#362)") {
        // Mode-B admissions register the repack callback at submit time so it
        // can never fire (and repack) on the calling/main thread when a fast
        // batch finishes before a late set_on_complete registration.
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_prereg_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0x99);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        ExpertStreamer streamer(path, 2);
        std::vector<std::uint8_t> buf(64 * 1024, 0);
        const std::thread::id main_tid = std::this_thread::get_id();
        std::atomic<int> fired{0};
        std::atomic<bool> on_worker{false};
        auto batch = streamer.submit({{0, buf.data(), buf.size()}}, false, [&](bool) {
            on_worker.store(std::this_thread::get_id() != main_tid);
            fired.fetch_add(1);
        });
        batch.wait();
        CHECK(fired.load() == 1);
        CHECK(on_worker.load());
        std::filesystem::remove(path);
    }

    TEST_CASE("Batch I/O error propagates through wait and callback fires once (#362)") {
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_ioerr_test.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0x42);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        ExpertStreamer streamer(path, 2);
        std::vector<std::uint8_t> buf(64 * 1024, 0);
        auto batch = streamer.submit({{8ULL * 1024 * 1024, buf.data(), buf.size()}});
        std::atomic<int> fired{0};
        batch.set_on_complete([&]() { fired.fetch_add(1); });
        CHECK_THROWS_AS(batch.wait(), std::runtime_error);
        CHECK(fired.load() == 1);
        std::filesystem::remove(path);
    }

    TEST_CASE("submit-time completion callback always runs on a worker, wait() "
              "joins it, and errors/throws/destruction drain cleanly (#361)") {
        // #361 (Qwen3.6 Mode-B SoA repack): the callback registered at submit
        // time must run on an I/O worker thread (never inline on the caller,
        // even when the batch finishes before any late registration could
        // happen), Batch::wait() must not return until the callback body has
        // finished (so drains/destruction cannot free state the worker is
        // still repacking through), a failed job must report ok=false, a
        // throwing callback must surface through wait() without killing the
        // worker, and destroying the streamer must drain pending callbacks.
        const auto path = std::filesystem::temp_directory_path() / "m1infer_streamer_cb361.bin";
        {
            std::ofstream out(path, std::ios::binary);
            std::vector<std::uint8_t> data(64 * 1024, 0xCD);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
        }
        const auto main_tid = std::this_thread::get_id();
        std::vector<std::uint8_t> buf(64 * 1024, 0);

        {
            ExpertStreamer streamer(path, 2);
            std::atomic<bool> cb_ran{false};
            std::atomic<bool> cb_done{false};
            std::atomic<bool> cb_ok{false};
            std::atomic<std::thread::id> cb_tid{};
            auto batch = streamer.submit(
                {{0, buf.data(), buf.size()}}, false,
                [&](bool ok) {
                    cb_tid.store(std::this_thread::get_id());
                    cb_ok.store(ok);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    cb_done.store(true);
                    cb_ran.store(true);
                });
            batch.wait();
            CHECK(cb_ran.load());
            CHECK(cb_done.load()); // wait() returned only after the callback body
            CHECK(cb_ok.load());
            CHECK(cb_tid.load() != main_tid);
            CHECK(buf[0] == 0xCD);

            // I/O error: callback sees ok=false, err surfaces from wait().
            std::atomic<bool> err_ok{true};
            auto bad = streamer.submit({{8ULL * 1024 * 1024, buf.data(), buf.size()}}, false,
                                       [&](bool ok) { err_ok.store(ok); });
            CHECK_THROWS(bad.wait());
            CHECK_FALSE(err_ok.load());

            // Throwing callback: captured, rethrown by wait(), worker survives.
            auto boom = streamer.submit({{0, buf.data(), buf.size()}}, false,
                                        [](bool) { throw std::runtime_error("cb boom"); });
            CHECK_THROWS_WITH(boom.wait(), "cb boom");
            std::atomic<int> after{0};
            auto fine = streamer.submit({{0, buf.data(), buf.size()}}, false,
                                        [&](bool ok) {
                                            if (ok) after.fetch_add(1);
                                        });
            fine.wait();
            CHECK(after.load() == 1);

            // Empty batch: callback still fires exactly once, wait() joins.
            std::atomic<int> empty_fired{0};
            auto empty = streamer.submit({}, false,
                                         [&](bool ok) {
                                             if (ok) empty_fired.fetch_add(1);
                                         });
            empty.wait();
            CHECK(empty_fired.load() == 1);
        }

        // Destruction without wait(): pending callbacks drain before the
        // destructor returns (workers are joined after queued work completes).
        std::atomic<int> drained{0};
        {
            ExpertStreamer streamer(path, 2);
            auto pending = streamer.submit({{0, buf.data(), buf.size()}}, false,
                                           [&](bool ok) {
                                               if (ok) drained.fetch_add(1);
                                           });
        }
        CHECK(drained.load() == 1);
        std::filesystem::remove(path);
    }

    TEST_CASE("expert extent translation: 1 job for .m1pack, 3 for raw GGUF offsets") {
        m1infer::weights::ExpertExtent ext;
        ext.gate_offset = 0;
        ext.gate_size = 100;
        ext.up_offset = 100;
        ext.up_size = 100;
        ext.down_offset = 200;
        ext.down_size = 100;
        ext.payload_size = 300;
        ext.aligned_size = 16384;
        ext.file_offset = 1ULL * MiB;
        ext.raw_gate_file_offset = 5000;
        ext.raw_up_file_offset = 9000;
        ext.raw_down_file_offset = 13000;
        char storage[400] = {};
        const auto packed = expert_stream_jobs(ext, /*is_m1pack=*/true, storage);
        REQUIRE(packed.size() == 1);
        CHECK(packed[0].file_offset == 1ULL * MiB);
        CHECK(packed[0].bytes == 16384);
        const auto raw = expert_stream_jobs(ext, /*is_m1pack=*/false, storage);
        REQUIRE(raw.size() == 3);
        CHECK(raw[0].file_offset == 5000);
        CHECK(raw[1].file_offset == 9000);
        CHECK(raw[2].file_offset == 13000);
        CHECK(raw[1].dst == static_cast<void*>(storage + 100));
        CHECK(raw[2].dst == static_cast<void*>(storage + 200));
    }
}

struct MlockTempFile {
    std::filesystem::path path;
    ~MlockTempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void write_minimal_moe_gguf(const std::filesystem::path& path) {
    using m1infer::weights::GgufKvType;
    using m1infer::weights::GgmlType;

    auto push_u32 = [](std::vector<std::uint8_t>& b, std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };
    auto push_u64 = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    };
    auto push_str = [&](std::vector<std::uint8_t>& b, std::string_view s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    };
    auto push_kv_str = [&](std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
        push_str(b, k);
        push_u32(b, static_cast<std::uint32_t>(GgufKvType::String));
        push_str(b, v);
    };
    auto push_kv_u32 = [&](std::vector<std::uint8_t>& b, std::string_view k, std::uint32_t v) {
        push_str(b, k);
        push_u32(b, static_cast<std::uint32_t>(GgufKvType::Uint32));
        push_u32(b, v);
    };

    struct MiniTensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::vector<std::uint8_t> data;
        std::uint64_t offset = 0;
    };

    constexpr std::uint32_t kD = 64;
    constexpr std::uint32_t kFF = 64;
    constexpr std::uint32_t kExps = 2;
    std::vector<MiniTensor> tensors;
    // One dense tensor (16 KiB aligned buffer will hold it).
    tensors.push_back({"token_embd.weight", {kD, kD}, GgmlType::F32,
                       std::vector<std::uint8_t>(kD * kD * 4, 0x11), 0});
    // One MoE layer with 2 small experts.
    tensors.push_back({"blk.0.ffn_gate_exps.weight", {kD, kFF, kExps}, GgmlType::F32,
                       std::vector<std::uint8_t>(kD * kFF * kExps * 4, 0x22), 0});
    tensors.push_back({"blk.0.ffn_up_exps.weight", {kD, kFF, kExps}, GgmlType::F32,
                       std::vector<std::uint8_t>(kD * kFF * kExps * 4, 0x33), 0});
    tensors.push_back({"blk.0.ffn_down_exps.weight", {kFF, kD, kExps}, GgmlType::F32,
                       std::vector<std::uint8_t>(kFF * kD * kExps * 4, 0x44), 0});

    std::vector<std::uint8_t> hdr;
    push_u32(hdr, 0x46554747u); // GGUF
    push_u32(hdr, 3u);          // version
    push_u64(hdr, tensors.size());
    push_u64(hdr, 5u);          // kv_count
    push_kv_str(hdr, "general.architecture", "qwen35moe");
    push_kv_u32(hdr, "qwen35moe.block_count", 1);
    push_kv_u32(hdr, "qwen35moe.embedding_length", kD);
    push_kv_u32(hdr, "qwen35moe.expert_count", kExps);
    push_kv_u32(hdr, "qwen35moe.expert_feed_forward_length", kFF);

    std::uint64_t data_cursor = 0;
    for (auto& t : tensors) {
        data_cursor = (data_cursor + 31u) & ~std::uint64_t{31};
        t.offset = data_cursor;
        data_cursor += t.data.size();
        push_str(hdr, t.name);
        push_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) push_u64(hdr, d);
        push_u32(hdr, static_cast<std::uint32_t>(t.type));
        push_u64(hdr, t.offset);
    }
    const std::size_t aligned_hdr = (hdr.size() + 31u) & ~std::size_t{31};
    hdr.resize(aligned_hdr, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::uint64_t written = 0;
    for (const auto& t : tensors) {
        if (t.offset > written) {
            std::vector<char> pad(t.offset - written, 0);
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            written = t.offset;
        }
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size()));
        written += t.data.size();
    }
}

void write_two_layer_moe_gguf(const std::filesystem::path& path,
                              std::string_view arch,
                              std::uint32_t nextn_predict_layers,
                              m1infer::weights::GgmlType trunk_type,
                              std::size_t trunk_tensor_bytes,
                              m1infer::weights::GgmlType last_type,
                              std::size_t last_tensor_bytes) {
    using m1infer::weights::GgufKvType;
    using m1infer::weights::GgmlType;

    auto push_u32 = [](std::vector<std::uint8_t>& b, std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };
    auto push_u64 = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    };
    auto push_str = [&](std::vector<std::uint8_t>& b, std::string_view s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    };
    auto push_kv_str = [&](std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
        push_str(b, k);
        push_u32(b, static_cast<std::uint32_t>(GgufKvType::String));
        push_str(b, v);
    };
    auto push_kv_u32 = [&](std::vector<std::uint8_t>& b, std::string_view k, std::uint32_t v) {
        push_str(b, k);
        push_u32(b, static_cast<std::uint32_t>(GgufKvType::Uint32));
        push_u32(b, v);
    };

    struct MiniTensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::vector<std::uint8_t> data;
        std::uint64_t offset = 0;
    };

    constexpr std::uint32_t kD = 64;
    constexpr std::uint32_t kFF = 64;
    constexpr std::uint32_t kExps = 2;
    std::vector<MiniTensor> tensors;
    tensors.push_back({"token_embd.weight", {kD, kD}, GgmlType::F32,
                       std::vector<std::uint8_t>(kD * kD * 4, 0x11), 0});
    // Layer 0 (trunk).
    tensors.push_back({"blk.0.ffn_gate_exps.weight", {kD, kFF, kExps}, trunk_type,
                       std::vector<std::uint8_t>(trunk_tensor_bytes, 0x21), 0});
    tensors.push_back({"blk.0.ffn_up_exps.weight", {kD, kFF, kExps}, trunk_type,
                       std::vector<std::uint8_t>(trunk_tensor_bytes, 0x22), 0});
    tensors.push_back({"blk.0.ffn_down_exps.weight", {kFF, kD, kExps}, trunk_type,
                       std::vector<std::uint8_t>(trunk_tensor_bytes, 0x23), 0});
    // Layer 1 (trailing layer: nextn MTP when nextn_predict_layers == 1, trunk otherwise).
    tensors.push_back({"blk.1.ffn_gate_exps.weight", {kD, kFF, kExps}, last_type,
                       std::vector<std::uint8_t>(last_tensor_bytes, 0x31), 0});
    tensors.push_back({"blk.1.ffn_up_exps.weight", {kD, kFF, kExps}, last_type,
                       std::vector<std::uint8_t>(last_tensor_bytes, 0x32), 0});
    tensors.push_back({"blk.1.ffn_down_exps.weight", {kFF, kD, kExps}, last_type,
                       std::vector<std::uint8_t>(last_tensor_bytes, 0x33), 0});

    const std::string p = std::string(arch) + ".";
    std::vector<std::uint8_t> hdr;
    push_u32(hdr, 0x46554747u); // GGUF
    push_u32(hdr, 3u);          // version
    push_u64(hdr, tensors.size());
    push_u64(hdr, nextn_predict_layers > 0 ? 6u : 5u);
    push_kv_str(hdr, "general.architecture", arch);
    push_kv_u32(hdr, p + "block_count", 2);
    push_kv_u32(hdr, p + "embedding_length", kD);
    push_kv_u32(hdr, p + "expert_count", kExps);
    push_kv_u32(hdr, p + "expert_feed_forward_length", kFF);
    if (nextn_predict_layers > 0) {
        push_kv_u32(hdr, p + "nextn_predict_layers", nextn_predict_layers);
    }

    std::uint64_t data_cursor = 0;
    for (auto& t : tensors) {
        data_cursor = (data_cursor + 31u) & ~std::uint64_t{31};
        t.offset = data_cursor;
        data_cursor += t.data.size();
        push_str(hdr, t.name);
        push_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) push_u64(hdr, d);
        push_u32(hdr, static_cast<std::uint32_t>(t.type));
        push_u64(hdr, t.offset);
    }
    const std::size_t aligned_hdr = (hdr.size() + 31u) & ~std::size_t{31};
    hdr.resize(aligned_hdr, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::uint64_t written = 0;
    for (const auto& t : tensors) {
        if (t.offset > written) {
            std::vector<char> pad(t.offset - written, 0);
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            written = t.offset;
        }
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size()));
        written += t.data.size();
    }
}

TEST_SUITE("ExpertStreamedModelPool slot_stride") {
    TEST_CASE("trailing nextn MTP layer does not inflate trunk slot_stride") {
        using m1infer::weights::GgmlType;
        // 64 * 64 * 2 elems = 8192 elems = 256 blocks of 32.
        // Q8_0: 34 bytes/block -> 8704 bytes/tensor -> 4352 bytes/expert/proj -> 13056 bytes/expert.
        // F32:  4 bytes/elem   -> 32768 bytes/tensor -> 16384 bytes/expert/proj -> 49152 bytes/expert.
        constexpr std::size_t kQ8Tensor = 256 * 34;
        constexpr std::size_t kF32Tensor = 64 * 64 * 2 * 4;
        constexpr std::uint64_t kExpectedTrunkStride = ((3 * (kQ8Tensor / 2)) + 255u) / 256u * 256u;
        constexpr std::uint64_t kInflatedStride = ((3 * (kF32Tensor / 2)) + 255u) / 256u * 256u;
        REQUIRE(kExpectedTrunkStride < kInflatedStride);

        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_q4_nextn_stride.gguf"};
        write_two_layer_moe_gguf(tmp.path, "qwen4exp", /*nextn_predict_layers=*/1,
                                 GgmlType::Q8_0, kQ8Tensor, GgmlType::F32, kF32Tensor);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(pool.slot_stride_bytes() == kExpectedTrunkStride);
        CHECK(pool.expert_cache().capacity_slots() > (1ULL * MiB) / kInflatedStride);
        // The nextn layer layout is still validated and inspectable.
        const auto nextn_layout = pool.expert_layout(1);
        CHECK(nextn_layout.gate_type == GgmlType::F32);
        CHECK(nextn_layout.down_type == GgmlType::F32);
        CHECK(nextn_layout.down_offset == 2 * (kF32Tensor / 2));

        // Memory Ledger accounting matches the trunk slot stride exactly.
        const std::uint64_t caches_before = ledger.reserved_bytes(LedgerCategory::Caches);
        REQUIRE(pool.expert_cache().insert(expert_key(0, 0)).has_value());
        CHECK(ledger.reserved_bytes(LedgerCategory::Caches) ==
              caches_before + page_align(kExpectedTrunkStride));
        CHECK(pool.resident_bytes() ==
              pool.budget().pinned_bytes + pool.budget().staging_ring_bytes +
                  page_align(pool.expert_cache().resident_bytes()));

        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }

    TEST_CASE("last trunk layer still sizes slot_stride when nextn_predict_layers is 0") {
        using m1infer::weights::GgmlType;
        constexpr std::size_t kQ8Tensor = 256 * 34;
        constexpr std::size_t kF32Tensor = 64 * 64 * 2 * 4;
        constexpr std::uint64_t kExpectedStride = ((3 * (kF32Tensor / 2)) + 255u) / 256u * 256u;

        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_trunk_last_stride.gguf"};
        write_two_layer_moe_gguf(tmp.path, "qwen35moe", /*nextn_predict_layers=*/0,
                                 GgmlType::Q8_0, kQ8Tensor, GgmlType::F32, kF32Tensor);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(pool.slot_stride_bytes() == kExpectedStride);
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }
}

TEST_SUITE("ExpertStreamedModelPool mlock") {
    TEST_CASE("locks pinned dense weights after Memory Ledger reservation and unlocks on unload") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_mlock_ok.gguf"};
        write_minimal_moe_gguf(tmp.path);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        int lock_calls = 0;
        int unlock_calls = 0;
        const void* locked_addr = nullptr;
        std::size_t locked_bytes = 0;
        const void* unlocked_addr = nullptr;
        std::size_t unlocked_bytes = 0;
        std::uint64_t ledger_weights_during_mlock = 0;
        std::vector<std::string> logs;

        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;
        lopts.mlock_fn = [&](const void* addr, std::size_t bytes) {
            ++lock_calls;
            locked_addr = addr;
            locked_bytes = bytes;
            ledger_weights_during_mlock = ledger.reserved_bytes(LedgerCategory::Weights);
            return 0;
        };
        lopts.munlock_fn = [&](const void* addr, std::size_t bytes) {
            ++unlock_calls;
            unlocked_addr = addr;
            unlocked_bytes = bytes;
            return 0;
        };
        lopts.log_fn = [&](std::string_view msg) { logs.emplace_back(msg); };

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(lock_calls == 1);
        CHECK(unlock_calls == 0);
        CHECK(pool.dense_mlocked());
        CHECK(pool.dense_mlocked_bytes() == pool.dense_buffer().size());
        CHECK(locked_addr == pool.dense_buffer().contents());
        CHECK(locked_bytes == pool.dense_buffer().size());
        CHECK(locked_bytes > 0);
        CHECK(ledger_weights_during_mlock == pool.budget().pinned_bytes);
        CHECK(ledger_weights_during_mlock > 0);
        CHECK(logs.empty());

        pool.unload();
        CHECK(unlock_calls == 1);
        CHECK(unlocked_addr == locked_addr);
        CHECK(unlocked_bytes == locked_bytes);
        CHECK_FALSE(pool.dense_mlocked());
        CHECK(pool.dense_mlocked_bytes() == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0);
    }

    TEST_CASE("falls back gracefully and logs diagnostic when mlock is rejected") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_mlock_fail.gguf"};
        write_minimal_moe_gguf(tmp.path);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        int lock_calls = 0;
        int unlock_calls = 0;
        std::vector<std::string> logs;

        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;
        lopts.mlock_fn = [&](const void*, std::size_t) {
            ++lock_calls;
            errno = ENOMEM;
            return -1;
        };
        lopts.munlock_fn = [&](const void*, std::size_t) {
            ++unlock_calls;
            return 0;
        };
        lopts.log_fn = [&](std::string_view msg) { logs.emplace_back(msg); };

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(lock_calls == 1);
        CHECK_FALSE(pool.dense_mlocked());
        CHECK(pool.dense_mlocked_bytes() == 0);
        REQUIRE(logs.size() == 1);
        CHECK(logs[0].find("mlock") != std::string::npos);
        CHECK(logs[0].find("RLIMIT_MEMLOCK") != std::string::npos);

        pool.unload();
        CHECK(unlock_calls == 0);
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0);
    }

    TEST_CASE("never attempts mlock when Memory Ledger rejects the reservation") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_mlock_oom.gguf"};
        write_minimal_moe_gguf(tmp.path);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger tiny_ledger(0.001); // ~1 MiB ceiling: cannot fit pinned + ring + scratch
        int lock_calls = 0;
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;
        lopts.mlock_fn = [&](const void*, std::size_t) {
            ++lock_calls;
            return 0;
        };

        CHECK_THROWS_AS(ExpertStreamedModelPool::load(pack, tiny_ledger, lopts), std::bad_alloc);
        CHECK(lock_calls == 0);
        CHECK(tiny_ledger.reserved_bytes() == 0);
    }

    TEST_CASE("default OS mlock path loads cleanly within the 13.5 GiB ceiling") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_mlock_os.gguf"};
        write_minimal_moe_gguf(tmp.path);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.is_loaded());
        CHECK(ledger.reserved_bytes() <= ledger.ceiling_bytes());
        pool.unload();
        CHECK(ledger.reserved_bytes(LedgerCategory::Weights) == 0);
    }
}

void write_multi_expert_moe_gguf(const std::filesystem::path& path, std::uint32_t layers,
                                 std::uint32_t experts_per_layer) {
    using m1infer::weights::GgmlType;
    constexpr std::uint32_t kD = 16;
    constexpr std::uint32_t kFF = 32;
    const std::size_t gate_bytes = kD * kFF * 4;
    const std::size_t up_bytes = kD * kFF * 4;
    const std::size_t down_bytes = kFF * kD * 4;

    auto push_u32 = [](std::vector<std::uint8_t>& b, std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(v));
    };
    auto push_u64 = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(v));
    };
    auto push_str = [&](std::vector<std::uint8_t>& b, const std::string& s) {
        push_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    };
    auto push_kv_str = [&](std::vector<std::uint8_t>& b, const std::string& k,
                           const std::string& v) {
        push_str(b, k);
        push_u32(b, 8u);
        push_str(b, v);
    };
    auto push_kv_u32 = [&](std::vector<std::uint8_t>& b, const std::string& k, std::uint32_t v) {
        push_str(b, k);
        push_u32(b, 4u);
        push_u32(b, v);
    };

    struct MiniTensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        GgmlType type;
        std::vector<std::uint8_t> data;
        std::uint64_t offset;
    };

    std::vector<MiniTensor> tensors;
    tensors.push_back({"token_embd.weight", {kD, kD}, GgmlType::F32,
                       std::vector<std::uint8_t>(kD * kD * 4, 0x05), 0});
    for (std::uint32_t l = 0; l < layers; ++l) {
        std::vector<std::uint8_t> gate(gate_bytes * experts_per_layer);
        std::vector<std::uint8_t> up(up_bytes * experts_per_layer);
        std::vector<std::uint8_t> down(down_bytes * experts_per_layer);
        for (std::uint32_t e = 0; e < experts_per_layer; ++e) {
            const auto tag = static_cast<std::uint8_t>(0x10 + l * 16 + e);
            std::memset(gate.data() + e * gate_bytes, tag, gate_bytes);
            std::memset(up.data() + e * up_bytes, static_cast<std::uint8_t>(tag ^ 0x55), up_bytes);
            std::memset(down.data() + e * down_bytes, static_cast<std::uint8_t>(tag ^ 0xAA),
                        down_bytes);
        }
        const std::string pfx = "blk." + std::to_string(l) + ".";
        tensors.push_back({pfx + "ffn_gate_exps.weight", {kD, kFF, experts_per_layer},
                           GgmlType::F32, std::move(gate), 0});
        tensors.push_back({pfx + "ffn_up_exps.weight", {kD, kFF, experts_per_layer}, GgmlType::F32,
                           std::move(up), 0});
        tensors.push_back({pfx + "ffn_down_exps.weight", {kFF, kD, experts_per_layer},
                           GgmlType::F32, std::move(down), 0});
    }

    std::vector<std::uint8_t> hdr;
    push_u32(hdr, 0x46554747u);
    push_u32(hdr, 3u);
    push_u64(hdr, tensors.size());
    push_u64(hdr, 5u);
    push_kv_str(hdr, "general.architecture", "qwen35moe");
    push_kv_u32(hdr, "qwen35moe.block_count", layers);
    push_kv_u32(hdr, "qwen35moe.embedding_length", kD);
    push_kv_u32(hdr, "qwen35moe.expert_count", experts_per_layer);
    push_kv_u32(hdr, "qwen35moe.expert_feed_forward_length", kFF);

    std::uint64_t data_cursor = 0;
    for (auto& t : tensors) {
        data_cursor = (data_cursor + 31u) & ~std::uint64_t{31};
        t.offset = data_cursor;
        data_cursor += t.data.size();
        push_str(hdr, t.name);
        push_u32(hdr, static_cast<std::uint32_t>(t.dims.size()));
        for (auto d : t.dims) push_u64(hdr, d);
        push_u32(hdr, static_cast<std::uint32_t>(t.type));
        push_u64(hdr, t.offset);
    }
    const std::size_t aligned_hdr = (hdr.size() + 31u) & ~std::size_t{31};
    hdr.resize(aligned_hdr, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
    std::uint64_t written = 0;
    for (const auto& t : tensors) {
        if (t.offset > written) {
            std::vector<char> pad(t.offset - written, 0);
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            written = t.offset;
        }
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size()));
        written += t.data.size();
    }
}

TEST_SUITE("ExpertStreamedModelPool warm restore") {
    TEST_CASE("retains hot protected experts across unload/reload and ignores invalid entries") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_warm_restore.gguf"};
        write_multi_expert_moe_gguf(tmp.path, /*layers=*/2, /*experts_per_layer=*/4);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 1ULL * MiB;
        lopts.io_workers = 4;

        std::vector<ExpertRef> retained;
        {
            auto pool1 = ExpertStreamedModelPool::load(pack, ledger, lopts);
            REQUIRE(pool1.is_loaded());
            for (const ExpertRef r : {ExpertRef{0, 1}, ExpertRef{1, 2}, ExpertRef{0, 3}}) {
                const auto k = expert_key(r.layer, r.expert_id);
                REQUIRE(pool1.expert_cache().insert(k).has_value());
                REQUIRE(pool1.expert_cache().lookup(k).has_value());
                REQUIRE(pool1.expert_cache().lookup(k).has_value());
            }
            retained = pool1.hot_protected_entries();
            REQUIRE(retained.size() == 3);
            CHECK(retained[0] == ExpertRef{0, 3});
            CHECK(retained[1] == ExpertRef{1, 2});
            CHECK(retained[2] == ExpertRef{0, 1});
            pool1.unload();
        }
        CHECK(ledger.reserved_bytes() == 0);

        auto pool2 = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool2.is_loaded());

        // Mix valid retained entries with invalid/out-of-range and duplicate entries.
        std::vector<ExpertRef> to_warm = retained;
        to_warm.push_back(ExpertRef{99, 0});
        to_warm.push_back(ExpertRef{0, 999});
        to_warm.push_back(retained[0]);

        const std::size_t warmed = pool2.warm_experts(to_warm);
        CHECK(warmed == 3);
        CHECK(pool2.streamer().stats().jobs_completed > 0);

        const std::uint64_t expected_cache_ledger =
            3ULL * static_cast<std::uint64_t>(page_align(pool2.slot_stride_bytes()));
        CHECK(ledger.reserved_bytes(LedgerCategory::Caches) == expected_cache_ledger);

        // Verify hot ordering survived reload and exact expert payloads landed in each slot.
        CHECK(pool2.hot_protected_entries() == retained);
        const auto* cache_base = static_cast<const std::uint8_t*>(
            pool2.expert_cache_buffer().contents());
        for (const auto& r : retained) {
            const auto slot = pool2.expert_cache().peek(expert_key(r.layer, r.expert_id));
            REQUIRE(slot.has_value());
            const auto* ext = pack.find_expert(r.layer, r.expert_id);
            REQUIRE(ext != nullptr);
            const auto* slot_ptr = cache_base + static_cast<std::size_t>(*slot) *
                                                    pool2.slot_stride_bytes();
            const auto tag = static_cast<std::uint8_t>(0x10 + r.layer * 16 + r.expert_id);
            CHECK(slot_ptr[ext->gate_offset] == tag);
            CHECK(slot_ptr[ext->up_offset] == static_cast<std::uint8_t>(tag ^ 0x55));
            CHECK(slot_ptr[ext->down_offset] == static_cast<std::uint8_t>(tag ^ 0xAA));
        }

        pool2.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }

    TEST_CASE("warm_experts bounds admissions to Expert Cache capacity") {
        MlockTempFile tmp{std::filesystem::temp_directory_path() / "m1infer_warm_bounded.gguf"};
        write_multi_expert_moe_gguf(tmp.path, /*layers=*/2, /*experts_per_layer=*/4);
        const auto pack = m1infer::weights::WeightPack::open(tmp.path);

        // Compute stride from a temporary open so we can cap cache to exactly 2 slots.
        const auto* first_ext = pack.find_expert(0, 0);
        REQUIRE(first_ext != nullptr);
        const std::uint64_t slot_stride = (first_ext->payload_size + 255ULL) & ~255ULL;

        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.expert_cache_capacity_bytes_override = 2ULL * slot_stride;
        lopts.io_workers = 4;

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        REQUIRE(pool.expert_cache().capacity_slots() == 2);

        const std::vector<ExpertRef> candidates = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        const std::size_t warmed = pool.warm_experts(candidates);
        CHECK(warmed == 2);
        CHECK(pool.expert_cache().contains(expert_key(0, 0)));
        CHECK(pool.expert_cache().contains(expert_key(0, 1)));
        CHECK_FALSE(pool.expert_cache().contains(expert_key(1, 0)));
        CHECK(ledger.reserved_bytes(LedgerCategory::Caches) ==
              2ULL * static_cast<std::uint64_t>(page_align(pool.slot_stride_bytes())));

        pool.unload();
        CHECK(ledger.reserved_bytes() == 0);
    }
}

TEST_CASE("elastic shared staging pool borrows/returns unpinned slots without duplicate reservation (#340)") {
    MemoryLedger ledger(13.5);
    const std::uint64_t pinned = 2ULL * (1ULL << 30);
    const std::uint64_t slot_bytes = 2ULL * MiB;
    const std::uint32_t n_experts = 256;

    const auto fixed_budget = compute_expert_streamed_budget(
        ledger, pinned, slot_bytes, n_experts,
        kExpertStreamedScratchBytes, kExpertStreamedPrefixCapBytes, /*elastic_staging=*/false);
    const auto elastic_budget = compute_expert_streamed_budget(
        ledger, pinned, slot_bytes, n_experts,
        kExpertStreamedScratchBytes, kExpertStreamedPrefixCapBytes, /*elastic_staging=*/true);

    CHECK_FALSE(fixed_budget.elastic_staging);
    CHECK(elastic_budget.elastic_staging);
    CHECK(fixed_budget.staging_ring_bytes > 0);
    CHECK(elastic_budget.staging_ring_bytes == 0);
    CHECK(elastic_budget.staging_slots_per_side == fixed_budget.staging_slots_per_side);
    // Elastic pool hands the entire staging ring back to the Expert Cache inside the same ceiling.
    CHECK(elastic_budget.expert_cache_capacity_bytes ==
          fixed_budget.expert_cache_capacity_bytes + fixed_budget.staging_ring_bytes);

    // Borrow/return lifecycle with dispatch pinning and ledger hooks.
    ExpertCache cache(6ULL * slot_bytes, slot_bytes);
    std::uint64_t live_slots = 0;
    cache.set_ledger_hooks(
        [&]() { ++live_slots; return true; },
        [&]() { --live_slots; });

    // Fill cache completely (6 experts).
    for (std::uint32_t e = 0; e < 6; ++e) {
        REQUIRE(cache.insert(expert_key(0, e)).has_value());
    }
    CHECK(live_slots == 6);
    CHECK(cache.borrowed_slot_count() == 0);
    CHECK(cache.effective_cache_capacity_slots() == 6);

    // Pin 2 experts inside an active dispatch scope.
    {
        ExpertCache::DispatchScope scope(cache);
        CHECK(cache.lookup(expert_key(0, 4)).has_value());
        CHECK(cache.lookup(expert_key(0, 5)).has_value());

        // Request 5 staging slots: only 4 are unpinned, so pinned {4,5} stay intact.
        const auto borrowed = cache.borrow_staging_slots(5);
        CHECK(borrowed.size() == 4);
        CHECK(cache.borrowed_slot_count() == 4);
        CHECK(cache.effective_cache_capacity_slots() == 2);
        CHECK(cache.contains(expert_key(0, 4)));
        CHECK(cache.contains(expert_key(0, 5)));
        CHECK(live_slots == 2);

        // trim_bytes and clear never disturb borrowed slots.
        (void)cache.trim_bytes(6ULL * slot_bytes);
        cache.clear();
        CHECK(cache.borrowed_slot_count() == 4);
        CHECK(cache.effective_cache_capacity_slots() == 2);

        // Return borrowed slots immediately restores full decode residency.
        cache.return_staging_slots(borrowed);
        CHECK(cache.borrowed_slot_count() == 0);
        CHECK(cache.effective_cache_capacity_slots() == 6);

        // Returning an unborrowed slot throws.
        const std::uint32_t bad = borrowed.front();
        CHECK_THROWS_AS(cache.return_staging_slots(std::span<const std::uint32_t>(&bad, 1)),
                        std::invalid_argument);
    }

    cache.clear();
    CHECK(live_slots == 0);
    CHECK(cache.resident_count() == 0);
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("ExpertStreamedModelPool elastic_staging shares cache_buffer with zero duplicate reservation (#340)") {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "m1infer_elastic_pool_test.gguf";
    write_multi_expert_moe_gguf(tmp_path, /*layers=*/2, /*experts_per_layer=*/4);
    const auto pack = m1infer::weights::WeightPack::open(tmp_path);

    MemoryLedger ledger(13.5);
    ExpertStreamedLoadOptions lopts;
    lopts.scratch_bytes = 1ULL * MiB;
    lopts.prefix_state_cap_bytes = 1ULL * MiB;
    lopts.elastic_staging = true;
    lopts.io_workers = 4;

    auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
    CHECK(pool.elastic_staging());
    CHECK(pool.budget().staging_ring_bytes == 0);
    // Zero separate staging reservation in Scratch.
    CHECK(ledger.reserved_bytes(LedgerCategory::Scratch) == 0);
    // staging_ring_buffer() aliases expert_cache_buffer() (single zero-copy backing pool).
    CHECK(pool.staging_ring_buffer().native_buffer() ==
          pool.expert_cache_buffer().native_buffer());
    CHECK(pool.staging_ring_buffer().size() == pool.expert_cache_buffer().size());

    // Borrow & return staging slots directly from the shared pool.
    const auto borrowed = pool.expert_cache().borrow_staging_slots(2);
    CHECK(borrowed.size() == 2);
    CHECK(pool.expert_cache().borrowed_slot_count() == 2);
    pool.expert_cache().return_staging_slots(borrowed);
    CHECK(pool.expert_cache().borrowed_slot_count() == 0);

    pool.unload();
    CHECK(ledger.reserved_bytes() == 0);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

TEST_CASE("ElasticStagingScope maps double-buffered Mode-A and single-buffered Mode-B slots (#340)") {
    ExpertCache cache(8ULL * 2ULL * MiB, 2ULL * MiB);

    {
        ExpertCache::ElasticStagingScope mode_a(cache, /*requested_per_side=*/3,
                                                /*double_buffered=*/true);
        CHECK(mode_a.active());
        CHECK(mode_a.slots_per_side() == 3);
        CHECK(mode_a.borrowed_count() == 6);
        CHECK(cache.borrowed_slot_count() == 6);
        CHECK(cache.effective_cache_capacity_slots() == 2);
        // Side 0 and side 1 map to disjoint physical slots.
        CHECK(mode_a.physical_slot(0, 0) != mode_a.physical_slot(1, 0));
        CHECK(mode_a.physical_slot(0, 2) != mode_a.physical_slot(1, 2));
        // Move construction transfers ownership cleanly.
        ExpertCache::ElasticStagingScope moved(std::move(mode_a));
        CHECK_FALSE(mode_a.active());
        CHECK(moved.active());
        CHECK(cache.borrowed_slot_count() == 6);
    }
    // Scope exit returns all 6 slots immediately.
    CHECK(cache.borrowed_slot_count() == 0);
    CHECK(cache.effective_cache_capacity_slots() == 8);

    {
        ExpertCache::ElasticStagingScope mode_b(cache, /*requested_per_side=*/2,
                                                /*double_buffered=*/false);
        CHECK(mode_b.active());
        CHECK(mode_b.slots_per_side() == 2);
        CHECK(mode_b.borrowed_count() == 2);
        CHECK(mode_b.physical_slot(0, 0) == mode_b.physical_slot(1, 0));
    }
    CHECK(cache.borrowed_slot_count() == 0);
}

// #359: shared adaptive Mode-A threshold policy. Expected-distinct literals
// below are the closed-form uniform-routing values
// E(T) = N * (1 - (1 - k/N)^T) rounded up, computed independently of the
// implementation (e.g. T=64,N=256,k=8: E=222.44 -> 223).
TEST_CASE("plan_adaptive_mode_a: 256-expert top-8 enforces kModeBMaxTokens=256 floor (#359, #370)") {
    const auto at = [](std::uint32_t t, std::uint32_t max_slots = 256u) {
        return plan_adaptive_mode_a(t, 256u, 8u, max_slots);
    };
    // Threshold metadata is a pure function of (N, k), floored at kModeBMaxTokens
    // on 256+/512-expert models to protect Expert Cache residency on M1.
    CHECK(at(0).threshold_tokens == 256u);
    CHECK(at(4096).threshold_tokens == 256u);

    const auto p0 = at(0);
    CHECK_FALSE(p0.use_mode_a);
    CHECK(p0.expected_distinct_per_layer == 0u);
    CHECK(p0.staging_slots_per_side == 0u);

    const auto p1 = at(1);
    CHECK_FALSE(p1.use_mode_a);
    CHECK(p1.expected_distinct_per_layer == 8u);
    CHECK(p1.staging_slots_per_side == 8u); // Mode-B hard bound min(T*k, N, max)

    const auto p16 = at(16);
    CHECK_FALSE(p16.use_mode_a);
    CHECK(p16.expected_distinct_per_layer == 102u); // E=101.96
    CHECK(p16.staging_slots_per_side == 128u);      // min(16*8, 256, 256)

    const auto p48 = at(48);
    CHECK_FALSE(p48.use_mode_a);
    CHECK(p48.expected_distinct_per_layer == 201u); // E=200.23
    CHECK(p48.staging_slots_per_side == 256u);      // min(48*8, 256, 256)

    CHECK_FALSE(at(50).use_mode_a);
    CHECK(at(50).expected_distinct_per_layer == 204u); // E=203.66

    const auto p51 = at(51);
    CHECK_FALSE(p51.use_mode_a);
    CHECK(p51.expected_distinct_per_layer == 206u); // E=205.30
    CHECK(p51.staging_slots_per_side == 256u);      // Mode-B hard bound

    const auto p64 = at(64);
    CHECK_FALSE(p64.use_mode_a);
    CHECK(p64.expected_distinct_per_layer == 223u); // E=222.44
    CHECK(p64.staging_slots_per_side == 256u);

    CHECK_FALSE(at(128).use_mode_a);
    CHECK(at(128).expected_distinct_per_layer == 252u); // E=251.60
    CHECK(at(128).staging_slots_per_side == 256u);
    CHECK(at(256).use_mode_a);
    CHECK(at(256).expected_distinct_per_layer == 256u);
    CHECK(at(256).staging_slots_per_side == 256u);
    CHECK(at(4096).expected_distinct_per_layer == 256u);
    CHECK(at(1000000u).expected_distinct_per_layer == 256u);
    CHECK(at(1000000u).use_mode_a);

    // Proportional sizing is capped by the staging budget actually available.
    const auto capped_a = at(256, 100u);
    CHECK(capped_a.use_mode_a);
    CHECK(capped_a.expected_distinct_per_layer == 256u);
    CHECK(capped_a.staging_slots_per_side == 100u);
    const auto capped_b = at(16, 50u);
    CHECK_FALSE(capped_b.use_mode_a);
    CHECK(capped_b.staging_slots_per_side == 50u);

    // No staging capacity: Mode-A cannot stream, so it never activates.
    const auto no_slots = at(64, 0u);
    CHECK_FALSE(no_slots.use_mode_a);
    CHECK(no_slots.expected_distinct_per_layer == 223u);
    CHECK(no_slots.staging_slots_per_side == 0u);
    CHECK(no_slots.threshold_tokens == 256u);

    // Expected distinct is monotone non-decreasing in T and bounded by N.
    std::uint32_t prev = 0;
    for (std::uint32_t t = 0; t <= 512u; ++t) {
        const auto p = at(t);
        CHECK(p.expected_distinct_per_layer >= prev);
        CHECK(p.expected_distinct_per_layer <= 256u);
        prev = p.expected_distinct_per_layer;
    }
    // Activation is monotone: once Mode-A engages it stays engaged.
    for (std::uint32_t t = 256u; t <= 512u; ++t) {
        CHECK(at(t).use_mode_a);
    }
}

TEST_CASE("plan_adaptive_mode_a: scales with expert count and top_k (#359)") {
    // Synthetic-runner geometry (N=8, k=2): threshold 6.
    CHECK(plan_adaptive_mode_a(1u, 8u, 2u, 8u).threshold_tokens == 6u);
    CHECK_FALSE(plan_adaptive_mode_a(5u, 8u, 2u, 8u).use_mode_a);
    CHECK(plan_adaptive_mode_a(5u, 8u, 2u, 8u).expected_distinct_per_layer == 7u); // E=6.10
    const auto s6 = plan_adaptive_mode_a(6u, 8u, 2u, 8u);
    CHECK(s6.use_mode_a);
    CHECK(s6.expected_distinct_per_layer == 7u); // E=6.58
    CHECK(s6.staging_slots_per_side == 7u);
    CHECK(plan_adaptive_mode_a(16u, 8u, 2u, 8u).expected_distinct_per_layer == 8u);
    CHECK(plan_adaptive_mode_a(16u, 8u, 2u, 8u).use_mode_a);
    CHECK(plan_adaptive_mode_a(64u, 8u, 2u, 8u).staging_slots_per_side == 8u);
    CHECK(plan_adaptive_mode_a(256u, 8u, 2u, 8u).use_mode_a);

    // Same N/k ratio as 256/8 -> same threshold, half the expected distinct.
    CHECK(plan_adaptive_mode_a(51u, 128u, 4u, 128u).threshold_tokens == 51u);
    CHECK_FALSE(plan_adaptive_mode_a(50u, 128u, 4u, 128u).use_mode_a);
    CHECK(plan_adaptive_mode_a(51u, 128u, 4u, 128u).expected_distinct_per_layer == 103u); // E=102.65

    // top_k=1: density accumulates slowly, threshold is 412.
    CHECK(plan_adaptive_mode_a(64u, 256u, 1u, 256u).threshold_tokens == 412u);
    CHECK_FALSE(plan_adaptive_mode_a(411u, 256u, 1u, 256u).use_mode_a);
    const auto pk1 = plan_adaptive_mode_a(412u, 256u, 1u, 256u);
    CHECK(pk1.use_mode_a);
    CHECK(pk1.expected_distinct_per_layer == 205u); // E=204.96
    CHECK(plan_adaptive_mode_a(64u, 256u, 1u, 256u).expected_distinct_per_layer == 57u); // E=56.73
    CHECK(plan_adaptive_mode_a(64u, 256u, 1u, 256u).staging_slots_per_side == 64u);

    // Larger layer: 512 experts top-8 -> floored at kModeBMaxTokens (256).
    CHECK(plan_adaptive_mode_a(256u, 512u, 8u, 512u).threshold_tokens == 256u);
    CHECK_FALSE(plan_adaptive_mode_a(255u, 512u, 8u, 512u).use_mode_a);
    CHECK(plan_adaptive_mode_a(256u, 512u, 8u, 512u).use_mode_a);

    // top_k >= N: every token routes the whole layer, Mode-A from T=1.
    const auto full = plan_adaptive_mode_a(1u, 16u, 16u, 16u);
    CHECK(full.use_mode_a);
    CHECK(full.threshold_tokens == 1u);
    CHECK(full.expected_distinct_per_layer == 16u);
    CHECK(full.staging_slots_per_side == 16u);
    const auto clamped = plan_adaptive_mode_a(1u, 16u, 32u, 16u);
    CHECK(clamped.use_mode_a);
    CHECK(clamped.expected_distinct_per_layer == 16u);
}

TEST_CASE("plan_adaptive_mode_a: degenerate inputs never activate Mode-A (#359)") {
    // T=0 with a valid geometry still reports the geometry's threshold.
    const auto empty = plan_adaptive_mode_a(0u, 256u, 8u, 256u);
    CHECK_FALSE(empty.use_mode_a);
    CHECK(empty.expected_distinct_per_layer == 0u);
    CHECK(empty.staging_slots_per_side == 0u);
    CHECK(empty.threshold_tokens == 256u);
    for (const auto& p : {plan_adaptive_mode_a(64u, 0u, 8u, 256u),
                          plan_adaptive_mode_a(64u, 256u, 0u, 256u),
                          plan_adaptive_mode_a(0u, 0u, 0u, 0u)}) {
        CHECK_FALSE(p.use_mode_a);
        CHECK(p.expected_distinct_per_layer == 0u);
        CHECK(p.staging_slots_per_side == 0u);
        CHECK(p.threshold_tokens == 0u);
    }
}

TEST_CASE("ElasticStagingScope returns borrowed slots on exception unwind (abort) (#359)") {
    ExpertCache cache(8ULL * 2ULL * MiB, 2ULL * MiB);
    bool caught = false;
    try {
        ExpertCache::ElasticStagingScope scope(cache, /*requested_per_side=*/3,
                                               /*double_buffered=*/true);
        CHECK(cache.borrowed_slot_count() == 6u);
        throw std::runtime_error("simulated mid-prefill abort");
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(cache.borrowed_slot_count() == 0u);
    CHECK(cache.effective_cache_capacity_slots() == 8u);
}

TEST_CASE("plan_pinned_prefix_budget sizes 128K/256K Q8_0 vs Q4_0, fails loud on explicit overflow, clamps implicit") {
    // Qwen3.6 geometry: 10 full-attn layers, 2 KV heads, d=256, 256 tok/page.
    constexpr std::uint64_t q36_q8_page = 10ULL * 2ULL * 256ULL * (512ULL / 32ULL) * 34ULL; // 2,785,280 B
    constexpr std::uint64_t q36_q4_page = 10ULL * 2ULL * 256ULL * (512ULL / 32ULL) * 18ULL; // 1,474,560 B
    constexpr std::uint64_t budget_10g = 10ULL * 1024ULL * 1024ULL * 1024ULL;

    // Default 128K Q8_0: 512 pages + 384 MiB hot checkpoint slice.
    const auto b_128_q8 = plan_pinned_prefix_budget(
        0u, false, 262144u, q36_q8_page, 256u, budget_10g, false);
    CHECK(b_128_q8.effective_context_tokens == 131072u);
    CHECK(b_128_q8.kv_pages == 512u);
    CHECK(b_128_q8.kv_bytes == 512ULL * q36_q8_page);
    CHECK(b_128_q8.checkpoint_slice_bytes == kHotCheckpointSliceBytes);
    CHECK(b_128_q8.total_prefix_cap_bytes >= b_128_q8.kv_bytes + kHotCheckpointSliceBytes);

    // 256K Q4_0 shrinks KV footprint nearly in half vs 256K Q8_0.
    const auto b_256_q8 = plan_pinned_prefix_budget(
        262144u, true, 262144u, q36_q8_page, 256u, budget_10g, false);
    const auto b_256_q4 = plan_pinned_prefix_budget(
        262144u, true, 262144u, q36_q4_page, 256u, budget_10g, true);
    CHECK(b_256_q8.effective_context_tokens == 262144u);
    CHECK(b_256_q4.effective_context_tokens == 262144u);
    CHECK(b_256_q4.kv_bytes < b_256_q8.kv_bytes);
    CHECK(b_256_q8.total_prefix_cap_bytes - b_256_q4.total_prefix_cap_bytes >
          1024ULL * 1024ULL * 1024ULL);

    // Tight budget (1.0 GiB): explicit 128K Q8_0 must throw with --kv-q4 hint.
    constexpr std::uint64_t tight_1g = 1024ULL * 1024ULL * 1024ULL;
    bool threw_with_hint = false;
    try {
        (void)plan_pinned_prefix_budget(131072u, true, 262144u, q36_q8_page, 256u, tight_1g, false);
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        threw_with_hint = (msg.find("--kv-q4") != std::string::npos) &&
                          (msg.find("Max context that fits") != std::string::npos);
    }
    CHECK(threw_with_hint);

    // Same tight budget with implicit default (explicit_ctx=false) safely clamps.
    const auto clamped = plan_pinned_prefix_budget(
        0u, false, 262144u, q36_q8_page, 256u, tight_1g, false);
    CHECK(clamped.effective_context_tokens > 0u);
    CHECK(clamped.effective_context_tokens < 131072u);
    CHECK(clamped.total_prefix_cap_bytes <= tight_1g);
}

TEST_CASE("IQ4_NL on-admission SoA repacking is lossless bit-exact and keeps Memory Ledger exact (#351)") {
    // Round-trip bit-exactness across boundary block counts (including odd and 0).
    for (std::size_t nb : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                           std::size_t{16}, std::size_t{37}, std::size_t{1024}}) {
        std::vector<std::uint8_t> aos(nb * kIq4NlBlockBytes);
        for (std::size_t i = 0; i < aos.size(); ++i) {
            aos[i] = static_cast<std::uint8_t>((i * 73u + 19u) & 0xFFu);
        }
        std::vector<std::uint8_t> soa(aos.size(), 0xAAu);
        repack_iq4_nl_aos_to_soa(aos.data(), soa.data(), nb);

        // Verify split layout: [0, nb*16) = qs, [nb*16, nb*18) = f16 d.
        for (std::size_t b = 0; b < nb; ++b) {
            CHECK(std::memcmp(soa.data() + nb * kIq4NlQsBytes + b * kIq4NlScaleBytes,
                              aos.data() + b * kIq4NlBlockBytes, kIq4NlScaleBytes) == 0);
            CHECK(std::memcmp(soa.data() + b * kIq4NlQsBytes,
                              aos.data() + b * kIq4NlBlockBytes + kIq4NlScaleBytes,
                              kIq4NlQsBytes) == 0);
        }

        std::vector<std::uint8_t> roundtrip(aos.size(), 0x55u);
        repack_iq4_nl_soa_to_aos(soa.data(), roundtrip.data(), nb);
        CHECK(roundtrip == aos);

        std::vector<std::uint8_t> in_place = aos;
        std::vector<std::uint8_t> scratch;
        repack_iq4_nl_slot_matrix_in_place(in_place.data(), in_place.size(), scratch);
        CHECK(in_place == soa);
    }

    // Invalid size throws std::invalid_argument.
    std::vector<std::uint8_t> bad(17u, 0);
    std::vector<std::uint8_t> scratch;
    CHECK_THROWS_AS(repack_iq4_nl_slot_matrix_in_place(bad.data(), bad.size(), scratch),
                    std::invalid_argument);

    // Memory Ledger accounting: zero bytes overhead and exact 0 on unload/clear.
    MemoryLedger ledger(1.0);
    constexpr std::uint64_t kSlotBytes = 16384u; // 1 page
    ExpertCache cache(4ULL * kSlotBytes, kSlotBytes);
    cache.set_ledger_hooks(
        [&]() {
            try {
                ledger.reserve(kSlotBytes, LedgerCategory::Caches);
                return true;
            } catch (const std::bad_alloc&) {
                return false;
            }
        },
        [&]() { ledger.release(kSlotBytes, LedgerCategory::Caches); });

    const auto s0 = cache.insert(expert_key(0, 1));
    const auto s1 = cache.insert(expert_key(0, 2));
    REQUIRE(s0.has_value());
    REQUIRE(s1.has_value());
    CHECK(ledger.reserved_bytes() == 2ULL * kSlotBytes);
    CHECK(cache.resident_bytes() == 2ULL * kSlotBytes);

    cache.clear();
    CHECK(cache.resident_bytes() == 0);
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("IQ4_XS on-admission SoA repacking is lossless bit-exact and keeps Memory Ledger exact (#352)") {
    // Round-trip bit-exactness across boundary block counts (including odd and 0).
    for (std::size_t nb : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                           std::size_t{7}, std::size_t{16}, std::size_t{37}, std::size_t{512}}) {
        std::vector<std::uint8_t> aos(nb * kIq4XsBlockBytes);
        for (std::size_t i = 0; i < aos.size(); ++i) {
            aos[i] = static_cast<std::uint8_t>((i * 97u + 31u) & 0xFFu);
        }
        std::vector<std::uint8_t> soa(aos.size(), 0xAAu);
        repack_iq4_xs_aos_to_soa(aos.data(), soa.data(), nb);

        // Verify split layout: [0, nb*128) = qs, [nb*128, nb*136) = uint2 hdr.
        for (std::size_t b = 0; b < nb; ++b) {
            CHECK(std::memcmp(soa.data() + nb * kIq4XsQsBytes + b * kIq4XsHeaderBytes,
                              aos.data() + b * kIq4XsBlockBytes, kIq4XsHeaderBytes) == 0);
            CHECK(std::memcmp(soa.data() + b * kIq4XsQsBytes,
                              aos.data() + b * kIq4XsBlockBytes + kIq4XsHeaderBytes,
                              kIq4XsQsBytes) == 0);
        }

        std::vector<std::uint8_t> roundtrip(aos.size(), 0x55u);
        repack_iq4_xs_soa_to_aos(soa.data(), roundtrip.data(), nb);
        CHECK(roundtrip == aos);

        std::vector<std::uint8_t> in_place = aos;
        std::vector<std::uint8_t> scratch;
        repack_iq4_xs_slot_matrix_in_place(in_place.data(), in_place.size(), scratch);
        CHECK(in_place == soa);
    }

    // Invalid size throws std::invalid_argument.
    std::vector<std::uint8_t> bad(135u, 0);
    std::vector<std::uint8_t> scratch;
    CHECK_THROWS_AS(repack_iq4_xs_slot_matrix_in_place(bad.data(), bad.size(), scratch),
                    std::invalid_argument);

    // Memory Ledger accounting: zero bytes overhead and exact 0 on unload/clear.
    MemoryLedger ledger(1.0);
    constexpr std::uint64_t kSlotBytes = 16384u; // 1 page
    ExpertCache cache(4ULL * kSlotBytes, kSlotBytes);
    cache.set_ledger_hooks(
        [&]() {
            try {
                ledger.reserve(kSlotBytes, LedgerCategory::Caches);
                return true;
            } catch (const std::bad_alloc&) {
                return false;
            }
        },
        [&]() { ledger.release(kSlotBytes, LedgerCategory::Caches); });

    const auto s0 = cache.insert(expert_key(0, 1));
    const auto s1 = cache.insert(expert_key(0, 2));
    REQUIRE(s0.has_value());
    REQUIRE(s1.has_value());
    CHECK(ledger.reserved_bytes() == 2ULL * kSlotBytes);
    CHECK(cache.resident_bytes() == 2ULL * kSlotBytes);

    cache.clear();
    CHECK(cache.resident_bytes() == 0);
    CHECK(ledger.reserved_bytes() == 0);
}

TEST_CASE("repack_staging_slot_soa bounds-checks and leaves Memory Ledger unchanged (#366)") {
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "m1infer_staging_soa_test_366.gguf";
    write_multi_expert_moe_gguf(tmp_path, /*layers=*/2, /*experts_per_layer=*/4);
    const auto pack = m1infer::weights::WeightPack::open(tmp_path);

    for (bool elastic : {false, true}) {
        MemoryLedger ledger(13.5);
        ExpertStreamedLoadOptions lopts;
        lopts.scratch_bytes = 1ULL * MiB;
        lopts.prefix_state_cap_bytes = 1ULL * MiB;
        lopts.elastic_staging = elastic;
        lopts.enable_soa_repack = true;
        lopts.io_workers = 2;

        auto pool = ExpertStreamedModelPool::load(pack, ledger, lopts);
        const std::uint64_t reserved_before = ledger.reserved_bytes();
        // Out-of-range layer and out-of-range offset return false safely.
        CHECK_FALSE(pool.repack_staging_slot_soa(999u, 0u, 0u));
        CHECK_FALSE(pool.repack_staging_slot_soa(0u, 0u, pool.staging_ring_buffer().size()));
        CHECK_FALSE(pool.repack_staging_slot_soa(0u, 0u, 0u)); // F32/non-IQ4 mock experts
        CHECK(ledger.reserved_bytes() == reserved_before);
        pool.unload();
        CHECK(ledger.reserved_bytes() == 0u);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

TEST_CASE("should_repack_mode_a_staging_soa gates staging repack on chunk size >= 512 (#373)") {
    static_assert(kModeAStagingSoAMinTokens == 512u);
    static_assert(!should_repack_mode_a_staging_soa(true, true, 0u));
    static_assert(!should_repack_mode_a_staging_soa(true, true, 64u));
    static_assert(!should_repack_mode_a_staging_soa(true, true, 256u));
    static_assert(!should_repack_mode_a_staging_soa(true, true, 511u));
    static_assert(should_repack_mode_a_staging_soa(true, true, 512u));
    static_assert(should_repack_mode_a_staging_soa(true, true, 1024u));
    static_assert(!should_repack_mode_a_staging_soa(false, true, 512u));
    static_assert(!should_repack_mode_a_staging_soa(true, false, 1024u));
    static_assert(!should_repack_mode_a_staging_soa(false, false, 4096u));

    CHECK_FALSE(should_repack_mode_a_staging_soa(true, true, 256u));
    CHECK_FALSE(should_repack_mode_a_staging_soa(true, true, 511u));
    CHECK(should_repack_mode_a_staging_soa(true, true, 512u));
    CHECK(should_repack_mode_a_staging_soa(true, true, 4096u));
    CHECK_FALSE(should_repack_mode_a_staging_soa(false, true, 512u));
    CHECK_FALSE(should_repack_mode_a_staging_soa(true, false, 512u));
}

TEST_CASE("compute_router_topk_into matches reference across shapes, ties, and renorm (#376)") {
    auto ref_topk = [](std::span<const float> logits, std::uint32_t top_k, bool renormalize) {
        const std::size_t n = logits.size();
        const std::uint32_t k = std::min<std::uint32_t>(top_k, static_cast<std::uint32_t>(n));
        float max_l = logits[0];
        for (float v : logits) max_l = std::max(max_l, v);
        std::vector<float> probs(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            probs[i] = static_cast<float>(std::exp(static_cast<double>(logits[i] - max_l)));
            sum += probs[i];
        }
        std::vector<std::uint32_t> order(n);
        for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::uint32_t>(i);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                          [&](std::uint32_t a, std::uint32_t b) {
                              return probs[a] != probs[b] ? probs[a] > probs[b] : a < b;
                          });
        RouterTopK out;
        out.ids.resize(k);
        out.weights.resize(k);
        double topk_sum = 0.0;
        for (std::uint32_t i = 0; i < k; ++i) {
            out.ids[i] = order[i];
            out.weights[i] = static_cast<float>(probs[order[i]] / sum);
            topk_sum += out.weights[i];
        }
        if (renormalize && topk_sum > 0.0) {
            for (float& w : out.weights) w = static_cast<float>(w / topk_sum);
        }
        return out;
    };

    // Random-like logits for n=256 and n=512 with k=8, both renormalize modes.
    for (std::uint32_t n : {256u, 512u}) {
        std::vector<float> logits(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            logits[i] = std::sin(static_cast<float>(i) * 1.37f) * 4.5f +
                        std::cos(static_cast<float>(i) * 0.29f) * 2.0f;
        }
        for (bool renorm : {false, true}) {
            const auto expected = ref_topk(logits, 8u, renorm);
            std::uint32_t got_ids[8]{};
            float got_ws[8]{};
            const std::uint32_t written =
                compute_router_topk_into(logits, 8u, renorm, got_ids, got_ws);
            REQUIRE(written == 8u);
            double wsum = 0.0;
            for (std::uint32_t i = 0; i < 8u; ++i) {
                CHECK(got_ids[i] == expected.ids[i]);
                CHECK(got_ws[i] == doctest::Approx(expected.weights[i]).epsilon(1e-6));
                wsum += got_ws[i];
            }
            if (renorm) {
                CHECK(wsum == doctest::Approx(1.0).epsilon(1e-6));
            }
        }
    }

    // Exact ties break by smaller expert index.
    std::vector<float> tied(32, 1.0f);
    tied[5] = 3.0f;
    tied[12] = 3.0f;
    tied[20] = 3.0f;
    tied[2] = 2.0f;
    tied[19] = 2.0f;
    std::uint32_t tied_ids[4]{};
    float tied_ws[4]{};
    REQUIRE(compute_router_topk_into(tied, 4u, true, tied_ids, tied_ws) == 4u);
    CHECK(tied_ids[0] == 5u);
    CHECK(tied_ids[1] == 12u);
    CHECK(tied_ids[2] == 20u);
    CHECK(tied_ids[3] == 2u);

    // k > 16 fallback matches reference.
    std::vector<float> wide(64);
    for (std::uint32_t i = 0; i < 64u; ++i) wide[i] = static_cast<float>((i * 17u) % 64u) * 0.1f;
    const auto exp_wide = ref_topk(wide, 20u, true);
    const auto got_wide = compute_router_topk(wide, 20u, true);
    REQUIRE(got_wide.ids == exp_wide.ids);
    for (std::size_t i = 0; i < 20; ++i) {
        CHECK(got_wide.weights[i] == doctest::Approx(exp_wide.weights[i]).epsilon(1e-6));
    }
}

TEST_SUITE("ExpertResidency") {
    TEST_CASE("Mode-A prefill streams misses through staging ring without evicting protected entries") {
        // 8 slots of 1 MiB. Seed 4 hot protected experts (0..3).
        ExpertCache cache(8ULL * MiB, MiB);
        ExpertResidency residency(cache, /*elastic_staging=*/false);

        const std::vector<std::uint32_t> hot = {0, 1, 2, 3};
        // First Mode-B pass admits them; repeated hits promote to protected segment.
        for (int round = 0; round < 4; ++round) {
            auto s = residency.place_layer({
                .layer = 0,
                .routed_experts = hot,
                .mode = PlacementMode::ModeBDecode,
                .verify_policy = VerifyAdmissionPolicy::AdmitAll,
                .ring_slots = 0,
            });
            CHECK(s.dispatch_pinned());
        }
        REQUIRE(residency.hot_protected_entries().size() == 4u);
        const auto stats_before = residency.stats();
        const auto resident_before = residency.resident_count();

        // Large Mode-A prefill touches 2 hot experts + 12 cold experts (in two waves of 6).
        const std::vector<std::uint32_t> wave1 = {0, 2, 10, 11, 12, 13, 14, 15};
        const std::vector<std::uint32_t> wave2 = {1, 3, 20, 21, 22, 23, 24, 25};

        auto p1 = residency.place_layer({
            .layer = 0,
            .routed_experts = wave1,
            .mode = PlacementMode::ModeAPrefill,
            .ring_slots = 6,
        });
        CHECK_FALSE(p1.dispatch_pinned());
        CHECK(p1.cache_hits == 2u);
        CHECK(p1.staging_misses == 6u);
        CHECK(p1.admitted_count == 0u);
        REQUIRE(p1.misses.size() == 6u);
        for (std::size_t i = 0; i < p1.misses.size(); ++i) {
            CHECK(p1.misses[i].pool_id == 1u);
            CHECK(p1.misses[i].slot_index == static_cast<std::uint32_t>(i));
        }

        auto p2 = residency.place_layer({
            .layer = 0,
            .routed_experts = wave2,
            .mode = PlacementMode::ModeAPrefill,
            .ring_slots = 6,
        });
        CHECK(p2.cache_hits == 2u);
        CHECK(p2.staging_misses == 6u);
        CHECK(p2.admitted_count == 0u);

        // No protected entry evicted, no new inserts performed.
        CHECK(residency.resident_count() == resident_before);
        CHECK(residency.stats().inserts == stats_before.inserts);
        CHECK(residency.stats().evictions == stats_before.evictions);
        for (const std::uint32_t id : hot) {
            CHECK(cache.contains(expert_key(0, id)));
        }

        // Throws when misses exceed available staging ring slots.
        const std::vector<std::uint32_t> overflow_route = {30, 31, 32, 33};
        CHECK_THROWS_AS(residency.place_layer({
                            .layer = 0,
                            .routed_experts = overflow_route,
                            .mode = PlacementMode::ModeAPrefill,
                            .ring_slots = 2,
                        }),
                        std::invalid_argument);
    }

    TEST_CASE("Mode-B decode and verify_batch admit consistently and track hit-rate accurately") {
        ExpertCache cache(8ULL * MiB, MiB);
        ExpertResidency residency(cache, /*elastic_staging=*/false);

        // 1) Initial Mode-B decode: 4 misses, all admitted into Expert Cache.
        const std::vector<std::uint32_t> decode_route = {1, 2, 3, 4, 2, 3}; // dupes deduped
        {
            auto s = residency.place_layer({
                .layer = 2,
                .routed_experts = decode_route,
                .mode = PlacementMode::ModeBDecode,
                .verify_policy = VerifyAdmissionPolicy::AdmitAll,
            });
            CHECK(s.dispatch_pinned());
            CHECK(s.cache_hits == 0u);
            CHECK(s.cache_misses == 4u);
            CHECK(s.admitted_count == 4u);
            CHECK(s.misses.size() == 4u);
            for (const auto& m : s.misses) {
                CHECK(m.pool_id == 0u);
            }
        }
        CHECK(residency.stats().hits == 0u);
        CHECK(residency.stats().misses == 4u);
        CHECK(residency.stats().inserts == 4u);
        CHECK(residency.stats().hit_rate() == doctest::Approx(0.0));

        // 2) Second Mode-B decode: 2 hits (1, 2), 2 misses (5, 6). Hit rate = 2 / 8 = 0.25.
        {
            const std::vector<std::uint32_t> route2 = {1, 2, 5, 6};
            auto s = residency.place_layer({
                .layer = 2,
                .routed_experts = route2,
                .mode = PlacementMode::ModeBDecode,
                .verify_policy = VerifyAdmissionPolicy::AdmitAll,
            });
            CHECK(s.cache_hits == 2u);
            CHECK(s.cache_misses == 2u);
            CHECK(s.admitted_count == 2u);
        }
        CHECK(residency.stats().hits == 2u);
        CHECK(residency.stats().misses == 6u);
        CHECK(residency.stats().hit_rate() == doctest::Approx(2.0 / 8.0));

        // 3) ReadOnlyNoAdmit verify_batch: hits/misses recorded via probe, no inserts.
        {
            const std::vector<std::uint32_t> route3 = {1, 9, 10};
            auto s = residency.place_layer({
                .layer = 2,
                .routed_experts = route3,
                .mode = PlacementMode::ModeBVerify,
                .verify_policy = VerifyAdmissionPolicy::ReadOnlyNoAdmit,
                .ring_slots = 4,
            });
            CHECK(s.dispatch_pinned());
            CHECK(s.cache_hits == 1u);
            CHECK(s.cache_misses == 2u);
            CHECK(s.staging_misses == 2u);
            CHECK(s.admitted_count == 0u);
            CHECK_FALSE(cache.contains(expert_key(2, 9)));
            CHECK_FALSE(cache.contains(expert_key(2, 10)));
        }
        CHECK(residency.stats().hits == 3u);
        CHECK(residency.stats().misses == 8u);
        CHECK(residency.stats().inserts == 6u);

        // 4) AnchorOnly verify_batch: anchor (11) admits, draft-only (12) routes to staging.
        {
            const std::vector<std::uint32_t> anchors = {11};
            const std::vector<std::uint32_t> route4 = {11, 12};
            auto s = residency.place_layer({
                .layer = 2,
                .routed_experts = route4,
                .mode = PlacementMode::ModeBVerify,
                .verify_policy = VerifyAdmissionPolicy::AnchorOnly,
                .anchor_experts = anchors,
                .ring_slots = 4,
            });
            CHECK(s.cache_hits == 0u);
            CHECK(s.cache_misses == 2u);
            CHECK(s.admitted_count == 1u);
            CHECK(s.staging_misses == 1u);
            CHECK(cache.contains(expert_key(2, 11)));
            CHECK_FALSE(cache.contains(expert_key(2, 12)));
        }

        // 5) admit_accepted with max_new_admissions cap admits only 1 of 2 new experts.
        const std::vector<std::uint32_t> accepted_ids = {12, 13};
        const std::size_t added = residency.admit_accepted(2, accepted_ids, /*max_new_admissions=*/1);
        CHECK(added == 1u);
        CHECK(cache.contains(expert_key(2, 12)));
        CHECK_FALSE(cache.contains(expert_key(2, 13)));
    }

    TEST_CASE("16 KiB-aligned Weight Pack slot stride validated across heterogeneous extents") {
        using m1infer::weights::ExpertExtent;
        using m1infer::weights::kWeightPackPageSize;

        auto make_extent = [](std::uint32_t layer, std::uint32_t eid, std::uint64_t payload,
                              std::uint64_t aligned, bool fused = false) {
            ExpertExtent e;
            e.layer = layer;
            e.expert_id = eid;
            e.payload_size = payload;
            e.aligned_size = aligned;
            e.is_fused_gate_up = fused;
            if (fused) {
                e.gate_offset = 0;
                e.gate_size = static_cast<std::uint32_t>((payload / 2) & ~1ULL);
                e.up_offset = 0;
                e.up_size = 0;
                e.down_offset = e.gate_size;
                e.down_size = static_cast<std::uint32_t>(payload - e.gate_size);
            } else {
                const std::uint32_t third = static_cast<std::uint32_t>(payload / 3);
                e.gate_offset = 0;
                e.gate_size = third;
                e.up_offset = third;
                e.up_size = third;
                e.down_offset = 2 * third;
                e.down_size = static_cast<std::uint32_t>(payload - 2 * third);
            }
            return e;
        };

        // Heterogeneous trunk layers (layer 0 small, layer 1 larger) + trailing nextn layer 2.
        const std::vector<ExpertExtent> extents = {
            make_extent(0, 0, 30000, 2 * kWeightPackPageSize),
            make_extent(1, 0, 50000, 4 * kWeightPackPageSize, /*fused=*/true),
            make_extent(2, 0, 100000, 8 * kWeightPackPageSize), // nextn layer excluded from trunk
        };

        const auto res = compute_expert_slot_stride(extents, /*is_m1pack=*/true, /*trunk_layers=*/2);
        CHECK(res.slot_stride_bytes == 4 * kWeightPackPageSize);
        CHECK(res.slot_stride_bytes % kWeightPackPageSize == 0);
        CHECK(res.max_extent_bytes == 4 * kWeightPackPageSize);
        CHECK(res.trunk_layers == 2u);
        CHECK(res.validated_extents == 3u);
        // Every trunk extent fits inside slot_stride_bytes with zero pread overflow.
        for (const auto& e : extents) {
            if (e.layer < res.trunk_layers) {
                CHECK(e.aligned_size <= res.slot_stride_bytes);
                CHECK(e.payload_size <= res.slot_stride_bytes);
            }
        }

        // Unaligned .m1pack extent rejected.
        auto bad_align = extents;
        bad_align[0].aligned_size = 30000;
        CHECK_THROWS_AS(compute_expert_slot_stride(bad_align, true, 2), std::runtime_error);

        // aligned_size < payload_size rejected (would overflow pread).
        auto bad_short = extents;
        bad_short[1].aligned_size = 2 * kWeightPackPageSize;
        CHECK_THROWS_AS(compute_expert_slot_stride(bad_short, true, 2), std::runtime_error);

        // uint32 wraparound offset+size overflow rejected via uint64 math.
        auto bad_overflow = extents;
        bad_overflow[0].gate_offset = 0xfffffff0u;
        bad_overflow[0].gate_size = 0x20u;
        CHECK_THROWS_AS(compute_expert_slot_stride(bad_overflow, true, 2), std::runtime_error);

        // Odd fused gate_up slice rejected.
        auto bad_fused = extents;
        bad_fused[1].gate_size += 1u;
        bad_fused[1].down_offset += 1u;
        bad_fused[1].down_size -= 1u;
        CHECK_THROWS_AS(compute_expert_slot_stride(bad_fused, true, 2), std::runtime_error);
    }

    TEST_CASE("trim_bytes releases unpinned memory without corrupting active dispatch or staging scopes") {
        ExpertCache cache(10ULL * MiB, MiB);
        ExpertResidency residency(cache, /*elastic_staging=*/true);

        // Fill all 10 slots with experts 0..9.
        const std::vector<std::uint32_t> fill_ids = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        residency.place_layer({
            .layer = 0,
            .routed_experts = fill_ids,
            .mode = PlacementMode::ModeBDecode,
        });
        REQUIRE(residency.resident_count() == 10u);

        // Open an active dispatch scope pinning experts 0, 1, 2.
        const std::vector<std::uint32_t> pin_ids = {0, 1, 2};
        auto active_scope = residency.place_layer({
            .layer = 0,
            .routed_experts = pin_ids,
            .mode = PlacementMode::ModeBDecode,
        });
        REQUIRE(active_scope.dispatch_pinned());

        // Borrow 2 elastic staging slots per side (4 total); pinned experts must stay intact.
        auto staging = residency.borrow_staging(/*requested_per_side=*/2, /*double_buffered=*/true);
        CHECK(staging.active());
        CHECK(staging.borrowed_count() == 4u);
        CHECK(residency.borrowed_slot_count() == 4u);
        CHECK(residency.effective_cache_capacity_slots() == 6u);

        // Under ADR-0009 pressure, trim everything possible: pinned experts 0, 1, 2 must survive.
        const std::uint64_t evicted = residency.trim_bytes(10ULL * MiB);
        CHECK(evicted == 3ULL * MiB); // 10 - 4 borrowed - 3 pinned = 3 evicted
        CHECK(cache.contains(expert_key(0, 0)));
        CHECK(cache.contains(expert_key(0, 1)));
        CHECK(cache.contains(expert_key(0, 2)));
        CHECK(residency.stats().trims == 1u);

        // Releasing staging scope returns borrowed slots cleanly.
        staging.release();
        CHECK_FALSE(staging.active());
        CHECK(residency.borrowed_slot_count() == 0u);
        CHECK(residency.effective_cache_capacity_slots() == 10u);

        // Releasing active dispatch scope allows remaining pinned slots to be trimmed cleanly.
        active_scope.release();
        CHECK_FALSE(active_scope.dispatch_pinned());
        const std::uint64_t evicted_after = residency.trim_bytes(10ULL * MiB);
        CHECK(evicted_after == 3ULL * MiB);
        CHECK(residency.resident_count() == 0u);
    }

    TEST_CASE("ModeAPrefill overflow_to_cache, admit_accepted_with_slots, peek_slot, and touch_resident") {
        ExpertCache cache(4ULL * MiB, MiB);
        ExpertResidency residency(cache);

        // Pre-warm expert 0 in cache.
        const std::vector<std::uint32_t> seed = {0};
        residency.place_layer({
            .layer = 1,
            .routed_experts = seed,
            .mode = PlacementMode::ModeBDecode,
        });
        CHECK(residency.peek_slot(1, 0).has_value());
        CHECK_FALSE(residency.peek_slot(1, 99).has_value());

        // ModeAPrefill with ring_slots=1 and overflow_to_cache=true:
        // expert 0 is a peek hit (pool 0, pinned), expert 1 goes to ring (pool 1),
        // expert 2 overflows into Expert Cache (pool 0, newly_admitted).
        const std::vector<std::uint32_t> routed = {0, 1, 2};
        auto scope = residency.place_layer({
            .layer = 1,
            .routed_experts = routed,
            .mode = PlacementMode::ModeAPrefill,
            .ring_slots = 1,
            .allow_admission = true,
            .overflow_to_cache = true,
        });
        REQUIRE(scope.placements.size() == 3u);
        CHECK(scope.dispatch_pinned());
        CHECK(scope.cache_hits == 1u);
        CHECK(scope.staging_misses == 1u);
        CHECK(scope.admitted_count == 1u);
        CHECK(scope.placements[0].expert_id == 0u);
        CHECK(scope.placements[0].pool_id == 0u);
        CHECK(scope.placements[1].expert_id == 1u);
        CHECK(scope.placements[1].pool_id == 1u);
        CHECK(scope.placements[2].expert_id == 2u);
        CHECK(scope.placements[2].pool_id == 0u);
        CHECK(scope.placements[2].newly_admitted);
        CHECK(residency.peek_slot(1, 2).has_value());
        scope.release();

        // admit_accepted_with_slots returns newly admitted slot assignments and skips resident ones.
        const std::vector<std::uint32_t> accepted = {2, 3, 4};
        const auto loads = residency.admit_accepted_with_slots(1, accepted, /*max_new_admissions=*/1);
        REQUIRE(loads.size() == 1u);
        CHECK(loads[0].expert_id == 3u);
        CHECK(loads[0].pool_id == 0u);
        CHECK(residency.peek_slot(1, 3) == loads[0].slot_index);
        CHECK_FALSE(residency.peek_slot(1, 4).has_value());

        // touch_resident promotes resident experts and never inserts missing ones.
        const std::uint64_t inserts_before = residency.stats().inserts;
        CHECK(residency.touch_resident(1, 3));
        CHECK_FALSE(residency.touch_resident(1, 4));
        CHECK(residency.stats().inserts == inserts_before);
        CHECK_FALSE(residency.peek_slot(1, 4).has_value());
    }
}

} // namespace
