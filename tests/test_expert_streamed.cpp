#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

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
        CHECK(b.scratch_bytes >= 340ULL * MiB);
        CHECK(b.scratch_bytes <= 370ULL * MiB);
        CHECK(b.staging_ring_bytes >= 700ULL * MiB);
        CHECK(b.staging_ring_bytes <= 832ULL * MiB);
        CHECK(b.staging_slots_per_side == 256);
        CHECK(b.staging_ring_bytes == 2ULL * 256ULL * slot);
        CHECK(b.expert_cache_capacity_bytes >= 8300ULL * MiB);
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

} // namespace
