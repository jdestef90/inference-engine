// Unit tests for the unified MoE runner telemetry and Memory Ledger snapshot
// struct (tickets #415, #408).
//
// Pure-CPU: no Metal, server, or CLI dependencies.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/moe_runner_snapshot.hpp>

using namespace m1infer::core;

TEST_CASE("default-initialized snapshot is zeroed and satisfies invariants") {
    const MoeRunnerSnapshot snap{};

    CHECK(snap.scratch_bytes == 0);
    CHECK(snap.total_scratch_bytes() == 0);

    CHECK(snap.budget.ceiling_bytes == 0);
    CHECK(snap.budget.pinned_bytes == 0);
    CHECK(snap.budget.staging_ring_bytes == 0);
    CHECK(snap.budget.staging_slots_per_side == 0);
    CHECK(snap.budget.scratch_bytes == 0);
    CHECK(snap.budget.prefix_state_cap_bytes == 0);
    CHECK(snap.budget.expert_cache_capacity_bytes == 0);
    CHECK(snap.budget.slot_bytes == 0);
    CHECK_FALSE(snap.budget.elastic_staging);

    CHECK(snap.ledger.total_reserved_bytes() == 0);
    CHECK(snap.ledger.total_reservation_count() == 0);

    CHECK(snap.expert_cache.hits == 0);
    CHECK(snap.expert_cache.misses == 0);
    CHECK(snap.expert_cache.inserts == 0);
    CHECK(snap.expert_cache.evictions == 0);
    CHECK(snap.expert_cache.trims == 0);
    CHECK(snap.expert_cache.hit_rate() == doctest::Approx(0.0));

    CHECK(snap.expert_streamer.jobs_completed == 0);
    CHECK(snap.expert_streamer.bytes_completed == 0);

    CHECK(snap.io_drains == 0);
    CHECK(snap.io_blocking_drains == 0);
    CHECK(snap.deferred_miss_passes == 0);
    CHECK(snap.deferred_miss_fallbacks == 0);
    CHECK(snap.mode_b_split_wave_dispatches == 0);
    CHECK(snap.mode_a_staging_soa_dispatches == 0);
    CHECK(snap.mode_a_staging_aos_dispatches == 0);
    CHECK(snap.verify_command_buffers == 0);
    CHECK(snap.last_verify_union_unique == 0);

    CHECK_FALSE(snap.gemma4.has_value());
    CHECK_FALSE(snap.qwen35.has_value());
    CHECK_FALSE(snap.qwen4exp.has_value());

    CHECK(snap.invariants_ok());
}

TEST_CASE("ledger usage helper sums bytes and reservation counts across categories") {
    MoeRunnerSnapshot snap{};
    snap.ledger.weights = {.reserved_bytes = 4096, .reservation_count = 2};
    snap.ledger.caches = {.reserved_bytes = 8192, .reservation_count = 1};
    snap.ledger.scratch = {.reserved_bytes = 2048, .reservation_count = 3};
    snap.ledger.prefix_state = {.reserved_bytes = 1024, .reservation_count = 4};

    CHECK(snap.ledger.total_reserved_bytes() == 15360);
    CHECK(snap.ledger.total_reservation_count() == 10);
}

TEST_CASE("invariant check rejects impossible drain, fallback, and budget states") {
    MoeRunnerSnapshot valid{};
    valid.budget.ceiling_bytes = 10000;
    valid.budget.pinned_bytes = 2000;
    valid.budget.staging_ring_bytes = 1000;
    valid.budget.scratch_bytes = 1500;
    valid.budget.prefix_state_cap_bytes = 2000;
    valid.budget.expert_cache_capacity_bytes = 3500;
    valid.ledger.weights = {.reserved_bytes = 2000, .reservation_count = 1};
    valid.ledger.scratch = {.reserved_bytes = 1500, .reservation_count = 1};
    valid.io_drains = 5;
    valid.io_blocking_drains = 2;
    valid.deferred_miss_passes = 4;
    valid.deferred_miss_fallbacks = 1;
    CHECK(valid.invariants_ok());

    SUBCASE("blocking drains exceed total drains") {
        auto bad = valid;
        bad.io_blocking_drains = 6;
        CHECK_FALSE(bad.invariants_ok());
    }

    SUBCASE("deferred miss fallbacks exceed passes") {
        auto bad = valid;
        bad.deferred_miss_fallbacks = 5;
        CHECK_FALSE(bad.invariants_ok());
    }

    SUBCASE("ledger reserved bytes exceed budget ceiling") {
        auto bad = valid;
        bad.ledger.caches.reserved_bytes = 7000;
        CHECK_FALSE(bad.invariants_ok());
    }

    SUBCASE("budget partition exceeds ceiling") {
        auto bad = valid;
        bad.budget.expert_cache_capacity_bytes = 4000;
        CHECK_FALSE(bad.invariants_ok());
    }
}

TEST_CASE("reused stats types preserve cache hit rate and streamer counters") {
    MoeRunnerSnapshot snap{};
    snap.expert_cache.hits = 75;
    snap.expert_cache.misses = 25;
    snap.expert_cache.inserts = 30;
    snap.expert_cache.evictions = 5;
    snap.expert_cache.trims = 1;
    snap.expert_streamer.jobs_completed = 12;
    snap.expert_streamer.bytes_completed = 12ULL * 1024ULL * 1024ULL;

    CHECK(snap.expert_cache.hit_rate() == doctest::Approx(0.75));
    CHECK(snap.expert_streamer.jobs_completed == 12);
    CHECK(snap.expert_streamer.bytes_completed == 12ULL * 1024ULL * 1024ULL);
}

TEST_CASE("family-specific optional diagnostics are isolated and included in scratch totals") {
    MoeRunnerSnapshot snap{};
    snap.scratch_bytes = 1000;
    CHECK(snap.total_scratch_bytes() == 1000);

    snap.gemma4 = Gemma4MoeDiagnostics{.verify_routed_tokens = 4};
    REQUIRE(snap.gemma4.has_value());
    CHECK(snap.gemma4->verify_routed_tokens == 4);
    CHECK_FALSE(snap.qwen35.has_value());
    CHECK_FALSE(snap.qwen4exp.has_value());
    CHECK(snap.total_scratch_bytes() == 1000);

    snap.qwen35 = Qwen35MoeDiagnostics{.replay_rollback_storage_bytes = 2048};
    REQUIRE(snap.qwen35.has_value());
    CHECK(snap.qwen35->replay_rollback_storage_bytes == 2048);
    CHECK(snap.total_scratch_bytes() == 1000);

    Qwen4ExpDiagnostics q4{};
    q4.ple_owned_weight_bytes = 500;
    q4.ssm_owned_scratch_bytes = 100;
    q4.attn_owned_scratch_bytes = 200;
    q4.gdn_owned_conv_scratch_bytes = 300;
    q4.slot_table_gpu_bytes = 64;
    q4.deferred_router_bytes = 32;
    q4.ple_prefill_staging_reserved_bytes = 400;
    q4.ple_prefill_staging_allocations = 2;
    q4.async_ple_gather_jobs = 7;
    q4.ple_gather_sync_waits = 1;
    q4.hc_buffer_count = 3;
    q4.indexer_buffer_count = 5;
    q4.all_experts_resident = true;
    snap.qwen4exp = q4;

    REQUIRE(snap.qwen4exp.has_value());
    CHECK(snap.qwen4exp->total_owned_scratch_bytes() == 600);
    CHECK(snap.total_scratch_bytes() == 2000);
    CHECK(snap.qwen4exp->ple_owned_weight_bytes == 500);
    CHECK(snap.qwen4exp->all_experts_resident);
}
