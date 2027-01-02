#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_pool.hpp>
#include <m1infer/core/prefix_state.hpp>
#include <m1infer/core/qwen4exp_prefix.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace m1infer::core;

struct TempDir {
    std::filesystem::path path;

    explicit TempDir(const char* prefix) {
        static std::uint64_t counter = 0;
        path = std::filesystem::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(getpid()) + "_" +
                std::to_string(++counter));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::int32_t> make_tokens(std::uint32_t count, std::int32_t base = 100) {
    std::vector<std::int32_t> t(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        t[i] = base + static_cast<std::int32_t>(i);
    }
    return t;
}

void fill_kv_page(const KvPoolView& view,
                  std::uint32_t phys_page_id,
                  std::uint8_t k_seed,
                  std::uint8_t v_seed) {
    for (std::size_t l = 0; l < view.k_pools.size(); ++l) {
        auto* k = static_cast<std::uint8_t*>(view.k_pools[l]) +
                  static_cast<std::size_t>(phys_page_id) * view.page_bytes_per_layer;
        auto* v = static_cast<std::uint8_t*>(view.v_pools[l]) +
                  static_cast<std::size_t>(phys_page_id) * view.page_bytes_per_layer;
        for (std::uint64_t i = 0; i < view.page_bytes_per_layer; ++i) {
            k[i] = static_cast<std::uint8_t>((k_seed + l * 17 + i) & 0xFFu);
            v[i] = static_cast<std::uint8_t>((v_seed + l * 29 + i) & 0xFFu);
        }
    }
}

bool verify_kv_page(const KvPoolView& view,
                    std::uint32_t phys_page_id,
                    std::uint8_t k_seed,
                    std::uint8_t v_seed) {
    for (std::size_t l = 0; l < view.k_pools.size(); ++l) {
        const auto* k = static_cast<const std::uint8_t*>(view.k_pools[l]) +
                        static_cast<std::size_t>(phys_page_id) * view.page_bytes_per_layer;
        const auto* v = static_cast<const std::uint8_t*>(view.v_pools[l]) +
                        static_cast<std::size_t>(phys_page_id) * view.page_bytes_per_layer;
        for (std::uint64_t i = 0; i < view.page_bytes_per_layer; ++i) {
            if (k[i] != static_cast<std::uint8_t>((k_seed + l * 17 + i) & 0xFFu)) {
                return false;
            }
            if (v[i] != static_cast<std::uint8_t>((v_seed + l * 29 + i) & 0xFFu)) {
                return false;
            }
        }
    }
    return true;
}

PrefixStoreConfig make_store_cfg(const std::filesystem::path& dir,
                                 std::uint32_t min_sync_tokens = 256) {
    PrefixStoreConfig scfg;
    scfg.store_dir = dir;
    scfg.max_bytes = 256ULL << 20;
    scfg.min_sync_flush_tokens = min_sync_tokens;
    scfg.min_async_write_tokens = 2048;
    scfg.io_threads = 2;
    scfg.use_nocache_io = false;
    return scfg;
}

} // namespace

TEST_CASE("PrefixState: LCP Warm Prefix Turn matching and exact tail-page CoW trimming") {
    constexpr std::uint32_t kPageTokens = 256;
    constexpr std::uint64_t kPageBytes = 4096; // 16 bytes/token

    std::uint32_t last_cow_valid_tokens = 0;
    std::uint32_t cow_count = 0;

    PrefixStateConfig cfg;
    cfg.page_tokens = kPageTokens;
    cfg.max_pool_pages = 8;
    cfg.kv_layers = 1;
    cfg.page_bytes_per_layer = kPageBytes;
    cfg.cow_page_copy = [&](std::uint32_t src, std::uint32_t dst, std::uint32_t valid) {
        ++cow_count;
        last_cow_valid_tokens = valid;
        (void)src;
        (void)dst;
    };

    PrefixState state(cfg);

    // Turn 1: 300 tokens (page 0 full, page 1 has 44 valid tokens).
    const auto turn1 = make_tokens(300, 100);
    auto lease1 = state.acquire(turn1, /*branch_id=*/1);
    REQUIRE(lease1.active());
    REQUIRE(lease1.admitted());
    CHECK(lease1.lcp_tokens() == 0);
    CHECK(lease1.cache_n() == 0);
    REQUIRE(lease1.page_table().size() == 2);
    const std::uint32_t page0 = lease1.page_table()[0];
    const std::uint32_t page1 = lease1.page_table()[1];
    CHECK(page0 != page1);
    fill_kv_page(state.kv_pool_view(), page0, 11, 22);
    fill_kv_page(state.kv_pool_view(), page1, 33, 44);
    lease1.commit(turn1);
    CHECK_FALSE(lease1.active());
    CHECK(state.pinned_page_count() == 0);

    // Turn 2: diverges at token 280 (24 valid tokens into page 1).
    auto turn2 = make_tokens(280, 100);
    for (int i = 0; i < 40; ++i) {
        turn2.push_back(9000 + i);
    }
    auto lease2 = state.acquire(turn2, /*branch_id=*/2);
    REQUIRE(lease2.active());
    REQUIRE(lease2.admitted());
    CHECK(lease2.lcp_tokens() == 280);
    CHECK(lease2.cache_n() == 280);
    CHECK(lease2.start_pos() == 280);
    CHECK(lease2.tail_needs_cow());
    REQUIRE(lease2.page_table().size() == 2);
    CHECK(lease2.page_table()[0] == page0);
    CHECK(lease2.page_table()[1] != page1);
    CHECK(cow_count == 1);
    CHECK(last_cow_valid_tokens == 24);
    lease2.commit(turn2);
    CHECK(state.pinned_page_count() == 0);
    // Single shared radix node for [0..255] holds page0; split tail nodes
    // [256..279] and [280..299] both hold page1; CoW page is owned by turn2's leaf.
    CHECK(state.page_refcount(page0) == 1);
    CHECK(state.page_refcount(page1) == 2);
    CHECK(verify_kv_page(state.kv_pool_view(), page0, 11, 22));
    CHECK(verify_kv_page(state.kv_pool_view(), page1, 33, 44));
}

TEST_CASE("PrefixState: Sub-agent Handoff spill-and-restore preserves all four CheckpointKinds") {
    TempDir tmp("prefix_state_handoff");
    PrefixStore store(make_store_cfg(tmp.path, /*min_sync_tokens=*/256));

    constexpr std::uint64_t kFingerprint = 0xCAFEBABE12345678ULL;
    constexpr std::uint64_t kPageBytes = 4096;

    auto make_cfg = [&](PrefixStore* s) {
        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 32;
        cfg.kv_layers = 1;
        cfg.opaque_layers = 1;
        cfg.page_bytes_per_layer = kPageBytes;
        cfg.store = s;
        cfg.model_file_fingerprint = kFingerprint;
        cfg.checkpoint_adapter = make_ssm_checkpoint_adapter();
        cfg.abort_checkpoint_min_new_tokens = 512;
        return cfg;
    };

    // Four diverged branches sharing a common trunk, each ending with a
    // distinct CheckpointKind (SystemBoundary, Periodic, AbortBoundary, TurnTip).
    const std::uint32_t branch_lens[4] = {512, 768, 1024, 1280};
    const std::int32_t branch_tags[4] = {10000, 20000, 30000, 40000};
    const CheckpointKind kinds[4] = {
        CheckpointKind::SystemBoundary,
        CheckpointKind::Periodic,
        CheckpointKind::AbortBoundary,
        CheckpointKind::TurnTip,
    };
    const std::uint8_t tags[4] = {0x11, 0x22, 0x33, 0x44};

    auto make_branch_tokens = [&](int i) {
        auto t = make_tokens(256, 100); // shared trunk
        const std::uint32_t extra = branch_lens[i] - 256;
        for (std::uint32_t k = 0; k < extra; ++k) {
            t.push_back(branch_tags[i] + static_cast<std::int32_t>(k));
        }
        return t;
    };

    std::vector<std::uint8_t> conv(64, 0);
    std::vector<std::uint8_t> ssm(128, 0);
    auto set_ssm_tag = [&](std::uint8_t tag) {
        std::memset(conv.data(), tag, conv.size());
        std::memset(ssm.data(), static_cast<std::uint8_t>(tag ^ 0x5Au), ssm.size());
    };
    SsmCheckpointState ssm_state;
    ssm_state.layers.push_back({conv.data(), conv.size(), ssm.data(), ssm.size()});

    {
        PrefixState state(make_cfg(&store));
        for (int i = 0; i < 4; ++i) {
            const auto btoks = make_branch_tokens(i);
            auto lease = state.acquire(btoks, /*branch_id=*/static_cast<std::uint64_t>(7 + i));
            REQUIRE(lease.active());
            for (std::uint32_t p = 0; p < lease.page_table().size(); ++p) {
                fill_kv_page(state.kv_pool_view(), lease.page_table()[p],
                             static_cast<std::uint8_t>(10 + i * 5 + p),
                             static_cast<std::uint8_t>(50 + i * 5 + p));
            }
            set_ssm_tag(tags[i]);
            lease.capture_checkpoint(kinds[i], branch_lens[i], &ssm_state);
            lease.commit(btoks);
        }

        const std::size_t flushed = state.spill_all(/*clear_after=*/true);
        CHECK(flushed == 4);
        CHECK(state.pool_snapshot().active_requests == 0);
        CHECK(state.pinned_page_count() == 0);
    }

    // Re-open on a fresh PrefixState and verify every checkpoint kind round-trips.
    {
        PrefixState state2(make_cfg(&store));
        for (int i = 0; i < 4; ++i) {
            auto q = make_branch_tokens(i);
            q.push_back(77777); // warm handoff extension token
            auto lease = state2.acquire(q, /*branch_id=*/static_cast<std::uint64_t>(20 + i));
            REQUIRE(lease.active());
            CHECK(lease.restored_from_store());
            CHECK(lease.cache_n() == branch_lens[i]);
            REQUIRE(lease.checkpoint() != nullptr);
            CHECK(lease.checkpoint()->kind == kinds[i]);
            CHECK(lease.checkpoint()->token_pos == branch_lens[i]);

            std::vector<std::uint8_t> out_conv(64, 0xFF);
            std::vector<std::uint8_t> out_ssm(128, 0xFF);
            SsmCheckpointState out_state;
            out_state.layers.push_back(
                {out_conv.data(), out_conv.size(), out_ssm.data(), out_ssm.size()});
            state2.restore_checkpoint(&out_state, *lease.checkpoint());
            CHECK(out_conv == std::vector<std::uint8_t>(64, tags[i]));
            CHECK(out_ssm ==
                  std::vector<std::uint8_t>(128, static_cast<std::uint8_t>(tags[i] ^ 0x5Au)));
            lease.abort();
            CHECK(state2.pinned_page_count() == 0);
        }
    }
}

TEST_CASE("PrefixState: RAII Lease pin-count invariants, abort policies, and exhaustion") {
    PrefixStateConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_pool_pages = 6;
    cfg.kv_layers = 1;
    cfg.opaque_layers = 1;
    cfg.page_bytes_per_layer = 2048;
    cfg.abort_checkpoint_min_new_tokens = 1024;
    cfg.checkpoint_adapter = make_ssm_checkpoint_adapter();

    std::vector<std::uint8_t> conv(32, 0xA1);
    std::vector<std::uint8_t> ssm(64, 0xB2);
    SsmCheckpointState ssm_state;
    ssm_state.layers.push_back({conv.data(), conv.size(), ssm.data(), ssm.size()});

    PrefixState state(cfg);

    // Move construction, move assignment, double-abort, and scope exit leave zero pins.
    {
        auto tokens = make_tokens(512, 1);
        auto l1 = state.acquire(tokens, 1);
        REQUIRE(l1.active());
        CHECK(state.pinned_page_count() == 2);

        PrefixState::Lease l2 = std::move(l1);
        CHECK_FALSE(l1.active());
        REQUIRE(l2.active());
        CHECK(state.pinned_page_count() == 2);

        // Dynamic decode page allocation under the same lease.
        const std::uint32_t decode_pid = l2.allocate_decode_page();
        CHECK(decode_pid != kInvalidKvPageId);
        CHECK(state.pinned_page_count() == 3);

        l2.abort();
        l2.abort(); // idempotent double-abort
        CHECK_FALSE(l2.active());
        CHECK(state.pinned_page_count() == 0);
        CHECK(state.pool_snapshot().active_requests == 0);
    }

    // PreserveCaptured (SSM): mid-chunk abort preserves prior captured checkpoint
    // and skips capturing a new AbortBoundary.
    {
        auto tokens = make_tokens(1536, 500);
        auto l = state.acquire(tokens, 2);
        REQUIRE(l.active());
        CHECK_FALSE(l.should_capture_abort_checkpoint(1536, /*mid_chunk_abort=*/true));
        CHECK(l.should_capture_abort_checkpoint(1536, /*mid_chunk_abort=*/false));
        l.capture_checkpoint(CheckpointKind::Periodic, 512, &ssm_state);
        l.abort(std::span<const std::int32_t>(tokens.data(), 1536),
                /*mid_chunk_abort=*/true, &ssm_state);
        CHECK(state.pinned_page_count() == 0);

        auto probe = make_tokens(1536, 500);
        auto l_probe = state.acquire(probe, 3);
        REQUIRE(l_probe.active());
        CHECK(l_probe.cache_n() == 512);
        REQUIRE(l_probe.checkpoint() != nullptr);
        CHECK(l_probe.checkpoint()->kind == CheckpointKind::Periodic);
        l_probe.abort();
        CHECK(state.pinned_page_count() == 0);
    }

    // Pool exhaustion / admission gating: hold all 6 pages pinned, request more.
    {
        auto big = make_tokens(6 * 256, 2000);
        auto holder = state.acquire(big, 10);
        REQUIRE(holder.active());
        CHECK(state.pinned_page_count() == 6);

        auto extra = make_tokens(256, 8000);
        auto rejected = state.acquire(extra, 11);
        CHECK_FALSE(rejected.active());
        CHECK_FALSE(rejected.admitted());
        CHECK(rejected.admission().needed_pages >= 1);
        CHECK(rejected.admission().snapshot.pinned_pages == 6);
        CHECK(state.pinned_page_count() == 6);

        holder.abort();
        CHECK(state.pinned_page_count() == 0);
    }

    // AbortCheckpointOnly (SWA): mid-chunk abort still captures AbortBoundary if >= min tokens.
    {
        PrefixStateConfig swa_cfg;
        swa_cfg.page_tokens = 256;
        swa_cfg.max_pool_pages = 16;
        swa_cfg.kv_layers = 1;
        swa_cfg.opaque_layers = 1;
        swa_cfg.page_bytes_per_layer = 2048;
        swa_cfg.abort_checkpoint_min_new_tokens = 1024;
        swa_cfg.checkpoint_adapter = make_swa_checkpoint_adapter(1024);

        PrefixState swa_state(swa_cfg);
        auto tokens = make_tokens(1280, 300);
        auto l = swa_state.acquire(tokens, 5);
        REQUIRE(l.active());
        CHECK(l.should_capture_abort_checkpoint(1280, /*mid_chunk_abort=*/true));
        CHECK_FALSE(l.should_capture_abort_checkpoint(1000, /*mid_chunk_abort=*/true));
        l.abort();
        CHECK(swa_state.pinned_page_count() == 0);
    }
}

TEST_CASE("PrefixState: Model-Swap Turn spill_all and reload parity for SSM, SWA-1024, and qwen4exp") {
    TempDir tmp("prefix_state_modelswap");
    PrefixStore store(make_store_cfg(tmp.path, /*min_sync_tokens=*/256));
    const auto prompt = make_tokens(512, 42);

    // 1. SSM adapter parity across Model-Swap Turn.
    {
        constexpr std::uint64_t kFp = 0x1111111111111111ULL;
        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 16;
        cfg.kv_layers = 1;
        cfg.opaque_layers = 1;
        cfg.page_bytes_per_layer = 4096;
        cfg.store = &store;
        cfg.model_file_fingerprint = kFp;
        cfg.checkpoint_adapter = make_ssm_checkpoint_adapter();

        std::vector<std::uint8_t> conv(48), ssm(96);
        for (std::size_t i = 0; i < conv.size(); ++i) conv[i] = static_cast<std::uint8_t>(i * 3 + 1);
        for (std::size_t i = 0; i < ssm.size(); ++i) ssm[i] = static_cast<std::uint8_t>(i * 5 + 7);
        SsmCheckpointState st{{ {conv.data(), conv.size(), ssm.data(), ssm.size()} }};

        {
            PrefixState out(cfg);
            auto l = out.acquire(prompt, 1);
            REQUIRE(l.active());
            fill_kv_page(out.kv_pool_view(), l.page_table()[0], 1, 2);
            fill_kv_page(out.kv_pool_view(), l.page_table()[1], 3, 4);
            l.capture_checkpoint(CheckpointKind::TurnTip, 512, &st);
            l.commit(prompt);
            CHECK(out.spill_all(/*clear_after=*/true) >= 1);
        }

        PrefixState in(cfg);
        auto l = in.acquire(prompt, 2);
        REQUIRE(l.active());
        CHECK(l.restored_from_store());
        CHECK(l.cache_n() == 512);
        REQUIRE(l.checkpoint() != nullptr);
        CHECK(verify_kv_page(in.kv_pool_view(), l.page_table()[0], 1, 2));
        CHECK(verify_kv_page(in.kv_pool_view(), l.page_table()[1], 3, 4));
        std::vector<std::uint8_t> r_conv(48, 0), r_ssm(96, 0);
        SsmCheckpointState rst{{ {r_conv.data(), r_conv.size(), r_ssm.data(), r_ssm.size()} }};
        in.restore_checkpoint(&rst, *l.checkpoint());
        CHECK(r_conv == conv);
        CHECK(r_ssm == ssm);
        l.abort();
    }

    // 2. SWA-1024 adapter parity (with window > 1024 truncation).
    {
        constexpr std::uint64_t kFp = 0x2222222222222222ULL;
        constexpr std::uint32_t kPageTokens = 256;
        constexpr std::uint32_t kHeads = 2;
        constexpr std::uint32_t kRowBytes = 16;
        constexpr std::uint64_t kPageStride = kPageTokens * kHeads * kRowBytes;
        constexpr std::uint32_t kWindow = 1024;
        constexpr std::uint32_t kPos = 1280; // > 1024: only [256, 1280) saved
        const auto swa_prompt = make_tokens(kPos, 700);

        PrefixStateConfig cfg;
        cfg.page_tokens = kPageTokens;
        cfg.max_pool_pages = 16;
        cfg.kv_layers = 1;
        cfg.opaque_layers = 1;
        cfg.page_bytes_per_layer = kPageStride;
        cfg.store = &store;
        cfg.model_file_fingerprint = kFp;
        cfg.checkpoint_adapter = make_swa_checkpoint_adapter(kWindow);

        std::vector<std::uint8_t> orig_k(5 * kPageStride, 0);
        std::vector<std::uint8_t> orig_v(5 * kPageStride, 0);
        for (std::size_t i = 0; i < orig_k.size(); ++i) {
            orig_k[i] = static_cast<std::uint8_t>((i * 13 + 3) & 0xFFu);
            orig_v[i] = static_cast<std::uint8_t>((i * 7 + 9) & 0xFFu);
        }

        {
            PrefixState out(cfg);
            auto l = out.acquire(swa_prompt, 1);
            REQUIRE(l.active());
            auto view = out.kv_pool_view();
            auto* k_dst = static_cast<std::uint8_t*>(view.k_pools[0]);
            auto* v_dst = static_cast<std::uint8_t*>(view.v_pools[0]);
            for (std::uint32_t p = 0; p < 5; ++p) {
                std::memcpy(k_dst + l.page_table()[p] * kPageStride,
                            orig_k.data() + p * kPageStride, kPageStride);
                std::memcpy(v_dst + l.page_table()[p] * kPageStride,
                            orig_v.data() + p * kPageStride, kPageStride);
            }
            SwaCheckpointState swa_st;
            swa_st.layers.push_back({k_dst, v_dst, l.page_table().data(), kPageTokens,
                                     kHeads, kRowBytes, kPageStride});
            l.capture_checkpoint(CheckpointKind::TurnTip, kPos, &swa_st);
            l.commit(swa_prompt);
            CHECK(out.spill_all(/*clear_after=*/true) >= 1);
        }

        PrefixState in(cfg);
        auto l = in.acquire(swa_prompt, 2);
        REQUIRE(l.active());
        CHECK(l.restored_from_store());
        CHECK(l.cache_n() == kPos);
        REQUIRE(l.checkpoint() != nullptr);

        // Zero target window pages [1..4] and restore solely from the SWA checkpoint.
        std::vector<std::uint8_t> dst_k(5 * kPageStride, 0);
        std::vector<std::uint8_t> dst_v(5 * kPageStride, 0);
        std::vector<std::uint32_t> id_pt = {0, 1, 2, 3, 4};
        SwaCheckpointState dst_swa;
        dst_swa.layers.push_back({dst_k.data(), dst_v.data(), id_pt.data(), kPageTokens,
                                  kHeads, kRowBytes, kPageStride});
        in.restore_checkpoint(&dst_swa, *l.checkpoint());
        for (std::uint32_t p = 1; p < 5; ++p) {
            CHECK(std::memcmp(dst_k.data() + p * kPageStride,
                              orig_k.data() + p * kPageStride, kPageStride) == 0);
            CHECK(std::memcmp(dst_v.data() + p * kPageStride,
                              orig_v.data() + p * kPageStride, kPageStride) == 0);
        }
        l.abort();
    }

    // 3. Qwen4Exp adapter TLV parity across Model-Swap Turn.
    {
        constexpr std::uint64_t kFp = 0x3333333333333333ULL;
        auto q4_adapter = make_qwen4exp_checkpoint_adapter();
        CHECK_FALSE(q4_adapter->restore_reuses_resident_pages());
        CHECK(q4_adapter->abort_policy() == WarmAbortPolicy::PreserveCaptured);

        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 16;
        cfg.kv_layers = 1;
        cfg.opaque_layers = 1;
        cfg.page_bytes_per_layer = 4096;
        cfg.store = &store;
        cfg.model_file_fingerprint = kFp;
        cfg.checkpoint_adapter = q4_adapter;

        std::vector<std::uint8_t> ssm_conv(32, 0x1A);
        std::vector<std::uint8_t> ssm_state(64, 0x2B);
        std::vector<std::uint8_t> ple_conv(48, 0x3C);
        std::vector<std::uint8_t> hidden(80, 0x4D);
        Qwen4ExpCheckpointState st;
        st.layers.push_back({3, ssm_conv.data(), ssm_conv.size(), ssm_state.data(),
                             ssm_state.size(), ple_conv.data(), ple_conv.size()});
        st.hidden_streams_ptr = hidden.data();
        st.hidden_streams_bytes = hidden.size();

        {
            PrefixState out(cfg);
            CHECK_FALSE(out.restore_reuses_resident_pages());
            auto l = out.acquire(prompt, 1);
            REQUIRE(l.active());
            fill_kv_page(out.kv_pool_view(), l.page_table()[0], 21, 22);
            fill_kv_page(out.kv_pool_view(), l.page_table()[1], 23, 24);
            l.capture_checkpoint(CheckpointKind::TurnTip, 512, &st);
            l.commit(prompt);
            CHECK(out.spill_all(/*clear_after=*/true) >= 1);
        }

        PrefixState in(cfg);
        auto l = in.acquire(prompt, 2);
        REQUIRE(l.active());
        CHECK(l.restored_from_store());
        REQUIRE(l.checkpoint() != nullptr);
        CHECK(checkpoint_has_hidden_streams(*l.checkpoint()));

        std::vector<std::uint8_t> r_conv(32, 0), r_ssm(64, 0), r_ple(48, 0), r_hid(80, 0);
        Qwen4ExpCheckpointState rst;
        rst.layers.push_back({3, r_conv.data(), r_conv.size(), r_ssm.data(),
                              r_ssm.size(), r_ple.data(), r_ple.size()});
        rst.hidden_streams_ptr = r_hid.data();
        rst.hidden_streams_bytes = r_hid.size();
        in.restore_checkpoint(&rst, *l.checkpoint());
        CHECK(r_conv == ssm_conv);
        CHECK(r_ssm == ssm_state);
        CHECK(r_ple == ple_conv);
        CHECK(r_hid == hidden);
        l.abort();
    }
}

TEST_CASE("PrefixState: MemoryLedger residency reporting, grow, and release") {
    TempDir tmp("prefix_state_ledger");
    PrefixStore store(make_store_cfg(tmp.path, /*min_sync_tokens=*/256));
    MemoryLedger ledger(0.0625); // 64 MiB
    const std::uint64_t initial_avail = ledger.available_bytes();

    PrefixStateConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_pool_pages = 4;
    cfg.kv_layers = 1;
    cfg.opaque_layers = 1;
    cfg.page_bytes_per_layer = 16384; // 16 KiB per page per K/V
    cfg.ledger = &ledger;
    cfg.store = &store;
    cfg.model_file_fingerprint = 0xABCDEF0123456789ULL;

    PrefixState state(cfg);
    const auto m0 = state.metrics();
    CHECK(m0.has_store);
    CHECK(m0.kv_backing_ledger_bytes == 2ULL * 4ULL * 16384ULL);
    CHECK(m0.ledger_prefix_state_bytes == m0.kv_backing_ledger_bytes);
    CHECK(m0.ledger_available_bytes < initial_avail);

    // Grow pool and confirm ledger reservation increases proportionally.
    REQUIRE(state.grow(8));
    const auto m1 = state.metrics();
    CHECK(m1.kv_backing_ledger_bytes == 2ULL * 8ULL * 16384ULL);
    CHECK(m1.ledger_prefix_state_bytes >= m1.kv_backing_ledger_bytes);

    // Capture a checkpoint and confirm PrefixState ledger tracks checkpoint RAM.
    const auto prompt = make_tokens(512, 10);
    auto l = state.acquire(prompt, 1);
    REQUIRE(l.active());
    PrefixCheckpointData cp;
    cp.kind = CheckpointKind::TurnTip;
    cp.token_pos = 512;
    cp.branch_id = 1;
    cp.layer_blobs.push_back(std::vector<std::uint8_t>(32768, 0x55));
    l.record_checkpoint(std::move(cp));
    l.commit(prompt);

    const auto m2 = state.metrics();
    CHECK(m2.cache.tip_checkpoints_ram_bytes == 32768);
    CHECK(m2.ledger_prefix_state_bytes > m1.kv_backing_ledger_bytes);

    // Spill & release returns ledger cleanly to baseline.
    state.release();
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    CHECK(ledger.available_bytes() == initial_avail);
    CHECK(state.metrics().store.sync_flushes >= 1);
}

namespace {

class TestWrappedPool final : public PrefixPool {
public:
    TestWrappedPool(MemoryLedger* ledger,
                    std::uint32_t max_pool_pages,
                    std::uint64_t page_bytes_per_layer)
        : PrefixPool(ledger,
                     max_pool_pages,
                     m1infer::metal::KvQuantType::Q8_0,
                     page_bytes_per_layer,
                     2ULL * page_bytes_per_layer * max_pool_pages,
                     64ULL * 1024ULL * 1024ULL,
                     make_policy(page_bytes_per_layer),
                     {}) {
        allocate_contiguous_backing(/*n_layers=*/1,
                                    page_bytes_per_layer * max_pool_pages);
    }

protected:
    void copy_kv_page(std::uint32_t src_pid,
                      std::uint32_t dst_pid,
                      std::uint32_t valid_tokens) override {
        const std::uint32_t page_tokens = policy_.page_tokens;
        const std::size_t copy_bytes =
            valid_tokens >= page_tokens
                ? static_cast<std::size_t>(page_bytes_per_layer_)
                : (static_cast<std::size_t>(page_bytes_per_layer_) * valid_tokens) /
                      page_tokens;
        if (copy_bytes == 0 || k_pools_.empty()) return;
        const std::size_t src_off = static_cast<std::size_t>(src_pid) * page_bytes_per_layer_;
        const std::size_t dst_off = static_cast<std::size_t>(dst_pid) * page_bytes_per_layer_;
        auto* k = static_cast<std::uint8_t*>(k_pools_[0].contents());
        auto* v = static_cast<std::uint8_t*>(v_pools_[0].contents());
        std::memcpy(k + dst_off, k + src_off, copy_bytes);
        std::memcpy(v + dst_off, v + src_off, copy_bytes);
    }

private:
    static PrefixPoolPolicy make_policy(std::uint64_t page_bytes_per_layer) {
        PrefixPoolPolicy p;
        p.page_tokens = 256;
        p.kv_layers = 1;
        p.opaque_layers = 0;
        p.store_kv_quant = PrefixKvQuant::Q8_0;
        LayerStateSpec spec;
        spec.layer_idx = 0;
        spec.kind = LayerStateKind::PagedGlobalKV;
        spec.kv_page_bytes = page_bytes_per_layer;
        p.layers.push_back(spec);
        return p;
    }
};

} // namespace

TEST_CASE("PrefixState: wrapped PrefixPool serve bridge (open_store, pause guard, ensure_pages, spill_all)") {
    TempDir tmp("prefix_state_wrap");
    MemoryLedger ledger(0.0625); // 64 MiB
    TestWrappedPool pool(&ledger, /*max_pool_pages=*/4, /*page_bytes_per_layer=*/16384);
    auto state = PrefixState::wrap(&pool, &ledger);

    bool busy_hook_called = false;
    PrefixStateStoreConfig scfg;
    scfg.store_dir = tmp.path;
    scfg.max_bytes = 64ULL * 1024ULL * 1024ULL;
    scfg.max_async_queue_bytes = 32ULL * 1024ULL * 1024ULL;
    scfg.model_file_fingerprint = 0x5EEDBEEF12345678ULL;
    scfg.expert_streaming_busy_hook = [&]() {
        busy_hook_called = true;
        return false;
    };
    state->open_store(scfg);
    REQUIRE(state->store() != nullptr);

    // Move-only StreamingBusyGuard toggles cleanly without manual calls.
    {
        auto g1 = state->pause_async_writes();
        auto g2 = std::move(g1);
        g2.release();
        g2.release(); // idempotent
    }

    // Turn capacity planning grows pool when requested sequence exceeds 4 pages.
    const auto prompt = make_tokens(512, 100);
    const std::uint32_t cap = state->ensure_turn_capacity_for_tokens(6, prompt, 16);
    CHECK(cap >= 6);
    CHECK(state->max_pool_pages() >= 6);

    // Acquire lease, extend via Lease::ensure_pages writing to external page table.
    auto lease = state->acquire(prompt, 1);
    REQUIRE(lease.active());
    std::vector<std::uint32_t> ext_pt(16, 0xFFFFFFFFu);
    const auto init_pt = lease.page_table();
    for (std::size_t i = 0; i < init_pt.size(); ++i) {
        ext_pt[i] = init_pt[i];
        fill_kv_page(state->kv_pool_view(), init_pt[i], static_cast<std::uint8_t>(i + 1),
                     static_cast<std::uint8_t>(i + 11));
    }
    lease.ensure_pages(1024, 16, ext_pt.data()); // grows from 2 pages -> 4 pages
    CHECK(lease.page_table().size() == 4);
    CHECK(ext_pt[2] == lease.page_table()[2]);
    CHECK(ext_pt[3] == lease.page_table()[3]);

    // Commit prompt and verify pins return to 0.
    const auto full_1024 = make_tokens(1024, 100);
    lease.commit(prompt);
    CHECK(state->pinned_page_count() == 0);

    // Second turn branches off the warm prefix and aborts mid-decode.
    {
        auto branch = state->acquire(full_1024, 2);
        REQUIRE(branch.active());
        CHECK(branch.cache_n() == 512);
        branch.abort();
    }
    CHECK(state->pinned_page_count() == 0);

    // Model-Swap Turn spill_all(false) then spill_all(true) updates store metrics.
    CHECK(state->spill_all(/*clear_after=*/false) >= 1);
    const auto m = state->metrics();
    CHECK(m.has_store);
    CHECK(m.store.sync_flushes >= 1);
    CHECK(m.store.segment_count >= 1);
    CHECK(state->spill_all(/*clear_after=*/true) >= 1);

    // Detach & release restores ledger cleanly to zero.
    state->detach_store();
    state->release();
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == 0);
    (void)busy_hook_called;
}

TEST_CASE("PrefixState: hybrid eviction policy (40% soft cap, SystemBoundary-last #185, multi-cp leaf #58, tip-only spill #281)") {
    auto make_cp = [](CheckpointKind kind, std::uint32_t pos, std::uint64_t bid,
                      std::size_t bytes) {
        PrefixCheckpointData cp;
        cp.kind = kind;
        cp.token_pos = pos;
        cp.branch_id = bid;
        cp.accounted_bytes = bytes;
        cp.layer_blobs.emplace_back(bytes, static_cast<std::uint8_t>(pos & 0xFFu));
        return cp;
    };

    // 1. Historical soft cap (<= 40%) spills Periodic before SystemBoundary (#185).
    {
        std::vector<PrefixSpillRecord> spills;
        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 32;
        cfg.max_ram_bytes = 2000;
        cfg.historical_checkpoint_soft_cap_ratio = 0.40; // 800-byte historical cap
        cfg.kv_layers = 0;
        cfg.opaque_layers = 1;
        cfg.allocate_kv_backing = false;
        cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 0, 0, 0});
        cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 400});
        cfg.spill_callback = [&](const PrefixSpillRecord& rec) { spills.push_back(rec); };
        PrefixState state(std::move(cfg));

        const auto tokens = make_tokens(8192, 100);
        auto lease = state.acquire(tokens, 1);
        REQUIRE(lease.active());
        lease.record_checkpoint(make_cp(CheckpointKind::SystemBoundary, 2048, 1, 400));
        lease.record_checkpoint(make_cp(CheckpointKind::Periodic, 4096, 1, 400));
        lease.record_checkpoint(make_cp(CheckpointKind::Periodic, 6144, 1, 400));
        lease.record_checkpoint(make_cp(CheckpointKind::TurnTip, 8192, 1, 400));
        lease.commit(tokens);

        const auto m = state.metrics();
        CHECK(m.cache.historical_checkpoints_ram_bytes <= 800);
        CHECK(m.cache.tip_checkpoints_ram_bytes == 400);
        REQUIRE(!spills.empty());
        CHECK(spills.front().checkpoint.kind == CheckpointKind::Periodic);
        CHECK(spills.front().checkpoint.token_pos == 4096);
    }

    // 2. Evicting a leaf carrying multiple checkpoints spills every checkpoint (#58).
    {
        std::vector<PrefixSpillRecord> spills;
        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 4;
        cfg.max_ram_bytes = 64ULL << 20;
        cfg.kv_layers = 0;
        cfg.opaque_layers = 1;
        cfg.allocate_kv_backing = false;
        cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
        cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 256});
        cfg.spill_callback = [&](const PrefixSpillRecord& rec) { spills.push_back(rec); };
        PrefixState state(std::move(cfg));

        const auto branch_a = make_tokens(512, 1000);
        {
            auto l = state.acquire(branch_a, 1);
            REQUIRE(l.active());
            l.record_checkpoint(make_cp(CheckpointKind::SystemBoundary, 300, 1, 256));
            l.record_checkpoint(make_cp(CheckpointKind::TurnTip, 512, 1, 256));
            l.commit(branch_a);
        }
        const auto branch_b = make_tokens(768, 9000);
        {
            auto l = state.acquire(branch_b, 2);
            REQUIRE(l.active());
            l.record_checkpoint(make_cp(CheckpointKind::TurnTip, 768, 2, 256));
            l.commit(branch_b);
        }

        bool saw_300 = false;
        bool saw_512 = false;
        for (const auto& s : spills) {
            if (s.has_checkpoint && s.checkpoint.token_pos == 300 && s.tokens.size() == 300) {
                saw_300 = true;
            }
            if (s.has_checkpoint && s.checkpoint.token_pos == 512 && s.tokens.size() == 512) {
                saw_512 = true;
            }
        }
        CHECK(saw_300);
        CHECK(saw_512);
    }

    // 3. spill_all(false) for hybrid models flushes only active branch tips (#281).
    {
        TempDir dir("m1infer_prefix_state_tip_only");
        PrefixStateConfig cfg;
        cfg.page_tokens = 256;
        cfg.max_pool_pages = 32;
        cfg.kv_layers = 1;
        cfg.opaque_layers = 1;
        cfg.page_bytes_per_layer = 4096;
        cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
        cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 512});
        PrefixState state(std::move(cfg));
        state.open_store(PrefixStateStoreConfig{
            .store_dir = dir.path,
            .max_bytes = 64ULL << 20,
            .model_file_fingerprint = 0x281ULL,
        });

        const auto tokens = make_tokens(4096, 50);
        {
            auto l = state.acquire(tokens, 1);
            REQUIRE(l.active());
            for (const auto pid : l.page_table()) {
                fill_kv_page(state.kv_pool_view(), pid, 0x21, 0x42);
            }
            l.record_checkpoint(make_cp(CheckpointKind::SystemBoundary, 1024, 1, 512));
            l.record_checkpoint(make_cp(CheckpointKind::Periodic, 2048, 1, 512));
            l.record_checkpoint(make_cp(CheckpointKind::TurnTip, 4096, 1, 512));
            l.commit(tokens);
        }

        CHECK(state.spill_all(/*clear_after=*/false) == 1);
        CHECK(state.metrics().store.segment_count == 1);
    }
}

TEST_CASE("PrefixState: MemoryLedger exhaustion evicts checkpoints and skips optional capture (#312)") {
    MemoryLedger ledger(1.0); // 1 GiB ceiling, filled manually below.
    PrefixStateConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_pool_pages = 16;
    cfg.max_ram_bytes = 64ULL << 20;
    cfg.kv_layers = 0;
    cfg.opaque_layers = 1;
    cfg.allocate_kv_backing = false;
    cfg.ledger = &ledger;
    cfg.layers.push_back({0, LayerStateKind::PagedGlobalKV, 4096, 0, 0});
    cfg.layers.push_back({1, LayerStateKind::OpaqueCheckpointState, 0, 0, 32768});
    PrefixState state(std::move(cfg));

    // Leave just enough room for 1 page-aligned 32 KiB checkpoint.
    const std::uint64_t one_cp = page_align(32768);
    const std::uint64_t fill = ledger.available_bytes() - one_cp;
    ledger.reserve(fill, LedgerCategory::Caches);

    const auto tokens = make_tokens(512, 700);
    {
        auto l = state.acquire(tokens, 1);
        REQUIRE(l.active());
        PrefixCheckpointData cp;
        cp.kind = CheckpointKind::TurnTip;
        cp.token_pos = 512;
        cp.branch_id = 1;
        cp.accounted_bytes = 32768;
        cp.layer_blobs.emplace_back(32768, 0x33);
        l.record_checkpoint(std::move(cp));
        l.commit(tokens);
    }
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == one_cp);

    // Exhaust the remaining ledger bytes: optional Periodic checkpoint is skipped
    // without throwing or breaking prefix commit.
    ledger.reserve(ledger.available_bytes(), LedgerCategory::Caches);
    const auto branch = make_tokens(512, 8000);
    {
        auto l = state.acquire(branch, 2);
        REQUIRE(l.active());
        PrefixCheckpointData opt_cp;
        opt_cp.kind = CheckpointKind::Periodic;
        opt_cp.token_pos = 512;
        opt_cp.branch_id = 2;
        opt_cp.accounted_bytes = 32768;
        opt_cp.layer_blobs.emplace_back(32768, 0x44);
        l.record_checkpoint(std::move(opt_cp));
        l.commit(branch);
    }
    CHECK(ledger.available_bytes() == 0);
    CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) <= one_cp);
    CHECK(state.metrics().cache.active_historical_checkpoints +
              state.metrics().cache.active_tip_checkpoints == 1);
    CHECK(state.pinned_page_count() == 0);
}

TEST_CASE("PrefixState: 3 distinct prefixes against tight KV pool auto-spill and restore warm (#436)") {
    TempDir tmp("prefix_state_tight_spill");
    PrefixStore store(make_store_cfg(tmp.path, /*min_sync_tokens=*/256));

    constexpr std::uint32_t kPageTokens = 256;
    constexpr std::uint64_t kPageBytes = 4096;

    PrefixStateConfig cfg;
    cfg.page_tokens = kPageTokens;
    cfg.max_pool_pages = 2; // Tight budget: fits exactly one 512-token prefix.
    cfg.kv_layers = 1;
    cfg.opaque_layers = 1;
    cfg.page_bytes_per_layer = kPageBytes;
    cfg.store = &store;
    cfg.model_file_fingerprint = 0x436ULL;
    cfg.checkpoint_adapter = make_ssm_checkpoint_adapter();

    PrefixState state(std::move(cfg));

    const auto p1 = make_tokens(512, 1000);
    const auto p2 = make_tokens(512, 2000);
    const auto p3 = make_tokens(512, 3000);
    const std::vector<std::int32_t> prefixes[3] = {p1, p2, p3};
    const std::uint8_t k_seeds[3] = {0x11, 0x22, 0x33};
    const std::uint8_t v_seeds[3] = {0xA1, 0xB2, 0xC3};

    for (int i = 0; i < 3; ++i) {
        auto lease = state.acquire(prefixes[i], /*branch_id=*/static_cast<std::uint64_t>(i + 1));
        REQUIRE(lease.active());
        REQUIRE(lease.admitted());
        CHECK(lease.cache_n() == 0);
        REQUIRE(lease.page_table().size() == 2);
        for (const auto pid : lease.page_table()) {
            fill_kv_page(state.kv_pool_view(), pid, k_seeds[i], v_seeds[i]);
        }
        PrefixCheckpointData cp;
        cp.kind = CheckpointKind::TurnTip;
        cp.token_pos = 512;
        cp.branch_id = static_cast<std::uint64_t>(i + 1);
        cp.accounted_bytes = 256;
        cp.layer_blobs.emplace_back(256, static_cast<std::uint8_t>(0x50 + i));
        lease.record_checkpoint(std::move(cp));
        lease.commit(prefixes[i]);
        CHECK_FALSE(lease.active());
        CHECK(state.pinned_page_count() == 0);
    }

    // Returning to session 1 must restore warm from PrefixStore rather than Cold Prefill.
    auto lease_return = state.acquire(p1, /*branch_id=*/1);
    REQUIRE(lease_return.active());
    REQUIRE(lease_return.admitted());
    CHECK(lease_return.restored_from_store());
    CHECK(lease_return.cache_n() == 512);
    REQUIRE(lease_return.page_table().size() == 2);
    for (const auto pid : lease_return.page_table()) {
        CHECK(verify_kv_page(state.kv_pool_view(), pid, k_seeds[0], v_seeds[0]));
    }
    REQUIRE(lease_return.checkpoint() != nullptr);
    REQUIRE(lease_return.checkpoint()->layer_blobs.size() == 1);
    CHECK(lease_return.checkpoint()->layer_blobs[0][0] == 0x50);
    lease_return.commit(p1);
    CHECK(state.pinned_page_count() == 0);
}

TEST_CASE("PrefixState: headroom spill after store restore re-restores cleanly and keeps restored_from_store accurate") {
    TempDir tmp("prefix_state_headroom_spill");
    PrefixStore store(make_store_cfg(tmp.path, /*min_sync_tokens=*/256));

    constexpr std::uint32_t kPageTokens = 256;
    constexpr std::uint64_t kPageBytes = 4096;

    PrefixStateConfig cfg;
    cfg.page_tokens = kPageTokens;
    cfg.max_pool_pages = 2; // Fits p1 (512 tokens) with 0 headroom, not with +256 headroom.
    cfg.kv_layers = 1;
    cfg.opaque_layers = 1;
    cfg.page_bytes_per_layer = kPageBytes;
    cfg.store = &store;
    cfg.model_file_fingerprint = 0x436AULL;
    cfg.checkpoint_adapter = make_ssm_checkpoint_adapter();

    PrefixState state(std::move(cfg));

    const auto p1 = make_tokens(512, 4000);
    {
        auto lease = state.acquire(p1, /*branch_id=*/1);
        REQUIRE(lease.active());
        REQUIRE(lease.admitted());
        for (const auto pid : lease.page_table()) {
            fill_kv_page(state.kv_pool_view(), pid, 0x42, 0x99);
        }
        PrefixCheckpointData cp;
        cp.kind = CheckpointKind::TurnTip;
        cp.token_pos = 512;
        cp.branch_id = 1;
        cp.accounted_bytes = 256;
        cp.layer_blobs.emplace_back(256, 0x77);
        lease.record_checkpoint(std::move(cp));
        lease.commit(p1);
    }

    // Spill p1 to disk and clear RAM so the next acquire restores from store.
    REQUIRE(state.spill_all(/*clear_after=*/true) >= 1);

    // try_restore_from_store admits with headroom=0, then check_admission fails for headroom=768
    // (needs 3 new pages > 2 recoverable), triggering spill_and_retry_lookup().
    // p1 must be re-restored rather than wiped with a stale flag.
    auto rejected = state.acquire(p1, /*branch_id=*/1, /*gen_headroom_tokens=*/768);
    CHECK_FALSE(rejected.admitted());
    CHECK(rejected.restored_from_store());
    CHECK(rejected.cache_n() == 512);
    CHECK(state.pinned_page_count() == 0);

    // Subsequent acquire with 0 headroom hits the re-restored prefix warm in RAM.
    auto warm = state.acquire(p1, /*branch_id=*/1, /*gen_headroom_tokens=*/0);
    REQUIRE(warm.active());
    REQUIRE(warm.admitted());
    CHECK(warm.cache_n() == 512);
    CHECK_FALSE(warm.restored_from_store());
    REQUIRE(warm.page_table().size() == 2);
    for (const auto pid : warm.page_table()) {
        CHECK(verify_kv_page(state.kv_pool_view(), pid, 0x42, 0x99));
    }
    REQUIRE(warm.checkpoint() != nullptr);
    REQUIRE(warm.checkpoint()->layer_blobs.size() == 1);
    CHECK(warm.checkpoint()->layer_blobs[0][0] == 0x77);
    warm.commit(p1);
    CHECK(state.pinned_page_count() == 0);
}
