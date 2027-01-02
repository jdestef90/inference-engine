#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/prefix_store.hpp>
#include <m1infer/weights/xxhash64.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace m1infer::core;

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* name) {
        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / (std::string(name) + "_" + std::to_string(unique));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::int32_t> make_tokens(std::uint32_t count, std::int32_t base = 100) {
    std::vector<std::int32_t> out(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        out[i] = base + static_cast<std::int32_t>(i);
    }
    return out;
}

struct SyntheticKvStorage {
    std::uint32_t num_layers = 0;
    std::uint32_t num_pages = 0;
    std::uint64_t page_bytes = 0;
    std::vector<std::vector<std::uint8_t>> k_bufs;
    std::vector<std::vector<std::uint8_t>> v_bufs;

    SyntheticKvStorage(std::uint32_t layers, std::uint32_t pages, std::uint64_t pb)
        : num_layers(layers)
        , num_pages(pages)
        , page_bytes(pb)
        , k_bufs(layers, std::vector<std::uint8_t>(pages * pb, 0))
        , v_bufs(layers, std::vector<std::uint8_t>(pages * pb, 0)) {}

    void fill_page(std::uint32_t pid, std::uint64_t seed) {
        for (std::uint32_t l = 0; l < num_layers; ++l) {
            auto* kp = k_bufs[l].data() + static_cast<std::size_t>(pid) * page_bytes;
            auto* vp = v_bufs[l].data() + static_cast<std::size_t>(pid) * page_bytes;
            for (std::uint64_t i = 0; i < page_bytes; ++i) {
                kp[i] = static_cast<std::uint8_t>((seed + l * 31 + i * 7) & 0xFFu);
                vp[i] = static_cast<std::uint8_t>((seed + l * 53 + i * 11 + 3) & 0xFFu);
            }
        }
    }

    KvPoolView view() {
        KvPoolView v;
        v.page_bytes_per_layer = page_bytes;
        for (std::uint32_t l = 0; l < num_layers; ++l) {
            v.k_pools.push_back(k_bufs[l].data());
            v.v_pools.push_back(v_bufs[l].data());
        }
        return v;
    }
};

PrefixCheckpointData make_checkpoint(std::uint32_t token_pos,
                                     std::uint64_t branch_id,
                                     std::uint32_t num_layers,
                                     std::size_t bytes_per_layer,
                                     std::uint8_t seed) {
    PrefixCheckpointData cp;
    cp.kind = CheckpointKind::TurnTip;
    cp.token_pos = token_pos;
    cp.branch_id = branch_id;
    cp.layer_blobs.resize(num_layers);
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        cp.layer_blobs[l].resize(bytes_per_layer);
        for (std::size_t i = 0; i < bytes_per_layer; ++i) {
            cp.layer_blobs[l][i] = static_cast<std::uint8_t>((seed + l * 17 + i * 13) & 0xFFu);
        }
    }
    cp.accounted_bytes = static_cast<std::uint64_t>(num_layers) * bytes_per_layer;
    return cp;
}

} // namespace

TEST_CASE("Slice 2: 16 KiB extent alignment, atomic manifest persistence, and exact restore") {
    TempDir dir("m1infer_ps_slice2");

    // Verify default_store_dir() path structure.
    const auto def_dir = PrefixStore::default_store_dir().generic_string();
    CHECK(def_dir.find("Library/Caches/m1infer/prefix-store") != std::string::npos);

    // Verify compute_model_fingerprint() determinism & sensitivity.
    {
        const auto fp_file = dir.path / "model_a.bin";
        std::vector<std::uint8_t> bytes(256 * 1024, 0x42);
        {
            std::ofstream f(fp_file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        }
        const auto fp1 = PrefixStore::compute_model_fingerprint(fp_file);
        const auto fp2 = PrefixStore::compute_model_fingerprint(fp_file);
        CHECK(fp1 == fp2);
        CHECK(fp1 != 0);

        bytes[128 * 1024] = 0x99; // middle byte
        {
            std::ofstream f(fp_file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
        }
        const auto fp3 = PrefixStore::compute_model_fingerprint(fp_file);
        CHECK(fp3 != fp1);
    }

    PrefixStoreScope scope;
    scope.model_file_fingerprint = 0xCAFEBABE12345678ULL;
    scope.cache_format_version = kPrefixStoreFormatVersion;
    scope.kv_quant = PrefixKvQuant::Q8_0;
    scope.page_tokens = 256;
    scope.num_kv_layers = 2;
    scope.num_opaque_layers = 2;
    scope.kv_page_bytes_per_layer = 4096;

    const auto tokens = make_tokens(600, 1000); // 3 pages
    const std::vector<std::uint32_t> src_pids = {5, 1, 3};
    SyntheticKvStorage src_kv(2, 8, 4096);
    src_kv.fill_page(5, 11);
    src_kv.fill_page(1, 22);
    src_kv.fill_page(3, 33);
    const auto cp = make_checkpoint(600, 7, 2, 2048, 0x5A);

    std::uint64_t saved_seg_id = 0;
    std::uint64_t saved_file_size = 0;

    {
        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        cfg.use_nocache_io = true;
        PrefixStore store(cfg);

        // < 512 tokens must be skipped on sync flush.
        const auto short_tokens = make_tokens(511, 1000);
        const std::vector<std::uint32_t> short_pids = {5, 1};
        CHECK(!store.flush_sync(scope, short_tokens, short_pids, src_kv.view(), &cp).has_value());
        CHECK(store.stats().sync_flushes == 0);

        // >= 512 tokens flushes to a 16 KiB-aligned extent.
        const auto meta = store.flush_sync(scope, tokens, src_pids, src_kv.view(), &cp);
        REQUIRE(meta.has_value());
        saved_seg_id = meta->segment_id;
        saved_file_size = meta->total_file_size;

        CHECK(saved_file_size % kPrefixStoreAlignment == 0);
        const auto seg_file = store.segment_path(saved_seg_id);
        REQUIRE(std::filesystem::exists(seg_file));
        CHECK(std::filesystem::file_size(seg_file) == saved_file_size);
        CHECK(std::filesystem::file_size(seg_file) % kPrefixStoreAlignment == 0);

        // Inspect raw segment header & SliceDesc offsets for strict 16 KiB alignment.
        std::ifstream sf(seg_file, std::ios::binary);
        char magic[4]{};
        sf.read(magic, 4);
        CHECK(std::memcmp(magic, "M1PS", 4) == 0);
        sf.seekg(88); // data_region_offset in packed SegmentHeader
        std::uint64_t data_off = 0;
        sf.read(reinterpret_cast<char*>(&data_off), 8);
        CHECK(data_off >= kPrefixStoreAlignment);
        CHECK(data_off % kPrefixStoreAlignment == 0);
    }

    // Reopen PrefixStore in a fresh instance (simulating process restart).
    {
        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        PrefixStore store(cfg);

        const auto st = store.stats();
        CHECK(st.segment_count == 1);
        CHECK(st.total_disk_bytes == saved_file_size);

        // Query with tokens + 50 new suffix tokens -> matches the 600-token segment.
        auto query = tokens;
        for (int i = 0; i < 50; ++i) {
            query.push_back(99000 + i);
        }
        const auto match = store.find_best_match(scope, query);
        REQUIRE(match.has_value());
        CHECK(match->segment_id == saved_seg_id);
        CHECK(match->token_count == 600);
        CHECK(match->num_pages == 3);
        CHECK(match->has_checkpoint);

        // Restore into different physical page IDs {2, 4, 0}.
        SyntheticKvStorage dst_kv(2, 8, 4096);
        const std::vector<std::uint32_t> dst_pids = {2, 4, 0};
        const auto res = store.restore_segment(match->segment_id, dst_pids, dst_kv.view());
        REQUIRE(res.ok);
        CHECK(!res.corrupted);
        CHECK(res.tokens == tokens);
        REQUIRE(res.checkpoint.has_value());
        CHECK(res.checkpoint->token_pos == 600);
        CHECK(res.checkpoint->branch_id == 7);
        CHECK(res.checkpoint->layer_blobs == cp.layer_blobs);

        // Bit-for-bit KV page verification.
        for (std::size_t i = 0; i < src_pids.size(); ++i) {
            for (std::uint32_t l = 0; l < 2; ++l) {
                const auto* sp_k = src_kv.k_bufs[l].data() + static_cast<std::size_t>(src_pids[i]) * 4096;
                const auto* dp_k = dst_kv.k_bufs[l].data() + static_cast<std::size_t>(dst_pids[i]) * 4096;
                CHECK(std::memcmp(sp_k, dp_k, 4096) == 0);

                const auto* sp_v = src_kv.v_bufs[l].data() + static_cast<std::size_t>(src_pids[i]) * 4096;
                const auto* dp_v = dst_kv.v_bufs[l].data() + static_cast<std::size_t>(dst_pids[i]) * 4096;
                CHECK(std::memcmp(sp_v, dp_v, 4096) == 0);
            }
        }
        CHECK(store.stats().restores == 1);

        // Tail-only restore: pages [0, skip_pages) are trusted resident state
        // and must not be read or overwritten; only the missing tail is restored.
        SyntheticKvStorage dst_kv2(2, 8, 4096);
        for (std::uint32_t l = 0; l < 2; ++l) {
            std::memset(dst_kv2.k_bufs[l].data() + 2 * 4096, 0xAA, 4096);
            std::memset(dst_kv2.v_bufs[l].data() + 2 * 4096, 0xBB, 4096);
        }
        const auto res2 = store.restore_segment(match->segment_id, dst_pids, dst_kv2.view(),
                                               /*skip_pages=*/1);
        REQUIRE(res2.ok);
        CHECK(res2.tokens == tokens);
        REQUIRE(res2.checkpoint.has_value());
        for (std::uint32_t l = 0; l < 2; ++l) {
            // Resident page (logical 0 -> pid 2) untouched.
            const auto* rk = dst_kv2.k_bufs[l].data() + 2 * 4096;
            const auto* rv = dst_kv2.v_bufs[l].data() + 2 * 4096;
            CHECK(static_cast<unsigned char>(rk[0]) == 0xAAu);
            CHECK(static_cast<unsigned char>(rv[0]) == 0xBBu);
            // Tail pages restored bit-for-bit.
            for (std::size_t i = 1; i < src_pids.size(); ++i) {
                const auto* sp_k = src_kv.k_bufs[l].data() + static_cast<std::size_t>(src_pids[i]) * 4096;
                const auto* dp_k = dst_kv2.k_bufs[l].data() + static_cast<std::size_t>(dst_pids[i]) * 4096;
                CHECK(std::memcmp(sp_k, dp_k, 4096) == 0);
                const auto* sp_v = src_kv.v_bufs[l].data() + static_cast<std::size_t>(src_pids[i]) * 4096;
                const auto* dp_v = dst_kv2.v_bufs[l].data() + static_cast<std::size_t>(dst_pids[i]) * 4096;
                CHECK(std::memcmp(sp_v, dp_v, 4096) == 0);
            }
        }
    }
}

TEST_CASE("Slice 3: xxHash64 corruption detection, composite key invalidation, and disk LRU eviction") {
    // 1. Corruption detection: segment header/tokens, KV payload, checkpoint payload, and manifest.
    {
        TempDir dir("m1infer_ps_corrupt");
        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0x1111222233334444ULL;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 1;
        scope.kv_page_bytes_per_layer = 4096;

        const auto tokens = make_tokens(512, 10);
        const std::vector<std::uint32_t> pids = {0, 1};
        SyntheticKvStorage kv(1, 4, 4096);
        kv.fill_page(0, 1);
        kv.fill_page(1, 2);
        const auto cp = make_checkpoint(512, 1, 1, 2048, 0x33);

        auto flip_byte = [](const std::filesystem::path& p, std::uint64_t offset) {
            std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
            REQUIRE(f.good());
            f.seekg(static_cast<std::streamoff>(offset));
            char b = 0;
            f.read(&b, 1);
            b ^= 0x55;
            f.seekp(static_cast<std::streamoff>(offset));
            f.write(&b, 1);
            f.flush();
        };

        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        PrefixStore store(cfg);

        // (a) Corrupt header/tokens region (offset 120, inside SliceDesc/tokens).
        auto m1 = store.flush_sync(scope, tokens, pids, kv.view(), &cp);
        REQUIRE(m1.has_value());
        const auto p1 = store.segment_path(m1->segment_id);
        flip_byte(p1, 120);
        {
            SyntheticKvStorage dst(1, 4, 4096);
            const auto r = store.restore_segment(m1->segment_id, pids, dst.view());
            CHECK(!r.ok);
            CHECK(r.corrupted);
            CHECK(!std::filesystem::exists(p1));
            CHECK(store.stats().corruptions_detected >= 1);
            CHECK(store.stats().segment_count == 0);
        }

        // (b) Corrupt KV payload (offset kPrefixStoreAlignment + 16).
        auto m2 = store.flush_sync(scope, tokens, pids, kv.view(), &cp);
        REQUIRE(m2.has_value());
        const auto p2 = store.segment_path(m2->segment_id);
        flip_byte(p2, kPrefixStoreAlignment + 16);
        {
            SyntheticKvStorage dst(1, 4, 4096);
            const auto r = store.restore_segment(m2->segment_id, pids, dst.view());
            CHECK(!r.ok);
            CHECK(r.corrupted);
            CHECK(!std::filesystem::exists(p2));
        }

        // (c) Corrupt checkpoint payload (last aligned 16 KiB block).
        auto m3 = store.flush_sync(scope, tokens, pids, kv.view(), &cp);
        REQUIRE(m3.has_value());
        const auto p3 = store.segment_path(m3->segment_id);
        flip_byte(p3, m3->total_file_size - kPrefixStoreAlignment + 8);
        {
            SyntheticKvStorage dst(1, 4, 4096);
            const auto r = store.restore_segment(m3->segment_id, pids, dst.view());
            CHECK(!r.ok);
            CHECK(r.corrupted);
            CHECK(!std::filesystem::exists(p3));
        }

        // (d) Corrupt manifest.m1man -> reopening cleans up cleanly without throwing.
        auto m4 = store.flush_sync(scope, tokens, pids, kv.view(), &cp);
        REQUIRE(m4.has_value());
        flip_byte(store.manifest_path(), 10);
    }
    // Reopen after manifest corruption -> clean recovery.
    {
        TempDir dir2("m1infer_ps_corrupt_man");
        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0x1111222233334444ULL;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 0;
        scope.kv_page_bytes_per_layer = 4096;
        const auto tokens = make_tokens(512, 10);
        const std::vector<std::uint32_t> pids = {0, 1};
        SyntheticKvStorage kv(1, 4, 4096);
        {
            PrefixStore s(PrefixStoreConfig{.store_dir = dir2.path});
            REQUIRE(s.flush_sync(scope, tokens, pids, kv.view(), nullptr).has_value());
            std::fstream f(s.manifest_path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(8);
            char bad = 0x7F;
            f.write(&bad, 1);
        }
        PrefixStore s2(PrefixStoreConfig{.store_dir = dir2.path});
        CHECK(s2.stats().segment_count == 0);
        CHECK(s2.stats().corruptions_detected >= 1);
    }

    // 2. Composite key invalidation: model fingerprint, cache_format_version, kv_quant.
    {
        TempDir dir("m1infer_ps_keys");
        PrefixStore store(PrefixStoreConfig{.store_dir = dir.path});

        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0xAAAAULL;
        scope.cache_format_version = 1;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 0;
        scope.kv_page_bytes_per_layer = 4096;

        const auto tokens = make_tokens(512, 200);
        const std::vector<std::uint32_t> pids = {0, 1};
        SyntheticKvStorage kv(1, 2, 4096);
        REQUIRE(store.flush_sync(scope, tokens, pids, kv.view(), nullptr).has_value());

        CHECK(store.find_best_match(scope, tokens).has_value());

        auto diff_model = scope;
        diff_model.model_file_fingerprint = 0xBBBBULL;
        CHECK(!store.find_best_match(diff_model, tokens).has_value());

        auto diff_ver = scope;
        diff_ver.cache_format_version = 2;
        CHECK(!store.find_best_match(diff_ver, tokens).has_value());

        auto diff_quant = scope;
        diff_quant.kv_quant = PrefixKvQuant::F16;
        CHECK(!store.find_best_match(diff_quant, tokens).has_value());
    }

    // 3. Disk LRU quota eviction.
    {
        TempDir dir("m1infer_ps_lru");
        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0xDEADULL;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 0;
        scope.kv_page_bytes_per_layer = 4096;

        // Each segment is 16 KiB header + 16 KiB K + 16 KiB V = 48 KiB.
        // Set max_bytes = 100 KiB -> fits 2 segments, evicts 1 on 3rd flush.
        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        cfg.max_bytes = 100ULL * 1024ULL;
        PrefixStore store(cfg);

        const std::vector<std::uint32_t> pids = {0, 1};
        SyntheticKvStorage kv(1, 2, 4096);
        const auto tok_a = make_tokens(512, 1000);
        const auto tok_b = make_tokens(512, 2000);
        const auto tok_c = make_tokens(512, 3000);

        auto ma = store.flush_sync(scope, tok_a, pids, kv.view(), nullptr);
        auto mb = store.flush_sync(scope, tok_b, pids, kv.view(), nullptr);
        REQUIRE(ma.has_value());
        REQUIRE(mb.has_value());

        // Restore A to bump its LRU sequence above B.
        SyntheticKvStorage dst(1, 2, 4096);
        REQUIRE(store.restore_segment(ma->segment_id, pids, dst.view()).ok);

        // Flushing C must evict B (oldest) while keeping A and C.
        auto mc = store.flush_sync(scope, tok_c, pids, kv.view(), nullptr);
        REQUIRE(mc.has_value());

        CHECK(store.stats().total_disk_bytes <= cfg.max_bytes);
        CHECK(store.stats().segment_count == 2);
        CHECK(store.stats().disk_evictions == 1);
        CHECK(store.find_best_match(scope, tok_a).has_value());
        CHECK(!store.find_best_match(scope, tok_b).has_value());
        CHECK(store.find_best_match(scope, tok_c).has_value());
        CHECK(!std::filesystem::exists(store.segment_path(mb->segment_id)));
    }
}

TEST_CASE("Slice 4: Throttled async write-behind (>= 2,048 tokens) and expert-streaming pause hook") {
    // 1. Async skip < 2048 tokens, pause while expert_streaming_busy, resume & restore.
    {
        TempDir dir("m1infer_ps_async");
        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        cfg.async_write_chunk_bytes = 64ULL * 1024ULL; // 64 KiB chunks
        PrefixStore store(cfg);

        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0x5555666677778888ULL;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 1;
        scope.kv_page_bytes_per_layer = 32ULL * 1024ULL; // 8 pages = 256 KiB per K/V slice

        // < 2048 tokens must be skipped.
        {
            OwnedPrefixPayload small;
            small.scope = scope;
            small.tokens = make_tokens(2047, 1);
            CHECK(!store.enqueue_async_write(std::move(small)));
            CHECK(store.stats().async_enqueued == 0);
        }

        // >= 2048 tokens while expert streaming is busy -> pauses cleanly.
        const auto tokens = make_tokens(2048, 100);
        const std::uint32_t num_pages = 8;
        OwnedPrefixPayload job;
        job.scope = scope;
        job.tokens = tokens;
        job.k_pages.resize(1, std::vector<std::uint8_t>(num_pages * scope.kv_page_bytes_per_layer, 0xAB));
        job.v_pages.resize(1, std::vector<std::uint8_t>(num_pages * scope.kv_page_bytes_per_layer, 0xCD));
        job.has_checkpoint = true;
        job.checkpoint = make_checkpoint(2048, 9, 1, 512ULL * 1024ULL, 0x77);
        job.is_branch_tip = true;
        const auto expected_k = job.k_pages[0];
        const auto expected_v = job.v_pages[0];
        const auto expected_cp = job.checkpoint.layer_blobs;

        store.set_expert_streaming_busy(true);
        CHECK(store.is_expert_streaming_busy());
        CHECK(store.enqueue_async_write(std::move(job)));

        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        CHECK(store.stats().async_completed == 0);
        CHECK(!store.find_best_match(scope, tokens).has_value());

        // Clear busy signal and drain -> completes and restores bit-for-bit.
        store.set_expert_streaming_busy(false);
        store.drain_async_writes();
        CHECK(store.stats().async_completed == 1);

        const auto m = store.find_best_match(scope, tokens);
        REQUIRE(m.has_value());
        CHECK(m->token_count == 2048);

        SyntheticKvStorage dst_kv(1, num_pages, scope.kv_page_bytes_per_layer);
        std::vector<std::uint32_t> dst_pids = {0, 1, 2, 3, 4, 5, 6, 7};
        const auto res = store.restore_segment(m->segment_id, dst_pids, dst_kv.view());
        REQUIRE(res.ok);
        CHECK(dst_kv.k_bufs[0] == expected_k);
        CHECK(dst_kv.v_bufs[0] == expected_v);
        REQUIRE(res.checkpoint.has_value());
        CHECK(res.checkpoint->layer_blobs == expected_cp);
    }

    // 2. Mid-write pause hook + clean destruction while busy is still true.
    {
        TempDir dir("m1infer_ps_async_hook");
        PrefixStoreConfig cfg;
        cfg.store_dir = dir.path;
        cfg.async_write_chunk_bytes = 64ULL * 1024ULL;
        PrefixStore store(cfg);

        std::atomic<int> hook_calls{0};
        std::atomic<bool> force_busy{false};
        store.set_expert_streaming_busy_hook([&]() {
            const int c = hook_calls.fetch_add(1);
            if (c >= 2 && c <= 5) {
                return true; // Pause mid-write for a few checks
            }
            return force_busy.load();
        });

        PrefixStoreScope scope;
        scope.model_file_fingerprint = 0x9999ULL;
        scope.kv_quant = PrefixKvQuant::Q8_0;
        scope.page_tokens = 256;
        scope.num_kv_layers = 1;
        scope.num_opaque_layers = 0;
        scope.kv_page_bytes_per_layer = 64ULL * 1024ULL;

        OwnedPrefixPayload job;
        job.scope = scope;
        job.tokens = make_tokens(2048, 500);
        job.k_pages.resize(1, std::vector<std::uint8_t>(8 * 64ULL * 1024ULL, 0x11));
        job.v_pages.resize(1, std::vector<std::uint8_t>(8 * 64ULL * 1024ULL, 0x22));

        CHECK(store.enqueue_async_write(std::move(job)));
        store.drain_async_writes();
        CHECK(store.stats().async_completed == 1);
        CHECK(store.stats().async_pauses >= 1);

        // Now enqueue a job while busy=true and destroy `store` immediately (must not deadlock).
        force_busy.store(true);
        OwnedPrefixPayload job2;
        job2.scope = scope;
        job2.tokens = make_tokens(2048, 900);
        job2.k_pages.resize(1, std::vector<std::uint8_t>(8 * 64ULL * 1024ULL, 0x33));
        job2.v_pages.resize(1, std::vector<std::uint8_t>(8 * 64ULL * 1024ULL, 0x44));
        CHECK(store.enqueue_async_write(std::move(job2)));
    }
}

TEST_CASE("Slice 4b: async write-behind queue is RAM-bounded") {
    TempDir dir("m1infer_ps_async_cap");
    PrefixStoreConfig cfg;
    cfg.store_dir = dir.path;
    cfg.async_write_chunk_bytes = 64ULL * 1024ULL;
    cfg.max_async_queue_bytes = 1ULL * 1024ULL * 1024ULL; // 1 MiB
    PrefixStore store(cfg);

    PrefixStoreScope scope;
    scope.model_file_fingerprint = 0xAAAABBBBCCCCDDDDULL;
    scope.kv_quant = PrefixKvQuant::Q8_0;
    scope.page_tokens = 256;
    scope.num_kv_layers = 1;
    scope.num_opaque_layers = 0;
    scope.kv_page_bytes_per_layer = 32ULL * 1024ULL;

    // ~520 KiB per payload: two do not fit in the 1 MiB cap.
    auto make_job = [&](std::int32_t base) {
        OwnedPrefixPayload job;
        job.scope = scope;
        job.tokens = make_tokens(2048, base);
        job.k_pages.resize(1, std::vector<std::uint8_t>(8 * 32ULL * 1024ULL, 0x55));
        job.v_pages.resize(1, std::vector<std::uint8_t>(8 * 32ULL * 1024ULL, 0x66));
        return job;
    };

    // Pause the writer so both payloads stay queued.
    store.set_expert_streaming_busy(true);
    const auto tokens_a = make_tokens(2048, 10);
    const auto tokens_b = make_tokens(2048, 5000);
    CHECK(store.async_write_fits(600ULL * 1024ULL));
    CHECK(store.enqueue_async_write(make_job(10)));
    CHECK(store.enqueue_async_write(make_job(5000)));
    // The oldest payload was dropped to make room for the newest.
    CHECK(store.stats().async_dropped == 1);

    // An oversized payload is refused before any copy is made.
    CHECK_FALSE(store.async_write_fits(4ULL * 1024ULL * 1024ULL));
    OwnedPrefixPayload huge = make_job(9000);
    huge.k_pages[0].resize(4ULL * 1024ULL * 1024ULL, 0x77);
    CHECK_FALSE(store.enqueue_async_write(std::move(huge)));
    CHECK(store.stats().async_rejected >= 1);

    store.set_expert_streaming_busy(false);
    store.drain_async_writes();
    CHECK(store.stats().async_completed == 1);
    CHECK_FALSE(store.find_best_match(scope, tokens_a).has_value());
    REQUIRE(store.find_best_match(scope, tokens_b).has_value());
}

TEST_CASE("Streaming XxHash64 matches one-shot xxhash64 across sizes and split points") {
    std::vector<std::uint8_t> data(1000);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<std::uint8_t>((i * 37 + 13) & 0xFFu);
    }
    for (std::size_t len : {std::size_t{0}, std::size_t{1}, std::size_t{4}, std::size_t{31},
                            std::size_t{32}, std::size_t{33}, std::size_t{1000}}) {
        const std::uint64_t expected =
            m1infer::weights::xxhash64(data.data(), len, 0x123456789ABCDEF0ULL);
        for (std::size_t step : {std::size_t{1}, std::size_t{7}, std::size_t{32}, std::size_t{64}}) {
            m1infer::weights::XxHash64 h(0x123456789ABCDEF0ULL);
            for (std::size_t off = 0; off < len; off += step) {
                h.update(data.data() + off, std::min(step, len - off));
            }
            CHECK(h.digest() == expected);
        }
    }
}
