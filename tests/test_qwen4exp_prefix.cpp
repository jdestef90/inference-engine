#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/prefix_store.hpp>
#include <m1infer/core/qwen4exp_prefix.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/weights/gguf.hpp>

#include "qwen4exp_test_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace {

using namespace m1infer::core;
using q4test::kSynD;
using q4test::write_single_model;

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* name) {
        const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               (std::string(name) + "_" + std::to_string(unique));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::vector<std::int32_t> make_tokens(std::uint32_t count, std::int32_t salt = 0) {
    std::vector<std::int32_t> t(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        t[i] = static_cast<std::int32_t>((i * 7u + salt + 3u) % 12u);
    }
    return t;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return m;
}

struct Fixture {
    q4test::SingleModelFile file;
    std::unique_ptr<m1infer::weights::GgufFile> gguf;
    std::unique_ptr<Qwen4ExpRunner> runner;

    explicit Fixture(const std::string& stem)
        : file(write_single_model(stem, q4test::make_forward_model()))
        , gguf(std::make_unique<m1infer::weights::GgufFile>(
              m1infer::weights::GgufFile::open(file.path)))
        , runner(std::make_unique<Qwen4ExpRunner>(*gguf)) {}
};

Qwen4ExpPrefixPoolConfig pool_config(std::uint32_t max_pages = 32) {
    Qwen4ExpPrefixPoolConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_pool_pages = max_pages;
    return cfg;
}

} // namespace

TEST_CASE("Qwen4Exp SSM/PLE Prefix Checkpoint restores exactly") {
    Fixture f("m1infer_q4_prefix_cp");
    const auto& runner = *f.runner;
    Qwen4ExpPrefixPool pool(runner.config(), pool_config());

    const auto tokens = make_tokens(20, 1);
    auto state = runner.create_forward_state(128);
    (void)runner.eval_logits_f32(tokens, state, 0);

    const auto cp = pool.capture_checkpoint(state, CheckpointKind::TurnTip, 20, 1);
    CHECK(cp.token_pos == 20);
    CHECK(cp.effective_bytes() > 0);

    auto restored = runner.create_forward_state(128);
    pool.restore_checkpoint(restored, cp);
    REQUIRE(restored.ssm.size() == state.ssm.size());
    for (std::size_t l = 0; l < state.ssm.size(); ++l) {
        CHECK(restored.ssm[l].conv == state.ssm[l].conv);
        CHECK(restored.ssm[l].state == state.ssm[l].state);
        CHECK(restored.ple_conv[l] == state.ple_conv[l]);
    }

    // A checkpoint captured from a different layout is rejected.
    auto bad = cp;
    bad.layer_blobs[0].push_back(0);
    CHECK_THROWS_AS(pool.restore_checkpoint(restored, bad), std::runtime_error);
}

TEST_CASE("A 100% prefix hit resumes at the tip and evaluates no suffix tokens") {
    Fixture f("m1infer_q4_prefix_full_hit");
    const auto& runner = *f.runner;
    Qwen4ExpPrefixPool pool(runner.config(), pool_config());
    const auto tokens = make_tokens(300, 4);

    auto first_state = runner.create_forward_state(512);
    const auto first = runner.prefill_warm(tokens, pool, first_state, {.branch_id = 1});
    REQUIRE(first.cache_n == 0);
    REQUIRE(first.prompt_n == tokens.size());
    REQUIRE(!first.logits.empty());

    // Repeating the exact prompt is a 100% hit: the tip checkpoint carries the
    // hidden state, so the LM head runs without evaluating a single token.
    auto second_state = runner.create_forward_state(512);
    const auto second = runner.prefill_warm(tokens, pool, second_state, {.branch_id = 2});
    CHECK(second.cache_n == tokens.size());
    CHECK(second.prompt_n == 0);
    CHECK(second.checkpoints_captured == 0);
    REQUIRE(second.logits.size() == first.logits.size());
    CHECK(max_abs_diff(second.logits, first.logits) < 1e-4);
}

TEST_CASE("Branched Warm Prefix Turn reuses the LCP, shares KV Pages, and matches a cold run") {
    Fixture f("m1infer_q4_prefix_branch");
    const auto& runner = *f.runner;
    Qwen4ExpPrefixPool pool(runner.config(), pool_config());
    constexpr std::uint32_t kPrefix = 500;

    const auto full = make_tokens(640, 1);
    auto state = runner.create_forward_state(1024);
    const auto cold_res = runner.prefill_warm(
        full, pool, state, {.branch_id = 1, .system_prefix_len = kPrefix});
    CHECK(cold_res.cache_n == 0);
    CHECK(cold_res.prompt_n == full.size());
    REQUIRE(pool.cache().lookup(full).cache_n == full.size());

    // Branch diverges at token 500, i.e. inside a shared partial tail page.
    auto branch = std::vector<std::int32_t>(full.begin(), full.begin() + kPrefix);
    const auto extra = make_tokens(40, 9);
    branch.insert(branch.end(), extra.begin(), extra.end());

    auto branch_state = runner.create_forward_state(1024);
    const auto res = runner.prefill_warm(branch, pool, branch_state, {.branch_id = 2});
    CHECK(res.cache_n == kPrefix);
    CHECK(res.prompt_n == branch.size() - kPrefix);

    // Cold reference for the same branch.
    auto cold_state = runner.create_forward_state(1024);
    const auto cold = runner.eval_logits_f32(branch, cold_state, 0);

    CHECK(cosine(res.logits, cold) >= 0.9999);
    CHECK(max_abs_diff(res.logits, cold) < 2e-3);

    // The first, fully shared page is the same physical page in both branches,
    // while diverging in a shared tail page forced a copy-on-write.
    const auto full_match = pool.cache().lookup(full);
    const auto branch_match = pool.cache().lookup(branch);
    REQUIRE(!full_match.page_table.empty());
    REQUIRE(!branch_match.page_table.empty());
    CHECK(branch_match.page_table[0] == full_match.page_table[0]);
    CHECK(pool.cache().stats().cow_copies >= 1);
}

TEST_CASE("Warm-prefix reuse grows the KV pool past its initial page cap") {
    Fixture f("m1infer_q4_prefix_grow");
    const auto& runner = *f.runner;
    Qwen4ExpPrefixPoolConfig cfg;
    cfg.page_tokens = 8;
    cfg.max_pool_pages = 8; // 64 tokens: far below the prompt
    Qwen4ExpPrefixPool pool(runner.config(), cfg);
    const auto tokens = make_tokens(200, 6);

    auto state = runner.create_forward_state(256);
    const auto first = runner.prefill_warm(tokens, pool, state, {.branch_id = 1});
    CHECK(first.cache_n == 0);
    CHECK(first.prompt_n == tokens.size());
    CHECK(pool.max_pool_pages() >= (tokens.size() + 7) / 8);

    auto again = runner.create_forward_state(256);
    const auto hit = runner.prefill_warm(tokens, pool, again, {.branch_id = 2});
    CHECK(hit.cache_n == tokens.size());
    CHECK(hit.prompt_n == 0);

    // The shipped 64-page default is an initial size, not a hard cap: it grows
    // on demand so a prompt longer than 64 pages still gets a warm turn.
    Qwen4ExpPrefixPool capped(runner.config(), Qwen4ExpPrefixPoolConfig{});
    REQUIRE(capped.max_pool_pages() == 64);
    capped.ensure_capacity(65);
    CHECK(capped.max_pool_pages() >= 65);
}

TEST_CASE("Prefix Store spill and restore survives an engine restart") {
    TempDir dir("m1infer_q4_prefix_store");
    Fixture f("m1infer_q4_prefix_restart");
    const auto& runner = *f.runner;
    const auto tokens = make_tokens(600, 2);
    constexpr std::uint64_t kFingerprint = 0x1234567890ABCDEFULL;

    {
        PrefixStore store(PrefixStoreConfig{.store_dir = dir.path});
        Qwen4ExpPrefixPool pool(runner.config(), pool_config());
        pool.attach_prefix_store(&store, kFingerprint);

        auto state = runner.create_forward_state(1024);
        (void)runner.prefill_warm(tokens, pool, state, {.branch_id = 1});
        CHECK(pool.flush_to_prefix_store() >= 1);
        CHECK(store.stats().segment_count >= 1);
    }

    // Fresh process: new PrefixStore instance over the same directory and a new
    // KV pool with no in-memory branches.
    PrefixStore store(PrefixStoreConfig{.store_dir = dir.path});
    Qwen4ExpPrefixPool pool(runner.config(), pool_config());
    pool.attach_prefix_store(&store, kFingerprint);
    CHECK(pool.cache().lookup(tokens).cache_n == 0);

    double restore_ms = 0.0;
    CHECK(store.find_best_match(pool.prefix_store_scope(), tokens).has_value());
    CHECK(pool.try_restore_from_prefix_store(tokens, /*branch_id=*/7, &restore_ms));
    const auto st = store.stats();
    CHECK(st.corruptions_detected == 0);
    CHECK(st.restores >= 1);
    const auto match = pool.cache().lookup(tokens);
    CHECK(match.cache_n == tokens.size());
    REQUIRE(match.checkpoint != nullptr);
    CHECK(match.checkpoint->token_pos == tokens.size());
    CHECK(match.checkpoint->branch_id == 7);
    CHECK(store.stats().restores >= 1);

    // The restored checkpoint resumes the SSM state exactly: a warm suffix
    // matches a cold run over the whole sequence.
    auto warm_state = runner.create_forward_state(1024);
    const auto extended = [&] {
        auto t = tokens;
        const auto suffix = make_tokens(16, 5);
        t.insert(t.end(), suffix.begin(), suffix.end());
        return t;
    }();
    const auto warm = runner.eval_logits_f32_warm(extended, pool, warm_state, {.branch_id = 7});
    auto cold_state = runner.create_forward_state(1024);
    const auto cold = runner.eval_logits_f32(extended, cold_state, 0);
    CHECK(cosine(warm, cold) >= 0.9999);
}

TEST_CASE("Aborting mid-prefill preserves completed KV Pages and an abort-boundary checkpoint") {
    Fixture f("m1infer_q4_prefix_abort");
    const auto& runner = *f.runner;
    auto cfg = pool_config();
    cfg.periodic_checkpoint_interval = 256;
    cfg.abort_checkpoint_min_new_tokens = 64;
    Qwen4ExpPrefixPool pool(runner.config(), cfg);

    const auto long_tokens = make_tokens(1024, 7);
    auto state = runner.create_forward_state(2048);
    int calls = 0;
    const auto res = runner.prefill_warm(
        long_tokens, pool, state,
        {.branch_id = 1,
         .should_abort = [&]() { return ++calls > 9; } // abort after 9 * 64 = 576 tokens
        });
    CHECK(res.aborted);
    CHECK(res.prompt_n == 576);

    const auto done = pool.cache().lookup(long_tokens);
    CHECK(done.cache_n == 576);
    CHECK(done.page_table.size() == 3);
    REQUIRE(done.checkpoint != nullptr);
    CHECK(done.checkpoint->kind == CheckpointKind::AbortBoundary);
    CHECK(done.checkpoint->token_pos == 576);

    // Retrying the same prefix (plus new work) resumes from the abort boundary.
    auto retry = long_tokens;
    const auto more = make_tokens(32, 11);
    retry.insert(retry.end(), more.begin(), more.end());
    auto retry_state = runner.create_forward_state(2048);
    const auto res2 = runner.prefill_warm(retry, pool, retry_state, {.branch_id = 2});
    CHECK(res2.cache_n == 576);
    CHECK(res2.prompt_n == retry.size() - 576);
}

TEST_CASE("Qwen4ExpPrefixPool grows lazily from 64 pages within its RAM cap and exact ledger") {
    Fixture f("m1infer_q4_prefix_lazy_cap");
    const auto& runner = *f.runner;
    const auto& mcfg = runner.config();

    std::uint32_t n_attn = 0;
    for (std::uint32_t l = 0; l < mcfg.trunk_layer_count(); ++l) {
        if (mcfg.is_full_attention(l)) ++n_attn;
    }
    REQUIRE(n_attn > 0);

    Qwen4ExpPrefixPoolConfig cfg;
    cfg.page_tokens = 256;
    cfg.max_pool_pages = 64; // lazy initial allocation
    const std::uint64_t kv_per_page =
        static_cast<std::uint64_t>(n_attn) *
        (2ULL * cfg.page_tokens * q8_0_row_bytes(mcfg.n_kv_heads * mcfg.d_head) +
         ((cfg.indexer_k_pages && mcfg.indexer_head_count > 0 && mcfg.indexer_key_length > 0)
              ? static_cast<std::uint64_t>(cfg.page_tokens) * mcfg.indexer_key_length *
                    sizeof(std::uint16_t)
              : 0ULL));
    const std::uint64_t initial_kv = kv_per_page * 64ULL;
    // Cap allows 80 pages (less than 2x doubling to 128).
    const std::uint64_t cap_bytes = kv_per_page * 80ULL;
    cfg.max_ram_bytes = cap_bytes;

    MemoryLedger ledger(1.0);
    {
        Qwen4ExpPrefixPool pool(mcfg, cfg, &ledger);
        CHECK(pool.max_pool_pages() == 64);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == page_align(initial_kv));
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) < cap_bytes);

        // Growing to 70 must clamp doubling (128) to the 80-page cap, not overshoot.
        pool.ensure_capacity(70);
        CHECK(pool.max_pool_pages() == 80);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) ==
              page_align(initial_kv) + page_align(kv_per_page * 16ULL));
        CHECK(pool.reserved_ledger_bytes() == ledger.reserved_bytes(LedgerCategory::PrefixState));
        CHECK(pool.cache().config().max_ram_bytes <= cap_bytes);

        // Growing past the cap throws std::bad_alloc without mutating pool or ledger.
        const std::uint64_t reserved_before = ledger.reserved_bytes(LedgerCategory::PrefixState);
        CHECK_THROWS_AS(pool.ensure_capacity(81), std::bad_alloc);
        CHECK(pool.max_pool_pages() == 80);
        CHECK(ledger.reserved_bytes(LedgerCategory::PrefixState) == reserved_before);

        // Soft grow() returns false cleanly when MemoryLedger headroom is exhausted,
        // allowing ensure_turn_capacity() to keep the pool and evict LRU turns.
        const std::uint64_t filler = ledger.available_bytes();
        if (filler > 0) {
            ledger.reserve(filler, LedgerCategory::Caches);
        }
        CHECK_FALSE(pool.grow(81));
        CHECK(pool.ensure_turn_capacity(16, 0, pool.cap_pages()) == 80);
        if (filler > 0) {
            ledger.release(filler, LedgerCategory::Caches);
        }
    }
    CHECK(ledger.reserved_bytes() == 0);
}
