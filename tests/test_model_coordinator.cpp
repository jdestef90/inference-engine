#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <m1infer/core/model_coordinator.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/server/generation_engine.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace m1infer::core;
using namespace m1infer::server;
using namespace std::chrono_literals;

// Fake at the GenerationEngine seam: records an event log so tests can assert
// the zero-overlap protocol order (flush -> release -> verify -> load) and
// that two models are never simultaneously resident.
class FakeEngine final : public GenerationEngine {
public:
    mutable std::mutex mutex;
    std::vector<std::string> events;
    std::filesystem::path loaded_path;
    std::string loaded_id;
    std::uint64_t resident = 0;
    std::uint64_t bytes_a = 1000;
    std::uint64_t bytes_b = 2000;
    int load_calls = 0;
    int unload_calls = 0;
    int flush_calls = 0;
    std::size_t flush_result = 1;
    int shed_calls = 0;
    std::vector<std::size_t> trim_steps;
    std::vector<std::uint32_t> chunk_values;
    std::uint32_t chunk = 2048;
    std::uint64_t resident_at_load_max = 0;
    int overlap_violations = 0;
    bool unload_leaves_resident = false;
    bool fail_load_b = false;
    bool block_generate = false;
    std::atomic<bool> entered{false};
    std::atomic<bool> release_generate{false};
    std::atomic<int> aborted_count{0};
    double simulated_prefix_restore_ms = 1.25;

    std::vector<std::string> events_snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return events;
    }
    int count_event(const std::string& needle) {
        int n = 0;
        for (const auto& e : events_snapshot()) {
            if (e.find(needle) != std::string::npos) ++n;
        }
        return n;
    }

    std::uint32_t max_context_tokens(const ModelEntry&) override { return 100000; }
    std::uint32_t prompt_token_count(const ModelEntry&, std::string_view) override { return 4; }
    std::string chat_template(const ModelEntry&) override { return ""; }

    GenerationResult generate(const ModelEntry& entry, std::string_view,
                              const ResolvedSampling&, std::uint32_t, std::uint64_t,
                              const GenerationCallbacks& cbs) override {
        entered.store(true);
        {
            std::lock_guard<std::mutex> lock(mutex);
            events.push_back("generate:" + entry.id);
        }
        auto aborted = [&]() { return cbs.should_abort && cbs.should_abort(); };
        if (block_generate) {
            while (!release_generate.load()) {
                if (aborted()) break;
                std::this_thread::sleep_for(1ms);
            }
        }
        GenerationResult r;
        r.prompt_tokens = 4;
        r.timings.prefix_restore_ms = simulated_prefix_restore_ms;
        if (aborted()) {
            ++aborted_count;
            r.stop = StopKind::Aborted;
            return r;
        }
        if (cbs.on_token) cbs.on_token("ok");
        r.timings.predicted_n = 1;
        return r;
    }

    void load_model(const m1infer::core::ModelDescriptor& entry,
                    const std::function<void()>&) override {
        if (fail_load_b && entry.id == "model-b") {
            throw std::runtime_error("unsupported architecture");
        }
        std::lock_guard<std::mutex> lock(mutex);
        ++load_calls;
        if (!loaded_path.empty() && loaded_path != entry.canonical_path()) {
            ++overlap_violations; // load began while outgoing still resident
        }
        resident_at_load_max = std::max(resident_at_load_max, resident);
        events.push_back("load:" + entry.id);
        loaded_path = entry.canonical_path();
        loaded_id = entry.id;
        resident = (entry.path.filename().string().find("b.gguf") != std::string::npos) ? bytes_b : bytes_a;
    }

    std::size_t flush_prefix_state_on_shutdown() override {
        std::lock_guard<std::mutex> lock(mutex);
        ++flush_calls;
        events.push_back("flush");
        return flush_result;
    }

    void unload() override {
        std::lock_guard<std::mutex> lock(mutex);
        ++unload_calls;
        events.push_back("unload");
        loaded_path.clear();
        loaded_id.clear();
        resident = unload_leaves_resident ? 123 : 0;
    }

    std::size_t shed_cold_prefix_state() override {
        std::lock_guard<std::mutex> lock(mutex);
        ++shed_calls;
        events.push_back("shed");
        return 1;
    }

    bool trim_expert_cache(std::size_t bytes) override {
        std::lock_guard<std::mutex> lock(mutex);
        trim_steps.push_back(bytes);
        events.push_back("trim:" + std::to_string(bytes));
        return true;
    }

    void set_prefill_chunk_tokens(std::uint32_t tokens) override {
        std::lock_guard<std::mutex> lock(mutex);
        chunk = tokens;
        chunk_values.push_back(tokens);
        events.push_back("chunk:" + std::to_string(tokens));
    }
    std::uint32_t prefill_chunk_tokens() const override { return chunk; }

    std::uint64_t resident_model_bytes() const override {
        std::lock_guard<std::mutex> lock(mutex);
        return resident;
    }

    EngineStatus status() const override {
        std::lock_guard<std::mutex> lock(mutex);
        EngineStatus st;
        st.loaded = !loaded_path.empty();
        st.model_id = loaded_id;
        st.residency_mode = st.loaded ? "RAM-Resident" : "";
        st.ledger_reserved_bytes = resident;
        st.ledger_weights_bytes = resident;
        st.prefill_chunk_tokens = chunk;
        return st;
    }
};

// Fake at the MemoryPressureListener port: the test keeps the shared state so
// it can emit levels (and observe start/stop) after the coordinator owns the
// listener.
struct FakePressureState {
    MemoryPressureListener::Sink sink;
    int starts = 0;
    int stops = 0;
    bool available = true;
};

class FakeMemoryPressureListener final : public MemoryPressureListener {
public:
    explicit FakeMemoryPressureListener(std::shared_ptr<FakePressureState> state)
        : state_(std::move(state)) {}

    bool start(Sink sink) override {
        ++state_->starts;
        if (!state_->available) return false;
        state_->sink = std::move(sink);
        return true;
    }
    void stop() override {
        state_->sink = {};
        ++state_->stops;
    }

private:
    std::shared_ptr<FakePressureState> state_;
};

ModelEntry entry_a(std::uint32_t idle = 600) {
    ModelEntry e;
    e.id = "model-a";
    e.path = "/tmp/coordinator/a.gguf";
    e.idle_evict_sec = idle;
    return e;
}
ModelEntry entry_b(std::uint32_t idle = 600) {
    ModelEntry e;
    e.id = "model-b";
    e.path = "/tmp/coordinator/b.gguf";
    e.idle_evict_sec = idle;
    return e;
}
ModelEntry alias_a() {
    ModelEntry e;
    e.id = "model-a-alias";
    e.path = "/tmp/coordinator/a.gguf";
    return e;
}

TEST_CASE("coordinator: same-weight alias switches in 0ms with no reload or flush") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());

    coord.preload(entry_a());
    REQUIRE(f->load_calls == 1);
    REQUIRE(coord.loaded_model_id() == "model-a");

    int keepalives = 0;
    auto lease = coord.acquire_turn(alias_a(), [&] { ++keepalives; });
    CHECK(lease.outcome().alias_same_weight);
    CHECK_FALSE(lease.outcome().swapped);
    CHECK(lease.outcome().swap_ms == 0.0);
    CHECK(f->load_calls == 1);   // weights never reloaded
    CHECK(f->unload_calls == 0); // never unloaded
    CHECK(f->flush_calls == 0);  // Prefix State never flushed/lost
    CHECK(coord.loaded_model_id() == "model-a-alias");
}

TEST_CASE("coordinator: cross-model swap follows zero-overlap protocol with keep-alives") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());
    REQUIRE(f->resident == f->bytes_a);

    int keepalives = 0;
    {
        auto lease = coord.acquire_turn(entry_b(), [&] { ++keepalives; });
        CHECK(lease.outcome().swapped);
        CHECK_FALSE(lease.outcome().alias_same_weight);
        CHECK(lease.outcome().swap_ms > 0.0);
        // Simulate the following generate consuming the restore timing.
        GenerationCallbacks cbs;
        cbs.on_token = [](std::string_view) {};
        auto r = f->generate(entry_b(), "prompt", ResolvedSampling{}, 1, 0, cbs);
        CHECK(r.timings.prefix_restore_ms == doctest::Approx(1.25));
    }

    const auto ev = f->events_snapshot();
    // Exact protocol suffix: flush >=512 state, release outgoing, load incoming.
    REQUIRE(ev.size() >= 4);
    CHECK(ev[ev.size() - 4] == "flush");
    CHECK(ev[ev.size() - 3] == "unload");
    CHECK(ev[ev.size() - 2] == "load:model-b");
    CHECK(ev[ev.size() - 1] == "generate:model-b");
    CHECK(f->overlap_violations == 0);
    // Second load began only after ledger reached 0 (resident_at_load_max is
    // sampled before the first load overwrites; preload saw 0 too).
    CHECK(f->resident_at_load_max == 0);
    CHECK(keepalives >= 1); // SSE keep-alive emitted during the swap turn
    CHECK(f->resident == f->bytes_b);
    CHECK(coord.state() == CoordinatorState::Loaded);
}

TEST_CASE("coordinator: first load from unloaded boots empty then loads on demand") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    CHECK(coord.state() == CoordinatorState::Unloaded);
    CHECK_FALSE(coord.loaded());
    CHECK(f->load_calls == 0);

    auto lease = coord.acquire_turn(entry_a(), {});
    CHECK(lease.outcome().swapped);
    CHECK(f->load_calls == 1);
    CHECK(f->unload_calls == 0);
}

TEST_CASE("coordinator: failed incoming load leaves coordinator honestly unloaded") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    f->fail_load_b = true;
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    bool threw = false;
    try {
        auto lease = coord.acquire_turn(entry_b(), {});
        (void)lease;
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    // Outgoing A was flushed + released before the failed load; B never
    // became resident and the coordinator does not claim either is loaded.
    CHECK(f->count_event("unload") == 1);
    CHECK(f->resident == 0);
    CHECK(coord.state() == CoordinatorState::Unloaded);
    CHECK_FALSE(coord.loaded());
    CHECK(coord.loaded_model_id().empty());
}

TEST_CASE("coordinator: synchronous unload returns only at zero resident bytes") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    auto result = coord.unload(UnloadOptions{});
    CHECK(result.resident_bytes == 0);
    CHECK(result.flushed_segments == 1);
    CHECK(coord.state() == CoordinatorState::Unloaded);
    CHECK(f->resident == 0);
}

TEST_CASE("coordinator: unload refuses to report success while resident bytes remain") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    f->unload_leaves_resident = true;
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    bool threw = false;
    try {
        (void)coord.unload(UnloadOptions{});
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(f->resident == 123);
}

TEST_CASE("coordinator: draining unload waits for the active turn, force unload cancels it") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    f->block_generate = true;
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    // --- drain: unload {} must not complete while the turn is active ---
    std::atomic<int> drain_done{0};
    std::thread turn([&] {
        auto lease = coord.acquire_turn(entry_a(), {});
        GenerationCallbacks cbs;
        cbs.should_abort = [&] { return coord.cancel_requested(); };
        (void)f->generate(entry_a(), "prompt", ResolvedSampling{}, 1, 0, cbs);
    });
    REQUIRE([&] {
        for (int i = 0; i < 500 && !f->entered.load(); ++i) std::this_thread::sleep_for(2ms);
        return f->entered.load();
    }());
    std::thread drain_thread([&] {
        try {
            (void)coord.unload(UnloadOptions{});
        } catch (const std::exception&) {
        }
        drain_done.store(1);
    });
    std::this_thread::sleep_for(150ms);
    CHECK(drain_done.load() == 0); // still draining, not a 200 yet
    CHECK(coord.state() == CoordinatorState::Unloading);
    // New turns during unload are rejected (503 at the HTTP layer).
    bool rejected = false;
    try {
        auto lease = coord.acquire_turn(entry_a(), {});
        (void)lease;
    } catch (const ModelCoordinator::UnavailableError&) {
        rejected = true;
    }
    CHECK(rejected);
    f->release_generate.store(true);
    drain_thread.join();
    turn.join();
    CHECK(drain_done.load() == 1);
    CHECK(coord.state() == CoordinatorState::Unloaded);
    CHECK(f->aborted_count.load() == 0);

    // --- force: unload {force:true} cancels the active turn promptly ---
    f->entered.store(false);
    f->release_generate.store(false);
    f->block_generate = true;
    coord.preload(entry_a());
    std::thread turn2([&] {
        auto lease = coord.acquire_turn(entry_a(), {});
        GenerationCallbacks cbs;
        cbs.should_abort = [&] { return coord.cancel_requested(); };
        (void)f->generate(entry_a(), "prompt", ResolvedSampling{}, 1, 0, cbs);
    });
    REQUIRE([&] {
        for (int i = 0; i < 500 && !f->entered.load(); ++i) std::this_thread::sleep_for(2ms);
        return f->entered.load();
    }());
    const auto t0 = std::chrono::steady_clock::now();
    auto result = coord.unload(UnloadOptions{.force = true});
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    turn2.join();
    CHECK(result.resident_bytes == 0);
    CHECK(elapsed_ms < 2000.0);
    CHECK(f->aborted_count.load() >= 1); // turn was cancelled, not awaited to completion
    CHECK(coord.state() == CoordinatorState::Unloaded);
}

TEST_CASE("coordinator: idle eviction flushes and unloads after idle_evict_sec, 0 disables") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    auto now = std::chrono::steady_clock::time_point{};
    ModelCoordinator coord(fake.get(), [&] { return now; });

    coord.preload(entry_a(600));
    now += 599s;
    CHECK_FALSE(coord.tick_idle());
    CHECK(coord.loaded());
    now += 2s;
    CHECK(coord.tick_idle());
    CHECK_FALSE(coord.loaded());
    CHECK(f->flush_calls >= 1); // Prefix State flushed before release
    CHECK(f->resident == 0);

    // 0 = disabled: never evicts however long the idle gap.
    now += 100000s;
    coord.preload(entry_a(0));
    now += 100000s;
    CHECK_FALSE(coord.tick_idle());
    CHECK(coord.loaded());
    CHECK(coord.idle_evict_sec() == 0);
}

TEST_CASE("coordinator: memory-pressure ladder shed -> trim -> chunk step-down -> 503") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());
    const std::size_t base_events = f->events_snapshot().size();

    coord.handle_memory_pressure(MemoryPressureLevel::Warn);
    CHECK(f->shed_calls == 1); // rung 1: shed cold Prefix State
    CHECK(f->trim_steps.empty());
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn);
    REQUIRE(f->trim_steps.size() == 1);
    CHECK(f->trim_steps[0] == 256ULL * 1024 * 1024); // rung 2: Expert Cache trim step
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn);
    CHECK(f->chunk == 1024); // rung 3: 2048 -> 1024
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn);
    CHECK(f->chunk == 512); // rung 4: 1024 -> 512
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn);
    CHECK_FALSE(coord.accepting_turns()); // rung 5: retryable 503 to new turns
    CHECK(coord.reject_reason() == ModelCoordinator::RejectReason::MemoryPressure);
    bool rejected = false;
    try {
        auto lease = coord.acquire_turn(entry_a(), {});
        (void)lease;
    } catch (const ModelCoordinator::UnavailableError&) {
        rejected = true;
    }
    CHECK(rejected);

    // Relief resets the ladder and restores the default chunk.
    coord.handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(coord.accepting_turns());
    CHECK(f->chunk == 2048);
    CHECK(coord.pressure_rung() == 0);
    (void)base_events;
}

TEST_CASE("coordinator: critical memory pressure runs the whole ladder in one event") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    coord.handle_memory_pressure(MemoryPressureLevel::Critical);
    CHECK(f->shed_calls == 1);
    REQUIRE(f->trim_steps.size() == 1);
    CHECK(f->chunk == 512);
    CHECK_FALSE(coord.accepting_turns());
    const auto ev = f->events_snapshot();
    const auto shed_pos = std::find(ev.begin(), ev.end(), "shed") - ev.begin();
    const auto trim_pos = std::find_if(ev.begin(), ev.end(),
                                       [](const std::string& e) { return e.rfind("trim:", 0) == 0; }) -
                          ev.begin();
    const auto c1024_pos = std::find(ev.begin(), ev.end(), "chunk:1024") - ev.begin();
    const auto c512_pos = std::find(ev.begin(), ev.end(), "chunk:512") - ev.begin();
    CHECK(shed_pos < trim_pos);
    CHECK(trim_pos < c1024_pos);
    CHECK(c1024_pos < c512_pos);
}

// ---------------------------------------------------------------------------
// Unified engine live path (code-review finding #1): the engine the CLI
// actually builds must route load/shed/trim/chunk to the selected family
// strategy. A missing weights file must surface as a throw from load_model --
// never as a coordinator "Loaded" claim over empty pools (the old base-class
// no-op load_model made --preload lie).
// ---------------------------------------------------------------------------

TEST_CASE("unified engine: load_model for a missing file throws instead of no-op success") {
    RealEngineConfig ecfg;
    ecfg.prefix_store_dir = std::filesystem::temp_directory_path() / "m1infer-unified-test-ps";
    auto engine = make_unified_engine(std::move(ecfg));
    ModelEntry missing;
    missing.id = "missing";
    missing.path = "/tmp/m1infer-definitely-missing-model.gguf";

    bool threw = false;
    try {
        engine->load_model(missing, {});
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_FALSE(engine->status().loaded);
    CHECK(engine->resident_model_bytes() == 0);

    // The coordinator must not claim Loaded when the real load fails.
    ModelCoordinator coord(engine.get());
    bool preload_threw = false;
    try {
        coord.preload(missing);
    } catch (const std::exception&) {
        preload_threw = true;
    }
    CHECK(preload_threw);
    CHECK_FALSE(coord.loaded());
    CHECK(coord.state() == CoordinatorState::Unloaded);
}

TEST_CASE("unified engine: chunk step-down and pressure rungs reach the picked engine") {
    auto engine = make_unified_engine(RealEngineConfig{});
    CHECK(engine->prefill_chunk_tokens() == 2048);
    engine->set_prefill_chunk_tokens(512);
    CHECK(engine->prefill_chunk_tokens() == 512);
    // Unloaded: shedding/trimming are honest no-ops delegated to the picked
    // (unloaded) engine, not fabricated successes.
    CHECK(engine->shed_cold_prefix_state() == 0);
    CHECK_FALSE(engine->trim_expert_cache(256ULL * 1024 * 1024));
    engine->set_prefill_chunk_tokens(2048);
    CHECK(engine->prefill_chunk_tokens() == 2048);
}

TEST_CASE("coordinator: rung-1 shed and rung-2 expert cache trim synchronize with active turn") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    {
        auto lease = coord.acquire_turn(entry_a(), {});
        REQUIRE(lease.valid());
        coord.handle_memory_pressure(MemoryPressureLevel::Critical);
        // Active turn holds turn_mutex_: neither shed nor trim may race it.
        CHECK(f->shed_calls == 0);
        CHECK(f->trim_steps.empty());
        CHECK(f->chunk == 512);
        CHECK_FALSE(coord.accepting_turns());
    }

    coord.handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(f->chunk == 2048);
    CHECK(coord.accepting_turns());

    // With no active turn, Critical runs both shed and trim.
    coord.handle_memory_pressure(MemoryPressureLevel::Critical);
    CHECK(f->shed_calls == 1);
    REQUIRE(f->trim_steps.size() == 1);
    CHECK(f->trim_steps[0] == 256ULL * 1024 * 1024);
}

TEST_CASE("coordinator: injected pressure levels drive the ladder through the port") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    auto state = std::make_shared<FakePressureState>();
    CHECK(coord.install_memory_pressure_listener(
        std::make_unique<FakeMemoryPressureListener>(state)));
    REQUIRE(state->starts == 1);

    // Idempotent: a second install keeps the first listener.
    auto second = std::make_shared<FakePressureState>();
    CHECK(coord.install_memory_pressure_listener(
        std::make_unique<FakeMemoryPressureListener>(second)));
    CHECK(second->starts == 0);

    REQUIRE(state->sink);
    state->sink(MemoryPressureLevel::Warn);
    CHECK(f->shed_calls == 1);
    state->sink(MemoryPressureLevel::Critical);
    CHECK(f->chunk == 512);
    CHECK_FALSE(coord.accepting_turns());
    state->sink(MemoryPressureLevel::Normal);
    CHECK(f->chunk == 2048);
    CHECK(coord.accepting_turns());

    coord.cancel_memory_pressure_listener();
    CHECK(state->stops == 1);
    CHECK_FALSE(state->sink); // stopped: no further delivery
}

TEST_CASE("coordinator: install reports failure when the pressure listener is unavailable") {
    auto fake = std::make_unique<FakeEngine>();
    ModelCoordinator coord(fake.get());
    auto state = std::make_shared<FakePressureState>();
    state->available = false;
    CHECK_FALSE(coord.install_memory_pressure_listener(
        std::make_unique<FakeMemoryPressureListener>(state)));
    CHECK(state->starts == 1);
    CHECK_FALSE(coord.install_memory_pressure_listener(nullptr));
}

TEST_CASE("ADR-0011: default prefill chunk size splits by Residency Mode and ledger headroom") {
    CHECK(default_prefill_chunk_tokens(ResidencyMode::RamResident) == 2048);
    CHECK(default_prefill_chunk_tokens(ResidencyMode::RamResident, false) == 2048);
    CHECK(default_prefill_chunk_tokens(ResidencyMode::ExpertStreamed) == 4096);
    CHECK(default_prefill_chunk_tokens(ResidencyMode::ExpertStreamed, true) == 4096);
    CHECK(default_prefill_chunk_tokens(ResidencyMode::ExpertStreamed, false) == 2048);
}

TEST_CASE("ADR-0011: Expert-Streamed 4096 ladder steps 4096 -> 2048 -> 1024 -> 512 -> 503") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    f->chunk = 4096;
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());

    CHECK(coord.prefill_chunk_tokens() == 4096);
    CHECK(coord.pressure_rung() == 0);
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 1: shed
    CHECK(coord.pressure_rung() == 1);
    CHECK(f->shed_calls == 1);
    CHECK(f->chunk == 4096);

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 2: trim
    CHECK(coord.pressure_rung() == 2);
    CHECK(f->trim_steps.size() == 1);
    CHECK(f->chunk == 4096);

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 3: 4096 -> 2048
    CHECK(coord.pressure_rung() == 3);
    CHECK(f->chunk == 2048);
    CHECK(coord.prefill_chunk_tokens() == 2048);
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 4: 2048 -> 1024
    CHECK(coord.pressure_rung() == 4);
    CHECK(f->chunk == 1024);
    CHECK(coord.prefill_chunk_tokens() == 1024);
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 5: 1024 -> 512
    CHECK(coord.pressure_rung() == 5);
    CHECK(f->chunk == 512);
    CHECK(coord.prefill_chunk_tokens() == 512);
    CHECK(coord.accepting_turns());

    coord.handle_memory_pressure(MemoryPressureLevel::Warn); // rung 6: reject 503
    CHECK(coord.pressure_rung() == 6);
    CHECK(f->chunk == 512);
    CHECK_FALSE(coord.accepting_turns());
    CHECK(coord.reject_reason() == ModelCoordinator::RejectReason::MemoryPressure);

    // Normal resets to the Expert-Streamed 4096 default.
    coord.handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(coord.pressure_rung() == 0);
    CHECK(f->chunk == 4096);
    CHECK(coord.prefill_chunk_tokens() == 4096);
    CHECK(coord.accepting_turns());

    // Critical steps straight through the full 4096 -> 2048 -> 1024 -> 512 -> 503 ladder.
    f->chunk_values.clear();
    coord.handle_memory_pressure(MemoryPressureLevel::Critical);
    CHECK(coord.pressure_rung() == 6);
    CHECK(f->chunk == 512);
    CHECK_FALSE(coord.accepting_turns());
    REQUIRE(f->chunk_values.size() == 3);
    CHECK(f->chunk_values[0] == 2048);
    CHECK(f->chunk_values[1] == 1024);
    CHECK(f->chunk_values[2] == 512);

    coord.handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(f->chunk == 4096);
    CHECK(coord.accepting_turns());
}

TEST_CASE("ADR-0011: swapping from 2048 to 4096 model updates the ladder base chunk") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    f->chunk = 2048;
    ModelCoordinator coord(fake.get());
    coord.preload(entry_a());
    CHECK(coord.prefill_chunk_tokens() == 2048);

    // Simulate loading an Expert-Streamed model whose default chunk is 4096.
    f->chunk = 4096;
    coord.preload(entry_b());
    CHECK(coord.prefill_chunk_tokens() == 4096);

    coord.handle_memory_pressure(MemoryPressureLevel::Critical);
    CHECK(coord.pressure_rung() == 6);
    CHECK(f->chunk == 512);
    coord.handle_memory_pressure(MemoryPressureLevel::Normal);
    CHECK(f->chunk == 4096);
}

TEST_CASE("coordinator: proactive swap growth and low headroom trim caches (#336)") {
    auto fake = std::make_unique<FakeEngine>();
    FakeEngine* f = fake.get();
    MemoryLedger ledger(13.5);
    ModelCoordinator coord(fake.get());
    coord.attach_memory_ledger(&ledger);
    coord.set_min_host_headroom_bytes(1ULL << 30); // 1 GiB
    coord.preload(entry_a());

    // Baseline sample: healthy headroom, 0 swap.
    m1infer::core::HostMemorySample s0;
    s0.valid = true;
    s0.swap_used_bytes = 0;
    s0.host_total_bytes = 16ULL << 30;
    s0.host_free_bytes = 4ULL << 30;
    s0.phys_footprint_bytes = 6ULL << 30;
    CHECK_FALSE(coord.evaluate_host_memory(s0));
    CHECK(coord.proactive_trim_count() == 0);
    CHECK(coord.soft_ceiling_bytes() == ledger.ceiling_bytes());
    CHECK(coord.last_phys_footprint_bytes() == (6ULL << 30));

    // Swap growth (+64 MiB) triggers proactive trim and lowers soft ceiling.
    auto s1 = s0;
    s1.swap_used_bytes = 64ULL << 20;
    CHECK(coord.evaluate_host_memory(s1));
    CHECK(coord.proactive_trim_count() == 1);
    CHECK(coord.last_swap_delta_bytes() == (64ULL << 20));
    CHECK(coord.soft_ceiling_bytes() < ledger.ceiling_bytes());
    CHECK(f->count_event("shed") == 1);
    CHECK(f->count_event("trim:268435456") == 1);

    // Flat elevated swap without further growth does not re-trigger trim.
    CHECK_FALSE(coord.evaluate_host_memory(s1));
    CHECK(coord.proactive_trim_count() == 1);

    // Narrow host headroom (< 1 GiB) triggers proactive trim even without swap.
    auto s2 = s1;
    s2.host_free_bytes = 512ULL << 20;
    CHECK(coord.evaluate_host_memory(s2));
    CHECK(coord.proactive_trim_count() == 2);
    CHECK(f->count_event("shed") == 2);

    // Clean unload leaves ledger reserved_bytes at 0.
    coord.unload({});
    CHECK(ledger.reserved_bytes() == 0);
}

} // namespace
