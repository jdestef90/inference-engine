#include <m1infer/core/model_coordinator.hpp>

#include <m1infer/metal/memory_pressure.hpp>

#include <algorithm>
#include <utility>

namespace m1infer::core {

std::filesystem::path ModelDescriptor::canonical_path() const {
    std::error_code ec;
    auto abs = std::filesystem::weakly_canonical(std::filesystem::absolute(path, ec), ec);
    return abs.empty() ? path : abs;
}

ModelCoordinator::ModelCoordinator(CoordinatedEngine* engine, Clock clock)
    : engine_(engine),
      clock_(clock ? std::move(clock)
                    : Clock([] { return std::chrono::steady_clock::now(); })) {
    try {
        if (engine_) chunk_tokens_ = engine_->prefill_chunk_tokens();
    } catch (const std::exception&) {
    }
    if (chunk_tokens_ == 0) chunk_tokens_ = kCoordinatorDefaultChunkTokens;
}

ModelCoordinator::~ModelCoordinator() {
    cancel_memory_pressure_listener();
}

void ModelCoordinator::TurnLease::reset() {
    if (coordinator_ && lock_.owns_lock()) {
        coordinator_->on_turn_end();
    }
    coordinator_ = nullptr;
    lock_.unlock();
}

void ModelCoordinator::on_turn_end() {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        touch_activity_locked();
    }
    turn_active_.store(false);
    cancel_active_.store(false);
}

void ModelCoordinator::touch_activity_locked() {
    last_activity_ = clock_();
    activity_set_ = true;
}

void ModelCoordinator::check_accepting_locked() const {
    if (state_ == CoordinatorState::Unloading) {
        throw UnavailableError(RejectReason::Unloading);
    }
    if (rejecting_) {
        throw UnavailableError(RejectReason::MemoryPressure);
    }
}

void ModelCoordinator::verify_zero_resident_locked(const char* what) {
    const std::uint64_t resident = engine_->resident_model_bytes();
    if (resident != 0) {
        throw std::runtime_error(std::string("zero-overlap invariant violated during ") + what +
                                 ": " + std::to_string(resident) +
                                 " resident model bytes remain after release");
    }
}

SwapOutcome ModelCoordinator::ensure_loaded_locked(const ModelDescriptor& entry,
                                                   const std::function<void()>& on_keepalive) {
    const std::filesystem::path canonical = entry.canonical_path();
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (state_ == CoordinatorState::Loaded && loaded_path_ == canonical) {
            // Same-weight alias: switch id in 0 ms, keep weights + Prefix State.
            loaded_id_ = entry.id;
            idle_evict_sec_ = entry.idle_evict_sec;
            return SwapOutcome{.swapped = false, .alias_same_weight = true, .swap_ms = 0.0};
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (on_keepalive) on_keepalive();
    if (loaded()) {
        // Steps 1-3 of the swap protocol: the turn mutex already drained or
        // the caller cancelled the outgoing turn; flush, release, verify 0.
        (void)engine_->flush_prefix_state_on_shutdown();
        engine_->unload();
        verify_zero_resident_locked("model swap");
        {
            // Outgoing model is gone even if the incoming load fails below:
            // record Unloaded so state never claims a resident model again.
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_ = CoordinatorState::Unloaded;
            loaded_path_.clear();
            loaded_id_.clear();
        }
        if (on_keepalive) on_keepalive();
    }
    // Step 4: load incoming weights/pools (Prefix Store attached here;
    // step 5, prefix restore, runs in the following generate prefill).
    engine_->load_model(entry, on_keepalive);
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_ = CoordinatorState::Loaded;
        loaded_path_ = canonical;
        loaded_id_ = entry.id;
        idle_evict_sec_ = entry.idle_evict_sec;
        touch_activity_locked();
    }
    const double swap_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_swap_ms_.store(swap_ms);
    return SwapOutcome{.swapped = true, .alias_same_weight = false, .swap_ms = swap_ms};
}

ModelCoordinator::TurnLease ModelCoordinator::acquire_turn(const ModelDescriptor& entry,
                                                           const std::function<void()>& on_keepalive) {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        check_accepting_locked();
    }
    std::unique_lock<std::mutex> turn_lock(turn_mutex_);
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        check_accepting_locked(); // an unload may have begun while we waited
    }
    SwapOutcome outcome = ensure_loaded_locked(entry, on_keepalive);
    turn_active_.store(true);
    return TurnLease(this, std::move(turn_lock), outcome);
}

void ModelCoordinator::preload(const ModelDescriptor& entry,
                               const std::function<void()>& on_keepalive) {
    std::unique_lock<std::mutex> turn_lock(turn_mutex_);
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        check_accepting_locked();
    }
    (void)ensure_loaded_locked(entry, on_keepalive);
    std::lock_guard<std::mutex> lock(state_mutex_);
    touch_activity_locked();
}

UnloadResult ModelCoordinator::unload(UnloadOptions opts) {
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (state_ == CoordinatorState::Unloading) {
            throw UnavailableError(RejectReason::Unloading);
        }
        state_ = CoordinatorState::Unloading; // new turns are rejected from here on
    }
    if (opts.force) {
        // Cancel the active turn: generation callbacks poll cancel_requested().
        cancel_active_.store(true);
    }
    std::size_t flushed = 0;
    std::uint64_t resident = 0;
    try {
        // Acquiring the turn mutex drains the active turn (drain mode) or
        // waits for the cancelled turn to unwind (force mode).
        std::unique_lock<std::mutex> turn_lock(turn_mutex_);
        flushed = engine_->flush_prefix_state_on_shutdown();
        engine_->unload();
        resident = engine_->resident_model_bytes();
        if (resident != 0) {
            throw std::runtime_error("unload incomplete: " + std::to_string(resident) +
                                     " resident model bytes remain");
        }
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_ = CoordinatorState::Unloaded;
        loaded_path_.clear();
        loaded_id_.clear();
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_ == CoordinatorState::Unloading) state_ = CoordinatorState::Loaded;
        }
        cancel_active_.store(false);
        throw;
    }
    cancel_active_.store(false);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return UnloadResult{.flushed_segments = flushed,
                        .resident_bytes = resident,
                        .elapsed_ms = elapsed_ms};
}

std::size_t ModelCoordinator::flush_on_shutdown() {
    std::unique_lock<std::mutex> turn_lock(turn_mutex_);
    return engine_->flush_prefix_state_on_shutdown();
}

bool ModelCoordinator::tick_idle() {
    const auto now = clock_();
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (state_ != CoordinatorState::Loaded || idle_evict_sec_ == 0 || !activity_set_) {
            return false;
        }
        const auto idle_for = std::chrono::duration_cast<std::chrono::seconds>(now - last_activity_);
        if (idle_for < std::chrono::seconds(idle_evict_sec_)) return false;
    }
    std::unique_lock<std::mutex> turn_lock(turn_mutex_, std::try_to_lock);
    if (!turn_lock.owns_lock()) return false; // a turn is active; never evict under it
    try {
        (void)engine_->flush_prefix_state_on_shutdown();
        engine_->unload();
        if (engine_->resident_model_bytes() != 0) return false;
    } catch (const std::exception&) {
        return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (state_ != CoordinatorState::Loaded) return false;
    state_ = CoordinatorState::Unloaded;
    loaded_path_.clear();
    loaded_id_.clear();
    return true;
}

void ModelCoordinator::handle_memory_pressure(MemoryPressureLevel level) {
    std::lock_guard<std::mutex> pressure_lock(pressure_mutex_);
    if (level == MemoryPressureLevel::Normal) {
        std::uint32_t chunk = 0;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            pressure_rung_ = 0;
            rejecting_ = false;
            chunk = chunk_tokens_;
        }
        if (chunk != kCoordinatorDefaultChunkTokens) {
            engine_->set_prefill_chunk_tokens(kCoordinatorDefaultChunkTokens);
            std::lock_guard<std::mutex> lock(state_mutex_);
            chunk_tokens_ = kCoordinatorDefaultChunkTokens;
        }
        return;
    }

    // Steps 1-2 must not touch an active turn's Prefix State; acquiring the
    // turn mutex by try-lock keeps the ladder from blocking dispatch threads.
    std::unique_lock<std::mutex> turn_lock(turn_mutex_, std::try_to_lock);
    const bool have_turn_lock = turn_lock.owns_lock();

    auto run_rung = [&](int rung) {
        switch (rung) {
        case 1: // shed cold Prefix State (flushed to the Prefix Store first)
            if (have_turn_lock) (void)engine_->shed_cold_prefix_state();
            break;
        case 2: // pluggable Expert Cache trim, 256 MiB steps
            if (have_turn_lock) (void)engine_->trim_expert_cache(kExpertCacheTrimStepBytes);
            break;
        case 3:
            engine_->set_prefill_chunk_tokens(kCoordinatorMidChunkTokens);
            break;
        case 4:
            engine_->set_prefill_chunk_tokens(kCoordinatorMinChunkTokens);
            break;
        default: // rung 5: retryable 503 to new turns rather than paging to swap
            break;
        }
    };

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (level == MemoryPressureLevel::Critical) {
        for (int rung = pressure_rung_ + 1; rung <= 5; ++rung) {
            run_rung(rung);
            pressure_rung_ = rung;
            if (rung == 3) chunk_tokens_ = kCoordinatorMidChunkTokens;
            if (rung == 4) chunk_tokens_ = kCoordinatorMinChunkTokens;
            if (rung == 5) rejecting_ = true;
        }
    } else {
        const int rung = std::min(5, pressure_rung_ + 1);
        run_rung(rung);
        pressure_rung_ = rung;
        if (rung == 3) chunk_tokens_ = kCoordinatorMidChunkTokens;
        if (rung == 4) chunk_tokens_ = kCoordinatorMinChunkTokens;
        if (rung == 5) rejecting_ = true;
    }
}

bool ModelCoordinator::install_memory_pressure_listener() {
    if (pressure_source_) return true;
    auto callback = +[](int level, void* ctx) {
        auto* self = static_cast<ModelCoordinator*>(ctx);
        const MemoryPressureLevel parsed = level >= 2   ? MemoryPressureLevel::Critical
                                           : level == 1 ? MemoryPressureLevel::Warn
                                                        : MemoryPressureLevel::Normal;
        self->handle_memory_pressure(parsed);
    };
    pressure_source_ = ::m1infer::metal::install_memory_pressure_listener(callback, this);
    return pressure_source_ != nullptr;
}

void ModelCoordinator::cancel_memory_pressure_listener() {
    if (pressure_source_) {
        ::m1infer::metal::cancel_memory_pressure_listener(pressure_source_);
        pressure_source_ = nullptr;
    }
}

bool ModelCoordinator::accepting_turns() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_ != CoordinatorState::Unloading && !rejecting_;
}

ModelCoordinator::RejectReason ModelCoordinator::reject_reason() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (rejecting_) return RejectReason::MemoryPressure;
    if (state_ == CoordinatorState::Unloading) return RejectReason::Unloading;
    return RejectReason::None;
}

CoordinatorState ModelCoordinator::state() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_;
}

bool ModelCoordinator::loaded() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_ == CoordinatorState::Loaded;
}

std::string ModelCoordinator::loaded_model_id() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return loaded_id_;
}

std::filesystem::path ModelCoordinator::loaded_path() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return loaded_path_;
}

std::uint32_t ModelCoordinator::idle_evict_sec() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return idle_evict_sec_;
}

int ModelCoordinator::pressure_rung() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return pressure_rung_;
}

std::uint32_t ModelCoordinator::prefill_chunk_tokens() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return chunk_tokens_;
}

bool ModelCoordinator::rejecting_new_turns() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return rejecting_;
}

} // namespace m1infer::core
