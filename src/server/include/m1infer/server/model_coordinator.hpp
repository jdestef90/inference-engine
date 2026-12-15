#pragma once

#include <m1infer/server/generation_engine.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>

namespace m1infer::server {

inline constexpr std::uint32_t kCoordinatorDefaultChunkTokens = 2048;
inline constexpr std::uint32_t kCoordinatorMidChunkTokens = 1024;
inline constexpr std::uint32_t kCoordinatorMinChunkTokens = 512;
inline constexpr std::size_t kExpertCacheTrimStepBytes = 256ULL * 1024 * 1024;

enum class CoordinatorState { Unloaded, Loaded, Unloading };

enum class MemoryPressureLevel { Normal, Warn, Critical };

struct UnloadOptions {
    bool force = false; // false: drain the active turn; true: cancel it first
};

struct UnloadResult {
    std::size_t flushed_segments = 0;
    std::uint64_t resident_bytes = 0;
    double elapsed_ms = 0.0;
};

struct SwapOutcome {
    bool swapped = false; // this turn loaded weights (first load or cross-model swap)
    bool alias_same_weight = false;
    double swap_ms = 0.0; // 0 exactly for a same-weight alias switch
};

// Zero-Overlap Model Coordinator (ADR-0006): the single authority for model
// residency in the server. It owns the turn mutex, the loaded model's
// canonical path, idle-eviction bookkeeping, synchronous unload
// (drain or force-cancel), and the macOS memory-pressure escalation ladder.
//
// Protocol for a cross-model Model-Swap Turn, executed inside acquire_turn()
// before the new model generates:
//   1. drain/cancel the active turn (the turn mutex guarantees exclusivity;
//      force-unload sets cancel_requested(), polled by generation callbacks)
//   2. flush eligible >=512-token Prefix State to the Prefix Store
//   3. release 100% of outgoing buffers (engine unload) and verify the
//      resident model ledger is 0 MiB before loading anything incoming
//   4. load the incoming model/pools (SSE keep-alives fire throughout)
//   5. Prefix State restore happens in the following generate() prefill
//      (timings.prefix_restore_ms), from the Prefix Store attached at load.
// A same-weight alias (same canonical path, different registry id) switches
// in 0 ms: no flush, no unload, no reload, Prefix State retained.
class ModelCoordinator {
public:
    enum class RejectReason { None, Unloading, MemoryPressure };

    class UnavailableError : public std::runtime_error {
    public:
        explicit UnavailableError(RejectReason reason)
            : std::runtime_error(reason == RejectReason::MemoryPressure
                                     ? "memory pressure: retry later"
                                     : "model unloading"),
              reason_(reason) {}
        RejectReason reject_reason() const { return reason_; }

    private:
        RejectReason reason_;
    };

    using Clock = std::function<std::chrono::steady_clock::time_point()>;

    // RAII turn lease: holds the turn mutex for one generation. Destruction
    // records activity (idle timer) and clears any force-cancel request.
    class TurnLease {
    public:
        TurnLease() = default;
        TurnLease(ModelCoordinator* coordinator, std::unique_lock<std::mutex>&& lock,
                  SwapOutcome outcome)
            : coordinator_(coordinator), lock_(std::move(lock)), outcome_(outcome) {}
        TurnLease(const TurnLease&) = delete;
        TurnLease& operator=(const TurnLease&) = delete;
        TurnLease(TurnLease&& other) noexcept
            : coordinator_(other.coordinator_), lock_(std::move(other.lock_)),
              outcome_(other.outcome_) {
            other.coordinator_ = nullptr;
        }
        TurnLease& operator=(TurnLease&& other) noexcept {
            if (this != &other) {
                reset();
                coordinator_ = other.coordinator_;
                lock_ = std::move(other.lock_);
                outcome_ = other.outcome_;
                other.coordinator_ = nullptr;
            }
            return *this;
        }
        ~TurnLease() { reset(); }

        const SwapOutcome& outcome() const { return outcome_; }
        bool valid() const { return coordinator_ != nullptr && lock_.owns_lock(); }

    private:
        void reset();
        ModelCoordinator* coordinator_ = nullptr;
        std::unique_lock<std::mutex> lock_;
        SwapOutcome outcome_;
    };

    explicit ModelCoordinator(GenerationEngine* engine, Clock clock = {});
    ModelCoordinator(const ModelCoordinator&) = delete;
    ModelCoordinator& operator=(const ModelCoordinator&) = delete;

    // Acquires the turn mutex (blocking while another turn runs) and performs
    // the load/swap protocol for `entry`. Throws UnavailableError when the
    // coordinator is unloading or rejecting turns under memory pressure.
    TurnLease acquire_turn(const ModelEntry& entry,
                           const std::function<void()>& on_keepalive = {});

    // Loads `entry` at boot (--preload) without a generation; starts the
    // idle-eviction clock from now.
    void preload(const ModelEntry& entry, const std::function<void()>& on_keepalive = {});

    // Synchronous unload: marks Unloading (new turns get 503), drains the
    // active turn (or cancels it when force), flushes Prefix State, releases
    // the model, and returns only after resident model bytes reach 0.
    // Throws std::runtime_error when bytes remain resident after unload.
    UnloadResult unload(UnloadOptions opts);

    // Flushes eligible Prefix State for graceful shutdown (drains any turn).
    std::size_t flush_on_shutdown();

    // Evicts the resident model when idle >= idle_evict_sec (0 = disabled).
    // Returns true when an eviction happened. Never blocks on an active turn.
    bool tick_idle();

    // Memory-pressure escalation ladder (one rung per Warn event, the full
    // ladder in order for Critical, Normal resets):
    //   1 shed cold Prefix State -> 2 Expert Cache trim (256 MiB step) ->
    //   3 chunk 2048->1024 -> 4 chunk 1024->512 -> 5 reject new turns (503).
    void handle_memory_pressure(MemoryPressureLevel level);

    bool accepting_turns() const;
    RejectReason reject_reason() const;
    CoordinatorState state() const;
    bool loaded() const;
    std::string loaded_model_id() const;
    std::filesystem::path loaded_path() const;
    std::uint32_t idle_evict_sec() const;
    double last_swap_ms() const { return last_swap_ms_.load(); }
    int pressure_rung() const;
    std::uint32_t prefill_chunk_tokens() const;
    bool rejecting_new_turns() const;
    bool cancel_requested() const { return cancel_active_.load(); }
    bool turn_active() const { return turn_active_.load(); }

private:
    friend class TurnLease;
    void on_turn_end();
    void check_accepting_locked() const; // state_mutex_ held
    SwapOutcome ensure_loaded_locked(const ModelEntry& entry,
                                     const std::function<void()>& on_keepalive);
    void verify_zero_resident_locked(const char* what);
    void touch_activity_locked(); // state_mutex_ held

    GenerationEngine* engine_;
    Clock clock_;

    mutable std::mutex state_mutex_;
    CoordinatorState state_ = CoordinatorState::Unloaded;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t idle_evict_sec_ = 600;
    bool activity_set_ = false;
    std::chrono::steady_clock::time_point last_activity_{};
    int pressure_rung_ = 0;
    std::uint32_t chunk_tokens_ = kCoordinatorDefaultChunkTokens;
    bool rejecting_ = false;

    std::mutex turn_mutex_;
    std::mutex pressure_mutex_;
    std::atomic<bool> cancel_active_{false};
    std::atomic<bool> turn_active_{false};
    std::atomic<double> last_swap_ms_{0.0};
};

} // namespace m1infer::server
