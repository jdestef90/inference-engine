#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/memory_pressure.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace m1infer::core {

inline constexpr std::uint32_t kCoordinatorHighChunkTokens = 4096;
inline constexpr std::uint32_t kCoordinatorDefaultChunkTokens = 2048;
inline constexpr std::uint32_t kCoordinatorMidChunkTokens = 1024;
inline constexpr std::uint32_t kCoordinatorMinChunkTokens = 512;

enum class CoordinatorState { Unloaded, Loaded, Unloading };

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

// Minimal model identity passed across the core coordinator seam.
struct ModelDescriptor {
    std::string id;
    std::filesystem::path path;
    std::string draft_model;
    std::uint32_t idle_evict_sec = 600;
    // Optional per-model pinned context window from models.json `context_tokens`
    // (0 = use serve --ctx-size or default 131072; ADR-0006 amendment).
    std::uint32_t context_tokens = 0;
    // Optional per-model speculative draft-step cap K from models.json `spec_k`
    // (unset = use family default, e.g. K=3 for Gemma-4 MTP on M1).
    std::optional<std::uint32_t> spec_k;
    // Optional DFlash 2 block size B (including anchor; >= 2) and selector top-K
    // (>= 1) from models.json. Unset = use CLI override or checkpoint default.
    std::optional<std::uint32_t> dflash_block_size;
    std::optional<std::uint32_t> dflash_top_k;

    // Weakly-canonical absolute path: aliases sharing it switch in 0 ms.
    std::filesystem::path canonical_path() const;
};

// Lifecycle seam required by ModelCoordinator inside core.
class CoordinatedEngine {
public:
    virtual ~CoordinatedEngine() = default;

    virtual void load_model(const ModelDescriptor& entry,
                            const std::function<void()>& on_keepalive) = 0;
    virtual void unload() = 0;
    virtual std::size_t flush_prefix_state_on_shutdown() = 0;
    virtual std::uint64_t resident_model_bytes() const = 0;
    virtual std::size_t shed_cold_prefix_state() = 0;
    virtual bool trim_expert_cache(std::size_t bytes) = 0;
    virtual void set_prefill_chunk_tokens(std::uint32_t tokens) = 0;
    virtual std::uint32_t prefill_chunk_tokens() const = 0;
};

// Zero-Overlap Model Coordinator (ADR-0006): the single authority for model
// residency. It owns the turn mutex, the loaded model's canonical path,
// idle-eviction bookkeeping, synchronous unload (drain or force-cancel), and
// the macOS memory-pressure escalation ladder.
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

    explicit ModelCoordinator(CoordinatedEngine* engine, Clock clock = {});
    ~ModelCoordinator();
    ModelCoordinator(const ModelCoordinator&) = delete;
    ModelCoordinator& operator=(const ModelCoordinator&) = delete;

    // Acquires the turn mutex (blocking while another turn runs) and performs
    // the load/swap protocol for `entry`. Throws UnavailableError when the
    // coordinator is unloading or rejecting turns under memory pressure.
    TurnLease acquire_turn(const ModelDescriptor& entry,
                           const std::function<void()>& on_keepalive = {});

    // Loads `entry` at boot (--preload) without a generation; starts the
    // idle-eviction clock from now.
    void preload(const ModelDescriptor& entry, const std::function<void()>& on_keepalive = {});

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
    //   chunk step-downs from the loaded model's base chunk (4096->2048->1024->512
    //   for Expert-Streamed, 2048->1024->512 for RAM-Resident) ->
    //   final rung rejects new turns (503).
    void handle_memory_pressure(MemoryPressureLevel level);

    // Installs / cancels a live memory-pressure listener routed to
    // handle_memory_pressure() (Darwin adapter: m1infer::platform).
    // A second install keeps the first listener; returns false when the
    // listener is null or its source is unavailable.
    bool install_memory_pressure_listener(std::unique_ptr<MemoryPressureListener> listener);
    void cancel_memory_pressure_listener();

    // Proactive vm.swapusage / phys_footprint auto-trim (#336).
    // Attaches the Memory Ledger whose soft ceiling tracks observed host
    // headroom margins. Optional `margin_path` persists learned margins
    // across model swaps and restarts.
    void attach_memory_ledger(MemoryLedger* ledger,
                              const std::filesystem::path& margin_path = {});
    void set_min_host_headroom_bytes(std::uint64_t bytes) { min_host_headroom_bytes_ = bytes; }
    // Evaluates a host memory sample; returns true if a proactive trim fired.
    bool evaluate_host_memory(const HostMemorySample& sample);
    // Samples the installed listener and evaluates proactive auto-trim.
    bool check_proactive_pressure();

    std::uint64_t soft_ceiling_bytes() const;
    std::uint64_t proactive_trim_count() const { return proactive_trim_count_.load(); }
    std::uint64_t last_swap_delta_bytes() const { return last_swap_delta_bytes_.load(); }
    std::uint64_t last_phys_footprint_bytes() const { return last_phys_footprint_bytes_.load(); }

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
    SwapOutcome ensure_loaded_locked(const ModelDescriptor& entry,
                                     const std::function<void()>& on_keepalive);
    void verify_zero_resident_locked(const char* what);
    void touch_activity_locked(); // state_mutex_ held

    CoordinatedEngine* engine_;
    Clock clock_;

    mutable std::mutex state_mutex_;
    CoordinatorState state_ = CoordinatorState::Unloaded;
    std::filesystem::path loaded_path_;
    std::string loaded_id_;
    std::uint32_t idle_evict_sec_ = 600;
    bool activity_set_ = false;
    std::chrono::steady_clock::time_point last_activity_{};
    int pressure_rung_ = 0;
    std::uint32_t base_chunk_tokens_ = kCoordinatorDefaultChunkTokens;
    std::uint32_t chunk_tokens_ = kCoordinatorDefaultChunkTokens;
    bool rejecting_ = false;

    std::mutex turn_mutex_;
    mutable std::mutex pressure_mutex_;
    std::atomic<bool> cancel_active_{false};
    std::atomic<bool> turn_active_{false};
    std::atomic<double> last_swap_ms_{0.0};
    std::unique_ptr<MemoryPressureListener> pressure_listener_;

    MemoryLedger* ledger_ = nullptr;
    std::filesystem::path headroom_margin_path_;
    std::uint64_t min_host_headroom_bytes_ = 512ULL << 20; // 512 MiB default headroom floor
    bool swap_baseline_set_ = false;
    std::uint64_t baseline_swap_used_bytes_ = 0;
    std::atomic<std::uint64_t> proactive_trim_count_{0};
    std::atomic<std::uint64_t> last_swap_delta_bytes_{0};
    std::atomic<std::uint64_t> last_phys_footprint_bytes_{0};
};

} // namespace m1infer::core
