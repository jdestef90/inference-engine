#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>

namespace m1infer::server {

struct Timings;
struct GenerationResult;

// Coarse lifecycle phase of the active (or waiting) request.
enum class RequestPhase : std::uint8_t {
    Idle = 0,
    Queued = 1,
    PrefixRestore = 2,
    Prefill = 3,
    Decode = 4,
};

std::string_view to_string(RequestPhase phase);

struct ThroughputBucket {
    std::int64_t prompt_n = 0;
    double prompt_ms = 0.0;
    std::uint64_t count = 0;

    double tps() const { return prompt_ms > 0.0 ? static_cast<double>(prompt_n) * 1000.0 / prompt_ms : 0.0; }
};

struct PercentileSummary {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    std::size_t samples = 0;
};

struct MetricsSnapshot {
    // 1. Lifetime counters & last-request summary
    std::uint64_t requests_total = 0;
    std::uint64_t requests_completed = 0;
    std::uint64_t requests_errored = 0;
    std::uint64_t prompt_tokens_total = 0;
    std::uint64_t cached_tokens_total = 0;
    std::uint64_t completion_tokens_total = 0;
    double cache_reuse_ratio = 0.0;

    std::uint64_t last_prompt_tokens = 0;
    std::uint64_t last_cached_tokens = 0;
    double last_prompt_ms = 0.0;
    double last_prefill_tps = 0.0;
    std::int64_t last_decode_tokens = 0;
    double last_decode_ms = 0.0;
    double last_decode_tps = 0.0;
    double last_ttft_ms = 0.0;

    // 2. In-flight request phase & elapsed time
    RequestPhase in_flight_phase = RequestPhase::Idle;
    double in_flight_elapsed_ms = 0.0;
    std::uint64_t in_flight_prompt_tokens = 0;
    std::uint64_t in_flight_cached_tokens = 0;

    // 3. Coarse always-on stage timers
    double last_prefill_attn_ms = 0.0;
    double last_prefill_ssm_ms = 0.0;
    double last_prefill_moe_ms = 0.0;
    double last_ple_wait_ms = 0.0;
    double last_prefix_restore_ms = 0.0;

    // 4. Sparse indexer & long-context telemetry
    std::uint64_t sparse_indexer_active_turns = 0;
    std::uint64_t last_kv_len = 0;
    std::uint64_t max_kv_len = 0;
    double last_sparse_gather_ms = 0.0;
    ThroughputBucket prefill_kv_le_8192;
    ThroughputBucket prefill_kv_gt_8192;

    // 5. Bucketed throughput & latency percentiles
    // Indices: 0=<256, 1=256..1024, 2=1024..4096, 3=>4096
    std::array<ThroughputBucket, 4> prefill_cold{};
    std::array<ThroughputBucket, 4> prefill_warm{};
    PercentileSummary ttft_ms;
    PercentileSummary decode_tps;

    // 6. Cancellation / timeout / preemption counters
    std::uint64_t requests_cancelled_total = 0;
    std::uint64_t requests_timed_out_total = 0;
    std::uint64_t requests_preempted_total = 0;

    // 7. Speculative decoding & cache / memory health
    std::uint64_t spec_drafted_tokens_total = 0;
    std::uint64_t spec_accepted_tokens_total = 0;
    std::uint64_t spec_steps_total = 0;
    double spec_accept_rate = 0.0;
    double spec_mean_step_len = 0.0;

    std::uint64_t prefix_cache_hits_total = 0;
    std::uint64_t prefix_cache_misses_total = 0;
    std::uint64_t prefix_evictions_total = 0;

    std::uint64_t phys_footprint_peak_bytes = 0;
    std::uint64_t swap_peak_bytes = 0;
};

// Live snapshot references pulled from coordinator/queue/engine for /metrics.
struct MetricsContext {
    std::uint32_t active_requests = 0;
    std::uint32_t queue_depth = 0;
    bool has_sparse_indexer = false;
    bool sparse_indexer_enabled = false;
    int pressure_rung = 0;
    std::uint64_t swap_delta_bytes = 0;
    std::uint64_t proactive_trims_total = 0;
};

// Lock-free on the hot decode loop: counters and phase transitions are relaxed
// atomics; summary/bucket/ring updates take a minimal mutex once per request.
class ServerMetrics {
public:
    static constexpr std::size_t kWindowSize = 256;

    ServerMetrics() = default;

    void on_request_queued(std::uint64_t prompt_tokens) noexcept;
    void set_phase(RequestPhase phase, std::uint64_t cached_tokens = 0) noexcept;
    void set_in_flight_prompt_tokens(std::uint64_t prompt_tokens) noexcept;
    void clear_in_flight() noexcept;

    void record_completion(const GenerationResult& result, double ttft_ms,
                           bool errored, bool cancelled, bool timed_out,
                           bool preempted);
    void record_rejected() noexcept;
    void record_prefix_eviction(std::uint64_t count = 1) noexcept;
    void update_memory_peaks(std::uint64_t phys_footprint_bytes,
                             std::uint64_t swap_delta_bytes) noexcept;

    MetricsSnapshot snapshot() const;

private:
    struct Ring {
        std::array<double, kWindowSize> data{};
        std::size_t next = 0;
        std::size_t count = 0;

        void push(double v) noexcept {
            data[next] = v;
            next = (next + 1) % kWindowSize;
            if (count < kWindowSize) ++count;
        }
        PercentileSummary percentiles() const;
    };

    static std::size_t prompt_bucket_index(std::int64_t prompt_n) noexcept;
    static void update_max(std::atomic<std::uint64_t>& target, std::uint64_t val) noexcept;

    // Hot-path atomics (zero allocation, zero blocking).
    std::atomic<std::uint64_t> requests_total_{0};
    std::atomic<std::uint64_t> requests_completed_{0};
    std::atomic<std::uint64_t> requests_errored_{0};
    std::atomic<std::uint64_t> requests_cancelled_total_{0};
    std::atomic<std::uint64_t> requests_timed_out_total_{0};
    std::atomic<std::uint64_t> requests_preempted_total_{0};

    std::atomic<std::uint64_t> prompt_tokens_total_{0};
    std::atomic<std::uint64_t> cached_tokens_total_{0};
    std::atomic<std::uint64_t> completion_tokens_total_{0};

    std::atomic<std::uint64_t> sparse_indexer_active_turns_{0};
    std::atomic<std::uint64_t> max_kv_len_{0};

    std::atomic<std::uint64_t> spec_drafted_tokens_total_{0};
    std::atomic<std::uint64_t> spec_accepted_tokens_total_{0};
    std::atomic<std::uint64_t> spec_steps_total_{0};

    std::atomic<std::uint64_t> prefix_cache_hits_total_{0};
    std::atomic<std::uint64_t> prefix_cache_misses_total_{0};
    std::atomic<std::uint64_t> prefix_evictions_total_{0};

    std::atomic<std::uint64_t> phys_footprint_peak_bytes_{0};
    std::atomic<std::uint64_t> swap_peak_bytes_{0};

    std::atomic<RequestPhase> in_flight_phase_{RequestPhase::Idle};
    std::atomic<std::int64_t> in_flight_start_ns_{0};
    std::atomic<std::uint64_t> in_flight_prompt_tokens_{0};
    std::atomic<std::uint64_t> in_flight_cached_tokens_{0};

    // Guarded once per completed request (and on GET /metrics reads).
    mutable std::mutex mutex_;
    std::uint64_t last_prompt_tokens_ = 0;
    std::uint64_t last_cached_tokens_ = 0;
    double last_prompt_ms_ = 0.0;
    double last_prefill_tps_ = 0.0;
    std::int64_t last_decode_tokens_ = 0;
    double last_decode_ms_ = 0.0;
    double last_decode_tps_ = 0.0;
    double last_ttft_ms_ = 0.0;

    double last_prefill_attn_ms_ = 0.0;
    double last_prefill_ssm_ms_ = 0.0;
    double last_prefill_moe_ms_ = 0.0;
    double last_ple_wait_ms_ = 0.0;
    double last_prefix_restore_ms_ = 0.0;

    std::uint64_t last_kv_len_ = 0;
    double last_sparse_gather_ms_ = 0.0;
    ThroughputBucket prefill_kv_le_8192_{};
    ThroughputBucket prefill_kv_gt_8192_{};
    std::array<ThroughputBucket, 4> prefill_cold_{};
    std::array<ThroughputBucket, 4> prefill_warm_{};
    Ring ttft_ring_{};
    Ring decode_tps_ring_{};
};

std::string metrics_json(const MetricsSnapshot& m, const MetricsContext& ctx);
std::string metrics_prometheus(const MetricsSnapshot& m, const MetricsContext& ctx);

} // namespace m1infer::server
