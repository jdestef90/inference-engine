#include <m1infer/server/metrics.hpp>

#include <m1infer/server/generation_engine.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

namespace m1infer::server {
namespace {

using json = nlohmann::json;

std::int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double round_to(double v, double scale) noexcept {
    return std::round(v * scale) / scale;
}

json bucket_json(const ThroughputBucket& b) {
    return json{
        {"count", b.count},
        {"prompt_n", b.prompt_n},
        {"prompt_ms", round_to(b.prompt_ms, 10.0)},
        {"tps", round_to(b.tps(), 100.0)},
    };
}

json percentile_json(const PercentileSummary& p) {
    return json{
        {"p50", round_to(p.p50, 100.0)},
        {"p95", round_to(p.p95, 100.0)},
        {"p99", round_to(p.p99, 100.0)},
        {"samples", p.samples},
    };
}

constexpr std::array<const char*, 4> kBucketNames = {
    "<256",
    "256-1024",
    "1024-4096",
    ">4096",
};

} // namespace

std::string_view to_string(RequestPhase phase) {
    switch (phase) {
    case RequestPhase::Idle: return "idle";
    case RequestPhase::Queued: return "queued";
    case RequestPhase::PrefixRestore: return "prefix_restore";
    case RequestPhase::Prefill: return "prefill";
    case RequestPhase::Decode: return "decode";
    }
    return "idle";
}

void ServerMetrics::update_max(std::atomic<std::uint64_t>& target, std::uint64_t val) noexcept {
    std::uint64_t cur = target.load(std::memory_order_relaxed);
    while (val > cur &&
           !target.compare_exchange_weak(cur, val, std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
    }
}

std::size_t ServerMetrics::prompt_bucket_index(std::int64_t prompt_n) noexcept {
    if (prompt_n < 256) return 0;
    if (prompt_n <= 1024) return 1;
    if (prompt_n <= 4096) return 2;
    return 3;
}

PercentileSummary ServerMetrics::Ring::percentiles() const {
    PercentileSummary out;
    out.samples = count;
    if (count == 0) return out;
    std::vector<double> sorted(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(count));
    std::sort(sorted.begin(), sorted.end());
    auto at = [&](double q) -> double {
        const double pos = q * static_cast<double>(sorted.size() - 1);
        const auto lo = static_cast<std::size_t>(std::floor(pos));
        const auto hi = static_cast<std::size_t>(std::ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    };
    out.p50 = at(0.50);
    out.p95 = at(0.95);
    out.p99 = at(0.99);
    return out;
}

void ServerMetrics::on_request_queued(std::uint64_t prompt_tokens) noexcept {
    requests_total_.fetch_add(1, std::memory_order_relaxed);
    in_flight_start_ns_.store(now_ns(), std::memory_order_relaxed);
    in_flight_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
    in_flight_cached_tokens_.store(0, std::memory_order_relaxed);
    in_flight_phase_.store(RequestPhase::Queued, std::memory_order_release);
}

void ServerMetrics::set_phase(RequestPhase phase, std::uint64_t cached_tokens) noexcept {
    if (cached_tokens > 0) {
        in_flight_cached_tokens_.store(cached_tokens, std::memory_order_relaxed);
    }
    in_flight_phase_.store(phase, std::memory_order_release);
}

void ServerMetrics::set_in_flight_prompt_tokens(std::uint64_t prompt_tokens) noexcept {
    in_flight_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
}

void ServerMetrics::clear_in_flight() noexcept {
    in_flight_phase_.store(RequestPhase::Idle, std::memory_order_release);
    in_flight_start_ns_.store(0, std::memory_order_relaxed);
    in_flight_prompt_tokens_.store(0, std::memory_order_relaxed);
    in_flight_cached_tokens_.store(0, std::memory_order_relaxed);
}

void ServerMetrics::record_rejected() noexcept {
    requests_total_.fetch_add(1, std::memory_order_relaxed);
    requests_errored_.fetch_add(1, std::memory_order_relaxed);
}

void ServerMetrics::record_prefix_eviction(std::uint64_t count) noexcept {
    prefix_evictions_total_.fetch_add(count, std::memory_order_relaxed);
}

void ServerMetrics::update_memory_peaks(std::uint64_t phys_footprint_bytes,
                                        std::uint64_t swap_delta_bytes) noexcept {
    if (phys_footprint_bytes > 0) {
        update_max(phys_footprint_peak_bytes_, phys_footprint_bytes);
    }
    if (swap_delta_bytes > 0) {
        update_max(swap_peak_bytes_, swap_delta_bytes);
    }
}

void ServerMetrics::record_completion(const GenerationResult& result, double ttft_ms,
                                      bool errored, bool cancelled, bool timed_out,
                                      bool preempted) {
    const auto& t = result.timings;
    const std::uint64_t prompt_tokens = result.prompt_tokens > 0
                                            ? static_cast<std::uint64_t>(result.prompt_tokens)
                                            : static_cast<std::uint64_t>(std::max<std::int64_t>(
                                                  0, t.prompt_n + t.cache_n));
    const std::uint64_t cached_tokens =
        static_cast<std::uint64_t>(std::max<std::int64_t>(0, t.cache_n));
    const std::int64_t prompt_n =
        t.prompt_n > 0 ? t.prompt_n
                       : static_cast<std::int64_t>(prompt_tokens > cached_tokens
                                                       ? prompt_tokens - cached_tokens
                                                       : 0);
    const std::int64_t predicted_n = std::max<std::int64_t>(0, t.predicted_n);

    if (errored) {
        requests_errored_.fetch_add(1, std::memory_order_relaxed);
    } else if (cancelled) {
        requests_cancelled_total_.fetch_add(1, std::memory_order_relaxed);
    } else {
        requests_completed_.fetch_add(1, std::memory_order_relaxed);
    }
    if (timed_out) {
        requests_timed_out_total_.fetch_add(1, std::memory_order_relaxed);
    }
    if (preempted) {
        requests_preempted_total_.fetch_add(1, std::memory_order_relaxed);
    }

    prompt_tokens_total_.fetch_add(prompt_tokens, std::memory_order_relaxed);
    cached_tokens_total_.fetch_add(cached_tokens, std::memory_order_relaxed);
    completion_tokens_total_.fetch_add(static_cast<std::uint64_t>(predicted_n),
                                       std::memory_order_relaxed);

    if (!errored) {
        if (cached_tokens > 0) {
            prefix_cache_hits_total_.fetch_add(1, std::memory_order_relaxed);
        } else {
            prefix_cache_misses_total_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (t.sparse_indexer_active) {
        sparse_indexer_active_turns_.fetch_add(1, std::memory_order_relaxed);
    }
    const std::uint64_t kv_len =
        t.kv_len > 0 ? t.kv_len
                     : prompt_tokens + static_cast<std::uint64_t>(predicted_n);
    if (kv_len > 0) {
        update_max(max_kv_len_, kv_len);
    }

    if (t.spec_drafted > 0 || t.spec_accepted > 0 || t.spec_steps > 0) {
        spec_drafted_tokens_total_.fetch_add(t.spec_drafted, std::memory_order_relaxed);
        spec_accepted_tokens_total_.fetch_add(t.spec_accepted, std::memory_order_relaxed);
        spec_steps_total_.fetch_add(t.spec_steps, std::memory_order_relaxed);
    }

    const double prefill_tps =
        t.prompt_ms > 0.0 ? static_cast<double>(prompt_n) * 1000.0 / t.prompt_ms : 0.0;
    const double decode_tps =
        t.predicted_ms > 0.0 ? static_cast<double>(predicted_n) * 1000.0 / t.predicted_ms : 0.0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!errored && (!cancelled || prompt_tokens > 0 || t.prompt_ms > 0.0)) {
            last_prompt_tokens_ = prompt_tokens;
            last_cached_tokens_ = cached_tokens;
            last_prompt_ms_ = t.prompt_ms;
            last_prefill_tps_ = prefill_tps;
            last_decode_tokens_ = predicted_n;
            last_decode_ms_ = t.predicted_ms;
            last_decode_tps_ = decode_tps;
            if (ttft_ms > 0.0) {
                last_ttft_ms_ = ttft_ms;
            }
            last_prefill_attn_ms_ = t.prefill_attn_ms;
            last_prefill_ssm_ms_ = t.prefill_ssm_ms;
            last_prefill_moe_ms_ = t.prefill_moe_ms;
            last_ple_wait_ms_ = t.ple_wait_ms;
            last_prefix_restore_ms_ = t.prefix_restore_ms;
            last_sparse_gather_ms_ = t.sparse_gather_ms;
            last_kv_len_ = kv_len;
        }

        if (!errored && t.prompt_ms > 0.0 && prompt_n > 0) {
            const bool is_warm = cached_tokens > 0;
            const std::size_t b = prompt_bucket_index(prompt_n);
            auto& bucket = is_warm ? prefill_warm_[b] : prefill_cold_[b];
            bucket.prompt_n += prompt_n;
            bucket.prompt_ms += t.prompt_ms;
            bucket.count += 1;

            auto& kv_bucket = (kv_len <= 8192) ? prefill_kv_le_8192_ : prefill_kv_gt_8192_;
            kv_bucket.prompt_n += prompt_n;
            kv_bucket.prompt_ms += t.prompt_ms;
            kv_bucket.count += 1;
        }

        if (!errored && ttft_ms > 0.0) {
            ttft_ring_.push(ttft_ms);
        }
        if (!errored && decode_tps > 0.0) {
            decode_tps_ring_.push(decode_tps);
        }
    }

    clear_in_flight();
}

MetricsSnapshot ServerMetrics::snapshot() const {
    MetricsSnapshot s;
    s.requests_total = requests_total_.load(std::memory_order_relaxed);
    s.requests_completed = requests_completed_.load(std::memory_order_relaxed);
    s.requests_errored = requests_errored_.load(std::memory_order_relaxed);
    s.requests_cancelled_total = requests_cancelled_total_.load(std::memory_order_relaxed);
    s.requests_timed_out_total = requests_timed_out_total_.load(std::memory_order_relaxed);
    s.requests_preempted_total = requests_preempted_total_.load(std::memory_order_relaxed);

    s.prompt_tokens_total = prompt_tokens_total_.load(std::memory_order_relaxed);
    s.cached_tokens_total = cached_tokens_total_.load(std::memory_order_relaxed);
    s.completion_tokens_total = completion_tokens_total_.load(std::memory_order_relaxed);
    s.cache_reuse_ratio = s.prompt_tokens_total > 0
                              ? static_cast<double>(s.cached_tokens_total) /
                                    static_cast<double>(s.prompt_tokens_total)
                              : 0.0;

    s.in_flight_phase = in_flight_phase_.load(std::memory_order_acquire);
    const std::int64_t start_ns = in_flight_start_ns_.load(std::memory_order_relaxed);
    if (s.in_flight_phase != RequestPhase::Idle && start_ns > 0) {
        const std::int64_t diff = now_ns() - start_ns;
        s.in_flight_elapsed_ms = diff > 0 ? static_cast<double>(diff) / 1e6 : 0.0;
    }
    s.in_flight_prompt_tokens = in_flight_prompt_tokens_.load(std::memory_order_relaxed);
    s.in_flight_cached_tokens = in_flight_cached_tokens_.load(std::memory_order_relaxed);

    s.sparse_indexer_active_turns = sparse_indexer_active_turns_.load(std::memory_order_relaxed);
    s.max_kv_len = max_kv_len_.load(std::memory_order_relaxed);

    s.spec_drafted_tokens_total = spec_drafted_tokens_total_.load(std::memory_order_relaxed);
    s.spec_accepted_tokens_total = spec_accepted_tokens_total_.load(std::memory_order_relaxed);
    s.spec_steps_total = spec_steps_total_.load(std::memory_order_relaxed);
    s.spec_accept_rate = s.spec_drafted_tokens_total > 0
                             ? static_cast<double>(s.spec_accepted_tokens_total) /
                                   static_cast<double>(s.spec_drafted_tokens_total)
                             : 0.0;
    s.spec_mean_step_len = s.spec_steps_total > 0
                               ? static_cast<double>(s.spec_accepted_tokens_total +
                                                     s.spec_steps_total) /
                                     static_cast<double>(s.spec_steps_total)
                               : 0.0;

    s.prefix_cache_hits_total = prefix_cache_hits_total_.load(std::memory_order_relaxed);
    s.prefix_cache_misses_total = prefix_cache_misses_total_.load(std::memory_order_relaxed);
    s.prefix_evictions_total = prefix_evictions_total_.load(std::memory_order_relaxed);

    s.phys_footprint_peak_bytes = phys_footprint_peak_bytes_.load(std::memory_order_relaxed);
    s.swap_peak_bytes = swap_peak_bytes_.load(std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        s.last_prompt_tokens = last_prompt_tokens_;
        s.last_cached_tokens = last_cached_tokens_;
        s.last_prompt_ms = last_prompt_ms_;
        s.last_prefill_tps = last_prefill_tps_;
        s.last_decode_tokens = last_decode_tokens_;
        s.last_decode_ms = last_decode_ms_;
        s.last_decode_tps = last_decode_tps_;
        s.last_ttft_ms = last_ttft_ms_;
        s.last_prefill_attn_ms = last_prefill_attn_ms_;
        s.last_prefill_ssm_ms = last_prefill_ssm_ms_;
        s.last_prefill_moe_ms = last_prefill_moe_ms_;
        s.last_ple_wait_ms = last_ple_wait_ms_;
        s.last_prefix_restore_ms = last_prefix_restore_ms_;
        s.last_kv_len = last_kv_len_;
        s.last_sparse_gather_ms = last_sparse_gather_ms_;
        s.prefill_kv_le_8192 = prefill_kv_le_8192_;
        s.prefill_kv_gt_8192 = prefill_kv_gt_8192_;
        s.prefill_cold = prefill_cold_;
        s.prefill_warm = prefill_warm_;
        s.ttft_ms = ttft_ring_.percentiles();
        s.decode_tps = decode_tps_ring_.percentiles();
    }

    return s;
}

std::string metrics_json(const MetricsSnapshot& m, const MetricsContext& ctx) {
    json cold_buckets = json::object();
    json warm_buckets = json::object();
    for (std::size_t i = 0; i < 4; ++i) {
        cold_buckets[kBucketNames[i]] = bucket_json(m.prefill_cold[i]);
        warm_buckets[kBucketNames[i]] = bucket_json(m.prefill_warm[i]);
    }

    json body{
        {"requests_total", m.requests_total},
        {"requests_completed", m.requests_completed},
        {"requests_errored", m.requests_errored},
        {"requests_cancelled_total", m.requests_cancelled_total},
        {"requests_timed_out_total", m.requests_timed_out_total},
        {"requests_preempted_total", m.requests_preempted_total},
        {"prompt_tokens_total", m.prompt_tokens_total},
        {"cached_tokens_total", m.cached_tokens_total},
        {"completion_tokens_total", m.completion_tokens_total},
        {"cache_reuse_ratio", round_to(m.cache_reuse_ratio, 10000.0)},
        {"last_prompt_tokens", m.last_prompt_tokens},
        {"last_cached_tokens", m.last_cached_tokens},
        {"last_prompt_ms", round_to(m.last_prompt_ms, 10.0)},
        {"last_prefill_tps", round_to(m.last_prefill_tps, 100.0)},
        {"last_decode_tokens", m.last_decode_tokens},
        {"last_decode_ms", round_to(m.last_decode_ms, 10.0)},
        {"last_decode_tps", round_to(m.last_decode_tps, 100.0)},
        {"last_ttft_ms", round_to(m.last_ttft_ms, 10.0)},
        {"active_requests", ctx.active_requests},
        {"queue_depth", ctx.queue_depth},
        {"sparse_indexer",
         ctx.has_sparse_indexer ? json{{"enabled", ctx.sparse_indexer_enabled}} : json(nullptr)},
        {"memory_pressure",
         {{"rung", ctx.pressure_rung},
          {"swap_delta_bytes", ctx.swap_delta_bytes}}},
        {"in_flight_phase", std::string(to_string(m.in_flight_phase))},
        {"in_flight_elapsed_ms", round_to(m.in_flight_elapsed_ms, 10.0)},
        {"in_flight_prompt_tokens", m.in_flight_prompt_tokens},
        {"in_flight_cached_tokens", m.in_flight_cached_tokens},
        {"last_prefill_attn_ms", round_to(m.last_prefill_attn_ms, 10.0)},
        {"last_prefill_ssm_ms", round_to(m.last_prefill_ssm_ms, 10.0)},
        {"last_prefill_moe_ms", round_to(m.last_prefill_moe_ms, 10.0)},
        {"last_ple_wait_ms", round_to(m.last_ple_wait_ms, 10.0)},
        {"last_prefix_restore_ms", round_to(m.last_prefix_restore_ms, 10.0)},
        {"sparse_indexer_active_turns", m.sparse_indexer_active_turns},
        {"last_kv_len", m.last_kv_len},
        {"max_kv_len", m.max_kv_len},
        {"last_sparse_gather_ms", round_to(m.last_sparse_gather_ms, 10.0)},
        {"prefill_tps_by_kv_len",
         {{"le_8192", bucket_json(m.prefill_kv_le_8192)},
          {"gt_8192", bucket_json(m.prefill_kv_gt_8192)}}},
        {"prefill_tps",
         {{"cold", std::move(cold_buckets)},
          {"warm", std::move(warm_buckets)}}},
        {"ttft_ms", percentile_json(m.ttft_ms)},
        {"decode_tps", percentile_json(m.decode_tps)},
        {"spec_drafted_tokens_total", m.spec_drafted_tokens_total},
        {"spec_accepted_tokens_total", m.spec_accepted_tokens_total},
        {"spec_accept_rate", round_to(m.spec_accept_rate, 10000.0)},
        {"spec_mean_step_len", round_to(m.spec_mean_step_len, 100.0)},
        {"prefix_cache_hits_total", m.prefix_cache_hits_total},
        {"prefix_cache_misses_total", m.prefix_cache_misses_total},
        {"prefix_evictions_total", m.prefix_evictions_total},
        {"phys_footprint_peak_bytes", m.phys_footprint_peak_bytes},
        {"swap_peak_bytes", m.swap_peak_bytes},
        {"proactive_trims_total", ctx.proactive_trims_total},
    };
    return body.dump();
}

std::string metrics_prometheus(const MetricsSnapshot& m, const MetricsContext& ctx) {
    std::ostringstream ss;
    auto counter = [&](const char* name, std::uint64_t val) {
        ss << "# TYPE " << name << " counter\n" << name << ' ' << val << '\n';
    };
    auto gauge_u = [&](const char* name, std::uint64_t val) {
        ss << "# TYPE " << name << " gauge\n" << name << ' ' << val << '\n';
    };
    auto gauge_d = [&](const char* name, double val) {
        ss << "# TYPE " << name << " gauge\n" << name << ' ' << val << '\n';
    };

    counter("m1infer_requests_total", m.requests_total);
    counter("m1infer_requests_completed_total", m.requests_completed);
    counter("m1infer_requests_errored_total", m.requests_errored);
    counter("m1infer_requests_cancelled_total", m.requests_cancelled_total);
    counter("m1infer_requests_timed_out_total", m.requests_timed_out_total);
    counter("m1infer_requests_preempted_total", m.requests_preempted_total);
    counter("m1infer_prompt_tokens_total", m.prompt_tokens_total);
    counter("m1infer_cached_tokens_total", m.cached_tokens_total);
    counter("m1infer_completion_tokens_total", m.completion_tokens_total);
    gauge_d("m1infer_cache_reuse_ratio", m.cache_reuse_ratio);

    gauge_u("m1infer_active_requests", ctx.active_requests);
    gauge_u("m1infer_queue_depth", ctx.queue_depth);
    gauge_d("m1infer_in_flight_elapsed_ms", m.in_flight_elapsed_ms);
    gauge_u("m1infer_in_flight_prompt_tokens", m.in_flight_prompt_tokens);
    gauge_u("m1infer_in_flight_cached_tokens", m.in_flight_cached_tokens);

    gauge_d("m1infer_last_prompt_ms", m.last_prompt_ms);
    gauge_d("m1infer_last_prefill_tps", m.last_prefill_tps);
    gauge_d("m1infer_last_decode_ms", m.last_decode_ms);
    gauge_d("m1infer_last_decode_tps", m.last_decode_tps);
    gauge_d("m1infer_last_ttft_ms", m.last_ttft_ms);
    gauge_d("m1infer_last_prefix_restore_ms", m.last_prefix_restore_ms);

    gauge_d("m1infer_ttft_ms_p50", m.ttft_ms.p50);
    gauge_d("m1infer_ttft_ms_p95", m.ttft_ms.p95);
    gauge_d("m1infer_ttft_ms_p99", m.ttft_ms.p99);
    gauge_d("m1infer_decode_tps_p50", m.decode_tps.p50);
    gauge_d("m1infer_decode_tps_p95", m.decode_tps.p95);
    gauge_d("m1infer_decode_tps_p99", m.decode_tps.p99);

    counter("m1infer_sparse_indexer_active_turns_total", m.sparse_indexer_active_turns);
    gauge_u("m1infer_last_kv_len", m.last_kv_len);
    gauge_u("m1infer_max_kv_len", m.max_kv_len);

    counter("m1infer_spec_drafted_tokens_total", m.spec_drafted_tokens_total);
    counter("m1infer_spec_accepted_tokens_total", m.spec_accepted_tokens_total);
    gauge_d("m1infer_spec_accept_rate", m.spec_accept_rate);
    gauge_d("m1infer_spec_mean_step_len", m.spec_mean_step_len);

    counter("m1infer_prefix_cache_hits_total", m.prefix_cache_hits_total);
    counter("m1infer_prefix_cache_misses_total", m.prefix_cache_misses_total);
    counter("m1infer_prefix_evictions_total", m.prefix_evictions_total);

    gauge_u("m1infer_memory_pressure_rung", static_cast<std::uint64_t>(ctx.pressure_rung));
    gauge_u("m1infer_swap_delta_bytes", ctx.swap_delta_bytes);
    gauge_u("m1infer_phys_footprint_peak_bytes", m.phys_footprint_peak_bytes);
    gauge_u("m1infer_swap_peak_bytes", m.swap_peak_bytes);
    counter("m1infer_proactive_trims_total", ctx.proactive_trims_total);

    return ss.str();
}

} // namespace m1infer::server
