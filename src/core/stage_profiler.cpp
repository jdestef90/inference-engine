#include <m1infer/core/stage_profiler.hpp>

#include <m1infer/metal/dispatch_counters.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace m1infer::core {

namespace {

std::vector<std::string> split_csv(const char* raw) {
    std::vector<std::string> out;
    if (raw == nullptr) {
        return out;
    }
    std::string cur;
    for (const char c : std::string(raw)) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else if (c != ' ') {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string sanitize(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '.';
        if (!ok) c = '_';
    }
    return out;
}

} // namespace

std::string stage_tag(std::uint32_t chunk_n, std::uint32_t start_pos, std::uint32_t layer) {
    return "chunk" + std::to_string(chunk_n) + "_pos" + std::to_string(start_pos) + "_L" +
           std::to_string(layer);
}

DispatchRates dispatch_rates(const DispatchCounters& counters) {
    DispatchRates rates;
    rates.has_tokens = counters.tokens != 0;
    if (rates.has_tokens) {
        const double tokens = static_cast<double>(counters.tokens);
        rates.waits_per_token = static_cast<double>(counters.waits) / tokens;
        rates.encoders_per_token = static_cast<double>(counters.encoders) / tokens;
    }
    return rates;
}

DispatchScope::DispatchScope(DispatchCounters& counters)
    : counters_(counters)
    , active_(metal::dispatch_counting_enabled()) {
    if (!active_) {
        return;
    }
    const metal::DispatchCounts start = metal::dispatch_counts();
    start_waits_ = start.waits;
    start_encoders_ = start.encoders;
}

DispatchScope::~DispatchScope() {
    if (!active_) {
        return;
    }
    const metal::DispatchCounts end = metal::dispatch_counts();
    counters_.waits += end.waits - start_waits_;
    counters_.encoders += end.encoders - start_encoders_;
    ++counters_.tokens;
}

StageProfiler::StageProfiler() {
    const char* profile = std::getenv("M1INFER_STAGE_PROFILE");
    enabled_ = profile != nullptr && profile[0] != '\0' && std::strcmp(profile, "0") != 0;
    // Dispatch counting is only paid for when the profile table is requested;
    // it feeds the waits_per_token / encoders_per_token rows (issue #121).
    metal::set_dispatch_counting(enabled_);
    dump_stages_ = split_csv(std::getenv("M1INFER_STAGE_DUMP"));
    const char* dir = std::getenv("M1INFER_STAGE_DUMP_DIR");
    dump_dir_ = (dir != nullptr && dir[0] != '\0') ? dir : "stage-dumps";
    if (!dump_stages_.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dump_dir_, ec);
    }
    last_ = std::chrono::steady_clock::now();
}

StageProfiler::~StageProfiler() {
    report();
}

StageProfiler& StageProfiler::instance() {
    static StageProfiler profiler;
    return profiler;
}

bool StageProfiler::wants_dump(std::string_view stage) const {
    if (dump_stages_.empty()) {
        return false;
    }
    for (const auto& s : dump_stages_) {
        if (s == "all" || s == stage) {
            return true;
        }
    }
    return false;
}

void StageProfiler::start() {
    last_ = std::chrono::steady_clock::now();
}

void StageProfiler::lap(std::string_view stage) {
    if (!enabled_) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - last_).count();
    last_ = now;
    Entry& e = entries_[std::string(stage)];
    e.seconds += seconds;
    ++e.count;
}

void StageProfiler::lap_gpu(std::string_view stage, double gpu_ms) {
    if (!enabled_) {
        return;
    }
    // Keep the wall-clock chain intact for a following lap(): the GPU time
    // just recorded covers everything up to now.
    last_ = std::chrono::steady_clock::now();
    Entry& e = entries_[std::string(stage)];
    e.seconds += gpu_ms * 1e-3;
    ++e.count;
}

void StageProfiler::dump_router(std::string_view tag, std::span<const float> logits,
                                std::span<const std::uint32_t> ids,
                                std::span<const float> weights) {
    dump("router", tag, logits.data(), logits.size(), /*src_is_f16=*/false);
    if (wants_dump("router_ids") && !ids.empty()) {
        std::vector<float> as_f32(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            as_f32[i] = static_cast<float>(ids[i]);
        }
        dump("router_ids", tag, as_f32.data(), as_f32.size(), /*src_is_f16=*/false);
    }
    dump("router_weights", tag, weights.data(), weights.size(), /*src_is_f16=*/false);
}

void StageProfiler::dump(std::string_view stage, std::string_view tag, const void* src,
                         std::size_t count, bool src_is_f16) {
    if (!wants_dump(stage) || src == nullptr || count == 0) {
        return;
    }
    std::vector<float> f32(count);
    if (src_is_f16) {
        const auto* p = static_cast<const __fp16*>(src);
        for (std::size_t i = 0; i < count; ++i) {
            f32[i] = static_cast<float>(p[i]);
        }
    } else {
        std::memcpy(f32.data(), src, count * sizeof(float));
    }

    const std::string file = dump_dir_ + "/" + sanitize(stage) + "__" + sanitize(tag) + ".f32";
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[stage] failed to open dump file %s\n", file.c_str());
        return;
    }
    out.write(reinterpret_cast<const char*>(f32.data()),
              static_cast<std::streamsize>(f32.size() * sizeof(float)));
    out.close();
    std::ofstream manifest(dump_dir_ + "/manifest.txt", std::ios::app);
    if (manifest) {
        manifest << file << " stage=" << stage << " tag=" << tag << " count=" << count
                 << " src=" << (src_is_f16 ? "f16" : "f32") << "\n";
    }
}

DispatchScope StageProfiler::token_scope() {
    return DispatchScope(dispatch_);
}

void StageProfiler::report() {
    if (reported_ || (entries_.empty() && dispatch_.tokens == 0)) {
        return;
    }
    reported_ = true;
    std::vector<std::pair<std::string, Entry>> rows(entries_.begin(), entries_.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second.seconds > b.second.seconds;
    });
    double total = 0.0;
    for (const auto& row : rows) {
        total += row.second.seconds;
    }
    std::fprintf(stderr, "\n[stage] profile (total %.3f ms)\n", total * 1e3);
    for (const auto& [name, e] : rows) {
        const double ms = e.seconds * 1e3;
        const double pct = total > 0.0 ? 100.0 * e.seconds / total : 0.0;
        std::fprintf(stderr, "[stage] %-34s %10.3f ms  %6.2f%%  n=%llu  avg=%.3f ms\n",
                     name.c_str(), ms, pct,
                     static_cast<unsigned long long>(e.count),
                     ms / static_cast<double>(std::max<std::uint64_t>(1, e.count)));
    }

    // Dispatch attribution (issue #121): waits and encoders per decode token.
    const DispatchRates rates = dispatch_rates(dispatch_);
    std::fprintf(stderr, "[stage] dispatch                       waits=%llu  encoders=%llu  tokens=%llu\n",
                 static_cast<unsigned long long>(dispatch_.waits),
                 static_cast<unsigned long long>(dispatch_.encoders),
                 static_cast<unsigned long long>(dispatch_.tokens));
    if (rates.has_tokens) {
        std::fprintf(stderr, "[stage] %-34s %10.2f  (waits=%llu / tokens=%llu)\n",
                     "waits_per_token", rates.waits_per_token,
                     static_cast<unsigned long long>(dispatch_.waits),
                     static_cast<unsigned long long>(dispatch_.tokens));
        std::fprintf(stderr, "[stage] %-34s %10.2f  (encoders=%llu / tokens=%llu)\n",
                     "encoders_per_token", rates.encoders_per_token,
                     static_cast<unsigned long long>(dispatch_.encoders),
                     static_cast<unsigned long long>(dispatch_.tokens));
    } else {
        std::fprintf(stderr,
                     "[stage] waits_per_token / encoders_per_token unavailable "
                     "(no decode tokens recorded)\n");
    }
}

} // namespace m1infer::core
