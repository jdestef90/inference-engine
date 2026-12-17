#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

// Conventional dump tag for a layer stage: chunk<N>_pos<P>_L<L>.
std::string stage_tag(std::uint32_t chunk_n, std::uint32_t start_pos, std::uint32_t layer);

// Opt-in diagnostics for parity and throughput work (issue #49).
//
// Inert unless M1INFER_STAGE_PROFILE is set: no output, no per-call
// allocation, and no effect on any model buffer, so results are bitwise
// identical to a run without it.
//
// Environment:
//   M1INFER_STAGE_PROFILE=1        enable per-stage wall-time accounting
//   M1INFER_STAGE_DUMP=a,b,...     stages to dump ("hidden", "router",
//                                 "moe_out", "logits", or "all")
//   M1INFER_STAGE_DUMP_DIR=path    dump directory (default ./stage-dumps)
//
// Laps measure wall time between calls, so a lap taken right after a GPU
// completion (command-buffer commit/wait) attributes GPU execution time to
// that stage rather than CPU encode time. Dumps must likewise be requested
// only after the producing command buffer has completed.
class StageProfiler {
public:
    static StageProfiler& instance();

    bool enabled() const { return enabled_; }

    bool wants_dump(std::string_view stage) const;

    // True when either timing or dumping is requested, i.e. when callers
    // should insert the GPU-completion boundaries that make both valid.
    bool diagnosing() const { return enabled_ || !dump_stages_.empty(); }

    // Opens a timing window; the first lap measures from here.
    void start();

    // Records the time since the previous lap (or start) under `stage`.
    void lap(std::string_view stage);

    // Records a command buffer's own GPU execution time (milliseconds) under
    // `stage`; use this right after commit_and_wait_gpu_ms()/wait_completed_gpu_ms()
    // so the number excludes CPU encode time.
    void lap_gpu(std::string_view stage, double gpu_ms);

    // Writes `count` values as little-endian f32 (converting from f16 when
    // `src_is_f16`) to <dump_dir>/<stage>__<tag>.f32 and appends a manifest
    // line. Must be called after the producing command buffer completed.
    void dump(std::string_view stage, std::string_view tag, const void* src,
              std::size_t count, bool src_is_f16);

private:
    StageProfiler();
    ~StageProfiler();

    // Prints the accumulated table to stderr (called at exit).
    void report();

    struct Entry {
        double seconds = 0.0;
        std::uint64_t count = 0;
    };

    bool enabled_ = false;
    std::vector<std::string> dump_stages_;
    std::string dump_dir_;
    std::unordered_map<std::string, Entry> entries_;
    std::chrono::steady_clock::time_point last_;
    bool reported_ = false;
};

} // namespace m1infer::core
