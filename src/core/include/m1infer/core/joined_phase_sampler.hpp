#pragma once

#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/metal/dense_kernels.hpp>

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace m1infer::core {

// Hardware-timestamped phases of the joined MoE command buffer (ticket #221).
//
// The joined decode command buffer holds layer n-1's MoE encoder followed by
// layer n's attention encoder, so the existing `moe_deferred` / `attn` laps
// attribute the whole wait to one opaque bucket. This GPU only samples counter
// sample buffers at compute-pass boundaries, so each phase is encoded as its
// own compute encoder inside the same command buffer with a timestamp at its
// start and end. Sample indices are fixed per phase (2 * phase, 2 * phase + 1)
// so one sample buffer is reused across layers and the report aggregates.
enum class JoinedPhase : std::uint32_t {
    Moe = 0,    // routed GEMV/GEMM + residual adds (and shared expert in the warm collapse)
    Shared = 1, // shared expert (Qwen) / dense branch (Gemma)
    Attn = 2,   // attention math (+ router work in the same encoder)
    Count = 3,
};

// Pure helpers for the phase layout, unit-tested without a GPU.
std::uint32_t joined_phase_sample_index(JoinedPhase phase);
std::string joined_phase_stage_name(JoinedPhase phase, std::uint32_t layer);

// Phase durations in milliseconds resolved from raw GPU timestamps (ns).
// Only phases marked in `sampled_mask` are read; missing or non-monotonic
// samples stay 0.
struct JoinedPhaseTimes {
    double moe_ms = 0.0;
    double shared_ms = 0.0;
    double attn_ms = 0.0;
    double total_ms() const { return moe_ms + shared_ms + attn_ms; }
};
JoinedPhaseTimes joined_phase_times(std::span<const std::uint64_t> timestamps,
                                    std::uint32_t sampled_mask);

// Owns one reusable timestamp sample buffer. Entirely inert (no buffer, no
// allocation, no encoder change) unless M1INFER_STAGE_PROFILE is set *and* the
// device supports timestamp sampling at compute-pass boundaries.
class JoinedPhaseSampler {
public:
    explicit JoinedPhaseSampler(metal::DenseKernels& kernels);
    ~JoinedPhaseSampler();

    JoinedPhaseSampler(const JoinedPhaseSampler&) = delete;
    JoinedPhaseSampler& operator=(const JoinedPhaseSampler&) = delete;

    bool active() const { return sample_buffer_ != nullptr; }

    // True when the command buffer currently being built is being sampled.
    bool sampling() const { return sampling_current_; }

    // Opens the encoder for `phase` on `cmd`. `sample` requests timestamping
    // for this command buffer (ignored when the device cannot sample). When
    // not sampling this is a plain begin_compute_encoder().
    void* begin(void* cmd, JoinedPhase phase, bool sample);

    // Ends the current pass (when sampling) and opens the next phase's pass on
    // the same command buffer. When not sampling it returns the same encoder,
    // so the caller's single-encoder path is unchanged.
    void* next(void* cmd, JoinedPhase phase);

    // Ends the current pass when sampling; no-op otherwise (the caller keeps
    // its encoder open for the next layer).
    void close();

    // Drops the sampler's reference to an encoder the caller ended itself.
    void forget() { encoder_ = nullptr; }

    // The open encoder, or nullptr when the last pass was closed.
    void* encoder() const { return encoder_; }

    // Records that the pending command buffer waits on the expert-I/O event,
    // so the exposed wait is reported with the next report().
    void note_event_wait() { event_wait_ = true; }

    // After the command buffer completed: reports each sampled phase in
    // milliseconds and, when an event wait was noted, the exposed wait
    // (wall - GPU span). Clears the pending state for the next layer.
    void report(std::uint32_t moe_layer, std::optional<std::uint32_t> attn_layer,
                double gpu_ms, double wall_ms);

private:
    static constexpr std::uint32_t kSampleCount =
        static_cast<std::uint32_t>(JoinedPhase::Count) * 2u;

    metal::DenseKernels& kernels_;
    void* sample_buffer_ = nullptr;
    void* fence_ = nullptr;
    void* encoder_ = nullptr;
    std::uint32_t sampled_mask_ = 0;
    bool sampling_current_ = false;
    bool fence_pending_ = false;
    bool event_wait_ = false;
};

} // namespace m1infer::core
