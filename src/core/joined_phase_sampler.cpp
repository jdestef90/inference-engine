#include <m1infer/core/joined_phase_sampler.hpp>

#include <algorithm>
#include <string>

namespace m1infer::core {

namespace {

const char* phase_name(JoinedPhase phase) {
    switch (phase) {
    case JoinedPhase::Moe:
        return "joined_moe";
    case JoinedPhase::Shared:
        return "joined_shared";
    case JoinedPhase::Attn:
        return "joined_attn";
    case JoinedPhase::Count:
        break;
    }
    return "joined_unknown";
}

} // namespace

std::uint32_t joined_phase_sample_index(JoinedPhase phase) {
    return 2u * static_cast<std::uint32_t>(phase);
}

std::string joined_phase_stage_name(JoinedPhase phase, std::uint32_t layer) {
    return "moe.L" + std::to_string(layer) + "." + phase_name(phase);
}

JoinedPhaseTimes joined_phase_times(std::span<const std::uint64_t> timestamps,
                                    std::uint32_t sampled_mask) {
    JoinedPhaseTimes out;
    auto phase_ms = [&](JoinedPhase phase) -> double {
        const std::uint32_t bit = 1u << static_cast<std::uint32_t>(phase);
        const std::uint32_t index = joined_phase_sample_index(phase);
        if ((sampled_mask & bit) == 0 || index + 1u >= timestamps.size()) {
            return 0.0;
        }
        const std::uint64_t start = timestamps[index];
        const std::uint64_t end = timestamps[index + 1u];
        if (end <= start) {
            return 0.0;
        }
        return static_cast<double>(end - start) * 1e-6;
    };
    out.moe_ms = phase_ms(JoinedPhase::Moe);
    out.shared_ms = phase_ms(JoinedPhase::Shared);
    out.attn_ms = phase_ms(JoinedPhase::Attn);
    return out;
}

JoinedPhaseSampler::JoinedPhaseSampler(metal::DenseKernels& kernels)
    : kernels_(kernels) {
    if (StageProfiler::instance().enabled() && kernels_.supports_gpu_timestamps()) {
        sample_buffer_ = kernels_.new_timestamp_sample_buffer(kSampleCount);
        if (sample_buffer_ != nullptr) {
            fence_ = kernels_.new_fence();
        }
    }
}

JoinedPhaseSampler::~JoinedPhaseSampler() {
    if (sample_buffer_ != nullptr) {
        kernels_.release_timestamp_sample_buffer(sample_buffer_);
    }
    if (fence_ != nullptr) {
        kernels_.release_fence(fence_);
    }
}

void* JoinedPhaseSampler::begin(void* cmd, JoinedPhase phase, bool sample) {
    if (encoder_ != nullptr) {
        return encoder_;
    }
    sampling_current_ = sample && sample_buffer_ != nullptr;
    if (sampling_current_) {
        const std::uint32_t start = joined_phase_sample_index(phase);
        encoder_ = kernels_.begin_sampled_compute_encoder(cmd, sample_buffer_, start, start + 1u);
        if (fence_pending_) {
            // Orders this pass against the one that wrote the previous phase.
            kernels_.wait_fence(encoder_, fence_);
            fence_pending_ = false;
        }
        sampled_mask_ |= 1u << static_cast<std::uint32_t>(phase);
    } else {
        encoder_ = kernels_.begin_compute_encoder(cmd);
    }
    return encoder_;
}

void* JoinedPhaseSampler::next(void* cmd, JoinedPhase phase) {
    if (!sampling_current_) {
        // Inactive: the caller keeps using the one encoder it opened.
        return encoder_;
    }
    if (encoder_ != nullptr) {
        // Order this pass's memory traffic against the next pass: separate
        // compute passes in one command buffer are otherwise not guaranteed
        // to order aliased accesses.
        kernels_.update_fence(encoder_, fence_);
        fence_pending_ = true;
        kernels_.encode_barrier(encoder_);
        kernels_.end_compute_encoder(encoder_);
        encoder_ = nullptr;
    }
    const std::uint32_t start = joined_phase_sample_index(phase);
    encoder_ = kernels_.begin_sampled_compute_encoder(cmd, sample_buffer_, start, start + 1u);
    if (fence_pending_) {
        kernels_.wait_fence(encoder_, fence_);
        fence_pending_ = false;
    }
    sampled_mask_ |= 1u << static_cast<std::uint32_t>(phase);
    return encoder_;
}

void JoinedPhaseSampler::close() {
    if (!sampling_current_) {
        return;
    }
    if (encoder_ != nullptr) {
        kernels_.update_fence(encoder_, fence_);
        fence_pending_ = true;
        kernels_.encode_barrier(encoder_);
        kernels_.end_compute_encoder(encoder_);
        encoder_ = nullptr;
    }
}

void JoinedPhaseSampler::report(std::uint32_t moe_layer, std::optional<std::uint32_t> attn_layer,
                                double gpu_ms, double wall_ms) {
    if (sample_buffer_ == nullptr) {
        event_wait_ = false;
        return;
    }
    const auto timestamps =
        kernels_.resolve_timestamp_sample_buffer(sample_buffer_, kSampleCount);
    StageProfiler& prof = StageProfiler::instance();

    const JoinedPhaseTimes times = joined_phase_times(timestamps, sampled_mask_);
    auto lap = [&](JoinedPhase phase, std::uint32_t layer, double ms) {
        if (ms > 0.0) {
            prof.lap_gpu(joined_phase_stage_name(phase, layer), ms);
        }
    };
    lap(JoinedPhase::Moe, moe_layer, times.moe_ms);
    lap(JoinedPhase::Shared, moe_layer, times.shared_ms);
    if (attn_layer.has_value()) {
        lap(JoinedPhase::Attn, *attn_layer, times.attn_ms);
    }
    const double sampled_ms = times.total_ms();
    if (event_wait_) {
        // GPUStartTime begins after the event wait, so the wait is only
        // visible as the wall time the host spends blocked beyond the GPU
        // span. Clamp away the command-buffer scheduling floor.
        prof.lap_gpu("moe.L" + std::to_string(moe_layer) + ".event_wait",
                     std::max(0.0, wall_ms - gpu_ms));
    }
    if (sampled_mask_ != 0 && gpu_ms > 0.0) {
        // Encoder-boundary gaps not covered by any sampled pass.
        prof.lap_gpu("moe.L" + std::to_string(moe_layer) + ".joined_gap",
                     std::max(0.0, gpu_ms - sampled_ms));
    }

    sampled_mask_ = 0;
    sampling_current_ = false;
    fence_pending_ = false;
    event_wait_ = false;
}

} // namespace m1infer::core
