#pragma once

// The bench driver: the one sampling and decode path shared by every
// `m1infer bench` family branch. A family supplies only policy callbacks
// (how to produce the first token, how to advance one token, whether to pad
// the page table); the driver owns the RNG, stop-token handling, the decode
// loop and its timing. Keeping this header free of runner types is what makes
// it unit-testable with a fake family.

#include <m1infer/core/sampler.hpp>
#include <m1infer/metal/dense_kernels.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace m1infer::cli {

// One sampling path for every bench mode. The Sampler needs TopKCandidate, so
// both full-vocabulary logits and a runner's candidate span funnel through
// here; the RNG lives with it so no branch can reorder sampling by accident.
class BenchSampler {
public:
    BenchSampler(const core::SamplingParams& params, std::uint64_t seed)
        : params_(params), rng_(seed) {}

    core::SampleResult from_logits(std::span<const float> logits,
                                   std::span<const std::int32_t> recent) {
        return core::sample_logits(logits, params_, recent, rng_);
    }

    core::SampleResult from_candidates(std::span<const metal::TopKCandidate> candidates,
                                       std::span<const std::int32_t> recent) {
        return core::Sampler::sample(candidates, params_, recent, rng_);
    }

    const core::SamplingParams& params() const { return params_; }

private:
    core::SamplingParams params_;
    std::mt19937_64 rng_;
};

struct BenchDecode {
    std::vector<std::int32_t> generated;
    double decode_ms = 0.0;
};

// The bench driver proper. `decode` runs the one shared generation loop:
//
//   first(recent)             -> optional first token from the prefill result
//   pad()                     -> optional page-table padding before decoding
//   next(token, pos, recent)  -> next sampled token from the runner
//
// `recent` starts as the prompt (or branch context) and grows with every
// generated token, exactly as the sampler's penalty window expects.
class BenchDriver {
public:
    BenchDriver(const core::SamplingParams& params, std::uint64_t seed,
                std::uint32_t max_tokens)
        : sampler_(params, seed), max_tokens_(max_tokens) {}

    template <class First, class Next, class Pad>
    BenchDecode decode(std::vector<std::int32_t> recent, First&& first,
                       Next&& next, Pad&& pad) {
        BenchDecode out;
        const auto t0 = std::chrono::steady_clock::now();
        // The decode position continues from the prompt length, captured
        // before the first token is appended to `recent`.
        const auto start_pos = static_cast<std::uint32_t>(recent.size());
        if (max_tokens_ > 0) {
            if (auto res = first(recent)) {
                out.generated.push_back(res->token_id);
                recent.push_back(res->token_id);
            }
        }
        pad();
        std::uint32_t pos = start_pos;
        while (out.generated.size() < max_tokens_ && !out.generated.empty()) {
            if (has_stop_token(out.generated.back())) {
                break;
            }
            const auto res = next(out.generated.back(), pos++, recent);
            out.generated.push_back(res.token_id);
            recent.push_back(res.token_id);
            if (res.is_stop) {
                break;
            }
        }
        out.decode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        return out;
    }

    BenchSampler& sampler() { return sampler_; }

    bool has_stop_token(std::int32_t token) const {
        const auto& stops = sampler_.params().stop_tokens;
        return !stops.empty() && std::find(stops.begin(), stops.end(), token) != stops.end();
    }

private:
    BenchSampler sampler_;
    std::uint32_t max_tokens_;
};

// Writes a raw f32 logits dump. Returns false (after reporting) on failure.
inline bool write_logits_file(const std::string& path,
                              const std::vector<float>& logits) {
    if (path.empty()) return true;
    std::ofstream lf(path, std::ios::binary);
    if (!lf) {
        std::cerr << "m1infer bench: failed to open --dump-logits '" << path << "'\n";
        return false;
    }
    lf.write(reinterpret_cast<const char*>(logits.data()),
             static_cast<std::streamsize>(logits.size() * sizeof(float)));
    return true;
}

inline void print_ids_line(const char* label, std::span<const std::int32_t> ids) {
    std::cout << label << "=[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << ids[i];
    }
    std::cout << "]\n";
}

inline double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

inline std::size_t exact_token_match(std::span<const std::int32_t> a,
                                     std::span<const std::int32_t> b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t exact = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) ++exact;
    }
    return exact;
}

} // namespace m1infer::cli
