#pragma once

#include <m1infer/metal/dense_kernels.hpp>

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace m1infer::core {

struct SamplingParams {
    float temperature = 0.0f;       // <= 0.0f => deterministic greedy argmax
    std::uint32_t top_k = 256;      // 0 or >= candidates.size() => no extra top-k cut
    float top_p = 1.0f;             // < 1.0f => nucleus filtering
    float min_p = 0.0f;             // > 0.0f => min_p * max_prob filtering
    float repeat_penalty = 1.0f;    // != 1.0f => penalize tokens in recent_tokens
    float presence_penalty = 0.0f;  // != 0.0f => subtract if token appeared
    float frequency_penalty = 0.0f; // != 0.0f => subtract count * frequency_penalty
    std::uint32_t repeat_last_n = 64;
    std::vector<std::int32_t> stop_tokens;
};

struct SampleResult {
    std::int32_t token_id = -1;
    bool is_stop = false;
};

struct TokenProb {
    std::uint32_t token_id = 0;
    double prob = 0.0;
};

struct SpecSampleStepOutcome {
    bool accepted = false;
    std::int32_t token_id = -1;
};

// CPU final sampler operating on the GPU top-k candidate list (<= 256 candidates,
// ARCHITECTURE.md §6). Guarantees deterministic greedy argmax at temperature <= 0.
class Sampler {
public:
    // Computes the exact normalized post-penalty, post-temperature/top_k/min_p/top_p
    // sampling distribution over `candidates`. Guarantees non-empty output summing to 1.
    static std::vector<TokenProb> compute_distribution(
        std::span<const metal::TopKCandidate> candidates,
        const SamplingParams& params,
        std::span<const std::int32_t> recent_tokens);

    // Draws one token from a normalized distribution returned by compute_distribution().
    static std::int32_t sample_from_distribution(std::span<const TokenProb> dist,
                                                 std::mt19937_64& rng);

    // Exact lossless Leviathan et al. speculative rejection sampling for one draft token.
    // When `draft_dist` is empty (e.g. deterministic SuffixDrafter span), treats the draft
    // as a point mass q(x) = 1[x == drafted_token] (accept prob = p(d), residual = p \ {d}).
    static SpecSampleStepOutcome verify_speculative_step(
        std::span<const TokenProb> target_dist,
        std::int32_t drafted_token,
        std::span<const TokenProb> draft_dist,
        std::mt19937_64& rng);

    static SampleResult sample(std::span<const metal::TopKCandidate> candidates,
                               const SamplingParams& params,
                               std::span<const std::int32_t> recent_tokens,
                               std::mt19937_64& rng);
};

// Default candidate budget: the CPU final sampler is sized for the GPU top-k
// list (ARCHITECTURE.md §6).
inline constexpr std::size_t kDefaultTopK = 256;

// Converts full-vocabulary logits into the top-k candidate list the Sampler
// consumes, ordered by logit (descending) with token_id as the tie-break.
// The Sampler only accepts TopKCandidate, so this conversion lives next to it
// instead of being re-implemented by every caller.
std::vector<metal::TopKCandidate> top_k_candidates(std::span<const float> logits,
                                                   std::size_t k = kDefaultTopK);

// Convenience: convert full-vocabulary logits and sample in one step.
SampleResult sample_logits(std::span<const float> logits,
                           const SamplingParams& params,
                           std::span<const std::int32_t> recent_tokens,
                           std::mt19937_64& rng,
                           std::size_t k = kDefaultTopK);

} // namespace m1infer::core
