#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::server {

// Optional sampling fields; unset means "inherit" (models.json default, then
// engine default). Resolution precedence: request > models.json > engine.
struct SamplingSettings {
    std::optional<float> temperature;
    std::optional<float> top_p;
    std::optional<std::uint32_t> top_k;
    std::optional<float> min_p;
    std::optional<std::int64_t> reasoning_budget;
};

struct ResolvedSampling {
    float temperature = 0.0f; // engine default: greedy argmax
    float top_p = 1.0f;
    std::uint32_t top_k = 256;
    float min_p = 0.0f;
    std::int64_t reasoning_budget = -1; // engine default: unlimited
};

SamplingSettings engine_default_sampling();
ResolvedSampling resolve_sampling(const SamplingSettings& request,
                                  const SamplingSettings& alias_defaults);

struct ModelEntry {
    std::string id;
    std::filesystem::path path;
    std::string draft_model;
    SamplingSettings defaults;
    std::uint32_t idle_evict_sec = 600;

    // Weakly-canonical absolute path: aliases sharing it switch in 0 ms.
    std::filesystem::path canonical_path() const;
};

// Single JSON model registry (`--config models.json`, ADR-0007). Accepts a
// `{"models": {id: entry}}` wrapper, a bare `{id: entry}` map, or an array
// of entries with an `id` field. Throws std::runtime_error on malformed
// input or entries without a path.
class ModelRegistry {
public:
    static ModelRegistry from_json(std::string_view json_text);
    static ModelRegistry from_file(const std::filesystem::path& path);

    // `--model <path>` shorthand: adds (or replaces) an entry whose ID is
    // the file stem.
    void add_model_shorthand(const std::filesystem::path& path);
    void add_entry(ModelEntry entry);

    const ModelEntry* find(std::string_view id) const;
    const std::vector<ModelEntry>& models() const { return models_; }
    bool empty() const { return models_.empty(); }

    static bool same_weights(const ModelEntry& a, const ModelEntry& b);
    static std::string model_id_from_path(const std::filesystem::path& path);

private:
    std::vector<ModelEntry> models_;
};

} // namespace m1infer::server
