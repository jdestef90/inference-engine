#include <m1infer/server/model_registry.hpp>

#include <fstream>
#include <stdexcept>
#include <utility>

namespace m1infer::server {

SamplingSettings engine_default_sampling() {
    SamplingSettings s;
    s.temperature = 0.0f;
    s.top_p = 1.0f;
    s.top_k = 256;
    s.min_p = 0.0f;
    s.reasoning_budget = -1;
    return s;
}

ResolvedSampling resolve_sampling(const SamplingSettings& request,
                                  const SamplingSettings& alias_defaults) {
    const SamplingSettings dflt = engine_default_sampling();
    ResolvedSampling out;
    out.temperature = request.temperature.value_or(
        alias_defaults.temperature.value_or(*dflt.temperature));
    out.top_p = request.top_p.value_or(alias_defaults.top_p.value_or(*dflt.top_p));
    out.top_k = request.top_k.value_or(alias_defaults.top_k.value_or(*dflt.top_k));
    out.min_p = request.min_p.value_or(alias_defaults.min_p.value_or(*dflt.min_p));
    out.reasoning_budget = request.reasoning_budget.value_or(
        alias_defaults.reasoning_budget.value_or(*dflt.reasoning_budget));
    return out;
}

std::string ModelRegistry::model_id_from_path(const std::filesystem::path& path) {
    std::string stem = path.stem().string();
    return stem.empty() ? path.filename().string() : stem;
}

ModelRegistry ModelRegistry::from_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("models.json: cannot open '" + path.string() + "'");
    }
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return from_json(text);
}

void ModelRegistry::add_entry(ModelEntry entry) {
    for (auto& existing : models_) {
        if (existing.id == entry.id) {
            existing = std::move(entry);
            return;
        }
    }
    models_.push_back(std::move(entry));
}

void ModelRegistry::add_model_shorthand(const std::filesystem::path& path) {
    ModelEntry entry;
    entry.id = model_id_from_path(path);
    entry.path = path;
    add_entry(std::move(entry));
}

const ModelEntry* ModelRegistry::find(std::string_view id) const {
    for (const auto& m : models_) {
        if (m.id == id) return &m;
    }
    return nullptr;
}

bool ModelRegistry::same_weights(const ModelEntry& a, const ModelEntry& b) {
    return a.canonical_path() == b.canonical_path();
}

} // namespace m1infer::server
