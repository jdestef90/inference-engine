#include <m1infer/server/model_registry.hpp>

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>
#include <utility>

namespace m1infer::server {
namespace {

using json = nlohmann::json;

SamplingSettings parse_sampling(const json& obj) {
    SamplingSettings s;
    if (obj.contains("temperature") && obj["temperature"].is_number()) {
        s.temperature = obj["temperature"].get<float>();
    }
    if (obj.contains("top_p") && obj["top_p"].is_number()) {
        s.top_p = obj["top_p"].get<float>();
    }
    if (obj.contains("top_k") && obj["top_k"].is_number()) {
        s.top_k = obj["top_k"].get<std::uint32_t>();
    }
    if (obj.contains("min_p") && obj["min_p"].is_number()) {
        s.min_p = obj["min_p"].get<float>();
    }
    if (obj.contains("reasoning_budget") && obj["reasoning_budget"].is_number()) {
        s.reasoning_budget = obj["reasoning_budget"].get<std::int64_t>();
    }
    return s;
}

ModelEntry parse_entry(const std::string& id, const json& obj) {
    if (!obj.is_object()) {
        throw std::runtime_error("models.json: entry '" + id + "' must be an object");
    }
    ModelEntry entry;
    entry.id = id;
    if (!obj.contains("path") || !obj["path"].is_string() ||
        obj["path"].get<std::string>().empty()) {
        throw std::runtime_error("models.json: entry '" + id + "' is missing a 'path'");
    }
    entry.path = obj["path"].get<std::string>();
    if (obj.contains("draft_model") && obj["draft_model"].is_string()) {
        entry.draft_model = obj["draft_model"].get<std::string>();
    } else if (obj.contains("draft") && obj["draft"].is_string()) {
        entry.draft_model = obj["draft"].get<std::string>();
    }
    if (obj.contains("idle_evict_sec") && obj["idle_evict_sec"].is_number()) {
        entry.idle_evict_sec = obj["idle_evict_sec"].get<std::uint32_t>();
    }
    entry.defaults = parse_sampling(obj);
    return entry;
}

} // namespace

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

std::filesystem::path ModelEntry::canonical_path() const {
    std::error_code ec;
    auto abs = std::filesystem::weakly_canonical(std::filesystem::absolute(path, ec), ec);
    return abs.empty() ? path : abs;
}

std::string ModelRegistry::model_id_from_path(const std::filesystem::path& path) {
    std::string stem = path.stem().string();
    return stem.empty() ? path.filename().string() : stem;
}

ModelRegistry ModelRegistry::from_json(std::string_view json_text) {
    json root;
    try {
        root = json::parse(json_text);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("models.json: invalid JSON: ") + e.what());
    }
    ModelRegistry reg;
    if (root.is_object() && root.contains("models")) {
        const json& models = root["models"];
        if (models.is_object()) {
            for (auto it = models.begin(); it != models.end(); ++it) {
                reg.add_entry(parse_entry(it.key(), it.value()));
            }
        } else if (models.is_array()) {
            for (const auto& item : models) {
                if (!item.contains("id") || !item["id"].is_string()) {
                    throw std::runtime_error("models.json: array entry is missing 'id'");
                }
                reg.add_entry(parse_entry(item["id"].get<std::string>(), item));
            }
        } else {
            throw std::runtime_error("models.json: 'models' must be an object or array");
        }
        return reg;
    }
    if (root.is_object()) {
        for (auto it = root.begin(); it != root.end(); ++it) {
            reg.add_entry(parse_entry(it.key(), it.value()));
        }
        return reg;
    }
    if (root.is_array()) {
        for (const auto& item : root) {
            if (!item.contains("id") || !item["id"].is_string()) {
                throw std::runtime_error("models.json: array entry is missing 'id'");
            }
            reg.add_entry(parse_entry(item["id"].get<std::string>(), item));
        }
        return reg;
    }
    throw std::runtime_error("models.json: top level must be an object or array");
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
