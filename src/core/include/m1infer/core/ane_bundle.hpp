#pragma once

#include <m1infer/core/ane_mil_writer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::core {

inline constexpr std::uint32_t kAneBundleManifestSchemaVersion = 1;
inline constexpr std::string_view kAneQuantSchemeU8PerChannel = "linear_u8_per_channel";

struct AneCacheKeyInputs {
    std::string model_fingerprint;
    std::vector<std::uint32_t> bucket_shapes;
    std::string os_version;
    std::string gpu_name;
    std::string quant_scheme = std::string(kAneQuantSchemeU8PerChannel);
};

// Computes a fast, deterministic SHA-256 fingerprint of a GGUF model from its
// header, file size, architecture, KV count, alignment, and tensor descriptors
// (without reading gigabytes of tensor payloads).
std::string compute_ane_model_fingerprint(const weights::GgufFile& gguf);

// Computes a deterministic disk-cache key incorporating model fingerprint,
// normalized (sorted, deduplicated) bucket shapes, macOS version, GPU name,
// and quantization scheme.
std::string compute_ane_cache_key(const AneCacheKeyInputs& inputs);

struct AneBundleLayerEntry {
    std::uint32_t layer_index = 0;
    std::string kind; // "gdn", "gdn_proj", or "full_attn"
    std::uint32_t bucket_tokens = 0;
    bool compiled = false;
    std::string mlmodelc_path; // Relative to bundle directory when compiled.
    std::uint64_t bytes = 0;   // Recursive byte size of compiled .mlmodelc dir.
};

struct AneBundleManifest {
    std::uint32_t schema_version = kAneBundleManifestSchemaVersion;
    std::string cache_key;
    std::string quant_scheme = std::string(kAneQuantSchemeU8PerChannel);
    std::string architecture;
    std::string model_fingerprint;
    std::string os_version;
    std::string gpu_name;
    std::vector<std::uint32_t> bucket_shapes;
    std::uint64_t total_bytes = 0;
    std::vector<AneBundleLayerEntry> layers;
};

// Deterministic JSON serialization and parsing for bundle_manifest.json.
std::string serialize_ane_bundle_manifest(const AneBundleManifest& manifest);
AneBundleManifest parse_ane_bundle_manifest(std::string_view json);

// Atomically writes bundle_manifest.json (write temp file + rename).
void write_ane_bundle_manifest_atomic(const std::filesystem::path& path,
                                      const AneBundleManifest& manifest);

// Default cache root: ~/Library/Caches/m1infer/ane
std::filesystem::path default_ane_cache_root();

// Recursively sums regular file sizes under `dir`. Returns 0 if missing.
std::uint64_t directory_size_bytes(const std::filesystem::path& dir);

// Parses a comma-separated list of non-negative integers (for --ane-layers).
std::vector<std::uint32_t> parse_layer_index_list(std::string_view csv);

// Parses a comma-separated list of positive integers (for --ane-buckets).
std::vector<std::uint32_t> parse_bucket_shape_list(std::string_view csv);

// Offline compile callback: compiles `mlpackage_dir` into `dst_mlmodelc_dir`
// and returns the byte size of the compiled `.mlmodelc` directory.
using AneCompileFn = std::function<std::uint64_t(const std::filesystem::path& mlpackage_dir,
                                                 const std::filesystem::path& dst_mlmodelc_dir)>;

// Offline E5RT warm-up callback: loads `mlmodelc_dir` via CoreML so cold
// first-load E5RT compilation happens during packing rather than serving.
using AneWarmupFn = std::function<void(const std::filesystem::path& mlmodelc_dir)>;

// Helper that writes a single GDN layer `.mlpackage` into `staging_dir`, invokes
// `compile_fn` to produce `dst_mlmodelc_dir`, and unconditionally deletes the
// intermediate `.mlpackage` immediately afterward (even if `compile_fn` throws).
std::uint64_t emit_compile_and_cleanup_gdn_layer(const AneGdnLayerSpec& spec,
                                                 const std::filesystem::path& staging_pkg_dir,
                                                 const std::filesystem::path& dst_mlmodelc_dir,
                                                 const AneCompileFn& compile_fn);

// Same as emit_compile_and_cleanup_gdn_layer(), for projection-only MoE GDN layers.
std::uint64_t emit_compile_and_cleanup_gdn_proj_layer(const AneGdnProjLayerSpec& spec,
                                                      const std::filesystem::path& staging_pkg_dir,
                                                      const std::filesystem::path& dst_mlmodelc_dir,
                                                      const AneCompileFn& compile_fn);

struct AnePackOptions {
    std::vector<std::uint32_t> bucket_shapes; // Empty = AneShapeBuckets::kDefaultCapacities
    std::vector<std::uint32_t> layer_indices; // Empty = all layers in the model
    std::filesystem::path cache_root;         // Empty = default_ane_cache_root()
    std::string os_version;
    std::string gpu_name;
    std::string quant_scheme = std::string(kAneQuantSchemeU8PerChannel);
};

struct AnePackResult {
    std::filesystem::path bundle_dir;
    std::filesystem::path manifest_path;
    std::string cache_key;
    std::uint32_t compiled_layer_count = 0;
    std::uint32_t skipped_layer_count = 0;
    std::uint32_t warmed_layer_count = 0;
    std::uint64_t total_bytes = 0;
    bool cache_hit = false;
};

// Builds (or reuses from the keyed disk cache) an ANE Prefill Bundle for a
// raw GGUF model. Zero Python, zero third-party deps, zero CoreML calls in
// this translation unit (compilation and optional offline E5RT warm-up are
// injected via `compile_fn` and `warmup_fn`).
AnePackResult pack_ane_prefill_bundle(const std::filesystem::path& gguf_path,
                                      const AnePackOptions& options,
                                      const AneCompileFn& compile_fn,
                                      const AneWarmupFn& warmup_fn = {});

struct AneBundleLoadResult {
    bool found = false;
    std::filesystem::path bundle_dir;
    AneBundleManifest manifest;
    std::string reason; // Human-readable reason when found == false
};

// Strictly looks up and validates a pre-compiled ANE Prefill Bundle from the
// keyed disk cache (`cache_root / cache_key / bundle_manifest.json`). Never
// triggers compilation. Checks schema version, cache key, quantization scheme,
// and that every `compiled: true` entry references an existing `.mlmodelc` path.
AneBundleLoadResult load_ane_bundle_manifest(
    const std::filesystem::path& cache_root,
    const std::string& cache_key,
    std::string_view expected_quant_scheme = kAneQuantSchemeU8PerChannel);

} // namespace m1infer::core
