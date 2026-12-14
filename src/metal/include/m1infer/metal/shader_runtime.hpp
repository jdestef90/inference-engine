#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::metal {

// One embedded .metal source: a lookup path (basename) and its NUL-terminated
// source bytes. Produced at build time by cmake/ShaderEmbed.cmake.
struct EmbeddedShader {
    std::string_view path;
    std::span<const std::byte> source;
};

struct ShaderLibraryOptions {
    // Embedded shader sources + build-time SHA-256 fingerprint (from the
    // generated shader header). Required unless shader_dir is set.
    std::span<const EmbeddedShader> embedded_shaders;
    std::string_view embedded_fingerprint;

    // Developer override: load .metal sources from this directory instead of
    // the embedded sources (--shader-dir). Empty = use embedded sources.
    std::string shader_dir;

    // Bypass the MTLBinaryArchive cache entirely (--no-shader-cache).
    bool no_shader_cache = false;

    // Cache directory override (defaults to ~/Library/Caches/m1infer/shaders).
    std::string cache_dir;

    // Function names to cache in the MTLBinaryArchive. MTLBinaryArchive
    // caches compiled pipeline state keyed by function; the runtime probes
    // and populates the archive using these names. If empty, the runtime
    // uses the first source's basename as a probe (works for single-kernel
    // shaders where the basename matches the kernel name).
    std::vector<std::string> function_names;
};

// Runtime Metal shader compilation with atomic MTLBinaryArchive caching
// (ADR-0005). Compiles embedded (or --shader-dir) .metal sources at runtime,
// caches compiled results in an MTLBinaryArchive keyed by the build-time
// shader SHA-256 fingerprint + macOS version + GPU version, writes cache
// files atomically, and rebuilds automatically on fingerprint mismatch.
class ShaderRuntime {
public:
    // `device` is an id<MTLDevice> (opaque handle).
    explicit ShaderRuntime(void* device, ShaderLibraryOptions options = {});
    ~ShaderRuntime();

    ShaderRuntime(const ShaderRuntime&) = delete;
    ShaderRuntime& operator=(const ShaderRuntime&) = delete;

    // Compiles (or loads from cache) all sources and returns the resulting
    // MTLLibrary as an opaque handle (id<MTLLibrary>).
    // Throws std::runtime_error on compilation failure.
    void* library();

    // Looks up a function by name in the compiled library.
    // Returns an opaque handle (id<MTLFunction>) or nullptr when missing.
    void* function(std::string_view name);

    // Builds or retrieves a cached compute pipeline state for `name`,
    // reusing the loaded MTLBinaryArchive when caching is enabled.
    // Returns an opaque handle (id<MTLComputePipelineState>).
    // Throws std::runtime_error if the function is missing or pipeline creation fails.
    void* compute_pipeline(std::string_view name);

    // The SHA-256 fingerprint identifying the current shader sources
    // (build-time fingerprint for embedded sources, computed over the
    // directory contents for --shader-dir).
    std::string fingerprint() const;

    // Path of the MTLBinaryArchive cache file used (or to be used).
    // Empty when caching is disabled.
    std::string cache_path() const;

    // True when the library was loaded from an existing cache file.
    bool loaded_from_cache() const;

    // True when a stale cache file was detected and the library was rebuilt.
    bool rebuilt_after_mismatch() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal