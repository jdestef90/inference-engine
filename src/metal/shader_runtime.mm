#include <m1infer/metal/shader_runtime.hpp>

#include <Metal/Metal.h>

#import <Foundation/Foundation.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace m1infer::metal {

namespace {

// macOS product version, e.g. "26.6.2" — part of the cache key so an OS
// update invalidates compiled archives.
NSString* macos_version_tag() {
    NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
    return [NSString stringWithFormat:@"%ld.%ld.%ld",
                                      (long)v.majorVersion,
                                      (long)v.minorVersion,
                                      (long)v.patchVersion];
}

// GPU identity, e.g. "Apple M1-hw:42" — part of the cache key so a GPU
// driver change invalidates compiled archives.
NSString* gpu_version_tag(id<MTLDevice> device) {
    const char* raw_name = device.name.UTF8String;
    NSString* name = [NSString stringWithUTF8String:raw_name ? raw_name : "gpu"];
    return [NSString stringWithFormat:@"%@-hw:%lu", name,
                                      (unsigned long)device.registryID];
}

std::string default_cache_dir() {
    const char* home = getenv("HOME");
    if (!home || !*home) {
        return "";
    }
    return std::string(home) + "/Library/Caches/m1infer/shaders";
}

std::string read_file_bytes(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open shader file: " + path);
    }
    return std::string(std::istreambuf_iterator<char>(file),
                       std::istreambuf_iterator<char>());
}

// Lists .metal files in a directory (non-recursive), sorted by full path.
std::vector<std::string> list_metal_files(const std::string& dir) {
    std::vector<std::string> out;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".metal") {
            out.push_back(entry.path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// SHA-256 over "<path>:<bytes>\n" per source, sorted by path — the same
// scheme cmake/ShaderEmbed.cmake uses for the build-time fingerprint, so
// --shader-dir caches invalidate whenever sources change.
} // namespace

// Implemented in sha256.cpp (external linkage, same namespace).
std::string sha256_hex(const std::string& data);

namespace {

// Fingerprint for a set of (basename, text) sources. Sorted by basename so
// the fingerprint is independent of directory iteration order.
std::string compute_source_fingerprint(
    const std::vector<std::pair<std::string, std::string>>& sources) {
    std::vector<std::pair<std::string, std::string>> sorted = sources;
    std::sort(sorted.begin(), sorted.end());
    std::string input;
    for (const auto& [name, text] : sorted) {
        input += name;
        input += ":";
        input += text;
        input += "\n";
    }
    return sha256_hex(input);
}

} // namespace

struct ShaderRuntime::Impl {
    id<MTLDevice> device = nil;
    ShaderLibraryOptions options;
    id<MTLLibrary> library = nil;
    std::string fingerprint;
    std::string cache_path;
    bool loaded_from_cache = false;
    bool rebuilt_after_mismatch = false;
};

ShaderRuntime::ShaderRuntime(void* device_handle, ShaderLibraryOptions options)
    : impl_(std::make_unique<Impl>()) {
    impl_->device = (__bridge id<MTLDevice>)device_handle;
    impl_->options = std::move(options);
    if (impl_->device == nil) {
        throw std::runtime_error("ShaderRuntime requires a non-nil MTLDevice");
    }
}

ShaderRuntime::~ShaderRuntime() = default;

void* ShaderRuntime::library() {
    if (impl_->library != nil) {
        return (__bridge void*)impl_->library;
    }

    @autoreleasepool {
        // --- Gather sources ---------------------------------------------------
        std::vector<std::pair<std::string, std::string>> sources;

        if (!impl_->options.shader_dir.empty()) {
            for (const auto& path : list_metal_files(impl_->options.shader_dir)) {
                sources.emplace_back(std::filesystem::path(path).filename().string(),
                                     read_file_bytes(path));
            }
            if (sources.empty()) {
                throw std::runtime_error("no .metal files in --shader-dir: " +
                                         impl_->options.shader_dir);
            }
            impl_->fingerprint = compute_source_fingerprint(sources);
        } else {
            if (impl_->options.embedded_shaders.empty()) {
                throw std::runtime_error(
                    "ShaderRuntime: no embedded shaders and no --shader-dir");
            }
            for (const auto& shader : impl_->options.embedded_shaders) {
                sources.emplace_back(
                    std::string(shader.path),
                    std::string(reinterpret_cast<const char*>(shader.source.data()),
                                shader.source.size()));
            }
            impl_->fingerprint = std::string(impl_->options.embedded_fingerprint);
        }

        // --- Cache key & path ---------------------------------------------------
        const bool use_cache = !impl_->options.no_shader_cache;
        std::string cache_dir = impl_->options.cache_dir.empty()
                                    ? default_cache_dir()
                                    : impl_->options.cache_dir;
        if (use_cache && !cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            NSString* key = [NSString stringWithFormat:@"%@-%@-%@",
                                                 [NSString stringWithUTF8String:impl_->fingerprint.c_str()],
                                                 macos_version_tag(),
                                                 gpu_version_tag(impl_->device)];
            impl_->cache_path = cache_dir + "/" + [key UTF8String] + ".m1bin";
        }

        // --- Compile ------------------------------------------------------------
        // One compilation unit containing every source, in sorted order.
        NSMutableString* combined = [NSMutableString stringWithCapacity:8192];
        for (const auto& [name, text] : sources) {
            [combined appendString:@"// begin "];
            [combined appendString:[NSString stringWithUTF8String:name.c_str()]];
            [combined appendString:@"\n"];
            [combined appendString:[NSString stringWithUTF8String:text.c_str()]];
            [combined appendString:@"\n// end "];
            [combined appendString:[NSString stringWithUTF8String:name.c_str()]];
            [combined appendString:@"\n"];
        }

        MTLCompileOptions* compile_options = [[MTLCompileOptions alloc] init];
        NSError* error = nil;
        id<MTLLibrary> lib =
            [impl_->device newLibraryWithSource:combined options:compile_options error:&error];
        if (lib == nil) {
            throw std::runtime_error(
                std::string("shader compilation failed: ") +
                (error ? [[error localizedDescription] UTF8String] : "unknown error"));
        }
        impl_->library = lib;

        // --- Cache management ------------------------------------------------------
        // MTLBinaryArchive caches compiled pipeline state keyed by function, so
        // the runtime needs function names to probe and populate the archive.
        // Candidates come from options.function_names; when empty we fall back
        // to the first source's basename (works for single-kernel shaders whose
        // file name matches the kernel). The first candidate that resolves to a
        // real function drives the cache-hit probe; all resolvable candidates
        // are stored when the archive is (re)built.
        if (use_cache && !impl_->cache_path.empty()) {
            std::vector<MTLComputePipelineDescriptor*> descriptors;
            std::vector<std::string> candidates = impl_->options.function_names;
            if (candidates.empty()) {
                candidates.emplace_back(sources[0].first);
            }
            for (const auto& candidate : candidates) {
                NSString* fn_name = [NSString stringWithUTF8String:candidate.c_str()];
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (fn == nil) {
                    continue;
                }
                MTLComputePipelineDescriptor* desc =
                    [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                descriptors.push_back(desc);
            }

            if (!descriptors.empty()) {
                // Try to load an existing archive from the cache path.
                MTLBinaryArchiveDescriptor* archive_desc =
                    [[MTLBinaryArchiveDescriptor alloc] init];
                archive_desc.url = [NSURL fileURLWithPath:
                                            [NSString stringWithUTF8String:impl_->cache_path.c_str()]];
                NSError* archive_error = nil;
                id<MTLBinaryArchive> archive =
                    [impl_->device newBinaryArchiveWithDescriptor:archive_desc error:&archive_error];

                bool cache_hit = false;
                if (archive != nil && archive_error == nil) {
                    // Probe: does the archive already contain the compiled
                    // function? MTLPipelineOptionFailOnBinaryArchiveMiss makes
                    // pipeline creation fail if the function isn't archived.
                    MTLComputePipelineDescriptor* probe_desc = descriptors[0];
                    probe_desc.binaryArchives = @[ archive ];
                    NSError* probe_error = nil;
                    id<MTLComputePipelineState> probe =
                        [impl_->device newComputePipelineStateWithDescriptor:probe_desc
                                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                  reflection:nil
                                                                       error:&probe_error];
                    cache_hit = (probe != nil && probe_error == nil);
                }

                if (cache_hit) {
                    impl_->loaded_from_cache = true;
                } else {
                    // Cache miss or stale archive: rebuild and repopulate.
                    if (archive != nil && archive_error == nil) {
                        impl_->rebuilt_after_mismatch = true;
                    }
                    MTLBinaryArchiveDescriptor* fresh_desc =
                        [[MTLBinaryArchiveDescriptor alloc] init];
                    fresh_desc.url = nil; // create (not load) an empty archive
                    NSError* fresh_error = nil;
                    id<MTLBinaryArchive> fresh_archive =
                        [impl_->device newBinaryArchiveWithDescriptor:fresh_desc error:&fresh_error];
                    if (fresh_archive != nil && fresh_error == nil) {
                        for (MTLComputePipelineDescriptor* desc : descriptors) {
                            NSError* add_error = nil;
                            [fresh_archive addComputePipelineFunctionsWithDescriptor:desc error:&add_error];
                        }
                        // Serialize atomically: temp file + rename.
                        NSString* final_path =
                            [NSString stringWithUTF8String:impl_->cache_path.c_str()];
                        NSString* tmp_path = [final_path
                            stringByAppendingFormat:@".tmp-%lu", (unsigned long)getpid()];
                        NSError* save_error = nil;
                        [fresh_archive serializeToURL:[NSURL fileURLWithPath:tmp_path]
                                                error:&save_error];
                        if (save_error == nil) {
                            if (rename([tmp_path UTF8String], impl_->cache_path.c_str()) != 0) {
                                unlink([tmp_path UTF8String]);
                            }
                        } else {
                            unlink([tmp_path UTF8String]);
                        }
                    }
                }
            }
        }
    }

    return (__bridge void*)impl_->library;
}

void* ShaderRuntime::function(std::string_view name) {
    if (impl_->library == nil) {
        library();
    }
    @autoreleasepool {
        NSString* fn_name = [NSString stringWithUTF8String:name.data()];
        return (__bridge void*)[impl_->library newFunctionWithName:fn_name];
    }
}

std::string ShaderRuntime::fingerprint() const {
    return impl_->fingerprint;
}

std::string ShaderRuntime::cache_path() const {
    return impl_->cache_path;
}

bool ShaderRuntime::loaded_from_cache() const {
    return impl_->loaded_from_cache;
}

bool ShaderRuntime::rebuilt_after_mismatch() const {
    return impl_->rebuilt_after_mismatch;
}

} // namespace m1infer::metal