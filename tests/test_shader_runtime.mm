// ShaderRuntime end-to-end test (ticket #16, ADR-0005).
//
// Verifies the embedded-shader runtime: runtime compilation on the M1 GPU,
// end-to-end kernel execution, atomic MTLBinaryArchive cache write, reload
// from cache on a second run, rebuild on a stale cache, and the
// --shader-dir / --no-shader-cache overrides.
//
// The test is a .mm file so it can drive Metal directly (MTLDevice,
// MTLBuffer, command buffers) without going through the opaque-handle API.

#include <m1infer/metal/shader_runtime.hpp>

#include <Metal/Metal.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// The embedded shader header is injected by cmake/ShaderEmbed.cmake via
// M1INFER_EMBEDDED_SHADER_HEADER (a PUBLIC compile definition on
// m1infer::metal). Fall back to a direct include for standalone builds.
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#else
#include "m1infer_metal_shaders.hpp"
#endif

namespace {

// doctest's CHECK/REQUIRE try to stringify their operands, which fails for
// Objective-C object pointers under ARC. Wrapping the comparison in a bool
// keeps doctest from ever seeing the Obj-C pointer.
template <typename T>
bool is_nonnil(T ptr) {
    return ptr != nil;
}

template <typename T>
bool is_nil(T ptr) {
    return ptr == nil;
}

id<MTLDevice> make_device() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    CHECK(is_nonnil(device));
    return device;
}

// Writes `content` to `path`, creating parent directories.
void write_file(const std::filesystem::path& path, const std::string& content) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << content;
}

// A minimal .metal source with a single kernel, used for --shader-dir.
const char* kDirShader = R"metal(#include <metal_stdlib>
using namespace metal;
kernel void dir_kernel(device float* out [[buffer(0)]],
                       uint tid [[thread_position_in_grid]]) {
    out[tid] = 1.0f;
}
)metal";

} // namespace

TEST_SUITE("ShaderRuntime") {

    TEST_CASE("embedded shader compiles and executes end-to-end on the M1 GPU") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.function_names = {"smoke_scale_bias"};
            options.no_shader_cache = true; // isolate this case from the cache

            m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);

            // The library must compile.
            void* lib_handle = runtime.library();
            CHECK(lib_handle != nullptr);
            id<MTLLibrary> library = (__bridge id<MTLLibrary>)lib_handle;
            CHECK(is_nonnil(library));

            // The smoke kernel must be present.
            void* fn_handle = runtime.function("smoke_scale_bias");
            CHECK(fn_handle != nullptr);
            id<MTLFunction> fn = (__bridge id<MTLFunction>)fn_handle;

            // Build a compute pipeline and execute the kernel end-to-end.
            NSError* error = nil;
            id<MTLComputePipelineState> pso =
                [device newComputePipelineStateWithFunction:fn error:&error];
            CHECK(is_nonnil(pso));
            CHECK(is_nil(error));

            const uint32_t count = 64;
            std::vector<float> in_data(count, 2.0f);
            std::vector<float> out_data(count, 0.0f);
            const float scale = 3.0f;
            const float bias = 1.0f;

            id<MTLBuffer> in_buf =
                [device newBufferWithBytes:in_data.data()
                                    length:sizeof(float) * count
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> out_buf =
                [device newBufferWithBytes:out_data.data()
                                    length:sizeof(float) * count
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> scale_buf =
                [device newBufferWithBytes:&scale
                                    length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> bias_buf =
                [device newBufferWithBytes:&bias
                                    length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
            id<MTLBuffer> count_buf =
                [device newBufferWithBytes:&count
                                    length:sizeof(uint32_t)
                                                       options:MTLResourceStorageModeShared];
            CHECK(is_nonnil(in_buf));
            CHECK(is_nonnil(out_buf));

            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:in_buf offset:0 atIndex:0];
            [enc setBuffer:out_buf offset:0 atIndex:1];
            [enc setBuffer:scale_buf offset:0 atIndex:2];
            [enc setBuffer:bias_buf offset:0 atIndex:3];
            [enc setBuffer:count_buf offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            // out[i] = in[i] * scale + bias = 2 * 3 + 1 = 7 for all i.
            const float* out_ptr = static_cast<const float*>(out_buf.contents);
            for (uint32_t i = 0; i < count; ++i) {
                CAPTURE(i);
                CHECK(out_ptr[i] == doctest::Approx(7.0f));
            }
        }
    }

    TEST_CASE("cache file is written atomically and reloaded on a second run") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            const auto cache_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_hit";
            std::filesystem::remove_all(cache_dir);

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.function_names = {"smoke_scale_bias"};
            options.cache_dir = cache_dir.string();

            // --- First run: cold cache, must compile and write the cache file.
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK_FALSE(runtime.loaded_from_cache());
                CHECK_FALSE(runtime.rebuilt_after_mismatch());

                const std::string path = runtime.cache_path();
                CHECK_FALSE(path.empty());
                CHECK(std::filesystem::exists(path));
                // Atomic write: no leftover .tmp-* files.
                for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
                    CAPTURE(entry.path().string());
                    CHECK(entry.path().filename().string().find(".tmp-") == std::string::npos);
                }
            }

            // --- Second run: warm cache, must load from cache and execute via cached pipeline.
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK(runtime.loaded_from_cache());
                CHECK_FALSE(runtime.rebuilt_after_mismatch());

                void* pso_handle = runtime.compute_pipeline("smoke_scale_bias");
                CHECK(pso_handle != nullptr);
                id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_handle;

                const uint32_t count = 16;
                std::vector<float> in_data(count, 2.0f);
                std::vector<float> out_data(count, 0.0f);
                const float scale = 3.0f;
                const float bias = 1.0f;
                id<MTLBuffer> in_buf = [device newBufferWithBytes:in_data.data() length:sizeof(float) * count options:MTLResourceStorageModeShared];
                id<MTLBuffer> out_buf = [device newBufferWithBytes:out_data.data() length:sizeof(float) * count options:MTLResourceStorageModeShared];
                id<MTLBuffer> scale_buf = [device newBufferWithBytes:&scale length:sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bias_buf = [device newBufferWithBytes:&bias length:sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> count_buf = [device newBufferWithBytes:&count length:sizeof(uint32_t) options:MTLResourceStorageModeShared];

                id<MTLCommandQueue> queue = [device newCommandQueue];
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:in_buf offset:0 atIndex:0];
                [enc setBuffer:out_buf offset:0 atIndex:1];
                [enc setBuffer:scale_buf offset:0 atIndex:2];
                [enc setBuffer:bias_buf offset:0 atIndex:3];
                [enc setBuffer:count_buf offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];

                const float* out_ptr = static_cast<const float*>(out_buf.contents);
                for (uint32_t i = 0; i < count; ++i) {
                    CHECK(out_ptr[i] == doctest::Approx(7.0f));
                }
            }

            std::filesystem::remove_all(cache_dir);
        }
    }

    TEST_CASE("stale cache is detected, rebuilt, and rewritten") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            const auto cache_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_stale";
            std::filesystem::remove_all(cache_dir);

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.function_names = {"smoke_scale_bias"};
            options.cache_dir = cache_dir.string();

            // --- Populate the cache.
            std::string cache_path;
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK_FALSE(runtime.loaded_from_cache());
                cache_path = runtime.cache_path();
                CHECK(std::filesystem::exists(cache_path));
            }

            // --- Warm cache: hit.
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK(runtime.loaded_from_cache());
                CHECK_FALSE(runtime.rebuilt_after_mismatch());
            }

            // --- Corrupt the cache file so the archive no longer contains the
            //     function (simulates a stale/mismatched archive). The runtime
            //     must detect the miss, rebuild, and rewrite the cache file.
            {
                std::ofstream trunc(cache_path, std::ios::binary | std::ios::trunc);
                trunc << "not-a-valid-archive";
            }

            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK_FALSE(runtime.loaded_from_cache());
                CHECK(runtime.rebuilt_after_mismatch());
                // The cache file was rewritten (still exists, now valid).
                CHECK(std::filesystem::exists(cache_path));
            }

            // --- After the rewrite, the cache is valid again (hit).
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK(runtime.loaded_from_cache());
            }

            std::filesystem::remove_all(cache_dir);
        }
    }

    TEST_CASE("--shader-dir loads sources from a directory") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            const auto shader_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_dir";
            const auto cache_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_dir_cache";
            std::filesystem::remove_all(shader_dir);
            std::filesystem::remove_all(cache_dir);

            write_file(shader_dir / "dir_kernel.metal", kDirShader);

            m1infer::metal::ShaderLibraryOptions options;
            options.shader_dir = shader_dir.string();
            options.function_names = {"dir_kernel"};
            options.cache_dir = cache_dir.string();

            m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
            CHECK(runtime.library() != nullptr);

            // The directory kernel must be present (and the embedded one
            // absent, since --shader-dir replaces the embedded sources).
            CHECK(runtime.function("dir_kernel") != nullptr);
            CHECK(runtime.function("smoke_scale_bias") == nullptr);

            // Fingerprint is computed over the directory contents, not the
            // embedded fingerprint.
            CHECK_FALSE(runtime.fingerprint().empty());
            CHECK(runtime.fingerprint() !=
                  std::string(m1infer::metal::shaders::kShaderFingerprint));

            std::filesystem::remove_all(shader_dir);
            std::filesystem::remove_all(cache_dir);
        }
    }

    TEST_CASE("--no-shader-cache bypasses the cache entirely") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            const auto cache_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_nocache";
            std::filesystem::remove_all(cache_dir);

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.function_names = {"smoke_scale_bias"};
            options.cache_dir = cache_dir.string();
            options.no_shader_cache = true;

            m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
            CHECK(runtime.library() != nullptr);

            // No cache path and no cache file written.
            CHECK(runtime.cache_path().empty());
            CHECK_FALSE(runtime.loaded_from_cache());
            CHECK_FALSE(std::filesystem::exists(cache_dir));

            std::filesystem::remove_all(cache_dir);
        }
    }

    TEST_CASE("fingerprint mismatch triggers automatic cache rebuild") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            const auto shader_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_fp_src";
            const auto cache_dir =
                std::filesystem::temp_directory_path() / "m1infer_shader_test_fp_cache";
            std::filesystem::remove_all(shader_dir);
            std::filesystem::remove_all(cache_dir);

            write_file(shader_dir / "dir_kernel.metal", kDirShader);

            m1infer::metal::ShaderLibraryOptions options;
            options.shader_dir = shader_dir.string();
            options.function_names = {"dir_kernel"};
            options.cache_dir = cache_dir.string();

            std::string path_v1;
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK_FALSE(runtime.loaded_from_cache());
                CHECK_FALSE(runtime.rebuilt_after_mismatch());
                path_v1 = runtime.cache_path();
                CHECK(std::filesystem::exists(path_v1));
            }

            // Modify shader source so its SHA-256 fingerprint changes.
            const char* kDirShaderV2 = R"metal(#include <metal_stdlib>
using namespace metal;
kernel void dir_kernel(device float* out [[buffer(0)]],
                       uint tid [[thread_position_in_grid]]) {
    out[tid] = 2.0f;
}
)metal";
            write_file(shader_dir / "dir_kernel.metal", kDirShaderV2);

            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK_FALSE(runtime.loaded_from_cache());
                CHECK(runtime.rebuilt_after_mismatch());
                CHECK(runtime.cache_path() != path_v1);
                CHECK(std::filesystem::exists(runtime.cache_path()));
                CHECK_FALSE(std::filesystem::exists(path_v1));
            }

            // Next run with v2 must hit the rebuilt cache cleanly.
            {
                m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
                CHECK(runtime.library() != nullptr);
                CHECK(runtime.loaded_from_cache());
                CHECK_FALSE(runtime.rebuilt_after_mismatch());
            }

            std::filesystem::remove_all(shader_dir);
            std::filesystem::remove_all(cache_dir);
        }
    }

    TEST_CASE("compile counters track library and PSO cache hits") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.no_shader_cache = true;

            m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
            CHECK(runtime.library_compile_count() == 0);
            CHECK(runtime.pipeline_compile_count() == 0);

            void* lib1 = runtime.library();
            void* lib2 = runtime.library();
            CHECK(lib1 != nullptr);
            CHECK(lib1 == lib2);
            CHECK(runtime.library_compile_count() == 1);

            void* pso1 = runtime.compute_pipeline("smoke_scale_bias");
            void* pso2 = runtime.compute_pipeline("smoke_scale_bias");
            CHECK(pso1 != nullptr);
            CHECK(pso1 == pso2);
            CHECK(runtime.pipeline_compile_count() == 1);
        }
    }

    TEST_CASE("half-MMA 64x32x32 GEMM uses at most 6 KiB static threadgroup memory") {
        @autoreleasepool {
            id<MTLDevice> device = make_device();

            m1infer::metal::ShaderLibraryOptions options;
            options.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
            options.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
            options.no_shader_cache = true;

            m1infer::metal::ShaderRuntime runtime((__bridge void*)device, options);
            const m1infer::metal::FunctionConstant constants[] = {
                {0u, 0u},
                {1u, 0u},
                {2u, 0xFFFFFFFFu},
            };
            const char* kHalfMmaKernels[] = {
                "gemm_f32_half_mma",
                "gemm_f16_half_mma",
                "gemm_q5_0_half_mma",
                "gemm_q8_0_half_mma",
                "gemm_q4_k_half_mma",
                "gemm_q5_k_half_mma",
                "gemm_q6_k_half_mma",
                "gemm_iq4_xs_half_mma",
                "gemm_iq4_nl_half_mma",
                "gemm_iq3_s_half_mma",
            };
            for (const char* name : kHalfMmaKernels) {
                void* pso_handle = runtime.compute_pipeline(name, constants);
                REQUIRE(pso_handle != nullptr);
                id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pso_handle;
                const NSUInteger smem_bytes = pso.staticThreadgroupMemoryLength;
                INFO(name << " staticThreadgroupMemoryLength = " << smem_bytes);
                CHECK(smem_bytes <= 6144u);
            }
        }
    }
}