// Dispatch-latency microbenchmark (ticket #121, spec #107 workstream C).
//
// Measures the per-dispatch floor of the M1 GPU with an empty kernel: how
// latency grows with kernels per command buffer, encoders per command buffer
// and threadgroups per dispatch. Latency is reported from the command
// buffer's own GPU timestamps (GPUEndTime - GPUStartTime) plus the CPU
// commit/wait round trip, because the observed ~1.5-2 ms per wait includes
// both.
//
// Latency is host-state dependent (load average, thermal, concurrent builds),
// so the sweep is tagged [perf], prints a table, and never gates. The host load
// average at the start is printed; a loaded host makes the numbers
// PROVISIONAL.
//
// The dispatch-counter case is a real unit test: it proves that a token scope
// attributes one wait and one encoder to exactly one decode token.

#include <m1infer/core/stage_profiler.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/metal/shader_runtime.hpp>

#include <Metal/Metal.h>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using m1infer::core::DispatchCounters;
using m1infer::core::DispatchRates;
using m1infer::core::DispatchScope;
using m1infer::core::dispatch_rates;
using m1infer::metal::DenseKernels;
using m1infer::metal::MetalDevice;
using m1infer::metal::ShaderLibraryOptions;
using m1infer::metal::ShaderRuntime;

ShaderLibraryOptions make_shader_options() {
    ShaderLibraryOptions opts;
#ifdef M1INFER_EMBEDDED_SHADER_HEADER
    opts.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
    opts.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
#endif
    opts.no_shader_cache = true;
    return opts;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Sample {
    double gpu_ms = 0.0; // command buffer GPU execution time
    double cpu_ms = 0.0; // commit -> waitUntilCompleted wall time
};

// One command buffer with `kernels` empty dispatches split across `encoders`
// compute encoders, each dispatch launching `threadgroups` threadgroups of one
// 32-thread simdgroup.
class DispatchBench {
public:
    DispatchBench()
        : device_(MTLCreateSystemDefaultDevice())
        , queue_([device_ newCommandQueue]) {
        const ShaderLibraryOptions opts = make_shader_options();
        ShaderRuntime runtime((__bridge void*)device_, opts);
        void* fn = runtime.function("empty_dispatch");
        NSError* error = nil;
        if (fn != nullptr) {
            pso_ = [device_ newComputePipelineStateWithFunction:(__bridge id<MTLFunction>)fn
                                                         error:&error];
        }
    }

    bool valid() const { return device_ != nil && queue_ != nil && pso_ != nil; }

    Sample run_once(std::uint32_t kernels, std::uint32_t encoders,
                    std::uint32_t threadgroups) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            if (kernels > 0) {
                encoders = std::max(1u, std::min(encoders, kernels));
                std::uint32_t encoded = 0;
                for (std::uint32_t e = 0; e < encoders; ++e) {
                    const std::uint32_t left_encoders = encoders - e;
                    const std::uint32_t left_kernels = kernels - encoded;
                    const std::uint32_t take =
                        (left_kernels + left_encoders - 1) / left_encoders;
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pso_];
                    for (std::uint32_t k = 0; k < take; ++k) {
                        [enc dispatchThreadgroups:MTLSizeMake(threadgroups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    encoded += take;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            [cmd commit];
            [cmd waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();

            Sample s;
            if (cmd.GPUStartTime > 0.0 && cmd.GPUEndTime >= cmd.GPUStartTime) {
                s.gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
            }
            s.cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return s;
        }
    }

    // Median of `trials` runs after discarding `warmup` runs.
    Sample measure(std::uint32_t kernels, std::uint32_t encoders,
                   std::uint32_t threadgroups, int trials = 7, int warmup = 3) {
        for (int i = 0; i < warmup; ++i) {
            (void)run_once(kernels, encoders, threadgroups);
        }
        std::vector<double> gpu;
        std::vector<double> cpu;
        for (int i = 0; i < trials; ++i) {
            const Sample s = run_once(kernels, encoders, threadgroups);
            gpu.push_back(s.gpu_ms);
            cpu.push_back(s.cpu_ms);
        }
        return Sample{median_of(gpu), median_of(cpu)};
    }

    // Same total kernels, but one command buffer per kernel: the un-amortized
    // baseline the batched rows are compared against.
    Sample measure_split(std::uint32_t kernels, std::uint32_t threadgroups,
                         int trials = 5, int warmup = 1) {
        auto total = [&]() {
            Sample sum;
            for (std::uint32_t i = 0; i < kernels; ++i) {
                const Sample s = run_once(1, 1, threadgroups);
                sum.gpu_ms += s.gpu_ms;
                sum.cpu_ms += s.cpu_ms;
            }
            return sum;
        };
        for (int i = 0; i < warmup; ++i) {
            (void)total();
        }
        std::vector<double> gpu;
        std::vector<double> cpu;
        for (int i = 0; i < trials; ++i) {
            const Sample s = total();
            gpu.push_back(s.gpu_ms);
            cpu.push_back(s.cpu_ms);
        }
        return Sample{median_of(gpu), median_of(cpu)};
    }

private:
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_ = nil;
};

void print_host_load() {
    double load[3] = {0.0, 0.0, 0.0};
    const int n = getloadavg(load, 3);
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    const bool loaded = n > 0 && cores > 0 && load[0] > 0.25 * static_cast<double>(cores);
    std::printf("[DISPATCH] host load average %.2f %.2f %.2f on %ld cores -> %s\n",
                n > 0 ? load[0] : 0.0, n > 1 ? load[1] : 0.0, n > 2 ? load[2] : 0.0,
                cores, loaded ? "PROVISIONAL (host loaded)" : "quiet");
}

void print_header() {
    std::printf("[DISPATCH] %-22s %8s %8s %8s %11s %11s %11s %11s\n",
                "config", "kernels", "encoders", "tgroups",
                "gpu_ms", "gpu_us/kern", "cpu_ms", "cpu_us/kern");
}

void print_row(const char* label, std::uint32_t kernels, std::uint32_t encoders,
               std::uint32_t threadgroups, const Sample& s) {
    const double gpu_per_kernel = kernels > 0 ? s.gpu_ms * 1e3 / kernels : 0.0;
    const double cpu_per_kernel = kernels > 0 ? s.cpu_ms * 1e3 / kernels : 0.0;
    std::printf("[DISPATCH] %-22s %8u %8u %8u %11.4f %11.2f %11.4f %11.2f\n",
                label, kernels, encoders, threadgroups, s.gpu_ms, gpu_per_kernel,
                s.cpu_ms, cpu_per_kernel);
}

} // namespace

TEST_SUITE("DispatchLatency") {
    TEST_CASE("dispatch counters attribute a token's waits and encoders") {
        @autoreleasepool {
            MetalDevice device;
            ShaderRuntime runtime(device.handle(), make_shader_options());
            DenseKernels kernels(device.handle(), runtime);

            m1infer::metal::set_dispatch_counting(true);
            m1infer::metal::reset_dispatch_counts();

            DispatchCounters counters;
            {
                DispatchScope scope(counters);
                void* cmd = kernels.new_command_buffer();
                void* enc = kernels.begin_compute_encoder(cmd);
                kernels.end_compute_encoder(enc);
                kernels.commit_and_wait(cmd);
            }

            CHECK(counters.tokens == 1);
            CHECK(counters.encoders == 1);
            CHECK(counters.waits == 1);

            const DispatchRates rates = dispatch_rates(counters);
            CHECK(rates.has_tokens);
            CHECK(rates.waits_per_token == doctest::Approx(1.0));
            CHECK(rates.encoders_per_token == doctest::Approx(1.0));

            // No tokens recorded -> no per-token rate to report.
            const DispatchRates none = dispatch_rates(DispatchCounters{});
            CHECK_FALSE(none.has_tokens);
            CHECK(none.waits_per_token == 0.0);
            CHECK(none.encoders_per_token == 0.0);

            m1infer::metal::set_dispatch_counting(false);
            m1infer::metal::reset_dispatch_counts();
        }
    }

    TEST_CASE("empty-kernel dispatch latency table [perf]") {
        @autoreleasepool {
            DispatchBench bench;
            REQUIRE(bench.valid());
            print_host_load();
            print_header();

            // Empty command buffer: the commit/wait floor with no GPU work.
            const Sample empty = bench.measure(0, 0, 0);
            std::printf("[DISPATCH] %-22s %8u %8u %8u %11s %11s %11.4f %11s\n",
                        "empty command buffer", 0u, 0u, 0u, "n/a", "n/a",
                        empty.cpu_ms, "n/a");

            // Kernels per command buffer (one encoder, one threadgroup).
            for (const std::uint32_t kernels : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 82u, 128u}) {
                print_row("kernels/CB", kernels, 1, 1, bench.measure(kernels, 1, 1));
            }

            // Encoders per command buffer (82 kernels, one threadgroup).
            for (const std::uint32_t encoders : {1u, 2u, 4u, 8u, 16u, 41u, 82u}) {
                print_row("encoders/CB", 82, encoders, 1, bench.measure(82, encoders, 1));
            }

            // Threadgroups per dispatch (8 kernels, one encoder).
            for (const std::uint32_t tg : {1u, 16u, 64u, 256u, 1024u, 4096u}) {
                print_row("threadgroups", 8, 1, tg, bench.measure(8, 1, tg));
            }

            // Un-amortized baseline: one command buffer per kernel.
            print_row("82 CBs x 1 kernel", 82, 1, 1,
                      bench.measure_split(82, 1));
        }
    }
}
