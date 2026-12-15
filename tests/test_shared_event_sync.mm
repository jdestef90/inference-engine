#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#import <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/shared_event_sync.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#ifdef M1INFER_EMBEDDED_SHADER_HEADER
#include M1INFER_EMBEDDED_SHADER_HEADER
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace {

using namespace m1infer::metal;

struct Env {
    MetalDevice device;
    ShaderRuntime runtime;
    DenseKernels dense;
    Env() : device(), runtime(device.handle(), make_opts()), dense(device.handle(), runtime) {}
    static ShaderLibraryOptions make_opts() {
        ShaderLibraryOptions o;
        o.embedded_shaders = m1infer::metal::shaders::kEmbeddedShaders;
        o.embedded_fingerprint = m1infer::metal::shaders::kShaderFingerprint;
        o.no_shader_cache = true;
        return o;
    }
};

inline std::uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}
inline float f16_to_f32(std::uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

TEST_SUITE("SharedEventSync") {
    TEST_CASE("command buffer waits on MTLSharedEvent before writing output") {
        MetalDevice probe;
        Env env;
        SharedEventSync sync(probe.handle());
        const std::uint64_t value = sync.next_value();

        constexpr std::uint32_t kCount = 64;
        ZeroCopyBuffer a_buf(kCount * 2), b_buf(kCount * 2), out_buf(kCount * 2);
        auto* a = static_cast<std::uint16_t*>(a_buf.contents());
        auto* b = static_cast<std::uint16_t*>(b_buf.contents());
        auto* out = static_cast<std::uint16_t*>(out_buf.contents());
        for (std::uint32_t i = 0; i < kCount; ++i) {
            a[i] = f32_to_f16(1.5f);
            b[i] = f32_to_f16(2.0f);
            out[i] = f32_to_f16(-99.0f);
        }

        void* cmd = env.dense.new_command_buffer();
        sync.encode_wait(cmd, value);
        env.dense.encode_residual_add(cmd, a_buf.native_buffer(), 0, b_buf.native_buffer(), 0,
                                      out_buf.native_buffer(), 0, kCount, 1.0f, true);
        env.dense.commit_async(cmd);

        // The GPU cannot have run the kernel yet: the event is unsignaled.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        id<MTLCommandBuffer> mtl_cmd = (__bridge id<MTLCommandBuffer>)cmd;
        CHECK(mtl_cmd.status != MTLCommandBufferStatusCompleted);
        CHECK(f16_to_f32(out[0]) == doctest::Approx(-99.0));

        // Signal from another thread, as an I/O worker completion would.
        std::thread signaler([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            sync.signal(value);
        });
        env.dense.wait_completed(cmd);
        signaler.join();
        CHECK(sync.signalled_value() >= value);
        CHECK(f16_to_f32(out[0]) == doctest::Approx(3.5).epsilon(1e-3));
        CHECK(f16_to_f32(out[kCount - 1]) == doctest::Approx(3.5).epsilon(1e-3));
    }
}

TEST_SUITE("SharedEventSyncOrdering") {
    // Finding #2 regression shape: the MoE runners encode [waitForEvent:]
    // and commit while expert-streaming I/O is still in flight; the worker
    // signals the event only when its preads land. Under the old inverted
    // ordering (CPU batch.wait() -> signal -> encode_wait) the GPU sat idle
    // for the whole I/O. Here the wait must already be encoded+committed
    // before the simulated I/O completes: the command buffer must stay
    // incomplete (and the output untouched) until the delayed signal.
    TEST_CASE("GPU wait is encoded while I/O is in flight, then released by the signal") {
        MetalDevice probe;
        Env env;
        SharedEventSync sync(probe.handle());
        const std::uint64_t value = sync.next_value();

        constexpr std::uint32_t kCount = 64;
        ZeroCopyBuffer a_buf(kCount * 2), b_buf(kCount * 2), out_buf(kCount * 2);
        auto* a = static_cast<std::uint16_t*>(a_buf.contents());
        auto* b = static_cast<std::uint16_t*>(b_buf.contents());
        auto* out = static_cast<std::uint16_t*>(out_buf.contents());
        for (std::uint32_t i = 0; i < kCount; ++i) {
            a[i] = f32_to_f16(1.5f);
            b[i] = f32_to_f16(2.0f);
            out[i] = f32_to_f16(-99.0f);
        }

        // Simulated streamer worker: "I/O" takes 150 ms, then signals -- the
        // same completion side the ExpertStreamer callback now runs on.
        std::thread io_worker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            a[0] = f32_to_f16(10.0f); // data lands with the signal
            sync.signal(value);
        });

        void* cmd = env.dense.new_command_buffer();
        sync.encode_wait(cmd, value); // encoded while I/O is in flight
        env.dense.encode_residual_add(cmd, a_buf.native_buffer(), 0, b_buf.native_buffer(), 0,
                                      out_buf.native_buffer(), 0, kCount, 1.0f, true);
        env.dense.commit_async(cmd);

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        id<MTLCommandBuffer> mtl_cmd = (__bridge id<MTLCommandBuffer>)cmd;
        CHECK(mtl_cmd.status != MTLCommandBufferStatusCompleted);
        CHECK(f16_to_f32(out[0]) == doctest::Approx(-99.0));

        env.dense.wait_completed(cmd);
        io_worker.join();
        CHECK(f16_to_f32(out[0]) == doctest::Approx(12.0).epsilon(1e-3)); // 10 + 2: ran after landing
        CHECK(f16_to_f32(out[1]) == doctest::Approx(3.5).epsilon(1e-3));
    }
}

TEST_SUITE("RowSigmoidScale") {
    TEST_CASE("per-row sigmoid scales rows independently") {
        MetalDevice probe;
        Env env;
        // 2 rows x 4 cols; scales are logits 0 and ln(3) -> sigmoid 0.5, 0.75.
        ZeroCopyBuffer x_buf(8 * 2), s_buf(2 * 4), out_buf(8 * 2);
        auto* x = static_cast<std::uint16_t*>(x_buf.contents());
        auto* s = static_cast<float*>(s_buf.contents());
        auto* out = static_cast<std::uint16_t*>(out_buf.contents());
        for (int i = 0; i < 8; ++i) {
            x[i] = f32_to_f16(4.0f);
        }
        s[0] = 0.0f;
        s[1] = std::log(3.0f);
        void* cmd = env.dense.new_command_buffer();
        env.dense.encode_row_sigmoid_scale_mul(cmd, x_buf.native_buffer(), 0, s_buf.native_buffer(),
                                               0, out_buf.native_buffer(), 0, 2, 4, true);
        env.dense.commit_and_wait(cmd);
        for (int i = 0; i < 4; ++i) {
            CHECK(f16_to_f32(out[i]) == doctest::Approx(2.0).epsilon(1e-3));
        }
        for (int i = 4; i < 8; ++i) {
            CHECK(f16_to_f32(out[i]) == doctest::Approx(3.0).epsilon(1e-3));
        }
    }
}

} // namespace
