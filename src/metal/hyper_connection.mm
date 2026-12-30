#import <Metal/Metal.h>

#include <m1infer/metal/dispatch_counters.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include "scoped_encoder.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace m1infer::metal {

namespace {

struct alignas(16) HcParams {
    std::uint32_t n_streams;
    std::uint32_t d_model;
    std::uint32_t low_rank;
    float norm_eps;
};

struct alignas(16) HcBatchParams {
    std::uint32_t n_streams;
    std::uint32_t d_model;
    std::uint32_t low_rank;
    float norm_eps;
    std::uint32_t n_tokens;
    std::uint32_t _pad0;
    std::uint32_t _pad1;
    std::uint32_t _pad2;
};

struct alignas(16) HcGemmParams {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
    std::uint32_t flags; // bit 0: a_is_f16, bit 1: c_is_f16
};

struct HcGemmPsoKey {
    bool q8_0;
    std::uint32_t K;
    std::uint32_t N;
    std::uint32_t bm;
    bool operator==(const HcGemmPsoKey& o) const = default;
};

struct HcGemmPsoKeyHash {
    std::size_t operator()(const HcGemmPsoKey& k) const {
        std::size_t h = std::hash<bool>{}(k.q8_0);
        h ^= std::hash<std::uint32_t>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::uint32_t>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<std::uint32_t>{}(k.bm) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

std::uint32_t ceil_div_u32(std::uint32_t a, std::uint32_t b) {
    return (a + b - 1u) / b;
}

std::size_t align_up(std::size_t v, std::size_t align) {
    return (v + align - 1) & ~(align - 1);
}

void validate(const HyperConnectionConfig& cfg, const HyperConnectionWeights& weights) {
    if (cfg.n_streams == 0) {
        throw std::invalid_argument("HyperConnection: n_streams must be > 0");
    }
    if (cfg.d_model == 0) {
        throw std::invalid_argument("HyperConnection: d_model must be > 0");
    }
    if (cfg.low_rank == 0) {
        throw std::invalid_argument("HyperConnection: low_rank must be > 0");
    }
    if (weights.norm_weight == nullptr || weights.down_inject_weight == nullptr ||
        weights.up_weight == nullptr) {
        throw std::invalid_argument("HyperConnection: weight buffers cannot be null");
    }
    if ((cfg.n_streams * cfg.d_model) % 32u != 0u) {
        throw std::invalid_argument(
            "HyperConnection: n_streams * d_model must be a multiple of 32");
    }
    if (weights.weight_type == HyperConnectionWeightType::Q8_0 &&
        ((cfg.n_streams * cfg.d_model) % (32u * 32u) != 0u || cfg.low_rank % 32u != 0u)) {
        throw std::invalid_argument(
            "HyperConnection: Q8_0 weights need stream_elems a multiple of 1024 and "
            "low_rank a multiple of 32");
    }
}

HcParams make_params(const HyperConnectionConfig& cfg) {
    return HcParams{cfg.n_streams, cfg.d_model, cfg.low_rank, cfg.norm_eps};
}

} // namespace

struct HyperConnection::Impl {
    id<MTLDevice> device = nil;
    ShaderRuntime* runtime = nullptr;
    id<MTLComputePipelineState> norm_streams = nil;
    id<MTLComputePipelineState> down = nil;
    id<MTLComputePipelineState> down_q8_0 = nil;
    id<MTLComputePipelineState> silu_scale = nil;
    id<MTLComputePipelineState> up = nil;
    id<MTLComputePipelineState> up_q8_0 = nil;
    id<MTLComputePipelineState> mix = nil;
    id<MTLComputePipelineState> update = nil;
    id<MTLComputePipelineState> up_mix = nil;
    id<MTLComputePipelineState> up_mix_q8_0 = nil;
    id<MTLComputePipelineState> update_fused = nil;
    id<MTLComputePipelineState> update_fused_q8_0 = nil;
    id<MTLComputePipelineState> norm_streams_batch = nil;
    id<MTLComputePipelineState> silu_scale_batch = nil;
    id<MTLComputePipelineState> mix_batch = nil;
    id<MTLComputePipelineState> update_batch = nil;
    id<MTLComputePipelineState> gemv_batch_q8_0 = nil;
    id<MTLComputePipelineState> gemv_batch_q8_0_m1 = nil;
    id<MTLComputePipelineState> gemv_batch_q8_0_m4 = nil;
    id<MTLComputePipelineState> gemv_batch_q8_0_m5 = nil;
    id<MTLComputePipelineState> gemv_batch_q8_0_m6 = nil;
    id<MTLComputePipelineState> gemv_batch_f32 = nil;
    id<MTLComputePipelineState> up_batch_q8_0 = nil;
    std::unordered_map<HcGemmPsoKey, id<MTLComputePipelineState>, HcGemmPsoKeyHash> gemm_pso;

    // Limits shared with the fused kernels in shaders/hyper_connection.metal.
    static constexpr std::uint32_t kFusedThreads = 1024;
    static constexpr std::uint32_t kMaxFusedStreams = 4;
    static constexpr std::uint32_t kMaxFusedLowRank = 2048;
    // Token tile size for batched prefill HC: matches GEMM_BM=128 while keeping
    // scratch bounded at ~8.2 MiB for Qwen4-35B geometry regardless of chunk size.
    static constexpr std::uint32_t kMaxBatchTile = HyperConnection::kMaxBatchTile;

    // xn [T * n_streams * d_model] F32, gate [T * n_streams * d_model] F32,
    // lo_inject [T * (low_rank + n_streams)] F32, lo_packed [T * low_rank] F32.
    ZeroCopyBuffer scratch{16};
    std::size_t scratch_bytes = 16;
    std::size_t ledger_reserved_bytes = 0;
    std::function<void(std::size_t)> on_reserve;
    std::function<void(std::size_t)> on_release;
    std::size_t gate_offset = 0;
    std::size_t lo_offset = 0;
    std::size_t lo_packed_offset = 0;

    ~Impl() {
        release_ledger_bytes();
    }

    void release_ledger_bytes() noexcept {
        if (ledger_reserved_bytes > 0 && on_release) {
            try {
                on_release(ledger_reserved_bytes);
            } catch (...) {
            }
        }
        ledger_reserved_bytes = 0;
    }

    // Set by mix()/mix_fused()/single-tile mix_batch(), consumed by
    // update_from_mix(): the normalized input and lo_inject are still in
    // `scratch` and the residual streams have not been touched since, so
    // update() can skip its norm + down dispatches.
    bool mix_pending = false;
    HyperConnectionConfig pending_cfg{};
    HyperConnectionWeights pending_weights{};
    const void* pending_streams = nullptr;
    std::size_t pending_streams_offset = 0;
    std::uint32_t pending_n_tokens = 0;

    void ensure_scratch(std::uint32_t n_streams, std::uint32_t d_model,
                        std::uint32_t low_rank, std::uint32_t n_tokens = 1) {
        const std::size_t t = std::max<std::uint32_t>(1u, n_tokens);
        const std::size_t xn_bytes = t * static_cast<std::size_t>(n_streams) * d_model * sizeof(float);
        const std::size_t gate_off = align_up(xn_bytes, 16);
        const std::size_t lo_off = align_up(gate_off + xn_bytes, 16);
        const std::size_t lo_packed_off =
            align_up(lo_off + t * (static_cast<std::size_t>(low_rank) + n_streams) * sizeof(float), 16);
        const std::size_t needed =
            lo_packed_off + t * static_cast<std::size_t>(low_rank) * sizeof(float);
        if (needed > scratch_bytes) {
            if (on_reserve) {
                on_reserve(needed);
            }
            ZeroCopyBuffer next;
            try {
                next = ZeroCopyBuffer(needed);
            } catch (...) {
                if (on_reserve && on_release) {
                    on_release(needed);
                }
                throw;
            }
            const std::size_t old_reserved = ledger_reserved_bytes;
            scratch = std::move(next);
            scratch_bytes = scratch.size();
            ledger_reserved_bytes = on_reserve ? needed : 0;
            if (old_reserved > 0 && on_release) {
                on_release(old_reserved);
            }
        }
        gate_offset = gate_off;
        lo_offset = lo_off;
        lo_packed_offset = lo_packed_off;
    }

    id<MTLComputePipelineState> get_gemm_pso(bool q8_0, std::uint32_t K,
                                             std::uint32_t N, std::uint32_t bm) {
        const HcGemmPsoKey key{q8_0, K, N, bm};
        auto it = gemm_pso.find(key);
        if (it != gemm_pso.end()) {
            return it->second;
        }
        const FunctionConstant constants[] = {{0u, K}, {1u, N}, {2u, 0u}, {3u, bm}};
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)
            runtime->compute_pipeline(q8_0 ? "gemm_q8_0" : "gemm_f32", constants);
        gemm_pso.emplace(key, pso);
        return pso;
    }

    void encode_gemm_f32_io(void* cmd, bool q8_0, const void* w_buf, std::size_t w_offset,
                            const void* a_buf, std::size_t a_offset,
                            void* c_buf, std::size_t c_offset,
                            std::uint32_t M, std::uint32_t N, std::uint32_t K) {
        if (M <= 8u) {
            // Small-M speculative verify (M = 2..8): use the coalesced small-M
            // batch GEMV instead of 64x64 tiled GEMM (8x faster on M1).
            id<MTLComputePipelineState> pso = nil;
            if (q8_0) {
                pso = (M == 1u) ? gemv_batch_q8_0_m1
                    : (M <= 4u) ? gemv_batch_q8_0_m4
                    : (M == 5u) ? gemv_batch_q8_0_m5
                    : (M == 6u) ? gemv_batch_q8_0_m6
                                : gemv_batch_q8_0;
            } else {
                pso = gemv_batch_f32;
            }
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:pso];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w_buf) offset:w_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(a_buf) offset:a_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)c_buf offset:c_offset atIndex:2];
            const HcGemmParams params{M, N, K, /*flags=*/0u};
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const std::uint32_t rows_per_tg = q8_0 ? 16u : 4u;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(N, rows_per_tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const std::uint32_t bm = (M <= 64u) ? 64u : 128u;
        id<MTLComputePipelineState> pso = get_gemm_pso(q8_0, K, N, bm);
        detail::ScopedComputeEncoder se(cmd);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:pso];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(w_buf) offset:w_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(a_buf) offset:a_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_buf offset:c_offset atIndex:2];
        const HcGemmParams params{M, N, K, /*flags=*/0u};
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        count_dispatch();
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u32(N, 64u), ceil_div_u32(M, bm), 1)
            threadsPerThreadgroup:MTLSizeMake(4u * bm, 1, 1)];
    }

    // The fused kernels only cover the geometry the shaders were written for
    // (1024-thread threadgroups, four streams, low_rank within the staged
    // array); anything else keeps the multi-dispatch path.
    bool can_fuse(const HyperConnectionConfig& cfg,
                  const id<MTLComputePipelineState>& pipeline) const {
        return pipeline != nil && cfg.n_streams <= kMaxFusedStreams &&
               cfg.low_rank <= kMaxFusedLowRank &&
               pipeline.maxTotalThreadsPerThreadgroup >= kFusedThreads;
    }

    void encode_mix(void* cmd, const HyperConnectionConfig& cfg,
                    const HyperConnectionWeights& weights, const void* streams_f16,
                    void* sublayer_input_f16, std::size_t streams_offset,
                    std::size_t sublayer_input_offset, bool fused) {
        const HcParams params = make_params(cfg);
        const NSUInteger stream_elems = cfg.stream_elems();
        const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;

        // 1. xn = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:norm_streams];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(streams_f16) offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 2. lo_inject = down * xn
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? down_q8_0 : down];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 32;
            const NSUInteger rows = cfg.low_rank + cfg.n_streams;
            // Each row is walked by one SIMD group (32 lanes).
            const NSUInteger threads = rows * 32u;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((threads + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 3. The mix tail: silu -> up -> mix, either fused into one wide
        //    kernel or as the three standalone dispatches.
        if (fused && can_fuse(cfg, q8 ? up_mix_q8_0 : up_mix)) {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:(q8 ? up_mix_q8_0 : up_mix)];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:weights.up_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:sublayer_input_offset atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            // One threadgroup per 256 channels, 1024 threads each.
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.d_model + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kFusedThreads, 1, 1)];
            return;
        }

        // 3a. lo = silu(lo_inject / n_streams)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:silu_scale];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBytes:&params length:sizeof(params) atIndex:1];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.low_rank + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 3b. gate = up * lo
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? up_q8_0 : up];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:weights.up_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:gate_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 3c. mixed = mean_s xn * sigmoid(gate)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:mix];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:gate_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:sublayer_input_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((cfg.d_model + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }

    void encode_update(void* cmd, const HyperConnectionConfig& cfg,
                       const HyperConnectionWeights& weights, void* streams_f16,
                       const void* sublayer_out_f16, std::size_t streams_offset,
                       std::size_t sublayer_out_offset, bool fused) {
        const HcParams params = make_params(cfg);
        const NSUInteger stream_elems = cfg.stream_elems();
        const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;

        if (fused && can_fuse(cfg, q8 ? update_fused_q8_0 : update_fused)) {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:(q8 ? update_fused_q8_0 : update_fused)];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:5];
            [enc setBytes:&params length:sizeof(params) atIndex:6];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kFusedThreads, 1, 1)];
            return;
        }

        // 1. xn = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:norm_streams];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(cfg.n_streams, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 2. lo_inject = down * xn (only the inject rows are consumed here)
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:q8 ? down_q8_0 : down];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.down_inject_weight) offset:weights.down_inject_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 32;
            const NSUInteger rows = cfg.low_rank + cfg.n_streams;
            // Each row is walked by one SIMD group (32 lanes).
            const NSUInteger threads = rows * 32u;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((threads + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 3. streams[s][d] += sublayer_out[d] * (2 * sigmoid(inject[s]))
        {
            detail::ScopedComputeEncoder se(cmd);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:update];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:lo_offset atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }

    void mark_mix_pending(const HyperConnectionConfig& cfg,
                          const HyperConnectionWeights& weights,
                          const void* streams_f16, std::size_t streams_offset,
                          std::uint32_t n_tokens = 1) {
        mix_pending = true;
        pending_cfg = cfg;
        pending_weights = weights;
        pending_streams = streams_f16;
        pending_streams_offset = streams_offset;
        pending_n_tokens = n_tokens;
    }
};

HyperConnection::HyperConnection(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>()) {
    if (device == nullptr) {
        throw std::invalid_argument("HyperConnection: device cannot be null");
    }
    impl_->device = (__bridge id<MTLDevice>)device;
    impl_->runtime = &runtime;
    impl_->norm_streams = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_norm_streams");
    impl_->down = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_down");
    impl_->down_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_down_q8_0");
    impl_->silu_scale = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_silu_scale");
    impl_->up = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up");
    impl_->up_q8_0 = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_q8_0");
    impl_->mix = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix");
    impl_->update = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update");
    impl_->up_mix = (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_mix");
    impl_->up_mix_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_mix_q8_0");
    impl_->update_fused =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update_fused");
    impl_->update_fused_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update_fused_q8_0");
    impl_->norm_streams_batch =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_norm_streams_batch");
    impl_->silu_scale_batch =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_silu_scale_batch");
    impl_->mix_batch =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_mix_batch");
    impl_->update_batch =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_update_batch");
    impl_->gemv_batch_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_q8_0");
    impl_->gemv_batch_q8_0_m1 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_q8_0_m1");
    impl_->gemv_batch_q8_0_m4 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_q8_0_m4");
    impl_->gemv_batch_q8_0_m5 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_q8_0_m5");
    impl_->gemv_batch_q8_0_m6 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_q8_0_m6");
    impl_->gemv_batch_f32 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("gemv_batch_f32");
    impl_->up_batch_q8_0 =
        (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline("hc_up_batch_q8_0");
}

HyperConnection::~HyperConnection() = default;

void HyperConnection::mix(void* cmd_buf,
                          const HyperConnectionConfig& cfg,
                          const HyperConnectionWeights& weights,
                          const void* streams_f16,
                          void* sublayer_input_f16,
                          std::size_t streams_offset,
                          std::size_t sublayer_input_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->encode_mix(cmd_buf, cfg, weights, streams_f16, sublayer_input_f16, streams_offset,
                      sublayer_input_offset, /*fused=*/false);
    impl_->mark_mix_pending(cfg, weights, streams_f16, streams_offset);
}

void HyperConnection::mix_fused(void* cmd_buf,
                                const HyperConnectionConfig& cfg,
                                const HyperConnectionWeights& weights,
                                const void* streams_f16,
                                void* sublayer_input_f16,
                                std::size_t streams_offset,
                                std::size_t sublayer_input_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->encode_mix(cmd_buf, cfg, weights, streams_f16, sublayer_input_f16, streams_offset,
                      sublayer_input_offset, /*fused=*/true);
    impl_->mark_mix_pending(cfg, weights, streams_f16, streams_offset);
}

void HyperConnection::update(void* cmd_buf,
                             const HyperConnectionConfig& cfg,
                             const HyperConnectionWeights& weights,
                             void* streams_f16,
                             const void* sublayer_out_f16,
                             std::size_t streams_offset,
                             std::size_t sublayer_out_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->mix_pending = false;
    impl_->encode_update(cmd_buf, cfg, weights, streams_f16, sublayer_out_f16, streams_offset,
                         sublayer_out_offset, /*fused=*/false);
}

void HyperConnection::update_fused(void* cmd_buf,
                                   const HyperConnectionConfig& cfg,
                                   const HyperConnectionWeights& weights,
                                   void* streams_f16,
                                   const void* sublayer_out_f16,
                                   std::size_t streams_offset,
                                   std::size_t sublayer_out_offset) {
    validate(cfg, weights);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank);
    impl_->mix_pending = false;
    impl_->encode_update(cmd_buf, cfg, weights, streams_f16, sublayer_out_f16, streams_offset,
                         sublayer_out_offset, /*fused=*/true);
}

void HyperConnection::update_from_mix(void* cmd_buf,
                                      const HyperConnectionConfig& cfg,
                                      const HyperConnectionWeights& weights,
                                      void* streams_f16,
                                      const void* sublayer_out_f16,
                                      std::size_t streams_offset,
                                      std::size_t sublayer_out_offset,
                                      std::uint32_t n_tokens) {
    if (n_tokens == 0u) {
        return;
    }
    validate(cfg, weights);
    if (!impl_->mix_pending || impl_->pending_streams != streams_f16 ||
        impl_->pending_streams_offset != streams_offset ||
        impl_->pending_n_tokens != n_tokens ||
        impl_->pending_cfg.n_streams != cfg.n_streams ||
        impl_->pending_cfg.d_model != cfg.d_model ||
        impl_->pending_cfg.low_rank != cfg.low_rank ||
        impl_->pending_weights.down_inject_weight != weights.down_inject_weight ||
        impl_->pending_weights.down_inject_weight_offset != weights.down_inject_weight_offset) {
        throw std::logic_error(
            "HyperConnection: update_from_mix requires an immediately preceding mix "
            "on the same streams");
    }
    impl_->mix_pending = false;
    ZeroCopyBuffer& scratch = impl_->scratch;

    if (n_tokens == 1u) {
        const HcParams params = make_params(cfg);
        const NSUInteger stream_elems = cfg.stream_elems();
        // streams[s][d] += sublayer_out[d] * (2 * sigmoid(lo_inject[R + s] / S)).
        // lo_inject comes from the preceding mix(); the streams are unchanged since.
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->update];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tg = 256;
        count_dispatch();
        [enc dispatchThreadgroups:MTLSizeMake((stream_elems + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return;
    }

    // Batched reuse (2 <= n_tokens <= kMaxBatchTile): scratch still holds the
    // full tile's lo_inject [n_tokens, R + S] from the preceding mix_batch().
    const HcBatchParams bp{cfg.n_streams, cfg.d_model, cfg.low_rank, cfg.norm_eps,
                           n_tokens, 0u, 0u, 0u};
    const NSUInteger total = static_cast<NSUInteger>(n_tokens) * cfg.stream_elems();
    {
        detail::ScopedComputeEncoder se(cmd_buf);
        id<MTLComputeCommandEncoder> enc = se.enc;
        [enc setComputePipelineState:impl_->update_batch];
        [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:streams_offset atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:sublayer_out_offset atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        const NSUInteger tg = 256;
        count_dispatch();
        [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void HyperConnection::mix_batch(void* cmd_buf,
                                const HyperConnectionConfig& cfg,
                                const HyperConnectionWeights& weights,
                                const void* streams_f16,
                                void* sublayer_input_f16,
                                std::uint32_t n_tokens,
                                std::size_t streams_offset,
                                std::size_t sublayer_input_offset) {
    if (n_tokens == 0u) {
        return;
    }
    if (n_tokens == 1u) {
        mix_fused(cmd_buf, cfg, weights, streams_f16, sublayer_input_f16,
                  streams_offset, sublayer_input_offset);
        return;
    }
    validate(cfg, weights);
    const std::uint32_t tile_cap = std::min(n_tokens, Impl::kMaxBatchTile);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank, tile_cap);
    impl_->mix_pending = false;

    const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;
    const std::uint32_t H = cfg.stream_elems();
    const std::uint32_t R = cfg.low_rank;
    const std::uint32_t S = cfg.n_streams;
    const std::uint32_t D = cfg.d_model;
    constexpr std::size_t f16 = sizeof(std::uint16_t);

    for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += Impl::kMaxBatchTile) {
        const std::uint32_t tn = std::min(Impl::kMaxBatchTile, n_tokens - t0);
        const std::size_t s_off = streams_offset + static_cast<std::size_t>(t0) * H * f16;
        const std::size_t in_off = sublayer_input_offset + static_cast<std::size_t>(t0) * D * f16;
        const HcBatchParams bp{S, D, R, cfg.norm_eps, tn, 0u, 0u, 0u};

        // 1. xn [tn, H] = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->norm_streams_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(streams_f16) offset:s_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(S, tn, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 2. lo_inject [tn, R + S] = xn [tn, H] * down^T [R + S, H]
        impl_->encode_gemm_f32_io(cmd_buf, q8, weights.down_inject_weight,
                                  weights.down_inject_weight_offset,
                                  impl_->scratch.native_buffer(), 0,
                                  impl_->scratch.native_buffer(), impl_->lo_offset,
                                  tn, R + S, H);
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            se.barrier_if_concurrent();
        }

        // 3. lo_packed [tn, R] = silu(lo_inject[:, :R] / S)
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->silu_scale_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->lo_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->lo_packed_offset atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            const NSUInteger tg = 256;
            const NSUInteger total = static_cast<NSUInteger>(tn) * R;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 4. gate [tn, H] = lo_packed [tn, R] * up^T [H, R]
        if (q8 && tn <= 8u) {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->up_batch_q8_0];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->lo_packed_offset atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.up_weight) offset:weights.up_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->gate_offset atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            const NSUInteger tg = 256;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((H + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            se.barrier_if_concurrent();
        } else {
            impl_->encode_gemm_f32_io(cmd_buf, q8, weights.up_weight,
                                      weights.up_weight_offset,
                                      impl_->scratch.native_buffer(), impl_->lo_packed_offset,
                                      impl_->scratch.native_buffer(), impl_->gate_offset,
                                      tn, H, R);
            {
                detail::ScopedComputeEncoder se(cmd_buf);
                se.barrier_if_concurrent();
            }
        }

        // 5. sublayer_input [tn, D] = mean_s xn * sigmoid(gate)
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->mix_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->gate_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)sublayer_input_f16 offset:in_off atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            const NSUInteger tg = 256;
            const NSUInteger total = static_cast<NSUInteger>(tn) * D;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }
    if (n_tokens <= Impl::kMaxBatchTile) {
        impl_->mark_mix_pending(cfg, weights, streams_f16, streams_offset, n_tokens);
    }
}

void HyperConnection::update_batch(void* cmd_buf,
                                   const HyperConnectionConfig& cfg,
                                   const HyperConnectionWeights& weights,
                                   void* streams_f16,
                                   const void* sublayer_out_f16,
                                   std::uint32_t n_tokens,
                                   std::size_t streams_offset,
                                   std::size_t sublayer_out_offset) {
    if (n_tokens == 0u) {
        return;
    }
    if (n_tokens == 1u) {
        update_fused(cmd_buf, cfg, weights, streams_f16, sublayer_out_f16,
                     streams_offset, sublayer_out_offset);
        return;
    }
    validate(cfg, weights);
    const std::uint32_t tile_cap = std::min(n_tokens, Impl::kMaxBatchTile);
    impl_->ensure_scratch(cfg.n_streams, cfg.d_model, cfg.low_rank, tile_cap);
    impl_->mix_pending = false;

    const bool q8 = weights.weight_type == HyperConnectionWeightType::Q8_0;
    const std::uint32_t H = cfg.stream_elems();
    const std::uint32_t R = cfg.low_rank;
    const std::uint32_t S = cfg.n_streams;
    const std::uint32_t D = cfg.d_model;
    constexpr std::size_t f16 = sizeof(std::uint16_t);

    for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += Impl::kMaxBatchTile) {
        const std::uint32_t tn = std::min(Impl::kMaxBatchTile, n_tokens - t0);
        const std::size_t s_off = streams_offset + static_cast<std::size_t>(t0) * H * f16;
        const std::size_t out_off = sublayer_out_offset + static_cast<std::size_t>(t0) * D * f16;
        const HcBatchParams bp{S, D, R, cfg.norm_eps, tn, 0u, 0u, 0u};

        // 1. xn [tn, H] = grouped RMSNorm(streams) * norm
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->norm_streams_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:s_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(weights.norm_weight) offset:weights.norm_weight_offset atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake(S, tn, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
        }

        // 2. lo_inject [tn, R + S] = xn [tn, H] * down^T [R + S, H]
        impl_->encode_gemm_f32_io(cmd_buf, q8, weights.down_inject_weight,
                                  weights.down_inject_weight_offset,
                                  impl_->scratch.native_buffer(), 0,
                                  impl_->scratch.native_buffer(), impl_->lo_offset,
                                  tn, R + S, H);
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            se.barrier_if_concurrent();
        }

        // 3. streams[t][s][d] += sublayer_out[t][d] * (2 * sigmoid(inject[t][s]))
        {
            detail::ScopedComputeEncoder se(cmd_buf);
            id<MTLComputeCommandEncoder> enc = se.enc;
            [enc setComputePipelineState:impl_->update_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)streams_f16 offset:s_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(sublayer_out_f16) offset:out_off atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)impl_->scratch.native_buffer() offset:impl_->lo_offset atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            const NSUInteger tg = 256;
            const NSUInteger total = static_cast<NSUInteger>(tn) * H;
            count_dispatch();
            [enc dispatchThreadgroups:MTLSizeMake((total + tg - 1) / tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
    }
}

void HyperConnection::set_ledger_hooks(std::function<void(std::size_t)> on_reserve,
                                     std::function<void(std::size_t)> on_release) {
    impl_->release_ledger_bytes();
    impl_->on_reserve = std::move(on_reserve);
    impl_->on_release = std::move(on_release);
}

std::size_t HyperConnection::scratch_bytes() const {
    return impl_->scratch_bytes;
}

} // namespace m1infer::metal
