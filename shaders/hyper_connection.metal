#include <metal_stdlib>
using namespace metal;

// Hyper-Connection kernels (ticket #63). FP32 math throughout; the residual
// streams and the sublayer boundary are half precision.

struct hc_Params {
    uint n_streams;
    uint d_model;
    uint low_rank;
    float norm_eps;
};

inline float hc_mix_one(const device half* streams,
                        const device float* width,
                        uint n_streams,
                        uint d,
                        uint stride) {
    float x = 0.0f;
    for (uint s = 0; s < n_streams; ++s) {
        x += width[s] * float(streams[ulong(s) * stride + d]);
    }
    return x;
}

// One-threadgroup RMS reduction over the mixed stream, returning rsqrt(mean(x^2)+eps).
inline float hc_rms_inv(const device half* streams,
                        const device float* width,
                        constant hc_Params& p,
                        uint tid,
                        uint lane,
                        uint sg,
                        uint n_sg,
                        threadgroup float* partial) {
    float ss = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256) {
        const float x = hc_mix_one(streams, width, p.n_streams, d, p.d_model);
        ss += x * x;
    }
    ss = simd_sum(ss);
    if (lane == 0) {
        partial[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) {
            total += partial[i];
        }
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(partial[0] / float(p.d_model) + p.norm_eps);
}

kernel void hc_mix_norm_f16(
    device const half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device const float* width [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant hc_Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const float inv = hc_rms_inv(streams, width, p, tid, lane, sg, n_sg, partial);
    for (uint d = tid; d < p.d_model; d += 256) {
        const float x = hc_mix_one(streams, width, p.n_streams, d, p.d_model);
        out[d] = half(x * inv * norm_weight[d]);
    }
}

kernel void hc_mix_norm_f32(
    device const half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device const float* width [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant hc_Params& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const float inv = hc_rms_inv(streams, width, p, tid, lane, sg, n_sg, partial);
    for (uint d = tid; d < p.d_model; d += 256) {
        const float x = hc_mix_one(streams, width, p.n_streams, d, p.d_model);
        out[d] = x * inv * norm_weight[d];
    }
}

// r[k] = sum_d down[k][d] * xn[d]
kernel void hc_down(
    device const float* xn [[buffer(0)]],
    device const float* down [[buffer(1)]],
    device float* r [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.low_rank) {
        return;
    }
    const ulong row = ulong(tid) * p.d_model;
    float acc = 0.0f;
    for (uint d = 0; d < p.d_model; ++d) {
        acc += down[row + d] * xn[d];
    }
    r[tid] = acc;
}

// streams[s][d] += depth[s] * y[d] + sum_k up[s*d_model+d][k] * r[k]
kernel void hc_up_update(
    device half* streams [[buffer(0)]],
    device const half* sublayer_out [[buffer(1)]],
    device const float* up [[buffer(2)]],
    device const float* r [[buffer(3)]],
    device const float* depth [[buffer(4)]],
    constant hc_Params& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_streams * p.d_model;
    if (tid >= total) {
        return;
    }
    const uint s = tid / p.d_model;
    const uint d = tid % p.d_model;
    const ulong row = ulong(tid) * p.low_rank;
    float acc = 0.0f;
    for (uint k = 0; k < p.low_rank; ++k) {
        acc += up[row + k] * r[k];
    }
    streams[tid] = half(float(streams[tid]) + depth[s] * float(sublayer_out[d]) + acc);
}
