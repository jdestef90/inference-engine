#include <metal_stdlib>
using namespace metal;

// Hyper-Connection kernels (ticket #63), aligned with the model math in #70.
// FP32 math throughout; the residual streams and the sublayer boundary are half
// precision. Per stream s and channel d, with streams H[s][d]:
//
//   xn[s][d]  = grouped_rmsnorm(H)[s][d] * norm[s][d]      (one RMS per stream)
//   lo[k]     = silu((down * xn)[k] / n_streams)           (k < low_rank)
//   gate[s][d]= (up * lo)[s][d]
//   mixed[d]  = mean_s xn[s][d] * sigmoid(gate[s][d])      (sublayer input)
//   inject[s] = (down * xn)[low_rank + s] / n_streams
//   H[s][d]  += sublayer_out[d] * (2 * sigmoid(inject[s]))

struct hc_Params {
    uint n_streams;
    uint d_model;
    uint low_rank;
    float norm_eps;
};

inline float hc_silu(float x) { return x / (1.0f + exp(-x)); }
inline float hc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Grouped RMSNorm: one threadgroup per stream, reducing over d_model.
kernel void hc_norm_streams(
    device const half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device float* xn [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const device half* src = streams + ulong(s) * p.d_model;
    float ss = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const float v = float(src[d]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0; i < n_sg; ++i) total += partial[i];
        partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / float(p.d_model) + p.norm_eps);
    for (uint d = tid; d < p.d_model; d += 256u) {
        const uint i = s * p.d_model + d;
        xn[i] = float(src[d]) * inv * norm_weight[i];
    }
}

// lo_inject[j] = sum_i down[j][i] * xn[i], j in [0, low_rank + n_streams).
kernel void hc_down(
    device const float* xn [[buffer(0)]],
    device const float* down [[buffer(1)]],
    device float* lo_inject [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint rows = p.low_rank + p.n_streams;
    if (tid >= rows) {
        return;
    }
    const uint n = p.n_streams * p.d_model;
    const ulong row = ulong(tid) * n;
    float acc = 0.0f;
    for (uint i = 0; i < n; ++i) {
        acc += down[row + i] * xn[i];
    }
    lo_inject[tid] = acc;
}

// lo[k] = silu(lo_inject[k] / n_streams), in place over the first low_rank rows.
kernel void hc_silu_scale(
    device float* lo_inject [[buffer(0)]],
    constant hc_Params& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.low_rank) {
        return;
    }
    lo_inject[tid] = hc_silu(lo_inject[tid] / float(p.n_streams));
}

// gate[s][d] = sum_k up[s*d_model + d][k] * lo[k].
kernel void hc_up(
    device const float* lo [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* gate [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_streams * p.d_model;
    if (tid >= total) {
        return;
    }
    const ulong row = ulong(tid) * p.low_rank;
    float acc = 0.0f;
    for (uint k = 0; k < p.low_rank; ++k) {
        acc += up[row + k] * lo[k];
    }
    gate[tid] = acc;
}

// mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d]).
kernel void hc_mix(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.d_model) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < p.n_streams; ++s) {
        const uint i = s * p.d_model + tid;
        acc += xn[i] * hc_sigmoid(gate[i]);
    }
    out[tid] = half(acc / float(p.n_streams));
}

// streams[s][d] += sublayer_out[d] * (2 * sigmoid(inject[s])).
kernel void hc_update(
    device half* streams [[buffer(0)]],
    device const half* sublayer_out [[buffer(1)]],
    device const float* lo_inject [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_streams * p.d_model;
    if (tid >= total) {
        return;
    }
    const uint s = tid / p.d_model;
    const uint d = tid % p.d_model;
    const float inject = lo_inject[p.low_rank + s] / float(p.n_streams);
    const float coeff = 2.0f * hc_sigmoid(inject);
    streams[tid] = half(float(streams[tid]) + float(sublayer_out[d]) * coeff);
}
