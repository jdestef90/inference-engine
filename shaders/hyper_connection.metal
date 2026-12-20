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
    const uint n = p.n_streams * p.d_model;
    // One SIMD group per row: each lane walks a contiguous slice, so a row has
    // 32 parallel sequential streams instead of one. The group sum is a tree
    // (simd_sum), which reorders the additions slightly compared with the
    // single-thread walk.
    const uint row = tid >> 5;
    const uint lane = tid & 31u;
    if (row >= rows) {
        return;
    }
    const uint chunk = n >> 5;
    const device float* w = down + ulong(row) * n + lane * chunk;
    const device float* x = xn + lane * chunk;
    float acc = 0.0f;
    for (uint i = 0; i < chunk; ++i) {
        acc += w[i] * x[i];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        lo_inject[row] = acc;
    }
}

// Q8_0 variant of hc_down. Each row is a whole number of 32-value blocks, so
// the dequantized value d * q is exactly what the host produces.
kernel void hc_down_q8_0(
    device const float* xn [[buffer(0)]],
    device const block_q8_0* down [[buffer(1)]],
    device float* lo_inject [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint rows = p.low_rank + p.n_streams;
    const uint n = p.n_streams * p.d_model;
    const uint nb = n / QK8_0;
    // One SIMD group per row, split over whole 32-value blocks.
    const uint row_idx = tid >> 5;
    const uint lane = tid & 31u;
    if (row_idx >= rows) {
        return;
    }
    const uint per_lane = nb >> 5;
    device const block_q8_0* row = down + ulong(row_idx) * nb + lane * per_lane;
    float acc = 0.0f;
    for (uint b = 0; b < per_lane; ++b) {
        const float d = float(row[b].d);
        const uint base = (lane * per_lane + b) * QK8_0;
        for (uint i = 0; i < QK8_0; ++i) {
            acc += (d * float(row[b].qs[i])) * xn[base + i];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        lo_inject[row_idx] = acc;
    }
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

// Q8_0 variant of hc_up: same values and accumulation order as the FP32
// kernel, reading each row as blocks of 32 quantized weights.
kernel void hc_up_q8_0(
    device const float* lo [[buffer(0)]],
    device const block_q8_0* up [[buffer(1)]],
    device float* gate [[buffer(2)]],
    constant hc_Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_streams * p.d_model;
    if (tid >= total) {
        return;
    }
    const uint nb = p.low_rank / QK8_0;
    device const block_q8_0* row = up + ulong(tid) * nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const float d = float(row[b].d);
        for (uint i = 0; i < QK8_0; ++i) {
            acc += (d * float(row[b].qs[i])) * lo[b * QK8_0 + i];
        }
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
