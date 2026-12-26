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

// ---------------------------------------------------------------------------
// Fused Hyper-Connection stages (ticket #124).
//
// Two fusions, both keeping the standalone kernels' thread/lane mapping and
// accumulation order so the result is bitwise identical to the dispatch
// sequence above:
//
//   hc_up_mix     fuses silu -> up -> mix into one wide kernel (the mix tail).
//                 The heavy down matvec stays a separate dispatch: running the
//                 whole primitive in one threadgroup was measured 8x slower
//                 because one GPU core cannot saturate weight bandwidth.
//   hc_update_fused  runs norm -> down -> update in one threadgroup, separated
//                 by threadgroup barriers. It also evaluates only the inject
//                 rows the update consumes, instead of all low_rank rows.
//
// The norm keeps one 256-thread slice per stream, exactly the standalone norm's
// reduction (strided partials, simd_sum, then the 8 partials summed in order).
// The fused update's threadgroup is 1024 threads: n_streams * 256 for the norm,
// 32 SIMD groups for the matvec, then the stream elements are walked in strides.
// ---------------------------------------------------------------------------

#define HC_FUSED_THREADS 1024u
#define HC_NORM_SLICE 256u
#define HC_MAX_STREAMS 4u
#define HC_MAX_LOW_RANK 2048u

inline void hc_fused_norm(device const half* streams,
                          device const float* norm_weight,
                          device float* xn,
                          constant hc_Params& p,
                          uint tid,
                          threadgroup float* partial) {
    const uint s = tid / HC_NORM_SLICE;
    const uint t = tid % HC_NORM_SLICE;
    const uint lane = tid & 31u;
    const uint sg = t >> 5;
    if (s < p.n_streams) {
        const device half* src = streams + ulong(s) * p.d_model;
        float ss = 0.0f;
        for (uint d = t; d < p.d_model; d += HC_NORM_SLICE) {
            const float v = float(src[d]);
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (lane == 0u) {
            partial[s * 8u + sg] = ss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s < p.n_streams && t == 0u) {
        float total = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            total += partial[s * 8u + i];
        }
        partial[s * 8u] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s < p.n_streams) {
        const float inv = rsqrt(partial[s * 8u] / float(p.d_model) + p.norm_eps);
        const device half* src = streams + ulong(s) * p.d_model;
        for (uint d = t; d < p.d_model; d += HC_NORM_SLICE) {
            const uint i = s * p.d_model + d;
            xn[i] = float(src[d]) * inv * norm_weight[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}

inline float hc_down_row_f32(device const float* row, device const float* xn,
                             uint n, uint lane) {
    const uint chunk = n >> 5;
    const device float* w = row + ulong(lane) * chunk;
    const device float* x = xn + ulong(lane) * chunk;
    float acc = 0.0f;
    for (uint i = 0; i < chunk; ++i) {
        acc += w[i] * x[i];
    }
    return simd_sum(acc);
}

inline float hc_down_row_q8_0(device const block_q8_0* row, device const float* xn,
                             uint n, uint lane) {
    const uint nb = n / QK8_0;
    const uint per_lane = nb >> 5;
    device const block_q8_0* w = row + ulong(lane) * per_lane;
    float acc = 0.0f;
    for (uint b = 0; b < per_lane; ++b) {
        const float d = float(w[b].d);
        const uint base = (lane * per_lane + b) * QK8_0;
        for (uint i = 0; i < QK8_0; ++i) {
            acc += (d * float(w[b].qs[i])) * xn[base + i];
        }
    }
    return simd_sum(acc);
}

inline float hc_up_row_f32(device const float* row, threadgroup const float* lo,
                           uint low_rank) {
    float acc = 0.0f;
    for (uint k = 0; k < low_rank; ++k) {
        acc += row[k] * lo[k];
    }
    return acc;
}

inline float hc_up_row_q8_0(device const block_q8_0* row, threadgroup const float* lo,
                            uint low_rank) {
    const uint nb = low_rank / QK8_0;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const float d = float(row[b].d);
        for (uint i = 0; i < QK8_0; ++i) {
            acc += (d * float(row[b].qs[i])) * lo[b * QK8_0 + i];
        }
    }
    return acc;
}

// The mix tail in one wide kernel: a 1024-thread threadgroup owns 256
// channels. Its threads first evaluate the SiLU branch into threadgroup memory,
// then one thread per (stream, channel) evaluates that gate row with the same
// sequential k loop as hc_up, and finally the first 256 threads mix the streams
// in stream order as hc_mix does. Row math and mix order are unchanged, so the
// result is bitwise identical to silu -> up -> mix, while the grid keeps
// hc_up's thread count (d_model / 256 threadgroups of 1024).
#define HC_UP_MIX_CHANNELS 256u

kernel void hc_up_mix(
    device const float* lo_inject [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant hc_Params& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float lo[HC_MAX_LOW_RANK];
    threadgroup float gate[HC_MAX_STREAMS * HC_UP_MIX_CHANNELS];
    for (uint k = tid; k < p.low_rank; k += HC_FUSED_THREADS) {
        lo[k] = hc_silu(lo_inject[k] / float(p.n_streams));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_d = tgid * HC_UP_MIX_CHANNELS;
    const uint rows = p.n_streams * HC_UP_MIX_CHANNELS;
    for (uint j = tid; j < rows; j += HC_FUSED_THREADS) {
        const uint s = j / HC_UP_MIX_CHANNELS;
        const uint d = base_d + j % HC_UP_MIX_CHANNELS;
        if (d >= p.d_model) {
            continue;
        }
        const uint row = s * p.d_model + d;
        gate[j] = hc_up_row_f32(up + ulong(row) * p.low_rank, lo, p.low_rank);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HC_UP_MIX_CHANNELS) {
        const uint d = base_d + tid;
        if (d < p.d_model) {
            float acc = 0.0f;
            for (uint s = 0; s < p.n_streams; ++s) {
                acc += xn[s * p.d_model + d] * hc_sigmoid(gate[s * HC_UP_MIX_CHANNELS + tid]);
            }
            out[d] = half(acc / float(p.n_streams));
        }
    }
}

kernel void hc_up_mix_q8_0(
    device const float* lo_inject [[buffer(0)]],
    device const block_q8_0* up [[buffer(1)]],
    device const float* xn [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant hc_Params& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float lo[HC_MAX_LOW_RANK];
    threadgroup float gate[HC_MAX_STREAMS * HC_UP_MIX_CHANNELS];
    for (uint k = tid; k < p.low_rank; k += HC_FUSED_THREADS) {
        lo[k] = hc_silu(lo_inject[k] / float(p.n_streams));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint up_nb = p.low_rank / QK8_0;
    const uint base_d = tgid * HC_UP_MIX_CHANNELS;
    const uint rows = p.n_streams * HC_UP_MIX_CHANNELS;
    for (uint j = tid; j < rows; j += HC_FUSED_THREADS) {
        const uint s = j / HC_UP_MIX_CHANNELS;
        const uint d = base_d + j % HC_UP_MIX_CHANNELS;
        if (d >= p.d_model) {
            continue;
        }
        const uint row = s * p.d_model + d;
        gate[j] = hc_up_row_q8_0(up + ulong(row) * up_nb, lo, p.low_rank);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < HC_UP_MIX_CHANNELS) {
        const uint d = base_d + tid;
        if (d < p.d_model) {
            float acc = 0.0f;
            for (uint s = 0; s < p.n_streams; ++s) {
                acc += xn[s * p.d_model + d] * hc_sigmoid(gate[s * HC_UP_MIX_CHANNELS + tid]);
            }
            out[d] = half(acc / float(p.n_streams));
        }
    }
}

kernel void hc_update_fused(
    device half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device const float* down [[buffer(2)]],
    device const half* sublayer_out [[buffer(3)]],
    device float* xn [[buffer(4)]],
    device float* lo_inject [[buffer(5)]],
    constant hc_Params& p [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[HC_MAX_STREAMS * 8];

    hc_fused_norm(streams, norm_weight, xn, p, tid, partial);

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint n = p.n_streams * p.d_model;
    if (sg < p.n_streams) {
        const uint row = p.low_rank + sg;
        const float acc = hc_down_row_f32(down + ulong(row) * n, xn, n, lane);
        if (lane == 0u) {
            lo_inject[row] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint total = p.n_streams * p.d_model;
    for (uint i = tid; i < total; i += HC_FUSED_THREADS) {
        const uint s = i / p.d_model;
        const uint d = i % p.d_model;
        const float inject = lo_inject[p.low_rank + s] / float(p.n_streams);
        const float coeff = 2.0f * hc_sigmoid(inject);
        streams[i] = half(float(streams[i]) + float(sublayer_out[d]) * coeff);
    }
}

kernel void hc_update_fused_q8_0(
    device half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device const block_q8_0* down [[buffer(2)]],
    device const half* sublayer_out [[buffer(3)]],
    device float* xn [[buffer(4)]],
    device float* lo_inject [[buffer(5)]],
    constant hc_Params& p [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[HC_MAX_STREAMS * 8];

    hc_fused_norm(streams, norm_weight, xn, p, tid, partial);

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint n = p.n_streams * p.d_model;
    const uint nb = n / QK8_0;
    if (sg < p.n_streams) {
        const uint row = p.low_rank + sg;
        const float acc = hc_down_row_q8_0(down + ulong(row) * nb, xn, n, lane);
        if (lane == 0u) {
            lo_inject[row] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint total = p.n_streams * p.d_model;
    for (uint i = tid; i < total; i += HC_FUSED_THREADS) {
        const uint s = i / p.d_model;
        const uint d = i % p.d_model;
        const float inject = lo_inject[p.low_rank + s] / float(p.n_streams);
        const float coeff = 2.0f * hc_sigmoid(inject);
        streams[i] = half(float(streams[i]) + float(sublayer_out[d]) * coeff);
    }
}

// ---------------------------------------------------------------------------
// Batched prefill Hyper-Connection kernels (ticket #289).
//
// `down` and `up` projections are routed through the tiled GEMM kernels
// (`gemm_q8_0` / `gemm_f32`) in 20_gemm.metal. These kernels handle the
// elementwise and per-stream reduction stages across `n_tokens` tokens in one
// dispatch each.
// ---------------------------------------------------------------------------

struct hc_BatchParams {
    uint n_streams;
    uint d_model;
    uint low_rank;
    float norm_eps;
    uint n_tokens;
};

// Grouped RMSNorm over [n_tokens, n_streams, d_model].
// Grid: (n_streams, n_tokens, 1), threadgroup: (256, 1, 1).
kernel void hc_norm_streams_batch(
    device const half* streams [[buffer(0)]],
    device const float* norm_weight [[buffer(1)]],
    device float* xn [[buffer(2)]],
    constant hc_BatchParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
    const uint s = tgpig.x;
    const uint t = tgpig.y;
    if (s >= p.n_streams || t >= p.n_tokens) {
        return;
    }
    threadgroup float partial[32];
    const ulong tok_base = ulong(t) * ulong(p.n_streams) * ulong(p.d_model);
    const ulong stream_off = ulong(s) * ulong(p.d_model);
    const device half* src = streams + tok_base + stream_off;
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
    device float* dst = xn + tok_base + stream_off;
    const device float* nw = norm_weight + stream_off;
    for (uint d = tid; d < p.d_model; d += 256u) {
        dst[d] = float(src[d]) * inv * nw[d];
    }
}

// Packs the first `low_rank` columns of lo_inject [n_tokens, low_rank + n_streams]
// into tightly packed lo [n_tokens, low_rank] while applying silu(x / n_streams),
// so the tiled GEMM `up` projection reads contiguous [M, K=low_rank] rows.
kernel void hc_silu_scale_batch(
    device const float* lo_inject [[buffer(0)]],
    device float* lo_packed [[buffer(1)]],
    constant hc_BatchParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.low_rank;
    if (tid >= total) {
        return;
    }
    const uint t = tid / p.low_rank;
    const uint k = tid - t * p.low_rank;
    const uint stride = p.low_rank + p.n_streams;
    lo_packed[tid] = hc_silu(lo_inject[ulong(t) * stride + k] / float(p.n_streams));
}

// out[t][d] = mean_s xn[t][s][d] * sigmoid(gate[t][s][d]).
kernel void hc_mix_batch(
    device const float* xn [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant hc_BatchParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.d_model;
    if (tid >= total) {
        return;
    }
    const uint t = tid / p.d_model;
    const uint d = tid - t * p.d_model;
    const ulong tok_base = ulong(t) * ulong(p.n_streams) * ulong(p.d_model);
    float acc = 0.0f;
    for (uint s = 0; s < p.n_streams; ++s) {
        const ulong i = tok_base + ulong(s) * ulong(p.d_model) + d;
        acc += xn[i] * hc_sigmoid(gate[i]);
    }
    out[tid] = half(acc / float(p.n_streams));
}

// streams[t][s][d] += sublayer_out[t][d] * (2 * sigmoid(inject[t][s])).
kernel void hc_update_batch(
    device half* streams [[buffer(0)]],
    device const half* sublayer_out [[buffer(1)]],
    device const float* lo_inject [[buffer(2)]],
    constant hc_BatchParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const uint H = p.n_streams * p.d_model;
    const ulong total = ulong(p.n_tokens) * ulong(H);
    if (ulong(tid) >= total) {
        return;
    }
    const uint t = tid / H;
    const uint rem = tid - t * H;
    const uint s = rem / p.d_model;
    const uint d = rem - s * p.d_model;
    const uint stride = p.low_rank + p.n_streams;
    const float inject = lo_inject[ulong(t) * stride + p.low_rank + s] / float(p.n_streams);
    const float coeff = 2.0f * hc_sigmoid(inject);
    const float y = float(sublayer_out[ulong(t) * p.d_model + d]);
    streams[tid] = half(float(streams[tid]) + y * coeff);
}
