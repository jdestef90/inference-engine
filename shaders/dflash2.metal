#include <metal_stdlib>
using namespace metal;

// DFlash 2 speculative drafting kernels (Ticket #323, Spec #315).
// All kernels operate on FP16 activations with FP32 internal accumulation.

struct DFlash2ConcatTapsParams {
    uint num_taps;
    uint M;
    uint d_model;
    uint src_stride_tokens; // Row stride of each tap slab in `taps` (HiddenStateTap::max_tokens())
};

struct DFlash2DynamicConv2Params {
    uint M;
    uint dim;
    uint groups;
    uint group_size;
    uint base_per_channel; // 0: base_w is [groups, 2]; 1: base_w is [2_sites, 2_taps, dim]
    uint site;             // 0 = pre, 1 = post (used when base_per_channel != 0)
};

struct DFlash2SwaWriteParams {
    uint M;
    uint kv_dim;
    uint swa_window;
    uint write_pos;
};

struct DFlash2SwaAttnParams {
    uint M;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint swa_window;
    uint kv_len;     // total valid tokens in ring (including current M)
    uint ring_start; // physical ring index of oldest valid token
    float scale;
    uint is_causal;  // 1 = causal within block, 0 = bidirectional within current block
};

struct DFlash2GemvQ40Params {
    uint M;
    uint N;
    uint K;
    uint add_to_y;
};

// Packs [num_taps, M, d_model] FP16 taps (from HiddenStateTap) into
// [M, num_taps * d_model] row-major FP16 for the fc projection.
kernel void dflash2_concat_taps_f16(
    device const half* taps [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant DFlash2ConcatTapsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.M * p.num_taps * p.d_model;
    if (tid >= total) {
        return;
    }
    const uint out_cols = p.num_taps * p.d_model;
    const uint m = tid / out_cols;
    const uint col = tid - m * out_cols;
    const uint tap = col / p.d_model;
    const uint d = col - tap * p.d_model;
    const ulong src_idx = (ulong(tap) * p.src_stride_tokens + m) * p.d_model + d;
    out[tid] = taps[src_idx];
}

// Two-tap grouped dynamic causal convolution (conv_kernel_size = 2):
//   k0 = base_w[g, 0] + mod_delta[m, g, 0]
//   k1 = base_w[g, 1] + mod_delta[m, g, 1]
//   out[m, d] = k0 * x[m, d] + k1 * (m > 0 ? x[m - 1, d] : 0)
// Strictly causal within the draft block (does not cross block boundaries).
kernel void dflash2_dynamic_causal_conv2_f16(
    device const half* x [[buffer(0)]],
    device const half* base_w [[buffer(1)]],
    device const half* mod_delta [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant DFlash2DynamicConv2Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.M * p.dim;
    if (tid >= total) {
        return;
    }
    const uint m = tid / p.dim;
    const uint d = tid - m * p.dim;
    const uint g = d / p.group_size;

    float k0, k1;
    if (p.base_per_channel != 0u) {
        const ulong base_site = ulong(p.site) * 2ul * p.dim;
        const ulong mod_row = ulong(m) * 4ul * p.groups + ulong(p.site) * 2ul * p.groups;
        k0 = float(base_w[base_site + d]) + float(mod_delta[mod_row + g]);
        k1 = float(base_w[base_site + p.dim + d]) + float(mod_delta[mod_row + p.groups + g]);
    } else {
        const uint base_idx = g * 2u;
        const uint mod_idx = (m * p.groups + g) * 2u;
        k0 = float(base_w[base_idx + 0u]) + float(mod_delta[mod_idx + 0u]);
        k1 = float(base_w[base_idx + 1u]) + float(mod_delta[mod_idx + 1u]);
    }

    const float x_curr = float(x[tid]);
    const float x_prev = (m > 0u) ? float(x[(m - 1u) * p.dim + d]) : 0.0f;
    out[tid] = half(k0 * x_curr + k1 * x_prev);
}

// Fused output-side two-tap dynamic causal conv + residual add directly into FP32 `dst_f32`:
//   dst_f32[m, d] += k0 * float(x[m, d]) + k1 * (m > 0 ? float(x[m-1, d]) : 0)
// Eliminates BF16->FP16 overflow on Qwen4 L4 (proj * mod can exceed 65504) and fuses 2 dispatches into 1.
kernel void dflash2_conv2_finish_add_f32(
    device const half* x [[buffer(0)]],
    device const half* base_w [[buffer(1)]],
    device const half* mod_delta [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    constant DFlash2DynamicConv2Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.M * p.dim;
    if (tid >= total) {
        return;
    }
    const uint m = tid / p.dim;
    const uint d = tid - m * p.dim;
    const uint g = d / p.group_size;
    const ulong base_site = ulong(p.site) * 2ul * p.dim;
    const ulong mod_row = ulong(m) * 4ul * p.groups + ulong(p.site) * 2ul * p.groups;
    const float k0 = float(base_w[base_site + d]) + float(mod_delta[mod_row + g]);
    const float k1 = float(base_w[base_site + p.dim + d]) + float(mod_delta[mod_row + p.groups + g]);
    const float x_curr = float(x[tid]);
    const float x_prev = (m > 0u) ? float(x[(m - 1u) * p.dim + d]) : 0.0f;
    dst_f32[tid] += k0 * x_curr + k1 * x_prev;
}

// Residual accumulation from FP16 sublayer output into FP32 residual stream:
//   dst_f32[i] += float(src_f16[i])
// Prevents BF16->FP16 overflow (max 65504) on Qwen4/Qwen3.6 DFlash 2 residual streams.
kernel void dflash2_add_f16_to_f32(
    device float* dst_f32 [[buffer(0)]],
    device const half* src_f16 [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= count) return;
    dst_f32[tid] += float(src_f16[tid]);
}

// Writes M rows of K and V into the bounded circular SWA KV ring buffer.
kernel void dflash2_swa_kv_write_f16(
    device const half* k_in [[buffer(0)]],
    device const half* v_in [[buffer(1)]],
    device half* k_ring [[buffer(2)]],
    device half* v_ring [[buffer(3)]],
    constant DFlash2SwaWriteParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint total = p.M * p.kv_dim;
    if (tid >= total) {
        return;
    }
    const uint m = tid / p.kv_dim;
    const uint d = tid - m * p.kv_dim;
    const uint slot = (p.write_pos + m) % p.swa_window;
    const ulong dst_idx = ulong(slot) * p.kv_dim + d;
    k_ring[dst_idx] = k_in[tid];
    v_ring[dst_idx] = v_in[tid];
}

// Causal GQA attention over the bounded SWA KV ring buffer.
// One threadgroup per (m, q_head). Supports head_dim <= 256.
kernel void dflash2_swa_gqa_attn_f16(
    device const half* q [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant DFlash2SwaAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]]) {
    const uint tid = tid2.x;
    const uint tg_size = tg_size2.x;
    const uint m = tgid.x;
    const uint qh = tgid.y;
    if (m >= p.M || qh >= p.n_q_heads) {
        return;
    }

    const uint group = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / group;
    const uint q_row_stride = p.n_q_heads * p.head_dim;
    const uint kv_row_stride = p.n_kv_heads * p.head_dim;

    const device half* q_ptr = q + (ulong(m) * q_row_stride + qh * p.head_dim);
    device half* o_ptr = out + (ulong(m) * q_row_stride + qh * p.head_dim);

    // Logical query position within the current valid ring [0, kv_len).
    const uint q_logical = (p.kv_len - p.M) + m;
    const uint k_end = (p.is_causal != 0u) ? min(p.kv_len, q_logical + 1u) : p.kv_len;

    // Shared memory for dot-product reduction and online softmax broadcast.
    threadgroup float red[256];
    threadgroup float shared_score;

    // Accumulate output vector in registers (each thread owns strided dims).
    float acc[8];
    uint n_owned = 0u;
    for (uint d = tid; d < p.head_dim && n_owned < 8u; d += tg_size, ++n_owned) {
        acc[n_owned] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint lk = 0u; lk < k_end; ++lk) {
        const uint slot = (p.ring_start + lk) % p.swa_window;
        const device half* k_ptr = k_ring + (ulong(slot) * kv_row_stride + kvh * p.head_dim);

        float partial = 0.0f;
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            partial += float(q_ptr[d]) * float(k_ptr[d]);
        }
        red[tid] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                red[tid] += red[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            shared_score = red[0] * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float score = shared_score;
        const float new_max = max(max_score, score);
        const float alpha = (lk == 0u) ? 0.0f : exp(max_score - new_max);
        const float beta = exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * alpha + beta;

        const device half* v_ptr = v_ring + (ulong(slot) * kv_row_stride + kvh * p.head_dim);
        uint oi = 0u;
        for (uint d = tid; d < p.head_dim && oi < 8u; d += tg_size, ++oi) {
            acc[oi] = acc[oi] * alpha + beta * float(v_ptr[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    uint oi = 0u;
    for (uint d = tid; d < p.head_dim && oi < 8u; d += tg_size, ++oi) {
        o_ptr[d] = half(acc[oi] * inv_sum);
    }
}

// Small-batch Q4_0 GEMV: Y[M, N] = X[M, K] * W[N, K]^T (FP16 activations, FP32 acc).
// GGML block_q4_0 layout (18 bytes per 32 elements):
//   half scale (2 bytes) + 16 packed bytes where low nibble = q[i]+8, high = q[i+16]+8.
// 4 simdgroups (128 threads) per threadgroup; each simdgroup computes 4 output
// rows (16 rows/TG) so X[M, K] is loaded ONCE and reused across 4 rows (#345).
// 4 lanes cooperate on each 18-byte Q4_0 block (8 blocks in flight per simdgroup).
kernel void dflash2_gemv_batch_q4_0(
    device const uchar* w_bytes [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant DFlash2GemvQ40Params& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint n_base = (tgpig * 4u + sgitg) * 4u;
    if (n_base >= p.N) {
        return;
    }
    const uint n_blocks = p.K / 32u;
    const ulong row_bytes = ulong(n_blocks) * 18ul;
    const uint M = min(p.M, 8u);

    const uint ib_local = tiisg >> 2u;   // 0..7
    const uint t4 = tiisg & 3u;          // 0..3
    const uint il = t4 * 4u;             // 0, 4, 8, 12

    const bool v0 = (n_base + 0u) < p.N;
    const bool v1 = (n_base + 1u) < p.N;
    const bool v2 = (n_base + 2u) < p.N;
    const bool v3 = (n_base + 3u) < p.N;
    const device uchar* rp0 = w_bytes + ulong(n_base + 0u) * row_bytes;
    const device uchar* rp1 = w_bytes + ulong(n_base + 1u) * row_bytes;
    const device uchar* rp2 = w_bytes + ulong(n_base + 2u) * row_bytes;
    const device uchar* rp3 = w_bytes + ulong(n_base + 3u) * row_bytes;

    float4 sa0 = 0.0f, sb0 = 0.0f;
    float4 sa1 = 0.0f, sb1 = 0.0f;
    float4 sa2 = 0.0f, sb2 = 0.0f;
    float4 sa3 = 0.0f, sb3 = 0.0f;

    for (uint b = ib_local; b < n_blocks; b += 8u) {
        const ulong boff = ulong(b) * 18ul;
        const uint k_base = b * 32u + il;

        float4 xlo[8];
        float4 xhi[8];
        for (uint m = 0u; m < M; ++m) {
            const ulong xoff = ulong(m) * p.K + k_base;
            xlo[m] = float4(as_type<half4>(*reinterpret_cast<const device uint2*>(x + xoff)));
            xhi[m] = float4(as_type<half4>(*reinterpret_cast<const device uint2*>(x + xoff + 16u)));
        }

        #define DFLASH2_Q40_ROW(VALID, RP, SA, SB)                                               \
            if (VALID) {                                                                         \
                const device ushort* blk16 = reinterpret_cast<const device ushort*>((RP) + boff);\
                const float d = float(as_type<half>(blk16[0]));                                  \
                const uint32_t u = uint32_t(blk16[1u + t4 * 2u]) |                               \
                                   (uint32_t(blk16[2u + t4 * 2u]) << 16u);                       \
                const uchar4 q = as_type<uchar4>(u);                                             \
                const float4 q_lo = float4(int4(q & 0x0Fu) - 8);                                 \
                const float4 q_hi = float4(int4((q >> 4u) & 0x0Fu) - 8);                         \
                if (M > 0u) (SA).x += d * (dot(q_lo, xlo[0]) + dot(q_hi, xhi[0]));               \
                if (M > 1u) (SA).y += d * (dot(q_lo, xlo[1]) + dot(q_hi, xhi[1]));               \
                if (M > 2u) (SA).z += d * (dot(q_lo, xlo[2]) + dot(q_hi, xhi[2]));               \
                if (M > 3u) (SA).w += d * (dot(q_lo, xlo[3]) + dot(q_hi, xhi[3]));               \
                if (M > 4u) (SB).x += d * (dot(q_lo, xlo[4]) + dot(q_hi, xhi[4]));               \
                if (M > 5u) (SB).y += d * (dot(q_lo, xlo[5]) + dot(q_hi, xhi[5]));               \
                if (M > 6u) (SB).z += d * (dot(q_lo, xlo[6]) + dot(q_hi, xhi[6]));               \
                if (M > 7u) (SB).w += d * (dot(q_lo, xlo[7]) + dot(q_hi, xhi[7]));               \
            }

        DFLASH2_Q40_ROW(v0, rp0, sa0, sb0)
        DFLASH2_Q40_ROW(v1, rp1, sa1, sb1)
        DFLASH2_Q40_ROW(v2, rp2, sa2, sb2)
        DFLASH2_Q40_ROW(v3, rp3, sa3, sb3)
        #undef DFLASH2_Q40_ROW
    }

    const bool add = (p.add_to_y != 0u);
    #define DFLASH2_Q40_STORE(VALID, ROW, SA, SB)                                                \
        if (VALID) {                                                                             \
            const float4 ra = simd_sum(SA);                                                      \
            const float4 rb = simd_sum(SB);                                                      \
            if (tiisg == 0u) {                                                                   \
                if (M > 0u) { const ulong i = (ROW); y[i] = add ? half(float(y[i]) + ra.x) : half(ra.x); } \
                if (M > 1u) { const ulong i = ulong(p.N) + (ROW); y[i] = add ? half(float(y[i]) + ra.y) : half(ra.y); } \
                if (M > 2u) { const ulong i = 2ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + ra.z) : half(ra.z); } \
                if (M > 3u) { const ulong i = 3ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + ra.w) : half(ra.w); } \
                if (M > 4u) { const ulong i = 4ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + rb.x) : half(rb.x); } \
                if (M > 5u) { const ulong i = 5ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + rb.y) : half(rb.y); } \
                if (M > 6u) { const ulong i = 6ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + rb.z) : half(rb.z); } \
                if (M > 7u) { const ulong i = 7ul * p.N + (ROW); y[i] = add ? half(float(y[i]) + rb.w) : half(rb.w); } \
            }                                                                                    \
        }

    DFLASH2_Q40_STORE(v0, n_base + 0u, sa0, sb0)
    DFLASH2_Q40_STORE(v1, n_base + 1u, sa1, sb1)
    DFLASH2_Q40_STORE(v2, n_base + 2u, sa2, sb2)
    DFLASH2_Q40_STORE(v3, n_base + 3u, sa3, sb3)
    #undef DFLASH2_Q40_STORE
}
