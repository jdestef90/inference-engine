// Weight-reusing small-batch GEMV kernels (2 <= M <= 8, Y = X * W^T).
// Each threadgroup runs 4 simdgroups (128 threads); each simdgroup computes 1
// output row across M tokens simultaneously, loading and dequantizing W once
// and keeping all M accumulators in registers (float4 sum_a, sum_b).

#define GEMV_BATCH_NSG 4u

// Same-input multi-projection decode GEMV. One dispatch computes several
// independent y_p = W_p * x projections that all read the same x. The grid is
// flattened over the projections: a threadgroup maps to one (projection,
// row-block) pair via the cumulative block/row starts, so every row runs the
// exact same per-row arithmetic as the single-projection kernel.
// Mirrored by GemvMultiParams in src/metal/dense_kernels.mm (which pins the
// offsets with static_asserts). Keep field order and widths in sync.
struct GemvMultiParams {
    uint K;
    uint flags;          // bit 0: x_is_f16, bit 1: y_is_f16
    uint n_proj;
    uint proj_n[4];
    uint proj_start[4];  // cumulative rows (or 4-row blocks) before projection p
};

#define GEMV_BATCH_ACC_8(M_VAL, SUM_A, SUM_B, EXPR_FOR_M) \
    if ((M_VAL) > 0u) { const uint m = 0u; (SUM_A).x += (EXPR_FOR_M); } \
    if ((M_VAL) > 1u) { const uint m = 1u; (SUM_A).y += (EXPR_FOR_M); } \
    if ((M_VAL) > 2u) { const uint m = 2u; (SUM_A).z += (EXPR_FOR_M); } \
    if ((M_VAL) > 3u) { const uint m = 3u; (SUM_A).w += (EXPR_FOR_M); } \
    if ((M_VAL) > 4u) { const uint m = 4u; (SUM_B).x += (EXPR_FOR_M); } \
    if ((M_VAL) > 5u) { const uint m = 5u; (SUM_B).y += (EXPR_FOR_M); } \
    if ((M_VAL) > 6u) { const uint m = 6u; (SUM_B).z += (EXPR_FOR_M); } \
    if ((M_VAL) > 7u) { const uint m = 7u; (SUM_B).w += (EXPR_FOR_M); }

#define GEMV_BATCH_STORE_8(Y_BUF, M_VAL, N_VAL, ROW_IDX, SUM_A, SUM_B, Y_F16) \
    (SUM_A) = simd_sum(SUM_A); \
    (SUM_B) = simd_sum(SUM_B); \
    if (tiisg == 0u) { \
        for (uint m = 0u; m < (M_VAL); ++m) { \
            store_act_f32((Y_BUF), size_t(m) * (N_VAL) + (ROW_IDX), (m < 4u) ? (SUM_A)[m] : (SUM_B)[m - 4u], (Y_F16)); \
        } \
    }

// Exact small-batch helpers. Each one reproduces, for token row m, the
// arithmetic of the corresponding M=1 GEMV kernel in exactly the same order
// (same per-lane block partition, same dot/scale association), so a batched
// row is bit-identical to decode_step. This is what keeps MTP greedy
// verification identical to the non-draft path.

inline float gemv_batch_q8_0_exact(device const void* x, uint xm, uint xk,
                                  bool x_f16, char4 q0, char4 q1, float d) {
    const float4 xv0 = load_act4_f32(x, xm + xk + 0u, x_f16);
    const float4 xv1 = load_act4_f32(x, xm + xk + 4u, x_f16);
    return d * (dot(float4(q0), xv0) + dot(float4(q1), xv1));
}

inline float gemv_batch_q5_k_exact(device const void* x, uint xm, uint base_x,
                                  bool x_f16, float4 q_lo0, float4 q_lo1,
                                  float4 q_hi0, float4 q_hi1, float2 dd,
                                  float sc0, float sc1, float m0, float m1) {
    const float4 x_lo0 = load_act4_f32(x, xm + base_x + 0u, x_f16);
    const float4 x_lo1 = load_act4_f32(x, xm + base_x + 4u, x_f16);
    const float4 x_hi0 = load_act4_f32(x, xm + base_x + 32u, x_f16);
    const float4 x_hi1 = load_act4_f32(x, xm + base_x + 36u, x_f16);
    const float4 sx_lo = x_lo0 + x_lo1;
    const float4 sx_hi = x_hi0 + x_hi1;
    const float sum_x_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
    const float sum_x_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;
    const float dot_lo = dot(q_lo0, x_lo0) + dot(q_lo1, x_lo1);
    const float dot_hi = dot(q_hi0, x_hi0) + dot(q_hi1, x_hi1);
    return dd.x * (sc0 * dot_lo + sc1 * dot_hi)
         - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
}

inline float gemv_batch_q6_k_exact(device const void* x, uint xm, uint base_x,
                                  bool x_f16, float4 q1, float4 q2, float4 q3,
                                  float4 q4, float d, float s0, float s2,
                                  float s4, float s6) {
    const float4 x0 = load_act4_f32(x, xm + base_x + 0u, x_f16);
    const float4 x1 = load_act4_f32(x, xm + base_x + 32u, x_f16);
    const float4 x2 = load_act4_f32(x, xm + base_x + 64u, x_f16);
    const float4 x3 = load_act4_f32(x, xm + base_x + 96u, x_f16);
    const float acc = s0 * dot(q1, x0)
                    + s2 * dot(q2, x1)
                    + s4 * dot(q3, x2)
                    + s6 * dot(q4, x3);
    return d * acc;
}

// Copied from the M=1 Q4_K kernel (10_gemv.metal) to keep its exact
// half-precision x path and dot/scale association.
inline float q4k_block_dot_m1(uint4 hdr, uint4 q128, uint sh, bool hi_ir,
                              half4 x_lo0, half4 x_lo1, half4 x_lo2, half4 x_lo3,
                              half4 x_hi0, half4 x_hi1, half4 x_hi2, half4 x_hi3,
                              float sum_x_lo, float sum_x_hi) {
    const float2 dd = float2(as_type<half2>(hdr.x));
    const uint32_t km0 = hdr.y;
    const uint32_t km1 = hdr.z;
    const uint32_t km2 = hdr.w;
    const uint32_t lo = (km2 >> sh) & 0xFFFFu;
    const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
    const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
    const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
    const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
    const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
    const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

    const uchar4 q0 = as_type<uchar4>(q128.x);
    const uchar4 q1 = as_type<uchar4>(q128.y);
    const uchar4 q2 = as_type<uchar4>(q128.z);
    const uchar4 q3 = as_type<uchar4>(q128.w);

    const float dot_lo = dot(float4(q0 & 0x0Fu), float4(x_lo0)) + dot(float4(q1 & 0x0Fu), float4(x_lo1))
                       + dot(float4(q2 & 0x0Fu), float4(x_lo2)) + dot(float4(q3 & 0x0Fu), float4(x_lo3));
    const float dot_hi = dot(float4(q0 >> 4),    float4(x_hi0)) + dot(float4(q1 >> 4),    float4(x_hi1))
                       + dot(float4(q2 >> 4),    float4(x_hi2)) + dot(float4(q3 >> 4),    float4(x_hi3));

    return dd.x * (sc0 * dot_lo + sc1 * dot_hi) - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
}

// One token's x slice for a Q4_K block, loaded once and reused across every
// output row the thread computes. Keeping the loads out of the per-row dot is
// what lets the 4-row Q4_K kernel reach the dedicated M=1 GEMV's bandwidth:
// the compiler does not common up identical device loads across the calls.
struct Q4KX {
    half4 lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    float sum_lo, sum_hi;
};

inline Q4KX q4k_load_x(device const void* x, uint idx, bool x_f16) {
    Q4KX v;
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + idx;
        const uint4 vlo0 = *reinterpret_cast<device const uint4*>(xh + 0u);
        const uint4 vlo1 = *reinterpret_cast<device const uint4*>(xh + 8u);
        const uint4 vhi0 = *reinterpret_cast<device const uint4*>(xh + 32u);
        const uint4 vhi1 = *reinterpret_cast<device const uint4*>(xh + 40u);
        v.lo0 = as_type<half4>(vlo0.xy);
        v.lo1 = as_type<half4>(vlo0.zw);
        v.lo2 = as_type<half4>(vlo1.xy);
        v.lo3 = as_type<half4>(vlo1.zw);
        v.hi0 = as_type<half4>(vhi0.xy);
        v.hi1 = as_type<half4>(vhi0.zw);
        v.hi2 = as_type<half4>(vhi1.xy);
        v.hi3 = as_type<half4>(vhi1.zw);
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + idx;
        v.lo0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
        v.lo1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
        v.lo2 = half4(*reinterpret_cast<device const float4*>(xf + 8u));
        v.lo3 = half4(*reinterpret_cast<device const float4*>(xf + 12u));
        v.hi0 = half4(*reinterpret_cast<device const float4*>(xf + 32u));
        v.hi1 = half4(*reinterpret_cast<device const float4*>(xf + 36u));
        v.hi2 = half4(*reinterpret_cast<device const float4*>(xf + 40u));
        v.hi3 = half4(*reinterpret_cast<device const float4*>(xf + 44u));
    }
    const float4 sx_lo = float4(v.lo0) + float4(v.lo1) + float4(v.lo2) + float4(v.lo3);
    const float4 sx_hi = float4(v.hi0) + float4(v.hi1) + float4(v.hi2) + float4(v.hi3);
    v.sum_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
    v.sum_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;
    return v;
}

// One token's x slice for a Q5_K block, loaded once per block and shared by
// the four rows the M=1 branch computes.
struct Q5KX {
    float4 lo0, lo1, hi0, hi1;
    float sum_lo, sum_hi;
};

inline Q5KX q5k_load_x(device const void* x, uint idx, bool x_f16) {
    Q5KX v;
    v.lo0 = load_act4_f32(x, idx + 0u, x_f16);
    v.lo1 = load_act4_f32(x, idx + 4u, x_f16);
    v.hi0 = load_act4_f32(x, idx + 32u, x_f16);
    v.hi1 = load_act4_f32(x, idx + 36u, x_f16);
    const float4 sx_lo = v.lo0 + v.lo1;
    const float4 sx_hi = v.hi0 + v.hi1;
    v.sum_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
    v.sum_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;
    return v;
}

kernel void gemv_batch_f32(device const float* W [[buffer(0)]],
                           device const void* x [[buffer(1)]],
                           device void* y [[buffer(2)]],
                           constant GemmParams& p [[buffer(3)]],
                           uint tgpig [[threadgroup_position_in_grid]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint k_vec = K & ~3u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const float* w_row = W + size_t(row) * K;

    for (uint k = tiisg * 4u; k < k_vec; k += 32u * 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(w_row + k);
        GEMV_BATCH_ACC_8(M, sum_a, sum_b, dot(wv, load_act4_f32(x, size_t(m) * K + k, x_f16)));
    }

    for (uint k = k_vec + tiisg; k < K; k += 32u) {
        const float wv = w_row[k];
        GEMV_BATCH_ACC_8(M, sum_a, sum_b, wv * load_act_f32(x, size_t(m) * K + k, x_f16));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_f16(device const half* W [[buffer(0)]],
                           device const void* x [[buffer(1)]],
                           device void* y [[buffer(2)]],
                           constant GemmParams& p [[buffer(3)]],
                           uint tgpig [[threadgroup_position_in_grid]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint k_vec = K & ~3u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const half* w_row = W + size_t(row) * K;

    for (uint k = tiisg * 4u; k < k_vec; k += 32u * 4u) {
        const float4 wv = float4(*reinterpret_cast<device const half4*>(w_row + k));
        GEMV_BATCH_ACC_8(M, sum_a, sum_b, dot(wv, load_act4_f32(x, size_t(m) * K + k, x_f16)));
    }

    for (uint k = k_vec + tiisg; k < K; k += 32u) {
        const float wv = float(w_row[k]);
        GEMV_BATCH_ACC_8(M, sum_a, sum_b, wv * load_act_f32(x, size_t(m) * K + k, x_f16));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_q8_0(device const block_q8_0* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK8_0;

    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    // M=1 decode: 4 rows per simdgroup, each row through the same per-row
    // helper as the general path (bit-identical arithmetic, shared x loads).
    if (M == 1u) {
        const uint row0 = row * 4u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const block_q8_0* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
#define Q8_ROW(ACC, R) \
            if (row0 + (R) < p.N) { \
                device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                (ACC) += gemv_batch_q8_0_exact(x, 0u, xk, x_f16, as_type<char4>(u0), \
                                              as_type<char4>(u1), float(b->d)); \
            }
            Q8_ROW(a0, 0u);
            Q8_ROW(a1, 1u);
            Q8_ROW(a2, 2u);
            Q8_ROW(a3, 3u);
#undef Q8_ROW
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (tiisg == 0u) {
            if (row0 + 0u < p.N) store_act_f32(y, row0 + 0u, a0, y_f16);
            if (row0 + 1u < p.N) store_act_f32(y, row0 + 1u, a1, y_f16);
            if (row0 + 2u < p.N) store_act_f32(y, row0 + 2u, a2, y_f16);
            if (row0 + 3u < p.N) store_act_f32(y, row0 + 3u, a3, y_f16);
        }
        return;
    }

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q8_0* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 8u) {
        device const block_q8_0* b = w_row + ib;
        const float d = float(b->d);
        device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
        const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
        const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16);
        const char4 q0 = as_type<char4>(u0);
        const char4 q1 = as_type<char4>(u1);
        const uint xk = ib * QK8_0 + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            gemv_batch_q8_0_exact(x, uint(m) * K, xk, x_f16, q0, q1, d));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_q4_k(device const block_q4_k* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    // Four rows per simdgroup: the same per-row arithmetic as before (same
    // block partition and helper), but each x slice is loaded once for four
    // output rows and four warps become one. This is what the dedicated M=1
    // GEMV already did; the batched kernel used to compute a single row per
    // simdgroup for Q4_K, which left it at ~34 GB/s against the ~60 GB/s
    // microbench ceiling (#160).
    //
    // Both mappings below inline the same helper into different shapes (a
    // float4 of four rows vs one scalar accumulator), and the verification
    // path must be bit-identical to the M=1 path. Pinning contraction off
    // makes both emit the same multiply/add sequence. Q4_K decode is
    // bandwidth-bound at M=1, so this does not cost its throughput (#194).
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    // Same per-lane block partition as the M=1 Q4_K kernel: 4 blocks in
    // flight, 8 threads per block, 16-byte weight reads.
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint ir = t8 >> 1;
    const uint il = (t8 & 1u) * 16u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    // M > 1: one row per simdgroup, the same shape as the Q5_K/Q6_K batch
    // path. The 4-row mapping that wins at M=1 (x shared across four rows,
    // near the bandwidth ceiling) carries four rows' worth of M token
    // accumulators at M > 1; measured per-token speedup over M=1 at M=5 was
    // only 1.05x for that mapping against 1.52x for the 1-row Q5_K path
    // (#194). The per-row arithmetic is unchanged (same helper, same block
    // partition), so a batched row stays bit-identical to M=1.
    if (M > 1u && M <= 5u) {
        const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
        if (row >= p.N) {
            return;
        }
        device const block_q4_k* w_row = W + size_t(row) * nb;
        float acc[8] = {};
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            device const block_q4_k* b = w_row + ib;
            const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
            const uint4 q = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            const uint base_x = ib * QK_K + ir * 64u + il;
#define Q4K_R1_TOKEN(MIDX) \
            if (M > (MIDX)) { \
                const Q4KX xv = q4k_load_x(x, uint(MIDX) * K + base_x, x_f16); \
                acc[MIDX] += q4k_block_dot_m1(hdr, q, sh, hi_ir, \
                    xv.lo0, xv.lo1, xv.lo2, xv.lo3, xv.hi0, xv.hi1, xv.hi2, xv.hi3, \
                    xv.sum_lo, xv.sum_hi); \
            }
            Q4K_R1_TOKEN(0)
            Q4K_R1_TOKEN(1)
            Q4K_R1_TOKEN(2)
            Q4K_R1_TOKEN(3)
            Q4K_R1_TOKEN(4)
            Q4K_R1_TOKEN(5)
            Q4K_R1_TOKEN(6)
            Q4K_R1_TOKEN(7)
#undef Q4K_R1_TOKEN
        }
        float4 sa = float4(acc[0], acc[1], acc[2], acc[3]);
        float4 sb = float4(acc[4], acc[5], acc[6], acc[7]);
        sa = simd_sum(sa);
        sb = simd_sum(sb);
        if (tiisg == 0u) {
            for (uint m = 0u; m < M; ++m) {
                store_act_f32(y, size_t(m) * p.N + row,
                              (m < 4u) ? sa[m] : sb[m - 4u], y_f16);
            }
        }
        return;
    }

    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }
    device const block_q4_k* w_row0 = W + size_t(row0) * nb;

    // 4 rows x up to 8 tokens of accumulators, indexed by literal constants
    // only (the token macro is unrolled), so they stay in registers.
    float acc[4][8] = {};

    // One x load per token, shared by all four rows.
#define Q4K_BATCH_TOKEN(MIDX) \
    if (M > (MIDX)) { \
        const Q4KX xv = q4k_load_x(x, uint(MIDX) * K + base_x, x_f16); \
        const float4 d = float4( \
            q4k_block_dot_m1(hdr0, q0, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3, \
                             xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi), \
            q4k_block_dot_m1(hdr1, q1, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3, \
                             xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi), \
            q4k_block_dot_m1(hdr2, q2, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3, \
                             xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi), \
            q4k_block_dot_m1(hdr3, q3, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3, \
                             xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi)); \
        acc[0][MIDX] += d.x; \
        acc[1][MIDX] += d.y; \
        acc[2][MIDX] += d.z; \
        acc[3][MIDX] += d.w; \
    }
#define Q4K_BATCH_TOKENS() \
    Q4K_BATCH_TOKEN(0) \
    Q4K_BATCH_TOKEN(1) \
    Q4K_BATCH_TOKEN(2) \
    Q4K_BATCH_TOKEN(3) \
    Q4K_BATCH_TOKEN(4) \
    Q4K_BATCH_TOKEN(5) \
    Q4K_BATCH_TOKEN(6) \
    Q4K_BATCH_TOKEN(7)

    if (row0 + 4u <= p.N) {
        // Full rows: no per-block bounds checks.
        uint4 hdr0, hdr1, hdr2, hdr3, q0, q1, q2, q3;
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            {
                device const block_q4_k* b = w_row0 + ib;
                hdr0 = *reinterpret_cast<device const uint4*>(b);
                q0 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            {
                device const block_q4_k* b = w_row0 + nb + ib;
                hdr1 = *reinterpret_cast<device const uint4*>(b);
                q1 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            {
                device const block_q4_k* b = w_row0 + 2u * nb + ib;
                hdr2 = *reinterpret_cast<device const uint4*>(b);
                q2 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            {
                device const block_q4_k* b = w_row0 + 3u * nb + ib;
                hdr3 = *reinterpret_cast<device const uint4*>(b);
                q3 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            const uint base_x = ib * QK_K + ir * 64u + il;
            Q4K_BATCH_TOKENS()
        }
    } else {
        // Tail threadgroup: rows past N read zeros and are not stored.
        uint4 hdr0, hdr1, hdr2, hdr3, q0, q1, q2, q3;
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            hdr0 = 0; hdr1 = 0; hdr2 = 0; hdr3 = 0;
            q0 = 0; q1 = 0; q2 = 0; q3 = 0;
            if (row0 + 0u < p.N) {
                device const block_q4_k* b = w_row0 + ib;
                hdr0 = *reinterpret_cast<device const uint4*>(b);
                q0 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            if (row0 + 1u < p.N) {
                device const block_q4_k* b = w_row0 + nb + ib;
                hdr1 = *reinterpret_cast<device const uint4*>(b);
                q1 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            if (row0 + 2u < p.N) {
                device const block_q4_k* b = w_row0 + 2u * nb + ib;
                hdr2 = *reinterpret_cast<device const uint4*>(b);
                q2 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            if (row0 + 3u < p.N) {
                device const block_q4_k* b = w_row0 + 3u * nb + ib;
                hdr3 = *reinterpret_cast<device const uint4*>(b);
                q3 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
            }
            const uint base_x = ib * QK_K + ir * 64u + il;
            Q4K_BATCH_TOKENS()
        }
    }
#undef Q4K_BATCH_TOKENS
#undef Q4K_BATCH_TOKEN

    // Reduce and store one row at a time. The store is guarded: with four rows
    // per simdgroup the last threadgroup can have rows past N.
#define Q4K_BATCH_STORE_ROW(R) \
    { \
        float4 sa = float4(acc[R][0], acc[R][1], acc[R][2], acc[R][3]); \
        float4 sb = float4(acc[R][4], acc[R][5], acc[R][6], acc[R][7]); \
        sa = simd_sum(sa); \
        sb = simd_sum(sb); \
        if (tiisg == 0u && row0 + (R) < p.N) { \
            for (uint m = 0u; m < M; ++m) { \
                store_act_f32(y, size_t(m) * p.N + row0 + (R), \
                              (m < 4u) ? sa[m] : sb[m - 4u], y_f16); \
            } \
        } \
    }
    Q4K_BATCH_STORE_ROW(0)
    Q4K_BATCH_STORE_ROW(1)
    Q4K_BATCH_STORE_ROW(2)
    Q4K_BATCH_STORE_ROW(3)
#undef Q4K_BATCH_STORE_ROW
}

kernel void gemv_batch_q5_k(device const block_q5_k* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ir = t16 >> 2;
    const uint il = (t16 & 3u) * 8u;
    const uint sh0 = 2u * ir;
    const uint sh1 = 2u * ir + 1u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    // M=1 decode: 4 rows per simdgroup, each row through the same per-row
    // helper as the general path (bit-identical arithmetic, shared x loads).
    if (M == 1u) {
        const uint row0 = row * 4u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const block_q5_k* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 2u) {
            const uint base_x = ib * QK_K + ir * 64u + il;
            const Q5KX xv = q5k_load_x(x, base_x, x_f16);
#define Q5K_ROW(ACC, R) \
            if (row0 + (R) < p.N) { \
                device const block_q5_k* b = w0 + size_t(R) * nb + ib; \
                const float2 dd = float2(*reinterpret_cast<device const half2*>(b)); \
                device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales); \
                const uint32_t km0 = s32[0], km1 = s32[1], km2 = s32[2]; \
                const uint32_t lo = (km2 >> sh) & 0xFFFFu; \
                const uint32_t hi0 = (km0 >> sh) & 0xFFFFu; \
                const uint32_t hi1 = (km1 >> sh) & 0xFFFFu; \
                const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir)); \
                const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir)); \
                const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir)); \
                const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir)); \
                const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 32u * ir + il); \
                const uint2 h64 = *reinterpret_cast<device const uint2*>(b->qh + il); \
                const uchar4 q0 = as_type<uchar4>(q64.x); \
                const uchar4 q1 = as_type<uchar4>(q64.y); \
                const uchar4 hm0 = as_type<uchar4>(h64.x); \
                const uchar4 hm1 = as_type<uchar4>(h64.y); \
                const float4 q_lo0 = float4((q0 & 0x0Fu) | (((hm0 >> sh0) & 1u) << 4)); \
                const float4 q_lo1 = float4((q1 & 0x0Fu) | (((hm1 >> sh0) & 1u) << 4)); \
                const float4 q_hi0 = float4((q0 >> 4)    | (((hm0 >> sh1) & 1u) << 4)); \
                const float4 q_hi1 = float4((q1 >> 4)    | (((hm1 >> sh1) & 1u) << 4)); \
                const float dot_lo = dot(q_lo0, xv.lo0) + dot(q_lo1, xv.lo1); \
                const float dot_hi = dot(q_hi0, xv.hi0) + dot(q_hi1, xv.hi1); \
                (ACC) += dd.x * (sc0 * dot_lo + sc1 * dot_hi) \
                       - dd.y * (m0 * xv.sum_lo + m1 * xv.sum_hi); \
            }
            Q5K_ROW(a0, 0u);
            Q5K_ROW(a1, 1u);
            Q5K_ROW(a2, 2u);
            Q5K_ROW(a3, 3u);
#undef Q5K_ROW
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (tiisg == 0u) {
            if (row0 + 0u < p.N) store_act_f32(y, row0 + 0u, a0, y_f16);
            if (row0 + 1u < p.N) store_act_f32(y, row0 + 1u, a1, y_f16);
            if (row0 + 2u < p.N) store_act_f32(y, row0 + 2u, a2, y_f16);
            if (row0 + 3u < p.N) store_act_f32(y, row0 + 3u, a3, y_f16);
        }
        return;
    }

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q5_k* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        device const block_q5_k* b = w_row + ib;
        const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
        device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
        const uint32_t km0 = s32[0], km1 = s32[1], km2 = s32[2];
        const uint32_t lo = (km2 >> sh) & 0xFFFFu;
        const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
        const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
        const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
        const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
        const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
        const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

        const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 32u * ir + il);
        const uint2 h64 = *reinterpret_cast<device const uint2*>(b->qh + il);
        const uchar4 q0 = as_type<uchar4>(q64.x);
        const uchar4 q1 = as_type<uchar4>(q64.y);
        const uchar4 hm0 = as_type<uchar4>(h64.x);
        const uchar4 hm1 = as_type<uchar4>(h64.y);

        const float4 q_lo0 = float4((q0 & 0x0Fu) | (((hm0 >> sh0) & 1u) << 4));
        const float4 q_lo1 = float4((q1 & 0x0Fu) | (((hm1 >> sh0) & 1u) << 4));
        const float4 q_hi0 = float4((q0 >> 4)    | (((hm0 >> sh1) & 1u) << 4));
        const float4 q_hi1 = float4((q1 >> 4)    | (((hm1 >> sh1) & 1u) << 4));

        const uint base_x = ib * QK_K + ir * 64u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            gemv_batch_q5_k_exact(x, uint(m) * K, base_x, x_f16, q_lo0, q_lo1,
                                  q_hi0, q_hi1, dd, sc0, sc1, m0, m1));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_q6_k(device const block_q6_k* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint half_idx = t16 >> 3;
    const uint il = (t16 & 7u) * 4u;
    const uint is = il >> 4;

    // M=1 decode: 4 rows per simdgroup. Each row calls the same per-row helper
    // as the general path; the identical x loads are commoned up by the
    // compiler, so the arithmetic is bit-identical for any M.
    if (M == 1u) {
        const uint row0 = row * 4u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const block_q6_k* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 2u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
#define Q6K_ROW(ACC, R) \
            if (row0 + (R) < p.N) { \
                device const block_q6_k* b = w0 + size_t(R) * nb + ib; \
                device const uint8_t* ql = b->ql + 64u * half_idx + il; \
                device const uint8_t* qh = b->qh + 32u * half_idx + il; \
                device const int8_t* sc = b->scales + 8u * half_idx + is; \
                const uchar4 ql0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql)); \
                const uchar4 ql1 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql + 32u)); \
                const uchar4 qh0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(qh)); \
                const float d = float(b->d); \
                const float4 q1 = float4(int4((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32); \
                const float4 q2 = float4(int4((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32); \
                const float4 q3 = float4(int4((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32); \
                const float4 q4 = float4(int4((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32); \
                (ACC) += gemv_batch_q6_k_exact(x, 0u, base_x, x_f16, q1, q2, q3, q4, \
                                              d, float(sc[0]), float(sc[2]), float(sc[4]), float(sc[6])); \
            }
            Q6K_ROW(a0, 0u);
            Q6K_ROW(a1, 1u);
            Q6K_ROW(a2, 2u);
            Q6K_ROW(a3, 3u);
#undef Q6K_ROW
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (tiisg == 0u) {
            if (row0 + 0u < p.N) store_act_f32(y, row0 + 0u, a0, y_f16);
            if (row0 + 1u < p.N) store_act_f32(y, row0 + 1u, a1, y_f16);
            if (row0 + 2u < p.N) store_act_f32(y, row0 + 2u, a2, y_f16);
            if (row0 + 3u < p.N) store_act_f32(y, row0 + 3u, a3, y_f16);
        }
        return;
    }

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q6_k* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        device const block_q6_k* b = w_row + ib;
        device const uint8_t* ql = b->ql + 64u * half_idx + il;
        device const uint8_t* qh = b->qh + 32u * half_idx + il;
        device const int8_t* sc = b->scales + 8u * half_idx + is;

        const uchar4 ql0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql));
        const uchar4 ql1 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql + 32u));
        const uchar4 qh0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(qh));

        const float d = float(b->d);
        const float4 q1 = float4(int4((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
        const float4 q2 = float4(int4((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
        const float4 q3 = float4(int4((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
        const float4 q4 = float4(int4((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);

        const uint base_x = ib * QK_K + half_idx * 128u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            gemv_batch_q6_k_exact(x, uint(m) * K, base_x, x_f16, q1, q2, q3, q4,
                                  d, float(sc[0]), float(sc[2]), float(sc[4]),
                                  float(sc[6])));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

// One row's IQ4_XS contribution for the 8 low + 8 high elements a lane owns.
// Verbatim arithmetic from the dedicated M=1 GEMV kernel (10_gemv.metal,
// iq4xs_block_dot): same per-lane partition, lookup and dot association, so a
// batched row is bit-identical to a single-row decode for every M.
inline float iq4xs_batch_block_dot(uint2 hdr, uint2 q64, uint ib_sub,
                             half4 x_lo0, half4 x_lo1, half4 x_hi0, half4 x_hi1) {
    const float d = float(as_type<half2>(hdr.x).x);
    const uint scales_h = hdr.x >> 16;
    const uint scales_l = hdr.y;
    const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
    const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
    const int ls = int(low4 | (high2 << 4)) - 32;
    const float dl = d * float(ls);

    const uchar4 q0 = as_type<uchar4>(q64.x);
    const uchar4 q1 = as_type<uchar4>(q64.y);
    const float4 w_lo0 = float4(kvalues_iq4nl_f[q0.x & 0x0Fu], kvalues_iq4nl_f[q0.y & 0x0Fu], kvalues_iq4nl_f[q0.z & 0x0Fu], kvalues_iq4nl_f[q0.w & 0x0Fu]);
    const float4 w_lo1 = float4(kvalues_iq4nl_f[q1.x & 0x0Fu], kvalues_iq4nl_f[q1.y & 0x0Fu], kvalues_iq4nl_f[q1.z & 0x0Fu], kvalues_iq4nl_f[q1.w & 0x0Fu]);
    const float4 w_hi0 = float4(kvalues_iq4nl_f[q0.x >> 4],    kvalues_iq4nl_f[q0.y >> 4],    kvalues_iq4nl_f[q0.z >> 4],    kvalues_iq4nl_f[q0.w >> 4]);
    const float4 w_hi1 = float4(kvalues_iq4nl_f[q1.x >> 4],    kvalues_iq4nl_f[q1.y >> 4],    kvalues_iq4nl_f[q1.z >> 4],    kvalues_iq4nl_f[q1.w >> 4]);
    return dl * (dot(w_lo0, float4(x_lo0)) + dot(w_lo1, float4(x_lo1))
               + dot(w_hi0, float4(x_hi0)) + dot(w_hi1, float4(x_hi1)));
}

inline void iq4xs_load_x(device const void* x, uint idx, bool x_f16,
                         thread half4& x_lo0, thread half4& x_lo1,
                         thread half4& x_hi0, thread half4& x_hi1) {
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + idx;
        const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
        const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
        x_lo0 = as_type<half4>(vlo.xy);
        x_lo1 = as_type<half4>(vlo.zw);
        x_hi0 = as_type<half4>(vhi.xy);
        x_hi1 = as_type<half4>(vhi.zw);
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + idx;
        x_lo0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
        x_lo1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
        x_hi0 = half4(*reinterpret_cast<device const float4*>(xf + 16u));
        x_hi1 = half4(*reinterpret_cast<device const float4*>(xf + 20u));
    }
}

// Four rows per simdgroup, 16 threads per block, two blocks in flight, two
// simdgroups per threadgroup: the same partition as the dedicated M=1 IQ4_XS
// kernel. Sharing each x slice across four rows is what lifts the decode path
// from ~36 GB/s (one row per simdgroup) toward that kernel's ~62 GB/s (#40).
// A previous 4-row attempt regressed to ~18 GB/s; this one keeps the dedicated
// kernel's exact per-lane mapping and scalar M=1 accumulators.
kernel void gemv_batch_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device void* y [[buffer(2)]],
                              constant GemmParams& p [[buffer(3)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * 2u + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    device const block_iq4_xs* w_row0 = W + size_t(row0) * nb;

    if (M == 1u) {
        // Mirrors the dedicated kernel: x loaded once per block, four rows
        // streamed through the same block dot. The full-row path has no
        // per-row bounds checks, exactly like the dedicated kernel's
        // `nr == GEMV_NR` branch.
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#define IQ4XS_ROW_FULL(ACC, R) \
        { \
            device const block_iq4_xs* b = w_row0 + size_t(R) * nb + ib; \
            const uint2 hdr = *reinterpret_cast<device const uint2*>(b); \
            const uint2 q = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il); \
            (ACC) += iq4xs_batch_block_dot(hdr, q, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1); \
        }
#define IQ4XS_ROW_TAIL(ACC, R) \
        if (row0 + (R) < p.N) { IQ4XS_ROW_FULL(ACC, R) }
        if (row0 + 4u <= p.N) {
            for (uint ib = ib_local; ib < nb; ib += 2u) {
                half4 x_lo0, x_lo1, x_hi0, x_hi1;
                iq4xs_load_x(x, ib * QK_K + ib_sub * 32u + il, x_f16,
                             x_lo0, x_lo1, x_hi0, x_hi1);
                IQ4XS_ROW_FULL(a0, 0u)
                IQ4XS_ROW_FULL(a1, 1u)
                IQ4XS_ROW_FULL(a2, 2u)
                IQ4XS_ROW_FULL(a3, 3u)
            }
        } else {
            for (uint ib = ib_local; ib < nb; ib += 2u) {
                half4 x_lo0, x_lo1, x_hi0, x_hi1;
                iq4xs_load_x(x, ib * QK_K + ib_sub * 32u + il, x_f16,
                             x_lo0, x_lo1, x_hi0, x_hi1);
                IQ4XS_ROW_TAIL(a0, 0u)
                IQ4XS_ROW_TAIL(a1, 1u)
                IQ4XS_ROW_TAIL(a2, 2u)
                IQ4XS_ROW_TAIL(a3, 3u)
            }
        }
#undef IQ4XS_ROW_TAIL
#undef IQ4XS_ROW_FULL
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (tiisg == 0u) {
            if (row0 + 0u < p.N) store_act_f32(y, row0 + 0u, a0, y_f16);
            if (row0 + 1u < p.N) store_act_f32(y, row0 + 1u, a1, y_f16);
            if (row0 + 2u < p.N) store_act_f32(y, row0 + 2u, a2, y_f16);
            if (row0 + 3u < p.N) store_act_f32(y, row0 + 3u, a3, y_f16);
        }
        return;
    }

    // M > 1: load each row's packed weights once, then reuse them across all M
    // tokens. Per-row arithmetic and block order are identical to the M=1 path.
    float acc[4][8] = {};
    for (uint ib = ib_local; ib < nb; ib += 2u) {
        uint2 hdr0 = 0, hdr1 = 0, hdr2 = 0, hdr3 = 0;
        uint2 q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (row0 + 0u < p.N) { device const block_iq4_xs* b = w_row0 + ib; hdr0 = *reinterpret_cast<device const uint2*>(b); q0 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il); }
        if (row0 + 1u < p.N) { device const block_iq4_xs* b = w_row0 + nb + ib; hdr1 = *reinterpret_cast<device const uint2*>(b); q1 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il); }
        if (row0 + 2u < p.N) { device const block_iq4_xs* b = w_row0 + 2u * nb + ib; hdr2 = *reinterpret_cast<device const uint2*>(b); q2 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il); }
        if (row0 + 3u < p.N) { device const block_iq4_xs* b = w_row0 + 3u * nb + ib; hdr3 = *reinterpret_cast<device const uint2*>(b); q3 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il); }

        const uint base_x = ib * QK_K + ib_sub * 32u + il;
#define IQ4XS_BATCH_TOKEN(MIDX) \
        if (M > (MIDX)) { \
            half4 x_lo0, x_lo1, x_hi0, x_hi1; \
            iq4xs_load_x(x, size_t(MIDX) * K + base_x, x_f16, x_lo0, x_lo1, x_hi0, x_hi1); \
            acc[0][MIDX] += iq4xs_batch_block_dot(hdr0, q0, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1); \
            acc[1][MIDX] += iq4xs_batch_block_dot(hdr1, q1, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1); \
            acc[2][MIDX] += iq4xs_batch_block_dot(hdr2, q2, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1); \
            acc[3][MIDX] += iq4xs_batch_block_dot(hdr3, q3, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1); \
        }
        IQ4XS_BATCH_TOKEN(0)
        IQ4XS_BATCH_TOKEN(1)
        IQ4XS_BATCH_TOKEN(2)
        IQ4XS_BATCH_TOKEN(3)
        IQ4XS_BATCH_TOKEN(4)
        IQ4XS_BATCH_TOKEN(5)
        IQ4XS_BATCH_TOKEN(6)
        IQ4XS_BATCH_TOKEN(7)
#undef IQ4XS_BATCH_TOKEN
    }

#define IQ4XS_BATCH_STORE_ROW(R) \
    { \
        float4 sa = float4(acc[R][0], acc[R][1], acc[R][2], acc[R][3]); \
        float4 sb = float4(acc[R][4], acc[R][5], acc[R][6], acc[R][7]); \
        sa = simd_sum(sa); \
        sb = simd_sum(sb); \
        if (tiisg == 0u && row0 + (R) < p.N) { \
            for (uint m = 0u; m < M; ++m) { \
                store_act_f32(y, size_t(m) * p.N + row0 + (R), \
                              (m < 4u) ? sa[m] : sb[m - 4u], y_f16); \
            } \
        } \
    }
    IQ4XS_BATCH_STORE_ROW(0)
    IQ4XS_BATCH_STORE_ROW(1)
    IQ4XS_BATCH_STORE_ROW(2)
    IQ4XS_BATCH_STORE_ROW(3)
#undef IQ4XS_BATCH_STORE_ROW
}

kernel void gemv_batch_iq4_nl(device const block_iq4_nl* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device void* y [[buffer(2)]],
                              constant GemmParams& p [[buffer(3)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK8_0;

    const uint ib_step = tiisg >> 2;
    const uint il = (tiisg & 3u) * 4u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_iq4_nl* w_row = W + size_t(row) * nb;

    for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
        const uint ib = ib0 + ib_step;
        if (ib < nb) {
            device const block_iq4_nl* b = w_row + ib;
            const float d = float(b->d);
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
            const uchar4 q = as_type<uchar4>(uint32_t(q16[0]) | (uint32_t(q16[1]) << 16));
            const float4 w_lo = d * float4(kvalues_iq4nl_f[q.x & 0x0Fu], kvalues_iq4nl_f[q.y & 0x0Fu], kvalues_iq4nl_f[q.z & 0x0Fu], kvalues_iq4nl_f[q.w & 0x0Fu]);
            const float4 w_hi = d * float4(kvalues_iq4nl_f[q.x >> 4],    kvalues_iq4nl_f[q.y >> 4],    kvalues_iq4nl_f[q.z >> 4],    kvalues_iq4nl_f[q.w >> 4]);

            const uint base_x = ib * QK8_0 + il;
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                dot(w_lo, load_act4_f32(x, size_t(m) * K + base_x +  0u, x_f16)) +
                dot(w_hi, load_act4_f32(x, size_t(m) * K + base_x + 16u, x_f16)));
        }
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_iq3_s(device const block_iq3_s* W [[buffer(0)]],
                             device const void* x [[buffer(1)]],
                             device void* y [[buffer(2)]],
                             constant GemmParams& p [[buffer(3)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             uint tiisg [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_sub = tiisg >> 2;
    const uint l = tiisg & 3u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_iq3_s* w_row = W + size_t(row) * nb;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_iq3_s* b = w_row + ib;
        const uint8_t s_byte = b->scales[ib_sub >> 1];
        const uint s4 = (s_byte >> (4u * (ib_sub & 1u))) & 0x0Fu;
        const float db = float(b->d) * float(1u + 2u * s4);

        const uint qh_byte = b->qh[ib_sub];
        const uint qs_off = ib_sub * 8u + 2u * l;
        const uint idx1 = uint(b->qs[qs_off + 0u]) | ((qh_byte << (8u - 2u * l)) & 256u);
        const uint idx2 = uint(b->qs[qs_off + 1u]) | ((qh_byte << (7u - 2u * l)) & 256u);
        const uint32_t g1 = iq3s_grid[idx1];
        const uint32_t g2 = iq3s_grid[idx2];
        const uint sign_byte = b->signs[ib_sub * 4u + l];

        const float4 w1 = db * float4(
            float((g1 >>  0) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 0) & 1u)),
            float((g1 >>  8) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 1) & 1u)),
            float((g1 >> 16) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 2) & 1u)),
            float((g1 >> 24) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 3) & 1u)));
        const float4 w2 = db * float4(
            float((g2 >>  0) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 4) & 1u)),
            float((g2 >>  8) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 5) & 1u)),
            float((g2 >> 16) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 6) & 1u)),
            float((g2 >> 24) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 7) & 1u)));

        const uint base_x = ib * QK_K + ib_sub * 32u + l * 8u;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w1, load_act4_f32(x, size_t(m) * K + base_x + 0u, x_f16)) +
            dot(w2, load_act4_f32(x, size_t(m) * K + base_x + 4u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

// ---------------------------------------------------------------------------
// Same-input multi-projection decode GEMV (M == 1 only).
// ---------------------------------------------------------------------------

inline uint gemv_multi_proj(uint idx, constant GemvMultiParams& p) {
    uint proj = 0u;
    if (p.n_proj > 1u && idx >= p.proj_start[1]) proj = 1u;
    if (p.n_proj > 2u && idx >= p.proj_start[2]) proj = 2u;
    if (p.n_proj > 3u && idx >= p.proj_start[3]) proj = 3u;
    return proj;
}

kernel void gemv_multi_q8_0(device const block_q8_0* W0 [[buffer(0)]],
                           device const block_q8_0* W1 [[buffer(1)]],
                           device const block_q8_0* W2 [[buffer(2)]],
                           device const block_q8_0* W3 [[buffer(3)]],
                           device const void* x [[buffer(4)]],
                           device void* Y0 [[buffer(5)]],
                           device void* Y1 [[buffer(6)]],
                           device void* Y2 [[buffer(7)]],
                           device void* Y3 [[buffer(8)]],
                           constant GemvMultiParams& p [[buffer(9)]],
                           uint tgpig [[threadgroup_position_in_grid]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gb = tgpig * GEMV_BATCH_NSG + sgitg;  // 4-row block index
    const uint proj = gemv_multi_proj(gb, p);
    if (proj >= p.n_proj) {
        return;
    }
    const uint N = p.proj_n[proj];
    const uint row0 = (gb - p.proj_start[proj]) * 4u;
    if (row0 >= N) {
        return;
    }

    device const block_q8_0* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint K = p.K;
    const uint nb = K / QK8_0;

    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        const uint xk = ib * QK8_0 + il;
#define Q8_MULTI_ROW(ACC, R) \
        if (row0 + (R) < N) { \
            device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
            const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
            const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
            (ACC) += gemv_batch_q8_0_exact(x, 0u, xk, x_f16, as_type<char4>(u0), \
                                          as_type<char4>(u1), float(b->d)); \
        }
        Q8_MULTI_ROW(a0, 0u);
        Q8_MULTI_ROW(a1, 1u);
        Q8_MULTI_ROW(a2, 2u);
        Q8_MULTI_ROW(a3, 3u);
#undef Q8_MULTI_ROW
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        if (row0 + 0u < N) store_act_f32(y, row0 + 0u, a0, y_f16);
        if (row0 + 1u < N) store_act_f32(y, row0 + 1u, a1, y_f16);
        if (row0 + 2u < N) store_act_f32(y, row0 + 2u, a2, y_f16);
        if (row0 + 3u < N) store_act_f32(y, row0 + 3u, a3, y_f16);
    }
}

kernel void gemv_multi_iq4_xs(device const block_iq4_xs* W0 [[buffer(0)]],
                             device const block_iq4_xs* W1 [[buffer(1)]],
                             device const block_iq4_xs* W2 [[buffer(2)]],
                             device const block_iq4_xs* W3 [[buffer(3)]],
                             device const void* x [[buffer(4)]],
                             device void* Y0 [[buffer(5)]],
                             device void* Y1 [[buffer(6)]],
                             device void* Y2 [[buffer(7)]],
                             device void* Y3 [[buffer(8)]],
                             constant GemvMultiParams& p [[buffer(9)]],
                             uint tgpig [[threadgroup_position_in_grid]],
                             uint tiisg [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gr = tgpig * GEMV_BATCH_NSG + sgitg;  // one row per simdgroup
    const uint proj = gemv_multi_proj(gr, p);
    if (proj >= p.n_proj) {
        return;
    }
    const uint N = p.proj_n[proj];
    const uint row = gr - p.proj_start[proj];
    if (row >= N) {
        return;
    }

    device const block_iq4_xs* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint K = p.K;
    const uint nb = K / QK_K;

    // Same per-lane partition and block dot as the single-projection decode
    // path, so a fused projection is bit-identical to encoding it alone.
    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    float a0 = 0.0f;
    device const block_iq4_xs* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        half4 x_lo0, x_lo1, x_hi0, x_hi1;
        iq4xs_load_x(x, ib * QK_K + ib_sub * 32u + il, x_f16,
                     x_lo0, x_lo1, x_hi0, x_hi1);
        device const block_iq4_xs* b = w_row + ib;
        const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
        const uint2 q = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
        a0 += iq4xs_batch_block_dot(hdr, q, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1);
    }

    a0 = simd_sum(a0);
    if (tiisg == 0u) {
        store_act_f32(y, row, a0, y_f16);
    }
}
