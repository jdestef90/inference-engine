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

inline void gemv_store_or_add_f32(device void* y, size_t idx, float val,
                                  bool y_f16, bool add_to_y) {
    if (add_to_y) {
        val += load_act_f32(y, idx, y_f16);
    }
    store_act_f32(y, idx, val, y_f16);
}

#define GEMV_BATCH_STORE_8_ADD(Y_BUF, M_VAL, N_VAL, ROW_IDX, SUM_A, SUM_B, Y_F16, ADD_TO_Y) \
    (SUM_A) = simd_sum(SUM_A); \
    (SUM_B) = simd_sum(SUM_B); \
    if (tiisg == 0u) { \
        for (uint m = 0u; m < (M_VAL); ++m) { \
            gemv_store_or_add_f32((Y_BUF), size_t(m) * (N_VAL) + (ROW_IDX), \
                                  (m < 4u) ? (SUM_A)[m] : (SUM_B)[m - 4u], (Y_F16), (ADD_TO_Y)); \
        } \
    }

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
    const float dot_hi = dot(float4(q0 & 0xF0u), float4(x_hi0)) + dot(float4(q1 & 0xF0u), float4(x_hi1))
                       + dot(float4(q2 & 0xF0u), float4(x_hi2)) + dot(float4(q3 & 0xF0u), float4(x_hi3));

    return dd.x * (sc0 * dot_lo + (sc1 * 0.0625f) * dot_hi) - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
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

kernel void gemv_batch_q4_0(device const block_q4_0* W [[buffer(0)]],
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
    const uint nb = K / QK4_0;

    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q4_0* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 8u) {
        device const block_q4_0* b = w_row + ib;
        float4 w0, w1;
        dequant_q4_0_8(b, il, w0, w1);
        const uint xk = ib * QK4_0 + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w0, load_act4_f32(x, uint(m) * K + xk + 0u, x_f16)) +
            dot(w1, load_act4_f32(x, uint(m) * K + xk + 4u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_q5_0(device const block_q5_0* W [[buffer(0)]],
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
    const uint nb = K / QK5_0;

    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q5_0* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 8u) {
        device const block_q5_0* b = w_row + ib;
        float4 w0, w1;
        dequant_q5_0_8(b, il, w0, w1);
        const uint xk = ib * QK5_0 + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w0, load_act4_f32(x, uint(m) * K + xk + 0u, x_f16)) +
            dot(w1, load_act4_f32(x, uint(m) * K + xk + 4u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

// Dedicated per-M-band Q8_0 batch GEMV entry points so each pipeline gets its
// exact register allocation without cross-branch occupancy pollution (#349).
// All 4 entry points use 4 rows per simdgroup (16 rows/TG, 128 threads/TG).

kernel void gemv_batch_q8_0_m1(device const block_q8_0* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    if (row0 + 4u <= p.N) {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            float4 xv0, xv1;
            if (x_f16) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const half*>(x) + xk);
                xv0 = float4(as_type<half4>(xv.xy));
                xv1 = float4(as_type<half4>(xv.zw));
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + xk;
                xv0 = *reinterpret_cast<device const float4*>(xf + 0u);
                xv1 = *reinterpret_cast<device const float4*>(xf + 4u);
            }
#define Q8_ROW_FULL(ACC, R) \
            { \
                device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                (ACC) += float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) + \
                                        dot(float4(as_type<char4>(u1)), xv1)); \
            }
            Q8_ROW_FULL(a0, 0u);
            Q8_ROW_FULL(a1, 1u);
            Q8_ROW_FULL(a2, 2u);
            Q8_ROW_FULL(a3, 3u);
#undef Q8_ROW_FULL
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            float4 xv0, xv1;
            if (x_f16) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const half*>(x) + xk);
                xv0 = float4(as_type<half4>(xv.xy));
                xv1 = float4(as_type<half4>(xv.zw));
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + xk;
                xv0 = *reinterpret_cast<device const float4*>(xf + 0u);
                xv1 = *reinterpret_cast<device const float4*>(xf + 4u);
            }
#define Q8_ROW_TAIL(ACC, R) \
            if (row0 + (R) < p.N) { \
                device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                (ACC) += float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) + \
                                        dot(float4(as_type<char4>(u1)), xv1)); \
            }
            Q8_ROW_TAIL(a0, 0u);
            Q8_ROW_TAIL(a1, 1u);
            Q8_ROW_TAIL(a2, 2u);
            Q8_ROW_TAIL(a3, 3u);
#undef Q8_ROW_TAIL
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        if (row0 + 0u < p.N) gemv_store_or_add_f32(y, row0 + 0u, a0, y_f16, add_to_y);
        if (row0 + 1u < p.N) gemv_store_or_add_f32(y, row0 + 1u, a1, y_f16, add_to_y);
        if (row0 + 2u < p.N) gemv_store_or_add_f32(y, row0 + 2u, a2, y_f16, add_to_y);
        if (row0 + 3u < p.N) gemv_store_or_add_f32(y, row0 + 3u, a3, y_f16, add_to_y);
    }
}

// M=2..4: 4 rows/SG with float4 accumulators (16 acc + 16 half4 weight regs).
kernel void gemv_batch_q8_0_m4(device const block_q8_0* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 4u);
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    const bool full4 = (row0 + 4u <= p.N);
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        half4 w0a = half4(0), w0b = half4(0), w1a = half4(0), w1b = half4(0);
        half4 w2a = half4(0), w2b = half4(0), w3a = half4(0), w3b = half4(0);
#define Q8_LOAD_HALF(D, WA, WB, R) \
        { \
            device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
            (D) = float(b->d); \
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
            const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
            const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
            (WA) = half4(as_type<char4>(u0)); \
            (WB) = half4(as_type<char4>(u1)); \
        }
        if (full4) {
            Q8_LOAD_HALF(d0, w0a, w0b, 0u);
            Q8_LOAD_HALF(d1, w1a, w1b, 1u);
            Q8_LOAD_HALF(d2, w2a, w2b, 2u);
            Q8_LOAD_HALF(d3, w3a, w3b, 3u);
        } else {
            if (row0 + 0u < p.N) Q8_LOAD_HALF(d0, w0a, w0b, 0u);
            if (row0 + 1u < p.N) Q8_LOAD_HALF(d1, w1a, w1b, 1u);
            if (row0 + 2u < p.N) Q8_LOAD_HALF(d2, w2a, w2b, 2u);
            if (row0 + 3u < p.N) Q8_LOAD_HALF(d3, w3a, w3b, 3u);
        }
#undef Q8_LOAD_HALF
        const uint xk = ib * QK8_0 + il;
#define Q8_M4_TOK(MIDX, COMP) \
        if (M > (MIDX)) { \
            const uint xidx = uint(MIDX) * K + xk; \
            if (x_f16) { \
                const uint4 xv = *reinterpret_cast<device const uint4*>( \
                    reinterpret_cast<device const half*>(x) + xidx); \
                const float4 xv0 = float4(as_type<half4>(xv.xy)); \
                const float4 xv1 = float4(as_type<half4>(xv.zw)); \
                a0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                a1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                a2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                a3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } else { \
                device const float* xf = reinterpret_cast<device const float*>(x) + xidx; \
                const float4 xv0 = *reinterpret_cast<device const float4*>(xf + 0u); \
                const float4 xv1 = *reinterpret_cast<device const float4*>(xf + 4u); \
                a0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                a1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                a2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                a3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } \
        }
        Q8_M4_TOK(0u, x);
        Q8_M4_TOK(1u, y);
        Q8_M4_TOK(2u, z);
        Q8_M4_TOK(3u, w);
#undef Q8_M4_TOK
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
#define Q8_STORE_M4(ACC, R) \
        if (row0 + (R) < p.N) { \
            gemv_store_or_add_f32(y, size_t(0u) * p.N + row0 + (R), (ACC).x, y_f16, add_to_y); \
            if (M > 1u) gemv_store_or_add_f32(y, size_t(1u) * p.N + row0 + (R), (ACC).y, y_f16, add_to_y); \
            if (M > 2u) gemv_store_or_add_f32(y, size_t(2u) * p.N + row0 + (R), (ACC).z, y_f16, add_to_y); \
            if (M > 3u) gemv_store_or_add_f32(y, size_t(3u) * p.N + row0 + (R), (ACC).w, y_f16, add_to_y); \
        }
        Q8_STORE_M4(a0, 0u);
        Q8_STORE_M4(a1, 1u);
        Q8_STORE_M4(a2, 2u);
        Q8_STORE_M4(a3, 3u);
#undef Q8_STORE_M4
    }
}

// M=5: 4 rows/SG with float4 + scalar accumulators (20 acc + 16 half4 regs).
kernel void gemv_batch_q8_0_m5(device const block_q8_0* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a0_4 = 0.0f, a1_4 = 0.0f, a2_4 = 0.0f, a3_4 = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    const bool full4 = (row0 + 4u <= p.N);
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        half4 w0a = half4(0), w0b = half4(0), w1a = half4(0), w1b = half4(0);
        half4 w2a = half4(0), w2b = half4(0), w3a = half4(0), w3b = half4(0);
#define Q8_LOAD_HALF5(D, WA, WB, R) \
        { \
            device const block_q8_0* blk = w0 + size_t(R) * nb + ib; \
            (D) = float(blk->d); \
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(blk->qs + il); \
            const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
            const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
            (WA) = half4(as_type<char4>(u0)); \
            (WB) = half4(as_type<char4>(u1)); \
        }
        if (full4) {
            Q8_LOAD_HALF5(d0, w0a, w0b, 0u);
            Q8_LOAD_HALF5(d1, w1a, w1b, 1u);
            Q8_LOAD_HALF5(d2, w2a, w2b, 2u);
            Q8_LOAD_HALF5(d3, w3a, w3b, 3u);
        } else {
            if (row0 + 0u < p.N) Q8_LOAD_HALF5(d0, w0a, w0b, 0u);
            if (row0 + 1u < p.N) Q8_LOAD_HALF5(d1, w1a, w1b, 1u);
            if (row0 + 2u < p.N) Q8_LOAD_HALF5(d2, w2a, w2b, 2u);
            if (row0 + 3u < p.N) Q8_LOAD_HALF5(d3, w3a, w3b, 3u);
        }
#undef Q8_LOAD_HALF5
        const uint xk = ib * QK8_0 + il;
#define Q8_M5_TOK(MIDX, COMP) \
        { \
            const uint xidx = uint(MIDX) * K + xk; \
            if (x_f16) { \
                const uint4 xv = *reinterpret_cast<device const uint4*>( \
                    reinterpret_cast<device const half*>(x) + xidx); \
                const float4 xv0 = float4(as_type<half4>(xv.xy)); \
                const float4 xv1 = float4(as_type<half4>(xv.zw)); \
                a0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                a1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                a2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                a3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } else { \
                device const float* xf = reinterpret_cast<device const float*>(x) + xidx; \
                const float4 xv0 = *reinterpret_cast<device const float4*>(xf + 0u); \
                const float4 xv1 = *reinterpret_cast<device const float4*>(xf + 4u); \
                a0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                a1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                a2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                a3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } \
        }
        Q8_M5_TOK(0u, x);
        Q8_M5_TOK(1u, y);
        Q8_M5_TOK(2u, z);
        Q8_M5_TOK(3u, w);
#undef Q8_M5_TOK
        {
            const uint xidx = 4u * K + xk;
            if (x_f16) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const half*>(x) + xidx);
                const float4 xv0 = float4(as_type<half4>(xv.xy));
                const float4 xv1 = float4(as_type<half4>(xv.zw));
                a0_4 += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1));
                a1_4 += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1));
                a2_4 += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1));
                a3_4 += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1));
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + xidx;
                const float4 xv0 = *reinterpret_cast<device const float4*>(xf + 0u);
                const float4 xv1 = *reinterpret_cast<device const float4*>(xf + 4u);
                a0_4 += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1));
                a1_4 += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1));
                a2_4 += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1));
                a3_4 += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1));
            }
        }
    }
    a0 = simd_sum(a0); a0_4 = simd_sum(a0_4);
    a1 = simd_sum(a1); a1_4 = simd_sum(a1_4);
    a2 = simd_sum(a2); a2_4 = simd_sum(a2_4);
    a3 = simd_sum(a3); a3_4 = simd_sum(a3_4);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
#define Q8_STORE_M5(ACC, ACC4, R) \
        if (row0 + (R) < p.N) { \
            gemv_store_or_add_f32(y, size_t(0u) * p.N + row0 + (R), (ACC).x, y_f16, add_to_y); \
            gemv_store_or_add_f32(y, size_t(1u) * p.N + row0 + (R), (ACC).y, y_f16, add_to_y); \
            gemv_store_or_add_f32(y, size_t(2u) * p.N + row0 + (R), (ACC).z, y_f16, add_to_y); \
            gemv_store_or_add_f32(y, size_t(3u) * p.N + row0 + (R), (ACC).w, y_f16, add_to_y); \
            gemv_store_or_add_f32(y, size_t(4u) * p.N + row0 + (R), (ACC4), y_f16, add_to_y); \
        }
        Q8_STORE_M5(a0, a0_4, 0u);
        Q8_STORE_M5(a1, a1_4, 1u);
        Q8_STORE_M5(a2, a2_4, 2u);
        Q8_STORE_M5(a3, a3_4, 3u);
#undef Q8_STORE_M5
    }
}

// M=6: 4 rows/SG with float4 + float2 accumulators (24 acc + 16 half4 regs).
kernel void gemv_batch_q8_0_m6(device const block_q8_0* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 6u);
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float2 b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    const bool full4 = (row0 + 4u <= p.N);
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        half4 w0a = half4(0), w0b = half4(0), w1a = half4(0), w1b = half4(0);
        half4 w2a = half4(0), w2b = half4(0), w3a = half4(0), w3b = half4(0);
#define Q8_LOAD_HALF6(D, WA, WB, R) \
        { \
            device const block_q8_0* blk = w0 + size_t(R) * nb + ib; \
            (D) = float(blk->d); \
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(blk->qs + il); \
            const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
            const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
            (WA) = half4(as_type<char4>(u0)); \
            (WB) = half4(as_type<char4>(u1)); \
        }
        if (full4) {
            Q8_LOAD_HALF6(d0, w0a, w0b, 0u);
            Q8_LOAD_HALF6(d1, w1a, w1b, 1u);
            Q8_LOAD_HALF6(d2, w2a, w2b, 2u);
            Q8_LOAD_HALF6(d3, w3a, w3b, 3u);
        } else {
            if (row0 + 0u < p.N) Q8_LOAD_HALF6(d0, w0a, w0b, 0u);
            if (row0 + 1u < p.N) Q8_LOAD_HALF6(d1, w1a, w1b, 1u);
            if (row0 + 2u < p.N) Q8_LOAD_HALF6(d2, w2a, w2b, 2u);
            if (row0 + 3u < p.N) Q8_LOAD_HALF6(d3, w3a, w3b, 3u);
        }
#undef Q8_LOAD_HALF6
        const uint xk = ib * QK8_0 + il;
#define Q8_M6_TOK(MIDX, A0, A1, A2, A3, COMP) \
        if (M > (MIDX)) { \
            const uint xidx = uint(MIDX) * K + xk; \
            if (x_f16) { \
                const uint4 xv = *reinterpret_cast<device const uint4*>( \
                    reinterpret_cast<device const half*>(x) + xidx); \
                const float4 xv0 = float4(as_type<half4>(xv.xy)); \
                const float4 xv1 = float4(as_type<half4>(xv.zw)); \
                A0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                A1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                A2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                A3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } else { \
                device const float* xf = reinterpret_cast<device const float*>(x) + xidx; \
                const float4 xv0 = *reinterpret_cast<device const float4*>(xf + 0u); \
                const float4 xv1 = *reinterpret_cast<device const float4*>(xf + 4u); \
                A0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                A1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                A2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                A3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } \
        }
        Q8_M6_TOK(0u, a0, a1, a2, a3, x);
        Q8_M6_TOK(1u, a0, a1, a2, a3, y);
        Q8_M6_TOK(2u, a0, a1, a2, a3, z);
        Q8_M6_TOK(3u, a0, a1, a2, a3, w);
        Q8_M6_TOK(4u, b0, b1, b2, b3, x);
        Q8_M6_TOK(5u, b0, b1, b2, b3, y);
#undef Q8_M6_TOK
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    a1 = simd_sum(a1); b1 = simd_sum(b1);
    a2 = simd_sum(a2); b2 = simd_sum(b2);
    a3 = simd_sum(a3); b3 = simd_sum(b3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
#define Q8_STORE_M6(ACC, ACC2, R) \
        if (row0 + (R) < p.N) { \
            gemv_store_or_add_f32(y, size_t(0u) * p.N + row0 + (R), (ACC).x, y_f16, add_to_y); \
            if (M > 1u) gemv_store_or_add_f32(y, size_t(1u) * p.N + row0 + (R), (ACC).y, y_f16, add_to_y); \
            if (M > 2u) gemv_store_or_add_f32(y, size_t(2u) * p.N + row0 + (R), (ACC).z, y_f16, add_to_y); \
            if (M > 3u) gemv_store_or_add_f32(y, size_t(3u) * p.N + row0 + (R), (ACC).w, y_f16, add_to_y); \
            if (M > 4u) gemv_store_or_add_f32(y, size_t(4u) * p.N + row0 + (R), (ACC2).x, y_f16, add_to_y); \
            if (M > 5u) gemv_store_or_add_f32(y, size_t(5u) * p.N + row0 + (R), (ACC2).y, y_f16, add_to_y); \
        }
        Q8_STORE_M6(a0, b0, 0u);
        Q8_STORE_M6(a1, b1, 1u);
        Q8_STORE_M6(a2, b2, 2u);
        Q8_STORE_M6(a3, b3, 3u);
#undef Q8_STORE_M6
    }
}

// M=7..8 (and general M<=8 fallback): 4 rows/SG with half4 pre-unpacked weights.
kernel void gemv_batch_q8_0(device const block_q8_0* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_BATCH_NSG + sgitg) * 4u;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float4 a0_lo = 0.0f, a0_hi = 0.0f;
    float4 a1_lo = 0.0f, a1_hi = 0.0f;
    float4 a2_lo = 0.0f, a2_hi = 0.0f;
    float4 a3_lo = 0.0f, a3_hi = 0.0f;
    device const block_q8_0* w0 = W + size_t(row0) * nb;
    const bool full4 = (row0 + 4u <= p.N);

    for (uint ib = ib_local; ib < nb; ib += 8u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        half4 w0a = half4(0), w0b = half4(0), w1a = half4(0), w1b = half4(0);
        half4 w2a = half4(0), w2b = half4(0), w3a = half4(0), w3b = half4(0);
#define Q8_LOAD_HALF8(D, WA, WB, R) \
        { \
            device const block_q8_0* blk = w0 + size_t(R) * nb + ib; \
            (D) = float(blk->d); \
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(blk->qs + il); \
            const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
            const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
            (WA) = half4(as_type<char4>(u0)); \
            (WB) = half4(as_type<char4>(u1)); \
        }
        if (full4) {
            Q8_LOAD_HALF8(d0, w0a, w0b, 0u);
            Q8_LOAD_HALF8(d1, w1a, w1b, 1u);
            Q8_LOAD_HALF8(d2, w2a, w2b, 2u);
            Q8_LOAD_HALF8(d3, w3a, w3b, 3u);
        } else {
            if (row0 + 0u < p.N) Q8_LOAD_HALF8(d0, w0a, w0b, 0u);
            if (row0 + 1u < p.N) Q8_LOAD_HALF8(d1, w1a, w1b, 1u);
            if (row0 + 2u < p.N) Q8_LOAD_HALF8(d2, w2a, w2b, 2u);
            if (row0 + 3u < p.N) Q8_LOAD_HALF8(d3, w3a, w3b, 3u);
        }
#undef Q8_LOAD_HALF8
        const uint xk = ib * QK8_0 + il;
#define Q8_M8_TOK(MIDX, A0, A1, A2, A3, COMP) \
        if (M > (MIDX)) { \
            const uint xidx = uint(MIDX) * K + xk; \
            if (x_f16) { \
                const uint4 xv = *reinterpret_cast<device const uint4*>( \
                    reinterpret_cast<device const half*>(x) + xidx); \
                const float4 xv0 = float4(as_type<half4>(xv.xy)); \
                const float4 xv1 = float4(as_type<half4>(xv.zw)); \
                A0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                A1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                A2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                A3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } else { \
                device const float* xf = reinterpret_cast<device const float*>(x) + xidx; \
                const float4 xv0 = *reinterpret_cast<device const float4*>(xf + 0u); \
                const float4 xv1 = *reinterpret_cast<device const float4*>(xf + 4u); \
                A0.COMP += d0 * (dot(float4(w0a), xv0) + dot(float4(w0b), xv1)); \
                A1.COMP += d1 * (dot(float4(w1a), xv0) + dot(float4(w1b), xv1)); \
                A2.COMP += d2 * (dot(float4(w2a), xv0) + dot(float4(w2b), xv1)); \
                A3.COMP += d3 * (dot(float4(w3a), xv0) + dot(float4(w3b), xv1)); \
            } \
        }
        Q8_M8_TOK(0u, a0_lo, a1_lo, a2_lo, a3_lo, x);
        Q8_M8_TOK(1u, a0_lo, a1_lo, a2_lo, a3_lo, y);
        Q8_M8_TOK(2u, a0_lo, a1_lo, a2_lo, a3_lo, z);
        Q8_M8_TOK(3u, a0_lo, a1_lo, a2_lo, a3_lo, w);
        Q8_M8_TOK(4u, a0_hi, a1_hi, a2_hi, a3_hi, x);
        Q8_M8_TOK(5u, a0_hi, a1_hi, a2_hi, a3_hi, y);
        Q8_M8_TOK(6u, a0_hi, a1_hi, a2_hi, a3_hi, z);
        Q8_M8_TOK(7u, a0_hi, a1_hi, a2_hi, a3_hi, w);
#undef Q8_M8_TOK
    }

    a0_lo = simd_sum(a0_lo); a0_hi = simd_sum(a0_hi);
    a1_lo = simd_sum(a1_lo); a1_hi = simd_sum(a1_hi);
    a2_lo = simd_sum(a2_lo); a2_hi = simd_sum(a2_hi);
    a3_lo = simd_sum(a3_lo); a3_hi = simd_sum(a3_hi);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
#define Q8_STORE_M8(ALO, AHI, R) \
        if (row0 + (R) < p.N) { \
            for (uint m = 0u; m < M; ++m) { \
                gemv_store_or_add_f32(y, size_t(m) * p.N + row0 + (R), \
                                      (m < 4u) ? (ALO)[m] : (AHI)[m - 4u], y_f16, add_to_y); \
            } \
        }
        Q8_STORE_M8(a0_lo, a0_hi, 0u);
        Q8_STORE_M8(a1_lo, a1_hi, 1u);
        Q8_STORE_M8(a2_lo, a2_hi, 2u);
        Q8_STORE_M8(a3_lo, a3_hi, 3u);
#undef Q8_STORE_M8
    }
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
    // M > 1: one row per simdgroup, the same shape as the Q5_K/Q6_K batch
    // path. The per-row arithmetic calls q4k_block_dot_m1 verbatim so every
    // batched row stays bit-identical to M=1.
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
            const bool add_to_y = (p.flags & 4u) != 0;
            for (uint m = 0u; m < M; ++m) {
                gemv_store_or_add_f32(y, size_t(m) * p.N + row,
                                      (m < 4u) ? sa[m] : sb[m - 4u], y_f16, add_to_y);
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
            const bool add_to_y = (p.flags & 4u) != 0; \
            for (uint m = 0u; m < M; ++m) { \
                gemv_store_or_add_f32(y, size_t(m) * p.N + row0 + (R), \
                                      (m < 4u) ? sa[m] : sb[m - 4u], y_f16, add_to_y); \
            } \
        } \
    }
    Q4K_BATCH_STORE_ROW(0)
    Q4K_BATCH_STORE_ROW(1)
    Q4K_BATCH_STORE_ROW(2)
    Q4K_BATCH_STORE_ROW(3)
#undef Q4K_BATCH_STORE_ROW
}

// ---------------------------------------------------------------------------
// High-throughput 8-threads/block Q5_K and Q6_K small-M GEMV (1 <= M <= 8).
// Mirrors the Q4_K layout (4 blocks in flight per simdgroup, 32 MACs/lane/blk,
// vectorized 16-byte half x loads). Weights and scales are unpacked ONCE per
// block into compact 8-bit vectors (uchar4 for Q5_K 0..31, char4 for Q6_K
// -32..31 = 8 regs total), eliminating all bit/scale unpacking from the M loop.
// M=1 uses R=4 rows/simdgroup for ~58-62 GB/s DRAM bandwidth; M=2..8 uses R=1.
// Both paths call the exact same per-block dot helper with fp contraction off,
// keeping M=2..8 bit-identical per row to M=1.
// ---------------------------------------------------------------------------

struct Q6KX {
    half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
};

inline Q6KX q6k_load_x(device const void* x, uint idx, bool x_f16) {
    Q6KX v;
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + idx;
        const uint4 v0 = *reinterpret_cast<device const uint4*>(xh + 0u);
        const uint4 v1 = *reinterpret_cast<device const uint4*>(xh + 32u);
        const uint4 v2 = *reinterpret_cast<device const uint4*>(xh + 64u);
        const uint4 v3 = *reinterpret_cast<device const uint4*>(xh + 96u);
        v.x0a = as_type<half4>(v0.xy); v.x0b = as_type<half4>(v0.zw);
        v.x1a = as_type<half4>(v1.xy); v.x1b = as_type<half4>(v1.zw);
        v.x2a = as_type<half4>(v2.xy); v.x2b = as_type<half4>(v2.zw);
        v.x3a = as_type<half4>(v3.xy); v.x3b = as_type<half4>(v3.zw);
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + idx;
        v.x0a = half4(*reinterpret_cast<device const float4*>(xf + 0u));
        v.x0b = half4(*reinterpret_cast<device const float4*>(xf + 4u));
        v.x1a = half4(*reinterpret_cast<device const float4*>(xf + 32u));
        v.x1b = half4(*reinterpret_cast<device const float4*>(xf + 36u));
        v.x2a = half4(*reinterpret_cast<device const float4*>(xf + 64u));
        v.x2b = half4(*reinterpret_cast<device const float4*>(xf + 68u));
        v.x3a = half4(*reinterpret_cast<device const float4*>(xf + 96u));
        v.x3b = half4(*reinterpret_cast<device const float4*>(xf + 100u));
    }
    return v;
}

struct Q5KUnpacked {
    half4 q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b;
    half4 m4;
    float2 dd;
};

inline Q5KUnpacked q5k_unpack_block(device const block_q5_k* b, uint half_idx, uint il) {
    Q5KUnpacked u;
    const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
    u.dd = float2(as_type<half2>(hdr.x));
    const uint32_t km0 = hdr.y;
    const uint32_t km1 = hdr.z;
    const uint32_t km2 = hdr.w;
    const uint32_t sc_pack = (half_idx == 0u)
        ? (km0 & 0x3F3F3F3Fu)
        : ((km2 & 0x0F0F0F0Fu) | ((km0 >> 2) & 0x30303030u));
    const uint32_t m_pack = (half_idx == 0u)
        ? (km1 & 0x3F3F3F3Fu)
        : (((km2 >> 4) & 0x0F0F0F0Fu) | ((km1 >> 2) & 0x30303030u));
    const uchar4 sc4 = as_type<uchar4>(sc_pack);
    u.m4 = half4(as_type<uchar4>(m_pack));

    const uint2 qs0 = *reinterpret_cast<device const uint2*>(b->qs + 64u * half_idx + il);
    const uint2 qs1 = *reinterpret_cast<device const uint2*>(b->qs + 64u * half_idx + 32u + il);
    const uint2 qhv = *reinterpret_cast<device const uint2*>(b->qh + il);
    const uint hsh = 4u * half_idx;

    const uchar4 qa0 = as_type<uchar4>(qs0.x);
    const uchar4 qa1 = as_type<uchar4>(qs0.y);
    const uchar4 qb0 = as_type<uchar4>(qs1.x);
    const uchar4 qb1 = as_type<uchar4>(qs1.y);
    const uchar4 h0  = as_type<uchar4>(qhv.x) >> hsh;
    const uchar4 h1  = as_type<uchar4>(qhv.y) >> hsh;

    // sc * q is an exact integer in [0..1953] (<= 2048), lossless in half.
    // Shift-free scaled-y: keep high nibbles in bits [7:4] and scale by 1/16.
    const half s0 = half(sc4.x);
    const half s1 = half(sc4.y) * half(0.0625h);
    const half s2 = half(sc4.z);
    const half s3 = half(sc4.w) * half(0.0625h);
    u.q0a = s0 * half4((qa0 & 0x0Fu) | ((h0 & 1u) << 4));
    u.q0b = s0 * half4((qa1 & 0x0Fu) | ((h1 & 1u) << 4));
    u.q1a = s1 * half4(ushort4(qa0 & 0xF0u) | (ushort4(h0 & 2u) << 7));
    u.q1b = s1 * half4(ushort4(qa1 & 0xF0u) | (ushort4(h1 & 2u) << 7));
    u.q2a = s2 * half4((qb0 & 0x0Fu) | ((h0 & 4u) << 2));
    u.q2b = s2 * half4((qb1 & 0x0Fu) | ((h1 & 4u) << 2));
    u.q3a = s3 * half4(ushort4(qb0 & 0xF0u) | (ushort4(h0 & 8u) << 5));
    u.q3b = s3 * half4(ushort4(qb1 & 0xF0u) | (ushort4(h1 & 8u) << 5));
    return u;
}

inline half4 q5k_x_sums(const thread Q6KX& xv) {
    const half4 s0 = xv.x0a + xv.x0b;
    const half4 s1 = xv.x1a + xv.x1b;
    const half4 s2 = xv.x2a + xv.x2b;
    const half4 s3 = xv.x3a + xv.x3b;
    const half2 h01 = half2(s0.x + s0.y, s1.x + s1.y) + half2(s0.z + s0.w, s1.z + s1.w);
    const half2 h23 = half2(s2.x + s2.y, s3.x + s3.y) + half2(s2.z + s2.w, s3.z + s3.w);
    return half4(h01.x, h01.y, h23.x, h23.y);
}

inline float q5k_block_dot_u8(const thread Q5KUnpacked& u, const thread Q6KX& xv, half4 xsum) {
#pragma clang fp contract(off)
    float4 p0 = fma(float4(u.q0b), float4(xv.x0b), float4(u.q0a) * float4(xv.x0a));
    float4 p1 = fma(float4(u.q1b), float4(xv.x1b), float4(u.q1a) * float4(xv.x1a));
    p0 = fma(float4(u.q2a), float4(xv.x2a), p0);
    p1 = fma(float4(u.q3a), float4(xv.x3a), p1);
    p0 = fma(float4(u.q2b), float4(xv.x2b), p0);
    p1 = fma(float4(u.q3b), float4(xv.x3b), p1);
    const float4 p = p0 + p1;
    const float dot_all = (p.x + p.y) + (p.z + p.w);

    const float sum_m = fma(float(u.m4.x), float(xsum.x),
                        fma(float(u.m4.y), float(xsum.y),
                        fma(float(u.m4.z), float(xsum.z),
                            float(u.m4.w) * float(xsum.w))));
    return fma(u.dd.x, dot_all, -u.dd.y * sum_m);
}

struct Q6KUnpacked {
    half4 q0a, q0b, q1a, q1b, q2a, q2b, q3a, q3b;
    float ds0, ds2, ds4, ds6;
};

inline Q6KUnpacked q6k_unpack_block(device const block_q6_k* b, uint half_idx, uint il, uint is) {
    Q6KUnpacked u;
    device const uint16_t* ql0p = reinterpret_cast<device const uint16_t*>(b->ql + 64u * half_idx + il);
    device const uint16_t* ql1p = reinterpret_cast<device const uint16_t*>(b->ql + 64u * half_idx + 32u + il);
    device const uint16_t* qhp  = reinterpret_cast<device const uint16_t*>(b->qh + 32u * half_idx + il);
    const uchar4 qla0 = as_type<uchar4>(uint32_t(ql0p[0]) | (uint32_t(ql0p[1]) << 16));
    const uchar4 qla1 = as_type<uchar4>(uint32_t(ql0p[2]) | (uint32_t(ql0p[3]) << 16));
    const uchar4 qlb0 = as_type<uchar4>(uint32_t(ql1p[0]) | (uint32_t(ql1p[1]) << 16));
    const uchar4 qlb1 = as_type<uchar4>(uint32_t(ql1p[2]) | (uint32_t(ql1p[3]) << 16));
    const uchar4 qh0  = as_type<uchar4>(uint32_t(qhp[0])  | (uint32_t(qhp[1])  << 16));
    const uchar4 qh1  = as_type<uchar4>(uint32_t(qhp[2])  | (uint32_t(qhp[3])  << 16));
    u.q0a = half4(int4((qla0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
    u.q0b = half4(int4((qla1 & 0x0Fu) | (((qh1 >> 0) & 3u) << 4)) - 32);
    u.q1a = half4(int4((qlb0 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
    u.q1b = half4(int4((qlb1 & 0x0Fu) | (((qh1 >> 2) & 3u) << 4)) - 32);
    u.q2a = half4(int4((qla0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32);
    u.q2b = half4(int4((qla1 >> 4) | (((qh1 >> 4) & 3u) << 4)) - 32);
    u.q3a = half4(int4((qlb0 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32);
    u.q3b = half4(int4((qlb1 >> 4) | (((qh1 >> 6) & 3u) << 4)) - 32);
    device const int8_t* sc = b->scales + 8u * half_idx + is;
    const float d = float(b->d);
    u.ds0 = d * float(sc[0]);
    u.ds2 = d * float(sc[2]);
    u.ds4 = d * float(sc[4]);
    u.ds6 = d * float(sc[6]);
    return u;
}

inline float q6k_block_dot_i8(const thread Q6KUnpacked& u, const thread Q6KX& xv) {
#pragma clang fp contract(off)
    const float4 p0 = fma(float4(u.q0b), float4(xv.x0b), float4(u.q0a) * float4(xv.x0a));
    const float4 p1 = fma(float4(u.q1b), float4(xv.x1b), float4(u.q1a) * float4(xv.x1a));
    const float4 p2 = fma(float4(u.q2b), float4(xv.x2b), float4(u.q2a) * float4(xv.x2a));
    const float4 p3 = fma(float4(u.q3b), float4(xv.x3b), float4(u.q3a) * float4(xv.x3a));
    const float d0 = (p0.x + p0.y) + (p0.z + p0.w);
    const float d1 = (p1.x + p1.y) + (p1.z + p1.w);
    const float d2 = (p2.x + p2.y) + (p2.z + p2.w);
    const float d3 = (p3.x + p3.y) + (p3.z + p3.w);
    return fma(u.ds0, d0, fma(u.ds2, d1, fma(u.ds4, d2, u.ds6 * d3)));
}

kernel void gemv_batch_q4_k_m1(device const block_q4_k* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint NSG = 2u;
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint ir = t8 >> 1;
    const uint il = (t8 & 1u) * 16u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    const uint row0 = (tgpig * NSG + sgitg) * 4u;
    if (row0 >= p.N) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q4_k* w0 = W + size_t(row0) * nb;
    if (row0 + 4u <= p.N) {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + ir * 64u + il;
            const Q4KX xv = q4k_load_x(x, base_x, x_f16);
            device const block_q4_k* b0 = w0 + size_t(0u) * nb + ib;
            device const block_q4_k* b1 = w0 + size_t(1u) * nb + ib;
            device const block_q4_k* b2 = w0 + size_t(2u) * nb + ib;
            device const block_q4_k* b3 = w0 + size_t(3u) * nb + ib;
            const uint4 hdr0 = *reinterpret_cast<device const uint4*>(b0);
            const uint4 q0 = *reinterpret_cast<device const uint4*>(b0->qs + 32u * ir + il);
            const uint4 hdr1 = *reinterpret_cast<device const uint4*>(b1);
            const uint4 q1 = *reinterpret_cast<device const uint4*>(b1->qs + 32u * ir + il);
            a0 += q4k_block_dot_m1(hdr0, q0, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3,
                                   xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi);
            a1 += q4k_block_dot_m1(hdr1, q1, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3,
                                   xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi);
            const uint4 hdr2 = *reinterpret_cast<device const uint4*>(b2);
            const uint4 q2 = *reinterpret_cast<device const uint4*>(b2->qs + 32u * ir + il);
            const uint4 hdr3 = *reinterpret_cast<device const uint4*>(b3);
            const uint4 q3 = *reinterpret_cast<device const uint4*>(b3->qs + 32u * ir + il);
            a2 += q4k_block_dot_m1(hdr2, q2, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3,
                                   xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi);
            a3 += q4k_block_dot_m1(hdr3, q3, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3,
                                   xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi);
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + ir * 64u + il;
            const Q4KX xv = q4k_load_x(x, base_x, x_f16);
#define Q4K_M1_TAIL(ACC, R) \
            if (row0 + (R) < p.N) { \
                device const block_q4_k* b = w0 + size_t(R) * nb + ib; \
                const uint4 hdr = *reinterpret_cast<device const uint4*>(b); \
                const uint4 q = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il); \
                (ACC) += q4k_block_dot_m1(hdr, q, sh, hi_ir, xv.lo0, xv.lo1, xv.lo2, xv.lo3, \
                                          xv.hi0, xv.hi1, xv.hi2, xv.hi3, xv.sum_lo, xv.sum_hi); \
            }
            Q4K_M1_TAIL(a0, 0u)
            Q4K_M1_TAIL(a1, 1u)
            Q4K_M1_TAIL(a2, 2u)
            Q4K_M1_TAIL(a3, 3u)
#undef Q4K_M1_TAIL
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        if (row0 + 0u < p.N) gemv_store_or_add_f32(y, row0 + 0u, a0, y_f16, add_to_y);
        if (row0 + 1u < p.N) gemv_store_or_add_f32(y, row0 + 1u, a1, y_f16, add_to_y);
        if (row0 + 2u < p.N) gemv_store_or_add_f32(y, row0 + 2u, a2, y_f16, add_to_y);
        if (row0 + 3u < p.N) gemv_store_or_add_f32(y, row0 + 3u, a3, y_f16, add_to_y);
    }
}

kernel void gemv_batch_q5_k_m1(device const block_q5_k* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint NSG = 2u;
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    const uint row0 = (tgpig * NSG + sgitg) * 4u;
    if (row0 >= p.N) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q5_k* w0 = W + size_t(row0) * nb;
    if (row0 + 4u <= p.N) {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const Q6KX xv = q6k_load_x(x, base_x, x_f16);
            const half4 xsum = q5k_x_sums(xv);
            a0 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(0u) * nb + ib, half_idx, il), xv, xsum);
            a1 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(1u) * nb + ib, half_idx, il), xv, xsum);
            a2 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(2u) * nb + ib, half_idx, il), xv, xsum);
            a3 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(3u) * nb + ib, half_idx, il), xv, xsum);
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const Q6KX xv = q6k_load_x(x, base_x, x_f16);
            const half4 xsum = q5k_x_sums(xv);
            if (row0 + 0u < p.N) a0 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(0u) * nb + ib, half_idx, il), xv, xsum);
            if (row0 + 1u < p.N) a1 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(1u) * nb + ib, half_idx, il), xv, xsum);
            if (row0 + 2u < p.N) a2 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(2u) * nb + ib, half_idx, il), xv, xsum);
            if (row0 + 3u < p.N) a3 += q5k_block_dot_u8(q5k_unpack_block(w0 + size_t(3u) * nb + ib, half_idx, il), xv, xsum);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        if (row0 + 0u < p.N) gemv_store_or_add_f32(y, row0 + 0u, a0, y_f16, add_to_y);
        if (row0 + 1u < p.N) gemv_store_or_add_f32(y, row0 + 1u, a1, y_f16, add_to_y);
        if (row0 + 2u < p.N) gemv_store_or_add_f32(y, row0 + 2u, a2, y_f16, add_to_y);
        if (row0 + 3u < p.N) gemv_store_or_add_f32(y, row0 + 3u, a3, y_f16, add_to_y);
    }
}

kernel void gemv_batch_q5_k_m5(device const block_q5_k* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 5u);
    const uint K = p.K;
    const uint nb = K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) return;
    device const block_q5_k* w_row = W + size_t(row) * nb;
    float4 sa = 0.0f;
    float a4 = 0.0f;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const Q5KUnpacked u = q5k_unpack_block(w_row + ib, half_idx, il);
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        { const Q6KX xv = q6k_load_x(x, 0u * K + base_x, x_f16); sa.x += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); }
        { const Q6KX xv = q6k_load_x(x, 1u * K + base_x, x_f16); sa.y += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); }
        if (M > 2u) { const Q6KX xv = q6k_load_x(x, 2u * K + base_x, x_f16); sa.z += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); }
        if (M > 3u) { const Q6KX xv = q6k_load_x(x, 3u * K + base_x, x_f16); sa.w += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); }
        if (M > 4u) { const Q6KX xv = q6k_load_x(x, 4u * K + base_x, x_f16); a4   += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); }
    }
    sa = simd_sum(sa);
    a4 = simd_sum(a4);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        gemv_store_or_add_f32(y, size_t(0u) * p.N + row, sa.x, y_f16, add_to_y);
        gemv_store_or_add_f32(y, size_t(1u) * p.N + row, sa.y, y_f16, add_to_y);
        if (M > 2u) gemv_store_or_add_f32(y, size_t(2u) * p.N + row, sa.z, y_f16, add_to_y);
        if (M > 3u) gemv_store_or_add_f32(y, size_t(3u) * p.N + row, sa.w, y_f16, add_to_y);
        if (M > 4u) gemv_store_or_add_f32(y, size_t(4u) * p.N + row, a4, y_f16, add_to_y);
    }
}

kernel void gemv_batch_q5_k(device const block_q5_k* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) return;
    device const block_q5_k* w_row = W + size_t(row) * nb;
    float acc[8] = {};
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const Q5KUnpacked u = q5k_unpack_block(w_row + ib, half_idx, il);
        const uint base_x = ib * QK_K + half_idx * 128u + il;
#define Q5K_R1_TOKEN(MIDX) \
        if (M > (MIDX)) { \
            const Q6KX xv = q6k_load_x(x, uint(MIDX) * K + base_x, x_f16); \
            acc[MIDX] += q5k_block_dot_u8(u, xv, q5k_x_sums(xv)); \
        }
        Q5K_R1_TOKEN(0)
        Q5K_R1_TOKEN(1)
        Q5K_R1_TOKEN(2)
        Q5K_R1_TOKEN(3)
        Q5K_R1_TOKEN(4)
        Q5K_R1_TOKEN(5)
        Q5K_R1_TOKEN(6)
        Q5K_R1_TOKEN(7)
#undef Q5K_R1_TOKEN
    }
    float4 sa = float4(acc[0], acc[1], acc[2], acc[3]);
    float4 sb = float4(acc[4], acc[5], acc[6], acc[7]);
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        for (uint m = 0u; m < M; ++m) {
            gemv_store_or_add_f32(y, size_t(m) * p.N + row,
                                  (m < 4u) ? sa[m] : sb[m - 4u], y_f16, add_to_y);
        }
    }
}

kernel void gemv_batch_q6_k_m1(device const block_q6_k* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint NSG = 2u;
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    const uint row0 = (tgpig * NSG + sgitg) * 4u;
    if (row0 >= p.N) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const block_q6_k* w0 = W + size_t(row0) * nb;
    if (row0 + 4u <= p.N) {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const Q6KX xv = q6k_load_x(x, base_x, x_f16);
            a0 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(0u) * nb + ib, half_idx, il, is), xv);
            a1 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(1u) * nb + ib, half_idx, il, is), xv);
            a2 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(2u) * nb + ib, half_idx, il, is), xv);
            a3 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(3u) * nb + ib, half_idx, il, is), xv);
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const Q6KX xv = q6k_load_x(x, base_x, x_f16);
            if (row0 + 0u < p.N) a0 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(0u) * nb + ib, half_idx, il, is), xv);
            if (row0 + 1u < p.N) a1 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(1u) * nb + ib, half_idx, il, is), xv);
            if (row0 + 2u < p.N) a2 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(2u) * nb + ib, half_idx, il, is), xv);
            if (row0 + 3u < p.N) a3 += q6k_block_dot_i8(q6k_unpack_block(w0 + size_t(3u) * nb + ib, half_idx, il, is), xv);
        }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        if (row0 + 0u < p.N) gemv_store_or_add_f32(y, row0 + 0u, a0, y_f16, add_to_y);
        if (row0 + 1u < p.N) gemv_store_or_add_f32(y, row0 + 1u, a1, y_f16, add_to_y);
        if (row0 + 2u < p.N) gemv_store_or_add_f32(y, row0 + 2u, a2, y_f16, add_to_y);
        if (row0 + 3u < p.N) gemv_store_or_add_f32(y, row0 + 3u, a3, y_f16, add_to_y);
    }
}

kernel void gemv_batch_q6_k_m5(device const block_q6_k* W [[buffer(0)]],
                               device const void* x [[buffer(1)]],
                               device void* y [[buffer(2)]],
                               constant GemmParams& p [[buffer(3)]],
                               uint tgpig [[threadgroup_position_in_grid]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 5u);
    const uint K = p.K;
    const uint nb = K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    // 1 row per simdgroup (4 rows/TG): optimal register footprint for Q6_K on M1.
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) return;
    device const block_q6_k* w = W + size_t(row) * nb;
    float4 sa = 0.0f;
    float a4 = 0.0f;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const Q6KUnpacked u = q6k_unpack_block(w + ib, half_idx, il, is);
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        sa.x += q6k_block_dot_i8(u, q6k_load_x(x, 0u * K + base_x, x_f16));
        sa.y += q6k_block_dot_i8(u, q6k_load_x(x, 1u * K + base_x, x_f16));
        if (M > 2u) sa.z += q6k_block_dot_i8(u, q6k_load_x(x, 2u * K + base_x, x_f16));
        if (M > 3u) sa.w += q6k_block_dot_i8(u, q6k_load_x(x, 3u * K + base_x, x_f16));
        if (M > 4u) a4   += q6k_block_dot_i8(u, q6k_load_x(x, 4u * K + base_x, x_f16));
    }
    sa = simd_sum(sa);
    a4 = simd_sum(a4);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        gemv_store_or_add_f32(y, size_t(0u) * p.N + row, sa.x, y_f16, add_to_y);
        gemv_store_or_add_f32(y, size_t(1u) * p.N + row, sa.y, y_f16, add_to_y);
        if (M > 2u) gemv_store_or_add_f32(y, size_t(2u) * p.N + row, sa.z, y_f16, add_to_y);
        if (M > 3u) gemv_store_or_add_f32(y, size_t(3u) * p.N + row, sa.w, y_f16, add_to_y);
        if (M > 4u) gemv_store_or_add_f32(y, size_t(4u) * p.N + row, a4,   y_f16, add_to_y);
    }
}

kernel void gemv_batch_q6_k(device const block_q6_k* W [[buffer(0)]],
                            device const void* x [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant GemmParams& p [[buffer(3)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) return;
    device const block_q6_k* w_row = W + size_t(row) * nb;
    float acc[8] = {};
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const Q6KUnpacked u = q6k_unpack_block(w_row + ib, half_idx, il, is);
        const uint base_x = ib * QK_K + half_idx * 128u + il;
#define Q6K_R1_TOKEN(MIDX) \
        if (M > (MIDX)) { \
            const Q6KX xv = q6k_load_x(x, uint(MIDX) * K + base_x, x_f16); \
            acc[MIDX] += q6k_block_dot_i8(u, xv); \
        }
        Q6K_R1_TOKEN(0)
        Q6K_R1_TOKEN(1)
        Q6K_R1_TOKEN(2)
        Q6K_R1_TOKEN(3)
        Q6K_R1_TOKEN(4)
        Q6K_R1_TOKEN(5)
        Q6K_R1_TOKEN(6)
        Q6K_R1_TOKEN(7)
#undef Q6K_R1_TOKEN
    }
    float4 sa = float4(acc[0], acc[1], acc[2], acc[3]);
    float4 sb = float4(acc[4], acc[5], acc[6], acc[7]);
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (tiisg == 0u) {
        const bool add_to_y = (p.flags & 4u) != 0;
        for (uint m = 0u; m < M; ++m) {
            gemv_store_or_add_f32(y, size_t(m) * p.N + row,
                                  (m < 4u) ? sa[m] : sb[m - 4u], y_f16, add_to_y);
        }
    }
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

// IQ4_XS small-batch GEMV (1 <= M <= 8).
// M=1 uses 2 simdgroups x 4 rows/simdgroup (64 threads, 8 rows/TG) to share
// each x slice across 4 rows (~61 GB/s). M=2..8 uses 4 simdgroups x 1 row/
// simdgroup (128 threads, 4 rows/TG) to avoid holding 4xM accumulators in
// registers while keeping exact per-row arithmetic identical to M=1.
kernel void gemv_batch_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device void* y [[buffer(2)]],
                              constant GemmParams& p [[buffer(3)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const bool add_to_y = (p.flags & 4u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    if (M == 1u) {
        const uint row0 = (tgpig * 2u + sgitg) * 4u;
        if (row0 >= p.N) {
            return;
        }
        device const block_iq4_xs* w_row0 = W + size_t(row0) * nb;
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
            if (row0 + 0u < p.N) gemv_store_or_add_f32(y, row0 + 0u, a0, y_f16, add_to_y);
            if (row0 + 1u < p.N) gemv_store_or_add_f32(y, row0 + 1u, a1, y_f16, add_to_y);
            if (row0 + 2u < p.N) gemv_store_or_add_f32(y, row0 + 2u, a2, y_f16, add_to_y);
            if (row0 + 3u < p.N) gemv_store_or_add_f32(y, row0 + 3u, a3, y_f16, add_to_y);
        }
        return;
    }

    // M > 1: 1 row per simdgroup, 4 simdgroups per threadgroup (128 threads).
    // Unpack scale and 16 IQ4_NL LUT weights ONCE per block outside the M loop
    // (eliminating M-1 redundant LUT decodes while staying bit-identical to M=1).
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }
    device const block_iq4_xs* w_row = W + size_t(row) * nb;

    float4 sa = 0.0f;
    float4 sb = 0.0f;
    for (uint ib = ib_local; ib < nb; ib += 2u) {
        device const block_iq4_xs* b = w_row + ib;
        const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
        const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
        const float d = float(as_type<half2>(hdr.x).x);
        const uint scales_h = hdr.x >> 16;
        const uint scales_l = hdr.y;
        const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
        const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
        const float dl = d * float(int(low4 | (high2 << 4)) - 32);
        const uchar4 q0 = as_type<uchar4>(q64.x);
        const uchar4 q1 = as_type<uchar4>(q64.y);
        const half4 w_lo0 = half4(kvalues_iq4nl_f[q0.x & 0x0Fu], kvalues_iq4nl_f[q0.y & 0x0Fu], kvalues_iq4nl_f[q0.z & 0x0Fu], kvalues_iq4nl_f[q0.w & 0x0Fu]);
        const half4 w_lo1 = half4(kvalues_iq4nl_f[q1.x & 0x0Fu], kvalues_iq4nl_f[q1.y & 0x0Fu], kvalues_iq4nl_f[q1.z & 0x0Fu], kvalues_iq4nl_f[q1.w & 0x0Fu]);
        const half4 w_hi0 = half4(kvalues_iq4nl_f[q0.x >> 4],    kvalues_iq4nl_f[q0.y >> 4],    kvalues_iq4nl_f[q0.z >> 4],    kvalues_iq4nl_f[q0.w >> 4]);
        const half4 w_hi1 = half4(kvalues_iq4nl_f[q1.x >> 4],    kvalues_iq4nl_f[q1.y >> 4],    kvalues_iq4nl_f[q1.z >> 4],    kvalues_iq4nl_f[q1.w >> 4]);
        const uint base_x = ib * QK_K + ib_sub * 32u + il;
#define IQ4XS_R1_TOKEN(MIDX, DST) \
        if (M > (MIDX)) { \
            half4 x_lo0, x_lo1, x_hi0, x_hi1; \
            iq4xs_load_x(x, size_t(MIDX) * K + base_x, x_f16, x_lo0, x_lo1, x_hi0, x_hi1); \
            (DST) += dl * (dot(float4(w_lo0), float4(x_lo0)) + dot(float4(w_lo1), float4(x_lo1)) \
                         + dot(float4(w_hi0), float4(x_hi0)) + dot(float4(w_hi1), float4(x_hi1))); \
        }
        IQ4XS_R1_TOKEN(0u, sa.x)
        IQ4XS_R1_TOKEN(1u, sa.y)
        IQ4XS_R1_TOKEN(2u, sa.z)
        IQ4XS_R1_TOKEN(3u, sa.w)
        IQ4XS_R1_TOKEN(4u, sb.x)
        IQ4XS_R1_TOKEN(5u, sb.y)
        IQ4XS_R1_TOKEN(6u, sb.z)
        IQ4XS_R1_TOKEN(7u, sb.w)
#undef IQ4XS_R1_TOKEN
    }

    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (tiisg == 0u) {
        for (uint m = 0u; m < M; ++m) {
            gemv_store_or_add_f32(y, size_t(m) * p.N + row,
                                  (m < 4u) ? sa[m] : sb[m - 4u], y_f16, add_to_y);
        }
    }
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
    if (row0 + 4u <= N) {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            float4 xv0, xv1;
            if (x_f16) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const half*>(x) + xk);
                xv0 = float4(as_type<half4>(xv.xy));
                xv1 = float4(as_type<half4>(xv.zw));
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + xk;
                xv0 = *reinterpret_cast<device const float4*>(xf + 0u);
                xv1 = *reinterpret_cast<device const float4*>(xf + 4u);
            }
#define Q8_MULTI_ROW_FULL(ACC, R) \
            { \
                device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                (ACC) += float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) + \
                                        dot(float4(as_type<char4>(u1)), xv1)); \
            }
            Q8_MULTI_ROW_FULL(a0, 0u);
            Q8_MULTI_ROW_FULL(a1, 1u);
            Q8_MULTI_ROW_FULL(a2, 2u);
            Q8_MULTI_ROW_FULL(a3, 3u);
#undef Q8_MULTI_ROW_FULL
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            float4 xv0, xv1;
            if (x_f16) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const half*>(x) + xk);
                xv0 = float4(as_type<half4>(xv.xy));
                xv1 = float4(as_type<half4>(xv.zw));
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + xk;
                xv0 = *reinterpret_cast<device const float4*>(xf + 0u);
                xv1 = *reinterpret_cast<device const float4*>(xf + 4u);
            }
#define Q8_MULTI_ROW_TAIL(ACC, R) \
            if (row0 + (R) < N) { \
                device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                (ACC) += float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) + \
                                        dot(float4(as_type<char4>(u1)), xv1)); \
            }
            Q8_MULTI_ROW_TAIL(a0, 0u);
            Q8_MULTI_ROW_TAIL(a1, 1u);
            Q8_MULTI_ROW_TAIL(a2, 2u);
            Q8_MULTI_ROW_TAIL(a3, 3u);
#undef Q8_MULTI_ROW_TAIL
        }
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
#pragma clang fp contract(off)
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

kernel void gemv_multi_q4_k(device const block_q4_k* W0 [[buffer(0)]],
                            device const block_q4_k* W1 [[buffer(1)]],
                            device const block_q4_k* W2 [[buffer(2)]],
                            device const block_q4_k* W3 [[buffer(3)]],
                            device const void* x [[buffer(4)]],
                            device void* Y0 [[buffer(5)]],
                            device void* Y1 [[buffer(6)]],
                            device void* Y2 [[buffer(7)]],
                            device void* Y3 [[buffer(8)]],
                            constant GemvMultiParams& p [[buffer(9)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gr = tgpig * GEMV_BATCH_NSG + sgitg;
    const uint proj = gemv_multi_proj(gr, p);
    if (proj >= p.n_proj) return;
    const uint N = p.proj_n[proj];
    const uint row = gr - p.proj_start[proj];
    if (row >= N) return;

    device const block_q4_k* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint ir = t8 >> 1;
    const uint il = (t8 & 1u) * 16u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    float sumf = 0.0f;
    device const block_q4_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const uint base_x = ib * QK_K + ir * 64u + il;
        half4 x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x) + base_x;
            const uint4 vlo0 = *reinterpret_cast<device const uint4*>(xh + 0u);
            const uint4 vlo1 = *reinterpret_cast<device const uint4*>(xh + 8u);
            const uint4 vhi0 = *reinterpret_cast<device const uint4*>(xh + 32u);
            const uint4 vhi1 = *reinterpret_cast<device const uint4*>(xh + 40u);
            x_lo0 = as_type<half4>(vlo0.xy);
            x_lo1 = as_type<half4>(vlo0.zw);
            x_lo2 = as_type<half4>(vlo1.xy);
            x_lo3 = as_type<half4>(vlo1.zw);
            x_hi0 = as_type<half4>(vhi0.xy);
            x_hi1 = as_type<half4>(vhi0.zw);
            x_hi2 = as_type<half4>(vhi1.xy);
            x_hi3 = as_type<half4>(vhi1.zw);
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x) + base_x;
            x_lo0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
            x_lo1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
            x_lo2 = half4(*reinterpret_cast<device const float4*>(xf + 8u));
            x_lo3 = half4(*reinterpret_cast<device const float4*>(xf + 12u));
            x_hi0 = half4(*reinterpret_cast<device const float4*>(xf + 32u));
            x_hi1 = half4(*reinterpret_cast<device const float4*>(xf + 36u));
            x_hi2 = half4(*reinterpret_cast<device const float4*>(xf + 40u));
            x_hi3 = half4(*reinterpret_cast<device const float4*>(xf + 44u));
        }
        const float4 sx_lo = float4(x_lo0) + float4(x_lo1) + float4(x_lo2) + float4(x_lo3);
        const float4 sx_hi = float4(x_hi0) + float4(x_hi1) + float4(x_hi2) + float4(x_hi3);
        const float sum_x_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
        const float sum_x_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;
        device const block_q4_k* b = w_row + ib;
        const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
        const uint4 q128 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
        sumf += q4k_block_dot(hdr, q128, sh, hi_ir,
                              x_lo0, x_lo1, x_lo2, x_lo3,
                              x_hi0, x_hi1, x_hi2, x_hi3,
                              sum_x_lo, sum_x_hi);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0u) {
        store_act_f32(y, row, sumf, y_f16);
    }
}

kernel void gemv_multi_q5_k(device const block_q5_k* W0 [[buffer(0)]],
                            device const block_q5_k* W1 [[buffer(1)]],
                            device const block_q5_k* W2 [[buffer(2)]],
                            device const block_q5_k* W3 [[buffer(3)]],
                            device const void* x [[buffer(4)]],
                            device void* Y0 [[buffer(5)]],
                            device void* Y1 [[buffer(6)]],
                            device void* Y2 [[buffer(7)]],
                            device void* Y3 [[buffer(8)]],
                            constant GemvMultiParams& p [[buffer(9)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gr = tgpig * GEMV_BATCH_NSG + sgitg;
    const uint proj = gemv_multi_proj(gr, p);
    if (proj >= p.n_proj) return;
    const uint N = p.proj_n[proj];
    const uint row = gr - p.proj_start[proj];
    if (row >= N) return;

    device const block_q5_k* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    float sumf = 0.0f;
    device const block_q5_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        load_x8_half_pair(x, base_x +  0u, x_f16, x0a, x0b);
        load_x8_half_pair(x, base_x + 32u, x_f16, x1a, x1b);
        load_x8_half_pair(x, base_x + 64u, x_f16, x2a, x2b);
        load_x8_half_pair(x, base_x + 96u, x_f16, x3a, x3b);
        const half4 s0 = x0a + x0b;
        const half4 s1 = x1a + x1b;
        const half4 s2 = x2a + x2b;
        const half4 s3 = x3a + x3b;
        const half2 h01 = half2(s0.x + s0.y, s1.x + s1.y) + half2(s0.z + s0.w, s1.z + s1.w);
        const half2 h23 = half2(s2.x + s2.y, s3.x + s3.y) + half2(s2.z + s2.w, s3.z + s3.w);
        const half4 xsum = half4(h01.x, h01.y, h23.x, h23.y);
        sumf += q5k_row_dot_scaled(w_row + ib, half_idx, il,
                                   x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0u) {
        store_act_f32(y, row, sumf, y_f16);
    }
}

kernel void gemv_multi_q6_k(device const block_q6_k* W0 [[buffer(0)]],
                            device const block_q6_k* W1 [[buffer(1)]],
                            device const block_q6_k* W2 [[buffer(2)]],
                            device const block_q6_k* W3 [[buffer(3)]],
                            device const void* x [[buffer(4)]],
                            device void* Y0 [[buffer(5)]],
                            device void* Y1 [[buffer(6)]],
                            device void* Y2 [[buffer(7)]],
                            device void* Y3 [[buffer(8)]],
                            constant GemvMultiParams& p [[buffer(9)]],
                            uint tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gr = tgpig * GEMV_BATCH_NSG + sgitg;
    const uint proj = gemv_multi_proj(gr, p);
    if (proj >= p.n_proj) return;
    const uint N = p.proj_n[proj];
    const uint row = gr - p.proj_start[proj];
    if (row >= N) return;

    device const block_q6_k* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    float sumf = 0.0f;
    device const block_q6_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        load_x8_half_pair(x, base_x +  0u, x_f16, x0a, x0b);
        load_x8_half_pair(x, base_x + 32u, x_f16, x1a, x1b);
        load_x8_half_pair(x, base_x + 64u, x_f16, x2a, x2b);
        load_x8_half_pair(x, base_x + 96u, x_f16, x3a, x3b);
        sumf += q6k_row_dot_fast(w_row + ib, half_idx, il, is,
                                 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0u) {
        store_act_f32(y, row, sumf, y_f16);
    }
}

kernel void gemv_multi_iq4_nl(device const block_iq4_nl* W0 [[buffer(0)]],
                              device const block_iq4_nl* W1 [[buffer(1)]],
                              device const block_iq4_nl* W2 [[buffer(2)]],
                              device const block_iq4_nl* W3 [[buffer(3)]],
                              device const void* x [[buffer(4)]],
                              device void* Y0 [[buffer(5)]],
                              device void* Y1 [[buffer(6)]],
                              device void* Y2 [[buffer(7)]],
                              device void* Y3 [[buffer(8)]],
                              constant GemvMultiParams& p [[buffer(9)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint gr = tgpig * GEMV_BATCH_NSG + sgitg;
    const uint proj = gemv_multi_proj(gr, p);
    if (proj >= p.n_proj) return;
    const uint N = p.proj_n[proj];
    const uint row = gr - p.proj_start[proj];
    if (row >= N) return;

    device const block_iq4_nl* W = proj == 0u ? W0 : (proj == 1u ? W1 : (proj == 2u ? W2 : W3));
    device void* y = proj == 0u ? Y0 : (proj == 1u ? Y1 : (proj == 2u ? Y2 : Y3));
    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;

    const uint ib_step = tiisg >> 2;
    const uint il = (tiisg & 3u) * 4u;

    float sumf = 0.0f;
    device const block_iq4_nl* w_row = W + size_t(row) * nb;
    for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
        const uint ib = ib0 + ib_step;
        if (ib < nb) {
            const uint base_x = ib * QK8_0 + il;
            const float4 x_lo = load_act4_f32(x, base_x, x_f16);
            const float4 x_hi = load_act4_f32(x, base_x + 16u, x_f16);
            device const block_iq4_nl* b = w_row + ib;
            const float d = float(b->d);
            device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
            const uchar4 q = as_type<uchar4>(uint32_t(q16[0]) | (uint32_t(q16[1]) << 16));
            const float4 w_lo = float4(
                kvalues_iq4nl_f[q.x & 0x0Fu], kvalues_iq4nl_f[q.y & 0x0Fu],
                kvalues_iq4nl_f[q.z & 0x0Fu], kvalues_iq4nl_f[q.w & 0x0Fu]);
            const float4 w_hi = float4(
                kvalues_iq4nl_f[q.x >> 4], kvalues_iq4nl_f[q.y >> 4],
                kvalues_iq4nl_f[q.z >> 4], kvalues_iq4nl_f[q.w >> 4]);
            sumf += d * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
        }
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0u) {
        store_act_f32(y, row, sumf, y_f16);
    }
}

// ---------------------------------------------------------------------------
// Zero-shared-memory simdgroup_matrix MMA kernels for small M (2 <= M <= 16).
//
// Each threadgroup runs 4 simdgroups (128 threads); each simdgroup computes
// an M x 8 output tile (M <= 16, split into two 8x8 FP32 accumulators when
// M > 8), giving 32 output rows per threadgroup with ZERO threadgroup memory
// and ZERO threadgroup barriers.
//
// All operands are populated directly in registers via thread_elements()
// using the Apple Silicon 8x8 simdgroup_matrix lane mapping:
//   r = ((tiisg >> 2) & 6u) | ((tiisg >> 1) & 1u)   in 0..7
//   c = (tiisg & 4u) | ((tiisg & 1u) << 1)          in {0, 2, 4, 6}
//   thread_elements()[0] -> (r, c), thread_elements()[1] -> (r, c + 1)
//
// For A = X[m_base..m_base+7, k0..k0+7]: (r, c..c+1) = (m_in, k_in..k_in+1).
// For B = W[row0..row0+7, k0..k0+7]^T:   (r, c..c+1) = (k_in, n_in..n_in+1).
// ---------------------------------------------------------------------------

#define MMA_NSG 4u
#define MMA_ROWS_PER_TG (MMA_NSG * 8u)

inline void mma_sg_rc(uint tiisg, thread uint& r, thread uint& c) {
    const uint qid = tiisg >> 2;
    r = (qid & 4u) | ((tiisg >> 1) & 3u);
    c = ((qid & 2u) << 1) | ((tiisg & 1u) << 1);
}

inline simdgroup_half8x8 mma_load_a_h(device const void* x, uint m_base, uint k0,
                                      uint M, uint K, uint r, uint c, bool x_f16) {
    simdgroup_half8x8 A;
    const uint gm = m_base + r;
    const uint gk = k0 + c;
    half e0 = 0.0h;
    half e1 = 0.0h;
    if (gm < M) {
        const size_t base = size_t(gm) * K + gk;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x);
            if (gk + 1u < K) {
                const half2 v = *reinterpret_cast<device const half2*>(xh + base);
                e0 = v.x;
                e1 = v.y;
            } else if (gk < K) {
                e0 = xh[base];
            }
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x);
            if (gk + 1u < K) {
                e0 = half(xf[base]);
                e1 = half(xf[base + 1u]);
            } else if (gk < K) {
                e0 = half(xf[base]);
            }
        }
    }
    A.thread_elements()[0] = e0;
    A.thread_elements()[1] = e1;
    return A;
}

inline simdgroup_float8x8 mma_load_a_f(device const void* x, uint m_base, uint k0,
                                       uint M, uint K, uint r, uint c, bool x_f16) {
    simdgroup_float8x8 A;
    const uint gm = m_base + r;
    const uint gk = k0 + c;
    float e0 = 0.0f;
    float e1 = 0.0f;
    if (gm < M) {
        const size_t base = size_t(gm) * K + gk;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x);
            if (gk + 1u < K) {
                const half2 v = *reinterpret_cast<device const half2*>(xh + base);
                e0 = float(v.x);
                e1 = float(v.y);
            } else if (gk < K) {
                e0 = float(xh[base]);
            }
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x);
            if (gk + 1u < K) {
                e0 = xf[base];
                e1 = xf[base + 1u];
            } else if (gk < K) {
                e0 = xf[base];
            }
        }
    }
    A.thread_elements()[0] = e0;
    A.thread_elements()[1] = e1;
    return A;
}

inline void mma_store_8x8(device void* y, thread const simdgroup_float8x8& C,
                          uint m_base, uint M, uint N, uint row0,
                          uint r, uint c, bool y_f16, bool add_to_y) {
    const uint gm = m_base + r;
    if (gm >= M) {
        return;
    }
    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const size_t row_off = size_t(gm) * N;
    if (gn0 < N) {
        gemv_store_or_add_f32(y, row_off + gn0, C.thread_elements()[0], y_f16, add_to_y);
    }
    if (gn1 < N) {
        gemv_store_or_add_f32(y, row_off + gn1, C.thread_elements()[1], y_f16, add_to_y);
    }
}

kernel void kernel_mul_mv_mma_f32(device const float* W [[buffer(0)]],
                                  device const void* x [[buffer(1)]],
                                  device void* y [[buffer(2)]],
                                  constant GemmParams& p [[buffer(3)]],
                                  uint tgpig [[threadgroup_position_in_grid]],
                                  uint tiisg [[thread_index_in_simdgroup]],
                                  uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const float* w0 = W + size_t(gn0) * K;
    device const float* w1 = W + size_t(gn1) * K;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 8u) {
        const uint gk = k0 + r;
        simdgroup_float8x8 B;
        if (gk < K) {
            B.thread_elements()[0] = v0 ? w0[gk] : 0.0f;
            B.thread_elements()[1] = v1 ? w1[gk] : 0.0f;
        } else {
            B.thread_elements()[0] = 0.0f;
            B.thread_elements()[1] = 0.0f;
        }
        const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
        simdgroup_multiply_accumulate(acc0, A0, B, acc0);
        if (has_m1) {
            const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
            simdgroup_multiply_accumulate(acc1, A1, B, acc1);
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

kernel void kernel_mul_mv_mma_f16(device const half* W [[buffer(0)]],
                                  device const void* x [[buffer(1)]],
                                  device void* y [[buffer(2)]],
                                  constant GemmParams& p [[buffer(3)]],
                                  uint tgpig [[threadgroup_position_in_grid]],
                                  uint tiisg [[thread_index_in_simdgroup]],
                                  uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const half* w0 = W + size_t(gn0) * K;
    device const half* w1 = W + size_t(gn1) * K;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 8u) {
        const uint gk = k0 + r;
        simdgroup_half8x8 B;
        if (gk < K) {
            B.thread_elements()[0] = v0 ? w0[gk] : 0.0h;
            B.thread_elements()[1] = v1 ? w1[gk] : 0.0h;
        } else {
            B.thread_elements()[0] = 0.0h;
            B.thread_elements()[1] = 0.0h;
        }
        const simdgroup_half8x8 A0 = mma_load_a_h(x, 0u, k0, M, K, r, c, x_f16);
        simdgroup_multiply_accumulate(acc0, A0, B, acc0);
        if (has_m1) {
            const simdgroup_half8x8 A1 = mma_load_a_h(x, 8u, k0, M, K, r, c, x_f16);
            simdgroup_multiply_accumulate(acc1, A1, B, acc1);
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

kernel void kernel_mul_mv_mma_q8_0(device const block_q8_0* W [[buffer(0)]],
                                   device const void* x [[buffer(1)]],
                                   device void* y [[buffer(2)]],
                                   constant GemmParams& p [[buffer(3)]],
                                   uint tgpig [[threadgroup_position_in_grid]],
                                   uint tiisg [[thread_index_in_simdgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const block_q8_0* w0 = W + size_t(gn0) * nb;
    device const block_q8_0* w1 = W + size_t(gn1) * nb;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        const float d0 = v0 ? float(w0[ib].d) : 0.0f;
        const float d1 = v1 ? float(w1[ib].d) : 0.0f;
        const uint k_blk = ib * QK8_0;

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            const uint k0 = k_blk + ks;
            const uint q_idx = ks + r;
            simdgroup_float8x8 B;
            B.thread_elements()[0] = v0 ? (d0 * float(w0[ib].qs[q_idx])) : 0.0f;
            B.thread_elements()[1] = v1 ? (d1 * float(w1[ib].qs[q_idx])) : 0.0f;

            const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
            simdgroup_multiply_accumulate(acc0, A0, B, acc0);
            if (has_m1) {
                const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
                simdgroup_multiply_accumulate(acc1, A1, B, acc1);
            }
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

inline void q4k_sub_scale_min(device const block_q4_k* b, uint j,
                              thread float& sc, thread float& mn) {
    const float d = float(b->d);
    const float dmin = float(b->dmin);
    uint8_t s, m;
    if (j < 4u) {
        s = b->scales[j] & 63u;
        m = b->scales[j + 4u] & 63u;
    } else {
        s = (b->scales[j + 4u] & 0x0Fu) | ((b->scales[j - 4u] >> 6) << 4);
        m = (b->scales[j + 4u] >> 4) | ((b->scales[j] >> 6) << 4);
    }
    sc = d * float(s);
    mn = dmin * float(m);
}

inline float q4k_dequant_elem(device const block_q4_k* b, uint k_in_blk, float sc, float mn) {
    const uint j = k_in_blk >> 5;           // 0..7
    const uint pair = j >> 1;               // 0..3 (64-element group)
    const bool is_hi = (j & 1u) != 0u;
    const uint byte_idx = pair * 32u + (k_in_blk & 31u);
    const uint qbyte = uint(b->qs[byte_idx]);
    const uint q4 = is_hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
    return sc * float(q4) - mn;
}

kernel void kernel_mul_mv_mma_q4_k(device const block_q4_k* W [[buffer(0)]],
                                   device const void* x [[buffer(1)]],
                                   device void* y [[buffer(2)]],
                                   constant GemmParams& p [[buffer(3)]],
                                   uint tgpig [[threadgroup_position_in_grid]],
                                   uint tiisg [[thread_index_in_simdgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const uint nb = K / QK_K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const block_q4_k* w0 = W + size_t(gn0) * nb;
    device const block_q4_k* w1 = W + size_t(gn1) * nb;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q4_k* b0 = w0 + ib;
        device const block_q4_k* b1 = w1 + ib;
        const uint k_blk = ib * QK_K;
        for (uint j = 0u; j < 8u; ++j) {
            float sc0 = 0.0f, mn0 = 0.0f, sc1 = 0.0f, mn1 = 0.0f;
            if (v0) q4k_sub_scale_min(b0, j, sc0, mn0);
            if (v1) q4k_sub_scale_min(b1, j, sc1, mn1);
            const uint k_sub = j * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                const uint k_in = k_sub + ks + r;
                const uint k0 = k_blk + k_sub + ks;
                simdgroup_float8x8 B;
                B.thread_elements()[0] = v0 ? q4k_dequant_elem(b0, k_in, sc0, mn0) : 0.0f;
                B.thread_elements()[1] = v1 ? q4k_dequant_elem(b1, k_in, sc1, mn1) : 0.0f;
                const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
                simdgroup_multiply_accumulate(acc0, A0, B, acc0);
                if (has_m1) {
                    const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
                    simdgroup_multiply_accumulate(acc1, A1, B, acc1);
                }
            }
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

inline void q5k_sub_scale_min(device const block_q5_k* b, uint j,
                              thread float& sc, thread float& mn) {
    const float d = float(b->d);
    const float dmin = float(b->dmin);
    uint8_t s, m;
    if (j < 4u) {
        s = b->scales[j] & 63u;
        m = b->scales[j + 4u] & 63u;
    } else {
        s = (b->scales[j + 4u] & 0x0Fu) | ((b->scales[j - 4u] >> 6) << 4);
        m = (b->scales[j + 4u] >> 4) | ((b->scales[j] >> 6) << 4);
    }
    sc = d * float(s);
    mn = dmin * float(m);
}

inline float q5k_dequant_elem(device const block_q5_k* b, uint k_in_blk, float sc, float mn) {
    const uint j = k_in_blk >> 5;           // 0..7
    const uint pair = j >> 1;               // 0..3
    const bool is_hi = (j & 1u) != 0u;
    const uint l = k_in_blk & 31u;
    const uint qbyte = uint(b->qs[pair * 32u + l]);
    const uint q4 = is_hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
    const uint qh = ((uint(b->qh[l]) >> j) & 1u) << 4;
    return sc * float(q4 | qh) - mn;
}

kernel void kernel_mul_mv_mma_q5_k(device const block_q5_k* W [[buffer(0)]],
                                   device const void* x [[buffer(1)]],
                                   device void* y [[buffer(2)]],
                                   constant GemmParams& p [[buffer(3)]],
                                   uint tgpig [[threadgroup_position_in_grid]],
                                   uint tiisg [[thread_index_in_simdgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const uint nb = K / QK_K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const block_q5_k* w0 = W + size_t(gn0) * nb;
    device const block_q5_k* w1 = W + size_t(gn1) * nb;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_k* b0 = w0 + ib;
        device const block_q5_k* b1 = w1 + ib;
        const uint k_blk = ib * QK_K;
        for (uint j = 0u; j < 8u; ++j) {
            float sc0 = 0.0f, mn0 = 0.0f, sc1 = 0.0f, mn1 = 0.0f;
            if (v0) q5k_sub_scale_min(b0, j, sc0, mn0);
            if (v1) q5k_sub_scale_min(b1, j, sc1, mn1);
            const uint k_sub = j * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                const uint k_in = k_sub + ks + r;
                const uint k0 = k_blk + k_sub + ks;
                simdgroup_float8x8 B;
                B.thread_elements()[0] = v0 ? q5k_dequant_elem(b0, k_in, sc0, mn0) : 0.0f;
                B.thread_elements()[1] = v1 ? q5k_dequant_elem(b1, k_in, sc1, mn1) : 0.0f;
                const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
                simdgroup_multiply_accumulate(acc0, A0, B, acc0);
                if (has_m1) {
                    const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
                    simdgroup_multiply_accumulate(acc1, A1, B, acc1);
                }
            }
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

inline float q6k_dequant_elem(device const block_q6_k* b, uint k_in_blk, float d) {
    const uint half_idx = k_in_blk >> 7;    // 0..1
    const uint rem = k_in_blk & 127u;       // 0..127
    const uint q = rem >> 5;                // 0..3
    const uint l = rem & 31u;               // 0..31
    const uint ql_off = 64u * half_idx + ((q & 1u) ? 32u : 0u) + l;
    const uint qh_off = 32u * half_idx + l;
    const uint ql_byte = uint(b->ql[ql_off]);
    const uint qh_byte = uint(b->qh[qh_off]);
    const uint low4 = (q >= 2u) ? (ql_byte >> 4) : (ql_byte & 0x0Fu);
    const uint hi2 = (qh_byte >> (2u * q)) & 0x03u;
    const int q6 = int(low4 | (hi2 << 4)) - 32;
    const uint is = 8u * half_idx + (l >> 4) + 2u * q;
    return d * float(b->scales[is]) * float(q6);
}

kernel void kernel_mul_mv_mma_q6_k(device const block_q6_k* W [[buffer(0)]],
                                   device const void* x [[buffer(1)]],
                                   device void* y [[buffer(2)]],
                                   constant GemmParams& p [[buffer(3)]],
                                   uint tgpig [[threadgroup_position_in_grid]],
                                   uint tiisg [[thread_index_in_simdgroup]],
                                   uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const uint nb = K / QK_K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const block_q6_k* w0 = W + size_t(gn0) * nb;
    device const block_q6_k* w1 = W + size_t(gn1) * nb;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_k* b0 = w0 + ib;
        device const block_q6_k* b1 = w1 + ib;
        const float d0 = v0 ? float(b0->d) : 0.0f;
        const float d1 = v1 ? float(b1->d) : 0.0f;
        const uint k_blk = ib * QK_K;
        for (uint ks = 0u; ks < QK_K; ks += 8u) {
            const uint k_in = ks + r;
            const uint k0 = k_blk + ks;
            simdgroup_float8x8 B;
            B.thread_elements()[0] = v0 ? q6k_dequant_elem(b0, k_in, d0) : 0.0f;
            B.thread_elements()[1] = v1 ? q6k_dequant_elem(b1, k_in, d1) : 0.0f;
            const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
            simdgroup_multiply_accumulate(acc0, A0, B, acc0);
            if (has_m1) {
                const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
                simdgroup_multiply_accumulate(acc1, A1, B, acc1);
            }
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}

inline float iq4xs_sub_scale(device const block_iq4_xs* b, uint j, float d) {
    const uint low4 = (uint(b->scales_l[j >> 1]) >> (4u * (j & 1u))) & 0x0Fu;
    const uint high2 = (uint(b->scales_h) >> (2u * j)) & 0x03u;
    const int ls = int(low4 | (high2 << 4)) - 32;
    return d * float(ls);
}

inline float iq4xs_dequant_elem(device const block_iq4_xs* b, uint k_in_blk, float dl) {
    const uint j = k_in_blk >> 5;
    const uint l = k_in_blk & 31u;
    const bool is_hi = l >= 16u;
    const uint qbyte = uint(b->qs[16u * j + (l & 15u)]);
    const uint idx = is_hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
    return dl * float(kvalues_iq4nl[idx]);
}

kernel void kernel_mul_mv_mma_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                                     device const void* x [[buffer(1)]],
                                     device void* y [[buffer(2)]],
                                     constant GemmParams& p [[buffer(3)]],
                                     uint tgpig [[threadgroup_position_in_grid]],
                                     uint tiisg [[thread_index_in_simdgroup]],
                                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * MMA_NSG + sgitg) * 8u;
    if (row0 >= p.N) {
        return;
    }
    const uint M = min(p.M, 16u);
    const uint N = p.N;
    const uint K = p.K;
    const uint nb = K / QK_K;
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool y_f16 = (p.flags & 2u) != 0u;
    const bool add_to_y = (p.flags & 4u) != 0u;
    const bool has_m1 = (M > 8u);

    uint r, c;
    mma_sg_rc(tiisg, r, c);

    const uint gn0 = row0 + c;
    const uint gn1 = gn0 + 1u;
    const bool v0 = (gn0 < N);
    const bool v1 = (gn1 < N);
    device const block_iq4_xs* w0 = W + size_t(gn0) * nb;
    device const block_iq4_xs* w1 = W + size_t(gn1) * nb;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_iq4_xs* b0 = w0 + ib;
        device const block_iq4_xs* b1 = w1 + ib;
        const float d0 = v0 ? float(b0->d) : 0.0f;
        const float d1 = v1 ? float(b1->d) : 0.0f;
        const uint k_blk = ib * QK_K;
        for (uint j = 0u; j < 8u; ++j) {
            const float dl0 = v0 ? iq4xs_sub_scale(b0, j, d0) : 0.0f;
            const float dl1 = v1 ? iq4xs_sub_scale(b1, j, d1) : 0.0f;
            const uint k_sub = j * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                const uint k_in = k_sub + ks + r;
                const uint k0 = k_blk + k_sub + ks;
                simdgroup_float8x8 B;
                B.thread_elements()[0] = v0 ? iq4xs_dequant_elem(b0, k_in, dl0) : 0.0f;
                B.thread_elements()[1] = v1 ? iq4xs_dequant_elem(b1, k_in, dl1) : 0.0f;
                const simdgroup_float8x8 A0 = mma_load_a_f(x, 0u, k0, M, K, r, c, x_f16);
                simdgroup_multiply_accumulate(acc0, A0, B, acc0);
                if (has_m1) {
                    const simdgroup_float8x8 A1 = mma_load_a_f(x, 8u, k0, M, K, r, c, x_f16);
                    simdgroup_multiply_accumulate(acc1, A1, B, acc1);
                }
            }
        }
    }

    mma_store_8x8(y, acc0, 0u, M, N, row0, r, c, y_f16, add_to_y);
    if (has_m1) {
        mma_store_8x8(y, acc1, 8u, M, N, row0, r, c, y_f16, add_to_y);
    }
}
