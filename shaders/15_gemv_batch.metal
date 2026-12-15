// Weight-reusing small-batch GEMV kernels (2 <= M <= 8, Y = X * W^T).
// Each threadgroup runs 4 simdgroups (128 threads); each simdgroup computes 1
// output row across M tokens simultaneously, loading and dequantizing W once
// and keeping all M accumulators in registers (float4 sum_a, sum_b).

#define GEMV_BATCH_NSG 4u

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

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q8_0* w_row = W + size_t(row) * nb;

    for (uint ib = ib_local; ib < nb; ib += 8u) {
        device const block_q8_0* b = w_row + ib;
        const float d = float(b->d);
        device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
        const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
        const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16);
        const float4 w0 = d * float4(as_type<char4>(u0));
        const float4 w1 = d * float4(as_type<char4>(u1));
        const uint xk = ib * QK8_0 + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w0, load_act4_f32(x, size_t(m) * K + xk + 0u, x_f16)) +
            dot(w1, load_act4_f32(x, size_t(m) * K + xk + 4u, x_f16)));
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
    const uint row = tgpig * GEMV_BATCH_NSG + sgitg;
    if (row >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint M = min(p.M, 8u);
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ir = tiisg >> 3;
    const uint il = (tiisg & 7u) * 4u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q4_k* w_row = W + size_t(row) * nb;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q4_k* b = w_row + ib;
        const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
        const float2 dd = float2(as_type<half2>(hdr.x));
        const uint32_t km0 = hdr.y, km1 = hdr.z, km2 = hdr.w;
        const uint32_t lo = (km2 >> sh) & 0xFFFFu;
        const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
        const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
        const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
        const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
        const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
        const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

        const uint32_t q32 = *reinterpret_cast<device const uint32_t*>(b->qs + 32u * ir + il);
        const uchar4 q0 = as_type<uchar4>(q32);
        const float4 w_lo = (dd.x * sc0) * float4(q0 & 0x0Fu) - (dd.y * m0);
        const float4 w_hi = (dd.x * sc1) * float4(q0 >> 4)    - (dd.y * m1);

        const uint base_x = ib * QK_K + ir * 64u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w_lo, load_act4_f32(x, size_t(m) * K + base_x + 0u, x_f16)) +
            dot(w_hi, load_act4_f32(x, size_t(m) * K + base_x + 32u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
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

        const float d_sc0 = dd.x * sc0;
        const float d_sc1 = dd.x * sc1;
        const float dm0 = dd.y * m0;
        const float dm1 = dd.y * m1;

        const float4 w_lo0 = d_sc0 * float4((q0 & 0x0Fu) | (((hm0 >> sh0) & 1u) << 4)) - dm0;
        const float4 w_lo1 = d_sc0 * float4((q1 & 0x0Fu) | (((hm1 >> sh0) & 1u) << 4)) - dm0;
        const float4 w_hi0 = d_sc1 * float4((q0 >> 4)    | (((hm0 >> sh1) & 1u) << 4)) - dm1;
        const float4 w_hi1 = d_sc1 * float4((q1 >> 4)    | (((hm1 >> sh1) & 1u) << 4)) - dm1;

        const uint base_x = ib * QK_K + ir * 64u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w_lo0, load_act4_f32(x, size_t(m) * K + base_x + 0u, x_f16)) +
            dot(w_lo1, load_act4_f32(x, size_t(m) * K + base_x + 4u, x_f16)) +
            dot(w_hi0, load_act4_f32(x, size_t(m) * K + base_x + 32u, x_f16)) +
            dot(w_hi1, load_act4_f32(x, size_t(m) * K + base_x + 36u, x_f16)));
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
        const float4 w1 = (d * float(sc[0])) * float4(int4((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
        const float4 w2 = (d * float(sc[2])) * float4(int4((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
        const float4 w3 = (d * float(sc[4])) * float4(int4((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
        const float4 w4 = (d * float(sc[6])) * float4(int4((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);

        const uint base_x = ib * QK_K + half_idx * 128u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w1, load_act4_f32(x, size_t(m) * K + base_x +  0u, x_f16)) +
            dot(w2, load_act4_f32(x, size_t(m) * K + base_x + 32u, x_f16)) +
            dot(w3, load_act4_f32(x, size_t(m) * K + base_x + 64u, x_f16)) +
            dot(w4, load_act4_f32(x, size_t(m) * K + base_x + 96u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_batch_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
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
    const uint il = (tiisg & 3u) * 4u;

    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_iq4_xs* w_row = W + size_t(row) * nb;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_iq4_xs* b = w_row + ib;
        const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
        const float d = float(as_type<half2>(hdr.x).x);
        const uint scales_h = hdr.x >> 16;
        const uint scales_l = hdr.y;
        const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
        const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
        const int ls = int(low4 | (high2 << 4)) - 32;
        const float dl = d * float(ls);

        const uchar4 q = *reinterpret_cast<device const uchar4*>(b->qs + 16u * ib_sub + il);
        const float4 w_lo = dl * float4(kvalues_iq4nl_f[q.x & 0x0Fu], kvalues_iq4nl_f[q.y & 0x0Fu], kvalues_iq4nl_f[q.z & 0x0Fu], kvalues_iq4nl_f[q.w & 0x0Fu]);
        const float4 w_hi = dl * float4(kvalues_iq4nl_f[q.x >> 4],    kvalues_iq4nl_f[q.y >> 4],    kvalues_iq4nl_f[q.z >> 4],    kvalues_iq4nl_f[q.w >> 4]);

        const uint base_x = ib * QK_K + ib_sub * 32u + il;
        GEMV_BATCH_ACC_8(M, sum_a, sum_b,
            dot(w_lo, load_act4_f32(x, size_t(m) * K + base_x +  0u, x_f16)) +
            dot(w_hi, load_act4_f32(x, size_t(m) * K + base_x + 16u, x_f16)));
    }

    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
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
