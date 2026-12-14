// Vectorized decode GEMV kernels (M = 1, y = W * x).
// Each threadgroup runs 2 simdgroups (64 threads); each simdgroup computes NR=4
// output rows simultaneously, sharing x loads and using SIMD reduction.

#define GEMV_NR 4
#define GEMV_NSG 2

kernel void gemv_f32(device const float* W [[buffer(0)]],
                     device const void* x [[buffer(1)]],
                     device void* y [[buffer(2)]],
                     constant GemvParams& p [[buffer(3)]],
                     uint tgpig [[threadgroup_position_in_grid]],
                     uint tiisg [[thread_index_in_simdgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint K = p.K;

    float sumf[GEMV_NR] = {0.0f};
    const uint k_vec = K & ~3u;

    for (uint k = tiisg * 4u; k < k_vec; k += 32u * 4u) {
        float4 xv;
        if (x_f16) {
            half4 xh = *reinterpret_cast<device const half4*>(
                reinterpret_cast<device const half*>(x) + k);
            xv = float4(xh);
        } else {
            xv = *reinterpret_cast<device const float4*>(
                reinterpret_cast<device const float*>(x) + k);
        }
        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                float4 wv = *reinterpret_cast<device const float4*>(
                    W + size_t(row0 + r) * K + k);
                sumf[r] += dot(wv, xv);
            }
        }
    }

    for (uint k = k_vec + tiisg; k < K; k += 32u) {
        float xv = load_act_f32(x, k, x_f16);
        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                sumf[r] += W[size_t(row0 + r) * K + k] * xv;
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_f16(device const half* W [[buffer(0)]],
                     device const void* x [[buffer(1)]],
                     device void* y [[buffer(2)]],
                     constant GemvParams& p [[buffer(3)]],
                     uint tgpig [[threadgroup_position_in_grid]],
                     uint tiisg [[thread_index_in_simdgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint K = p.K;

    float sumf[GEMV_NR] = {0.0f};
    const uint k_vec = K & ~3u;

    for (uint k = tiisg * 4u; k < k_vec; k += 32u * 4u) {
        float4 xv;
        if (x_f16) {
            half4 xh = *reinterpret_cast<device const half4*>(
                reinterpret_cast<device const half*>(x) + k);
            xv = float4(xh);
        } else {
            xv = *reinterpret_cast<device const float4*>(
                reinterpret_cast<device const float*>(x) + k);
        }
        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                half4 wh = *reinterpret_cast<device const half4*>(
                    W + size_t(row0 + r) * K + k);
                sumf[r] += dot(float4(wh), xv);
            }
        }
    }

    for (uint k = k_vec + tiisg; k < K; k += 32u) {
        float xv = load_act_f32(x, k, x_f16);
        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                sumf[r] += float(W[size_t(row0 + r) * K + k]) * xv;
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

inline float4 load_act4_f32(device const void* buf, uint idx, bool is_f16) {
    if (is_f16) {
        return float4(*reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(buf) + idx));
    }
    return *reinterpret_cast<device const float4*>(
        reinterpret_cast<device const float*>(buf) + idx);
}

kernel void gemv_q8_0(device const block_q8_0* W [[buffer(0)]],
                      device const void* x [[buffer(1)]],
                      device void* y [[buffer(2)]],
                      constant GemvParams& p [[buffer(3)]],
                      uint tgpig [[threadgroup_position_in_grid]],
                      uint tiisg [[thread_index_in_simdgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    // 4 simdgroups * 2 rows/simdgroup = 8 rows/TG (64 or 128 threads? Wait: dense_kernels.mm dispatches 64 threads = 2 simdgroups!)
    // Keep 2 simdgroups * 4 rows/simdgroup = 8 rows/TG, and fix 2-byte aligned loads + unroll 2x blocks!
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;

    // 32 threads: ib_local in [0, 1], il in [0, 15] * 2 (2-byte aligned char2 loads!)
    const uint ib_local = tiisg >> 4;
    const uint il = (tiisg & 15u) * 2u;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint xk = ib * QK8_0 + il;
        float2 xv;
        if (x_f16) {
            xv = float2(*reinterpret_cast<device const half2*>(
                reinterpret_cast<device const half*>(x) + xk));
        } else {
            xv = *reinterpret_cast<device const float2*>(
                reinterpret_cast<device const float*>(x) + xk);
        }
        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                device const block_q8_0* b = W + size_t(row0 + r) * nb + ib;
                const char2 q = *reinterpret_cast<device const char2*>(b->qs + il);
                sumf[r] += float(b->d) * dot(float2(q), xv);
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

inline void unpack_q4k_pair(uint ir, device const uint8_t* scales,
                            thread float& sc0, thread float& m0,
                            thread float& sc1, thread float& m1) {
    device const uint16_t* s16 = reinterpret_cast<device const uint16_t*>(scales);
    const uint32_t km0 = uint32_t(s16[0]) | (uint32_t(s16[1]) << 16);
    const uint32_t km1 = uint32_t(s16[2]) | (uint32_t(s16[3]) << 16);
    const uint32_t km2 = uint32_t(s16[4]) | (uint32_t(s16[5]) << 16);
    if (ir < 2u) {
        const uint sh = 16u * ir;
        sc0 = float((km0 >> sh) & 0x3Fu);
        sc1 = float((km0 >> (sh + 8u)) & 0x3Fu);
        m0  = float((km1 >> sh) & 0x3Fu);
        m1  = float((km1 >> (sh + 8u)) & 0x3Fu);
    } else {
        const uint sh = 16u * (ir - 2u);
        const uint32_t lo = (km2 >> sh) & 0xFFFFu;
        const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
        const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
        sc0 = float((lo & 0x0Fu) | ((hi0 >> 6) << 4) & 0x3Fu);
        sc1 = float(((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4)));
        m0  = float(((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x3Fu));
        m1  = float(((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4)));
    }
}

kernel void gemv_q4_k(device const block_q4_k* W [[buffer(0)]],
                      device const void* x [[buffer(1)]],
                      device void* y [[buffer(2)]],
                      constant GemvParams& p [[buffer(3)]],
                      uint tgpig [[threadgroup_position_in_grid]],
                      uint tiisg [[thread_index_in_simdgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    // 32 threads: 2 blocks per iteration (16 threads per block)
    // ib_local in [0, 1], ir in [0, 3] (64-elem group), il in {0, 8, 16, 24} (8 bytes = 16 elems)
    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ir = t16 >> 2;
    const uint il = (t16 & 3u) * 8u;

    float sumf[GEMV_NR] = {0.0f};
    const uint nr = min(uint(GEMV_NR), p.N - row0);

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint base_x = ib * QK_K + ir * 64u + il;
        const float4 x_lo0 = load_act4_f32(x, base_x + 0u, x_f16);
        const float4 x_lo1 = load_act4_f32(x, base_x + 4u, x_f16);
        const float4 x_hi0 = load_act4_f32(x, base_x + 32u, x_f16);
        const float4 x_hi1 = load_act4_f32(x, base_x + 36u, x_f16);
        const float sum_x_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w + x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
        const float sum_x_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w + x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;

        for (uint r = 0; r < nr; ++r) {
            device const block_q4_k* b = W + size_t(row0 + r) * nb + ib;
            const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
            device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
            const uint32_t km0 = s32[0];
            const uint32_t km1 = s32[1];
            const uint32_t km2 = s32[2];
            const uint sh = 16u * (ir & 1u);
            const uint32_t lo = (km2 >> sh) & 0xFFFFu;
            const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
            const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
            const bool hi_ir = (ir >= 2u);
            const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
            const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
            const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
            const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

            const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 32u * ir + il);
            const uchar4 q0 = as_type<uchar4>(q64.x);
            const uchar4 q1 = as_type<uchar4>(q64.y);

            const float dot_lo = dot(float4(q0 & 0x0Fu), x_lo0) + dot(float4(q1 & 0x0Fu), x_lo1);
            const float dot_hi = dot(float4(q0 >> 4),    x_hi0) + dot(float4(q1 >> 4),    x_hi1);

            sumf[r] += dd.x * (sc0 * dot_lo + sc1 * dot_hi)
                     - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_q5_k(device const block_q5_k* W [[buffer(0)]],
                      device const void* x [[buffer(1)]],
                      device void* y [[buffer(2)]],
                      constant GemvParams& p [[buffer(3)]],
                      uint tgpig [[threadgroup_position_in_grid]],
                      uint tiisg [[thread_index_in_simdgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ir = t16 >> 2;
    const uint il = (t16 & 3u) * 8u;
    const uint sh0 = 2u * ir;
    const uint sh1 = 2u * ir + 1u;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint base_x = ib * QK_K + ir * 64u + il;
        const float4 x_lo0 = load_act4_f32(x, base_x + 0u, x_f16);
        const float4 x_lo1 = load_act4_f32(x, base_x + 4u, x_f16);
        const float4 x_hi0 = load_act4_f32(x, base_x + 32u, x_f16);
        const float4 x_hi1 = load_act4_f32(x, base_x + 36u, x_f16);
        const float sum_x_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w + x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
        const float sum_x_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w + x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;

        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                device const block_q5_k* b = W + size_t(row0 + r) * nb + ib;
                const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
                device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
                const uint32_t km0 = s32[0];
                const uint32_t km1 = s32[1];
                float sc0, m0, sc1, m1;
                if (ir < 2u) {
                    const uint sh = 16u * ir;
                    sc0 = float((km0 >> sh) & 0x3Fu);
                    sc1 = float((km0 >> (sh + 8u)) & 0x3Fu);
                    m0  = float((km1 >> sh) & 0x3Fu);
                    m1  = float((km1 >> (sh + 8u)) & 0x3Fu);
                } else {
                    const uint32_t km2 = s32[2];
                    const uint sh = 16u * (ir - 2u);
                    const uint32_t lo = (km2 >> sh) & 0xFFFFu;
                    const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
                    const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
                    sc0 = float((lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u));
                    sc1 = float(((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u));
                    m0  = float(((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u));
                    m1  = float(((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u));
                }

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

                const float dot_lo = dot(q_lo0, x_lo0) + dot(q_lo1, x_lo1);
                const float dot_hi = dot(q_hi0, x_hi0) + dot(q_hi1, x_hi1);

                sumf[r] += dd.x * (sc0 * dot_lo + sc1 * dot_hi)
                         - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_q6_k(device const block_q6_k* W [[buffer(0)]],
                      device const void* x [[buffer(1)]],
                      device void* y [[buffer(2)]],
                      constant GemvParams& p [[buffer(3)]],
                      uint tgpig [[threadgroup_position_in_grid]],
                      uint tiisg [[thread_index_in_simdgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    // 32 threads: 2 blocks per iteration (16 threads per block, 4 elems per thread)
    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint half_idx = t16 >> 3;
    const uint il = (t16 & 7u) * 4u;
    const uint is = il >> 4;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        const float4 x0 = load_act4_f32(x, base_x +  0u, x_f16);
        const float4 x1 = load_act4_f32(x, base_x + 32u, x_f16);
        const float4 x2 = load_act4_f32(x, base_x + 64u, x_f16);
        const float4 x3 = load_act4_f32(x, base_x + 96u, x_f16);

        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                device const block_q6_k* b = W + size_t(row0 + r) * nb + ib;
                device const uint8_t* ql = b->ql + 64u * half_idx + il;
                device const uint8_t* qh = b->qh + 32u * half_idx + il;
                device const int8_t* sc = b->scales + 8u * half_idx + is;

                const uchar4 ql0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql));
                const uchar4 ql1 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(ql + 32u));
                const uchar4 qh0 = as_type<uchar4>(*reinterpret_cast<device const ushort2*>(qh));

                const float4 q1 = float4(int4((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
                const float4 q2 = float4(int4((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
                const float4 q3 = float4(int4((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
                const float4 q4 = float4(int4((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);

                const float d = float(b->d);
                const float acc = float(sc[0]) * dot(q1, x0)
                                + float(sc[2]) * dot(q2, x1)
                                + float(sc[4]) * dot(q3, x2)
                                + float(sc[6]) * dot(q4, x3);
                sumf[r] += d * acc;
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                        device const void* x [[buffer(1)]],
                        device void* y [[buffer(2)]],
                        constant GemvParams& p [[buffer(3)]],
                        uint tgpig [[threadgroup_position_in_grid]],
                        uint tiisg [[thread_index_in_simdgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    // 32 threads: ib_sub in [0, 7] (sub-block of 32), il in {0, 4, 8, 12}
    const uint ib_sub = tiisg >> 2;
    const uint il = (tiisg & 3u) * 4u;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        const uint base_x = ib * QK_K + ib_sub * 32u + il;
        const float4 x_lo = load_act4_f32(x, base_x, x_f16);
        const float4 x_hi = load_act4_f32(x, base_x + 16u, x_f16);

        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                device const block_iq4_xs* b = W + size_t(row0 + r) * nb + ib;
                const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
                const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
                const int ls = int(low4 | (high2 << 4)) - 32;
                const float dl = float(b->d) * float(ls);

                const uchar4 q = *reinterpret_cast<device const uchar4*>(b->qs + 16u * ib_sub + il);
                const float4 w_lo = float4(
                    float(kvalues_iq4nl[q.x & 0x0Fu]),
                    float(kvalues_iq4nl[q.y & 0x0Fu]),
                    float(kvalues_iq4nl[q.z & 0x0Fu]),
                    float(kvalues_iq4nl[q.w & 0x0Fu]));
                const float4 w_hi = float4(
                    float(kvalues_iq4nl[q.x >> 4]),
                    float(kvalues_iq4nl[q.y >> 4]),
                    float(kvalues_iq4nl[q.z >> 4]),
                    float(kvalues_iq4nl[q.w >> 4]));
                sumf[r] += dl * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_iq4_nl(device const block_iq4_nl* W [[buffer(0)]],
                        device const void* x [[buffer(1)]],
                        device void* y [[buffer(2)]],
                        constant GemvParams& p [[buffer(3)]],
                        uint tgpig [[threadgroup_position_in_grid]],
                        uint tiisg [[thread_index_in_simdgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;

    // 32 threads: 8 blocks per step (ib_step = tiisg >> 2), 4 bytes per thread (il = (tiisg & 3) * 4)
    const uint ib_step = tiisg >> 2;
    const uint il = (tiisg & 3u) * 4u;

    float sumf[GEMV_NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
        const uint ib = ib0 + ib_step;
        if (ib < nb) {
            const uint base_x = ib * QK8_0 + il;
            const float4 x_lo = load_act4_f32(x, base_x, x_f16);
            const float4 x_hi = load_act4_f32(x, base_x + 16u, x_f16);

            for (uint r = 0; r < GEMV_NR; ++r) {
                if (row0 + r < p.N) {
                    device const block_iq4_nl* b = W + size_t(row0 + r) * nb + ib;
                    const float d = float(b->d);
                    const uint8_t q0 = b->qs[il + 0u];
                    const uint8_t q1 = b->qs[il + 1u];
                    const uint8_t q2 = b->qs[il + 2u];
                    const uint8_t q3 = b->qs[il + 3u];
                    const float4 w_lo = float4(
                        float(kvalues_iq4nl[q0 & 0x0Fu]),
                        float(kvalues_iq4nl[q1 & 0x0Fu]),
                        float(kvalues_iq4nl[q2 & 0x0Fu]),
                        float(kvalues_iq4nl[q3 & 0x0Fu]));
                    const float4 w_hi = float4(
                        float(kvalues_iq4nl[q0 >> 4]),
                        float(kvalues_iq4nl[q1 >> 4]),
                        float(kvalues_iq4nl[q2 >> 4]),
                        float(kvalues_iq4nl[q3 >> 4]));
                    sumf[r] += d * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
                }
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_iq3_s(device const block_iq3_s* W [[buffer(0)]],
                       device const void* x [[buffer(1)]],
                       device void* y [[buffer(2)]],
                       constant GemvParams& p [[buffer(3)]],
                       uint tgpig [[threadgroup_position_in_grid]],
                       uint tiisg [[thread_index_in_simdgroup]],
                       uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    // 32 threads: ib_sub in [0, 7] (sub-block of 32), l in [0, 3] (8 elements per thread)
    const uint ib_sub = tiisg >> 2;
    const uint l = tiisg & 3u;

    float sumf[GEMV_NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        const uint base_x = ib * QK_K + ib_sub * 32u + l * 8u;
        const float4 x_lo = load_act4_f32(x, base_x, x_f16);
        const float4 x_hi = load_act4_f32(x, base_x + 4u, x_f16);

        for (uint r = 0; r < GEMV_NR; ++r) {
            if (row0 + r < p.N) {
                device const block_iq3_s* b = W + size_t(row0 + r) * nb + ib;
                const uint8_t s_byte = b->scales[ib_sub >> 1];
                const uint s4 = (ib_sub & 1u) ? (s_byte >> 4) : (s_byte & 0x0Fu);
                const float db = float(b->d) * float(1u + 2u * s4);

                const uint qh_byte = b->qh[ib_sub];
                const uint qs_off = ib_sub * 8u + 2u * l;
                const uint idx1 = uint(b->qs[qs_off + 0u]) | ((qh_byte << (8u - 2u * l)) & 256u);
                const uint idx2 = uint(b->qs[qs_off + 1u]) | ((qh_byte << (7u - 2u * l)) & 256u);
                const uint32_t g1 = iq3s_grid[idx1];
                const uint32_t g2 = iq3s_grid[idx2];
                const uint sign_byte = b->signs[ib_sub * 4u + l];

                const float4 w1 = float4(
                    float((g1 >>  0) & 0xFFu) * ((sign_byte & 0x01u) ? -1.0f : 1.0f),
                    float((g1 >>  8) & 0xFFu) * ((sign_byte & 0x02u) ? -1.0f : 1.0f),
                    float((g1 >> 16) & 0xFFu) * ((sign_byte & 0x04u) ? -1.0f : 1.0f),
                    float((g1 >> 24) & 0xFFu) * ((sign_byte & 0x08u) ? -1.0f : 1.0f));
                const float4 w2 = float4(
                    float((g2 >>  0) & 0xFFu) * ((sign_byte & 0x10u) ? -1.0f : 1.0f),
                    float((g2 >>  8) & 0xFFu) * ((sign_byte & 0x20u) ? -1.0f : 1.0f),
                    float((g2 >> 16) & 0xFFu) * ((sign_byte & 0x40u) ? -1.0f : 1.0f),
                    float((g2 >> 24) & 0xFFu) * ((sign_byte & 0x80u) ? -1.0f : 1.0f));
                sumf[r] += db * (dot(w1, x_lo) + dot(w2, x_hi));
            }
        }
    }

    for (uint r = 0; r < GEMV_NR; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0 && (row0 + r) < p.N) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}
