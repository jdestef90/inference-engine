// Vectorized decode GEMV kernels (M = 1, y = W * x).
// Each threadgroup runs 4 simdgroups (128 threads); each simdgroup computes NR=4
// output rows simultaneously, sharing x loads and using SIMD reduction.

#define GEMV_NR 4
#define GEMV_NSG 4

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
    const uint row0 = (tgpig * GEMV_NSG + sgitg) * GEMV_NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;
    const uint nr = min(uint(GEMV_NR), p.N - row0);

    // 32 threads: 8 blocks per step (ib_local in [0, 7]), 8 elements per thread (il in {0, 8, 16, 24})
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float sumf[GEMV_NR] = {0.0f};

    if (nr == GEMV_NR) {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            const float4 xv0 = load_act4_f32(x, xk + 0u, x_f16);
            const float4 xv1 = load_act4_f32(x, xk + 4u, x_f16);
            for (uint r = 0; r < GEMV_NR; r += 2u) {
                device const block_q8_0* b0 = W + size_t(row0 + r) * nb + ib;
                device const block_q8_0* b1 = W + size_t(row0 + r + 1u) * nb + ib;
                const float d0 = float(b0->d);
                device const uint16_t* q16_0 = reinterpret_cast<device const uint16_t*>(b0->qs + il);
                const uint32_t w00 = uint32_t(q16_0[0]) | (uint32_t(q16_0[1]) << 16);
                const uint32_t w01 = uint32_t(q16_0[2]) | (uint32_t(q16_0[3]) << 16);
                const float d1 = float(b1->d);
                device const uint16_t* q16_1 = reinterpret_cast<device const uint16_t*>(b1->qs + il);
                const uint32_t w10 = uint32_t(q16_1[0]) | (uint32_t(q16_1[1]) << 16);
                const uint32_t w11 = uint32_t(q16_1[2]) | (uint32_t(q16_1[3]) << 16);
                sumf[r + 0u] += d0 * (dot(float4(as_type<char4>(w00)), xv0) + dot(float4(as_type<char4>(w01)), xv1));
                sumf[r + 1u] += d1 * (dot(float4(as_type<char4>(w10)), xv0) + dot(float4(as_type<char4>(w11)), xv1));
            }
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 8u) {
            const uint xk = ib * QK8_0 + il;
            const float4 xv0 = load_act4_f32(x, xk + 0u, x_f16);
            const float4 xv1 = load_act4_f32(x, xk + 4u, x_f16);
            for (uint r = 0; r < nr; ++r) {
                device const block_q8_0* b = W + size_t(row0 + r) * nb + ib;
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
                const uint32_t w0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
                const uint32_t w1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16);
                const char4 q0 = as_type<char4>(w0);
                const char4 q1 = as_type<char4>(w1);
                sumf[r] += float(b->d) * (dot(float4(q0), xv0) + dot(float4(q1), xv1));
            }
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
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
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint row0 = (tgpig * NSG + sgitg) * NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    // 32 threads: 4 blocks per iteration (8 threads per block)
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint ir = t8 >> 1;
    const uint il = (t8 & 1u) * 16u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    float sumf[NR] = {0.0f};
    const uint nr = min(NR, p.N - row0);

    if (nr == NR) {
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

            for (uint r = 0; r < NR; r += 2u) {
                device const block_q4_k* b0 = W + size_t(row0 + r) * nb + ib;
                device const block_q4_k* b1 = W + size_t(row0 + r + 1u) * nb + ib;
                const uint4 hdr0 = *reinterpret_cast<device const uint4*>(b0);
                const uint4 q128_0 = *reinterpret_cast<device const uint4*>(b0->qs + 32u * ir + il);
                const uint4 hdr1 = *reinterpret_cast<device const uint4*>(b1);
                const uint4 q128_1 = *reinterpret_cast<device const uint4*>(b1->qs + 32u * ir + il);

                for (uint k = 0; k < 2u; ++k) {
                    const uint4 hdr = (k == 0u) ? hdr0 : hdr1;
                    const uint4 q128 = (k == 0u) ? q128_0 : q128_1;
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

                    sumf[r + k] += dd.x * (sc0 * dot_lo + sc1 * dot_hi)
                                 - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
                }
            }
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + ir * 64u + il;
            const half4 x_lo0 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 0u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 0u));
            const half4 x_lo1 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 4u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 4u));
            const half4 x_lo2 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 8u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 8u));
            const half4 x_lo3 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 12u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 12u));
            const half4 x_hi0 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 32u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 32u));
            const half4 x_hi1 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 36u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 36u));
            const half4 x_hi2 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 40u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 40u));
            const half4 x_hi3 = x_f16 ? *reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(x) + base_x + 44u)
                                      : half4(*reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) + base_x + 44u));
            const float4 sx_lo = float4(x_lo0) + float4(x_lo1) + float4(x_lo2) + float4(x_lo3);
            const float4 sx_hi = float4(x_hi0) + float4(x_hi1) + float4(x_hi2) + float4(x_hi3);
            const float sum_x_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
            const float sum_x_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;

            for (uint r = 0; r < nr; ++r) {
                device const block_q4_k* b = W + size_t(row0 + r) * nb + ib;
                const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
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

                const uint4 q128 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
                const uchar4 q0 = as_type<uchar4>(q128.x);
                const uchar4 q1 = as_type<uchar4>(q128.y);
                const uchar4 q2 = as_type<uchar4>(q128.z);
                const uchar4 q3 = as_type<uchar4>(q128.w);

                const float dot_lo = dot(float4(q0 & 0x0Fu), float4(x_lo0)) + dot(float4(q1 & 0x0Fu), float4(x_lo1))
                                   + dot(float4(q2 & 0x0Fu), float4(x_lo2)) + dot(float4(q3 & 0x0Fu), float4(x_lo3));
                const float dot_hi = dot(float4(q0 >> 4),    float4(x_hi0)) + dot(float4(q1 >> 4),    float4(x_hi1))
                                   + dot(float4(q2 >> 4),    float4(x_hi2)) + dot(float4(q3 >> 4),    float4(x_hi3));

                sumf[r] += dd.x * (sc0 * dot_lo + sc1 * dot_hi)
                         - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
            }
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

    const uint nr = min(uint(GEMV_NR), p.N - row0);
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint base_x = ib * QK_K + ir * 64u + il;
        const float4 x_lo0 = load_act4_f32(x, base_x + 0u, x_f16);
        const float4 x_lo1 = load_act4_f32(x, base_x + 4u, x_f16);
        const float4 x_hi0 = load_act4_f32(x, base_x + 32u, x_f16);
        const float4 x_hi1 = load_act4_f32(x, base_x + 36u, x_f16);
        const float4 sx_lo = x_lo0 + x_lo1;
        const float4 sx_hi = x_hi0 + x_hi1;
        const float sum_x_lo = sx_lo.x + sx_lo.y + sx_lo.z + sx_lo.w;
        const float sum_x_hi = sx_hi.x + sx_hi.y + sx_hi.z + sx_hi.w;

        for (uint r = 0; r < nr; ++r) {
            device const block_q5_k* b = W + size_t(row0 + r) * nb + ib;
            const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
            device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
            const uint32_t km0 = s32[0];
            const uint32_t km1 = s32[1];
            const uint32_t km2 = s32[2];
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

            const float dot_lo = dot(q_lo0, x_lo0) + dot(q_lo1, x_lo1);
            const float dot_hi = dot(q_hi0, x_hi0) + dot(q_hi1, x_hi1);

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

    const uint nr = min(uint(GEMV_NR), p.N - row0);
    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        const float4 x0 = load_act4_f32(x, base_x +  0u, x_f16);
        const float4 x1 = load_act4_f32(x, base_x + 32u, x_f16);
        const float4 x2 = load_act4_f32(x, base_x + 64u, x_f16);
        const float4 x3 = load_act4_f32(x, base_x + 96u, x_f16);

        for (uint r = 0; r < nr; ++r) {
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

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

kernel void gemv_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                        device const void* x [[buffer(1)]],
                        device void* y [[buffer(2)]],
                        constant GemvParams& p [[buffer(3)]],
                        uint tgpig [[threadgroup_position_in_grid]],
                        uint tiisg [[thread_index_in_simdgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint row0 = (tgpig * NSG + sgitg) * NR;
    if (row0 >= p.N) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool y_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;
    const uint nr = min(NR, p.N - row0);

    // 32 threads: 2 blocks per step (16 threads per block)
    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    float sumf[GEMV_NR] = {0.0f};

    if (nr == GEMV_NR) {
        for (uint ib = ib_local; ib < nb; ib += 2u) {
            const uint base_x = ib * QK_K + ib_sub * 32u + il;
            half4 x_lo0, x_lo1, x_hi0, x_hi1;
            if (x_f16) {
                device const half* xh = reinterpret_cast<device const half*>(x) + base_x;
                const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
                const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
                x_lo0 = as_type<half4>(vlo.xy);
                x_lo1 = as_type<half4>(vlo.zw);
                x_hi0 = as_type<half4>(vhi.xy);
                x_hi1 = as_type<half4>(vhi.zw);
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + base_x;
                x_lo0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
                x_lo1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
                x_hi0 = half4(*reinterpret_cast<device const float4*>(xf + 16u));
                x_hi1 = half4(*reinterpret_cast<device const float4*>(xf + 20u));
            }

            for (uint r = 0; r < GEMV_NR; r += 2u) {
                device const block_iq4_xs* b0 = W + size_t(row0 + r) * nb + ib;
                device const block_iq4_xs* b1 = W + size_t(row0 + r + 1u) * nb + ib;
                const uint2 hdr0 = *reinterpret_cast<device const uint2*>(b0);
                const uint2 q64_0 = *reinterpret_cast<device const uint2*>(b0->qs + 16u * ib_sub + il);
                const uint2 hdr1 = *reinterpret_cast<device const uint2*>(b1);
                const uint2 q64_1 = *reinterpret_cast<device const uint2*>(b1->qs + 16u * ib_sub + il);

                for (uint k = 0; k < 2u; ++k) {
                    const uint2 hdr = (k == 0u) ? hdr0 : hdr1;
                    const uint2 q64 = (k == 0u) ? q64_0 : q64_1;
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
                    sumf[r + k] += dl * (dot(w_lo0, float4(x_lo0)) + dot(w_lo1, float4(x_lo1))
                                       + dot(w_hi0, float4(x_hi0)) + dot(w_hi1, float4(x_hi1)));
                }
            }
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 2u) {
            const uint base_x = ib * QK_K + ib_sub * 32u + il;
            half4 x_lo0, x_lo1, x_hi0, x_hi1;
            if (x_f16) {
                device const half* xh = reinterpret_cast<device const half*>(x) + base_x;
                const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
                const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
                x_lo0 = as_type<half4>(vlo.xy);
                x_lo1 = as_type<half4>(vlo.zw);
                x_hi0 = as_type<half4>(vhi.xy);
                x_hi1 = as_type<half4>(vhi.zw);
            } else {
                device const float* xf = reinterpret_cast<device const float*>(x) + base_x;
                x_lo0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
                x_lo1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
                x_hi0 = half4(*reinterpret_cast<device const float4*>(xf + 16u));
                x_hi1 = half4(*reinterpret_cast<device const float4*>(xf + 20u));
            }

            for (uint r = 0; r < nr; ++r) {
                device const block_iq4_xs* b = W + size_t(row0 + r) * nb + ib;
                const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
                const float d = float(as_type<half2>(hdr.x).x);
                const uint scales_h = hdr.x >> 16;
                const uint scales_l = hdr.y;
                const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
                const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
                const int ls = int(low4 | (high2 << 4)) - 32;
                const float dl = d * float(ls);

                const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
                const uchar4 q0 = as_type<uchar4>(q64.x);
                const uchar4 q1 = as_type<uchar4>(q64.y);
                const float4 w_lo0 = float4(kvalues_iq4nl_f[q0.x & 0x0Fu], kvalues_iq4nl_f[q0.y & 0x0Fu], kvalues_iq4nl_f[q0.z & 0x0Fu], kvalues_iq4nl_f[q0.w & 0x0Fu]);
                const float4 w_lo1 = float4(kvalues_iq4nl_f[q1.x & 0x0Fu], kvalues_iq4nl_f[q1.y & 0x0Fu], kvalues_iq4nl_f[q1.z & 0x0Fu], kvalues_iq4nl_f[q1.w & 0x0Fu]);
                const float4 w_hi0 = float4(kvalues_iq4nl_f[q0.x >> 4],    kvalues_iq4nl_f[q0.y >> 4],    kvalues_iq4nl_f[q0.z >> 4],    kvalues_iq4nl_f[q0.w >> 4]);
                const float4 w_hi1 = float4(kvalues_iq4nl_f[q1.x >> 4],    kvalues_iq4nl_f[q1.y >> 4],    kvalues_iq4nl_f[q1.z >> 4],    kvalues_iq4nl_f[q1.w >> 4]);
                sumf[r] += dl * (dot(w_lo0, float4(x_lo0)) + dot(w_lo1, float4(x_lo1))
                               + dot(w_hi0, float4(x_hi0)) + dot(w_hi1, float4(x_hi1)));
            }
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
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

    const uint nr = min(uint(GEMV_NR), p.N - row0);

    // 32 threads: 8 blocks per step (ib_step = tiisg >> 2), 4 bytes per thread (il = (tiisg & 3) * 4)
    const uint ib_step = tiisg >> 2;
    const uint il = (tiisg & 3u) * 4u;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
        const uint ib = ib0 + ib_step;
        if (ib < nb) {
            const uint base_x = ib * QK8_0 + il;
            const float4 x_lo = load_act4_f32(x, base_x, x_f16);
            const float4 x_hi = load_act4_f32(x, base_x + 16u, x_f16);

            for (uint r = 0; r < nr; ++r) {
                device const block_iq4_nl* b = W + size_t(row0 + r) * nb + ib;
                const float d = float(b->d);
                device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
                const uchar4 q = as_type<uchar4>(uint32_t(q16[0]) | (uint32_t(q16[1]) << 16));
                const float4 w_lo = float4(
                    kvalues_iq4nl_f[q.x & 0x0Fu],
                    kvalues_iq4nl_f[q.y & 0x0Fu],
                    kvalues_iq4nl_f[q.z & 0x0Fu],
                    kvalues_iq4nl_f[q.w & 0x0Fu]);
                const float4 w_hi = float4(
                    kvalues_iq4nl_f[q.x >> 4],
                    kvalues_iq4nl_f[q.y >> 4],
                    kvalues_iq4nl_f[q.z >> 4],
                    kvalues_iq4nl_f[q.w >> 4]);
                sumf[r] += d * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
            }
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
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

    const uint nr = min(uint(GEMV_NR), p.N - row0);

    // 32 threads: ib_sub in [0, 7] (sub-block of 32), l in [0, 3] (8 elements per thread)
    const uint ib_sub = tiisg >> 2;
    const uint l = tiisg & 3u;

    float sumf[GEMV_NR] = {0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        const uint base_x = ib * QK_K + ib_sub * 32u + l * 8u;
        const float4 x_lo = load_act4_f32(x, base_x, x_f16);
        const float4 x_hi = load_act4_f32(x, base_x + 4u, x_f16);

        for (uint r = 0; r < nr; ++r) {
            device const block_iq3_s* b = W + size_t(row0 + r) * nb + ib;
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

            const float4 w1 = float4(
                float((g1 >>  0) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 0) & 1u)),
                float((g1 >>  8) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 1) & 1u)),
                float((g1 >> 16) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 2) & 1u)),
                float((g1 >> 24) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 3) & 1u)));
            const float4 w2 = float4(
                float((g2 >>  0) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 4) & 1u)),
                float((g2 >>  8) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 5) & 1u)),
                float((g2 >> 16) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 6) & 1u)),
                float((g2 >> 24) & 0xFFu) * (1.0f - 2.0f * float((sign_byte >> 7) & 1u)));
            sumf[r] += db * (dot(w1, x_lo) + dot(w2, x_hi));
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}
