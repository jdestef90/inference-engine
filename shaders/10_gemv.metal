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

kernel void gemv_q4_0(device const block_q4_0* W [[buffer(0)]],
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
    const uint nb = p.K / QK4_0;
    const uint nr = min(uint(GEMV_NR), p.N - row0);

    const uint ib_local = tiisg >> 2;
    const uint t4 = tiisg & 3u;
    const uint il = t4 * 4u;

    float sumf[GEMV_NR] = {0.0f};
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        const uint xk = ib * QK4_0 + il;
        const float4 xlo = load_act4_f32(x, xk, x_f16);
        const float4 xhi = load_act4_f32(x, xk + 16u, x_f16);
        for (uint r = 0; r < nr; ++r) {
            device const block_q4_0* b = W + size_t(row0 + r) * nb + ib;
            const float d = float(b->d);
            const uchar4 q = uchar4(b->qs[il + 0u], b->qs[il + 1u],
                                    b->qs[il + 2u], b->qs[il + 3u]);
            const float4 q_lo = float4(int4(q & 0x0Fu) - 8);
            const float4 q_hi = float4(int4((q >> 4u) & 0x0Fu) - 8);
            sumf[r] += d * (dot(q_lo, xlo) + dot(q_hi, xhi));
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

kernel void gemv_q5_0(device const block_q5_0* W [[buffer(0)]],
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
    const uint nb = p.K / QK5_0;
    const uint nr = min(uint(GEMV_NR), p.N - row0);

    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    float sumf[GEMV_NR] = {0.0f};
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        const uint xk = ib * QK5_0 + il;
        const float4 xv0 = load_act4_f32(x, xk + 0u, x_f16);
        const float4 xv1 = load_act4_f32(x, xk + 4u, x_f16);
        for (uint r = 0; r < nr; ++r) {
            device const block_q5_0* b = W + size_t(row0 + r) * nb + ib;
            float4 w0, w1;
            dequant_q5_0_8(b, il, w0, w1);
            sumf[r] += dot(w0, xv0) + dot(w1, xv1);
        }
    }

    for (uint r = 0; r < nr; ++r) {
        sumf[r] = simd_sum(sumf[r]);
        if (tiisg == 0) {
            store_act_f32(y, row0 + r, sumf[r], y_f16);
        }
    }
}

inline void load_x8_half_pair(device const void* x, uint base_x, bool x_f16,
                                thread half4& x0, thread half4& x1) {
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + base_x;
        const uint4 v = *reinterpret_cast<device const uint4*>(xh);
        x0 = as_type<half4>(v.xy);
        x1 = as_type<half4>(v.zw);
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + base_x;
        x0 = half4(*reinterpret_cast<device const float4*>(xf + 0u));
        x1 = half4(*reinterpret_cast<device const float4*>(xf + 4u));
    }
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
        device const block_q8_0* w0 = W + size_t(row0) * nb;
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
            for (uint r = 0; r < GEMV_NR; r += 2u) {
                device const block_q8_0* b0 = w0 + size_t(r) * nb + ib;
                device const block_q8_0* b1 = w0 + size_t(r + 1u) * nb + ib;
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

inline float q4k_block_dot(uint4 hdr, uint4 q128, uint sh, bool hi_ir,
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

    // 32 threads: 4 blocks per iteration (8 threads per block, 16 bytes = 32 elems/thread)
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

                sumf[r + 0u] += q4k_block_dot(hdr0, q128_0, sh, hi_ir,
                                              x_lo0, x_lo1, x_lo2, x_lo3,
                                              x_hi0, x_hi1, x_hi2, x_hi3,
                                              sum_x_lo, sum_x_hi);
                sumf[r + 1u] += q4k_block_dot(hdr1, q128_1, sh, hi_ir,
                                              x_lo0, x_lo1, x_lo2, x_lo3,
                                              x_hi0, x_hi1, x_hi2, x_hi3,
                                              sum_x_lo, sum_x_hi);
            }
        }
    } else {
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

            for (uint r = 0; r < nr; ++r) {
                device const block_q4_k* b = W + size_t(row0 + r) * nb + ib;
                const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
                const uint4 q128 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
                sumf[r] += q4k_block_dot(hdr, q128, sh, hi_ir,
                                         x_lo0, x_lo1, x_lo2, x_lo3,
                                         x_hi0, x_hi1, x_hi2, x_hi3,
                                         sum_x_lo, sum_x_hi);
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

inline float q5k_row_dot_scaled(device const block_q5_k* b, uint half_idx, uint il,
                                half4 x0a, half4 x0b, half4 x1a, half4 x1b,
                                half4 x2a, half4 x2b, half4 x3a, half4 x3b,
                                half4 xsum) {
    const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
    const float2 dd = float2(as_type<half2>(hdr.x));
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
    const half4 m4 = half4(as_type<uchar4>(m_pack));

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

    // Shift-free scaled-y: keep high nibbles in bits [7:4] and scale by 1/16.
    const half s0 = half(sc4.x);
    const half s1 = half(sc4.y) * half(0.0625h);
    const half s2 = half(sc4.z);
    const half s3 = half(sc4.w) * half(0.0625h);
    const half4 q0a = s0 * half4((qa0 & 0x0Fu) | ((h0 & 1u) << 4));
    const half4 q0b = s0 * half4((qa1 & 0x0Fu) | ((h1 & 1u) << 4));
    const half4 q1a = s1 * half4(ushort4(qa0 & 0xF0u) | (ushort4(h0 & 2u) << 7));
    const half4 q1b = s1 * half4(ushort4(qa1 & 0xF0u) | (ushort4(h1 & 2u) << 7));
    const half4 q2a = s2 * half4((qb0 & 0x0Fu) | ((h0 & 4u) << 2));
    const half4 q2b = s2 * half4((qb1 & 0x0Fu) | ((h1 & 4u) << 2));
    const half4 q3a = s3 * half4(ushort4(qb0 & 0xF0u) | (ushort4(h0 & 8u) << 5));
    const half4 q3b = s3 * half4(ushort4(qb1 & 0xF0u) | (ushort4(h1 & 8u) << 5));

    const float dot_all = dot(float4(q0a), float4(x0a)) + dot(float4(q0b), float4(x0b))
                        + dot(float4(q1a), float4(x1a)) + dot(float4(q1b), float4(x1b))
                        + dot(float4(q2a), float4(x2a)) + dot(float4(q2b), float4(x2b))
                        + dot(float4(q3a), float4(x3a)) + dot(float4(q3b), float4(x3b));
    const float sum_m = dot(float4(m4), float4(xsum));
    return dd.x * dot_all - dd.y * sum_m;
}

kernel void gemv_q5_k(device const block_q5_k* W [[buffer(0)]],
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

    // 32 threads: 4 blocks per iteration (8 threads/block, 32 elems/thread)
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    float sumf[NR] = {0.0f};
    const uint nr = min(NR, p.N - row0);
    device const block_q5_k* w0 = W + size_t(row0) * nb;

    if (nr == NR) {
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

            sumf[0] += q5k_row_dot_scaled(w0 + size_t(0u) * nb + ib, half_idx, il,
                                          x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
            sumf[1] += q5k_row_dot_scaled(w0 + size_t(1u) * nb + ib, half_idx, il,
                                          x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
            sumf[2] += q5k_row_dot_scaled(w0 + size_t(2u) * nb + ib, half_idx, il,
                                          x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
            sumf[3] += q5k_row_dot_scaled(w0 + size_t(3u) * nb + ib, half_idx, il,
                                          x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
        }
    } else {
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

            for (uint r = 0; r < nr; ++r) {
                sumf[r] += q5k_row_dot_scaled(w0 + size_t(r) * nb + ib, half_idx, il,
                                              x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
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

inline float q6k_row_dot_fast(device const block_q6_k* b, uint half_idx, uint il, uint is,
                              half4 x0a, half4 x0b, half4 x1a, half4 x1b,
                              half4 x2a, half4 x2b, half4 x3a, half4 x3b) {
    device const uint16_t* ql0p = reinterpret_cast<device const uint16_t*>(b->ql + 64u * half_idx + il);
    device const uint16_t* ql1p = reinterpret_cast<device const uint16_t*>(b->ql + 64u * half_idx + 32u + il);
    device const uint16_t* qhp  = reinterpret_cast<device const uint16_t*>(b->qh + 32u * half_idx + il);
    const uchar4 qla0 = as_type<uchar4>(uint32_t(ql0p[0]) | (uint32_t(ql0p[1]) << 16));
    const uchar4 qla1 = as_type<uchar4>(uint32_t(ql0p[2]) | (uint32_t(ql0p[3]) << 16));
    const uchar4 qlb0 = as_type<uchar4>(uint32_t(ql1p[0]) | (uint32_t(ql1p[1]) << 16));
    const uchar4 qlb1 = as_type<uchar4>(uint32_t(ql1p[2]) | (uint32_t(ql1p[3]) << 16));
    const uchar4 qh0  = as_type<uchar4>(uint32_t(qhp[0])  | (uint32_t(qhp[1])  << 16));
    const uchar4 qh1  = as_type<uchar4>(uint32_t(qhp[2])  | (uint32_t(qhp[3])  << 16));

    const float4 q0a = float4(int4((qla0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
    const float4 q0b = float4(int4((qla1 & 0x0Fu) | (((qh1 >> 0) & 3u) << 4)) - 32);
    const float4 q1a = float4(int4((qlb0 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
    const float4 q1b = float4(int4((qlb1 & 0x0Fu) | (((qh1 >> 2) & 3u) << 4)) - 32);
    const float4 q2a = float4(int4((qla0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
    const float4 q2b = float4(int4((qla1 >> 4)    | (((qh1 >> 4) & 3u) << 4)) - 32);
    const float4 q3a = float4(int4((qlb0 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);
    const float4 q3b = float4(int4((qlb1 >> 4)    | (((qh1 >> 6) & 3u) << 4)) - 32);

    device const int8_t* sc = b->scales + 8u * half_idx + is;
    const float d = float(b->d);
    const float acc = float(sc[0]) * (dot(q0a, float4(x0a)) + dot(q0b, float4(x0b)))
                    + float(sc[2]) * (dot(q1a, float4(x1a)) + dot(q1b, float4(x1b)))
                    + float(sc[4]) * (dot(q2a, float4(x2a)) + dot(q2b, float4(x2b)))
                    + float(sc[6]) * (dot(q3a, float4(x3a)) + dot(q3b, float4(x3b)));
    return d * acc;
}

kernel void gemv_q6_k(device const block_q6_k* W [[buffer(0)]],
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

    // 32 threads: 4 blocks per iteration (8 threads per block, 32 elems per thread)
    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    const uint nr = min(NR, p.N - row0);
    float sumf[NR] = {0.0f};
    device const block_q6_k* w0 = W + size_t(row0) * nb;

    if (nr == NR) {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            load_x8_half_pair(x, base_x +  0u, x_f16, x0a, x0b);
            load_x8_half_pair(x, base_x + 32u, x_f16, x1a, x1b);
            load_x8_half_pair(x, base_x + 64u, x_f16, x2a, x2b);
            load_x8_half_pair(x, base_x + 96u, x_f16, x3a, x3b);

            sumf[0] += q6k_row_dot_fast(w0 + size_t(0u) * nb + ib, half_idx, il, is,
                                        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
            sumf[1] += q6k_row_dot_fast(w0 + size_t(1u) * nb + ib, half_idx, il, is,
                                        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
            sumf[2] += q6k_row_dot_fast(w0 + size_t(2u) * nb + ib, half_idx, il, is,
                                        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
            sumf[3] += q6k_row_dot_fast(w0 + size_t(3u) * nb + ib, half_idx, il, is,
                                        x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
        }
    } else {
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            load_x8_half_pair(x, base_x +  0u, x_f16, x0a, x0b);
            load_x8_half_pair(x, base_x + 32u, x_f16, x1a, x1b);
            load_x8_half_pair(x, base_x + 64u, x_f16, x2a, x2b);
            load_x8_half_pair(x, base_x + 96u, x_f16, x3a, x3b);

            for (uint r = 0; r < nr; ++r) {
                sumf[r] += q6k_row_dot_fast(w0 + size_t(r) * nb + ib, half_idx, il, is,
                                            x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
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

constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

inline float iq4xs_block_dot(uint2 hdr, uint2 q64, uint ib_sub,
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

                sumf[r + 0u] += iq4xs_block_dot(hdr0, q64_0, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1);
                sumf[r + 1u] += iq4xs_block_dot(hdr1, q64_1, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1);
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
