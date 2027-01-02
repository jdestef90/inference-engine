// Fused [residual_add +] RMSNorm + small-M (1..8) quantized linear projection (#338).
// Eliminates standalone residual_add and rmsnorm dispatches on hot decode and
// speculative verify paths across Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, and IQ4_NL.
// Mirrored by RmsNormGemvParams in src/metal/dense_kernels.mm.
//
// Fast path:
//   - M == 1 && K <= 4096: stages the normalized activation into threadgroup
//     half s_x[4096] (8 KiB) once per TG, then runs 4 rows/simdgroup using the
//     same vectorized block-dequant loops as 10_gemv.metal (matching unfused
//     50-60 GB/s M1 bandwidth).
//   - M = 2..8 (or K > 4096): 4 simdgroups x 1 row/SG; stages into s_x when
//     M * K <= 4096, and uses vectorized block dequantization across all M rows.

struct RmsNormGemvParams {
    uint M;
    uint N;
    uint K;
    float eps;
    float weight_offset;
    float residual_scale;
    // bit 0: x_is_f16
    // bit 1: norm_w_is_f16
    // bit 2: res_is_f16
    // bit 3: y_is_f16
    // bit 4: has_norm_weight
    // bit 5: has_residual
    uint flags;
};

#define RMSNORM_GEMV_MAX_STAGE 4096u

inline float rmsnorm_gemv_load_x(device const void* x,
                                 device const void* res,
                                 size_t idx,
                                 float residual_scale,
                                 bool x_f16,
                                 bool res_f16,
                                 bool has_res) {
    float v = load_act_f32(x, idx, x_f16);
    if (has_res) {
        v += residual_scale * load_act_f32(res, idx, res_f16);
    }
    return v;
}

inline float4 rmsnorm_gemv_load4_x(device const void* x,
                                   device const void* res,
                                   size_t idx,
                                   float residual_scale,
                                   bool x_f16,
                                   bool res_f16,
                                   bool has_res) {
    float4 v = load_act4_f32(x, idx, x_f16);
    if (has_res) {
        v += residual_scale * load_act4_f32(res, idx, res_f16);
    }
    return v;
}

inline half4 rmsnorm_gemv_load4_normed_h(device const void* x,
                                         device const void* res,
                                         device const void* norm_w,
                                         threadgroup const half* s_x,
                                         bool staged,
                                         uint m,
                                         uint k,
                                         uint K,
                                         float inv_rms,
                                         float weight_offset,
                                         float residual_scale,
                                         bool x_f16,
                                         bool norm_w_f16,
                                         bool res_f16,
                                         bool has_norm_w,
                                         bool has_res) {
    if (staged) {
        return *reinterpret_cast<threadgroup const half4*>(s_x + m * K + k);
    }
    const float4 v = rmsnorm_gemv_load4_x(x, res, size_t(m) * K + k, residual_scale,
                                          x_f16, res_f16, has_res);
    const float4 w = has_norm_w
        ? (load_act4_f32(norm_w, k, norm_w_f16) + float4(weight_offset))
        : float4(1.0f);
    return half4(v * inv_rms * w);
}

inline void rmsnorm_gemv_load8_normed_h(device const void* x,
                                        device const void* res,
                                        device const void* norm_w,
                                        threadgroup const half* s_x,
                                        bool staged,
                                        uint m,
                                        uint k,
                                        uint K,
                                        float inv_rms,
                                        float weight_offset,
                                        float residual_scale,
                                        bool x_f16,
                                        bool norm_w_f16,
                                        bool res_f16,
                                        bool has_norm_w,
                                        bool has_res,
                                        thread half4& lo,
                                        thread half4& hi) {
    if (staged) {
        threadgroup const half* sp = s_x + m * K + k;
        lo = *reinterpret_cast<threadgroup const half4*>(sp + 0u);
        hi = *reinterpret_cast<threadgroup const half4*>(sp + 4u);
        return;
    }
    lo = rmsnorm_gemv_load4_normed_h(x, res, norm_w, s_x, false, m, k + 0u, K, inv_rms,
                                     weight_offset, residual_scale, x_f16, norm_w_f16, res_f16,
                                     has_norm_w, has_res);
    hi = rmsnorm_gemv_load4_normed_h(x, res, norm_w, s_x, false, m, k + 4u, K, inv_rms,
                                     weight_offset, residual_scale, x_f16, norm_w_f16, res_f16,
                                     has_norm_w, has_res);
}

// Computes inv_rms[0..M-1] cooperatively across `nsg * 32` threads, and when
// `M * K <= RMSNORM_GEMV_MAX_STAGE` also stages the normalized half activations
// into `s_x` once for the entire threadgroup.
inline bool rmsnorm_gemv_prepare(device const void* x,
                                 device const void* res,
                                 device const void* norm_w,
                                 constant RmsNormGemvParams& p,
                                 uint M,
                                 uint nsg,
                                 uint tid,
                                 uint tiisg,
                                 uint sgitg,
                                 threadgroup float* s_inv_rms,
                                 threadgroup float* s_sg,
                                 threadgroup half* s_x) {
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nthreads = nsg * 32u;
    const uint k4_stride = nthreads * 4u;
    const bool stage = (M * K <= RMSNORM_GEMV_MAX_STAGE);

    for (uint m = 0u; m < M; ++m) {
        const size_t base = size_t(m) * K;
        float ss = 0.0f;
        for (uint k = tid * 4u; k < K; k += k4_stride) {
            const float4 v = rmsnorm_gemv_load4_x(x, res, base + k, p.residual_scale,
                                                  x_f16, res_f16, has_res);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (tiisg == 0u) {
            s_sg[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint g = 0u; g < nsg; ++g) {
                total += s_sg[g];
            }
            s_inv_rms[m] = rsqrt(total / float(K) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (stage) {
            const float inv = s_inv_rms[m];
            threadgroup half* dst = s_x + m * K;
            for (uint k = tid * 4u; k < K; k += k4_stride) {
                const float4 v = rmsnorm_gemv_load4_x(x, res, base + k, p.residual_scale,
                                                      x_f16, res_f16, has_res);
                const float4 w = has_norm_w
                    ? (load_act4_f32(norm_w, k, norm_w_f16) + float4(p.weight_offset))
                    : float4(1.0f);
                *reinterpret_cast<threadgroup half4*>(dst + k) = half4(v * inv * w);
            }
        }
    }
    if (stage) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return stage;
}

inline void rmsnorm_gemv_accum_m(thread float4& sum_a, thread float4& sum_b, uint m, float val) {
    if (m == 0u) sum_a.x += val;
    else if (m == 1u) sum_a.y += val;
    else if (m == 2u) sum_a.z += val;
    else if (m == 3u) sum_a.w += val;
    else if (m == 4u) sum_b.x += val;
    else if (m == 5u) sum_b.y += val;
    else if (m == 6u) sum_b.z += val;
    else sum_b.w += val;
}

kernel void gemv_rmsnorm_q8_0(device const block_q8_0* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NSG = 4u;
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[NSG];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, NSG, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK8_0;
    const uint ib_local = tiisg >> 2;
    const uint il = (tiisg & 3u) * 8u;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * NSG + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const block_q8_0* w0 = W + size_t(row0) * nb;
        if (nr == 4u) {
            for (uint ib = ib_local; ib < nb; ib += 8u) {
                const uint xk = ib * QK8_0 + il;
                const float4 xv0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + xk + 0u));
                const float4 xv1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + xk + 4u));
#define Q8_RN_ROW(ACC, R) \
                { \
                    device const block_q8_0* b = w0 + size_t(R) * nb + ib; \
                    device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il); \
                    const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16); \
                    const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16); \
                    (ACC) += float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) + \
                                            dot(float4(as_type<char4>(u1)), xv1)); \
                }
                Q8_RN_ROW(a0, 0u);
                Q8_RN_ROW(a1, 1u);
                Q8_RN_ROW(a2, 2u);
                Q8_RN_ROW(a3, 3u);
#undef Q8_RN_ROW
            }
        } else {
            for (uint ib = ib_local; ib < nb; ib += 8u) {
                const uint xk = ib * QK8_0 + il;
                const float4 xv0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + xk + 0u));
                const float4 xv1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + xk + 4u));
                for (uint r = 0u; r < nr; ++r) {
                    device const block_q8_0* b = w0 + size_t(r) * nb + ib;
                    device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
                    const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
                    const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16);
                    const float v = float(b->d) * (dot(float4(as_type<char4>(u0)), xv0) +
                                                   dot(float4(as_type<char4>(u1)), xv1));
                    if (r == 0u) a0 += v;
                    else if (r == 1u) a1 += v;
                    else if (r == 2u) a2 += v;
                    else a3 += v;
                }
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (tiisg == 0u) {
            if (row0 + 0u < p.N) store_act_f32(y, row0 + 0u, a0, y_f16);
            if (row0 + 1u < p.N) store_act_f32(y, row0 + 1u, a1, y_f16);
            if (row0 + 2u < p.N) store_act_f32(y, row0 + 2u, a2, y_f16);
            if (row0 + 3u < p.N) store_act_f32(y, row0 + 3u, a3, y_f16);
        }
        return;
    }

    const uint row = tgpig * NSG + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q8_0* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 8u) {
        device const block_q8_0* b = w_row + ib;
        const float d = float(b->d);
        device const uint16_t* q16 = reinterpret_cast<device const uint16_t*>(b->qs + il);
        const uint32_t u0 = uint32_t(q16[0]) | (uint32_t(q16[1]) << 16);
        const uint32_t u1 = uint32_t(q16[2]) | (uint32_t(q16[3]) << 16);
        const float4 q0 = float4(as_type<char4>(u0));
        const float4 q1 = float4(as_type<char4>(u1));
        const uint xk = ib * QK8_0 + il;
        for (uint m = 0u; m < M; ++m) {
            half4 xv0, xv1;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, xk, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16,
                                        res_f16, has_norm_w, has_res, xv0, xv1);
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, d * (dot(q0, float4(xv0)) + dot(q1, float4(xv1))));
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_q4_k(device const block_q4_k* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[4];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, sgs_per_tg, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint ir = t8 >> 1;
    const uint il = (t8 & 1u) * 16u;
    const uint sh = 16u * (ir & 1u);
    const bool hi_ir = (ir >= 2u);

    if (M == 1u && staged) {
        const uint row0 = (tgpig * sgs_per_tg + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_q4_k* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + 64u * ir + il;
            threadgroup const half* xlo = s_x + base_x;
            threadgroup const half* xhi = s_x + base_x + 32u;
            const half4 x_lo0 = *reinterpret_cast<threadgroup const half4*>(xlo + 0u);
            const half4 x_lo1 = *reinterpret_cast<threadgroup const half4*>(xlo + 4u);
            const half4 x_lo2 = *reinterpret_cast<threadgroup const half4*>(xlo + 8u);
            const half4 x_lo3 = *reinterpret_cast<threadgroup const half4*>(xlo + 12u);
            const half4 x_hi0 = *reinterpret_cast<threadgroup const half4*>(xhi + 0u);
            const half4 x_hi1 = *reinterpret_cast<threadgroup const half4*>(xhi + 4u);
            const half4 x_hi2 = *reinterpret_cast<threadgroup const half4*>(xhi + 8u);
            const half4 x_hi3 = *reinterpret_cast<threadgroup const half4*>(xhi + 12u);
            const float4 sl = float4(x_lo0) + float4(x_lo1) + float4(x_lo2) + float4(x_lo3);
            const float4 shv = float4(x_hi0) + float4(x_hi1) + float4(x_hi2) + float4(x_hi3);
            const float sum_x_lo = sl.x + sl.y + sl.z + sl.w;
            const float sum_x_hi = shv.x + shv.y + shv.z + shv.w;
            for (uint r = 0u; r < nr; ++r) {
                device const block_q4_k* b = w0 + size_t(r) * nb + ib;
                const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
                const uint4 q128 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
                sumf[r] += q4k_block_dot(hdr, q128, sh, hi_ir,
                                         x_lo0, x_lo1, x_lo2, x_lo3,
                                         x_hi0, x_hi1, x_hi2, x_hi3,
                                         sum_x_lo, sum_x_hi);
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * sgs_per_tg + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q4_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        device const block_q4_k* b = w_row + ib;
        const uint4 hdr = *reinterpret_cast<device const uint4*>(b);
        const uint4 q128 = *reinterpret_cast<device const uint4*>(b->qs + 32u * ir + il);
        const uint base_x = ib * QK_K + 64u * ir + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_lo0, x_lo1);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 8u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_lo2, x_lo3);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 32u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_hi0, x_hi1);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 40u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_hi2, x_hi3);
            const float4 sl = float4(x_lo0) + float4(x_lo1) + float4(x_lo2) + float4(x_lo3);
            const float4 shv = float4(x_hi0) + float4(x_hi1) + float4(x_hi2) + float4(x_hi3);
            const float val = q4k_block_dot(hdr, q128, sh, hi_ir, x_lo0, x_lo1, x_lo2, x_lo3,
                                            x_hi0, x_hi1, x_hi2, x_hi3,
                                            sl.x + sl.y + sl.z + sl.w, shv.x + shv.y + shv.z + shv.w);
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_q5_k(device const block_q5_k* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[4];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, sgs_per_tg, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * sgs_per_tg + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_q5_k* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const half4 x0a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 0u);
            const half4 x0b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 4u);
            const half4 x1a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 32u);
            const half4 x1b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 36u);
            const half4 x2a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 64u);
            const half4 x2b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 68u);
            const half4 x3a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 96u);
            const half4 x3b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 100u);
            const half4 s0 = x0a + x0b, s1 = x1a + x1b, s2 = x2a + x2b, s3 = x3a + x3b;
            const half2 h01 = half2(s0.x + s0.y, s1.x + s1.y) + half2(s0.z + s0.w, s1.z + s1.w);
            const half2 h23 = half2(s2.x + s2.y, s3.x + s3.y) + half2(s2.z + s2.w, s3.z + s3.w);
            const half4 xsum = half4(h01.x, h01.y, h23.x, h23.y);
            for (uint r = 0u; r < nr; ++r) {
                sumf[r] += q5k_row_dot_scaled(w0 + size_t(r) * nb + ib, half_idx, il,
                                              x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, xsum);
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * sgs_per_tg + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q5_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        device const block_q5_k* b = w_row + ib;
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x0a, x0b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 32u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x1a, x1b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 64u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x2a, x2b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 96u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x3a, x3b);
            const half4 s0 = x0a + x0b, s1 = x1a + x1b, s2 = x2a + x2b, s3 = x3a + x3b;
            const half2 h01 = half2(s0.x + s0.y, s1.x + s1.y) + half2(s0.z + s0.w, s1.z + s1.w);
            const half2 h23 = half2(s2.x + s2.y, s3.x + s3.y) + half2(s2.z + s2.w, s3.z + s3.w);
            const float val = q5k_row_dot_scaled(b, half_idx, il, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b,
                                                 half4(h01.x, h01.y, h23.x, h23.y));
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_q6_k(device const block_q6_k* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[4];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, sgs_per_tg, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 3;
    const uint t8 = tiisg & 7u;
    const uint half_idx = t8 >> 2;
    const uint il = (t8 & 3u) * 8u;
    const uint is = il >> 4;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * sgs_per_tg + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_q6_k* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 4u) {
            const uint base_x = ib * QK_K + half_idx * 128u + il;
            const half4 x0a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 0u);
            const half4 x0b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 4u);
            const half4 x1a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 32u);
            const half4 x1b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 36u);
            const half4 x2a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 64u);
            const half4 x2b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 68u);
            const half4 x3a = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 96u);
            const half4 x3b = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 100u);
            for (uint r = 0u; r < nr; ++r) {
                sumf[r] += q6k_row_dot_fast(w0 + size_t(r) * nb + ib, half_idx, il, is,
                                            x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * sgs_per_tg + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q6_k* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 4u) {
        device const block_q6_k* b = w_row + ib;
        const uint base_x = ib * QK_K + half_idx * 128u + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x0a, x0b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 32u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x1a, x1b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 64u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x2a, x2b);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 96u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x3a, x3b);
            const float val = q6k_row_dot_fast(b, half_idx, il, is, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b);
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                                device const void* x [[buffer(1)]],
                                device const void* norm_w [[buffer(2)]],
                                device const void* res [[buffer(3)]],
                                device void* y [[buffer(4)]],
                                constant RmsNormGemvParams& p [[buffer(5)]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                uint tiisg [[thread_index_in_simdgroup]],
                                uint sgitg [[simdgroup_index_in_threadgroup]],
                                uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[4];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, sgs_per_tg, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK_K;

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * sgs_per_tg + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_iq4_xs* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_local; ib < nb; ib += 2u) {
            const uint base_x = ib * QK_K + ib_sub * 32u + il;
            const half4 x_lo0 = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 0u);
            const half4 x_lo1 = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 4u);
            const half4 x_hi0 = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 16u);
            const half4 x_hi1 = *reinterpret_cast<threadgroup const half4*>(s_x + base_x + 20u);
            for (uint r = 0u; r < nr; ++r) {
                device const block_iq4_xs* b = w0 + size_t(r) * nb + ib;
                const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
                const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
                sumf[r] += iq4xs_block_dot(hdr, q64, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1);
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * sgs_per_tg + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_iq4_xs* w_row = W + size_t(row) * nb;
    for (uint ib = ib_local; ib < nb; ib += 2u) {
        device const block_iq4_xs* b = w_row + ib;
        const uint2 hdr = *reinterpret_cast<device const uint2*>(b);
        const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
        const uint base_x = ib * QK_K + ib_sub * 32u + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x_lo0, x_lo1, x_hi0, x_hi1;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_lo0, x_lo1);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, base_x + 16u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_hi0, x_hi1);
            const float val = iq4xs_block_dot(hdr, q64, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1);
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_iq4_nl(device const block_iq4_nl* W [[buffer(0)]],
                                device const void* x [[buffer(1)]],
                                device const void* norm_w [[buffer(2)]],
                                device const void* res [[buffer(3)]],
                                device void* y [[buffer(4)]],
                                constant RmsNormGemvParams& p [[buffer(5)]],
                                uint tgpig [[threadgroup_position_in_grid]],
                                uint tiisg [[thread_index_in_simdgroup]],
                                uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint NSG = 4u;
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[NSG];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, NSG, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / 32u;
    const uint ib_step = tiisg >> 1;
    const uint il = (tiisg & 1u) * 8u;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * NSG + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_iq4_nl* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_step; ib < nb; ib += 16u) {
            const uint bx = ib * 32u + il;
            const float4 x_lo0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 0u));
            const float4 x_lo1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 4u));
            const float4 x_hi0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 16u));
            const float4 x_hi1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 20u));
            for (uint r = 0u; r < nr; ++r) {
                device const block_iq4_nl* b = w0 + size_t(r) * nb + ib;
                const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
                const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
                const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
                const float4 w_lo0 = float4(kvalues_iq4nl_f[qa.x & 0x0Fu], kvalues_iq4nl_f[qa.y & 0x0Fu],
                                            kvalues_iq4nl_f[qa.z & 0x0Fu], kvalues_iq4nl_f[qa.w & 0x0Fu]);
                const float4 w_lo1 = float4(kvalues_iq4nl_f[qb.x & 0x0Fu], kvalues_iq4nl_f[qb.y & 0x0Fu],
                                            kvalues_iq4nl_f[qb.z & 0x0Fu], kvalues_iq4nl_f[qb.w & 0x0Fu]);
                const float4 w_hi0 = float4(kvalues_iq4nl_f[qa.x >> 4], kvalues_iq4nl_f[qa.y >> 4],
                                            kvalues_iq4nl_f[qa.z >> 4], kvalues_iq4nl_f[qa.w >> 4]);
                const float4 w_hi1 = float4(kvalues_iq4nl_f[qb.x >> 4], kvalues_iq4nl_f[qb.y >> 4],
                                            kvalues_iq4nl_f[qb.z >> 4], kvalues_iq4nl_f[qb.w >> 4]);
                sumf[r] += float(b->d) * (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1)
                                        + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * NSG + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_iq4_nl* w_row = W + size_t(row) * nb;
    for (uint ib = ib_step; ib < nb; ib += 16u) {
        device const block_iq4_nl* b = w_row + ib;
        const float d = float(b->d);
        const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
        const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
        const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
        const float4 w_lo0 = float4(kvalues_iq4nl_f[qa.x & 0x0Fu], kvalues_iq4nl_f[qa.y & 0x0Fu],
                                    kvalues_iq4nl_f[qa.z & 0x0Fu], kvalues_iq4nl_f[qa.w & 0x0Fu]);
        const float4 w_lo1 = float4(kvalues_iq4nl_f[qb.x & 0x0Fu], kvalues_iq4nl_f[qb.y & 0x0Fu],
                                    kvalues_iq4nl_f[qb.z & 0x0Fu], kvalues_iq4nl_f[qb.w & 0x0Fu]);
        const float4 w_hi0 = float4(kvalues_iq4nl_f[qa.x >> 4], kvalues_iq4nl_f[qa.y >> 4],
                                    kvalues_iq4nl_f[qa.z >> 4], kvalues_iq4nl_f[qa.w >> 4]);
        const float4 w_hi1 = float4(kvalues_iq4nl_f[qb.x >> 4], kvalues_iq4nl_f[qb.y >> 4],
                                    kvalues_iq4nl_f[qb.z >> 4], kvalues_iq4nl_f[qb.w >> 4]);
        const uint bx = ib * 32u + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x_lo0, x_lo1, x_hi0, x_hi1;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, bx + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_lo0, x_lo1);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, bx + 16u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_hi0, x_hi1);
            const float val = d * (dot(w_lo0, float4(x_lo0)) + dot(w_lo1, float4(x_lo1))
                                 + dot(w_hi0, float4(x_hi0)) + dot(w_hi1, float4(x_hi1)));
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}

kernel void gemv_rmsnorm_q4_0(device const block_q4_0* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    constexpr uint NSG = 4u;
    threadgroup float s_inv_rms[8];
    threadgroup float s_sg[NSG];
    threadgroup half s_x[RMSNORM_GEMV_MAX_STAGE];
    const uint M = min(p.M, 8u);
    const uint tid = sgitg * 32u + tiisg;
    const bool staged = rmsnorm_gemv_prepare(x, res, norm_w, p, M, NSG, tid, tiisg, sgitg,
                                             s_inv_rms, s_sg, s_x);

    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool norm_w_f16 = (p.flags & 2u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool y_f16 = (p.flags & 8u) != 0u;
    const bool has_norm_w = (p.flags & 16u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    const uint nb = K / QK4_0;
    const uint ib_step = tiisg >> 1;
    const uint il = (tiisg & 1u) * 8u;

    if (M == 1u && staged) {
        const uint row0 = (tgpig * NSG + sgitg) * 4u;
        if (row0 >= p.N) return;
        const uint nr = min(4u, p.N - row0);
        float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const block_q4_0* w0 = W + size_t(row0) * nb;
        for (uint ib = ib_step; ib < nb; ib += 16u) {
            const uint bx = ib * QK4_0 + il;
            const float4 x_lo0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 0u));
            const float4 x_lo1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 4u));
            const float4 x_hi0 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 16u));
            const float4 x_hi1 = float4(*reinterpret_cast<threadgroup const half4*>(s_x + bx + 20u));
            for (uint r = 0u; r < nr; ++r) {
                device const block_q4_0* b = w0 + size_t(r) * nb + ib;
                const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
                const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
                const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
                const float4 w_lo0 = float4(int4(qa & 0x0Fu) - 8);
                const float4 w_lo1 = float4(int4(qb & 0x0Fu) - 8);
                const float4 w_hi0 = float4(int4(qa >> 4) - 8);
                const float4 w_hi1 = float4(int4(qb >> 4) - 8);
                sumf[r] += float(b->d) * (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1)
                                        + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            const float v = simd_sum(sumf[r]);
            if (tiisg == 0u) store_act_f32(y, row0 + r, v, y_f16);
        }
        return;
    }

    const uint row = tgpig * NSG + sgitg;
    if (row >= p.N) return;
    float4 sum_a = 0.0f;
    float4 sum_b = 0.0f;
    device const block_q4_0* w_row = W + size_t(row) * nb;
    for (uint ib = ib_step; ib < nb; ib += 16u) {
        device const block_q4_0* b = w_row + ib;
        const float d = float(b->d);
        const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
        const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
        const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
        const float4 w_lo0 = float4(int4(qa & 0x0Fu) - 8);
        const float4 w_lo1 = float4(int4(qb & 0x0Fu) - 8);
        const float4 w_hi0 = float4(int4(qa >> 4) - 8);
        const float4 w_hi1 = float4(int4(qb >> 4) - 8);
        const uint bx = ib * QK4_0 + il;
        for (uint m = 0u; m < M; ++m) {
            half4 x_lo0, x_lo1, x_hi0, x_hi1;
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, bx + 0u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_lo0, x_lo1);
            rmsnorm_gemv_load8_normed_h(x, res, norm_w, s_x, staged, m, bx + 16u, K, s_inv_rms[m],
                                        p.weight_offset, p.residual_scale, x_f16, norm_w_f16, res_f16,
                                        has_norm_w, has_res, x_hi0, x_hi1);
            const float val = d * (dot(w_lo0, float4(x_lo0)) + dot(w_lo1, float4(x_lo1))
                                 + dot(w_hi0, float4(x_hi0)) + dot(w_hi1, float4(x_hi1)));
            rmsnorm_gemv_accum_m(sum_a, sum_b, m, val);
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}
