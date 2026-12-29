// Fused [residual_add +] RMSNorm + small-M (1..8) quantized linear projection (#338).
// Eliminates standalone residual_add and rmsnorm dispatches on hot decode and
// speculative verify paths across Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, and IQ4_NL.
// Mirrored by RmsNormGemvParams in src/metal/dense_kernels.mm.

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

#define RMSNORM_GEMV_NSG 4u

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

inline float rmsnorm_gemv_load_normed(device const void* x,
                                      device const void* res,
                                      device const void* norm_w,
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
    const float v = rmsnorm_gemv_load_x(x, res, size_t(m) * K + k, residual_scale, x_f16, res_f16, has_res);
    const float w = has_norm_w ? (load_act_f32(norm_w, k, norm_w_f16) + weight_offset) : 1.0f;
    return v * inv_rms * w;
}

// Computes inv_rms[0..M-1] cooperatively across the 128-thread threadgroup.
inline void rmsnorm_gemv_compute_inv_rms(device const void* x,
                                         device const void* res,
                                         constant RmsNormGemvParams& p,
                                         uint M,
                                         uint tid,
                                         uint tiisg,
                                         uint sgitg,
                                         threadgroup float* s_inv_rms,
                                         threadgroup float* s_sg) {
    const bool x_f16 = (p.flags & 1u) != 0u;
    const bool res_f16 = (p.flags & 4u) != 0u;
    const bool has_res = (p.flags & 32u) != 0u;
    const uint K = p.K;
    for (uint m = 0u; m < M; ++m) {
        const size_t base = size_t(m) * K;
        float ss = 0.0f;
        for (uint k = tid; k < K; k += (RMSNORM_GEMV_NSG * 32u)) {
            const float v = rmsnorm_gemv_load_x(x, res, base + k, p.residual_scale, x_f16, res_f16, has_res);
            ss += v * v;
        }
        ss = simd_sum(ss);
        if (tiisg == 0u) {
            s_sg[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint g = 0u; g < RMSNORM_GEMV_NSG; ++g) {
                total += s_sg[g];
            }
            s_inv_rms[m] = rsqrt(total / float(K) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RMSNORM_GEMV_PROLOGUE()                                                                 \
    threadgroup float s_inv_rms[8];                                                             \
    threadgroup float s_sg[RMSNORM_GEMV_NSG];                                                   \
    const uint M = min(p.M, 8u);                                                                \
    const uint tid = sgitg * 32u + tiisg;                                                       \
    rmsnorm_gemv_compute_inv_rms(x, res, p, M, tid, tiisg, sgitg, s_inv_rms, s_sg);             \
    const uint row = tgpig * RMSNORM_GEMV_NSG + sgitg;                                          \
    if (row >= p.N) {                                                                           \
        return;                                                                                 \
    }                                                                                           \
    const bool x_f16 = (p.flags & 1u) != 0u;                                                    \
    const bool norm_w_f16 = (p.flags & 2u) != 0u;                                               \
    const bool res_f16 = (p.flags & 4u) != 0u;                                                  \
    const bool y_f16 = (p.flags & 8u) != 0u;                                                    \
    const bool has_norm_w = (p.flags & 16u) != 0u;                                              \
    const bool has_res = (p.flags & 32u) != 0u;                                                 \
    const uint K = p.K;                                                                         \
    float4 sum_a = 0.0f;                                                                        \
    float4 sum_b = 0.0f

kernel void gemv_rmsnorm_q8_0(device const block_q8_0* W [[buffer(0)]],
                              device const void* x [[buffer(1)]],
                              device const void* norm_w [[buffer(2)]],
                              device const void* res [[buffer(3)]],
                              device void* y [[buffer(4)]],
                              constant RmsNormGemvParams& p [[buffer(5)]],
                              uint tgpig [[threadgroup_position_in_grid]],
                              uint tiisg [[thread_index_in_simdgroup]],
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / QK8_0;
    device const block_q8_0* w_row = W + size_t(row) * nb;
    for (uint ib = tiisg; ib < nb; ib += 32u) {
        device const block_q8_0* b = w_row + ib;
        const float d = float(b->d);
        const uint k0 = ib * QK8_0;
        for (uint l = 0u; l < QK8_0; ++l) {
            const float wv = d * float(b->qs[l]);
            const uint k = k0 + l;
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                wv * rmsnorm_gemv_load_normed(x, res, norm_w, m, k, K, s_inv_rms[m],
                                              p.weight_offset, p.residual_scale,
                                              x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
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
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / QK_K;
    device const block_q4_k* w_row = W + size_t(row) * nb;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q4_k* b = w_row + ib;
        const uint k_blk = ib * QK_K;
        for (uint sub = 0u; sub < 8u; ++sub) {
            float dsc, dmn;
            q4k_sub_scale_min(b, sub, dsc, dmn);
            const uint k = k_blk + sub * 32u + tiisg;
            const float wv = q4k_dequant_elem(b, sub * 32u + tiisg, dsc, dmn);
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                wv * rmsnorm_gemv_load_normed(x, res, norm_w, m, k, K, s_inv_rms[m],
                                              p.weight_offset, p.residual_scale,
                                              x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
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
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / QK_K;
    device const block_q5_k* w_row = W + size_t(row) * nb;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_k* b = w_row + ib;
        const uint k_blk = ib * QK_K;
        for (uint sub = 0u; sub < 8u; ++sub) {
            float dsc, dmn;
            q5k_sub_scale_min(b, sub, dsc, dmn);
            const uint k = k_blk + sub * 32u + tiisg;
            const float wv = q5k_dequant_elem(b, sub * 32u + tiisg, dsc, dmn);
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                wv * rmsnorm_gemv_load_normed(x, res, norm_w, m, k, K, s_inv_rms[m],
                                              p.weight_offset, p.residual_scale,
                                              x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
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
                              uint sgitg [[simdgroup_index_in_threadgroup]]) {
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / QK_K;
    device const block_q6_k* w_row = W + size_t(row) * nb;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_k* b = w_row + ib;
        const float d = float(b->d);
        const uint k_blk = ib * QK_K;
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k_in = sub * 32u + tiisg;
            const uint k = k_blk + k_in;
            const float wv = q6k_dequant_elem(b, k_in, d);
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                wv * rmsnorm_gemv_load_normed(x, res, norm_w, m, k, K, s_inv_rms[m],
                                              p.weight_offset, p.residual_scale,
                                              x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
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
                                uint sgitg [[simdgroup_index_in_threadgroup]]) {
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / QK_K;
    device const block_iq4_xs* w_row = W + size_t(row) * nb;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_iq4_xs* b = w_row + ib;
        const float d = float(b->d);
        const uint k_blk = ib * QK_K;
        for (uint j = 0u; j < 8u; ++j) {
            const float dl = iq4xs_sub_scale(b, j, d);
            const uint k_in = j * 32u + tiisg;
            const uint k = k_blk + k_in;
            const float wv = iq4xs_dequant_elem(b, k_in, dl);
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                wv * rmsnorm_gemv_load_normed(x, res, norm_w, m, k, K, s_inv_rms[m],
                                              p.weight_offset, p.residual_scale,
                                              x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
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
    RMSNORM_GEMV_PROLOGUE();
    const uint nb = K / 32u;
    device const block_iq4_nl* w_row = W + size_t(row) * nb;
    for (uint ib = tiisg; ib < nb; ib += 32u) {
        device const block_iq4_nl* b = w_row + ib;
        const float d = float(b->d);
        const uint k0 = ib * 32u;
        for (uint l = 0u; l < 16u; ++l) {
            const uint q = uint(b->qs[l]);
            const float w_lo = d * kvalues_iq4nl_f[q & 0x0Fu];
            const float w_hi = d * kvalues_iq4nl_f[q >> 4];
            GEMV_BATCH_ACC_8(M, sum_a, sum_b,
                w_lo * rmsnorm_gemv_load_normed(x, res, norm_w, m, k0 + l, K, s_inv_rms[m],
                                                p.weight_offset, p.residual_scale,
                                                x_f16, norm_w_f16, res_f16, has_norm_w, has_res) +
                w_hi * rmsnorm_gemv_load_normed(x, res, norm_w, m, k0 + 16u + l, K, s_inv_rms[m],
                                                p.weight_offset, p.residual_scale,
                                                x_f16, norm_w_f16, res_f16, has_norm_w, has_res));
        }
    }
    GEMV_BATCH_STORE_8(y, M, p.N, row, sum_a, sum_b, y_f16);
}
