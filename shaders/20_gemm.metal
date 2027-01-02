// Tiled prefill GEMM kernels (C = A * W^T) using a 128x64x32 tile, vectorized
// block dequantization, and simdgroup_matrix multiply-accumulate with FP32
// accumulation.
//
// Threadgroup: 512 threads = 16 simdgroups laid out 4x4 over the output tile
// (4 simdgroups along M, 4 along N). Each simdgroup owns a 32x16 output patch
// (4x2 float8x8 accumulators). Widening M from 64 to 128 halves the redundant
// weight dequantization per output and halves the number of threadgroups
// reading the same activation rows.
//
// K staging is software-pipelined: while the matrix unit consumes stage K, the
// dequantization of K+1 is computed into registers, then written to the single
// threadgroup stage after the read barrier. Double-buffering the stage itself
// does not fit: 128 rows of float A staging plus a 32-row B stage is 27 KB, so
// two buffers would be 54 KB against the 32 KB M1 limit (#118).
//
// Function constants specialize K, N and the operand/output layout flags, so
// the hot loop has no runtime bounds branch or parameter reload. Quant format
// is specialized by entry point (one kernel per format), which is stronger
// than a function constant.

#define GEMM_BM 128
#define GEMM_BN 64
#define GEMM_BK 32

#define GEMM_SA_STRIDE_F 36
#define GEMM_SB_STRIDE_F 68

// One K stage of float staging (A and B) and the epilogue scratch (one
// 128x32 half of the 128x64 output). The epilogue runs after the K loop, so
// both uses share one buffer; the stage is the larger of the two.
#define GEMM_STAGE_FLOATS (GEMM_BM * GEMM_SA_STRIDE_F + GEMM_BK * GEMM_SB_STRIDE_F)
#define GEMM_EPI_FLOATS (GEMM_BM * (GEMM_BN / 2))
#define GEMM_SMEM_FLOATS ((GEMM_STAGE_FLOATS > GEMM_EPI_FLOATS) ? GEMM_STAGE_FLOATS : GEMM_EPI_FLOATS)

// Function constants (#118). K, N and the layout flags are known at encode
// time; supplying them lets the compiler fold the loop trip count, the tail
// predicates and the epilogue branch. A value of 0 (K/N) or 0xFFFFFFFF
// (flags) means "not specialized" and falls back to the runtime parameter.
constant uint fc_K [[function_constant(0)]];
constant uint fc_N [[function_constant(1)]];
constant uint fc_flags [[function_constant(2)]];
constant uint fc_BM [[function_constant(3)]];

inline uint gemm_k(constant GemmParams& p) {
    if (is_function_constant_defined(fc_K) && fc_K != 0u) return fc_K;
    return p.K;
}
inline uint gemm_n(constant GemmParams& p) {
    if (is_function_constant_defined(fc_N) && fc_N != 0u) return fc_N;
    return p.N;
}
inline uint gemm_flags(constant GemmParams& p) {
    if (is_function_constant_defined(fc_flags) && fc_flags != 0xFFFFFFFFu) return fc_flags;
    return p.flags;
}
// M tile in rows. 64 and 128 share one kernel body: the simdgroup layout
// formula is the same for both, only the thread count (4 * BM, four threads per A row) and the grid
// stride differ. The host picks 64 for small M and 128 for prefill-sized M.
inline uint gemm_bm(constant GemmParams& p) {
    if (is_function_constant_defined(fc_BM) && fc_BM != 0u) return fc_BM;
    return GEMM_BM;
}

// --- Pipelined staging -----------------------------------------------------
// A thread holds 8 activations (2 float4) for the next K step; the first 256
// threads also hold 8 dequantized weights (2 float4). Dequantizing into these
// registers runs while the matrix unit consumes the current stage.

struct ARegs {
    float4 v0;
    float4 v1;
};

struct BRegs {
    float4 v0;
    float4 v1;
};

inline void gemm_stage_a(device const void* A,
                         uint M, uint K,
                         uint m0, uint k0,
                         bool a_f16,
                         uint tid,
                         thread ARegs& r) {
    const uint m_local = tid >> 2;          // 0..127
    const uint k_local = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gm = m0 + m_local;
    const uint gk = k0 + k_local;

    if (gm >= M) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }

    if (!a_f16) {
        device const float* a_ptr = reinterpret_cast<device const float*>(A);
        const size_t base = size_t(gm) * K + gk;
        if (gk + 8u <= K && (base & 3u) == 0u) {
            device const float4* src = reinterpret_cast<device const float4*>(a_ptr + base);
            r.v0 = src[0];
            r.v1 = src[1];
        } else {
            device const float* row = a_ptr + size_t(gm) * K + gk;
            r.v0 = float4((gk + 0u < K) ? row[0] : 0.0f, (gk + 1u < K) ? row[1] : 0.0f,
                          (gk + 2u < K) ? row[2] : 0.0f, (gk + 3u < K) ? row[3] : 0.0f);
            r.v1 = float4((gk + 4u < K) ? row[4] : 0.0f, (gk + 5u < K) ? row[5] : 0.0f,
                          (gk + 6u < K) ? row[6] : 0.0f, (gk + 7u < K) ? row[7] : 0.0f);
        }
    } else {
        device const half* a_ptr = reinterpret_cast<device const half*>(A);
        const size_t base = size_t(gm) * K + gk;
        if (gk + 8u <= K && (base & 3u) == 0u) {
            device const half4* src = reinterpret_cast<device const half4*>(a_ptr + base);
            r.v0 = float4(src[0]);
            r.v1 = float4(src[1]);
        } else {
            device const half* row = a_ptr + size_t(gm) * K + gk;
            r.v0 = float4((gk + 0u < K) ? float(row[0]) : 0.0f, (gk + 1u < K) ? float(row[1]) : 0.0f,
                          (gk + 2u < K) ? float(row[2]) : 0.0f, (gk + 3u < K) ? float(row[3]) : 0.0f);
            r.v1 = float4((gk + 4u < K) ? float(row[4]) : 0.0f, (gk + 5u < K) ? float(row[5]) : 0.0f,
                          (gk + 6u < K) ? float(row[6]) : 0.0f, (gk + 7u < K) ? float(row[7]) : 0.0f);
        }
    }
}

inline void gemm_write_a(threadgroup float* sa, uint tid, const thread ARegs& r) {
    threadgroup float4* dst =
        reinterpret_cast<threadgroup float4*>(sa + (tid >> 2) * GEMM_SA_STRIDE_F + (tid & 3u) * 8u);
    dst[0] = r.v0;
    dst[1] = r.v1;
}

inline void gemm_write_b(threadgroup float* sb, uint tid, const thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    sb[(k_local + 0u) * GEMM_SB_STRIDE_F + n_local] = r.v0.x;
    sb[(k_local + 1u) * GEMM_SB_STRIDE_F + n_local] = r.v0.y;
    sb[(k_local + 2u) * GEMM_SB_STRIDE_F + n_local] = r.v0.z;
    sb[(k_local + 3u) * GEMM_SB_STRIDE_F + n_local] = r.v0.w;
    sb[(k_local + 4u) * GEMM_SB_STRIDE_F + n_local] = r.v1.x;
    sb[(k_local + 5u) * GEMM_SB_STRIDE_F + n_local] = r.v1.y;
    sb[(k_local + 6u) * GEMM_SB_STRIDE_F + n_local] = r.v1.z;
    sb[(k_local + 7u) * GEMM_SB_STRIDE_F + n_local] = r.v1.w;
}

// --- Per-format B staging (into registers) ----------------------------------

inline void gemm_stage_b_f32(device const float* W, uint N, uint K,
                             uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    const uint gk = k0 + k_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const size_t base = size_t(gn) * K + gk;
    if (gk + 8u <= K && (base & 3u) == 0u) {
        device const float4* src = reinterpret_cast<device const float4*>(W + base);
        r.v0 = src[0];
        r.v1 = src[1];
    } else {
        device const float* row = W + size_t(gn) * K + gk;
        r.v0 = float4((gk + 0u < K) ? row[0] : 0.0f, (gk + 1u < K) ? row[1] : 0.0f,
                      (gk + 2u < K) ? row[2] : 0.0f, (gk + 3u < K) ? row[3] : 0.0f);
        r.v1 = float4((gk + 4u < K) ? row[4] : 0.0f, (gk + 5u < K) ? row[5] : 0.0f,
                      (gk + 6u < K) ? row[6] : 0.0f, (gk + 7u < K) ? row[7] : 0.0f);
    }
}

inline void gemm_stage_b_f16(device const half* W, uint N, uint K,
                             uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    const uint gk = k0 + k_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const size_t base = size_t(gn) * K + gk;
    if (gk + 8u <= K && (base & 3u) == 0u) {
        device const half4* src = reinterpret_cast<device const half4*>(W + base);
        r.v0 = float4(src[0]);
        r.v1 = float4(src[1]);
    } else {
        device const half* row = W + size_t(gn) * K + gk;
        r.v0 = float4((gk + 0u < K) ? float(row[0]) : 0.0f, (gk + 1u < K) ? float(row[1]) : 0.0f,
                      (gk + 2u < K) ? float(row[2]) : 0.0f, (gk + 3u < K) ? float(row[3]) : 0.0f);
        r.v1 = float4((gk + 4u < K) ? float(row[4]) : 0.0f, (gk + 5u < K) ? float(row[5]) : 0.0f,
                      (gk + 6u < K) ? float(row[6]) : 0.0f, (gk + 7u < K) ? float(row[7]) : 0.0f);
    }
}

inline void gemm_stage_b_q4_0(device const block_q4_0* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK4_0;
    device const block_q4_0* b = W + size_t(gn) * nb + (k0 >> 5);
    dequant_q4_0_8(b, k_local, r.v0, r.v1);
}

inline void gemm_stage_b_q5_0(device const block_q5_0* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK5_0;
    device const block_q5_0* b = W + size_t(gn) * nb + (k0 >> 5);
    dequant_q5_0_8(b, k_local, r.v0, r.v1);
}

inline void gemm_stage_b_q8_0(device const block_q8_0* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK8_0;
    device const block_q8_0* b = W + size_t(gn) * nb + (k0 >> 5);
    const float d = float(b->d);
    device const packed_char4* qs4 = reinterpret_cast<device const packed_char4*>(b->qs + k_local);
    r.v0 = float4(qs4[0]) * d;
    r.v1 = float4(qs4[1]) * d;
}

inline void gemm_stage_b_q4_k(device const block_q4_k* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint sub = (k0 & 255u) >> 5;
    const uint ir = sub >> 1;
    const bool is_hi = (sub & 1u) != 0;
    device const block_q4_k* b = W + size_t(gn) * nb + (k0 >> 8);
    float sc0, mn0, sc1, mn1;
    unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
    const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
    const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(b->qs + 32u * ir + k_local);
    if (is_hi) {
        r.v0 = float4(qs4[0] >> 4) * d_eff - m_eff;
        r.v1 = float4(qs4[1] >> 4) * d_eff - m_eff;
    } else {
        r.v0 = float4(qs4[0] & 0x0Fu) * d_eff - m_eff;
        r.v1 = float4(qs4[1] & 0x0Fu) * d_eff - m_eff;
    }
}

inline void gemm_stage_b_q5_k(device const block_q5_k* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint sub = (k0 & 255u) >> 5;
    const uint ir = sub >> 1;
    const bool is_hi = (sub & 1u) != 0;
    device const block_q5_k* b = W + size_t(gn) * nb + (k0 >> 8);
    float sc0, mn0, sc1, mn1;
    unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
    const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
    const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(b->qs + 32u * ir + k_local);
    device const packed_uchar4* qh4 =
        reinterpret_cast<device const packed_uchar4*>(b->qh + k_local);
    const uchar4 qb0 = is_hi ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
    const uchar4 qb1 = is_hi ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
    const uchar4 hb0 = ((qh4[0] >> sub) & 1u) << 4;
    const uchar4 hb1 = ((qh4[1] >> sub) & 1u) << 4;
    r.v0 = float4(qb0 | hb0) * d_eff - m_eff;
    r.v1 = float4(qb1 | hb1) * d_eff - m_eff;
}

inline void gemm_stage_b_q6_k(device const block_q6_k* W, uint N, uint K,
                              uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint is = k_local >> 4;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint half_idx = (k0 >> 7) & 1u;
    const uint q_idx = (k0 >> 5) & 3u;
    device const block_q6_k* b = W + size_t(gn) * nb + (k0 >> 8);
    device const packed_uchar4* ql4 = reinterpret_cast<device const packed_uchar4*>(
        b->ql + 64u * half_idx + ((q_idx & 1u) * 32u) + k_local);
    device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(
        b->qh + 32u * half_idx + k_local);
    const float d_eff = float(b->d) * float(b->scales[8u * half_idx + q_idx * 2u + is]);
    const uint ql_shift = (q_idx >= 2u) ? 4u : 0u;
    const uint qh_shift = q_idx * 2u;
    const int4 q0 = int4(((ql4[0] >> ql_shift) & 0x0Fu) | (((qh4[0] >> qh_shift) & 3u) << 4)) - 32;
    const int4 q1 = int4(((ql4[1] >> ql_shift) & 0x0Fu) | (((qh4[1] >> qh_shift) & 3u) << 4)) - 32;
    r.v0 = float4(q0) * d_eff;
    r.v1 = float4(q1) * d_eff;
}

inline void gemm_stage_b_iq4_xs(device const block_iq4_xs* W, uint N, uint K,
                                uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint ib_sub = (k0 & 255u) >> 5;
    device const block_iq4_xs* b = W + size_t(gn) * nb + (k0 >> 8);
    const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
    const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
    const int ls = int(low4 | (high2 << 4)) - 32;
    const float dl = float(b->d) * float(ls);
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(b->qs + 16u * ib_sub + l_off);
    const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
    const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
    r.v0 = float4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y],
                  kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * dl;
    r.v1 = float4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y],
                  kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * dl;
}

inline void gemm_stage_b_iq4_nl(device const block_iq4_nl* W, uint N, uint K,
                                uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK8_0;
    device const block_iq4_nl* b = W + size_t(gn) * nb + (k0 >> 5);
    const float d = float(b->d);
    device const packed_uchar4* qs4 =
        reinterpret_cast<device const packed_uchar4*>(b->qs + l_off);
    const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
    const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
    r.v0 = float4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y],
                  kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * d;
    r.v1 = float4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y],
                  kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * d;
}

inline void gemm_stage_b_iq3_s(device const block_iq3_s* W, uint N, uint K,
                               uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint l = tid & 3u;
    const uint k_local = l * 8u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint ib_sub = (k0 & 255u) >> 5;
    device const block_iq3_s* b = W + size_t(gn) * nb + (k0 >> 8);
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

    const uchar4 m1 = uchar4(g1 & 0xFFu, (g1 >> 8) & 0xFFu, (g1 >> 16) & 0xFFu, (g1 >> 24) & 0xFFu);
    const uchar4 m2 = uchar4(g2 & 0xFFu, (g2 >> 8) & 0xFFu, (g2 >> 16) & 0xFFu, (g2 >> 24) & 0xFFu);
    const float4 sg1 = float4((sign_byte & 1u) ? -1.0f : 1.0f,
                              (sign_byte & 2u) ? -1.0f : 1.0f,
                              (sign_byte & 4u) ? -1.0f : 1.0f,
                              (sign_byte & 8u) ? -1.0f : 1.0f);
    const float4 sg2 = float4((sign_byte & 16u) ? -1.0f : 1.0f,
                              (sign_byte & 32u) ? -1.0f : 1.0f,
                              (sign_byte & 64u) ? -1.0f : 1.0f,
                              (sign_byte & 128u) ? -1.0f : 1.0f);
    r.v0 = db * float4(m1) * sg1;
    r.v1 = db * float4(m2) * sg2;
}

// --- Compute and epilogue --------------------------------------------------

// 16 simdgroups over 128x64: sg_m = (sg >> 2) * 32 (0,32,64,96),
// sg_n = (sg & 3) * 16 (0,16,32,48). Each simdgroup holds 4x2 accumulators.
inline void gemm_compute(uint sgitg,
                         threadgroup float* sa,
                         threadgroup float* sb,
                         thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;

    for (uint kk = 0; kk < GEMM_BK; kk += 8u) {
        simdgroup_float8x8 ma[4];
        simdgroup_float8x8 mb0, mb1;
        simdgroup_load(mb0, sb + kk * GEMM_SB_STRIDE_F + (sg_n + 0u), GEMM_SB_STRIDE_F);
        simdgroup_load(mb1, sb + kk * GEMM_SB_STRIDE_F + (sg_n + 8u), GEMM_SB_STRIDE_F);
        for (uint i = 0; i < 4u; ++i) {
            simdgroup_load(ma[i], sa + (sg_m + i * 8u) * GEMM_SA_STRIDE_F + kk, GEMM_SA_STRIDE_F);
            simdgroup_multiply_accumulate(acc[i][0], ma[i], mb0, acc[i][0]);
            simdgroup_multiply_accumulate(acc[i][1], ma[i], mb1, acc[i][1]);
        }
    }
}

// The 128x64 output is drained in two 128x32 halves so the scratch fits in the
// same buffer as the K stage.
inline void gemm_epilogue(device void* C,
                          uint M, uint N,
                          uint m0, uint n0,
                          bool c_f16,
                          uint tid,
                          uint sgitg,
                          threadgroup float* sc,
                          thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;

    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        if (sg_n >= half_idx * 32u && sg_n < (half_idx + 1u) * 32u) {
            const uint col = sg_n - half_idx * 32u;
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_store(acc[i][0], sc + (sg_m + i * 8u) * 32u + col + 0u, 32u);
                simdgroup_store(acc[i][1], sc + (sg_m + i * 8u) * 32u + col + 8u, 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_local = tid >> 2;         // 0..127
        const uint c_local = (tid & 3u) * 8u;  // 0, 8, 16, 24
        const uint gm = m0 + m_local;
        const uint gn0 = n0 + half_idx * 32u + c_local;
        if (gm < M) {
            threadgroup const float* src = sc + m_local * 32u + c_local;
            bool wrote_vec = false;
            if (c_f16 && gn0 + 8u <= N) {
                const size_t base = size_t(gm) * N + gn0;
                if ((base & 3u) == 0u) {
                    device half4* out4 = reinterpret_cast<device half4*>(
                        reinterpret_cast<device half*>(C) + base);
                    threadgroup const float4* src4 =
                        reinterpret_cast<threadgroup const float4*>(src);
                    out4[0] = half4(src4[0]);
                    out4[1] = half4(src4[1]);
                    wrote_vec = true;
                }
            }
            if (!wrote_vec) {
                for (uint i = 0; i < 8u; ++i) {
                    const uint gn = gn0 + i;
                    if (gn < N) {
                        store_act_f32(C, size_t(gm) * N + gn, src[i], c_f16);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Shared prologue: resolve the specialized parameters and initialize the
// 4x2 accumulator block.
#define GEMM_PROLOGUE                                                          \
    const uint K = gemm_k(p);                                                  \
    const uint N = gemm_n(p);                                                  \
    const uint flags = gemm_flags(p);                                          \
    const bool a_f16 = (flags & 1u) != 0;                                      \
    const bool c_f16 = (flags & 2u) != 0;

#define GEMM_ACC_INIT                                                          \
    simdgroup_float8x8 acc[4][2];                                               \
    for (int i = 0; i < 4; ++i)                                                 \
        for (int j = 0; j < 2; ++j)                                             \
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

// Per-kernel B stage bindings for GEMM_MAIN_LOOP: W, N, K, n0, tid and br
// are in scope at the expansion site.
#define GEMM_STAGE_B_F32(kk) gemm_stage_b_f32(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_F16(kk) gemm_stage_b_f16(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q4_0(kk) gemm_stage_b_q4_0(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q5_0(kk) gemm_stage_b_q5_0(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q8_0(kk) gemm_stage_b_q8_0(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q4_K(kk) gemm_stage_b_q4_k(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q5_K(kk) gemm_stage_b_q5_k(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_Q6_K(kk) gemm_stage_b_q6_k(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_IQ4_XS(kk) gemm_stage_b_iq4_xs(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_IQ4_NL(kk) gemm_stage_b_iq4_nl(W, N, K, n0, kk, tid, br)
#define GEMM_STAGE_B_IQ3_S(kk) gemm_stage_b_iq3_s(W, N, K, n0, kk, tid, br)

// Pipelined K loop. STAGE_B(kk) fills the B registers for K offset `kk`.
#define GEMM_MAIN_LOOP(STAGE_B)                                                 \
    ARegs ar;                                                                  \
    BRegs br;                                                                  \
    gemm_stage_a(A, p.M, K, m0, 0u, a_f16, tid, ar);                            \
    STAGE_B(0u);                                                               \
    gemm_write_a(sa, tid, ar);                                                  \
    gemm_write_b(sb, tid, br);                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    const uint nk = (K + GEMM_BK - 1u) / GEMM_BK;                               \
    for (uint ki = 0; ki < nk; ++ki) {                                          \
        gemm_compute(tid >> 5, sa, sb, acc);                                    \
        const uint k0 = ki * GEMM_BK;                                           \
        const bool more = (k0 + GEMM_BK) < K;                                   \
        if (more) {                                                            \
            gemm_stage_a(A, p.M, K, m0, k0 + GEMM_BK, a_f16, tid, ar);          \
            STAGE_B(k0 + GEMM_BK);                                             \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
        if (more) {                                                            \
            gemm_write_a(sa, tid, ar);                                          \
            gemm_write_b(sb, tid, br);                                          \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    }

kernel void gemm_f32(device const float* W [[buffer(0)]],
                     device const void* A [[buffer(1)]],
                     device void* C [[buffer(2)]],
                     constant GemmParams& p [[buffer(3)]],
                     uint2 tgpig [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_F32)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_f16(device const half* W [[buffer(0)]],
                     device const void* A [[buffer(1)]],
                     device void* C [[buffer(2)]],
                     constant GemmParams& p [[buffer(3)]],
                     uint2 tgpig [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_F16)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q4_0(device const block_q4_0* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q4_0)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q5_0(device const block_q5_0* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q5_0)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q8_0(device const block_q8_0* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q8_0)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q4_k(device const block_q4_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q4_K)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q5_k(device const block_q5_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q5_K)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_q6_k(device const block_q6_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_Q6_K)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                        device const void* A [[buffer(1)]],
                        device void* C [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tgpig [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_IQ4_XS)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_iq4_nl(device const block_iq4_nl* W [[buffer(0)]],
                        device const void* A [[buffer(1)]],
                        device void* C [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tgpig [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_IQ4_NL)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

kernel void gemm_iq3_s(device const block_iq3_s* W [[buffer(0)]],
                       device const void* A [[buffer(1)]],
                       device void* C [[buffer(2)]],
                       constant GemmParams& p [[buffer(3)]],
                       uint2 tgpig [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * gemm_bm(p);
    const uint n0 = tgpig.x * GEMM_BN;
    GEMM_PROLOGUE
    if (m0 >= p.M || n0 >= N) return;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;
    GEMM_ACC_INIT

    GEMM_MAIN_LOOP(GEMM_STAGE_B_IQ3_S)

    gemm_epilogue(C, p.M, N, m0, n0, c_f16, tid, tid >> 5, smem, acc);
}

// ---------------------------------------------------------------------------
// Perf diagnostic only (not on any model path): the raw simdgroup_float8x8
// issue rate with no staging, shared-memory traffic or barriers. It separates a
// matrix-unit ceiling from the code around the MMA (#53).
// ---------------------------------------------------------------------------

kernel void gemm_mma_peak(device float* out [[buffer(0)]],
                         constant uint& iters [[buffer(1)]],
                         uint sgitg [[simdgroup_index_in_threadgroup]]) {
    // Operands come from memory, not constants: with constant operands (and
    // Metal's fast math) the compiler folds the whole accumulation chain.
    device float* src = out + sgitg * 64u;
    simdgroup_float8x8 ma[4], mb[2], acc[4][2];
    for (uint i = 0; i < 4u; ++i) {
        simdgroup_load(ma[i], src, 8);
    }
    simdgroup_load(mb[0], src, 8);
    simdgroup_load(mb[1], src + 32, 8);
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint it = 0; it < iters; ++it) {
        for (uint i = 0; i < 4u; ++i) {
            simdgroup_multiply_accumulate(acc[i][0], ma[i], mb[0], acc[i][0]);
            simdgroup_multiply_accumulate(acc[i][1], ma[i], mb[1], acc[i][1]);
        }
        // Loop-carried dependency: next iteration's operands are this
        // iteration's results.
        ma[0] = acc[0][0]; ma[1] = acc[1][0]; ma[2] = acc[2][0]; ma[3] = acc[3][0];
        mb[0] = acc[0][1]; mb[1] = acc[1][1];
    }
    simdgroup_store(acc[0][0], out + sgitg * 64u, 8);
}

// ---------------------------------------------------------------------------
// 64x32x32 half-operand MMA prefill GEMM (#298, fixing #116's un-aliased
// sc[4096] bug).
//
// Threadgroup: 256 threads = 8 simdgroups laid out 4x2 over the 64x32 tile
// (4 along M, 2 along N). Each simdgroup owns a 16x16 output patch (2x2
// float8x8 accumulators).
//
// Shared memory: sa (64x32 half) + sb (32x32 half) = 3072 halfs = 6144 B
// (6 KiB exact). The epilogue scratch (32x32 float = 4096 B, drained in two
// 32-row M halves) aliases the same buffer so static threadgroup memory stays
// at 6 KiB (4 TGs/core = 32 simdgroups/core on Apple M1).
// ---------------------------------------------------------------------------

#define GEMM_H_BM 64
#define GEMM_H_BN 32
#define GEMM_H_BK 32

#define GEMM_H_SA_STRIDE 32
#define GEMM_H_SB_STRIDE 32
#define GEMM_H_SMEM_HALFS (GEMM_H_BM * GEMM_H_SA_STRIDE + GEMM_H_BK * GEMM_H_SB_STRIDE)

inline void gemm_h_load_a_tile(device const void* A,
                               uint M, uint K,
                               uint m0, uint k0,
                               bool a_f16,
                               uint tid,
                               threadgroup half* sa) {
    const uint m_local = tid >> 2;          // 0..63
    const uint k_local = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gm = m0 + m_local;
    threadgroup half* dst = sa + m_local * GEMM_H_SA_STRIDE + k_local;

    if (gm >= M) {
        *reinterpret_cast<threadgroup half4*>(dst + 0) = half4(0.0h);
        *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(0.0h);
        return;
    }

    if (a_f16) {
        device const half* a_ptr = reinterpret_cast<device const half*>(A);
        const size_t base = size_t(gm) * K + k0 + k_local;
        if (k0 + k_local + 8u <= K && (base & 3u) == 0u) {
            device const half4* src = reinterpret_cast<device const half4*>(a_ptr + base);
            *reinterpret_cast<threadgroup half4*>(dst + 0) = src[0];
            *reinterpret_cast<threadgroup half4*>(dst + 4) = src[1];
        } else {
            for (uint i = 0; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                dst[i] = (gk < K) ? a_ptr[size_t(gm) * K + gk] : half(0.0h);
            }
        }
    } else {
        device const float* a_ptr = reinterpret_cast<device const float*>(A);
        for (uint i = 0; i < 8u; ++i) {
            const uint gk = k0 + k_local + i;
            dst[i] = (gk < K) ? half(a_ptr[size_t(gm) * K + gk]) : half(0.0h);
        }
    }
}

inline void gemm_h_write_b(threadgroup half* sb, uint tid, const thread BRegs& r) {
    if (tid >= 128u) return;
    const uint n_local = tid >> 2;          // 0..31
    const uint k_local = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const half4 h0 = half4(r.v0);
    const half4 h1 = half4(r.v1);
    sb[(k_local + 0u) * GEMM_H_SB_STRIDE + n_local] = h0.x;
    sb[(k_local + 1u) * GEMM_H_SB_STRIDE + n_local] = h0.y;
    sb[(k_local + 2u) * GEMM_H_SB_STRIDE + n_local] = h0.z;
    sb[(k_local + 3u) * GEMM_H_SB_STRIDE + n_local] = h0.w;
    sb[(k_local + 4u) * GEMM_H_SB_STRIDE + n_local] = h1.x;
    sb[(k_local + 5u) * GEMM_H_SB_STRIDE + n_local] = h1.y;
    sb[(k_local + 6u) * GEMM_H_SB_STRIDE + n_local] = h1.z;
    sb[(k_local + 7u) * GEMM_H_SB_STRIDE + n_local] = h1.w;
}

inline void gemm_h_compute(uint sgitg,
                           threadgroup half* sa,
                           threadgroup half* sb,
                           thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 1) * 16u;   // 0, 16, 32, 48
    const uint sg_n = (sgitg & 1u) * 16u;   // 0, 16

    for (uint kk = 0; kk < GEMM_H_BK; kk += 8u) {
        simdgroup_half8x8 ma0, ma1;
        simdgroup_half8x8 mb0, mb1;
        simdgroup_load(mb0, sb + kk * GEMM_H_SB_STRIDE + (sg_n + 0u), GEMM_H_SB_STRIDE);
        simdgroup_load(mb1, sb + kk * GEMM_H_SB_STRIDE + (sg_n + 8u), GEMM_H_SB_STRIDE);
        simdgroup_load(ma0, sa + (sg_m + 0u) * GEMM_H_SA_STRIDE + kk, GEMM_H_SA_STRIDE);
        simdgroup_load(ma1, sa + (sg_m + 8u) * GEMM_H_SA_STRIDE + kk, GEMM_H_SA_STRIDE);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
}

inline void gemm_h_epilogue(device void* C,
                            uint M, uint N,
                            uint m0, uint n0,
                            bool c_f16,
                            uint tid,
                            uint sgitg,
                            threadgroup float* sc,
                            thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 1) * 16u;   // 0, 16, 32, 48
    const uint sg_n = (sgitg & 1u) * 16u;   // 0, 16

    for (uint half_m = 0; half_m < 2u; ++half_m) {
        const uint m_lo = half_m * 32u;
        if (sg_m >= m_lo && sg_m < m_lo + 32u) {
            const uint row = sg_m - m_lo;
            simdgroup_store(acc[0][0], sc + (row + 0u) * GEMM_H_BN + (sg_n + 0u), GEMM_H_BN);
            simdgroup_store(acc[0][1], sc + (row + 0u) * GEMM_H_BN + (sg_n + 8u), GEMM_H_BN);
            simdgroup_store(acc[1][0], sc + (row + 8u) * GEMM_H_BN + (sg_n + 0u), GEMM_H_BN);
            simdgroup_store(acc[1][1], sc + (row + 8u) * GEMM_H_BN + (sg_n + 8u), GEMM_H_BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_local = tid >> 3;          // 0..31
        const uint n_local = (tid & 7u) * 4u;   // 0, 4, ..., 28
        const uint gm = m0 + m_lo + m_local;
        if (gm < M) {
            threadgroup const float* src = sc + m_local * GEMM_H_BN + n_local;
            const uint gn0 = n0 + n_local;
            bool wrote_vec = false;
            if (c_f16 && (gn0 + 4u <= N)) {
                const size_t base = size_t(gm) * N + gn0;
                if ((base & 3u) == 0u) {
                    device half4* out4 = reinterpret_cast<device half4*>(
                        reinterpret_cast<device half*>(C) + base);
                    threadgroup const float4* src4 =
                        reinterpret_cast<threadgroup const float4*>(src);
                    out4[0] = half4(src4[0]);
                    wrote_vec = true;
                }
            }
            if (!wrote_vec) {
                for (uint i = 0; i < 4u; ++i) {
                    const uint gn = gn0 + i;
                    if (gn < N) {
                        store_act_f32(C, size_t(gm) * N + gn, src[i], c_f16);
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define GEMM_H_MAIN_LOOP(STAGE_B)                                               \
    BRegs br;                                                                   \
    for (uint k0 = 0; k0 < K; k0 += GEMM_H_BK) {                                \
        gemm_h_load_a_tile(A, p.M, K, m0, k0, a_f16, tid, sa);                  \
        if (tid < 128u) {                                                       \
            STAGE_B(k0);                                                        \
            gemm_h_write_b(sb, tid, br);                                        \
        }                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
        gemm_h_compute(sgitg, sa, sb, acc);                                     \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    }

#define GEMM_H_KERNEL(NAME, WTYPE, STAGE_B)                                     \
kernel void NAME(device const WTYPE* W [[buffer(0)]],                           \
                 device const void* A [[buffer(1)]],                            \
                 device void* C [[buffer(2)]],                                  \
                 constant GemmParams& p [[buffer(3)]],                          \
                 uint2 tgpig [[threadgroup_position_in_grid]],                  \
                 uint tid [[thread_index_in_threadgroup]],                      \
                 uint sgitg [[simdgroup_index_in_threadgroup]]) {               \
    const uint m0 = tgpig.y * GEMM_H_BM;                                        \
    const uint n0 = tgpig.x * GEMM_H_BN;                                        \
    GEMM_PROLOGUE                                                               \
    if (m0 >= p.M || n0 >= N) return;                                           \
    threadgroup float smem_raw[GEMM_H_SMEM_HALFS / 2];                          \
    threadgroup half* sa = reinterpret_cast<threadgroup half*>(smem_raw);       \
    threadgroup half* sb = sa + GEMM_H_BM * GEMM_H_SA_STRIDE;                   \
    threadgroup float* sc = smem_raw;                                           \
    simdgroup_float8x8 acc[2][2];                                               \
    for (int i = 0; i < 2; ++i)                                                 \
        for (int j = 0; j < 2; ++j)                                             \
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);        \
    GEMM_H_MAIN_LOOP(STAGE_B)                                                   \
    gemm_h_epilogue(C, p.M, N, m0, n0, c_f16, tid, sgitg, sc, acc);             \
}

GEMM_H_KERNEL(gemm_f32_half_mma, float, GEMM_STAGE_B_F32)
GEMM_H_KERNEL(gemm_f16_half_mma, half, GEMM_STAGE_B_F16)
GEMM_H_KERNEL(gemm_q4_0_half_mma, block_q4_0, GEMM_STAGE_B_Q4_0)
GEMM_H_KERNEL(gemm_q5_0_half_mma, block_q5_0, GEMM_STAGE_B_Q5_0)
GEMM_H_KERNEL(gemm_q8_0_half_mma, block_q8_0, GEMM_STAGE_B_Q8_0)
GEMM_H_KERNEL(gemm_q4_k_half_mma, block_q4_k, GEMM_STAGE_B_Q4_K)
GEMM_H_KERNEL(gemm_q5_k_half_mma, block_q5_k, GEMM_STAGE_B_Q5_K)
GEMM_H_KERNEL(gemm_q6_k_half_mma, block_q6_k, GEMM_STAGE_B_Q6_K)
GEMM_H_KERNEL(gemm_iq4_xs_half_mma, block_iq4_xs, GEMM_STAGE_B_IQ4_XS)
GEMM_H_KERNEL(gemm_iq4_nl_half_mma, block_iq4_nl, GEMM_STAGE_B_IQ4_NL)
GEMM_H_KERNEL(gemm_iq3_s_half_mma, block_iq3_s, GEMM_STAGE_B_IQ3_S)
