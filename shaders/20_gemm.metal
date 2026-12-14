// Tiled prefill GEMM kernels (C = A * W^T) using simdgroup_float8x8 (32x32x32 tiles).
// Threadgroup: 128 threads = 4 simdgroups (2x2 grid of 16x16 output tiles).

#define GEMM_BM 32
#define GEMM_BN 32
#define GEMM_BK 32

inline void gemm_load_a_tile(device const void* A,
                             uint M, uint K,
                             uint m0, uint k0,
                             bool a_f16,
                             uint tid,
                             threadgroup float* sa) {
    const uint m_local = tid >> 2;       // 0..31
    const uint k_local = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint gm = m0 + m_local;
    for (uint i = 0; i < 8u; ++i) {
        const uint gk = k0 + k_local + i;
        float val = 0.0f;
        if (gm < M && gk < K) {
            val = load_act_f32(A, gm * K + gk, a_f16);
        }
        sa[m_local * GEMM_BK + k_local + i] = val;
    }
}

inline void gemm_compute_and_store(device void* C,
                                   uint M, uint N,
                                   uint m0, uint n0,
                                   bool c_f16,
                                   uint tid,
                                   uint sgitg,
                                   threadgroup float* sa,
                                   threadgroup float* sb,
                                   thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;

    for (uint kk = 0; kk < GEMM_BK; kk += 8u) {
        simdgroup_float8x8 ma0, ma1, mb0, mb1;
        simdgroup_load(ma0, sa + (sg_m + 0u) * GEMM_BK + kk, GEMM_BK);
        simdgroup_load(ma1, sa + (sg_m + 8u) * GEMM_BK + kk, GEMM_BK);
        simdgroup_load(mb0, sb + kk * GEMM_BN + (sg_n + 0u), GEMM_BN);
        simdgroup_load(mb1, sb + kk * GEMM_BN + (sg_n + 8u), GEMM_BN);

        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    (void)C; (void)M; (void)N; (void)m0; (void)n0; (void)c_f16; (void)tid;
}

inline void gemm_epilogue(device void* C,
                          uint M, uint N,
                          uint m0, uint n0,
                          bool c_f16,
                          uint tid,
                          uint sgitg,
                          threadgroup float* sc,
                          thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    simdgroup_store(acc[0][0], sc + (sg_m + 0u) * GEMM_BN + (sg_n + 0u), GEMM_BN);
    simdgroup_store(acc[0][1], sc + (sg_m + 0u) * GEMM_BN + (sg_n + 8u), GEMM_BN);
    simdgroup_store(acc[1][0], sc + (sg_m + 8u) * GEMM_BN + (sg_n + 0u), GEMM_BN);
    simdgroup_store(acc[1][1], sc + (sg_m + 8u) * GEMM_BN + (sg_n + 8u), GEMM_BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_local = tid >> 2;
    const uint n_local = (tid & 3u) * 8u;
    const uint gm = m0 + m_local;
    if (gm < M) {
        for (uint i = 0; i < 8u; ++i) {
            const uint gn = n0 + n_local + i;
            if (gn < N) {
                store_act_f32(C, gm * N + gn, sc[m_local * GEMM_BN + n_local + i], c_f16);
            }
        }
    }
}

kernel void gemm_f32(device const float* W [[buffer(0)]],
                     device const void* A [[buffer(1)]],
                     device void* C [[buffer(2)]],
                     constant GemmParams& p [[buffer(3)]],
                     uint2 tgpig [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        for (uint i = 0; i < 8u; ++i) {
            const uint gk = k0 + k_local + i;
            float val = 0.0f;
            if (gn < p.N && gk < p.K) {
                val = W[size_t(gn) * p.K + gk];
            }
            sb[(k_local + i) * GEMM_BN + n_local] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_f16(device const half* W [[buffer(0)]],
                     device const void* A [[buffer(1)]],
                     device void* C [[buffer(2)]],
                     constant GemmParams& p [[buffer(3)]],
                     uint2 tgpig [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        for (uint i = 0; i < 8u; ++i) {
            const uint gk = k0 + k_local + i;
            float val = 0.0f;
            if (gn < p.N && gk < p.K) {
                val = float(W[size_t(gn) * p.K + gk]);
            }
            sb[(k_local + i) * GEMM_BN + n_local] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_q8_0(device const block_q8_0* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 / QK8_0;
        if (gn < p.N) {
            device const block_q8_0* b = W + size_t(gn) * nb + ib;
            const float d = float(b->d);
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = d * float(b->qs[k_local + i]);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_q4_k(device const block_q4_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5; // 0..7
        const uint ir = sub >> 1;           // 0..3
        const bool is_hi = (sub & 1u) != 0;
        if (gn < p.N) {
            device const block_q4_k* b = W + size_t(gn) * nb + ib;
            float sc0, mn0, sc1, mn1;
            unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
            const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
            const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
            for (uint i = 0; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[32u * ir + k_local + i];
                const uint q = is_hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * GEMM_BN + n_local] = d_eff * float(q) - m_eff;
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_q5_k(device const block_q5_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5;
        const uint ir = sub >> 1;
        const bool is_hi = (sub & 1u) != 0;
        if (gn < p.N) {
            device const block_q5_k* b = W + size_t(gn) * nb + ib;
            float sc0, mn0, sc1, mn1;
            unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
            const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
            const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
            for (uint i = 0; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[32u * ir + k_local + i];
                const uint8_t hm = b->qh[k_local + i];
                const uint q = (is_hi ? (qbyte >> 4) : (qbyte & 0x0Fu))
                             | (((hm >> sub) & 1u) << 4);
                sb[(k_local + i) * GEMM_BN + n_local] = d_eff * float(q) - m_eff;
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_q6_k(device const block_q6_k* W [[buffer(0)]],
                      device const void* A [[buffer(1)]],
                      device void* C [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgpig [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 8;
        const uint half_idx = (k0 >> 7) & 1u;
        const uint q_idx = (k0 >> 5) & 3u; // 0, 1, 2, 3 -> +0, +32, +64, +96
        const uint is = k_local >> 4;       // 0 or 1
        if (gn < p.N) {
            device const block_q6_k* b = W + size_t(gn) * nb + ib;
            device const uint8_t* ql = b->ql + 64u * half_idx + ((q_idx & 1u) * 32u);
            device const uint8_t* qh = b->qh + 32u * half_idx;
            const int8_t sc = b->scales[8u * half_idx + q_idx * 2u + is];
            const float d_eff = float(b->d) * float(sc);
            const uint ql_shift = (q_idx >= 2u) ? 4u : 0u;
            const uint qh_shift = q_idx * 2u;
            for (uint i = 0; i < 8u; ++i) {
                const uint l = k_local + i;
                const int q = int(((ql[l] >> ql_shift) & 0x0Fu)
                                | (((qh[l] >> qh_shift) & 3u) << 4)) - 32;
                sb[l * GEMM_BN + n_local] = d_eff * float(q);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_iq4_xs(device const block_iq4_xs* W [[buffer(0)]],
                        device const void* A [[buffer(1)]],
                        device void* C [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tgpig [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 8;
        const uint ib_sub = (k0 & 255u) >> 5;
        if (gn < p.N) {
            device const block_iq4_xs* b = W + size_t(gn) * nb + ib;
            const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
            const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
            const int ls = int(low4 | (high2 << 4)) - 32;
            const float dl = float(b->d) * float(ls);
            const bool hi_half = (k_local >= 16u);
            const uint l_off = k_local & 15u;
            for (uint i = 0; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[16u * ib_sub + l_off + i];
                const uint q = hi_half ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * GEMM_BN + n_local] = dl * float(kvalues_iq4nl[q]);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_iq4_nl(device const block_iq4_nl* W [[buffer(0)]],
                        device const void* A [[buffer(1)]],
                        device void* C [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tgpig [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK8_0;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 5;
        if (gn < p.N) {
            device const block_iq4_nl* b = W + size_t(gn) * nb + ib;
            const float d = float(b->d);
            const bool hi_half = (k_local >= 16u);
            const uint l_off = k_local & 15u;
            for (uint i = 0; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[l_off + i];
                const uint q = hi_half ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * GEMM_BN + n_local] = d * float(kvalues_iq4nl[q]);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}

kernel void gemm_iq3_s(device const block_iq3_s* W [[buffer(0)]],
                       device const void* A [[buffer(1)]],
                       device void* C [[buffer(2)]],
                       constant GemmParams& p [[buffer(3)]],
                       uint2 tgpig [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgpig.y * GEMM_BM;
    const uint n0 = tgpig.x * GEMM_BN;
    if (m0 >= p.M || n0 >= p.N) return;

    const bool a_f16 = (p.flags & 1u) != 0;
    const bool c_f16 = (p.flags & 2u) != 0;
    const uint nb = p.K / QK_K;

    threadgroup float sa[GEMM_BM * GEMM_BK];
    threadgroup float sb[GEMM_BK * GEMM_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint l = tid & 3u;
    const uint k_local = l * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        const uint ib = k0 >> 8;
        const uint ib_sub = (k0 & 255u) >> 5;
        if (gn < p.N) {
            device const block_iq3_s* b = W + size_t(gn) * nb + ib;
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
            for (uint j = 0; j < 4u; ++j) {
                const float m1 = float((g1 >> (8u * j)) & 0xFFu);
                const float m2 = float((g2 >> (8u * j)) & 0xFFu);
                const float sg1 = (sign_byte & (1u << j)) ? -1.0f : 1.0f;
                const float sg2 = (sign_byte & (16u << j)) ? -1.0f : 1.0f;
                sb[(k_local + j) * GEMM_BN + n_local] = db * m1 * sg1;
                sb[(k_local + 4u + j) * GEMM_BN + n_local] = db * m2 * sg2;
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_BN + n_local] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_and_store(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sa, acc);
}
