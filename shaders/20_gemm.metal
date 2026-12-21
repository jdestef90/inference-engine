// Tiled prefill GEMM kernels (C = A * W^T) using 64x64x32 bank-conflict-free tiles,
// vectorized block dequantization, and simdgroup_matrix multiply-accumulate with FP32 accumulation.
// Threadgroup: 256 threads = 8 simdgroups (2x4 grid of 32x16 output tiles, 4x2 simdgroup_float8x8).
// The wider N tile halves redundant A-tile staging per output versus the old 64x32 tile.

#define GEMM_BM 64
#define GEMM_BN 64
#define GEMM_BK 32

#define GEMM_SA_STRIDE_F 36
#define GEMM_SB_STRIDE_F 68
#define GEMM_SMEM_FLOATS (GEMM_BM * GEMM_SA_STRIDE_F + GEMM_BK * GEMM_SB_STRIDE_F)

inline void gemm_load_a_tile_float(device const void* A,
                                   uint M, uint K,
                                   uint m0, uint k0,
                                   bool a_f16,
                                   uint tid,
                                   threadgroup float* sa) {
    const uint m_local = tid >> 2;          // 0..63
    const uint k_local = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gm = m0 + m_local;
    threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sa + m_local * GEMM_SA_STRIDE_F + k_local);

    if (gm >= M) {
        dst[0] = float4(0.0f);
        dst[1] = float4(0.0f);
        return;
    }

    if (!a_f16) {
        device const float* a_ptr = reinterpret_cast<device const float*>(A);
        const size_t base = size_t(gm) * K + k0 + k_local;
        if (k0 + k_local + 8u <= K && (base & 3u) == 0u) {
            device const float4* src = reinterpret_cast<device const float4*>(a_ptr + base);
            dst[0] = src[0];
            dst[1] = src[1];
        } else {
            for (uint i = 0; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sa[m_local * GEMM_SA_STRIDE_F + k_local + i] = (gk < K) ? a_ptr[size_t(gm) * K + gk] : 0.0f;
            }
        }
    } else {
        device const half* a_ptr = reinterpret_cast<device const half*>(A);
        const size_t base = size_t(gm) * K + k0 + k_local;
        if (k0 + k_local + 8u <= K && (base & 3u) == 0u) {
            device const half4* src = reinterpret_cast<device const half4*>(a_ptr + base);
            dst[0] = float4(src[0]);
            dst[1] = float4(src[1]);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sa[m_local * GEMM_SA_STRIDE_F + k_local + i] = (gk < K) ? float(a_ptr[size_t(gm) * K + gk]) : 0.0f;
            }
        }
    }
}

inline void gemm_compute_float(uint sgitg,
                               threadgroup float* sa,
                               threadgroup float* sb,
                               thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;  // 0 or 32
    const uint sg_n = (sgitg & 3u) * 16u;  // 0, 16, 32, 48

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
    for (uint i = 0; i < 4u; ++i) {
        simdgroup_store(acc[i][0], sc + (sg_m + i * 8u) * GEMM_BN + (sg_n + 0u), GEMM_BN);
        simdgroup_store(acc[i][1], sc + (sg_m + i * 8u) * GEMM_BN + (sg_n + 8u), GEMM_BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_local = tid >> 2;          // 0..63
    const uint n_local = (tid & 3u) * 16u;  // 0, 16, 32, 48
    const uint gm = m0 + m_local;
    if (gm >= M) return;

    if (c_f16 && (n0 + n_local + 16u <= N)) {
        const size_t base = size_t(gm) * N + n0 + n_local;
        if ((base & 3u) == 0u) {
            device half4* out4 = reinterpret_cast<device half4*>(reinterpret_cast<device half*>(C) + base);
            threadgroup const float4* src4 = reinterpret_cast<threadgroup const float4*>(sc + m_local * GEMM_BN + n_local);
            out4[0] = half4(src4[0]);
            out4[1] = half4(src4[1]);
            out4[2] = half4(src4[2]);
            out4[3] = half4(src4[3]);
            return;
        }
    }

    for (uint i = 0; i < 16u; ++i) {
        const uint gn = n0 + n_local + i;
        if (gn < N) {
            store_act_f32(C, size_t(gm) * N + gn, sc[m_local * GEMM_BN + n_local + i], c_f16);
        }
    }
}

inline void gemm_zero_sb_col8(threadgroup float* sb, uint n_local, uint k_local) {
    for (uint i = 0; i < 8u; ++i) {
        sb[(k_local + i) * GEMM_SB_STRIDE_F + n_local] = 0.0f;
    }
}

inline void gemm_store_sb_col4(threadgroup float* sb, uint n_local, uint k_base, float4 v) {
    sb[(k_base + 0u) * GEMM_SB_STRIDE_F + n_local] = v.x;
    sb[(k_base + 1u) * GEMM_SB_STRIDE_F + n_local] = v.y;
    sb[(k_base + 2u) * GEMM_SB_STRIDE_F + n_local] = v.z;
    sb[(k_base + 3u) * GEMM_SB_STRIDE_F + n_local] = v.w;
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;         // 0..63 (GEMM_BN = 64)
    const uint k_local = (tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn >= p.N) {
            gemm_zero_sb_col8(sb, n_local, k_local);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sb[(k_local + i) * GEMM_SB_STRIDE_F + n_local] = (gk < p.K) ? W[size_t(gn) * p.K + gk] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn >= p.N) {
            gemm_zero_sb_col8(sb, n_local, k_local);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sb[(k_local + i) * GEMM_SB_STRIDE_F + n_local] = (gk < p.K) ? float(W[size_t(gn) * p.K + gk]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 5;
            device const block_q8_0* b = W + size_t(gn) * nb + ib;
            const float d = float(b->d);
            device const packed_char4* qs4 = reinterpret_cast<device const packed_char4*>(b->qs + k_local);
            gemm_store_sb_col4(sb, n_local, k_local + 0u, float4(qs4[0]) * d);
            gemm_store_sb_col4(sb, n_local, k_local + 4u, float4(qs4[1]) * d);
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
}

// ---------------------------------------------------------------------------
// Half-operand MMA variant of gemm_q8_0 (#116), behind a flag.
//
// The arithmetic contract (#107 workstream B): stage activations and
// dequantized Q8_0 weights as half, multiply with the half matrix unit, and
// accumulate in FP32 walking K in ascending order (ggml's K order). The
// staging strides are padded so rows land on distinct 4-byte banks:
// 40 halves = 80 B (20 banks) for A, 72 halves = 144 B (36 banks) for B.
// The default gemm_q8_0 above is unchanged and remains the default path.
// ---------------------------------------------------------------------------

#define GEMM_H_SA_STRIDE 40
#define GEMM_H_SB_STRIDE 72
#define GEMM_H_SMEM_HALFS (GEMM_BM * GEMM_H_SA_STRIDE + GEMM_BK * GEMM_H_SB_STRIDE)

inline void gemm_load_a_tile_half(device const void* A,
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

inline void gemm_compute_half(uint sgitg,
                              threadgroup half* sa,
                              threadgroup half* sb,
                              thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;  // 0 or 32
    const uint sg_n = (sgitg & 3u) * 16u;  // 0, 16, 32, 48

    for (uint kk = 0; kk < GEMM_BK; kk += 8u) {
        simdgroup_half8x8 ma[4];
        simdgroup_half8x8 mb0, mb1;
        simdgroup_load(mb0, sb + kk * GEMM_H_SB_STRIDE + (sg_n + 0u), GEMM_H_SB_STRIDE);
        simdgroup_load(mb1, sb + kk * GEMM_H_SB_STRIDE + (sg_n + 8u), GEMM_H_SB_STRIDE);
        for (uint i = 0; i < 4u; ++i) {
            simdgroup_load(ma[i], sa + (sg_m + i * 8u) * GEMM_H_SA_STRIDE + kk, GEMM_H_SA_STRIDE);
        }
        for (uint i = 0; i < 4u; ++i) {
            simdgroup_multiply_accumulate(acc[i][0], ma[i], mb0, acc[i][0]);
            simdgroup_multiply_accumulate(acc[i][1], ma[i], mb1, acc[i][1]);
        }
    }
}

kernel void gemm_q8_0_half_mma(device const block_q8_0* W [[buffer(0)]],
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

    // Half staging for both operands, then a float epilogue tile. The staging
    // is dead by the time the epilogue runs, but the two regions coexist in
    // the declaration, so the total stays under the 32 KB threadgroup limit.
    threadgroup half smem_h[GEMM_H_SMEM_HALFS];
    threadgroup half* sa = smem_h;
    threadgroup half* sb = smem_h + GEMM_BM * GEMM_H_SA_STRIDE;
    threadgroup float sc[GEMM_BM * GEMM_BN];

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_half(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 5;
            device const block_q8_0* b = W + size_t(gn) * nb + ib;
            const float d = float(b->d);
            device const packed_char4* qs4 = reinterpret_cast<device const packed_char4*>(b->qs + k_local);
            const float4 v0 = float4(qs4[0]) * d;
            const float4 v1 = float4(qs4[1]) * d;
            // ggml rounds each dequantized weight to half before the half
            // multiply; the assignment to the half staging does that rounding.
            sb[(k_local + 0u) * GEMM_H_SB_STRIDE + n_local] = half(v0.x);
            sb[(k_local + 1u) * GEMM_H_SB_STRIDE + n_local] = half(v0.y);
            sb[(k_local + 2u) * GEMM_H_SB_STRIDE + n_local] = half(v0.z);
            sb[(k_local + 3u) * GEMM_H_SB_STRIDE + n_local] = half(v0.w);
            sb[(k_local + 4u) * GEMM_H_SB_STRIDE + n_local] = half(v1.x);
            sb[(k_local + 5u) * GEMM_H_SB_STRIDE + n_local] = half(v1.y);
            sb[(k_local + 6u) * GEMM_H_SB_STRIDE + n_local] = half(v1.z);
            sb[(k_local + 7u) * GEMM_H_SB_STRIDE + n_local] = half(v1.w);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                sb[(k_local + i) * GEMM_H_SB_STRIDE + n_local] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_half(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, sc, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 8;
            const uint sub = (k0 & 255u) >> 5;
            const uint ir = sub >> 1;
            const bool is_hi = (sub & 1u) != 0;
            device const block_q4_k* b = W + size_t(gn) * nb + ib;
            float sc0, mn0, sc1, mn1;
            unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
            const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
            const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(b->qs + 32u * ir + k_local);
            if (is_hi) {
                gemm_store_sb_col4(sb, n_local, k_local + 0u, float4(qs4[0] >> 4) * d_eff - m_eff);
                gemm_store_sb_col4(sb, n_local, k_local + 4u, float4(qs4[1] >> 4) * d_eff - m_eff);
            } else {
                gemm_store_sb_col4(sb, n_local, k_local + 0u, float4(qs4[0] & 0x0Fu) * d_eff - m_eff);
                gemm_store_sb_col4(sb, n_local, k_local + 4u, float4(qs4[1] & 0x0Fu) * d_eff - m_eff);
            }
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 8;
            const uint sub = (k0 & 255u) >> 5;
            const uint ir = sub >> 1;
            const bool is_hi = (sub & 1u) != 0;
            device const block_q5_k* b = W + size_t(gn) * nb + ib;
            float sc0, mn0, sc1, mn1;
            unpack_q4k_pair(ir, b->scales, sc0, mn0, sc1, mn1);
            const float d_eff = float(b->d) * (is_hi ? sc1 : sc0);
            const float m_eff = float(b->dmin) * (is_hi ? mn1 : mn0);
            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(b->qs + 32u * ir + k_local);
            device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(b->qh + k_local);
            for (uint i = 0; i < 2u; ++i) {
                const uchar4 qb = is_hi ? (qs4[i] >> 4) : (qs4[i] & 0x0Fu);
                const uchar4 hb = ((qh4[i] >> sub) & 1u) << 4;
                gemm_store_sb_col4(sb, n_local, k_local + i * 4u, float4(qb | hb) * d_eff - m_eff);
            }
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint is = k_local >> 4;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 8;
            const uint half_idx = (k0 >> 7) & 1u;
            const uint q_idx = (k0 >> 5) & 3u;
            device const block_q6_k* b = W + size_t(gn) * nb + ib;
            device const packed_uchar4* ql4 = reinterpret_cast<device const packed_uchar4*>(
                b->ql + 64u * half_idx + ((q_idx & 1u) * 32u) + k_local);
            device const packed_uchar4* qh4 = reinterpret_cast<device const packed_uchar4*>(
                b->qh + 32u * half_idx + k_local);
            const float d_eff = float(b->d) * float(b->scales[8u * half_idx + q_idx * 2u + is]);
            const uint ql_shift = (q_idx >= 2u) ? 4u : 0u;
            const uint qh_shift = q_idx * 2u;
            for (uint i = 0; i < 2u; ++i) {
                const int4 q = int4(((ql4[i] >> ql_shift) & 0x0Fu) | (((qh4[i] >> qh_shift) & 3u) << 4)) - 32;
                gemm_store_sb_col4(sb, n_local, k_local + i * 4u, float4(q) * d_eff);
            }
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 8;
            const uint ib_sub = (k0 & 255u) >> 5;
            device const block_iq4_xs* b = W + size_t(gn) * nb + ib;
            const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
            const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
            const int ls = int(low4 | (high2 << 4)) - 32;
            const float dl = float(b->d) * float(ls);
            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(b->qs + 16u * ib_sub + l_off);
            for (uint i = 0; i < 2u; ++i) {
                const uchar4 q = hi_half ? (qs4[i] >> 4) : (qs4[i] & 0x0Fu);
                gemm_store_sb_col4(sb, n_local, k_local + i * 4u,
                                   float4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],
                                          kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]) * dl);
            }
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 5;
            device const block_iq4_nl* b = W + size_t(gn) * nb + ib;
            const float d = float(b->d);
            device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(b->qs + l_off);
            for (uint i = 0; i < 2u; ++i) {
                const uchar4 q = hi_half ? (qs4[i] >> 4) : (qs4[i] & 0x0Fu);
                gemm_store_sb_col4(sb, n_local, k_local + i * 4u,
                                   float4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],
                                          kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]) * d);
            }
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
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

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_local = tid >> 2;
    const uint l = tid & 3u;
    const uint k_local = l * 8u;
    const uint gn = n0 + n_local;

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_a_tile_float(A, p.M, p.K, m0, k0, a_f16, tid, sa);
        if (gn < p.N) {
            const uint ib = k0 >> 8;
            const uint ib_sub = (k0 & 255u) >> 5;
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
            gemm_store_sb_col4(sb, n_local, k_local + 0u, db * float4(m1) * sg1);
            gemm_store_sb_col4(sb, n_local, k_local + 4u, db * float4(m2) * sg2);
        } else {
            gemm_zero_sb_col8(sb, n_local, k_local);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute_float(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    gemm_epilogue(C, p.M, p.N, m0, n0, c_f16, tid, sgitg, smem, acc);
}
