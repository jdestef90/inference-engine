// qwen4exp per-layer n-gram embedding (PLE): n-gram hashing, table gather,
// gated query/value projection, per-stream RMS norms, and the dilated
// depthwise causal conv1d.

struct PleRowParams {
    uint n_tokens;
    uint n_heads;
    uint ngram_size;
    uint heads_per_ngram;
    uint eos_token_id;
    uint table_rows;
};

struct PleGatherParams {
    uint n_tokens;
    uint n_heads;
    uint embd_per_head;
};

struct PleNormParams {
    uint n_tokens;
    uint n_embd;
    uint n_streams;
    float eps;
};

struct PleMatvecParams {
    uint n_tokens;
    uint n_in;
    uint n_out;
    uint weight_type; // 0 = F32, 1 = F16, 2 = BF16
};

struct PleConvParams {
    uint n_tokens;
    uint hc_dim;
    uint conv_kernel;
    uint dilation;
    uint history;
    uint weight_type; // 0 = F32, 1 = F16
};

struct PleAddParams {
    uint count;
};

inline float ple_load_weight(device const void* w, uint idx, uint type) {
    if (type == 0u) {
        return (reinterpret_cast<device const float*>(w))[idx];
    }
    if (type == 1u) {
        return float((reinterpret_cast<device const half*>(w))[idx]);
    }
    const uint bits = uint((reinterpret_cast<device const ushort*>(w))[idx]) << 16;
    return as_type<float>(bits);
}

// One thread per (head, token). Head h covers n-gram order 2 + h / P; the
// window is cut to EOS at (or before) the sequence start. The mixed hash is
// unsigned 64-bit wrapping arithmetic and the row is clamped to the table.
kernel void ple_rows(device const uint* tokens [[buffer(0)]],
                     device const ulong* multipliers [[buffer(1)]],
                     device const ulong* head_offsets [[buffer(2)]],
                     device const ulong* head_vocab [[buffer(3)]],
                     device uint* rows [[buffer(4)]],
                     constant PleRowParams& p [[buffer(5)]],
                     uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_heads * p.n_tokens;
    if (gid >= total) {
        return;
    }
    const uint h = gid / p.n_tokens;
    const uint t = gid % p.n_tokens;
    const uint order = 2u + h / p.heads_per_ngram;

    ulong mixed = 0;
    bool cut = false;
    for (uint j = 0; j < order; ++j) {
        uint tok = p.eos_token_id;
        if (j == 0u) {
            tok = tokens[t];
        } else if (!cut) {
            const int pos = int(t) - int(j);
            if (pos < 0) {
                cut = true;
            } else {
                const uint v = tokens[uint(pos)];
                if (v == p.eos_token_id) {
                    cut = true;
                } else {
                    tok = v;
                }
            }
            if (cut) {
                tok = p.eos_token_id;
            }
        }
        mixed ^= ulong(tok) * multipliers[j];
    }

    const ulong row = mixed % head_vocab[h] + head_offsets[h];
    rows[gid] = (p.table_rows == 0u) ? 0u : uint(min(row, ulong(p.table_rows - 1u)));
}

kernel void ple_gather_f32(device const float* table [[buffer(0)]],
                           device const uint* rows [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant PleGatherParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_heads * p.embd_per_head;
    if (gid >= total) {
        return;
    }
    const uint e = gid % p.embd_per_head;
    const uint ht = gid / p.embd_per_head;
    const uint h = ht % p.n_heads;
    const uint t = ht / p.n_heads;
    const uint row = rows[h * p.n_tokens + t];
    out[(h * p.embd_per_head + e) * p.n_tokens + t] = table[size_t(row) * p.embd_per_head + e];
}

kernel void ple_gather_f16(device const half* table [[buffer(0)]],
                           device const uint* rows [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant PleGatherParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_heads * p.embd_per_head;
    if (gid >= total) {
        return;
    }
    const uint e = gid % p.embd_per_head;
    const uint ht = gid / p.embd_per_head;
    const uint h = ht % p.n_heads;
    const uint t = ht / p.n_heads;
    const uint row = rows[h * p.n_tokens + t];
    out[(h * p.embd_per_head + e) * p.n_tokens + t] =
        float(table[size_t(row) * p.embd_per_head + e]);
}

kernel void ple_gather_iq4_nl(device const block_iq4_nl* table [[buffer(0)]],
                              device const uint* rows [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant PleGatherParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_heads * p.embd_per_head;
    if (gid >= total) {
        return;
    }
    const uint e = gid % p.embd_per_head;
    const uint ht = gid / p.embd_per_head;
    const uint h = ht % p.n_heads;
    const uint t = ht / p.n_heads;
    const uint row = rows[h * p.n_tokens + t];
    const uint nb = p.embd_per_head / QK8_0;
    device const block_iq4_nl* b = table + size_t(row) * nb + (e / QK8_0);
    const uint l = e % QK8_0;
    const uint q = (l < 16u) ? (b->qs[l] & 0x0Fu) : (b->qs[l - 16u] >> 4);
    out[(h * p.embd_per_head + e) * p.n_tokens + t] =
        float(b->d) * float(kvalues_iq4nl[q]);
}

inline float4 ple_load_weight4(device const void* w, size_t base, uint type) {
    if (type == 0u) {
        return *reinterpret_cast<device const float4*>(
            reinterpret_cast<device const float*>(w) + base);
    }
    if (type == 1u) {
        return float4(*reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(w) + base));
    }
    const ushort4 raw = *reinterpret_cast<device const ushort4*>(
        reinterpret_cast<device const ushort*>(w) + base);
    return float4(as_type<float>(uint(raw.x) << 16),
                  as_type<float>(uint(raw.y) << 16),
                  as_type<float>(uint(raw.z) << 16),
                  as_type<float>(uint(raw.w) << 16));
}

// y[o, t] = sum_i w[o, i] * x[i, t]; 1 simdgroup (32 lanes) per row, 4 rows
// per 128-thread TG. Grid: (ceil_div(n_out, 4), n_tokens, 1), TG: (128, 1, 1).
// Vectorized 4-wide loads with fp contraction off so M=1 matches
// ple_matvec_small_m (M=2..8) bit-for-bit with zero threadgroup barriers.
kernel void ple_matvec(device const void* w [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant PleMatvecParams& p [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]],
                       uint tiisg [[thread_index_in_simdgroup]],
                       uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint o = tgid.x * 4u + sgitg;
    const uint t = tgid.y;
    if (o >= p.n_out || t >= p.n_tokens) return;
    const size_t wbase = size_t(o) * p.n_in;

    float acc = 0.0f;
    if ((p.n_in & 3u) == 0u) {
        const uint n_in4 = p.n_in >> 2;
        for (uint i4 = tiisg; i4 < n_in4; i4 += 32u) {
            const uint i = i4 << 2;
            const float4 wv = ple_load_weight4(w, wbase + i, p.weight_type);
            const float x0 = x[size_t(i + 0u) * p.n_tokens + t];
            const float x1 = x[size_t(i + 1u) * p.n_tokens + t];
            const float x2 = x[size_t(i + 2u) * p.n_tokens + t];
            const float x3 = x[size_t(i + 3u) * p.n_tokens + t];
            acc += (wv.x * x0 + wv.y * x1) + (wv.z * x2 + wv.w * x3);
        }
    } else {
        for (uint i = tiisg; i < p.n_in; i += 32u) {
            acc += ple_load_weight(w, uint(wbase + i), p.weight_type) * x[size_t(i) * p.n_tokens + t];
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        y[size_t(o) * p.n_tokens + t] = acc;
    }
}

// Small-M (2..8) exact matvec: 1 simdgroup (32 lanes) per row, 4 rows per
// 128-thread TG. When n_in % 128 == 0, stages 128 input channels x M tokens
// into 4 KiB threadgroup memory cooperatively (eliminating uncoalesced strided
// device reads of x across M), then evaluates each row with the exact same
// per-lane accumulation & simd_sum reduction order as M=1 `ple_matvec`.
// Grid: (ceil_div(n_out, 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void ple_matvec_small_m(device const void* w [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant PleMatvecParams& p [[buffer(3)]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tiisg [[thread_index_in_simdgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint o = tgid * 4u + sgitg;
    const uint M = min(p.n_tokens, 8u);
    const bool row_ok = (o < p.n_out);
    const size_t wbase = size_t(o) * p.n_in;

    float4 a_lo = 0.0f;
    float4 a_hi = 0.0f;
    if ((p.n_in & 127u) == 0u) {
        threadgroup float sX[8][128];
        for (uint k0 = 0u; k0 < p.n_in; k0 += 128u) {
            device const float* xc = x + size_t(k0 + tid) * p.n_tokens;
            sX[0][tid] = xc[0];
            if (M > 1u) sX[1][tid] = xc[1];
            if (M > 2u) sX[2][tid] = xc[2];
            if (M > 3u) sX[3][tid] = xc[3];
            if (M > 4u) sX[4][tid] = xc[4];
            if (M > 5u) sX[5][tid] = xc[5];
            if (M > 6u) sX[6][tid] = xc[6];
            if (M > 7u) sX[7][tid] = xc[7];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_ok) {
                const uint lane4 = tiisg << 2;
                const float4 wv = ple_load_weight4(w, wbase + k0 + lane4, p.weight_type);
#define PLE_SM_TILE(T, ACC, COMP) \
                if (M > (T)) { \
                    const float x0 = sX[T][lane4 + 0u]; \
                    const float x1 = sX[T][lane4 + 1u]; \
                    const float x2 = sX[T][lane4 + 2u]; \
                    const float x3 = sX[T][lane4 + 3u]; \
                    (ACC).COMP += (wv.x * x0 + wv.y * x1) + (wv.z * x2 + wv.w * x3); \
                }
                PLE_SM_TILE(0u, a_lo, x);
                PLE_SM_TILE(1u, a_lo, y);
                PLE_SM_TILE(2u, a_lo, z);
                PLE_SM_TILE(3u, a_lo, w);
                PLE_SM_TILE(4u, a_hi, x);
                PLE_SM_TILE(5u, a_hi, y);
                PLE_SM_TILE(6u, a_hi, z);
                PLE_SM_TILE(7u, a_hi, w);
#undef PLE_SM_TILE
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (row_ok && (p.n_in & 3u) == 0u) {
        const uint n_in4 = p.n_in >> 2;
        for (uint i4 = tiisg; i4 < n_in4; i4 += 32u) {
            const uint i = i4 << 2;
            const float4 wv = ple_load_weight4(w, wbase + i, p.weight_type);
            device const float* x0p = x + size_t(i + 0u) * p.n_tokens;
            device const float* x1p = x + size_t(i + 1u) * p.n_tokens;
            device const float* x2p = x + size_t(i + 2u) * p.n_tokens;
            device const float* x3p = x + size_t(i + 3u) * p.n_tokens;
#define PLE_SM_ACC(T, ACC, COMP) \
            if (M > (T)) { \
                (ACC).COMP += (wv.x * x0p[T] + wv.y * x1p[T]) + (wv.z * x2p[T] + wv.w * x3p[T]); \
            }
            PLE_SM_ACC(0u, a_lo, x);
            PLE_SM_ACC(1u, a_lo, y);
            PLE_SM_ACC(2u, a_lo, z);
            PLE_SM_ACC(3u, a_lo, w);
            PLE_SM_ACC(4u, a_hi, x);
            PLE_SM_ACC(5u, a_hi, y);
            PLE_SM_ACC(6u, a_hi, z);
            PLE_SM_ACC(7u, a_hi, w);
#undef PLE_SM_ACC
        }
    } else if (row_ok) {
        for (uint i = tiisg; i < p.n_in; i += 32u) {
            const float wv = ple_load_weight(w, uint(wbase + i), p.weight_type);
            device const float* xi = x + size_t(i) * p.n_tokens;
            if (M > 0u) a_lo.x += wv * xi[0];
            if (M > 1u) a_lo.y += wv * xi[1];
            if (M > 2u) a_lo.z += wv * xi[2];
            if (M > 3u) a_lo.w += wv * xi[3];
            if (M > 4u) a_hi.x += wv * xi[4];
            if (M > 5u) a_hi.y += wv * xi[5];
            if (M > 6u) a_hi.z += wv * xi[6];
            if (M > 7u) a_hi.w += wv * xi[7];
        }
    }
    if (!row_ok) return;
    a_lo = simd_sum(a_lo);
    if (M > 4u) {
        a_hi = simd_sum(a_hi);
    }
    if (tiisg == 0u) {
        device float* yp = y + size_t(o) * p.n_tokens;
        yp[0] = a_lo.x;
        if (M > 1u) yp[1] = a_lo.y;
        if (M > 2u) yp[2] = a_lo.z;
        if (M > 3u) yp[3] = a_lo.w;
        if (M > 4u) {
            yp[4] = a_hi.x;
            if (M > 5u) yp[5] = a_hi.y;
            if (M > 6u) yp[6] = a_hi.z;
            if (M > 7u) yp[7] = a_hi.w;
        }
    }
}

// Tiled GEMM for M (n_tokens) > 1:
//   y[n_out, n_tokens] = w[n_out, n_in] * x[n_in, n_tokens]
// Tile: 64x64x32 with FP32 simdgroup_float8x8 accumulation and padded staging.
// Threadgroup: 256 threads = 8 simdgroups laid out 4x2 (each owns 16x32).
#define PLE_GEMM_BM 64u
#define PLE_GEMM_BN 64u
#define PLE_GEMM_BK 32u
#define PLE_GEMM_SW_STRIDE 36u
#define PLE_GEMM_SX_STRIDE 68u

inline void ple_load_w8(device const void* w,
                        size_t base,
                        uint k_valid,
                        uint type,
                        thread float* dst) {
    if (k_valid >= 8u && ((base & 3u) == 0u)) {
        if (type == 0u) {
            device const float4* src =
                reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(w) + base);
            const float4 v0 = src[0];
            const float4 v1 = src[1];
            dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
            dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
            return;
        }
        if (type == 1u) {
            device const half4* src =
                reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(w) + base);
            const float4 v0 = float4(src[0]);
            const float4 v1 = float4(src[1]);
            dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
            dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
            return;
        }
        device const ushort4* src =
            reinterpret_cast<device const ushort4*>(reinterpret_cast<device const ushort*>(w) + base);
        const uint4 b0 = uint4(src[0]) << 16;
        const uint4 b1 = uint4(src[1]) << 16;
        const float4 v0 = as_type<float4>(b0);
        const float4 v1 = as_type<float4>(b1);
        dst[0] = v0.x; dst[1] = v0.y; dst[2] = v0.z; dst[3] = v0.w;
        dst[4] = v1.x; dst[5] = v1.y; dst[6] = v1.z; dst[7] = v1.w;
        return;
    }
    for (uint j = 0u; j < 8u; ++j) {
        dst[j] = (j < k_valid) ? ple_load_weight(w, uint(base + j), type) : 0.0f;
    }
}

kernel void ple_gemm(device const void* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant PleMatvecParams& p [[buffer(3)]],
                     uint2 tgid [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint tiisg [[thread_index_in_simdgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint o0 = tgid.x * PLE_GEMM_BM;
    const uint t0 = tgid.y * PLE_GEMM_BN;

    threadgroup float sW[PLE_GEMM_BM * PLE_GEMM_SW_STRIDE];
    threadgroup float sX[PLE_GEMM_BK * PLE_GEMM_SX_STRIDE];

    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint w_row = tid >> 2;
    const uint w_col = (tid & 3u) * 8u;
    const uint x_row = tid >> 3;
    const uint x_col = (tid & 7u) * 8u;

    const uint go = o0 + w_row;
    const bool w_row_ok = go < p.n_out;
    const uint gt_base = t0 + x_col;

    for (uint k0 = 0u; k0 < p.n_in; k0 += PLE_GEMM_BK) {
        // Stage W[64, 32]
        threadgroup float* sw_dst = sW + w_row * PLE_GEMM_SW_STRIDE + w_col;
        const uint w_k = k0 + w_col;
        if (w_row_ok && w_k < p.n_in) {
            const uint k_valid = p.n_in - w_k;
            float tmp[8];
            ple_load_w8(w, size_t(go) * p.n_in + w_k, k_valid, p.weight_type, tmp);
            for (uint j = 0u; j < 8u; ++j) {
                sw_dst[j] = tmp[j];
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                sw_dst[j] = 0.0f;
            }
        }

        // Stage X[32, 64]
        threadgroup float* sx_dst = sX + x_row * PLE_GEMM_SX_STRIDE + x_col;
        const uint x_k = k0 + x_row;
        if (x_k < p.n_in && gt_base < p.n_tokens) {
            const size_t x_base = size_t(x_k) * p.n_tokens + gt_base;
            if (gt_base + 8u <= p.n_tokens && ((x_base & 3u) == 0u)) {
                device const float4* src = reinterpret_cast<device const float4*>(x + x_base);
                const float4 v0 = src[0];
                const float4 v1 = src[1];
                sx_dst[0] = v0.x; sx_dst[1] = v0.y; sx_dst[2] = v0.z; sx_dst[3] = v0.w;
                sx_dst[4] = v1.x; sx_dst[5] = v1.y; sx_dst[6] = v1.z; sx_dst[7] = v1.w;
            } else {
                const uint t_valid = p.n_tokens - gt_base;
                for (uint j = 0u; j < 8u; ++j) {
                    sx_dst[j] = (j < t_valid) ? x[x_base + j] : 0.0f;
                }
            }
        } else {
            for (uint j = 0u; j < 8u; ++j) {
                sx_dst[j] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < PLE_GEMM_BK; kk += 8u) {
            simdgroup_float8x8 ma[2];
            simdgroup_float8x8 mb[4];
            for (uint mi = 0u; mi < 2u; ++mi) {
                simdgroup_load(ma[mi], sW + (sg_m + mi * 8u) * PLE_GEMM_SW_STRIDE + kk,
                               PLE_GEMM_SW_STRIDE);
            }
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_load(mb[ni], sX + kk * PLE_GEMM_SX_STRIDE + (sg_n + ni * 8u),
                               PLE_GEMM_SX_STRIDE);
            }
            for (uint mi = 0u; mi < 2u; ++mi) {
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sW as per-simdgroup 8x8 epilogue staging for boundary tiles.
    threadgroup float* epi = sW + sgitg * 64u;
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint tile_o = o0 + sg_m + mi * 8u;
        if (tile_o >= p.n_out) {
            continue;
        }
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint tile_t = t0 + sg_n + ni * 8u;
            if (tile_t >= p.n_tokens) {
                continue;
            }
            if (tile_o + 8u <= p.n_out && tile_t + 8u <= p.n_tokens) {
                simdgroup_store(acc[mi][ni], y + size_t(tile_o) * p.n_tokens + tile_t,
                                p.n_tokens);
            } else {
                simdgroup_store(acc[mi][ni], epi, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tiisg; idx < 64u; idx += 32u) {
                    const uint r = idx >> 3;
                    const uint c = idx & 7u;
                    if (tile_o + r < p.n_out && tile_t + c < p.n_tokens) {
                        y[size_t(tile_o + r) * p.n_tokens + (tile_t + c)] = epi[idx];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Per-stream RMSNorm(key) * norm_key and RMSNorm(x) * norm_query, then the
// signed-sqrt gate. One threadgroup per (stream, token).
kernel void ple_gate(device const float* key [[buffer(0)]],
                     device const float* hidden [[buffer(1)]],
                     device const float* norm_key [[buffer(2)]],
                     device const float* norm_query [[buffer(3)]],
                     device float* gate [[buffer(4)]],
                     constant PleNormParams& p [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint tiisg [[thread_index_in_simdgroup]],
                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint s = tg % p.n_streams;
    const uint t = tg / p.n_streams;
    const uint base = s * p.n_embd;

    threadgroup float s_sq_key[8];
    threadgroup float s_sq_q[8];
    threadgroup float s_dot[8];
    threadgroup float s_scale[2];

    float ss_key = 0.0f;
    float ss_q = 0.0f;
    float dot = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        const float k = key[size_t(base + i) * p.n_tokens + t];
        const float q = hidden[size_t(base + i) * p.n_tokens + t];
        ss_key += k * k;
        ss_q += q * q;
        dot += k * q;
    }
    ss_key = simd_sum(ss_key);
    ss_q = simd_sum(ss_q);
    dot = simd_sum(dot);
    if (tiisg == 0u) {
        s_sq_key[sgitg] = ss_key;
        s_sq_q[sgitg] = ss_q;
        s_dot[sgitg] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tk = 0.0f;
        float tq = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tk += s_sq_key[g];
            tq += s_sq_q[g];
        }
        const float dim = float(p.n_embd);
        s_scale[0] = rsqrt(tk / dim + p.eps);
        s_scale[1] = rsqrt(tq / dim + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_key = s_scale[0];
    const float inv_q = s_scale[1];
    float weighted_dot = 0.0f;
    for (uint i = tid; i < p.n_embd; i += 256u) {
        const float k =
            key[size_t(base + i) * p.n_tokens + t] * inv_key * norm_key[base + i];
        const float q =
            hidden[size_t(base + i) * p.n_tokens + t] * inv_q * norm_query[base + i];
        weighted_dot += k * q;
    }
    weighted_dot = simd_sum(weighted_dot);
    if (tiisg == 0u) {
        s_dot[sgitg] = weighted_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            total += s_dot[g];
        }
        const float sval = total / sqrt(float(p.n_embd));
        const float mag = sqrt(max(abs(sval), 1e-6f));
        const float sign = (sval < 0.0f) ? -1.0f : 1.0f;
        gate[s * p.n_tokens + t] = 1.0f / (1.0f + exp(-sign * mag));
    }
}

// gated[t, s, d] = value[d, t] * gate[s, t];
// conv_in[t, s, d] = RMSNorm(gated[t, s, :]) * norm_conv[s, d].
// Token-major, so the conv and the residual add consume the same layout as
// the Hyper-Connection stream buffer.
kernel void ple_gated_norm(device const float* value [[buffer(0)]],
                           device const float* gate [[buffer(1)]],
                           device const float* norm_conv [[buffer(2)]],
                           device float* gated [[buffer(3)]],
                           device float* conv_in [[buffer(4)]],
                           constant PleNormParams& p [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint s = tg % p.n_streams;
    const uint t = tg / p.n_streams;
    const uint base = s * p.n_embd;
    const float g = gate[s * p.n_tokens + t];

    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float gv = value[size_t(d) * p.n_tokens + t] * g;
        gated[size_t(t) * p.n_streams * p.n_embd + base + d] = gv;
        ss += gv * gv;
    }
    ss = simd_sum(ss);
    threadgroup float s_sg[8];
    if (tiisg == 0u) {
        s_sg[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float s_inv;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint gidx = 0u; gidx < 8u; ++gidx) {
            total += s_sg[gidx];
        }
        s_inv = rsqrt(total / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = s_inv;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const size_t idx = size_t(t) * p.n_streams * p.n_embd + base + d;
        conv_in[idx] = gated[idx] * inv * norm_conv[base + d];
    }
}

// Dilated depthwise causal conv1d + SiLU. Position t - back maps to `history`
// when it is before the chunk.
kernel void ple_conv1d(device const float* x [[buffer(0)]],
                       device const void* w [[buffer(1)]],
                       device const float* history [[buffer(2)]],
                       device float* y [[buffer(3)]],
                       constant PleConvParams& p [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    const uint total = p.hc_dim * p.n_tokens;
    if (gid >= total) {
        return;
    }
    const uint c = gid % p.hc_dim;
    const uint t = gid / p.hc_dim;

    float acc = 0.0f;
    for (uint k = 0u; k < p.conv_kernel; ++k) {
        const int back = int((p.conv_kernel - 1u - k) * p.dilation);
        const int pos = int(t) - back;
        float v = 0.0f;
        if (pos < 0) {
            const int hi = int(p.history) + pos;
            if (hi >= 0) {
                v = history[size_t(hi) * p.hc_dim + c];
            }
        } else {
            v = x[size_t(pos) * p.hc_dim + c];
        }
        acc += ple_load_weight(w, k * p.hc_dim + c, p.weight_type) * v;
    }
    y[size_t(t) * p.hc_dim + c] = acc / (1.0f + exp(-acc));
}

// Advances the conv history to the last `history` rows of the combined
// [old history, x] sequence. One threadgroup; rows are updated oldest-first
// so a row is never read after it has been overwritten.
kernel void ple_conv_state(device const float* x [[buffer(0)]],
                           device float* history [[buffer(1)]],
                           constant PleConvParams& p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    for (uint hi = 0u; hi < p.history; ++hi) {
        const uint cidx = p.n_tokens + hi; // index into [old history, x]
        for (uint c = tid; c < p.hc_dim; c += 256u) {
            if (cidx < p.history) {
                history[size_t(hi) * p.hc_dim + c] = history[size_t(cidx) * p.hc_dim + c];
            } else {
                history[size_t(hi) * p.hc_dim + c] =
                    x[size_t(cidx - p.history) * p.hc_dim + c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ple_residual_add(device float* x [[buffer(0)]],
                             device const float* gated [[buffer(1)]],
                             device const float* conv [[buffer(2)]],
                             constant PleAddParams& p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    x[gid] += gated[gid] + conv[gid];
}
