#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// BF16 Sparse Attention Indexer (ticket #67).
//
// The indexer is a small BF16 Q/K projection that scores compressed KV blocks
// and selects the top-k blocks per query token. Sparse gather attention then
// runs the main attention only over the selected blocks. BF16 is carried as
// raw 16-bit words and converted explicitly (never punned as half).

inline ushort si_bf16_from_f32(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return ushort(bits >> 16); // inf / nan: preserve the high payload
    }
    const uint lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb; // round to nearest, ties to even
    return ushort(bits >> 16);
}

inline float si_f32_from_bf16(ushort b) {
    return as_type<float>(uint(b) << 16);
}

struct si_CvtParams {
    uint count;
};

kernel void si_cvt_f16_to_bf16(device const half* src [[buffer(0)]],
                              device ushort* dst [[buffer(1)]],
                              constant si_CvtParams& p [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) {
        return;
    }
    dst[tid] = si_bf16_from_f32(float(src[tid]));
}

kernel void si_cvt_f32_to_f16(device const float* src [[buffer(0)]],
                             device half* dst [[buffer(1)]],
                             constant si_CvtParams& p [[buffer(2)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) {
        return;
    }
    dst[tid] = half(src[tid]);
}

struct si_MatmulParams {
    uint M;
    uint N;
    uint K;
};

// C[M, N] (F32) = A[M, K] (BF16) * W[N, K]^T, W row-major [N, K] (BF16).
// W is the GGUF linear layout ([out, in] rows of contiguous inputs), so this is
// a plain transposed-weight matmul rather than bf16_matmul's [K, N] operand.
// One simdgroup (32 lanes) cooperates on each output element (m, n) with
// coalesced reads along K so decode shapes (M=1, N=128/512) saturate the GPU.
kernel void si_matmul_bf16_nt(device const ushort* a [[buffer(0)]],
                             device const ushort* w [[buffer(1)]],
                             device float* c [[buffer(2)]],
                             constant si_MatmulParams& p [[buffer(3)]],
                             uint3 tgid [[threadgroup_position_in_grid]],
                             uint3 tid_in_tg [[thread_position_in_threadgroup]],
                             uint3 tg_size [[threads_per_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const ulong idx = ulong(tgid.x) * tg_size.y + sg;
    const ulong total = ulong(p.M) * p.N;
    if (idx >= total) {
        return;
    }
    const uint m = uint(idx / p.N);
    const uint n = uint(idx % p.N);
    const ulong a_row = ulong(m) * p.K;
    const ulong w_row = ulong(n) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc += si_f32_from_bf16(a[a_row + k]) * si_f32_from_bf16(w[w_row + k]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        c[idx] = sum;
    }
}

struct si_ScoreParams {
    uint n_q_tokens;
    uint kv_len;
    uint n_blocks;
    uint compress_ratio;
    uint n_heads;
    uint d_head;
    uint q_start_pos;
    float scale;
};

// Tiled 64x64x16 FP32 simdgroup_matrix BF16 NT matmul for prefill (M > 8).
// C[M, N] (F32) = A[M, K] (BF16) * W[N, K]^T, W row-major [N, K] (BF16).
// Grid: (ceil_div(N, 64), ceil_div(M, 64), 1), TG: (32, 8, 1) = 256 threads.
kernel void si_matmul_bf16_nt_prefill(device const ushort* a [[buffer(0)]],
                                      device const ushort* w [[buffer(1)]],
                                      device float* c [[buffer(2)]],
                                      constant si_MatmulParams& p [[buffer(3)]],
                                      uint3 tgid [[threadgroup_position_in_grid]],
                                      uint3 tid_in_tg [[thread_position_in_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint tid = sg * 32u + lane;
    const uint sg_m = sg >> 1;   // 0..3
    const uint sg_n = sg & 1u;   // 0..1
    const uint m0 = tgid.y * 64u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    threadgroup float sa[64u * 20u];
    threadgroup float sb[64u * 20u];

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.K; k0 += 16u) {
        for (uint e = 0u; e < 4u; ++e) {
            const uint elem = tid + e * 256u;
            const uint r = elem >> 4;
            const uint col = elem & 15u;
            const uint m = m0 + r;
            const uint n = n0 + r;
            const uint k = k0 + col;
            sa[r * 20u + col] = (m < p.M && k < p.K)
                                    ? si_f32_from_bf16(a[ulong(m) * p.K + k])
                                    : 0.0f;
            sb[r * 20u + col] = (n < p.N && k < p.K)
                                    ? si_f32_from_bf16(w[ulong(n) * p.K + k])
                                    : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 af[2];
            simdgroup_float8x8 bf[4];
            simdgroup_load(af[0], &sa[(sg_m * 16u + 0u) * 20u + kk], 20u, ulong2(0u, 0u), false);
            simdgroup_load(af[1], &sa[(sg_m * 16u + 8u) * 20u + kk], 20u, ulong2(0u, 0u), false);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(bf[j], &sb[(sg_n * 32u + j * 8u) * 20u + kk], 20u, ulong2(0u, 0u), true);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m0 + 64u <= p.M && n0 + 64u <= p.N) {
        for (uint i = 0u; i < 2u; ++i) {
            const uint gm = m0 + sg_m * 16u + i * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                const uint gn = n0 + sg_n * 32u + j * 8u;
                simdgroup_store(acc[i][j], &c[ulong(gm) * p.N + gn], p.N);
            }
        }
    } else {
        threadgroup float* stage = &sa[sg * 64u];
        for (uint i = 0u; i < 2u; ++i) {
            const uint gm = m0 + sg_m * 16u + i * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                const uint gn = n0 + sg_n * 32u + j * 8u;
                simdgroup_store(acc[i][j], stage, 8u);
                for (uint e = 0u; e < 2u; ++e) {
                    const uint idx = lane + e * 32u;
                    const uint r = idx >> 3;
                    const uint col = idx & 7u;
                    if (gm + r < p.M && gn + col < p.N) {
                        c[ulong(gm + r) * p.N + (gn + col)] = stage[idx];
                    }
                }
            }
        }
    }
}

// scores[m, b] = (1 / np) * sum_{h,d} q[m,h,d] * sum_{pos in block} k[pos,d],
// where the block is [b*r, min((b+1)*r, kv_len, q_pos+1)) and np is its length.
// Small/decode path (n_q_tokens <= 8): 1 simdgroup per block, zero TG barriers.
// Grid: (ceil_div(n_blocks, 4), ceil_div(n_q_tokens, 8), 1), TG: (32, 4, 1).
kernel void si_scores_small(device const float* q [[buffer(0)]],
                            device const half* k_cache [[buffer(1)]],
                            device float* scores [[buffer(2)]],
                            constant si_ScoreParams& p [[buffer(3)]],
                            uint3 tgid [[threadgroup_position_in_grid]],
                            uint3 tid_in_tg [[thread_position_in_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint b = tgid.x * 4u + sg;
    if (b >= p.n_blocks) {
        return;
    }
    const uint m0 = tgid.y * 8u;
    const uint m_end = min(m0 + 8u, p.n_q_tokens);
    if (m0 >= m_end) {
        return;
    }
    const uint block_start = b * p.compress_ratio;
    const uint q_pos_min = p.q_start_pos + m0;
    const uint q_pos_max = p.q_start_pos + (m_end - 1u);

    if (block_start > q_pos_max) {
        if (lane == 0u) {
            for (uint m = m0; m < m_end; ++m) {
                scores[ulong(m) * p.n_blocks + b] = -INFINITY;
            }
        }
        return;
    }

    const uint full_block_end = min((b + 1u) * p.compress_ratio, p.kv_len);
    const bool all_full = (full_block_end <= q_pos_min + 1u);

    if (all_full && p.d_head <= 128u) {
        float ksum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint n_chunks = (p.d_head + 31u) >> 5;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.d_head) {
                float s = 0.0f;
                for (uint pos = block_start; pos < full_block_end; ++pos) {
                    s += float(k_cache[ulong(pos) * p.d_head + d]);
                }
                ksum[c] = s;
            }
        }
        const float inv_np_scale = p.scale / float(full_block_end - block_start);
        for (uint m = m0; m < m_end; ++m) {
            float local = 0.0f;
            const ulong q_row = ulong(m) * p.n_heads * p.d_head;
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint d = c * 32u + lane;
                if (d < p.d_head) {
                    float qsum = 0.0f;
                    for (uint h = 0u; h < p.n_heads; ++h) {
                        qsum += q[q_row + ulong(h) * p.d_head + d];
                    }
                    local += qsum * ksum[c];
                }
            }
            const float sum = simd_sum(local);
            if (lane == 0u) {
                scores[ulong(m) * p.n_blocks + b] = sum * inv_np_scale;
            }
        }
        return;
    }

    for (uint m = m0; m < m_end; ++m) {
        const uint q_pos = p.q_start_pos + m;
        if (block_start > q_pos) {
            if (lane == 0u) {
                scores[ulong(m) * p.n_blocks + b] = -INFINITY;
            }
            continue;
        }
        const uint block_end = min(full_block_end, q_pos + 1u);
        const uint np = block_end - block_start;
        float local = 0.0f;
        const ulong q_row = ulong(m) * p.n_heads * p.d_head;
        for (uint d = lane; d < p.d_head; d += 32u) {
            float ks = 0.0f;
            for (uint pos = block_start; pos < block_end; ++pos) {
                ks += float(k_cache[ulong(pos) * p.d_head + d]);
            }
            float qs = 0.0f;
            for (uint h = 0u; h < p.n_heads; ++h) {
                qs += q[q_row + ulong(h) * p.d_head + d];
            }
            local += qs * ks;
        }
        const float sum = simd_sum(local);
        if (lane == 0u) {
            scores[ulong(m) * p.n_blocks + b] = sum * p.scale / float(np);
        }
    }
}

// Prefill path (n_q_tokens > 8): Tiled 64x64x16 FP32 simdgroup_matrix (#371).
// Pre-reduces q_sum[m, d] = sum_h q[m, h, d] and k_sum[b, d] = sum_pos k[pos, d]
// ONCE per tile into threadgroup memory, then multiplies with exact FP32 MMA.
// Grid: (ceil_div(n_blocks, 64), ceil_div(n_q_tokens, 64), 1), TG: (32, 8, 1).
kernel void si_scores(device const float* q [[buffer(0)]],
                      device const half* k_cache [[buffer(1)]],
                      device float* scores [[buffer(2)]],
                      constant si_ScoreParams& p [[buffer(3)]],
                      uint3 tgid [[threadgroup_position_in_grid]],
                      uint3 tid_in_tg [[thread_position_in_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint tid = sg * 32u + lane;
    const uint b0 = tgid.x * 64u;
    const uint m0 = tgid.y * 64u;
    if (b0 >= p.n_blocks || m0 >= p.n_q_tokens) {
        return;
    }
    const uint b_end = min(b0 + 64u, p.n_blocks);
    const uint m_end = min(m0 + 64u, p.n_q_tokens);
    const uint q_pos_min = p.q_start_pos + m0;
    const uint q_pos_max = p.q_start_pos + (m_end - 1u);

    // Entire tile is causally after this query tile.
    if (b0 * p.compress_ratio > q_pos_max) {
        const uint nb = b_end - b0;
        const uint nm = m_end - m0;
        const uint total = nb * nm;
        for (uint idx = tid; idx < total; idx += 256u) {
            const uint lm = idx / nb;
            const uint lb = idx % nb;
            scores[ulong(m0 + lm) * p.n_blocks + (b0 + lb)] = -INFINITY;
        }
        return;
    }

    const uint last_block_end = b_end * p.compress_ratio;
    const bool is_full_causal_tile =
        (last_block_end <= q_pos_min + 1u) && (last_block_end <= p.kv_len);

    // Compute the entire 64x64 tile via FP32 simdgroup_matrix using full block sums.
    // For the rare diagonal/tail tile (last tile only), mask future blocks to
    // -INFINITY and recompute only the ~64 partial-block entries below.
    threadgroup float sa[64u * 20u];
    threadgroup float sb[64u * 20u];
    const uint sg_m = sg >> 1;  // 0..3
    const uint sg_b = sg & 1u;  // 0..1

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const float inv_np_scale = p.scale / float(p.compress_ratio);
    for (uint d0 = 0u; d0 < p.d_head; d0 += 16u) {
        for (uint e = 0u; e < 4u; ++e) {
            const uint elem = tid + e * 256u;
            const uint r = elem >> 4;
            const uint col = elem & 15u;
            const uint d = d0 + col;

            const uint m = m0 + r;
            float qsum = 0.0f;
            if (m < m_end && d < p.d_head) {
                const ulong q_row = ulong(m) * p.n_heads * p.d_head + d;
                for (uint h = 0u; h < p.n_heads; ++h) {
                    qsum += q[q_row + ulong(h) * p.d_head];
                }
            }
            sa[r * 20u + col] = qsum;

            const uint b = b0 + r;
            float ksum = 0.0f;
            if (b < b_end && d < p.d_head) {
                const uint pos0 = b * p.compress_ratio;
                const uint pos1 = min(pos0 + p.compress_ratio, p.kv_len);
                for (uint pos = pos0; pos < pos1; ++pos) {
                    ksum += float(k_cache[ulong(pos) * p.d_head + d]);
                }
                ksum *= inv_np_scale;
            }
            sb[r * 20u + col] = ksum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 af[2];
            simdgroup_float8x8 bf[4];
            simdgroup_load(af[0], &sa[(sg_m * 16u + 0u) * 20u + kk], 20u, ulong2(0u, 0u), false);
            simdgroup_load(af[1], &sa[(sg_m * 16u + 8u) * 20u + kk], 20u, ulong2(0u, 0u), false);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(bf[j], &sb[(sg_b * 32u + j * 8u) * 20u + kk], 20u, ulong2(0u, 0u), true);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_full_causal_tile && m0 + 64u <= p.n_q_tokens && b0 + 64u <= p.n_blocks) {
        for (uint i = 0u; i < 2u; ++i) {
            const uint gm = m0 + sg_m * 16u + i * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                const uint gb = b0 + sg_b * 32u + j * 8u;
                simdgroup_store(acc[i][j], &scores[ulong(gm) * p.n_blocks + gb], p.n_blocks);
            }
        }
        return;
    }

    threadgroup float* stage = &sa[sg * 64u];
    for (uint i = 0u; i < 2u; ++i) {
        const uint gm = m0 + sg_m * 16u + i * 8u;
        for (uint j = 0u; j < 4u; ++j) {
            const uint gb = b0 + sg_b * 32u + j * 8u;
            simdgroup_store(acc[i][j], stage, 8u);
            for (uint e = 0u; e < 2u; ++e) {
                const uint idx = lane + e * 32u;
                const uint r = idx >> 3;
                const uint col = idx & 7u;
                const uint m = gm + r;
                const uint b = gb + col;
                if (m < m_end && b < b_end) {
                    if (is_full_causal_tile) {
                        scores[ulong(m) * p.n_blocks + b] = stage[idx];
                    } else {
                        const uint q_pos = p.q_start_pos + m;
                        const uint block_start = b * p.compress_ratio;
                        const uint full_end = block_start + p.compress_ratio;
                        if (block_start > q_pos) {
                            scores[ulong(m) * p.n_blocks + b] = -INFINITY;
                        } else if (full_end <= q_pos + 1u && full_end <= p.kv_len) {
                            scores[ulong(m) * p.n_blocks + b] = stage[idx];
                        }
                    }
                }
            }
        }
    }

    if (is_full_causal_tile) {
        return;
    }

    // Recompute only the partial boundary blocks (at most 1 per query for causal,
    // plus the final incomplete kv_len tail block if any).
    for (uint m = m0 + sg; m < m_end; m += 8u) {
        const uint q_pos = p.q_start_pos + m;
        const ulong q_row = ulong(m) * p.n_heads * p.d_head;

        // Causal partial block: b = q_pos / compress_ratio.
        const uint b_diag = q_pos / p.compress_ratio;
        const uint b_tail = (p.kv_len - 1u) / p.compress_ratio;
        const uint candidates[2] = {b_diag, b_tail};
        const uint n_cand = (b_tail != b_diag) ? 2u : 1u;
        for (uint ci = 0u; ci < n_cand; ++ci) {
            const uint b = candidates[ci];
            if (b < b0 || b >= b_end) {
                continue;
            }
            const uint block_start = b * p.compress_ratio;
            if (block_start > q_pos) {
                continue;
            }
            const uint full_end = block_start + p.compress_ratio;
            if (full_end <= q_pos + 1u && full_end <= p.kv_len) {
                continue;
            }
            const uint block_end = min(min(full_end, p.kv_len), q_pos + 1u);
            const uint np = block_end - block_start;
            float local = 0.0f;
            for (uint d = lane; d < p.d_head; d += 32u) {
                float ks = 0.0f;
                for (uint pos = block_start; pos < block_end; ++pos) {
                    ks += float(k_cache[ulong(pos) * p.d_head + d]);
                }
                float qs = 0.0f;
                for (uint h = 0u; h < p.n_heads; ++h) {
                    qs += q[q_row + ulong(h) * p.d_head + d];
                }
                local += qs * ks;
            }
            const float sum = simd_sum(local);
            if (lane == 0u) {
                scores[ulong(m) * p.n_blocks + b] = sum * p.scale / float(np);
            }
        }
    }
}

struct si_TopKParams {
    uint n_q_tokens;
    uint n_blocks;
    uint top_k;
    uint k_eff;
};

// Monotonic float ordering with a deterministic tie-break: larger score wins,
// and on equal scores the smaller position wins (larger key).
inline ulong si_order_key(float s, uint pos) {
    const uint bits = as_type<uint>(s);
    const uint ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (ulong(ordered) << 32) | ulong(0xFFFFFFFFu - pos);
}

// Exact per-query top-k by 8-pass radix select over the 64-bit order keys.
// One threadgroup of 256 threads per query. Writes block indices into
// selection[m, 0..k_eff) (order within a query is unspecified).
kernel void si_topk(device const float* scores [[buffer(0)]],
                    device uint* selection [[buffer(1)]],
                    constant si_TopKParams& p [[buffer(2)]],
                    uint m [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup ulong tg_prefix;
    threadgroup uint tg_remaining;
    threadgroup atomic_uint tg_slot;

    const ulong row = ulong(m) * p.n_blocks;
    if (tid == 0u) {
        tg_prefix = 0ul;
        tg_remaining = p.k_eff;
        atomic_store_explicit(&tg_slot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.k_eff >= p.n_blocks) {
        for (uint i = tid; i < p.n_blocks; i += 256u) {
            selection[ulong(m) * p.top_k + i] = i;
        }
        return;
    }

    for (uint pass = 0u; pass < 8u; ++pass) {
        const uint shift = 56u - 8u * pass;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong prefix = tg_prefix;
        for (uint i = tid; i < p.n_blocks; i += 256u) {
            const ulong key = si_order_key(scores[row + i], i);
            const bool matches = (shift == 56u) || ((key >> (shift + 8u)) == prefix);
            if (matches) {
                const uint digit = uint((key >> shift) & 0xFFu);
                atomic_fetch_add_explicit(&hist[digit], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint remaining = tg_remaining;
            uint chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (c >= remaining) {
                    chosen = uint(bin);
                    break;
                }
                remaining -= c;
            }
            tg_prefix = (prefix << 8) | ulong(chosen);
            tg_remaining = remaining;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong threshold = tg_prefix;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        if (si_order_key(scores[row + i], i) >= threshold) {
            const uint slot = atomic_fetch_add_explicit(&tg_slot, 1u, memory_order_relaxed);
            selection[ulong(m) * p.top_k + slot] = i;
        }
    }
}

struct si_GatherParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint d_head;
    uint page_tokens;
    uint q_start_pos;
    uint n_q_tokens;
    uint kv_len;
    uint sel_count;
    uint compress_ratio;
    uint top_k;
    float attn_scale;
    uint n_splits;
};

struct si_GatherCombineParams {
    uint n_q_heads;
    uint d_head;
    uint n_splits;
};

// Sparse gather attention: the F16 paged-attention online-softmax loop, but the
// KV positions come from selection[q, 0..sel_count) (compressed block ids)
// instead of the whole causal range. Causal masking is still per position, so a
// partially-filled block never attends to the future.
kernel void si_gather_attention(
    device const half* q_in [[buffer(0)]],
    device const half* k_pages [[buffer(1)]],
    device const half* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selection [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant si_GatherParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = tgid.x * tg_size.y + sg;
    if (q_idx >= p.n_q_tokens) {
        return;
    }

    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint q_pos = p.q_start_pos + q_idx;
    const uint n_blocks = p.d_head >> 5;

    float q_reg[16];
    float o_reg[16];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    for (uint b = 0; b < n_blocks; ++b) {
        q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
        o_reg[b] = 0.0f;
    }

    const ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * p.d_head;
    const ulong head_stride = ulong(p.page_tokens) * p.d_head;
    const ulong tok_stride = p.d_head;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    const ulong sel_row = ulong(q_idx) * p.top_k;
    for (uint s = 0; s < p.sel_count; ++s) {
        const uint block = selection[sel_row + s];
        const uint pos_begin = block * p.compress_ratio;
        const uint pos_end = min(pos_begin + p.compress_ratio, min(p.kv_len, q_pos + 1u));
        for (uint pos = pos_begin; pos < pos_end; ++pos) {
            const uint lp = pos / p.page_tokens;
            const uint tok_in_page = pos % p.page_tokens;
            const uint phys = page_table[lp];
            const ulong tok_base = ulong(phys) * page_stride + ulong(kvh) * head_stride +
                                   ulong(tok_in_page) * tok_stride + lane;
            float partial = 0.0f;
            for (uint b = 0; b < n_blocks; ++b) {
                partial += q_reg[b] * float(k_pages[tok_base + (b << 5)]);
            }
            const float score = simd_sum(partial) * p.attn_scale;
            const float m_new = max(m_prev, score);
            const float alpha = exp(m_prev - m_new);
            const float prob = exp(score - m_new);
            l_prev = l_prev * alpha + prob;
            m_prev = m_new;

            for (uint b = 0; b < n_blocks; ++b) {
                o_reg[b] = o_reg[b] * alpha + prob * float(v_pages[tok_base + (b << 5)]);
            }
        }
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

// Sparse gather attention over Q8_0 KV pages with inline dequantization.
// Each 32-element block is stored as 34 bytes: half scale `d` followed by
// 32 signed int8 quants (identical layout to fa_paged_q8_0).
// When p.n_splits > 1, partitions [0, p.sel_count) across tgid.z and writes
// online-softmax partials (o, m, l) for si_gather_combine.
kernel void si_gather_attention_q8_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selection [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant si_GatherParams& p [[buffer(6)]],
    device float* partials [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = tgid.x * tg_size.y + sg;
    if (q_idx >= p.n_q_tokens) {
        return;
    }

    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint q_pos = p.q_start_pos + q_idx;
    const uint n_blocks = p.d_head >> 5;

    float q_reg[16];
    float o_reg[16];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    for (uint b = 0; b < n_blocks; ++b) {
        q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
        o_reg[b] = 0.0f;
    }

    uint s_begin = 0u;
    uint s_end = p.sel_count;
    const uint split = tgid.z;
    if (p.n_splits > 1u) {
        const uint per = (p.sel_count + p.n_splits - 1u) / p.n_splits;
        s_begin = min(p.sel_count, split * per);
        s_end = min(p.sel_count, s_begin + per);
    }

    const ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34;
    const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34;
    const ulong tok_stride = ulong(n_blocks) * 34;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    const ulong sel_row = ulong(q_idx) * p.top_k;
    for (uint s = s_begin; s < s_end; ++s) {
        const uint block = selection[sel_row + s];
        const uint pos_begin = block * p.compress_ratio;
        const uint pos_end = min(pos_begin + p.compress_ratio, min(p.kv_len, q_pos + 1u));
        for (uint pos = pos_begin; pos < pos_end; ++pos) {
            const uint lp = pos / p.page_tokens;
            const uint tok_in_page = pos % p.page_tokens;
            const uint phys = page_table[lp];
            const ulong tok_base = ulong(phys) * page_stride + ulong(kvh) * head_stride +
                                   ulong(tok_in_page) * tok_stride;
            float partial = 0.0f;
            for (uint b = 0; b < n_blocks; ++b) {
                const ulong blk = tok_base + ulong(b) * 34;
                const float kd = float(*(device const half*)(k_pages + blk));
                const float kq = float(*(device const char*)(k_pages + blk + 2 + lane));
                partial += q_reg[b] * (kd * kq);
            }
            const float score = simd_sum(partial) * p.attn_scale;
            const float m_new = max(m_prev, score);
            const float alpha = exp(m_prev - m_new);
            const float prob = exp(score - m_new);
            l_prev = l_prev * alpha + prob;
            m_prev = m_new;

            for (uint b = 0; b < n_blocks; ++b) {
                const ulong blk = tok_base + ulong(b) * 34;
                const float vd = float(*(device const half*)(v_pages + blk));
                const float vq = float(*(device const char*)(v_pages + blk + 2 + lane));
                o_reg[b] = o_reg[b] * alpha + prob * (vd * vq);
            }
        }
    }

    if (p.n_splits > 1u) {
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2u);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0u) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1u] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

// GQA-grouped Q8_0 sparse gather attention (#371).
// One threadgroup of `gqa` simdgroups (32 * gqa threads) handles one (q_idx, kvh)
// group: all `gqa` query heads share the same selection row and K/V vectors.
// Cooperatively dequantizes up to 16 KV positions per barrier into shared memory,
// then runs flash-style tile-level online softmax with exp2.
// Grid: (n_q_tokens, n_kv_heads, 1), TG: (32, gqa, 1).
// Preconditions: n_splits == 1, 2 <= gqa <= 8, d_head <= 256, compress_ratio <= 16.
kernel void si_gather_attention_q8_0_gqa(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selection [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant si_GatherParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = tgid.x;
    const uint kvh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    if (q_idx >= p.n_q_tokens || sg >= gqa) {
        return;
    }

    const uint qh = kvh * gqa + sg;
    const uint q_pos = p.q_start_pos + q_idx;
    const uint n_blocks = p.d_head >> 5;
    const float scale_log2e = p.attn_scale * 1.4426950408889634f;

    threadgroup half k_sh[16u * 256u];
    threadgroup half v_sh[16u * 256u];
    threadgroup uint tg_phys[16u];
    threadgroup uint tg_tip[16u];
    threadgroup uint tg_ntok;

    float q_reg[8];
    float o_reg[8];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    for (uint b = 0u; b < n_blocks; ++b) {
        q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
        o_reg[b] = 0.0f;
    }

    const ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34u;
    const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34u;
    const ulong tok_stride = ulong(n_blocks) * 34u;
    const ulong sel_row = ulong(q_idx) * p.top_k;

    const uint blk_step = min(4u, 16u / p.compress_ratio);
    const uint kv_limit = min(p.kv_len, q_pos + 1u);

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (uint s0 = 0u; s0 < p.sel_count; s0 += blk_step) {
        if (sg == 0u && lane == 0u) {
            uint ntok = 0u;
            const uint s_end = min(s0 + blk_step, p.sel_count);
            for (uint s = s0; s < s_end; ++s) {
                const uint block = selection[sel_row + s];
                const uint pos_begin = block * p.compress_ratio;
                const uint pos_end = min(pos_begin + p.compress_ratio, kv_limit);
                for (uint pos = pos_begin; pos < pos_end; ++pos) {
                    tg_phys[ntok] = page_table[pos / p.page_tokens];
                    tg_tip[ntok] = pos % p.page_tokens;
                    ++ntok;
                }
            }
            tg_ntok = ntok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ntok = tg_ntok;
        if (ntok > 0u) {
            for (uint t = sg; t < ntok; t += gqa) {
                const ulong tok_base = ulong(tg_phys[t]) * page_stride +
                                       ulong(kvh) * head_stride +
                                       ulong(tg_tip[t]) * tok_stride;
                const uint sh_tok = t * p.d_head;
                for (uint b = 0u; b < n_blocks; ++b) {
                    const ulong blk = tok_base + ulong(b) * 34u;
                    const float kd = float(*(device const half*)(k_pages + blk));
                    const float kq = float(*(device const char*)(k_pages + blk + 2u + lane));
                    const float vd = float(*(device const half*)(v_pages + blk));
                    const float vq = float(*(device const char*)(v_pages + blk + 2u + lane));
                    const uint dst = sh_tok + (b << 5) + lane;
                    k_sh[dst] = half(kd * kq);
                    v_sh[dst] = half(vd * vq);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc[16];
            float m_tile = m_prev;
            for (uint t = 0u; t < ntok; ++t) {
                const uint sh_tok = t * p.d_head;
                float partial = 0.0f;
                for (uint b = 0u; b < n_blocks; ++b) {
                    partial += q_reg[b] * float(k_sh[sh_tok + (b << 5) + lane]);
                }
                const float s = simd_sum(partial) * scale_log2e;
                sc[t] = s;
                m_tile = max(m_tile, s);
            }

            const float alpha = (m_prev > -INFINITY) ? exp2(m_prev - m_tile) : 0.0f;
            float l_tile = l_prev * alpha;
            for (uint b = 0u; b < n_blocks; ++b) {
                o_reg[b] *= alpha;
            }
            for (uint t = 0u; t < ntok; ++t) {
                const float prob = exp2(sc[t] - m_tile);
                l_tile += prob;
                const uint sh_tok = t * p.d_head;
                for (uint b = 0u; b < n_blocks; ++b) {
                    o_reg[b] += prob * float(v_sh[sh_tok + (b << 5) + lane]);
                }
            }
            m_prev = m_tile;
            l_prev = l_tile;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

// Hardware MMA Flash-Gather for Qwen4-35B-A3B geometry (gqa == 8, d_head == 256,
// compress_ratio <= 8, n_splits == 1).
// One threadgroup of 8 simdgroups (256 threads) handles one (q_idx, kvh) group
// (8 query heads x 256 dims). Simdgroup `sg` owns Q8_0 block `b = sg` (32 dims)
// and keeps Q[8x32] and O[8x32] in registers across the entire selection loop.
// Processes up to 8 KV tokens per tile with zero simd_sum() and 2 TG barriers.
// Grid: (n_q_tokens, n_kv_heads, 1), TG: (32, 8, 1).
kernel void si_gather_attention_q8_0_gqa8_d256_mma(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selection [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant si_GatherParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;  // 0..7: owns d_slice [sg*32, sg*32+32)
    const uint q_idx = tgid.x;
    const uint kvh = tgid.y;
    if (q_idx >= p.n_q_tokens) {
        return;
    }

    const uint q_pos = p.q_start_pos + q_idx;
    const float scale_log2e = p.attn_scale * 1.4426950408889634f;
    const uint qh_base = kvh * 8u;

    // Shared memory: 10.25 KB total (high occupancy on Apple M1).
    threadgroup half tg_k[8u * 8u * 32u];    // 4 KB: 8 tokens x 32 dims per SG
    threadgroup half tg_v[8u * 8u * 32u];    // 4 KB: 8 tokens x 32 dims per SG
    threadgroup float tg_s[8u * 8u * 8u];    // 2 KB: 8x8 partial scores per SG
    threadgroup half tg_p[8u * 8u];          // 128 B: softmax probabilities [8, 8]
    threadgroup float tg_alpha[8u];          // 32 B: online-softmax rescale per head
    threadgroup uint tg_phys[8u];
    threadgroup uint tg_tip[8u];
    threadgroup uint tg_ntok;

    threadgroup half* my_k = &tg_k[sg * 256u];
    threadgroup half* my_v = &tg_v[sg * 256u];
    threadgroup float* my_s = &tg_s[sg * 64u];

    // Load Q[8, 32] slice for this simdgroup into my_k temporarily, then into registers.
    for (uint h = 0u; h < 8u; ++h) {
        const ulong q_row = (ulong(q_idx) * p.n_q_heads + (qh_base + h)) * 256u + sg * 32u;
        my_k[h * 32u + lane] = q_in[q_row + lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q_frag[4];
    simdgroup_float8x8 o_frag[4];
    for (uint c = 0u; c < 4u; ++c) {
        simdgroup_load(q_frag[c], &my_k[c * 8u], 32u, ulong2(0u, 0u), false);
        o_frag[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Per-head running softmax state (only lane 0..7 of each SG holds its own head's state).
    float m_state = -INFINITY;
    float l_state = 0.0f;

    const ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * 8u * 34u;
    const ulong head_stride = ulong(p.page_tokens) * 8u * 34u;
    const ulong tok_stride = 8u * 34u;
    const ulong sel_row = ulong(q_idx) * p.top_k;
    const uint blk_step = min(2u, 8u / p.compress_ratio);
    const uint kv_limit = min(p.kv_len, q_pos + 1u);
    const uint b_off = sg * 34u;

    for (uint s0 = 0u; s0 < p.sel_count; s0 += blk_step) {
        if (sg == 0u && lane == 0u) {
            uint ntok = 0u;
            const uint s_end = min(s0 + blk_step, p.sel_count);
            for (uint s = s0; s < s_end; ++s) {
                const uint block = selection[sel_row + s];
                const uint pos_begin = block * p.compress_ratio;
                const uint pos_end = min(pos_begin + p.compress_ratio, kv_limit);
                for (uint pos = pos_begin; pos < pos_end; ++pos) {
                    tg_phys[ntok] = page_table[pos / p.page_tokens];
                    tg_tip[ntok] = pos % p.page_tokens;
                    ++ntok;
                }
            }
            tg_ntok = ntok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ntok = tg_ntok;
        if (ntok > 0u) {
            // Each simdgroup independently dequantizes its own single Q8_0 block for K and V.
            for (uint t = 0u; t < ntok; ++t) {
                const ulong blk = ulong(tg_phys[t]) * page_stride +
                                  ulong(kvh) * head_stride +
                                  ulong(tg_tip[t]) * tok_stride + b_off;
                const float kd = float(*(device const half*)(k_pages + blk));
                const float kq = float(*(device const char*)(k_pages + blk + 2u + lane));
                const float vd = float(*(device const half*)(v_pages + blk));
                const float vq = float(*(device const char*)(v_pages + blk + 2u + lane));
                my_k[t * 32u + lane] = half(kd * kq);
                my_v[t * 32u + lane] = half(vd * vq);
            }
            for (uint t = ntok; t < 8u; ++t) {
                my_k[t * 32u + lane] = 0.0h;
                my_v[t * 32u + lane] = 0.0h;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Compute partial S[8, 8] = Q[8, 32] * K[8, 32]^T via hardware MMA.
            simdgroup_float8x8 s_part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, &my_k[c * 8u], 32u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(s_part, q_frag[c], kf, s_part);
            }
            simdgroup_store(s_part, my_s, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Simdgroup `sg` reduces row `sg` across all 8 partial score matrices (no simd_sum!).
            if (lane < 8u) {
                float sc = 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    sc += tg_s[j * 64u + sg * 8u + lane];
                }
                const bool valid = (lane < ntok);
                sc = valid ? (sc * scale_log2e) : -INFINITY;

                // Row max across lanes 0..7 via simd_shuffle_xor (3 steps).
                float m_tile = sc;
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
                m_tile = max(m_tile, simd_shuffle_xor(m_tile, 1u));
                m_tile = max(m_state, m_tile);

                const float alpha = (m_state > -INFINITY) ? exp2(m_state - m_tile) : 0.0f;
                const float prob = valid ? exp2(sc - m_tile) : 0.0f;

                float l_add = prob;
                l_add += simd_shuffle_xor(l_add, 4u);
                l_add += simd_shuffle_xor(l_add, 2u);
                l_add += simd_shuffle_xor(l_add, 1u);

                m_state = m_tile;
                l_state = l_state * alpha + l_add;
                tg_p[sg * 8u + lane] = half(prob);
                if (lane == 0u) {
                    tg_alpha[sg] = alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 pf;
            simdgroup_load(pf, tg_p, 8u, ulong2(0u, 0u), false);
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_store(o_frag[c], my_s, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = 0u; e < 2u; ++e) {
                    const uint idx = lane + e * 32u;
                    my_s[idx] *= tg_alpha[idx >> 3];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_frag[c], my_s, 8u, ulong2(0u, 0u), false);
                simdgroup_half8x8 vf;
                simdgroup_load(vf, &my_v[c * 8u], 32u, ulong2(0u, 0u), false);
                simdgroup_multiply_accumulate(o_frag[c], pf, vf, o_frag[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Broadcast each head's inv_l from simdgroup `h` lane 0 via tg_alpha.
    if (lane == 0u) {
        tg_alpha[sg] = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < 4u; ++c) {
        simdgroup_store(o_frag[c], my_s, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0u; e < 2u; ++e) {
            const uint idx = lane + e * 32u;
            const uint h = idx >> 3;
            const uint col = idx & 7u;
            const ulong out_idx = (ulong(q_idx) * p.n_q_heads + (qh_base + h)) * 256u +
                                  sg * 32u + c * 8u + col;
            out[out_idx] = half(my_s[idx] * tg_alpha[h]);
        }
    }
}

// Opt-in 4-bit (Q4_0) sparse gather attention (#346). Shares si_gather_combine
// for split-K across M = 1..8.
kernel void si_gather_attention_q4_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device const uint* selection [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant si_GatherParams& p [[buffer(6)]],
    device float* partials [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = tgid.x * tg_size.y + sg;
    if (q_idx >= p.n_q_tokens) {
        return;
    }

    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint q_pos = p.q_start_pos + q_idx;
    const uint n_blocks = p.d_head >> 5;

    float q_reg[16];
    float o_reg[16];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    for (uint b = 0; b < n_blocks; ++b) {
        q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
        o_reg[b] = 0.0f;
    }

    uint s_begin = 0u;
    uint s_end = p.sel_count;
    const uint split = tgid.z;
    if (p.n_splits > 1u) {
        const uint per = (p.sel_count + p.n_splits - 1u) / p.n_splits;
        s_begin = min(p.sel_count, split * per);
        s_end = min(p.sel_count, s_begin + per);
    }

    const ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 18u;
    const ulong head_stride = ulong(p.page_tokens) * n_blocks * 18u;
    const ulong tok_stride = ulong(n_blocks) * 18u;

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    const ulong sel_row = ulong(q_idx) * p.top_k;
    for (uint s = s_begin; s < s_end; ++s) {
        const uint block = selection[sel_row + s];
        const uint pos_begin = block * p.compress_ratio;
        const uint pos_end = min(pos_begin + p.compress_ratio, min(p.kv_len, q_pos + 1u));
        for (uint pos = pos_begin; pos < pos_end; ++pos) {
            const uint lp = pos / p.page_tokens;
            const uint tok_in_page = pos % p.page_tokens;
            const uint phys = page_table[lp];
            const ulong tok_base = ulong(phys) * page_stride + ulong(kvh) * head_stride +
                                   ulong(tok_in_page) * tok_stride;
            float partial = 0.0f;
            for (uint b = 0; b < n_blocks; ++b) {
                device const uchar* blk = k_pages + tok_base + ulong(b) * 18u;
                const float kd = float(*(device const half*)(blk));
                const uchar qb = blk[2u + (lane & 15u)];
                const int kq = int((lane < 16u) ? (qb & 0x0Fu) : (qb >> 4)) - 8;
                partial += q_reg[b] * (kd * float(kq));
            }
            const float score = simd_sum(partial) * p.attn_scale;
            const float m_new = max(m_prev, score);
            const float alpha = exp(m_prev - m_new);
            const float prob = exp(score - m_new);
            l_prev = l_prev * alpha + prob;
            m_prev = m_new;

            for (uint b = 0; b < n_blocks; ++b) {
                device const uchar* blk = v_pages + tok_base + ulong(b) * 18u;
                const float vd = float(*(device const half*)(blk));
                const uchar qb = blk[2u + (lane & 15u)];
                const int vq = int((lane < 16u) ? (qb & 0x0Fu) : (qb >> 4)) - 8;
                o_reg[b] = o_reg[b] * alpha + prob * (vd * float(vq));
            }
        }
    }

    if (p.n_splits > 1u) {
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2u);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0u) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1u] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

// Split-K combine for si_gather_attention_q8_0 (M = 1..8). One threadgroup per
// (query head, query token), one thread per head-dim element.
kernel void si_gather_combine(
    device const float* partials [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant si_GatherCombineParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
    const uint qh = tgid.x;
    const uint q_idx = tgid.y;
    const uint d = tid.x;
    if (d >= p.d_head) {
        return;
    }
    const ulong q_split_base = ulong(q_idx) * p.n_splits * p.n_q_heads;
    const ulong out_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    float m = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        m = max(m, partials[(q_split_base + ulong(s) * p.n_q_heads + qh) * (p.d_head + 2u) + p.d_head]);
    }
    if (m == -INFINITY) {
        out[out_base + d] = half(0.0f);
        return;
    }
    float l = 0.0f;
    float o = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        const ulong base = (q_split_base + ulong(s) * p.n_q_heads + qh) * (p.d_head + 2u);
        const float w = exp(partials[base + p.d_head] - m);
        l += partials[base + p.d_head + 1u] * w;
        o += partials[base + d] * w;
    }
    out[out_base + d] = half(o / max(l, 1e-30f));
}
