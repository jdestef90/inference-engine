#include <metal_stdlib>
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

// scores[m, b] = (1 / np) * sum_{h,d} q[m,h,d] * sum_{pos in block} k[pos,d],
// where the block is [b*r, min((b+1)*r, kv_len, q_pos+1)) and np is its length.
// The K side is a single shared head of width d_head (MQA): every query head
// reads the same K vector, while Q has n_heads * d_head values. Blocks starting
// after the query are masked to -INFINITY. One threadgroup per (block, query).
kernel void si_scores(device const float* q [[buffer(0)]],
                      device const half* k_cache [[buffer(1)]],
                      device float* scores [[buffer(2)]],
                      constant si_ScoreParams& p [[buffer(3)]],
                      uint3 tgid [[threadgroup_position_in_grid]],
                      uint3 tid_in_tg [[thread_position_in_threadgroup]],
                      uint3 tg_size_v [[threads_per_threadgroup]]) {
    const uint tid = tid_in_tg.x;
    const uint tg_size = tg_size_v.x;
    const uint b = tgid.x;
    const uint m = tgid.y;
    const uint q_pos = p.q_start_pos + m;
    const uint block_start = b * p.compress_ratio;
    if (block_start > q_pos) {
        if (tid == 0u) {
            scores[ulong(m) * p.n_blocks + b] = -INFINITY;
        }
        return;
    }
    const uint block_end = min((b + 1u) * p.compress_ratio, min(p.kv_len, q_pos + 1u));
    const uint np = block_end - block_start;
    const uint qd = p.n_heads * p.d_head;

    float local = 0.0f;
    for (uint i = tid; i < qd; i += tg_size) {
        const uint h = i / p.d_head;
        const uint d = i - h * p.d_head;
        const float qv = q[(ulong(m) * p.n_heads + h) * p.d_head + d];
        float ksum = 0.0f;
        for (uint pos = block_start; pos < block_end; ++pos) {
            ksum += float(k_cache[ulong(pos) * p.d_head + d]);
        }
        local += qv * ksum;
    }

    threadgroup float red[128];
    red[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        scores[ulong(m) * p.n_blocks + b] = red[0] * p.scale / float(np);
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
