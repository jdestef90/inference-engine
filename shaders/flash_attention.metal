#include <metal_stdlib>
using namespace metal;

struct fa_Params {
    uint n_q_heads;
    uint n_kv_heads;
    uint d_head;
    uint page_tokens;
    uint window_size;
    uint q_start_pos;
    uint n_q_tokens;
    uint kv_len;
    uint page_stride_override; // 0 = derive; otherwise stride in kernel index units (bytes for Q8_0, elements for F16)
    float attn_scale;
    // Decode split-K: 1 = the single-pass kernel (unchanged). >1 partitions the
    // KV range across that many threadgroups in tgid.z, each writing an online
    // softmax partial to `partials`; fa_combine merges them.
    uint n_splits;
};

struct fa_CombineParams {
    uint n_q_heads;
    uint d_head;
    uint n_splits;
};

kernel void fa_append_kv_q8_0(
    device const half* k_in [[buffer(0)]],
    device const half* v_in [[buffer(1)]],
    device uchar* k_pages [[buffer(2)]],
    device uchar* v_pages [[buffer(3)]],
    device const uint* page_table [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]])
{
    const uint b = tgid.x;
    const uint kvh = tgid.y;
    const uint tok_idx = tgid.z;
    const uint lane = tid_in_tg.x;

    const uint n_blocks = p.d_head >> 5;
    const uint pos = p.q_start_pos + tok_idx;
    const uint logical_page = pos / p.page_tokens;
    const uint tok_in_page = pos % p.page_tokens;
    const uint phys_page = page_table[logical_page];

    const ulong in_offset =
        (ulong(tok_idx) * p.n_kv_heads + kvh) * p.d_head + (b << 5) + lane;

    ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34;
    if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
    const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34;
    const ulong tok_stride = ulong(n_blocks) * 34;
    const ulong blk_offset =
        ulong(phys_page) * page_stride + ulong(kvh) * head_stride +
        ulong(tok_in_page) * tok_stride + ulong(b) * 34;

    // Quantize K block
    {
        const float val = float(k_in[in_offset]);
        const float amax = simd_max(abs(val));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_int = clamp(int(rint(val * inv_d)), -127, 127);
        if (lane == 0) {
            *(device half*)(k_pages + blk_offset) = half(d);
        }
        *(device char*)(k_pages + blk_offset + 2 + lane) = char(q_int);
    }

    // Quantize V block
    {
        const float val = float(v_in[in_offset]);
        const float amax = simd_max(abs(val));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q_int = clamp(int(rint(val * inv_d)), -127, 127);
        if (lane == 0) {
            *(device half*)(v_pages + blk_offset) = half(d);
        }
        *(device char*)(v_pages + blk_offset + 2 + lane) = char(q_int);
    }
}

kernel void fa_append_kv_f16(
    device const half* k_in [[buffer(0)]],
    device const half* v_in [[buffer(1)]],
    device half* k_pages [[buffer(2)]],
    device half* v_pages [[buffer(3)]],
    device const uint* page_table [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]])
{
    const uint b = tgid.x;
    const uint kvh = tgid.y;
    const uint tok_idx = tgid.z;
    const uint lane = tid_in_tg.x;

    const uint pos = p.q_start_pos + tok_idx;
    const uint logical_page = pos / p.page_tokens;
    const uint tok_in_page = pos % p.page_tokens;
    const uint phys_page = page_table[logical_page];

    const ulong in_offset =
        (ulong(tok_idx) * p.n_kv_heads + kvh) * p.d_head + (b << 5) + lane;

    ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * p.d_head;
    if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
    const ulong head_stride = ulong(p.page_tokens) * p.d_head;
    const ulong tok_stride = p.d_head;
    const ulong out_offset =
        ulong(phys_page) * page_stride + ulong(kvh) * head_stride +
        ulong(tok_in_page) * tok_stride + (b << 5) + lane;

    k_pages[out_offset] = k_in[in_offset];
    v_pages[out_offset] = v_in[in_offset];
}

// Power-of-2 quantum split size (>= 32) so M=1 and M=2..8 partition [0, kv_len)
// at identical split boundaries (e.g. 32 for kv<=256, 64 for <=512, 128 for <=1024),
// keeping split-K softmax reduction bit-identical between base decode and verify.
inline uint fa_aligned_split_per(uint span, uint n_splits) {
    const uint raw = (span + n_splits - 1u) / n_splits;
    uint per = 32u;
    while (per < raw && per < (1u << 20)) {
        per <<= 1u;
    }
    return per;
}

kernel void fa_paged_q8_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    device float* partials [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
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

    uint k_begin = 0;
    if (p.window_size > 0 && q_pos + 1 > p.window_size) {
        k_begin = q_pos + 1 - p.window_size;
    }
    const uint k_end_full = min(p.kv_len, q_pos + 1);

    // Split-K: partition [k_begin, k_end) into p.n_splits contiguous ranges,
    // one per threadgroup in tgid.z. Each range accumulates the same online
    // softmax independently; fa_combine merges the partials afterwards. With
    // n_splits == 1 the range is the whole thing and this is the original
    // single-pass kernel.
    uint k_end = k_end_full;
    const uint split = tgid.z;
    if (p.n_splits > 1) {
        const uint span = k_end_full - k_begin;
        const uint per = (p.window_size == 0u)
                             ? fa_aligned_split_per(span, p.n_splits)
                             : ((span + p.n_splits - 1u) / p.n_splits);
        const uint lo = min(span, split * per);
        k_begin = k_begin + lo;
        k_end = k_begin + min(span - lo, per);
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    if (k_begin < k_end) {
        const uint p_begin = k_begin / p.page_tokens;
        const uint p_end = (k_end + p.page_tokens - 1) / p.page_tokens;

        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34;
    if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34;
        const ulong tok_stride = ulong(n_blocks) * 34;

        for (uint lp = p_begin; lp < p_end; ++lp) {
            const uint phys_page = page_table[lp];
            const ulong kv_head_base =
                ulong(phys_page) * page_stride + ulong(kvh) * head_stride;
            const uint t_start = (lp == p_begin) ? (k_begin % p.page_tokens) : 0;
            const uint t_stop =
                (lp + 1 == p_end) ? ((k_end - 1) % p.page_tokens + 1) : p.page_tokens;

            for (uint t = t_start; t < t_stop; ++t) {
                const ulong tok_base = kv_head_base + ulong(t) * tok_stride;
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
    }

    if (p.n_splits > 1) {
        // Write this split's online-softmax partial (o, m, l) for fa_combine.
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

kernel void fa_paged_f16(
    device const half* q_in [[buffer(0)]],
    device const half* k_pages [[buffer(1)]],
    device const half* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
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

    uint k_begin = 0;
    if (p.window_size > 0 && q_pos + 1 > p.window_size) {
        k_begin = q_pos + 1 - p.window_size;
    }
    const uint k_end = min(p.kv_len, q_pos + 1);

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    if (k_begin < k_end) {
        const uint p_begin = k_begin / p.page_tokens;
        const uint p_end = (k_end + p.page_tokens - 1) / p.page_tokens;

        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * p.d_head;
    if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * p.d_head;
        const ulong tok_stride = p.d_head;

        for (uint lp = p_begin; lp < p_end; ++lp) {
            const uint phys_page = page_table[lp];
            const ulong kv_head_base =
                ulong(phys_page) * page_stride + ulong(kvh) * head_stride;
            const uint t_start = (lp == p_begin) ? (k_begin % p.page_tokens) : 0;
            const uint t_stop =
                (lp + 1 == p_end) ? ((k_end - 1) % p.page_tokens + 1) : p.page_tokens;

            for (uint t = t_start; t < t_stop; ++t) {
                const ulong tok_base = kv_head_base + ulong(t) * tok_stride + lane;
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
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}


// ---------------------------------------------------------------------------
// Split-K combine for the scalar decode kernel (M == 1). One threadgroup per
// query head, one thread per head-dim element; merges the per-split online
// softmax partials written by fa_paged_q8_0 when p.n_splits > 1.
// ---------------------------------------------------------------------------
// Multi-token Q8_0 paged attention (#344): shares each KV Page load across
// M = 2..8 causal query positions in threadgroup memory and supports split-K
// (n_splits >= 1) with per-query partial indexing.
kernel void fa_paged_q8_0_multi_q(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    device float* partials [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    constexpr uint TILE_T = 8u;
    constexpr uint MAX_TOK_BYTES = 16u * 34u; // d_head <= 512 -> n_blocks <= 16
    threadgroup uchar tg_k[TILE_T * MAX_TOK_BYTES];
    threadgroup uchar tg_v[TILE_T * MAX_TOK_BYTES];

    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = sg;
    const bool q_active = (q_idx < p.n_q_tokens);
    const uint tid = sg * 32u + lane;
    const uint n_threads = tg_size.y * 32u;

    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint n_blocks = p.d_head >> 5;
    const uint tok_stride = n_blocks * 34u;

    float q_reg[16];
    float o_reg[16];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    if (q_active) {
        for (uint b = 0; b < n_blocks; ++b) {
            q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
            o_reg[b] = 0.0f;
        }
    }

    const uint q_pos = p.q_start_pos + q_idx;
    const uint q_k_begin =
        (p.window_size > 0 && q_pos + 1 > p.window_size) ? (q_pos + 1 - p.window_size) : 0u;
    const uint q_k_end = min(p.kv_len, q_pos + 1);

    // Union KV span across all queries in this threadgroup, partitioned by split-K.
    uint u_begin = (p.window_size > 0 && p.q_start_pos + 1 > p.window_size)
                       ? (p.q_start_pos + 1 - p.window_size)
                       : 0u;
    uint u_end = min(p.kv_len, p.q_start_pos + p.n_q_tokens);
    const uint split = tgid.z;
    if (p.n_splits > 1 && u_begin < u_end) {
        const uint span = u_end - u_begin;
        const uint per = (p.window_size == 0u)
                             ? fa_aligned_split_per(span, p.n_splits)
                             : ((span + p.n_splits - 1u) / p.n_splits);
        const uint lo = min(span, split * per);
        u_begin = u_begin + lo;
        u_end = u_begin + min(span - lo, per);
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    if (u_begin < u_end) {
        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34u;
        if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34u;

        for (uint tile_base = u_begin; tile_base < u_end; tile_base += TILE_T) {
            const uint tile_count = min(TILE_T, u_end - tile_base);
            const uint total_shorts = tile_count * (tok_stride >> 1);
            // Cooperatively load K and V tiles into threadgroup memory once.
            for (uint s = tid; s < total_shorts; s += n_threads) {
                const uint byte_off = s << 1;
                const uint ti = byte_off / tok_stride;
                const uint in_tok = byte_off - ti * tok_stride;
                const uint k_pos = tile_base + ti;
                const uint lp = k_pos / p.page_tokens;
                const uint tp = k_pos - lp * p.page_tokens;
                const uint phys_page = page_table[lp];
                const ulong src_off = ulong(phys_page) * page_stride +
                                      ulong(kvh) * head_stride +
                                      ulong(tp) * tok_stride + in_tok;
                *(threadgroup ushort*)(tg_k + byte_off) =
                    *(device const ushort*)(k_pages + src_off);
                *(threadgroup ushort*)(tg_v + byte_off) =
                    *(device const ushort*)(v_pages + src_off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q_active) {
                for (uint ti = 0; ti < tile_count; ++ti) {
                    const uint k_pos = tile_base + ti;
                    if (k_pos < q_k_begin || k_pos >= q_k_end) {
                        continue;
                    }
                    const uint tok_base = ti * tok_stride;
                    float partial = 0.0f;
                    for (uint b = 0; b < n_blocks; ++b) {
                        const uint blk = tok_base + b * 34u;
                        const float kd = float(*(threadgroup const half*)(tg_k + blk));
                        const float kq = float(*(threadgroup const char*)(tg_k + blk + 2u + lane));
                        partial += q_reg[b] * (kd * kq);
                    }
                    const float score = simd_sum(partial) * p.attn_scale;
                    const float m_new = max(m_prev, score);
                    const float alpha = exp(m_prev - m_new);
                    const float prob = exp(score - m_new);
                    l_prev = l_prev * alpha + prob;
                    m_prev = m_new;

                    for (uint b = 0; b < n_blocks; ++b) {
                        const uint blk = tok_base + b * 34u;
                        const float vd = float(*(threadgroup const half*)(tg_v + blk));
                        const float vq = float(*(threadgroup const char*)(tg_v + blk + 2u + lane));
                        o_reg[b] = o_reg[b] * alpha + prob * (vd * vq);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!q_active) {
        return;
    }

    if (p.n_splits > 1) {
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// Opt-in 4-bit (Q4_0) KV Page kernels (#346)
// Layout: 18 bytes per 32-element block (half d + 16 bytes of packed 4-bit
// unsigned values q = clamp(rint(x / d), -8, 7) + 8; lo nibble = lanes 0..15,
// hi nibble = lanes 16..31).
// ---------------------------------------------------------------------------

inline float fa_q4_0_dequant_lane(device const uchar* blk, uint lane) {
    const float d = float(*(device const half*)(blk));
    const uchar qb = blk[2u + (lane & 15u)];
    const int q = int((lane < 16u) ? (qb & 0x0Fu) : (qb >> 4)) - 8;
    return d * float(q);
}

inline float fa_q4_0_dequant_lane_tg(threadgroup const uchar* blk, uint lane) {
    const float d = float(*(threadgroup const half*)(blk));
    const uchar qb = blk[2u + (lane & 15u)];
    const int q = int((lane < 16u) ? (qb & 0x0Fu) : (qb >> 4)) - 8;
    return d * float(q);
}

kernel void fa_append_kv_q4_0(
    device const half* k_in [[buffer(0)]],
    device const half* v_in [[buffer(1)]],
    device uchar* k_pages [[buffer(2)]],
    device uchar* v_pages [[buffer(3)]],
    device const uint* page_table [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]])
{
    const uint b = tgid.x;
    const uint kvh = tgid.y;
    const uint tok_idx = tgid.z;
    const uint lane = tid_in_tg.x;

    const uint n_blocks = p.d_head >> 5;
    const uint pos = p.q_start_pos + tok_idx;
    const uint logical_page = pos / p.page_tokens;
    const uint tok_in_page = pos % p.page_tokens;
    const uint phys_page = page_table[logical_page];

    const ulong in_offset =
        (ulong(tok_idx) * p.n_kv_heads + kvh) * p.d_head + (b << 5) + lane;

    ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 18u;
    if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
    const ulong head_stride = ulong(p.page_tokens) * n_blocks * 18u;
    const ulong tok_stride = ulong(n_blocks) * 18u;
    const ulong blk_offset =
        ulong(phys_page) * page_stride + ulong(kvh) * head_stride +
        ulong(tok_in_page) * tok_stride + ulong(b) * 18u;

    // Quantize K block
    {
        const float val = float(k_in[in_offset]);
        const float amax = simd_max(abs(val));
        const float d = amax / 7.0f;
        const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        const uint q_u = uint(clamp(int(rint(val * inv_d)), -8, 7) + 8);
        const uint q_hi = simd_shuffle_down(q_u, 16u);
        if (lane == 0u) {
            *(device half*)(k_pages + blk_offset) = half(d);
        }
        if (lane < 16u) {
            k_pages[blk_offset + 2u + lane] = uchar((q_u & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        }
    }

    // Quantize V block
    {
        const float val = float(v_in[in_offset]);
        const float amax = simd_max(abs(val));
        const float d = amax / 7.0f;
        const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        const uint q_u = uint(clamp(int(rint(val * inv_d)), -8, 7) + 8);
        const uint q_hi = simd_shuffle_down(q_u, 16u);
        if (lane == 0u) {
            *(device half*)(v_pages + blk_offset) = half(d);
        }
        if (lane < 16u) {
            v_pages[blk_offset + 2u + lane] = uchar((q_u & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        }
    }
}

kernel void fa_paged_q4_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    device float* partials [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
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

    uint k_begin = 0;
    if (p.window_size > 0 && q_pos + 1 > p.window_size) {
        k_begin = q_pos + 1 - p.window_size;
    }
    const uint k_end_full = min(p.kv_len, q_pos + 1);

    uint k_end = k_end_full;
    const uint split = tgid.z;
    if (p.n_splits > 1) {
        const uint span = k_end_full - k_begin;
        const uint per = (p.window_size == 0u)
                             ? fa_aligned_split_per(span, p.n_splits)
                             : ((span + p.n_splits - 1u) / p.n_splits);
        const uint lo = min(span, split * per);
        k_begin = k_begin + lo;
        k_end = k_begin + min(span - lo, per);
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    if (k_begin < k_end) {
        const uint p_begin = k_begin / p.page_tokens;
        const uint p_end = (k_end + p.page_tokens - 1) / p.page_tokens;

        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 18u;
        if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * n_blocks * 18u;
        const ulong tok_stride = ulong(n_blocks) * 18u;

        for (uint lp = p_begin; lp < p_end; ++lp) {
            const uint phys_page = page_table[lp];
            const ulong kv_head_base =
                ulong(phys_page) * page_stride + ulong(kvh) * head_stride;
            const uint t_start = (lp == p_begin) ? (k_begin % p.page_tokens) : 0;
            const uint t_stop =
                (lp + 1 == p_end) ? ((k_end - 1) % p.page_tokens + 1) : p.page_tokens;

            for (uint t = t_start; t < t_stop; ++t) {
                const ulong tok_base = kv_head_base + ulong(t) * tok_stride;
                float partial = 0.0f;
                for (uint b = 0; b < n_blocks; ++b) {
                    partial += q_reg[b] * fa_q4_0_dequant_lane(k_pages + tok_base + ulong(b) * 18u, lane);
                }
                const float score = simd_sum(partial) * p.attn_scale;
                const float m_new = max(m_prev, score);
                const float alpha = exp(m_prev - m_new);
                const float prob = exp(score - m_new);
                l_prev = l_prev * alpha + prob;
                m_prev = m_new;

                for (uint b = 0; b < n_blocks; ++b) {
                    o_reg[b] = o_reg[b] * alpha +
                               prob * fa_q4_0_dequant_lane(v_pages + tok_base + ulong(b) * 18u, lane);
                }
            }
        }
    }

    if (p.n_splits > 1) {
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

kernel void fa_paged_q4_0_multi_q(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    device float* partials [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]])
{
    constexpr uint TILE_T = 8u;
    constexpr uint MAX_TOK_BYTES = 16u * 18u; // d_head <= 512 -> n_blocks <= 16
    threadgroup uchar tg_k[TILE_T * MAX_TOK_BYTES];
    threadgroup uchar tg_v[TILE_T * MAX_TOK_BYTES];

    const uint lane = tid_in_tg.x;
    const uint sg = tid_in_tg.y;
    const uint q_idx = sg;
    const bool q_active = (q_idx < p.n_q_tokens);
    const uint tid = sg * 32u + lane;
    const uint n_threads = tg_size.y * 32u;

    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint n_blocks = p.d_head >> 5;
    const uint tok_stride = n_blocks * 18u;

    float q_reg[16];
    float o_reg[16];
    const ulong q_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    if (q_active) {
        for (uint b = 0; b < n_blocks; ++b) {
            q_reg[b] = float(q_in[q_base + (b << 5) + lane]);
            o_reg[b] = 0.0f;
        }
    }

    const uint q_pos = p.q_start_pos + q_idx;
    const uint q_k_begin =
        (p.window_size > 0 && q_pos + 1 > p.window_size) ? (q_pos + 1 - p.window_size) : 0u;
    const uint q_k_end = min(p.kv_len, q_pos + 1);

    uint u_begin = (p.window_size > 0 && p.q_start_pos + 1 > p.window_size)
                       ? (p.q_start_pos + 1 - p.window_size)
                       : 0u;
    uint u_end = min(p.kv_len, p.q_start_pos + p.n_q_tokens);
    const uint split = tgid.z;
    if (p.n_splits > 1 && u_begin < u_end) {
        const uint span = u_end - u_begin;
        const uint per = (p.window_size == 0u)
                             ? fa_aligned_split_per(span, p.n_splits)
                             : ((span + p.n_splits - 1u) / p.n_splits);
        const uint lo = min(span, split * per);
        u_begin = u_begin + lo;
        u_end = u_begin + min(span - lo, per);
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    if (u_begin < u_end) {
        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 18u;
        if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * n_blocks * 18u;

        for (uint tile_base = u_begin; tile_base < u_end; tile_base += TILE_T) {
            const uint tile_count = min(TILE_T, u_end - tile_base);
            const uint total_shorts = tile_count * (tok_stride >> 1);
            for (uint s = tid; s < total_shorts; s += n_threads) {
                const uint byte_off = s << 1;
                const uint ti = byte_off / tok_stride;
                const uint in_tok = byte_off - ti * tok_stride;
                const uint k_pos = tile_base + ti;
                const uint lp = k_pos / p.page_tokens;
                const uint tp = k_pos - lp * p.page_tokens;
                const uint phys_page = page_table[lp];
                const ulong src_off = ulong(phys_page) * page_stride +
                                      ulong(kvh) * head_stride +
                                      ulong(tp) * tok_stride + in_tok;
                *(threadgroup ushort*)(tg_k + byte_off) =
                    *(device const ushort*)(k_pages + src_off);
                *(threadgroup ushort*)(tg_v + byte_off) =
                    *(device const ushort*)(v_pages + src_off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q_active) {
                for (uint ti = 0; ti < tile_count; ++ti) {
                    const uint k_pos = tile_base + ti;
                    if (k_pos < q_k_begin || k_pos >= q_k_end) {
                        continue;
                    }
                    const uint tok_base = ti * tok_stride;
                    float partial = 0.0f;
                    for (uint b = 0; b < n_blocks; ++b) {
                        partial += q_reg[b] * fa_q4_0_dequant_lane_tg(tg_k + tok_base + b * 18u, lane);
                    }
                    const float score = simd_sum(partial) * p.attn_scale;
                    const float m_new = max(m_prev, score);
                    const float alpha = exp(m_prev - m_new);
                    const float prob = exp(score - m_new);
                    l_prev = l_prev * alpha + prob;
                    m_prev = m_new;

                    for (uint b = 0; b < n_blocks; ++b) {
                        o_reg[b] = o_reg[b] * alpha +
                                   prob * fa_q4_0_dequant_lane_tg(tg_v + tok_base + b * 18u, lane);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!q_active) {
        return;
    }

    if (p.n_splits > 1) {
        device float* part =
            partials + ((ulong(q_idx) * p.n_splits + split) * p.n_q_heads + qh) * (p.d_head + 2);
        for (uint b = 0; b < n_blocks; ++b) {
            part[(b << 5) + lane] = o_reg[b];
        }
        if (lane == 0) {
            part[p.d_head] = m_prev;
            part[p.d_head + 1] = l_prev;
        }
        return;
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (uint b = 0; b < n_blocks; ++b) {
        out[q_base + (b << 5) + lane] = half(o_reg[b] * inv_l);
    }
}

kernel void fa_combine_q8_0(
    device const float* partials [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant fa_CombineParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    const uint qh = tgid.x;
    const uint q_idx = tgid.y;
    const uint d = tid.x;
    if (d >= p.d_head) {
        return;
    }
    const ulong q_split_base = ulong(q_idx) * p.n_splits * p.n_q_heads;
    const ulong out_base = (ulong(q_idx) * p.n_q_heads + qh) * p.d_head;
    float m = -INFINITY;
    for (uint s = 0; s < p.n_splits; ++s) {
        m = max(m, partials[(q_split_base + ulong(s) * p.n_q_heads + qh) * (p.d_head + 2) + p.d_head]);
    }
    if (m == -INFINITY) {
        out[out_base + d] = half(0.0f);
        return;
    }
    float l = 0.0f;
    float o = 0.0f;
    for (uint s = 0; s < p.n_splits; ++s) {
        const ulong base = (q_split_base + ulong(s) * p.n_q_heads + qh) * (p.d_head + 2);
        const float w = exp(partials[base + p.d_head] - m);
        l += partials[base + p.d_head + 1] * w;
        o += partials[base + d] * w;
    }
    out[out_base + d] = half(o / max(l, 1e-30f));
}

// ---------------------------------------------------------------------------
// Tiled Prefill FlashAttention (n_q_tokens > 1) using simdgroup_matrix
// Tile: B_r = 32 query rows, B_c = 32 KV tokens, B_d = 64 head-dim chunks.
// Threadgroup: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------

constant uint FA_BR = 32u;
constant uint FA_BC = 32u;
constant uint FA_BD = 64u;
constant uint FA_Q_STRIDE = 72u;
constant uint FA_K_STRIDE = 40u;
constant uint FA_V_STRIDE = 72u;
constant uint FA_P_STRIDE = 40u;

inline void fa_prefill_load_q_tile(
    device const half* q_in,
    uint q_row_base,
    uint qh,
    uint d0,
    constant fa_Params& p,
    uint tid,
    threadgroup half* tg_Q)
{
    const uint r = tid >> 3;          // 0..31
    const uint d_off = (tid & 7u) * 8u; // 0, 8, ..., 56
    const uint gr = q_row_base + r;
    const bool row_ok = (gr < p.n_q_tokens);
    const ulong q_row_ptr = (ulong(gr) * p.n_q_heads + qh) * p.d_head + d0 + d_off;
    threadgroup half* dst = tg_Q + r * FA_Q_STRIDE + d_off;
    for (uint i = 0; i < 8u; ++i) {
        const uint gd = d0 + d_off + i;
        dst[i] = (row_ok && gd < p.d_head) ? q_in[q_row_ptr + i] : half(0.0f);
    }
}

inline void fa_prefill_load_k_tile_f16(
    device const half* k_pages,
    threadgroup const ulong* tg_tok_base,
    uint k_base,
    uint tile_k_end,
    uint d0,
    uint d_head,
    uint tid,
    threadgroup half* tg_K)
{
    const uint c = tid >> 3;          // 0..31
    const uint d_off = (tid & 7u) * 8u; // 0, 8, ..., 56
    const bool tok_ok = (k_base + c < tile_k_end);
    const ulong tok_ptr = tok_ok ? (tg_tok_base[c] + d0 + d_off) : 0ul;
    for (uint i = 0; i < 8u; ++i) {
        const uint gd = d0 + d_off + i;
        const half val = (tok_ok && gd < d_head) ? k_pages[tok_ptr + i] : half(0.0f);
        tg_K[(d_off + i) * FA_K_STRIDE + c] = val;
    }
}

inline void fa_prefill_load_v_tile_f16(
    device const half* v_pages,
    threadgroup const ulong* tg_tok_base,
    uint k_base,
    uint tile_k_end,
    uint d0,
    uint d_head,
    uint tid,
    threadgroup half* tg_V)
{
    const uint c = tid >> 3;          // 0..31
    const uint d_off = (tid & 7u) * 8u; // 0, 8, ..., 56
    const bool tok_ok = (k_base + c < tile_k_end);
    const ulong tok_ptr = tok_ok ? (tg_tok_base[c] + d0 + d_off) : 0ul;
    threadgroup half* dst = tg_V + c * FA_V_STRIDE + d_off;
    for (uint i = 0; i < 8u; ++i) {
        const uint gd = d0 + d_off + i;
        dst[i] = (tok_ok && gd < d_head) ? v_pages[tok_ptr + i] : half(0.0f);
    }
}

inline void fa_prefill_qk_matmul(
    threadgroup const half* tg_Q,
    threadgroup const half* tg_K,
    uint sgitg,
    thread simdgroup_float8x8& acc0,
    thread simdgroup_float8x8& acc1)
{
    const uint sg_r = (sgitg >> 1) * 8u;  // 0, 8, 16, 24
    const uint sg_c = (sgitg & 1u) * 16u; // 0, 16
    for (uint kk = 0; kk < FA_BD; kk += 8u) {
        simdgroup_half8x8 mq, mk0, mk1;
        simdgroup_load(mq, tg_Q + sg_r * FA_Q_STRIDE + kk, FA_Q_STRIDE);
        simdgroup_load(mk0, tg_K + kk * FA_K_STRIDE + sg_c, FA_K_STRIDE);
        simdgroup_load(mk1, tg_K + kk * FA_K_STRIDE + sg_c + 8u, FA_K_STRIDE);
        simdgroup_multiply_accumulate(acc0, mq, mk0, acc0);
        simdgroup_multiply_accumulate(acc1, mq, mk1, acc1);
    }
}

inline void fa_prefill_online_softmax(
    threadgroup const float* tg_S,
    uint q_row_base,
    uint k_base,
    constant fa_Params& p,
    uint tid,
    threadgroup float* tg_m,
    threadgroup float* tg_l,
    threadgroup float* tg_alpha,
    threadgroup half* tg_P)
{
    const uint r = tid >> 3;        // 0..31
    const uint lane8 = tid & 7u;    // 0..7
    const uint c0 = lane8 * 4u;
    const uint gr = q_row_base + r;
    const bool row_ok = (gr < p.n_q_tokens);
    const uint q_pos = p.q_start_pos + gr;

    float s[4];
    for (uint i = 0; i < 4u; ++i) {
        const uint k_pos = k_base + c0 + i;
        const bool valid = row_ok && (k_pos < p.kv_len) && (k_pos <= q_pos) &&
                           (p.window_size == 0u || (k_pos + p.window_size) > q_pos);
        s[i] = valid ? (tg_S[r * FA_BC + c0 + i] * p.attn_scale) : -INFINITY;
    }

    float tile_max = max(max(s[0], s[1]), max(s[2], s[3]));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4));

    const float m_old = tg_m[r];
    const float m_new = max(m_old, tile_max);
    const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);

    float pv[4];
    float local_sum = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        pv[i] = (s[i] == -INFINITY) ? 0.0f : exp(s[i] - m_new);
        local_sum += pv[i];
        tg_P[r * FA_P_STRIDE + c0 + i] = half(pv[i]);
    }
    local_sum += simd_shuffle_xor(local_sum, 1);
    local_sum += simd_shuffle_xor(local_sum, 2);
    local_sum += simd_shuffle_xor(local_sum, 4);

    if (lane8 == 0u) {
        tg_m[r] = m_new;
        tg_l[r] = tg_l[r] * alpha + local_sum;
        tg_alpha[r] = alpha;
    }
}

inline void fa_prefill_pv_matmul(
    threadgroup const half* tg_P,
    threadgroup const half* tg_V,
    uint sgitg,
    threadgroup float* tg_dO)
{
    const uint sg_r = (sgitg >> 1) * 8u;  // 0, 8, 16, 24
    const uint sg_d = (sgitg & 1u) * 32u; // 0, 32
    simdgroup_float8x8 pv0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 pv1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 pv2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 pv3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0; kk < FA_BC; kk += 8u) {
        simdgroup_half8x8 mp, mv0, mv1, mv2, mv3;
        simdgroup_load(mp, tg_P + sg_r * FA_P_STRIDE + kk, FA_P_STRIDE);
        simdgroup_load(mv0, tg_V + kk * FA_V_STRIDE + sg_d + 0u, FA_V_STRIDE);
        simdgroup_load(mv1, tg_V + kk * FA_V_STRIDE + sg_d + 8u, FA_V_STRIDE);
        simdgroup_load(mv2, tg_V + kk * FA_V_STRIDE + sg_d + 16u, FA_V_STRIDE);
        simdgroup_load(mv3, tg_V + kk * FA_V_STRIDE + sg_d + 24u, FA_V_STRIDE);
        simdgroup_multiply_accumulate(pv0, mp, mv0, pv0);
        simdgroup_multiply_accumulate(pv1, mp, mv1, pv1);
        simdgroup_multiply_accumulate(pv2, mp, mv2, pv2);
        simdgroup_multiply_accumulate(pv3, mp, mv3, pv3);
    }
    simdgroup_store(pv0, tg_dO + sg_r * FA_BD + sg_d + 0u, FA_BD);
    simdgroup_store(pv1, tg_dO + sg_r * FA_BD + sg_d + 8u, FA_BD);
    simdgroup_store(pv2, tg_dO + sg_r * FA_BD + sg_d + 16u, FA_BD);
    simdgroup_store(pv3, tg_dO + sg_r * FA_BD + sg_d + 24u, FA_BD);
}

inline void fa_prefill_epilogue(
    device half* out,
    uint q_row_base,
    uint qh,
    constant fa_Params& p,
    uint tid,
    threadgroup const float* tg_l,
    thread const float o_reg[64])
{
    const uint r = tid >> 3;          // 0..31
    const uint d_off = (tid & 7u) * 8u; // 0, 8, ..., 56
    const uint gr = q_row_base + r;
    if (gr >= p.n_q_tokens) {
        return;
    }
    const float inv_l = (tg_l[r] > 0.0f) ? (1.0f / tg_l[r]) : 0.0f;
    const ulong out_base = (ulong(gr) * p.n_q_heads + qh) * p.d_head;
    const uint n_chunks = (p.d_head + FA_BD - 1u) / FA_BD;
    for (uint c = 0; c < n_chunks; ++c) {
        const uint d_base = c * FA_BD + d_off;
        for (uint i = 0; i < 8u; ++i) {
            const uint gd = d_base + i;
            if (gd < p.d_head) {
                out[out_base + gd] = half(o_reg[c * 8u + i] * inv_l);
            }
        }
    }
}

kernel void fa_prefill_f16(
    device const half* q_in [[buffer(0)]],
    device const half* k_pages [[buffer(1)]],
    device const half* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tg_A[4352];
    threadgroup half tg_KV[FA_BD * FA_K_STRIDE];
    threadgroup half tg_P[FA_BR * FA_P_STRIDE];
    threadgroup ulong tg_tok_base[FA_BC];
    threadgroup float tg_m[FA_BR];
    threadgroup float tg_l[FA_BR];
    threadgroup float tg_alpha[FA_BR];

    threadgroup half* tg_Q = tg_A;
    threadgroup float* tg_S = (threadgroup float*)(tg_A + FA_BR * FA_Q_STRIDE);
    threadgroup float* tg_dO = (threadgroup float*)tg_A;

    const uint q_row_base = tgid.x * FA_BR;
    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;

    float o_reg[64];
    for (uint i = 0; i < 64u; ++i) {
        o_reg[i] = 0.0f;
    }
    if (tid < FA_BR) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_pos_min = p.q_start_pos + q_row_base;
    const uint q_pos_max = p.q_start_pos + min(q_row_base + FA_BR, p.n_q_tokens) - 1u;
    uint tile_k_begin = 0u;
    if (p.window_size > 0u && q_pos_min + 1u > p.window_size) {
        tile_k_begin = q_pos_min + 1u - p.window_size;
        // Align down to the global key-tile grid so a row's tile sequence
        // (and therefore its reduction order) does not depend on which other
        // rows share the threadgroup. Extra leading keys are masked per row.
        tile_k_begin = (tile_k_begin / FA_BC) * FA_BC;
    }
    const uint tile_k_end = min(p.kv_len, q_pos_max + 1u);

    if (tile_k_begin < tile_k_end) {
        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * p.d_head;
        if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * p.d_head;
        const ulong tok_stride = p.d_head;

        const uint sg_r = (sgitg >> 1) * 8u;
        const uint sg_c = (sgitg & 1u) * 16u;
        const uint r = tid >> 3;
        const uint d_off = (tid & 7u) * 8u;

        for (uint k_base = tile_k_begin; k_base < tile_k_end; k_base += FA_BC) {
            if (tid < FA_BC) {
                const uint k_pos = k_base + tid;
                if (k_pos < tile_k_end) {
                    const uint lp = k_pos / p.page_tokens;
                    const uint tok_in_page = k_pos % p.page_tokens;
                    const uint phys_page = page_table[lp];
                    tg_tok_base[tid] =
                        ulong(phys_page) * page_stride + ulong(kvh) * head_stride +
                        ulong(tok_in_page) * tok_stride;
                } else {
                    tg_tok_base[tid] = 0ul;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d0 = 0; d0 < p.d_head; d0 += FA_BD) {
                fa_prefill_load_q_tile(q_in, q_row_base, qh, d0, p, tid, tg_Q);
                fa_prefill_load_k_tile_f16(k_pages, tg_tok_base, k_base, tile_k_end, d0, p.d_head, tid, tg_KV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                fa_prefill_qk_matmul(tg_Q, tg_KV, sgitg, acc0, acc1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(acc0, tg_S + sg_r * FA_BC + sg_c, FA_BC);
            simdgroup_store(acc1, tg_S + sg_r * FA_BC + sg_c + 8u, FA_BC);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            fa_prefill_online_softmax(tg_S, q_row_base, k_base, p, tid, tg_m, tg_l, tg_alpha, tg_P);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float alpha = tg_alpha[r];
            for (uint d0 = 0; d0 < p.d_head; d0 += FA_BD) {
                fa_prefill_load_v_tile_f16(v_pages, tg_tok_base, k_base, tile_k_end, d0, p.d_head, tid, tg_KV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                fa_prefill_pv_matmul(tg_P, tg_KV, sgitg, tg_dO);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint chunk_idx = d0 >> 6;
                for (uint i = 0; i < 8u; ++i) {
                    o_reg[chunk_idx * 8u + i] =
                        o_reg[chunk_idx * 8u + i] * alpha + tg_dO[r * FA_BD + d_off + i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    fa_prefill_epilogue(out, q_row_base, qh, p, tid, tg_l, o_reg);
}

inline void fa_prefill_load_k_tile_q8_0(
    device const uchar* k_pages,
    threadgroup const ulong* tg_tok_base,
    uint k_base,
    uint tile_k_end,
    uint d0,
    uint d_head,
    uint tid,
    threadgroup half* tg_K)
{
    const uint c = tid >> 3;             // 0..31
    const uint b_in_chunk = (tid >> 2) & 1u; // 0..1
    const uint sub = tid & 3u;           // 0..3
    const uint d_off = b_in_chunk * 32u + sub * 8u;
    const uint blk_idx = (d0 >> 5) + b_in_chunk;
    const bool tok_ok = (k_base + c < tile_k_end) && ((d0 + b_in_chunk * 32u) < d_head);

    float d = 0.0f;
    device const char* qs = nullptr;
    if (tok_ok) {
        const ulong blk_ptr = tg_tok_base[c] + ulong(blk_idx) * 34ul;
        d = float(*(device const half*)(k_pages + blk_ptr));
        qs = (device const char*)(k_pages + blk_ptr + 2ul + sub * 8u);
    }
    for (uint i = 0; i < 8u; ++i) {
        const half val = tok_ok ? half(d * float(qs[i])) : half(0.0f);
        tg_K[(d_off + i) * FA_K_STRIDE + c] = val;
    }
}

inline void fa_prefill_load_v_tile_q8_0(
    device const uchar* v_pages,
    threadgroup const ulong* tg_tok_base,
    uint k_base,
    uint tile_k_end,
    uint d0,
    uint d_head,
    uint tid,
    threadgroup half* tg_V)
{
    const uint c = tid >> 3;             // 0..31
    const uint b_in_chunk = (tid >> 2) & 1u; // 0..1
    const uint sub = tid & 3u;           // 0..3
    const uint d_off = b_in_chunk * 32u + sub * 8u;
    const uint blk_idx = (d0 >> 5) + b_in_chunk;
    const bool tok_ok = (k_base + c < tile_k_end) && ((d0 + b_in_chunk * 32u) < d_head);

    float d = 0.0f;
    device const char* qs = nullptr;
    if (tok_ok) {
        const ulong blk_ptr = tg_tok_base[c] + ulong(blk_idx) * 34ul;
        d = float(*(device const half*)(v_pages + blk_ptr));
        qs = (device const char*)(v_pages + blk_ptr + 2ul + sub * 8u);
    }
    threadgroup half* dst = tg_V + c * FA_V_STRIDE + d_off;
    for (uint i = 0; i < 8u; ++i) {
        dst[i] = tok_ok ? half(d * float(qs[i])) : half(0.0f);
    }
}

kernel void fa_prefill_q8_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant fa_Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tg_A[4352];
    threadgroup half tg_KV[FA_BD * FA_K_STRIDE];
    threadgroup half tg_P[FA_BR * FA_P_STRIDE];
    threadgroup ulong tg_tok_base[FA_BC];
    threadgroup float tg_m[FA_BR];
    threadgroup float tg_l[FA_BR];
    threadgroup float tg_alpha[FA_BR];

    threadgroup half* tg_Q = tg_A;
    threadgroup float* tg_S = (threadgroup float*)(tg_A + FA_BR * FA_Q_STRIDE);
    threadgroup float* tg_dO = (threadgroup float*)tg_A;

    const uint q_row_base = tgid.x * FA_BR;
    const uint qh = tgid.y;
    const uint gqa = p.n_q_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint n_blocks = p.d_head >> 5;

    float o_reg[64];
    for (uint i = 0; i < 64u; ++i) {
        o_reg[i] = 0.0f;
    }
    if (tid < FA_BR) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_pos_min = p.q_start_pos + q_row_base;
    const uint q_pos_max = p.q_start_pos + min(q_row_base + FA_BR, p.n_q_tokens) - 1u;
    uint tile_k_begin = 0u;
    if (p.window_size > 0u && q_pos_min + 1u > p.window_size) {
        tile_k_begin = q_pos_min + 1u - p.window_size;
        // Align down to the global key-tile grid so a row's tile sequence
        // (and therefore its reduction order) does not depend on which other
        // rows share the threadgroup. Extra leading keys are masked per row.
        tile_k_begin = (tile_k_begin / FA_BC) * FA_BC;
    }
    const uint tile_k_end = min(p.kv_len, q_pos_max + 1u);

    if (tile_k_begin < tile_k_end) {
        ulong page_stride = ulong(p.n_kv_heads) * p.page_tokens * n_blocks * 34ul;
        if (p.page_stride_override != 0u) page_stride = p.page_stride_override;
        const ulong head_stride = ulong(p.page_tokens) * n_blocks * 34ul;
        const ulong tok_stride = ulong(n_blocks) * 34ul;

        const uint sg_r = (sgitg >> 1) * 8u;
        const uint sg_c = (sgitg & 1u) * 16u;
        const uint r = tid >> 3;
        const uint d_off = (tid & 7u) * 8u;

        for (uint k_base = tile_k_begin; k_base < tile_k_end; k_base += FA_BC) {
            if (tid < FA_BC) {
                const uint k_pos = k_base + tid;
                if (k_pos < tile_k_end) {
                    const uint lp = k_pos / p.page_tokens;
                    const uint tok_in_page = k_pos % p.page_tokens;
                    const uint phys_page = page_table[lp];
                    tg_tok_base[tid] =
                        ulong(phys_page) * page_stride + ulong(kvh) * head_stride +
                        ulong(tok_in_page) * tok_stride;
                } else {
                    tg_tok_base[tid] = 0ul;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d0 = 0; d0 < p.d_head; d0 += FA_BD) {
                fa_prefill_load_q_tile(q_in, q_row_base, qh, d0, p, tid, tg_Q);
                fa_prefill_load_k_tile_q8_0(k_pages, tg_tok_base, k_base, tile_k_end, d0, p.d_head, tid, tg_KV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                fa_prefill_qk_matmul(tg_Q, tg_KV, sgitg, acc0, acc1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(acc0, tg_S + sg_r * FA_BC + sg_c, FA_BC);
            simdgroup_store(acc1, tg_S + sg_r * FA_BC + sg_c + 8u, FA_BC);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            fa_prefill_online_softmax(tg_S, q_row_base, k_base, p, tid, tg_m, tg_l, tg_alpha, tg_P);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float alpha = tg_alpha[r];
            for (uint d0 = 0; d0 < p.d_head; d0 += FA_BD) {
                fa_prefill_load_v_tile_q8_0(v_pages, tg_tok_base, k_base, tile_k_end, d0, p.d_head, tid, tg_KV);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                fa_prefill_pv_matmul(tg_P, tg_KV, sgitg, tg_dO);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint chunk_idx = d0 >> 6;
                for (uint i = 0; i < 8u; ++i) {
                    o_reg[chunk_idx * 8u + i] =
                        o_reg[chunk_idx * 8u + i] * alpha + tg_dO[r * FA_BD + d_off + i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    fa_prefill_epilogue(out, q_row_base, qh, p, tid, tg_l, o_reg);
}
