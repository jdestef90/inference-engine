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

kernel void fa_paged_q8_0(
    device const half* q_in [[buffer(0)]],
    device const uchar* k_pages [[buffer(1)]],
    device const uchar* v_pages [[buffer(2)]],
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
