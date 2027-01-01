// Core transformer ops: FP32 RMSNorm, RoPE, SwiGLU, GeGLU, ResidualAdd.

kernel void rmsnorm_f32(device const void* x [[buffer(0)]],
                        device const void* weight [[buffer(1)]],
                        device void* out [[buffer(2)]],
                        constant RmsNormParams& p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint tiisg [[thread_index_in_simdgroup]],
                        uint sgitg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool w_f16 = (p.flags & 2u) != 0;
    const bool out_f16 = (p.flags & 4u) != 0;

    const uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = load_act_f32(x, base + i, x_f16);
        ss += v * v;
    }

    ss = simd_sum(ss);
    threadgroup float s_sg[8];
    if (tiisg == 0) {
        s_sg[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < 8u; ++g) {
            total += s_sg[g];
        }
        s_sg[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = s_sg[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = load_act_f32(x, base + i, x_f16);
        const float w = (p.flags & 8u) ? 1.0f : load_act_f32(weight, i, w_f16) + p.weight_offset;
        store_act_f32(out, base + i, v * inv_rms * w, out_f16);
    }
}

// Fused RMSNorm + elementwise multiply:
// out[r, i] = (x[r, i] * rsqrt(mean(x[r, :]^2) + eps)) * (w[i] + weight_offset) * g
// where g = sigmoid(mul[r, i]) if (flags & 32) else mul[r, i].
// flags: bit0=x_f16, bit1=w_f16, bit2=out_f16, bit3=no_weight, bit4=mul_f16, bit5=sigmoid_mul.
kernel void rmsnorm_mul_f32(device const void* x [[buffer(0)]],
                            device const void* weight [[buffer(1)]],
                            device const void* mul [[buffer(2)]],
                            device void* out [[buffer(3)]],
                            constant RmsNormParams& p [[buffer(4)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) {
        return;
    }

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool w_f16 = (p.flags & 2u) != 0;
    const bool out_f16 = (p.flags & 4u) != 0;
    const bool mul_f16 = (p.flags & 16u) != 0;
    const bool sig_mul = (p.flags & 32u) != 0;

    const uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = load_act_f32(x, base + i, x_f16);
        ss += v * v;
    }

    ss = simd_sum(ss);
    threadgroup float s_sg[8];
    if (tiisg == 0) {
        s_sg[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint g = 0; g < 8u; ++g) {
            total += s_sg[g];
        }
        s_sg[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = s_sg[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = load_act_f32(x, base + i, x_f16);
        const float w = (p.flags & 8u) ? 1.0f : load_act_f32(weight, i, w_f16) + p.weight_offset;
        const float m = load_act_f32(mul, base + i, mul_f16);
        const float g = sig_mul ? (1.0f / (1.0f + exp(-m))) : m;
        store_act_f32(out, base + i, v * inv_rms * w * g, out_f16);
    }
}

kernel void rope_f32(device const void* x [[buffer(0)]],
                     device void* out [[buffer(1)]],
                     device const uint* positions [[buffer(2)]],
                     constant RopeParams& p [[buffer(3)]],
                     device const float* freq_factors [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
    const uint half_head = p.head_dim >> 1;
    const uint total_pairs = p.num_tokens * p.num_heads * half_head;
    if (gid >= total_pairs) {
        return;
    }

    const uint pair_in_head = gid % half_head;
    const uint tmp = gid / half_head;
    const uint tok = tmp / p.num_heads;
    const uint head = tmp % p.num_heads;
    const uint base = (tok * p.num_heads + head) * p.head_dim;

    const bool is_neox = (p.flags & 1u) != 0;
    const bool io_f16 = (p.flags & 2u) != 0;
    const bool has_pos = (p.flags & 4u) != 0;

    const uint half_rot = p.rot_dim >> 1;
    if (pair_in_head >= half_rot) {
        // Partial rotary: pass through elements >= rot_dim unchanged.
        const uint idx0 = 2u * pair_in_head;
        const uint idx1 = idx0 + 1u;
        store_act_f32(out, base + idx0, load_act_f32(x, base + idx0, io_f16), io_f16);
        store_act_f32(out, base + idx1, load_act_f32(x, base + idx1, io_f16), io_f16);
        return;
    }

    const uint pos_i = has_pos ? positions[tok] : (p.pos_offset + tok);
    const float pos = float(pos_i) * p.freq_scale;
    const float denom = (p.freq_dim != 0u) ? float(p.freq_dim) : float(p.rot_dim);
    // Proportional RoPE (Gemma global layers): the GGUF rope_freqs factors
    // scale each pair's frequency; a huge factor effectively disables the
    // rotation for that pair (matching ggml's theta/freq_factor).
    const float freq_factor = (p.flags & 8u) ? freq_factors[pair_in_head] : 1.0f;
    const float theta =
        pos * pow(p.freq_base, -2.0f * float(pair_in_head) / denom) / freq_factor;
    const float c = cos(theta);
    const float s = sin(theta);

    const uint idx0 = is_neox ? pair_in_head : (2u * pair_in_head);
    const uint idx1 = is_neox ? (pair_in_head + half_rot) : (2u * pair_in_head + 1u);

    const float x0 = load_act_f32(x, base + idx0, io_f16);
    const float x1 = load_act_f32(x, base + idx1, io_f16);
    store_act_f32(out, base + idx0, x0 * c - x1 * s, io_f16);
    store_act_f32(out, base + idx1, x0 * s + x1 * c, io_f16);
}

kernel void swiglu_op(device const void* gate [[buffer(0)]],
                      device const void* up [[buffer(1)]],
                      device void* out [[buffer(2)]],
                      constant ElementwiseParams& p [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const float g = load_act_f32(gate, gid, io_f16);
    const float u = load_act_f32(up, gid, io_f16);
    const float silu = g / (1.0f + exp(-g));
    store_act_f32(out, gid, silu * u, io_f16);
}

kernel void geglu_op(device const void* gate [[buffer(0)]],
                     device const void* up [[buffer(1)]],
                     device void* out [[buffer(2)]],
                     constant ElementwiseParams& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const float g = load_act_f32(gate, gid, io_f16);
    const float u = load_act_f32(up, gid, io_f16);
    constexpr float kSqrt2OverPi = 0.7978845608f;
    const float inner = kSqrt2OverPi * (g + 0.044715f * g * g * g);
    // Metal tanh() evaluates via exp(2x) and returns NaN for |x| >~ 44
    // (exp overflow inf/inf) instead of saturating; clamp to the saturated
    // region (tanh(15) == 1 - 9e-14 in FP32).
    const float gelu = 0.5f * g * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
    store_act_f32(out, gid, gelu * u, io_f16);
}

// Final-logit softcapping (Gemma): out = cap * tanh(x / cap). Buffer 1 is
// an unused dummy binding so this can ride the shared elementwise encoder.
kernel void softcap_op(device void* x [[buffer(0)]],
                       device const void* unused [[buffer(1)]],
                       device void* out [[buffer(2)]],
                       constant ElementwiseParams& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    (void)unused;
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const float cap = p.scale;
    const float v = load_act_f32(x, gid, io_f16);
    const float soft = cap * tanh(clamp(v / cap, -15.0f, 15.0f));
    store_act_f32(out, gid, soft, io_f16);
}

kernel void residual_add_op(device const void* a [[buffer(0)]],
                            device const void* b [[buffer(1)]],
                            device void* out [[buffer(2)]],
                            constant ElementwiseParams& p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const bool b_f32 = (p.flags & 2u) != 0;
    const float va = load_act_f32(a, gid, io_f16);
    const float vb = load_act_f32(b, gid, io_f16 && !b_f32);
    store_act_f32(out, gid, va + p.scale * vb, io_f16);
}

kernel void deinterleave_q_gate_op(device const void* q_gate [[buffer(0)]],
                                   device void* q_out [[buffer(1)]],
                                   device void* gate_out [[buffer(2)]],
                                   constant DeinterleaveParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_heads * p.d_head;
    if (gid >= total) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const uint d = gid % p.d_head;
    const uint th = gid / p.d_head;
    const uint src_base = th * (2u * p.d_head);
    store_act_f32(q_out, gid, load_act_f32(q_gate, src_base + d, io_f16), io_f16);
    store_act_f32(gate_out, gid, load_act_f32(q_gate, src_base + p.d_head + d, io_f16), io_f16);
}

kernel void sigmoid_mul_op(device const void* x [[buffer(0)]],
                           device const void* gate [[buffer(1)]],
                           device void* out [[buffer(2)]],
                           constant ElementwiseParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const float vx = load_act_f32(x, gid, io_f16);
    const float vg = load_act_f32(gate, gid, io_f16);
    const float sig = 1.0f / (1.0f + exp(-vg));
    store_act_f32(out, gid, vx * sig, io_f16);
}

// Per-row sigmoid scale: out[row, i] = x[row, i] * sigmoid(scales[row]).
// Used for the qwen35moe shared-expert gate (one scalar per token row).
kernel void row_sigmoid_scale_mul_op(device const void* x [[buffer(0)]],
                                     device const float* scales [[buffer(1)]],
                                     device void* out [[buffer(2)]],
                                     constant RowScaleParams& p [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const uint row = (p.dim == 0u) ? 0u : gid / p.dim;
    const float sig = 1.0f / (1.0f + exp(-scales[row]));
    store_act_f32(out, gid, load_act_f32(x, gid, io_f16) * sig, io_f16);
}

// Per-column bias add: out[row, i] = x[row, i] + bias[i].
// flags bit 0: io_is_f16 (x and out), bit 1: bias_is_f16.
kernel void bias_add_op(device const void* x [[buffer(0)]],
                        device const void* bias [[buffer(1)]],
                        device void* out [[buffer(2)]],
                        constant RowScaleParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) {
        return;
    }
    const bool io_f16 = (p.flags & 1u) != 0;
    const bool bias_f16 = (p.flags & 2u) != 0;
    const uint col = (p.dim == 0u) ? 0u : gid % p.dim;
    const float vx = load_act_f32(x, gid, io_f16);
    const float vb = load_act_f32(bias, col, bias_f16);
    store_act_f32(out, gid, vx + vb, io_f16);
}

kernel void embed_lookup_f32(device const float* embd [[buffer(0)]],
                             device const uint* token_ids [[buffer(1)]],
                             device void* out [[buffer(2)]],
                             constant EmbedParams& p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    store_act_f32(out, gid, embd[size_t(row) * p.n_embd + col], (p.flags & 1u) != 0);
}

kernel void embed_lookup_f16(device const half* embd [[buffer(0)]],
                             device const uint* token_ids [[buffer(1)]],
                             device void* out [[buffer(2)]],
                             constant EmbedParams& p [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    store_act_f32(out, gid, float(embd[size_t(row) * p.n_embd + col]), (p.flags & 1u) != 0);
}

kernel void embed_lookup_q4_0(device const block_q4_0* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK4_0;
    device const block_q4_0* b = embd + size_t(row) * nb + (col / QK4_0);
    const uint j = col % QK4_0;
    const bool hi = j >= 16u;
    const uint qbyte = uint(b->qs[hi ? (j - 16u) : j]);
    const uint q4 = hi ? (qbyte >> 4u) : (qbyte & 0x0Fu);
    const float v = float(int(q4) - 8) * float(b->d);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_q5_0(device const block_q5_0* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK5_0;
    device const block_q5_0* b = embd + size_t(row) * nb + (col / QK5_0);
    const uint j = col % QK5_0;
    const bool hi = j >= 16u;
    const uint qbyte = uint(b->qs[hi ? (j - 16u) : j]);
    const uint q4 = hi ? (qbyte >> 4u) : (qbyte & 0x0Fu);
    const uint qh = uint(b->qh[0]) | (uint(b->qh[1]) << 8u) |
                    (uint(b->qh[2]) << 16u) | (uint(b->qh[3]) << 24u);
    const uint q5 = ((qh >> j) & 1u) << 4u;
    const float v = float(int(q4 | q5) - 16) * float(b->d);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_q8_0(device const block_q8_0* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK8_0;
    device const block_q8_0* b = embd + size_t(row) * nb + (col / QK8_0);
    const float v = float(b->d) * float(b->qs[col % QK8_0]);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_q4_k(device const block_q4_k* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK_K;
    device const block_q4_k* b = embd + size_t(row) * nb + (col / QK_K);
    const uint e = col % QK_K;
    const uint sb = e >> 5;
    const uint l = e & 31u;
    const uint pair = sb >> 1;
    const uint qbyte = b->qs[pair * 32u + l];
    const uint q = ((sb & 1u) != 0) ? (qbyte >> 4) : (qbyte & 0x0Fu);
    uint sc = 0;
    uint mn = 0;
    if (sb < 4u) {
        sc = b->scales[sb] & 0x3Fu;
        mn = b->scales[sb + 4u] & 0x3Fu;
    } else {
        sc = (b->scales[sb + 4u] & 0x0Fu) | ((b->scales[sb - 4u] >> 6) << 4);
        mn = (b->scales[sb + 4u] >> 4) | ((b->scales[sb] >> 6) << 4);
    }
    const float v = float(b->d) * float(sc) * float(q) - float(b->dmin) * float(mn);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_q5_k(device const block_q5_k* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK_K;
    device const block_q5_k* b = embd + size_t(row) * nb + (col / QK_K);
    const uint e = col % QK_K;
    const uint sb = e >> 5;
    const uint l = e & 31u;
    const uint pair = sb >> 1;
    const uint qbyte = b->qs[pair * 32u + l];
    const uint ql = ((sb & 1u) != 0) ? (qbyte >> 4) : (qbyte & 0x0Fu);
    const uint qh = (b->qh[l] >> sb) & 1u;
    const uint q = ql | (qh << 4);
    uint sc = 0;
    uint mn = 0;
    if (sb < 4u) {
        sc = b->scales[sb] & 0x3Fu;
        mn = b->scales[sb + 4u] & 0x3Fu;
    } else {
        sc = (b->scales[sb + 4u] & 0x0Fu) | ((b->scales[sb - 4u] >> 6) << 4);
        mn = (b->scales[sb + 4u] >> 4) | ((b->scales[sb] >> 6) << 4);
    }
    const float v = float(b->d) * float(sc) * float(q) - float(b->dmin) * float(mn);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_q6_k(device const block_q6_k* embd [[buffer(0)]],
                              device const uint* token_ids [[buffer(1)]],
                              device void* out [[buffer(2)]],
                              constant EmbedParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK_K;
    device const block_q6_k* b = embd + size_t(row) * nb + (col / QK_K);
    const uint e = col % QK_K;
    const uint half_idx = e >> 7;
    const uint eh = e & 127u;
    const uint q_idx = eh >> 5;
    const uint l = eh & 31u;
    const uint ql_byte = b->ql[64u * half_idx + (q_idx & 1u) * 32u + l];
    const uint ql4 = (q_idx >= 2u) ? (ql_byte >> 4) : (ql_byte & 0x0Fu);
    const uint qh_byte = b->qh[32u * half_idx + l];
    const uint qh2 = (qh_byte >> (2u * q_idx)) & 3u;
    const int q = int(ql4 | (qh2 << 4)) - 32;
    const int sc = int(b->scales[8u * half_idx + q_idx * 2u + (l >> 4)]);
    const float v = float(b->d) * float(sc) * float(q);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_iq4_xs(device const block_iq4_xs* embd [[buffer(0)]],
                                device const uint* token_ids [[buffer(1)]],
                                device void* out [[buffer(2)]],
                                constant EmbedParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK_K;
    device const block_iq4_xs* b = embd + size_t(row) * nb + (col / QK_K);
    const uint e = col % QK_K;
    const uint sb = e >> 5;
    const uint l = e & 31u;
    const uint low4 = (b->scales_l[sb >> 1] >> (4u * (sb & 1u))) & 0x0Fu;
    const uint high2 = (b->scales_h >> (2u * sb)) & 3u;
    const int ls = int(low4 | (high2 << 4)) - 32;
    const uint qb = b->qs[sb * 16u + (l & 15u)];
    const uint q = (l >= 16u) ? (qb >> 4) : (qb & 0x0Fu);
    const float v = float(b->d) * float(ls) * float(kvalues_iq4nl[q]);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}

kernel void embed_lookup_iq4_nl(device const block_iq4_nl* embd [[buffer(0)]],
                                device const uint* token_ids [[buffer(1)]],
                                device void* out [[buffer(2)]],
                                constant EmbedParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint total = p.n_tokens * p.n_embd;
    if (gid >= total) return;
    const uint tok = gid / p.n_embd;
    const uint col = gid % p.n_embd;
    const uint row = token_ids[tok];
    const uint nb = p.n_embd / QK8_0;
    device const block_iq4_nl* b = embd + size_t(row) * nb + (col / QK8_0);
    const uint l = col & 31u;
    const uint qb = b->qs[l & 15u];
    const uint q = (l >= 16u) ? (qb >> 4) : (qb & 0x0Fu);
    const float v = float(b->d) * float(kvalues_iq4nl[q]);
    store_act_f32(out, gid, v, (p.flags & 1u) != 0);
}
