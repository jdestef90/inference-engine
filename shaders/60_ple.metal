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

// y[o, t] = sum_i w[o, i] * x[i, t]; one threadgroup per (o, t).
kernel void ple_matvec(device const void* w [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant PleMatvecParams& p [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint tiisg [[thread_index_in_simdgroup]],
                       uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint o = tg % p.n_out;
    const uint t = tg / p.n_out;
    const uint wbase = o * p.n_in;

    float acc = 0.0f;
    for (uint i = tid; i < p.n_in; i += 256u) {
        acc += ple_load_weight(w, wbase + i, p.weight_type) * x[size_t(i) * p.n_tokens + t];
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[8];
    if (tiisg == 0u) {
        s_sg[sgitg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            total += s_sg[g];
        }
        y[size_t(o) * p.n_tokens + t] = total;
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
