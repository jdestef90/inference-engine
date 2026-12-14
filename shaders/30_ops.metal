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
        const float w = load_act_f32(weight, i, w_f16) + p.weight_offset;
        store_act_f32(out, base + i, v * inv_rms * w, out_f16);
    }
}

kernel void rope_f32(device const void* x [[buffer(0)]],
                     device void* out [[buffer(1)]],
                     device const uint* positions [[buffer(2)]],
                     constant RopeParams& p [[buffer(3)]],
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
    const float theta = pos * pow(p.freq_base, -2.0f * float(pair_in_head) / float(p.rot_dim));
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
    const float gelu = 0.5f * g * (1.0f + tanh(inner));
    store_act_f32(out, gid, gelu * u, io_f16);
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
    const float va = load_act_f32(a, gid, io_f16);
    const float vb = load_act_f32(b, gid, io_f16);
    store_act_f32(out, gid, va + p.scale * vb, io_f16);
}
