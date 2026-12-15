// Custom Hot-Spot Kernel #2 (ADR-0004): Fused MoE Top-k Gather-GEMM.
// Reads expert weights directly from Expert Cache (pool_id=0) and Prefill
// Staging Ring (pool_id=1) slots via slot_table indirection.
// Note: 00_common.metal is concatenated before this file by ShaderRuntime.

struct MoEExpertSlot {
    uint pool_id;    // 0 = Expert Cache, 1 = Prefill Staging Ring
    uint slot_index; // slot index within pool
};

struct MoEParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint d_model;
    uint d_ff_exp;
    uint wtype;
    uint activation;         // 0 = SwiGLU, 1 = GeGLU
    uint flags;              // bit 0: x_is_f16, bit 1: out_is_f16, bit 2: has_down_scale
    uint slot_stride_bytes;
    uint gate_offset_in_slot;
    uint up_offset_in_slot;
    uint down_offset_in_slot;
    uint down_wtype;
};

inline float4 moe_load_act4_f32(device const void* buf, uint base_idx, bool is_f16) {
    if (is_f16) {
        device const half4* p = reinterpret_cast<device const half4*>(
            reinterpret_cast<device const half*>(buf) + base_idx);
        return float4(*p);
    }
    device const float4* p = reinterpret_cast<device const float4*>(
        reinterpret_cast<device const float*>(buf) + base_idx);
    return *p;
}

inline device const uint8_t* moe_slot_ptr(device const uint8_t* expert_cache,
                                          device const uint8_t* staging_ring,
                                          device const MoEExpertSlot* slot_table,
                                          uint expert_id,
                                          uint slot_stride_bytes,
                                          uint offset_in_slot) {
    const MoEExpertSlot s = slot_table[expert_id];
    device const uint8_t* pool = (s.pool_id == 0u) ? expert_cache : staging_ring;
    return pool + size_t(s.slot_index) * size_t(slot_stride_bytes) + size_t(offset_in_slot);
}

inline float moe_apply_act(float g, float u, uint activation) {
    if (activation == 0u) {
        const float silu = g / (1.0f + exp(clamp(-g, -80.0f, 80.0f)));
        return silu * u;
    }
    constexpr float kSqrt2OverPi = 0.7978845608f;
    const float inner = clamp(kSqrt2OverPi * (g + 0.044715f * g * g * g), -15.0f, 15.0f);
    const float gelu = 0.5f * g * (1.0f + tanh(inner));
    return gelu * u;
}

inline void moe_unpack_q4k_scale_min(uint j, device const uint8_t* scales, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = scales[j] & 63u;
        mn = scales[j + 4u] & 63u;
    } else {
        sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
        mn = (scales[j + 4u] >> 4) | ((scales[j] >> 6) << 4);
    }
}

// Computes partial dot products for 4 consecutive rows [row0 .. row0+3] of W [N, K]
// against x[x_offset_elems .. x_offset_elems+K-1], accumulating into sumf[4].
inline void moe_gemv_4rows(device const uint8_t* W,
                           uint row0,
                           uint N,
                           uint K,
                           uint wtype,
                           device const void* x,
                           uint x_offset_elems,
                           bool x_f16,
                           uint tiisg,
                           thread float sumf[4]) {
    switch (wtype) {
        case 0u: { // F32
            device const float* Wf = reinterpret_cast<device const float*>(W);
            for (uint k = tiisg; k < K; k += 32u) {
                const float xv = load_act_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        sumf[r] += Wf[size_t(row0 + r) * K + k] * xv;
                    }
                }
            }
            break;
        }
        case 1u: { // F16
            device const half* Wh = reinterpret_cast<device const half*>(W);
            for (uint k = tiisg; k < K; k += 32u) {
                const float xv = load_act_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        sumf[r] += float(Wh[size_t(row0 + r) * K + k]) * xv;
                    }
                }
            }
            break;
        }
        case 2u: { // Q8_0
            device const block_q8_0* Wq = reinterpret_cast<device const block_q8_0*>(W);
            const uint nb = K / QK8_0;
            const uint ib_step = tiisg >> 2;
            const uint il = (tiisg & 3u) * 4u;
            for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
                const uint ib = ib0 + ib_step;
                if (ib < nb) {
                    const uint bx = x_offset_elems + ib * QK8_0 + il;
                    const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                    const float4 x_hi = moe_load_act4_f32(x, bx + 16u, x_f16);
                    for (uint r = 0; r < 4u; ++r) {
                        if (row0 + r < N) {
                            device const block_q8_0* b = Wq + size_t(row0 + r) * nb + ib;
                            const float4 w_lo = float4(float(b->qs[il + 0]), float(b->qs[il + 1]),
                                                       float(b->qs[il + 2]), float(b->qs[il + 3]));
                            const float4 w_hi = float4(float(b->qs[il + 16]), float(b->qs[il + 17]),
                                                       float(b->qs[il + 18]), float(b->qs[il + 19]));
                            sumf[r] += float(b->d) * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
                        }
                    }
                }
            }
            break;
        }
        case 3u: { // Q4_K
            device const block_q4_k* Wq = reinterpret_cast<device const block_q4_k*>(W);
            const uint nb = K / QK_K;
            const uint il = tiisg >> 3;
            const uint ir = tiisg & 7u;
            const uint is = il * 2u;
            const uint n_off = ir * 4u;
            for (uint ib = 0; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + il * 64u + n_off;
                const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 32u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        device const block_q4_k* b = Wq + size_t(row0 + r) * nb + ib;
                        uint sc0, mn0, sc1, mn1;
                        moe_unpack_q4k_scale_min(is + 0u, b->scales, sc0, mn0);
                        moe_unpack_q4k_scale_min(is + 1u, b->scales, sc1, mn1);
                        const float d = float(b->d);
                        const float dmin = float(b->dmin);
                        const uint qoff = il * 32u + n_off;
                        const uint8_t q0 = b->qs[qoff + 0u];
                        const uint8_t q1 = b->qs[qoff + 1u];
                        const uint8_t q2 = b->qs[qoff + 2u];
                        const uint8_t q3 = b->qs[qoff + 3u];
                        const float4 ql = float4(q0 & 0x0Fu, q1 & 0x0Fu, q2 & 0x0Fu, q3 & 0x0Fu);
                        const float4 qh = float4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
                        const float4 w_lo = (d * float(sc0)) * ql - (dmin * float(mn0));
                        const float4 w_hi = (d * float(sc1)) * qh - (dmin * float(mn1));
                        sumf[r] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
            break;
        }
        case 4u: { // Q5_K
            device const block_q5_k* Wq = reinterpret_cast<device const block_q5_k*>(W);
            const uint nb = K / QK_K;
            const uint il = tiisg >> 3;
            const uint ir = tiisg & 7u;
            const uint is = il * 2u;
            const uint n_off = ir * 4u;
            const uint hm1 = 1u << (il * 2u);
            const uint hm2 = 1u << (il * 2u + 1u);
            for (uint ib = 0; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + il * 64u + n_off;
                const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 32u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        device const block_q5_k* b = Wq + size_t(row0 + r) * nb + ib;
                        uint sc0, mn0, sc1, mn1;
                        moe_unpack_q4k_scale_min(is + 0u, b->scales, sc0, mn0);
                        moe_unpack_q4k_scale_min(is + 1u, b->scales, sc1, mn1);
                        const float d = float(b->d);
                        const float dmin = float(b->dmin);
                        const uint qoff = il * 32u + n_off;
                        float4 ql, qh;
                        for (uint j = 0; j < 4u; ++j) {
                            const uint8_t qb = b->qs[qoff + j];
                            const uint8_t qhb = b->qh[n_off + j];
                            ql[j] = float((qb & 0x0Fu) + ((qhb & hm1) ? 16u : 0u));
                            qh[j] = float((qb >> 4) + ((qhb & hm2) ? 16u : 0u));
                        }
                        const float4 w_lo = (d * float(sc0)) * ql - (dmin * float(mn0));
                        const float4 w_hi = (d * float(sc1)) * qh - (dmin * float(mn1));
                        sumf[r] += dot(w_lo, x_lo) + dot(w_hi, x_hi);
                    }
                }
            }
            break;
        }
        case 5u: { // Q6_K
            device const block_q6_k* Wq = reinterpret_cast<device const block_q6_k*>(W);
            const uint nb = K / QK_K;
            const uint half_idx = tiisg >> 4;
            const uint l_base = (tiisg & 15u) * 2u;
            const uint is = l_base >> 4;
            for (uint ib = 0; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + half_idx * 128u + l_base;
                const float x00 = load_act_f32(x, bx + 0u, x_f16);
                const float x01 = load_act_f32(x, bx + 1u, x_f16);
                const float x10 = load_act_f32(x, bx + 32u, x_f16);
                const float x11 = load_act_f32(x, bx + 33u, x_f16);
                const float x20 = load_act_f32(x, bx + 64u, x_f16);
                const float x21 = load_act_f32(x, bx + 65u, x_f16);
                const float x30 = load_act_f32(x, bx + 96u, x_f16);
                const float x31 = load_act_f32(x, bx + 97u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        device const block_q6_k* b = Wq + size_t(row0 + r) * nb + ib;
                        const float d = float(b->d);
                        const uint sc_off = half_idx * 8u + is;
                        const float s0 = d * float(b->scales[sc_off + 0u]);
                        const float s2 = d * float(b->scales[sc_off + 2u]);
                        const float s4 = d * float(b->scales[sc_off + 4u]);
                        const float s6 = d * float(b->scales[sc_off + 6u]);
                        const uint ql_off = half_idx * 64u + l_base;
                        const uint qh_off = half_idx * 32u + l_base;
                        for (uint j = 0; j < 2u; ++j) {
                            const uint8_t ql0 = b->ql[ql_off + j];
                            const uint8_t ql1 = b->ql[ql_off + 32u + j];
                            const uint8_t qh0 = b->qh[qh_off + j];
                            const int q1 = int((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32;
                            const int q2 = int((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
                            const int q3 = int((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32;
                            const int q4 = int((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32;
                            const float xv0 = (j == 0u) ? x00 : x01;
                            const float xv1 = (j == 0u) ? x10 : x11;
                            const float xv2 = (j == 0u) ? x20 : x21;
                            const float xv3 = (j == 0u) ? x30 : x31;
                            sumf[r] += s0 * float(q1) * xv0 + s2 * float(q2) * xv1 +
                                       s4 * float(q3) * xv2 + s6 * float(q4) * xv3;
                        }
                    }
                }
            }
            break;
        }
        case 6u: { // IQ4_XS
            device const block_iq4_xs* Wq = reinterpret_cast<device const block_iq4_xs*>(W);
            const uint nb = K / QK_K;
            const uint ib_sub = tiisg >> 2;
            const uint il = (tiisg & 3u) * 4u;
            for (uint ib = 0; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + il;
                const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 16u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        device const block_iq4_xs* b = Wq + size_t(row0 + r) * nb + ib;
                        const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
                        const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
                        const int ls = int(low4 | (high2 << 4)) - 32;
                        const float dl = float(b->d) * float(ls);
                        const uint qoff = 16u * ib_sub + il;
                        const uint8_t q0 = b->qs[qoff + 0u];
                        const uint8_t q1 = b->qs[qoff + 1u];
                        const uint8_t q2 = b->qs[qoff + 2u];
                        const uint8_t q3 = b->qs[qoff + 3u];
                        const float4 w_lo = float4(
                            float(kvalues_iq4nl[q0 & 0x0Fu]), float(kvalues_iq4nl[q1 & 0x0Fu]),
                            float(kvalues_iq4nl[q2 & 0x0Fu]), float(kvalues_iq4nl[q3 & 0x0Fu]));
                        const float4 w_hi = float4(
                            float(kvalues_iq4nl[q0 >> 4]), float(kvalues_iq4nl[q1 >> 4]),
                            float(kvalues_iq4nl[q2 >> 4]), float(kvalues_iq4nl[q3 >> 4]));
                        sumf[r] += dl * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
                    }
                }
            }
            break;
        }
        case 7u: { // IQ4_NL
            device const block_iq4_nl* Wq = reinterpret_cast<device const block_iq4_nl*>(W);
            const uint nb = K / QK8_0;
            const uint ib_step = tiisg >> 2;
            const uint il = (tiisg & 3u) * 4u;
            for (uint ib0 = 0; ib0 < nb; ib0 += 8u) {
                const uint ib = ib0 + ib_step;
                if (ib < nb) {
                    const uint bx = x_offset_elems + ib * QK8_0 + il;
                    const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                    const float4 x_hi = moe_load_act4_f32(x, bx + 16u, x_f16);
                    for (uint r = 0; r < 4u; ++r) {
                        if (row0 + r < N) {
                            device const block_iq4_nl* b = Wq + size_t(row0 + r) * nb + ib;
                            const float d = float(b->d);
                            const uint8_t q0 = b->qs[il + 0u];
                            const uint8_t q1 = b->qs[il + 1u];
                            const uint8_t q2 = b->qs[il + 2u];
                            const uint8_t q3 = b->qs[il + 3u];
                            const float4 w_lo = float4(
                                float(kvalues_iq4nl[q0 & 0x0Fu]), float(kvalues_iq4nl[q1 & 0x0Fu]),
                                float(kvalues_iq4nl[q2 & 0x0Fu]), float(kvalues_iq4nl[q3 & 0x0Fu]));
                            const float4 w_hi = float4(
                                float(kvalues_iq4nl[q0 >> 4]), float(kvalues_iq4nl[q1 >> 4]),
                                float(kvalues_iq4nl[q2 >> 4]), float(kvalues_iq4nl[q3 >> 4]));
                            sumf[r] += d * (dot(w_lo, x_lo) + dot(w_hi, x_hi));
                        }
                    }
                }
            }
            break;
        }
        case 8u: { // IQ3_S
            device const block_iq3_s* Wq = reinterpret_cast<device const block_iq3_s*>(W);
            const uint nb = K / QK_K;
            const uint ib_sub = tiisg >> 2;
            const uint l = tiisg & 3u;
            for (uint ib = 0; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + l * 8u;
                const float4 x_lo = moe_load_act4_f32(x, bx, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 4u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < N) {
                        device const block_iq3_s* b = Wq + size_t(row0 + r) * nb + ib;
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
                        const float4 w1 = float4(
                            float((g1 >>  0) & 0xFFu) * ((sign_byte & 0x01u) ? -1.0f : 1.0f),
                            float((g1 >>  8) & 0xFFu) * ((sign_byte & 0x02u) ? -1.0f : 1.0f),
                            float((g1 >> 16) & 0xFFu) * ((sign_byte & 0x04u) ? -1.0f : 1.0f),
                            float((g1 >> 24) & 0xFFu) * ((sign_byte & 0x08u) ? -1.0f : 1.0f));
                        const float4 w2 = float4(
                            float((g2 >>  0) & 0xFFu) * ((sign_byte & 0x10u) ? -1.0f : 1.0f),
                            float((g2 >>  8) & 0xFFu) * ((sign_byte & 0x20u) ? -1.0f : 1.0f),
                            float((g2 >> 16) & 0xFFu) * ((sign_byte & 0x40u) ? -1.0f : 1.0f),
                            float((g2 >> 24) & 0xFFu) * ((sign_byte & 0x80u) ? -1.0f : 1.0f));
                        sumf[r] += db * (dot(w1, x_lo) + dot(w2, x_hi));
                    }
                }
            }
            break;
        }
    }
}

// Decode Stage 1: Fused Gate + Up + Activation (SwiGLU/GeGLU) for num_tokens == 1.
// Grid: (ceil_div(d_ff_exp, 16), top_k, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv(device const uint8_t* expert_cache [[buffer(0)]],
                             device const uint8_t* staging_ring [[buffer(1)]],
                             device const MoEExpertSlot* slot_table [[buffer(2)]],
                             device const void* x [[buffer(3)]],
                             device const uint* topk_ids [[buffer(4)]],
                             device float* h_out [[buffer(5)]],
                             constant MoEParams& p [[buffer(6)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint tiisg [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const uint k_idx = tgpig.y;
    const uint expert_id = topk_ids[k_idx];
    const bool x_f16 = (p.flags & 1u) != 0;

    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    moe_gemv_4rows(w_gate, row0, p.d_ff_exp, p.d_model, p.wtype, x, 0u, x_f16, tiisg, sum_g);
    moe_gemv_4rows(w_up,   row0, p.d_ff_exp, p.d_model, p.wtype, x, 0u, x_f16, tiisg, sum_u);

    for (uint r = 0; r < 4u; ++r) {
        const float g = simd_sum(sum_g[r]);
        const float u = simd_sum(sum_u[r]);
        if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
            h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = moe_apply_act(g, u, p.activation);
        }
    }
}

// Decode Stage 2: Fused Down + Weighted Top-k Reduction for num_tokens == 1.
// Grid: (ceil_div(d_model, 16), 1, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_reduce_gemv(device const uint8_t* expert_cache [[buffer(0)]],
                                 device const uint8_t* staging_ring [[buffer(1)]],
                                 device const MoEExpertSlot* slot_table [[buffer(2)]],
                                 device const float* down_scale [[buffer(3)]],
                                 device const float* h_in [[buffer(4)]],
                                 device const uint* topk_ids [[buffer(5)]],
                                 device const float* topk_weights [[buffer(6)]],
                                 device void* out [[buffer(7)]],
                                 constant MoEParams& p [[buffer(8)]],
                                 uint tgpig [[threadgroup_position_in_grid]],
                                 uint tiisg [[thread_index_in_simdgroup]],
                                 uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig * 4u + sgitg) * 4u;
    if (row0 >= p.d_model) return;

    const bool out_f16 = (p.flags & 2u) != 0;
    const bool has_scale = (p.flags & 4u) != 0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k_idx = 0; k_idx < p.top_k; ++k_idx) {
        const uint expert_id = topk_ids[k_idx];
        const float rw = topk_weights[k_idx] * (has_scale ? down_scale[expert_id] : 1.0f);
        device const uint8_t* w_down = moe_slot_ptr(
            expert_cache, staging_ring, slot_table, expert_id, p.slot_stride_bytes, p.down_offset_in_slot);

        float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        moe_gemv_4rows(w_down, row0, p.d_model, p.d_ff_exp, p.down_wtype,
                       h_in, k_idx * p.d_ff_exp, false, tiisg, partial);
        for (uint r = 0; r < 4u; ++r) {
            acc[r] += rw * partial[r];
        }
    }

    for (uint r = 0; r < 4u; ++r) {
        const float val = simd_sum(acc[r]);
        if (tiisg == 0u && (row0 + r) < p.d_model) {
            store_act_f32(out, row0 + r, val, out_f16);
        }
    }
}

// ============================================================================
// Prefill (num_tokens > 1): Count/Bin + Indirect Tiled Gather-GEMM + Reduce
// ============================================================================

#define MOE_BM 32u
#define MOE_BN 32u
#define MOE_BK 32u

struct MoETileInfo {
    uint expert_id;
    uint pair_start;
    uint pair_count;
};

// Loads a 32x32 weight tile W[n0..n0+31, k0..k0+31] into threadgroup float sb[32*32]
// in [k_local * 32 + n_local] layout (for simdgroup_float8x8 B matrix).
inline void moe_load_b_tile(device const uint8_t* W,
                            uint N,
                            uint K,
                            uint n0,
                            uint k0,
                            uint wtype,
                            uint tid,
                            threadgroup float* sb) {
    const uint n_local = tid >> 2;       // 0..31
    const uint l = tid & 3u;             // 0..3
    const uint k_local = l * 8u;         // 0, 8, 16, 24
    const uint gn = n0 + n_local;

    if (gn >= N) {
        for (uint i = 0u; i < 8u; ++i) {
            sb[(k_local + i) * MOE_BN + n_local] = 0.0f;
        }
        return;
    }

    switch (wtype) {
        case 0u: { // F32
            device const float* Wf = reinterpret_cast<device const float*>(W);
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sb[(k_local + i) * MOE_BN + n_local] = (gk < K) ? Wf[size_t(gn) * K + gk] : 0.0f;
            }
            break;
        }
        case 1u: { // F16
            device const half* Wh = reinterpret_cast<device const half*>(W);
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = k0 + k_local + i;
                sb[(k_local + i) * MOE_BN + n_local] = (gk < K) ? float(Wh[size_t(gn) * K + gk]) : 0.0f;
            }
            break;
        }
        case 2u: { // Q8_0
            device const block_q8_0* Wq = reinterpret_cast<device const block_q8_0*>(W);
            const uint nb = K / QK8_0;
            device const block_q8_0* b = Wq + size_t(gn) * nb + (k0 >> 5);
            const float d = float(b->d);
            for (uint i = 0u; i < 8u; ++i) {
                sb[(k_local + i) * MOE_BN + n_local] = d * float(b->qs[k_local + i]);
            }
            break;
        }
        case 3u: { // Q4_K
            device const block_q4_k* Wq = reinterpret_cast<device const block_q4_k*>(W);
            const uint nb = K / QK_K;
            device const block_q4_k* b = Wq + size_t(gn) * nb + (k0 >> 8);
            const uint ib_sub = (k0 & 255u) >> 5;
            const uint il = ib_sub >> 1;
            const bool hi = (ib_sub & 1u) != 0;
            uint sc, mn;
            moe_unpack_q4k_scale_min(ib_sub, b->scales, sc, mn);
            const float dl = float(b->d) * float(sc);
            const float dm = float(b->dmin) * float(mn);
            for (uint i = 0u; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[il * 32u + k_local + i];
                const uint q = hi ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * MOE_BN + n_local] = dl * float(q) - dm;
            }
            break;
        }
        case 4u: { // Q5_K
            device const block_q5_k* Wq = reinterpret_cast<device const block_q5_k*>(W);
            const uint nb = K / QK_K;
            device const block_q5_k* b = Wq + size_t(gn) * nb + (k0 >> 8);
            const uint ib_sub = (k0 & 255u) >> 5;
            const uint il = ib_sub >> 1;
            const bool hi = (ib_sub & 1u) != 0;
            const uint8_t hm = uint8_t(1u << ib_sub);
            uint sc, mn;
            moe_unpack_q4k_scale_min(ib_sub, b->scales, sc, mn);
            const float dl = float(b->d) * float(sc);
            const float dm = float(b->dmin) * float(mn);
            for (uint i = 0u; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[il * 32u + k_local + i];
                const uint8_t qhbyte = b->qh[k_local + i];
                const uint q = (hi ? (qbyte >> 4) : (qbyte & 0x0Fu)) + ((qhbyte & hm) ? 16u : 0u);
                sb[(k_local + i) * MOE_BN + n_local] = dl * float(q) - dm;
            }
            break;
        }
        case 5u: { // Q6_K
            device const block_q6_k* Wq = reinterpret_cast<device const block_q6_k*>(W);
            const uint nb = K / QK_K;
            device const block_q6_k* b = Wq + size_t(gn) * nb + (k0 >> 8);
            const uint ib_sub = (k0 & 255u) >> 5;
            const uint half_idx = ib_sub >> 2;
            const uint quarter = ib_sub & 3u;
            const float d = float(b->d);
            for (uint i = 0u; i < 8u; ++i) {
                const uint pos = k_local + i;
                const uint is = half_idx * 8u + quarter * 2u + (pos >> 4);
                const float sc = d * float(b->scales[is]);
                const uint ql_off = half_idx * 64u + (quarter & 1u) * 32u + pos;
                const uint qh_off = half_idx * 32u + pos;
                const uint8_t ql_byte = b->ql[ql_off];
                const uint8_t qh_byte = b->qh[qh_off];
                const uint ql4 = (quarter < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
                const uint qh2 = (qh_byte >> (quarter * 2u)) & 3u;
                const int q = int(ql4 | (qh2 << 4)) - 32;
                sb[(k_local + i) * MOE_BN + n_local] = sc * float(q);
            }
            break;
        }
        case 6u: { // IQ4_XS
            device const block_iq4_xs* Wq = reinterpret_cast<device const block_iq4_xs*>(W);
            const uint nb = K / QK_K;
            device const block_iq4_xs* b = Wq + size_t(gn) * nb + (k0 >> 8);
            const uint ib_sub = (k0 & 255u) >> 5;
            const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
            const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
            const int ls = int(low4 | (high2 << 4)) - 32;
            const float dl = float(b->d) * float(ls);
            const bool hi_half = (k_local >= 16u);
            const uint l_off = k_local & 15u;
            for (uint i = 0u; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[16u * ib_sub + l_off + i];
                const uint q = hi_half ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * MOE_BN + n_local] = dl * float(kvalues_iq4nl[q]);
            }
            break;
        }
        case 7u: { // IQ4_NL
            device const block_iq4_nl* Wq = reinterpret_cast<device const block_iq4_nl*>(W);
            const uint nb = K / QK8_0;
            device const block_iq4_nl* b = Wq + size_t(gn) * nb + (k0 >> 5);
            const float d = float(b->d);
            const bool hi_half = (k_local >= 16u);
            const uint l_off = k_local & 15u;
            for (uint i = 0u; i < 8u; ++i) {
                const uint8_t qbyte = b->qs[l_off + i];
                const uint q = hi_half ? (qbyte >> 4) : (qbyte & 0x0Fu);
                sb[(k_local + i) * MOE_BN + n_local] = d * float(kvalues_iq4nl[q]);
            }
            break;
        }
        case 8u: { // IQ3_S
            device const block_iq3_s* Wq = reinterpret_cast<device const block_iq3_s*>(W);
            const uint nb = K / QK_K;
            device const block_iq3_s* b = Wq + size_t(gn) * nb + (k0 >> 8);
            const uint ib_sub = (k0 & 255u) >> 5;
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
            for (uint j = 0u; j < 4u; ++j) {
                const float m1 = float((g1 >> (8u * j)) & 0xFFu);
                const float m2 = float((g2 >> (8u * j)) & 0xFFu);
                const float sg1 = (sign_byte & (1u << j)) ? -1.0f : 1.0f;
                const float sg2 = (sign_byte & (16u << j)) ? -1.0f : 1.0f;
                sb[(k_local + j) * MOE_BN + n_local] = db * m1 * sg1;
                sb[(k_local + 4u + j) * MOE_BN + n_local] = db * m2 * sg2;
            }
            break;
        }
    }
}

inline void moe_mma_tile(threadgroup float* sa,
                         threadgroup float* sb,
                         uint sgitg,
                         thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    for (uint kk = 0u; kk < MOE_BK; kk += 8u) {
        simdgroup_float8x8 ma0, ma1, mb0, mb1;
        simdgroup_load(ma0, sa + (sg_m + 0u) * MOE_BK + kk, MOE_BK);
        simdgroup_load(ma1, sa + (sg_m + 8u) * MOE_BK + kk, MOE_BK);
        simdgroup_load(mb0, sb + kk * MOE_BN + (sg_n + 0u), MOE_BN);
        simdgroup_load(mb1, sb + kk * MOE_BN + (sg_n + 8u), MOE_BN);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
}

// Single-threadgroup GPU bin & tile-worklist builder for prefill.
// Grid: (1, 1, 1), Threadgroup: (256, 1, 1).
kernel void moe_count_and_bin(device const uint* topk_ids [[buffer(0)]],
                              device atomic_uint* expert_counts [[buffer(1)]],
                              device uint* expert_offsets [[buffer(2)]],
                              device uint* sorted_pairs [[buffer(3)]],
                              device MoETileInfo* tile_info [[buffer(4)]],
                              device uint* indirect_gate_up [[buffer(5)]],
                              device uint* indirect_down [[buffer(6)]],
                              constant MoEParams& p [[buffer(7)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint total_pairs = p.num_tokens * p.top_k;
    for (uint e = tid; e < p.num_experts; e += 256u) {
        atomic_store_explicit(&expert_counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint idx = tid; idx < total_pairs; idx += 256u) {
        const uint e = topk_ids[idx];
        atomic_fetch_add_explicit(&expert_counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        uint offset = 0u;
        uint tile_idx = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint cnt = atomic_load_explicit(&expert_counts[e], memory_order_relaxed);
            expert_offsets[e] = offset;
            atomic_store_explicit(&expert_counts[e], offset, memory_order_relaxed);
            const uint ntiles = (cnt + 31u) >> 5;
            for (uint t = 0u; t < ntiles; ++t) {
                const uint start = offset + t * 32u;
                const uint rem = cnt - t * 32u;
                tile_info[tile_idx++] = MoETileInfo{e, start, min(32u, rem)};
            }
            offset += cnt;
        }
        expert_offsets[p.num_experts] = offset;
        indirect_gate_up[0] = (p.d_ff_exp + 31u) >> 5;
        indirect_gate_up[1] = tile_idx;
        indirect_gate_up[2] = 1u;
        indirect_down[0] = (p.d_model + 31u) >> 5;
        indirect_down[1] = tile_idx;
        indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint idx = tid; idx < total_pairs; idx += 256u) {
        const uint e = topk_ids[idx];
        const uint pos = atomic_fetch_add_explicit(&expert_counts[e], 1u, memory_order_relaxed);
        sorted_pairs[pos] = idx;
    }
}

// Prefill Stage 1: Indirect Tiled Gather-GEMM (Gate + Up + Activation).
// Indirect Grid: (ceil_div(d_ff_exp, 32), total_tiles, 1), Threadgroup: (128, 1, 1).
kernel void moe_gate_up_gemm(device const uint8_t* expert_cache [[buffer(0)]],
                             device const uint8_t* staging_ring [[buffer(1)]],
                             device const MoEExpertSlot* slot_table [[buffer(2)]],
                             device const void* x [[buffer(3)]],
                             device const uint* sorted_pairs [[buffer(4)]],
                             device const MoETileInfo* tile_info [[buffer(5)]],
                             device float* h_out [[buffer(6)]],
                             constant MoEParams& p [[buffer(7)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const MoETileInfo tile = tile_info[tgpig.y];
    const uint n0 = tgpig.x * MOE_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    threadgroup float sa[MOE_BM * MOE_BK];
    threadgroup float sb[MOE_BK * MOE_BN];

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint m_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint token_idx = (m_local < tile.pair_count)
        ? (sorted_pairs[tile.pair_start + m_local] / p.top_k)
        : 0u;

    for (uint k0 = 0u; k0 < p.d_model; k0 += MOE_BK) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint gk = k0 + k_local + i;
            float val = 0.0f;
            if (m_local < tile.pair_count && gk < p.d_model) {
                val = load_act_f32(x, token_idx * p.d_model + gk, x_f16);
            }
            sa[m_local * MOE_BK + k_local + i] = val;
        }
        moe_load_b_tile(w_gate, p.d_ff_exp, p.d_model, n0, k0, p.wtype, tid, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_mma_tile(sa, sb, sgitg, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        moe_load_b_tile(w_up, p.d_ff_exp, p.d_model, n0, k0, p.wtype, tid, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_mma_tile(sa, sb, sgitg, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    simdgroup_store(acc_g[0][0], sa + (sg_m + 0u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc_g[0][1], sa + (sg_m + 0u) * MOE_BN + (sg_n + 8u), MOE_BN);
    simdgroup_store(acc_g[1][0], sa + (sg_m + 8u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc_g[1][1], sa + (sg_m + 8u) * MOE_BN + (sg_n + 8u), MOE_BN);
    simdgroup_store(acc_u[0][0], sb + (sg_m + 0u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc_u[0][1], sb + (sg_m + 0u) * MOE_BN + (sg_n + 8u), MOE_BN);
    simdgroup_store(acc_u[1][0], sb + (sg_m + 8u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc_u[1][1], sb + (sg_m + 8u) * MOE_BN + (sg_n + 8u), MOE_BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_local < tile.pair_count) {
        const uint pair_idx = tile.pair_start + m_local;
        for (uint i = 0u; i < 8u; ++i) {
            const uint gn = n0 + k_local + i;
            if (gn < p.d_ff_exp) {
                const float g = sa[m_local * MOE_BN + k_local + i];
                const float u = sb[m_local * MOE_BN + k_local + i];
                h_out[size_t(pair_idx) * p.d_ff_exp + gn] = moe_apply_act(g, u, p.activation);
            }
        }
    }
}

// Prefill Stage 2: Indirect Tiled Gather-GEMM (Down projection).
// Indirect Grid: (ceil_div(d_model, 32), total_tiles, 1), Threadgroup: (128, 1, 1).
kernel void moe_down_gemm(device const uint8_t* expert_cache [[buffer(0)]],
                          device const uint8_t* staging_ring [[buffer(1)]],
                          device const MoEExpertSlot* slot_table [[buffer(2)]],
                          device const float* down_scale [[buffer(3)]],
                          device const float* h_in [[buffer(4)]],
                          device const uint* sorted_pairs [[buffer(5)]],
                          device const MoETileInfo* tile_info [[buffer(6)]],
                          device const float* topk_weights [[buffer(7)]],
                          device float* y_out [[buffer(8)]],
                          constant MoEParams& p [[buffer(9)]],
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const MoETileInfo tile = tile_info[tgpig.y];
    const uint n0 = tgpig.x * MOE_BN;
    if (n0 >= p.d_model) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const float escale = has_scale ? down_scale[tile.expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.down_offset_in_slot);

    threadgroup float sa[MOE_BM * MOE_BK];
    threadgroup float sb[MOE_BK * MOE_BN];

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint m_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint pair_idx = tile.pair_start + m_local;

    for (uint k0 = 0u; k0 < p.d_ff_exp; k0 += MOE_BK) {
        for (uint i = 0u; i < 8u; ++i) {
            const uint gk = k0 + k_local + i;
            float val = 0.0f;
            if (m_local < tile.pair_count && gk < p.d_ff_exp) {
                val = h_in[size_t(pair_idx) * p.d_ff_exp + gk];
            }
            sa[m_local * MOE_BK + k_local + i] = val;
        }
        moe_load_b_tile(w_down, p.d_model, p.d_ff_exp, n0, k0, p.down_wtype, tid, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_mma_tile(sa, sb, sgitg, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    simdgroup_store(acc[0][0], sa + (sg_m + 0u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc[0][1], sa + (sg_m + 0u) * MOE_BN + (sg_n + 8u), MOE_BN);
    simdgroup_store(acc[1][0], sa + (sg_m + 8u) * MOE_BN + (sg_n + 0u), MOE_BN);
    simdgroup_store(acc[1][1], sa + (sg_m + 8u) * MOE_BN + (sg_n + 8u), MOE_BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_local < tile.pair_count) {
        const uint orig_pair = sorted_pairs[pair_idx];
        const float rw = topk_weights[orig_pair] * escale;
        for (uint i = 0u; i < 8u; ++i) {
            const uint gn = n0 + k_local + i;
            if (gn < p.d_model) {
                y_out[size_t(orig_pair) * p.d_model + gn] = rw * sa[m_local * MOE_BN + k_local + i];
            }
        }
    }
}

// Prefill Stage 3: Deterministic FP32 top-k weighted reduction per token.
// Grid: (ceil_div(d_model, 256), num_tokens, 1), Threadgroup: (256, 1, 1).
kernel void moe_reduce_tokens(device const float* y_in [[buffer(0)]],
                              device void* out [[buffer(1)]],
                              constant MoEParams& p [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= p.d_model || tok >= p.num_tokens) return;

    const bool out_f16 = (p.flags & 2u) != 0;
    float sum = 0.0f;
    for (uint k_idx = 0u; k_idx < p.top_k; ++k_idx) {
        sum += y_in[size_t(tok * p.top_k + k_idx) * p.d_model + col];
    }
    store_act_f32(out, size_t(tok) * p.d_model + col, sum, out_f16);
}
