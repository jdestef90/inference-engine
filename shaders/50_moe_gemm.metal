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
    uint flags;              // bit 0: x_is_f16, bit 1: out_is_f16, bit 2: has_down_scale,
                             // bit 3: has_resolved_topk_slots
    uint slot_stride_bytes;
    uint gate_offset_in_slot;
    uint up_offset_in_slot;
    uint down_offset_in_slot;
    uint down_wtype;
};

// GPU router finalize: consumes the top-k candidates the top-k shader selected
// from the router logits, writes expert ids and softmax weights, resolves each
// routed expert to its slot-table row offset, and reports whether any routed
// expert is not resident (so the host only intervenes on a miss).
struct MoERouterParams {
    uint num_experts;
    uint top_k;
    uint renormalize;
    uint pad;
};

kernel void moe_router_finalize(device const TopKCandidate* candidates [[buffer(0)]],
                                device const float* logits [[buffer(1)]],
                                device const MoEExpertSlot* slot_table [[buffer(2)]],
                                device uint* topk_ids [[buffer(3)]],
                                device float* topk_weights [[buffer(4)]],
                                device MoEExpertSlot* topk_slots [[buffer(5)]],
                                device uint* miss_flag [[buffer(6)]],
                                constant MoERouterParams& p [[buffer(7)]],
                                uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;

    float max_logit = candidates[0].logit;
    float sum = 0.0f;
    if (p.renormalize != 0u) {
        // Renormalized top-k weights need only the selected logits: the
        // global softmax factor cancels in p_i / sum_topk p.
        for (uint k = 0; k < p.top_k; ++k) {
            sum += exp(candidates[k].logit - max_logit);
        }
    } else {
        for (uint e = 0; e < p.num_experts; ++e) {
            max_logit = max(max_logit, logits[e]);
        }
        for (uint e = 0; e < p.num_experts; ++e) {
            sum += exp(logits[e] - max_logit);
        }
    }

    uint miss = 0u;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint expert_id = candidates[k].token_id;
        const MoEExpertSlot slot = slot_table[expert_id];
        topk_ids[k] = expert_id;
        topk_weights[k] = exp(candidates[k].logit - max_logit) / sum;
        topk_slots[k] = slot;
        if (slot.pool_id > 1u) miss = 1u;
    }
    miss_flag[0] = miss;
}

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

// Resolve a routed expert's row offset: a GPU-derived slot (router finalize)
// when available, otherwise the slot table indexed by the expert id.
inline device const uint8_t* moe_routed_ptr(device const uint8_t* expert_cache,
                                            device const uint8_t* staging_ring,
                                            device const MoEExpertSlot* slot_table,
                                            device const MoEExpertSlot* topk_slots,
                                            device const uint* topk_ids,
                                            uint k_idx,
                                            uint flags,
                                            uint slot_stride_bytes,
                                            uint offset_in_slot) {
    const MoEExpertSlot s = (flags & 8u) != 0u ? topk_slots[k_idx] : slot_table[topk_ids[k_idx]];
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

inline float4 moe_iq4nl_lo4(uchar4 q) {
    return float4(kvalues_iq4nl_f[q.x & 0x0Fu], kvalues_iq4nl_f[q.y & 0x0Fu],
                  kvalues_iq4nl_f[q.z & 0x0Fu], kvalues_iq4nl_f[q.w & 0x0Fu]);
}

inline float4 moe_iq4nl_hi4(uchar4 q) {
    return float4(kvalues_iq4nl_f[q.x >> 4], kvalues_iq4nl_f[q.y >> 4],
                  kvalues_iq4nl_f[q.z >> 4], kvalues_iq4nl_f[q.w >> 4]);
}

inline float moe_dot_q4_k_block(device const block_q4_k* b, uint ir, uint il,
                                float4 x_lo0, float4 x_lo1, float4 x_hi0, float4 x_hi1,
                                float sum_x_lo, float sum_x_hi) {
    const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
    device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
    const uint32_t km0 = s32[0];
    const uint32_t km1 = s32[1];
    const uint32_t km2 = s32[2];
    const uint sh = 16u * (ir & 1u);
    const uint32_t lo = (km2 >> sh) & 0xFFFFu;
    const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
    const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
    const bool hi_ir = (ir >= 2u);
    const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
    const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
    const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
    const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

    const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 32u * ir + il);
    const uchar4 q0 = as_type<uchar4>(q64.x);
    const uchar4 q1 = as_type<uchar4>(q64.y);

    const float dot_lo = dot(float4(q0 & 0x0Fu), x_lo0) + dot(float4(q1 & 0x0Fu), x_lo1);
    const float dot_hi = dot(float4(q0 >> 4),    x_hi0) + dot(float4(q1 >> 4),    x_hi1);

    return dd.x * (sc0 * dot_lo + sc1 * dot_hi) - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
}

inline float moe_dot_q5_k_block(device const block_q5_k* b, uint ir, uint il, uint sh0, uint sh1,
                                float4 x_lo0, float4 x_lo1, float4 x_hi0, float4 x_hi1,
                                float sum_x_lo, float sum_x_hi) {
    const float2 dd = float2(*reinterpret_cast<device const half2*>(b));
    device const uint32_t* s32 = reinterpret_cast<device const uint32_t*>(b->scales);
    const uint32_t km0 = s32[0];
    const uint32_t km1 = s32[1];
    const uint32_t km2 = s32[2];
    const uint sh = 16u * (ir & 1u);
    const uint32_t lo = (km2 >> sh) & 0xFFFFu;
    const uint32_t hi0 = (km0 >> sh) & 0xFFFFu;
    const uint32_t hi1 = (km1 >> sh) & 0xFFFFu;
    const bool hi_ir = (ir >= 2u);
    const float sc0 = float(select((km0 >> sh) & 0x3Fu, (lo & 0x0Fu) | (((hi0 >> 6) << 4) & 0x30u), hi_ir));
    const float sc1 = float(select((km0 >> (sh + 8u)) & 0x3Fu, ((lo >> 8) & 0x0Fu) | (((hi0 >> 14) << 4) & 0x30u), hi_ir));
    const float m0  = float(select((km1 >> sh) & 0x3Fu, ((lo >> 4) & 0x0Fu) | (((hi1 >> 6) << 4) & 0x30u), hi_ir));
    const float m1  = float(select((km1 >> (sh + 8u)) & 0x3Fu, ((lo >> 12) & 0x0Fu) | (((hi1 >> 14) << 4) & 0x30u), hi_ir));

    const uint2 q64 = *reinterpret_cast<device const uint2*>(b->qs + 32u * ir + il);
    const uint2 h64 = *reinterpret_cast<device const uint2*>(b->qh + il);
    const uchar4 q0 = as_type<uchar4>(q64.x);
    const uchar4 q1 = as_type<uchar4>(q64.y);
    const uchar4 hm0 = as_type<uchar4>(h64.x);
    const uchar4 hm1 = as_type<uchar4>(h64.y);

    const float4 q_lo0 = float4((q0 & 0x0Fu) | (((hm0 >> sh0) & 1u) << 4));
    const float4 q_lo1 = float4((q1 & 0x0Fu) | (((hm1 >> sh0) & 1u) << 4));
    const float4 q_hi0 = float4((q0 >> 4)    | (((hm0 >> sh1) & 1u) << 4));
    const float4 q_hi1 = float4((q1 >> 4)    | (((hm1 >> sh1) & 1u) << 4));

    const float dot_lo = dot(q_lo0, x_lo0) + dot(q_lo1, x_lo1);
    const float dot_hi = dot(q_hi0, x_hi0) + dot(q_hi1, x_hi1);

    return dd.x * (sc0 * dot_lo + sc1 * dot_hi) - dd.y * (m0 * sum_x_lo + m1 * sum_x_hi);
}

inline float moe_dot_q6_k_block(device const block_q6_k* b, uint half_idx, uint il, uint is,
                                float4 x0, float4 x1, float4 x2, float4 x3) {
    device const uint8_t* ql = b->ql + 64u * half_idx + il;
    device const uint8_t* qh = b->qh + 32u * half_idx + il;
    device const int8_t* sc = b->scales + 8u * half_idx + is;

    const uchar4 ql0 = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(ql)));
    const uchar4 ql1 = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(ql + 32u)));
    const uchar4 qh0 = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(qh)));

    const float4 q1 = float4(int4((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32);
    const float4 q2 = float4(int4((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32);
    const float4 q3 = float4(int4((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32);
    const float4 q4 = float4(int4((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32);

    const float d = float(b->d);
    const float acc = float(sc[0]) * dot(q1, x0)
                    + float(sc[2]) * dot(q2, x1)
                    + float(sc[4]) * dot(q3, x2)
                    + float(sc[6]) * dot(q4, x3);
    return d * acc;
}

inline float moe_dot_iq4_xs_sub(device const block_iq4_xs* b, uint ib_sub,
                                float4 x_lo0, float4 x_lo1, float4 x_lo2, float4 x_lo3,
                                float4 x_hi0, float4 x_hi1, float4 x_hi2, float4 x_hi3) {
    const uint low4 = (b->scales_l[ib_sub >> 1] >> (4u * (ib_sub & 1u))) & 0x0Fu;
    const uint high2 = (b->scales_h >> (2u * ib_sub)) & 0x03u;
    const int ls = int(low4 | (high2 << 4)) - 32;
    const float dl = float(b->d) * float(ls);
    const uint2 q_lo = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub);
    const uint2 q_hi = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + 8u);
    const uchar4 q0 = as_type<uchar4>(q_lo.x);
    const uchar4 q1 = as_type<uchar4>(q_lo.y);
    const uchar4 q2 = as_type<uchar4>(q_hi.x);
    const uchar4 q3 = as_type<uchar4>(q_hi.y);
    const float acc = dot(moe_iq4nl_lo4(q0), x_lo0) + dot(moe_iq4nl_lo4(q1), x_lo1)
                    + dot(moe_iq4nl_lo4(q2), x_lo2) + dot(moe_iq4nl_lo4(q3), x_lo3)
                    + dot(moe_iq4nl_hi4(q0), x_hi0) + dot(moe_iq4nl_hi4(q1), x_hi1)
                    + dot(moe_iq4nl_hi4(q2), x_hi2) + dot(moe_iq4nl_hi4(q3), x_hi3);
    return dl * acc;
}

inline float moe_dot_iq3_s_sub(device const block_iq3_s* b, uint ib_sub,
                               float4 x0, float4 x1, float4 x2, float4 x3,
                               float4 x4, float4 x5, float4 x6, float4 x7) {
    const uint8_t s_byte = b->scales[ib_sub >> 1];
    const uint s4 = (ib_sub & 1u) ? (s_byte >> 4) : (s_byte & 0x0Fu);
    const float db = float(b->d) * float(1u + 2u * s4);
    const uint qh_byte = b->qh[ib_sub];
    const ushort4 qs_vec = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + ib_sub * 8u));
    const uchar4 sign_bytes = as_type<uchar4>(ushort2(*reinterpret_cast<device const packed_ushort2*>(b->signs + ib_sub * 4u)));

    auto dot8 = [&](uint qs16, uint sign_byte, uint l, float4 xa, float4 xb) -> float {
        const uint idx1 = (qs16 & 0xFFu) | ((qh_byte << (8u - 2u * l)) & 256u);
        const uint idx2 = (qs16 >> 8)     | ((qh_byte << (7u - 2u * l)) & 256u);
        const uint32_t g1 = iq3s_grid[idx1];
        const uint32_t g2 = iq3s_grid[idx2];
        const float4 w1 = float4(
            float((g1 >>  0) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x01u) != 0u),
            float((g1 >>  8) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x02u) != 0u),
            float((g1 >> 16) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x04u) != 0u),
            float((g1 >> 24) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x08u) != 0u));
        const float4 w2 = float4(
            float((g2 >>  0) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x10u) != 0u),
            float((g2 >>  8) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x20u) != 0u),
            float((g2 >> 16) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x40u) != 0u),
            float((g2 >> 24) & 0xFFu) * select(1.0f, -1.0f, (sign_byte & 0x80u) != 0u));
        return dot(w1, xa) + dot(w2, xb);
    };

    const float acc = dot8(uint(qs_vec.x), uint(sign_bytes.x), 0u, x0, x1)
                    + dot8(uint(qs_vec.y), uint(sign_bytes.y), 1u, x2, x3)
                    + dot8(uint(qs_vec.z), uint(sign_bytes.z), 2u, x4, x5)
                    + dot8(uint(qs_vec.w), uint(sign_bytes.w), 3u, x6, x7);
    return db * acc;
}

// Computes partial dot products for 4 consecutive rows [row0 .. row0+3] of W0 [N, K]
// (and optionally W1 [N, K] when DUAL==true) against x[x_offset_elems .. x_offset_elems+K-1],
// loading x ONCE per block and using a branchless 4-row unrolled fast path.
template <bool DUAL>
inline void moe_gemv_4rows_impl(device const uint8_t* W0,
                                device const uint8_t* W1,
                                uint row0,
                                uint N,
                                uint K,
                                uint wtype,
                                device const void* x,
                                uint x_offset_elems,
                                bool x_f16,
                                uint tiisg,
                                thread float sum0[4],
                                thread float sum1[4]) {
    // Clamp out-of-bounds tail rows to N-1 so all 4 rows execute branchlessly;
    // callers guard stores with (row0 + r) < N.
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    switch (wtype) {
        case 0u: { // F32
            device const float* Wf0 = reinterpret_cast<device const float*>(W0);
            device const float* Wf1 = DUAL ? reinterpret_cast<device const float*>(W1) : nullptr;
            const uint k_vec = K & ~3u;
            for (uint k = tiisg * 4u; k < k_vec; k += 128u) {
                const float4 xv = moe_load_act4_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t idx = size_t(rows[r]) * K + k;
                    sum0[r] += dot(*reinterpret_cast<device const float4*>(Wf0 + idx), xv);
                    if (DUAL) sum1[r] += dot(*reinterpret_cast<device const float4*>(Wf1 + idx), xv);
                }
            }
            for (uint k = k_vec + tiisg; k < K; k += 32u) {
                const float xv = load_act_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t idx = size_t(rows[r]) * K + k;
                    sum0[r] += Wf0[idx] * xv;
                    if (DUAL) sum1[r] += Wf1[idx] * xv;
                }
            }
            break;
        }
        case 1u: { // F16
            device const half* Wh0 = reinterpret_cast<device const half*>(W0);
            device const half* Wh1 = DUAL ? reinterpret_cast<device const half*>(W1) : nullptr;
            const uint k_vec = K & ~3u;
            for (uint k = tiisg * 4u; k < k_vec; k += 128u) {
                const float4 xv = moe_load_act4_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t idx = size_t(rows[r]) * K + k;
                    sum0[r] += dot(float4(*reinterpret_cast<device const half4*>(Wh0 + idx)), xv);
                    if (DUAL) sum1[r] += dot(float4(*reinterpret_cast<device const half4*>(Wh1 + idx)), xv);
                }
            }
            for (uint k = k_vec + tiisg; k < K; k += 32u) {
                const float xv = load_act_f32(x, x_offset_elems + k, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t idx = size_t(rows[r]) * K + k;
                    sum0[r] += float(Wh0[idx]) * xv;
                    if (DUAL) sum1[r] += float(Wh1[idx]) * xv;
                }
            }
            break;
        }
        case 2u: { // Q8_0 (2 threads/block -> 16 blocks/iter, ushort4 wide load)
            device const block_q8_0* Wq0 = reinterpret_cast<device const block_q8_0*>(W0);
            device const block_q8_0* Wq1 = DUAL ? reinterpret_cast<device const block_q8_0*>(W1) : nullptr;
            const uint nb = K / QK8_0;
            const uint ib_step = tiisg >> 1;
            const uint il = (tiisg & 1u) * 16u;
            for (uint ib = ib_step; ib < nb; ib += 16u) {
                const uint bx = x_offset_elems + ib * QK8_0 + il;
                const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                const float4 x2 = moe_load_act4_f32(x, bx +  8u, x_f16);
                const float4 x3 = moe_load_act4_f32(x, bx + 12u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    device const block_q8_0* b0 = Wq0 + bidx;
                    const ushort4 u0a = ushort4(*reinterpret_cast<device const packed_ushort4*>(b0->qs + il));
                    const ushort4 u0b = ushort4(*reinterpret_cast<device const packed_ushort4*>(b0->qs + il + 8u));
                    const char4 w00 = as_type<char4>(uint(u0a.x) | (uint(u0a.y) << 16));
                    const char4 w01 = as_type<char4>(uint(u0a.z) | (uint(u0a.w) << 16));
                    const char4 w02 = as_type<char4>(uint(u0b.x) | (uint(u0b.y) << 16));
                    const char4 w03 = as_type<char4>(uint(u0b.z) | (uint(u0b.w) << 16));
                    sum0[r] += float(b0->d) * (dot(float4(w00), x0) + dot(float4(w01), x1)
                                             + dot(float4(w02), x2) + dot(float4(w03), x3));
                    if (DUAL) {
                        device const block_q8_0* b1 = Wq1 + bidx;
                        const ushort4 u1a = ushort4(*reinterpret_cast<device const packed_ushort4*>(b1->qs + il));
                        const ushort4 u1b = ushort4(*reinterpret_cast<device const packed_ushort4*>(b1->qs + il + 8u));
                        const char4 w10 = as_type<char4>(uint(u1a.x) | (uint(u1a.y) << 16));
                        const char4 w11 = as_type<char4>(uint(u1a.z) | (uint(u1a.w) << 16));
                        const char4 w12 = as_type<char4>(uint(u1b.x) | (uint(u1b.y) << 16));
                        const char4 w13 = as_type<char4>(uint(u1b.z) | (uint(u1b.w) << 16));
                        sum1[r] += float(b1->d) * (dot(float4(w10), x0) + dot(float4(w11), x1)
                                                 + dot(float4(w12), x2) + dot(float4(w13), x3));
                    }
                }
            }
            break;
        }
        case 3u: { // Q4_K (16 threads/block, 2 blocks/iter unrolled 2x = 4 blocks/iter)
            device const block_q4_k* Wq0 = reinterpret_cast<device const block_q4_k*>(W0);
            device const block_q4_k* Wq1 = DUAL ? reinterpret_cast<device const block_q4_k*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint ir = t16 >> 2;
            const uint il = (t16 & 3u) * 8u;
            uint ib = ib_local;
            for (; ib + 2u < nb; ib += 4u) {
                const uint bx0 = x_offset_elems + ib * QK_K + ir * 64u + il;
                const float4 x0_lo0 = moe_load_act4_f32(x, bx0 + 0u, x_f16);
                const float4 x0_lo1 = moe_load_act4_f32(x, bx0 + 4u, x_f16);
                const float4 x0_hi0 = moe_load_act4_f32(x, bx0 + 32u, x_f16);
                const float4 x0_hi1 = moe_load_act4_f32(x, bx0 + 36u, x_f16);
                const float sx0_lo = x0_lo0.x + x0_lo0.y + x0_lo0.z + x0_lo0.w +
                                     x0_lo1.x + x0_lo1.y + x0_lo1.z + x0_lo1.w;
                const float sx0_hi = x0_hi0.x + x0_hi0.y + x0_hi0.z + x0_hi0.w +
                                     x0_hi1.x + x0_hi1.y + x0_hi1.z + x0_hi1.w;

                const uint bx1 = bx0 + 2u * QK_K;
                const float4 x1_lo0 = moe_load_act4_f32(x, bx1 + 0u, x_f16);
                const float4 x1_lo1 = moe_load_act4_f32(x, bx1 + 4u, x_f16);
                const float4 x1_hi0 = moe_load_act4_f32(x, bx1 + 32u, x_f16);
                const float4 x1_hi1 = moe_load_act4_f32(x, bx1 + 36u, x_f16);
                const float sx1_lo = x1_lo0.x + x1_lo0.y + x1_lo0.z + x1_lo0.w +
                                     x1_lo1.x + x1_lo1.y + x1_lo1.z + x1_lo1.w;
                const float sx1_hi = x1_hi0.x + x1_hi0.y + x1_hi0.z + x1_hi0.w +
                                     x1_hi1.x + x1_hi1.y + x1_hi1.z + x1_hi1.w;

                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q4_k_block(Wq0 + bidx,      ir, il, x0_lo0, x0_lo1, x0_hi0, x0_hi1, sx0_lo, sx0_hi)
                             + moe_dot_q4_k_block(Wq0 + bidx + 2u, ir, il, x1_lo0, x1_lo1, x1_hi0, x1_hi1, sx1_lo, sx1_hi);
                    if (DUAL) {
                        sum1[r] += moe_dot_q4_k_block(Wq1 + bidx,      ir, il, x0_lo0, x0_lo1, x0_hi0, x0_hi1, sx0_lo, sx0_hi)
                                 + moe_dot_q4_k_block(Wq1 + bidx + 2u, ir, il, x1_lo0, x1_lo1, x1_hi0, x1_hi1, sx1_lo, sx1_hi);
                    }
                }
            }
            for (; ib < nb; ib += 2u) {
                const uint bx = x_offset_elems + ib * QK_K + ir * 64u + il;
                const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                const float sum_x_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                       x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                const float sum_x_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                       x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q4_k_block(Wq0 + bidx, ir, il, x_lo0, x_lo1, x_hi0, x_hi1, sum_x_lo, sum_x_hi);
                    if (DUAL) sum1[r] += moe_dot_q4_k_block(Wq1 + bidx, ir, il, x_lo0, x_lo1, x_hi0, x_hi1, sum_x_lo, sum_x_hi);
                }
            }
            break;
        }
        case 4u: { // Q5_K (16 threads/block, 2 blocks/iter unrolled 2x = 4 blocks/iter)
            device const block_q5_k* Wq0 = reinterpret_cast<device const block_q5_k*>(W0);
            device const block_q5_k* Wq1 = DUAL ? reinterpret_cast<device const block_q5_k*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint ir = t16 >> 2;
            const uint il = (t16 & 3u) * 8u;
            const uint sh0 = 2u * ir;
            const uint sh1 = 2u * ir + 1u;
            uint ib = ib_local;
            for (; ib + 2u < nb; ib += 4u) {
                const uint bx0 = x_offset_elems + ib * QK_K + ir * 64u + il;
                const float4 x0_lo0 = moe_load_act4_f32(x, bx0 + 0u, x_f16);
                const float4 x0_lo1 = moe_load_act4_f32(x, bx0 + 4u, x_f16);
                const float4 x0_hi0 = moe_load_act4_f32(x, bx0 + 32u, x_f16);
                const float4 x0_hi1 = moe_load_act4_f32(x, bx0 + 36u, x_f16);
                const float sx0_lo = x0_lo0.x + x0_lo0.y + x0_lo0.z + x0_lo0.w +
                                     x0_lo1.x + x0_lo1.y + x0_lo1.z + x0_lo1.w;
                const float sx0_hi = x0_hi0.x + x0_hi0.y + x0_hi0.z + x0_hi0.w +
                                     x0_hi1.x + x0_hi1.y + x0_hi1.z + x0_hi1.w;

                const uint bx1 = bx0 + 2u * QK_K;
                const float4 x1_lo0 = moe_load_act4_f32(x, bx1 + 0u, x_f16);
                const float4 x1_lo1 = moe_load_act4_f32(x, bx1 + 4u, x_f16);
                const float4 x1_hi0 = moe_load_act4_f32(x, bx1 + 32u, x_f16);
                const float4 x1_hi1 = moe_load_act4_f32(x, bx1 + 36u, x_f16);
                const float sx1_lo = x1_lo0.x + x1_lo0.y + x1_lo0.z + x1_lo0.w +
                                     x1_lo1.x + x1_lo1.y + x1_lo1.z + x1_lo1.w;
                const float sx1_hi = x1_hi0.x + x1_hi0.y + x1_hi0.z + x1_hi0.w +
                                     x1_hi1.x + x1_hi1.y + x1_hi1.z + x1_hi1.w;

                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q5_k_block(Wq0 + bidx,      ir, il, sh0, sh1, x0_lo0, x0_lo1, x0_hi0, x0_hi1, sx0_lo, sx0_hi)
                             + moe_dot_q5_k_block(Wq0 + bidx + 2u, ir, il, sh0, sh1, x1_lo0, x1_lo1, x1_hi0, x1_hi1, sx1_lo, sx1_hi);
                    if (DUAL) {
                        sum1[r] += moe_dot_q5_k_block(Wq1 + bidx,      ir, il, sh0, sh1, x0_lo0, x0_lo1, x0_hi0, x0_hi1, sx0_lo, sx0_hi)
                                 + moe_dot_q5_k_block(Wq1 + bidx + 2u, ir, il, sh0, sh1, x1_lo0, x1_lo1, x1_hi0, x1_hi1, sx1_lo, sx1_hi);
                    }
                }
            }
            for (; ib < nb; ib += 2u) {
                const uint bx = x_offset_elems + ib * QK_K + ir * 64u + il;
                const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                const float sum_x_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                       x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                const float sum_x_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                       x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q5_k_block(Wq0 + bidx, ir, il, sh0, sh1, x_lo0, x_lo1, x_hi0, x_hi1, sum_x_lo, sum_x_hi);
                    if (DUAL) sum1[r] += moe_dot_q5_k_block(Wq1 + bidx, ir, il, sh0, sh1, x_lo0, x_lo1, x_hi0, x_hi1, sum_x_lo, sum_x_hi);
                }
            }
            break;
        }
        case 5u: { // Q6_K (16 threads/block, 2 blocks/iter unrolled 2x = 4 blocks/iter)
            device const block_q6_k* Wq0 = reinterpret_cast<device const block_q6_k*>(W0);
            device const block_q6_k* Wq1 = DUAL ? reinterpret_cast<device const block_q6_k*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint half_idx = t16 >> 3;
            const uint il = (t16 & 7u) * 4u;
            const uint is = il >> 4;
            uint ib = ib_local;
            for (; ib + 2u < nb; ib += 4u) {
                const uint bx0 = x_offset_elems + ib * QK_K + half_idx * 128u + il;
                const float4 x00 = moe_load_act4_f32(x, bx0 +  0u, x_f16);
                const float4 x01 = moe_load_act4_f32(x, bx0 + 32u, x_f16);
                const float4 x02 = moe_load_act4_f32(x, bx0 + 64u, x_f16);
                const float4 x03 = moe_load_act4_f32(x, bx0 + 96u, x_f16);

                const uint bx1 = bx0 + 2u * QK_K;
                const float4 x10 = moe_load_act4_f32(x, bx1 +  0u, x_f16);
                const float4 x11 = moe_load_act4_f32(x, bx1 + 32u, x_f16);
                const float4 x12 = moe_load_act4_f32(x, bx1 + 64u, x_f16);
                const float4 x13 = moe_load_act4_f32(x, bx1 + 96u, x_f16);

                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q6_k_block(Wq0 + bidx,      half_idx, il, is, x00, x01, x02, x03)
                             + moe_dot_q6_k_block(Wq0 + bidx + 2u, half_idx, il, is, x10, x11, x12, x13);
                    if (DUAL) {
                        sum1[r] += moe_dot_q6_k_block(Wq1 + bidx,      half_idx, il, is, x00, x01, x02, x03)
                                 + moe_dot_q6_k_block(Wq1 + bidx + 2u, half_idx, il, is, x10, x11, x12, x13);
                    }
                }
            }
            for (; ib < nb; ib += 2u) {
                const uint bx = x_offset_elems + ib * QK_K + half_idx * 128u + il;
                const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x1 = moe_load_act4_f32(x, bx + 32u, x_f16);
                const float4 x2 = moe_load_act4_f32(x, bx + 64u, x_f16);
                const float4 x3 = moe_load_act4_f32(x, bx + 96u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_q6_k_block(Wq0 + bidx, half_idx, il, is, x0, x1, x2, x3);
                    if (DUAL) sum1[r] += moe_dot_q6_k_block(Wq1 + bidx, half_idx, il, is, x0, x1, x2, x3);
                }
            }
            break;
        }
        case 6u: { // IQ4_XS (8 threads/block -> 4 blocks/iter, uint2x2 wide load, float LUT)
            device const block_iq4_xs* Wq0 = reinterpret_cast<device const block_iq4_xs*>(W0);
            device const block_iq4_xs* Wq1 = DUAL ? reinterpret_cast<device const block_iq4_xs*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 3;
            const uint ib_sub = tiisg & 7u;
            for (uint ib = ib_local; ib < nb; ib += 4u) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u;
                const float4 x_lo0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x_lo1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                const float4 x_lo2 = moe_load_act4_f32(x, bx +  8u, x_f16);
                const float4 x_lo3 = moe_load_act4_f32(x, bx + 12u, x_f16);
                const float4 x_hi0 = moe_load_act4_f32(x, bx + 16u, x_f16);
                const float4 x_hi1 = moe_load_act4_f32(x, bx + 20u, x_f16);
                const float4 x_hi2 = moe_load_act4_f32(x, bx + 24u, x_f16);
                const float4 x_hi3 = moe_load_act4_f32(x, bx + 28u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_iq4_xs_sub(Wq0 + bidx, ib_sub,
                                                  x_lo0, x_lo1, x_lo2, x_lo3,
                                                  x_hi0, x_hi1, x_hi2, x_hi3);
                    if (DUAL) {
                        sum1[r] += moe_dot_iq4_xs_sub(Wq1 + bidx, ib_sub,
                                                      x_lo0, x_lo1, x_lo2, x_lo3,
                                                      x_hi0, x_hi1, x_hi2, x_hi3);
                    }
                }
            }
            break;
        }
        case 7u: { // IQ4_NL (2 threads/block -> 16 blocks/iter, ushort4 wide load, float LUT)
            device const block_iq4_nl* Wq0 = reinterpret_cast<device const block_iq4_nl*>(W0);
            device const block_iq4_nl* Wq1 = DUAL ? reinterpret_cast<device const block_iq4_nl*>(W1) : nullptr;
            const uint nb = K / QK8_0;
            const uint ib_step = tiisg >> 1;
            const uint il = (tiisg & 1u) * 8u;
            for (uint ib = ib_step; ib < nb; ib += 16u) {
                const uint bx = x_offset_elems + ib * QK8_0 + il;
                const float4 x_lo0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x_lo1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                const float4 x_hi0 = moe_load_act4_f32(x, bx + 16u, x_f16);
                const float4 x_hi1 = moe_load_act4_f32(x, bx + 20u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    device const block_iq4_nl* b0 = Wq0 + bidx;
                    const ushort4 u0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b0->qs + il));
                    const uchar4 q0a = as_type<uchar4>(uint(u0.x) | (uint(u0.y) << 16));
                    const uchar4 q0b = as_type<uchar4>(uint(u0.z) | (uint(u0.w) << 16));
                    sum0[r] += float(b0->d) * (dot(moe_iq4nl_lo4(q0a), x_lo0) + dot(moe_iq4nl_lo4(q0b), x_lo1)
                                             + dot(moe_iq4nl_hi4(q0a), x_hi0) + dot(moe_iq4nl_hi4(q0b), x_hi1));
                    if (DUAL) {
                        device const block_iq4_nl* b1 = Wq1 + bidx;
                        const ushort4 u1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b1->qs + il));
                        const uchar4 q1a = as_type<uchar4>(uint(u1.x) | (uint(u1.y) << 16));
                        const uchar4 q1b = as_type<uchar4>(uint(u1.z) | (uint(u1.w) << 16));
                        sum1[r] += float(b1->d) * (dot(moe_iq4nl_lo4(q1a), x_lo0) + dot(moe_iq4nl_lo4(q1b), x_lo1)
                                                 + dot(moe_iq4nl_hi4(q1a), x_hi0) + dot(moe_iq4nl_hi4(q1b), x_hi1));
                    }
                }
            }
            break;
        }
        case 8u: { // IQ3_S (8 threads/block -> 4 blocks/iter, ushort4/ushort2 wide loads)
            device const block_iq3_s* Wq0 = reinterpret_cast<device const block_iq3_s*>(W0);
            device const block_iq3_s* Wq1 = DUAL ? reinterpret_cast<device const block_iq3_s*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 3;
            const uint ib_sub = tiisg & 7u;
            for (uint ib = ib_local; ib < nb; ib += 4u) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u;
                const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                const float4 x2 = moe_load_act4_f32(x, bx +  8u, x_f16);
                const float4 x3 = moe_load_act4_f32(x, bx + 12u, x_f16);
                const float4 x4 = moe_load_act4_f32(x, bx + 16u, x_f16);
                const float4 x5 = moe_load_act4_f32(x, bx + 20u, x_f16);
                const float4 x6 = moe_load_act4_f32(x, bx + 24u, x_f16);
                const float4 x7 = moe_load_act4_f32(x, bx + 28u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    sum0[r] += moe_dot_iq3_s_sub(Wq0 + bidx, ib_sub, x0, x1, x2, x3, x4, x5, x6, x7);
                    if (DUAL) sum1[r] += moe_dot_iq3_s_sub(Wq1 + bidx, ib_sub, x0, x1, x2, x3, x4, x5, x6, x7);
                }
            }
            break;
        }
    }
}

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
    float unused[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    moe_gemv_4rows_impl<false>(W, nullptr, row0, N, K, wtype, x, x_offset_elems, x_f16, tiisg, sumf, unused);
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
                             device const MoEExpertSlot* topk_slots [[buffer(7)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint tiisg [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const uint k_idx = tgpig.y;
    const bool x_f16 = (p.flags & 1u) != 0;

    device const uint8_t* w_gate = moe_routed_ptr(
        expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
        p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_routed_ptr(
        expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
        p.slot_stride_bytes, p.up_offset_in_slot);

    float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    moe_gemv_4rows_impl<true>(w_gate, w_up, row0, p.d_ff_exp, p.d_model, p.wtype,
                              x, 0u, x_f16, tiisg, sum_g, sum_u);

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
                                 device const MoEExpertSlot* topk_slots [[buffer(9)]],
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
        device const uint8_t* w_down = moe_routed_ptr(
            expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
            p.slot_stride_bytes, p.down_offset_in_slot);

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
