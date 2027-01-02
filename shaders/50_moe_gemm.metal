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
                             // bit 3: has_resolved_topk_slots, bit 4: cache_is_soa (IQ4_NL / IQ4_XS),
                             // bit 5: decode skip_reduce, bit 6: staging_is_soa (prefill gather-GEMM)
    uint slot_stride_bytes;
    uint gate_offset_in_slot;
    uint up_offset_in_slot;
    uint down_offset_in_slot;
    uint down_wtype;
};

constant uint kMoEFlagCacheIsSoA = 16u;
constant uint kMoEFlagStagingIsSoA = 64u;
constant uint kMoEFlagTile64 = 128u;

// GPU router finalize: consumes the top-k candidates the top-k shader selected
// from the router logits, writes expert ids and softmax weights, resolves each
// routed expert to its slot-table row offset, and reports whether any routed
// expert is not resident (so the host only intervenes on a miss).
struct MoERouterParams {
    uint num_experts;
    uint top_k;
    uint renormalize;
    uint active_k;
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
    const uint check_k = (p.active_k > 0u && p.active_k < p.top_k) ? p.active_k : p.top_k;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint expert_id = candidates[k].token_id;
        const MoEExpertSlot slot = slot_table[expert_id];
        topk_ids[k] = expert_id;
        topk_weights[k] = exp(candidates[k].logit - max_logit) / sum;
        topk_slots[k] = slot;
        if (k < check_k && slot.pool_id > 1u) miss = 1u;
    }
    miss_flag[0] = miss;
}

// Single-dispatch fused MoE router (#339): computes router logits (dot product
// W * x with optional logit_scale), deterministic top-k selection (ties broken
// by smaller expert ID), softmax/renormalization, optional slot-table
// resolution + miss_flag (respecting active_k for #274 Decoupled
// Renormalization) for E <= 512 and M = 1..8.
struct MoERouterFusedParams {
    uint num_tokens;
    uint num_experts;
    uint d_model;
    uint top_k;
    uint renormalize;
    uint active_k;
    uint x_is_f16;
    uint w_is_f16;
    uint write_slots;
    uint write_logits;
    float logit_scale;
};

// Parallel coalesced router projection: one simdgroup (32 lanes) per (token, expert)
// row across all GPU cores. Grid: (ceil_div(num_experts, 4), num_tokens, 1),
// Threadgroup: (32, 4, 1). Writes scaled logits[m, e] into out_logits.
kernel void moe_router_gemv(device const void* w_buf [[buffer(0)]],
                            device const void* x_buf [[buffer(1)]],
                            device float* out_logits [[buffer(2)]],
                            constant MoERouterFusedParams& p [[buffer(3)]],
                            uint2 tgpig [[threadgroup_position_in_grid]],
                            uint tiisg [[thread_index_in_simdgroup]],
                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint e = tgpig.x * 4u + sgitg;
    const uint m = tgpig.y;
    if (e >= p.num_experts || m >= p.num_tokens) {
        return;
    }
    const bool x_f16 = (p.x_is_f16 != 0u);
    const bool w_f16 = (p.w_is_f16 != 0u);
    const size_t x_row_base = size_t(m) * size_t(p.d_model);
    const size_t w_row_base = size_t(e) * size_t(p.d_model);
    float acc = 0.0f;
    const uint d4_end = p.d_model & ~3u;
    if (x_f16 && !w_f16) {
        device const half* x = reinterpret_cast<device const half*>(x_buf) + x_row_base;
        device const float* w = reinterpret_cast<device const float*>(w_buf) + w_row_base;
        for (uint d = tiisg * 4u; d < d4_end; d += 128u) {
            const float4 xv = float4(*reinterpret_cast<device const half4*>(x + d));
            const float4 wv = *reinterpret_cast<device const float4*>(w + d);
            acc += dot(wv, xv);
        }
        for (uint d = d4_end + tiisg; d < p.d_model; d += 32u) {
            acc = fma(w[d], float(x[d]), acc);
        }
    } else if (x_f16 && w_f16) {
        device const half* x = reinterpret_cast<device const half*>(x_buf) + x_row_base;
        device const half* w = reinterpret_cast<device const half*>(w_buf) + w_row_base;
        for (uint d = tiisg * 4u; d < d4_end; d += 128u) {
            const float4 xv = float4(*reinterpret_cast<device const half4*>(x + d));
            const float4 wv = float4(*reinterpret_cast<device const half4*>(w + d));
            acc += dot(wv, xv);
        }
        for (uint d = d4_end + tiisg; d < p.d_model; d += 32u) {
            acc = fma(float(w[d]), float(x[d]), acc);
        }
    } else if (!x_f16 && !w_f16) {
        device const float* x = reinterpret_cast<device const float*>(x_buf) + x_row_base;
        device const float* w = reinterpret_cast<device const float*>(w_buf) + w_row_base;
        for (uint d = tiisg * 4u; d < d4_end; d += 128u) {
            const float4 xv = *reinterpret_cast<device const float4*>(x + d);
            const float4 wv = *reinterpret_cast<device const float4*>(w + d);
            acc += dot(wv, xv);
        }
        for (uint d = d4_end + tiisg; d < p.d_model; d += 32u) {
            acc = fma(w[d], x[d], acc);
        }
    } else {
        device const float* x = reinterpret_cast<device const float*>(x_buf) + x_row_base;
        device const half* w = reinterpret_cast<device const half*>(w_buf) + w_row_base;
        for (uint d = tiisg * 4u; d < d4_end; d += 128u) {
            const float4 xv = *reinterpret_cast<device const float4*>(x + d);
            const float4 wv = float4(*reinterpret_cast<device const half4*>(w + d));
            acc += dot(wv, xv);
        }
        for (uint d = d4_end + tiisg; d < p.d_model; d += 32u) {
            acc = fma(float(w[d]), x[d], acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        out_logits[size_t(m) * size_t(p.num_experts) + e] = acc * p.logit_scale;
    }
}

// Parallel deterministic top-k selection + softmax/renorm + optional slot
// resolution over precomputed router logits across all 32 lanes of a simdgroup.
// Grid: (num_tokens, 1, 1), Threadgroup: (32, 1, 1).
kernel void moe_router_select(device const float* in_logits [[buffer(0)]],
                              device const MoEExpertSlot* slot_table [[buffer(1)]],
                              device uint* topk_ids [[buffer(2)]],
                              device float* topk_weights [[buffer(3)]],
                              device MoEExpertSlot* topk_slots [[buffer(4)]],
                              device uint* miss_flag [[buffer(5)]],
                              constant MoERouterFusedParams& p [[buffer(6)]],
                              uint m [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (m >= p.num_tokens || p.num_experts == 0u || p.num_experts > 512u || p.top_k == 0u) {
        return;
    }

    device const float* row_logits = in_logits + size_t(m) * size_t(p.num_experts);
    const uint k_count = min(p.top_k, min(p.num_experts, 16u));

    // Each of the 32 lanes owns up to 16 strided experts (E <= 512).
    float vals[16];
    uint n_local = 0u;
    for (uint e = lane; e < p.num_experts; e += 32u) {
        vals[n_local++] = row_logits[e];
    }

    float best_val[16];
    uint best_id[16];
    for (uint k = 0u; k < k_count; ++k) {
        float lmax = -INFINITY;
        uint lid = 0xFFFFFFFFu;
        uint lpos = 0xFFFFFFFFu;
        for (uint i = 0u; i < n_local; ++i) {
            const float v = vals[i];
            const uint e = lane + i * 32u;
            if (v > lmax || (v == lmax && e < lid)) {
                lmax = v;
                lid = e;
                lpos = i;
            }
        }
        const float gmax = simd_max(lmax);
        const uint cand_id = (lmax == gmax) ? lid : 0xFFFFFFFFu;
        const uint gid = simd_min(cand_id);
        best_val[k] = gmax;
        best_id[k] = gid;
        if (lid == gid && lpos < n_local) {
            vals[lpos] = -INFINITY;
        }
    }

    float max_logit = best_val[0];
    float sum = 0.0f;
    if (p.renormalize != 0u) {
        if (lane == 0u) {
            for (uint k = 0u; k < k_count; ++k) {
                sum += exp(best_val[k] - max_logit);
            }
        }
    } else {
        float lmax_all = -INFINITY;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            lmax_all = max(lmax_all, row_logits[e]);
        }
        max_logit = max(max_logit, simd_max(lmax_all));
        float lsum = 0.0f;
        for (uint e = lane; e < p.num_experts; e += 32u) {
            lsum += exp(row_logits[e] - max_logit);
        }
        sum = simd_sum(lsum);
    }

    if (lane != 0u) return;

    const size_t out_base = size_t(m) * size_t(p.top_k);
    const uint check_k = (p.active_k > 0u && p.active_k < k_count) ? p.active_k : k_count;
    uint miss = 0u;
    for (uint k = 0u; k < k_count; ++k) {
        const uint expert_id = best_id[k];
        topk_ids[out_base + k] = expert_id;
        topk_weights[out_base + k] = exp(best_val[k] - max_logit) / sum;
        if (p.write_slots != 0u) {
            const MoEExpertSlot slot = slot_table[expert_id];
            topk_slots[out_base + k] = slot;
            if (k < check_k && slot.pool_id > 1u) {
                miss = 1u;
            }
        }
    }
    if (p.write_slots != 0u) {
        miss_flag[m] = miss;
    }
}

kernel void moe_router_fused(device const void* w_buf [[buffer(0)]],
                             device const void* x_buf [[buffer(1)]],
                             device const MoEExpertSlot* slot_table [[buffer(2)]],
                             device uint* topk_ids [[buffer(3)]],
                             device float* topk_weights [[buffer(4)]],
                             device MoEExpertSlot* topk_slots [[buffer(5)]],
                             device uint* miss_flag [[buffer(6)]],
                             device float* out_logits [[buffer(7)]],
                             constant MoERouterFusedParams& p [[buffer(8)]],
                             uint m [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (m >= p.num_tokens || p.num_experts == 0u || p.num_experts > 512u || p.top_k == 0u) {
        return;
    }

    threadgroup float tg_logits[512];
    const bool x_f16 = (p.x_is_f16 != 0u);
    const bool w_f16 = (p.w_is_f16 != 0u);
    const size_t x_row_base = size_t(m) * size_t(p.d_model);

    // 1. Router projection: W[e, :] . x[m, :] * logit_scale
    for (uint e = tid; e < p.num_experts; e += 256u) {
        const size_t w_row_base = size_t(e) * size_t(p.d_model);
        float acc = 0.0f;
        uint d = 0u;
        if (x_f16 && !w_f16) {
            device const half* x = reinterpret_cast<device const half*>(x_buf) + x_row_base;
            device const float* w = reinterpret_cast<device const float*>(w_buf) + w_row_base;
            for (; d + 3u < p.d_model; d += 4u) {
                const float4 xv = float4(*reinterpret_cast<device const half4*>(x + d));
                const float4 wv = *reinterpret_cast<device const float4*>(w + d);
                acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
            }
            for (; d < p.d_model; ++d) {
                acc = fma(w[d], float(x[d]), acc);
            }
        } else if (x_f16 && w_f16) {
            device const half* x = reinterpret_cast<device const half*>(x_buf) + x_row_base;
            device const half* w = reinterpret_cast<device const half*>(w_buf) + w_row_base;
            for (; d + 3u < p.d_model; d += 4u) {
                const float4 xv = float4(*reinterpret_cast<device const half4*>(x + d));
                const float4 wv = float4(*reinterpret_cast<device const half4*>(w + d));
                acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
            }
            for (; d < p.d_model; ++d) {
                acc = fma(float(w[d]), float(x[d]), acc);
            }
        } else if (!x_f16 && !w_f16) {
            device const float* x = reinterpret_cast<device const float*>(x_buf) + x_row_base;
            device const float* w = reinterpret_cast<device const float*>(w_buf) + w_row_base;
            for (; d + 3u < p.d_model; d += 4u) {
                const float4 xv = *reinterpret_cast<device const float4*>(x + d);
                const float4 wv = *reinterpret_cast<device const float4*>(w + d);
                acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
            }
            for (; d < p.d_model; ++d) {
                acc = fma(w[d], x[d], acc);
            }
        } else {
            device const float* x = reinterpret_cast<device const float*>(x_buf) + x_row_base;
            device const half* w = reinterpret_cast<device const half*>(w_buf) + w_row_base;
            for (; d + 3u < p.d_model; d += 4u) {
                const float4 xv = *reinterpret_cast<device const float4*>(x + d);
                const float4 wv = float4(*reinterpret_cast<device const half4*>(w + d));
                acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
            }
            for (; d < p.d_model; ++d) {
                acc = fma(float(w[d]), x[d], acc);
            }
        }
        const float scaled = acc * p.logit_scale;
        tg_logits[e] = scaled;
        if (p.write_logits != 0u) {
            out_logits[size_t(m) * size_t(p.num_experts) + e] = scaled;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Deterministic top-k selection (ties broken by smaller expert ID) +
    //    softmax/renormalization + optional slot resolution.
    if (tid != 0u) return;

    const uint k_count = min(p.top_k, min(p.num_experts, 16u));
    float best_val[16];
    uint best_id[16];
    for (uint k = 0u; k < k_count; ++k) {
        best_val[k] = -INFINITY;
        best_id[k] = 0xFFFFFFFFu;
    }

    for (uint e = 0u; e < p.num_experts; ++e) {
        const float v = tg_logits[e];
        const float wv = best_val[k_count - 1u];
        const uint wid = best_id[k_count - 1u];
        if (v < wv || (v == wv && e >= wid)) {
            continue;
        }
        uint pos = k_count - 1u;
        while (pos > 0u) {
            const float pv = best_val[pos - 1u];
            const uint pid = best_id[pos - 1u];
            if (v > pv || (v == pv && e < pid)) {
                best_val[pos] = pv;
                best_id[pos] = pid;
                --pos;
            } else {
                break;
            }
        }
        best_val[pos] = v;
        best_id[pos] = e;
    }

    float max_logit = best_val[0];
    float sum = 0.0f;
    if (p.renormalize != 0u) {
        for (uint k = 0u; k < k_count; ++k) {
            sum += exp(best_val[k] - max_logit);
        }
    } else {
        for (uint e = 0u; e < p.num_experts; ++e) {
            max_logit = max(max_logit, tg_logits[e]);
        }
        for (uint e = 0u; e < p.num_experts; ++e) {
            sum += exp(tg_logits[e] - max_logit);
        }
    }

    const size_t out_base = size_t(m) * size_t(p.top_k);
    const uint check_k = (p.active_k > 0u && p.active_k < k_count) ? p.active_k : k_count;
    uint miss = 0u;
    for (uint k = 0u; k < k_count; ++k) {
        const uint expert_id = best_id[k];
        topk_ids[out_base + k] = expert_id;
        topk_weights[out_base + k] = exp(best_val[k] - max_logit) / sum;
        if (p.write_slots != 0u) {
            const MoEExpertSlot slot = slot_table[expert_id];
            topk_slots[out_base + k] = slot;
            if (k < check_k && slot.pool_id > 1u) {
                miss = 1u;
            }
        }
    }
    if (p.write_slots != 0u) {
        miss_flag[m] = miss;
    }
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
inline MoEExpertSlot moe_routed_slot(device const MoEExpertSlot* slot_table,
                                     device const MoEExpertSlot* topk_slots,
                                     device const uint* topk_ids,
                                     uint k_idx,
                                     uint flags) {
    return (flags & 8u) != 0u ? topk_slots[k_idx] : slot_table[topk_ids[k_idx]];
}

inline device const uint8_t* moe_routed_ptr(device const uint8_t* expert_cache,
                                            device const uint8_t* staging_ring,
                                            device const MoEExpertSlot* slot_table,
                                            device const MoEExpertSlot* topk_slots,
                                            device const uint* topk_ids,
                                            uint k_idx,
                                            uint flags,
                                            uint slot_stride_bytes,
                                            uint offset_in_slot) {
    const MoEExpertSlot s = moe_routed_slot(slot_table, topk_slots, topk_ids, k_idx, flags);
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

// Per-format specialization for M=1 decode GEMV kernels and 32h prefill GEMM
// so Metal compiles a minimal, branch-free pipeline per QuantType without
// cross-format register pressure pollution.
constant uint fc_moe_wtype [[function_constant(4)]];
// Optional layout specialization for prefill gather-GEMM (0=AoS, 1=SoA,
// 0xFFFFFFFFu=runtime from slot_table/flags).
constant uint fc_moe_is_soa [[function_constant(5)]];

inline uint moe_effective_wtype(uint rt_wtype) {
    if (is_function_constant_defined(fc_moe_wtype) && fc_moe_wtype != 0xFFFFFFFFu) {
        return fc_moe_wtype;
    }
    return rt_wtype;
}

inline bool moe_effective_is_soa(uint flags, uint pool_id) {
    if (is_function_constant_defined(fc_moe_is_soa) && fc_moe_is_soa != 0xFFFFFFFFu) {
        return fc_moe_is_soa != 0u;
    }
    return pool_id == 0u ? ((flags & kMoEFlagCacheIsSoA) != 0u)
                         : ((flags & kMoEFlagStagingIsSoA) != 0u);
}

// Exact FP32 lookup for kvalues_iq4nl[0..15] from constant cache (64 bytes,
// single cache line). Avoids FP16 dot rounding errors and bit-twiddling ALU.
inline float4 moe_iq4nl_lo4(uchar4 q) {
    return float4(kvalues_iq4nl_f[q.x & 0x0Fu], kvalues_iq4nl_f[q.y & 0x0Fu],
                  kvalues_iq4nl_f[q.z & 0x0Fu], kvalues_iq4nl_f[q.w & 0x0Fu]);
}

inline float4 moe_iq4nl_hi4(uchar4 q) {
    return float4(kvalues_iq4nl_f[q.x >> 4], kvalues_iq4nl_f[q.y >> 4],
                  kvalues_iq4nl_f[q.z >> 4], kvalues_iq4nl_f[q.w >> 4]);
}

inline float4 moe_apply_signs4(float4 v, uint s_nibble) {
    return select(v, -v, bool4((s_nibble & 1u) != 0u, (s_nibble & 2u) != 0u,
                               (s_nibble & 4u) != 0u, (s_nibble & 8u) != 0u));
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
        case 6u: { // IQ4_XS (32 threads/block -> 1 block/iter, 8 elems/thread, float4 LUT)
            device const block_iq4_xs* Wq0 = reinterpret_cast<device const block_iq4_xs*>(W0);
            device const block_iq4_xs* Wq1 = DUAL ? reinterpret_cast<device const block_iq4_xs*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_sub = tiisg >> 2;
            const uint il = (tiisg & 3u) * 4u;
            const uint sh_l = 4u * (ib_sub & 1u);
            const uint sh_h = 2u * ib_sub;
            const uint sc_l_idx = ib_sub >> 1;
            const uint qs_off = 16u * ib_sub + il;
            for (uint ib = 0u; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + il;
                const float4 x_lo = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 16u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    device const block_iq4_xs* b0 = Wq0 + bidx;
                    const uint low4_0 = (b0->scales_l[sc_l_idx] >> sh_l) & 0x0Fu;
                    const uint high2_0 = (b0->scales_h >> sh_h) & 0x03u;
                    const float dl0 = float(b0->d) * float(int(low4_0 | (high2_0 << 4)) - 32);
                    const uint32_t q32_0 = *reinterpret_cast<device const uint32_t*>(b0->qs + qs_off);
                    const uchar4 q0 = as_type<uchar4>(q32_0);
                    sum0[r] += dl0 * (dot(moe_iq4nl_lo4(q0), x_lo)
                                    + dot(moe_iq4nl_hi4(q0), x_hi));
                    if (DUAL) {
                        device const block_iq4_xs* b1 = Wq1 + bidx;
                        const uint low4_1 = (b1->scales_l[sc_l_idx] >> sh_l) & 0x0Fu;
                        const uint high2_1 = (b1->scales_h >> sh_h) & 0x03u;
                        const float dl1 = float(b1->d) * float(int(low4_1 | (high2_1 << 4)) - 32);
                        const uint32_t q32_1 = *reinterpret_cast<device const uint32_t*>(b1->qs + qs_off);
                        const uchar4 q1 = as_type<uchar4>(q32_1);
                        sum1[r] += dl1 * (dot(moe_iq4nl_lo4(q1), x_lo)
                                        + dot(moe_iq4nl_hi4(q1), x_hi));
                    }
                }
            }
            break;
        }
        case 10u: { // Q4_0 (2 threads/block -> 16 blocks/iter, ushort4 wide load)
            device const block_q4_0* Wq0 = reinterpret_cast<device const block_q4_0*>(W0);
            device const block_q4_0* Wq1 = DUAL ? reinterpret_cast<device const block_q4_0*>(W1) : nullptr;
            const uint nb = K / QK4_0;
            const uint ib_step = tiisg >> 1;
            const uint il = (tiisg & 1u) * 8u;
            for (uint ib = ib_step; ib < nb; ib += 16u) {
                const uint bx = x_offset_elems + ib * QK4_0 + il;
                const float4 x_lo0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                const float4 x_lo1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                const float4 x_hi0 = moe_load_act4_f32(x, bx + 16u, x_f16);
                const float4 x_hi1 = moe_load_act4_f32(x, bx + 20u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    device const block_q4_0* b0 = Wq0 + bidx;
                    const ushort4 u0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b0->qs + il));
                    const uchar4 q0a = as_type<uchar4>(uint(u0.x) | (uint(u0.y) << 16));
                    const uchar4 q0b = as_type<uchar4>(uint(u0.z) | (uint(u0.w) << 16));
                    sum0[r] += float(b0->d) * (dot(float4(int4(q0a & 0x0Fu) - 8), x_lo0)
                                             + dot(float4(int4(q0b & 0x0Fu) - 8), x_lo1)
                                             + dot(float4(int4(q0a >> 4) - 8), x_hi0)
                                             + dot(float4(int4(q0b >> 4) - 8), x_hi1));
                    if (DUAL) {
                        device const block_q4_0* b1 = Wq1 + bidx;
                        const ushort4 u1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b1->qs + il));
                        const uchar4 q1a = as_type<uchar4>(uint(u1.x) | (uint(u1.y) << 16));
                        const uchar4 q1b = as_type<uchar4>(uint(u1.z) | (uint(u1.w) << 16));
                        sum1[r] += float(b1->d) * (dot(float4(int4(q1a & 0x0Fu) - 8), x_lo0)
                                                 + dot(float4(int4(q1b & 0x0Fu) - 8), x_lo1)
                                                 + dot(float4(int4(q1a >> 4) - 8), x_hi0)
                                                 + dot(float4(int4(q1b >> 4) - 8), x_hi1));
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
        case 8u: { // IQ3_S (32 threads/block -> 1 block/iter, 8 elems/thread, float4 + sign-select)
            device const block_iq3_s* Wq0 = reinterpret_cast<device const block_iq3_s*>(W0);
            device const block_iq3_s* Wq1 = DUAL ? reinterpret_cast<device const block_iq3_s*>(W1) : nullptr;
            const uint nb = K / QK_K;
            const uint ib_sub = tiisg >> 2;
            const uint l = tiisg & 3u;
            const uint sc_idx = ib_sub >> 1;
            const uint sc_sh = 4u * (ib_sub & 1u);
            const uint qs_off = ib_sub * 8u + 2u * l;
            const uint sign_off = ib_sub * 4u + l;
            const uint qh_sh1 = 8u - 2u * l;
            const uint qh_sh2 = 7u - 2u * l;
            for (uint ib = 0u; ib < nb; ++ib) {
                const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + l * 8u;
                const float4 x_lo = moe_load_act4_f32(x, bx + 0u, x_f16);
                const float4 x_hi = moe_load_act4_f32(x, bx + 4u, x_f16);
                for (uint r = 0; r < 4u; ++r) {
                    const size_t bidx = size_t(rows[r]) * nb + ib;
                    device const block_iq3_s* b0 = Wq0 + bidx;
                    const uint s4_0 = (b0->scales[sc_idx] >> sc_sh) & 0x0Fu;
                    const float db0 = float(b0->d) * float(1u + 2u * s4_0);
                    const uint qh0 = b0->qh[ib_sub];
                    const uint idx1_0 = uint(b0->qs[qs_off + 0u]) | ((qh0 << qh_sh1) & 256u);
                    const uint idx2_0 = uint(b0->qs[qs_off + 1u]) | ((qh0 << qh_sh2) & 256u);
                    const uint sb0 = b0->signs[sign_off];
                    const float4 w1_0 = float4(as_type<uchar4>(iq3s_grid[idx1_0]));
                    const float4 w2_0 = float4(as_type<uchar4>(iq3s_grid[idx2_0]));
                    sum0[r] += db0 * (dot(w1_0, moe_apply_signs4(x_lo, sb0))
                                    + dot(w2_0, moe_apply_signs4(x_hi, sb0 >> 4)));
                    if (DUAL) {
                        device const block_iq3_s* b1 = Wq1 + bidx;
                        const uint s4_1 = (b1->scales[sc_idx] >> sc_sh) & 0x0Fu;
                        const float db1 = float(b1->d) * float(1u + 2u * s4_1);
                        const uint qh1 = b1->qh[ib_sub];
                        const uint idx1_1 = uint(b1->qs[qs_off + 0u]) | ((qh1 << qh_sh1) & 256u);
                        const uint idx2_1 = uint(b1->qs[qs_off + 1u]) | ((qh1 << qh_sh2) & 256u);
                        const uint sb1 = b1->signs[sign_off];
                        const float4 w1_1 = float4(as_type<uchar4>(iq3s_grid[idx1_1]));
                        const float4 w2_1 = float4(as_type<uchar4>(iq3s_grid[idx2_1]));
                        sum1[r] += db1 * (dot(w1_1, moe_apply_signs4(x_lo, sb1))
                                        + dot(w2_1, moe_apply_signs4(x_hi, sb1 >> 4)));
                    }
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

// IQ4_NL / IQ4_XS lookup table helpers.
// Register-resident 16-entry LUT via simd_shuffle: zero threadgroup memory,
// zero barriers, and zero bank conflicts across all 32 simdgroup lanes.
inline half4 moe_iq4nl_shuf_lo4_h(uchar4 q, half lut_h) {
    return half4(simd_shuffle(lut_h, ushort(q.x & 0x0Fu)),
                 simd_shuffle(lut_h, ushort(q.y & 0x0Fu)),
                 simd_shuffle(lut_h, ushort(q.z & 0x0Fu)),
                 simd_shuffle(lut_h, ushort(q.w & 0x0Fu)));
}

inline half4 moe_iq4nl_shuf_hi4_h(uchar4 q, half lut_h) {
    return half4(simd_shuffle(lut_h, ushort(q.x >> 4)),
                 simd_shuffle(lut_h, ushort(q.y >> 4)),
                 simd_shuffle(lut_h, ushort(q.z >> 4)),
                 simd_shuffle(lut_h, ushort(q.w >> 4)));
}

// IQ4_XS lookup table helpers backed by threadgroup memory (32 bytes for all
// 16 exact integer kvalues_iq4nl entries in [-127, 113], exact in IEEE-754 half).
inline half4 moe_iq4nl_tg_lo4_h(uchar4 q, threadgroup const half* lut) {
    return half4(lut[q.x & 0x0Fu], lut[q.y & 0x0Fu],
                 lut[q.z & 0x0Fu], lut[q.w & 0x0Fu]);
}

inline half4 moe_iq4nl_tg_hi4_h(uchar4 q, threadgroup const half* lut) {
    return half4(lut[q.x >> 4], lut[q.y >> 4],
                 lut[q.z >> 4], lut[q.w >> 4]);
}

// Paired half4 dequantization & dot product for one IQ4_XS block slice (16 elems:
// 8 low-nibble + 8 high-nibble). Dequantizes weights as half4 pairs from the
// simdgroup register LUT (exact integers in [-127, 113]) and accumulates dots in
// FP32 to avoid FP16 dot rounding errors and overflow on large intermediate h.
inline float moe_iq4xs_block_dot_tg_h4(uint2 hdr,
                                       uint2 q64,
                                       uint ib_sub,
                                       float4 x_lo0,
                                       float4 x_lo1,
                                       float4 x_hi0,
                                       float4 x_hi1,
                                       threadgroup const half* lut) {
    const float d = float(as_type<half2>(hdr.x).x);
    const uint scales_h = hdr.x >> 16;
    const uint scales_l = hdr.y;
    const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
    const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
    const float dl = d * float(int(low4 | (high2 << 4)) - 32);

    const uchar4 q0 = as_type<uchar4>(q64.x);
    const uchar4 q1 = as_type<uchar4>(q64.y);

    const half4 w_lo0 = moe_iq4nl_tg_lo4_h(q0, lut);
    const half4 w_lo1 = moe_iq4nl_tg_lo4_h(q1, lut);
    const half4 w_hi0 = moe_iq4nl_tg_hi4_h(q0, lut);
    const half4 w_hi1 = moe_iq4nl_tg_hi4_h(q1, lut);

    return dl * (dot(float4(w_lo0), x_lo0) + dot(float4(w_lo1), x_lo1)
               + dot(float4(w_hi0), x_hi0) + dot(float4(w_hi1), x_hi1));
}

inline float moe_iq4xs_block_dot_shuf_h4(uint2 hdr,
                                         uint2 q64,
                                         uint ib_sub,
                                         float4 x_lo0,
                                         float4 x_lo1,
                                         float4 x_hi0,
                                         float4 x_hi1,
                                         half lut_h) {
    const float d = float(as_type<half2>(hdr.x).x);
    const uint scales_h = hdr.x >> 16;
    const uint scales_l = hdr.y;
    const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
    const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
    const float dl = d * float(int(low4 | (high2 << 4)) - 32);

    const uchar4 q0 = as_type<uchar4>(q64.x);
    const uchar4 q1 = as_type<uchar4>(q64.y);

    const half4 w_lo0 = moe_iq4nl_shuf_lo4_h(q0, lut_h);
    const half4 w_lo1 = moe_iq4nl_shuf_lo4_h(q1, lut_h);
    const half4 w_hi0 = moe_iq4nl_shuf_hi4_h(q0, lut_h);
    const half4 w_hi1 = moe_iq4nl_shuf_hi4_h(q1, lut_h);

    return dl * (dot(float4(w_lo0), x_lo0) + dot(float4(w_lo1), x_lo1)
               + dot(float4(w_hi0), x_hi0) + dot(float4(w_hi1), x_hi1));
}

// 4-row IQ4_XS GEMV using 16 threads/block (2 blocks/iter), threadgroup half
// LUT, and paired half4 dequantization.
inline void moe_gemv_iq4_xs_4rows(device const uint8_t* W,
                                  uint row0,
                                  uint N,
                                  uint K,
                                  device const void* x,
                                  uint x_offset_elems,
                                  bool x_f16,
                                  uint tiisg,
                                  threadgroup const half* lut,
                                  thread float sumf[4]) {
    device const block_iq4_xs* Wq = reinterpret_cast<device const block_iq4_xs*>(W);
    const uint nb = K / QK_K;
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;
    const uint qs_off = 16u * ib_sub + il;

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + il;
        float4 x_lo0, x_lo1, x_hi0, x_hi1;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x) + bx;
            const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
            const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
            x_lo0 = float4(as_type<half4>(vlo.xy));
            x_lo1 = float4(as_type<half4>(vlo.zw));
            x_hi0 = float4(as_type<half4>(vhi.xy));
            x_hi1 = float4(as_type<half4>(vhi.zw));
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x) + bx;
            x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
            x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
            x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
            x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
        }

        device const block_iq4_xs* b0 = Wq + size_t(rows[0]) * nb + ib;
        device const block_iq4_xs* b1 = Wq + size_t(rows[1]) * nb + ib;
        device const block_iq4_xs* b2 = Wq + size_t(rows[2]) * nb + ib;
        device const block_iq4_xs* b3 = Wq + size_t(rows[3]) * nb + ib;

        const uint2 hdr0  = *reinterpret_cast<device const uint2*>(b0);
        const uint2 q64_0 = *reinterpret_cast<device const uint2*>(b0->qs + qs_off);
        const uint2 hdr1  = *reinterpret_cast<device const uint2*>(b1);
        const uint2 q64_1 = *reinterpret_cast<device const uint2*>(b1->qs + qs_off);
        const uint2 hdr2  = *reinterpret_cast<device const uint2*>(b2);
        const uint2 q64_2 = *reinterpret_cast<device const uint2*>(b2->qs + qs_off);
        const uint2 hdr3  = *reinterpret_cast<device const uint2*>(b3);
        const uint2 q64_3 = *reinterpret_cast<device const uint2*>(b3->qs + qs_off);

        sumf[0] += moe_iq4xs_block_dot_tg_h4(hdr0, q64_0, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[1] += moe_iq4xs_block_dot_tg_h4(hdr1, q64_1, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[2] += moe_iq4xs_block_dot_tg_h4(hdr2, q64_2, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[3] += moe_iq4xs_block_dot_tg_h4(hdr3, q64_3, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
    }
}

// 4-row IQ4_XS SoA GEMV (#352, ADR-0003 amendment).
inline void moe_gemv_iq4_xs_soa_4rows(device const uint8_t* W,
                                      uint row0,
                                      uint N,
                                      uint K,
                                      device const void* x,
                                      uint x_offset_elems,
                                      bool x_f16,
                                      uint tiisg,
                                      threadgroup const half* lut,
                                      thread float sumf[4]) {
    const uint nb = K / QK_K;
    device const uint2* W_qs2 = reinterpret_cast<device const uint2*>(W);
    device const uint2* W_hdr = reinterpret_cast<device const uint2*>(W + size_t(N) * size_t(nb) * 128u);
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint bx = x_offset_elems + ib * QK_K + ib_sub * 32u + il;
        float4 x_lo0, x_lo1, x_hi0, x_hi1;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x) + bx;
            const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
            const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
            x_lo0 = float4(as_type<half4>(vlo.xy));
            x_lo1 = float4(as_type<half4>(vlo.zw));
            x_hi0 = float4(as_type<half4>(vhi.xy));
            x_hi1 = float4(as_type<half4>(vhi.zw));
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x) + bx;
            x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
            x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
            x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
            x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
        }

        const size_t bidx0 = size_t(rows[0]) * nb + ib;
        const size_t bidx1 = size_t(rows[1]) * nb + ib;
        const size_t bidx2 = size_t(rows[2]) * nb + ib;
        const size_t bidx3 = size_t(rows[3]) * nb + ib;

        const uint2 hdr0  = W_hdr[bidx0];
        const uint2 q64_0 = W_qs2[bidx0 * 16u + t16];
        const uint2 hdr1  = W_hdr[bidx1];
        const uint2 q64_1 = W_qs2[bidx1 * 16u + t16];
        const uint2 hdr2  = W_hdr[bidx2];
        const uint2 q64_2 = W_qs2[bidx2 * 16u + t16];
        const uint2 hdr3  = W_hdr[bidx3];
        const uint2 q64_3 = W_qs2[bidx3 * 16u + t16];

        sumf[0] += moe_iq4xs_block_dot_tg_h4(hdr0, q64_0, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[1] += moe_iq4xs_block_dot_tg_h4(hdr1, q64_1, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[2] += moe_iq4xs_block_dot_tg_h4(hdr2, q64_2, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
        sumf[3] += moe_iq4xs_block_dot_tg_h4(hdr3, q64_3, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
    }
}

// Decode Stage 1 (IQ4_XS specialized): Fused Gate + Up + Activation.
// Supports SoA resident cache (pool_id=0 with flags & 16) + AoS staging ring (pool_id=1).
// Grid: (ceil_div(d_ff_exp, 16), top_k, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv_iq4_xs(device const uint8_t* expert_cache [[buffer(0)]],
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
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const uint k_idx = tgpig.y;
    const bool x_f16 = (p.flags & 1u) != 0;

    if ((p.flags & 8u) == 0u && topk_ids[k_idx] >= p.num_experts) {
        if (tiisg == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if ((row0 + r) < p.d_ff_exp) {
                    h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }
    const MoEExpertSlot slot = moe_routed_slot(slot_table, topk_slots, topk_ids, k_idx, p.flags);
    if (slot.pool_id > 1u) {
        if (tiisg == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if ((row0 + r) < p.d_ff_exp) {
                    h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    device const uint8_t* pool = (slot.pool_id == 0u) ? expert_cache : staging_ring;
    device const uint8_t* w_gate = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.gate_offset_in_slot);
    device const uint8_t* w_up   = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.up_offset_in_slot);

    float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (is_soa) {
        moe_gemv_iq4_xs_soa_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_g);
        moe_gemv_iq4_xs_soa_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_u);
    } else {
        moe_gemv_iq4_xs_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_g);
        moe_gemv_iq4_xs_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_u);
    }

    for (uint r = 0; r < 4u; ++r) {
        const float g = simd_sum(sum_g[r]);
        const float u = simd_sum(sum_u[r]);
        if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
            h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = moe_apply_act(g, u, p.activation);
        }
    }
}

// Decode Stage 2 (IQ4_XS specialized): Parallel top_k Down + Weighted Reduction.
// Grid: (ceil_div(d_model, 4), 1, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_reduce_gemv_iq4_xs(device const uint8_t* expert_cache [[buffer(0)]],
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
#pragma clang fp contract(off)
    constexpr uint kNumSG = 4u;
    constexpr uint kMaxTopK = 16u;
    threadgroup half iq4_lut[16];        // 32 bytes
    threadgroup float red[kMaxTopK][4];  // 256 bytes (exact sequential k=0..top_k-1 sum order)

    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    if (tid < kMaxTopK * 4u) {
        red[tid >> 2][tid & 3u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = tgpig * 4u;
    const bool out_f16 = (p.flags & 2u) != 0;
    const bool has_scale = (p.flags & 4u) != 0;
    const bool skip_reduce = (p.flags & 32u) != 0;

    if (row0 < p.d_model) {
        for (uint k_idx = sgitg; k_idx < p.top_k; k_idx += kNumSG) {
            const uint expert_id = topk_ids[k_idx];
            if (expert_id >= p.num_experts) continue;
            const float rw = topk_weights[k_idx] * (has_scale ? down_scale[expert_id] : 1.0f);
            const MoEExpertSlot slot = moe_routed_slot(slot_table, topk_slots, topk_ids, k_idx, p.flags);
            if (slot.pool_id > 1u) continue;
            const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
            device const uint8_t* pool = (slot.pool_id == 0u) ? expert_cache : staging_ring;
            device const uint8_t* w_down = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.down_offset_in_slot);

            float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_soa) {
                moe_gemv_iq4_xs_soa_4rows(w_down, row0, p.d_model, p.d_ff_exp,
                                          h_in, k_idx * p.d_ff_exp, false, tiisg, iq4_lut, partial);
            } else {
                moe_gemv_iq4_xs_4rows(w_down, row0, p.d_model, p.d_ff_exp,
                                      h_in, k_idx * p.d_ff_exp, false, tiisg, iq4_lut, partial);
            }
            // Reduce per expert before scaling by rw so M=1 matches small-M (M=2..8) bit-for-bit.
            for (uint r = 0; r < 4u; ++r) {
                const float v = simd_sum(partial[r]);
                if (tiisg == 0u) {
                    const float scaled = rw * v;
                    if (skip_reduce) {
                        if (row0 + r < p.d_model) {
                            reinterpret_cast<device float*>(out)[size_t(k_idx) * p.d_model + row0 + r] = scaled;
                        }
                    } else if (k_idx < kMaxTopK) {
                        red[k_idx][r] = scaled;
                    }
                }
            }
        }
    }
    if (skip_reduce) {
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < 4u && (row0 + tiisg) < p.d_model) {
        float total = 0.0f;
        const uint k_lim = min(p.top_k, kMaxTopK);
        for (uint k = 0u; k < k_lim; ++k) {
            total += red[k][tiisg];
        }
        store_act_f32(out, row0 + tiisg, total, out_f16);
    }
}

// ============================================================================
// Dedicated IQ4_NL SoA & AoS MoE GEMV Kernels (#351, ADR-0003 amendment)
// ============================================================================
// SoA layout for an [N, K] IQ4_NL matrix (nb = K / 32, exact same byte size as AoS):
//   [0, N * nb * 16)              : uint4 qs[N * nb] (16-byte aligned)
//   [N * nb * 16, N * nb * 18)    : half  d[N * nb]  (2-byte aligned)
// pool_id == 0 with (p.flags & 16u) uses SoA (1 thread/block, coalesced uint4);
// pool_id == 1 (staging ring) or non-SoA callers use the dedicated AoS fast path.

inline float moe_iq4nl_block_dot_soa_tg_h4(uint4 q,
                                           float d,
                                           float4 x_lo0, float4 x_lo1, float4 x_lo2, float4 x_lo3,
                                           float4 x_hi0, float4 x_hi1, float4 x_hi2, float4 x_hi3,
                                           threadgroup const half* lut) {
    const uchar4 q0 = as_type<uchar4>(q.x);
    const uchar4 q1 = as_type<uchar4>(q.y);
    const uchar4 q2 = as_type<uchar4>(q.z);
    const uchar4 q3 = as_type<uchar4>(q.w);

    const float acc = dot(float4(moe_iq4nl_tg_lo4_h(q0, lut)), x_lo0)
                    + dot(float4(moe_iq4nl_tg_lo4_h(q1, lut)), x_lo1)
                    + dot(float4(moe_iq4nl_tg_lo4_h(q2, lut)), x_lo2)
                    + dot(float4(moe_iq4nl_tg_lo4_h(q3, lut)), x_lo3)
                    + dot(float4(moe_iq4nl_tg_hi4_h(q0, lut)), x_hi0)
                    + dot(float4(moe_iq4nl_tg_hi4_h(q1, lut)), x_hi1)
                    + dot(float4(moe_iq4nl_tg_hi4_h(q2, lut)), x_hi2)
                    + dot(float4(moe_iq4nl_tg_hi4_h(q3, lut)), x_hi3);
    return d * acc;
}

inline void moe_load_iq4nl_x32(device const void* x,
                               uint bx,
                               bool x_f16,
                               thread float4& x_lo0, thread float4& x_lo1,
                               thread float4& x_lo2, thread float4& x_lo3,
                               thread float4& x_hi0, thread float4& x_hi1,
                               thread float4& x_hi2, thread float4& x_hi3) {
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + bx;
        const uint4 v0 = *reinterpret_cast<device const uint4*>(xh +  0u);
        const uint4 v1 = *reinterpret_cast<device const uint4*>(xh +  8u);
        const uint4 v2 = *reinterpret_cast<device const uint4*>(xh + 16u);
        const uint4 v3 = *reinterpret_cast<device const uint4*>(xh + 24u);
        x_lo0 = float4(as_type<half4>(v0.xy));
        x_lo1 = float4(as_type<half4>(v0.zw));
        x_lo2 = float4(as_type<half4>(v1.xy));
        x_lo3 = float4(as_type<half4>(v1.zw));
        x_hi0 = float4(as_type<half4>(v2.xy));
        x_hi1 = float4(as_type<half4>(v2.zw));
        x_hi2 = float4(as_type<half4>(v3.xy));
        x_hi3 = float4(as_type<half4>(v3.zw));
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + bx;
        x_lo0 = *reinterpret_cast<device const float4*>(xf +  0u);
        x_lo1 = *reinterpret_cast<device const float4*>(xf +  4u);
        x_lo2 = *reinterpret_cast<device const float4*>(xf +  8u);
        x_lo3 = *reinterpret_cast<device const float4*>(xf + 12u);
        x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
        x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
        x_hi2 = *reinterpret_cast<device const float4*>(xf + 24u);
        x_hi3 = *reinterpret_cast<device const float4*>(xf + 28u);
    }
}

inline void moe_gemv_iq4_nl_soa_4rows(device const uint8_t* W,
                                      uint row0,
                                      uint N,
                                      uint K,
                                      device const void* x,
                                      uint x_offset_elems,
                                      bool x_f16,
                                      uint tiisg,
                                      threadgroup const half* lut,
                                      thread float sumf[4]) {
#pragma clang fp contract(off)
    const uint nb = K / QK8_0;
    device const uint2* W_qs2 = reinterpret_cast<device const uint2*>(W);
    device const half* W_d = reinterpret_cast<device const half*>(W + size_t(N) * size_t(nb) * 16u);
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    const uint ib_step = tiisg >> 1;
    const uint half_blk = tiisg & 1u;
    const uint il = half_blk * 8u;
    for (uint ib = ib_step; ib < nb; ib += 16u) {
        const uint bx = x_offset_elems + ib * QK8_0 + il;
        float4 x_lo0, x_lo1, x_hi0, x_hi1;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x) + bx;
            const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
            const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
            x_lo0 = float4(as_type<half4>(vlo.xy));
            x_lo1 = float4(as_type<half4>(vlo.zw));
            x_hi0 = float4(as_type<half4>(vhi.xy));
            x_hi1 = float4(as_type<half4>(vhi.zw));
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x) + bx;
            x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
            x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
            x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
            x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
        }
        for (uint r = 0u; r < 4u; ++r) {
            const size_t bidx = size_t(rows[r]) * nb + ib;
            const uint2 q64 = W_qs2[bidx * 2u + half_blk];
            const uchar4 qa = as_type<uchar4>(q64.x);
            const uchar4 qb = as_type<uchar4>(q64.y);
            sumf[r] += float(W_d[bidx]) * (dot(float4(moe_iq4nl_tg_lo4_h(qa, lut)), x_lo0)
                                         + dot(float4(moe_iq4nl_tg_lo4_h(qb, lut)), x_lo1)
                                         + dot(float4(moe_iq4nl_tg_hi4_h(qa, lut)), x_hi0)
                                         + dot(float4(moe_iq4nl_tg_hi4_h(qb, lut)), x_hi1));
        }
    }
}

inline void moe_gemv_iq4_nl_aos_4rows(device const uint8_t* W,
                                      uint row0,
                                      uint N,
                                      uint K,
                                      device const void* x,
                                      uint x_offset_elems,
                                      bool x_f16,
                                      uint tiisg,
                                      threadgroup const half* lut,
                                      thread float sumf[4]) {
#pragma clang fp contract(off)
    device const block_iq4_nl* Wq = reinterpret_cast<device const block_iq4_nl*>(W);
    const uint nb = K / QK8_0;
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    const uint ib_step = tiisg >> 1;
    const uint il = (tiisg & 1u) * 8u;
    for (uint ib = ib_step; ib < nb; ib += 16u) {
        const uint bx = x_offset_elems + ib * QK8_0 + il;
        float4 x_lo0, x_lo1, x_hi0, x_hi1;
        if (x_f16) {
            device const half* xh = reinterpret_cast<device const half*>(x) + bx;
            const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
            const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
            x_lo0 = float4(as_type<half4>(vlo.xy));
            x_lo1 = float4(as_type<half4>(vlo.zw));
            x_hi0 = float4(as_type<half4>(vhi.xy));
            x_hi1 = float4(as_type<half4>(vhi.zw));
        } else {
            device const float* xf = reinterpret_cast<device const float*>(x) + bx;
            x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
            x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
            x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
            x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
        }
        for (uint r = 0u; r < 4u; ++r) {
            device const block_iq4_nl* b = Wq + size_t(rows[r]) * nb + ib;
            const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
            const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
            const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
            sumf[r] += float(b->d) * (dot(float4(moe_iq4nl_tg_lo4_h(qa, lut)), x_lo0)
                                    + dot(float4(moe_iq4nl_tg_lo4_h(qb, lut)), x_lo1)
                                    + dot(float4(moe_iq4nl_tg_hi4_h(qa, lut)), x_hi0)
                                    + dot(float4(moe_iq4nl_tg_hi4_h(qb, lut)), x_hi1));
        }
    }
}

// Decode Stage 1 (IQ4_NL specialized: SoA resident cache + AoS staging ring).
// Grid: (ceil_div(d_ff_exp, 16), top_k, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv_iq4_nl(device const uint8_t* expert_cache [[buffer(0)]],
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
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const uint k_idx = tgpig.y;
    const bool x_f16 = (p.flags & 1u) != 0;
    if ((p.flags & 8u) == 0u && topk_ids[k_idx] >= p.num_experts) {
        if (tiisg == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if ((row0 + r) < p.d_ff_exp) {
                    h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }
    const MoEExpertSlot slot = moe_routed_slot(slot_table, topk_slots, topk_ids, k_idx, p.flags);
    if (slot.pool_id > 1u) {
        if (tiisg == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if ((row0 + r) < p.d_ff_exp) {
                    h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    device const uint8_t* pool = (slot.pool_id == 0u) ? expert_cache : staging_ring;
    device const uint8_t* w_gate = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.gate_offset_in_slot);
    device const uint8_t* w_up   = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.up_offset_in_slot);

    float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (is_soa) {
        moe_gemv_iq4_nl_soa_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_g);
        moe_gemv_iq4_nl_soa_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_u);
    } else {
        moe_gemv_iq4_nl_aos_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_g);
        moe_gemv_iq4_nl_aos_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, 0u, x_f16, tiisg, iq4_lut, sum_u);
    }

    for (uint r = 0u; r < 4u; ++r) {
        const float g = simd_sum(sum_g[r]);
        const float u = simd_sum(sum_u[r]);
        if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
            h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = moe_apply_act(g, u, p.activation);
        }
    }
}

// Decode Stage 2 (IQ4_NL specialized: parallel top_k, SoA resident cache + AoS staging ring).
// Grid: (ceil_div(d_model, 4), 1, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_reduce_gemv_iq4_nl(device const uint8_t* expert_cache [[buffer(0)]],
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
#pragma clang fp contract(off)
    constexpr uint kNumSG = 4u;
    constexpr uint kMaxTopK = 16u;
    threadgroup half iq4_lut[16];        // 32 bytes
    threadgroup float red[kMaxTopK][4];  // 256 bytes (exact sequential k=0..top_k-1 sum order)

    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    if (tid < kMaxTopK * 4u) {
        red[tid >> 2][tid & 3u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = tgpig * 4u;
    const bool out_f16 = (p.flags & 2u) != 0;
    const bool has_scale = (p.flags & 4u) != 0;
    const bool skip_reduce = (p.flags & 32u) != 0;

    if (row0 < p.d_model) {
        for (uint k_idx = sgitg; k_idx < p.top_k; k_idx += kNumSG) {
            const uint expert_id = topk_ids[k_idx];
            if (expert_id >= p.num_experts) continue;
            const float rw = topk_weights[k_idx] * (has_scale ? down_scale[expert_id] : 1.0f);
            const MoEExpertSlot slot = moe_routed_slot(slot_table, topk_slots, topk_ids, k_idx, p.flags);
            if (slot.pool_id > 1u) continue;
            const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
            device const uint8_t* pool = (slot.pool_id == 0u) ? expert_cache : staging_ring;
            device const uint8_t* w_down = pool + size_t(slot.slot_index) * size_t(p.slot_stride_bytes) + size_t(p.down_offset_in_slot);

            float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_soa) {
                moe_gemv_iq4_nl_soa_4rows(w_down, row0, p.d_model, p.d_ff_exp,
                                          h_in, k_idx * p.d_ff_exp, false, tiisg, iq4_lut, partial);
            } else {
                moe_gemv_iq4_nl_aos_4rows(w_down, row0, p.d_model, p.d_ff_exp,
                                          h_in, k_idx * p.d_ff_exp, false, tiisg, iq4_lut, partial);
            }
            // Reduce per expert before scaling by rw so M=1 matches small-M (M=2..8) bit-for-bit.
            for (uint r = 0u; r < 4u; ++r) {
                const float v = simd_sum(partial[r]);
                if (tiisg == 0u) {
                    const float scaled = rw * v;
                    if (skip_reduce) {
                        if (row0 + r < p.d_model) {
                            reinterpret_cast<device float*>(out)[size_t(k_idx) * p.d_model + row0 + r] = scaled;
                        }
                    } else if (k_idx < kMaxTopK) {
                        red[k_idx][r] = scaled;
                    }
                }
            }
        }
    }
    if (skip_reduce) {
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u && tiisg < 4u && (row0 + tiisg) < p.d_model) {
        float total = 0.0f;
        const uint k_lim = min(p.top_k, kMaxTopK);
        for (uint k = 0u; k < k_lim; ++k) {
            total += red[k][tiisg];
        }
        store_act_f32(out, row0 + tiisg, total, out_f16);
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
                             device const MoEExpertSlot* topk_slots [[buffer(7)]],
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             uint tiisg [[thread_index_in_simdgroup]],
                             uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const uint k_idx = tgpig.y;
    const bool x_f16 = (p.flags & 1u) != 0;

    if ((p.flags & 8u) == 0u && topk_ids[k_idx] >= p.num_experts) {
        if (tiisg == 0u) {
            for (uint r = 0u; r < 4u; ++r) {
                if ((row0 + r) < p.d_ff_exp) {
                    h_out[size_t(k_idx) * p.d_ff_exp + row0 + r] = 0.0f;
                }
            }
        }
        return;
    }

    device const uint8_t* w_gate = moe_routed_ptr(
        expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
        p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_routed_ptr(
        expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
        p.slot_stride_bytes, p.up_offset_in_slot);

    float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Sequential gate-then-up keeps only one weight stream, 4 accumulators, and
    // one set of dequant temporaries live in the inner K loop. x is 8-11 KiB
    // (L1/L2 resident during M=1 decode).
    const uint wtype = moe_effective_wtype(p.wtype);
    moe_gemv_4rows(w_gate, row0, p.d_ff_exp, p.d_model, wtype,
                   x, 0u, x_f16, tiisg, sum_g);
    moe_gemv_4rows(w_up, row0, p.d_ff_exp, p.d_model, wtype,
                   x, 0u, x_f16, tiisg, sum_u);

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
    const bool skip_reduce = (p.flags & 32u) != 0;

    const uint down_wtype = moe_effective_wtype(p.down_wtype);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k_idx = 0; k_idx < p.top_k; ++k_idx) {
        const uint expert_id = topk_ids[k_idx];
        if (expert_id >= p.num_experts) continue;
        const float rw = topk_weights[k_idx] * (has_scale ? down_scale[expert_id] : 1.0f);
        device const uint8_t* w_down = moe_routed_ptr(
            expert_cache, staging_ring, slot_table, topk_slots, topk_ids, k_idx, p.flags,
            p.slot_stride_bytes, p.down_offset_in_slot);

        float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        moe_gemv_4rows(w_down, row0, p.d_model, p.d_ff_exp, down_wtype,
                       h_in, k_idx * p.d_ff_exp, false, tiisg, partial);
        for (uint r = 0; r < 4u; ++r) {
            const float v = simd_sum(partial[r]);
            if (tiisg == 0u) {
                const float scaled = rw * v;
                if (skip_reduce) {
                    if ((row0 + r) < p.d_model) {
                        reinterpret_cast<device float*>(out)[size_t(k_idx) * p.d_model + row0 + r] = scaled;
                    }
                } else {
                    acc[r] += scaled;
                }
            }
        }
    }

    if (skip_reduce) {
        return;
    }

    if (tiisg == 0u) {
        for (uint r = 0; r < 4u; ++r) {
            if ((row0 + r) < p.d_model) {
                store_act_f32(out, row0 + r, acc[r], out_f16);
            }
        }
    }
}

// ============================================================================
// Small-M (M = 2..8) Deduplicated MoE GEMV (#301, #319)
// ============================================================================
// Deduplicates routed (token, k) pairs across the small verify batch by
// expert_id on the GPU so each unique expert's gate, up, and down weights are
// read and dequantized once per layer instead of M times.

// The host dispatches this path only for M <= 8. Clamp defensively so
// token_mask (8 bits), MoESmallMUnique::k_idx[8], the 8-entry x_offsets
// array, and the two 4-token accumulator tiles can never be indexed out of
// bounds.
inline uint moe_small_m_tokens(uint num_tokens) {
    return min(num_tokens, 8u);
}

inline uint moe_small_m_hi_tokens(uint num_tokens) {
    const uint capped = moe_small_m_tokens(num_tokens);
    return (capped > 4u) ? (capped - 4u) : 0u;
}

struct MoESmallMUnique {
    uint expert_id;
    MoEExpertSlot slot;
    uint token_mask;   // bit t set if token t (0..7) routes to this entry
    uint k_idx[8];     // k_idx in [0, top_k) for token t (valid when bit t is set)
};

// Helper matching moe_routed_ptr but using a pre-resolved MoEExpertSlot.
inline device const uint8_t* moe_slot_ptr(device const uint8_t* expert_cache,
                                          device const uint8_t* staging_ring,
                                          MoEExpertSlot slot,
                                          uint slot_stride_bytes,
                                          uint offset_in_slot) {
    device const uint8_t* pool_base = (slot.pool_id == 0u) ? expert_cache : staging_ring;
    return pool_base + size_t(slot.slot_index) * slot_stride_bytes + offset_in_slot;
}

// Build deduplicated expert list and indirect dispatch args for M = 2..8.
// Grid: (1, 1, 1), Threadgroup: (32, 1, 1).
kernel void moe_small_m_dedup(device const MoEExpertSlot* slot_table [[buffer(0)]],
                              device const uint* topk_ids [[buffer(1)]],
                              device const MoEExpertSlot* topk_slots [[buffer(2)]],
                              device MoESmallMUnique* unique_out [[buffer(3)]],
                              device uint* indirect_gate_up [[buffer(4)]],
                              device uint* indirect_down [[buffer(5)]],
                              constant MoEParams& p [[buffer(6)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;

    const bool has_topk_slots = (p.flags & 8u) != 0u;
    const uint num_tokens = moe_small_m_tokens(p.num_tokens);
    uint num_unique = 0u;
    for (uint t = 0u; t < num_tokens; ++t) {
        const uint tok_bit = 1u << t;
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint pair_idx = t * p.top_k + k;
            const uint eid = topk_ids[pair_idx];
            if (eid >= p.num_experts) continue;

            bool found = false;
            for (uint u = 0u; u < num_unique; ++u) {
                if (unique_out[u].expert_id == eid && (unique_out[u].token_mask & tok_bit) == 0u) {
                    unique_out[u].token_mask |= tok_bit;
                    unique_out[u].k_idx[t] = k;
                    found = true;
                    break;
                }
            }
            if (!found) {
                MoESmallMUnique entry;
                entry.expert_id = eid;
                entry.slot = has_topk_slots ? topk_slots[pair_idx] : slot_table[eid];
                entry.token_mask = tok_bit;
                for (uint i = 0u; i < 8u; ++i) {
                    entry.k_idx[i] = 0u;
                }
                entry.k_idx[t] = k;
                unique_out[num_unique++] = entry;
            }
        }
    }

    indirect_gate_up[0] = (p.d_ff_exp + 15u) / 16u;
    indirect_gate_up[1] = num_unique;
    indirect_gate_up[2] = 1u;
    indirect_gate_up[3] = 0u;

    indirect_down[0] = (p.d_model + 15u) / 16u;
    indirect_down[1] = num_unique;
    indirect_down[2] = 1u;
    indirect_down[3] = 0u;
}

// Helper: dot 4 loaded IQ4_XS weight rows against one token vector.
inline void moe_iq4_xs_dot_token(uint2 hdr0, uint2 q64_0,
                                 uint2 hdr1, uint2 q64_1,
                                 uint2 hdr2, uint2 q64_2,
                                 uint2 hdr3, uint2 q64_3,
                                 uint ib_sub,
                                 device const void* x,
                                 uint bx,
                                 bool x_f16,
                                 threadgroup const half* lut,
                                 thread float out_acc[4]) {
    float4 x_lo0, x_lo1, x_hi0, x_hi1;
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + bx;
        const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
        const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
        x_lo0 = float4(as_type<half4>(vlo.xy));
        x_lo1 = float4(as_type<half4>(vlo.zw));
        x_hi0 = float4(as_type<half4>(vhi.xy));
        x_hi1 = float4(as_type<half4>(vhi.zw));
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + bx;
        x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
        x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
        x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
        x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
    }
    out_acc[0] += moe_iq4xs_block_dot_tg_h4(hdr0, q64_0, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
    out_acc[1] += moe_iq4xs_block_dot_tg_h4(hdr1, q64_1, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
    out_acc[2] += moe_iq4xs_block_dot_tg_h4(hdr2, q64_2, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
    out_acc[3] += moe_iq4xs_block_dot_tg_h4(hdr3, q64_3, ib_sub, x_lo0, x_lo1, x_hi0, x_hi1, lut);
}

// Compute 4 rows of W [N, K] against up to 8 active token vectors identified by
// token_mask using two 4-token accumulator tiles, reading and dequantizing each
// weight block once per unique expert.
inline void moe_gemv_iq4_xs_4rows_small_m(device const uint8_t* W,
                                          uint row0,
                                          uint N,
                                          uint K,
                                          device const void* x,
                                          const thread uint x_offsets[8],
                                          uint token_mask,
                                          uint num_tokens,
                                          bool x_f16,
                                          uint tiisg,
                                          threadgroup const half* lut,
                                          thread float sum_lo[4][4],
                                          thread float sum_hi[4][4]) {
    device const block_iq4_xs* Wq = reinterpret_cast<device const block_iq4_xs*>(W);
    const uint nb = K / QK_K;
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;
    const uint qs_off = 16u * ib_sub + il;
    const uint mask_lo = token_mask & 0xFu;
    const uint mask_hi = (token_mask >> 4u) & 0xFu;
    const uint n_lo = min(num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(num_tokens);

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const uint2 hdr0  = *reinterpret_cast<device const uint2*>(Wq + size_t(rows[0]) * nb + ib);
        const uint2 q64_0 = *reinterpret_cast<device const uint2*>((Wq + size_t(rows[0]) * nb + ib)->qs + qs_off);
        const uint2 hdr1  = *reinterpret_cast<device const uint2*>(Wq + size_t(rows[1]) * nb + ib);
        const uint2 q64_1 = *reinterpret_cast<device const uint2*>((Wq + size_t(rows[1]) * nb + ib)->qs + qs_off);
        const uint2 hdr2  = *reinterpret_cast<device const uint2*>(Wq + size_t(rows[2]) * nb + ib);
        const uint2 q64_2 = *reinterpret_cast<device const uint2*>((Wq + size_t(rows[2]) * nb + ib)->qs + qs_off);
        const uint2 hdr3  = *reinterpret_cast<device const uint2*>(Wq + size_t(rows[3]) * nb + ib);
        const uint2 q64_3 = *reinterpret_cast<device const uint2*>((Wq + size_t(rows[3]) * nb + ib)->qs + qs_off);

        const uint rel_bx = ib * QK_K + ib_sub * 32u + il;
        if (mask_lo != 0u) {
            for (uint t = 0u; t < n_lo; ++t) {
                if ((mask_lo & (1u << t)) == 0u) continue;
                moe_iq4_xs_dot_token(hdr0, q64_0, hdr1, q64_1, hdr2, q64_2, hdr3, q64_3,
                                     ib_sub, x, x_offsets[t] + rel_bx, x_f16, lut, sum_lo[t]);
            }
        }
        if (mask_hi != 0u) {
            for (uint t = 0u; t < n_hi; ++t) {
                if ((mask_hi & (1u << t)) == 0u) continue;
                moe_iq4_xs_dot_token(hdr0, q64_0, hdr1, q64_1, hdr2, q64_2, hdr3, q64_3,
                                     ib_sub, x, x_offsets[4u + t] + rel_bx, x_f16, lut, sum_hi[t]);
            }
        }
    }
}

// Small-M deduplicated 4-row IQ4_XS SoA GEMV across up to 8 active tokens (#352).
inline void moe_gemv_iq4_xs_soa_4rows_small_m(device const uint8_t* W,
                                              uint row0,
                                              uint N,
                                              uint K,
                                              device const void* x,
                                              const thread uint x_offsets[8],
                                              uint token_mask,
                                              uint num_tokens,
                                              bool x_f16,
                                              uint tiisg,
                                              threadgroup const half* lut,
                                              thread float sum_lo[4][4],
                                              thread float sum_hi[4][4]) {
    const uint nb = K / QK_K;
    device const uint2* W_qs2 = reinterpret_cast<device const uint2*>(W);
    device const uint2* W_hdr = reinterpret_cast<device const uint2*>(W + size_t(N) * size_t(nb) * 128u);
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };

    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;
    const uint mask_lo = token_mask & 0xFu;
    const uint mask_hi = (token_mask >> 4u) & 0xFu;
    const uint n_lo = min(num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(num_tokens);

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const size_t bidx0 = size_t(rows[0]) * nb + ib;
        const size_t bidx1 = size_t(rows[1]) * nb + ib;
        const size_t bidx2 = size_t(rows[2]) * nb + ib;
        const size_t bidx3 = size_t(rows[3]) * nb + ib;

        const uint2 hdr0  = W_hdr[bidx0];
        const uint2 q64_0 = W_qs2[bidx0 * 16u + t16];
        const uint2 hdr1  = W_hdr[bidx1];
        const uint2 q64_1 = W_qs2[bidx1 * 16u + t16];
        const uint2 hdr2  = W_hdr[bidx2];
        const uint2 q64_2 = W_qs2[bidx2 * 16u + t16];
        const uint2 hdr3  = W_hdr[bidx3];
        const uint2 q64_3 = W_qs2[bidx3 * 16u + t16];

        const uint rel_bx = ib * QK_K + ib_sub * 32u + il;
        if (mask_lo != 0u) {
            for (uint t = 0u; t < n_lo; ++t) {
                if ((mask_lo & (1u << t)) == 0u) continue;
                moe_iq4_xs_dot_token(hdr0, q64_0, hdr1, q64_1, hdr2, q64_2, hdr3, q64_3,
                                     ib_sub, x, x_offsets[t] + rel_bx, x_f16, lut, sum_lo[t]);
            }
        }
        if (mask_hi != 0u) {
            for (uint t = 0u; t < n_hi; ++t) {
                if ((mask_hi & (1u << t)) == 0u) continue;
                moe_iq4_xs_dot_token(hdr0, q64_0, hdr1, q64_1, hdr2, q64_2, hdr3, q64_3,
                                     ib_sub, x, x_offsets[4u + t] + rel_bx, x_f16, lut, sum_hi[t]);
            }
        }
    }
}

// Generic deduplicated 4-row GEMV across up to 8 active tokens for one expert
// using two 4-token accumulator tiles. Uses the exact same per-lane block
// partition and dot helpers as M=1 while reading each weight block once across
// all tokens sharing this expert.
inline void moe_gemv_4rows_small_m(device const uint8_t* W,
                                   uint row0,
                                   uint N,
                                   uint K,
                                   uint wtype,
                                   device const void* x,
                                   const thread uint x_offsets[8],
                                   uint token_mask,
                                   uint num_tokens,
                                   bool x_f16,
                                   uint tiisg,
                                   thread float sum_lo[4][4],
                                   thread float sum_hi[4][4]) {
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    const uint mask_lo = token_mask & 0xFu;
    const uint mask_hi = (token_mask >> 4u) & 0xFu;
    const uint n_lo = min(num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(num_tokens);

    switch (wtype) {
        case 2u: { // Q8_0 (2 threads/block -> 16 blocks/iter)
            device const block_q8_0* Wq = reinterpret_cast<device const block_q8_0*>(W);
            const uint nb = K / QK8_0;
            const uint ib_step = tiisg >> 1;
            const uint il = (tiisg & 1u) * 16u;
            for (uint ib = ib_step; ib < nb; ib += 16u) {
                const uint rel_bx = ib * QK8_0 + il;
                for (uint r = 0u; r < 4u; ++r) {
                    device const block_q8_0* b = Wq + size_t(rows[r]) * nb + ib;
                    const float d = float(b->d);
                    const ushort4 ua = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
                    const ushort4 ub = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il + 8u));
                    const float4 w0 = float4(as_type<char4>(uint(ua.x) | (uint(ua.y) << 16)));
                    const float4 w1 = float4(as_type<char4>(uint(ua.z) | (uint(ua.w) << 16)));
                    const float4 w2 = float4(as_type<char4>(uint(ub.x) | (uint(ub.y) << 16)));
                    const float4 w3 = float4(as_type<char4>(uint(ub.z) | (uint(ub.w) << 16)));
                    if (mask_lo != 0u) {
                        for (uint t = 0u; t < n_lo; ++t) {
                            if ((mask_lo & (1u << t)) == 0u) continue;
                            const uint bx = x_offsets[t] + rel_bx;
                            const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                            const float4 x1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                            const float4 x2 = moe_load_act4_f32(x, bx +  8u, x_f16);
                            const float4 x3 = moe_load_act4_f32(x, bx + 12u, x_f16);
                            sum_lo[t][r] += d * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
                        }
                    }
                    if (mask_hi != 0u) {
                        for (uint t = 0u; t < n_hi; ++t) {
                            if ((mask_hi & (1u << t)) == 0u) continue;
                            const uint bx = x_offsets[4u + t] + rel_bx;
                            const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                            const float4 x1 = moe_load_act4_f32(x, bx +  4u, x_f16);
                            const float4 x2 = moe_load_act4_f32(x, bx +  8u, x_f16);
                            const float4 x3 = moe_load_act4_f32(x, bx + 12u, x_f16);
                            sum_hi[t][r] += d * (dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3));
                        }
                    }
                }
            }
            break;
        }
        case 3u: { // Q4_K (16 threads/block, 2 blocks/iter)
            device const block_q4_k* Wq = reinterpret_cast<device const block_q4_k*>(W);
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint ir = t16 >> 2;
            const uint il = (t16 & 3u) * 8u;
            for (uint ib = ib_local; ib < nb; ib += 2u) {
                const uint rel_bx = ib * QK_K + ir * 64u + il;
                if (mask_lo != 0u) {
                    for (uint t = 0u; t < n_lo; ++t) {
                        if ((mask_lo & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[t] + rel_bx;
                        const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                        const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                        const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                        const float sx_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                            x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                        const float sx_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                            x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_lo[t][r] += moe_dot_q4_k_block(Wq + size_t(rows[r]) * nb + ib, ir, il,
                                                               x_lo0, x_lo1, x_hi0, x_hi1, sx_lo, sx_hi);
                        }
                    }
                }
                if (mask_hi != 0u) {
                    for (uint t = 0u; t < n_hi; ++t) {
                        if ((mask_hi & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[4u + t] + rel_bx;
                        const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                        const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                        const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                        const float sx_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                            x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                        const float sx_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                            x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_hi[t][r] += moe_dot_q4_k_block(Wq + size_t(rows[r]) * nb + ib, ir, il,
                                                               x_lo0, x_lo1, x_hi0, x_hi1, sx_lo, sx_hi);
                        }
                    }
                }
            }
            break;
        }
        case 4u: { // Q5_K (16 threads/block, 2 blocks/iter)
            device const block_q5_k* Wq = reinterpret_cast<device const block_q5_k*>(W);
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint ir = t16 >> 2;
            const uint il = (t16 & 3u) * 8u;
            const uint sh0 = 2u * ir;
            const uint sh1 = 2u * ir + 1u;
            for (uint ib = ib_local; ib < nb; ib += 2u) {
                const uint rel_bx = ib * QK_K + ir * 64u + il;
                if (mask_lo != 0u) {
                    for (uint t = 0u; t < n_lo; ++t) {
                        if ((mask_lo & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[t] + rel_bx;
                        const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                        const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                        const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                        const float sx_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                            x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                        const float sx_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                            x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_lo[t][r] += moe_dot_q5_k_block(Wq + size_t(rows[r]) * nb + ib, ir, il, sh0, sh1,
                                                               x_lo0, x_lo1, x_hi0, x_hi1, sx_lo, sx_hi);
                        }
                    }
                }
                if (mask_hi != 0u) {
                    for (uint t = 0u; t < n_hi; ++t) {
                        if ((mask_hi & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[4u + t] + rel_bx;
                        const float4 x_lo0 = moe_load_act4_f32(x, bx + 0u, x_f16);
                        const float4 x_lo1 = moe_load_act4_f32(x, bx + 4u, x_f16);
                        const float4 x_hi0 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x_hi1 = moe_load_act4_f32(x, bx + 36u, x_f16);
                        const float sx_lo = x_lo0.x + x_lo0.y + x_lo0.z + x_lo0.w +
                                            x_lo1.x + x_lo1.y + x_lo1.z + x_lo1.w;
                        const float sx_hi = x_hi0.x + x_hi0.y + x_hi0.z + x_hi0.w +
                                            x_hi1.x + x_hi1.y + x_hi1.z + x_hi1.w;
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_hi[t][r] += moe_dot_q5_k_block(Wq + size_t(rows[r]) * nb + ib, ir, il, sh0, sh1,
                                                               x_lo0, x_lo1, x_hi0, x_hi1, sx_lo, sx_hi);
                        }
                    }
                }
            }
            break;
        }
        case 5u: { // Q6_K (16 threads/block, 2 blocks/iter)
            device const block_q6_k* Wq = reinterpret_cast<device const block_q6_k*>(W);
            const uint nb = K / QK_K;
            const uint ib_local = tiisg >> 4;
            const uint t16 = tiisg & 15u;
            const uint half_idx = t16 >> 3;
            const uint il = (t16 & 7u) * 4u;
            const uint is = il >> 4;
            for (uint ib = ib_local; ib < nb; ib += 2u) {
                const uint rel_bx = ib * QK_K + half_idx * 128u + il;
                if (mask_lo != 0u) {
                    for (uint t = 0u; t < n_lo; ++t) {
                        if ((mask_lo & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[t] + rel_bx;
                        const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                        const float4 x1 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x2 = moe_load_act4_f32(x, bx + 64u, x_f16);
                        const float4 x3 = moe_load_act4_f32(x, bx + 96u, x_f16);
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_lo[t][r] += moe_dot_q6_k_block(Wq + size_t(rows[r]) * nb + ib, half_idx, il, is,
                                                               x0, x1, x2, x3);
                        }
                    }
                }
                if (mask_hi != 0u) {
                    for (uint t = 0u; t < n_hi; ++t) {
                        if ((mask_hi & (1u << t)) == 0u) continue;
                        const uint bx = x_offsets[4u + t] + rel_bx;
                        const float4 x0 = moe_load_act4_f32(x, bx +  0u, x_f16);
                        const float4 x1 = moe_load_act4_f32(x, bx + 32u, x_f16);
                        const float4 x2 = moe_load_act4_f32(x, bx + 64u, x_f16);
                        const float4 x3 = moe_load_act4_f32(x, bx + 96u, x_f16);
                        for (uint r = 0u; r < 4u; ++r) {
                            sum_hi[t][r] += moe_dot_q6_k_block(Wq + size_t(rows[r]) * nb + ib, half_idx, il, is,
                                                               x0, x1, x2, x3);
                        }
                    }
                }
            }
            break;
        }
        default: {
            // Fallback for F32, F16, IQ4_XS (non-specialized), IQ4_NL, IQ3_S.
            if (mask_lo != 0u) {
                for (uint t = 0u; t < n_lo; ++t) {
                    if ((mask_lo & (1u << t)) == 0u) continue;
                    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    moe_gemv_4rows(W, row0, N, K, wtype, x, x_offsets[t], x_f16, tiisg, partial);
                    for (uint r = 0u; r < 4u; ++r) sum_lo[t][r] = partial[r];
                }
            }
            if (mask_hi != 0u) {
                for (uint t = 0u; t < n_hi; ++t) {
                    if ((mask_hi & (1u << t)) == 0u) continue;
                    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    moe_gemv_4rows(W, row0, N, K, wtype, x, x_offsets[4u + t], x_f16, tiisg, partial);
                    for (uint r = 0u; r < 4u; ++r) sum_hi[t][r] = partial[r];
                }
            }
            break;
        }
    }
}

// Register-only 1-row/simdgroup IQ4_XS small-M GEMV (M = 2..8):
// Uses float4 sum_a/sum_b and uint4 x_off_a/b with compile-time-constant lanes
// so Metal keeps every accumulator in registers (zero thread-local stack spills).
inline float moe_iq4_dot4_act(float4 w_lo0, float4 w_lo1, float4 w_hi0, float4 w_hi1,
                              float scale, device const void* x, uint bx, bool x_f16) {
    float4 x_lo0, x_lo1, x_hi0, x_hi1;
    if (x_f16) {
        device const half* xh = reinterpret_cast<device const half*>(x) + bx;
        const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
        const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
        x_lo0 = float4(as_type<half4>(vlo.xy));
        x_lo1 = float4(as_type<half4>(vlo.zw));
        x_hi0 = float4(as_type<half4>(vhi.xy));
        x_hi1 = float4(as_type<half4>(vhi.zw));
    } else {
        device const float* xf = reinterpret_cast<device const float*>(x) + bx;
        x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
        x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
        x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
        x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
    }
    return scale * (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1)
                  + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
}

inline void moe_gemv_iq4_xs_1row_small_m(device const uint8_t* W,
                                         uint row,
                                         uint N,
                                         uint K,
                                         bool is_soa,
                                         device const void* x,
                                         uint4 x_off_a,
                                         uint4 x_off_b,
                                         uint token_mask,
                                         bool x_f16,
                                         uint tiisg,
                                         threadgroup const half* lut,
                                         thread float4& sum_a,
                                         thread float4& sum_b) {
    const uint nb = K / QK_K;
    const uint ib_local = tiisg >> 4;
    const uint t16 = tiisg & 15u;
    const uint ib_sub = t16 >> 1;
    const uint il = (t16 & 1u) * 8u;
    device const block_iq4_xs* Wq = reinterpret_cast<device const block_iq4_xs*>(W);
    device const uint2* W_qs2 = reinterpret_cast<device const uint2*>(W);
    device const uint2* W_hdr = reinterpret_cast<device const uint2*>(W + size_t(N) * size_t(nb) * 128u);

    for (uint ib = ib_local; ib < nb; ib += 2u) {
        const size_t bidx = size_t(row) * nb + ib;
        uint2 hdr;
        uint2 q64;
        if (is_soa) {
            hdr = W_hdr[bidx];
            q64 = W_qs2[bidx * 16u + t16];
        } else {
            device const block_iq4_xs* b = Wq + bidx;
            hdr = *reinterpret_cast<device const uint2*>(b);
            q64 = *reinterpret_cast<device const uint2*>(b->qs + 16u * ib_sub + il);
        }
        const float d = float(as_type<half2>(hdr.x).x);
        const uint scales_h = hdr.x >> 16;
        const uint scales_l = hdr.y;
        const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
        const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
        const float dl = d * float(int(low4 | (high2 << 4)) - 32);
        const uchar4 q0 = as_type<uchar4>(q64.x);
        const uchar4 q1 = as_type<uchar4>(q64.y);
        const half4 w_lo0 = moe_iq4nl_tg_lo4_h(q0, lut);
        const half4 w_lo1 = moe_iq4nl_tg_lo4_h(q1, lut);
        const half4 w_hi0 = moe_iq4nl_tg_hi4_h(q0, lut);
        const half4 w_hi1 = moe_iq4nl_tg_hi4_h(q1, lut);

        const uint rel_bx = ib * QK_K + ib_sub * 32u + il;
        if ((token_mask & 1u) != 0u) sum_a.x += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_a.x + rel_bx, x_f16);
        if ((token_mask & 2u) != 0u) sum_a.y += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_a.y + rel_bx, x_f16);
        if ((token_mask & 4u) != 0u) sum_a.z += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_a.z + rel_bx, x_f16);
        if ((token_mask & 8u) != 0u) sum_a.w += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_a.w + rel_bx, x_f16);
        if ((token_mask & 0xF0u) != 0u) {
            if ((token_mask & 16u) != 0u)  sum_b.x += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_b.x + rel_bx, x_f16);
            if ((token_mask & 32u) != 0u)  sum_b.y += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_b.y + rel_bx, x_f16);
            if ((token_mask & 64u) != 0u)  sum_b.z += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_b.z + rel_bx, x_f16);
            if ((token_mask & 128u) != 0u) sum_b.w += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), dl, x, x_off_b.w + rel_bx, x_f16);
        }
    }
}

// Small-M Stage 1 (IQ4_XS specialized, 4 rows/simdgroup = 16 rows/TG):
// Small-M Stage 1 (IQ4_XS specialized, 4 rows/simdgroup = 16 rows/TG):
// Loops active tokens over the M=1 4-row/SG kernel so register footprint stays
// identical to M=1 (~24 regs, full M1 occupancy) while shared expert weights stay
// hot in L1/L2 cache across active tokens and math stays bit-identical to M=1.
// Grid: indirect (ceil_div(d_ff_exp, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv_iq4_xs_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                            device const uint8_t* staging_ring [[buffer(1)]],
                                            device const void* x [[buffer(2)]],
                                            device const MoESmallMUnique* unique_list [[buffer(3)]],
                                            device float* h_out [[buffer(4)]],
                                            constant MoEParams& p [[buffer(5)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            uint tiisg [[thread_index_in_simdgroup]],
                                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    device const MoESmallMUnique* up = unique_list + tgpig.y;
    const MoEExpertSlot slot = up->slot;
    uint active_mask = up->token_mask & ((1u << moe_small_m_tokens(p.num_tokens)) - 1u);
    if (active_mask == 0u) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    device const uint8_t* w_gate = moe_slot_ptr(expert_cache, staging_ring, slot,
                                                p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(expert_cache, staging_ring, slot,
                                              p.slot_stride_bytes, p.up_offset_in_slot);

    while (active_mask != 0u) {
        const uint t = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const uint x_off = t * p.d_model;
        float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_soa) {
            moe_gemv_iq4_xs_soa_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_g);
            moe_gemv_iq4_xs_soa_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_u);
        } else {
            moe_gemv_iq4_xs_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_g);
            moe_gemv_iq4_xs_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_u);
        }
        const size_t pair_idx = size_t(t) * p.top_k + up->k_idx[t];
        for (uint r = 0u; r < 4u; ++r) {
            const float g = simd_sum(sum_g[r]);
            const float uv = simd_sum(sum_u[r]);
            if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
                h_out[pair_idx * p.d_ff_exp + row0 + r] = moe_apply_act(g, uv, p.activation);
            }
        }
    }
}

// Small-M Stage 2 (IQ4_XS specialized, 4 rows/simdgroup = 16 rows/TG):
// Grid: indirect (ceil_div(d_model, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_gemv_iq4_xs_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                         device const uint8_t* staging_ring [[buffer(1)]],
                                         device const float* down_scale [[buffer(2)]],
                                         device const float* h_in [[buffer(3)]],
                                         device const MoESmallMUnique* unique_list [[buffer(4)]],
                                         device const float* topk_weights [[buffer(5)]],
                                         device float* y_out [[buffer(6)]],
                                         constant MoEParams& p [[buffer(7)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         uint tiisg [[thread_index_in_simdgroup]],
                                         uint sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_model) return;

    device const MoESmallMUnique* up = unique_list + tgpig.y;
    const MoEExpertSlot slot = up->slot;
    uint active_mask = up->token_mask & ((1u << moe_small_m_tokens(p.num_tokens)) - 1u);
    if (active_mask == 0u) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    const float es = has_scale ? down_scale[up->expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(expert_cache, staging_ring, slot,
                                                p.slot_stride_bytes, p.down_offset_in_slot);

    while (active_mask != 0u) {
        const uint t = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const size_t pair_idx = size_t(t) * p.top_k + up->k_idx[t];
        float sum_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_soa) {
            moe_gemv_iq4_xs_soa_4rows(w_down, row0, p.d_model, p.d_ff_exp, h_in,
                                      uint(pair_idx) * p.d_ff_exp, false, tiisg, iq4_lut, sum_d);
        } else {
            moe_gemv_iq4_xs_4rows(w_down, row0, p.d_model, p.d_ff_exp, h_in,
                                  uint(pair_idx) * p.d_ff_exp, false, tiisg, iq4_lut, sum_d);
        }
        const float rw = topk_weights[pair_idx] * es;
        for (uint r = 0u; r < 4u; ++r) {
            const float v = simd_sum(sum_d[r]);
            if (tiisg == 0u && (row0 + r) < p.d_model) {
                y_out[pair_idx * p.d_model + row0 + r] = rw * v;
            }
        }
    }
}

// ============================================================================
// Small-M (M = 2..8) Deduplicated IQ4_NL SoA & AoS Kernels (#351)
// ============================================================================

inline void moe_gemv_iq4_nl_soa_4rows_small_m(device const uint8_t* W,
                                              uint row0,
                                              uint N,
                                              uint K,
                                              device const void* x,
                                              const thread uint x_offsets[8],
                                              uint token_mask,
                                              uint num_tokens,
                                              bool x_f16,
                                              uint tiisg,
                                              threadgroup const half* lut,
                                              thread float sum_lo[4][4],
                                              thread float sum_hi[4][4]) {
    const uint nb = K / QK8_0;
    device const uint4* W_qs = reinterpret_cast<device const uint4*>(W);
    device const half* W_d = reinterpret_cast<device const half*>(W + size_t(N) * size_t(nb) * 16u);
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    const uint mask_lo = token_mask & 0xFu;
    const uint mask_hi = (token_mask >> 4u) & 0xFu;
    const uint n_lo = min(num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(num_tokens);

    for (uint ib = tiisg; ib < nb; ib += 32u) {
        const size_t idx0 = size_t(rows[0]) * nb + ib;
        const size_t idx1 = size_t(rows[1]) * nb + ib;
        const size_t idx2 = size_t(rows[2]) * nb + ib;
        const size_t idx3 = size_t(rows[3]) * nb + ib;
        const uint4 q0 = W_qs[idx0];
        const uint4 q1 = W_qs[idx1];
        const uint4 q2 = W_qs[idx2];
        const uint4 q3 = W_qs[idx3];
        const float d0 = float(W_d[idx0]);
        const float d1 = float(W_d[idx1]);
        const float d2 = float(W_d[idx2]);
        const float d3 = float(W_d[idx3]);
        const uint rel_bx = ib * QK8_0;

        if (mask_lo != 0u) {
            for (uint t = 0u; t < n_lo; ++t) {
                if ((mask_lo & (1u << t)) == 0u) continue;
                float4 x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3;
                moe_load_iq4nl_x32(x, x_offsets[t] + rel_bx, x_f16,
                                   x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3);
                sum_lo[t][0] += moe_iq4nl_block_dot_soa_tg_h4(q0, d0, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_lo[t][1] += moe_iq4nl_block_dot_soa_tg_h4(q1, d1, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_lo[t][2] += moe_iq4nl_block_dot_soa_tg_h4(q2, d2, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_lo[t][3] += moe_iq4nl_block_dot_soa_tg_h4(q3, d3, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
            }
        }
        if (mask_hi != 0u) {
            for (uint t = 0u; t < n_hi; ++t) {
                if ((mask_hi & (1u << t)) == 0u) continue;
                float4 x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3;
                moe_load_iq4nl_x32(x, x_offsets[4u + t] + rel_bx, x_f16,
                                   x_lo0, x_lo1, x_lo2, x_lo3, x_hi0, x_hi1, x_hi2, x_hi3);
                sum_hi[t][0] += moe_iq4nl_block_dot_soa_tg_h4(q0, d0, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_hi[t][1] += moe_iq4nl_block_dot_soa_tg_h4(q1, d1, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_hi[t][2] += moe_iq4nl_block_dot_soa_tg_h4(q2, d2, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
                sum_hi[t][3] += moe_iq4nl_block_dot_soa_tg_h4(q3, d3, x_lo0, x_lo1, x_lo2, x_lo3,
                                                              x_hi0, x_hi1, x_hi2, x_hi3, lut);
            }
        }
    }
}

inline void moe_gemv_iq4_nl_aos_4rows_small_m(device const uint8_t* W,
                                              uint row0,
                                              uint N,
                                              uint K,
                                              device const void* x,
                                              const thread uint x_offsets[8],
                                              uint token_mask,
                                              uint num_tokens,
                                              bool x_f16,
                                              uint tiisg,
                                              threadgroup const half* lut,
                                              thread float sum_lo[4][4],
                                              thread float sum_hi[4][4]) {
    device const block_iq4_nl* Wq = reinterpret_cast<device const block_iq4_nl*>(W);
    const uint nb = K / QK8_0;
    const uint rows[4] = {
        row0,
        min(row0 + 1u, N - 1u),
        min(row0 + 2u, N - 1u),
        min(row0 + 3u, N - 1u)
    };
    const uint ib_step = tiisg >> 1;
    const uint il = (tiisg & 1u) * 8u;
    const uint mask_lo = token_mask & 0xFu;
    const uint mask_hi = (token_mask >> 4u) & 0xFu;
    const uint n_lo = min(num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(num_tokens);

    for (uint ib = ib_step; ib < nb; ib += 16u) {
        const uint rel_bx = ib * QK8_0 + il;
        for (uint r = 0u; r < 4u; ++r) {
            device const block_iq4_nl* b = Wq + size_t(rows[r]) * nb + ib;
            const float d = float(b->d);
            const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
            const uchar4 qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
            const uchar4 qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
            const float4 w_lo0 = float4(moe_iq4nl_tg_lo4_h(qa, lut));
            const float4 w_lo1 = float4(moe_iq4nl_tg_lo4_h(qb, lut));
            const float4 w_hi0 = float4(moe_iq4nl_tg_hi4_h(qa, lut));
            const float4 w_hi1 = float4(moe_iq4nl_tg_hi4_h(qb, lut));

            if (mask_lo != 0u) {
                for (uint t = 0u; t < n_lo; ++t) {
                    if ((mask_lo & (1u << t)) == 0u) continue;
                    const uint bx = x_offsets[t] + rel_bx;
                    float4 x_lo0, x_lo1, x_hi0, x_hi1;
                    if (x_f16) {
                        device const half* xh = reinterpret_cast<device const half*>(x) + bx;
                        const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
                        const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
                        x_lo0 = float4(as_type<half4>(vlo.xy));
                        x_lo1 = float4(as_type<half4>(vlo.zw));
                        x_hi0 = float4(as_type<half4>(vhi.xy));
                        x_hi1 = float4(as_type<half4>(vhi.zw));
                    } else {
                        device const float* xf = reinterpret_cast<device const float*>(x) + bx;
                        x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
                        x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
                        x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
                        x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
                    }
                    sum_lo[t][r] += d * (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1)
                                       + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
                }
            }
            if (mask_hi != 0u) {
                for (uint t = 0u; t < n_hi; ++t) {
                    if ((mask_hi & (1u << t)) == 0u) continue;
                    const uint bx = x_offsets[4u + t] + rel_bx;
                    float4 x_lo0, x_lo1, x_hi0, x_hi1;
                    if (x_f16) {
                        device const half* xh = reinterpret_cast<device const half*>(x) + bx;
                        const uint4 vlo = *reinterpret_cast<device const uint4*>(xh + 0u);
                        const uint4 vhi = *reinterpret_cast<device const uint4*>(xh + 16u);
                        x_lo0 = float4(as_type<half4>(vlo.xy));
                        x_lo1 = float4(as_type<half4>(vlo.zw));
                        x_hi0 = float4(as_type<half4>(vhi.xy));
                        x_hi1 = float4(as_type<half4>(vhi.zw));
                    } else {
                        device const float* xf = reinterpret_cast<device const float*>(x) + bx;
                        x_lo0 = *reinterpret_cast<device const float4*>(xf + 0u);
                        x_lo1 = *reinterpret_cast<device const float4*>(xf + 4u);
                        x_hi0 = *reinterpret_cast<device const float4*>(xf + 16u);
                        x_hi1 = *reinterpret_cast<device const float4*>(xf + 20u);
                    }
                    sum_hi[t][r] += d * (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1)
                                       + dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
                }
            }
        }
    }
}

// Register-only 1-row/simdgroup IQ4_NL small-M GEMV (M = 2..8):
// Uses 2 lanes per 32-elem block (ib_step = tiisg >> 1, half_blk = tiisg & 1)
// so all 32 lanes stay 100% active on both K = 2048 (gate/up) and K = 512 (down),
// with float4 sum_a/sum_b in pure registers (zero thread-local stack spills).
inline void moe_gemv_iq4_nl_1row_small_m(device const uint8_t* W,
                                         uint row,
                                         uint N,
                                         uint K,
                                         bool is_soa,
                                         device const void* x,
                                         uint4 x_off_a,
                                         uint4 x_off_b,
                                         uint token_mask,
                                         bool x_f16,
                                         uint tiisg,
                                         threadgroup const half* lut,
                                         thread float4& sum_a,
                                         thread float4& sum_b) {
    const uint nb = K / QK8_0;
    const uint ib_step = tiisg >> 1;
    const uint half_blk = tiisg & 1u;
    const uint il = half_blk * 8u;
    device const block_iq4_nl* Wq = reinterpret_cast<device const block_iq4_nl*>(W);
    device const uint2* W_qs2 = reinterpret_cast<device const uint2*>(W);
    device const half* W_d = reinterpret_cast<device const half*>(W + size_t(N) * size_t(nb) * 16u);

    for (uint ib = ib_step; ib < nb; ib += 16u) {
        const size_t bidx = size_t(row) * nb + ib;
        float d;
        uchar4 qa, qb;
        if (is_soa) {
            const uint2 q64 = W_qs2[bidx * 2u + half_blk];
            d = float(W_d[bidx]);
            qa = as_type<uchar4>(q64.x);
            qb = as_type<uchar4>(q64.y);
        } else {
            device const block_iq4_nl* b = Wq + bidx;
            d = float(b->d);
            const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qs + il));
            qa = as_type<uchar4>(uint(u.x) | (uint(u.y) << 16));
            qb = as_type<uchar4>(uint(u.z) | (uint(u.w) << 16));
        }
        const half4 w_lo0 = moe_iq4nl_tg_lo4_h(qa, lut);
        const half4 w_lo1 = moe_iq4nl_tg_lo4_h(qb, lut);
        const half4 w_hi0 = moe_iq4nl_tg_hi4_h(qa, lut);
        const half4 w_hi1 = moe_iq4nl_tg_hi4_h(qb, lut);

        const uint rel_bx = ib * QK8_0 + il;
        if ((token_mask & 1u) != 0u) sum_a.x += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_a.x + rel_bx, x_f16);
        if ((token_mask & 2u) != 0u) sum_a.y += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_a.y + rel_bx, x_f16);
        if ((token_mask & 4u) != 0u) sum_a.z += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_a.z + rel_bx, x_f16);
        if ((token_mask & 8u) != 0u) sum_a.w += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_a.w + rel_bx, x_f16);
        if ((token_mask & 0xF0u) != 0u) {
            if ((token_mask & 16u) != 0u)  sum_b.x += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_b.x + rel_bx, x_f16);
            if ((token_mask & 32u) != 0u)  sum_b.y += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_b.y + rel_bx, x_f16);
            if ((token_mask & 64u) != 0u)  sum_b.z += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_b.z + rel_bx, x_f16);
            if ((token_mask & 128u) != 0u) sum_b.w += moe_iq4_dot4_act(float4(w_lo0), float4(w_lo1), float4(w_hi0), float4(w_hi1), d, x, x_off_b.w + rel_bx, x_f16);
        }
    }
}

// Small-M Stage 1 (IQ4_NL specialized, 4 rows/simdgroup = 16 rows/TG) for M = 1..8:
// Loops active tokens over the M=1 4-row/SG kernel so register footprint stays
// identical to M=1 (~24 regs, full M1 occupancy) while shared expert weights stay
// hot in L1/L2 cache across active tokens and math stays bit-identical to M=1.
// Grid: indirect (ceil_div(d_ff_exp, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv_iq4_nl_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                            device const uint8_t* staging_ring [[buffer(1)]],
                                            device const void* x [[buffer(2)]],
                                            device const MoESmallMUnique* unique_list [[buffer(3)]],
                                            device float* h_out [[buffer(4)]],
                                            constant MoEParams& p [[buffer(5)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            uint tiisg [[thread_index_in_simdgroup]],
                                            uint sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    device const MoESmallMUnique* up = unique_list + tgpig.y;
    const MoEExpertSlot slot = up->slot;
    uint active_mask = up->token_mask & ((1u << moe_small_m_tokens(p.num_tokens)) - 1u);
    if (active_mask == 0u) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    device const uint8_t* w_gate = moe_slot_ptr(expert_cache, staging_ring, slot,
                                                p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(expert_cache, staging_ring, slot,
                                              p.slot_stride_bytes, p.up_offset_in_slot);

    while (active_mask != 0u) {
        const uint t = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const uint x_off = t * p.d_model;
        float sum_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sum_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_soa) {
            moe_gemv_iq4_nl_soa_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_g);
            moe_gemv_iq4_nl_soa_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_u);
        } else {
            moe_gemv_iq4_nl_aos_4rows(w_gate, row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_g);
            moe_gemv_iq4_nl_aos_4rows(w_up,   row0, p.d_ff_exp, p.d_model, x, x_off, x_f16, tiisg, iq4_lut, sum_u);
        }
        const size_t pair_idx = size_t(t) * p.top_k + up->k_idx[t];
        for (uint r = 0u; r < 4u; ++r) {
            const float g = simd_sum(sum_g[r]);
            const float uv = simd_sum(sum_u[r]);
            if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
                h_out[pair_idx * p.d_ff_exp + row0 + r] = moe_apply_act(g, uv, p.activation);
            }
        }
    }
}

// Small-M Stage 2 (IQ4_NL specialized, 4 rows/simdgroup = 16 rows/TG) for M = 1..8.
// Grid: indirect (ceil_div(d_model, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_gemv_iq4_nl_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                         device const uint8_t* staging_ring [[buffer(1)]],
                                         device const float* down_scale [[buffer(2)]],
                                         device const float* h_in [[buffer(3)]],
                                         device const MoESmallMUnique* unique_list [[buffer(4)]],
                                         device const float* topk_weights [[buffer(5)]],
                                         device float* y_out [[buffer(6)]],
                                         constant MoEParams& p [[buffer(7)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         uint tiisg [[thread_index_in_simdgroup]],
                                         uint sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half iq4_lut[16];
    const uint tid = sgitg * 32u + tiisg;
    if (tid < 16u) {
        iq4_lut[tid] = half(kvalues_iq4nl[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_model) return;

    device const MoESmallMUnique* up = unique_list + tgpig.y;
    const MoEExpertSlot slot = up->slot;
    uint active_mask = up->token_mask & ((1u << moe_small_m_tokens(p.num_tokens)) - 1u);
    if (active_mask == 0u) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const bool is_soa = (p.flags & 16u) != 0u && (slot.pool_id == 0u);
    const float es = has_scale ? down_scale[up->expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(expert_cache, staging_ring, slot,
                                                p.slot_stride_bytes, p.down_offset_in_slot);

    while (active_mask != 0u) {
        const uint t = ctz(active_mask);
        active_mask &= active_mask - 1u;
        const size_t pair_idx = size_t(t) * p.top_k + up->k_idx[t];
        float sum_d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_soa) {
            moe_gemv_iq4_nl_soa_4rows(w_down, row0, p.d_model, p.d_ff_exp, h_in,
                                      uint(pair_idx) * p.d_ff_exp, false, tiisg, iq4_lut, sum_d);
        } else {
            moe_gemv_iq4_nl_aos_4rows(w_down, row0, p.d_model, p.d_ff_exp, h_in,
                                      uint(pair_idx) * p.d_ff_exp, false, tiisg, iq4_lut, sum_d);
        }
        const float rw = topk_weights[pair_idx] * es;
        for (uint r = 0u; r < 4u; ++r) {
            const float v = simd_sum(sum_d[r]);
            if (tiisg == 0u && (row0 + r) < p.d_model) {
                y_out[pair_idx * p.d_model + row0 + r] = rw * v;
            }
        }
    }
}

// Small-M Stage 1 (generic wtype specialized by fc_moe_gemv_wtype):
// deduplicated fused Gate + Up + Activation.
// Grid: indirect (ceil_div(d_ff_exp, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_gemv_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                     device const uint8_t* staging_ring [[buffer(1)]],
                                     device const void* x [[buffer(2)]],
                                     device const MoESmallMUnique* unique_list [[buffer(3)]],
                                     device float* h_out [[buffer(4)]],
                                     constant MoEParams& p [[buffer(5)]],
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     uint tiisg [[thread_index_in_simdgroup]],
                                     uint sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float g_tg[4][8][4];
    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_ff_exp) return;

    const MoESmallMUnique u = unique_list[tgpig.y];
    const bool x_f16 = (p.flags & 1u) != 0;
    const uint wtype = moe_effective_wtype(p.wtype);
    device const uint8_t* w_gate = moe_slot_ptr(expert_cache, staging_ring, u.slot,
                                                p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(expert_cache, staging_ring, u.slot,
                                              p.slot_stride_bytes, p.up_offset_in_slot);

    const uint x_offsets[8] = {
        0u, p.d_model, 2u * p.d_model, 3u * p.d_model,
        4u * p.d_model, 5u * p.d_model, 6u * p.d_model, 7u * p.d_model
    };
    const uint mask_lo = u.token_mask & 0xFu;
    const uint mask_hi = (u.token_mask >> 4u) & 0xFu;
    const uint n_lo = min(p.num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(p.num_tokens);

    {
        float sum_g_lo[4][4] = {};
        float sum_g_hi[4][4] = {};
        moe_gemv_4rows_small_m(w_gate, row0, p.d_ff_exp, p.d_model, wtype,
                               x, x_offsets, u.token_mask, p.num_tokens, x_f16, tiisg,
                               sum_g_lo, sum_g_hi);
        if (mask_lo != 0u) {
            for (uint t = 0u; t < n_lo; ++t) {
                if ((mask_lo & (1u << t)) == 0u) continue;
                for (uint r = 0u; r < 4u; ++r) {
                    const float g = simd_sum(sum_g_lo[t][r]);
                    if (tiisg == 0u) g_tg[sgitg][t][r] = g;
                }
            }
        }
        if (mask_hi != 0u) {
            for (uint t = 0u; t < n_hi; ++t) {
                if ((mask_hi & (1u << t)) == 0u) continue;
                for (uint r = 0u; r < 4u; ++r) {
                    const float g = simd_sum(sum_g_hi[t][r]);
                    if (tiisg == 0u) g_tg[sgitg][4u + t][r] = g;
                }
            }
        }
    }

    {
        float sum_u_lo[4][4] = {};
        float sum_u_hi[4][4] = {};
        moe_gemv_4rows_small_m(w_up, row0, p.d_ff_exp, p.d_model, wtype,
                               x, x_offsets, u.token_mask, p.num_tokens, x_f16, tiisg,
                               sum_u_lo, sum_u_hi);
        if (mask_lo != 0u) {
            for (uint t = 0u; t < n_lo; ++t) {
                if ((mask_lo & (1u << t)) == 0u) continue;
                const size_t pair_idx = size_t(t) * p.top_k + u.k_idx[t];
                for (uint r = 0u; r < 4u; ++r) {
                    const float uv = simd_sum(sum_u_lo[t][r]);
                    if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
                        h_out[pair_idx * p.d_ff_exp + row0 + r] =
                            moe_apply_act(g_tg[sgitg][t][r], uv, p.activation);
                    }
                }
            }
        }
        if (mask_hi != 0u) {
            for (uint t = 0u; t < n_hi; ++t) {
                if ((mask_hi & (1u << t)) == 0u) continue;
                const uint tok = 4u + t;
                const size_t pair_idx = size_t(tok) * p.top_k + u.k_idx[tok];
                for (uint r = 0u; r < 4u; ++r) {
                    const float uv = simd_sum(sum_u_hi[t][r]);
                    if (tiisg == 0u && (row0 + r) < p.d_ff_exp) {
                        h_out[pair_idx * p.d_ff_exp + row0 + r] =
                            moe_apply_act(g_tg[sgitg][tok][r], uv, p.activation);
                    }
                }
            }
        }
    }
}

// Small-M Stage 2 (generic wtype specialized by fc_moe_gemv_wtype):
// deduplicated weighted Down projection.
// Grid: indirect (ceil_div(d_model, 16), num_unique, 1), Threadgroup: (32, 4, 1).
kernel void moe_down_gemv_small_m(device const uint8_t* expert_cache [[buffer(0)]],
                                  device const uint8_t* staging_ring [[buffer(1)]],
                                  device const float* down_scale [[buffer(2)]],
                                  device const float* h_in [[buffer(3)]],
                                  device const MoESmallMUnique* unique_list [[buffer(4)]],
                                  device const float* topk_weights [[buffer(5)]],
                                  device float* y_out [[buffer(6)]],
                                  constant MoEParams& p [[buffer(7)]],
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  uint tiisg [[thread_index_in_simdgroup]],
                                  uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + sgitg) * 4u;
    if (row0 >= p.d_model) return;

    const MoESmallMUnique u = unique_list[tgpig.y];
    const bool has_scale = (p.flags & 4u) != 0;
    const float es = has_scale ? down_scale[u.expert_id] : 1.0f;
    const uint down_wtype = moe_effective_wtype(p.down_wtype);
    device const uint8_t* w_down = moe_slot_ptr(expert_cache, staging_ring, u.slot,
                                                p.slot_stride_bytes, p.down_offset_in_slot);

    uint x_offsets[8] = {};
    for (uint t = 0u; t < moe_small_m_tokens(p.num_tokens); ++t) {
        if ((u.token_mask & (1u << t)) != 0u) {
            x_offsets[t] = (t * p.top_k + u.k_idx[t]) * p.d_ff_exp;
        }
    }

    float sum_d_lo[4][4] = {};
    float sum_d_hi[4][4] = {};
    moe_gemv_4rows_small_m(w_down, row0, p.d_model, p.d_ff_exp, down_wtype,
                           h_in, x_offsets, u.token_mask, p.num_tokens, false, tiisg,
                           sum_d_lo, sum_d_hi);

    const uint mask_lo = u.token_mask & 0xFu;
    const uint mask_hi = (u.token_mask >> 4u) & 0xFu;
    const uint n_lo = min(p.num_tokens, 4u);
    const uint n_hi = moe_small_m_hi_tokens(p.num_tokens);

    if (mask_lo != 0u) {
        for (uint t = 0u; t < n_lo; ++t) {
            if ((mask_lo & (1u << t)) == 0u) continue;
            const size_t pair_idx = size_t(t) * p.top_k + u.k_idx[t];
            const float rw = topk_weights[pair_idx] * es;
            for (uint r = 0u; r < 4u; ++r) {
                const float v = simd_sum(sum_d_lo[t][r]);
                if (tiisg == 0u && (row0 + r) < p.d_model) {
                    y_out[pair_idx * p.d_model + row0 + r] = rw * v;
                }
            }
        }
    }
    if (mask_hi != 0u) {
        for (uint t = 0u; t < n_hi; ++t) {
            if ((mask_hi & (1u << t)) == 0u) continue;
            const uint tok = 4u + t;
            const size_t pair_idx = size_t(tok) * p.top_k + u.k_idx[tok];
            const float rw = topk_weights[pair_idx] * es;
            for (uint r = 0u; r < 4u; ++r) {
                const float v = simd_sum(sum_d_hi[t][r]);
                if (tiisg == 0u && (row0 + r) < p.d_model) {
                    y_out[pair_idx * p.d_model + row0 + r] = rw * v;
                }
            }
        }
    }
}

// ============================================================================
// Prefill (num_tokens > 1): Count/Bin + Indirect Tiled Gather-GEMM + Reduce
// ============================================================================
//
// The gather-GEMM's dense projections run on the #118 GEMM path. This file is
// compiled after shaders/20_gemm.metal in the same translation unit, so it
// reuses that kernel's tile shape (the narrow 64-row M tile here), float
// threadgroup staging layout, software-pipelined K loop, per-format weight
// staging and simdgroup compute verbatim. Only the gather is MoE-specific:
// A rows come from sorted
// (token, k) pairs, and B rows come from an expert's slot in the Expert Cache
// or Prefill Staging Ring. Streaming, slot resolution and the Expert Cache
// contract are untouched.

// 64-row M tile: the #118 kernel body supports both 64 and 128 rows, and the
// dense host already picks 64 for small M. A routed expert usually has far
// fewer than 128 (token, k) pairs, and a wider tile only adds empty rows of
// matrix-unit work, so the narrow tile is never worse here.
#define MOE_GEMM_BM 32u
#define MOE_GEMM_BN GEMM_BN   // columns of an expert projection
#define MOE_GEMM_BK GEMM_BK   // reduction elements per K stage
#define MOE_GEMM_SG (MOE_GEMM_BM / 8u)  // simdgroups in a threadgroup

struct MoETileInfo {
    uint expert_id;
    uint pair_start;
    uint pair_count;
};

// Reduction length, specialized by the host through function constant 0 (the
// same fc_K declaration the dense GEMM uses). Falls back to the runtime value.
inline uint moe_gemm_k(constant MoEParams& p, uint fallback) {
    if (is_function_constant_defined(fc_K) && fc_K != 0u) return fc_K;
    return fallback;
}

// Gathered activation stage: the dense gemm_stage_a, except row m_local is the
// token of sorted_pairs[pair_start + m_local] and rows past the tile's pair
// count stage zeros.
inline void moe_gemm_stage_a(device const void* x,
                             uint K,
                             device const uint* sorted_pairs,
                             uint pair_start,
                             uint pair_count,
                             uint top_k,
                             uint k0,
                             bool x_f16,
                             uint tid,
                             thread ARegs& r) {
    const uint m_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const uint gk = k0 + k_local;

    if (m_local >= pair_count) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint token = sorted_pairs[pair_start + m_local] / top_k;

    if (!x_f16) {
        device const float* a_ptr = reinterpret_cast<device const float*>(x);
        const size_t base = size_t(token) * K + gk;
        if (gk + 8u <= K && (base & 3u) == 0u) {
            device const float4* src = reinterpret_cast<device const float4*>(a_ptr + base);
            r.v0 = src[0];
            r.v1 = src[1];
        } else {
            device const float* row = a_ptr + size_t(token) * K + gk;
            r.v0 = float4((gk + 0u < K) ? row[0] : 0.0f, (gk + 1u < K) ? row[1] : 0.0f,
                          (gk + 2u < K) ? row[2] : 0.0f, (gk + 3u < K) ? row[3] : 0.0f);
            r.v1 = float4((gk + 4u < K) ? row[4] : 0.0f, (gk + 5u < K) ? row[5] : 0.0f,
                          (gk + 6u < K) ? row[6] : 0.0f, (gk + 7u < K) ? row[7] : 0.0f);
        }
    } else {
        device const half* a_ptr = reinterpret_cast<device const half*>(x);
        const size_t base = size_t(token) * K + gk;
        if (gk + 8u <= K && (base & 3u) == 0u) {
            device const half4* src = reinterpret_cast<device const half4*>(a_ptr + base);
            r.v0 = float4(src[0]);
            r.v1 = float4(src[1]);
        } else {
            device const half* row = a_ptr + size_t(token) * K + gk;
            r.v0 = float4((gk + 0u < K) ? float(row[0]) : 0.0f, (gk + 1u < K) ? float(row[1]) : 0.0f,
                          (gk + 2u < K) ? float(row[2]) : 0.0f, (gk + 3u < K) ? float(row[3]) : 0.0f);
            r.v1 = float4((gk + 4u < K) ? float(row[4]) : 0.0f, (gk + 5u < K) ? float(row[5]) : 0.0f,
                          (gk + 6u < K) ? float(row[6]) : 0.0f, (gk + 7u < K) ? float(row[7]) : 0.0f);
        }
    }
}

// Runtime-format dispatch onto the dense GEMM's per-format B stage. The expert
// weight pointer is just a device pointer into a slot, so the staging code is
// identical to the dense path.
inline void moe_gemm_stage_b_iq4_xs_soa(device const uint8_t* W, uint N, uint K,
                                        uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK_K;
    const uint ib_sub = (k0 & 255u) >> 5;
    const size_t total_blocks = size_t(N) * nb;
    const size_t bidx = size_t(gn) * nb + (k0 >> 8);
    device const uint2* hdr_base =
        reinterpret_cast<device const uint2*>(W + total_blocks * 128u);
    const uint2 hdr = hdr_base[bidx];
    const float d = float(as_type<half2>(hdr.x).x);
    const uint scales_h = hdr.x >> 16;
    const uint scales_l = hdr.y;
    const uint low4 = (scales_l >> (4u * ib_sub)) & 0x0Fu;
    const uint high2 = (scales_h >> (2u * ib_sub)) & 0x03u;
    const float dl = d * float(int(low4 | (high2 << 4)) - 32);
    device const uint8_t* qs = W + bidx * 128u + 16u * ib_sub + l_off;
    device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(qs);
    const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
    const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
    r.v0 = float4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y],
                  kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * dl;
    r.v1 = float4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y],
                  kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * dl;
}

inline void moe_gemm_stage_b_iq4_nl_soa(device const uint8_t* W, uint N, uint K,
                                        uint n0, uint k0, uint tid, thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    const bool hi_half = (k_local >= 16u);
    const uint l_off = k_local & 15u;
    const uint gn = n0 + n_local;
    if (gn >= N) {
        r.v0 = float4(0.0f);
        r.v1 = float4(0.0f);
        return;
    }
    const uint nb = K / QK8_0;
    const size_t total_blocks = size_t(N) * nb;
    const size_t bidx = size_t(gn) * nb + (k0 >> 5);
    device const half* d_base =
        reinterpret_cast<device const half*>(W + total_blocks * 16u);
    const float d = float(d_base[bidx]);
    device const uint8_t* qs = W + bidx * 16u + l_off;
    device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(qs);
    const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
    const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
    r.v0 = float4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y],
                  kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * d;
    r.v1 = float4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y],
                  kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * d;
}

inline void moe_gemm_stage_b(uint wtype,
                             device const void* W,
                             uint N, uint K,
                             uint n0, uint k0,
                             uint tid,
                             thread BRegs& r,
                             bool is_soa = false) {
    r.v0 = float4(0.0f);
    r.v1 = float4(0.0f);
    switch (wtype) {
        case 0u: gemm_stage_b_f32(reinterpret_cast<device const float*>(W), N, K, n0, k0, tid, r); break;
        case 1u: gemm_stage_b_f16(reinterpret_cast<device const half*>(W), N, K, n0, k0, tid, r); break;
        case 2u: gemm_stage_b_q8_0(reinterpret_cast<device const block_q8_0*>(W), N, K, n0, k0, tid, r); break;
        case 3u: gemm_stage_b_q4_k(reinterpret_cast<device const block_q4_k*>(W), N, K, n0, k0, tid, r); break;
        case 4u: gemm_stage_b_q5_k(reinterpret_cast<device const block_q5_k*>(W), N, K, n0, k0, tid, r); break;
        case 5u: gemm_stage_b_q6_k(reinterpret_cast<device const block_q6_k*>(W), N, K, n0, k0, tid, r); break;
        case 6u:
            if (is_soa) moe_gemm_stage_b_iq4_xs_soa(reinterpret_cast<device const uint8_t*>(W), N, K, n0, k0, tid, r);
            else        gemm_stage_b_iq4_xs(reinterpret_cast<device const block_iq4_xs*>(W), N, K, n0, k0, tid, r);
            break;
        case 7u:
            if (is_soa) moe_gemm_stage_b_iq4_nl_soa(reinterpret_cast<device const uint8_t*>(W), N, K, n0, k0, tid, r);
            else        gemm_stage_b_iq4_nl(reinterpret_cast<device const block_iq4_nl*>(W), N, K, n0, k0, tid, r);
            break;
        case 8u: gemm_stage_b_iq3_s(reinterpret_cast<device const block_iq3_s*>(W), N, K, n0, k0, tid, r); break;
        case 10u: gemm_stage_b_q4_0(reinterpret_cast<device const block_q4_0*>(W), N, K, n0, k0, tid, r); break;
    }
}

// Pipelined K loop, the MoE analogue of GEMM_MAIN_LOOP: while the matrix unit
// consumes the current stage the next A rows (gathered or linear) and B tile
// are dequantized into registers, then written after the read barrier.
// A_STAGE(kk, ar) fills the A registers for K offset kk; STAGE_B(kk) fills br.
#define MOE_GEMM_LOOP(A_STAGE, STAGE_B, ACC)                                    \
    ARegs ar;                                                                  \
    BRegs br;                                                                  \
    A_STAGE(0u, ar);                                                           \
    STAGE_B(0u);                                                               \
    gemm_write_a(sa, tid, ar);                                                  \
    gemm_write_b(sb, tid, br);                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                            \
    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;                       \
    for (uint ki = 0u; ki < nk; ++ki) {                                         \
        gemm_compute(tid >> 5, sa, sb, ACC);                                    \
        const uint kk = ki * MOE_GEMM_BK;                                       \
        const bool more = (kk + MOE_GEMM_BK) < K;                               \
        if (more) {                                                            \
            A_STAGE(kk + MOE_GEMM_BK, ar);                                      \
            STAGE_B(kk + MOE_GEMM_BK);                                          \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
        if (more) {                                                            \
            gemm_write_a(sa, tid, ar);                                          \
            gemm_write_b(sb, tid, br);                                          \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    }

// One 8x8 accumulator tile per simdgroup is parked in threadgroup scratch so
// its lanes can read it back elementwise. All simdgroups run concurrently, so
// the scratch holds one tile per simdgroup.
inline void moe_store_acc(thread simdgroup_float8x8& acc, threadgroup float* dst) {
    simdgroup_store(acc, dst, 8u);
}

// Gate+Up epilogue: for each 8x8 tile, both projections are parked, then every
// lane applies the activation and writes the result to h_out.
inline void moe_gate_up_epilogue(threadgroup float* scratch,
                                device float* h_out,
                                uint d_ff_exp, uint n0,
                                uint pair_start, uint pair_count,
                                uint activation,
                                uint tid, uint sgitg,
                                thread simdgroup_float8x8 acc_g[4][2],
                                thread simdgroup_float8x8 acc_u[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    threadgroup float* sg_g = scratch + sgitg * 64u;
    threadgroup float* sg_u = scratch + MOE_GEMM_SG * 64u + sgitg * 64u;

    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc_g[i][j], sg_g);
            moe_store_acc(acc_u[i][j], sg_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_ff_exp) {
                    h_out[(pair_start + gm) * d_ff_exp + gn] =
                        moe_apply_act(sg_g[e], sg_u[e], activation);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Down epilogue: scatter each pair's row back to its original (token, k) row
// and apply the routing weight and optional per-expert scale.
inline void moe_down_epilogue(threadgroup float* scratch,
                              device float* y_out,
                              uint d_model, uint n0,
                              uint pair_start, uint pair_count,
                              device const uint* sorted_pairs,
                              device const float* topk_weights,
                              float escale,
                              uint tid, uint sgitg,
                              thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    threadgroup float* sg = scratch + sgitg * 64u;

    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc[i][j], sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_model) {
                    const uint orig = sorted_pairs[pair_start + gm];
                    y_out[size_t(orig) * d_model + gn] =
                        topk_weights[orig] * escale * sg[e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// --- 32x64x32 half-MMA MoE prefill GEMM (#313) -------------------------------
// Exact BM=32 matches average pair_count=32 at 1K tokens on Qwen3.6 (256 experts,
// top_k=8), cutting wasted zero-row FLOPs in half vs BM=64. 8 simdgroups (256
// threads) laid out 2x4 give each simdgroup a 16x16 (2x2) accumulator tile,
// cutting register pressure 2x (gate+up) / 4x (down). Padded smem = 6,656 B
// (sa: 32x36 half = 2,304 B, sb: 32x68 half = 4,352 B), aliased by epilogue.
#define MOE_H_SA_STRIDE 36u
#define MOE_H_SB_STRIDE 68u
#define MOE_H_SB_T_STRIDE 36u
#define MOE_H_SA_HALFS (MOE_GEMM_BM * MOE_H_SA_STRIDE)
#define MOE_H_SB_HALFS (MOE_GEMM_BN * MOE_H_SB_T_STRIDE)
#define MOE_H_SMEM_FLOATS 2048u  // 8,192 bytes (>= 6,656 B stage and >= 4,096 B epi)
// Double-buffered 32h smem (#367, transposed B stage): 2x(32x36 half) + 2x(64x36 half)
// = 13,824 B (3,456 floats, < 16 KiB so 2 TGs stay resident per M1 core).
#define MOE_H_DB_SMEM_FLOATS ((2u * MOE_H_SA_HALFS + 2u * MOE_H_SB_HALFS) / 2u)

inline void moe_h_write_a_32(threadgroup half* sa, uint tid, const thread ARegs& r) {
    if (tid >= 128u) return;
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(sa + (tid >> 2) * MOE_H_SA_STRIDE + (tid & 3u) * 8u);
    dst[0] = half4(r.v0);
    dst[1] = half4(r.v1);
}

inline void moe_h_write_b_32(threadgroup half* sb, uint tid, const thread BRegs& r) {
    if (tid >= 256u) return;
    // Linear [N][K] half4 stores replace 8 scalar bank-conflicted column stores;
    // moe_h_compute_32 uses hardware transpose_matrix=true on simdgroup_load.
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(sb + (tid >> 2) * MOE_H_SB_T_STRIDE + (tid & 3u) * 8u);
    dst[0] = half4(r.v0);
    dst[1] = half4(r.v1);
}

inline void moe_h_compute_32(uint sgitg,
                             threadgroup const half* sa,
                             threadgroup const half* sb,
                             thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 2) * 16u;
    const uint sg_n = (sgitg & 3u) * 16u;
    #pragma unroll
    for (uint kk = 0u; kk < MOE_GEMM_BK; kk += 8u) {
        simdgroup_half8x8 ma0, ma1;
        simdgroup_half8x8 mb0, mb1;
        simdgroup_load(ma0, sa + (sg_m + 0u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(ma1, sa + (sg_m + 8u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(mb0, sb + (sg_n + 0u) * MOE_H_SB_T_STRIDE + kk, MOE_H_SB_T_STRIDE, ulong2(0, 0), true);
        simdgroup_load(mb1, sb + (sg_n + 8u) * MOE_H_SB_T_STRIDE + kk, MOE_H_SB_T_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
}

inline void moe_gate_up_epilogue_32(threadgroup float* scratch,
                                    device float* h_out,
                                    uint d_ff_exp, uint n0,
                                    uint pair_start, uint pair_count,
                                    uint activation,
                                    uint tid, uint sgitg,
                                    thread simdgroup_float8x8 acc_g[2][2],
                                    thread simdgroup_float8x8 acc_u[2][2]) {
    const uint sg_m = (sgitg >> 2) * 16u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    threadgroup float* sg_g = scratch + sgitg * 64u;
    threadgroup float* sg_u = scratch + 8u * 64u + sgitg * 64u;

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc_g[i][j], sg_g);
            moe_store_acc(acc_u[i][j], sg_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_ff_exp) {
                    h_out[(pair_start + gm) * d_ff_exp + gn] =
                        moe_apply_act(sg_g[e], sg_u[e], activation);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void moe_down_epilogue_32(threadgroup float* scratch,
                                 device float* y_out,
                                 uint d_model, uint n0,
                                 uint pair_start, uint pair_count,
                                 device const uint* sorted_pairs,
                                 device const float* topk_weights,
                                 float escale,
                                 uint tid, uint sgitg,
                                 thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 2) * 16u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    threadgroup float* sg = scratch + sgitg * 64u;

    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc[i][j], sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_model) {
                    const uint orig = sorted_pairs[pair_start + gm];
                    y_out[size_t(orig) * d_model + gn] =
                        topk_weights[orig] * escale * sg[e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&expert_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        uint offset = 0u;
        uint tile_idx = 0u;
        const uint bm = (p.flags & kMoEFlagTile64) != 0u ? 64u : MOE_GEMM_BM;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint cnt = atomic_load_explicit(&expert_counts[e], memory_order_relaxed);
            expert_offsets[e] = offset;
            atomic_store_explicit(&expert_counts[e], offset, memory_order_relaxed);
            const uint ntiles = (cnt + bm - 1u) / bm;
            for (uint t = 0u; t < ntiles; ++t) {
                const uint start = offset + t * bm;
                const uint rem = cnt - t * bm;
                tile_info[tile_idx++] = MoETileInfo{e, start, min(bm, rem)};
            }
            offset += cnt;
        }
        expert_offsets[p.num_experts] = offset;
        indirect_gate_up[0] = (p.d_ff_exp + MOE_GEMM_BN - 1u) / MOE_GEMM_BN;
        indirect_gate_up[1] = tile_idx;
        indirect_gate_up[2] = 1u;
        indirect_down[0] = (p.d_model + MOE_GEMM_BN - 1u) / MOE_GEMM_BN;
        indirect_down[1] = tile_idx;
        indirect_down[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint idx = tid; idx < total_pairs; idx += 256u) {
        const uint e = topk_ids[idx];
        if (e < p.num_experts) {
            const uint pos = atomic_fetch_add_explicit(&expert_counts[e], 1u, memory_order_relaxed);
            sorted_pairs[pos] = idx;
        }
    }
}

inline bool moe_slot_is_soa(uint flags, uint pool_id) {
    return pool_id == 0u ? ((flags & kMoEFlagCacheIsSoA) != 0u)
                         : ((flags & kMoEFlagStagingIsSoA) != 0u);
}

// Gate/Up staging macros. The weight rows come from the routed expert's slot;
// the activation rows are gathered from x by the sorted pair list.
#define MOE_STAGE_A_GATHER(kk, rr)                                             \
    moe_gemm_stage_a(x, K, sorted_pairs, pair_start, pair_count, top_k, kk,     \
                     x_f16, tid, rr)
#define MOE_STAGE_B_GATE(kk)                                                   \
    moe_gemm_stage_b(p.wtype, w_gate, p.d_ff_exp, K, n0, kk, tid, br,          \
                     moe_slot_is_soa(p.flags, slot_table[tile.expert_id].pool_id))
#define MOE_STAGE_B_UP(kk)                                                     \
    moe_gemm_stage_b(p.wtype, w_up, p.d_ff_exp, K, n0, kk, tid, br,            \
                     moe_slot_is_soa(p.flags, slot_table[tile.expert_id].pool_id))

// Prefill Stage 1: Indirect Tiled Gather-GEMM (Gate + Up + Activation).
// Indirect Grid: (ceil_div(d_ff_exp, 64), total_tiles, 1), Threadgroup: (256, 1, 1).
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + MOE_GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    {
        MOE_GEMM_LOOP(MOE_STAGE_A_GATHER, MOE_STAGE_B_GATE, acc_g)
    }
    {
        MOE_GEMM_LOOP(MOE_STAGE_A_GATHER, MOE_STAGE_B_UP, acc_u)
    }

    // The epilogue runs after both K loops, so the stage buffer is free scratch.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_gate_up_epilogue(smem, h_out, p.d_ff_exp, n0, pair_start, pair_count,
                         p.activation, tid, sgitg, acc_g, acc_u);
}

// Experimental gate+up A-staging fusion for #220, kept as a separate entry
// point so the production kernel is untouched. The gathered A stage is written
// once per K and reused by both projections; only B (gate, then up) is restaged
// through the single B stage buffer. Same math and epilogue as moe_gate_up_gemm.
kernel void moe_gate_up_gemm_fused_a(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + MOE_GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    ARegs ar;
    BRegs br;
    MOE_STAGE_A_GATHER(0u, ar);
    MOE_STAGE_B_GATE(0u);
    gemm_write_a(sa, tid, ar);
    gemm_write_b(sb, tid, br);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    for (uint ki = 0u; ki < nk; ++ki) {
        const uint kk = ki * MOE_GEMM_BK;
        const bool more = (kk + MOE_GEMM_BK) < K;
        gemm_compute(tid >> 5, sa, sb, acc_g);
        // A stays staged: swap only B from gate to up for this K.
        MOE_STAGE_B_UP(kk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_write_b(sb, tid, br);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_compute(tid >> 5, sa, sb, acc_u);
        if (more) {
            MOE_STAGE_A_GATHER(kk + MOE_GEMM_BK, ar);
            MOE_STAGE_B_GATE(kk + MOE_GEMM_BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (more) {
            gemm_write_a(sa, tid, ar);
            gemm_write_b(sb, tid, br);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_gate_up_epilogue(smem, h_out, p.d_ff_exp, n0, pair_start, pair_count,
                         p.activation, tid, sgitg, acc_g, acc_u);
}

// Down staging macros. h_in is contiguous per pair, so the dense A stage is
// reused directly on the tile's first row.
#define MOE_STAGE_A_LINEAR(kk, rr)                                             \
    gemm_stage_a(a_ptr, pair_count, K, 0u, kk, false, tid, rr)
#define MOE_STAGE_B_DOWN(kk)                                                   \
    moe_gemm_stage_b(p.down_wtype, w_down, p.d_model, K, n0, kk, tid, br,      \
                     moe_slot_is_soa(p.flags, slot_table[tile.expert_id].pool_id))

// Prefill Stage 2: Indirect Tiled Gather-GEMM (Down projection).
// Indirect Grid: (ceil_div(d_model, 64), total_tiles, 1), Threadgroup: (256, 1, 1).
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_model) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const float escale = has_scale ? down_scale[tile.expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.down_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_ff_exp);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    device const float* a_ptr = h_in + size_t(pair_start) * K;

    threadgroup float smem[GEMM_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + MOE_GEMM_BM * GEMM_SA_STRIDE_F;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    {
        MOE_GEMM_LOOP(MOE_STAGE_A_LINEAR, MOE_STAGE_B_DOWN, acc)
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_down_epilogue(smem, y_out, p.d_model, n0, pair_start, pair_count,
                      sorted_pairs, topk_weights, escale, tid, sgitg, acc);
}

// Prefill Stage 1 (32x64x32 half-MMA, #313, double-buffered #367):
// matches avg pair_count=32, double-buffered A and B staging with half8x8
// operands + FP32 accumulation, cutting barriers from 4 to 2 per K tile.
kernel void moe_gate_up_gemm_32h(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;
    const uint wtype = moe_effective_wtype(p.wtype);
    const bool is_soa = moe_effective_is_soa(p.flags, slot_table[tile.expert_id].pool_id);

    threadgroup float smem_raw[MOE_H_DB_SMEM_FLOATS];
    threadgroup half* sa0 = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* sa1 = sa0 + MOE_H_SA_HALFS;
    threadgroup half* sb0 = sa1 + MOE_H_SA_HALFS;
    threadgroup half* sb1 = sb0 + MOE_H_SB_HALFS;

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    if (nk > 0u) {
        if (tid < 128u) {
            ARegs ar;
            MOE_STAGE_A_GATHER(0u, ar);
            moe_h_write_a_32(sa0, tid, ar);
        }
        {
            BRegs br;
            moe_gemm_stage_b(wtype, w_gate, p.d_ff_exp, K, n0, 0u, tid, br, is_soa);
            moe_h_write_b_32(sb0, tid, br);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < nk; ++ki) {
            const uint kk = ki * MOE_GEMM_BK;
            const bool even = (ki & 1u) == 0u;
            threadgroup half* sa_cur = even ? sa0 : sa1;
            threadgroup half* sa_nxt = even ? sa1 : sa0;
            const bool more = (ki + 1u) < nk;

            // Compute gate MMA from (sa_cur, sb0) while staging up B(ki) into sb1.
            moe_h_compute_32(sgitg, sa_cur, sb0, acc_g);
            {
                BRegs br;
                moe_gemm_stage_b(wtype, w_up, p.d_ff_exp, K, n0, kk, tid, br, is_soa);
                moe_h_write_b_32(sb1, tid, br);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute up MMA from (sa_cur, sb1) while staging next K tile into (sa_nxt, sb0).
            moe_h_compute_32(sgitg, sa_cur, sb1, acc_u);
            if (more) {
                const uint kk_next = kk + MOE_GEMM_BK;
                if (tid < 128u) {
                    ARegs ar;
                    MOE_STAGE_A_GATHER(kk_next, ar);
                    moe_h_write_a_32(sa_nxt, tid, ar);
                }
                {
                    BRegs br;
                    moe_gemm_stage_b(wtype, w_gate, p.d_ff_exp, K, n0, kk_next, tid, br, is_soa);
                    moe_h_write_b_32(sb0, tid, br);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    moe_gate_up_epilogue_32(smem_raw, h_out, p.d_ff_exp, n0, pair_start, pair_count,
                            p.activation, tid, sgitg, acc_g, acc_u);
}

// Prefill Stage 2 (32x64x32 half-MMA, #313, pipelined #367):
// matches avg pair_count=32, double-buffered A and B staging with half8x8
// operands + FP32 accumulation, cutting barriers from 2 to 1 per K tile.
kernel void moe_down_gemm_32h(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_model) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const float escale = has_scale ? down_scale[tile.expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.down_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_ff_exp);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    device const float* a_ptr = h_in + size_t(pair_start) * K;
    const uint wtype = moe_effective_wtype(p.down_wtype);
    const bool is_soa = moe_effective_is_soa(p.flags, slot_table[tile.expert_id].pool_id);

    threadgroup float smem_raw[MOE_H_DB_SMEM_FLOATS];
    threadgroup half* sa0 = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* sa1 = sa0 + MOE_H_SA_HALFS;
    threadgroup half* sb0 = sa1 + MOE_H_SA_HALFS;
    threadgroup half* sb1 = sb0 + MOE_H_SB_HALFS;

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    if (nk > 0u) {
        if (tid < 128u) {
            ARegs ar;
            MOE_STAGE_A_LINEAR(0u, ar);
            moe_h_write_a_32(sa0, tid, ar);
        }
        {
            BRegs br;
            moe_gemm_stage_b(wtype, w_down, p.d_model, K, n0, 0u, tid, br, is_soa);
            moe_h_write_b_32(sb0, tid, br);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < nk; ++ki) {
            const bool even = (ki & 1u) == 0u;
            threadgroup half* sa_cur = even ? sa0 : sa1;
            threadgroup half* sb_cur = even ? sb0 : sb1;
            threadgroup half* sa_nxt = even ? sa1 : sa0;
            threadgroup half* sb_nxt = even ? sb1 : sb0;
            const bool more = (ki + 1u) < nk;

            moe_h_compute_32(sgitg, sa_cur, sb_cur, acc);
            if (more) {
                const uint kk_next = (ki + 1u) * MOE_GEMM_BK;
                if (tid < 128u) {
                    ARegs ar;
                    MOE_STAGE_A_LINEAR(kk_next, ar);
                    moe_h_write_a_32(sa_nxt, tid, ar);
                }
                {
                    BRegs br;
                    moe_gemm_stage_b(wtype, w_down, p.d_model, K, n0, kk_next, tid, br, is_soa);
                    moe_h_write_b_32(sb_nxt, tid, br);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    moe_down_epilogue_32(smem_raw, y_out, p.d_model, n0, pair_start, pair_count,
                         sorted_pairs, topk_weights, escale, tid, sgitg, acc);
}

// --- 64x64x32 half-MMA MoE prefill GEMM (2x weight reuse vs 32h) -----------
// All 256 threads actively stage A (64 rows x 32 cols = 256 row-slices).
// sa: 64x36 half (4,608 B), sb0/sb1: 2x(64x36 half) (9,216 B) => 13,824 B
// total (< 16 KiB, 2 TGs stay resident per M1 core).
#define MOE_H64_BM 64u
#define MOE_H64_SA_HALFS (MOE_H64_BM * MOE_H_SA_STRIDE)
#define MOE_H64_SB_HALFS (MOE_GEMM_BN * MOE_H_SB_T_STRIDE)
// Double-buffered A+B (2x4,608 + 2x4,608 = 18,432 B): cuts 1 barrier/K-tile.
#define MOE_H64_SMEM_FLOATS ((2u * MOE_H64_SA_HALFS + 2u * MOE_H64_SB_HALFS) / 2u)

inline void moe_h_stage_b_64_direct(uint wtype, device const uint8_t* W, uint N, uint K,
                                    uint n0, uint k0, uint tid, bool is_soa,
                                    threadgroup half* sb) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(sb + n_local * MOE_H_SB_T_STRIDE + k_local);
    if (is_soa && wtype == 7u) {
        const uint gn = n0 + n_local;
        if (gn >= N) { dst[0] = half4(0.0h); dst[1] = half4(0.0h); return; }
        const bool hi_half = (k_local >= 16u);
        const uint l_off = k_local & 15u;
        const uint nb = K / QK8_0;
        const size_t total_blocks = size_t(N) * nb;
        const size_t bidx = size_t(gn) * nb + (k0 >> 5);
        const half d = reinterpret_cast<device const half*>(W + total_blocks * 16u)[bidx];
        device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(W + bidx * 16u + l_off);
        const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
        const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
        dst[0] = half4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y], kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * d;
        dst[1] = half4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y], kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * d;
        return;
    }
    if (is_soa && wtype == 6u) {
        const uint gn = n0 + n_local;
        if (gn >= N) { dst[0] = half4(0.0h); dst[1] = half4(0.0h); return; }
        const bool hi_half = (k_local >= 16u);
        const uint l_off = k_local & 15u;
        const uint nb = K / QK_K;
        const uint ib_sub = (k0 & 255u) >> 5;
        const size_t total_blocks = size_t(N) * nb;
        const size_t bidx = size_t(gn) * nb + (k0 >> 8);
        const uint2 hdr = reinterpret_cast<device const uint2*>(W + total_blocks * 128u)[bidx];
        const float d = float(as_type<half2>(hdr.x).x);
        const uint low4 = (hdr.y >> (4u * ib_sub)) & 0x0Fu;
        const uint high2 = ((hdr.x >> 16) >> (2u * ib_sub)) & 0x03u;
        const half dl = half(d * float(int(low4 | (high2 << 4)) - 32));
        device const packed_uchar4* qs4 = reinterpret_cast<device const packed_uchar4*>(W + bidx * 128u + 16u * ib_sub + l_off);
        const uchar4 q0 = hi_half ? (qs4[0] >> 4) : (qs4[0] & 0x0Fu);
        const uchar4 q1 = hi_half ? (qs4[1] >> 4) : (qs4[1] & 0x0Fu);
        dst[0] = half4(kvalues_iq4nl[q0.x], kvalues_iq4nl[q0.y], kvalues_iq4nl[q0.z], kvalues_iq4nl[q0.w]) * dl;
        dst[1] = half4(kvalues_iq4nl[q1.x], kvalues_iq4nl[q1.y], kvalues_iq4nl[q1.z], kvalues_iq4nl[q1.w]) * dl;
        return;
    }
    BRegs br;
    moe_gemm_stage_b(wtype, W, N, K, n0, k0, tid, br, is_soa);
    dst[0] = half4(br.v0);
    dst[1] = half4(br.v1);
}

inline void moe_h_write_a_64(threadgroup half* sa, uint tid, const thread ARegs& r) {
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(sa + (tid >> 2) * MOE_H_SA_STRIDE + (tid & 3u) * 8u);
    dst[0] = half4(r.v0);
    dst[1] = half4(r.v1);
}

inline void moe_h_stage_a_64_direct(device const void* x,
                                    uint K,
                                    device const uint* sorted_pairs,
                                    uint pair_start,
                                    uint pair_count,
                                    uint top_k,
                                    uint k0,
                                    bool x_f16,
                                    uint tid,
                                    threadgroup half* sa) {
    const uint m_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(sa + m_local * MOE_H_SA_STRIDE + k_local);
    if (m_local >= pair_count) {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
        return;
    }
    const uint gk = k0 + k_local;
    const uint token = sorted_pairs[pair_start + m_local] / top_k;
    if (x_f16) {
        device const half* a_ptr = reinterpret_cast<device const half*>(x);
        const size_t base = size_t(token) * K + gk;
        if (gk + 8u <= K && (base & 3u) == 0u) {
            device const half4* src = reinterpret_cast<device const half4*>(a_ptr + base);
            dst[0] = src[0];
            dst[1] = src[1];
            return;
        }
    }
    ARegs ar;
    moe_gemm_stage_a(x, K, sorted_pairs, pair_start, pair_count, top_k, k0, x_f16, tid, ar);
    dst[0] = half4(ar.v0);
    dst[1] = half4(ar.v1);
}

inline void moe_h_compute_64(uint sgitg,
                             threadgroup const half* sa,
                             threadgroup const half* sb,
                             thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    #pragma unroll
    for (uint kk = 0u; kk < MOE_GEMM_BK; kk += 8u) {
        simdgroup_half8x8 ma0, ma1, ma2, ma3;
        simdgroup_half8x8 mb0, mb1;
        simdgroup_load(ma0, sa + (sg_m +  0u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(ma1, sa + (sg_m +  8u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(ma2, sa + (sg_m + 16u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(ma3, sa + (sg_m + 24u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(mb0, sb + (sg_n +  0u) * MOE_H_SB_T_STRIDE + kk, MOE_H_SB_T_STRIDE, ulong2(0, 0), true);
        simdgroup_load(mb1, sb + (sg_n +  8u) * MOE_H_SB_T_STRIDE + kk, MOE_H_SB_T_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        simdgroup_multiply_accumulate(acc[2][0], ma2, mb0, acc[2][0]);
        simdgroup_multiply_accumulate(acc[2][1], ma2, mb1, acc[2][1]);
        simdgroup_multiply_accumulate(acc[3][0], ma3, mb0, acc[3][0]);
        simdgroup_multiply_accumulate(acc[3][1], ma3, mb1, acc[3][1]);
    }
}

inline void moe_gate_up_epilogue_64(threadgroup float* scratch,
                                    device float* h_out,
                                    uint d_ff_exp, uint n0,
                                    uint pair_start, uint pair_count,
                                    uint activation,
                                    uint tid, uint sgitg,
                                    thread simdgroup_float8x8 acc_g[4][2],
                                    thread simdgroup_float8x8 acc_u[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    threadgroup float* sg_g = scratch + sgitg * 64u;
    threadgroup float* sg_u = scratch + 8u * 64u + sgitg * 64u;

    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc_g[i][j], sg_g);
            moe_store_acc(acc_u[i][j], sg_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_ff_exp) {
                    h_out[(pair_start + gm) * d_ff_exp + gn] =
                        moe_apply_act(sg_g[e], sg_u[e], activation);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void moe_down_epilogue_64(threadgroup float* scratch,
                                 device float* y_out,
                                 uint d_model, uint n0,
                                 uint pair_start, uint pair_count,
                                 device const uint* sorted_pairs,
                                 device const float* topk_weights,
                                 float escale,
                                 uint tid, uint sgitg,
                                 thread simdgroup_float8x8 acc[4][2]) {
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    // Batch all 8 tiles at once (8 * 8 * 64 = 4,096 <= 4,608 floats),
    // cutting epilogue barriers from 16 to 1.
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc[i][j], scratch + ((i * 2u + j) * 8u + sgitg) * 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            threadgroup const float* sg = scratch + ((i * 2u + j) * 8u + sgitg) * 64u;
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < d_model) {
                    const uint orig = sorted_pairs[pair_start + gm];
                    y_out[size_t(orig) * d_model + gn] =
                        topk_weights[orig] * escale * sg[e];
                }
            }
        }
    }
}

// --- Split 64x64x32 half-MMA gate / up+SwiGLU kernel -------------------------
// Keeps only acc[4][2] (8 matrices = 16 floats/thread, matching down_64h's
// 1.405 TFLOP/s register footprint) instead of acc_g+acc_u (16 matrices).
// Pass mode=0 (w_gate -> h_out), then mode=1 (w_up -> moe_apply_act(h_out, up) -> h_out).
kernel void moe_gate_or_up_64h(device const uint8_t* expert_cache [[buffer(0)]],
                               device const uint8_t* staging_ring [[buffer(1)]],
                               device const MoEExpertSlot* slot_table [[buffer(2)]],
                               device const void* x [[buffer(3)]],
                               device const uint* sorted_pairs [[buffer(4)]],
                               device const MoETileInfo* tile_info [[buffer(5)]],
                               device float* h_out [[buffer(6)]],
                               constant MoEParams& p [[buffer(7)]],
                               constant uint& mode [[buffer(8)]],
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sgitg [[simdgroup_index_in_threadgroup]]) {
    const MoETileInfo tile = tile_info[tgpig.y];
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    const uint w_off = (mode == 0u) ? p.gate_offset_in_slot : p.up_offset_in_slot;
    device const uint8_t* w_ptr = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, w_off);

    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;
    const uint wtype = moe_effective_wtype(p.wtype);
    const bool is_soa = moe_effective_is_soa(p.flags, slot_table[tile.expert_id].pool_id);

    threadgroup float smem_raw[MOE_H64_SMEM_FLOATS];
    threadgroup half* sa0 = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* sa1 = sa0 + MOE_H64_SA_HALFS;
    threadgroup half* sb0 = sa1 + MOE_H64_SA_HALFS;
    threadgroup half* sb1 = sb0 + MOE_H64_SB_HALFS;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    if (nk > 0u) {
        {
            moe_h_stage_a_64_direct(x, K, sorted_pairs, pair_start, pair_count, top_k, 0u, x_f16, tid, sa0);
            moe_h_stage_b_64_direct(wtype, w_ptr, p.d_ff_exp, K, n0, 0u, tid, is_soa, sb0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < nk; ++ki) {
            const bool even = (ki & 1u) == 0u;
            threadgroup half* sa_cur = even ? sa0 : sa1;
            threadgroup half* sa_nxt = even ? sa1 : sa0;
            threadgroup half* sb_cur = even ? sb0 : sb1;
            threadgroup half* sb_nxt = even ? sb1 : sb0;
            const bool more = (ki + 1u) < nk;

            moe_h_compute_64(sgitg, sa_cur, sb_cur, acc);
            if (more) {
                const uint kk_next = (ki + 1u) * MOE_GEMM_BK;
                moe_h_stage_a_64_direct(x, K, sorted_pairs, pair_start, pair_count, top_k, kk_next, x_f16, tid, sa_nxt);
                moe_h_stage_b_64_direct(wtype, w_ptr, p.d_ff_exp, K, n0, kk_next, tid, is_soa, sb_nxt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Batched 8-tile epilogue (1 barrier total, matching down_64h).
    const uint sg_m = (sgitg >> 2) * 32u;
    const uint sg_n = (sgitg & 3u) * 16u;
    const uint lane = tid & 31u;
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            moe_store_acc(acc[i][j], smem_raw + ((i * 2u + j) * 8u + sgitg) * 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            threadgroup const float* sg = smem_raw + ((i * 2u + j) * 8u + sgitg) * 64u;
            for (uint e = lane; e < 64u; e += 32u) {
                const uint gm = sg_m + i * 8u + (e >> 3);
                const uint gn = n0 + sg_n + j * 8u + (e & 7u);
                if (gm < pair_count && gn < p.d_ff_exp) {
                    const size_t idx = size_t(pair_start + gm) * p.d_ff_exp + gn;
                    if (mode == 0u) {
                        h_out[idx] = sg[e];
                    } else {
                        h_out[idx] = moe_apply_act(h_out[idx], sg[e], p.activation);
                    }
                }
            }
        }
    }
}

kernel void moe_gate_up_gemm_64h(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;

    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;
    const uint wtype = moe_effective_wtype(p.wtype);
    const bool is_soa = moe_effective_is_soa(p.flags, slot_table[tile.expert_id].pool_id);

    threadgroup float smem_raw[MOE_H64_SMEM_FLOATS];
    threadgroup half* sa0 = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* sa1 = sa0 + MOE_H64_SA_HALFS;
    threadgroup half* sb0 = sa1 + MOE_H64_SA_HALFS;
    threadgroup half* sb1 = sb0 + MOE_H64_SB_HALFS;

    simdgroup_float8x8 acc_g[4][2];
    simdgroup_float8x8 acc_u[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    if (nk > 0u) {
        {
            moe_h_stage_a_64_direct(x, K, sorted_pairs, pair_start, pair_count, top_k, 0u, x_f16, tid, sa0);
            BRegs br;
            moe_gemm_stage_b(wtype, w_gate, p.d_ff_exp, K, n0, 0u, tid, br, is_soa);
            moe_h_write_b_32(sb0, tid, br);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < nk; ++ki) {
            const uint kk = ki * MOE_GEMM_BK;
            const bool even = (ki & 1u) == 0u;
            threadgroup half* sa_cur = even ? sa0 : sa1;
            threadgroup half* sa_nxt = even ? sa1 : sa0;
            const bool more = (ki + 1u) < nk;

            moe_h_compute_64(sgitg, sa_cur, sb0, acc_g);
            {
                BRegs br;
                moe_gemm_stage_b(wtype, w_up, p.d_ff_exp, K, n0, kk, tid, br, is_soa);
                moe_h_write_b_32(sb1, tid, br);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            moe_h_compute_64(sgitg, sa_cur, sb1, acc_u);
            if (more) {
                const uint kk_next = kk + MOE_GEMM_BK;
                moe_h_stage_a_64_direct(x, K, sorted_pairs, pair_start, pair_count, top_k, kk_next, x_f16, tid, sa_nxt);
                BRegs br;
                moe_gemm_stage_b(wtype, w_gate, p.d_ff_exp, K, n0, kk_next, tid, br, is_soa);
                moe_h_write_b_32(sb0, tid, br);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    moe_gate_up_epilogue_64(smem_raw, h_out, p.d_ff_exp, n0, pair_start, pair_count,
                            p.activation, tid, sgitg, acc_g, acc_u);
}

kernel void moe_down_gemm_64h(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_model) return;

    const bool has_scale = (p.flags & 4u) != 0;
    const float escale = has_scale ? down_scale[tile.expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.down_offset_in_slot);

    const uint K = moe_gemm_k(p, p.d_ff_exp);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    device const float* a_ptr = h_in + size_t(pair_start) * K;
    const uint wtype = moe_effective_wtype(p.down_wtype);
    const bool is_soa = moe_effective_is_soa(p.flags, slot_table[tile.expert_id].pool_id);

    threadgroup float smem_raw[MOE_H64_SMEM_FLOATS];
    threadgroup half* sa0 = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* sa1 = sa0 + MOE_H64_SA_HALFS;
    threadgroup half* sb0 = sa1 + MOE_H64_SA_HALFS;
    threadgroup half* sb1 = sb0 + MOE_H64_SB_HALFS;

    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    if (nk > 0u) {
        {
            ARegs ar;
            BRegs br;
            MOE_STAGE_A_LINEAR(0u, ar);
            moe_h_write_a_64(sa0, tid, ar);
            moe_h_stage_b_64_direct(wtype, w_down, p.d_model, K, n0, 0u, tid, is_soa, sb0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ki = 0u; ki < nk; ++ki) {
            const bool even = (ki & 1u) == 0u;
            threadgroup half* sa_cur = even ? sa0 : sa1;
            threadgroup half* sa_nxt = even ? sa1 : sa0;
            threadgroup half* sb_cur = even ? sb0 : sb1;
            threadgroup half* sb_nxt = even ? sb1 : sb0;
            const bool more = (ki + 1u) < nk;

            moe_h_compute_64(sgitg, sa_cur, sb_cur, acc);
            if (more) {
                const uint kk_next = (ki + 1u) * MOE_GEMM_BK;
                ARegs ar;
                MOE_STAGE_A_LINEAR(kk_next, ar);
                moe_h_write_a_64(sa_nxt, tid, ar);
                moe_h_stage_b_64_direct(wtype, w_down, p.d_model, K, n0, kk_next, tid, is_soa, sb_nxt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    moe_down_epilogue_64(smem_raw, y_out, p.d_model, n0, pair_start, pair_count,
                         sorted_pairs, topk_weights, escale, tid, sgitg, acc);
}

// --- 32x64x32 FP32-MMA fallback for F32 weights (#313) -----------------------
inline void moe_f_write_a_32(threadgroup float* sa, uint tid, const thread ARegs& r) {
    if (tid >= 128u) return;
    threadgroup float4* dst =
        reinterpret_cast<threadgroup float4*>(sa + (tid >> 2) * MOE_H_SA_STRIDE + (tid & 3u) * 8u);
    dst[0] = r.v0;
    dst[1] = r.v1;
}

inline void moe_f_write_b_32(threadgroup float* sb, uint tid, const thread BRegs& r) {
    if (tid >= 256u) return;
    const uint n_local = tid >> 2;
    const uint k_local = (tid & 3u) * 8u;
    sb[(k_local + 0u) * MOE_H_SB_STRIDE + n_local] = r.v0.x;
    sb[(k_local + 1u) * MOE_H_SB_STRIDE + n_local] = r.v0.y;
    sb[(k_local + 2u) * MOE_H_SB_STRIDE + n_local] = r.v0.z;
    sb[(k_local + 3u) * MOE_H_SB_STRIDE + n_local] = r.v0.w;
    sb[(k_local + 4u) * MOE_H_SB_STRIDE + n_local] = r.v1.x;
    sb[(k_local + 5u) * MOE_H_SB_STRIDE + n_local] = r.v1.y;
    sb[(k_local + 6u) * MOE_H_SB_STRIDE + n_local] = r.v1.z;
    sb[(k_local + 7u) * MOE_H_SB_STRIDE + n_local] = r.v1.w;
}

inline void moe_f_compute_32(uint sgitg,
                             threadgroup const float* sa,
                             threadgroup const float* sb,
                             thread simdgroup_float8x8 acc[2][2]) {
    const uint sg_m = (sgitg >> 2) * 16u;
    const uint sg_n = (sgitg & 3u) * 16u;
    for (uint kk = 0u; kk < MOE_GEMM_BK; kk += 8u) {
        simdgroup_float8x8 ma0, ma1;
        simdgroup_float8x8 mb0, mb1;
        simdgroup_load(ma0, sa + (sg_m + 0u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(ma1, sa + (sg_m + 8u) * MOE_H_SA_STRIDE + kk, MOE_H_SA_STRIDE);
        simdgroup_load(mb0, sb + kk * MOE_H_SB_STRIDE + (sg_n + 0u), MOE_H_SB_STRIDE);
        simdgroup_load(mb1, sb + kk * MOE_H_SB_STRIDE + (sg_n + 8u), MOE_H_SB_STRIDE);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
}

#define MOE_F_SMEM_FLOATS (MOE_GEMM_BM * MOE_H_SA_STRIDE + MOE_GEMM_BK * MOE_H_SB_STRIDE)

kernel void moe_gate_up_gemm_32f(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_ff_exp) return;
    const bool x_f16 = (p.flags & 1u) != 0;
    device const uint8_t* w_gate = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.gate_offset_in_slot);
    device const uint8_t* w_up = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.up_offset_in_slot);
    const uint K = moe_gemm_k(p, p.d_model);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    const uint top_k = p.top_k;
    threadgroup float smem[MOE_F_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + MOE_GEMM_BM * MOE_H_SA_STRIDE;
    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    for (uint ki = 0u; ki < nk; ++ki) {
        const uint kk = ki * MOE_GEMM_BK;
        if (tid < 128u) {
            ARegs ar;
            MOE_STAGE_A_GATHER(kk, ar);
            moe_f_write_a_32(sa, tid, ar);
        }
        BRegs br;
        MOE_STAGE_B_GATE(kk);
        moe_f_write_b_32(sb, tid, br);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_f_compute_32(sgitg, sa, sb, acc_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MOE_STAGE_B_UP(kk);
        moe_f_write_b_32(sb, tid, br);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_f_compute_32(sgitg, sa, sb, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    moe_gate_up_epilogue_32(smem, h_out, p.d_ff_exp, n0, pair_start, pair_count,
                            p.activation, tid, sgitg, acc_g, acc_u);
}

kernel void moe_down_gemm_32f(device const uint8_t* expert_cache [[buffer(0)]],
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
    const uint n0 = tgpig.x * MOE_GEMM_BN;
    if (n0 >= p.d_model) return;
    const bool has_scale = (p.flags & 4u) != 0;
    const float escale = has_scale ? down_scale[tile.expert_id] : 1.0f;
    device const uint8_t* w_down = moe_slot_ptr(
        expert_cache, staging_ring, slot_table, tile.expert_id, p.slot_stride_bytes, p.down_offset_in_slot);
    const uint K = moe_gemm_k(p, p.d_ff_exp);
    const uint pair_start = tile.pair_start;
    const uint pair_count = tile.pair_count;
    device const float* a_ptr = h_in + size_t(pair_start) * K;
    threadgroup float smem[MOE_F_SMEM_FLOATS];
    threadgroup float* sa = smem;
    threadgroup float* sb = smem + MOE_GEMM_BM * MOE_H_SA_STRIDE;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint nk = (K + MOE_GEMM_BK - 1u) / MOE_GEMM_BK;
    for (uint ki = 0u; ki < nk; ++ki) {
        const uint kk = ki * MOE_GEMM_BK;
        if (tid < 128u) {
            ARegs ar;
            MOE_STAGE_A_LINEAR(kk, ar);
            moe_f_write_a_32(sa, tid, ar);
        }
        BRegs br;
        MOE_STAGE_B_DOWN(kk);
        moe_f_write_b_32(sb, tid, br);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_f_compute_32(sgitg, sa, sb, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    moe_down_epilogue_32(smem, y_out, p.d_model, n0, pair_start, pair_count,
                         sorted_pairs, topk_weights, escale, tid, sgitg, acc);
}

// Prefill Stage 3: Deterministic FP32 top-k weighted reduction per token.
// Grid: (ceil_div(d_model, 256), num_tokens, 1), Threadgroup: (256, 1, 1).
kernel void moe_reduce_tokens(device const float* y_in [[buffer(0)]],
                              device void* out [[buffer(1)]],
                              constant MoEParams& p [[buffer(2)]],
                              device const uint* topk_ids [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= p.d_model || tok >= p.num_tokens) return;

    const bool out_f16 = (p.flags & 2u) != 0;
    float sum = 0.0f;
    for (uint k_idx = 0u; k_idx < p.top_k; ++k_idx) {
        const uint pair_idx = tok * p.top_k + k_idx;
        if (topk_ids[pair_idx] >= p.num_experts) continue;
        sum += y_in[size_t(pair_idx) * p.d_model + col];
    }
    store_act_f32(out, size_t(tok) * p.d_model + col, sum, out_f16);
}
