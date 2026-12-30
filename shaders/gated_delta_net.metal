#include <metal_stdlib>
using namespace metal;

#define GDN_CHUNK_SIZE 64u

struct gdn_Params {
    uint n_k_heads;
    uint n_v_heads;
    uint d_head;
    uint conv_kernel;
    uint n_tokens;
    uint qkv_dim;
    uint inner_size;
    float norm_eps;
    float l2_eps;
    float q_scale;
    uint ssm_a_is_log;
    uint n_chunks;
    uint gate_activation;
    uint kv_head_repeat_interleave;
};

inline float gdn_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Output-gate activation: 0 = SiLU (Qwen3.5), 1 = sigmoid (Qwen4 reference).
inline float gdn_gate_act(float x, uint mode) {
    return (mode == 1u) ? (1.0f / (1.0f + exp(-x))) : gdn_silu(x);
}

// Map a value head to the key head it reads. When the V heads repeat each K
// head contiguously (Qwen3-Next) they interleave; otherwise they wrap.
inline uint gdn_k_head(constant gdn_Params& p, uint vh) {
    return p.kv_head_repeat_interleave ? (vh / (p.n_v_heads / p.n_k_heads))
                                      : (vh % p.n_k_heads);
}

// Only the value heads that own a key head write the normalized Q/K back.
inline bool gdn_write_qk_norm(constant gdn_Params& p, uint vh) {
    return p.kv_head_repeat_interleave ? (vh % (p.n_v_heads / p.n_k_heads) == 0)
                                      : (vh < p.n_k_heads);
}

kernel void gdn_conv1d_silu(
    device const half* qkv_in [[buffer(0)]],
    device const float* conv_weight [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_out [[buffer(3)]],
    constant gdn_Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
#pragma clang fp contract(off)
    const uint c = tid;
    if (c >= p.qkv_dim) {
        return;
    }

    const uint K = p.conv_kernel;
    const uint hist = (K > 0) ? (K - 1) : 0;

    float hist_buf[8];
    float w_buf[8];
    for (uint h = 0; h < hist; ++h) {
        hist_buf[h] = conv_state[ulong(h) * p.qkv_dim + c];
    }
    for (uint k = 0; k < K; ++k) {
        w_buf[k] = conv_weight[ulong(c) * K + k];
    }

    for (uint t = 0; t < p.n_tokens; ++t) {
        const float cur = float(qkv_in[ulong(t) * p.qkv_dim + c]);
        float acc = cur * w_buf[hist];
        for (uint h = 0; h < hist; ++h) {
            acc += hist_buf[h] * w_buf[h];
        }
        conv_out[ulong(t) * p.qkv_dim + c] = gdn_silu(acc);

        if (hist > 0) {
            for (uint h = 0; h + 1 < hist; ++h) {
                hist_buf[h] = hist_buf[h + 1];
            }
            hist_buf[hist - 1] = cur;
        }
    }

    for (uint h = 0; h < hist; ++h) {
        conv_state[ulong(h) * p.qkv_dim + c] = hist_buf[h];
    }
}

kernel void gdn_chunk_scan(
    device const float* conv_out [[buffer(0)]],
    device const half* alpha_in [[buffer(1)]],
    device const half* beta_in [[buffer(2)]],
    device const half* gate_in [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device const float* ssm_dt_bias [[buffer(5)]],
    device const float* ssm_norm_weight [[buffer(6)]],
    device float* ssm_state [[buffer(7)]],
    device half* out [[buffer(8)]],
    constant gdn_Params& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint vh = tgid.x;
    const uint kh = gdn_k_head(p, vh);

    const uint j = tid >> 2;
    const uint q_idx = tid & 3;
    const uint quarter_d = p.d_head >> 2;
    const uint i_start = q_idx * quarter_d;

    float s_reg[32];
    const ulong ssm_base = ulong(vh) * p.d_head * p.d_head;
    if (j < p.d_head) {
        for (uint ii = 0; ii < quarter_d; ++ii) {
            s_reg[ii] = ssm_state[ssm_base + ulong(i_start + ii) * p.d_head + j];
        }
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[128];
    threadgroup float tg_o[128];
    threadgroup float tg_reduce[8];

    const ulong k_offset = ulong(p.n_k_heads) * p.d_head;
    const ulong v_offset = 2 * k_offset;
    const float a_exp = (p.ssm_a_is_log != 0) ? -exp(ssm_a[vh]) : ssm_a[vh];
    const float dt_bias = ssm_dt_bias[vh];

    for (uint t = 0; t < p.n_tokens; ++t) {
        const ulong t_qkv_base = ulong(t) * p.qkv_dim;

        // 1. L2-norm Q and K (using first 128 threads = 4 SIMD-groups)
        float q_raw = 0.0f;
        float k_raw = 0.0f;
        if (tid < p.d_head) {
            q_raw = conv_out[t_qkv_base + ulong(kh) * p.d_head + tid];
            k_raw = conv_out[t_qkv_base + k_offset + ulong(kh) * p.d_head + tid];
        }
        const float q_sg = simd_sum(q_raw * q_raw);
        const float k_sg = simd_sum(k_raw * k_raw);
        if (lane == 0 && sg < 4) {
            tg_reduce[sg] = q_sg;
            tg_reduce[4 + sg] = k_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.d_head) {
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (uint s = 0; s < 4; ++s) {
                q_ss += tg_reduce[s];
                k_ss += tg_reduce[4 + s];
            }
            tg_q[tid] = q_raw * (p.q_scale * rsqrt(q_ss + p.l2_eps));
            tg_k[tid] = k_raw * rsqrt(k_ss + p.l2_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Delta rule recurrence in strict FP32 registers
        const float a_val = float(alpha_in[ulong(t) * p.n_v_heads + vh]);
        const float b_val = float(beta_in[ulong(t) * p.n_v_heads + vh]);
        const float exp_g = exp(a_exp * gdn_softplus(a_val + dt_bias));
        const float beta = 1.0f / (1.0f + exp(-b_val));

        float sk_part = 0.0f;
        if (j < p.d_head) {
            for (uint ii = 0; ii < quarter_d; ++ii) {
                s_reg[ii] *= exp_g;
                sk_part += s_reg[ii] * tg_k[i_start + ii];
            }
        }
        float sk = sk_part + simd_shuffle_xor(sk_part, 1);
        sk += simd_shuffle_xor(sk, 2);
        const float v_j =
            (j < p.d_head) ? conv_out[t_qkv_base + v_offset + ulong(vh) * p.d_head + j] : 0.0f;
        const float delta = beta * (v_j - sk);

        float o_part = 0.0f;
        if (j < p.d_head) {
            for (uint ii = 0; ii < quarter_d; ++ii) {
                const float s_new = s_reg[ii] + tg_k[i_start + ii] * delta;
                s_reg[ii] = s_new;
                o_part += s_new * tg_q[i_start + ii];
            }
        }
        float o_j = o_part + simd_shuffle_xor(o_part, 1);
        o_j += simd_shuffle_xor(o_j, 2);
        if (q_idx == 0 && j < p.d_head) {
            tg_o[j] = o_j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. RMSNorm + SiLU(gate)
        const float o_val = (tid < p.d_head) ? tg_o[tid] : 0.0f;
        const float o_sg = simd_sum(o_val * o_val);
        if (lane == 0 && sg < 4) {
            tg_reduce[sg] = o_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.d_head) {
            float o_ss = 0.0f;
            for (uint s = 0; s < 4; ++s) {
                o_ss += tg_reduce[s];
            }
            const float rms_inv = rsqrt(o_ss / float(p.d_head) + p.norm_eps);
            const ulong out_idx = (ulong(t) * p.n_v_heads + vh) * p.d_head + tid;
            const float g_val = float(gate_in[out_idx]);
            out[out_idx] = half((o_val * rms_inv * ssm_norm_weight[tid]) * gdn_gate_act(g_val, p.gate_activation));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j < p.d_head) {
        for (uint ii = 0; ii < quarter_d; ++ii) {
            ssm_state[ssm_base + ulong(i_start + ii) * p.d_head + j] = s_reg[ii];
        }
    }
}

// Transposed, coalesced, zero-barrier GatedDeltaNet decode (M = 1..4).
//
// Recurrent state is stored transposed as S^T[vh, j, i] so each simdgroup
// (32 threads) owns one contiguous value row j of length d_head:
//   - d_head == 128: single coalesced float4 load/store per thread (ls[4], 512 B/SG).
//   - d_head in {32, 64, 96}: coalesced strided-32 load/store per thread (ls[4]).
// Zero threadgroup memory and zero threadgroup barriers.
// For M = 2..4 speculative verify, ls stays in registers across all tokens and
// S^T is read once and written back once (fused state writeback).
//
// Dispatched as (n_v_heads, d_head / SG_PER_TG, 1) TGs x (32 * SG_PER_TG, 1, 1) threads.
// Writes unnormalized outputs to o_out[t, vh, j]; followed by gdn_rmsnorm_gate.
kernel void gdn_decode_coalesced(
    device const float* conv_out [[buffer(0)]],
    device const half* alpha_in [[buffer(1)]],
    device const half* beta_in [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* ssm_dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* o_out [[buffer(6)]],
    constant gdn_Params& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]])
{
#pragma clang fp contract(off)
    const uint vh = tgid.x;
    const uint j = tgid.y * sgs_per_tg + sg;
    if (j >= p.d_head) {
        return;
    }

    const uint kh = gdn_k_head(p, vh);
    const ulong k_offset = ulong(p.n_k_heads) * p.d_head;
    const ulong v_offset = 2 * k_offset;
    const ulong ssm_row_off = (ulong(vh) * p.d_head + j) * p.d_head;
    const float a_exp = (p.ssm_a_is_log != 0) ? -exp(ssm_a[vh]) : ssm_a[vh];
    const float dt_bias = ssm_dt_bias[vh];

    if (p.d_head == 128u) {
        device float4* s_row = reinterpret_cast<device float4*>(ssm_state + ssm_row_off);
        float4 ls = s_row[lane];

        for (uint t = 0; t < p.n_tokens; ++t) {
            const ulong t_qkv_base = ulong(t) * p.qkv_dim;
            const float4 q_raw = reinterpret_cast<device const float4*>(
                conv_out + t_qkv_base + ulong(kh) * 128u)[lane];
            const float4 k_raw = reinterpret_cast<device const float4*>(
                conv_out + t_qkv_base + k_offset + ulong(kh) * 128u)[lane];

            const float q_ss = simd_sum(dot(q_raw, q_raw));
            const float k_ss = simd_sum(dot(k_raw, k_raw));
            const float4 q_n = q_raw * (p.q_scale * rsqrt(q_ss + p.l2_eps));
            const float4 k_n = k_raw * rsqrt(k_ss + p.l2_eps);

            const float a_val = float(alpha_in[ulong(t) * p.n_v_heads + vh]);
            const float b_val = float(beta_in[ulong(t) * p.n_v_heads + vh]);
            const float exp_g = exp(a_exp * gdn_softplus(a_val + dt_bias));
            const float beta = 1.0f / (1.0f + exp(-b_val));

            ls *= exp_g;
            const float sk = simd_sum(dot(ls, k_n));
            const float v_j = conv_out[t_qkv_base + v_offset + ulong(vh) * 128u + j];
            const float delta = beta * (v_j - sk);
            ls += k_n * delta;

            const float o_j = simd_sum(dot(ls, q_n));
            if (lane == 0u) {
                o_out[(ulong(t) * p.n_v_heads + vh) * 128u + j] = o_j;
            }
        }

        // Fused state writeback (single coalesced float4 store per thread).
        s_row[lane] = ls;
    } else {
        const uint n_elems = p.d_head >> 5; // 1, 2, or 3
        float ls[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint e = 0; e < n_elems; ++e) {
            ls[e] = ssm_state[ssm_row_off + lane + e * 32u];
        }

        for (uint t = 0; t < p.n_tokens; ++t) {
            const ulong t_qkv_base = ulong(t) * p.qkv_dim;
            float q_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float k_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                const uint dd = lane + e * 32u;
                q_raw[e] = conv_out[t_qkv_base + ulong(kh) * p.d_head + dd];
                k_raw[e] = conv_out[t_qkv_base + k_offset + ulong(kh) * p.d_head + dd];
                q_ss += q_raw[e] * q_raw[e];
                k_ss += k_raw[e] * k_raw[e];
            }
            const float q_inv = p.q_scale * rsqrt(simd_sum(q_ss) + p.l2_eps);
            const float k_inv = rsqrt(simd_sum(k_ss) + p.l2_eps);

            const float a_val = float(alpha_in[ulong(t) * p.n_v_heads + vh]);
            const float b_val = float(beta_in[ulong(t) * p.n_v_heads + vh]);
            const float exp_g = exp(a_exp * gdn_softplus(a_val + dt_bias));
            const float beta = 1.0f / (1.0f + exp(-b_val));

            float sk = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                ls[e] *= exp_g;
                sk += ls[e] * (k_raw[e] * k_inv);
            }
            sk = simd_sum(sk);
            const float v_j = conv_out[t_qkv_base + v_offset + ulong(vh) * p.d_head + j];
            const float delta = beta * (v_j - sk);

            float o_j = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                ls[e] += (k_raw[e] * k_inv) * delta;
                o_j += ls[e] * (q_raw[e] * q_inv);
            }
            o_j = simd_sum(o_j);
            if (lane == 0u) {
                o_out[(ulong(t) * p.n_v_heads + vh) * p.d_head + j] = o_j;
            }
        }

        for (uint e = 0; e < n_elems; ++e) {
            ssm_state[ssm_row_off + lane + e * 32u] = ls[e];
        }
    }
}

// ReplaySSM-style verify kernel: identical recurrence to gdn_decode_coalesced,
// additionally recording per-token (k_n, delta, exp_g) into compact undo logs
// so rejected draft tokens can unwind S_M -> S_a without storing a 60-72 MiB
// full FP32 ssm_state snapshot. Kept as a separate kernel so normal decode
// (gdn_decode_coalesced) has zero extra branches, bindings, or register cost.
kernel void gdn_decode_coalesced_record(
    device const float* conv_out [[buffer(0)]],
    device const half* alpha_in [[buffer(1)]],
    device const half* beta_in [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* ssm_dt_bias [[buffer(4)]],
    device float* ssm_state [[buffer(5)]],
    device float* o_out [[buffer(6)]],
    constant gdn_Params& p [[buffer(7)]],
    device float* k_log [[buffer(8)]],
    device float* delta_log [[buffer(9)]],
    device float* g_log [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]])
{
#pragma clang fp contract(off)
    const uint vh = tgid.x;
    const uint j = tgid.y * sgs_per_tg + sg;
    if (j >= p.d_head) {
        return;
    }

    const uint kh = gdn_k_head(p, vh);
    const bool write_k = gdn_write_qk_norm(p, vh) && (j == 0u);
    const ulong k_offset = ulong(p.n_k_heads) * p.d_head;
    const ulong v_offset = 2 * k_offset;
    const ulong ssm_row_off = (ulong(vh) * p.d_head + j) * p.d_head;
    const float a_exp = (p.ssm_a_is_log != 0) ? -exp(ssm_a[vh]) : ssm_a[vh];
    const float dt_bias = ssm_dt_bias[vh];

    if (p.d_head == 128u) {
        device float4* s_row = reinterpret_cast<device float4*>(ssm_state + ssm_row_off);
        float4 ls = s_row[lane];

        for (uint t = 0; t < p.n_tokens; ++t) {
            const ulong t_qkv_base = ulong(t) * p.qkv_dim;
            const float4 q_raw = reinterpret_cast<device const float4*>(
                conv_out + t_qkv_base + ulong(kh) * 128u)[lane];
            const float4 k_raw = reinterpret_cast<device const float4*>(
                conv_out + t_qkv_base + k_offset + ulong(kh) * 128u)[lane];

            const float q_ss = simd_sum(dot(q_raw, q_raw));
            const float k_ss = simd_sum(dot(k_raw, k_raw));
            const float4 q_n = q_raw * (p.q_scale * rsqrt(q_ss + p.l2_eps));
            const float4 k_n = k_raw * rsqrt(k_ss + p.l2_eps);

            if (write_k) {
                reinterpret_cast<device float4*>(
                    k_log + (ulong(t) * p.n_k_heads + kh) * 128u)[lane] = k_n;
            }

            const float a_val = float(alpha_in[ulong(t) * p.n_v_heads + vh]);
            const float b_val = float(beta_in[ulong(t) * p.n_v_heads + vh]);
            const float exp_g = exp(a_exp * gdn_softplus(a_val + dt_bias));
            const float beta = 1.0f / (1.0f + exp(-b_val));

            ls *= exp_g;
            const float sk = simd_sum(dot(ls, k_n));
            const float v_j = conv_out[t_qkv_base + v_offset + ulong(vh) * 128u + j];
            const float delta = beta * (v_j - sk);
            ls += k_n * delta;

            const float o_j = simd_sum(dot(ls, q_n));
            if (lane == 0u) {
                o_out[(ulong(t) * p.n_v_heads + vh) * 128u + j] = o_j;
                delta_log[(ulong(t) * p.n_v_heads + vh) * 128u + j] = delta;
                if (j == 0u) {
                    g_log[ulong(t) * p.n_v_heads + vh] = exp_g;
                }
            }
        }

        s_row[lane] = ls;
    } else {
        const uint n_elems = p.d_head >> 5;
        float ls[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint e = 0; e < n_elems; ++e) {
            ls[e] = ssm_state[ssm_row_off + lane + e * 32u];
        }

        for (uint t = 0; t < p.n_tokens; ++t) {
            const ulong t_qkv_base = ulong(t) * p.qkv_dim;
            float q_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float k_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q_ss = 0.0f;
            float k_ss = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                const uint dd = lane + e * 32u;
                q_raw[e] = conv_out[t_qkv_base + ulong(kh) * p.d_head + dd];
                k_raw[e] = conv_out[t_qkv_base + k_offset + ulong(kh) * p.d_head + dd];
                q_ss += q_raw[e] * q_raw[e];
                k_ss += k_raw[e] * k_raw[e];
            }
            const float q_inv = p.q_scale * rsqrt(simd_sum(q_ss) + p.l2_eps);
            const float k_inv = rsqrt(simd_sum(k_ss) + p.l2_eps);

            if (write_k) {
                const ulong k_base = (ulong(t) * p.n_k_heads + kh) * p.d_head;
                for (uint e = 0; e < n_elems; ++e) {
                    k_log[k_base + lane + e * 32u] = k_raw[e] * k_inv;
                }
            }

            const float a_val = float(alpha_in[ulong(t) * p.n_v_heads + vh]);
            const float b_val = float(beta_in[ulong(t) * p.n_v_heads + vh]);
            const float exp_g = exp(a_exp * gdn_softplus(a_val + dt_bias));
            const float beta = 1.0f / (1.0f + exp(-b_val));

            float sk = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                ls[e] *= exp_g;
                sk += ls[e] * (k_raw[e] * k_inv);
            }
            sk = simd_sum(sk);
            const float v_j = conv_out[t_qkv_base + v_offset + ulong(vh) * p.d_head + j];
            const float delta = beta * (v_j - sk);

            float o_j = 0.0f;
            for (uint e = 0; e < n_elems; ++e) {
                ls[e] += (k_raw[e] * k_inv) * delta;
                o_j += ls[e] * (q_raw[e] * q_inv);
            }
            o_j = simd_sum(o_j);
            if (lane == 0u) {
                o_out[(ulong(t) * p.n_v_heads + vh) * p.d_head + j] = o_j;
                delta_log[(ulong(t) * p.n_v_heads + vh) * p.d_head + j] = delta;
                if (j == 0u) {
                    g_log[ulong(t) * p.n_v_heads + vh] = exp_g;
                }
            }
        }

        for (uint e = 0; e < n_elems; ++e) {
            ssm_state[ssm_row_off + lane + e * 32u] = ls[e];
        }
    }
}

// ReplaySSM-style inverse-step rollback: unwinds S_M -> S_a in a single
// coalesced pass over transposed ssm_state S^T[vh, j, i] using the logged
// (k_n, delta, exp_g) entries for t = n_verify - 1 down to accepted.
kernel void gdn_rollback_inverse(
    device const float* k_log [[buffer(0)]],
    device const float* delta_log [[buffer(1)]],
    device const float* g_log [[buffer(2)]],
    device float* ssm_state [[buffer(3)]],
    constant gdn_Params& p [[buffer(4)]],
    constant uint& accepted [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]])
{
    if (accepted >= p.n_tokens) {
        return;
    }
    const uint vh = tgid.x;
    const uint j = tgid.y * sgs_per_tg + sg;
    if (j >= p.d_head) {
        return;
    }

    const uint kh = gdn_k_head(p, vh);
    const ulong ssm_row_off = (ulong(vh) * p.d_head + j) * p.d_head;
    // Fast-forgetting GDN heads (small exp_g) make (S - k*delta)/exp_g
    // ill-conditioned in FP32: rounding residue is amplified by 1/exp_g per
    // unwound step, overflowing to Inf -> NaN router logits -> 0xFFFFFFFFu
    // expert_id on the next chunk_n=1 decode step (#305/#316).
    const float kMinStableExpG = 1e-2f;
    // Cap cumulative inverse amplification across all unwound steps (1/cum_exp_g <= 100x)
    // so multi-step rollbacks (M = 6..8) cannot blow up finite FP32 rounding residue (#324).
    const float kMinStableCumExpG = 1e-4f;

    if (p.d_head == 128u) {
        device float4* s_row = reinterpret_cast<device float4*>(ssm_state + ssm_row_off);
        float4 ls = s_row[lane];
        float cum_exp_g = 1.0f;

        for (int t = int(p.n_tokens) - 1; t >= int(accepted); --t) {
            const float4 k_n = reinterpret_cast<device const float4*>(
                k_log + (ulong(t) * p.n_k_heads + kh) * 128u)[lane];
            const float delta = delta_log[(ulong(t) * p.n_v_heads + vh) * 128u + j];
            const float exp_g = g_log[ulong(t) * p.n_v_heads + vh];
            cum_exp_g *= exp_g;
            if (exp_g >= kMinStableExpG && cum_exp_g >= kMinStableCumExpG) {
                ls = (ls - k_n * delta) / exp_g;
                ls = select(float4(0.0f), ls, isfinite(ls));
            } else {
                ls = float4(0.0f);
            }
        }

        s_row[lane] = ls;
    } else {
        const uint n_elems = p.d_head >> 5;
        float ls[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint e = 0; e < n_elems; ++e) {
            ls[e] = ssm_state[ssm_row_off + lane + e * 32u];
        }

        float cum_exp_g = 1.0f;
        for (int t = int(p.n_tokens) - 1; t >= int(accepted); --t) {
            const ulong k_base = (ulong(t) * p.n_k_heads + kh) * p.d_head;
            const float delta = delta_log[(ulong(t) * p.n_v_heads + vh) * p.d_head + j];
            const float exp_g = g_log[ulong(t) * p.n_v_heads + vh];
            cum_exp_g *= exp_g;
            if (exp_g >= kMinStableExpG && cum_exp_g >= kMinStableCumExpG) {
                for (uint e = 0; e < n_elems; ++e) {
                    const float k_val = k_log[k_base + lane + e * 32u];
                    const float val = (ls[e] - k_val * delta) / exp_g;
                    ls[e] = isfinite(val) ? val : 0.0f;
                }
            } else {
                for (uint e = 0; e < n_elems; ++e) {
                    ls[e] = 0.0f;
                }
            }
        }

        for (uint e = 0; e < n_elems; ++e) {
            ssm_state[ssm_row_off + lane + e * 32u] = ls[e];
        }
    }
}

// Copies `count` half-precision elements from `src` to `dst` inside the active
// compute encoder (used to capture ReplaySSM qkv extra rows without breaking
// joined command buffers).
kernel void gdn_copy_qkv_extra(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = src[tid];
    }
}

// ============================================================================
// Chunkwise parallel WY GatedDeltaNet prefill kernels (CHUNK_SIZE = 64)
// ============================================================================

// Pass 2 (prefill): 100% parallel across (n_chunks, n_v_heads).
// Computes per-chunk L2-normalized Q/K, gamma, L = tril(diag(beta) * exp(dg) * KK^T, -1),
// T = (I + L)^{-1}, A = tril(exp(dg) * QK^T), U = T * (diag(beta) * V),
// W = T * (diag(beta * exp(gamma)) * K).
kernel void gdn_chunk_prep(
    device const float* conv_out [[buffer(0)]],
    device const half* alpha_in [[buffer(1)]],
    device const half* beta_in [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* ssm_dt_bias [[buffer(4)]],
    device float* q_norm_out [[buffer(5)]],
    device float* k_norm_out [[buffer(6)]],
    device float* u_out [[buffer(7)]],
    device float* w_out [[buffer(8)]],
    device float* a_out [[buffer(9)]],
    device float* gamma_out [[buffer(10)]],
    device float* gamma_total_out [[buffer(11)]],
    constant gdn_Params& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint chunk_idx = tgid.x;
    const uint vh = tgid.y;
    const uint kh = gdn_k_head(p, vh);
    const uint c0 = chunk_idx * GDN_CHUNK_SIZE;
    const uint c_len = min(GDN_CHUNK_SIZE, p.n_tokens - c0);

    threadgroup float tg_L[64 * 64]; // 16 KiB
    threadgroup float tg_B[64 * 32]; // 8 KiB
    threadgroup float tg_gamma[64];
    threadgroup float tg_beta[64];
    threadgroup float tg_q_inv[64];
    threadgroup float tg_k_inv[64];

    const float a_exp = (p.ssm_a_is_log != 0) ? -exp(ssm_a[vh]) : ssm_a[vh];
    const float dt_bias = ssm_dt_bias[vh];

    // 1. Compute g_t and beta_t, then inclusive prefix sum gamma_t (parallel via simd_prefix_inclusive_sum).
    if (tid < 64u) {
        float g_val = 0.0f;
        float b_val_sig = 0.0f;
        if (tid < c_len) {
            const float a_val = float(alpha_in[ulong(c0 + tid) * p.n_v_heads + vh]);
            const float b_val = float(beta_in[ulong(c0 + tid) * p.n_v_heads + vh]);
            g_val = a_exp * gdn_softplus(a_val + dt_bias);
            b_val_sig = 1.0f / (1.0f + exp(-b_val));
        }
        tg_beta[tid] = b_val_sig;
        const float g_pref = simd_prefix_inclusive_sum(g_val);
        tg_gamma[tid] = g_pref;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float g_carry = (tid >= 32u) ? tg_gamma[31u] : 0.0f;
        const float g_tot_t = tg_gamma[tid] + g_carry;
        tg_gamma[tid] = g_tot_t;
        if (tid < c_len) {
            gamma_out[ulong(c0 + tid) * p.n_v_heads + vh] = g_tot_t;
        }
        if (tid == c_len - 1u) {
            gamma_total_out[ulong(chunk_idx) * p.n_v_heads + vh] = g_tot_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute L2 inverse norms for Q and K (4 simdgroups x 16 tokens = 64 tokens).
    const ulong k_offset = ulong(p.n_k_heads) * p.d_head;
    const ulong v_offset = 2 * k_offset;
    const uint n_elems = p.d_head >> 5; // d_head / 32 (<= 4)

    for (uint t_local = sg; t_local < 64u; t_local += 4u) {
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        if (t_local < c_len) {
            const ulong t_base = ulong(c0 + t_local) * p.qkv_dim;
            for (uint e = 0; e < n_elems; ++e) {
                const uint dd = lane + e * 32u;
                const float qr = conv_out[t_base + ulong(kh) * p.d_head + dd];
                const float kr = conv_out[t_base + k_offset + ulong(kh) * p.d_head + dd];
                q_ss += qr * qr;
                k_ss += kr * kr;
            }
        }
        q_ss = simd_sum(q_ss);
        k_ss = simd_sum(k_ss);
        if (lane == 0u) {
            tg_q_inv[t_local] = (t_local < c_len) ? (p.q_scale * rsqrt(q_ss + p.l2_eps)) : 0.0f;
            tg_k_inv[t_local] = (t_local < c_len) ? rsqrt(k_ss + p.l2_eps) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Accumulate KK^T and QK^T in 64x64 using simdgroup_float8x8 (each sg owns a 32x32 quadrant).
    simdgroup_float8x8 acc_kk[4][4];
    simdgroup_float8x8 acc_qk[4][4];
    for (uint r = 0; r < 4u; ++r) {
        for (uint c = 0; c < 4u; ++c) {
            acc_kk[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_qk[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_row = (sg >> 1) * 32u;
    const uint sg_col = (sg & 1u) * 32u;
    const bool write_qk_norm = gdn_write_qk_norm(p, vh);

    for (uint d0 = 0; d0 < p.d_head; d0 += 32u) {
        // Load 64 x 32 tiles of K_norm and Q_norm (128 threads x 16 elems = 2048).
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint t_local = idx >> 5;
            const uint dd = idx & 31u;
            float kval = 0.0f;
            float qval = 0.0f;
            if (t_local < c_len) {
                const ulong t_base = ulong(c0 + t_local) * p.qkv_dim;
                qval = conv_out[t_base + ulong(kh) * p.d_head + d0 + dd] * tg_q_inv[t_local];
                kval = conv_out[t_base + k_offset + ulong(kh) * p.d_head + d0 + dd] * tg_k_inv[t_local];
                if (write_qk_norm) {
                    const ulong qk_idx = (ulong(c0 + t_local) * p.n_k_heads + kh) * p.d_head + d0 + dd;
                    q_norm_out[qk_idx] = qval;
                    k_norm_out[qk_idx] = kval;
                }
            }
            tg_L[idx] = kval;                    // K_tile [64, 32]
            tg_B[idx] = qval;                    // Q_tile [64, 32]
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 mk[4], mq[4], mkt[4];
            for (uint r = 0; r < 4u; ++r) {
                simdgroup_load(mk[r], tg_L + (sg_row + r * 8u) * 32u + kk, 32);
                simdgroup_load(mq[r], tg_B + (sg_row + r * 8u) * 32u + kk, 32);
            }
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_load(mkt[c], tg_L + (sg_col + c * 8u) * 32u + kk, 32, ulong2(0, 0), true);
            }
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 4u; ++c) {
                    simdgroup_multiply_accumulate(acc_kk[r][c], mk[r], mkt[c], acc_kk[r][c]);
                    simdgroup_multiply_accumulate(acc_qk[r][c], mq[r], mkt[c], acc_qk[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write causal A = tril(exp(gamma_i - gamma_j) * QK^T) to a_out.
    for (uint r = 0; r < 4u; ++r) {
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(acc_qk[r][c], tg_L + (sg_row + r * 8u) * 64u + (sg_col + c * 8u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong a_base = (ulong(chunk_idx) * p.n_v_heads + vh) * 4096u;
    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint i = idx >> 6;
        const uint j = idx & 63u;
        float val = 0.0f;
        if (i >= j && i < c_len) {
            val = exp(tg_gamma[i] - tg_gamma[j]) * tg_L[idx];
        }
        a_out[a_base + idx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Form (I + L) in tg_L and invert in-place to T = (I + L)^{-1}.
    for (uint r = 0; r < 4u; ++r) {
        for (uint c = 0; c < 4u; ++c) {
            simdgroup_store(acc_kk[r][c], tg_L + (sg_row + r * 8u) * 64u + (sg_col + c * 8u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 4096u; idx += 128u) {
        const uint i = idx >> 6;
        const uint j = idx & 63u;
        if (i > j && i < c_len) {
            tg_L[idx] = tg_beta[i] * exp(tg_gamma[i] - tg_gamma[j]) * tg_L[idx];
        } else if (i == j) {
            tg_L[idx] = 1.0f;
        } else {
            tg_L[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Block-recursive lower-triangular inversion: T = (I + L)^{-1}.
    // Exact FP32 algebra, reuses tg_B, 7 threadgroup barriers instead of 126.
    // Stage 0: invert all eight 8x8 diagonal blocks in parallel (1 thread per (block, col)).
    {
        float col_v[8];
        if (tid < 64u) {
            const uint b = tid >> 3;
            const uint j = tid & 7u;
            const uint base = (b * 8u) * 64u + b * 8u;
            for (uint i = 0; i < 8u; ++i) {
                col_v[i] = (i == j) ? 1.0f : 0.0f;
            }
            for (uint i = j + 1u; i < 8u; ++i) {
                float sum = 0.0f;
                for (uint k = j; k < i; ++k) {
                    sum += tg_L[base + i * 64u + k] * col_v[k];
                }
                col_v[i] = -sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint b = tid >> 3;
            const uint j = tid & 7u;
            const uint base = (b * 8u) * 64u + b * 8u;
            for (uint i = j + 1u; i < 8u; ++i) {
                tg_L[base + i * 64u + j] = col_v[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 1: merge 8x8 -> 16x16 (each simdgroup owns one 16x16 diagonal pair).
    {
        const uint base = (sg * 16u) * 64u + sg * 16u;
        simdgroup_float8x8 mA, mB, mC, mT, mX;
        simdgroup_load(mA, tg_L + base, 64);
        simdgroup_load(mB, tg_L + base + 8u * 64u + 8u, 64);
        simdgroup_load(mC, tg_L + base + 8u * 64u, 64);
        mT = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(mT, mC, mA, mT);
        mT.thread_elements()[0] = -mT.thread_elements()[0];
        mT.thread_elements()[1] = -mT.thread_elements()[1];
        mX = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(mX, mB, mT, mX);
        simdgroup_store(mX, tg_L + base + 8u * 64u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 2: merge 16x16 -> 32x32 (2 pairs x 2 col-blocks = 4 simdgroups).
    {
        const uint p_idx = sg >> 1;
        const uint c_blk = sg & 1u;
        const uint base = (p_idx * 32u) * 64u + p_idx * 32u;
        const uint tmp_base = p_idx * 256u;
        for (uint r = 0; r < 2u; ++r) {
            simdgroup_float8x8 mT = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0; k < 2u; ++k) {
                simdgroup_float8x8 mC, mA;
                simdgroup_load(mC, tg_L + base + (16u + r * 8u) * 64u + k * 8u, 64);
                simdgroup_load(mA, tg_L + base + (k * 8u) * 64u + c_blk * 8u, 64);
                simdgroup_multiply_accumulate(mT, mC, mA, mT);
            }
            mT.thread_elements()[0] = -mT.thread_elements()[0];
            mT.thread_elements()[1] = -mT.thread_elements()[1];
            simdgroup_store(mT, tg_B + tmp_base + (r * 8u) * 16u + c_blk * 8u, 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 2u; ++r) {
            simdgroup_float8x8 mX = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0; k < 2u; ++k) {
                simdgroup_float8x8 mB, mT;
                simdgroup_load(mB, tg_L + base + (16u + r * 8u) * 64u + (16u + k * 8u), 64);
                simdgroup_load(mT, tg_B + tmp_base + (k * 8u) * 16u + c_blk * 8u, 16);
                simdgroup_multiply_accumulate(mX, mB, mT, mX);
            }
            simdgroup_store(mX, tg_L + base + (16u + r * 8u) * 64u + c_blk * 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 3: merge 32x32 -> 64x64 (each simdgroup owns one 32x8 column strip).
    {
        for (uint r = 0; r < 4u; ++r) {
            simdgroup_float8x8 mT = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0; k < 4u; ++k) {
                simdgroup_float8x8 mC, mA;
                simdgroup_load(mC, tg_L + (32u + r * 8u) * 64u + k * 8u, 64);
                simdgroup_load(mA, tg_L + (k * 8u) * 64u + sg * 8u, 64);
                simdgroup_multiply_accumulate(mT, mC, mA, mT);
            }
            mT.thread_elements()[0] = -mT.thread_elements()[0];
            mT.thread_elements()[1] = -mT.thread_elements()[1];
            simdgroup_store(mT, tg_B + (r * 8u) * 32u + sg * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 4u; ++r) {
            simdgroup_float8x8 mX = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0; k < 4u; ++k) {
                simdgroup_float8x8 mB, mT;
                simdgroup_load(mB, tg_L + (32u + r * 8u) * 64u + (32u + k * 8u), 64);
                simdgroup_load(mT, tg_B + (k * 8u) * 32u + sg * 8u, 32);
                simdgroup_multiply_accumulate(mX, mB, mT, mX);
            }
            simdgroup_store(mX, tg_L + (32u + r * 8u) * 64u + sg * 8u, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Compute U = T * (diag(beta) * V) and W = T * (diag(beta * exp(gamma)) * K).
    // Each simdgroup computes a 32 x 16 quadrant of the 64 x 32 strip.
    // Reuse tg_q_inv (dead after step 3) to cache beta * exp(gamma) with 0 extra TG memory.
    if (tid < 64u) {
        tg_q_inv[tid] = (tid < c_len) ? (tg_beta[tid] * exp(tg_gamma[tid])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint u_sg_row = (sg >> 1) * 32u;
    const uint u_sg_col = (sg & 1u) * 16u;
    const bool full_chunk = (c_len == GDN_CHUNK_SIZE);
    const ulong uw_stride = ulong(p.n_v_heads) * p.d_head;

    for (uint d0 = 0; d0 < p.d_head; d0 += 32u) {
        // 6a. U strip
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint t_local = idx >> 5;
            const uint dd = idx & 31u;
            float val = 0.0f;
            if (t_local < c_len) {
                const ulong t_base = ulong(c0 + t_local) * p.qkv_dim;
                val = tg_beta[t_local] * conv_out[t_base + v_offset + ulong(vh) * p.d_head + d0 + dd];
            }
            tg_B[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_u[4][2];
        for (uint r = 0; r < 4u; ++r) {
            for (uint c = 0; c < 2u; ++c) {
                acc_u[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_float8x8 mt[4], mb[2];
            for (uint r = 0; r < 4u; ++r) {
                simdgroup_load(mt[r], tg_L + (u_sg_row + r * 8u) * 64u + kk, 64);
            }
            for (uint c = 0; c < 2u; ++c) {
                simdgroup_load(mb[c], tg_B + kk * 32u + (u_sg_col + c * 8u), 32);
            }
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_multiply_accumulate(acc_u[r][c], mt[r], mb[c], acc_u[r][c]);
                }
            }
        }
        if (full_chunk) {
            const ulong u_base = (ulong(c0) * p.n_v_heads + vh) * p.d_head + d0 + u_sg_col;
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_store(acc_u[r][c], u_out + u_base + ulong(u_sg_row + r * 8u) * uw_stride + c * 8u, uw_stride);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_store(acc_u[r][c], tg_B + (u_sg_row + r * 8u) * 32u + (u_sg_col + c * 8u), 32);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < c_len * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                u_out[(ulong(c0 + t_local) * p.n_v_heads + vh) * p.d_head + d0 + dd] = tg_B[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 6b. W strip
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint t_local = idx >> 5;
            const uint dd = idx & 31u;
            float val = 0.0f;
            if (t_local < c_len) {
                const ulong t_base = ulong(c0 + t_local) * p.qkv_dim;
                const float k_norm = conv_out[t_base + k_offset + ulong(kh) * p.d_head + d0 + dd] * tg_k_inv[t_local];
                val = tg_q_inv[t_local] * k_norm;
            }
            tg_B[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_w[4][2];
        for (uint r = 0; r < 4u; ++r) {
            for (uint c = 0; c < 2u; ++c) {
                acc_w[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_float8x8 mt[4], mb[2];
            for (uint r = 0; r < 4u; ++r) {
                simdgroup_load(mt[r], tg_L + (u_sg_row + r * 8u) * 64u + kk, 64);
            }
            for (uint c = 0; c < 2u; ++c) {
                simdgroup_load(mb[c], tg_B + kk * 32u + (u_sg_col + c * 8u), 32);
            }
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_multiply_accumulate(acc_w[r][c], mt[r], mb[c], acc_w[r][c]);
                }
            }
        }
        if (full_chunk) {
            const ulong w_base = (ulong(c0) * p.n_v_heads + vh) * p.d_head + d0 + u_sg_col;
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_store(acc_w[r][c], w_out + w_base + ulong(u_sg_row + r * 8u) * uw_stride + c * 8u, uw_stride);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 4u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_store(acc_w[r][c], tg_B + (u_sg_row + r * 8u) * 32u + (u_sg_col + c * 8u), 32);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < c_len * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                w_out[(ulong(c0 + t_local) * p.n_v_heads + vh) * p.d_head + d0 + dd] = tg_B[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Pass 3 (prefill): Inter-chunk recurrent state carry + output.
// Dispatched as (n_v_heads, d_head / 32, 1) TGs x (128, 1, 1) threads.
// Each simdgroup holds [d_head, 8] of ssm_state in simdgroup_float8x8 registers.
kernel void gdn_chunk_scan_wy(
    device const float* q_norm [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device float* u_or_o [[buffer(2)]],
    device const float* w_in [[buffer(3)]],
    device const float* a_in [[buffer(4)]],
    device const float* gamma_in [[buffer(5)]],
    device const float* gamma_total_in [[buffer(6)]],
    device float* ssm_state [[buffer(7)]],
    constant gdn_Params& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint vh = tgid.x;
    const uint d_tile = tgid.y;
    const uint kh = gdn_k_head(p, vh);
    const uint col_base = d_tile * 32u;
    const uint col_sg = col_base + sg * 8u;
    const uint n_d_blocks = p.d_head >> 3; // d_head / 8 (<= 16)

    const ulong ssm_base = ulong(vh) * p.d_head * p.d_head;
    simdgroup_float8x8 s_mat[16];
    for (uint ii = 0; ii < n_d_blocks; ++ii) {
        // ssm_state is stored transposed as S^T[vh, j, i]; load transposed into S[i, j].
        simdgroup_load(s_mat[ii], ssm_state + ssm_base + ulong(col_sg) * p.d_head + ii * 8u, p.d_head, ulong2(0, 0), true);
    }

    threadgroup float tg_mat[64 * 32];   // 8 KiB: A is consumed in two 32-column halves
    threadgroup float tg_delta[64 * 32]; // 8 KiB
    // Total TG memory = 16384 B (exact 16 KiB) so 2 TGs stay resident per M1 core (32 KiB).
    // Per-chunk gamma is read directly from gamma_in (broadcast across each simdgroup).

    for (uint chunk_idx = 0; chunk_idx < p.n_chunks; ++chunk_idx) {
        const uint c0 = chunk_idx * GDN_CHUNK_SIZE;
        const uint c_len = min(GDN_CHUNK_SIZE, p.n_tokens - c0);

        const float gamma_tot = gamma_total_in[ulong(chunk_idx) * p.n_v_heads + vh];
        const float exp_gamma_tot = exp(gamma_tot);

        // 1. Delta = U - W * S
        simdgroup_float8x8 ws_acc[8];
        for (uint r = 0; r < 8u; ++r) {
            ws_acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint i0 = 0; i0 < p.d_head; i0 += 32u) {
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                tg_mat[idx] = (t_local < c_len)
                    ? w_in[(ulong(c0 + t_local) * p.n_v_heads + vh) * p.d_head + i0 + dd]
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 4u; ++k) {
                const uint ii = (i0 >> 3) + k;
                for (uint r = 0; r < 8u; ++r) {
                    simdgroup_float8x8 mw;
                    simdgroup_load(mw, tg_mat + (r * 8u) * 32u + k * 8u, 32);
                    simdgroup_multiply_accumulate(ws_acc[r], mw, s_mat[ii], ws_acc[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint r = 0; r < 8u; ++r) {
            simdgroup_store(ws_acc[r], tg_delta + (r * 8u) * 32u + sg * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint t_local = idx >> 5;
            const uint dd = idx & 31u;
            tg_delta[idx] = (t_local < c_len)
                ? (u_or_o[(ulong(c0 + t_local) * p.n_v_heads + vh) * p.d_head + col_base + dd] - tg_delta[idx])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. O = (diag(exp(gamma)) * Q_norm) * S + A * Delta
        simdgroup_float8x8 o_acc[8];
        for (uint r = 0; r < 8u; ++r) {
            o_acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint i0 = 0; i0 < p.d_head; i0 += 32u) {
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                float val = 0.0f;
                if (t_local < c_len) {
                    const float q_val = q_norm[(ulong(c0 + t_local) * p.n_k_heads + kh) * p.d_head + i0 + dd];
                    const float g_val = gamma_in[ulong(c0 + t_local) * p.n_v_heads + vh];
                    val = exp(g_val) * q_val;
                }
                tg_mat[idx] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 4u; ++k) {
                const uint ii = (i0 >> 3) + k;
                for (uint r = 0; r < 8u; ++r) {
                    simdgroup_float8x8 mq;
                    simdgroup_load(mq, tg_mat + (r * 8u) * 32u + k * 8u, 32);
                    simdgroup_multiply_accumulate(o_acc[r], mq, s_mat[ii], o_acc[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ulong a_base = (ulong(chunk_idx) * p.n_v_heads + vh) * 4096u;
        // A is 64 x 64; stage it in two 64 x 32 halves so tg_mat stays 8 KiB
        // and the threadgroup can keep two blocks resident per core.
        for (uint h = 0; h < 2u; ++h) {
            for (uint idx = tid; idx < 2048u; idx += 128u) {
                const uint rr = idx >> 5;
                const uint cc = idx & 31u;
                tg_mat[idx] = a_in[a_base + rr * 64u + h * 32u + cc];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = h * 4u; k < h * 4u + 4u; ++k) {
                simdgroup_float8x8 md;
                simdgroup_load(md, tg_delta + (k * 8u) * 32u + sg * 8u, 32);
                for (uint r = 0; r < 8u; ++r) {
                    simdgroup_float8x8 ma;
                    simdgroup_load(ma, tg_mat + (r * 8u) * 32u + (k - h * 4u) * 8u, 32);
                    simdgroup_multiply_accumulate(o_acc[r], ma, md, o_acc[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (c_len == GDN_CHUNK_SIZE) {
            const ulong o_stride = ulong(p.n_v_heads) * p.d_head;
            const ulong o_base = (ulong(c0) * p.n_v_heads + vh) * p.d_head + col_sg;
            for (uint r = 0; r < 8u; ++r) {
                simdgroup_store(o_acc[r], u_or_o + o_base + ulong(r * 8u) * o_stride, o_stride);
            }
        } else {
            for (uint r = 0; r < 8u; ++r) {
                simdgroup_store(o_acc[r], tg_mat + (r * 8u) * 32u + sg * 8u, 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < c_len * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                u_or_o[(ulong(c0 + t_local) * p.n_v_heads + vh) * p.d_head + col_base + dd] = tg_mat[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. S = exp(gamma_tot) * S + K_tilde^T * Delta
        for (uint ii = 0; ii < n_d_blocks; ++ii) {
            s_mat[ii].thread_elements()[0] *= exp_gamma_tot;
            s_mat[ii].thread_elements()[1] *= exp_gamma_tot;
        }

        for (uint i0 = 0; i0 < p.d_head; i0 += 32u) {
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                const uint t_local = idx >> 5;
                const uint dd = idx & 31u;
                float val = 0.0f;
                if (t_local < c_len) {
                    const float k_val = k_norm[(ulong(c0 + t_local) * p.n_k_heads + kh) * p.d_head + i0 + dd];
                    const float g_val = gamma_in[ulong(c0 + t_local) * p.n_v_heads + vh];
                    val = exp(gamma_tot - g_val) * k_val;
                }
                tg_mat[idx] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0; k < 8u; ++k) {
                simdgroup_float8x8 md;
                simdgroup_load(md, tg_delta + (k * 8u) * 32u + sg * 8u, 32);
                for (uint r = 0; r < 4u; ++r) {
                    const uint ii = (i0 >> 3) + r;
                    simdgroup_float8x8 mkt;
                    simdgroup_load(mkt, tg_mat + (k * 8u) * 32u + r * 8u, 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_mat[ii], mkt, md, s_mat[ii]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store s_mat[ii] (S[i, j]) transposed back into S^T[vh, j, i] via tg_mat
    // with coalesced global writes.
    for (uint i0 = 0; i0 < p.d_head; i0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 4u; ++r) {
            const uint ii = (i0 >> 3) + r;
            simdgroup_store(s_mat[ii], tg_mat + (r * 8u) * 32u + sg * 8u, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint j_loc = idx >> 5;
            const uint i_loc = idx & 31u;
            ssm_state[ssm_base + ulong(col_base + j_loc) * p.d_head + i0 + i_loc] = tg_mat[i_loc * 32u + j_loc];
        }
    }
}

// Pass 4 (prefill): RMSNorm + SiLU(gate) -> out_f16.
// Dispatched as (ceil(n_tokens / 4), n_v_heads, 1) TGs x (128, 1, 1) threads:
// one SIMD-group per token, four tokens per threadgroup, so the tiny per-row
// work is not one whole threadgroup per row.
kernel void gdn_rmsnorm_gate(
    device const float* o_in [[buffer(0)]],
    device const half* gate_in [[buffer(1)]],
    device const float* ssm_norm_weight [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant gdn_Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
#pragma clang fp contract(off)
    const uint t = tgid.x * 4u + (tid >> 5);
    const uint vh = tgid.y;
    if (t >= p.n_tokens) {
        return;
    }
    const ulong base = (ulong(t) * p.n_v_heads + vh) * p.d_head;
    const uint n_elems = p.d_head >> 5;

    float o_reg[4];
    float o_ss = 0.0f;
    for (uint e = 0; e < n_elems; ++e) {
        const float v = o_in[base + lane + e * 32u];
        o_reg[e] = v;
        o_ss += v * v;
    }
    o_ss = simd_sum(o_ss);
    const float rms_inv = rsqrt(o_ss / float(p.d_head) + p.norm_eps);

    for (uint e = 0; e < n_elems; ++e) {
        const uint dd = lane + e * 32u;
        const float g_val = float(gate_in[base + dd]);
        out[base + dd] = half((o_reg[e] * rms_inv * ssm_norm_weight[dd]) * gdn_gate_act(g_val, p.gate_activation));
    }
}
