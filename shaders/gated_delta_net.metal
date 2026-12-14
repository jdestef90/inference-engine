#include <metal_stdlib>
using namespace metal;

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
};

inline float gdn_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float gdn_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

kernel void gdn_conv1d_silu(
    device const half* qkv_in [[buffer(0)]],
    device const float* conv_weight [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* conv_out [[buffer(3)]],
    constant gdn_Params& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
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
    const uint kh = vh % p.n_k_heads;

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
            out[out_idx] = half((o_val * rms_inv * ssm_norm_weight[tid]) * gdn_silu(g_val));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j < p.d_head) {
        for (uint ii = 0; ii < quarter_d; ++ii) {
            ssm_state[ssm_base + ulong(i_start + ii) * p.d_head + j] = s_reg[ii];
        }
    }
}
