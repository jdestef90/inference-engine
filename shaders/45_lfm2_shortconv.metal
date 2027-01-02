#include <metal_stdlib>
using namespace metal;

struct Lfm2ShortConvParams {
    uint hidden_size;
    uint kernel_width; // L_cache (3 for LFM2.5; supports 1..8)
    uint n_tokens;
    uint flags;        // bit 0: io_is_f16 (in_proj_out and out are half; conv_weight and conv_state are float)
};

// Double-gated causal depthwise short convolution for LFM2 / LFM2.5:
//   in_proj_out: [n_tokens, 3 * hidden_size] packed as (B, C, x_v) per token
//   v(t, c)    = B(t, c) * x_v(t, c)
//   y(t, c)    = sum_{k=0}^{L_cache-1} conv_weight[c, k] * v(t - (L_cache - 1 - k), c)  (no SiLU)
//   out(t, c)  = C(t, c) * y(t, c)
//   conv_state: [L_cache - 1, hidden_size] rolling history (row 0 = oldest, row hist-1 = most recent).
//
// Handles both single-token decode (n_tokens == 1) and chunked prefill (n_tokens >= 1),
// updating conv_state in place at the end of the chunk.
kernel void lfm2_shortconv(
    device const void* in_proj_out [[buffer(0)]],
    device const float* conv_weight [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant Lfm2ShortConvParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
#pragma clang fp contract(off)
    const uint c = tid;
    const uint H = p.hidden_size;
    if (c >= H) {
        return;
    }

    const uint K = p.kernel_width;
    const uint hist = (K > 0u) ? (K - 1u) : 0u;
    const bool io_f16 = (p.flags & 1u) != 0u;

    float hist_buf[8];
    float w_buf[8];
    for (uint h = 0u; h < hist; ++h) {
        hist_buf[h] = conv_state[ulong(h) * H + c];
    }
    for (uint k = 0u; k < K; ++k) {
        w_buf[k] = conv_weight[ulong(c) * K + k];
    }

    const ulong stride3 = ulong(H) * 3u;
    for (uint t = 0u; t < p.n_tokens; ++t) {
        const ulong base = ulong(t) * stride3 + c;
        float b_val;
        float c_val;
        float xv_val;
        if (io_f16) {
            device const half* inp = reinterpret_cast<device const half*>(in_proj_out);
            b_val = float(inp[base]);
            c_val = float(inp[base + H]);
            xv_val = float(inp[base + 2u * H]);
        } else {
            device const float* inp = reinterpret_cast<device const float*>(in_proj_out);
            b_val = inp[base];
            c_val = inp[base + H];
            xv_val = inp[base + 2u * H];
        }

        const float v = b_val * xv_val;
        float acc = 0.0f;
        for (uint h = 0u; h < hist; ++h) {
            acc += hist_buf[h] * w_buf[h];
        }
        acc += v * w_buf[hist];

        const float res = c_val * acc;
        const ulong out_idx = ulong(t) * H + c;
        if (io_f16) {
            reinterpret_cast<device half*>(out)[out_idx] = half(res);
        } else {
            reinterpret_cast<device float*>(out)[out_idx] = res;
        }

        if (hist > 0u) {
            for (uint h = 0u; h + 1u < hist; ++h) {
                hist_buf[h] = hist_buf[h + 1u];
            }
            hist_buf[hist - 1u] = v;
        }
    }

    for (uint h = 0u; h < hist; ++h) {
        conv_state[ulong(h) * H + c] = hist_buf[h];
    }
}
