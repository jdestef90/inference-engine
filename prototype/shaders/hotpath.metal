#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// Exact GGUF Quantization Constants & Dequantization Helpers
// ============================================================================

constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline half read_half_unaligned(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

inline ushort read_ushort_unaligned(const device uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

// Dequantize 8 consecutive weights starting at (k_in_32) inside a Q8_0 block (34 bytes)
inline void dequant_q8_0_8(const device uchar* blk, uint k_sub8, thread half* out8) {
    float d = float(read_half_unaligned(blk));
    const device char* qs = (const device char*)(blk + 2 + k_sub8 * 8);
    for (uint i = 0; i < 8; ++i) {
        out8[i] = half(d * float(qs[i]));
    }
}

// Dequantize 8 consecutive weights inside a Q4_K superblock (144 bytes, 256 weights)
// sub_blk in 0..7 (32 weights each), k_sub8 in 0..3 (8 weights each)
inline void dequant_q4_k_8(const device uchar* blk, uint sub_blk, uint k_sub8, thread half* out8) {
    float d = float(read_half_unaligned(blk));
    float dmin = float(read_half_unaligned(blk + 2));
    const device uchar* scales = blk + 4;
    const device uchar* qs = blk + 16;

    uchar sc, m;
    if (sub_blk < 4) {
        sc = scales[sub_blk] & 63;
        m  = scales[sub_blk + 4] & 63;
    } else {
        sc = (scales[sub_blk + 4] & 0x0F) | ((scales[sub_blk - 4] >> 6) << 4);
        m  = (scales[sub_blk + 4] >> 4)   | ((scales[sub_blk]     >> 6) << 4);
    }
    float d_sc = d * float(sc);
    float dm   = dmin * float(m);

    uint pair_idx = sub_blk >> 1;      // 0..3 (64-weight group, 32 bytes)
    uint is_high  = sub_blk & 1;       // 0 = low nibble (first 32), 1 = high nibble (second 32)
    uint q_off    = pair_idx * 32 + k_sub8 * 8;
    for (uint i = 0; i < 8; ++i) {
        uchar b = qs[q_off + i];
        uchar q = is_high ? (b >> 4) : (b & 0x0F);
        out8[i] = half(d_sc * float(q) - dm);
    }
}

// Dequantize 8 consecutive weights inside an IQ4_XS superblock (136 bytes, 256 weights)
// sub_blk in 0..7 (32 weights each), k_sub8 in 0..3 (8 weights each)
inline void dequant_iq4_xs_8(const device uchar* blk, uint sub_blk, uint k_sub8, thread half* out8) {
    float d = float(read_half_unaligned(blk));
    ushort scales_h = read_ushort_unaligned(blk + 2);
    const device uchar* scales_l = blk + 4;
    const device uchar* qs = blk + 8;

    uchar ls_low = (scales_l[sub_blk >> 1] >> (4 * (sub_blk & 1))) & 0x0F;
    uchar ls_hi  = uchar((scales_h >> (2 * sub_blk)) & 0x03);
    int ls = int(ls_low | (ls_hi << 4));
    float dl = d * float(ls - 32);

    // Within a 32-weight sub-block (16 bytes of qs):
    // k_sub8 = 0, 1 -> low nibbles of bytes 0..7 and 8..15
    // k_sub8 = 2, 3 -> high nibbles of bytes 0..7 and 8..15
    uint is_high = (k_sub8 >> 1);
    uint byte_base = sub_blk * 16 + (k_sub8 & 1) * 8;
    for (uint i = 0; i < 8; ++i) {
        uchar b = qs[byte_base + i];
        uchar idx = is_high ? (b >> 4) : (b & 0x0F);
        out8[i] = half(dl * float(kvalues_iq4nl[idx]));
    }
}

// ============================================================================
// 1. Tiled simdgroup_multiply_accumulate Prefill GEMM: Y[M, N] = X[M, K] * W[N, K]^T
//    BM=32, BN=32, BK=32, 128 threads (4 simdgroups in 2x2 layout)
// ============================================================================

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

template <int QUANT_TYPE>
inline void gemm_quant_impl(const device half* X,
                            const device uchar* W,
                            device float* Y,
                            constant GemmParams& p,
                            threadgroup half* As,
                            threadgroup half* Bs,
                            threadgroup float* spill,
                            uint2 tgid,
                            uint tid,
                            uint sgid) {

    uint m_base = tgid.y * 32;
    uint n_base = tgid.x * 32;
    uint sg_m = sgid >> 1; // 0 or 1
    uint sg_n = sgid & 1;  // 0 or 1

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_stride_bytes = 0;
    if (QUANT_TYPE == 8)       row_stride_bytes = (p.K / 32) * 34;
    else if (QUANT_TYPE == 12) row_stride_bytes = (p.K / 256) * 144;
    else                       row_stride_bytes = (p.K / 256) * 136;

    // 128 threads load 32x32 = 1024 elements -> 8 elements per thread
    uint row_in_tile = tid >> 2;        // 0..31
    uint k_sub8      = tid & 3;         // 0..3 (8 elements each)

    uint num_k_tiles = p.K / 32;
    for (uint kt = 0; kt < num_k_tiles; ++kt) {
        uint k_base = kt * 32;

        // Load X tile [32, 32]
        uint gm = m_base + row_in_tile;
        if (gm < p.M) {
            const device half* x_ptr = X + gm * p.K + k_base + k_sub8 * 8;
            threadgroup half* a_dst = &As[row_in_tile * 32 + k_sub8 * 8];
            for (uint i = 0; i < 8; ++i) a_dst[i] = x_ptr[i];
        } else {
            threadgroup half* a_dst = &As[row_in_tile * 32 + k_sub8 * 8];
            for (uint i = 0; i < 8; ++i) a_dst[i] = half(0.0h);
        }

        // Load & dequantize W tile [32, 32]
        uint gn = n_base + row_in_tile;
        threadgroup half* b_dst = &Bs[row_in_tile * 32 + k_sub8 * 8];
        if (gn < p.N) {
            half tmp[8];
            if (QUANT_TYPE == 8) {
                const device uchar* blk = W + gn * row_stride_bytes + kt * 34;
                dequant_q8_0_8(blk, k_sub8, tmp);
            } else if (QUANT_TYPE == 12) {
                uint sb = kt >> 3;
                uint sub = kt & 7;
                const device uchar* blk = W + gn * row_stride_bytes + sb * 144;
                dequant_q4_k_8(blk, sub, k_sub8, tmp);
            } else {
                uint sb = kt >> 3;
                uint sub = kt & 7;
                const device uchar* blk = W + gn * row_stride_bytes + sb * 136;
                dequant_iq4_xs_8(blk, sub, k_sub8, tmp);
            }
            for (uint i = 0; i < 8; ++i) b_dst[i] = tmp[i];
        } else {
            for (uint i = 0; i < 8; ++i) b_dst[i] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a_mat[2];
            simdgroup_half8x8 b_mat[2];
            simdgroup_load(a_mat[0], &As[(sg_m * 16 + 0) * 32 + ks], 32);
            simdgroup_load(a_mat[1], &As[(sg_m * 16 + 8) * 32 + ks], 32);
            simdgroup_load(b_mat[0], &Bs[(sg_n * 16 + 0) * 32 + ks], 32, ulong2(0, 0), true);
            simdgroup_load(b_mat[1], &Bs[(sg_n * 16 + 8) * 32 + ks], 32, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc[0][0], a_mat[0], b_mat[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_mat[0], b_mat[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_mat[1], b_mat[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_mat[1], b_mat[1], acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store output tiles
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            uint out_m = m_base + sg_m * 16 + i * 8;
            uint out_n = n_base + sg_n * 16 + j * 8;
            if (out_m + 8 <= p.M && out_n + 8 <= p.N) {
                simdgroup_store(acc[i][j], Y + out_m * p.N + out_n, p.N);
            } else if (out_m < p.M && out_n < p.N) {
                simdgroup_store(acc[i][j], spill, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0; r < 8; ++r) {
                    if (out_m + r < p.M) {
                        for (uint c = 0; c < 8; ++c) {
                            if (out_n + c < p.N) {
                                Y[(out_m + r) * p.N + (out_n + c)] = spill[r * 8 + c];
                            }
                        }
                    }
                }
            }
        }
    }
}

kernel void gemm_q8_0(const device half* X [[buffer(0)]],
                      const device uchar* W [[buffer(1)]],
                      device float* Y [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];
    threadgroup float spill[64];
    gemm_quant_impl<8>(X, W, Y, p, As, Bs, spill, tgid, tid, sgid);
}

kernel void gemm_q4_k(const device half* X [[buffer(0)]],
                      const device uchar* W [[buffer(1)]],
                      device float* Y [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint2 tgid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];
    threadgroup float spill[64];
    gemm_quant_impl<12>(X, W, Y, p, As, Bs, spill, tgid, tid, sgid);
}

kernel void gemm_iq4_xs(const device half* X [[buffer(0)]],
                        const device uchar* W [[buffer(1)]],
                        device float* Y [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint2 tgid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sgid [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[32 * 32];
    threadgroup half Bs[32 * 32];
    threadgroup float spill[64];
    gemm_quant_impl<23>(X, W, Y, p, As, Bs, spill, tgid, tid, sgid);
}

// ============================================================================
// 2. Decode GEMV (M = 1): Y[N] = W[N, K] * X[K]
//    4 simdgroups (128 threads) per threadgroup, 4 rows per threadgroup
// ============================================================================

template <int QUANT_TYPE>
inline void gemv_quant_impl(const device half* X,
                            const device uchar* W,
                            device float* Y,
                            constant GemmParams& p,
                            uint tgid,
                            uint sgid,
                            uint lane) {
    uint row = tgid * 4 + sgid;
    if (row >= p.N) return;

    float sum = 0.0f;
    if (QUANT_TYPE == 8) {
        uint n_blocks = p.K / 32;
        const device uchar* row_w = W + row * n_blocks * 34;
        for (uint b = lane; b < n_blocks; b += 32) {
            const device uchar* blk = row_w + b * 34;
            float d = float(read_half_unaligned(blk));
            const device char* qs = (const device char*)(blk + 2);
            const device half* x_ptr = X + b * 32;
            float acc = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                acc += float(qs[i]) * float(x_ptr[i]);
            }
            sum += d * acc;
        }
    } else {
        uint n_sb = p.K / 256;
        uint stride = (QUANT_TYPE == 12) ? 144 : 136;
        const device uchar* row_w = W + row * n_sb * stride;
        // 32 lanes: each lane handles 1 sub-block (8 weights) per iteration across superblocks
        uint total_sub8 = p.K / 8;
        for (uint idx = lane; idx < total_sub8; idx += 32) {
            uint sb = idx >> 5;          // superblock (256 weights)
            uint rem = idx & 31;         // 0..31 (which 8-weight slice)
            uint sub_blk = rem >> 2;     // 0..7
            uint k_sub8  = rem & 3;      // 0..3
            half w8[8];
            if (QUANT_TYPE == 12) dequant_q4_k_8(row_w + sb * 144, sub_blk, k_sub8, w8);
            else                  dequant_iq4_xs_8(row_w + sb * 136, sub_blk, k_sub8, w8);
            const device half* x_ptr = X + idx * 8;
            for (uint i = 0; i < 8; ++i) {
                sum += float(w8[i]) * float(x_ptr[i]);
            }
        }
    }

    sum = simd_sum(sum);
    if (lane == 0) Y[row] = sum;
}

kernel void gemv_q8_0(const device half* X [[buffer(0)]],
                      const device uchar* W [[buffer(1)]],
                      device float* Y [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint sgid [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    gemv_quant_impl<8>(X, W, Y, p, tgid, sgid, lane);
}

kernel void gemv_q4_k(const device half* X [[buffer(0)]],
                      const device uchar* W [[buffer(1)]],
                      device float* Y [[buffer(2)]],
                      constant GemmParams& p [[buffer(3)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint sgid [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    gemv_quant_impl<12>(X, W, Y, p, tgid, sgid, lane);
}

kernel void gemv_iq4_xs(const device half* X [[buffer(0)]],
                        const device uchar* W [[buffer(1)]],
                        device float* Y [[buffer(2)]],
                        constant GemmParams& p [[buffer(3)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint sgid [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    gemv_quant_impl<23>(X, W, Y, p, tgid, sgid, lane);
}

// ============================================================================
// 3. Custom Kernel #1: Inline Q8_0 256-Token Paged-KV FlashAttention (+ F16 Parity)
//    D = 256 (32 lanes x 8 dims/lane). Grid = (n_q_heads, M, 1), TG = (32, 1, 1)
// ============================================================================

struct PagedAttnParams {
    uint M;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;      // 256
    uint q_offset;      // starting token position of Q (0 for cold, 5950 for warm suffix)
    uint kv_len;        // total valid KV tokens (e.g. 5995)
    float scale;        // 1 / sqrt(256)
};

// Q8_0 KV Page layout: [256 tokens][n_kv_heads][8 blocks of 34 bytes (272 bytes)]
kernel void paged_flash_attn_q8_0(const device half* Q [[buffer(0)]],
                                  const device uchar* K_pool [[buffer(1)]],
                                  const device uchar* V_pool [[buffer(2)]],
                                  const device uint* page_table [[buffer(3)]],
                                  device float* O [[buffer(4)]],
                                  constant PagedAttnParams& p [[buffer(5)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint q_head = tgid.x;
    uint q_idx  = tgid.y;
    if (q_head >= p.n_q_heads || q_idx >= p.M) return;

    uint kv_head = q_head / (p.n_q_heads / p.n_kv_heads);
    uint q_pos   = p.q_offset + q_idx;

    const device half* q_ptr = Q + (q_idx * p.n_q_heads + q_head) * 256 + lane * 8;
    float q_vec[8];
    float o_vec[8];
    for (uint i = 0; i < 8; ++i) {
        q_vec[i] = float(q_ptr[i]);
        o_vec[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    uint blk_idx = lane >> 2; // 0..7 (which Q8_0 block of 32 dims)
    uint sub8    = lane & 3;  // 0..3 (which 8 dims inside block)
    uint kv_token_stride = p.n_kv_heads * (8 * 34);
    uint kv_page_stride  = 256 * kv_token_stride;

    uint max_kv = min(p.kv_len, q_pos + 1);
    for (uint kv_pos = 0; kv_pos < max_kv; ++kv_pos) {
        uint phys_page = page_table[kv_pos >> 8];
        uint in_page   = kv_pos & 255;
        uint tok_off   = phys_page * kv_page_stride + in_page * kv_token_stride + kv_head * (8 * 34);

        const device uchar* k_blk = K_pool + tok_off + blk_idx * 34;
        float kd = float(read_half_unaligned(k_blk));
        const device char* k_qs = (const device char*)(k_blk + 2 + sub8 * 8);

        float partial_dot = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            partial_dot += q_vec[i] * (kd * float(k_qs[i]));
        }
        float score = simd_sum(partial_dot) * p.scale;

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float prob  = exp(score - m_new);

        const device uchar* v_blk = V_pool + tok_off + blk_idx * 34;
        float vd = float(read_half_unaligned(v_blk));
        const device char* v_qs = (const device char*)(v_blk + 2 + sub8 * 8);

        for (uint i = 0; i < 8; ++i) {
            float v_val = vd * float(v_qs[i]);
            o_vec[i] = o_vec[i] * alpha + prob * v_val;
        }
        l_sum = l_sum * alpha + prob;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* o_ptr = O + (q_idx * p.n_q_heads + q_head) * 256 + lane * 8;
    for (uint i = 0; i < 8; ++i) {
        o_ptr[i] = o_vec[i] * inv_l;
    }
}

// F16 Paged-KV FlashAttention parity & speed comparison kernel
kernel void paged_flash_attn_f16(const device half* Q [[buffer(0)]],
                                 const device half* K_pool [[buffer(1)]],
                                 const device half* V_pool [[buffer(2)]],
                                 const device uint* page_table [[buffer(3)]],
                                 device float* O [[buffer(4)]],
                                 constant PagedAttnParams& p [[buffer(5)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint q_head = tgid.x;
    uint q_idx  = tgid.y;
    if (q_head >= p.n_q_heads || q_idx >= p.M) return;

    uint kv_head = q_head / (p.n_q_heads / p.n_kv_heads);
    uint q_pos   = p.q_offset + q_idx;

    const device half* q_ptr = Q + (q_idx * p.n_q_heads + q_head) * 256 + lane * 8;
    float q_vec[8];
    float o_vec[8];
    for (uint i = 0; i < 8; ++i) {
        q_vec[i] = float(q_ptr[i]);
        o_vec[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    uint kv_token_stride = p.n_kv_heads * 256;
    uint kv_page_stride  = 256 * kv_token_stride;

    uint max_kv = min(p.kv_len, q_pos + 1);
    for (uint kv_pos = 0; kv_pos < max_kv; ++kv_pos) {
        uint phys_page = page_table[kv_pos >> 8];
        uint in_page   = kv_pos & 255;
        uint tok_off   = phys_page * kv_page_stride + in_page * kv_token_stride + kv_head * 256 + lane * 8;

        const device half* k_ptr = K_pool + tok_off;
        float partial_dot = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            partial_dot += q_vec[i] * float(k_ptr[i]);
        }
        float score = simd_sum(partial_dot) * p.scale;

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float prob  = exp(score - m_new);

        const device half* v_ptr = V_pool + tok_off;
        for (uint i = 0; i < 8; ++i) {
            o_vec[i] = o_vec[i] * alpha + prob * float(v_ptr[i]);
        }
        l_sum = l_sum * alpha + prob;
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* o_ptr = O + (q_idx * p.n_q_heads + q_head) * 256 + lane * 8;
    for (uint i = 0; i < 8; ++i) {
        o_ptr[i] = o_vec[i] * inv_l;
    }
}

// ============================================================================
// 4. Custom Kernel #2: Fused MoE Top-K Gather-GEMM (IQ4_XS)
//    Reads expert weights directly from Expert Cache / Prefill Staging Ring via slot_offsets[256]
// ============================================================================

struct MoeParams {
    uint M;
    uint D;           // 2048 (hidden dim)
    uint F;           // 512  (expert FFN dim)
    uint top_k;       // number of active experts in this wave (e.g. 8 or cached subset)
    uint expert_stride_gate_up; // bytes for gate[F, D] or up[F, D]
};

// Decode / Small-batch Fused MoE (grid.x = active_k, grid.y = M, tg = 128 threads)
// Computes weighted down_proj(SiLU(gate_proj(x)) * up_proj(x)) and atomic-adds to Y[M, D]
kernel void fused_moe_gather_iq4_xs(const device half* X [[buffer(0)]],
                                    const device uchar* expert_pool [[buffer(1)]],
                                    const device uint* topk_ids [[buffer(2)]],
                                    const device float* topk_weights [[buffer(3)]],
                                    const device ulong* expert_byte_offsets [[buffer(4)]],
                                    device atomic_float* Y [[buffer(5)]],
                                    constant MoeParams& p [[buffer(6)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sgid [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint k_slot = tgid.x;
    uint m_idx  = tgid.y;
    if (k_slot >= p.top_k || m_idx >= p.M) return;

    uint expert_id = topk_ids[m_idx * p.top_k + k_slot];
    ulong exp_off  = expert_byte_offsets[expert_id];
    if (exp_off == ~0ULL) return; // skipped in this wave

    float w_route = topk_weights[m_idx * p.top_k + k_slot];
    const device half* x_tok = X + m_idx * p.D;

    const device uchar* gate_w = expert_pool + exp_off;
    const device uchar* up_w   = gate_w + p.expert_stride_gate_up;
    const device uchar* down_w = up_w + p.expert_stride_gate_up;

    threadgroup float hidden[512]; // 2 KiB

    uint n_sb_d = p.D / 256;
    uint d_stride = n_sb_d * 136;

    // Step A: Fused Gate + Up + SiLU across F = 512 rows (4 simdgroups)
    for (uint f_row = sgid; f_row < p.F; f_row += 4) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const device uchar* g_row = gate_w + f_row * d_stride;
        const device uchar* u_row = up_w   + f_row * d_stride;
        uint total_sub8 = p.D / 8;
        for (uint idx = lane; idx < total_sub8; idx += 32) {
            uint sb = idx >> 5;
            uint rem = idx & 31;
            uint sub_blk = rem >> 2;
            uint k_sub8  = rem & 3;
            half gw[8], uw[8];
            dequant_iq4_xs_8(g_row + sb * 136, sub_blk, k_sub8, gw);
            dequant_iq4_xs_8(u_row + sb * 136, sub_blk, k_sub8, uw);
            const device half* xp = x_tok + idx * 8;
            for (uint i = 0; i < 8; ++i) {
                float xv = float(xp[i]);
                g_sum += float(gw[i]) * xv;
                u_sum += float(uw[i]) * xv;
            }
        }
        g_sum = simd_sum(g_sum);
        u_sum = simd_sum(u_sum);
        if (lane == 0) {
            float silu_g = g_sum / (1.0f + exp(-g_sum));
            hidden[f_row] = silu_g * u_sum * w_route;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step B: Down projection [D, F] (F = 512 -> 2 IQ4_XS superblocks per row)
    uint n_sb_f = p.F / 256;
    uint f_stride = n_sb_f * 136;
    for (uint d_row = sgid; d_row < p.D; d_row += 4) {
        float d_sum = 0.0f;
        const device uchar* d_row_ptr = down_w + d_row * f_stride;
        uint total_sub8 = p.F / 8;
        for (uint idx = lane; idx < total_sub8; idx += 32) {
            uint sb = idx >> 5;
            uint rem = idx & 31;
            uint sub_blk = rem >> 2;
            uint k_sub8  = rem & 3;
            half dw[8];
            dequant_iq4_xs_8(d_row_ptr + sb * 136, sub_blk, k_sub8, dw);
            for (uint i = 0; i < 8; ++i) {
                d_sum += float(dw[i]) * hidden[idx * 8 + i];
            }
        }
        d_sum = simd_sum(d_sum);
        if (lane == 0) {
            atomic_fetch_add_explicit(&Y[m_idx * p.D + d_row], d_sum, memory_order_relaxed);
        }
    }
}

// ============================================================================
// 5. Custom Kernel #3: Chunkwise GatedDeltaNet Hybrid-SSM Scan (FP32 State)
//    n_heads = 32, head_dim = 128, state_size = 128 (2.0 MiB FP32 state/layer)
//    Grid = (32, 16, 1), TG = (32, 1, 1) -> each thread owns 8 rows x 4 cols in registers
// ============================================================================

struct SsmParams {
    uint chunk_len;
    uint n_heads;    // 32
    uint head_dim;   // 128
};

kernel void gated_deltanet_scan_fp32(const device float* Q [[buffer(0)]],
                                     const device float* K [[buffer(1)]],
                                     const device float* V [[buffer(2)]],
                                     const device float* Alpha [[buffer(3)]],
                                     const device float* Beta [[buffer(4)]],
                                     device float* State [[buffer(5)]],
                                     device float* Y [[buffer(6)]],
                                     constant SsmParams& p [[buffer(7)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint head = tgid.x;
    uint row_blk = tgid.y; // 0..15 (8 rows per block -> 128 rows)
    if (head >= p.n_heads || row_blk >= 16) return;

    uint row_base = row_blk * 8;
    uint col_base = lane * 4;

    // Load 8x4 slice of S[head, 128, 128] into registers
    float s[8][4];
    device float* state_head = State + head * 128 * 128;
    for (uint r = 0; r < 8; ++r) {
        device float* sr = state_head + (row_base + r) * 128 + col_base;
        for (uint c = 0; c < 4; ++c) {
            s[r][c] = sr[c];
        }
    }

    for (uint t = 0; t < p.chunk_len; ++t) {
        uint tok_head_off = (t * p.n_heads + head) * 128;
        const device float* kt = K + tok_head_off + col_base;
        const device float* qt = Q + tok_head_off + col_base;
        const device float* vt = V + tok_head_off + row_base;

        float k_reg[4], q_reg[4];
        for (uint c = 0; c < 4; ++c) {
            k_reg[c] = kt[c];
            q_reg[c] = qt[c];
        }

        float alpha_t = Alpha[t * p.n_heads + head];
        float beta_t  = Beta[t * p.n_heads + head];

        for (uint r = 0; r < 8; ++r) {
            float pred_part = s[r][0] * k_reg[0] + s[r][1] * k_reg[1]
                            + s[r][2] * k_reg[2] + s[r][3] * k_reg[3];
            float pred = simd_sum(pred_part);

            float v_val = vt[r];
            float delta = beta_t * (v_val - pred);

            float y_part = 0.0f;
            for (uint c = 0; c < 4; ++c) {
                float s_new = alpha_t * s[r][c] + delta * k_reg[c];
                s[r][c] = s_new;
                y_part += s_new * q_reg[c];
            }
            float y_val = simd_sum(y_part);
            if (lane == 0) {
                Y[tok_head_off + row_base + r] = y_val;
            }
        }
    }

    // Store updated FP32 state back for Prefix Checkpoint persistence
    for (uint r = 0; r < 8; ++r) {
        device float* sr = state_head + (row_base + r) * 128 + col_base;
        for (uint c = 0; c < 4; ++c) {
            sr[c] = s[r][c];
        }
    }
}

// ============================================================================
// 6. Lightweight Memory Touch Kernel for Suite 5 Zero-Swap Stress Validation
// ============================================================================

kernel void touch_pages(device uint* buf [[buffer(0)]],
                        constant uint& stride_words [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < count) {
        uint idx = gid * stride_words;
        buf[idx] = buf[idx] + 1u;
    }
}
