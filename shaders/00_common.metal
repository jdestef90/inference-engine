#include <metal_stdlib>
using namespace metal;

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};

struct block_q4_k {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};

struct block_q5_k {
    half d;
    half dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};

struct block_q6_k {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};

struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};

constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct GemvParams {
    uint N;
    uint K;
    uint flags; // bit 0: x_is_f16, bit 1: y_is_f16
};

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint flags; // bit 0: a_is_f16, bit 1: c_is_f16
};

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
    float weight_offset;
    uint flags; // bit 0: x_is_f16, bit 1: weight_is_f16, bit 2: out_is_f16
};

struct RopeParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint rot_dim;
    uint pos_offset;
    float freq_base;
    float freq_scale;
    uint flags; // bit 0: is_neox, bit 1: io_is_f16, bit 2: has_positions_buf
};

struct ElementwiseParams {
    uint count;
    float scale;
    uint flags; // bit 0: io_is_f16
};

struct EmbedParams {
    uint n_tokens;
    uint n_embd;
    uint flags; // bit 0: out_is_f16
};

struct DeinterleaveParams {
    uint n_tokens;
    uint n_heads;
    uint d_head;
    uint flags; // bit 0: io_is_f16
};

struct TopKCandidate {
    float logit;
    uint token_id;
};

struct TopKParams {
    uint vocab_size;
    uint k;
    uint num_groups;
    uint logits_are_f16;
};

inline float load_act_f32(device const void* buf, uint idx, bool is_f16) {
    if (is_f16) {
        return float((reinterpret_cast<device const half*>(buf))[idx]);
    }
    return (reinterpret_cast<device const float*>(buf))[idx];
}

inline void store_act_f32(device void* buf, uint idx, float val, bool is_f16) {
    if (is_f16) {
        (reinterpret_cast<device half*>(buf))[idx] = half(val);
    } else {
        (reinterpret_cast<device float*>(buf))[idx] = val;
    }
}
