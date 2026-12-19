#include <metal_stdlib>
using namespace metal;

// Explicit BF16 boundary primitives (ticket #63). BF16 is carried as raw
// 16-bit words; there is no implicit conversion to/from half.

inline ushort bf16_from_f32(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return ushort(bits >> 16); // inf / nan: preserve the high payload
    }
    const uint lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb; // round to nearest, ties to even
    return ushort(bits >> 16);
}

inline float f32_from_bf16(ushort b) {
    return as_type<float>(uint(b) << 16);
}

struct bf16_Params {
    uint count;
};

struct bf16_MatmulParams {
    uint M;
    uint N;
    uint K;
};

kernel void bf16_cvt_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant bf16_Params& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) {
        return;
    }
    dst[tid] = bf16_from_f32(src[tid]);
}

kernel void bf16_cvt_bf16_to_f32(
    device const ushort* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant bf16_Params& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) {
        return;
    }
    dst[tid] = f32_from_bf16(src[tid]);
}

kernel void bf16_matmul(
    device const ushort* a [[buffer(0)]],
    device const ushort* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant bf16_MatmulParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    const ulong total = ulong(p.M) * p.N;
    if (ulong(tid) >= total) {
        return;
    }
    const uint m = uint(ulong(tid) / p.N);
    const uint n = uint(ulong(tid) % p.N);
    const ulong a_row = ulong(m) * p.K;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        acc += f32_from_bf16(a[a_row + k]) * f32_from_bf16(b[ulong(k) * p.N + n]);
    }
    c[tid] = acc;
}
