#include <metal_stdlib>
using namespace metal;

// Bootstrap smoke kernel (ticket #16): proves the embedded-shader runtime
// compiles .metal sources at runtime, caches them in an MTLBinaryArchive,
// and executes on the M1 GPU end-to-end.
//
// out[i] = in[i] * scale + bias, for i in [0, count).

kernel void smoke_scale_bias(device const float* in [[buffer(0)]],
                             device float* out [[buffer(1)]],
                             constant float& scale [[buffer(2)]],
                             constant float& bias [[buffer(3)]],
                             constant uint& count [[buffer(4)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid >= count) {
        return;
    }
    out[tid] = in[tid] * scale + bias;
}

// Empty dispatch for the dispatch-latency microbench (ticket #121): the full
// grid launches but no memory is touched, so the measured time is pure
// dispatch/occupancy cost rather than kernel work.
kernel void empty_dispatch(uint tid [[thread_position_in_grid]]) {
    (void)tid;
}