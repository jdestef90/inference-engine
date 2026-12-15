// GPU-side top-1 extraction for chained speculative drafting (ticket #27):
// copies candidates[0].token_id into a token-id buffer so the next draft
// step's embedding lookup consumes it with no CPU round-trip.
kernel void extract_top1_token(device const TopKCandidate* candidates [[buffer(0)]],
                               device uint* out_token_ids [[buffer(1)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) {
        out_token_ids[0] = candidates[0].token_id;
    }
}

// Exact GPU top-k pre-filter (1 <= k <= 256) using two-pass bitonic merge-sort
// in threadgroup memory. Ties are broken deterministically by smaller token_id.

inline bool topk_better(TopKCandidate a, TopKCandidate b) {
    return (a.logit > b.logit) || (a.logit == b.logit && a.token_id < b.token_id);
}

inline void topk_merge_chunk(threadgroup TopKCandidate* buf, uint tid) {
    // 1. Bitonic-sort buf[256..511] ascending (worst at 256, best at 511).
    for (uint size = 2u; size <= 256u; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            if (tid < 128u) {
                const uint i = 2u * tid - (tid & (stride - 1u));
                const uint j = i + stride;
                const bool dir_asc = ((i & size) == 0u);
                const TopKCandidate a = buf[256u + i];
                const TopKCandidate b = buf[256u + j];
                const bool do_swap = dir_asc ? topk_better(a, b) : topk_better(b, a);
                if (do_swap) {
                    buf[256u + i] = b;
                    buf[256u + j] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Bitonic-merge buf[0..511] descending (best at 0..255).
    for (uint stride = 256u; stride > 0u; stride >>= 1) {
        const uint i = 2u * tid - (tid & (stride - 1u));
        const uint j = i + stride;
        const TopKCandidate a = buf[i];
        const TopKCandidate b = buf[j];
        if (topk_better(b, a)) {
            buf[i] = b;
            buf[j] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void topk_pass1(device const void* logits [[buffer(0)]],
                       device TopKCandidate* scratch [[buffer(1)]],
                       constant TopKParams& p [[buffer(2)]],
                       uint tgpig [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup TopKCandidate buf[512];
    buf[tid] = TopKCandidate{-INFINITY, 0xFFFFFFFFu};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_f16 = (p.logits_are_f16 != 0u);
    const uint step = p.num_groups * 256u;

    for (uint base = tgpig * 256u; base < p.vocab_size; base += step) {
        const uint idx = base + tid;
        if (idx < p.vocab_size) {
            buf[256u + tid] = TopKCandidate{load_act_f32(logits, idx, is_f16), idx};
        } else {
            buf[256u + tid] = TopKCandidate{-INFINITY, 0xFFFFFFFFu};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_merge_chunk(buf, tid);
    }

    if (tid < p.k) {
        scratch[tgpig * p.k + tid] = buf[tid];
    }
}

kernel void topk_pass2(device const TopKCandidate* scratch [[buffer(0)]],
                       device TopKCandidate* out [[buffer(1)]],
                       constant TopKParams& p [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup TopKCandidate buf[512];
    buf[tid] = TopKCandidate{-INFINITY, 0xFFFFFFFFu};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.num_groups * p.k;
    for (uint base = 0u; base < total; base += 256u) {
        const uint idx = base + tid;
        if (idx < total) {
            buf[256u + tid] = scratch[idx];
        } else {
            buf[256u + tid] = TopKCandidate{-INFINITY, 0xFFFFFFFFu};
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        topk_merge_chunk(buf, tid);
    }

    if (tid < p.k) {
        out[tid] = buf[tid];
    }
}
