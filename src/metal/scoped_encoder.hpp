#pragma once

#include <Metal/Metal.h>

namespace m1infer::metal::detail {

// Accepts either an id<MTLCommandBuffer> (creates and ends a new encoder)
// or an already-active id<MTLComputeCommandEncoder> (reuses it without ending).
struct ScopedComputeEncoder {
    id<MTLComputeCommandEncoder> enc = nil;
    bool owns = false;

    explicit ScopedComputeEncoder(void* cmd_or_enc) {
        id obj = (__bridge id)cmd_or_enc;
        if ([obj conformsToProtocol:@protocol(MTLComputeCommandEncoder)]) {
            enc = static_cast<id<MTLComputeCommandEncoder>>(obj);
            owns = false;
        } else {
            enc = [static_cast<id<MTLCommandBuffer>>(obj) computeCommandEncoder];
            owns = true;
        }
    }

    ~ScopedComputeEncoder() {
        if (owns && enc != nil) {
            [enc endEncoding];
        }
    }

    ScopedComputeEncoder(const ScopedComputeEncoder&) = delete;
    ScopedComputeEncoder& operator=(const ScopedComputeEncoder&) = delete;
};

} // namespace m1infer::metal::detail
