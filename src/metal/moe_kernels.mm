#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include "scoped_encoder.hpp"

#import <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <stdexcept>

namespace m1infer::metal {

namespace {

struct MoEParams {
    std::uint32_t num_tokens;
    std::uint32_t num_experts;
    std::uint32_t top_k;
    std::uint32_t d_model;
    std::uint32_t d_ff_exp;
    std::uint32_t wtype;
    std::uint32_t activation;
    std::uint32_t flags;
    std::uint32_t slot_stride_bytes;
    std::uint32_t gate_offset_in_slot;
    std::uint32_t up_offset_in_slot;
    std::uint32_t down_offset_in_slot;
    std::uint32_t down_wtype;
};

struct MoERouterParams {
    std::uint32_t num_experts;
    std::uint32_t top_k;
    std::uint32_t renormalize;
    std::uint32_t active_k;
};
static_assert(sizeof(MoERouterParams) == 16, "MoERouterParams layout drifted from the shader");

constexpr std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) {
    return (a + b - 1u) / b;
}

constexpr std::size_t align16(std::size_t v) {
    return (v + 15u) & ~std::size_t(15u);
}

MoEParams make_moe_params(std::uint32_t num_tokens,
                          std::uint32_t num_experts,
                          std::uint32_t top_k,
                          std::uint32_t d_model,
                          std::uint32_t d_ff_exp,
                          QuantType wtype,
                          QuantType down_wtype,
                          MoEActivation activation,
                          std::size_t slot_stride_bytes,
                          std::size_t gate_offset_in_slot,
                          std::size_t up_offset_in_slot,
                          std::size_t down_offset_in_slot,
                          bool x_is_f16,
                          bool out_is_f16,
                          bool has_down_scale,
                          bool has_topk_slots,
                          bool cache_is_soa = false,
                          bool staging_is_soa = false) {
    return MoEParams{
        num_tokens,
        num_experts,
        top_k,
        d_model,
        d_ff_exp,
        static_cast<std::uint32_t>(wtype),
        static_cast<std::uint32_t>(activation),
        (x_is_f16 ? 1u : 0u) | (out_is_f16 ? 2u : 0u) | (has_down_scale ? 4u : 0u) |
            (has_topk_slots ? 8u : 0u) | (cache_is_soa ? 16u : 0u) |
            (staging_is_soa ? 64u : 0u), // bit 5 (32u) is decode skip_reduce
        static_cast<std::uint32_t>(slot_stride_bytes),
        static_cast<std::uint32_t>(gate_offset_in_slot),
        static_cast<std::uint32_t>(up_offset_in_slot),
        static_cast<std::uint32_t>(down_offset_in_slot),
        static_cast<std::uint32_t>(down_wtype),
    };
}

void encode_gate_up_gemv(id<MTLComputeCommandEncoder> enc,
                         id<MTLComputePipelineState> pso,
                         id<MTLBuffer> cache_mtl,
                         NSUInteger cache_off,
                         id<MTLBuffer> ring_mtl,
                         NSUInteger ring_off,
                         id<MTLBuffer> slot_mtl,
                         NSUInteger slot_off,
                         id<MTLBuffer> x_mtl,
                         NSUInteger x_off,
                         id<MTLBuffer> ids_mtl,
                         NSUInteger ids_off,
                         id<MTLBuffer> h_mtl,
                         NSUInteger h_off,
                         const MoEParams& params,
                         id<MTLBuffer> slots_mtl,
                         NSUInteger slots_off) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:cache_mtl offset:cache_off atIndex:0];
    [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
    [enc setBuffer:slot_mtl offset:slot_off atIndex:2];
    [enc setBuffer:x_mtl offset:x_off atIndex:3];
    [enc setBuffer:ids_mtl offset:ids_off atIndex:4];
    [enc setBuffer:h_mtl offset:h_off atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc setBuffer:slots_mtl offset:slots_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(params.d_ff_exp, 16u), params.top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void encode_down_reduce_gemv(id<MTLComputeCommandEncoder> enc,
                             id<MTLComputePipelineState> pso,
                             id<MTLBuffer> cache_mtl,
                             NSUInteger cache_off,
                             id<MTLBuffer> ring_mtl,
                             NSUInteger ring_off,
                             id<MTLBuffer> slot_mtl,
                             NSUInteger slot_off,
                             id<MTLBuffer> scale_mtl,
                             NSUInteger scale_off,
                             id<MTLBuffer> h_mtl,
                             NSUInteger h_off,
                             id<MTLBuffer> ids_mtl,
                             NSUInteger ids_off,
                             id<MTLBuffer> w_mtl,
                             NSUInteger w_off,
                             id<MTLBuffer> out_mtl,
                             NSUInteger out_off,
                             const MoEParams& params,
                             id<MTLBuffer> slots_mtl,
                             NSUInteger slots_off) {
    [enc setComputePipelineState:pso];
    [enc setBuffer:cache_mtl offset:cache_off atIndex:0];
    [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
    [enc setBuffer:slot_mtl offset:slot_off atIndex:2];
    [enc setBuffer:scale_mtl offset:scale_off atIndex:3];
    [enc setBuffer:h_mtl offset:h_off atIndex:4];
    [enc setBuffer:ids_mtl offset:ids_off atIndex:5];
    [enc setBuffer:w_mtl offset:w_off atIndex:6];
    [enc setBuffer:out_mtl offset:out_off atIndex:7];
    [enc setBytes:&params length:sizeof(params) atIndex:8];
    [enc setBuffer:slots_mtl offset:slots_off atIndex:9];
    const NSUInteger tg_x =
        (params.down_wtype == static_cast<std::uint32_t>(QuantType::IQ4_XS) ||
         params.down_wtype == static_cast<std::uint32_t>(QuantType::IQ4_NL))
            ? ceil_div(params.d_model, 4u)
            : ceil_div(params.d_model, 16u);
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

// Maximum batch size for the deduplicated small-M MoE GEMV path (#319, #330):
// M = K + 1 up to 8 keeps max_k > 3 speculative verify batches off the
// 64-row prefill gather-GEMM fallback. Mirrors the shader's 8-token bounds.
constexpr std::uint32_t kMaxSmallM = 8u;

struct PrefillScratchLayout {
    std::size_t indirect_gate_up_off;
    std::size_t indirect_down_off;
    std::size_t expert_counts_off;
    std::size_t expert_offsets_off;
    std::size_t sorted_pairs_off;
    std::size_t tile_info_off;
    std::size_t h_off;
    std::size_t y_off;
    std::size_t total_bytes;
};

PrefillScratchLayout compute_prefill_layout(std::uint32_t num_tokens,
                                            std::uint32_t num_experts,
                                            std::uint32_t top_k,
                                            std::uint32_t d_model,
                                            std::uint32_t d_ff_exp) {
    const std::size_t total_pairs = static_cast<std::size_t>(num_tokens) * top_k;
    const std::size_t max_tiles = total_pairs / 32u + num_experts;
    PrefillScratchLayout l{};
    std::size_t cur = 0;
    l.indirect_gate_up_off = cur; cur += 16u;
    l.indirect_down_off = cur;    cur += 16u;
    l.expert_counts_off = cur;    cur += align16(static_cast<std::size_t>(num_experts) * 4u);
    l.expert_offsets_off = cur;   cur += align16(static_cast<std::size_t>(num_experts + 1u) * 4u);
    l.sorted_pairs_off = cur;     cur += align16(total_pairs * 4u);
    l.tile_info_off = cur;        cur += align16(max_tiles * 12u);
    l.h_off = cur;                cur += align16(total_pairs * d_ff_exp * sizeof(float));
    l.y_off = cur;                cur += align16(total_pairs * d_model * sizeof(float));
    l.total_bytes = cur;
    return l;
}

struct SmallMScratchLayout {
    std::size_t indirect_gate_up_off;
    std::size_t indirect_down_off;
    std::size_t unique_off;
    std::size_t h_off;
    std::size_t y_off;
    std::size_t total_bytes;
};

SmallMScratchLayout compute_small_m_layout(std::uint32_t num_tokens,
                                           std::uint32_t top_k,
                                           std::uint32_t d_model,
                                           std::uint32_t d_ff_exp) {
    const std::size_t total_pairs = static_cast<std::size_t>(num_tokens) * top_k;
    // sizeof(MoESmallMUnique) == 48 bytes in shaders/50_moe_gemm.metal.
    constexpr std::size_t kSmallMUniqueBytes = 48u;
    SmallMScratchLayout l{};
    std::size_t cur = 0;
    l.indirect_gate_up_off = cur; cur += 16u;
    l.indirect_down_off = cur;    cur += 16u;
    l.unique_off = cur;           cur += align16(total_pairs * kSmallMUniqueBytes);
    l.h_off = cur;                cur += align16(total_pairs * d_ff_exp * sizeof(float));
    l.y_off = cur;                cur += align16(total_pairs * d_model * sizeof(float));
    l.total_bytes = cur;
    return l;
}

} // namespace

struct MoEKernels::Impl {
    id<MTLDevice> device = nil;
    ShaderRuntime& runtime;
    id<MTLBuffer> router_logits_scratch = nil;
    explicit Impl(void* dev, ShaderRuntime& rt)
        : device((__bridge id<MTLDevice>)dev), runtime(rt) {
        if (device != nil) {
            router_logits_scratch =
                [device newBufferWithLength:8u * 512u * sizeof(float)
                                    options:MTLResourceStorageModePrivate];
        }
    }

    id<MTLComputePipelineState> pipeline(const char* name) {
        return (__bridge id<MTLComputePipelineState>)runtime.compute_pipeline(name);
    }

    // Specialized decode GEMV pipeline: wtype is a function constant (#227)
    // so Metal compiles a minimal, branch-free kernel per format with no
    // cross-format register-pressure pollution.
    id<MTLComputePipelineState> gemv_pipeline(const char* name, std::uint32_t wtype) {
        const FunctionConstant constants[] = {{4u, wtype}};
        return (__bridge id<MTLComputePipelineState>)
            runtime.compute_pipeline(name, constants);
    }

    id<MTLComputePipelineState> gemv_gate_up_pipeline(QuantType wtype) {
        if (wtype == QuantType::IQ4_XS) {
            return pipeline("moe_gate_up_gemv_iq4_xs");
        }
        if (wtype == QuantType::IQ4_NL) {
            return pipeline("moe_gate_up_gemv_iq4_nl");
        }
        return gemv_pipeline("moe_gate_up_gemv", static_cast<std::uint32_t>(wtype));
    }

    id<MTLComputePipelineState> gemv_down_pipeline(QuantType down_wtype) {
        if (down_wtype == QuantType::IQ4_XS) {
            return pipeline("moe_down_reduce_gemv_iq4_xs");
        }
        if (down_wtype == QuantType::IQ4_NL) {
            return pipeline("moe_down_reduce_gemv_iq4_nl");
        }
        return gemv_pipeline("moe_down_reduce_gemv", static_cast<std::uint32_t>(down_wtype));
    }

    id<MTLComputePipelineState> gemv_gate_up_small_m_pipeline(QuantType wtype) {
        if (wtype == QuantType::IQ4_XS) {
            return pipeline("moe_gate_up_gemv_iq4_xs_small_m");
        }
        if (wtype == QuantType::IQ4_NL) {
            return pipeline("moe_gate_up_gemv_iq4_nl_small_m");
        }
        return gemv_pipeline("moe_gate_up_gemv_small_m", static_cast<std::uint32_t>(wtype));
    }

    id<MTLComputePipelineState> gemv_down_small_m_pipeline(QuantType down_wtype) {
        if (down_wtype == QuantType::IQ4_XS) {
            return pipeline("moe_down_gemv_iq4_xs_small_m");
        }
        if (down_wtype == QuantType::IQ4_NL) {
            return pipeline("moe_down_gemv_iq4_nl_small_m");
        }
        return gemv_pipeline("moe_down_gemv_small_m", static_cast<std::uint32_t>(down_wtype));
    }

    // Specialized gather-GEMM pipeline: K is a function constant (#118), so the
    // K loop trip count and its tail predicate fold away. Distinct K values get
    // distinct pipeline states, cached by ShaderRuntime.
    id<MTLComputePipelineState> gemm_pipeline(const char* name, std::uint32_t k,
                                              std::uint32_t wtype = 0xFFFFFFFFu,
                                              std::uint32_t is_soa = 0xFFFFFFFFu) {
        const FunctionConstant constants[] = {{0u, k}, {4u, wtype}, {5u, is_soa}};
        return (__bridge id<MTLComputePipelineState>)
            runtime.compute_pipeline(name, constants);
    }
};

MoEKernels::MoEKernels(void* device, ShaderRuntime& runtime)
    : impl_(std::make_unique<Impl>(device, runtime)) {}

MoEKernels::~MoEKernels() = default;

std::size_t MoEKernels::scratch_bytes(std::uint32_t num_tokens,
                                      std::uint32_t num_experts,
                                      std::uint32_t top_k,
                                      std::uint32_t d_model,
                                      std::uint32_t d_ff_exp) {
    if (num_tokens <= 1u) {
        const std::size_t m1_h = static_cast<std::size_t>(top_k) * d_ff_exp * sizeof(float);
        const std::size_t small_m_bytes =
            compute_small_m_layout(1u, top_k, d_model, d_ff_exp).total_bytes;
        return small_m_bytes > m1_h ? small_m_bytes : m1_h;
    }
    const std::size_t prefill_bytes =
        compute_prefill_layout(num_tokens, num_experts, top_k, d_model, d_ff_exp).total_bytes;
    if (num_tokens <= kMaxSmallM) {
        const std::size_t small_m_bytes =
            compute_small_m_layout(num_tokens, top_k, d_model, d_ff_exp).total_bytes;
        return small_m_bytes > prefill_bytes ? small_m_bytes : prefill_bytes;
    }
    return prefill_bytes;
}

void MoEKernels::encode_router_finalize(void* command_buffer,
                                        const void* candidates_buf,
                                        std::size_t candidates_offset,
                                        const void* logits_buf,
                                        std::size_t logits_offset,
                                        const void* slot_table_buf,
                                        std::size_t slot_table_offset,
                                        void* topk_ids_buf,
                                        std::size_t topk_ids_offset,
                                        void* topk_weights_buf,
                                        std::size_t topk_weights_offset,
                                        void* topk_slots_buf,
                                        std::size_t topk_slots_offset,
                                        void* miss_flag_buf,
                                        std::size_t miss_flag_offset,
                                        std::uint32_t num_experts,
                                        std::uint32_t top_k,
                                        bool renormalize,
                                        std::uint32_t active_k) {
    if (num_experts == 0 || top_k == 0) {
        return;
    }
    id<MTLComputePipelineState> pso = impl_->pipeline("moe_router_finalize");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc == nil) {
        throw std::runtime_error("failed to create MTLComputeCommandEncoder");
    }
    const MoERouterParams params{num_experts, top_k, renormalize ? 1u : 0u, active_k};
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(candidates_buf)
            offset:candidates_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(logits_buf)
            offset:logits_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(slot_table_buf)
            offset:slot_table_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)topk_ids_buf offset:topk_ids_offset atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)topk_weights_buf offset:topk_weights_offset atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)topk_slots_buf offset:topk_slots_offset atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)miss_flag_buf offset:miss_flag_offset atIndex:6];
    [enc setBytes:&params length:sizeof(params) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

namespace {
struct MoERouterFusedParams {
    std::uint32_t num_tokens;
    std::uint32_t num_experts;
    std::uint32_t d_model;
    std::uint32_t top_k;
    std::uint32_t renormalize;
    std::uint32_t active_k;
    std::uint32_t x_is_f16;
    std::uint32_t w_is_f16;
    std::uint32_t write_slots;
    std::uint32_t write_logits;
    float logit_scale;
};
} // namespace

void MoEKernels::encode_router_fused(void* command_buffer,
                                     const void* router_w_buf,
                                     std::size_t router_w_offset,
                                     const void* x_buf,
                                     std::size_t x_offset,
                                     const void* slot_table_buf,
                                     std::size_t slot_table_offset,
                                     void* topk_ids_buf,
                                     std::size_t topk_ids_offset,
                                     void* topk_weights_buf,
                                     std::size_t topk_weights_offset,
                                     void* topk_slots_buf,
                                     std::size_t topk_slots_offset,
                                     void* miss_flag_buf,
                                     std::size_t miss_flag_offset,
                                     void* out_logits_buf,
                                     std::size_t out_logits_offset,
                                     std::uint32_t num_tokens,
                                     std::uint32_t num_experts,
                                     std::uint32_t d_model,
                                     std::uint32_t top_k,
                                     bool renormalize,
                                     std::uint32_t active_k,
                                     bool x_is_f16,
                                     bool w_is_f16,
                                     float logit_scale) {
    if (num_tokens == 0 || num_experts == 0 || top_k == 0) {
        return;
    }
    if (num_experts > 512u || top_k > 16u || num_tokens > 8u) {
        throw std::invalid_argument(
            "MoEKernels::encode_router_fused: requires E <= 512, top_k <= 16, M <= 8");
    }
    id<MTLComputePipelineState> gemv_pso = impl_->pipeline("moe_router_gemv");
    id<MTLComputePipelineState> sel_pso = impl_->pipeline("moe_router_select");
    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc == nil) {
        throw std::runtime_error("failed to create MTLComputeCommandEncoder");
    }
    const bool write_slots =
        (slot_table_buf != nullptr && topk_slots_buf != nullptr && miss_flag_buf != nullptr);
    const bool write_logits = (out_logits_buf != nullptr);
    const MoERouterFusedParams params{
        num_tokens,
        num_experts,
        d_model,
        top_k,
        renormalize ? 1u : 0u,
        active_k,
        x_is_f16 ? 1u : 0u,
        w_is_f16 ? 1u : 0u,
        write_slots ? 1u : 0u,
        write_logits ? 1u : 0u,
        logit_scale,
    };
    id<MTLBuffer> logits_buf = write_logits
                                   ? (__bridge id<MTLBuffer>)out_logits_buf
                                   : impl_->router_logits_scratch;
    const NSUInteger logits_off = write_logits ? out_logits_offset : 0u;

    // Stage 1: parallel coalesced router GEMV across all GPU cores.
    [enc setComputePipelineState:gemv_pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(router_w_buf)
            offset:router_w_offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)const_cast<void*>(x_buf)
            offset:x_offset atIndex:1];
    [enc setBuffer:logits_buf offset:logits_off atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(num_experts, 4u), num_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

    se.barrier_if_concurrent();

    // Stage 2: deterministic top-k + softmax/renorm + optional slot lookup.
    [enc setComputePipelineState:sel_pso];
    [enc setBuffer:logits_buf offset:logits_off atIndex:0];
    [enc setBuffer:write_slots
                       ? (__bridge id<MTLBuffer>)const_cast<void*>(slot_table_buf)
                       : (__bridge id<MTLBuffer>)topk_ids_buf
            offset:write_slots ? slot_table_offset : topk_ids_offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)topk_ids_buf offset:topk_ids_offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)topk_weights_buf offset:topk_weights_offset atIndex:3];
    [enc setBuffer:write_slots ? (__bridge id<MTLBuffer>)topk_slots_buf
                               : (__bridge id<MTLBuffer>)topk_ids_buf
            offset:write_slots ? topk_slots_offset : topk_ids_offset atIndex:4];
    [enc setBuffer:write_slots ? (__bridge id<MTLBuffer>)miss_flag_buf
                               : (__bridge id<MTLBuffer>)topk_ids_buf
            offset:write_slots ? miss_flag_offset : topk_ids_offset atIndex:5];
    [enc setBytes:&params length:sizeof(params) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(num_tokens, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void MoEKernels::encode_moe_forward(void* command_buffer,
                                      QuantType wtype,
                                      QuantType down_wtype,
                                      MoEActivation activation,
                                      const void* expert_cache_buf,
                                      std::size_t expert_cache_offset,
                                      const void* staging_ring_buf,
                                      std::size_t staging_ring_offset,
                                      const void* slot_table_buf,
                                      std::size_t slot_table_offset,
                                      std::size_t slot_stride_bytes,
                                      std::size_t gate_offset_in_slot,
                                      std::size_t up_offset_in_slot,
                                      std::size_t down_offset_in_slot,
                                      const void* down_scale_buf,
                                      std::size_t down_scale_offset,
                                      const void* x_buf,
                                      std::size_t x_offset,
                                      const void* topk_ids_buf,
                                      std::size_t topk_ids_offset,
                                      const void* topk_weights_buf,
                                      std::size_t topk_weights_offset,
                                      void* out_buf,
                                      std::size_t out_offset,
                                      void* scratch_buf,
                                      std::size_t scratch_offset,
                                      std::uint32_t num_tokens,
                                      std::uint32_t num_experts,
                                      std::uint32_t top_k,
                                      std::uint32_t d_model,
                                      std::uint32_t d_ff_exp,
                                      bool x_is_f16,
                                      bool out_is_f16,
                                      const void* topk_slots_buf,
                                      std::size_t topk_slots_offset,
                                      bool force_prefill,
                                      bool cache_is_soa,
                                      bool skip_reduce,
                                      const void* reduce_ids_buf,
                                      std::size_t reduce_ids_offset,
                                      bool staging_is_soa) {
    if (num_tokens == 0 || num_experts == 0 || top_k == 0 || d_model == 0 || d_ff_exp == 0) {
        return;
    }

    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc == nil) {
        throw std::runtime_error("failed to create MTLComputeCommandEncoder");
    }

    MoEParams params = make_moe_params(
        num_tokens, num_experts, top_k, d_model, d_ff_exp, wtype, down_wtype, activation,
        slot_stride_bytes, gate_offset_in_slot, up_offset_in_slot, down_offset_in_slot,
        x_is_f16, out_is_f16, down_scale_buf != nullptr, topk_slots_buf != nullptr,
        cache_is_soa, staging_is_soa);

    id<MTLBuffer> cache_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(expert_cache_buf);
    id<MTLBuffer> ring_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        staging_ring_buf != nullptr ? staging_ring_buf : expert_cache_buf);
    const NSUInteger ring_off = staging_ring_buf != nullptr ? staging_ring_offset : expert_cache_offset;
    id<MTLBuffer> slot_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(slot_table_buf);
    id<MTLBuffer> x_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> ids_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(topk_ids_buf);
    id<MTLBuffer> w_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(topk_weights_buf);
    id<MTLBuffer> out_mtl = (__bridge id<MTLBuffer>)out_buf;
    id<MTLBuffer> scratch_mtl = (__bridge id<MTLBuffer>)scratch_buf;
    id<MTLBuffer> scale_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        down_scale_buf != nullptr ? down_scale_buf : topk_weights_buf);
    const NSUInteger scale_off = down_scale_buf != nullptr ? down_scale_offset : topk_weights_offset;
    // Resolved per-k slots (router finalize) are optional; bind a valid dummy
    // buffer when the shader will take the slot-table-by-id path instead.
    id<MTLBuffer> slots_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        topk_slots_buf != nullptr ? topk_slots_buf : topk_ids_buf);

    const bool m1_direct_split =
        num_tokens == 1u && !force_prefill && top_k <= 16u &&
        (down_wtype == QuantType::IQ4_NL || down_wtype == QuantType::IQ4_XS ||
         down_wtype == QuantType::Q8_0);
    if (num_tokens == 1u && !force_prefill &&
        ((!skip_reduce && reduce_ids_buf == nullptr) || m1_direct_split)) {
        // Single-token decode fast path (#227). For IQ4_NL/IQ4_XS/Q8_0 split-wave
        // decode (skip_reduce or reduce_ids_buf != nullptr), run direct-dispatch
        // M=1 kernels writing per-k outputs to lay.y_off (zero dedup/indirect
        // overhead) followed by moe_reduce_tokens on Wave 2 for exact k-order parity.
        id<MTLComputePipelineState> gate_up_pso = impl_->gemv_gate_up_pipeline(wtype);
        id<MTLComputePipelineState> down_pso = impl_->gemv_down_pipeline(down_wtype);

        if (!skip_reduce && reduce_ids_buf == nullptr) {
            encode_gate_up_gemv(
                enc, gate_up_pso,
                cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
                x_mtl, x_offset, ids_mtl, topk_ids_offset, scratch_mtl, scratch_offset,
                params, slots_mtl, topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset);

            se.barrier_if_concurrent();

            encode_down_reduce_gemv(
                enc, down_pso,
                cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
                scale_mtl, scale_off, scratch_mtl, scratch_offset, ids_mtl, topk_ids_offset,
                w_mtl, topk_weights_offset, out_mtl, out_offset, params, slots_mtl,
                topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset);
        } else {
            const auto lay = compute_small_m_layout(1u, top_k, d_model, d_ff_exp);
            MoEParams split_params = params;
            split_params.flags |= 32u; // write per-k scaled outputs into lay.y_off

            encode_gate_up_gemv(
                enc, gate_up_pso,
                cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
                x_mtl, x_offset, ids_mtl, topk_ids_offset, scratch_mtl, scratch_offset + lay.h_off,
                params, slots_mtl, topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset);

            se.barrier_if_concurrent();

            encode_down_reduce_gemv(
                enc, down_pso,
                cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
                scale_mtl, scale_off, scratch_mtl, scratch_offset + lay.h_off, ids_mtl, topk_ids_offset,
                w_mtl, topk_weights_offset, scratch_mtl, scratch_offset + lay.y_off, split_params,
                slots_mtl, topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset);

            if (!skip_reduce) {
                se.barrier_if_concurrent();
                id<MTLBuffer> red_ids_mtl = reduce_ids_buf != nullptr
                    ? (__bridge id<MTLBuffer>)const_cast<void*>(reduce_ids_buf)
                    : ids_mtl;
                const NSUInteger red_ids_off =
                    reduce_ids_buf != nullptr ? reduce_ids_offset : topk_ids_offset;
                [enc setComputePipelineState:impl_->pipeline("moe_reduce_tokens")];
                [enc setBuffer:scratch_mtl offset:scratch_offset + lay.y_off atIndex:0];
                [enc setBuffer:out_mtl offset:out_offset atIndex:1];
                [enc setBytes:&params length:sizeof(params) atIndex:2];
                [enc setBuffer:red_ids_mtl offset:red_ids_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), 1u, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
    } else if (num_tokens <= kMaxSmallM && !force_prefill) {
        // Small-M speculative verify (M = 2..8, #301, #319, #330): deduplicate shared
        // experts across batch rows on the GPU so each unique expert's gate,
        // up, and down weights are read and dequantized once per layer.
        const auto lay = compute_small_m_layout(num_tokens, top_k, d_model, d_ff_exp);

        // 1. Deduplicate (token, k) pairs by expert_id + build indirect dispatch args
        [enc setComputePipelineState:impl_->pipeline("moe_small_m_dedup")];
        [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:0];
        [enc setBuffer:ids_mtl offset:topk_ids_offset atIndex:1];
        [enc setBuffer:slots_mtl offset:(topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset) atIndex:2];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.unique_off atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.indirect_gate_up_off atIndex:4];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.indirect_down_off atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        se.barrier_if_concurrent();

        // 2. Indirect deduplicated Gate + Up + Activation
        [enc setComputePipelineState:impl_->gemv_gate_up_small_m_pipeline(wtype)];
        [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
        [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
        [enc setBuffer:x_mtl offset:x_offset atIndex:2];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.unique_off atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.h_off atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                               indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        se.barrier_if_concurrent();

        // 3. Indirect deduplicated weighted Down
        [enc setComputePipelineState:impl_->gemv_down_small_m_pipeline(down_wtype)];
        [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
        [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
        [enc setBuffer:scale_mtl offset:scale_off atIndex:2];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.h_off atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.unique_off atIndex:4];
        [enc setBuffer:w_mtl offset:topk_weights_offset atIndex:5];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.y_off atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                               indirectBufferOffset:scratch_offset + lay.indirect_down_off
                              threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        if (!skip_reduce) {
            se.barrier_if_concurrent();

            // 4. Deterministic FP32 top-k weighted reduction
            id<MTLBuffer> red_ids_mtl = reduce_ids_buf != nullptr
                ? (__bridge id<MTLBuffer>)const_cast<void*>(reduce_ids_buf)
                : ids_mtl;
            const NSUInteger red_ids_off =
                reduce_ids_buf != nullptr ? reduce_ids_offset : topk_ids_offset;
            [enc setComputePipelineState:impl_->pipeline("moe_reduce_tokens")];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.y_off atIndex:0];
            [enc setBuffer:out_mtl offset:out_offset atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc setBuffer:red_ids_mtl offset:red_ids_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), num_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        const auto lay = compute_prefill_layout(num_tokens, num_experts, top_k, d_model, d_ff_exp);
        static const int tile64_env = []() {
            const char* s = std::getenv("M1INFER_MOE_TILE64");
            return s ? std::atoi(s) : -1;
        }();
        const bool use_tile64 =
            wtype != QuantType::F32 && down_wtype != QuantType::F32 &&
            (tile64_env >= 0 ? (tile64_env != 0)
                             : (static_cast<std::uint64_t>(num_tokens) * top_k >=
                                static_cast<std::uint64_t>(num_experts) * 64u));
        if (use_tile64) {
            params.flags |= 128u; // kMoEFlagTile64
        }

        // 1. Count & bin (token, k_idx) pairs by expert_id + build indirect dispatch args
        [enc setComputePipelineState:impl_->pipeline("moe_count_and_bin")];
        [enc setBuffer:ids_mtl offset:topk_ids_offset atIndex:0];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.expert_counts_off atIndex:1];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.expert_offsets_off atIndex:2];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:4];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.indirect_gate_up_off atIndex:5];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.indirect_down_off atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        se.barrier_if_concurrent();

        // 2. Indirect Tiled Gather-GEMM (Gate + Up + Activation, 64/32x64x32 half-MMA; F32 uses FP32-MMA)
        const std::uint32_t layout_fc =
            (cache_is_soa == staging_is_soa) ? (cache_is_soa ? 1u : 0u) : 0xFFFFFFFFu;
        if (wtype != QuantType::F32 && use_tile64) {
            [enc setComputePipelineState:impl_->gemm_pipeline(
                                             "moe_gate_or_up_64h", d_model,
                                             static_cast<std::uint32_t>(wtype), layout_fc)];
            [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
            [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
            [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
            [enc setBuffer:x_mtl offset:x_offset atIndex:3];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:4];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:5];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.h_off atIndex:6];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            std::uint32_t mode = 0u;
            [enc setBytes:&mode length:sizeof(mode) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                                   indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
            mode = 1u;
            [enc setBytes:&mode length:sizeof(mode) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                                   indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const char* gate_up_name =
                (wtype != QuantType::F32) ? "moe_gate_up_gemm_32h" : "moe_gate_up_gemm_32f";
            [enc setComputePipelineState:impl_->gemm_pipeline(
                                             gate_up_name, d_model,
                                             wtype != QuantType::F32 ? static_cast<std::uint32_t>(wtype)
                                                                     : 0xFFFFFFFFu,
                                             wtype != QuantType::F32 ? layout_fc : 0xFFFFFFFFu)];
            [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
            [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
            [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
            [enc setBuffer:x_mtl offset:x_offset atIndex:3];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:4];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:5];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.h_off atIndex:6];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                                   indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        se.barrier_if_concurrent();

        // 3. Indirect Tiled Gather-GEMM (Down, 64x64x32 or 32x64x32 half-MMA; F32 uses FP32-MMA)
        const char* down_name =
            (down_wtype != QuantType::F32)
                ? (use_tile64 ? "moe_down_gemm_64h" : "moe_down_gemm_32h")
                : "moe_down_gemm_32f";
        [enc setComputePipelineState:impl_->gemm_pipeline(
                                         down_name, d_ff_exp,
                                         down_wtype != QuantType::F32
                                             ? static_cast<std::uint32_t>(down_wtype)
                                             : 0xFFFFFFFFu,
                                         down_wtype != QuantType::F32 ? layout_fc : 0xFFFFFFFFu)];
        [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
        [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
        [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
        [enc setBuffer:scale_mtl offset:scale_off atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.h_off atIndex:4];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:5];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:6];
        [enc setBuffer:w_mtl offset:topk_weights_offset atIndex:7];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.y_off atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                               indirectBufferOffset:scratch_offset + lay.indirect_down_off
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (!skip_reduce) {
            se.barrier_if_concurrent();

            // 4. Deterministic FP32 top-k weighted reduction
            id<MTLBuffer> red_ids_mtl = reduce_ids_buf != nullptr
                ? (__bridge id<MTLBuffer>)const_cast<void*>(reduce_ids_buf)
                : ids_mtl;
            const NSUInteger red_ids_off =
                reduce_ids_buf != nullptr ? reduce_ids_offset : topk_ids_offset;
            [enc setComputePipelineState:impl_->pipeline("moe_reduce_tokens")];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.y_off atIndex:0];
            [enc setBuffer:out_mtl offset:out_offset atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc setBuffer:red_ids_mtl offset:red_ids_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), num_tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
}

void MoEKernels::encode_moe_gemv_bench(void* command_buffer,
                                       GemvBenchKernel kernel,
                                       QuantType wtype,
                                       QuantType down_wtype,
                                       MoEActivation activation,
                                       const void* expert_cache_buf,
                                       std::size_t expert_cache_offset,
                                       const void* staging_ring_buf,
                                       std::size_t staging_ring_offset,
                                       const void* slot_table_buf,
                                       std::size_t slot_table_offset,
                                       std::size_t slot_stride_bytes,
                                       std::size_t gate_offset_in_slot,
                                       std::size_t up_offset_in_slot,
                                       std::size_t down_offset_in_slot,
                                       const void* down_scale_buf,
                                       std::size_t down_scale_offset,
                                       const void* x_buf,
                                       std::size_t x_offset,
                                       const void* topk_ids_buf,
                                       std::size_t topk_ids_offset,
                                       const void* topk_weights_buf,
                                       std::size_t topk_weights_offset,
                                       void* h_buf,
                                       std::size_t h_offset,
                                       void* out_buf,
                                       std::size_t out_offset,
                                       std::uint32_t num_experts,
                                       std::uint32_t top_k,
                                       std::uint32_t d_model,
                                       std::uint32_t d_ff_exp,
                                       bool x_is_f16,
                                       bool out_is_f16,
                                       const void* topk_slots_buf,
                                       std::size_t topk_slots_offset,
                                       bool cache_is_soa) {
    if (num_experts == 0 || top_k == 0 || d_model == 0 || d_ff_exp == 0) {
        return;
    }

    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc == nil) {
        throw std::runtime_error("failed to create MTLComputeCommandEncoder");
    }

    MoEParams params = make_moe_params(
        1u, num_experts, top_k, d_model, d_ff_exp, wtype, down_wtype, activation,
        slot_stride_bytes, gate_offset_in_slot, up_offset_in_slot, down_offset_in_slot,
        x_is_f16, out_is_f16, down_scale_buf != nullptr, topk_slots_buf != nullptr,
        cache_is_soa);

    id<MTLBuffer> cache_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(expert_cache_buf);
    id<MTLBuffer> ring_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        staging_ring_buf != nullptr ? staging_ring_buf : expert_cache_buf);
    const NSUInteger ring_off = staging_ring_buf != nullptr ? staging_ring_offset : expert_cache_offset;
    id<MTLBuffer> slot_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(slot_table_buf);
    id<MTLBuffer> x_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> ids_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(topk_ids_buf);
    id<MTLBuffer> w_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(topk_weights_buf);
    id<MTLBuffer> h_mtl = (__bridge id<MTLBuffer>)h_buf;
    id<MTLBuffer> out_mtl = (__bridge id<MTLBuffer>)out_buf;
    id<MTLBuffer> scale_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        down_scale_buf != nullptr ? down_scale_buf : topk_weights_buf);
    const NSUInteger scale_off = down_scale_buf != nullptr ? down_scale_offset : topk_weights_offset;
    id<MTLBuffer> slots_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        topk_slots_buf != nullptr ? topk_slots_buf : topk_ids_buf);
    const NSUInteger slots_off = topk_slots_buf != nullptr ? topk_slots_offset : topk_ids_offset;

    if (kernel == GemvBenchKernel::GateUp) {
        encode_gate_up_gemv(
            enc, impl_->gemv_gate_up_pipeline(wtype),
            cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
            x_mtl, x_offset, ids_mtl, topk_ids_offset, h_mtl, h_offset,
            params, slots_mtl, slots_off);
        return;
    }

    encode_down_reduce_gemv(
        enc, impl_->gemv_down_pipeline(down_wtype),
        cache_mtl, expert_cache_offset, ring_mtl, ring_off, slot_mtl, slot_table_offset,
        scale_mtl, scale_off, h_mtl, h_offset, ids_mtl, topk_ids_offset,
        w_mtl, topk_weights_offset, out_mtl, out_offset, params, slots_mtl, slots_off);
}

void MoEKernels::encode_moe_gemm_bench(void* command_buffer,
                                       GemmBenchKernel kernel,
                                       QuantType wtype,
                                       QuantType down_wtype,
                                       MoEActivation activation,
                                       const void* expert_cache_buf,
                                       std::size_t expert_cache_offset,
                                       const void* staging_ring_buf,
                                       std::size_t staging_ring_offset,
                                       const void* slot_table_buf,
                                       std::size_t slot_table_offset,
                                       std::size_t slot_stride_bytes,
                                       std::size_t gate_offset_in_slot,
                                       std::size_t up_offset_in_slot,
                                       std::size_t down_offset_in_slot,
                                       const void* down_scale_buf,
                                       std::size_t down_scale_offset,
                                       const void* x_buf,
                                       std::size_t x_offset,
                                       const void* topk_weights_buf,
                                       std::size_t topk_weights_offset,
                                       void* h_buf,
                                       std::size_t h_offset,
                                       void* y_buf,
                                       std::size_t y_offset,
                                       void* scratch_buf,
                                       std::size_t scratch_offset,
                                       std::uint32_t num_tokens,
                                       std::uint32_t num_experts,
                                       std::uint32_t top_k,
                                       std::uint32_t d_model,
                                       std::uint32_t d_ff_exp,
                                       bool x_is_f16,
                                       bool cache_is_soa) {
    if (num_tokens == 0 || num_experts == 0 || top_k == 0 || d_model == 0 || d_ff_exp == 0) {
        return;
    }

    detail::ScopedComputeEncoder se(command_buffer);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (enc == nil) {
        throw std::runtime_error("failed to create MTLComputeCommandEncoder");
    }

    // Same parameter block the production forward path builds; the routing
    // scratch is expected to be primed by a prior encode_moe_forward.
    MoEParams params{
        num_tokens,
        num_experts,
        top_k,
        d_model,
        d_ff_exp,
        static_cast<std::uint32_t>(wtype),
        static_cast<std::uint32_t>(activation),
        (x_is_f16 ? 1u : 0u) | (down_scale_buf != nullptr ? 4u : 0u) | (cache_is_soa ? 16u : 0u),
        static_cast<std::uint32_t>(slot_stride_bytes),
        static_cast<std::uint32_t>(gate_offset_in_slot),
        static_cast<std::uint32_t>(up_offset_in_slot),
        static_cast<std::uint32_t>(down_offset_in_slot),
        static_cast<std::uint32_t>(down_wtype),
    };

    id<MTLBuffer> cache_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(expert_cache_buf);
    id<MTLBuffer> ring_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        staging_ring_buf != nullptr ? staging_ring_buf : expert_cache_buf);
    const NSUInteger ring_off = staging_ring_buf != nullptr ? staging_ring_offset : expert_cache_offset;
    id<MTLBuffer> slot_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(slot_table_buf);
    id<MTLBuffer> x_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(x_buf);
    id<MTLBuffer> w_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(topk_weights_buf);
    id<MTLBuffer> scale_mtl = (__bridge id<MTLBuffer>)const_cast<void*>(
        down_scale_buf != nullptr ? down_scale_buf : topk_weights_buf);
    const NSUInteger scale_off = down_scale_buf != nullptr ? down_scale_offset : topk_weights_offset;
    id<MTLBuffer> h_mtl = (__bridge id<MTLBuffer>)h_buf;
    id<MTLBuffer> y_mtl = (__bridge id<MTLBuffer>)y_buf;
    id<MTLBuffer> scratch_mtl = (__bridge id<MTLBuffer>)scratch_buf;
    const auto lay = compute_prefill_layout(num_tokens, num_experts, top_k, d_model, d_ff_exp);
    static const int tile64_bench_env = []() {
        const char* s = std::getenv("M1INFER_MOE_TILE64");
        return s ? std::atoi(s) : -1;
    }();
    const bool use_tile64_bench =
        wtype != QuantType::F32 && down_wtype != QuantType::F32 &&
        (tile64_bench_env >= 0 ? (tile64_bench_env != 0)
                               : (static_cast<std::uint64_t>(num_tokens) * top_k >=
                                  static_cast<std::uint64_t>(num_experts) * 64u));
    if (use_tile64_bench) {
        params.flags |= 128u;
    }

    if (kernel == GemmBenchKernel::GateUpBaseline ||
        kernel == GemmBenchKernel::GateUpFusedAStage ||
        kernel == GemmBenchKernel::GateUp32h) {
        const char* name =
            kernel == GemmBenchKernel::GateUp32h
                ? (use_tile64_bench ? "moe_gate_up_gemm_64h" : "moe_gate_up_gemm_32h")
                : (kernel == GemmBenchKernel::GateUpFusedAStage
                       ? "moe_gate_up_gemm_fused_a"
                       : "moe_gate_up_gemm");
        const std::uint32_t bench_layout_fc = cache_is_soa ? 1u : 0u;
        if (kernel == GemmBenchKernel::GateUp32h && use_tile64_bench) {
            [enc setComputePipelineState:impl_->gemm_pipeline(
                                             "moe_gate_or_up_64h", d_model,
                                             static_cast<std::uint32_t>(wtype), bench_layout_fc)];
            [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
            [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
            [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
            [enc setBuffer:x_mtl offset:x_offset atIndex:3];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:4];
            [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:5];
            [enc setBuffer:h_mtl offset:h_offset atIndex:6];
            [enc setBytes:&params length:sizeof(params) atIndex:7];
            std::uint32_t mode = 0u;
            [enc setBytes:&mode length:sizeof(mode) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                                   indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            se.barrier_if_concurrent();
            mode = 1u;
            [enc setBytes:&mode length:sizeof(mode) atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                                   indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        [enc setComputePipelineState:impl_->gemm_pipeline(
                                         name, d_model,
                                         kernel == GemmBenchKernel::GateUp32h
                                             ? static_cast<std::uint32_t>(wtype)
                                             : 0xFFFFFFFFu,
                                         kernel == GemmBenchKernel::GateUp32h ? bench_layout_fc
                                                                              : 0xFFFFFFFFu)];
        [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
        [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
        [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
        [enc setBuffer:x_mtl offset:x_offset atIndex:3];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:4];
        [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:5];
        [enc setBuffer:h_mtl offset:h_offset atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                               indirectBufferOffset:scratch_offset + lay.indirect_gate_up_off
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    const std::uint32_t down_bench_layout_fc = cache_is_soa ? 1u : 0u;
    const char* down_name =
        kernel == GemmBenchKernel::Down32h
            ? (use_tile64_bench ? "moe_down_gemm_64h" : "moe_down_gemm_32h")
            : "moe_down_gemm";
    [enc setComputePipelineState:impl_->gemm_pipeline(
                                     down_name, d_ff_exp,
                                     kernel == GemmBenchKernel::Down32h
                                         ? static_cast<std::uint32_t>(down_wtype)
                                         : 0xFFFFFFFFu,
                                     kernel == GemmBenchKernel::Down32h ? down_bench_layout_fc
                                                                        : 0xFFFFFFFFu)];
    [enc setBuffer:cache_mtl offset:expert_cache_offset atIndex:0];
    [enc setBuffer:ring_mtl offset:ring_off atIndex:1];
    [enc setBuffer:slot_mtl offset:slot_table_offset atIndex:2];
    [enc setBuffer:scale_mtl offset:scale_off atIndex:3];
    [enc setBuffer:h_mtl offset:h_offset atIndex:4];
    [enc setBuffer:scratch_mtl offset:scratch_offset + lay.sorted_pairs_off atIndex:5];
    [enc setBuffer:scratch_mtl offset:scratch_offset + lay.tile_info_off atIndex:6];
    [enc setBuffer:w_mtl offset:topk_weights_offset atIndex:7];
    [enc setBuffer:y_mtl offset:y_offset atIndex:8];
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:scratch_mtl
                           indirectBufferOffset:scratch_offset + lay.indirect_down_off
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace m1infer::metal
