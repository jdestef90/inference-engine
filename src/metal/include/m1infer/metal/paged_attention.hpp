#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

enum class KvQuantType {
    Q8_0,
    F16,
    Q4_0,
};

// Bytes per token row for a single KV head of width `d_head`.
inline std::size_t kv_row_bytes(KvQuantType kv_type, std::uint32_t d_head) {
    if (kv_type == KvQuantType::Q8_0) {
        return (static_cast<std::size_t>(d_head) / 32u) * 34u;
    }
    if (kv_type == KvQuantType::Q4_0) {
        return (static_cast<std::size_t>(d_head) / 32u) * 18u;
    }
    return static_cast<std::size_t>(d_head) * sizeof(std::uint16_t);
}

struct PagedAttentionConfig {
    std::uint32_t n_q_heads = 16;
    std::uint32_t n_kv_heads = 4;
    std::uint32_t d_head = 256;
    std::uint32_t page_tokens = 256;
    std::uint32_t window_size = 0; // 0 = global causal; >0 = sliding window (e.g. 1024)
    float attn_scale = 0.0f;       // 0.0f = 1.0f / sqrt(d_head)
    KvQuantType kv_type = KvQuantType::Q8_0;
    // Physical page stride in this pool, in bytes. 0 = tightly packed
    // (n_kv_heads * page_tokens * row_bytes). Heterogeneous layer shapes
    // (e.g. Gemma4 SWA vs global) may pad to a uniform stride so one
    // physical page size serves every KV layer in the Prefix Store.
    std::uint32_t page_stride_bytes = 0;
};

// Custom inline Q8_0 (and opt-in F16 diagnostic) 256-token paged-KV
// FlashAttention for M1 GPU (ADR-0002, ADR-0004).
//
// KV page layout (per K or V pool):
//   [page_id][kv_head][token_in_page][d_head_blocks]
// where Q8_0 uses (d_head / 32) blocks of 34 bytes (fp16 d + int8 qs[32]),
// and F16 uses d_head half elements (2 * d_head bytes).
class PagedAttention {
public:
    explicit PagedAttention(void* device, ShaderRuntime& runtime);
    ~PagedAttention();

    PagedAttention(const PagedAttention&) = delete;
    PagedAttention& operator=(const PagedAttention&) = delete;

    // Bytes required for a single K (or V) page under `cfg`.
    static std::size_t kv_page_bytes(const PagedAttentionConfig& cfg);

    // Appends `n_tokens` of F16 K and V ([n_tokens, n_kv_heads, d_head]) into
    // non-contiguous KV pages at logical positions [start_pos, start_pos + n_tokens).
    // `cmd_buf` is an id<MTLCommandBuffer>.
    // `page_table_buf` is an id<MTLBuffer> of uint32_t physical page IDs.
    void append_kv(void* cmd_buf,
                   const PagedAttentionConfig& cfg,
                   void* k_in_f16,
                   void* v_in_f16,
                   void* k_pages_buf,
                   void* v_pages_buf,
                   void* page_table_buf,
                   std::uint32_t start_pos,
                   std::uint32_t n_tokens);

    void append_kv_offset(void* cmd_buf,
                          const PagedAttentionConfig& cfg,
                          void* k_in_f16, std::size_t k_in_offset,
                          void* v_in_f16, std::size_t v_in_offset,
                          void* k_pages_buf,
                          void* v_pages_buf,
                          void* page_table_buf,
                          std::uint32_t start_pos,
                          std::uint32_t n_tokens);

    // Executes causal (and optional SWA) paged-KV FlashAttention for `n_q_tokens`
    // queries ([n_q_tokens, n_q_heads, d_head] in F16) starting at `q_start_pos`,
    // attending over logical KV positions [0, kv_len), writing `out_f16`
    // ([n_q_tokens, n_q_heads, d_head] in F16).
    void forward(void* cmd_buf,
                 const PagedAttentionConfig& cfg,
                 void* q_in_f16,
                 void* k_pages_buf,
                 void* v_pages_buf,
                 void* page_table_buf,
                 void* out_f16,
                 std::uint32_t q_start_pos,
                 std::uint32_t n_q_tokens,
                 std::uint32_t kv_len);

    // force_tiled runs the tiled prefill kernel for any row count so a
    // prefill chunk's per-row result does not depend on its size. Decode and
    // MTP verification keep the scalar kernel (bit-identical to decode_step).
    //
    // split_partials/n_splits enable decode split-K: when n_splits > 1 (Q8_0
    // scalar path, n_q_tokens == 1) the KV range is partitioned across
    // n_splits threadgroups, each writing an online-softmax partial into
    // split_partials, then fa_combine merges them. split_partials must hold
    // n_splits * n_q_heads * (d_head + 2) floats. The default (1, nullptr)
    // is the unchanged single-pass kernel.
    void forward_offset(void* cmd_buf,
                        const PagedAttentionConfig& cfg,
                        void* q_in_f16, std::size_t q_in_offset,
                        void* k_pages_buf,
                        void* v_pages_buf,
                        void* page_table_buf,
                        void* out_f16, std::size_t out_offset,
                        std::uint32_t q_start_pos,
                        std::uint32_t n_q_tokens,
                        std::uint32_t kv_len,
                        bool force_tiled = false,
                        void* split_partials = nullptr,
                        std::uint32_t n_splits = 1);

    // Recommended split count for single-token Q8_0 decode FlashAttention.
    // Returns 1 when split-K does not apply (multi-token, non-Q8_0,
    // force_tiled, effective KV span < 256, or disabled via
    // M1INFER_ATTN_SPLITS=1 / M1INFER_Q4_ATTN_SPLITS=1).
    static std::uint32_t recommended_decode_splits(const PagedAttentionConfig& cfg,
                                                   std::uint32_t n_q_tokens,
                                                   std::uint32_t kv_len,
                                                   bool force_tiled = false);

    // Same as forward_offset(), except it automatically selects
    // recommended_decode_splits() and reuses a lazily-grown internal partials
    // buffer owned by this instance. Safe for sequential dispatches on a
    // single command buffer (fa_combine_q8_0 consumes partials immediately
    // behind a buffer barrier in the same encoder).
    void forward_offset_split_auto(void* cmd_buf,
                                   const PagedAttentionConfig& cfg,
                                   void* q_in_f16, std::size_t q_in_offset,
                                   void* k_pages_buf,
                                   void* v_pages_buf,
                                   void* page_table_buf,
                                   void* out_f16, std::size_t out_offset,
                                   std::uint32_t q_start_pos,
                                   std::uint32_t n_q_tokens,
                                   std::uint32_t kv_len,
                                   bool force_tiled = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
