#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace m1infer::metal {

class ShaderRuntime;

// BF16 Sparse Attention Indexer kernels (ticket #67): explicit BF16 projections,
// compressed-block scoring, exact top-k block selection and sparse gather
// attention over the main KV pages.
//
// BF16 operands are raw 16-bit words. Nothing here reinterprets them as half.
class SparseIndexer {
public:
    SparseIndexer(void* device, ShaderRuntime& runtime);
    ~SparseIndexer();

    SparseIndexer(const SparseIndexer&) = delete;
    SparseIndexer& operator=(const SparseIndexer&) = delete;

    // F16 [count] -> BF16 raw words (round-to-nearest-even through F32).
    void encode_f16_to_bf16(void* cmd_buf,
                           const void* src_f16,
                           std::size_t src_offset,
                           void* dst_bf16,
                           std::size_t dst_offset,
                           std::uint32_t count);

    // F32 [count] -> F16.
    void encode_f32_to_f16(void* cmd_buf,
                          const void* src_f32,
                          std::size_t src_offset,
                          void* dst_f16,
                          std::size_t dst_offset,
                          std::uint32_t count);

    // C[M, N] F32 = A[M, K] BF16 * W[N, K]^T, with W row-major [N, K] BF16
    // (GGUF linear layout: N output rows of K contiguous inputs).
    void encode_matmul_bf16_nt(void* cmd_buf,
                              const void* a_bf16,
                              std::size_t a_offset,
                              const void* w_bf16,
                              std::size_t w_offset,
                              void* c_f32,
                              std::size_t c_offset,
                              std::uint32_t M,
                              std::uint32_t N,
                              std::uint32_t K);

    // scores[M, n_blocks] F32 from q[M, H, D] F32 and k_cache[kv_len, D] F16
    // (one shared K head: every query head reads the same K vector).
    // Each block b covers [`b * compress_ratio`, min((b+1) * compress_ratio,
    // kv_len, q_pos + 1)) and is averaged over its positions; blocks starting
    // after the query are -INFINITY. `n_blocks` is the scores row stride and
    // must be ceil(kv_len / compress_ratio).
    void encode_scores(void* cmd_buf,
                       const void* q_f32,
                       std::size_t q_offset,
                       const void* k_cache_f16,
                       std::size_t k_offset,
                       void* scores_f32,
                       std::size_t scores_offset,
                       std::uint32_t n_q_tokens,
                       std::uint32_t kv_len,
                       std::uint32_t n_blocks,
                       std::uint32_t compress_ratio,
                       std::uint32_t n_heads,
                       std::uint32_t d_head,
                       std::uint32_t q_start_pos,
                       float scale);

    // selection[M, top_k] u32 = exact top-k block ids per query (ties broken by
    // smaller position). k_eff = min(top_k, n_blocks); only the first k_eff
    // entries of each row are valid.
    void encode_topk(void* cmd_buf,
                     const void* scores_f32,
                     std::size_t scores_offset,
                     void* selection_u32,
                     std::size_t selection_offset,
                     std::uint32_t n_q_tokens,
                     std::uint32_t n_blocks,
                     std::uint32_t top_k);

    // Sparse F16 paged attention: q_f16 [M, n_q_heads, d_head], selection
    // [M, top_k], out_f16 [M, n_q_heads, d_head].
    void encode_gather_attention(void* cmd_buf,
                                 const void* q_f16,
                                 std::size_t q_offset,
                                 const void* k_pages,
                                 const void* v_pages,
                                 const void* page_table,
                                 const void* selection_u32,
                                 std::size_t selection_offset,
                                 void* out_f16,
                                 std::size_t out_offset,
                                 std::uint32_t q_start_pos,
                                 std::uint32_t n_q_tokens,
                                 std::uint32_t kv_len,
                                 std::uint32_t sel_count,
                                 std::uint32_t compress_ratio,
                                 std::uint32_t top_k,
                                 std::uint32_t n_q_heads,
                                 std::uint32_t n_kv_heads,
                                 std::uint32_t d_head,
                                 std::uint32_t page_tokens,
                                 float attn_scale);

    // Sparse Q8_0 paged attention with inline dequantization: same layout and
    // contract as encode_gather_attention, except k_pages / v_pages hold Q8_0
    // blocks (34 bytes per 32 elements: half scale + 32 int8 quants).
    // When n_q_tokens == 1, n_splits > 1, and split_partials != nullptr,
    // selected blocks are partitioned across n_splits threadgroups and merged
    // via si_gather_combine. split_partials must hold
    // n_splits * n_q_heads * (d_head + 2) floats.
    void encode_gather_attention_q8_0(void* cmd_buf,
                                      const void* q_f16,
                                      std::size_t q_offset,
                                      const void* k_pages,
                                      const void* v_pages,
                                      const void* page_table,
                                      const void* selection_u32,
                                      std::size_t selection_offset,
                                      void* out_f16,
                                      std::size_t out_offset,
                                      std::uint32_t q_start_pos,
                                      std::uint32_t n_q_tokens,
                                      std::uint32_t kv_len,
                                      std::uint32_t sel_count,
                                      std::uint32_t compress_ratio,
                                      std::uint32_t top_k,
                                      std::uint32_t n_q_heads,
                                      std::uint32_t n_kv_heads,
                                      std::uint32_t d_head,
                                      std::uint32_t page_tokens,
                                      float attn_scale,
                                      void* split_partials = nullptr,
                                      std::uint32_t n_splits = 1);

    void encode_gather_attention_q4_0(void* cmd_buf,
                                      const void* q_f16,
                                      std::size_t q_offset,
                                      const void* k_pages,
                                      const void* v_pages,
                                      const void* page_table,
                                      const void* selection_u32,
                                      std::size_t selection_offset,
                                      void* out_f16,
                                      std::size_t out_offset,
                                      std::uint32_t q_start_pos,
                                      std::uint32_t n_q_tokens,
                                      std::uint32_t kv_len,
                                      std::uint32_t sel_count,
                                      std::uint32_t compress_ratio,
                                      std::uint32_t top_k,
                                      std::uint32_t n_q_heads,
                                      std::uint32_t n_kv_heads,
                                      std::uint32_t d_head,
                                      std::uint32_t page_tokens,
                                      float attn_scale,
                                      void* split_partials = nullptr,
                                      std::uint32_t n_splits = 1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace m1infer::metal
