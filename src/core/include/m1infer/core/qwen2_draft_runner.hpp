#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

// Strictly draft-only internal runner for Qwen2.5-0.5B-Instruct (qwen2 arch)
// used as an external draft model alongside Expert-Streamed targets (e.g.
// Qwen3-Next-80B-A3B). No standalone serve/chat-template/API model surface.
//
// Shares the target's gpt2/qwen2 tokenizer while masking/rejecting the 4
// mismatched special token IDs (151665-151668) so they are never proposed as
// draft tokens. All weights, scratch, and draft KV pages are accounted for
// in the Memory Ledger (budgeted <= 650 MiB) and released to 0 bytes on unload.

inline constexpr std::uint64_t kQwen2DraftMaxTotalBytes = 650ULL * 1024 * 1024; // 650 MiB

// The 4 special token IDs that differ between Qwen2.5-0.5B-Instruct and
// Qwen3-Next-80B-A3B and must never be proposed as draft tokens.
inline constexpr std::array<std::uint32_t, 4> kQwen2MaskedSpecialTokenIds = {
    151665u, 151666u, 151667u, 151668u,
};

bool is_qwen2_masked_special_token(std::uint32_t token_id) noexcept;
void mask_qwen2_special_logits(std::span<float> logits) noexcept;

struct Qwen2DraftConfig {
    std::uint32_t n_layers = 0;
    std::uint32_t d_model = 0;
    std::uint32_t d_ff = 0;
    std::uint32_t n_q_heads = 0;
    std::uint32_t n_kv_heads = 0;
    std::uint32_t d_head = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t context_length = 0;
    float rms_norm_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    std::uint32_t page_tokens = 256;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;

    static Qwen2DraftConfig from_gguf(const weights::GgufFile& gguf);

    metal::PagedAttentionConfig attn_config() const;
    std::uint64_t kv_bytes_per_page_all_layers() const;
};

struct Qwen2KvTailRollback {
    std::uint32_t old_len = 0;
    std::uint32_t new_len = 0;
    std::uint32_t tokens_rolled_back = 0;
    std::uint32_t first_page = 0;
    std::uint32_t last_page = 0;
};

struct Qwen2DraftKvState {
    struct LayerKv {
        metal::ZeroCopyBuffer k_pages;
        metal::ZeroCopyBuffer v_pages;
    };

    std::vector<LayerKv> layers;
    metal::ZeroCopyBuffer page_table_buf; // uint32_t[max_pages] identity map
    std::uint32_t max_pages = 0;
    std::uint32_t current_seq_len = 0;
    std::uint64_t ledger_reserved_bytes = 0;

    std::uint64_t allocated_bytes() const noexcept;
    void reset() noexcept;
};

// Zeroes KV rows [new_len, state.current_seq_len) in place across KV Page
// boundaries for every layer and truncates state.current_seq_len to new_len.
// Throws std::invalid_argument if new_len > state.current_seq_len.
Qwen2KvTailRollback rollback_qwen2_kv_tail(const Qwen2DraftConfig& cfg,
                                           Qwen2DraftKvState& state,
                                           std::uint32_t new_len);

struct Qwen2DraftRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    std::uint32_t max_chunk_tokens = 256;
    std::uint32_t max_context_tokens = 4096;
    metal::KvQuantType kv_type = metal::KvQuantType::Q8_0;
    std::uint64_t max_total_bytes = kQwen2DraftMaxTotalBytes;
};

struct Qwen2DraftLedgerUsage {
    std::uint64_t weights_bytes = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t kv_bytes = 0;

    std::uint64_t total_bytes() const noexcept {
        return weights_bytes + scratch_bytes + kv_bytes;
    }
};

class Qwen2DraftRunner {
public:
    // Constructs from an already-loaded RamResidentModelPool (weights accounted
    // in `ledger` by the caller's pool) and reserves compact scratch + draft KV
    // pages in `ledger` (if non-null).
    Qwen2DraftRunner(const Qwen2DraftConfig& cfg,
                     const RamResidentModelPool& pool,
                     MemoryLedger* ledger = nullptr,
                     const Qwen2DraftRunnerOptions& opts = {});

    // Convenience loader that reads the GGUF directly into an owned
    // RamResidentModelPool, enforces opts.max_total_bytes, and tracks weights +
    // scratch + draft KV pages in `ledger` so unload() releases all of them
    // to 0 bytes.
    static std::unique_ptr<Qwen2DraftRunner> load(const weights::GgufFile& gguf,
                                                  MemoryLedger& ledger,
                                                  const Qwen2DraftRunnerOptions& opts = {});

    ~Qwen2DraftRunner();

    Qwen2DraftRunner(const Qwen2DraftRunner&) = delete;
    Qwen2DraftRunner& operator=(const Qwen2DraftRunner&) = delete;
    Qwen2DraftRunner(Qwen2DraftRunner&&) = delete;
    Qwen2DraftRunner& operator=(Qwen2DraftRunner&&) = delete;

    const Qwen2DraftConfig& config() const noexcept { return cfg_; }
    const Qwen2DraftKvState& kv_state() const noexcept { return kv_state_; }
    Qwen2DraftKvState& kv_state() noexcept { return kv_state_; }
    std::uint32_t current_seq_len() const noexcept { return kv_state_.current_seq_len; }
    bool is_loaded() const noexcept { return loaded_; }

    Qwen2DraftLedgerUsage ledger_usage() const noexcept;

    // Runs forward over `tokens` starting at current_seq_len(), appends K/V
    // into draft KV pages, advances current_seq_len(), and writes the final
    // token's logits [vocab_size] (with 151665-151668 masked to -inf) into
    // `out_logits`. If `out_logits` is empty, logits are not copied back.
    void forward_logits(std::span<const std::int32_t> tokens,
                        std::span<float> out_logits);

    // Runs forward over `tokens`, advances KV, and returns the greedy argmax
    // next token with 151665-151668 masked out.
    std::int32_t forward_greedy_next(std::span<const std::int32_t> tokens);

    // Generates `steps` greedy draft tokens starting from `first_token`,
    // advancing draft KV on each step. Every proposed token is guaranteed not
    // to be in kQwen2MaskedSpecialTokenIds.
    std::vector<std::int32_t> draft_tokens(std::int32_t first_token,
                                           std::uint32_t steps);

    // Rolls back draft KV tail [new_len, current_seq_len) in place across page
    // boundaries and sets current_seq_len() = new_len.
    Qwen2KvTailRollback rollback_kv(std::uint32_t new_len);

    // Resets logical sequence length to 0 without freeing ledger-backed pages.
    void reset() noexcept;

    // Releases all owned scratch, KV pages, and (when constructed via load())
    // weight pool reservations from the Memory Ledger, dropping usage to 0.
    void unload() noexcept;

private:
    struct LayerWeights {
        TensorSlice attn_norm;
        TensorSlice attn_q;
        TensorSlice attn_q_bias;
        TensorSlice attn_k;
        TensorSlice attn_k_bias;
        TensorSlice attn_v;
        TensorSlice attn_v_bias;
        TensorSlice attn_output;
        TensorSlice ffn_norm;
        TensorSlice ffn_gate;
        TensorSlice ffn_up;
        TensorSlice ffn_down;
        bool has_q_bias = false;
        bool has_k_bias = false;
        bool has_v_bias = false;
    };

    Qwen2DraftRunner(const Qwen2DraftConfig& cfg,
                     std::unique_ptr<RamResidentModelPool> owned_pool,
                     const RamResidentModelPool& pool,
                     MemoryLedger* ledger,
                     const Qwen2DraftRunnerOptions& opts);

    void bind_weights(const RamResidentModelPool& pool);
    void allocate_scratch_and_kv(const Qwen2DraftRunnerOptions& opts);
    void ensure_loaded() const;

    Qwen2DraftConfig cfg_;
    std::unique_ptr<RamResidentModelPool> owned_pool_;
    MemoryLedger* ledger_ = nullptr;
    std::uint64_t weights_reserved_bytes_ = 0;
    std::uint64_t scratch_reserved_bytes_ = 0;
    std::uint64_t kv_reserved_bytes_ = 0;
    std::uint32_t max_chunk_tokens_ = 256;
    bool loaded_ = false;

    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;

    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice lm_head_;
    std::vector<LayerWeights> layers_;

    metal::ScratchHeap scratch_;
    std::size_t off_hidden_ = 0;
    std::size_t off_norm_ = 0;
    std::size_t off_q_ = 0;
    std::size_t off_k_ = 0;
    std::size_t off_v_ = 0;
    std::size_t off_attn_out_ = 0;
    std::size_t off_ffn_gate_ = 0;
    std::size_t off_ffn_up_ = 0;
    std::size_t off_ffn_act_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_token_ids_ = 0;

    Qwen2DraftKvState kv_state_;
};

} // namespace m1infer::core
