#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/gemma4_runner.hpp>
#include <m1infer/core/hidden_state_tap.hpp>
#include <m1infer/core/joined_phase_sampler.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp> // WarmPrefillOptions / WarmPrefillResult
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/shared_event_sync.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace m1infer::core {

struct Gemma4MoeRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    // Deferred-miss decode (#123): one command buffer per decode token, with
    // the miss path replayed only when the GPU-written miss flags say so. It
    // is only attempted while the Expert Cache is predicted to hold every
    // routed expert; otherwise the classic per-layer path (which streams just
    // the missing experts) runs instead of paying twice (#127).
    bool deferred_miss_decode = true;
    // Consecutive miss-free decode tokens required before the optimistic pass
    // is attempted. 0 forces it on every token.
    std::uint32_t min_miss_free_tokens = 3;
    // Decode expert-I/O pipeline (#159): keep the miss command buffer open and
    // let the GPU wait on the expert-load shared event at first use, deferring
    // the host's batch wait to the next ring-side reuse. Disabling it restores
    // the blocking per-layer miss path (used by the bitwise A/B test).
    bool pipeline_expert_io = true;
    // Admit speculative verify_batch misses into the Expert Cache and pipeline
    // warm/miss command buffers through the Mode-B path. When false, verify_batch
    // uses the read-only staging-ring wave path without mutating the cache.
    bool verify_admit_cache = true;
};

// End-to-end Expert-Streamed Gemma-4-26B-A4B (gemma4 MoE) runner: pinned
// dense layers (attention + shared GeGLU branch + router + norms) plus
// two-mode NVMe expert streaming through the Expert Cache and Prefill
// Staging Ring. Per-layer FFN follows llama.cpp's gemma4 MoE graph:
//   shared  = post_ffw_norm_1(GeGLU_dense(ffn_norm(attn_out)))
//   moe_in  = pre_ffw_norm_2(attn_out); routed experts on moe_in
//   router  = ffn_gate_inp(rms_no_weight(attn_out) * gate_inp_scale / sqrt(d))
//   moe     = post_ffw_norm_2(experts(moe_in) * down_exps_scale)
//   out     = attn_out + post_ffw_norm(shared + moe), then layer scale
class Gemma4MoeRunner {
public:
    Gemma4MoeRunner(const ExpertStreamedModelPool& pool, const Gemma4Config& cfg,
                    MemoryLedger* ledger, const Gemma4MoeRunnerOptions& opts = {});
    ~Gemma4MoeRunner();

    Gemma4MoeRunner(const Gemma4MoeRunner&) = delete;
    Gemma4MoeRunner& operator=(const Gemma4MoeRunner&) = delete;

    const Gemma4Config& config() const { return cfg_; }
    std::uint32_t max_chunk_tokens() const { return max_chunk_tokens_; }
    void set_max_chunk_tokens(std::uint32_t chunk_tokens);
    // Lifecycle hooks used by the shared Warm Prefix Turn (warm_turn.hpp).
    std::uint32_t vocab_size() const { return cfg_.vocab_size; }
    void run_lm_head_wait(std::uint32_t token_row_idx);
    const float* logits_ptr() const;
    std::uint64_t scratch_reserved_bytes() const { return scratch_reserved_; }
    void* scratch_heap() const { return scratch_.native_heap(); }
    void* hidden_buffer() const { return scratch_.native_buffer(); }
    std::size_t hidden_offset() const { return off_hidden_; }
    const ExpertCache::Stats& expert_cache_stats() const { return pool_->expert_cache().stats(); }
    // Decode tokens discarded because a routed expert was non-resident (#123).
    std::uint32_t deferred_miss_fallbacks() const { return deferred_miss_fallbacks_; }
    // Decode tokens that took the optimistic single-command-buffer pass.
    std::uint32_t deferred_miss_passes() const { return deferred_miss_passes_; }
    // Expert-I/O pipeline bookkeeping (#159): every drain of a submitted load
    // batch, and how often that drain had to block (the batch's shared event
    // had not been consumed by the GPU yet). In the pipelined miss path the
    // GPU is the only waiter, so blocking drains stay at zero.
    std::uint64_t io_drains() const { return io_drains_; }
    std::uint64_t io_blocking_drains() const { return io_blocking_drains_; }
    // Medium Mode-B split-wave dispatches (#387): layers where cached hits
    // ran in Wave 1 while misses streamed in Wave 2 via MTLSharedEvent.
    std::uint64_t mode_b_split_wave_dispatches() const { return mode_b_split_wave_dispatches_; }

    ActivePrefixState create_prefix_state(
        std::uint32_t max_seq_len,
        metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;

    PrefillStats prefill(std::span<const std::int32_t> tokens, ActivePrefixState& state,
                         std::uint32_t start_pos = 0);

    WarmPrefillResult prefill_warm(std::span<const std::int32_t> tokens, Gemma4PrefixPool& pool,
                                   ActivePrefixState& state, const WarmPrefillOptions& opts = {});

    std::span<const metal::TopKCandidate> decode_step(std::int32_t token_id, std::uint32_t pos,
                                                      ActivePrefixState& state,
                                                      std::uint32_t top_k = 256);

    // Batched K+1-row verification seam (ticket #394). Forwards 1..5 rows in
    // one pass, streaming the deduplicated union of routed experts per layer
    // once through the staging ring (no Expert Cache pollution) and returning
    // per-row greedy predictions plus the post-final-norm h_nextn rows.
    // Per-row logits stay resident for topk_verify_rows() / verify_logits_row().
    Gemma4VerifyResult verify_batch(std::span<const std::int32_t> tokens,
                                    ActivePrefixState& state,
                                    std::uint32_t start_pos);
    std::vector<metal::TopKCandidate> topk_verify_rows(std::uint32_t n_rows,
                                                       std::uint32_t top_k = 1);
    std::vector<float> verify_logits_row(std::uint32_t row) const;
    std::uint64_t verify_command_buffers() const { return verify_command_buffers_; }
    // Sum across layers of distinct routed experts in the last verify step.
    std::uint64_t last_verify_union_unique() const { return last_verify_union_unique_; }

    // Post-final-norm hidden row (F16, d_model) of the last evaluated token.
    std::vector<std::uint16_t> last_h_nextn_f16() const;
    // Target token embedding slice (assistant & DFlash 2 embed tokens with it).
    const TensorSlice& target_embedding() const { return token_embd_; }
    // Target output projection (lm_head) slice; falls back to tied token_embd_.
    const TensorSlice& output_weight_slice() const noexcept { return output_weight_; }
    void set_verify_admit_cache(bool admit) noexcept { verify_admit_cache_ = admit; }
    bool verify_admit_cache() const noexcept { return verify_admit_cache_; }
    // Admits experts routed by accepted verify rows [0, accepted_tokens) into the
    // Expert Cache without admitting rejected draft-row experts.
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens);
    std::uint32_t verify_routed_tokens() const noexcept { return verify_routed_tokens_; }
    const std::vector<std::uint32_t>& verify_routed_ids(std::uint32_t layer) const;
    static constexpr std::uint32_t max_verify_rows() noexcept { return kMaxVerifyRows; }

    // Optional verifier hidden-state tap buffer for DFlash 2 drafting (#399).
    // When unset (nullptr), output is bit-identical and zero allocation or
    // extra Metal dispatch is incurred.
    void set_hidden_state_tap(HiddenStateTap* tap) noexcept { hidden_tap_ = tap; }
    HiddenStateTap* hidden_state_tap() const noexcept { return hidden_tap_; }
    // Discard unaccepted tap entries in lockstep with KV Page truncation.
    void rollback_hidden_taps(std::uint32_t new_seq_len) noexcept;
    // Mark tap history unavailable (e.g. after a Prefix Store restore or turn
    // boundary). Subsequent drafting should call reseed_hidden_taps_if_needed().
    void invalidate_hidden_taps() noexcept;
    // If a tap is configured and its history is unavailable, run one
    // single-token decode step at `anchor_pos` to re-seed anchor taps.
    // Returns true if a re-seed step ran, false if taps were already valid.
    bool reseed_hidden_taps_if_needed(std::int32_t anchor_token, std::uint32_t anchor_pos,
                                      ActivePrefixState& state, std::uint32_t top_k = 1);

    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ActivePrefixState& state, std::uint32_t start_pos = 0);

    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Gemma4PrefixPool& pool, ActivePrefixState& state,
                                            const WarmPrefillOptions& opts = {},
                                            WarmPrefillResult* out_result = nullptr);

private:
    struct LayerView {
        std::uint32_t layer_idx = 0;
        TensorSlice attn_norm;
        TensorSlice post_attention_norm;
        TensorSlice ffn_norm;
        TensorSlice post_ffw_norm;
        TensorSlice post_ffw_norm_1;
        TensorSlice post_ffw_norm_2;
        TensorSlice pre_ffw_norm_2;
        TensorSlice attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
        bool has_attn_v = false;
        // Dense (shared) GeGLU branch.
        TensorSlice ffn_gate, ffn_up, ffn_down;
        // Router.
        TensorSlice router;       // ffn_gate_inp.weight [d_model, n_experts]
        TensorSlice router_scale; // ffn_gate_inp.scale [d_model]
        // Per-expert down scale (optional).
        TensorSlice down_scale;
        bool has_down_scale = false;
        float layer_output_scale = 1.0f;
        bool has_layer_output_scale = false;
        // Per-layer expert slot layout / quants (from the streamed pool).
        ExpertLayerLayout expert_layout;
    };

    PrefillStageResult run_layer_stage(void* cmd_buf, const ActivationChunk& activation_chunk,
                                       std::uint32_t layer_idx,
                                       ActivePrefixState& active_prefix_state);

    struct ModeAPrefetch {
        bool active = false;
        std::uint32_t layer = 0;
        std::uint32_t side = 0;
        std::uint64_t event_value = 0;
        ExpertStreamer::Batch batch;
        std::vector<std::int32_t> ring_slot_of;
    };
    ModeAPrefetch maybe_prefetch(std::uint32_t layer, std::uint32_t side);

    // Per-layer router buffers for the deferred-miss single-command-buffer
    // pass (#123); the classic path shares one set with a ping-pong table.
    struct RouterBuffers {
        std::size_t slot_table = 0;
        std::size_t topk_ids = 0;
        std::size_t topk_weights = 0;
        std::size_t topk_slots = 0;
        std::size_t miss_flag = 0;
    };

    void run_lm_head(void* cmd_buf, std::uint32_t token_row_idx);
    void run_verify_lm_head(void* cmd_buf, std::uint32_t rows);
    void run_attn_phase(void* cmd_buf, const LayerView& lw, ActivePrefixState& state,
                        const ActivationChunk& act);
    void encode_hidden_tap_copy(void* enc, std::uint32_t layer_idx, std::uint32_t chunk_n);
    void run_dense_branch(void* cmd_buf, const LayerView& lw, std::uint32_t tokens,
                          bool prefill_math);
    void build_slot_table_from_cache(std::uint32_t layer, std::size_t table_off);
    bool all_experts_resident() const;
    RouterBuffers classic_router_buffers(std::uint32_t layer) const;
    RouterBuffers deferred_router_buffers(std::uint32_t layer) const;
    std::span<const metal::TopKCandidate> decode_step_deferred_miss(std::int32_t token_id,
                                                                    std::uint32_t pos,
                                                                    ActivePrefixState& state,
                                                                    std::uint32_t top_k);
    void run_chunk(std::uint32_t chunk_tokens, std::uint32_t start_pos, ActivePrefixState& state,
                   bool flush_tail, bool prefill_math);
    struct ExpertLoadItem {
        std::uint32_t expert_id = 0;
        std::uint32_t pool_id = 0; // 0 = Expert Cache, 1 = Prefill Staging Ring
        std::uint32_t slot_index = 0;
    };
    ExpertStreamer::Batch submit_expert_loads(std::uint32_t layer,
                                              const std::vector<ExpertLoadItem>& items,
                                              std::uint32_t ring_side);
    std::uint32_t map_staging_slot(std::uint32_t ring_side, std::uint32_t local_slot) const {
        return elastic_staging_.active()
                   ? elastic_staging_.physical_slot(ring_side, local_slot)
                   : local_slot;
    }
    std::uint32_t active_staging_slots_per_side() const {
        return elastic_staging_.active()
                   ? elastic_staging_.slots_per_side()
                   : pool_->budget().staging_slots_per_side;
    }
    std::size_t active_ring_side_offset(std::uint32_t ring_side) const {
        return pool_->elastic_staging()
                   ? 0u
                   : static_cast<std::size_t>(ring_side) *
                         pool_->budget().staging_slots_per_side * pool_->slot_stride_bytes();
    }

    Gemma4Config cfg_;
    const ExpertStreamedModelPool* pool_ = nullptr;
    MemoryLedger* ledger_ = nullptr;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;
    metal::MoEKernels moe_kernels_;
    metal::SharedEventSync shared_event_;

    std::vector<LayerView> layers_;
    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice output_weight_;
    // Global-layer proportional RoPE factors (rope_freqs.weight), if present.
    TensorSlice rope_freqs_;
    ModeAPrefetch cur_prefetch_;
    ExpertCache::ElasticStagingScope elastic_staging_;
    bool pipeline_warm_cb_ = false;
    void* pending_warm_cmd_ = nullptr;
    // #163: pins for the command buffer left open in pending_warm_cmd_. They
    // stay held until that buffer completes.
    std::optional<ExpertCache::DispatchScope> pending_dispatch_scope_;
    // When set, pending_warm_cmd_'s compute encoder is still open: the next
    // layer continues it (after a same-encoder memory barrier) instead of
    // starting a new command buffer.
    void* pending_warm_enc_ = nullptr;
    // Per-phase GPU timestamps of the joined command buffer (ticket #221).
    // Inert unless M1INFER_STAGE_PROFILE is set and the device can sample at
    // compute-pass boundaries.
    JoinedPhaseSampler phase_sampler_;
    // Expert-I/O pipeline (#159): the miss path's load batch is submitted and
    // its completion is awaited on the GPU (MTLSharedEvent) at first use, so
    // the host keeps encoding instead of blocking per layer. The batch is
    // drained before its staging-ring side is reused or at the token tail.
    ExpertStreamer::Batch pending_io_batch_;
    bool pending_io_ = false;
    std::uint64_t io_drains_ = 0;
    std::uint64_t io_blocking_drains_ = 0;
    std::uint64_t mode_b_split_wave_dispatches_ = 0;
    bool pipeline_expert_io_ = true;
    void drain_pending_io();

    std::uint32_t max_chunk_tokens_ = kDefaultPrefillChunkTokens;
    std::uint32_t allocated_max_chunk_tokens_ = kDefaultPrefillChunkTokens;

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    std::size_t off_hidden_ = 0, off_norm_ = 0, off_zero_ = 0, off_q_ = 0, off_k_ = 0, off_v_ = 0,
        off_attn_out_ = 0, off_logits_ = 0, off_topk_scratch_ = 0, off_token_ids_ = 0,
        off_router_logits_ = 0, off_ffn_gate_ = 0, off_ffn_up_ = 0, off_shared_out_ = 0,
        off_moe_in_ = 0, off_moe_out_ = 0, off_moe_out2_ = 0, off_moe_scratch_ = 0,
        off_topk_ids_ = 0, off_topk_weights_ = 0, off_slot_table_ = 0, off_wave2_slot_table_ = 0,
        off_wave_ids_ = 0, off_wave_weights_ = 0, off_prefill_wave_ids_ = 0,
        off_prefill_wave2_ids_ = 0, off_router_candidates_ = 0, off_topk_slots_ = 0,
        off_miss_flag_ = 0;
    // Deferred-miss decode per-layer buffers (#123).
    std::size_t off_layer_slot_tables_ = 0, off_layer_topk_ids_ = 0, off_layer_topk_weights_ = 0,
                off_layer_miss_flags_ = 0;
    std::size_t off_topk_out_[2] = {0, 0};
    // Verify-only scratch (up to 16 rows for DFlash 2 block sizes):
    // post-final-norm h rows, per-row FP32 logits, and per-row top-k candidates.
    std::size_t off_verify_h_ = 0;
    std::size_t off_verify_logits_ = 0;
    std::size_t off_verify_topk_ = 0;
    static constexpr std::uint32_t kMaxVerifyRows = 16u;

    bool deferred_miss_decode_ = true;
    std::uint32_t min_miss_free_tokens_ = 3;
    std::uint32_t miss_free_streak_ = 0;
    // Set while encode_deferred_miss_token() drives one layer of the single
    // command buffer pass; run_layer_stage_impl then skips its usual pipeline.
    bool optimistic_layer_ = false;
    std::uint32_t deferred_miss_passes_ = 0;
    std::uint32_t deferred_miss_fallbacks_ = 0;

    std::uint32_t decode_slot_ = 0;
    bool verify_mode_ = false;
    bool verify_admit_cache_ = true;
    std::uint64_t verify_command_buffers_ = 0;
    std::uint64_t last_verify_union_unique_ = 0;
    std::uint64_t verify_union_accum_ = 0;
    std::uint32_t verify_rows_ = 0;
    std::uint32_t verify_routed_tokens_ = 0;
    std::vector<std::vector<std::uint32_t>> verify_routed_ids_;
    bool last_h_in_verify_ = false;
    std::uint32_t last_hidden_rows_ = 1;
    std::uint32_t last_hidden_row_ = 0;

    HiddenStateTap* hidden_tap_ = nullptr;
    bool capture_tap_ = false;
};

} // namespace m1infer::core
