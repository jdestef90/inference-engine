#pragma once

#include <m1infer/core/expert_streamed.hpp>
#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/joined_phase_sampler.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>
#include <m1infer/core/prefix_cache.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen35_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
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

// Optional target hidden-state tap buffer for DFlash 2 drafting (#321).
// Stores FP16 layer outputs laid out contiguously as:
//   [num_taps, max_tokens, d_model]
// (row-major; tap index follows the order of `target_layer_ids`).
//
// Either caller-supplied (attach_external) or optionally allocated as a
// MemoryLedger-tracked ZeroCopyBuffer (allocate). When unset (nullptr) on
// Qwen35MoeRunner, there is zero allocation, zero extra Metal dispatch, and
// identical runner output.
class HiddenStateTap {
public:
    HiddenStateTap() = default;
    ~HiddenStateTap();

    HiddenStateTap(const HiddenStateTap&) = delete;
    HiddenStateTap& operator=(const HiddenStateTap&) = delete;
    HiddenStateTap(HiddenStateTap&& other) noexcept;
    HiddenStateTap& operator=(HiddenStateTap&& other) noexcept;

    // Configures and allocates a MemoryLedger-tracked ZeroCopyBuffer under
    // LedgerCategory::Scratch sized for [target_layer_ids.size(), max_tokens, d_model] FP16.
    void allocate(MemoryLedger* ledger, std::span<const std::uint32_t> target_layer_ids,
                  std::uint32_t max_tokens, std::uint32_t d_model);

    // Configures using a caller-supplied FP16 unified-memory buffer (e.g. owned
    // by DFlash2Runner). `byte_capacity` must be >= required_bytes().
    void attach_external(std::span<const std::uint32_t> target_layer_ids,
                         std::uint32_t max_tokens, std::uint32_t d_model,
                         void* mtl_buffer, std::uint16_t* host_ptr,
                         std::size_t byte_offset, std::size_t byte_capacity);

    void release();

    static std::size_t required_bytes(std::size_t num_taps, std::uint32_t max_tokens,
                                      std::uint32_t d_model);

    bool configured() const noexcept { return mtl_buffer_ != nullptr && !layer_ids_.empty(); }
    std::span<const std::uint32_t> layer_ids() const noexcept { return layer_ids_; }
    std::size_t num_taps() const noexcept { return layer_ids_.size(); }
    std::uint32_t max_tokens() const noexcept { return max_tokens_; }
    std::uint32_t d_model() const noexcept { return d_model_; }
    std::uint32_t captured_tokens() const noexcept { return captured_tokens_; }
    std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t total_bytes() const noexcept {
        return required_bytes(layer_ids_.size(), max_tokens_, d_model_);
    }

    // Returns tap index [0, num_taps()) if `layer_idx` is configured, else -1.
    std::int32_t tap_index(std::uint32_t layer_idx) const noexcept;

    // Backing buffer access for direct GPU consumption (e.g. DFlash2Runner fc).
    void* mtl_buffer() const noexcept { return mtl_buffer_; }
    std::size_t byte_offset() const noexcept { return byte_offset_; }
    std::size_t tap_byte_offset(std::uint32_t tap_idx) const noexcept;

    // Host readback helpers (valid after runner wait completes).
    const std::uint16_t* layer_ptr_f16(std::uint32_t tap_idx) const;
    std::uint16_t* mutable_layer_ptr_f16(std::uint32_t tap_idx);
    std::span<const std::uint16_t> row_f16(std::uint32_t tap_idx, std::uint32_t token_row) const;
    std::vector<float> row_f32(std::uint32_t tap_idx, std::uint32_t token_row) const;

    // Updated by Qwen35MoeRunner at the end of a captured forward pass.
    void set_captured_tokens(std::uint32_t n) noexcept { captured_tokens_ = n; }

private:
    void set_layer_ids(std::span<const std::uint32_t> target_layer_ids);

    MemoryLedger* ledger_ = nullptr;
    metal::ZeroCopyBuffer owned_buf_;
    std::uint64_t reserved_bytes_ = 0;

    void* mtl_buffer_ = nullptr;
    std::uint16_t* host_ptr_ = nullptr;
    std::size_t byte_offset_ = 0;
    std::uint32_t max_tokens_ = 0;
    std::uint32_t d_model_ = 0;
    std::uint32_t captured_tokens_ = 0;

    std::vector<std::uint32_t> layer_ids_;
    std::vector<std::int32_t> layer_to_tap_;
};

struct Qwen35MoeRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    std::uint32_t max_chunk_tokens = kDefaultPrefillChunkTokens;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    // Deferred-miss decode (#123): encode a whole decode token into one
    // command buffer, resolving routed experts on the GPU. It is only worth
    // attempting while the Expert Cache is predicted to hold every routed
    // expert: a miss cannot be repaired inside the command buffer, so the
    // token would be replayed through the classic path and the optimistic
    // work wasted (#127). The runner therefore stays on the classic per-layer
    // path (which streams only the missing experts) until either every expert
    // is resident or `min_miss_free_tokens` consecutive decode tokens have
    // run without a miss. Warm decode is then one wait per token.
    bool deferred_miss_decode = true;
    // Consecutive miss-free decode tokens required before the optimistic
    // single-command-buffer pass is attempted. 0 forces the attempt on every
    // token, which the forced-miss correctness test uses to exercise the
    // replay-and-load fallback.
    std::uint32_t min_miss_free_tokens = 3;
    // Decode expert-I/O pipeline (#159): keep the miss command buffer open and
    // let the GPU wait on the expert-load shared event at first use, deferring
    // the host's batch wait to the next ring-side reuse. Disabling it restores
    // the blocking per-layer miss path (used by the bitwise A/B test).
    bool pipeline_expert_io = true;
    // Opt-in decode-only MoE active-expert pruning (Spec #274 / #311).
    // Default keeps full k_train (lossless, zero output change).
    MoeTopKConfig moe_topk;
};

// End-to-end Expert-Streamed Qwen3.6-35B-A3B (qwen35moe) runner: pinned
// dense layers plus two-mode NVMe expert streaming through the Expert
// Cache and Prefill Staging Ring.
class Qwen35MoeRunner {
public:
    Qwen35MoeRunner(const ExpertStreamedModelPool& pool, const Qwen35Config& cfg,
                    MemoryLedger* ledger, const Qwen35MoeRunnerOptions& opts = {});
    ~Qwen35MoeRunner();

    Qwen35MoeRunner(const Qwen35MoeRunner&) = delete;
    Qwen35MoeRunner& operator=(const Qwen35MoeRunner&) = delete;

    const Qwen35Config& config() const { return cfg_; }
    // Per-layer expert slot layout + quant types (finding #3: layers may
    // differ; dispatch uses these, never the first layer's extents).
    const ExpertLayerLayout& layer_expert_layout(std::uint32_t layer) const {
        return layers_.at(layer).expert_layout;
    }
    std::uint32_t max_chunk_tokens() const { return max_chunk_tokens_; }
    void set_max_chunk_tokens(std::uint32_t chunk_tokens);
    // Lifecycle hooks used by the shared Warm Prefix Turn (warm_turn.hpp).
    std::uint32_t vocab_size() const { return cfg_.vocab_size; }
    void run_lm_head_wait(std::uint32_t token_row_idx);
    // Batched LM head + GPU top-k across hidden rows [0..n_rows-1] in a
    // single command buffer (reads output.weight once instead of n_rows times).
    std::vector<metal::TopKCandidate> topk_verify_rows(std::uint32_t n_rows,
                                                       std::uint32_t top_k);
    std::vector<std::int32_t> greedy_verify_rows(std::uint32_t n_rows);
    const float* logits_ptr() const;
    std::uint64_t scratch_reserved_bytes() const { return scratch_reserved_; }
    void* scratch_heap() const { return scratch_.native_heap(); }
    void* hidden_buffer() const { return scratch_.native_buffer(); }
    std::size_t hidden_offset() const { return off_hidden_; }
    const ExpertCache::Stats& expert_cache_stats() const { return pool_->expert_cache().stats(); }
    // Number of decode tokens whose optimistic single-command-buffer pass was
    // discarded because a routed expert was non-resident (#123). Zero on a
    // fully warm decode; the fallback re-runs the token through the classic
    // per-layer miss path.
    std::uint32_t deferred_miss_fallbacks() const { return deferred_miss_fallbacks_; }
    // Number of decode tokens that took the optimistic single-command-buffer
    // pass (whether or not it later fell back). The miss-heavy steady-state
    // test asserts this stays at zero when the cache cannot hold the working
    // set, i.e. the deferred path is never attempted where it cannot pay.
    std::uint32_t deferred_miss_passes() const { return deferred_miss_passes_; }
    // Expert-I/O pipeline bookkeeping (#159): every drain of a submitted load
    // batch, and how often that drain had to block (the batch's shared event
    // had not been consumed by the GPU yet). In the pipelined miss path the
    // GPU is the only waiter, so blocking drains stay at zero.
    std::uint64_t io_drains() const { return io_drains_; }
    std::uint64_t io_blocking_drains() const { return io_blocking_drains_; }
    // Number of medium/multi-token Mode-B miss layers that overlapped Wave 1
    // cached routed experts with Wave 2 async streaming/repacking (#363).
    std::uint64_t mode_b_split_wave_dispatches() const { return mode_b_split_wave_dispatches_; }
    // Number of Mode-A gather-GEMM dispatches using SoA vs AoS Prefill Staging
    // Ring layout (#373).
    std::uint64_t mode_a_staging_soa_dispatches() const noexcept {
        return mode_a_staging_soa_dispatches_;
    }
    std::uint64_t mode_a_staging_aos_dispatches() const noexcept {
        return mode_a_staging_aos_dispatches_;
    }

    // Shared speculative-verify GDN rollback seam (#239).
    // Lazily allocated: 0 bytes and 0 decode overhead when inactive.
    GdnRollbackSnapshot& rollback_snapshot() { return rollback_snapshot_; }
    const GdnRollbackSnapshot& rollback_snapshot() const { return rollback_snapshot_; }

    // Bounded ReplaySSM-style GDN-input rollback seam (#303, <= 6 MiB).
    // Lazily allocated: 0 bytes and 0 decode overhead when inactive.
    GdnReplayRollback& replay_rollback() { return replay_rollback_; }
    const GdnReplayRollback& replay_rollback() const { return replay_rollback_; }

    // Optional hidden-state tap hook for DFlash 2 drafting (#321).
    // Pass nullptr to detach (zero overhead, zero allocation).
    void set_hidden_state_tap(HiddenStateTap* tap) noexcept { hidden_tap_ = tap; }
    HiddenStateTap* hidden_state_tap() const noexcept { return hidden_tap_; }

    // Borrowed read-only slices for zero-duplicate-VRAM companion drafters (#324).
    const TensorSlice& token_embd_slice() const noexcept { return token_embd_; }
    const TensorSlice& output_weight_slice() const noexcept { return output_weight_; }

    ActivePrefixState create_prefix_state(
        std::uint32_t max_seq_len,
        metal::KvQuantType kv_type = metal::KvQuantType::Q8_0) const;

    PrefillStats prefill(std::span<const std::int32_t> tokens, ActivePrefixState& state,
                         std::uint32_t start_pos = 0);

    WarmPrefillResult prefill_warm(std::span<const std::int32_t> tokens, Qwen35PrefixPool& pool,
                                   ActivePrefixState& state, const WarmPrefillOptions& opts = {});

    std::span<const metal::TopKCandidate> decode_step(std::int32_t token_id, std::uint32_t pos,
                                                      ActivePrefixState& state,
                                                      std::uint32_t top_k = 256);

    // Batched speculative verify forward (M = K + 1 <= max_chunk_tokens_) at
    // `start_pos` using Mode B decode math (prefill_math=false). Leaves hidden
    // states [0..M-1] in scratch so callers can invoke run_lm_head_wait(row)
    // and logits_ptr() per row with early exit on first rejection.
    // When `no_admit` is true (#302), expert misses stream through the Prefill
    // Staging Ring without mutating the Expert Cache (no inserts, evictions,
    // LRU/frequency updates, or hit/miss stat pollution).
    // When `record_replay` is true (#303/#304), records per-token GDN undo logs
    // and extra FP16 qkv rows into `replay_rollback_` plus routed expert IDs for
    // `admit_accepted_verify_experts(...)`.
    void forward_verify_batch(std::span<const std::int32_t> tokens, std::uint32_t start_pos,
                              ActivePrefixState& state, bool no_admit = false,
                              bool record_replay = false);

    // Executes GdnReplayRollback GPU unwind back to `accepted_tokens` (<= verify_tokens)
    // and trims `state.current_seq_len` in a single command buffer (#303/#304).
    void rollback_replay_to(ActivePrefixState& state, std::uint32_t accepted_tokens);

    // Admits experts routed only by the first `accepted_tokens` rows of the last
    // `forward_verify_batch(..., record_replay=true)` pass (#302/#304).
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens);

    // Admits experts routed by accepted tokens into the Expert Cache using
    // normal residency semantics after a no-admit verify pass (#302).
    std::size_t admit_accepted_experts(std::uint32_t layer,
                                       std::span<const std::uint32_t> expert_ids) {
        return m1infer::core::admit_accepted_experts(pool_->expert_cache(), layer, expert_ids);
    }

    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       ActivePrefixState& state, std::uint32_t start_pos = 0);

    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Qwen35PrefixPool& pool, ActivePrefixState& state,
                                            const WarmPrefillOptions& opts = {},
                                            WarmPrefillResult* out_result = nullptr);

private:
    struct LayerView {
        std::uint32_t layer_idx = 0;
        TensorSlice attn_norm;
        TensorSlice post_attention_norm;
        TensorSlice router;         // ffn_gate_inp [d_model, n_experts]
        TensorSlice shexp_gate_inp; // ffn_gate_inp_shexp [d_model]
        TensorSlice shexp_gate;
        TensorSlice shexp_up;
        TensorSlice shexp_down;
        // SSM
        TensorSlice attn_qkv, attn_gate, ssm_a, ssm_dt_bias, ssm_alpha, ssm_beta, ssm_conv1d,
            ssm_norm, ssm_out;
        // Qwen3-Next packs beta and alpha into one group-interleaved
        // ssm_ba [d_model, 2*n_v_heads] tensor instead.
        TensorSlice ssm_ba;
        // Full attention
        TensorSlice attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
        bool is_full_attention = false;
        ExpertLayerLayout expert_layout;
    };

    PrefillStageResult run_layer_stage(void* cmd_buf, const ActivationChunk& activation_chunk,
                                       std::uint32_t layer_idx,
                                       ActivePrefixState& active_prefix_state);

    struct ModeAPrefetch {
        bool active = false;
        bool is_partial = false;
        std::uint32_t layer = 0;
        std::uint32_t side = 0;
        std::uint64_t event_value = 0;
        ExpertStreamer::Batch batch;
        std::vector<std::int32_t> ring_slot_of;
    };
    ModeAPrefetch maybe_prefetch(std::uint32_t layer, std::uint32_t side,
                                 bool staging_is_soa);

    // Per-layer router buffers. The classic path shares one set (with a
    // ping-pong slot table); deferred-miss decode gives every layer its own
    // so the host can read every layer's ids and miss flag after one wait.
    struct RouterBuffers {
        std::size_t slot_table = 0;
        std::size_t topk_ids = 0;
        std::size_t topk_weights = 0;
        std::size_t topk_slots = 0;
        std::size_t miss_flag = 0;
    };

    void run_lm_head(void* cmd_buf, std::uint32_t token_row_idx);
    void run_attn_phase(void* cmd_buf, const LayerView& lw, ActivePrefixState& state,
                        const ActivationChunk& act, bool gpu_router, const RouterBuffers& rb,
                        std::uint32_t check_active_k = 0u);
    void run_shared_expert(void* cmd_buf, const LayerView& lw, std::uint32_t tokens,
                           bool prefill_math = false);
    void encode_layer_moe(void* cmd, const LayerView& lw, std::uint32_t token_begin,
                          std::uint32_t token_count, std::uint32_t topk, std::size_t ids_off,
                          std::size_t weights_off, std::size_t moe_out_off,
                          std::uint32_t ring_side, std::size_t slot_table_off,
                          std::size_t slots_off, bool force_prefill = false,
                          bool out_is_f16 = true, bool staging_is_soa = false);
    void encode_residual_adds(void* cmd, std::uint32_t chunk_n, bool add_moe_out,
                              bool add_moe_out2);
    void encode_hidden_tap_copy(void* enc, std::uint32_t layer_idx, std::uint32_t chunk_n);
    void build_slot_table_from_cache(std::uint32_t layer, std::size_t table_off);
    bool all_experts_resident() const;
    RouterBuffers classic_router_buffers(std::uint32_t layer) const;
    RouterBuffers deferred_router_buffers(std::uint32_t layer) const;
    void snapshot_ssm_state(const ActivePrefixState& state);
    void restore_ssm_state(ActivePrefixState& state);
    std::span<const metal::TopKCandidate> decode_step_deferred_miss(std::int32_t token_id,
                                                                    std::uint32_t pos,
                                                                    ActivePrefixState& state,
                                                                    std::uint32_t top_k,
                                                                    bool provably_warm);
    void run_chunk(std::uint32_t chunk_tokens, std::uint32_t start_pos, ActivePrefixState& state,
                   bool flush_tail = true, bool prefill_math = false, bool no_admit = false,
                   bool record_replay = false, bool capture_tap = true);
    struct ExpertLoadItem {
        std::uint32_t expert_id = 0;
        std::uint32_t pool_id = 0; // 0 = Expert Cache, 1 = Prefill Staging Ring
        std::uint32_t slot_index = 0;
    };
    ExpertStreamer::Batch submit_expert_loads(std::uint32_t layer,
                                              const std::vector<ExpertLoadItem>& items,
                                              std::uint32_t ring_side,
                                              bool high_priority = false,
                                              std::function<void(bool)> on_complete = {});
    ExpertStreamer::Batch submit_mode_a_staging_loads(std::uint32_t layer,
                                                      const std::vector<ExpertLoadItem>& items,
                                                      std::uint32_t ring_side,
                                                      bool high_priority,
                                                      metal::SharedEventSync& event,
                                                      std::uint64_t event_value,
                                                      bool staging_is_soa);

    Qwen35Config cfg_;
    const ExpertStreamedModelPool* pool_ = nullptr;
    MemoryLedger* ledger_ = nullptr;
    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;
    metal::GatedDeltaNet gdn_;
    metal::MoEKernels moe_kernels_;
    metal::SharedEventSync shared_event_;
    // Separate monotonic event for cross-layer Mode-A prefetches so a
    // high-priority tail/fallback wave on layer l can never signal a higher
    // value on shared_event_ and prematurely release layer l+1's prefetch wait.
    metal::SharedEventSync prefetch_event_;
    // GPU-to-GPU ordering between Wave 1 (cmd1) and Wave 2 (cmd2) without a
    // blocking CPU wait; scratch_ is backed by an MTLHeap (untracked across
    // command buffers) (#277).
    metal::SharedEventSync wave_sync_event_;

    std::vector<LayerView> layers_;
    TensorSlice token_embd_;
    TensorSlice output_norm_;
    TensorSlice output_weight_;
    ModeAPrefetch cur_prefetch_;
    bool pipeline_warm_cb_ = false;
    bool no_admit_ = false;
    bool record_replay_ = false;
    bool capture_tap_ = true;
    HiddenStateTap* hidden_tap_ = nullptr;
    std::uint32_t verify_routed_tokens_ = 0;
    std::vector<std::vector<std::uint32_t>> verify_routed_ids_;
    void* pending_warm_cmd_ = nullptr;
    // #163: pins for the command buffer left open in pending_warm_cmd_. They
    // stay held until that buffer completes, so admission cannot recycle a slot
    // the deferred dispatch still reads.
    std::optional<ExpertCache::DispatchScope> pending_dispatch_scope_;
    // Expert-I/O pipeline (#159): the miss path's load batch is submitted and
    // its completion is awaited on the GPU (MTLSharedEvent) at first use, so
    // the host keeps encoding instead of blocking per layer. The batch is
    // drained before its staging-ring side is reused or at the token tail.
    ExpertStreamer::Batch pending_io_batch_;
    bool pending_io_ = false;
    std::uint64_t io_drains_ = 0;
    std::uint64_t io_blocking_drains_ = 0;
    std::uint64_t mode_b_split_wave_dispatches_ = 0;
    std::uint64_t mode_a_staging_soa_dispatches_ = 0;
    std::uint64_t mode_a_staging_aos_dispatches_ = 0;
    bool pipeline_expert_io_ = true;
    void drain_prefetch();
    void drain_pending_io();
    std::vector<ExpertStreamer::Batch> pending_admit_batches_;
    void drain_pending_admits();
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
    ExpertCache::ElasticStagingScope elastic_staging_;
    // When set, pending_warm_cmd_'s compute encoder is still open: the next
    // layer continues it (after a same-encoder memory barrier) instead of
    // starting a new command buffer.
    void* pending_warm_enc_ = nullptr;
    // Per-phase GPU timestamps of the joined command buffer (ticket #221).
    // Inert unless M1INFER_STAGE_PROFILE is set and the device can sample at
    // compute-pass boundaries; when active it splits the joined encoder into
    // sampled passes within the same command buffer.
    JoinedPhaseSampler phase_sampler_;

    std::uint32_t max_chunk_tokens_ = kDefaultPrefillChunkTokens;
    std::uint32_t allocated_max_chunk_tokens_ = kDefaultPrefillChunkTokens;

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    GdnRollbackSnapshot rollback_snapshot_;
    GdnReplayRollback replay_rollback_;
    metal::ZeroCopyBuffer wy_scratch_;
    std::uint64_t wy_scratch_reserved_ = 0;
    // Lazily allocated scratch for batched verify LM head (n_rows <= 8).
    metal::ZeroCopyBuffer verify_lm_buf_;
    std::uint32_t verify_lm_cap_rows_ = 0;
    std::uint32_t verify_lm_cap_topk_ = 0;
    std::uint64_t verify_lm_reserved_ = 0;
    std::size_t off_hidden_ = 0, off_norm_ = 0, off_qkv_ = 0, off_q_ = 0, off_gate_ = 0,
        off_k_ = 0, off_v_ = 0, off_alpha_ = 0, off_beta_ = 0, off_attn_out_ = 0, off_logits_ = 0,
        off_topk_scratch_ = 0, off_token_ids_ = 0, off_router_logits_ = 0, off_shexp_scalar_ = 0,
        off_ffn_gate_ = 0, off_ffn_up_ = 0, off_shared_out_ = 0, off_moe_out_ = 0,
        off_moe_out2_ = 0, off_moe_scratch_ = 0, off_topk_ids_ = 0, off_topk_weights_ = 0,
        off_slot_table_ = 0, off_wave2_slot_table_ = 0, off_prefill_wave_ids_ = 0,
        off_prefill_wave2_ids_ = 0, off_router_candidates_ = 0,
        off_topk_slots_ = 0, off_miss_flag_ = 0;
    std::size_t off_wave_ids_[2] = {0, 0};
    std::size_t off_wave_weights_[2] = {0, 0};
    // Deferred-miss decode per-layer buffers (#123).
    std::size_t off_layer_slot_tables_ = 0, off_layer_topk_ids_ = 0, off_layer_topk_weights_ = 0,
                off_layer_miss_flags_ = 0;
    std::size_t off_topk_out_[2] = {0, 0};

    // Host mirror of the Expert Cache's expert->slot map, kept current by a
    // cache slot-change hook. Indexing a layer's slot table is then a memcpy
    // instead of a 256-entry hash lookup per layer per token.
    std::vector<metal::MoEExpertSlot> slot_mirror_;
    std::uint64_t slot_mirror_hook_id_ = 0;

    bool deferred_miss_decode_ = true;
    MoeTopKConfig moe_topk_;
    std::uint32_t min_miss_free_tokens_ = 3;
    // Consecutive decode tokens that ran without a routed-expert miss. The
    // optimistic pass is only attempted once this reaches the threshold (or
    // every expert is resident), so a miss-heavy stream never pays twice.
    std::uint32_t miss_free_streak_ = 0;
    std::uint32_t deferred_miss_passes_ = 0;
    std::uint32_t deferred_miss_fallbacks_ = 0;
    // Pre-token SSM state for the optimistic pass; only captured when a
    // routed expert could actually be non-resident.
    std::vector<std::vector<std::uint8_t>> ssm_snapshot_;

    std::uint32_t decode_slot_ = 0;
};

} // namespace m1infer::core
