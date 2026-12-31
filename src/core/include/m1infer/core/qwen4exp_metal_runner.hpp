#pragma once

#include <m1infer/core/spec_policy.hpp>

#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/core/gdn_rollback.hpp>
#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/core/moe_topk_pruning.hpp>
#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/qwen4exp_attention.hpp>
#include <m1infer/core/qwen4exp_nextn.hpp>
#include <m1infer/core/qwen4exp_prefix.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/core/qwen4exp_ssm.hpp>
#include <m1infer/core/suffix_drafter.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/gated_delta_net.hpp>
#include <m1infer/metal/hyper_connection.hpp>
#include <m1infer/metal/moe_kernels.hpp>
#include <m1infer/metal/paged_attention.hpp>
#include <m1infer/metal/ple.hpp>
#include <m1infer/metal/shared_event_sync.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/sparse_indexer.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace m1infer::core {

class HiddenStateTap;

struct Qwen4ExpMetalRunnerOptions {
    std::string shader_dir;
    bool no_shader_cache = false;
    // Optional engine-owned runtime reused across model unloads/reloads (#282).
    metal::ShaderRuntime* shared_shader_runtime = nullptr;
    // Tokens per trunk call; activation scratch is sized for this once.
    std::uint32_t max_chunk_tokens = 32;
    metal::KvQuantType kv_type = metal::KvQuantType::F16;
    // In-memory Prefix State capacity owned by the runner (KV Pages).
    std::uint32_t prefix_pool_pages = 64;
    std::uint64_t prefix_max_ram_bytes = 0;
    // Hard cap on KV Page backing bytes alone (0 = legacy prefix_max_ram_bytes / 2).
    std::uint64_t prefix_max_kv_bytes = 0;
    std::uint32_t prefix_periodic_checkpoint_interval = 4096;
    std::uint32_t prefix_abort_checkpoint_min_new_tokens = 1024;
    // Optimistic single-submission decode & warm small-M verify chaining (#350).
    // Maintains persistent GPU-readable per-layer expert slot tables updated on
    // Expert Cache admission/eviction so the fused MoE router resolves
    // topk_slots and writes per-token miss flags on the GPU.
    bool deferred_miss_decode = true;
    // Consecutive miss-free decode steps required before attempting the
    // optimistic single-submission path. 0 forces the attempt on every
    // eligible step (used by forced-miss correctness tests).
    std::uint32_t min_miss_free_tokens = 3;
    // Opt-in decode-only MoE active-expert (top-k / top-p) pruning (#274/#355).
    // Default keeps full k_train (lossless, zero output change).
    MoeTopKConfig moe_topk;
};

// Mutable per-request state of the Metal Qwen4 trunk. `prefix` addresses the
// KV Pages of full-attention layers (its own buffers for a standalone run, or
// the runner's Prefix State pool after a Warm Prefix Turn) and owns the strict
// FP32 GatedDeltaNet state of SSM layers; `ple_conv` is the per-PLE-layer
// dilated conv history and `tokens` the ingested sequence the PLE n-gram
// window reads. It survives between calls, so a second call over a populated
// state is a Warm Prefix Turn.
struct Qwen4ExpMetalState {
    // Per full-attention layer Sparse Attention Indexer state: the K cache
    // itself is part of the layer's KV Pages (ActivePrefixState::AttentionLayerKv)
    // plus the last chunk's observable selection outcome. Non-attention layers
    // keep empty entries.
    struct IndexerLayerState {
        std::uint32_t capacity_tokens = 0;
        bool used_sparse = false;
        std::uint32_t n_blocks = 0;
        std::uint32_t selected = 0;
    };

    ActivePrefixState prefix;
    std::vector<std::vector<float>> ple_conv; // per trunk layer, empty when no PLE
    std::vector<std::int32_t> tokens;
    std::vector<IndexerLayerState> indexer; // per trunk layer
    // Hyper-Connection streams of the last evaluated token (F32 copy of the
    // last `streams_` row). A Prefix Checkpoint carries them so a 100% hit can
    // run the LM head without re-evaluating the tip token.
    std::vector<float> last_streams; // [hc*d]

    void reset();
};

// Ledger-accounted paged Metal KV cache for the embedded nextn MTP block (#306).
struct Qwen4ExpNextnMetalState {
    metal::ZeroCopyBuffer k_pages;
    metal::ZeroCopyBuffer v_pages;
    metal::ZeroCopyBuffer page_table_buf;
    std::uint32_t max_seq_len = 0;
    std::uint32_t page_tokens = 256;
    std::uint32_t n_tokens = 0;
    metal::KvQuantType kv_type = metal::KvQuantType::F16;
    MemoryLedger* ledger = nullptr;
    std::uint64_t reserved_bytes = 0;

    Qwen4ExpNextnMetalState() = default;
    ~Qwen4ExpNextnMetalState();
    Qwen4ExpNextnMetalState(Qwen4ExpNextnMetalState&& other) noexcept;
    Qwen4ExpNextnMetalState& operator=(Qwen4ExpNextnMetalState&& other) noexcept;
    Qwen4ExpNextnMetalState(const Qwen4ExpNextnMetalState&) = delete;
    Qwen4ExpNextnMetalState& operator=(const Qwen4ExpNextnMetalState&) = delete;

    void reset() noexcept { n_tokens = 0; }
    void release() noexcept;
};

// Metal Expert-Streamed Qwen4-35B-A3B trunk + Hyper-Connection LM head.
//
// The runner composes the existing kernels and layer classes rather than
// adding new ones:
//   * SSM layers run through Qwen4ExpSsmLayer (Hyper-Connections around
//     GatedDeltaNet and around the routed/shared-expert MoE);
//   * full-attention layers run Hyper-Connection mix -> Qwen4ExpFullAttentionLayer
//     (sublayer contract) -> Hyper-Connection update -> Hyper-Connection mix ->
//     routed/shared-expert MoE -> Hyper-Connection update;
//   * the final Hyper-Connection mixer plus `output.weight` form the LM head.
//
// Routed experts stream from NVMe through the bounded Expert Cache and the
// double-buffered Prefill Staging Ring (no expert set is pinned dense); the
// PLE table is never pinned dense either - its rows are read from storage on
// demand.
class Qwen4ExpMetalRunner {
public:
    Qwen4ExpMetalRunner(const ExpertStreamedModelPool& pool, MemoryLedger* ledger = nullptr,
                        const Qwen4ExpMetalRunnerOptions& opts = {});
    ~Qwen4ExpMetalRunner();

    Qwen4ExpMetalRunner(const Qwen4ExpMetalRunner&) = delete;
    Qwen4ExpMetalRunner& operator=(const Qwen4ExpMetalRunner&) = delete;

    const Qwen4ExpConfig& config() const { return cfg_; }
    const Qwen4ExpWeights& weights() const { return weights_; }
    const ExpertCache::Stats& expert_cache_stats() const { return pool_->expert_cache().stats(); }
    std::uint32_t max_chunk_tokens() const { return max_chunk_tokens_; }
    metal::KvQuantType kv_type() const { return kv_type_; }

    // Memory Ledger accounting introspection (#288).
    std::size_t scratch_heap_bytes() const { return scratch_.size(); }
    std::size_t hc_buffer_count() const { return hc_buffers_.size(); }
    std::size_t indexer_buffer_count() const { return indexer_weight_buffers_.size(); }
    std::size_t ple_owned_weight_bytes() const;
    std::size_t ssm_owned_scratch_bytes() const;
    std::size_t attn_owned_scratch_bytes() const;
    std::size_t gdn_owned_conv_scratch_bytes() const { return gdn_.owned_conv_scratch_bytes(); }
    std::size_t slot_table_gpu_bytes() const { return slot_table_gpu_.size(); }
    std::size_t deferred_router_bytes() const { return deferred_router_buf_.size(); }

    // Deferred-miss chaining observability (#350).
    std::uint32_t deferred_miss_passes() const noexcept { return deferred_miss_passes_; }
    std::uint32_t deferred_miss_fallbacks() const noexcept { return deferred_miss_fallbacks_; }
    // Number of Mode-B miss layers that overlapped Wave 1 cached routed experts
    // with Wave 2 async streaming/repacking via MTLSharedEvent (#364).
    std::uint64_t mode_b_split_wave_dispatches() const noexcept {
        return mode_b_split_wave_dispatches_;
    }
    // Number of Mode-A gather-GEMM dispatches using SoA vs AoS Prefill Staging
    // Ring layout (#373).
    std::uint64_t mode_a_staging_soa_dispatches() const noexcept {
        return mode_a_staging_soa_dispatches_;
    }
    std::uint64_t mode_a_staging_aos_dispatches() const noexcept {
        return mode_a_staging_aos_dispatches_;
    }
    bool all_experts_resident() const;
    const MoeTopKConfig& moe_topk() const noexcept { return moe_topk_; }

    // The Sparse Attention Indexer's gather-attention kernel supports F16,
    // Q8_0, and Q4_0 (inline dequantization) KV Pages.
    bool sparse_indexer_supported() const {
        return cfg_.indexer_head_count > 0 && cfg_.indexer_key_length > 0 &&
               (kv_type_ == metal::KvQuantType::F16 ||
                kv_type_ == metal::KvQuantType::Q8_0 ||
                kv_type_ == metal::KvQuantType::Q4_0);
    }

    // Routes PLE table row reads through `cache` (the bounded, ledger-accounted
    // NVMe stream). When null (the default) rows are read directly from the
    // model file, which stays byte-identical to the uncached path. The cache
    // must outlive the runner and describe the same table geometry.
    void attach_ple_cache(PleTableCache* cache);
    PleTableCache* ple_cache() const { return ple_cache_; }

    // Asynchronous PLE table row gathering (#354). Enabled by default: launches
    // PLE NVMe preads on a dedicated background worker as soon as a chunk's or
    // verify batch's token IDs are known and waits only immediately before each
    // PLE sublayer consumes its rows. Disable to compare against synchronous
    // gathering.
    // Reused flat FP16 PLE prefill staging (#369): ledger reservation held by
    // the staging buffer and its grow-allocation count (steady-state chunks
    // allocate nothing).
    std::size_t ple_prefill_staging_reserved_bytes() const {
        return static_cast<std::size_t>(ple_staging_.ledger_reserved_bytes());
    }
    std::uint64_t ple_prefill_staging_allocations() const { return ple_staging_.allocations(); }
    void set_async_ple_gather(bool enabled) { async_ple_gather_ = enabled; }
    bool async_ple_gather() const { return async_ple_gather_; }
    std::uint64_t async_ple_gather_jobs() const { return async_ple_gather_jobs_; }
    std::uint64_t ple_gather_sync_waits() const { return ple_gather_sync_waits_; }

    Qwen4ExpMetalState create_state(std::uint32_t max_seq_len,
                                    metal::KvQuantType kv_type = metal::KvQuantType::F16) const;

    // Lifecycle hook for the shared Warm Prefix Turn (warm_turn.hpp): points
    // the state's full-attention KV buffers at the owned pool, uploads the
    // branch page table and seeds the token window at `cache_n`.
    void bind_warm_branch(Qwen4ExpMetalState& state,
                          std::span<const std::uint32_t> page_table,
                          std::span<const std::int32_t> tokens,
                          std::uint32_t cache_n);

    // Runs the trunk over `tokens` starting at `start_pos` and returns
    // full-vocabulary FP32 logits for the last token. `state` must already
    // hold exactly `start_pos` tokens: an empty state is a Cold Prefill, a
    // populated one continues it.
    std::vector<float> eval_logits_f32(std::span<const std::int32_t> tokens,
                                       Qwen4ExpMetalState& state, std::uint32_t start_pos = 0);

    // Same trunk evaluation as eval_logits_f32, additionally capturing every
    // evaluated token's post-trunk Hyper-Connection streams ([tokens.size(), hc * d_model]
    // F32, row-major) into `out_token_streams`. Not called by default serve paths.
    std::vector<float> eval_logits_and_streams_f32(std::span<const std::int32_t> tokens,
                                                   Qwen4ExpMetalState& state,
                                                   std::uint32_t start_pos,
                                                   std::vector<float>& out_token_streams);

    // Prefix State owned by this runner: KV Pages on full-attention layers,
    // SSM/PLE Prefix Checkpoints on recurrent layers, branched Warm Prefix
    // Turns, Prefix Store spill/restore, and abort-boundary checkpoints.
    Qwen4ExpPrefixPool& prefix_pool() { return *prefix_pool_; }
    const Qwen4ExpPrefixPool& prefix_pool() const { return *prefix_pool_; }

    // Branched Warm Prefix Turn over `state`: reuses the longest common prefix
    // from the owned pool, restores its SSM/PLE checkpoint, shares KV Pages
    // copy-on-write, and evaluates only the suffix. On abort the completed KV
    // Pages and an AbortBoundary checkpoint are committed.
    Qwen4ExpWarmResult prefill_warm(std::span<const std::int32_t> tokens,
                                    Qwen4ExpMetalState& state,
                                    const Qwen4ExpWarmOptions& opts = {});
    std::vector<float> eval_logits_f32_warm(std::span<const std::int32_t> tokens,
                                            Qwen4ExpMetalState& state,
                                            const Qwen4ExpWarmOptions& opts = {},
                                            Qwen4ExpWarmResult* out_result = nullptr);

    // Decode continuation of a Warm Prefix Turn. `begin_decode` pins the
    // committed branch; each `decode_step` addresses the same page table and
    // allocates a new KV Page through the Prefix Cache when decode crosses a
    // page boundary; `finish_decode` commits the decoded tokens and a Prefix
    // Checkpoint, `abort_decode` preserves completed pages.
    void begin_decode(Qwen4ExpMetalState& state, std::uint64_t branch_id);
    std::vector<float> decode_step(std::int32_t token, Qwen4ExpMetalState& state);
    std::vector<metal::TopKCandidate> decode_step_topk(std::int32_t token,
                                                       Qwen4ExpMetalState& state,
                                                       std::uint32_t top_k = 256u);
    std::vector<metal::TopKCandidate> eval_topk_f32(std::span<const std::int32_t> tokens,
                                                    Qwen4ExpMetalState& state,
                                                    std::uint32_t start_pos = 0,
                                                    std::uint32_t top_k = 256u);
    void finish_decode(Qwen4ExpMetalState& state,
                       CheckpointKind kind = CheckpointKind::TurnTip);
    void abort_decode(Qwen4ExpMetalState& state);

    // Shared speculative-verify GDN + PLE rollback seam (#239).
    // Lazily allocated: 0 bytes and 0 decode overhead when inactive.
    GdnRollbackSnapshot& rollback_snapshot() { return rollback_snapshot_; }
    const GdnRollbackSnapshot& rollback_snapshot() const { return rollback_snapshot_; }

    // Bounded ReplaySSM-style GDN rollback seam (#303/#308).
    // Lazily allocated: 0 bytes and 0 decode overhead when inactive.
    GdnReplayRollback& replay_rollback() { return replay_rollback_; }
    const GdnReplayRollback& replay_rollback() const { return replay_rollback_; }

    // Optional DFlash 2 target hidden-state tap (#325). When unset (nullptr),
    // there is zero allocation, zero extra Metal dispatch, and identical output.
    void set_hidden_state_tap(HiddenStateTap* tap) noexcept { hidden_tap_ = tap; }
    HiddenStateTap* hidden_state_tap() const noexcept { return hidden_tap_; }

    // Controls whether the embedded blk.<nextn> MTP Head may be queried or
    // lazily loaded. Automatically disabled when DFlash 2 is attached (#325)
    // to avoid duplicate draft compute and memory allocations.
    bool nextn_enabled() const noexcept { return nextn_enabled_; }
    void set_nextn_enabled(bool enabled) noexcept { nextn_enabled_ = enabled; }

    // Reads a single token_embd row directly from the pinned in-RAM dense buffer
    // (falls back to weights_.read_rows when token_embd is not pinned).
    void read_token_embd_row_f32(std::int32_t token_id, float* dst) const {
        read_token_embd_row(token_id, dst);
    }

    // Embedded blk.<nextn> MTP Head body on Metal with paged KV reuse (#306).
    // Weights and expert staging scratch are loaded lazily on first use, so
    // non-speculative runs allocate 0 extra bytes. All buffers are tracked
    // under the runner's MemoryLedger.
    bool has_nextn_body() const;
    Qwen4ExpNextnMetalState create_nextn_state(std::uint32_t max_seq_len) const;
    std::vector<float> nextn_forward_streams_metal(
        std::span<const float> h_streams,
        std::span<const float> token_embd,
        std::uint32_t pos,
        Qwen4ExpNextnMetalState& state,
        Qwen4ExpNextnInputFormula formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm);
    std::vector<float> nextn_forward_logits_metal(
        std::span<const float> h_streams,
        std::span<const float> token_embd,
        std::uint32_t pos,
        Qwen4ExpNextnMetalState& state,
        Qwen4ExpNextnInputFormula formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
        std::vector<float>* out_streams = nullptr);
    std::int32_t nextn_predict_top1_metal(
        std::span<const float> h_streams,
        std::span<const float> token_embd,
        std::uint32_t pos,
        Qwen4ExpNextnMetalState& state,
        Qwen4ExpNextnInputFormula formula = Qwen4ExpNextnInputFormula::PerStream_EH_GroupedNorm,
        std::vector<float>* out_streams = nullptr,
        std::vector<float>* out_logits = nullptr);

private:
    friend class Qwen4ExpSpeculativeSession;
    friend class Qwen4ExpHybridSpecSession;
    friend class Qwen4ExpDFlash2TargetAdapter;

    // Speculative-only hooks used by Qwen4ExpSpeculativeSession /
    // Qwen4ExpHybridSpecSession:
    // batched verify + stream capture (optionally with no_admit ring isolation
    // and ReplaySSM undo recording), rollback advance/unwind, direct LM head
    // projection for post-hc_head hidden states, accepted-prefix expert
    // admission with real weight streaming, and decode page pre-allocation.
    void eval_logits_and_streams_batch_f32(std::span<const std::int32_t> tokens,
                                           Qwen4ExpMetalState& state,
                                           std::uint32_t start_pos,
                                           std::vector<float>& out_token_streams,
                                           std::vector<float>& out_logits,
                                           bool no_admit = false,
                                           bool record_replay = false);
    std::vector<std::int32_t> eval_greedy_verify_batch(
        std::span<const std::int32_t> tokens,
        Qwen4ExpMetalState& state,
        std::uint32_t start_pos,
        std::vector<float>& out_token_streams,
        bool no_admit = true,
        bool record_replay = true);
    std::vector<metal::TopKCandidate> eval_topk_verify_batch(
        std::span<const std::int32_t> tokens,
        Qwen4ExpMetalState& state,
        std::uint32_t start_pos,
        std::uint32_t top_k,
        std::vector<float>& out_token_streams,
        bool no_admit = true,
        bool record_replay = true);
    std::span<const float> last_verify_logits_span(std::uint32_t n_rows) const noexcept;
    void eval_chunk_only_f32(std::span<const std::int32_t> tokens,
                             Qwen4ExpMetalState& state,
                             std::uint32_t start_pos);
    void rollback_replay_to(Qwen4ExpMetalState& state, std::uint32_t accepted_tokens);
    std::size_t admit_accepted_verify_experts(std::uint32_t accepted_tokens,
                                              bool allow_bg_reload = true);
    std::vector<float> project_lm_head_from_hidden_f32(
        std::span<const float> hidden_f32);
    void ensure_decode_pages(Qwen4ExpMetalState& state, std::uint32_t end_pos);

    // Points `state`'s full-attention KV buffers at the owned pool's Metal
    // pages and uploads `page_table` for PagedAttention.
    void bind_prefix_state(Qwen4ExpMetalState& state);
    void upload_page_table(Qwen4ExpMetalState& state,
                           std::span<const std::uint32_t> page_table);

    struct LayerView {
        bool is_full_attention = false;
        bool has_ple = false;
        metal::HyperConnectionWeights hc_attn;
        metal::HyperConnectionWeights hc_ffn;
        Qwen4ExpSsmLayerWeights ssm;
        // Sparse Attention Indexer binding, used by full-attention layers.
        Qwen4ExpIndexerWeights indexer;
        // Router + shared expert, used by full-attention layers (SSM layers
        // dispatch them inside Qwen4ExpSsmLayer).
        TensorSlice router;
        TensorSlice shexp_gate_inp;
        TensorSlice shexp_gate;
        TensorSlice shexp_up;
        TensorSlice shexp_down;
        std::size_t slot_table_offset = 0;
        std::size_t deferred_slot_table_offset = 0;
        std::size_t deferred_topk_ids_offset = 0;
        std::size_t deferred_topk_weights_offset = 0;
        std::size_t deferred_topk_slots_offset = 0;
        std::size_t deferred_miss_flag_offset = 0;
    };

    void plan_scratch();
    void load_weights();
    void init_deferred_miss_buffers();
    std::uint32_t static_decode_active_k(std::uint32_t layer, std::uint32_t n_tokens) const;
    bool can_use_deferred_miss(std::uint32_t n_tokens, bool* out_provably_warm) const;
    void snapshot_recurrent_state(const Qwen4ExpMetalState& state);
    void restore_recurrent_state(Qwen4ExpMetalState& state);
    void encode_full_attention_layer_deferred_miss(void* cmd, std::uint32_t layer,
                                                   std::uint32_t n_tokens,
                                                   std::uint32_t start_pos,
                                                   Qwen4ExpMetalState& state,
                                                   std::uint32_t active_k = 0u,
                                                   bool is_open_encoder = false);
    void encode_hidden_tap_in_cmd(void* cmd, std::uint32_t layer_idx, std::uint32_t n_tokens,
                                  bool is_open_encoder = false);
    bool run_chunk_deferred_miss(std::span<const std::int32_t> chunk,
                                 std::uint32_t start_pos,
                                 Qwen4ExpMetalState& state,
                                 bool provably_warm,
                                 std::uint32_t active_k = 0u);
    void read_token_embd_row(std::int32_t token_id, float* dst) const;

    // Expert streaming through the Expert Cache / Prefill Staging Ring.
    struct ExpertLoadItem {
        std::uint32_t expert_id = 0;
        std::uint32_t pool_id = 0; // 0 = Expert Cache, 1 = Prefill Staging Ring
        std::uint32_t slot_index = 0;
    };
    // Resolves `routed` (may contain duplicates) for `layer` into the layer's
    // slot table and starts NVMe loads. In prefill (mode_a) misses go to the
    // staging ring first so a long sweep cannot evict the hot decode set;
    // otherwise misses are admitted into the Expert Cache (ring on overflow).
    void prepare_experts(std::uint32_t layer, std::span<const std::uint32_t> routed,
                         bool mode_a, bool staging_is_soa = false);
    void wait_experts();
    // Whole-layer Mode-A prefetch: layer `layer`'s non-cached experts stream into
    // one Prefill Staging Ring side while the previous layer runs on the GPU.
    // Inactive (no-op) when the misses do not fit one side.
    struct LayerPrefetch {
        bool active = false;
        std::uint32_t layer = 0;
        std::uint32_t side = 0;
        std::vector<std::int32_t> ring_slot_of;
        ExpertStreamer::Batch batch;
    };
    void start_prefetch(std::uint32_t layer, std::uint32_t side, bool staging_is_soa);
    void drain_prefetch();
    // Byte offset of a Prefill Staging Ring side (each side holds a whole layer
    // when the ring is big enough).
    std::uint64_t ring_side_offset(std::uint32_t side) const;
    // `on_complete`, when provided, is registered with the streamer before
    // any job is enqueued so it always runs on an I/O worker thread (#362).
    ExpertStreamer::Batch submit_expert_loads(std::uint32_t layer,
                                               const std::vector<ExpertLoadItem>& items,
                                               std::uint32_t ring_side,
                                               std::function<void(bool)> on_complete = {});

    void run_chunk(std::span<const std::int32_t> chunk, std::uint32_t start_pos,
                   Qwen4ExpMetalState& state);
    void run_full_attention_layer(std::uint32_t layer, std::uint32_t n_tokens,
                                  std::uint32_t start_pos, Qwen4ExpMetalState& state);
    void run_ssm_layer(std::uint32_t layer, std::uint32_t n_tokens,
                       std::uint32_t start_pos, Qwen4ExpMetalState& state);
    void run_moe_router(std::uint32_t layer, std::uint32_t n_tokens,
                        std::size_t x_ffn_offset, void* enc);
    void run_moe_experts(std::uint32_t layer, std::uint32_t n_tokens,
                         std::size_t x_ffn_offset, std::size_t slot_table_offset, void* enc,
                         std::uint32_t active_k = 0u);
    void run_output_head(std::uint32_t token_row, std::vector<float>& logits);
    std::vector<metal::TopKCandidate> run_output_head_topk(std::uint32_t token_row,
                                                           std::uint32_t top_k);
    void run_output_head_batch(std::uint32_t n_rows, std::vector<float>& out_logits);
    std::vector<metal::TopKCandidate> run_output_head_batch_topk(std::uint32_t n_rows,
                                                                 std::uint32_t top_k);
    std::vector<std::int32_t> run_output_head_batch_greedy(std::uint32_t n_rows);
    void capture_hidden_tap(std::uint32_t layer_idx, std::uint32_t n_tokens);

    // Lazy scratch for batched speculative verify LM head (0 bytes when inactive).
    metal::ZeroCopyBuffer spec_head_buf_{16};
    metal::ZeroCopyBuffer spec_logits_buf_{16};
    metal::ZeroCopyBuffer spec_topk_buf_{16};
    std::uint32_t spec_logits_rows_ = 0;

    // Lazy Metal bindings & scratch for the embedded blk.<nextn> MTP body (#306).
    struct NextnMetalState {
        bool initialized = false;
        bool has_body = false;
        std::uint32_t layer_idx = 0;
        TensorSlice eh_proj;
        std::vector<float> enorm;
        std::vector<float> hnorm;
        metal::HyperConnectionWeights hc_head;
        metal::HyperConnectionWeights hc_attn;
        metal::HyperConnectionWeights hc_ffn;
        LayerWeightsView attn_view;
        TensorSlice router;
        TensorSlice shexp_gate_inp;
        TensorSlice shexp_gate;
        TensorSlice shexp_up;
        TensorSlice shexp_down;
        ExpertLayerLayout expert_layout{};
        std::uint64_t slot_stride_bytes = 0;
        metal::ZeroCopyBuffer expert_buf;
        metal::ZeroCopyBuffer slot_table_buf;
        metal::ZeroCopyBuffer streams_buf;
        metal::ZeroCopyBuffer eh_cat_buf;
        std::vector<std::int32_t> slot_expert_ids; // cached expert id per slot, -1 if empty
        std::vector<metal::ZeroCopyBuffer> owned_weight_buffers;
        std::uint64_t weights_reserved = 0;
        std::uint64_t scratch_reserved = 0;
    };
    mutable NextnMetalState nextn_;
    bool nextn_enabled_ = true;
    HiddenStateTap* hidden_tap_ = nullptr;
    void ensure_nextn_loaded() const;
    void run_nextn_body_metal_on_device(
        std::span<const float> h_streams,
        std::span<const float> token_embd,
        std::uint32_t pos,
        Qwen4ExpNextnMetalState& state,
        Qwen4ExpNextnInputFormula formula,
        bool run_lm_head,
        std::vector<float>* out_streams,
        std::vector<float>* out_logits,
        std::int32_t* out_top1 = nullptr);

    // Host-side PLE helpers (#369). Gathered rows land in the reused flat
    // FP16 `ple_staging_` ([tokens, ple_dim] values + [tokens, ple_heads]
    // row indices) with zero per-token heap allocations; rows come through
    // the attached PleTableCache (one fetch for the whole chunk) when
    // present, otherwise straight from the model file, and the table is
    // never pinned dense. Multi-token gathers (T >= 32) dequantize rows in
    // parallel into disjoint staging rows.
    void gather_ple_embeddings(const std::vector<std::int32_t>& seq,
                               std::uint32_t start_pos,
                               std::uint32_t n_tokens) const;
    void start_async_ple_gather(std::vector<std::int32_t> seq,
                                std::uint32_t start_pos,
                                std::uint32_t n_tokens);
    void wait_async_ple_gather(bool rethrow = true);
    void drain_async_ple_gather() noexcept;
    void shutdown_ple_worker() noexcept;
    // Consumes the gathered FP16 rows in `ple_staging_` ([n_tokens, ple_dim]).
    void run_ple_sublayer(std::uint32_t layer, std::uint32_t n_tokens,
                          std::vector<float>& conv_hist);

    Qwen4ExpConfig cfg_;
    Qwen4ExpWeights weights_;
    const ExpertStreamedModelPool* pool_ = nullptr;
    MemoryLedger* ledger_ = nullptr;

    metal::MetalDevice device_;
    std::unique_ptr<metal::ShaderRuntime> owned_shader_runtime_;
    metal::ShaderRuntime& shader_runtime_;
    metal::DenseKernels kernels_;
    metal::PagedAttention paged_attn_;
    metal::GatedDeltaNet gdn_;
    metal::MoEKernels moe_kernels_;
    metal::HyperConnection hyper_connection_;
    metal::SparseIndexer sparse_indexer_;
    metal::Ple ple_;
    metal::SharedEventSync shared_event_;
    metal::SharedEventSync wave_sync_event_;

    std::unique_ptr<Qwen4ExpSsmLayer> ssm_layer_;
    std::unique_ptr<Qwen4ExpFullAttentionLayer> attn_layer_;
    std::unique_ptr<Qwen4ExpPrefixPool> prefix_pool_;

    // One active decode continuation at a time, kept pinned in the Prefix Cache.
    bool decode_active_ = false;
    std::uint64_t decode_branch_id_ = 0;
    std::uint32_t decode_start_pos_ = 0;
    PrefixCache::BranchWritePlan decode_plan_;
    Qwen4ExpMetalState* decode_state_ = nullptr;

    std::vector<LayerView> layers_;
    std::vector<LayerWeightsView> attn_views_;
    // PLE sublayer weights, bound from dense_buffer_ when possible (BF16 for
    // key/value, F32 for norms) or converted once at load into owned BF16/F32
    // buffers tracked under the Memory Ledger. Indexed by trunk layer.
    struct PleLayerWeights {
        const void* key_buf = nullptr;
        std::size_t key_offset = 0;
        metal::PleWeightType key_type = metal::PleWeightType::BF16;
        const void* value_buf = nullptr;
        std::size_t value_offset = 0;
        metal::PleWeightType value_type = metal::PleWeightType::BF16;
        const void* norm_key_buf = nullptr;
        std::size_t norm_key_offset = 0;
        const void* norm_query_buf = nullptr;
        std::size_t norm_query_offset = 0;
        const void* norm_conv_buf = nullptr;
        std::size_t norm_conv_offset = 0;

        metal::ZeroCopyBuffer key_gpu;
        metal::ZeroCopyBuffer value_gpu;
        metal::ZeroCopyBuffer norm_key_gpu;
        metal::ZeroCopyBuffer norm_query_gpu;
        metal::ZeroCopyBuffer norm_conv_gpu;
        // Transposed to the kernel's [conv_kernel, hc * d] layout.
        metal::ZeroCopyBuffer conv_gpu;
    };
    std::vector<PleLayerWeights> ple_layer_weights_;
    // Fallback Hyper-Connection / indexer buffers used only when a tensor is
    // not already resident in the expected format inside dense_buffer_.
    std::vector<metal::ZeroCopyBuffer> hc_buffers_;
    std::vector<metal::ZeroCopyBuffer> indexer_weight_buffers_;
    std::uint64_t weights_reserved_ = 0;
    std::uint64_t streams_reserved_ = 0;
    metal::HyperConnectionWeights output_hc_;
    TensorSlice output_weight_;
    // Direct in-RAM view of token_embd.weight inside pool_->dense_buffer() to
    // avoid per-token file I/O (~0.58 ms/tok) during decode and verify.
    const std::uint8_t* token_embd_host_ = nullptr;
    weights::GgmlType token_embd_type_ = weights::GgmlType::F32;
    std::size_t token_embd_row_bytes_ = 0;
    std::uint64_t token_embd_vocab_ = 0;

    std::uint32_t n_trunk_ = 0;
    std::uint32_t max_chunk_tokens_ = 0;
    std::uint32_t allocated_max_chunk_tokens_ = 0;
    metal::KvQuantType kv_type_ = metal::KvQuantType::F16;
    ExpertCache::ElasticStagingScope elastic_staging_;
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

    metal::ScratchHeap scratch_;
    std::uint64_t scratch_reserved_ = 0;
    GdnRollbackSnapshot rollback_snapshot_;
    GdnReplayRollback replay_rollback_;
    // Reused PLE prefill staging (rows + FP16 values), ledger-accounted in
    // Scratch; mutable because the const gather helpers fill it (including
    // from the async PLE worker). Released in the destructor body after the
    // worker drains, and again (idempotently) by its own destructor.
    mutable PlePrefillStagingBuffer ple_staging_;
    bool verify_no_admit_ = false;
    bool verify_record_replay_ = false;
    std::vector<std::vector<std::uint32_t>> verify_routed_ids_;
    std::uint32_t verify_routed_tokens_ = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pending_soa_repacks_;
    std::size_t off_x_attn_ = 0;
    std::size_t off_proj_ = 0;
    std::size_t off_x_ffn_ = 0;
    std::size_t off_moe_out_ = 0;
    std::size_t off_moe_miss_out_ = 0;
    std::size_t off_shared_out_ = 0;
    std::size_t off_router_ = 0;
    std::size_t off_shexp_scalar_ = 0;
    std::size_t off_shexp_gate_ = 0;
    std::size_t off_shexp_up_ = 0;
    std::size_t off_topk_ids_ = 0;
    std::size_t off_topk_weights_ = 0;
    std::size_t off_wave1_ids_ = 0;
    std::size_t off_wave1_weights_ = 0;
    std::size_t off_wave2_ids_ = 0;
    std::size_t off_wave2_weights_ = 0;
    std::size_t off_moe_scratch_ = 0;
    std::size_t off_slot_table_ = 0;
    std::size_t off_head_ = 0;
    std::size_t off_logits_ = 0;
    std::size_t off_topk_out_ = 0;
    std::size_t off_topk_scratch_ = 0;
    std::size_t off_token_ids_ = 0;
    std::size_t off_ple_emb_ = 0;
    std::size_t off_ple_key_ = 0;
    std::size_t off_ple_hidden_ = 0;
    std::size_t off_ple_value_ = 0;
    std::size_t off_ple_gate_ = 0;
    std::size_t off_ple_gated_ = 0;
    std::size_t off_ple_conv_in_ = 0;
    std::size_t off_ple_conv_out_ = 0;
    std::size_t off_ple_streams_ = 0;
    // Reusable device-side conv history for the PLE kernels; the canonical
    // copy lives in Qwen4ExpMetalState::ple_conv (checkpointed per layer).
    std::unique_ptr<metal::PleConvState> ple_conv_scratch_;

    PleTableCache* ple_cache_ = nullptr;

    // Dedicated background worker for overlapping PLE NVMe row gathers with
    // trunk GPU execution (#354). Serializes PleTableCache access to at most
    // one outstanding fetch at a time.
    bool async_ple_gather_ = true;
    std::uint64_t async_ple_gather_jobs_ = 0u;
    std::uint64_t ple_gather_sync_waits_ = 0u;
    std::mutex ple_worker_mu_;
    std::condition_variable ple_worker_cv_;
    std::condition_variable ple_worker_done_cv_;
    std::thread ple_worker_thread_;
    bool ple_worker_stop_ = false;
    bool ple_worker_busy_ = false;
    bool ple_worker_has_job_ = false;
    std::function<void()> ple_worker_job_;
    std::exception_ptr ple_worker_error_;

    // F16 stream buffer [M, hc * d_model], persistent across layers.
    metal::ZeroCopyBuffer streams_;

    // In-flight expert I/O for the current layer (see prepare_experts).
    ExpertStreamer::Batch pending_batch_;
    bool pending_stream_ = false;
    std::uint64_t pending_io_event_ = 0;
    std::vector<std::uint32_t> last_layer_misses_;
    // Background accepted-verify expert admission batches indexed by trunk layer
    // (overlapped with rollback, drafter forward, and earlier layers of the next verify).
    std::vector<std::optional<ExpertStreamer::Batch>> pending_admit_by_layer_;
    bool has_pending_admits_ = false;
    void drain_pending_admits_for_layer(std::uint32_t layer);
    void drain_pending_admits();
    // Prefetch for the next layer, started while the current layer's MoE runs.
    LayerPrefetch cur_prefetch_;

    // Uncommitted Phase-2 command buffer + open compute encoder from layer l-1
    // awaiting layer l's Phase 1 (or output head / PLE boundary) so consecutive
    // layers share one command buffer and one compute encoder with an in-encoder barrier.
    void* joined_cmd_ = nullptr;
    void* joined_enc_ = nullptr;
    // Deferred Wave 1 command buffer (decode/small-M verify) committed ahead of
    // `joined_cmd_` and reaped once a later wait on the same queue returns.
    void* deferred_cmd_ = nullptr;
    std::string deferred_stage_;
    // Commits `cmd` asynchronously and remembers it for reap_deferred().
    void defer_command(void* cmd, std::string_view stage);
    // Releases (and, when profiling, attributes the GPU time of) the deferred
    // command buffer. Only safe once a later wait on the same queue returned.
    void reap_deferred();

    // Deferred-miss decode & warm small-M verify state (#350).
    static constexpr std::uint32_t kMaxDeferredM = 8u;
    bool deferred_miss_decode_ = true;
    std::uint32_t min_miss_free_tokens_ = 3u;
    MoeTopKConfig moe_topk_;
    std::uint32_t miss_free_streak_ = 0u;
    bool chunk_had_miss_ = false;
    std::uint32_t deferred_miss_passes_ = 0u;
    std::uint64_t mode_b_split_wave_dispatches_ = 0u;
    std::uint64_t mode_a_staging_soa_dispatches_ = 0u;
    std::uint64_t mode_a_staging_aos_dispatches_ = 0u;
    std::uint32_t deferred_miss_fallbacks_ = 0u;
    metal::ZeroCopyBuffer slot_table_gpu_;
    std::uint64_t slot_table_reserved_ = 0u;
    std::uint64_t slot_mirror_hook_id_ = 0u;
    metal::ZeroCopyBuffer deferred_router_buf_;
    std::uint64_t deferred_router_reserved_ = 0u;
    struct SsmLayerSnapshot {
        std::vector<float> conv_state;
        std::vector<float> ssm_state;
    };
    std::vector<SsmLayerSnapshot> ssm_snapshots_;
    std::vector<std::vector<float>> ple_conv_snapshots_;
    std::vector<Qwen4ExpMetalState::IndexerLayerState> indexer_snapshots_;
};

// End-to-end greedy speculative decode session over Qwen4ExpMetalRunner using
// the embedded nextn MTP Head (#240/#241), Metal LM head offload, small-batch
// M=2..4 verify, #239's GdnRollbackSnapshot + tail KV trim, and adaptive K.
class Qwen4ExpSpeculativeSession {
public:
    Qwen4ExpSpeculativeSession(Qwen4ExpMetalRunner& runner,
                               Qwen4ExpNextnHead& head,
                               const AdaptiveSpecConfig& cfg = {});

    // Prefills `mtp_state` for positions 0 .. prompt_tokens.size()-2 using the
    // trunk's per-token Hyper-Connection streams [prompt_tokens.size(), hc * d].
    void prefill_nextn(std::span<const std::int32_t> prompt_tokens,
                       std::span<const float> prompt_streams,
                       Qwen4ExpNextnState& mtp_state);
    void prefill_nextn(std::span<const std::int32_t> prompt_tokens,
                       std::span<const float> prompt_streams,
                       Qwen4ExpNextnMetalState& mtp_state);

    // Executes one greedy (temperature = 0) speculative draft + verify + rollback
    // step for pending input token `pending_token`. Returns 1..K+1 emitted tokens
    // ending with `outcome.bonus_token` (the next pending token).
    GreedyVerifyOutcome step_greedy(std::int32_t pending_token,
                                    Qwen4ExpMetalState& trunk_state,
                                    Qwen4ExpNextnState& mtp_state);
    GreedyVerifyOutcome step_greedy(std::int32_t pending_token,
                                    Qwen4ExpMetalState& trunk_state,
                                    Qwen4ExpNextnMetalState& mtp_state);

    const SpecDecodeStats& stats() const noexcept { return stats_; }
    const AdaptiveDraftController& controller() const noexcept { return controller_; }
    void reset_stats() noexcept;

private:
    Qwen4ExpMetalRunner& runner_;
    Qwen4ExpNextnHead& head_;
    AdaptiveDraftController controller_;
    SpecDecodeStats stats_;
    std::uint64_t prev_cache_hits_ = 0;
    std::uint64_t prev_cache_misses_ = 0;
    std::vector<float> prev_streams_;
    std::vector<std::int32_t> batch_;
    std::vector<float> batch_streams_;
    std::vector<float> batch_logits_;
};

struct Qwen4ExpHybridSpecConfig {
    SuffixDrafterConfig suffix{};
    AdaptiveSpecConfig adaptive{};
    // Default max_k=3 keeps M = K + 1 <= 4 within the bounded ReplaySSM budget (#303/#308).
    std::uint32_t max_draft_k = 3;
};

struct Qwen4ExpHybridSpecStats {
    std::uint64_t rounds = 0;
    std::uint64_t suffix_hit_rounds = 0;
    std::uint64_t nextn_draft_rounds = 0;
    std::uint64_t nextn_draft_steps = 0;
    std::uint64_t fallback_rounds = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t emitted_tokens = 0;
    std::uint64_t rollbacks = 0;
    std::uint64_t admitted_experts = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;

    double acceptance_rate() const noexcept {
        return drafted_tokens > 0
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens)
                   : 0.0;
    }
    double tokens_per_round() const noexcept {
        return rounds > 0
                   ? static_cast<double>(emitted_tokens) / static_cast<double>(rounds)
                   : 0.0;
    }
};

// Hybrid speculative decode session for Qwen4-35B-A3B (#308):
//   * Suffix hits use zero-RAM SuffixDrafter (0 ms draft cost, bypasses Metal
//     nextn drafting completely: nextn_draft_steps == 0).
//   * Suffix misses fall back to the Metal blk.40 nextn MTP Head with paged KV reuse.
//   * Batched small-M verify runs with no_admit=true (Prefill Staging Ring
//     isolation so rejected drafts never evict hot Expert Cache entries) and
//     record_replay=true (bounded <= 6 MiB ReplaySSM undo log).
//   * Partial/full rejection unwinds GDN state via GdnReplayRollback; accepted
//     prefix experts are admitted with real weight streaming into Expert Cache.
class Qwen4ExpHybridSpecSession {
public:
    Qwen4ExpHybridSpecSession(Qwen4ExpMetalRunner& runner,
                              Qwen4ExpNextnHead& head,
                              const Qwen4ExpHybridSpecConfig& cfg = {});

    void prefill(std::span<const std::int32_t> prompt_tokens,
                 std::span<const float> prompt_streams,
                 Qwen4ExpNextnMetalState& mtp_state);

    // Seeds only the zero-RAM SuffixDrafter from prompt tokens when full
    // prompt_streams are not retained (e.g., Warm Prefix Turns in serve, #337).
    void seed_prompt(std::span<const std::int32_t> prompt_tokens);

    GreedyVerifyOutcome step_greedy(std::int32_t pending_token,
                                    Qwen4ExpMetalState& trunk_state,
                                    Qwen4ExpNextnMetalState& mtp_state);

    std::size_t drafter_memory_bytes() const noexcept { return drafter_.memory_bytes(); }
    const Qwen4ExpHybridSpecStats& stats() const noexcept { return stats_; }
    const SuffixDrafter& drafter() const noexcept { return drafter_; }
    const AdaptiveDraftController& controller() const noexcept { return controller_; }
    void reset_stats() noexcept;

private:
    Qwen4ExpMetalRunner& runner_;
    Qwen4ExpNextnHead& head_;
    Qwen4ExpHybridSpecConfig cfg_;
    SuffixDrafter drafter_;
    AdaptiveDraftController controller_;
    Qwen4ExpHybridSpecStats stats_;
    std::vector<float> prev_streams_;
    std::vector<std::int32_t> draft_scratch_;
    std::vector<std::int32_t> batch_;
    std::vector<float> batch_streams_;
    std::vector<float> batch_logits_;
};

} // namespace m1infer::core
