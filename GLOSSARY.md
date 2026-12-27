# M1 Local Inference Engine

A single-user local text LLM serving engine tailored for Apple M1 (16 GB unified memory), optimizing prompt-processing TTFT across multi-turn sessions and on-demand model switches with zero memory paging.

## Language

**Cold Prefill**:
Prompt evaluation with zero reusable cached state for the prompt prefix.
_Avoid_: Full prefill, uncached prompt

**Warm Prefix Turn**:
Prompt evaluation that reuses an in-memory cached prefix—whether a linear continuation or a branched divergence—and evaluates only the uncached suffix.
_Avoid_: Cache hit turn, hot turn

**Model-Swap Turn**:
Prompt evaluation immediately following an in-process unload and reload of a different model, restoring persisted prefix state from storage when available.
_Avoid_: Cold switch, respawn turn

**Quiet Run**:
A benchmark turn measured on an idle, AC-powered machine with no parallel builds or tests, no other model loaded and settled thermals, repeated N times so the reported number is a median backed by every sample. A run whose load average, swap growth or thermal limits show contention is labelled *contended*, not failed.
_Avoid_: Fast run, clean run (when only the number was kept)

**Residency Mode**:
How a model's weights occupy unified memory during execution: either **RAM-Resident** (all weights held in unified memory) or **Expert-Streamed** (dense layers pinned in unified memory while cold MoE experts stream from storage through a bounded expert cache).
_Avoid_: Offload mode, hybrid loading

**Prefix State**:
The reusable per-prefix inference state required to resume generation at a token boundary, comprising attention key-value entries and—for hybrid models—recurrent SSM/convolution or sliding-window state.
_Avoid_: KV cache (when referring to hybrid models), slot state

**Sub-agent Handoff**:
The sequential workflow where the main agent's Prefix State is spilled to the Prefix Store, a sub-agent turn runs on a separate prompt, and the main prefix is restored so the next main turn is a Warm Prefix Turn rather than a repeated Cold Prefill.
_Avoid_: Context swap, agent switch

**KV Page**:
A fixed-length block of attention key-value entries shared across branching prefixes in unified memory and mirrored to persistent storage.
_Avoid_: KV chunk, KV slab, cache block

**Prefix Checkpoint**:
A saved snapshot of non-trimmable layer state (recurrent SSM state or sliding-window attention state) anchored at a token boundary so branched turns can resume without re-evaluating from token zero.
_Avoid_: SSM snapshot, ctx checkpoint, state dump

**Prefix Checkpoint Kind**:
The reason a Prefix Checkpoint was captured: `SystemBoundary` (end of the system/tool prefix), `TurnTip` (end of a completed turn), `Periodic` (every configured token interval), or `AbortBoundary` (where a cancelled turn stopped, so a retry resumes there).
_Avoid_: Checkpoint tag, checkpoint type

**Hyper-Connection (HC)**:
The qwen4exp residual scheme with several parallel streams per layer: a grouped per-stream RMSNorm, a low-rank SiLU branch and sigmoid gate that mix the streams into one sublayer input, and a residual update that injects the sublayer output into every stream scaled by `2*sigmoid(inject[s])`.
_Avoid_: Multi-stream residual, hyper mixer

**Sparse Attention Indexer**:
The qwen4exp BF16 Q/K projection on full-attention layers that scores compressed KV blocks and selects the top-k blocks per query, so attention only gathers the selected blocks. Q has one head per query head; K is a single shared head (MQA).
_Avoid_: Block selector, QSA (when referring to the whole indexer)

**nextn MTP Head**:
The embedded multi-token-prediction block at the end of the qwen4exp stack (`nextn.*` tensors) that drafts future tokens from trunk hidden states.
_Avoid_: Draft head, speculative head

**DFlash 2 Drafter**:
A lightweight companion block-diffusion draft model that proposes multiple future tokens in one parallel pass conditioned on tapped target hidden states, using a bounded sliding-window KV ring buffer.
_Avoid_: Diffusion head, parallel draft head

**Replay Undo Log**:
A bounded per-verify undo log storing only the delta needed to unwind recurrent SSM and convolution state on partial speculative rejection, distinct from a full Prefix Checkpoint.
_Avoid_: Rollback snapshot (when referring to the delta log), SSM undo buffer

**Decoupled Renormalization**:
MoE active-expert pruning that drops tail experts without rescaling surviving expert weights up to sum to one.
_Avoid_: Unscaled pruning, raw top-k drop

**Prefix Store**:
The bounded, persistent on-disk store of Prefix State retained across model swaps and engine restarts.
_Avoid_: KV disk cache, swap file

**Weight Pack**:
A self-contained, lossless local weight file for an Expert-Streamed model that stores pinned dense weights contiguously and groups each MoE expert's projection weights side by side on aligned storage boundaries.
_Avoid_: Sidecar pack, repacked GGUF, cache file

**Expert Cache**:
A bounded unified-memory cache holding frequently routed individual MoE experts across layers with scan-resistant eviction for decode and Warm Prefix Turns.
_Avoid_: Weight cache, LRU expert pool

**Per-Layer Embedding (PLE)**:
The qwen4exp n-gram embedding sublayer: a large lookup table indexed by hashed token n-grams per head, whose gathered rows are convolved and gated into the residual stream on the layers listed in `ple.layers`.
_Avoid_: N-gram cache, hash embedding table (when referring to the whole sublayer)

**Prefill Staging Ring**:
A bounded, double-buffered unified-memory ring used during large prefills to stream uncached MoE experts from storage without evicting hot entries from the Expert Cache.
_Avoid_: Scratch buffer, streaming buffer, rolling tray

**Prefill Runner**:
The layer-stage execution seam that advances a chunk of token activations through a model's layers and updates Prefix State, decoupling prefill compute backends from the prefix tree, Prefix Store, and decode loop.
_Avoid_: Prefill engine, graph executor, backend hook

**ANE Prefill Bundle**:
A pre-compiled, on-disk set of statically shaped Apple Neural Engine layer graphs prepared offline for a specific model so live serving can execute prefill projections on the ANE without invoking the compiler during a request.
_Avoid_: CoreML cache, ANE weights, mlpackage cache

**Memory Ledger**:
The single unified-memory accounting authority that tracks resident allocations across weights, caches, scratch buffers, and Prefix State against the zero-swap ceiling and computes each model's effective context limit.
_Avoid_: Memory manager, RAM budget, allocator

**Workload Tier**:
The generated-token budget a benchmark run measures: `short` 256, `medium` 1024, `long` 4096, independent of prompt length. Gating runs use the medium tier (1024 tokens) by default; short and long are opt-in.
_Avoid_: Response length, max tokens (when naming the benchmark tier)

**Spec**:
An umbrella issue that states a body of work and parents the Tickets that deliver it.
_Avoid_: Epic, map

**Ticket**:
A child issue of a Spec describing one unit of implementable work.
_Avoid_: Sub-task, card
