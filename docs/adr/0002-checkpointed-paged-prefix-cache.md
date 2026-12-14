---
status: accepted
---

# Checkpointed paged prefix cache with uncompressed NVMe Prefix Store

We will store in-memory **Prefix State** in a **Paged Block Radix Tree** using **256-token `Q8_0` KV Pages** (with exact token-level trimming on the active tail page and strict longest-common-prefix matching) paired with explicit **Prefix Checkpoints** for non-trimmable hybrid layer state (`FP32` recurrent SSM state and copy-on-write 256-token SWA pages) and **multi-branch active-tip retention**, backed by an uncompressed, 16 KiB-aligned NVMe **Prefix Store** that flushes 100% of the outgoing model's Prefix State on every **Model-Swap Turn** or unload.

Inspecting the active local GGUF models revealed that every target model is hybrid (`Qwen3.5`/`3.6`/`4` SSM + full attention, or `Gemma-4` SWA-1024 + global attention), where per-token attention KV is compact (`8.5–17.0 KiB/tok` in `Q8_0`) while per-checkpoint recurrent/window snapshots are `50–170 MiB` and cannot roll back via simple `offset -= n` trimming. Capturing checkpoints automatically at structural boundaries (end of system/tool prefix, end of each completed turn, and every 4,096 tokens) with a two-tier **active-context-first** spill invariant eliminates the 37–51s branched-turn misses seen on `bmoe` without ever shrinking usable context length, while M1's `2.3–3.7 GiB/s` NVMe restores a 12K–16K Prefix State in ~80–200 ms (and evicted 64K–80K branch tips in `< 500 ms`)—turning 34–153s cross-model swaps and multi-session subagent ping-pong thrashing (observed across `78.9K` main + `34.0K` + `28.1K` subagent turns in live OpenCode runs) into sub-second cache restores with zero macOS paging.

## Considered Options

- **Flat linear prefix slots (like `llama-server` / `bmoe`)**: Simpler bookkeeping, but duplicates shared system/tool prefixes across branches and degrades in multi-branch agent loops.
- **Per-token (`page_size = 1`) radix tree**: Maximizes token sharing, but fragments Metal buffers and scatters NVMe I/O; 256-token **KV Pages** align cleanly with FlashAttention tiling and 16 KiB NVMe extents while still supporting exact tail-page trimming.
- **`Q4_0` or asymmetric `K=Q8_0, V=Q4_0` KV quantization in v1**: Adds extra FlashAttention kernel variants and risks coding/diff quality drift (Key channel outliers) for negligible RAM savings on already-compact hybrid KV caches.
- **Cross-model Prefix State retention in RAM during swaps**: Would compete with the incoming model's weights/expert cache inside 16 GB unified memory and risk macOS swap thrashing, while saving only ~80–200 ms compared to NVMe restore.
- **Compressed (LZ4/zstd) SSD checkpoints**: Adds CPU overhead and breaks direct 16 KiB-aligned sequential I/O while yielding almost zero compression ratio on high-entropy `Q8_0` KV payloads.
- **Mid-prompt RoPE KV shifting (`--cache-reuse`)**: Mathematically impossible for hybrid-SSM recurrent layers and causes stale cross-attention drift on coding workloads.

## Consequences

- **Two-tier checkpoint spill & usable context preservation**: In-branch historical **Prefix Checkpoints** use a soft cap of ≤40% of the model's dynamic Prefix State RAM cap and spill to the **Prefix Store** first (down to 0 historical checkpoints in RAM) whenever the active conversation grows, supporting ~85K–160K in-RAM context on target hybrid models with 0 MiB swap growth. **Active branch tip checkpoints** (end-of-turn checkpoints for concurrent sessions/subagents) are never silently discarded on a branch switch; when multi-session working sets exceed RAM, evicted branch **KV Pages** and their tip **Prefix Checkpoint** flush synchronously to the **Prefix Store** before RAM reclamation so returning restores in `< 500 ms`.
- **Polymorphic layer-state seam**: Every layer exposes `PagedGlobalKV`, `SlidingWindowKV`, or `OpaqueCheckpointState`, decoupling the prefix tree and **Prefix Store** from whichever 1–2 model families v1 locks.
- **Kernel and storage contracts**: Direct Metal prefill FlashAttention must index 256-token paged `Q8_0` KV buffers with inline dequantization (plus opt-in `F16` parity mode), and background write-behind for ≥2,048-token prefills must yield whenever NVMe expert streaming lanes are active.
