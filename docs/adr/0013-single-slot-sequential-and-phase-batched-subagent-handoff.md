---
status: accepted
---

# Keep `m1infer` strictly single-slot sequential and use phase-batched **Sub-agent Handoff** via Pi

We will keep `m1infer` strictly single-slot sequential (`M=1` decode plus single-sequence speculative verify `M=K`) on the 16 GB Apple M1 Mac Mini rather than adding continuous batching (`batch > 1`) across concurrent sequences. Instead of rejecting overlapping client requests with `502` on **KV Page** pool exhaustion, `m1infer serve` will serialize concurrent requests behind a bounded FIFO request queue and spill/evict inactive **Prefix State** to the NVMe **Prefix Store** cleanly.

For autonomous multi-file coding with subagents, we will standardize on **Pi** (`earendil-works/pi`) running in explicit sequential `chain` mode with a **phase-batched handoff** pattern (`Planner → Worker 1 → Worker 2 → Worker 3 → Planner`). Running all worker subtasks back-to-back limits a 3-worker delegation to **2 Model-Swap Turns** total (spill planner **Prefix State** to the **Prefix Store** → run workers → restore planner as a **Warm Prefix Turn**), and `m1infer` will report accurate non-zero `usage.total_tokens` so Pi's auto-compaction triggers reliably.

## Considered Options

- **Add continuous batching (`batch > 1`) to `m1infer` for concurrent subagents:** Amortizes weight reads on **RAM-Resident** dense models, but on **Expert-Streamed** MoE models (`Qwen4-35B-A3B`, `Gemma-4-26B-A4B`) concurrent sequences route to different experts, expanding the per-layer active expert union, thrashing the **Expert Cache** back to NVMe, and multiplying pinned **KV Pages** inside the 13.5 GiB **Memory Ledger**. Building a continuous-batching scheduler would also divert kernel work away from **ANE Prefill Bundle** and **DFlash 2 Drafter**.
- **Run a single strong model with no subagents:** Avoids **Model-Swap Turns** completely, but accumulates context rot across long multi-file coding sessions and triggers expensive compaction re-prefills once sessions grow past 60K–120K tokens.
- **Keep `m1infer` single-slot sequential + phase-batched **Sub-agent Handoff** in Pi (accepted):** Preserves clean, small per-subagent **Prefix State** without **Expert Cache** thrashing or **KV Page** pinning deadlocks, caps **Model-Swap Turns** at 2 per multi-worker delegation, and concentrates 100% of `m1infer` v2 kernel engineering on **ANE Prefill Bundle** (`≥200 tok/s` prefill) and **DFlash 2 Drafter** / MTP (`≥25 tok/s` decode).

## Consequences

- **No continuous batching in `m1infer` v2:** All decode and speculative-verify kernels remain scoped to one active sequence at a time.
- **Safe handling of bursty clients:** `m1infer serve` serializes overlapping HTTP requests and spills inactive **Prefix State** rather than returning `502` (`PrefixCache: physical page pool exhausted`), protecting OpenCode and other parallel-tool-calling clients as well as Pi.
- **Accurate token accounting contract:** `m1infer serve` must populate non-zero `usage.prompt_tokens`, `usage.completion_tokens`, and `usage.total_tokens` on every response (including streaming final chunks) so Pi's auto-compaction triggers properly.
- **Worker model selection stays data-driven:** `Qwen4-35B-A3B` serves as the planner; `LFM 2.5` will be benchmarked head-to-head as the sequential worker against `Gemma-4-26B-A4B-Code` (native `m1infer`) and `Inkling-2-Mini` (via `bmoe-server`/`llama-server` per `ADR-0012`).
- **Cross-references:** Builds on ADR-0006 (13.5 GiB **Memory Ledger**), ADR-0007 (`m1infer serve` HTTP contract), ADR-0012 (`llama-swap` outer router and porting bar), and Wayfinder tickets #430 and #432.
