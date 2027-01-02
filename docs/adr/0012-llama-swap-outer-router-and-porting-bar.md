---
status: accepted
---

# Keep `llama-swap` as outer router, single persistent `m1infer` backend, and MoE-only native porting bar

We will keep `llama-swap` on port `8080` as the front-door OpenAI router on the 16 GB Apple M1 Mac Mini rather than building subprocess supervision and HTTP/SSE reverse-proxying into `m1infer`. All `m1infer`-native models will route to **one** persistent `m1infer serve` instance—so `m1infer` retains sub-second in-process **Model-Swap Turns** and NVMe **Prefix Store** flushes across its own models—while `llama-swap` invokes `m1infer`'s synchronous `POST /unload` only when swapping out to `bmoe-server` or `llama-server`. Persona parameter presets (such as `-Code` vs. general chat sharing one weight file) will remain in `llama-swap` via `filters.setParamsByID`, leaving base model IDs unfiltered for deterministic `temperature: 0` runs.

We will also scope `m1infer` **strictly to MoE models** where **Expert-Streamed** residency (**Weight Pack**, scan-resistant **Expert Cache**, **Prefill Staging Ring**, and zero-swap **Memory Ledger** accounting) delivers a decisive advantage over `llama.cpp` on 16 GB unified memory. Native `m1infer` ports are limited to daily-driver and low-to-medium-lift MoE text/coding architectures (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B`, `LFM2.5-24B-A2B`, and `MiniCPM-o 5.5` text tower). **RAM-Resident** dense models (`Ministral-3-8B/14B`, `Gemma-4-12b`, `LFM2.5-2.6B`, `Qwen3.5-4B`), high-lift MoE architectures (`Inkling-2-Mini`, `Nemotron Cascade` Mamba-2, `NemoChonk` `MXFP4`/GDP), and multimodal/omni models (`LFM3-Omni`, vision/audio towers) delegate to `llama-server` and `bmoe-server` through `llama-swap`.

## Considered Options

- **Build `llama-swap`-style process supervision and delegation into `m1infer`:** Gives `m1infer` direct control over external child processes (`bmoe-server`, `llama-server`) and removes one daemon on the host, but duplicates `llama-swap`'s mature LaunchDaemon lifecycle, OpenAI proxy, and `setParamsByID` filtering in C++ while pulling engineering focus away from `m1infer`'s real differentiators (**ANE Prefill Bundle**, **DFlash 2 Drafter**, dispatch fusion, and **Prefix Store**).
- **Support both MoE and RAM-Resident dense models in `m1infer`:** Enables **ANE Prefill Bundle** and sub-second in-process **Model-Swap Turns** for dense models, but `llama.cpp` already runs 4B–14B dense models near M1's `68.25 GB/s` bandwidth ceiling with mature Metal kernels, KV quantization, classic draft-model speculation, and continuous batching (`-np 3`) at zero maintenance cost.
- **Keep `llama-swap` as outer router with one persistent, MoE-only `m1infer` backend (accepted):** Reuses `m1infer`'s existing synchronous `POST /unload` contract (ADR-0006, ADR-0007) for zero-overlap coexistence with external engines, focuses `m1infer` exclusively where **Expert-Streamed** MoE residency beats `llama.cpp` on 16 GB RAM, and lets `llama-server` / `bmoe-server` handle dense, multimodal, and high-lift architectures with zero porting lift.

## Consequences

- **`m1infer` stays a focused, MoE-only inference engine:** No subprocess supervisor, external-process reverse proxy, alias parameter-override layer, or new **RAM-Resident** dense model runners will be added to `m1infer`.
- **Single-instance `llama-swap` configuration invariant:** `llama-swap.yaml` must route all `m1infer`-native MoE model IDs to one shared `m1infer serve` backend (never separate `cmd:` spawns per model) so warm **Expert Cache** and in-process **Model-Swap Turns** are preserved.
- **Clear porting triage:** Only MoE architectures whose lift is low-to-medium against `m1infer`'s existing kernels (`qwen35moe`, `gemma4`, `qwen4exp`) qualify for native ports (`LFM2.5-24B-A2B`, `MiniCPM-o 5.5` text tower); dense models, high-lift MoEs, and multimodal models run in `llama-server` / `bmoe-server`.
- **Cross-references:** Builds on ADR-0003 (model surface), ADR-0006 (13.5 GiB **Memory Ledger** and synchronous `POST /unload`), ADR-0007 (`m1infer serve` HTTP contract), ADR-0013 (single-slot sequential execution and phase-batched Pi handoff), and Wayfinder tickets #428 and #430.
