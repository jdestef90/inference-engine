---
status: accepted
---

# Keep `llama-swap` as outer router, single persistent `m1infer` backend, and selective model-porting bar

We will keep `llama-swap` on port `8080` as the front-door OpenAI router on the 16 GB Apple M1 Mac Mini rather than building subprocess supervision and HTTP/SSE reverse-proxying into `m1infer`. All `m1infer`-native models will route to **one** persistent `m1infer serve` instance—so `m1infer` retains sub-second in-process **Model-Swap Turns** and NVMe **Prefix Store** flushes across its own models—while `llama-swap` invokes `m1infer`'s synchronous `POST /unload` only when swapping out to `bmoe-server` or `llama-server`. Persona parameter presets (such as `-Code` vs. general chat sharing one weight file) will remain in `llama-swap` via `filters.setParamsByID`, leaving base model IDs unfiltered for deterministic `temperature: 0` runs.

We will also hold a strict native porting bar for `m1infer`: only daily-driver text/coding models and low-lift architectural ports (such as `MiniCPM-o 5.5` text tower, `Ministral-3` dense, or `LFM 2.5`) earn native `m1infer` runners, while high-lift architectures (`Inkling-2-Mini`, `Nemotron Cascade` Mamba-2, `NemoChonk` `MXFP4`/GDP) and multimodal/omni models (`LFM3-Omni`, vision/audio towers) delegate to `bmoe-server` and `llama-server` through `llama-swap`.

## Considered Options

- **Build `llama-swap`-style process supervision and delegation into `m1infer`:** Gives `m1infer` direct control over external child processes (`bmoe-server`, `llama-server`) and removes one daemon on the host, but duplicates `llama-swap`'s mature LaunchDaemon lifecycle, OpenAI proxy, and `setParamsByID` filtering in C++ while pulling engineering focus away from `m1infer`'s real differentiators (**ANE Prefill Bundle**, **DFlash 2 Drafter**, dispatch fusion, and **Prefix Store**).
- **Keep `llama-swap` as the outer router with one persistent `m1infer` backend (accepted):** Reuses `m1infer`'s existing synchronous `POST /unload` contract (ADR-0006, ADR-0007) for zero-overlap coexistence with external engines, keeps `m1infer`'s codebase focused on inference throughput and residency, and allows instant zero-code onboarding of new or multimodal models via `bmoe-server` / `llama-server`.
- **Port every candidate model natively into `m1infer`:** Avoids external backends entirely, but requires net-new Metal kernels for Mamba-2, `MXFP4`, GDP Householder attention, looped-core message gates, and vision/audio towers—multiplying maintenance cost on architectures that already run in `bmoe-server` or `llama-server`.

## Consequences

- **`m1infer` stays a focused inference engine:** No subprocess supervisor, external-process reverse proxy, or alias parameter-override layer will be added to `m1infer`.
- **Single-instance `llama-swap` configuration invariant:** `llama-swap.yaml` must route all `m1infer`-native model IDs to one shared `m1infer serve` backend (never separate `cmd:` spawns per model) so warm **Expert Cache** and in-process **Model-Swap Turns** are preserved.
- **Clear porting triage:** Future architecture evaluations measure lift against `m1infer`'s existing kernels (`qwen35`/`qwen35moe`, `gemma4`, `qwen4exp`) and delegate high-lift or multimodal models to `bmoe-server` / `llama-server`.
- **Cross-references:** Builds on ADR-0003 (model surface), ADR-0006 (13.5 GiB **Memory Ledger** and synchronous `POST /unload`), ADR-0007 (`m1infer serve` HTTP contract), and Wayfinder ticket #428.
