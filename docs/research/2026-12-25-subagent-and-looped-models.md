# Survey: Fast Sub-Agent Models & Looped-Transformer Viability on 16 GB Apple M1

**Date:** 2026-12-25 · **Ticket:** [#255](https://github.com/jdestef90/inference-engine/issues/255) · **Parent Spec:** [#253](https://github.com/jdestef90/inference-engine/issues/253)
**Target Host:** Base Apple M1 Mac mini, 16 GiB unified memory (`~68.25 GB/s` LPDDR4X bandwidth, 8-core GPU `~2.6 TFLOP/s` FP32 / `~1.3–1.4 TFLOP/s` measured dense prefill GEMM, `8 MiB` System Level Cache), `m1infer` **Memory Ledger** ceiling `13.5 GiB` default / `14.0 GiB` max ([`docs/ARCHITECTURE.md`](../ARCHITECTURE.md), [`2026-12-23-qwen35-bucket.md`](2026-12-23-qwen35-bucket.md)).

---

## Executive Summary

1. **Co-Residency vs. Model-Swap Economics on 16 GiB M1:**
   - Under `m1infer`'s `13.5 GiB` **Memory Ledger**, an **Expert-Streamed** main MoE (`Qwen3.6-35B-A3B` or `Gemma-4-26B-A4B`) uses `~4.5–5.7 GiB` of fixed allocations (pinned dense layers + **Prefill Staging Ring** + scratch + `1.75 GiB` **Prefix State** cap), leaving `~7.8–9.0 GiB` for the **Expert Cache** ([`docs/ARCHITECTURE.md` §8](../ARCHITECTURE.md)).
   - Only a **≤ 1.7 GiB** total-footprint sub-agent (`0.8B–2B` class) can co-reside alongside `Qwen3.6-35B-A3B` without materially degrading its `≥ 90%` warm **Expert Cache** hit rate. A `3B–4B` sub-agent (`~2.7–3.3 GiB` total) carves ~30–38% out of the **Expert Cache**, making co-residency borderline—whereas `m1infer`'s zero-overlap **Model-Swap Turn** already runs in **`0.93–1.22 s`** with **`< 200 ms`** **Prefix Store** restore ([`docs/ARCHITECTURE.md` §3](../ARCHITECTURE.md)).
   - **Rule of thumb:** Use a **co-resident `≤ 1.7 GiB` sub-agent** only for high-frequency micro-turns (triage, routing, short grep/JSON extraction `< 200` tokens where a `~2 s` swap round-trip dominates); use a **Model-Swap Turn** to a **`7B–9B`** dense model (or `4B` at higher quant) for multi-turn coding/summarization sub-agents (`> 10 s` duration) so the main MoE keeps 100% of its **Expert Cache**.

2. **Top Sub-Agent Shortlist (Grounded in `m1infer` Compatibility):**
   - **Best Co-Resident Micro/Light Sub-Agent (0 new runner code):** **`Qwen3.5-2B`** (`1.28 GiB` `Q4_K_M` / `2.01 GiB` `Q8_0`, `~69 MiB` 8K **Prefix State**; `Qwen3.5-0.8B` at `0.53 GiB` `Q4_K_M` / `0.81 GiB` `Q8_0` for pure routing). Runs out-of-the-box on `m1infer`'s existing `qwen35` runner, which already supports dynamic `n_layers`, `n_kv_heads`, GDN head counts, and tied LM heads ([`src/core/qwen35_runner.cpp:505-515`](../../src/core/qwen35_runner.cpp)).
   - **Best Tight Co-Resident / Fast-Swap Mid Sub-Agent (0 new runner code):** **`Qwen3.5-4B`** (`2.71 GiB` `UD-Q4_K_XL`, `~185 MiB` 8K **Prefix State**, `LiveCodeBench v6 55.8`, `BFCL-V4 50.3`, `MMLU-Pro 79.1`, already benchmarked in `m1infer` at `~14–16 tok/s` decode and `~134 tok/s` **Cold Prefill**).
   - **Best 7B–9B Model-Swap Turn Sub-Agent (0 new runner code):** **`Qwen3.5-9B`** (`5.68 GiB` `Q4_K_M` / `9.53 GiB` `Q8_0`, `~185 MiB` 8K **Prefix State**, `BFCL-V4 66.1`, `TAU2-Bench 79.1`, `LiveCodeBench v6 65.6`, `SWE-bench Verified ~61.0%`, `MMLU-Pro 82.5`). Identical `qwen35` runner, tokenizer, XML tool-call parser, and **Prefix Checkpoint** pipeline.
   - **Why `Gemma-4-E2B` / `Gemma-4-E4B` lose to `Qwen3.5` in `m1infer` today:** Despite impressive edge coding (`LiveCodeBench v6 44.0% / 52.0%`), tool calling (`TAU2-Bench 29.4% / 57.5%`), and tiny KV (`~29–79 MiB` at 8K), their **Per-Layer Embedding (PLE)** tables inflate total parameter counts to `5.1B` / `8.0B`, pushing `Q4_K_M` GGUF weights to **`~2.8–3.1 GiB` (E2B)** and **`~4.6 GiB` (E4B)**—no smaller in RAM than `Qwen3.5-4B`—and `src/core/gemma4_runner.cpp:90-102` explicitly rejects both `shared_kv_layers != 0` and `embedding_length_per_layer != 0`.
   - **Tiny-Active MoE Swap Alternatives:** **`Granite-4.0-H-Tiny`** (`7B` total / `1B` active, `~4.3–4.6 GiB` `Q4_K_M`) and **`LFM2-8B-A1B`** (`8.3B` total / `1.5B` active, `5.05 GiB` `Q4_K_M`) offer `3–4×` faster decode tok/s on M1 than a `9B` dense model (`~35–55 tok/s` theoretical), but at `4.3–5.05 GiB` they still require a **Model-Swap Turn** and demand brand-new Mamba-2 or gated-short-conv MoE runners.

3. **Looped / Weight-Tied Transformers Verdict (`Dory1.0-4B`, `Ouro`, `Huginn`, `MoR`):**
   - **`Dory1.0-4B`** ([arXiv:2611.03998](https://arxiv.org/abs/2611.03998), NVIDIA Nemotron Labs, Nov 2026) is the **only currently viable coding/agentic looped model**: `3.98B` params (`~2.5 GiB` `Q4` / `2.84 GiB` `Q5_K_M`), flat `~210 MiB` 8K KV via `last_loop` KV caching, and elastic depth $k \in \{1, 2, 4\}$ scaling **`SWE-bench Verified` from `50.3%` ($k=1$) → `59.5%` ($k=2$) → `61.8%` ($k=4$)** (matching/exceeding `Qwen3.5-9B`) while emitting **`1.3×–2.5×` fewer output tokens** at $k=4$.
   - **M1 Bandwidth Reality Check:** Dory's 20-layer shared recurrent block (`~1.31 GiB` at `Q5_K_M`) is **`~160×` larger than the M1's `8 MiB` SLC / GPU L2**. On batch-1 decode, **there is zero weight-cache reuse across loops**—every loop re-streams `~1.31 GiB` from unified LPDDR4X at `~68.25 GB/s`. Per-token decode speed drops from `~16–19 tok/s` ($k=1$) to `~10–12 tok/s` ($k=2$) and **`~6.5–8 tok/s` ($k=4$, slower per token than `Qwen3.5-9B` `Q4_K_M`)**, while prefill compute scales `2.67×` at $k=4$. Dory's real win on 16 GiB M1 is **RAM footprint (`~2.8 GiB` for 9B-class SWE accuracy) + shorter output traces**, not free speed. Because it requires a brand-new **nGPT** hyperspherical runner (`L2` normalization + SLERP/eigen-LR residual updates instead of RMSNorm, input re-injection, last-loop KV overwrite, `OpenMDW-1.1` license), the verdict for `m1infer` is **Defer / Watch**.
   - **`Ouro-1.4B/2.6B`** ([arXiv:2510.25741](https://arxiv.org/abs/2510.25741)) and **`Huginn-3.5B`** ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)) are foundational latent-reasoning models, but lack agentic tool-calling/SWE post-training and incur linear per-loop KV bloat without external KV compression; **not viable `m1infer` sub-agents**.

4. **Definitive Answer — Can You Loop an Arbitrary Pretrained Non-Looped Model at Inference Time?**
   - **No—naive looping fails catastrophically.** Pretrained non-weight-tied transformers learn depth-specialized, non-idempotent layer maps; feeding layer outputs back pushes hidden states out-of-distribution (OOD) relative to downstream norms and LM heads ([*Transformer Layers as Painters*, arXiv:2407.09298](https://arxiv.org/abs/2407.09298)).
   - Narrow training-free methods (*Inner Loop Inference* [arXiv:2602.14759](https://arxiv.org/abs/2602.14759), *PoLar/CoLa* [arXiv:2507.07996](https://arxiv.org/abs/2507.07996) / [arXiv:2606.06574](https://arxiv.org/abs/2606.06574)) extract modest gains only by carefully restricting/searching which uniform middle blocks repeat or skip, at the cost of per-sample search overhead, full M1 weight-bandwidth cost per repeated layer, and broken static KV-prefix caching.
   - For arbitrary pretrained models, what *actually* works at inference time is **layer-skipping self-speculative decoding** (*Draft & Verify*, [arXiv:2309.08168](https://arxiv.org/abs/2309.08168)), **external/MTP speculative decoding**, and **token-space test-time scaling** (`reasoning_budget`); genuine recurrent depth requires **uptraining/post-training** (*Relaxed Recursive Transformers* [arXiv:2410.20672](https://arxiv.org/abs/2410.20672), *LayerSkip* [arXiv:2404.16710](https://arxiv.org/abs/2404.16710)) or **native looped pretraining** (*Ouro*, *Huginn*, *Dory*, *Mixture-of-Recursions* [arXiv:2507.10524](https://arxiv.org/abs/2507.10524)).

---

## 1. 16 GB Apple M1 Budget & Co-Residency vs. Model-Swap Physics

From [`docs/ARCHITECTURE.md` §1 & §8](../ARCHITECTURE.md) and [`src/core/include/m1infer/core/model_coordinator.hpp`](../../src/core/include/m1infer/core/model_coordinator.hpp):

- **Hard Memory Ceiling:** `13.5 GiB` default (`14.0 GiB` max via `--max-memory-gib`) with `0.00 MiB` macOS swap growth (OS + local `opencode` host floor `~2.0 GiB`).
- **Current Coordinator Invariant (ADR-0006):** `ModelCoordinator` enforces **zero-overlap single-model residency**—cross-model switches flush outgoing **Prefix State** (`≥ 512` tokens) to the NVMe **Prefix Store**, drop outgoing resident bytes to `0`, load the incoming model, and restore persisted prefixes in `< 200 ms` (`0.93–1.22 s` total **Model-Swap Turn** measured in Prototype #9).
- **Available Headroom When an Expert-Streamed Main MoE Is Loaded:**

| Main **Expert-Streamed** Model | Pinned Dense | **Prefill Staging Ring** | Scratch | **Prefix State** Cap | Remaining **Expert Cache** (`13.5 GiB` ceiling) | Total MoE Experts on Disk |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3.6-35B-A3B`** (`IQ4_XS`) | `1.60 GiB` | `0.85 GiB` | `0.35 GiB` | `1.75 GiB` | **`~8.95 GiB`** (`56%` of experts) | `15.94 GiB` |
| **`Gemma-4-26B-A4B`** (`Q4`) | `2.40 GiB` | `0.85 GiB` | `0.35 GiB` | `1.75 GiB` | **`~8.15 GiB`** (`79%` of experts) | `10.26 GiB` |
| **`Qwen4-35B-A3B`** (`IQ4_NL` + PLE) | `~2.2 GiB` | `~1.0 GiB` | `~0.45 GiB` | `1.75 GiB` | **`~8.1 GiB`** (shared w/ PLE cache) | `~17.6 GiB` + `11 GiB` PLE |

### Co-Residency Impact Calculation

Because M1 executes only one GPU turn at a time, a co-resident sub-agent can **share the activation scratch `MTLHeap`** (`0` extra scratch bytes) if the coordinator serializes turns, so its net **Memory Ledger** tax is strictly `weights + sub-agent Prefix State`:

- **Sub-agent tax `≤ 1.7 GiB`** (`Qwen3.5-0.8B` `Q8_0` `0.88 GiB` total; `Qwen3.5-2B` `Q4_K_M` `1.35 GiB` total at 8K): leaves **`7.25–8.07 GiB`** for `Qwen3.6-35B-A3B`'s **Expert Cache** (still near the `≥ 90%` warm-hit knee). **Genuinely co-resident-viable.**
- **Sub-agent tax `~2.9–3.2 GiB`** (`Qwen3.5-4B` `2.90 GiB` total; `Dory1.0-4B` `~3.05 GiB` total; `Gemma-4-E2B` `~3.0 GiB` total): cuts `Qwen3.6-35B-A3B`'s **Expert Cache** to **`~5.8–6.0 GiB`** (`~37%` of `15.94 GiB` experts), increasing NVMe miss stalls during main-model decode. Viable only on `Gemma-4-26B-A4B` (`~5.1 GiB` = `50%` of its smaller `10.26 GiB` expert pool) or at the `14.0 GiB` ceiling.
- **Sub-agent tax `≥ 4.5 GiB`** (`Gemma-4-E4B`, `Granite-4.0-H-Tiny`, `LFM2-8B-A1B`, `Qwen3.5-9B`): **cannot co-reside** with an **Expert-Streamed** MoE without collapsing **Expert Cache** hit rates. Must run via **Model-Swap Turn**.

### Break-Even Latency: Co-Residency vs. **Model-Swap Turn**

| Sub-Agent Workload Pattern | Round-Trip Swap Tax (`~1.0 s` out + `~1.0 s` back) | Active Turn Duration | Verdict |
|---|---:|---:|---|
| Frequent micro-triage / tool routing / single-grep classification (`~50–150` gen tokens) | `~2.0 s` (`40–65%` of turn) | `~1–3 s` | **Co-resident `≤ 1.7 GiB` wins** (`Qwen3.5-2B` or `0.8B`) |
| Multi-step file search, code edit, or long-log summarization (`4K–16K` prompt, `500–2K` gen tokens) | `~2.0 s` (`< 8%` of turn) | `~25–90 s` | **Model-Swap Turn wins** (`Qwen3.5-9B` or `Qwen3.5-4B`) |

---

## 2. Open-Weight Sub-Agent Survey (0.5B–4B & 7B–9B)

### 2.1 Exact Supported Architectures in `m1infer` Today

Checked directly against [`src/weights/gguf.cpp:343-345`](../../src/weights/gguf.cpp) and `src/core/`:
- **Production serve runners:** `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`, `gemma4` (dense without PLE/shared-KV), `gemma4` MoE (`gemma4moe`).
- **Draft-only internal runners:** `gemma4-assistant` (cross-attends target KV), `qwen2` (`qwen2_draft_runner.hpp:21-30` — strictly draft-only, hard-capped at `650 MiB`, no HTTP/chat-template surface).
- **Important verification on `qwen35`:** [`src/core/qwen35_runner.cpp:65-86, 505-515`](../../src/core/qwen35_runner.cpp) reads `n_layers`, `n_kv_heads`, `ssm_group_count`, `ssm_time_step_rank` dynamically from GGUF metadata and explicitly falls back to tied `token_embd.weight` when `output.weight` is absent (`output_weight_ = token_embd_; // Tied LM head`). **All four dense `Qwen3.5` sizes (`0.8B`, `2B`, `4B`, `9B`) match this runner.**
- **Important blocker on `gemma4` edge models:** [`src/core/gemma4_runner.cpp:90-102`](../../src/core/gemma4_runner.cpp) throws `std::runtime_error` whenever `gemma4.attention.shared_kv_layers != 0` or `gemma4.embedding_length_per_layer_input != 0`, explicitly blocking `Gemma-4-E2B` and `Gemma-4-E4B` until both features are implemented.

### 2.2 Master Candidate Comparison Table

**Prefix State Calculation Methodology:** `m1infer` stores attention KV in `Q8_0` (`34 B / 32 elems = 1.0625 B/elem`; `FP16` is `1.88×` larger) and `GatedDeltaNet` recurrent state in strict `FP32` (`n_gdn_layers × n_v_heads × 128 × 128 × 4 B` + conv buffer, constant with sequence length). Estimated M1 decode tok/s assumes `~55 GB/s` effective Metal GEMV bandwidth (~80% of `68.25 GB/s`, calibrated against measured `Qwen3.5-4B` `14–16 tok/s` at `2.71 GiB` and `Qwen2.5-0.5B` `64.9 tok/s` at `0.49 GiB` in [`2026-12-23-external-draft-qwen3next.md`](2026-12-23-external-draft-qwen3next.md)).

#### Tier A: Co-Resident Candidates (0.5B–4B Effective / Dense & Looped)

| Model | Active / Total Params | Architecture & Layer Mix | Weights (`Q4_K_M` / `Q8_0`) | 8K **Prefix State** (`Q8_0` KV + SSM) | Est. M1 Decode (`Q4`) | Key Verified Benchmarks (Coding / Tool / Reasoning) | License | `m1infer` Compatibility | Co-Residency Fit (`13.5 GiB` w/ 35B MoE) |
|---|---:|---|---:|---:|---:|---|---|---|---|
| **`Qwen3.5-0.8B`** | 0.8B / 0.8B | `qwen35`: 24L (18 GDN + 6 Full, `8Q/2KV`, `d=256`, `h=1024`, tied) | `0.53 GiB` / `0.81 GiB` | **`~69 MiB`** (`51` KV + `18` SSM) | `~60–75 t/s` | Native 256K ctx, tool/thinking templates; micro routing/classification only | Apache 2.0 | **Ready today** (`qwen35`) | **Easy** (`~0.6–0.9 GiB` total) |
| **`Qwen3.5-2B`** | 2.0B / 2.0B | `qwen35`: 24L (18 GDN + 6 Full, `8Q/2KV`, `d=256`, `h=2048`, tied) | **`1.28 GiB`** / `2.01 GiB` | **`~69 MiB`** (`51` KV + `18` SSM) | **`~32–40 t/s`** | Native 256K ctx, XML tool-calling + thinking modes; strong sub-2B agent triage | Apache 2.0 | **Ready today** (`qwen35`) | **Good** (`~1.35 GiB` total at Q4) |
| **`Qwen3.5-4B`** | 4.0B / 4.0B | `qwen35`: 32L (24 GDN + 8 Full, `16Q/4KV`, `d=256`, `h=2560`, tied) | `2.71 GiB` (`UD-Q4_K_XL`) / `~4.4 GiB` | **`~185 MiB`** (`136` KV + `49` SSM) | **`14–16 t/s`** *(measured)* | MMLU-Pro `79.1`, GPQA `76.2`, LiveCodeBench v6 `55.8`, BFCL-V4 `50.3` | Apache 2.0 | **Production-validated** (`qwen35`) | **Tight** (`~2.9 GiB` cuts Expert Cache ~32%) |
| **`Dory1.0-4B`** *(Looped nGPT)* | 4.0B / 4.0B *(elastic $k=1,2,4$)* | `dory`: 36 blocks / 72 sublayers (`8+20+8`), nGPT, 3:1 SWA-1024 + Full (`16Q/4KV`, `d=256`) | `~2.5 GiB` (`Q4`) / `2.84 GiB` (`Q5_K_M`) | **`~210 MiB`** *(flat across $k$ via `last_loop`)* | `16–19` ($k=1$) / `10–12` ($k=2$) / `6.5–8` ($k=4$) | SWE-bench Verified `50.3% → 59.5% → 61.8%`; Terminal-Bench v2.1 `12.5% → 22.2%`; IFBench `79.0%`; GPQA `72.4%` | `OpenMDW-1.1` | **New runner required** (nGPT SLERP + loop + last-loop KV; `llama.cpp#30306`) | **Tight** (`~2.7–3.1 GiB`); high decode latency at $k=4$ |
| **`Gemma-4-E2B`** | 2.3B eff / **5.1B total** | `gemma4`: 35L (4:1 SWA-512 + Global, `1KV`, `20` shared-KV, PLE `d=256`) | `~2.8–3.1 GiB` / `~5.1 GiB` | **`~29 MiB`** | `~22–28 t/s` *(eff 2.3B active)* | LiveCodeBench v6 `44.0%`, TAU2-Bench `29.4%`, 128K ctx | Apache 2.0 | **Blocked** (`gemma4_runner.cpp:90-102` rejects shared-KV & PLE) | **Tight** (PLE bloats RAM to ~3.0 GiB!) |
| **`Gemma-4-E4B`** | 4.5B eff / **8.0B total** | `gemma4`: 42L (5:1 SWA-512 + Global, `2KV`, `18` shared-KV, PLE `d=256`) | `~4.6 GiB` / `~8.2 GiB` | **`~45–79 MiB`** | `~14–18 t/s` *(eff 4.5B active)* | LiveCodeBench v6 `52.0%`, TAU2-Bench `57.5%`, 128K ctx | Apache 2.0 | **Blocked** (same shared-KV + PLE blockers) | **No** (`~4.7 GiB` too large to co-reside) |
| **`Qwen3-4B-Instruct-2507`** | 4.0B / 4.0B | `qwen3`: 36L all Full Attn (`32Q/8KV`, `d=128`, QK-Norm), non-thinking | `~2.50 GiB` / `~4.28 GiB` | **`~612 MiB`** (`3.3×` Qwen3.5-4B!) | `~18–20 t/s` | Strong fast non-thinking coding & 256K ctx; high KV tax | Apache 2.0 | **New runner** (`qwen3` QK-Norm; `qwen2` draft lacks QK-Norm & serve path) | **Tight** (`~3.1 GiB` at 8K due to KV) |
| **`Qwen2.5-Coder-3B`** | 3.1B / 3.1B | `qwen2`: 36L all Full Attn (`16Q/2KV`, `d=128`) | `~1.93 GiB` / `~3.29 GiB` | `~153 MiB` | `~24–28 t/s` | Strong legacy code completion; weaker modern multi-tool agentics than Qwen3.5 | Qwen Research | **Partial** (`qwen2_draft_runner` exists but is draft-only/650 MiB cap) | **Borderline** (`~2.1 GiB`), superseded by `Qwen3.5-2B/4B` |
| **`Phi-4-mini-instruct`** | 3.8B / 3.8B | `phi3`: 32L Full Attn (`24Q/8KV`, `d=128`) | `~2.49 GiB` / `~4.08 GiB` | **`~544 MiB`** | `~18–21 t/s` | Strong STEM/Python reasoning; weaker tool-calling ecosystem than Qwen3.5 | MIT | **New runner** (`phi3`) | **Tight** (`~3.0 GiB` w/ 8K KV) |
| **`Ministral-3-3B`** | 3.0B / 3.0B | Mistral dense edge transformer (SWA/GQA) | `~2.0 GiB` / `~3.4 GiB` | `~150–250 MiB` | `~22–26 t/s` | Good Apache 2.0 edge function-calling; trails Qwen3.5-4B on SWE/coding | Apache 2.0 | **New runner** (`mistral3`) | **Borderline** (`~2.2 GiB`) |
| **`LFM2.5-1.2B-Instruct`** | 1.2B / 1.2B | `lfm2`: hybrid gated short-conv + GQA | `~0.73 GiB` / `~1.25 GiB` | `~40–60 MiB` | `~55–65 t/s` | Ultra-fast edge triage/extraction; limited complex code reasoning | LFM Open License | **New runner** (`lfm2` short-conv kernels) | **Easy** (`~0.8 GiB`), but high eng cost vs `Qwen3.5-2B` |

#### Tier B: Fast **Model-Swap Turn** Candidates (7B–9B Dense & Tiny-Active MoE)

| Model | Active / Total Params | Architecture & Layer Mix | Weights (`Q4_K_M` / `Q8_0`) | 8K **Prefix State** (`Q8_0`) | Est. M1 Decode (`Q4`) | Key Verified Benchmarks | License | `m1infer` Compatibility |
|---|---:|---|---:|---:|---:|---|---|---|
| **`Qwen3.5-9B`** | 9.0B / 9.0B | `qwen35`: 32L (24 GDN + 8 Full, `16Q/4KV`, `d=256`, `h=4096`) | **`5.68 GiB`** / `9.53 GiB` | **`~185 MiB`** | **`~8.5–10 t/s`** | **MMLU-Pro `82.5`, GPQA `81.7`, LiveCodeBench v6 `65.6`, BFCL-V4 `66.1`, TAU2 `79.1`, SWE-bench Verified `~61.0%`** | Apache 2.0 | **Ready today** (`qwen35`, zero new code) |
| **`Granite-4.0-H-Tiny`** | **1.0B** / 7.0B | `granitehybrid`: 40L Mamba-2 + GQA MoE (128K ctx) | `~4.3–4.6 GiB` / `~7.5 GiB` | `~50–80 MiB` | **`~45–55 t/s`** *(1B active!)* | Strong enterprise BFCL / IFEval / structured tool calling; weaker deep SWE than 9B dense | Apache 2.0 | **New runner** (Mamba-2 + MoE) |
| **`LFM2-8B-A1B`** | **1.5B** / 8.3B | `lfm2moe`: hybrid gated short-conv + GQA MoE | `5.05 GiB` / `~8.8 GiB` | `~60–100 MiB` | **`~35–42 t/s`** *(1.5B active!)* | Fast edge coding/tool calling; punches at ~3B–4B dense quality with 1.5B decode cost | LFM Open License | **New runner** (`lfm2moe` short-conv + MoE) |
| **`Qwen2.5-Coder-7B`** | 7.6B / 7.6B | `qwen2`: 28L Full Attn (`28Q/4KV`, `d=128`) | `~4.68 GiB` / `~8.10 GiB` | `~238 MiB` | `~10–12 t/s` | Strong legacy pure code gen; outperformed on agentic tool use & SWE by `Qwen3.5-9B` | Apache 2.0 | **Partial** (`qwen2_draft` would need full serve promotion) |

### 2.3 Key Engineering Takeaways from the Model Survey

1. **The `Gemma-4-E2B` / `E4B` PLE Trap on 16 GiB M1:** Google's "E" naming denotes *effective* active compute parameters (`2.3B` / `4.5B`), not memory footprint. Because **Per-Layer Embeddings (PLE)** add `256`-dim per-layer lookup tables across a `262K` vocabulary, total weights are `5.1B` (`~2.8–3.1 GiB` `Q4_K_M`) and `8.0B` (`~4.6 GiB` `Q4_K_M`)—making `E2B` larger in unified RAM than `Qwen3.5-4B` (`2.71 GiB`) while trailing `Qwen3.5-4B` on coding (`LiveCodeBench v6 44.0%` vs `55.8%`). Unless PLE tables are NVMe-streamed like `qwen4exp` (adding latency and complexity), `Gemma-4-E2B/E4B` offer **negative ROI** over `Qwen3.5-2B/4B` for `m1infer`.
2. **Hybrid Linear/SWA KV Advantage Is Decisive for Co-Residency:** At 8K context (`Q8_0` KV), pure-attention 4B models (`Qwen3-4B`: `612 MiB`, `Phi-4-mini`: `544 MiB`) consume **`3×` to `9×` more Prefix State** than `Qwen3.5-2B` (`69 MiB`) or `Qwen3.5-4B/9B` (`185 MiB`). At 32K context (realistic repo grep/file summaries), `Qwen3-4B` balloons to `2.45 GiB` of KV alone, whereas `Qwen3.5-2B` stays at `~222 MiB` (`204 MiB` KV + `18 MiB` fixed SSM).
3. **Why Tiny-Active MoEs (`Granite-4.0-H-Tiny`, `LFM2-8B-A1B`) Are Attractive Only as Swap Models:** Because all experts must remain **RAM-Resident** for `35–55 tok/s` speed, their `4.3–5.05 GiB` total weight size disqualifies them from co-residing alongside a `35B` **Expert-Streamed** MoE. If swapped, `Qwen3.5-9B` (`5.68 GiB`) requires zero new runner code and delivers markedly stronger SWE/coding intelligence, though at `~4×` lower decode tok/s (`~9 tok/s` vs `~35–55 tok/s`).

---

## 3. Looped & Weight-Tied Transformer Architectures: Deep Dive & M1 Physics

### 3.1 Landscape of Primary Looped / Recurrent-Depth Models

| Model / Paper | Primary Source | Params (Physical) | Recurrence Structure | KV Cache Scaling w/ Loops $k$ | Coding & Agentic Capability | Practical Viability for `m1infer` |
|---|---|---|---|---|---|---|
| **`Dory1.0-4B`** (NVIDIA Nemotron Labs) | [arXiv:2611.03998](https://arxiv.org/abs/2611.03998) (Nov 2026); [HF Collection](https://huggingface.co/collections/nvidia/nemotron-labs-dory) | `3.98B` (`2.84 GiB` `Q5_K_M`) | nGPT backbone; `8` input + `20` recurrent (looped $k \in \{1,2,4\}$ w/ input re-injection) + `8` output blocks (`72` sublayers); 3:1 SWA-1024 + Full (`16Q/4KV`, `d=256`); 256K ctx | **$O(1)$ (`last_loop` mode)**: overwrites KV each loop, caching only loop $k$ (`~210 MiB` at 8K `Q8_0`) | **Production-grade:** `SWE-bench Verified 61.8%` ($k=4$), `Terminal-Bench v2.1 22.2%`, `IFBench 79.0%`, `1.3×–2.5×` fewer output tokens | **Best looped model by far, but DEFER** (requires new nGPT Metal kernels + slow per-token decode on M1 at $k=4$) |
| **`Ouro-1.4B` / `Ouro-2.6B`** (ByteDance Seed) | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) (Oct 2025) | `1.4B` (24L) / `2.6B` (48L), `h=2048` | Pretrained on `7.7T` tokens with shared transformer stack looped $R=4$ + entropy-regularized adaptive exit gate | **$O(R)$ baseline** (separate KV per recurrent step unless compressed via follow-up methods like *ResidualQuant* / *LoopVQ*) | Matches `8B–12B` dense on MATH-500 / GSM8K / HumanEval; **lacks SWE/tool-calling RLVR maturity** | **Not viable** (KV bloat + weak tool-calling ecosystem vs `Qwen3.5-2B/4B`) |
| **`Huginn-3.5B`** (`huginn-0125`, UMD) | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) (Feb 2025); [HF](https://huggingface.co/tomg-group-umd/huginn-0125) | `3.5B` (`h=5280`, `55` heads) | `2` prelude + `4` recurrent (unrolled up to $r=32$–$64$) + `2` coda; trained on `800B` tokens | **$O(r)$** if cached per step (`r=32` explodes KV); sharing degrades quality | Research PoC; scales GSM8K / HumanEval / MBPP with $r$, **no modern tool-calling or agent harness tuning** | **Not viable** (research prototype, massive bandwidth cost at $r=16$–$32$) |
| **`Mixture-of-Recursions` (MoR)** | [arXiv:2507.10524](https://arxiv.org/abs/2507.10524) (Jul 2025) | Research scales (`135M–1.7B`) | Parameter sharing + **token-level router** assigning per-token recursion depth; selective KV only for active deeper tokens | Sub-linear in $k$ (only routed tokens allocate deeper KV) | Promising Pareto frontier in pretraining compute vs loss; **no frontier coding/tool checkpoints released** | **Watch only** (architecture concept, no deployable coding sub-agent weights) |
| **`MobileLLM-LS`** (Meta) | [arXiv:2402.14905](https://arxiv.org/abs/2402.14905) (Feb 2024) | `125M–350M` | Immediate block-wise weight sharing (each layer executes twice consecutively) + deep-thin layout | Standard per-virtual-layer KV (`2×` depth) | Sub-billion mobile chat/API calling; far below coding sub-agent threshold | **Not viable** (too small for coding agents) |

### 3.2 Deep Dive: `Dory1.0-4B` ([arXiv:2611.03998](https://arxiv.org/abs/2611.03998))

`Dory1.0-4B` solves two of the three historical blockers that plagued `Ouro` and `Huginn`:

1. **Hyperspherical Stability via nGPT:** Standard RMSNorm transformers diverge or suffer "overthinking" instability when looped deeply. Dory adopts the **Normalized Transformer (nGPT)** formulation—constraining all weight matrices, hidden states, and Q/K vectors to the unit hypersphere (`L2`-normalized) and replacing additive residual updates with learnable spherical interpolation (eigen learning rates $\alpha$)—eliminating RMSNorm layers and stabilizing 1–4 recurrent passes over a 20-layer shared block.
2. **Flat KV Footprint (`recurrent_kv_cache_mode = last_loop`):** Instead of allocating $k \times$ KV memory across recurrent passes, Dory overwrites the recurrent block's attention KV entries on each iteration, persisting **only the final ($k$-th) loop's K/V** into the cache. For `36` attention layers (`9` global + `27` SWA-1024, `4` KV heads, `d_head = 256`), 8K **Prefix State** in `m1infer` `Q8_0` stays strictly **`~210 MiB`** (`153 MiB` global + `57 MiB` SWA) regardless of $k$.
3. **RLVR Agentic Post-Training & Benchmark Scaling (`arXiv:2611.03998`):**

| Benchmark | `Dory1.0-4B` ($k=1$) | `Dory1.0-4B` ($k=2$) | `Dory1.0-4B` ($k=4$) | Reference (`Qwen3.5-9B` / Notes) |
|---|---:|---:|---:|---|
| **SWE-bench Verified** | `50.30%` | `59.50%` | **`61.80%`** | Matches/exceeds `Qwen3.5-9B` (`~61.0%`) |
| **Terminal-Bench v2.1** | `12.50%` | `18.10%` | **`22.20%`** | Agentic CLI execution |
| **IFBench** | `74.29%` | `77.94%` | **`79.00%`** | Strict instruction constraints |
| **AA-LCR** (Long-Context) | `63.00%` | `71.00%` | **`73.00%`** | 256K context reasoning |
| **GPQA Diamond** | `69.19%` | **`72.41%`** | `72.16%` | Trails `Qwen3.5-9B` (`81.7%`): **loops scale reasoning, not parametric knowledge** |
| **GDPval-AA v2** | `815 Elo` | — | **`967 Elo`** | Knowledge-work Elo |

### 3.3 Apple M1 Bandwidth & Compute Physics of Looped Transformers

A common misconception is that weight-tied looping is "cheap" because the weights are reused in cache. **On base Apple M1 (`16 GiB`, `68.25 GB/s`, `8 MiB` SLC), this is false for batch-1 LLM decode:**

- **Why L2/SLC Reuse Is Zero:** `Dory1.0-4B` (`Q5_K_M`, `2.84 GiB` total) has `~0.48 GiB` in untied `131K × 2560` input/output embeddings and `~2.36 GiB` across its `36` transformer blocks (`~65.6 MiB/layer`). The `20`-layer shared recurrent block is **`~1.31 GiB`**—**`~164×` larger than the M1's `8 MiB` System Level Cache** (and `~1,000×` larger than GPU L2). By the time layer 1 of the recurrent block finishes, layer 0's weights have been completely evicted; every loop iteration $k$ **re-reads the entire `1.31 GiB` recurrent block from unified LPDDR4X RAM**.
- **Exact Per-Token Bandwidth & Prefill Compute Scaling on M1 (`Dory1.0-4B` `Q5_K_M`):**

| Loop Depth $k$ | Effective Layers (`8 + 20k + 8`) | Weights Read / Decode Token *(excl. embed lookup)* | M1 Decode Ceiling (`@ 55 GB/s`) | Expected Real M1 Decode | Prefill Compute Multiplier (vs $k=1$) | Output Token Multiplier (`arXiv:2611.03998`) | Net Wall-Clock Decode (vs $k=1$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **$k = 1$** | `36` (`1.00×`) | `~2.60 GiB` | `~21.2 t/s` | **`~16–19 t/s`** | `1.00×` (~4B prefill) | `1.0×` | `1.00×` |
| **$k = 2$** | `56` (`1.56×`) | `~3.91 GiB` | `~14.1 t/s` | **`~10–12 t/s`** | `1.56×` (~6.2B prefill) | `~0.65–0.85×` | `~1.0–1.3×` |
| **$k = 4$** | `96` (`2.67×`) | `~6.53 GiB` | `~8.4 t/s` | **`~6.5–8 t/s`** | **`2.67×`** (~10.7B prefill!) | **`0.40–0.77×`** (`1.3×–2.5×` fewer tokens) | **`~1.0–1.9×`** |

**Three M1 Physics Conclusions:**
1. **Looped decode at $k=4$ is bandwidth-equivalent to a `~10–11B` dense `Q4` model** (`6.53 GiB` streamed/token vs `5.68 GiB` for `Qwen3.5-9B` `Q4_K_M`), and its **Cold Prefill** compute is `2.67×` slower than a `4B` dense model (~10.7B dense equivalent on M1's `~1.3–1.4 TFLOP/s` GEMM ceiling).
2. **Shorter latent-reasoning outputs claw back part of the decode slowdown:** Because Dory emits `1.3×–2.5×` fewer tokens at $k=4$ on agentic tasks, total *decode* wall-clock time is often comparable to a verbose `4B` thinking model—while keeping `61.8%` SWE-bench accuracy inside **`2.84 GiB` of weights** (half of `Qwen3.5-9B`'s `5.68 GiB` `Q4_K_M`).
3. **Engine Cost for `m1infer` Is High:** Supporting `Dory1.0-4B` (cf. `ggml-org/llama.cpp#30306`) requires new nGPT Metal kernels (unit-sphere `L2` normalization, learnable $\alpha$ spherical residual interpolation, Q/K unit-sphere scaling), input-block activation re-injection across loops, last-loop KV overwrite semantics inside the paged radix tree, and handling a non-Apache license (`OpenMDW-1.1`). Compared to `Qwen3.5-9B` (swap, zero new code) and `Qwen3.5-2B/4B` (co-resident/swap, zero new code), building a `dory` runner is **not justified for v1/v2 unless tight co-resident 9B-class SWE accuracy becomes a hard requirement**.

---

## 4. Definitive Answer: Can You Loop an Arbitrary Pretrained Non-Looped Model at Inference Time?

**Short answer: No—not reliably and not as a free intelligence upgrade.** Naively looping layers of a standard pretrained transformer causes severe representation drift and accuracy collapse. Where narrow training-free looping tricks exist in recent literature, they require per-sample search or careful layer-range restrictions, deliver only modest gains, break static KV caching, and still pay full M1 memory-bandwidth cost on every repeated layer.

### 4.1 Why Naive Looping Fails (Primary Literature)

- **Depth-Specialized, Non-Idempotent Layer Maps ([*Transformer Layers as Painters*, Sun et al., arXiv:2407.09298](https://arxiv.org/abs/2407.09298)):** Sun et al. systematically perturbed frozen pretrained transformers (Llama, Pythia) by skipping, reversing, parallelizing, and repeating layers. While middle layers share a common representation space (the "painters on a shared canvas" model) and degrade gracefully under *skipping* or minor reordering, **simply replacing/repeating layers in a loop causes sharp accuracy collapse**. Each pretrained layer $f_\ell$ expects activations on the manifold produced by $f_{\ell-1} \circ \dots \circ f_1$; feeding $h_{\ell_{\text{end}}}$ back into $f_{\ell_{\text{start}}}$ pushes the residual stream **out-of-distribution (OOD)** in norm, direction, and attention-key geometry relative to both the looped block and the final RMSNorm / LM head.
- **No Contractive Fixed-Point Objective:** Native looped models (*Dory* via nGPT unit-sphere constraints + input re-injection; *Ouro* via entropy-regularized exit loss; *Huginn* via truncated BPTT with randomized recurrence depth) are explicitly trained so that repeated iterations form a stable convergent refinement operator. Standard causal LMs are trained strictly for a fixed `1`-pass depth $L$.
- **KV Cache & RoPE Mismatch:** Even if hidden states didn't diverge, attention layers inside a looped non-looped model were never trained to overwrite (`last_loop`) or cross-attend across loop-indexed KV states.

### 4.2 Complete Taxonomy: Inference-Time vs. Trained Depth Adaptation

| Category | Representative Primary Sources | Requires Weight Training? | Mechanism | Effect on Accuracy / Speed on M1 | Viable for `m1infer`? |
|---|---|---:|---|---|---|
| **1. Naive Inference-Time Looping** | *Transformer Layers as Painters* ([arXiv:2407.09298](https://arxiv.org/abs/2407.09298)) | No | Re-feed middle-layer outputs back into earlier layers of a frozen non-looped LLM | **Catastrophic OOD representation drift & accuracy collapse** + linear bandwidth slowdown | **No (do not attempt)** |
| **2. Constrained / Searched Training-Free Looping** | *Inner Loop Inference* ([arXiv:2602.14759](https://arxiv.org/abs/2602.14759)); *PoLar / CoLa: Skip a Layer or Loop It?* ([arXiv:2507.07996](https://arxiv.org/abs/2507.07996) / ICML 2026 [arXiv:2606.06574](https://arxiv.org/abs/2606.06574)) | No (PoLar uses MCTS or lightweight trained router) | Restricts looping to tuned uniform middle sub-blocks (*Inner Loop*) or searches per-sample skip/loop "Programs of Layers" (*PoLar*) | Modest benchmark bumps (or skips layers on >75% easy samples); **per-sample search overhead, breaks static KV Prefix Tree, pays full M1 bandwidth per loop** | **No** (too brittle & incompatible with paged KV/SSM **Prefix Checkpoints**) |
| **3. Training-Free Acceleration That *Does* Work** | *Draft & Verify* ([arXiv:2309.08168](https://arxiv.org/abs/2309.08168)); External / MTP Speculation; Token-space `reasoning_budget` | No | **Skip** selected intermediate layers to draft tokens, then verify losslessly in 1 full pass (`1.73–1.99×` speedup); or spend extra compute in token-space CoT | **Lossless output parity** (*Draft & Verify*) or proven accuracy scaling (`reasoning_budget`), zero OOD drift | **Yes** (`m1infer` already invests in MTP/external drafting & `reasoning_budget`; *Draft & Verify* is a future dense-decode lever) |
| **4. Post-Trained / Uptrained Depth Adaptation** | *LayerSkip* ([arXiv:2404.16710](https://arxiv.org/abs/2404.16710)); *Relaxed Recursive Transformers* ([arXiv:2410.20672](https://arxiv.org/abs/2410.20672)) | **Yes** (continued pretraining / LoRA uptraining) | Progressive layer dropout + shared early-exit loss (*LayerSkip*), or tie layers + add depth-wise LoRA specialization (*Relaxed Recursive*) | Recovers most dense quality in compressed/early-exit models, enables self-speculation | **Only if upstream releases checkpoints** (`m1infer` is an inference engine, not a trainer) |
| **5. Native Looped Pretraining** | *Dory1.0-4B* ([arXiv:2611.03998](https://arxiv.org/abs/2611.03998)); *Ouro* ([arXiv:2510.25741](https://arxiv.org/abs/2510.25741)); *Huginn* ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)); *MoR* ([arXiv:2507.10524](https://arxiv.org/abs/2507.10524)) | **Yes** (multi-trillion-token pretraining + RLVR) | Weight-tied recurrent core trained end-to-end for iterative latent refinement | True elastic depth (`Dory` +11.5 pts SWE-bench $k=1 \to 4$), flat KV w/ `last_loop`; still bandwidth-bound per loop on M1 | **Watch `Dory` family** (defer runner until justified by workload gap) |

---

## 5. Actionable Recommendations for Parent Map #253

1. **Zero-Code Sub-Agent Tier (Test Immediately on Existing `qwen35` Runner):**
   - **Co-resident micro/light candidate:** Pull `unsloth/Qwen3.5-2B-GGUF` (`Q4_K_M` `1.28 GiB`, `~69 MiB` 8K **Prefix State**) and verify numerical parity + Quiet Run M1 throughput on the existing `qwen35` runner (zero new kernels or parser code). Keep `Qwen3.5-0.8B` (`Q8_0` `0.81 GiB`) only if a sub-1 GiB pure router is needed.
   - **Mid/Heavy Model-Swap Turn candidate:** Pull `unsloth/Qwen3.5-9B-GGUF` (`Q4_K_M` `5.68 GiB`, `~185 MiB` 8K **Prefix State**) and benchmark a real **Sub-agent Handoff** (**Model-Swap Turn** from `Qwen3.6-35B-A3B` → `Qwen3.5-9B` → back to `Qwen3.6-35B-A3B`) alongside `Qwen3.5-4B` (`2.71 GiB`).
2. **Gate Any Co-Resident Coordinator Extension on Empirical Expert-Cache Sensitivity:**
   - Before modifying `ModelCoordinator` (ADR-0006) to allow dual-model residency, measure `Qwen3.6-35B-A3B` and `Gemma-4-26B-A4B` warm **Expert Cache** hit-rate and decode tok/s with the **Expert Cache** artificially reduced by `1.4 GiB` (simulating co-resident `Qwen3.5-2B`) and by `2.9 GiB` (simulating co-resident `Qwen3.5-4B`). Only invest in dual-residency if micro-turn sub-agent calls are frequent enough that `~2.0 s` swap round-trips beat the measured **Expert Cache** penalty.
3. **Do NOT Build New Runners for `Gemma-4-E2B/E4B`, `Ouro`, `Huginn`, `Granite-4.0-H-Tiny`, `LFM2-8B-A1B`, or `Dory1.0-4B` Yet:**
   - `Gemma-4-E2B/E4B` fail co-residency math due to PLE weight bloat (`3.0–4.6 GiB`) and require PLE + shared-KV implementation in `gemma4_runner.cpp`.
   - `Dory1.0-4B` is the single strongest watch-list item if future agent workloads demand `60%+` SWE-bench quality inside `< 3 GiB` RAM, but on M1 its `k=4` decode (`~6.5–8 tok/s`) is slower per token than swapping to zero-code `Qwen3.5-9B` (`~8.5–10 tok/s`).
   - Do **not** pursue inference-time looping of existing non-looped `m1infer` models; stick to MTP/external drafting and `reasoning_budget`.

---

## Primary Sources

1. **NVIDIA Nemotron Labs (2026).** *Dory1.0-4B: A Looped Normalized-GPT.* [arXiv:2611.03998](https://arxiv.org/abs/2611.03998); Hugging Face Collection [`nvidia/nemotron-labs-dory`](https://huggingface.co/collections/nvidia/nemotron-labs-dory); `llama.cpp` support PR `ggml-org/llama.cpp#30306`.
2. **Alibaba Qwen Team (2026).** *Qwen3.5 Small Dense Series* (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` model cards & `config.json` on Hugging Face; `unsloth/Qwen3.5-{0.8B,2B,9B}-GGUF`).
3. **Google DeepMind (2026).** *Gemma 4 Edge Models* (`google/gemma-4-E2B`, `google/gemma-4-E4B` model cards, `config.json`, DeepMind blog & `unsloth/gemma-4-{E2B,E4B}-it-GGUF`).
4. **ByteDance Seed et al. (2025).** *Scaling Latent Reasoning via Looped Language Models (Ouro-1.4B & Ouro-2.6B).* [arXiv:2510.25741](https://arxiv.org/abs/2510.25741).
5. **Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn-3.5B).* [arXiv:2502.05171](https://arxiv.org/abs/2502.05171); [`tomg-group-umd/huginn-0125`](https://huggingface.co/tomg-group-umd/huginn-0125).
6. **Bae, S., Kim, Y., Bayat, R., Kim, S., Ha, J., Schuster, T., Fisch, A., Harutyunyan, H., Ji, Z., Courville, A., & Yun, S.-Y. (2025).** *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation.* [arXiv:2507.10524](https://arxiv.org/abs/2507.10524).
7. **Bae, S., Fisch, A., Harutyunyan, H., Ji, Z., Kim, S., & Schuster, T. (2024).** *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA.* [arXiv:2410.20672](https://arxiv.org/abs/2410.20672).
8. **Sun, Q., Pickett, M., Nain, A. K., & Jones, L. (2024).** *Transformer Layers as Painters.* [arXiv:2407.09298](https://arxiv.org/abs/2407.09298).
9. **Lys, J., Gripon, V., Pasdeloup, B., Marmoret, A., Mauch, L., Cardinaux, F., & Hacene, G. B. (2026).** *Inner Loop Inference for Pretrained Transformers: Unlocking Latent Capabilities Without Training.* [arXiv:2602.14759](https://arxiv.org/abs/2602.14759).
10. **Li, Z., Li, Y., & Zhou, T. (2025/2026).** *Skip a Layer or Loop It? Test-Time Depth Adaptation of Pretrained LLMs* ([arXiv:2507.07996](https://arxiv.org/abs/2507.07996)) / ICML 2026 *Learning Program-of-Layers in LLMs* ([arXiv:2606.06574](https://arxiv.org/abs/2606.06574)).
11. **Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., Aly, A. A., Chen, B., & Wu, C.-J. (2024).** *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding.* [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).
12. **Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., & Mehrotra, S. (2023).** *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding.* [arXiv:2309.08168](https://arxiv.org/abs/2309.08168).
13. **Liu, Z., Zhao, C., Iandola, F., Lai, C., Tian, Y., Fedorov, I., Xiong, Y., Chang, E., Shi, Y., Krishnamoorthi, R., Lai, L., & Chandra, V. (2024).** *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases.* [arXiv:2402.14905](https://arxiv.org/abs/2402.14905).
14. **IBM Granite Team (2025).** *Granite 4.0 Hybrid Models* (`ibm-granite/granite-4.0-h-tiny`, `granite-4.0-h-micro`).
15. **Liquid AI (2025/2026).** *LFM2-8B-A1B & LFM2.5-1.2B-Instruct* (`LiquidAI/LFM2-8B-A1B`, `LiquidAI/LFM2.5-1.2B-Instruct`).
16. **Local `m1infer` Codebase & Empirical Baselines:** [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md), [`GLOSSARY.md`](../../GLOSSARY.md), [`src/weights/gguf.cpp`](../../src/weights/gguf.cpp), [`src/core/qwen35_runner.cpp`](../../src/core/qwen35_runner.cpp), [`src/core/gemma4_runner.cpp`](../../src/core/gemma4_runner.cpp), [`src/core/include/m1infer/core/qwen2_draft_runner.hpp`](../../src/core/include/m1infer/core/qwen2_draft_runner.hpp), [`docs/research/2026-12-23-qwen35-bucket.md`](2026-12-23-qwen35-bucket.md), [`docs/research/2026-12-23-external-draft-qwen3next.md`](2026-12-23-external-draft-qwen3next.md).
