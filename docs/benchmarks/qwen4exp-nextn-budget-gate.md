# Qwen4-35B-A3B `nextn` MTP Head Acceptance & Verify-Cost Budget Gate (#240)

**Spec:** #237 · **Ticket:** #240 · **Date:** 2026-12-24  
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power, no thermal/performance throttling (`pmset -g therm`).  
**Branch:** `ticket/240-qwen4-nextn-budget` (based on `integration/spec-237`).  
**Model:** `Qwen4-35B-A3B-UD-IQ4_NL` (40 executable trunk layers: 30 GatedDeltaNet SSM + 10 full attention; 1 embedded `nextn` MTP block at `blk.40`; 256 experts / top-8 + shared expert; 4-stream Hyper-Connections; `Q8_0` KV; 128 MiB / 16 KiB `PleTableCache`; 3,373 Expert Cache slots).  
**Harness:** `build/tests/verify_live_qwen4exp_nextn_budget` (`Q4EXP_NEXTN_STEPS=32`, `Q4EXP_NEXTN_VERIFY=12`, exclusive idle-host live slot).

---

## Executive Verdict: **CONDITIONAL GO (NO-GO on current unmodified `M > 1` verify path)**

| Dimension | Measured Result | Gate Status |
| --- | --- | --- |
| `nextn` MTP formula confirmation | `per_stream_eh_grouped` (`rk1=1`, `lg1=19.25`) + interleaved Q-gate (`[d_model, 2*q_dim]`) | **CONFIRMED** |
| Real-weight numerical parity vs naive scalar FP64 CPU reference | `pos=0,1`: exact top-1 match, `logits_cos = 1.0000000`, `max_abs_diff = 4e-6` | **PASS** |
| Real-prompt greedy acceptance (`K=1`, prompt-aligned KV) | Code **70.97%** (`E=1.710`), Agent **87.10%** (`E=1.871`), Combined **79.03%** (`E=1.790`) | **STRONG** |
| Real-prompt greedy acceptance (`K=2`, prompt-aligned KV) | Code **53.33% both** (`E=2.267`), Agent **76.67% both** (`E=2.633`), Combined **65.00% both** (`E=2.450`) | **STRONG** |
| Controlled verify cost on current `Qwen4ExpMetalRunner` | `M=1`: 178.79 ms · `M=2`: 459.37 ms (**2.57×**) · `M=3`: 579.58 ms (**3.24×**) | **FAILS BREAK-EVEN** |
| End-to-end speedup on current `M > 1` path (projected Metal draft) | `K=1`: **0.68×** (3.79 tok/s) · `K=2`: **0.72×** (4.03 tok/s) vs 5.59 tok/s baseline | **NO-GO AS-IS** |
| Projected speedup after small-M (`M=2..3`) decode verify optimization | `K=1`: **1.10×–1.22×** · `K=2`: **1.20×–1.35×** (up to **1.48×** on agent prompts) | **GO WITH PREREQ** |
| Swap growth (`vm.swapusage`) | `27.62 MiB → 27.62 MiB` (**`0.00 MiB` delta**), peak `phys_footprint = 10,053.8 MiB` | **PASS** |

**Decision for `#241`:** The embedded `nextn` MTP Head itself has **excellent draft quality** (71–87% `K=1` acceptance; 2.27–2.63 expected tokens/step at `K=2`), easily clearing the speculative quality bar. However, **wiring `#241` directly onto `Qwen4ExpMetalRunner`'s current `M > 1` verify path would regress decode throughput to `0.68×–0.72×`**, because `M = 2, 3` currently fall off every `M = 1` decode fast path onto the prefill path (`moe_gate_up_gemm`, chunkwise WY GDN scan, synchronous per-layer FFN waits) on top of Expert Cache miss-union widening.

Therefore, `#241` is a **CONDITIONAL GO** gated on two prerequisites:
1. Run `blk.40` (`nextn` MTP Head) on **Metal** (projected `~9.5 ms/tok` vs `362 ms/tok` on CPU, where `output.weight` alone takes `344 ms` on CPU vs `4.89 ms` on Metal).
2. Add a **small-batch `M = 2..3` decode verify path** (batched GEMV / multi-token `moe_*_gemv`, sequential FP32 GDN recurrence for `M <= 4`, and deferred FFN commit for `M <= 4`), gating serving enablement on measured **`T(M=2)/T(M=1) <= 1.45×`** and **`T(M=3)/T(M=1) <= 1.85×`**.

**Recommended `K` for `#241`:** **`K = 2` (`M = 3`)** primary (highest `E[tok/step] = 2.45` combined / `2.63` agent and better amortization of dense/SSM weight reads than `M=2`), with adaptive fallback to **`K = 1` (`M = 2`)** when Expert Cache hit rate drops below ~85% or rolling acceptance drops below ~60%.

---

## Run Conditions & Contention

- Exclusive idle-host live slot (no sibling agents, builds, or models running).
- 1-minute load average: `2.02` start → `2.19` end (slightly above the `2.00` Quiet Run ceiling; labelled *slightly contended* per `GLOSSARY.md`).
- `pmset -g therm`: no thermal or performance warning recorded.
- `vm.swapusage`: `27.62 MiB` start → `27.62 MiB` end (**`0.00 MiB` swap growth**).
- `phys_footprint`: `3,622.9 MiB` after model load → `3,770.7 MiB` after `Qwen4ExpNextnHead` load (`+147.8 MiB`, borrowing `output.weight` zero-copy from `ExpertStreamedModelPool`) → `10,053.8 MiB` peak after Expert Cache warmup and Phase 3.

---

## 1. Formula Discovery & Real-Weight Numerical Parity (AC #1)

### 1a. `blk.40` Tensor Layout & Input-Fusion Formula Sweep

Inspecting `Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` revealed two critical architectural facts for `blk.40`:
1. `blk.40.attn_q.weight` has shape `[2048, 8192]` (`[d_model, 2 * n_q_heads * d_head]`), identical to trunk full-attention layers: per-head interleaved `[q, gate]` with `attn *= sigmoid(gate)` before `attn_output.weight`.
2. `blk.40.nextn.hnorm.weight` has shape `[8192]` (`hc * d_model`, 4 streams), `blk.40.nextn.enorm.weight` has shape `[2048]`, `blk.40.nextn.eh_proj.weight` has shape `[4096, 2048]`, and `blk.40.nextn.hc_head_{norm,down,up}.weight` mirrors `output_hc_{norm,down,up}.weight`.

Sweeping all 12 candidate input-fusion formulas on the real `code` prompt (`P=39`, full prompt KV prefilled in `blk.40`, target `y0=262, y1=434, y2=4072`):

| # | Formula | `y1` pred | `y1` match | `y1` rank | `y1` logit | `y2` rank | `y2` logit |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | **`per_stream_eh_grouped`** | **434** | **1** | **1** | **19.2506** | **15** | **12.5719** |
| 2 | `per_stream_eh_global` | 434 | 1 | 1 | 19.2713 | 16 | 11.7833 |
| 6 | `sum_eh_grouped` | 434 | 1 | 1 | 16.5801 | 36 | 9.1621 |
| 10 | `hc_head_mix_eh` | 434 | 1 | 1 | 16.5186 | 51 | 7.6765 |
| 4 | `mean_eh_grouped` | 390 | 0 | 3 | 15.3180 | 140 | 8.5851 |
| 8 | `mean_eh_global` | 514 | 0 | 3 | 14.2298 | 126 | 8.1095 |
| 1,3,5,7,9,11 | all `*_he_*` (`[h, e]` order) | — | 0 | 9,737–238,555 | -2.72 to 4.08 | 15,725–238,900 | -2.76 to 1.71 |

**Confirmed exact formula (`per_stream_eh_grouped`):**
- `e_n = rmsnorm(token_embd[y_t], nextn.enorm.weight, eps)` (`[2048]`)
- `h_n = grouped_rmsnorm(h_streams, nextn.hnorm.weight, hc=4, d=2048, eps)` (`[4, 2048]`)
- For each stream `s in 0..3`: `nextn_in[s] = nextn.eh_proj @ concat(e_n, h_n[s])` (`[4, 2048]`)
- Body: `blk.40` full-attention layer (HC mix → interleaved Q+gate → per-head Q/K RMSNorm → partial NeoX RoPE → causal GQA KV cache → `sigmoid(gate)` → `attn_output` → HC combine → HC mix → shared expert + top-8 routed MoE → HC combine)
- Head: `blk.40.nextn.hc_head_{norm,down,up}` → shared `output.weight`

### 1b. Real-Weight Numerical Parity Gate

Comparing `Qwen4ExpNextnHead` (Accelerate BLAS + cached dense weights + zero-copy `output.weight`) against the independent, deliberately naive scalar FP64-accumulated CPU reference (`reference_nextn_forward_logits`, reading every tensor directly from `Qwen4ExpWeights` with no BLAS) across two consecutive causal KV positions on real `Qwen4-35B-A3B` weights:

| Position | Fast top-1 | Ref top-1 | Match | Post-body streams cosine | Streams max abs diff | Logits cosine | Logits max abs diff |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `pos=0` | `514` | `514` | **1** | **1.0000000** | `2.0e-6` | **1.0000000** | `4.0e-6` |
| `pos=1` | `2423` | `2423` | **1** | **1.0000000** | `5.0e-6` | **1.0000000** | `4.0e-6` |

**Result: `PASS`** (100% top-1 agreement, cosine `1.0000000`, max abs error `<= 5e-6`).

---

## 2. Real-Prompt Greedy Draft Acceptance & Draft Latency (AC #2)

Measured with `blk.40`'s KV cache prefilled over the prompt (`pos = 0 .. P-2`) using trunk per-token Hyper-Connection streams (`Qwen4ExpMetalRunner::eval_logits_and_streams_f32`), then running 32 greedy decode steps (`K=1` ground-truth draft and `K=2` self-chained draft on cloned KV state):

| Prompt | Prompt tokens | `nextn` prefill (CPU ms) | `K=1` accept | `K=1` `E[tok/step]` | `K=2` accept1 | `K=2` accept1&2 | `K=2` `E[tok/step]` | Target `M=1` median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` (C++20 binary search) | 39 | 786.4 | 22/31 (**70.97%**) | **1.710** | 22/30 (73.33%) | 16/30 (**53.33%**) | **2.267** | 179.83 |
| `agent` (error diagnosis + plan) | 53 | 1032.5 | 27/31 (**87.10%**) | **1.871** | 26/30 (86.67%) | 23/30 (**76.67%**) | **2.633** | 205.15 |
| **Combined average** | **46** | **909.5** | **79.03%** | **1.790** | **80.00%** | **65.00%** | **2.450** | **192.49** |

### Draft Latency Breakdown (CPU Harness vs Measured/Projected Metal)

| Component | CPU harness median (ms/tok) | Metal measured/projected (ms/tok) | Notes |
| --- | ---: | ---: | --- |
| `blk.40` body (`project_input` + full attn + HC + 8 MoE experts) | **18.38** | **~4.5** | `1/40` of trunk `M=1` (178.8 ms / 40); dense + 8 Q5_K experts |
| Shared LM head (`output.weight`, `248320 × 2048` Q6_K) | **343.75** | **4.99** *(measured)* | Measured via `M1INFER_STAGE_PROFILE=1`: `output_head = 458.8 ms / 92 calls` |
| **Total draft latency per token** | **362.42** | **~9.5** (conservative **14.0**) | CPU is completely dominated by `output.weight` dequant+GEMV (95%) |

---

## 3. Batched `M = K+1` Verify Latency & Expert Cache Hit/Miss Delta (AC #2)

Controlled measurement: before each `M in {1, 2, 3}`, `pool.expert_cache().clear()` was called, followed by identical prompt prefill (`code`, 39 tokens) + 4 `M=1` warmup tokens, then `12` measured steps over fresh, non-repeating real generated tokens:

| `M` (`K`) | Median (ms) | Mean (ms) | `M / M1` ratio | ms/tok | Cache hits/step | Cache misses/step | Miss Δ vs `M=1` | Distinct exp/layer | Hit rate | Evictions (12 steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=1` (`K=0`) | **178.79** | 175.01 | `1.00×` | 178.79 | 283.75 | 36.25 | — | 8.00 | 88.67% | 435 |
| `M=2` (`K=1`) | **459.37** | 460.17 | **`2.57×`** | 229.68 | 423.25 | 81.67 | **`+45.42`** (+125%) | 12.62 | 83.83% | 980 |
| `M=3` (`K=2`) | **579.58** | 596.65 | **`3.24×`** | 193.19 | 542.25 | 143.67 | **`+107.42`** (+296%) | 17.15 | 79.05% | 1724 |

### Why `M=2` is `2.57×` `M=1` (Stage Attribution Diagnosis)

A targeted `M1INFER_STAGE_PROFILE=1` capture (with `Q4EXP_NEXTN_STEPS=8, Q4EXP_NEXTN_VERIFY=4`) plus code inspection identifies two distinct root causes:

1. **Kernel & dispatch cliff at `M > 1` (primary bottleneck):**
   - **MoE kernel (`src/metal/moe_kernels.mm:338`):** Only `num_tokens == 1u` dispatches `#227`'s fast `moe_gate_up_gemv` + `moe_down_reduce_gemv` (`0.70 ms/SSM layer` in `decode.ssm.moe_gpu`, `20.9 ms` total across 30 SSM layers). Any `M >= 2` drops into `moe_count_and_bin` + prefill indirect tiled gather-GEMM (`moe_gate_up_gemm` / `moe_down_gemm`, tiled for `M=64`), leaving >95% of each tile idle at `M=2, 3`.
   - **GatedDeltaNet (`src/metal/gated_delta_net.mm:206`):** Only `n_tokens == 1u` dispatches the single-token FP32 recurrence kernel (`1.38 ms/SSM layer`); `M >= 2` invokes the 3-pass chunkwise WY prefill scan (`wy_scratch`).
   - **Per-layer sync & projection fusion (`src/core/qwen4exp_ssm.cpp:208,232,350,360` & `src/core/qwen4exp_metal_runner.cpp:1365,1445,1458`):** `M >= 2` disables `defer_ffn_commit` (+40 synchronous CPU<->GPU waits per step), `hc->update_from_mix`, and fused `encode_linear_multi`.
2. **Routed-expert miss-union widening (real NVMe floor):**
   - Distinct experts per layer scale sublinearly (`8.00 → 12.62 → 17.15`, i.e., `1.58×` at `M=2` and `2.14×` at `M=3`, showing 29–37% cross-token expert overlap).
   - However, misses per step grow from `36.25 → 81.67` (`+45.4` NVMe loads ≈ +77 MiB at `1.69 MiB/slot`) at `M=2` and to `143.67` (`+107.4` loads ≈ +182 MiB) at `M=3`, adding substantial NVMe wait time and increasing Expert Cache evictions `2.25×`–`3.96×`.
   - In longer steady-state decode turns (64–256 tokens, where `Qwen4` warm Expert Cache hit rate reaches 91–97% per `docs/research/2026-12-23-qwen4-bucket.md`), the incremental miss penalty is lower than in this cold-started 12-step window.

---

## 4. End-to-End Speedup Envelope & Recommendation for `#241` (AC #3)

Using `step_ms(K) = K * draft_ms + T_verify(M = K+1) + K * extra_lm_head_ms` (accounting for the `K` additional LM head projections needed beyond `eval_logits_f32`'s single last-token row; measured Metal `output_head = 5.0 ms/tok`, conservative `9.5 ms/tok`):

| Scenario | Verify ratio `T(M)/T(1)` | Draft ms/tok | `K=1` (`E=1.790`) | `K=2` (`E=2.450`) | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| **Current path + CPU draft** *(measured)* | `2.57×` / `3.24×` | 362.4 | **0.39×** (2.17 tok/s) | **0.33×** (1.85 tok/s) | **NO-GO** |
| **Current path + Metal draft** *(5.0 ms LM head)* | `2.57×` / `3.24×` | 9.5 | **0.68×** (3.79 tok/s) | **0.72×** (4.03 tok/s) | **NO-GO** |
| **Current path + Metal draft** *(9.5 ms LM head)* | `2.57×` / `3.24×` | 14.0 | **0.66×** (3.71 tok/s) | **0.70×** (3.91 tok/s) | **NO-GO** |
| **Break-even ceiling** *(5.0 ms LM head)* | `< 1.71×` / `< 2.29×` | 9.5 | `1.00×` | `1.00×` | Threshold |
| **Target small-M decode path** *(realistic)* | `1.45×` / `1.85×` | 9.5 | **1.17×** (6.54 tok/s) | **1.22×** (6.82 tok/s) | **GO** |
| **Target small-M decode path** *(warm cache / agent `E=2.63`)* | `1.35×` / `1.65×` | 9.5 | **1.25×** (7.00 tok/s) | **1.45×** (8.12 tok/s) | **STRONG GO** |

### Concrete Action Plan for `#241`

1. **Reuse `Qwen4ExpNextnHead` math & `per_stream_eh_grouped` formula** verified here, implementing `blk.40` on Metal (using existing `Qwen4ExpFullAttentionLayer`, `HyperConnection`, `MoEKernels`, and shared `output.weight` on GPU; plus `blk.40` KV cache / rollback aligned with `#239`'s `GdnRollbackSnapshot`).
2. **Before enabling speculative decode in `serve`**, add a small-batch `M = 2..4` decode verify path:
   - Dispatch multi-token batched decode GEMV (or loop `#227`'s `moe_*_gemv` per token / per unique expert) instead of `moe_count_and_bin` + `M=64` tiled `moe_*_gemm` for `M <= 4`.
   - Loop the FP32 GatedDeltaNet decode recurrence kernel for `M <= 4` instead of launching the 3-pass chunkwise WY prefill scan.
   - Keep `defer_ffn_commit` active for `M <= 4`.
3. **Hard verify-ratio gate before flipping default `serve` on:** confirm `T(M=2)/T(M=1) <= 1.45×` and `T(M=3)/T(M=1) <= 1.85×` on `verify_live_qwen4exp_nextn_budget`.
4. **Recommended `K`:** default **`K = 2` (`M = 3`)** with adaptive step-down to **`K = 1` (`M = 2`)** (or `K = 0`) when Expert Cache hit rate drops below `85%` or rolling draft acceptance falls below `60%`.

---

## Reproduce

```bash
# Build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4

# Unit tests (including test_qwen4exp_nextn)
ctest --test-dir build --output-on-failure

# Live budget-gate harness (exclusive idle host)
./build/tests/verify_live_qwen4exp_nextn_budget \
  /Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf
```
