# Ranked lever backlog

**Spec:** #199 · **Ticket:** #207 · **Date:** 2026-12-22
**Machine:** Apple M1 Mac mini, 16 GB, AC power, one model at a time.
**Build:** `integration/spec-199` at `252b429`.
**Attribution input:**
[`2026-12-22-quiet-run-attribution.md`](2026-12-22-quiet-run-attribution.md).

This ranks candidate levers by the attribution share they can attack and the
evidence behind them. It is deliberately split into what was **measured now**
and what still needs a **prototype**: a lever without a measured median delta is
not ranked as if it had one.

## Method

Fixed agent prompt (same as #206), serialized runs, median of 2–3 repetitions,
default KV (Q8_0), 2048-token prompt for Qwen3.5-4B and 512-token prompt for the
MoE models unless the lever changes it. `prefill_tps` and `decode_tps` come
from the CLI summary line.

Limitation: these lever runs were serialized on the same machine but did not
sample the load average per repetition (the #206 profile runs did), and a
concurrent Qwen3-Next build/test agent (#198) was active on the machine. Every
number here is therefore **contended**: deltas below 2% are treated as noise,
but a real gain under 2% could also be masked by that noise, so "Reject"
verdicts are provisional until re-measured on an idle machine.

## Measured levers

| # | Lever | A/B | Model / workload | Prefill median | Decode median | Delta | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | Speculative decode (Gemma MTP) | serve+MTP vs raw bench | Gemma-4-12b | — | 9.6 vs 4.81–5.3 tok/s (baseline JSON) | **≈ +1.8–2.0×** in the baseline | **Keep with caveat** (already on in `serve --draft-model`; #212 re-measured 4.832 tok/s at 64 tokens and 4.631 at 256, at or below the raw bench 5.07, so the recorded gain did not reproduce on its prompt and is flagged for re-measurement) |
| 2 | KV precision | F16 vs Q8_0 | Qwen3.5-4B, 2048 | 132.85 vs 132.91 t/s | 6.58 vs 7.40 t/s | prefill −0.1%, decode **−11%** | **Reject** |
| 2 | KV precision | F16 vs Q8_0 | Gemma-4-26B-A4B, 512 | 70.87 vs 71.40 t/s | 3.89 vs 4.30 t/s | prefill −0.7%, decode **−9.7%** | **Reject** |
| 3 | Prefill chunk size | 512 / 1024 / 2048 | Qwen3.5-4B, 2048 | 132.19 / 132.58 / 132.77 | 7.39 / 7.53 / 7.40 | ≤ 0.4% | **Reject** (no > 2% gain) |
| 3 | Prefill chunk size | 512 vs 2048 | Qwen3.6-35B-A3B, 512 | 72.06 vs 72.16 | 2.31 vs 2.72 (noisy) | prefill −0.1% | **Inconclusive → reject** |
| 4 | Memory Ledger ceiling | 13.5 / 12.0 / 11.0 GiB | Qwen3.6-35B-A3B, 512 | 70.57 / 71.14 / 71.80 | 2.77 / 2.71 / 2.65 | prefill +1.7% at 11 GiB, decode −4% | **Reject** (no win; keep 13.5) |
| 5 | Q4 attention splits | default / 4 / 8 | Qwen3.5-4B, 2048 | 132.82 / 132.98 / 132.89 | 7.41 / 7.41 / 7.42 | ≤ 0.2% | **Reject** |
| 6 | MoE gate+up A-staging fusion (one gathered A stage per K, gate and up back to back) | fused loop vs two loops | Qwen3.6-35B-A3B, 512 | 73.37 vs 73.28 t/s (median of 8 pairs) | identical output | **+0.1%** | **Reject** (end-to-end I/O-bound at 0% Expert Cache hit) |
| 7 | Gemma host-side batch: Expert Cache slot mirror + deferred embed wait | mirror + defer vs baseline | Gemma-4-26B-A4B, 512 / 48 | 71.14 vs 71.02 t/s (median of 3) | 4.85 vs 4.85 tok/s | prefill +0.2%, decode 0% | **Reject** (identical output; no > 2% gain) |

Notes:

- F16 KV makes decode *slower* on both models measured while leaving prefill
  unchanged. On this engine and these workloads, "KV precision" is not a
  prefill lever in the expected direction; it is rejected rather than ranked.
- Chunk size is flat from 512 to 2048 tokens for both a dense hybrid and a MoE
  model. The working set is not chunk-bound at these prompt lengths.
- Shrinking the Memory Ledger ceiling (smaller Expert Cache) never helps:
  prefill is flat-to-slightly-worse and decode gets worse.
- Qwen3.6 decode samples at this context are noisy (one 0.75 tok/s outlier);
  nothing there clears the 2% plateau with confidence.

### Reading the flat results

The three MoE prototypes (gate+up fusion, slot mirror, embed deferral) all came
back at ≤ 0.2% with identical output, and every MoE run showed a low Expert
Cache hit rate (0–42% on these prompts) with near-zero attributed `io_wait`.
The consistent explanation is that the MoE path is limited by expert
streaming and wave scheduling, not by host-side or GEMM micro-work: those
changes are masked. That re-ranks the remaining work toward I/O and
scheduling levers (Expert Cache hit rate, pread overlap, Prefill Staging Ring,
grouped optimistic decode) and says a micro-optimization needs an isolated
microbenchmark to be judged at all.

## Prototype-pending levers, ranked

Ranked by the attribution share at stake × expected ceiling, with effort. Each
needs a prototype or kernel change before it can move into the measured table.

| Rank | Lever | Where the time is (attribution) | Why it ranks here | Effort |
| --- | --- | --- | --- | --- |
| 1 | MoE dispatch / barrier reduction (fused gather-GEMM, top-k boundary) | Qwen3.6: `moe_deferred` 84% + `wave1` 8%; Gemma-4-26B: `moe.layer.attn` 91% | Largest single attributed cost in two buckets; the wave/barrier structure is the common path. Sub-levers ranked below. | High |
| 2 | Qwen4 prefill expert streaming overlap (`pread`, staging ring) | Qwen4: prefill `io_wait` 39.5% + SSM GPU 25% | I/O wait is the largest single stage measured anywhere; overlap converts wait into GPU work | Medium–High |
| 3 | Expert Cache hit rate + pread overlap + Prefill Staging Ring | Qwen3.6 50–78%, Gemma-4-26B 60–84%, Qwen4 78% | Hit rate moves with workload length; a few points of hit rate is a few points of decode | Medium |
| 4 | GDN decode/prefill math | Qwen3.5: `decode.gdn` 44.5% + `prefill.gdn` 22.8% | The dense hybrid's dominant stage in both phases | Medium |
| 5 | LM head / output head | Qwen3.5 `output_head` 9.7%; MoE `tail` 6–9% | Second-largest non-layer cost on dense; shared by all models | Low–Medium |
| 6 | ANE heterogeneous prefill spike (#214) | Dense prefill is GPU-ALU-bound (see [`m1-prefill-ceilings.md`](m1-prefill-ceilings.md)) | The only path the research sees to ≥ 2× prefill; success bar is 1.3× on Qwen3.5-4B | High (spike) |
| 7 | Inline KV dequant in prefill attention | Qwen3.5 `prefill.attn` 6% | Lower share than expected, and F16 KV measured *worse*, so the ceiling is small | Medium |
| 8 | Speculative decode via external draft (`qwen3next`) | Measured (#215) | No MTP head. A Qwen2.5-0.5B draft is tokenizer-compatible (151932/151936 ids, same `gpt2`/`qwen2`) and accepted 46-83% (mean 61%) on real prompts, but there is no external-draft seam for `qwen3next` and the e2e delta is unmeasured -> **defer**. See [`2026-12-23-external-draft-qwen3next.md`](2026-12-23-external-draft-qwen3next.md) | High |
| 9 | Memory Ledger partition tuning | Measured | Already rejected above (no gain) | Done |

## Explicit rejections (with data)

- **KV F16** for prefill: 132.85 vs 132.91 tok/s (Qwen3.5), 70.87 vs 71.40
  (Gemma-4-26B); decode −11% / −9.7%.
- **Chunk size** other than the 2048 default: ≤ 0.4% prefill across 512/1024.
- **Smaller Memory Ledger ceiling**: +1.7% prefill at 11 GiB, −4% decode.
- **Q4 attention splits** 4/8: ≤ 0.2%.

## Top lever deep-dive: MoE waves and barriers

Read-only source analysis of the top lever (full notes: `moe-wave-analysis.md` in
the session scratch dir; paths `Q` = `src/core/qwen35moe_runner.cpp`, `G` =
`src/core/gemma4moe_runner.cpp`, `SH` = `shaders/50_moe_gemm.metal`, `MK` =
`src/metal/moe_kernels.mm`, `ES` = `src/core/expert_streamed.cpp`).

### Instrumentation findings first

- **The 84% / 91% buckets are the same thing.** Qwen's `moe_deferred`
  (`Q:758-760`) and Gemma's `attn` (`G:788-801`) are both the joined
  command-buffer wait; in the joined path that CB holds layer *n-1* MoE plus
  layer *n* attention. Neither name locates work inside the CB (W2).
- **`warm` and `miss` laps are unreachable** in the default pipelined path:
  `pipeline_warm_cb_` is true in Mode B, so the branch that records them never
  runs (`Q:960-967`, `Q:1077`; `G:991-998`, `G:1102`) (W1).
- The profiled run was the classic pipelined decode path (680 `moe_deferred`
  laps = 40 × 17), not the optimistic whole-token path.

### Ranked sub-levers

| # | Sub-lever | Where | Expected | Effort / risk |
| --- | --- | --- | --- | --- |
| 1 | Decompose the joined CB with per-phase GPU timestamps | `Q:758-760`, `G:788-801` | **Done (#221):** per-pass counter samples split it into routed vs shared vs attention vs event wait. At hit 0.43-0.49 the exposed event wait is ~2x the GPU span; of the span Qwen is 58% routed / 41% attention, Gemma 62% / 23% / 14% routed / attention / dense. See [`2026-12-23-joined-cb-decomposition.md`](2026-12-23-joined-cb-decomposition.md) | Low / Low (done) |
| 2 | Fuse the gate+up K loop in prefill gather-GEMM (stage A once) | `SH:1065-1070`, `SH:859-882` | Halves A staging and K-loop barriers for the gate/up pair; staging is ~21% of GEMM time. **Measured end-to-end: +0.1% → rejected** (the run was I/O-bound at 0% hit rate; needs a GEMM microbenchmark to resolve the kernel effect) | Medium / Low-Med |
| 3 | Grouped optimistic decode: G layer groups, replay only the missed group | `Q:1127-1256`, `G:1155-1257` | Makes the optimistic floor reachable below 100% hit rate; replay drops from 1 token to 1/G | High / High |
| 4 | Port the Qwen slot-table mirror to Gemma + defer the embed wait | `G:598-606`, `G:521-532` vs `Q:446-451`, `Q:621-631` | 1.5% was measured for the mirror on Qwen; embed is one CB round trip per Gemma token. **Measured end-to-end: prefill +0.2%, decode 0% → rejected** | Low / Low |
| 5 | Defer the Mode-A host I/O wait to the next drain | `Q:823`, `G:856` | Host stops blocking on I/O already fenced by a GPU event; ring is double-buffered | Low-Med / Med |
| 6 | `peek()` instead of `lookup()` in the Mode-A slot-table scan | `Q:803`, `G:838` | Stops 256 LRU/stat mutations per layer and the inflated hit rate (`ES:214-240`) | Low / Low |
| 7 | Fuse top-k + router-finalize; merge residual adds | `Q:380-386`, `G:727-733`, `Q:430-444`, `G:654-686` | 1-3 fewer dispatches per layer on the GEMV-bound path | Low / Low |
| 8 | Parallel prefix-sum in `moe_count_and_bin` | `SH:982-1005` | Removes a single-threadgroup serial section gating both indirect GEMMs (prefill) | Low-Med / Low |
| 9 | Fuse `moe_reduce_tokens` into the down epilogue | `SH:1136-1150`, `MK:315-321` | Saves ~33 MB write + 33 MB read at M=512, top-8, d=2048 | High / Med-High |
| 10 | Double-buffer the epilogue scratch | `SH:907-922`, `SH:941-956` | Near zero: barriers measured free | Low / Low |

### Do not re-attempt (already measured negative)

- Removing the wave-1 host wait (`docs/benchmarks/moe-decode-attribution.md`).
- Splitting command buffers to overlap host encode (same doc).
- Epilogue-barrier micro-optimizations: barriers inside the GEMM K loop are
  free at the measured ceiling.
- **Decomposing the joined CB by disabling the join under profiling.** Tried on
  `integration/spec-199-work`: gating the join on `!prof.enabled()` in both MoE
  runners left the process blocked at 0% CPU for hours on a 16-token run (the
  unjoined path waits per layer for expert I/O that the join otherwise
  pipelines). Reverted. Decomposition needs counter sample buffers or
  per-encoder laps inside the joined encoder, not an execution-path change.
- **Gate+up A-staging fusion end-to-end.** Tried on
  `integration/spec-199-work`: a fused `MOE_GEMM_LOOP_GATE_UP` in
  `shaders/50_moe_gemm.metal` measured 73.37 vs 73.28 tok/s prefill (median of
  8 alternating pairs, identical output) on Qwen3.6-35B-A3B. Reverted. The run
  had a 0% Expert Cache hit rate, i.e. it was expert-I/O-bound, so this does
  not prove the kernel change is worthless - it proves end-to-end cannot
  resolve it. Measure the GEMM in isolation (`docs/benchmarks/gemm-throughput.md`)
  before spending more time here.
- **Gemma slot mirror + embed deferral end-to-end.** Tried on
  `integration/spec-199-work`: mirroring the Expert Cache slot table and
  deferring the embed command-buffer wait in the Gemma MoE runner measured
  71.14 vs 71.02 tok/s prefill and 4.85 vs 4.85 tok/s decode (median of 3,
  identical output). Reverted. Same masking by expert streaming as above.
- **Grouped optimistic decode (sub-lever 3).** Tried on
  `ticket/223-grouped-optimistic-decode`: splitting the optimistic pass into
  `G` layer groups with SSM snapshots at the boundaries measured 3.18-3.26 vs
  4.58 tok/s decode at a 0.70 hit rate (median of 3, G = 4/8, identical greedy
  output) - 29-31% slower, because 98-100% of groups still miss and replay at
  that hit rate. See [`2026-12-23-grouped-optimistic-decode.md`](2026-12-23-grouped-optimistic-decode.md).

### What must be measured before ranking further

1. Composition of the joined CB (sub-lever 1). **Done (#221)** - see
   [`2026-12-23-joined-cb-decomposition.md`](2026-12-23-joined-cb-decomposition.md).
2. Whether the prefill host keeps up (encode gap before the next commit).
3. Prefill wave count and per-wave cost (Qwen's Mode-A wave loop has no lap).
4. Gate/up fused-loop occupancy and TFLOP/s A/B.
5. Per-layer miss distribution at realistic hit rates (chooses G for sub-lever 3).
6. True hit rate after `lookup` inflation is removed.
7. Gemma `.attn` decomposition: attention math vs streamed MoE.
8. Ring-side lifetime audit for the deferred I/O wait.
9. Host cost of `snapshot_ssm_state` / `restore_ssm_state` (`Q:501-519`).

## Prerequisites before the next round

1. **Instrumentation gaps from #206:** Gemma-4-12b has no prefill or per-layer
   stages, `moe.L<n>.*` does not distinguish prefill from decode, the joined MoE
   CB is recorded under two misleading names, and the `warm`/`miss` laps are
   unreachable in the default pipelined path (see the deep-dive above). Ranked
   work on those buckets is blind until this is fixed.
2. **Qwen3-Next** joins after #198 (bucket #210) and the external-draft lever
   (#215) is blocked on the same spec.
3. Every prototype delta must be recorded as a Quiet Run median (N ≥ 3) with
   the load/swap/thermal signals attached.
