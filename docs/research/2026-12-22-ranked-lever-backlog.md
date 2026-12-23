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
| 1 | Speculative decode (Gemma MTP) | serve+MTP vs raw bench | Gemma-4-12b | — | 9.6 vs 4.81–5.3 tok/s | **≈ +1.8–2.0×** | **Keep** (already on in `serve --draft-model`; no new code) |
| 2 | KV precision | F16 vs Q8_0 | Qwen3.5-4B, 2048 | 132.85 vs 132.91 t/s | 6.58 vs 7.40 t/s | prefill −0.1%, decode **−11%** | **Reject** |
| 2 | KV precision | F16 vs Q8_0 | Gemma-4-26B-A4B, 512 | 70.87 vs 71.40 t/s | 3.89 vs 4.30 t/s | prefill −0.7%, decode **−9.7%** | **Reject** |
| 3 | Prefill chunk size | 512 / 1024 / 2048 | Qwen3.5-4B, 2048 | 132.19 / 132.58 / 132.77 | 7.39 / 7.53 / 7.40 | ≤ 0.4% | **Reject** (no > 2% gain) |
| 3 | Prefill chunk size | 512 vs 2048 | Qwen3.6-35B-A3B, 512 | 72.06 vs 72.16 | 2.31 vs 2.72 (noisy) | prefill −0.1% | **Inconclusive → reject** |
| 4 | Memory Ledger ceiling | 13.5 / 12.0 / 11.0 GiB | Qwen3.6-35B-A3B, 512 | 70.57 / 71.14 / 71.80 | 2.77 / 2.71 / 2.65 | prefill +1.7% at 11 GiB, decode −4% | **Reject** (no win; keep 13.5) |
| 5 | Q4 attention splits | default / 4 / 8 | Qwen3.5-4B, 2048 | 132.82 / 132.98 / 132.89 | 7.41 / 7.41 / 7.42 | ≤ 0.2% | **Reject** |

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

## Prototype-pending levers, ranked

Ranked by the attribution share at stake × expected ceiling, with effort. Each
needs a prototype or kernel change before it can move into the measured table.

| Rank | Lever | Where the time is (attribution) | Why it ranks here | Effort |
| --- | --- | --- | --- | --- |
| 1 | MoE dispatch / barrier reduction (fused gather-GEMM, top-k boundary) | Qwen3.6: `moe_deferred` 84% + `wave1` 8%; Gemma-4-26B: `moe.layer.attn` 91% | Largest single attributed cost in two buckets; the wave/barrier structure is the common path | High |
| 2 | Qwen4 prefill expert streaming overlap (`pread`, staging ring) | Qwen4: prefill `io_wait` 39.5% + SSM GPU 25% | I/O wait is the largest single stage measured anywhere; overlap converts wait into GPU work | Medium–High |
| 3 | Expert Cache hit rate + pread overlap + Prefill Staging Ring | Qwen3.6 50–78%, Gemma-4-26B 60–84%, Qwen4 78% | Hit rate moves with workload length; a few points of hit rate is a few points of decode | Medium |
| 4 | GDN decode/prefill math | Qwen3.5: `decode.gdn` 44.5% + `prefill.gdn` 22.8% | The dense hybrid's dominant stage in both phases | Medium |
| 5 | LM head / output head | Qwen3.5 `output_head` 9.7%; MoE `tail` 6–9% | Second-largest non-layer cost on dense; shared by all models | Low–Medium |
| 6 | ANE heterogeneous prefill spike (#214) | Dense prefill is GPU-ALU-bound (see [`m1-prefill-ceilings.md`](m1-prefill-ceilings.md)) | The only path the research sees to ≥ 2× prefill; success bar is 1.3× on Qwen3.5-4B | High (spike) |
| 7 | Inline KV dequant in prefill attention | Qwen3.5 `prefill.attn` 6% | Lower share than expected, and F16 KV measured *worse*, so the ceiling is small | Medium |
| 8 | Speculative decode via external draft (`qwen3next`) | Blocked | No MTP head; tracked in #215, blocked on #198 | High |
| 9 | Memory Ledger partition tuning | Measured | Already rejected above (no gain) | Done |

## Explicit rejections (with data)

- **KV F16** for prefill: 132.85 vs 132.91 tok/s (Qwen3.5), 70.87 vs 71.40
  (Gemma-4-26B); decode −11% / −9.7%.
- **Chunk size** other than the 2048 default: ≤ 0.4% prefill across 512/1024.
- **Smaller Memory Ledger ceiling**: +1.7% prefill at 11 GiB, −4% decode.
- **Q4 attention splits** 4/8: ≤ 0.2%.

## Prerequisites before the next round

1. **Instrumentation gaps from #206:** Gemma-4-12b has no prefill or per-layer
   stages, and `moe.L<n>.*` does not distinguish prefill from decode. Ranked
   work on those buckets is blind until this is fixed.
2. **Qwen3-Next** joins after #198 (bucket #210) and the external-draft lever
   (#215) is blocked on the same spec.
3. Every prototype delta must be recorded as a Quiet Run median (N ≥ 3) with
   the load/swap/thermal signals attached.
