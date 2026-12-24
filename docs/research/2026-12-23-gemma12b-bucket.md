# Bucket: Gemma-4-12b (#212)

**Spec:** #199 · **Ticket:** #212 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power, lid
open, no low-power mode.
**Branch:** `ticket/212-bucket-gemma12b` off `integration/spec-199-work`
(`d69c382`).
**Model:** `gemma-4-12b-it-UD-Q5_K_XL.gguf` (dense Gemma-4, 48 layers, 8 global
attention + 40 sliding-window) with the MTP draft `mtp-gemma-4-12b-it.gguf`, Q8_0
KV.

This bucket closes the dense Gemma runner end to end: it first fixes the
instrumentation gap from #206 (the runner recorded only one aggregate
`decode.gpu` stage and no prefill attribution), then records the baseline,
floor and priority, the attribution, the applicable levers, and the remaining
headroom.

## Instrumentation added

`Gemma4Runner` (the dense RAM-resident Gemma path) now records, all inert
unless `M1INFER_STAGE_PROFILE` is set:

- prefill: `prefill.embed`, and `prefill.L<n>.attn` / `.attn_swa` per layer;
- decode: `decode.L<n>.attn` / `.attn_swa` per layer, `decode.lm_head`, and the
  aggregate `decode.gpu` kept as the sum of the split GPU spans so earlier
  reports stay comparable;
- MTP verify: `mtp.verify.L<n>.attn` / `.attn_swa`, `mtp.verify.lm_head`, and
  the aggregate `mtp.verify_gpu` as their sum.

`scripts/stage_attribution.py` folds the SWA and global attention laps into one
`attn` family (the raw stage names keep the distinction), and folds the MTP
verify laps into `mtp.verify.attn`. Parity smoke test: the same 57-token prompt
with and without `M1INFER_STAGE_PROFILE` generated the identical 16 token ids
(`[108,100,45518,107,100,45518,107,101,10354,43782,644,14935,1000,7728,236761,138903]`).

## Contention

- The two profile runs started at 1-minute load **1.97-2.20** (the second
  crossed 2.05 by its end), so per the Quiet Run threshold they are
  **CONTENDED** and labelled, not dropped. Shares were reproducible to <1%
  between them, so the family split is stable; absolute numbers are indicative.
- The official performance run below was **not** contended: load 1.66-1.97,
  swap delta 0.00 MiB on every repetition, no thermal or performance warning.
- The chunk-size A/B below ran at load 1.14-1.69.

## Baseline, floor and priority

| metric | recorded | measured here |
| --- | ---: | ---: |
| Cold Prefill tok/s (1024-token prompt, 8 gen) | 46.6 tier row *(CONTENDED, old)* | **45.77** official (median of 3: 46.05/45.55/45.77) |
| performance-gate prefill baseline | 62.16 (`models/Gemma-4-12b` cold_sweep, serve path) | 45.77 → ratio 0.736 **FAIL** |
| Decode tok/s, 64 generated tokens | floor **9.6** (Gemma-4-12b+MTP) | **4.832** serve+MTP (raw bench 5.07) - **FAIL** |
| Decode tok/s, 256 generated tokens | tier rows 5.31/4.90/4.61 | **4.631** serve+MTP |
| Warm branched TTFT | baseline 1582.17 ms | **3815.49 ms** → 0.41x **FAIL** (gate >= 2.0x) |

- **Decode floor:** 9.6 tok/s at 64 generated tokens
  (`reference_decode_tps["Gemma-4-12b"]`).
- **Prefill:** dense Cold Prefill has a `>= 1.0x` baseline gate (no absolute
  floor).
- **Priority: decode-first.** 4.83 < 9.6, so the spec's "prefill-first unless
  it is below a decode floor" clause selects decode. Prefill is still measured
  because it is the second half of the agent workload.

Two discrepancies are recorded rather than smoothed over:

1. **The performance gate's prefill baseline is not the tier row.** The gate
   compares the bench-path Cold Prefill against `models/Gemma-4-12b`
   (`cold_sweep/1024` = 62.16 tok/s, a serve-path measurement), while the
   workload-tier row is 46.6 tok/s (bench path). 45.77 matches the tier row
   within 2% but fails the gate at 0.736x. This is a harness baseline mismatch,
   not a measured prefill regression; it is left open, not hand-edited.
2. **The recorded MTP gain did not reproduce.** The ranked backlog records
   speculative decode at ~1.8-2.0x (9.6 vs 4.81-5.3 tok/s). On the same short
   prompt, `serve --draft-model` measured 4.832 tok/s at 64 tokens and 4.631 at
   256, i.e. at or below the raw bench rate (5.07). The MTP lever stays
   "deployed" but its gain on this workload is unproven; a longer/agent-shaped
   prompt is needed before claiming it.

The Cold Prefill tier row is **not** refreshed: 45.77 is not an improvement on
46.6, and the old row is already contended.

## Attribution

`M1INFER_STAGE_PROFILE=1`, fixed agent prompt (57 tokens), 16 generated tokens,
`scripts/stage_attribution.py` (second profile run; the first was identical
within 1%):

| family | ms | share |
| --- | ---: | ---: |
| `decode.gpu` (whole-token GPU span) | 3064.4 | 36.8% |
| -- `decode.attn` (48 layers x 15 tokens) | 2819.3 | 33.9% |
| -- `decode.lm_head` | 245.1 | 2.9% |
| `prefill.attn` (48 layers, one chunk) | 1330.8 | 16.0% |
| `embed` (first prefill embed + scale) | 864.4 | 10.4% |

Per-layer detail:

| phase | layers | per-layer ms min / median / max |
| --- | ---: | --- |
| prefill global attn | 8 | 28.47 / 29.38 / 30.15 |
| prefill SWA attn | 40 | 26.05 / 27.22 / 30.93 |
| decode global attn | 8 | 4.43 / 4.47 / 4.66 |
| decode SWA attn | 40 | 3.20 / 3.86 / 4.07 |

Reading:

- **Decode is dense weight-read bound.** 188 ms of layers + 16 ms LM head per
  token at ~8.6 GiB of Q5 weights is ~42 GB/s of the M1's ~68 GB/s peak. Every
  layer is uniform (3.2-4.7 ms); global attention layers cost ~0.6 ms more than
  SWA ones. This is a bandwidth ceiling, not a single hot kernel.
- **Prefill is uniform too.** ~27 ms per layer at 57 tokens, and prefill
  throughput is flat from 57 to 4096 prompt tokens (45 tok/s at 4k), so prompt
  length is not the scaling term; the per-token GEMM work is.
- **The one-off `embed` cost** (0.73-0.86 s across the two runs) is first-touch
  page-in of the embedding matrix plus the first pipeline wait, not steady
  state; it is why the short-prompt profile overstates embed.
- Inside a layer the laps do not yet separate attention math from the MLP
  (both are in one command buffer). That sub-layer split is the next
  instrumentation step, listed as headroom.

## Levers

### Measured in this bucket

**Prefill chunk size at a 4k prompt (2048 vs 4096).** At 4096 prompt tokens,
8 gen, alternating pairs:

| chunk | prefill tok/s | decode tok/s |
| ---: | ---: | ---: |
| 2048 (default) | 45.29 / 45.34 (median 45.29) | 1.79 / 1.79 |
| 4096 | 45.29 / 45.05 (median 45.17) | 1.80 / 1.80 |

**Reject:** no gain (-0.3%, inside noise), unlike the Gemma-4-26B-A4B MoE bucket
(+4.0% there). This dense model is not chunk-bound, consistent with the
Qwen3.5-4B chunk-size rejection.

### Applicable levers already measured elsewhere (not repeated)

| Lever | Status on this model | Source |
| --- | --- | --- |
| Speculative decode (Gemma MTP) | Deployed in `serve --draft-model`; recorded ~1.8-2x, **not reproduced here** (4.83 vs 5.07 raw) | ranked backlog + this doc |
| KV precision (F16) | Rejected (decode -11% on Qwen3.5; -9.7% on Gemma-4-26B) | ranked backlog |
| Prefill chunk size (512/1024/2048) | Rejected (<= 0.4%) | ranked backlog |
| Memory Ledger ceiling | Rejected (smaller: +1.7% prefill, -4% decode) | ranked backlog |
| Q4 attention splits | Rejected (<= 0.2%) | ranked backlog |
| Gate+up A-staging fusion | Rejected (+0.1% e2e, MoE only) | ranked backlog |
| Gemma slot mirror + embed deferral | Rejected (+0.2% prefill, 0% decode; MoE runner) | ranked backlog |
| Grouped optimistic decode | Rejected (29-37% slower at 0.70 hit) | grouped-decode note |
| Join-disable under profiling | Reverted (deadlocks the unjoined path) | ranked backlog |
| Prefill Staging Ring / Expert Cache | Not applicable (dense RAM-resident, no expert streaming) | expert-cache-IO note |

Nothing above clears the 2% plateau bar as a code change on this model.

## Closure: plateau for cheap levers, headroom documented

Decode is the priority side and is below its floor. The cheap lever families
(KV, chunk size, ledger, attention splits, optimistic/grouped decode, host
mirroring) are all measured and rejected. What remains is structural:

- **Dense weight-read bandwidth (decode, ~92% of the GPU span).** At ~42 GB/s
  of ~68 GB/s there is up to ~1.6x theoretical headroom, but it needs a faster
  Q5 GEMV (more rows per threadgroup, better coalescing) or a smaller weight
  format, not a scheduling tweak.
- **LM head (16.3 ms/token, ~8% of decode).** A 262k-vocab Q5 GEMV reading
  ~0.5 GiB per token; fusing norm+GEMV+top-k or a vocab-pruned head is the
  remaining idea.
- **Prefill sub-layer split.** The per-layer laps now exist; separating
  attention math from the MLP inside a layer needs a splitter that the layer
  stage owns, and would decide whether the next prefill lever is attention or
  GEMM.
- **Warm branched TTFT (0.41x) and the MTP gain** are both below their
  recorded targets and need a quiet re-measure plus an agent-shaped prompt
  before a lever can be chosen; they are carried as open items.
- **The performance-gate prefill baseline mismatch** (62.16 serve-path vs 46.6
  bench-path) should be reconciled by the harness owner.

The bucket closes on the plateau rule for the cheap levers, with the decode
bandwidth ceiling and the open items above documented and measured rather than
left implicit.

## Reproduce

```bash
BIN=/private/var/folders/j3/wvnr2lkd35sgp6yzn_fl772m0000gn/T/opencode/ticket-212-build/src/cli/m1infer
M=/Users/justin/models/gguf/gemma-4-12b-it-UD-Q5_K_XL.gguf
PROMPT="You are a coding agent working in a local repository. Explain the trade-off between prefill throughput and decode latency on an Apple M1 with unified memory, then list three concrete optimizations for a mixture-of-experts model and the risk of each. Keep the answer short."

# Attribution (per-stage laps added in this bucket)
M1INFER_STAGE_PROFILE=1 $BIN bench --model $M --prompt "$PROMPT" --max-tokens 16 --temperature 0 2> run.log
python3 scripts/stage_attribution.py run.log

# 4k chunk-size A/B
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 2048
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 4096

# Official performance gates (cold prefill + decode + MTP serve + warm TTFT)
python3 scripts/bench_suite.py --m1infer $BIN --gates performance \
    --models Gemma-4-12b --quiet-check --repetitions 3 --decode-tokens 64 \
    --model Gemma-4-12b=$M
```
