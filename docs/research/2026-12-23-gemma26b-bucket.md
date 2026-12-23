# Bucket: Gemma-4-26B-A4B (#211)

**Spec:** #199 · **Ticket:** #211 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power, lid
open, no low-power mode.
**Branch:** `ticket/211-bucket-gemma26b` off `integration/spec-199-work`
(`471a5b7`).
**Model:** `gemma-4-26B-A4B-it-UD-IQ4_NL.gguf` (Expert-Streamed MoE), Q8_0 KV.

This is the bucket close-out for Gemma-4-26B-A4B. It records the baseline row
and floor, the priority, the reproduced attribution (with the #221 joined
command-buffer split), the status of every applicable lever, one new measured
lever, and the remaining headroom.

## Contention

The shared host (agent harness plus other sessions) kept the 1-minute load
average between **1.2 and 2.45** during the ad-hoc runs, so those are
**CONTENDED** and labelled, not dropped. The official suite runs that produced
the recorded Cold Prefill below were **not** contended (load 1.66-1.72, swap
delta 0.00 MiB, no thermal or performance warning from `pmset -g therm`). Only
deltas above 2% are read as signal.

## Baseline, floor and priority

| metric | baseline row (`m1-16gb-baseline.json`) | measured here |
| --- | ---: | ---: |
| Cold Prefill tok/s (1024-token prompt, 8 gen) | 77.33 *(stale, pre-#222)* | **120.93** official (median of 3: 118.33/121.44/120.93) |
| Decode tok/s, 64 generated tokens (gate run) | floor **8.5** | **7.45** (official, expert hit 0.96) - FAIL |
| Decode tok/s, 64-token agent prompt | tier rows 6.81/5.06/4.74 | **6.64** (median of 3: 6.64/6.67/6.60, hit 0.8855) |
| Expert Cache decode hit rate | gate >= 0.90 | 0.8855 (agent prompt) / 0.96 (gate run) |

- **Decode floor:** 8.5 tok/s at 64 generated tokens (hard gate,
  `reference_decode_tps["Gemma-4-26B-A4B"]`).
- **Prefill:** MoE has no cold-prefill throughput gate; the prefill-side gates
  are Warm branched TTFT `>= 2x` and MoE cold load `< 5 s`. Cold load PASS
  (0.97 s). The Warm branched TTFT gate reported `None` on this branch (the
  bench path returned no `cache_n`/TTFT) - a harness/model wiring gap, not a
  measured regression; it is carried as an open item, not hidden.
- **Priority: decode-first.** 7.45 < 8.5 and 6.64 < 8.5, so the spec's
  "prefill-first *unless it is below a decode floor*" clause selects decode.

The 77.33 Cold Prefill row predates the #222 ring cap (832 -> 1280 MiB), which
gave this model +57.9% prefill. The row is refreshed in this branch from the
official harness run (samples [118.33, 121.44, 120.93], median **120.93**,
uncontended), written to every tier because cold prefill is tier-independent.
It is not hand-edited from an ad-hoc run.

## Attribution (reproduced)

`M1INFER_STAGE_PROFILE=1`, fixed agent prompt (57 tokens), 16 generated
tokens, `scripts/stage_attribution.py`, with the #221 joined-CB split:

| family | ms | share |
| --- | ---: | ---: |
| `moe.layer.moe_deferred` (joined GPU span) | 2920.7 | 32.3% |
| -- `joined_moe` (routed GEMV/GEMM) | 1955.8 | 21.6% |
| -- `joined_attn` (attention math) | 623.7 | 6.9% |
| -- `joined_shared` (dense branch + router + norms) | 296.0 | 3.3% |
| -- `joined_gap` | 45.2 | 0.5% |
| `moe.layer.event_wait` (exposed expert-I/O wait) | 2878.5 | 31.8% |
| `moe.tail` (shared expert + LM head) | 287.9 | 3.2% |
| `moe.layer.attn` | 34.9 | 0.4% |
| `router` | 6.2 | 0.1% |
| `io_wait` | 0.2 | 0.0% |

The `joined_*` sub-laps sum into `moe_deferred`; they are not added on top of
it. The shape matches #206/#221: at this hit rate the exposed expert-I/O wait
is as large as the whole joined GPU span, and inside the span routed work is
~67%, attention ~21%, the dense branch ~10%.

The one attribution conclusion that changes a ranking: **the M=1 gather-GEMM
ceiling from #208 does not apply to Gemma decode.** `encode_moe_forward`
already selects `moe_gate_up_gemv` / `moe_down_reduce_gemv` when
`num_tokens == 1 && !force_prefill` (`src/metal/moe_kernels.mm:241`), and the
Gemma decode path passes `token_count = 1` with `prefill_math = false`. So the
64-row tile waste measured on Qwen is not the Gemma decode term; the Gemma
decode terms are the GEMV itself plus the expert-I/O wait.

## Levers

### Measured in this bucket

**Prefill chunk size at a 4k prompt (operator knob, +4.0%).** Mode A does not
admit into the Expert Cache, so each chunk re-streams the experts. On a
4096-token prompt (8 gen, all CONTENDED):

| chunk | prefill tok/s | median |
| ---: | ---: | ---: |
| 2048 (default) | 126.07 / 126.69 | 126.38 |
| 4096 | 131.81 / 131.11 | 131.46 |

**+4.0%** prefill (decode flat, 2.27 vs 2.25 tok/s). Same direction as the
Qwen3-Next bucket (+16.2% there). It is **not** made the default:
`kDefaultPrefillChunkTokens` is global and a larger chunk raises scratch
memory on every model. Recorded as an operator knob (`--chunk-size 4096`) and
as headroom. At the 1024-token default prompt it is one chunk either way, so it
does not affect the recorded Cold Prefill row.

**Cold Prefill baseline row refresh (kept).** The official harness run above
(120.93 tok/s vs the stale 77.33) is written back into
`workload_tiers.cold_prefill_tps["Gemma-4-26B-A4B"]`. The gain itself came from
the #222 ring cap (already on this branch), not from new work here; the bucket
only makes the recorded baseline honest.

### Applicable levers already measured elsewhere (not repeated)

| Lever | Status on this model | Source |
| --- | --- | --- |
| Prefill Staging Ring 832 -> 1280 MiB | **Kept** (#222): prefill +57.9%, decode -0.2% | expert-cache-IO note |
| Whole-layer prefetch (Mode A) | **Active**: a layer fits per ring side, so prefetch overlaps layer I/O with GPU work | expert-cache-IO note |
| Ring 1100/1200/1800 MiB | No further gain (already fits) | expert-cache-IO note |
| I/O workers 4 -> 8 | Rejected (+0.9% prefill on this model, -2.4% on Qwen) | expert-cache-IO note |
| Admission / probation share | Rejected (within noise) | expert-cache-IO note |
| KV precision (F16) | Rejected (decode -9.7%, prefill flat on this model) | ranked backlog |
| Prefill chunk size at <= 512/1024/2048 on other models | Rejected (<= 0.4%) | ranked backlog |
| Memory Ledger ceiling | Rejected (smaller: +1.7% prefill, -4% decode) | ranked backlog |
| Q4 attention splits | Rejected (<= 0.2%) | ranked backlog |
| Gate+up A-staging fusion | Rejected (+0.1% e2e) | ranked backlog |
| Gemma slot mirror + embed deferral | Rejected (this model: +0.2% prefill, 0% decode) | ranked backlog |
| Grouped optimistic decode | Rejected (29-37% slower at 0.70 hit) | grouped-decode note |
| `peek()` in the Mode-A slot scan | Kept (#222): honest hit rate, no tok/s change | expert-cache-IO note |

Nothing above clears the 2% plateau bar for a code change on this model; the
ones kept were kept for prefill or measurement honesty.

## Closure: plateau for cheap levers, headroom documented

Decode is the priority side and is below its floor. The cheap decode families
(cache admission, ring, worker count, KV, grouped/optimistic, host mirror) are
all measured and rejected above. What remains is structural:

- **Exposed expert-I/O wait (31.8% of the profile).** The miss wave is already
  streamed in parallel with wave 1, and the optimistic whole-token pass is
  already gated by `miss_free_streak_` so it is not paid at low hit rates.
  Hiding the rest needs cross-layer prefetch (stream layer *n+1* while layer
  *n* computes), which needs layer *n+1*'s routes - i.e. router lookahead - and
  a ring-side lifetime audit. That is the real decode project.
- **Routed GEMV (21.6%).** This is already the GEMV path (see attribution), so
  the #208 "64x tile waste" lever is spent here. A faster IQ4_NL GEMV
  (bandwidth-bound, more rows per threadgroup) is the remaining kernel idea.
- **Attention math (6.9%)** and the **dense branch (3.3%)** are the other terms
  inside the span; both are kernel-level.
- **Prefill:** 4k chunk size (+4.0%, knob) is the one measured gain left; Mode-A
  wave I/O is overlapped by the whole-layer prefetch, and prefill attention is
  the next GPU term.

The bucket closes on the plateau rule for the cheap levers, with the decode
headroom above documented and measured rather than left implicit.

## Reproduce

```bash
BIN=/path/to/build/src/cli/m1infer
M=/Users/justin/models/gguf/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf
PROMPT="You are a coding agent working in a local repository. Explain the trade-off between prefill throughput and decode latency on an Apple M1 with unified memory, then list three concrete optimizations for a mixture-of-experts model and the risk of each. Keep the answer short."

# Cold prefill (1024-token prompt, 8 gen), median of 3
$BIN bench --model $M --temperature 0 --prompt-tokens 1024 --max-tokens 8

# Agent-prompt decode at 64 generated tokens, median of 3
$BIN bench --model $M --temperature 0 --prompt "$PROMPT" --max-tokens 64

# 4k chunk-size A/B
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 2048
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 4096

# Attribution
M1INFER_STAGE_PROFILE=1 $BIN bench --model $M --temperature 0 \
    --prompt "$PROMPT" --max-tokens 16 2> run.log
python3 scripts/stage_attribution.py run.log

# Official performance gates (records Cold Prefill + decode + quiet signals)
python3 scripts/bench_suite.py --m1infer $BIN --gates performance \
    --models Gemma-4-26B-A4B --quiet-check --repetitions 3 --decode-tokens 64 \
    --model Gemma-4-26B-A4B=$M
```
