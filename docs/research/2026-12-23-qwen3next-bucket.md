# Bucket: Qwen3-Next-80B-A3B (#210)

**Spec:** #199 · **Ticket:** #210 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power, lid
open, no low-power mode.
**Branch:** `ticket/210-bucket-qwen3next` off `integration/spec-199-work`
(`c856be0`).
**Model:** `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf` (42.8 GB): 48 layers,
full attention every 4th (12 full, 36 GatedDeltaNet), 512 experts / top-10,
`d_model=2048`, `expert_ff=512`, shared expert 512, 16 q / 2 kv heads, head dim
256, Q8_0 KV.

This is the bucket close-out for the largest Expert-Streamed model on the
supported set. It records the baseline row and floor, the priority, the
reproduced attribution (including a new Mode-A prefill decomposition), every
lever measured here with its medians, and the remaining headroom with data.

## Contention

The shared host (agent harness plus other sessions) kept the 1-minute load
average between **1.57 and 2.36** across these runs; the suite ceiling is 2.0,
so several samples are **CONTENDED** and the whole session is labelled, not
dropped. `vm.swapusage` did not move in any run (156.31 MiB used throughout) and
`pmset -g therm` reported no thermal or performance warning. Only deltas above
2% are read as signal.

## Baseline, floors and priority

| metric | baseline row (`m1-16gb-baseline.json`) | measured here |
| --- | ---: | ---: |
| Decode tok/s, tiers short/medium/long | 5.60 / 5.38 / 5.36 | **5.26** (64-gen agent prompt, median of 3: 5.35/5.25/5.26) |
| Decode tok/s, bmoe reference | 6.61 (4 GiB cache) / 9.16 (10 GiB cache) | — |
| Expert Cache decode hit rate (64 gen) | gate >= 0.90 | **0.8665** |
| Cold Prefill tok/s (1024-token prompt, 8 gen) | **no row** (`cold_prefill_tps` is null) | **46.22** (median of 3: 46.46/46.14/46.22), 22.1 s |
| Cold Prefill Expert Cache hit rate | — | 0.00 (Mode A does not admit) |

The decode row exists because #203 added it to `workload_tiers`; there is still
no Cold Prefill row for this model, and it is **not** written here: the model is
not in `scripts/bench_suite.py` `MODEL_SPECS`, so there is no official harness
run to record, and a row must never be hand-edited from an ad-hoc run.

**Decode floor: 6.28 tok/s** (0.95x of bmoe's real 6.61 tok/s base-flags decode,
per #203; the suite has no floor for this model because it is not wired in).
Measured 5.26 = **0.84x, FAIL**; against the tuned 10 GiB bmoe cache it is 0.57x.
There is no MoE cold-prefill throughput gate; the prefill-side gates are Warm
branched TTFT `>= 2x` and MoE cold load `< 5 s` (not measurable here without a
suite entry).

**Priority: decode-first.** The spec's clause is "prefill-first for the agent
workload *unless it is below a decode floor*", and 5.26 < 6.28. All decode-side
levers that are not kernel projects are already rejected (below), so the
measured work in this bucket is prefill-side; that split is stated, not hidden.

## Attribution (reproduced, then decomposed)

### Fixed 54-token agent prompt, 16 generated tokens (Mode B)

`M1INFER_STAGE_PROFILE=1`, `scripts/stage_attribution.py`, with the #221
joined-command-buffer decomposition. Shares are of the recorded 15.4 s.

| family | ms | share | #206 share |
| --- | ---: | ---: | ---: |
| `moe.layer.event_wait` (exposed expert-I/O wait) | 5818.0 | 37.8% | — |
| `moe.layer.moe_deferred` (joined GPU span) | 4369.1 | 28.4% | 83.7% |
| -- `joined_moe` (routed GEMV/GEMM) | 3187.2 | 20.7% | — |
| -- `joined_attn` | 1116.4 | 7.2% | — |
| `moe.layer.wave1` | 550.2 | 3.6% | 10.5% |
| `moe.tail` (shared expert + LM head) | 206.3 | 1.3% | 4.0% |
| `moe.host_lookup` | 42.4 | 0.3% | 0.8% |
| `router` | 18.0 | 0.1% | 0.4% |

The #206 shape reproduces (deferred MoE dominant, wave1 and tail small), now
split further: the exposed expert-I/O wait (37.8%) is larger than the whole
joined GPU span, and inside the span routed GEMV/GEMM is ~73% and attention
~26%. At this run's hit rate (0.42) decode is about half I/O wait and half the
M=1 gather-GEMM.

### 1024-token prompt, 8 generated tokens (Mode A prefill)

Same profiler, with two laps added in this bucket (`moe.prefill_attn_gpu`,
`moe.prefill_wave_io_wait`) so the attention wait and the wave I/O wait are
separated instead of being folded into `router`. Profile total 14.3 s of a
22.1 s prefill (the profiler drops host-encode wall time inside GPU laps).

| family | ms | share |
| --- | ---: | ---: |
| `moe.prefill_wave_io_wait` | 8228.4 | 57.6% |
| `moe.prefill_attn_gpu` | 4406.4 | 30.8% |
| `router` (host top-k) | 924.3 | 6.5% |
| `moe.layer.event_wait` | 342.2 | 2.4% |
| `moe.layer.moe_deferred` | 186.0 | 1.3% |

So a cold 1024-token chunk is **expert I/O (57.6%) plus prefill attention
(30.8%)**: the MoE GPU work is ~1%. The host router is 6.5% (a 512-way softmax +
partial sort per layer on one thread), not the dominant cost.

## Why the whole-layer prefetch never engages on this model

One expert slot is **1,671,168 B** (gate 557,056 + up 557,056 + down 557,056),
so a whole expert layer is **816 MiB**. The Prefill Staging Ring is capped at
1280 MiB (`kExpertStreamedMaxStagingBytes`) and split into two sides: **401
slots per side**. `maybe_prefetch()` needs *all* of a layer's misses in one side
(512 > 401), so with the default two sides it always falls back to the
serialized wave path, which cannot overlap I/O with attention.

Reference points: `dd` reads the GGUF at **3.35 GB/s** sequential; one chunk of
prefill streams 48 x 512 x 1.59 MiB = **41.1 GB** (38.3 GiB), and the measured 22.1 s is
~1.8 GB/s end to end.

## Levers measured in this bucket

All medians, all CONTENDED. Baseline for the 1024-token prefill is 46.22 tok/s
(22.1 s).

### 1. Single ring side so the whole layer fits (prototype) - REJECT, -5.3%

Splitting the ring 1 x 512 slots instead of 2 x 401 makes the whole-layer
prefetch available (ring 816 MiB, the spare 464 MiB goes to the Expert Cache,
8.51 -> 8.95 GiB). Wall time at the 1024-token prompt went **22.13 -> 23.30 s**
(23.36/23.23/23.34), i.e. **-5.3%**, in exchange for an I/O wait lap that is now
explicit (10.8 s) instead of buried in waves. The prefetch I/O was slower than
the wave path's, so the overlap with attention did not pay for it. Reverted.

### 2. I/O workers 4 -> 8 - REJECT, flat

Same prompt: 22.11 / 22.29 s vs 22.13 s baseline (**-0.3%**, inside noise).
Consistent with the earlier 4 -> 8 rejection in
[`2026-12-23-expert-cache-io.md`](2026-12-23-expert-cache-io.md).

### 3. Prefill chunk size - KEEP THE DEFAULT; 4096 is a documented long-prompt knob

Because Mode-A prefill never reuses the Expert Cache across chunks, every chunk
is a full 39.2 GB read of the model. That makes chunk size a first-order lever
here, unlike every other model (where it was rejected at <= 0.4%):

| workload | chunk | prefill s | prefill tok/s | verdict |
| --- | ---: | ---: | ---: | --- |
| 1024-token prompt | 512 | 41.69 | 24.54 | 2 chunks = 2 full reads |
| 1024-token prompt | 1024 | 23.30 | 43.90 | default-equivalent |
| 1024-token prompt | 2048 | 23.58 | 43.38 | flat vs 1024 |
| 4096-token prompt | 2048 | 71.25 / 71.08 | 57.5 | default: 2 chunks |
| 4096-token prompt | 4096 | 61.50 / 61.03 | 66.9 | **+16.2%** |

So at 4k prompts `--chunk-size 4096` (one chunk) is **+16.2%** over the 2048
default. It is not made the default here: `kDefaultPrefillChunkTokens` is global
and only measured on this model, and a larger chunk raises scratch memory on
every model. Recorded as an operator knob and as headroom.

### 4. Levers already measured and rejected elsewhere (not repeated)

| Lever | Status | Source |
| --- | --- | --- |
| KV precision (F16) | Rejected (decode -11% / -9.7%) | ranked backlog |
| Prefill chunk size on other models | Rejected (<= 0.4%) | ranked backlog |
| Memory Ledger ceiling | Rejected (+1.7% prefill, -4% decode) | ranked backlog |
| Q4 attention splits | Rejected (<= 0.2%) | ranked backlog |
| Gate+up A-staging fusion | Rejected (+0.1% e2e) | ranked backlog |
| Gemma mirror / embed deferral | Rejected (+0.2%) | ranked backlog |
| Grouped optimistic decode | Rejected (29-37% slower at 0.70 hit) | grouped-decode note |
| Admission / probation share | Rejected (noise) | expert-cache-IO note |

## Closure: remaining headroom documented

No measured lever cleared the 2% bar (the chunk-size finding is a knob, not a
default change), so the bucket closes with its headroom written down rather than
on a clean plateau.

**Decode** (priority side). The routed gather-GEMM at M=1 is the measured
ceiling: from #208's isolation table the dispatch time is independent of M from
1 to 64 rows, so at top-10 x 48 layers it is ~3.8 ms/layer ~ 183 ms of the 190
ms/token measured here. A decode-specialized M=1 GEMV (stream each expert's
weights once, one threadgroup reduction over K) is the only lever with a real
measured ceiling left. It is a kernel project (IQ4_XS dequant, SwiGLU, parity)
and is recorded, not attempted. The exposed expert-I/O event wait (37.8% at
0.8665 hit) has had its cheap families (grouped/optimistic, admission) rejected.

**Prefill.** In order of recorded share:
- Wave I/O (57.6%): the wave path is serial and cannot overlap I/O with
  attention because a whole layer does not fit a ring side. Overlap attempts
  (single side) lost 5.3%; a partial-prefetch design (prefetch what fits during
  attention, dispatch the prefetched experts, stream the remainder) is the
  next step and is a real code project.
- Prefill attention GPU (30.8%): the GatedDeltaNet chunkwise prefill kernel,
  the same headroom Qwen4's bucket documented.
- Host router (6.5%): 512-way softmax + partial sort per layer; could be
  parallelized or trimmed to a k-heap (~2x on a microbenchmark).
- Multi-chunk redundancy: Mode A never admits into the Expert Cache, so N
  chunks cost N full reads. Admission could recover roughly
  cache/model = 8.5/42.8 = 20% of every chunk after the first (up to ~10% at two
  chunks, more at longer prompts), at the risk of decode hit rate. Redundant once
  chunk size is maximal.

## Reproduce

```bash
BIN=/path/to/build/src/cli/m1infer
M=/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf

# Decode baseline (64 generated tokens, agent prompt), median of 3
$BIN bench --model $M --temperature 0 --prompt "$PROMPT" --max-tokens 64

# Cold prefill (1024-token synthetic prompt, 8 generated), median of 3
$BIN bench --model $M --temperature 0 --prompt-tokens 1024 --max-tokens 8

# Chunk-size A/B on a 4k prompt
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 2048
$BIN bench --model $M --temperature 0 --prompt-tokens 4096 --max-tokens 8 --chunk-size 4096

# Attribution (Mode B short prompt, and Mode A at 1024 tokens)
M1INFER_STAGE_PROFILE=1 $BIN bench --model $M --temperature 0 \
    --prompt "$PROMPT" --max-tokens 16 2> run.log
python3 scripts/stage_attribution.py run.log
M1INFER_STAGE_PROFILE=1 $BIN bench --model $M --temperature 0 \
    --prompt-tokens 1024 --max-tokens 8 2> run1024.log
python3 scripts/stage_attribution.py run1024.log

# Unit tests
ctest --test-dir build -R "expert_streamed|qwen35moe" --output-on-failure
```
