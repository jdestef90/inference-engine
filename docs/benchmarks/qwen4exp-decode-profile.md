# Qwen4-35B-A3B (`qwen4exp`) decode profile and tuning

**Ticket:** [#89 qwen4exp decode profiling and tuning](https://github.com/jdestef90/inference-engine/issues/89) (parent spec [#76](https://github.com/jdestef90/inference-engine/issues/76))
**Date:** 2026-12-19
**Machine:** Apple M1 (16 GiB), macOS, Release build (`-DCMAKE_BUILD_TYPE=Release`, `-j8`)
**Model:** `/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf`
**Runner:** Metal Expert-Streamed (`Qwen4ExpMetalRunner`), Q8_0 KV, 128 MiB PLE cache

Geometry measured from the real model: 40 trunk layers, `d_model=2048`,
`hc=4`, 256 experts / top-8, `expert_ff=512`, `shared_ff=512`,
10 full-attention layers, 1 PLE layer (`ngram=3`, `heads_per_ngram=8`,
`ple_embd=128`).

## How the profile was taken

`m1infer bench` drives one cold prefill then autoregressive steps through
`eval_logits_f32`. The Metal runner and `Qwen4ExpSsmLayer` now record stages
through the existing `StageProfiler` (`M1INFER_STAGE_PROFILE=1`); GPU stages use
each command buffer's own `GPUStartTime`/`GPUEndTime`, host stages use wall
time. With the profiler off the code is inert.

```bash
M1INFER_STAGE_PROFILE=1 build/src/cli/m1infer bench \
  --model .../Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --prompt-tokens 8 --max-tokens 8 --temperature 0
```

Stage names are `{prefill,decode}.{ssm,attn,ffn,moe,ple_gpu,ple_prepare,ple_gather,embed}.*`
(`ple_host` in the historical tables below predates #125, which moved the PLE
projection/norm/conv onto Metal).
Per-stage numbers below are averaged over the run (7 decode steps, 1 prefill
chunk of 8 tokens).

## Baseline profile (before tuning)

8-token prompt, 8 generated tokens, Q8_0 KV: **prefill 1.34 tok/s, decode
1.44 tok/s** (32 generated tokens: prefill 1.31, decode **1.38** tok/s).

Decode, per call (7 steps):

| stage | avg ms | note |
|---|---:|---|
| `decode.ple_host` | **70.3** | host PLE projection for the one PLE layer, per token |
| `decode.ssm.hc_mix_attn` | 2.10 | ×210 (30 SSM layers) |
| `decode.ssm.hc_mix_ffn` | 2.08 | ×210 |
| `decode.ssm.hc_update_attn` | 1.62 | ×210 |
| `decode.ssm.hc_update_ffn` | 1.59 | ×210 |
| `decode.ffn.hc_mix` | 2.12 | ×70 (10 attn layers) |
| `decode.attn.hc_mix` | 2.10 | ×70 |
| `decode.ffn.hc_update` | 1.59 | ×70 |
| `decode.attn.hc_update` | 1.63 | ×70 |
| `decode.ssm.moe` | 0.94 | ×210 |
| `decode.ssm.qkv_proj` | 0.78 | ×210 |
| `decode.ssm.gdn` | 0.42 | ×210 |
| `decode.ssm.io_wait` | 0.22 | ×210 |
| `decode.moe.experts` | 0.92 | ×70 |
| `decode.attn.core` | 0.78 | ×70 |
| `decode.output_head.lm_head` | 10.0 | ×8 |

The profile showed the runner is **command-buffer round-trip bound**, not
math bound: a decode token issued roughly 500 `commit_and_wait` calls
(~13 per SSM layer, ~12 per attention layer), and each single-kernel command
buffer cost ~1.5-2 ms of GPU-timestamp time on M1. The hyper-connection (HC)
stages alone were ~295 ms/token, the host PLE projection ~70 ms/token, and the
actual expert/matmul work a few tens of ms.

## Knobs, one at a time

Measurements are decode tok/s on the same 8-prompt/8-generated workload unless
noted. Every accepted knob was checked for parity (see below).

| # | Knob | Measurement | Decision |
|---|---|---|---|
| 1 | Hoist per-token PLE projection weights (were re-read from the shard on every token) | `ple_host` 70.3 → 42-48 ms/token | **accepted** |
| 2 | Batch each SSM layer into 2 command buffers (one encoder + `encode_barrier`) instead of ~13 commits | decode 1.44 → **2.19** tok/s | **accepted** |
| 3 | Batch each attention layer into 2 command buffers instead of ~12 commits | decode 2.19 → **2.35** tok/s | **accepted** |
| 4 | F16 KV (`--kv-f16`) instead of Q8_0 | 32 tokens: 2.48 vs 2.48 tok/s | **rejected** (no gain, doubles KV memory) |
| 5 | Split the MoE buffer to overlap expert I/O with the shared expert again | `io_wait` is 1.16 ms/layer after batching, but an extra commit/wait costs ~1-2 ms | **rejected** (would cancel out) |
| 6 | Parallelise the host PLE matvec across threads (row split, same per-row double accumulation) | `ple_host` 42-46 → **15.6 ms/token**; A/B decode median **2.50 → 2.62** tok/s | **accepted** |
| 7 | Run the two PLE projections on the GPU (`metal::Ple::encode_matvec`, F32) for single-token decode; prefill keeps the host row-split | decode `ple_host` 15.6 → **6.5-12.5 ms/token**; A/B median 2.56 vs 2.59 tok/s (within run noise) | **accepted** (profile win, decode delta below noise) |
| 8 | Parallelise the HC `hc_down` dot product across a threadgroup (256 threads/row) | SSM `attn_gpu` 5.07 → 8.58 ms/layer, decode 2.40 → 1.70 tok/s | **rejected** (more threads per tiny row costs more than the serial walk) |
| 9 | Same `hc_down` split with one SIMD group per row (32 threads) | decode 2.45/2.43 vs base 2.32/2.44 tok/s | **rejected** (neutral, no measurable gain) |

The one hard command-buffer boundary kept per layer is the CPU router top-k,
which reads router logits produced by the GPU (ADR-0004). Everything else is a
barrier inside one compute encoder, the same pattern `gemma4moe_runner` already
uses for its LM head.

### Why batching helps

Each `commit_and_wait` on M1 costs ~1.5-2 ms of GPU-timestamp time even for a
tiny kernel. With one encoder per layer the GPU executes ~20 dispatches back to
back: an SSM layer's attention half is now 5.25 ms total (was ~10 × 2 ms), its
MoE half 1.94 ms; an attention layer is 4.88 ms + 1.90 ms. The number of waits
per decode token fell from roughly 500 to ~82.

## Final profile (after tuning)

8/8 run: prefill 1.49 tok/s, decode **2.24-2.35 tok/s**. 32 generated tokens:
prefill 1.51 tok/s, decode **2.48 tok/s** (Q8_0; F16 identical).

| stage | avg ms | note |
|---|---:|---|
| `decode.ssm.attn_gpu` | 5.25 | per SSM layer, whole phase 1 |
| `decode.ssm.moe_gpu` | 1.94 | per SSM layer, phase 2 |
| `decode.ssm.io_wait` | 1.16 | expert NVMe stall, no longer overlapped |
| `decode.attn.layer1_gpu` | 4.88 | per attention layer (HC+attn+HC+HC+router) |
| `decode.attn.layer2_gpu` | 1.90 | per attention layer (shared expert+MoE+HC) |
| `decode.ple_host` | 6.5-12.5 | PLE projection on decode (GPU matvec; the host row-split runs on prefill) |
| `decode.ple_gather` | 2.96 | PLE table rows through the cache |
| `decode.moe.io_wait` | 0.99 | per attention layer |

### Before / after summary

| Workload | Before | After | Change |
|---|---:|---:|---:|
| bench, 8 prompt / 32 generated, Q8_0 | 1.38 tok/s | **2.48 tok/s** | **1.80×** |
| bench, 8 prompt / 8 generated, Q8_0 | 1.44 tok/s | 2.35 tok/s | 1.63× |
| `verify_live_qwen4exp_forward`, 8-token step run | 1.05 tok/s | 1.53 tok/s | 1.46× |
| prefill, 8 prompt / 32 generated | 1.31 tok/s | 1.51 tok/s | 1.15× |

## Gate status

| Gate | Required | Measured | Result |
|---|---:|---:|---|
| Qwen4 decode | `>= 7.8 tok/s` | **2.48 tok/s** | **FAIL** |

The gate is `0.95x` of the 8.2 tok/s `bmoe` baseline and remains out of reach
on this host. The tuning is real (1.8×, bitwise-identical logits) but the
remaining cost is spread across genuine GPU work per layer (HC + GDN +
attention + MoE), the single-threaded host PLE projection, and the ~82 remaining
command-buffer waits. Closing the rest would need kernel-level work (fusing the
HC stages into the surrounding kernels, a GPU PLE projection) rather than the
one-knob-at-a-time tuning this ticket scoped. No number here is extrapolated or
rounded up to the gate.

## Kernel-level follow-up (2026-12-20)

Branch `fix/qwen4-kernel-hc` off `integration/spec-92` (`ada125b`). Same host,
model, Q8_0 KV and `m1infer bench --prompt-tokens 8 --max-tokens 32` workload
as the profile above, one run at a time. Session baseline re-measured before
any change: **decode 2.70 tok/s, prefill 1.33 tok/s** (`ssm.attn_gpu` 4.84
ms/layer, matching the brief's stage profile).

A standalone microbenchmark of the HC primitive at the real shape
(`d_model=2048`, `low_rank=256`, 4 streams, FP32 weights) measured
**mix 1.404 ms, update 1.015 ms** per call. Two mixes plus two updates per
layer is `4.84 ms` - HC alone was essentially the whole `ssm.attn_gpu`
stage. Each change below was A/B'd on the real workload:

| # | Knob | Measurement | Decision |
|---|---|---|---|
| 10 | `update()` reuses the norm + inject that the preceding `mix()` already computed (streams are unchanged between them for one token, so the values are identical, not a reorder) | `ssm.attn_gpu` 4.84 -> 3.90 ms/layer, `ssm.moe_gpu` 1.79 -> 0.73; decode **2.70 -> 3.41** tok/s | **accepted** |
| 11 | Keep the `hc_down`/`hc_up` matrices in their native Q8_0 form and dequantize in-kernel (they were expanded to F32; Q8_0 is 4x fewer bytes and the values are identical) | `ssm.attn_gpu` 3.90 -> 1.81 ms/layer; decode **3.41 -> 4.92** tok/s | **accepted** |
| 12 | Walk each `hc_down` row with one SIMD group (32 lanes, `simd_sum`) instead of one thread | microbench mix 1.415 -> 0.963 ms, update 1.005 -> 0.490 ms; `ssm.attn_gpu` 1.81 -> 1.435 ms/layer; decode **4.92 -> 5.47** tok/s | **accepted** |

Knob 12 reorders the additions inside one row's dot product. Real-model parity
was re-checked with the documented method (`verify_live_qwen4exp_forward`,
F16 KV, 8-token step run against the CPU oracle): **8/8 greedy top-1 matches,
min cosine 0.999936** (the F16 gate is 0.9999; the residual recorded in
`qwen4exp-gate.md` was 0.9987). The bench's synthetic prompt is near-tied, so
its generated ids do flip between runs; the logits do not.

Final stage profile on this workload (8 prompt / 32 generated):

| stage | before | after | note |
|---|---:|---:|---|
| `decode.ssm.attn_gpu` | 4.84 | **1.435** | ms per SSM layer, phase 1 |
| `decode.attn.layer1_gpu` | 4.57 | **1.156** | ms per attention layer |
| `decode.ssm.moe_gpu` | 1.79 | 0.98 | ms per SSM layer, phase 2 |
| `decode.attn.layer2_gpu` | 1.79 | 1.00 | ms per attention layer |
| `decode.ssm.io_wait` + `moe.io_wait` | 929 | 973 | ms over the run; unchanged (expert NVMe stall, still exposed) |

PLE was not touched by this work; its remaining cost is `ple_host` 2.8 ms and
`ple_gather` 2.7 ms per token in this session.

`ctest` is 39/39, plus a new `test_hyper_connection` case asserting the Q8_0
path matches the FP32 path fed the same dequantized weights.

The decode gate is still **not met**: 5.47 tok/s against the 7.8 floor. The
remaining decode time is now spread over the rest of the per-layer GPU work
(GDN/attention kernels, MoE), expert I/O waits that are still exposed, and the
remaining HC dispatch sequence (norm -> down -> silu -> up -> mix).

### Workload tiers

`m1infer bench --prompt-tokens 1024 --tier <t>`, one run at a time, quiet host.
These are the plain CLI bench path (one 1024-token cold prompt), while the tier
values recorded in `m1-16gb-baseline.json` came from the suite harness with its
1024 cold / 4096 warm-prefix setup, so the ratios are indicative and the
absolute values are not directly comparable - the long run here starts at 1024
context instead of 4096 and is therefore optimistic.

| Tier | Generated | Prefill tok/s | Decode tok/s | Recorded baseline | Ratio |
|---|---:|---:|---:|---:|---:|
| short | 256 | 30.73 | **5.10** | 2.93 | 1.74x |
| medium | 1024 | 30.65 | **5.03** | 2.79 | 1.80x |
| long | 4096 | 30.69 | **3.85** | 2.35 | 1.64x |

Expert-cache hit rate was 0.90 / 0.97 / 0.99 on the three tiers. Prefill at the
1024-token prompt is 30.7 tok/s, well above the 4.47 tok/s cold-prefill median
recorded in `m1-16gb-baseline.json`; the HC changes run in prefill too.

## Parity

- `ctest` qwen4exp suites all pass, including `test_qwen4exp_metal_runner`
  (synthetic logit cosine gate) and `test_qwen4exp_ssm`.
- Real model, 8 tokens fed one at a time, F16 KV: the Metal logits after this
  change are **bitwise identical** to the pre-change Metal logits
  (`cmp` of the two logits files), with identical greedy top-1 at every step.
  The pre-existing metal-vs-CPU-oracle residual documented in
  `qwen4exp-gate.md` is unchanged by this work; it is not introduced here.

## Other families

The full `ctest` suite (39 tests) passes: qwen35, qwen35moe, gemma4,
gemma4moe, server and shared seams. The changes are confined to
`qwen4exp` runner/SSM code paths; no other family's code was modified.
Real-model gates for the other families were not re-run in this session
(they need their own 30+ GiB models and long runs), so their decode numbers are
guarded by their tests, not re-measured here.

## Hyper-Connection stage fusion (#124)

Branch `ticket/124-fuse-hyper-connection` off `main` (`d218415`). These are
kernel-level numbers from `test_hyper_connection` (shape `d_model=2048`,
`low_rank=256`, 4 streams, 20 repetitions per command buffer, M1 16 GiB). The
host was running parallel builds (load 3.6), so **timings are PROVISIONAL**. No
model was loaded in this session, so there is no new `m1infer bench` row here.

Dispatch counts per HC stage (one dispatch = one `dispatchThreadgroups:`), as
counted by the `DispatchCounts` profiler counter:

| stage | before | after |
|---|---:|---:|
| mix (`norm, down, silu, up, mix`) | 5 | **3** (`norm, down, up+mix`) |
| update (`norm, down, update`) | 3 | **1** (`hc_update_fused`) |
| `update_from_mix` (decode) | 1 | 1 |

A decode layer runs two mixes and two `update_from_mix`, so its HC dispatch
count falls from 12 to 8.

Kernel time, median of 3 trials, repeated runs (PROVISIONAL - one run under a
heavily loaded host inverted the Q8_0 rows, so treat the small mix deltas as
noise and only the update delta as signal):

| weights | stage | before ms | after ms | change |
|---|---|---:|---:|---:|
| F32 | mix | 0.772 | 0.797 | +3% (slightly slower) |
| Q8_0 | mix | 0.101 | 0.096-0.100 | -1% to -5% |
| F32 | update | 0.453 | 0.053 | **-88%** |
| Q8_0 | update | 0.060 | 0.017 | **-71%** |

The update win is mostly because `hc_update_fused` evaluates only the
`n_streams` inject rows the residual update consumes, instead of all
`low_rank + n_streams` rows, and does it in one dispatch.

Parity: `test_hyper_connection` asserts the fused stages are **bitwise
identical** (F16 output bits) to the dispatch sequence at `{128, 32}` and
`{2048, 256}` for F32 weights and at `{2048, 256}` for Q8_0, with the dispatch
counts above asserted through the same profiler counter. All 40 ctest suites
pass.

Why not one dispatch per site: a single threadgroup has to carry the down/up
matvec, and one GPU core cannot saturate weight bandwidth - measured **8x
slower** for mix (6.1 ms vs 0.77 ms). The mix tail is fused but the down matvec
stays its own dispatch. A truly single-dispatch mix would mean folding into the
attention/GEMM kernels, which this ticket leaves out to keep the change scoped
to Hyper-Connection.

## PLE on GPU (#125)

The PLE sublayer no longer does any projection, grouped RMSNorm, gating or
conv on the host. `Qwen4ExpMetalRunner::run_ple_sublayer` now encodes the whole
sublayer into the existing Metal PLE kernels
(`ple_matvec` -> `ple_gate` -> `ple_gated_norm` -> `ple_conv1d` +
`ple_conv_state` -> `ple_residual_add`) in one command buffer per batch, for
prefill and decode alike. The `ple_host` stage is gone; the profile now records
`ple_gpu` (command-buffer GPU time) and `ple_prepare` (the unavoidable F16
stream <-> F32 staging copies) next to the unchanged `ple_gather`.

The kernels are batched over tokens (`kPleBatchTokens = 64`) and the PLE
scratch is sized for that batch, not the whole prefill chunk, so the extra
device memory is a few MiB. The conv weight is transposed once at load from
the GGUF `[channel][kernel]` order to the kernel's `[kernel][channel]` order
and kept in F32; `ple_conv1d` gained a weight-type field so it can read F32
(the old path only accepted F16).

**Timing is PROVISIONAL and not re-measured here.** The machine-quiet rule for
this ticket forbids loading the real Qwen4 model or running `m1infer bench`, so
no new tok/s number is recorded. The last profile before this change attributed
`ple_host` 2.8 ms/token (down from 6.5-12.5 and originally 70.3); that CPU time
is what this change removes, and `ple_gpu` now carries it on the GPU. The
kernel-level parity tests and the full Qwen4 Metal-vs-CPU oracle suite pass
(`ctest` 40/40), which is the correctness evidence available without the real
weights.

## Steady-state attribution and deferred command-buffer waits (#91)

**Date:** 2026-12-22. **Runner:** Qwen4 Metal Expert-Streamed, Q8_0 KV, 128 MiB
PLE cache. **Method:** `M1INFER_STAGE_PROFILE=1 m1infer bench --prompt-tokens <P>
--tier <tier> --temperature 0`, one run at a time on a quiet host. Unlike the
8-token profile above (cold cache, hit 0.60), these runs are warm (Expert Cache
hit 0.92 at the short tier, 0.97 at medium) and average over every decode step,
so the per-token numbers are steady state rather than a cold first token.

### Where a decode token goes (short tier, before)

256-token prompt, 256 generated, 255 decode steps, decode **5.77-5.80 tok/s**.
The `StageProfiler` accounts for **133.2 ms/token**; the measured decode is
**173.3 ms/token**. `sample(1)` of the process during decode shows the main
thread almost entirely in `__psynch_cvwait` inside
`MTLCommandBuffer waitUntilCompleted`: the missing ~40 ms/token is CPU<->GPU
wait latency, not math. The decode step issued ~83 `commit_and_wait` calls per
token (two per layer over 40 layers, plus PLE and the two output-head buffers),
each paying a submission/completion round trip.

Per-token stage attribution (ms):

| category | before |
|---|---:|
| SSM attention half GPU (`ssm.attn_gpu`, x30) | 40.26 |
| attention layer, attention half GPU (`attn.layer1_gpu`, x10) | 28.46 |
| SSM MoE half GPU (`ssm.moe_gpu`, x30) | 25.05 |
| attention layer, MoE half GPU (`attn.layer2_gpu`, x10) | 8.49 |
| SSM expert I/O wait (`ssm.io_wait`) | 8.31 |
| LM head (HC mix + `output.weight` GEMV) | 9.58 |
| attention expert I/O wait (`moe.io_wait`) | 2.94 |
| PLE (`ple_gpu` + `ple_gather` + `ple_prepare`) | 1.68 |
| host encode + top-k + expert prepare | 8.18 |
| embed | 0.26 |
| **stage total** | **133.2** |
| **measured wall** | **173.3** |

### Lever: defer the FFN wait

The FFN half of a layer is only consumed by the next layer, and both halves are
submitted to the same `MTLCommandQueue`, which executes command buffers in
commit order. So the FFN buffer is committed with `commit_async` and reaped
only after the next layer's attention wait returns: one wait now covers both.
Waits per token fall from ~83 to ~42. No arithmetic moves - the same kernels run
in the same order inside each buffer.

Median of 3, one run at a time:

| tier (prompt / generated) | before | after | change |
|---|---:|---:|---:|
| short (256 / 256) | 5.78 | **7.12** | 1.23x |
| medium (1024 / 1024) | 4.95 | **5.39** | 1.09x |

Short-tier attribution after the change: stage total 115.2, measured wall 136.0,
so the wait gap halves (**40.1 -> 20.6 ms/token**) and the stage total also
falls (133.2 -> 115.2) because back-to-back queued buffers keep the GPU busy
instead of idling between synchronous waits.

### Why the medium tier gains less

Medium-tier steady-state profile (1024 prompt, 1024 generated, after the
change, decode 5.14 tok/s profiled): stage total **178.3 ms/token** against
**194.6 ms/token** measured, so waits are already a small share. The time is
context-scaling GPU work:

| stage | ms/token | note |
|---|---:|---|
| `attn.layer1_gpu` | **65.0** | 6.50 ms per attention layer at ~1.5K context |
| `ssm.attn_gpu` | 39.7 | 1.32 ms per SSM layer |
| `ple_gather` | **25.4** | PLE table NVMe misses under the 128 MiB cache |
| `ssm.moe_gpu` | 21.8 | 0.73 ms per SSM layer |
| `lm_head` | 7.9 | |
| `attn.layer2_gpu` | 7.3 | |
| `ssm.io_wait` + `moe.io_wait` | 6.0 | expert NVMe stall |

Both `attn.layer1_gpu` and `ple_gather` grow with sequence length, so a fixed
per-token wait saving matters proportionally less as the tier grows.

### Remaining gap to the 7.8 tok/s gate

No gate threshold was changed. The deferred-wait lever is real but not enough:
short 7.12 (0.91x of the gate), medium 5.39 (0.69x). The profile points at the
next levers, in order of the measured medium-tier cost:

1. **Dense attention at context** (65 ms/token at medium). The Sparse Attention
   Indexer would bound it, but it is disabled on the served Q8_0 KV Pages (the
   gather kernel reads F16) and only selects beyond `top_k = 2048` anyway, so a
   Q8_0 gather kernel plus a longer context are both needed.
2. **Remove the per-layer CPU router boundary.** ADR-0004 already specifies
   GPU top-k (<=256) + CPU final sampling, and `encode_topk` /
   `encode_router_finalize` exist for qwen35moe and gemma4moe. With no boundary,
   many layers can share one command buffer instead of one wait per layer.
3. **PLE table I/O** (25 ms/token of gather at medium): the 128 MiB cache
   thrashes over the ~11 GiB table on a long sequence.
4. **Expert I/O wave splitting** to hide the remaining ~6 ms/token of exposed
   expert wait.

## Split-K decode attention (#91, second lever)

**Date:** 2026-12-22. Same host, model, Q8_0 KV and 128 MiB PLE cache as above.

**Why this lever.** The medium-tier steady-state profile above put
`attn.layer1_gpu` at **65.0 ms/token** (6.50 ms per full-attention layer), the
single largest decode item, and it grows with context. Isolating the scalar
decode kernel (`fa_paged_q8_0`) at the real geometry (16Q/2KV, d=256, Q8_0)
with wall time around one command buffer shows it is **latency-bound**:

- ~1.0 ms at kv_len 256, ~3.4-4.8 ms at 1024, ~6.9-8.6 ms at 2048 across runs
  (the spread is thermal; the point is the near-linear growth with context).
- The time is **flat in the number of head threadgroups** (1 to 16 query heads
  all took ~4 ms at kv_len 1024), so one 32-lane simdgroup walking the KV range
  with a serial online-softmax chain leaves the GPU idle. A stale comment
  claiming 0.019 ms at kv_len 1024 was from a different setup and is corrected
  in `paged_attention.mm`.

**Lever.** For a single query row the KV range is now partitioned across
`n_splits` threadgroups (`tgid.z`). Each split accumulates its own online
softmax partial `(o, m, l)` into a scratch buffer, and a new `fa_combine_q8_0`
kernel merges them (`m = max`, `o = sum(o_s * exp(m_s - m))`, `l` likewise).
`n_splits = 8` for `M == 1` Q8_0 KV with `kv_len >= 256`; the
`M1INFER_Q4_ATTN_SPLITS` environment variable caps it (default 8, `1` disables).
The first policy was `clamp(kv_len / 128, 1, 8)`; a short-context sweep (below)
showed 8 splits is fastest from `kv_len` 256 up, so the ratio rule was leaving
~2 ms/token on the short tier.

Kernel ms, 16Q/2KV d=256 Q8_0, final build (wall, one command buffer):

| kv_len | 1 split | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 3.37 | 1.85 | 1.19 | **0.86** | 0.93 |
| 2048 | 6.88 | 3.45 | 2.07 | 1.43 | **1.42** |

**End-to-end decode**, median of 3, same binary with `M1INFER_Q4_ATTN_SPLITS`
(the controlled A/B):

| tier | 1 split | 8 splits | change |
|---|---:|---:|---:|
| short (256 / 256) | 7.12 | **7.73** | 1.09x |
| medium (1024 / 1024) | 5.40 | **7.85** | 1.45x |

Against `main` before this change (no split-K, previous session's medians):
short 7.12 -> 7.73 and medium 5.39 -> 7.85. The medium tier gains much more
because attention is a larger share at longer context. The medium tier now
clears the 7.8 tok/s floor on this host (thin, +0.6%); the short tier is 0.99x
of it.

**Rejected within this lever.** Unrolling the head-dim loops to a fixed
16-block bound (to keep the per-lane accumulators in registers) gave no
measurable kernel gain and perturbed one Gemma-4 warm-prefix parity case
(cosine 0.9983 against its 0.999 gate), so it is not in the final change.

**Parity.** The 8-token step run (Metal vs the CPU oracle) produces
**identical per-position cosines with 1 and 8 splits** (8/8 greedy top-1, min
cosine `0.995306`), so split-K adds no parity error; the residual is the
pre-existing Q8_0 KV quantization (the F16 gate run is `0.9968`). The new
`PagedAttention Q8_0 decode split-K matches the single-pass kernel` test pins
the split output against the single-pass kernel for 2/4/8/16 splits. Full
`ctest` is 42/42. No gate threshold was changed.

## Same-input projection fusion (#91, third lever)

**Date:** 2026-12-22. Re-profile of the medium tier after split-K lands the
remaining per-token budget (ms, 1024 prompt / 1024 generated, decode 7.80 in
that profiled run):

| stage | ms/token |
|---|---:|
| `ssm.attn_gpu` (x30) | 37.2 |
| `ssm.moe_gpu` (x30) | 21.5 |
| `attn.layer1_gpu` (x10) | 16.7 |
| `lm_head` | 7.4 |
| `attn.layer2_gpu` (x10) | 7.2 |
| `ssm.io_wait` + `moe.io_wait` | 4.6 |
| `ple_gather` + `ple_gpu` | 4.8 |
| host encode/top-k/prepare | ~5 |
| stage total | 107.2 |

The remaining wall (128 ms) is 107 ms of staged GPU work plus a ~21 ms
CPU<->GPU wait gap, one wait per layer. **The router boundary was evaluated and
not chosen**: qwen35moe, which already has GPU top-k/finalize, still reads the
routed ids back every layer (`moe.router_readback`) because Expert Cache
admission needs them, so GPU routing alone does not remove the wait. Removing
it would need optimistic execution plus miss repair.

**Lever.** Every qwen4exp projection is Q8_0, and several share one input row.
`encode_linear_multi` fuses up to four same-input Q8_0 GEMVs into one dispatch
(decode only; M > 1 keeps the sequential GEMVs, so prefill is unchanged). Wired
for the four SSM projections (`qkv`, `gate`, `beta`, `alpha`), attention
`Q/K/V`, and shared-expert `gate/up` in both layer kinds.

Median of 3, one run at a time:

| tier | before | after | change |
|---|---:|---:|---:|
| short (256 / 256) | 7.73 | **7.74** | 1.00x |
| medium (1024 / 1024) | 7.85 | **7.90** | 1.01x |

Parity is unchanged: the 8-token step run is still 8/8 greedy top-1 with min
cosine `0.996797`, the same per-position values as before the fusion. Full
`ctest` 42/42.

**Remaining gap.** Medium is `1.01x` the 7.8 floor and short `0.99x` - a thin
margin, not headroom. After split-K and fusion the decode budget is dominated by
bandwidth-bound weight reads (the per-layer projections and expert gathers) and
the one-wait-per-layer router readback. The only remaining large slack is that
wait gap; closing it needs optimistic GPU routing with a miss-repair path
(restore the pre-FFN streams and re-run the FFN when `miss_flag` is set), which
this ticket has not attempted.

### Split-count policy (#91, tuning)

Kernel ms at short-context KV lengths, 16Q/2KV d=256 Q8_0 (wall, one command
buffer), after the projection fusion:

| kv_len | 1 split | 2 | 4 | 8 |
|---:|---:|---:|---:|---:|
| 256 | 0.98 | 0.62 | 0.43 | **0.37** |
| 384 | 1.71 | 0.75 | 0.49 | **0.41** |
| 512 | 1.90 | 1.01 | 0.68 | **0.51** |
| 768 | 3.15 | 1.72 | 1.05 | **0.62** |

Eight splits wins at every length, so the policy is now a flat 8 (capped by the
env var) instead of `kv_len / 128`. Median of 3, one run at a time:

| tier | before | after | change |
|---|---:|---:|---:|
| short (256 / 256) | 7.74 | **8.03** | 1.04x |
| medium (1024 / 1024) | 7.90 | **7.93** | 1.00x |

Parity is unchanged (8/8 greedy top-1, min cosine `0.996797`); full `ctest`
42/42. Both tiers now clear the 7.8 floor: short `1.03x`, medium `1.02x`.

### Router-rework evaluation (#91)

Removing the per-layer CPU router readback with optimistic GPU routing plus
miss repair was evaluated and not landed. Its ceiling is the CPU critical path
it removes - router top-k plus expert prepare, `0.57+0.87` (SSM) and
`0.19+0.27` (attention) = **1.9 ms/token**, at most +0.12 tok/s. The ~21 ms
wait gap is not that path; it is one command-buffer completion wait per layer,
which the optimistic scheme still pays because it still needs `miss_flag`
before the next layer can depend on the result. With a 79% per-layer all-hit
probability (`0.97^8` at the medium hit rate) the 21% miss path pays a repair
command buffer, a stream restore and an FFN re-run (~1.2 ms), so the expected
value is negative (~-0.2 ms/layer, ~-9 ms/token). No flag was added.