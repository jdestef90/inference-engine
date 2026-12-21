# Qwen4-35B-A3B (`qwen4exp`) Expert-Streamed acceptance gate

**Ticket:** [#88 qwen4exp parity and decode gate](https://github.com/jdestef90/inference-engine/issues/88) (parent spec [#76](https://github.com/jdestef90/inference-engine/issues/76))
**Date:** 2026-12-19
**Machine:** Apple M1 (16 GiB), macOS, Release build
**Model:** `/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` (two shards, `qwen4exp`, 41 layers, 256/8 MoE)

This is the real-model gate for the Metal Expert-Streamed `qwen4exp` runner
(`#82`-`#87`, `#90`). It records the measured numbers and which gates pass.
The commands are the on-demand verification binaries and `m1infer bench`;
none of them are registered with `ctest` because they need the 30+ GiB model.

## Environment

| Item | Value |
|---|---|
| `vm.swapusage` at session start | `155.00 MiB` used (`197.81 MiB` at the rotation) |
| Memory ceiling | `13.5 GiB` (default) |
| Build | `cmake -DCMAKE_BUILD_TYPE=Release`, `-j8` |

## Parity

Method: the CPU tracer (`Qwen4ExpRunner`) is the full-vocabulary reference
oracle available on this host (`bmoe-server` exposes no full-vocab logprob
dump). Both runners evaluate the same token ids with `F16` KV, and
`verify_live_qwen4exp_forward` writes one FP32 logits vector per step so the
cosine and greedy top-1 can be compared step by step:

```bash
# CPU oracle
Q4EXP_KV_F16=1 Q4EXP_STEP=1 build/tests/verify_live_qwen4exp_forward <model> ids.txt cpu_step.bin
# Metal Expert-Streamed, compared against the oracle
Q4EXP_METAL=1 Q4EXP_STEP=1 Q4EXP_COMPARE=cpu_step.bin \
  build/tests/verify_live_qwen4exp_forward <model> ids.txt metal_step.bin
```

8-token prompt, F16 KV. The step run feeds one token at a time (the first
token is a one-token cold prefill, the rest are Warm Prefix Turn steps); the
chunk run evaluates all 8 tokens in one Cold Prefill call. These are the
post-parity-fix numbers (#88: GDN token layouts and ordered Metal dispatches);
the earlier pre-fix figures were Cold Prefill cosine `0.361` and Warm Prefix
min `0.707`. Decode numbers are post-#89 (see below).

| Gate | Required | Measured | Result |
|---|---|---|---|
| Cold Prefill, greedy top-1 (8-token chunk) | exact match | `220 == 220` | **PASS** |
| Cold Prefill, logit cosine | `>= 0.9999` (F16) | `0.9988` | **FAIL** |
| Warm Prefix Turn, greedy top-1, first token | exact match | `198 == 198` | **PASS** |
| Warm Prefix Turn, greedy top-1, continuation | exact match | `7/8` steps (step 7 differs) | **FAIL** |
| Warm Prefix Turn, logit cosine | `>= 0.9999` (F16) | min `0.9987` | **FAIL** |
| 32-token greedy continuation (`Q4EXP_GEN=32`) | exact match every step | not re-measured after #88 | - |
| Logit cosine, Q8_0 KV | `>= 0.999` | not separately gated (parity runs F16) | - |

The residual to the `0.9999` F16 gate is now `0.0011` (Cold Prefill) and
`0.0012` (Warm Prefix minimum), not a structural mismatch: the first token
matches the oracle, and the Metal runner's own synthetic parity test
(`test_qwen4exp_metal_runner`) passes `>= 0.999`. It is consistent with F16
activation accumulation and a different summation order across the 41 real
layers on Metal, where the CPU oracle accumulates in F32. Reaching `0.9999`
would need a higher-precision accumulation path (or F32 activations), which is
a separate change rather than a layout bug.

The 32-token continuation is unmeasured after #88: it needs both the CPU
oracle (about `0.4 tok/s` on this host) and the Metal runner over the 33 GiB
model for 33 steps, which is a long real-model run rather than a cheap check.
The last pre-fix measurement was `3/33` top-1 matches; it is not carried
forward as if it were post-fix.

## Decode speed

`m1infer bench` now benchmarks the Metal Expert-Streamed runner for
`qwen4exp` by default (`--cpu-oracle` keeps the tracer). Short prompt, 32
generated tokens, `Q8_0` KV, `128 MiB` PLE cache:

| Path | Decode | Gate | Result |
|---|---:|---:|---|
| `m1infer bench` (Metal), post-#89 | **2.48 tok/s** | `>= 7.8` | **FAIL** |
| `m1infer serve` `/v1/completions` (Metal), last measured before #89 | **0.35 tok/s** | `>= 7.8` | **FAIL** |
| Baseline `bmoe-server-0.55.1` (docs) | 8.2-9.2 tok/s | reference | - |

Bench prefill on the 32-generated-token workload was `1.51 tok/s` after #89
(baseline `106.4 pp tok/s`). The gate is `0.95x` of the measured `8.2`
baseline. The measured shortfall is dominated by genuine per-layer GPU work
(Hyper-Connection, GatedDeltaNet, attention and MoE), the single-threaded host
PLE projection, and the ~82 remaining command-buffer waits per token. Decode
tuning is #89's scope; this ticket records the honest numbers.

> **Update (#89):** decode profiling and one-knob-at-a-time tuning raised
> `bench` decode from `1.38` to `2.48 tok/s` (`1.80x`) with bitwise-identical
> logits, so the `7.8 tok/s` gate still **FAILS**. The profile, accepted and
> rejected knobs and the before/after numbers are in
> [`qwen4exp-decode-profile.md`](qwen4exp-decode-profile.md).

## Zero-swap rotation

`verify_live_qwen4exp_rotation` rotates every model through one `serve`
engine at the default `13.5 GiB` ceiling and synchronously unloads each:

| Model | Resident at load | Unload resident | PLE cache after unload |
|---|---:|---:|---|
| Qwen4-35B-A3B | 5,026,627,584 B | 0 B | gone (`127 MiB` capacity while loaded) |
| Qwen3.5-4B | 3,301,015,552 B | 0 B | - |
| Qwen3.6-35B-A3B | 3,013,263,360 B | 0 B | - |
| Gemma-4-12b | 12,276,154,368 B | 0 B | - |
| Gemma-4-26B-A4B | 5,732,794,368 B | 0 B | - |

`vm.swapusage`: before `197.81 MiB`, after `197.81 MiB`, **growth `0.00 MiB`**.
Gate `0.00 MiB` -> **PASS**. The absolute swap was already non-zero from other
system activity; the gate is the delta across the rotation. A repeat rotation
measured `209.75 -> 201.75 MiB` (**`-8.00 MiB`**): still no growth, with the
negative delta coming from system reclamation during the run.

## Gate summary

| Gate | Result |
|---|---|
| Greedy top-1, first token | PASS (Cold Prefill `220 == 220`; one-token Warm step `198 == 198`) |
| Greedy top-1, 32-token continuation | not re-measured after #88 (last pre-fix: `3/33`) |
| Logit cosine `>= 0.999` (F16 `0.9999`) | FAIL (Cold Prefill `0.9988`; Warm Prefix min `0.9987`) |
| Cold Prefill and Warm Prefix Turn | both measured; both just below the F16 cosine gate |
| Qwen4 decode `>= 7.8 tok/s` | FAIL (`2.48` bench post-#89, `1.53` forward decode post-#89; serve last measured `0.35` before #89) |
| Rotation including Qwen4, `0.00 MiB` swap | PASS |
| Results documented | this file |

Open questions for follow-up: the remaining `0.0011`-`0.0012` cosine residual is
consistent with F16 accumulation order rather than a layout defect, and the
served decode was last measured before #89 so it needs a fresh run. The
per-layer curve harness and the static precision audit for that residual are in
[`qwen4exp-parity-proof.md`](qwen4exp-parity-proof.md) (#114); the real-model
curve is still pending a quiet-host run. The Sparse
Attention Indexer cannot run on the served Q8_0 KV Pages (see below), so long
prompts still pay dense attention cost.

## Sparse Attention Indexer on the served path

The served `qwen4exp` engine uses `Q8_0` KV Pages, while the indexer's
gather-attention kernel (`si_gather_attention`) reads the main KV pages as F16
(`device const half*`). The indexer's own shared K head is a separate F16 cache
and its scoring works for any main-KV type, but applying the selection needs a
Q8_0 gather kernel that does not exist. Until one lands, the served path runs
dense paged attention: `GET /status` reports
`"sparse_indexer": {"enabled": false, "reason": "Q8_0 KV Pages: sparse gather attention requires F16"}`,
and the Prefix State pool does not reserve indexer K pages for Q8_0 KV.

Accepted judgement calls from the review follow-up: `qwen4exp_metal_runner.cpp`
stays a single translation unit with raw scratch-offset fields, other
families' real-model gates were not re-run, and the `0.999` cosine and
`7.8 tok/s` decode gates remain open.
