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
chunk run evaluates all 8 tokens in one Cold Prefill call.

| Gate | Required | Measured | Result |
|---|---|---|---|
| Cold Prefill, greedy top-1 (8-token chunk) | exact match | oracle `348`, metal `27` | **FAIL** |
| Cold Prefill, logit cosine | `>= 0.9999` (F16) | `0.3611` | **FAIL** |
| Warm Prefix Turn, greedy top-1, first token | exact match | `198 == 198` | **PASS** |
| Warm Prefix Turn, greedy top-1, continuation | exact match | `7/8` steps (step 7: oracle `348`, metal `198`) | **FAIL** |
| Warm Prefix Turn, logit cosine | `>= 0.9999` (F16) | min `0.7072`, per step `0.886, 0.857, 0.707, 0.771, 0.804, 0.896, 0.864, 0.855` | **FAIL** |
| 32-token greedy continuation (`Q4EXP_GEN=32`) | exact match every step | `3/33` top-1 matches, min cosine `-0.2657` | **FAIL** |
| Logit cosine, Q8_0 KV | `>= 0.999` | not separately gated (F16 already fails) | - |

The residual is not oracle noise: the first token already differs by cosine
`0.886` before any KV history exists, and the CPU tracer is self-consistent
(incremental steps reproduce the single-shot prefill logits exactly). The
Metal runner's own synthetic parity test (`test_qwen4exp_metal_runner`) passes
`>= 0.999`, so the gap is real-model specific (41 layers, real dims, IQ4_NL
experts, the ~11 GiB PLE table) and needs a follow-up; it is recorded here
rather than papered over.

The Cold Prefill result also disagrees with the Warm Prefix Turn on the *same*
8 tokens: the Metal runner's one-shot 8-token chunk gives top-1 `27`, while
feeding the same tokens one at a time gives top-1 `198` (the CPU tracer gives
`348` both ways). Chunked prefill and incremental eval should be equivalent,
so this points at a real-model chunked-prefill defect rather than pure
numerical noise.

## Decode speed

`m1infer bench` now benchmarks the Metal Expert-Streamed runner for
`qwen4exp` by default (`--cpu-oracle` keeps the tracer). Short prompt, 32
generated tokens, `Q8_0` KV, `128 MiB` PLE cache:

| Path | Decode | Gate | Result |
|---|---:|---:|---|
| `m1infer bench` (Metal) | **1.37 tok/s** | `>= 7.8` | **FAIL** |
| `m1infer serve` `/v1/completions` (Metal) | **0.35 tok/s** | `>= 7.8` | **FAIL** |
| Baseline `bmoe-server-0.55.1` (docs) | 8.2-9.2 tok/s | reference | - |

Prefill on the 7-token prompt was `1.25 tok/s` in `bench` and `0.83 tok/s` in
`serve` (baseline `106.4 pp tok/s`). The gate is `0.95x` of the measured `8.2`
baseline. The measured shortfall is dominated by Expert Cache misses while
decoding (the cache is cold and a token touches on the order of a hundred
distinct expert slots) and by the serve prefix path, which is ~4x slower than
`bench` on the same prompt. Decode tuning is #89's scope; this ticket records
the honest numbers.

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
| Greedy top-1, first token | FAIL on Cold Prefill (`348` vs `27`); PASS on the one-token Warm step (`198` vs `198`) |
| Greedy top-1, 32-token continuation | FAIL (`3/33`) |
| Logit cosine `>= 0.999` (F16 `0.9999`) | FAIL (Cold Prefill `0.361`; Warm Prefix min `0.707`; continuation min `-0.266`) |
| Cold Prefill and Warm Prefix Turn | both measured; both below the cosine gate |
| Qwen4 decode `>= 7.8 tok/s` | FAIL (`1.37` bench, `1.34` forward decode, `0.35` serve) |
| Rotation including Qwen4, `0.00 MiB` swap | PASS |
| Results documented | this file |

Open questions for follow-up: the real-model logit residual is larger than
F16 rounding alone explains, and the served decode is ~4x slower than the
bench decode on the same prompt.
